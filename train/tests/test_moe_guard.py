"""The sparse MoE guard model: gating, load balance, and shapes."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

from moe_guard import IN_DIM, MoEGuardNet


def _batch(n=64, n_guards=6):
    state = torch.randn(n, 18)
    onehot = torch.eye(n_guards)[torch.randint(0, n_guards, (n,))]
    return state, onehot


def test_forward_shape_matches_dense_contract():
    net = MoEGuardNet()
    state, onehot = _batch()
    out = net(state, onehot)
    assert out.shape == (64, 3)
    assert torch.isfinite(out).all()


def test_gate_selects_exactly_top_k_and_renormalizes():
    net = MoEGuardNet(n_experts=8, top_k=2)
    state, onehot = _batch()
    w = net.gate_weights(state, onehot)
    assert w.shape == (64, 8)
    # exactly top_k non-zero entries per row
    assert ((w > 0).sum(dim=1) == 2).all()
    # surviving weights renormalized to sum to 1
    assert torch.allclose(w.sum(dim=1), torch.ones(64), atol=1e-6)
    assert (w >= 0).all()


def test_top_k_equal_n_experts_is_dense_and_sums_to_one():
    net = MoEGuardNet(n_experts=4, top_k=4)
    state, onehot = _batch()
    w = net.gate_weights(state, onehot)
    assert ((w > 0).sum(dim=1) == 4).all()
    assert torch.allclose(w.sum(dim=1), torch.ones(64), atol=1e-6)


def test_output_is_the_gate_weighted_sum_of_selected_experts():
    torch.manual_seed(0)
    net = MoEGuardNet(n_experts=4, top_k=2)
    state, onehot = _batch(n=8)
    w = net.gate_weights(state, onehot)
    x = torch.cat([state, onehot], dim=-1)
    per_expert = torch.stack([e(x) for e in net.experts], dim=1)  # (8, 4, 3)
    expected = (w.unsqueeze(-1) * per_expert).sum(dim=1)
    assert torch.allclose(net(state, onehot), expected, atol=1e-5)


def test_forward_with_aux_returns_the_aux_computed_from_full_probs():
    """The aux VALUE, recomputed independently from `_route`'s own outputs.

    Shape assertions alone pass for any shape-correct implementation --
    feeding the sparse post-top-k `weights` to `load_balance_loss` instead
    of the full `probs` shifts the value a few percent and would slip
    through. P_i must be the mean of the FULL softmax, not of the masked
    weights.
    """
    torch.manual_seed(0)
    net = MoEGuardNet(n_experts=8, top_k=2)
    state, onehot = _batch(n=64)
    pred, balance, counts = net.forward_with_aux(state, onehot)
    assert pred.shape == (64, 3)
    assert balance.ndim == 0
    assert counts.shape == (8,)
    assert int(counts.sum()) == 64 * 2

    x = torch.cat([state, onehot], dim=-1)
    weights, probs, top_idx = net._route(x)
    # f_i: fraction of (sample, slot) selections landing on expert i
    f = torch.bincount(top_idx.reshape(-1), minlength=8).double() / top_idx.numel()
    # P_i: mean gate probability over the FULL softmax
    p = probs.double().mean(dim=0)
    expected = 8 * torch.sum(f * p)
    assert torch.allclose(balance.double(), expected, atol=1e-9)

    # and the sparse-weights variant is a materially different number, so
    # this assertion is load-bearing rather than accidentally satisfied
    wrong = 8 * torch.sum(f * weights.double().mean(dim=0))
    assert not torch.allclose(balance.double(), wrong, atol=1e-6)

    # counts agree with the routing indices
    assert torch.equal(counts, torch.bincount(top_idx.reshape(-1), minlength=8))


def test_balance_loss_is_lower_when_utilization_is_uniform():
    from moe_guard import load_balance_loss

    n, e = 64, 8
    probs_uniform = torch.full((n, e), 1.0 / e)
    idx_uniform = torch.arange(n).unsqueeze(1) % e
    idx_uniform = torch.cat([idx_uniform, (idx_uniform + 1) % e], dim=1)

    probs_collapsed = torch.zeros(n, e)
    probs_collapsed[:, 0] = 0.9
    probs_collapsed[:, 1:] = 0.1 / (e - 1)
    idx_collapsed = torch.zeros(n, 2, dtype=torch.long)
    idx_collapsed[:, 1] = 1

    uniform = load_balance_loss(probs_uniform, idx_uniform, e)
    collapsed = load_balance_loss(probs_collapsed, idx_collapsed, e)
    assert uniform < collapsed
    # the uniform case is the minimum of the auxiliary, which is 1.0
    assert uniform == pytest.approx(1.0, abs=1e-5)


def test_parameter_budget_matches_the_design():
    net = MoEGuardNet(n_experts=8, top_k=2, hidden=256, depth=2)
    total = sum(p.numel() for p in net.parameters())
    per_expert = sum(p.numel() for p in net.experts[0].parameters())
    assert per_expert == 72_963
    assert total == 584_768

def test_routing_is_the_descending_top_k_of_the_gate_softmax():
    """Selection is anchored OUTSIDE `_route`, on `net.gate` directly.

    Every other assertion here derives its expectation from `_route` or
    `gate_weights`, so it stays self-consistent under a mutation of the
    selection rule -- `largest=False`, routing to the LEAST probable
    experts, passes all of them. This one recomputes the expected
    selection from the raw gate logits, so inverting the top-k breaks it.

    Exact index equality, not set equality: `torch.topk` returns indices in
    descending-probability order and is deterministic, and ties are
    measure-zero on random float logits, so ordering is pinned too.
    """
    torch.manual_seed(0)
    net = MoEGuardNet(n_experts=8, top_k=2)
    state, onehot = _batch(n=64)
    x = torch.cat([state, onehot], dim=-1)

    expected = torch.softmax(net.gate(x), dim=-1).topk(net.top_k, dim=-1)
    _, _, top_idx = net._route(x)
    assert torch.equal(top_idx, expected.indices)

    # the selected experts really are the most probable ones: every chosen
    # probability is >= every unchosen one, row by row
    probs = torch.softmax(net.gate(x), dim=-1)
    chosen = probs.gather(-1, top_idx)
    mask = torch.zeros_like(probs, dtype=torch.bool).scatter(-1, top_idx, True)
    assert (chosen.min(dim=-1).values >= probs.masked_fill(mask, -1.0).max(dim=-1).values).all()

    # and the surviving weights are ordered by probability, largest first
    w = net.gate_weights(state, onehot)
    assert (w.gather(-1, top_idx).diff(dim=-1) <= 0).all()

def test_routing_depends_on_the_guard_onehot():
    """Same states, different guard -> different routing on some rows.

    Zeroing the one-hot out of the gate input makes routing guard-blind,
    which would falsify the README's "routing is genuinely differentiated"
    claim; no assertion derived from `_route` notices, because the
    expectation moves with the mutation. This feeds an identical state
    block under two one-hots and requires the selection to move.
    """
    torch.manual_seed(0)
    net = MoEGuardNet(n_experts=8, top_k=2)
    state = torch.randn(64, 18)
    n_guards = IN_DIM - 18
    a = torch.eye(n_guards)[torch.zeros(64, dtype=torch.long)]
    b = torch.eye(n_guards)[torch.full((64,), n_guards - 1, dtype=torch.long)]

    idx_a = net._route(torch.cat([state, a], dim=-1))[2]
    idx_b = net._route(torch.cat([state, b], dim=-1))[2]
    differing = (idx_a != idx_b).any(dim=-1)
    assert differing.any(), "gate ignores the guard one-hot: routing is guard-blind"

    # the gate probabilities themselves must move, not just the argmax
    pa = torch.softmax(net.gate(torch.cat([state, a], dim=-1)), dim=-1)
    pb = torch.softmax(net.gate(torch.cat([state, b], dim=-1)), dim=-1)
    assert not torch.allclose(pa, pb, atol=1e-6)


def test_gate_receives_gradient_from_the_loss():
    """The gate must be on the autograd path.

    `self.gate(x)` -> `self.gate(x).detach()` passes every other test here:
    routing stays correct at every call, so nothing anchored on selection
    notices. But the gate would never train -- routing frozen at init and
    the load-balance auxiliary inert -- which is precisely the mechanism the
    README's "routing is genuinely differentiated" claim depends on.
    """
    torch.manual_seed(0)
    net = MoEGuardNet(n_experts=8, top_k=2)
    state, onehot = _batch(n=32)
    pred, balance, _ = net.forward_with_aux(state, onehot)
    (pred.pow(2).mean() + balance).backward()

    grads = [p.grad for p in net.gate.parameters()]
    assert all(g is not None for g in grads), "gate is detached from the loss"
    norm = sum(float(g.pow(2).sum()) for g in grads) ** 0.5
    assert norm > 0.0, f"gate receives zero gradient (norm {norm})"


def test_gate_weights_are_the_renormalized_softmax_probabilities():
    """Weight magnitudes, not just the selection.

    Replacing the renormalization with a constant `1/top_k` keeps the
    selection, the ordering (a constant vector is trivially non-increasing)
    and the sum-to-1 property, so it survives every selection-anchored
    assertion -- while changing the model's output. This pins the surviving
    weights to the gate's own probabilities.
    """
    torch.manual_seed(0)
    net = MoEGuardNet(n_experts=8, top_k=2)
    state, onehot = _batch(n=64)
    x = torch.cat([state, onehot], dim=-1)

    probs = torch.softmax(net.gate(x), dim=-1)
    _, _, top_idx = net._route(x)
    chosen = probs.gather(-1, top_idx)
    expected = chosen / chosen.sum(dim=-1, keepdim=True)

    w = net.gate_weights(state, onehot)
    assert torch.allclose(w.gather(-1, top_idx), expected, atol=1e-6)

    # and they are genuinely non-uniform, so a constant 1/top_k is excluded
    assert not torch.allclose(
        w.gather(-1, top_idx),
        torch.full_like(expected, 1.0 / net.top_k), atol=1e-3,
    )
