"""The DeepSeek-style MoE guard model: shared + routed experts, and the heads."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

from load_guard_net import load_guard_net, save_guard_net
from moe_guard import (IN_DIM, DeepSeekMoEGuardNet, RangeSteps, apply_head,
                       range_features)


def _batch(n=64, n_guards=IN_DIM - 18):
    state = torch.randn(n, 18)
    onehot = torch.eye(n_guards)[torch.randint(0, n_guards, (n,))]
    return state, onehot


def _x(state, onehot):
    return torch.cat([state, onehot], dim=-1)


def test_forward_shape_matches_dense_contract():
    net = DeepSeekMoEGuardNet()
    out = net(*_batch())
    assert out.shape == (64, 3)
    assert torch.isfinite(out).all()


def test_gate_selects_exactly_top_k_routed_experts_and_renormalizes():
    net = DeepSeekMoEGuardNet(n_routed=16, top_k=5)
    w = net.gate_weights(*_batch())
    assert w.shape == (64, 16)
    assert ((w > 0).sum(dim=1) == 5).all()
    assert torch.allclose(w.sum(dim=1), torch.ones(64), atol=1e-6)


def test_linear_head_output_is_shared_plus_gated_routed_sum():
    """With the linear head alone the model is plain DeepSeekMoE.

    Anchored on the submodules directly: the shared experts enter at weight
    one regardless of the gate, the routed ones at their gate weight.
    """
    torch.manual_seed(0)
    net = DeepSeekMoEGuardNet(n_shared=2, n_routed=6, top_k=2, heads=("linear",))
    state, onehot = _batch(n=8)
    x = _x(state, onehot)
    w = net.gate_weights(state, onehot)
    shared = sum(e(x) for e in net.shared)
    routed = torch.stack([e(x) for e in net.routed], dim=1)
    expected = shared + (w.unsqueeze(-1) * routed).sum(dim=1)
    assert torch.allclose(net(state, onehot), expected, atol=1e-5)


def test_shared_experts_are_active_on_every_sample():
    """Zeroing every routed expert must leave exactly the shared path."""
    torch.manual_seed(0)
    net = DeepSeekMoEGuardNet(n_shared=1, n_routed=4, top_k=2, heads=("linear",))
    with torch.no_grad():
        for e in net.routed:
            for p in e.parameters():
                p.zero_()
    state, onehot = _batch(n=8)
    expected = net.shared[0](_x(state, onehot))
    assert torch.allclose(net(state, onehot), expected, atol=1e-6)
    assert expected.abs().max() > 0


def test_apply_head_kinds():
    z = torch.tensor([[3.0, -0.2, 0.5], [0.1, 0.0, -0.1]])
    assert torch.equal(apply_head("linear", z), z)

    clipped = apply_head("clip", z)
    assert torch.allclose(clipped, torch.tensor([[1.0, -0.2, 0.5], [0.1, 0.0, -0.1]]))

    unit = apply_head("unit", z)
    assert torch.allclose(unit.norm(dim=-1), torch.ones(2), atol=1e-6)
    # direction preserved
    assert torch.allclose(unit, z / z.norm(dim=-1, keepdim=True), atol=1e-6)

    with pytest.raises(ValueError):
        apply_head("tanh", z)


def test_unit_head_represents_a_jump_a_linear_head_cannot():
    """The point of the head: a smooth pre-activation crossing zero.

    Along a line through z = 0 the linear head moves by the step size; the
    unit head flips sign outright, which is what a bang-bang law does at its
    switching surface.
    """
    eps = 1e-3
    z = torch.tensor([[-eps, 0.0, 0.0], [eps, 0.0, 0.0]])
    lin = apply_head("linear", z)
    unit = apply_head("unit", z)
    assert (lin[1] - lin[0]).norm() == pytest.approx(2 * eps)
    assert (unit[1] - unit[0]).norm() == pytest.approx(2.0, abs=1e-5)


def test_head_mix_is_a_convex_combination_selected_by_the_head_gate():
    torch.manual_seed(0)
    heads = ("linear", "clip", "unit")
    net = DeepSeekMoEGuardNet(n_routed=6, top_k=2, heads=heads)
    state, onehot = _batch(n=16)
    x = _x(state, onehot)
    pi = net.head_weights(state, onehot)
    assert pi.shape == (16, 3)
    assert torch.allclose(pi.sum(dim=1), torch.ones(16), atol=1e-6)

    z = net.latent(x, net.gate_weights(state, onehot))
    expected = sum(pi[:, k:k + 1] * apply_head(h, z) for k, h in enumerate(heads))
    assert torch.allclose(net(state, onehot), expected, atol=1e-5)


def test_a_saturated_head_gate_yields_that_head_exactly():
    """Drive the head gate to `unit`: every output is a unit vector."""
    torch.manual_seed(0)
    net = DeepSeekMoEGuardNet(n_routed=6, top_k=2, heads=("linear", "clip", "unit"))
    with torch.no_grad():
        last = net.head_gate[-1]
        last.weight.zero_()
        last.bias.copy_(torch.tensor([-50.0, -50.0, 50.0]))
    out = net(*_batch())
    assert torch.allclose(out.norm(dim=-1), torch.ones(64), atol=1e-5)


def test_single_head_model_has_no_head_gate():
    net = DeepSeekMoEGuardNet(heads=("linear",))
    assert net.head_gate is None
    state, onehot = _batch(n=4)
    assert torch.equal(net.head_weights(state, onehot), torch.ones(4, 1))


def test_gates_and_shared_expert_receive_gradient():
    torch.manual_seed(0)
    net = DeepSeekMoEGuardNet(n_routed=8, top_k=3)
    state, onehot = _batch(n=32)
    pred, balance, counts = net.forward_with_aux(state, onehot)
    assert counts.shape == (8,)
    assert int(counts.sum()) == 32 * 3
    (pred.pow(2).mean() + balance).backward()
    for name, mod in [("gate", net.gate), ("head_gate", net.head_gate),
                      ("shared", net.shared)]:
        norm = sum(float(p.grad.pow(2).sum()) for p in mod.parameters()) ** 0.5
        assert norm > 0.0, f"{name} receives zero gradient"


def test_parameter_budget_matches_the_design():
    net = DeepSeekMoEGuardNet(n_shared=1, n_routed=16, top_k=5, hidden=128,
                              shared_hidden=192, depth=2)
    per_routed = sum(p.numel() for p in net.routed[0].parameters())
    per_shared = sum(p.numel() for p in net.shared[0].parameters())
    assert per_routed == 20_099
    assert per_shared == 42_435
    # shared + top-5 routed + both gates: 1.05x the 138 755-parameter dense net
    assert net.active_params() == 42_435 + 5 * 20_099 + 1_328 + 899
    assert net.active_params() / 138_755 < 1.06


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        DeepSeekMoEGuardNet(n_routed=4, top_k=5)
    with pytest.raises(ValueError):
        DeepSeekMoEGuardNet(heads=("linear", "tanh"))
    with pytest.raises(ValueError):
        DeepSeekMoEGuardNet(heads=())


def test_round_trips_through_the_loader(tmp_path):
    net = DeepSeekMoEGuardNet(n_shared=2, n_routed=6, top_k=3, hidden=32,
                              shared_hidden=48, depth=3, heads=("linear", "unit"))
    net.eval()
    path = tmp_path / "dsmoe.pt"
    save_guard_net(net, path)

    loaded = load_guard_net(str(path))
    assert isinstance(loaded, DeepSeekMoEGuardNet)
    assert loaded.heads == ("linear", "unit")
    state, onehot = _batch(n=8)
    with torch.no_grad():
        assert torch.allclose(net(state, onehot), loaded(state, onehot))


def test_range_features_are_the_three_ranges_linear_and_log():
    state = torch.zeros(1, 18)
    state[0, 0] = 0.3            # bandit 300 m out on x (positions are in km)
    state[0, 13] = 0.4           # guard 400 m out on y
    f = range_features(state)[0]
    expected_m = torch.tensor([300.0, 500.0, 400.0])   # b-l, g-b, g-l
    assert torch.allclose(f[:3], expected_m / 1000.0, atol=1e-6)
    assert torch.allclose(f[3:], torch.log10(1.0 + expected_m), atol=1e-5)


def test_gate_geometry_reaches_the_gates_and_not_the_experts():
    torch.manual_seed(0)
    net = DeepSeekMoEGuardNet(n_routed=6, top_k=2, gate_geometry=True)
    assert net.gate[0].in_features == IN_DIM + 6
    assert net.head_gate[0].in_features == IN_DIM + 6
    assert net.routed[0][0].in_features == IN_DIM
    assert net.shared[0][0].in_features == IN_DIM

    state, onehot = _batch(n=16)
    x = _x(state, onehot)
    gx = torch.cat([x, range_features(state)], dim=-1)
    expected = torch.softmax(net.gate(gx), dim=-1).topk(2, dim=-1).indices
    assert torch.equal(net._route(x)[2], expected)
    assert torch.allclose(net.head_weights(state, onehot),
                          torch.softmax(net.head_gate(gx), dim=-1))
    assert net(state, onehot).shape == (16, 3)


def test_gate_geometry_survives_the_checkpoint(tmp_path):
    net = DeepSeekMoEGuardNet(n_routed=6, top_k=2, hidden=16, shared_hidden=16,
                              gate_geometry=True)
    net.eval()
    save_guard_net(net, tmp_path / "g.pt")
    loaded = load_guard_net(str(tmp_path / "g.pt"))
    assert loaded.gate_geometry is True
    state, onehot = _batch(n=8)
    with torch.no_grad():
        assert torch.allclose(net(state, onehot), loaded(state, onehot))


def test_range_steps_are_sigmoids_of_the_log_ranges_at_learned_thresholds():
    steps = RangeSteps(4)
    with torch.no_grad():
        steps.theta.copy_(torch.tensor([[1.0, 1.5, 2.0, 2.5]] * 3))
        steps.log_beta.fill_(torch.log(torch.tensor(1000.0)))
    state = torch.zeros(2, 18)
    state[0, 0] = 0.049          # bandit 49 m from lady: log10(50) = 1.699
    state[1, 0] = 0.051          # 51 m: log10(52) = 1.716
    out = steps(state)
    assert out.shape == (2, 12)
    log_d = range_features(state)[:, 3:]
    beta = 1000.0
    expected = torch.sigmoid(beta * (log_d.unsqueeze(-1) - steps.theta)).flatten(-2)
    assert torch.allclose(out, expected)
    # a step at log10(51) separates 49 m from 51 m almost completely
    with torch.no_grad():
        steps.theta[0, 0] = torch.log10(torch.tensor(51.0))
    out = steps(state)
    assert out[0, 0] < 0.001 and out[1, 0] > 0.999


def test_range_steps_reach_gates_and_experts_and_train():
    torch.manual_seed(0)
    net = DeepSeekMoEGuardNet(n_routed=6, top_k=2, gate_geometry=True,
                              range_steps=5)
    assert net.routed[0][0].in_features == IN_DIM + 15
    assert net.shared[0][0].in_features == IN_DIM + 15
    assert net.gate[0].in_features == IN_DIM + 6 + 15
    assert net.head_gate[0].in_features == IN_DIM + 6 + 15
    pred, balance, _ = net.forward_with_aux(*_batch(n=32))
    (pred.pow(2).mean() + balance).backward()
    assert net.steps.theta.grad.abs().sum() > 0
    assert net.steps.log_beta.grad.abs().sum() > 0
    assert net.active_params() > DeepSeekMoEGuardNet(
        n_routed=6, top_k=2, gate_geometry=True).active_params()


def test_range_steps_survive_the_checkpoint(tmp_path):
    net = DeepSeekMoEGuardNet(n_routed=6, top_k=2, hidden=16, shared_hidden=16,
                              range_steps=3)
    net.eval()
    save_guard_net(net, tmp_path / "s.pt")
    loaded = load_guard_net(str(tmp_path / "s.pt"))
    assert loaded.range_steps == 3
    state, onehot = _batch(n=8)
    with torch.no_grad():
        assert torch.allclose(net(state, onehot), loaded(state, onehot))
