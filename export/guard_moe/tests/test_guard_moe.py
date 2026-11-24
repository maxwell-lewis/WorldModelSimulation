"""Tests for the exported guard model, data pipeline and training loop."""
import json

import numpy as np
import pytest
import torch

from guard_moe import data, evaluate, model, train
from guard_moe.model import (IN_DIM, N_MEAN, GuardMoE, Lookahead, RangeSteps, apply_head,
                             cw_blocks, range_features)


def batch(n=64):
    state = torch.randn(n, data.STATE_DIM)
    onehot = torch.eye(data.N_GUARDS)[torch.randint(0, data.N_GUARDS, (n,))]
    return state, onehot


def test_output_shape_and_finite():
    out = GuardMoE()(*batch())
    assert out.shape == (64, 3)
    assert torch.isfinite(out).all()


def test_gate_keeps_exactly_top_k_renormalised():
    w = GuardMoE(n_routed=16, top_k=5).gate_weights(*batch())
    assert ((w > 0).sum(1) == 5).all()
    assert torch.allclose(w.sum(1), torch.ones(64), atol=1e-6)


def test_selection_is_the_top_k_of_the_gate_softmax():
    torch.manual_seed(0)
    net = GuardMoE(n_routed=8, top_k=3)
    state, onehot = batch()
    x = torch.cat([state, onehot], -1)
    expected = torch.softmax(net.gate(net._gate_input(x)), -1).topk(3, -1).indices
    assert torch.equal(net._route(x)[2], expected)


def test_linear_head_is_shared_plus_weighted_routed_sum():
    torch.manual_seed(0)
    net = GuardMoE(n_shared=2, n_routed=6, top_k=2, heads=("linear",),
                   gate_geometry=False, range_steps=0, lookahead=0)
    state, onehot = batch(8)
    x = torch.cat([state, onehot], -1)
    w = net.gate_weights(state, onehot)
    routed = torch.stack([e(x) for e in net.routed], 1)
    expected = sum(e(x) for e in net.shared) + (w.unsqueeze(-1) * routed).sum(1)
    assert torch.allclose(net(state, onehot), expected, atol=1e-5)


def test_heads():
    z = torch.tensor([[3.0, -0.2, 0.5], [0.1, 0.0, -0.1]])
    assert torch.equal(apply_head("linear", z), z)
    assert torch.allclose(apply_head("clip", z), z.clamp(-1, 1))
    assert torch.allclose(apply_head("unit", z).norm(dim=-1), torch.ones(2))
    with pytest.raises(ValueError):
        apply_head("tanh", z)


def test_unit_head_jumps_where_linear_head_ramps():
    eps = 1e-3
    z = torch.tensor([[-eps, 0.0, 0.0], [eps, 0.0, 0.0]])
    assert (apply_head("linear", z).diff(dim=0)).norm() == pytest.approx(2 * eps)
    assert (apply_head("unit", z).diff(dim=0)).norm() == pytest.approx(2.0, abs=1e-5)


def test_output_is_head_gate_mixture():
    torch.manual_seed(0)
    net = GuardMoE(n_routed=6, top_k=2)
    state, onehot = batch(16)
    x = torch.cat([state, onehot], -1)
    pi = net.head_weights(state, onehot)
    z = net._latent(x, net.gate_weights(state, onehot))
    expected = sum(pi[:, k:k + 1] * apply_head(h, z) for k, h in enumerate(net.heads))
    assert torch.allclose(net(state, onehot), expected, atol=1e-5)


def test_range_features():
    state = torch.zeros(1, data.STATE_DIM)
    state[0, 0] = 0.3
    state[0, 13] = 0.4
    f = range_features(state)[0]
    metres = torch.tensor([300.0, 500.0, 400.0])
    assert torch.allclose(f[:3], metres / 1000)
    assert torch.allclose(f[3:], torch.log10(1 + metres), atol=1e-5)


def test_a_sharp_range_step_separates_49_from_51_metres():
    steps = RangeSteps(1)
    with torch.no_grad():
        steps.theta.fill_(float(np.log10(51.0)))
        steps.log_beta.fill_(float(np.log(3000.0)))
    state = torch.zeros(2, data.STATE_DIM)
    state[0, 0], state[1, 0] = 0.049, 0.051
    out = steps(state)
    assert out.shape == (2, 3)
    assert out[0, 0] < 1e-3 and out[1, 0] > 1 - 1e-3


def test_range_steps_feed_gates_and_experts_and_receive_gradient():
    net = GuardMoE(n_routed=6, top_k=2, range_steps=5, lookahead=0)
    assert net.routed[0][0].in_features == IN_DIM + 15
    assert net.gate[0].in_features == IN_DIM + 6 + 15
    pred, balance, counts = net.forward_with_aux(*batch(32))
    assert int(counts.sum()) == 32 * 2
    (pred.pow(2).mean() + balance).backward()
    assert net.steps.theta.grad.abs().sum() > 0
    assert net.gate[0].weight.grad.abs().sum() > 0


def _hcw_matrix():
    a = torch.zeros(6, 6, dtype=torch.float64)
    a[:3, 3:] = torch.eye(3)
    a[3, 0], a[5, 2] = 3 * N_MEAN ** 2, -N_MEAN ** 2
    a[3, 4], a[4, 3] = 2 * N_MEAN, -2 * N_MEAN
    return a


def test_cw_blocks_match_the_matrix_exponential():
    t = torch.tensor([0.5, 30.0, 800.0, 5000.0], dtype=torch.float64)
    rr, rv = cw_blocks(t)
    for k in range(len(t)):
        phi = torch.linalg.matrix_exp(_hcw_matrix() * t[k])
        assert torch.allclose(rr[k], phi[:3, :3], rtol=1e-9, atol=1e-9)
        assert torch.allclose(rv[k], phi[:3, 3:], rtol=1e-9, atol=1e-9)


def test_lookahead_is_the_ballistic_relative_position_after_tau():
    look = Lookahead(2, guidance="none")
    with torch.no_grad():
        for net in look.tau_net:
            for q in net.parameters():
                q.zero_()
    state = torch.randn(16, data.STATE_DIM)
    feats = look(state).reshape(16, 3, 2, 8)
    taus = look.horizons(state)
    x = state.double() * torch.as_tensor(data.STATE_SCALE)
    rel = x[:, 0:6] - x[:, 12:18]
    for k in range(2):
        phi = torch.linalg.matrix_exp(_hcw_matrix() * taus[0, 1, k])
        m = (rel @ phi.T)[:, :3]
        unit = m / m.norm(dim=1, keepdim=True)
        assert torch.allclose(feats[:, 1, k, 0:3].double(), unit, atol=1e-5)
        g = m @ phi[:3, 3:]
        assert torch.allclose(feats[:, 1, k, 3:6].double(), g / g.norm(dim=1, keepdim=True),
                              atol=1e-5)


@pytest.mark.parametrize("guidance,rtol", [("fixed", 1e-6), ("init", 5e-2)])
def test_guidance_horizons_are_closing_time_and_bang_bang_time(guidance, rtol):
    look = Lookahead(4, guidance=guidance)
    x = torch.zeros(1, data.STATE_DIM, dtype=torch.float64)
    x[0, 0], x[0, 3] = 300.0, -2.0
    taus = look.horizons((x / torch.as_tensor(data.STATE_SCALE)).float())[0, 1]
    assert torch.allclose(taus[0], torch.tensor(150.0, dtype=torch.float64), rtol=rtol)
    assert torch.allclose(taus[1], torch.tensor((2 * 300 / data.U_SCALE) ** 0.5,
                                                dtype=torch.float64), rtol=rtol)


def test_fixed_guidance_horizons_have_no_parameters():
    look = Lookahead(4, guidance="fixed")
    assert look.tau_skip[0].out_features == 2
    assert not any(n.startswith("guide") for n, _ in look.named_parameters())


def test_lookahead_feeds_gates_and_experts_and_receives_gradient():
    net = GuardMoE(n_routed=6, top_k=2, range_steps=0, lookahead=3)
    assert net.routed[0][0].in_features == IN_DIM + 3 * 3 * 8
    pred, balance, _ = net.forward_with_aux(*batch(32))
    (pred.pow(2).mean() + balance).backward()
    assert net.look.tau_skip[1].weight.grad.abs().sum() > 0


def test_default_parameter_budget():
    assert GuardMoE().active_params() == 274_979
    assert GuardMoE(lookahead=0).active_params() == 188_645


def test_rejects_bad_config():
    with pytest.raises(ValueError):
        GuardMoE(n_routed=4, top_k=5)
    with pytest.raises(ValueError):
        GuardMoE(heads=("tanh",))


def test_checkpoint_round_trip(tmp_path):
    net = GuardMoE(n_routed=4, top_k=2, hidden=16, shared_hidden=16, range_steps=3,
                   lookahead=2).eval()
    model.save(net, tmp_path / "g.pt", note="x")
    loaded = model.load(tmp_path / "g.pt")
    assert loaded.config == net.config
    state, onehot = batch(8)
    with torch.no_grad():
        assert torch.allclose(net(state, onehot), loaded(state, onehot))


def _write_episode(path, guard, seed, ranges_m):
    steps = [{"x_b": [r, 0, 0, 0, 0, 0], "x_l": [0] * 6, "x_g": [5000, 0, 0, 0, 0, 0],
              "u_g": [0.05 * k / len(ranges_m), 0, 0]} for k, r in enumerate(ranges_m)]
    with open(path, "a") as fh:
        fh.write(json.dumps({"guard_policy": guard, "seed": seed, "steps": steps}) + "\n")


def test_convert_pairs_state_with_next_action(tmp_path):
    _write_episode(tmp_path / "episodes_a.jsonl", "sentinel", 0, [1000, 900, 800])
    p = data.convert([tmp_path])
    assert len(p) == 2
    assert p.states[0, 0] == pytest.approx(1.0)
    assert p.u_g[0, 0] == pytest.approx(1 / 3)
    assert p.onehots[0].argmax() == data.GUARD_POLICIES.index("sentinel")


def test_stride_and_dense_within(tmp_path):
    ranges = [1000 - 100 * k for k in range(10)] + [50] * 10 + [0]
    _write_episode(tmp_path / "episodes_a.jsonl", "pd", 0, ranges)
    assert len(data.convert([tmp_path], stride=5)) == 4
    dense = data.convert([tmp_path], stride=5, dense_within=100)
    assert len(dense) == 4 + 8


def test_split_never_cuts_an_episode(tmp_path):
    for seed in range(20):
        _write_episode(tmp_path / "episodes_a.jsonl", "pd", seed, [900, 800, 700, 600])
    p = data.convert([tmp_path])
    tr, va = data.split_by_episode(p, 0.1, np.random.default_rng(0))
    assert len(np.unique(va.episode)) == 2
    assert not set(tr.episode) & set(va.episode)


def test_cache_round_trip_and_legacy_string_keys(tmp_path):
    _write_episode(tmp_path / "episodes_a.jsonl", "pd", 0, [900, 800, 700])
    p = data.convert([tmp_path])
    p.save(tmp_path / "c.npz")
    q = data.Pairs.load(tmp_path / "c.npz")
    assert np.array_equal(p.states, q.states) and np.array_equal(p.episode, q.episode)

    np.savez(tmp_path / "old.npz", states=p.states, onehots=p.onehots, u_gs=p.u_g,
             eps=np.array(["pd:f:0", "pd:f:1"]))
    assert list(data.Pairs.load(tmp_path / "old.npz").episode) == [0, 1]


def test_training_reduces_loss_and_writes_a_loadable_checkpoint(tmp_path):
    rng = np.random.default_rng(0)
    n = 4000
    states = rng.normal(size=(n, data.STATE_DIM)).astype(np.float32)
    onehots = np.eye(data.N_GUARDS, dtype=np.float32)[rng.integers(0, data.N_GUARDS, n)]
    u_g = np.clip(states[:, :3] - states[:, 12:15], -1, 1).astype(np.float32)
    pairs = data.Pairs(states, onehots, u_g, (np.arange(n) // 20).astype(np.int32))

    logs = []
    cfg = train.TrainConfig(epochs=3, batch_size=256,
                            model=dict(n_routed=4, top_k=2, hidden=32,
                                       shared_hidden=32, range_steps=2))
    train.train(pairs, cfg, str(tmp_path / "g.pt"), log=logs.append)
    vals = [float(l.split("val_mse ")[1]) for l in logs if l.startswith("epoch")]
    assert vals[-1] < vals[0]

    net = model.load(tmp_path / "g.pt")
    rows = evaluate.per_guard(evaluate.predict(net, pairs), pairs)
    assert set(rows) == set(data.GUARD_POLICIES) | {"ALL"}


def test_concat_keeps_episode_ids_unique():
    a = data.Pairs(np.zeros((3, 18), np.float32), np.zeros((3, 6), np.float32),
                   np.zeros((3, 3), np.float32), np.array([0, 0, 1], np.int32))
    b = data.Pairs(a.states, a.onehots, a.u_g, np.array([0, 1, 1], np.int32))
    assert list(data.concat([a, b]).episode) == [0, 0, 1, 2, 3, 3]


def _have_cargo():
    from guard_moe import generate
    try:
        generate._cargo()
        return True
    except RuntimeError:
        return False


@pytest.mark.skipif(not _have_cargo(), reason="needs a Rust toolchain")
def test_generate_runs_every_guard_end_to_end(tmp_path):
    from guard_moe import generate
    pairs = generate.generate(tmp_path / "g.npz", episodes=1, preset="default",
                              bandit="random", stride=5, dense_within=None,
                              log=lambda m: None)
    assert set(pairs.onehots.argmax(1)) == set(range(data.N_GUARDS))
    assert len(np.unique(pairs.episode)) == data.N_GUARDS
    assert np.isfinite(pairs.u_g).all()
    assert not (tmp_path / "g.npz.rollouts").exists()
    assert len(data.Pairs.load(tmp_path / "g.npz")) == len(pairs)
