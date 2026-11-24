"""--save-final writes the in-memory final-epoch model alongside --out.

Best-val checkpointing (--out) can freeze on an early epoch while the
routing-matrix/collapse report at the end of the run describes the final
model. --save-final makes that final model scoreable too.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

torch = pytest.importorskip("torch")

import train_guard
from load_guard_net import load_guard_net

def _write_tiny_corpus(data_dir: Path, n_episodes=12, n_steps=6, seed=0):
    """episodes_*.jsonl in the shape load_pairs expects: one guard_policy
    and seed per episode, a list of steps each carrying x_b/x_l/x_g/u_g."""
    rng = np.random.default_rng(seed)
    data_dir.mkdir(parents=True, exist_ok=True)
    with open(data_dir / "episodes_0.jsonl", "w") as fh:
        for i in range(n_episodes):
            guard = "pd" if i % 2 == 0 else "lqdg"
            steps = []
            for _ in range(n_steps):
                steps.append({
                    "x_b": rng.normal(0, 100, 6).tolist(),
                    "x_l": rng.normal(0, 100, 6).tolist(),
                    "x_g": rng.normal(0, 100, 6).tolist(),
                    "u_g": rng.normal(0, 0.01, 3).tolist(),
                    "guard_policy": guard,
                })
            fh.write(json.dumps({
                "guard_policy": guard, "seed": i, "steps": steps,
            }) + "\n")

def _run(tmp_path, extra_args):
    data_dir = tmp_path / "data"
    _write_tiny_corpus(data_dir)
    out = tmp_path / "out.pt"
    argv = [
        "train_guard.py",
        "--data", str(data_dir),
        "--out", str(out),
        "--epochs", "1",
        "--batch-size", "4",
        "--hidden", "8",
        "--depth", "1",
        *extra_args,
    ]
    old_argv = sys.argv
    sys.argv = argv
    try:
        train_guard.main()
    finally:
        sys.argv = old_argv
    return out

def test_save_final_writes_a_loadable_checkpoint_alongside_out(tmp_path):
    save_final = tmp_path / "final.pt"
    out = _run(tmp_path, ["--save-final", str(save_final)])

    assert out.exists()
    assert save_final.exists()
    net = load_guard_net(str(save_final))
    assert isinstance(net, train_guard.GuardNet)

def test_moe_arch_round_trips_through_main_and_load_guard_net(tmp_path):
    """--arch moe end to end. The dense path alone leaves the MoE metadata
    unguarded: dropping n_experts/top_k from the checkpoint written by
    train_guard.main() produces files load_guard_net cannot open, and the
    rest of the suite does not notice."""
    from moe_guard import MoEGuardNet

    out = _run(tmp_path, ["--arch", "moe", "--n-experts", "4", "--top-k", "2"])
    assert out.exists()

    net = load_guard_net(str(out))
    assert isinstance(net, MoEGuardNet)
    assert net.n_experts == 4
    assert net.top_k == 2
    assert len(net.experts) == 4

    state = torch.randn(5, 18)
    onehot = torch.eye(6)[torch.randint(0, 6, (5,))]
    with torch.no_grad():
        assert net(state, onehot).shape == (5, 3)


def test_dsmoe_arch_round_trips_through_main_and_load_guard_net(tmp_path):
    """--arch dsmoe end to end, including the head list and shared width."""
    from moe_guard import DeepSeekMoEGuardNet

    out = _run(tmp_path, ["--arch", "dsmoe", "--n-experts", "6", "--top-k", "3",
                          "--n-shared", "2", "--shared-hidden", "12",
                          "--heads", "linear", "unit"])
    net = load_guard_net(str(out))
    assert isinstance(net, DeepSeekMoEGuardNet)
    assert (net.n_experts, net.top_k, len(net.shared)) == (6, 3, 2)
    assert net.heads == ("linear", "unit")
    assert net.shared[0][0].out_features == 12
    assert net.routed[0][0].out_features == 8

    state = torch.randn(5, 18)
    onehot = torch.eye(6)[torch.randint(0, 6, (5,))]
    with torch.no_grad():
        assert net(state, onehot).shape == (5, 3)


def test_npz_cache_loads_the_same_pairs_as_the_jsonl(tmp_path):
    data_dir = tmp_path / "data"
    _write_tiny_corpus(data_dir)
    s, o, u, e = train_guard.load_pairs(data_dir)
    np.savez(tmp_path / "pairs.npz", states=s, onehots=o, u_gs=u, eps=e)
    cached = train_guard.load_pairs(str(tmp_path / "pairs.npz"))
    for a, b in zip((s, o, u, e), cached):
        assert np.array_equal(a, b)


def test_no_save_final_flag_writes_no_extra_file(tmp_path):
    out = _run(tmp_path, [])
    assert out.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data", "out.pt"]


def test_save_final_holds_the_final_epoch_not_the_best_epoch(tmp_path):
    """The defect this flag exists to expose: --out can freeze on an early
    epoch while --save-final must track the last one. A high LR makes val
    bounce so the best epoch is provably not the last; identical weights
    would then mean --save-final is just re-saving whatever --out holds."""
    save_final = tmp_path / "final.pt"
    data_dir = tmp_path / "data"
    _write_tiny_corpus(data_dir)
    out = tmp_path / "out.pt"
    argv = [
        "train_guard.py",
        "--data", str(data_dir),
        "--out", str(out),
        "--save-final", str(save_final),
        "--epochs", "60",
        "--batch-size", "4",
        "--hidden", "64",
        "--depth", "2",
        "--lr", "1e-2",
    ]
    old_argv = sys.argv
    sys.argv = argv
    try:
        train_guard.main()
    finally:
        sys.argv = old_argv

    best_sd = load_guard_net(str(out)).state_dict()
    final_sd = load_guard_net(str(save_final)).state_dict()
    assert best_sd.keys() == final_sd.keys()
    assert any(
        not torch.allclose(best_sd[k], final_sd[k]) for k in best_sd
    ), "best-val and final-epoch weights are identical; --save-final is not tracking the final model"


def test_cache_pairs_matches_load_pairs_and_strides_within_episodes(tmp_path):
    import cache_pairs

    data_dir = tmp_path / "data"
    _write_tiny_corpus(data_dir)
    ref = train_guard.load_pairs(data_dir)
    got = cache_pairs.convert([str(data_dir)])
    for a, b in zip(ref, got):
        assert np.array_equal(a, b)

    # 6 steps -> 5 pairs per episode; stride 2 keeps pairs 0, 2, 4 of each
    s2, o2, u2, e2 = cache_pairs.convert([str(data_dir)], stride=2)
    keep = np.concatenate([np.arange(0, 5, 2) + 5 * i for i in range(12)])
    assert np.array_equal(s2, ref[0][keep])
    assert np.array_equal(u2, ref[2][keep])
    assert np.array_equal(e2, ref[3][keep])


def _range_corpus(n_far=900, n_near=100):
    """One guard; Bandit `n_far` times at 1 km from Lady, `n_near` at 30 m."""
    n = n_far + n_near
    states = np.zeros((n, 18), dtype=np.float32)
    states[:n_far, 0] = 1.0       # km
    states[n_far:, 0] = 0.030
    states[:, 13] = 0.5           # guard 500 m off on y
    onehots = np.zeros((n, 6), dtype=np.float32)
    onehots[:, 3] = 1.0
    return states, onehots, n_far


def test_range_balance_alpha_zero_is_uniform():
    states, onehots, _ = _range_corpus()
    w = train_guard.range_balance_weights(states, onehots, alpha=0.0)
    assert np.allclose(w, 1.0 / len(states))


def test_range_balance_alpha_one_gives_each_cell_equal_mass():
    states, onehots, n_far = _range_corpus()
    w = train_guard.range_balance_weights(states, onehots, alpha=1.0)
    assert w.sum() == pytest.approx(1.0)
    assert w[:n_far].sum() == pytest.approx(0.5)
    assert w[n_far:].sum() == pytest.approx(0.5)
    # the rare shell is upweighted by exactly the count ratio
    assert w[-1] / w[0] == pytest.approx(9.0)


def test_range_balance_partial_alpha_upweights_by_count_ratio_to_alpha():
    states, onehots, _ = _range_corpus()
    w = train_guard.range_balance_weights(states, onehots, alpha=0.5)
    assert w[-1] / w[0] == pytest.approx(3.0)


def test_range_balance_is_per_guard():
    """Cells are keyed by guard: one geometry under two guards is two cells,
    so a guard's rare ranges are measured against its own distribution."""
    states, onehots, n_far = _range_corpus(n_far=900, n_near=900)
    onehots[n_far:] = 0.0
    onehots[n_far:, 5] = 1.0
    states[n_far:, 0] = 1.0      # same geometry, different guard
    w = train_guard.range_balance_weights(states[:1000], onehots[:1000], alpha=1.0)
    # 900 of guard 3 and 100 of guard 5 in the same range cell: separate cells
    assert w[:900].sum() == pytest.approx(0.5)
    assert w[900:].sum() == pytest.approx(0.5)


def test_range_balance_flag_runs_end_to_end(tmp_path, capsys):
    out = _run(tmp_path, ["--range-balance", "0.5"])
    assert out.exists()
    assert "range balance alpha 0.5" in capsys.readouterr().out


def test_cache_pairs_dense_within_keeps_every_close_step(tmp_path):
    """Strided far from Lady, every step once the Bandit is inside R."""
    import cache_pairs

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    # Bandit walks in along x: 1000 m ... 100 m, then 90 m ... 0 m. Guard far.
    xs = [1000.0 - 100.0 * i for i in range(10)] + [90.0 - 10.0 * i for i in range(10)]
    steps = [{"x_b": [x, 0, 0, 0, 0, 0], "x_l": [0.0] * 6,
              "x_g": [0, 5000.0, 0, 0, 0, 0], "u_g": [0.01 * i, 0, 0],
              "guard_policy": "sentinel"} for i, x in enumerate(xs)]
    with open(data_dir / "episodes_0.jsonl", "w") as fh:
        fh.write(json.dumps({"guard_policy": "sentinel", "seed": 0,
                             "steps": steps}) + "\n")

    s, _, u, _ = cache_pairs.convert([str(data_dir)], stride=5, dense_within=50.0)
    kept_m = np.round(s[:, 0] * 1000.0).tolist()
    # stride picks pairs 0, 5, 10, 15 (1000, 500, 90, 40 m); the shell adds
    # every pair under 50 m (40 ... 10 m; the last step has no successor)
    assert kept_m == [1000.0, 500.0, 90.0, 40.0, 30.0, 20.0, 10.0]
    # each kept state still carries the action of ITS next step
    kept_i = [0, 5, 10, 15, 16, 17, 18]
    assert np.allclose(u[:, 0] * 0.05, [0.01 * (i + 1) for i in kept_i])

    # without the flag the same call is the plain stride
    plain = cache_pairs.convert([str(data_dir)], stride=5)[0]
    assert np.round(plain[:, 0] * 1000.0).tolist() == [1000.0, 500.0, 90.0, 40.0]
