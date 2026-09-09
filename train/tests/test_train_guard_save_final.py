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

def test_no_save_final_flag_writes_no_extra_file(tmp_path):
    out = _run(tmp_path, [])
    assert out.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["data", "out.pt"]
