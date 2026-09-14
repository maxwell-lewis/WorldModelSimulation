"""Load transition JSONL exported by gen-rollouts into numpy arrays."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

GUARD_POLICIES = ["pd", "lqdg", "lqdg_defender", "sentinel", "lqdg_hybrid", "zem_dg"]
# NB: checkpoints trained against a shorter policy list (v0*.pt: 3-way,
# v2_guard4*.pt: 4-way, v2_guard5.pt: 5-way one-hot) can't be loaded against
# this list.

# Normalization: positions /1000 m, velocities /1 m/s, actions /u_max.
POS_SCALE = 1000.0
VEL_SCALE = 1.0
U_SCALE = 0.05


def _state_scale() -> np.ndarray:
    per_craft = [POS_SCALE] * 3 + [VEL_SCALE] * 3
    return np.array(per_craft * 3, dtype=np.float64)


def load_transitions(data_dir: str | Path):
    """Read every transitions_*.jsonl in data_dir.

    Returns dict of arrays:
      state (N,18) normalized, u_b (N,3) normalized, delta (N,18) normalized
      (next-state minus state), guard_onehot (N,3), done (N,), episode (N,).
    """
    states, u_bs, deltas, guards, dones, eps = [], [], [], [], [], []
    files = sorted(Path(data_dir).glob("transitions_*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no transitions_*.jsonl under {data_dir}")
    scale = _state_scale()
    for f in files:
        with open(f) as fh:
            for line in fh:
                tr = json.loads(line)
                s = np.array(tr["state"]) / scale
                ns = np.array(tr["next_state"]) / scale
                states.append(s)
                deltas.append(ns - s)
                u_bs.append(np.array(tr["u_b"]) / U_SCALE)
                onehot = np.zeros(len(GUARD_POLICIES))
                onehot[GUARD_POLICIES.index(tr["guard_policy"])] = 1.0
                guards.append(onehot)
                dones.append(tr["done"])
                # Seeds repeat across guard/bandit files, so the key must be
                # qualified by file. It must NOT be qualified by the guard
                # name: that varies within a switching episode, which would
                # split one episode across both sides of the train/val split.
                ep_id = tr.get("episode_id", tr["guard_policy"])
                eps.append(f"{ep_id}:{f.name}:{tr['episode_seed']}")
    return {
        "state": np.stack(states),
        "u_b": np.stack(u_bs),
        "delta": np.stack(deltas),
        "guard_onehot": np.stack(guards),
        "done": np.array(dones, dtype=bool),
        "episode": np.array(eps),
    }


def train_val_split(data: dict, val_frac: float = 0.1, seed: int = 0):
    """Split by episode (never within one) so validation is honest."""
    rng = np.random.default_rng(seed)
    episodes = np.unique(data["episode"])
    rng.shuffle(episodes)
    n_val = max(1, int(len(episodes) * val_frac))
    val_eps = set(episodes[:n_val].tolist())
    val_mask = np.isin(data["episode"], list(val_eps))
    pick = lambda mask: {k: v[mask] for k, v in data.items()}
    return pick(~val_mask), pick(val_mask)
