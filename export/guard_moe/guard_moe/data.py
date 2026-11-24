"""Training data: rollout JSONL in, (state, guard, action) pairs out.

The Rust generator (`gen-rollouts`) writes one JSON object per episode to
`episodes_*.jsonl`. Each episode is a list of steps carrying the three craft
states `x_b`, `x_l`, `x_g` and the guard's acceleration `u_g`. The action
stored on step i+1 is the one the guard computed from the state at step i,
so a training pair is `(steps[i] state, steps[i+1].u_g)`.

Parsing a large corpus takes minutes, so `convert` writes the pairs once to
an `.npz` cache and everything downstream reads that.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GUARD_POLICIES = ("pd", "lqdg", "lqdg_defender", "sentinel", "lqdg_hybrid", "zem_dg")
N_GUARDS = len(GUARD_POLICIES)
STATE_DIM = 18

POS_SCALE = 1000.0
VEL_SCALE = 1.0
U_SCALE = 0.05
STATE_SCALE = np.array(([POS_SCALE] * 3 + [VEL_SCALE] * 3) * 3)


@dataclass
class Pairs:
    states: np.ndarray
    onehots: np.ndarray
    u_g: np.ndarray
    episode: np.ndarray

    def __len__(self) -> int:
        return len(self.states)

    def subset(self, mask: np.ndarray) -> "Pairs":
        return Pairs(self.states[mask], self.onehots[mask], self.u_g[mask],
                     self.episode[mask])

    def save(self, path: str | Path) -> None:
        np.savez(path, states=self.states, onehots=self.onehots,
                 u_gs=self.u_g, episode=self.episode)

    @classmethod
    def load(cls, path: str | Path) -> "Pairs":
        z = np.load(path)
        if "episode" in z:
            episode = z["episode"]
        else:
            _, episode = np.unique(z["eps"], return_inverse=True)
        return cls(z["states"], z["onehots"], z["u_gs"],
                   episode.astype(np.int32))


def _kept_steps(steps: list, stride: int, dense_within: float | None) -> list[int]:
    n = len(steps) - 1
    if dense_within is None or stride == 1:
        return list(range(0, n, stride))
    pos = lambda key: np.asarray([s[key][:3] for s in steps[:n]])
    x_b, x_l, x_g = pos("x_b"), pos("x_l"), pos("x_g")
    close = np.minimum(np.linalg.norm(x_b - x_l, axis=1),
                       np.linalg.norm(x_g - x_b, axis=1)) < dense_within
    close[::stride] = True
    return np.flatnonzero(close).tolist()


def convert(data_dirs: list[str | Path], stride: int = 1,
            dense_within: float | None = None) -> Pairs:
    states, guards, u_gs, episodes = [], [], [], []
    episode_id = 0
    for data_dir in data_dirs:
        files = sorted(Path(data_dir).glob("episodes_*.jsonl"))
        if not files:
            raise FileNotFoundError(f"no episodes_*.jsonl under {data_dir}")
        for path in files:
            with open(path) as fh:
                for line in fh:
                    ep = json.loads(line)
                    steps = ep["steps"]
                    idx = _kept_steps(steps, stride, dense_within)
                    if not idx:
                        continue
                    states.append(np.asarray(
                        [steps[i]["x_b"] + steps[i]["x_l"] + steps[i]["x_g"]
                         for i in idx]) / STATE_SCALE)
                    u_gs.append(np.asarray([steps[i + 1]["u_g"] for i in idx]) / U_SCALE)
                    guards.append(np.asarray(
                        [GUARD_POLICIES.index(steps[i + 1].get("guard_policy")
                                              or ep["guard_policy"])
                         for i in idx]))
                    episodes.append(np.full(len(idx), episode_id, dtype=np.int32))
                    episode_id += 1
    g = np.concatenate(guards)
    onehots = np.zeros((len(g), N_GUARDS), dtype=np.float32)
    onehots[np.arange(len(g)), g] = 1.0
    return Pairs(np.concatenate(states).astype(np.float32), onehots,
                 np.concatenate(u_gs).astype(np.float32), np.concatenate(episodes))


def concat(parts: list[Pairs]) -> Pairs:
    episodes, offset = [], 0
    for p in parts:
        episodes.append(p.episode + offset)
        offset += int(p.episode.max()) + 1 if len(p) else 0
    return Pairs(np.concatenate([p.states for p in parts]),
                 np.concatenate([p.onehots for p in parts]),
                 np.concatenate([p.u_g for p in parts]),
                 np.concatenate(episodes).astype(np.int32))


def load(path: str | Path, **convert_kwargs) -> Pairs:
    if str(path).endswith(".npz"):
        return Pairs.load(path)
    return convert([path], **convert_kwargs)


def split_by_episode(pairs: Pairs, val_frac: float, rng: np.random.Generator):
    ids = np.unique(pairs.episode)
    rng.shuffle(ids)
    val_ids = ids[: max(1, int(len(ids) * val_frac))]
    is_val = np.isin(pairs.episode, val_ids)
    return pairs.subset(~is_val), pairs.subset(is_val)


def inter_craft_ranges(states: np.ndarray) -> dict[str, np.ndarray]:
    r = states[:, :STATE_DIM].reshape(-1, 3, 6)[:, :, :3] * POS_SCALE
    return {"bl": np.linalg.norm(r[:, 0] - r[:, 1], axis=1),
            "gb": np.linalg.norm(r[:, 2] - r[:, 0], axis=1),
            "gl": np.linalg.norm(r[:, 2] - r[:, 1], axis=1)}


def range_balance_weights(pairs: Pairs, alpha: float, bins: int = 24) -> np.ndarray:
    d = inter_craft_ranges(pairs.states)
    edges = np.linspace(0.0, 4.5, bins + 1)[1:-1]
    cell = (np.digitize(np.log10(1.0 + d["bl"]), edges) * bins
            + np.digitize(np.log10(1.0 + d["gb"]), edges))
    key = pairs.onehots.argmax(1) * bins * bins + cell
    _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    w = counts[inverse].astype(np.float64) ** -alpha
    return w / w.sum()
