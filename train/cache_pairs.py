"""Convert episode JSONL to the `.npz` pair cache `train_guard.load_pairs` reads.

Streams one episode at a time, so a corpus too large for `load_pairs` to hold
as Python lists still converts. `--stride` keeps every n-th pair of each
episode: consecutive steps are 0.2 s apart and nearly identical, so a corpus
of many thinned episodes covers far more of the state space than the same
number of pairs from a few dense ones.

    python cache_pairs.py --data ../data_wide10k --out wide10k.npz
    python cache_pairs.py --data ../big --out big.npz --stride 10

`--dense-within R` exempts close-range steps from the thinning: every pair
with the Bandit inside R metres of Lady or of the Guard is kept. A rollout
spends about 1% of its steps in the tens of metres where the switching guards
change law, and thinning that shell by the same factor as the 10 km approach
leaves almost nothing of it.

    python cache_pairs.py --data ../big --out big.npz --stride 10 --dense-within 100
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dataset import GUARD_POLICIES, U_SCALE, _state_scale


def _keep(steps: list, stride: int, dense_within: float | None) -> list[int]:
    n = len(steps) - 1
    if dense_within is None or stride == 1:
        return list(range(0, n, stride))
    x_b = np.asarray([s["x_b"][:3] for s in steps[:n]])
    x_l = np.asarray([s["x_l"][:3] for s in steps[:n]])
    x_g = np.asarray([s["x_g"][:3] for s in steps[:n]])
    close = np.minimum(np.linalg.norm(x_b - x_l, axis=1),
                       np.linalg.norm(x_g - x_b, axis=1)) < dense_within
    close[::stride] = True
    return np.flatnonzero(close).tolist()


def convert(data_dirs: list[str], stride: int = 1,
            dense_within: float | None = None):
    scale = _state_scale()
    states, guards, u_gs, eps = [], [], [], []
    for data_dir in data_dirs:
        files = sorted(Path(data_dir).glob("episodes_*.jsonl"))
        if not files:
            raise FileNotFoundError(f"no episodes_*.jsonl under {data_dir}")
        for fpath in files:
            with open(fpath) as fh:
                for line in fh:
                    ep = json.loads(line)
                    steps = ep["steps"]
                    idx = _keep(steps, stride, dense_within)
                    if not idx:
                        continue
                    states.append(np.asarray(
                        [steps[i]["x_b"] + steps[i]["x_l"] + steps[i]["x_g"]
                         for i in idx]) / scale)
                    u_gs.append(np.asarray(
                        [steps[i + 1]["u_g"] for i in idx]) / U_SCALE)
                    guards.append(np.asarray(
                        [GUARD_POLICIES.index(steps[i + 1].get("guard_policy")
                                              or ep["guard_policy"])
                         for i in idx]))
                    key = f"{ep['guard_policy']}:{fpath.name}:{ep['seed']}"
                    eps.append(np.full(len(idx), key))
    g = np.concatenate(guards)
    onehots = np.zeros((len(g), len(GUARD_POLICIES)), dtype=np.float32)
    onehots[np.arange(len(g)), g] = 1.0
    return (np.concatenate(states).astype(np.float32), onehots,
            np.concatenate(u_gs).astype(np.float32), np.concatenate(eps))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--dense-within", type=float, default=None, metavar="R",
                    help="keep every pair with the Bandit inside R metres of "
                         "Lady or the Guard, regardless of --stride")
    args = ap.parse_args()

    s, o, u, e = convert(args.data, args.stride, args.dense_within)
    np.savez(args.out, states=s, onehots=o, u_gs=u, eps=e)
    print(f"{args.out}: {len(s)} pairs from {len(np.unique(e))} episodes")


if __name__ == "__main__":
    main()
