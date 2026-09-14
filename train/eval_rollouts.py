"""k-step open-loop rollout error for the trained world model.

Reports position RMSE (meters, all three craft) at k ∈ {1, 5, 25, 100},
grouped by guard policy. Task-level evaluation (MPC/CEM capture rate over
the learned model vs the true simulator) comes later.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from dataset import GUARD_POLICIES, POS_SCALE, U_SCALE, _state_scale
from model import DeltaMLP

KS = [1, 5, 25, 100]
POS_IDX = np.array([0, 1, 2, 6, 7, 8, 12, 13, 14])  # position dims of all craft


def load_episodes(data_dir: str | Path):
    for f in sorted(Path(data_dir).glob("episodes_*.jsonl")):
        with open(f) as fh:
            for line in fh:
                yield json.loads(line)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--ckpt", default="train/checkpoints/v0.pt")
    ap.add_argument("--max-episodes", type=int, default=50)
    args = ap.parse_args()

    model = DeltaMLP()
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()

    scale = _state_scale()
    errs: dict[tuple[str, int], list[float]] = defaultdict(list)
    counts: dict[str, int] = defaultdict(int)

    for ep in load_episodes(args.data):
        g = ep["guard_policy"]
        if counts[g] >= args.max_episodes:
            continue
        counts[g] += 1
        steps = ep["steps"]
        states = np.array(
            [np.concatenate([s["x_b"], s["x_l"], s["x_g"]]) for s in steps]
        )
        actions = np.array([s["u_b"] for s in steps[1:]])  # action producing step i+1
        onehot = np.zeros((1, len(GUARD_POLICIES)), dtype=np.float32)
        onehot[0, GUARD_POLICIES.index(g)] = 1.0

        for k in KS:
            if len(states) <= k:
                continue
            n_starts = min(20, len(states) - k)
            starts = np.linspace(0, len(states) - k - 1, n_starts).astype(int)
            for t0 in starts:
                s = torch.as_tensor(states[t0] / scale, dtype=torch.float32)[None]
                u_seq = torch.as_tensor(
                    actions[t0 : t0 + k] / U_SCALE, dtype=torch.float32
                )[:, None, :]
                pred = model.rollout(s, u_seq, torch.as_tensor(onehot))[-1, 0].numpy()
                pred_m = pred * scale
                true_m = states[t0 + k]
                rmse = np.sqrt(np.mean((pred_m[POS_IDX] - true_m[POS_IDX]) ** 2))
                errs[(g, k)].append(rmse)

    print(f"{'guard':<15}" + "".join(f"k={k:<10}" for k in KS) + " (position RMSE, m)")
    for g in GUARD_POLICIES:
        row = f"{g:<15}"
        for k in KS:
            e = errs.get((g, k))
            row += f"{np.mean(e):<12.3f}" if e else f"{'—':<12}"
        print(row)


if __name__ == "__main__":
    main()
