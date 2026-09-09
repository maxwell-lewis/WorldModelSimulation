"""Per-guard accuracy for any guard checkpoint, dense or MoE.

R2 is the number that matters. A negative R2 means the model predicts that
guard worse than its own mean would -- not underfitting but an actively harmful
mapping. On `data_wide10k_eval`, `checkpoints/v2_guard6.pt` scores -0.161 on
`sentinel` and -0.701 on `zem_dg`.

Usage:
    python eval_guard_accuracy.py --ckpt checkpoints/v2_guard6.pt \
        --data ../data_wide10k_eval
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from dataset import GUARD_POLICIES
from load_guard_net import load_guard_net
from train_guard import load_pairs


def evaluate(ckpt: str, data: str, batch: int = 65536) -> dict:
    net = load_guard_net(ckpt)
    states, onehots, u_gs, _ = load_pairs(data)
    preds = np.empty_like(u_gs)
    with torch.no_grad():
        for i in range(0, len(states), batch):
            sl = slice(i, i + batch)
            preds[sl] = net(
                torch.as_tensor(states[sl]), torch.as_tensor(onehots[sl])
            ).numpy()
    return score(preds, u_gs, onehots)


def score(preds: np.ndarray, u_gs: np.ndarray, onehots: np.ndarray) -> dict:
    """Per-guard n / saturation / RMS / R2 from predictions and targets.

    R2 here pools SS_res and SS_tot across the three acceleration axes
    jointly (`1 - sum(err**2) / sum((y - y.mean(0))**2)` over the whole
    (n, 3) block). That is NOT `sklearn.metrics.r2_score`, which averages a
    separate R2 per axis; the two differ materially on this data (`lqdg`
    baseline: 0.225 pooled vs 0.067 per-axis-mean). Every figure published
    for this project uses the pooled convention on both sides of each
    comparison.
    """
    err = preds - u_gs
    guard = onehots.argmax(1)
    sat = (np.abs(u_gs) > 0.999).any(1)

    rows = {}
    for i, name in enumerate(GUARD_POLICIES):
        m = guard == i
        if not m.any():
            continue
        ss = ((u_gs[m] - u_gs[m].mean(0)) ** 2).sum()
        rows[name] = {
            "n": int(m.sum()),
            "sat": float(sat[m].mean()),
            "rms": float(np.sqrt((err[m] ** 2).mean())),
            "r2": float(1.0 - (err[m] ** 2).sum() / ss),
        }
    rows["ALL"] = {
        "n": int(len(guard)),
        "sat": float(sat.mean()),
        "rms": float(np.sqrt((err ** 2).mean())),
        "r2": float("nan"),
    }
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/v2_guard6.pt")
    ap.add_argument("--data", default="../data_wide10k_eval")
    args = ap.parse_args()

    rows = evaluate(args.ckpt, args.data)
    print(f"{args.ckpt} on {args.data}\n")
    print(f"{'guard':16s} {'n':>9s} {'sat%':>6s} {'RMS %u_max':>11s} {'R2':>8s}")
    for name, r in rows.items():
        r2 = "" if name == "ALL" else f"{r['r2']:8.3f}"
        print(f"{name:16s} {r['n']:9d} {100*r['sat']:5.1f}% "
              f"{100*r['rms']:10.1f}% {r2:>8s}")
    bad = [n for n, r in rows.items() if n != "ALL" and r["r2"] < 0]
    print(f"\nnegative R2: {bad if bad else 'none'}")


if __name__ == "__main__":
    main()
