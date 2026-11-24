"""Score a GuardMoE checkpoint on held-out pairs.

    python -m guard_moe.evaluate --ckpt guard.pt --data eval.npz

Prints three reports, all with error as RMS in % of u_max:

  per guard    sample count, share of saturated targets, RMS and R2
  switches     error near each known law switch vs far from it
  by range     `sentinel` error binned by Bandit-Lady range

R2 pools the three axes: 1 - sum(err^2) / sum((y - mean y)^2) over the whole
(n, 3) block. That is not sklearn's r2_score, which averages per axis.

The switch locations below are *evaluation-only* knowledge, used to measure
where the model fails. Nothing in training or in the model uses them.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from . import data, model as model_lib

KNOWN_SWITCHES = {
    "sentinel": ("bl", (50.0,)),
    "lqdg_hybrid": ("gb", (250.0, 350.0)),
}
NEAR_M, FAR_M = 5.0, 50.0
RANGE_BINS_M = (0, 10, 25, 40, 45, 50, 55, 60, 75, 100, 200, 500, 1000, 3000, 20000)


@torch.no_grad()
def predict(net: torch.nn.Module, pairs: data.Pairs, batch: int = 65536) -> np.ndarray:
    out = np.empty_like(pairs.u_g)
    for i in range(0, len(pairs), batch):
        sl = slice(i, i + batch)
        out[sl] = net(torch.as_tensor(pairs.states[sl]),
                      torch.as_tensor(pairs.onehots[sl])).numpy()
    return out


def _rms_pct(sq_err: np.ndarray) -> float:
    return 100.0 * float(np.sqrt(sq_err.mean())) if len(sq_err) else float("nan")


def per_guard(pred: np.ndarray, pairs: data.Pairs) -> dict[str, dict]:
    err = pred - pairs.u_g
    guard = pairs.onehots.argmax(1)
    saturated = (np.abs(pairs.u_g) > 0.999).any(1)
    rows = {}
    for i, name in enumerate(data.GUARD_POLICIES):
        m = guard == i
        if not m.any():
            continue
        y = pairs.u_g[m]
        rows[name] = {"n": int(m.sum()), "sat": float(saturated[m].mean()),
                      "rms": _rms_pct(err[m] ** 2),
                      "r2": float(1.0 - (err[m] ** 2).sum() / ((y - y.mean(0)) ** 2).sum())}
    rows["ALL"] = {"n": len(guard), "sat": float(saturated.mean()),
                   "rms": _rms_pct(err ** 2), "r2": float("nan")}
    return rows


def near_switch(pred: np.ndarray, pairs: data.Pairs) -> dict[str, dict]:
    sq = ((pred - pairs.u_g) ** 2).mean(1)
    guard = pairs.onehots.argmax(1)
    ranges = data.inter_craft_ranges(pairs.states)
    rows = {}
    for name, (which, thresholds) in KNOWN_SWITCHES.items():
        m = guard == data.GUARD_POLICIES.index(name)
        if not m.any():
            continue
        dist = np.min(np.abs(ranges[which][m, None] - np.array(thresholds)), axis=1)
        near = dist < NEAR_M
        rows[name] = {"all": _rms_pct(sq[m]), "n_near": int(near.sum()),
                      "near": _rms_pct(sq[m][near]),
                      "far": _rms_pct(sq[m][dist > FAR_M])}
    return rows


def sentinel_by_range(pred: np.ndarray, pairs: data.Pairs) -> list[tuple]:
    m = pairs.onehots.argmax(1) == data.GUARD_POLICIES.index("sentinel")
    sq = ((pred[m] - pairs.u_g[m]) ** 2).mean(1)
    d = data.inter_craft_ranges(pairs.states[m])["bl"]
    rows = []
    for lo, hi in zip(RANGE_BINS_M[:-1], RANGE_BINS_M[1:]):
        k = (d >= lo) & (d < hi)
        rows.append((lo, hi, int(k.sum()), _rms_pct(sq[k])))
    return rows


def report(net: model_lib.GuardMoE, pairs: data.Pairs) -> None:
    pred = predict(net, pairs)

    print(f"{'guard':15s} {'n':>9s} {'sat':>6s} {'RMS':>7s} {'R2':>7s}")
    for name, r in per_guard(pred, pairs).items():
        r2 = "" if name == "ALL" else f"{r['r2']:7.3f}"
        print(f"{name:15s} {r['n']:9d} {100 * r['sat']:5.1f}% {r['rms']:6.1f}% {r2:>7s}")

    print(f"\nnear a law switch (< {NEAR_M:.0f} m) vs far from it (> {FAR_M:.0f} m)")
    for name, r in near_switch(pred, pairs).items():
        print(f"  {name:13s} all {r['all']:5.1f}%   near (n={r['n_near']}) "
              f"{r['near']:5.1f}%   far {r['far']:5.1f}%")

    print("\nsentinel by Bandit-Lady range")
    for lo, hi, n, rms in sentinel_by_range(pred, pairs):
        print(f"  [{lo:5d}, {hi:5d}) m  n {n:6d}  {rms:5.1f}%")

    if net.steps is not None:
        print("\nsharp learned range steps (beta > 100)")
        for label, steps in zip(("Bandit-Lady", "Guard-Bandit", "Guard-Lady"),
                                net.steps.learned_thresholds()):
            sharp = [f"{m:.0f} m (beta {b:.0f})" for m, b in steps if b > 100]
            print(f"  {label:12s} {', '.join(sharp) or '-'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help=".npz cache or JSONL directory")
    args = ap.parse_args()
    report(model_lib.load(args.ckpt), data.load(args.data))


if __name__ == "__main__":
    main()
