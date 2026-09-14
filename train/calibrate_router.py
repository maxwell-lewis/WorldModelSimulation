"""Measure each expert's residual sigma on held-out fixed-guard episodes.

sigma is not a tuning knob. The residual `‖u_G − û_g^i‖` contains the world
model's own approximation error as well as wrong-guard error, so a guessed
sigma makes the posterior overconfident -- and an overconfident posterior is
precisely the failure the router exists to remove: the planner reads a
converged belief and commits, on evidence that was never there.

Run against fixed-guard data, never switching data: the point is to measure
how well expert i predicts guard i when guard i really is the one acting.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dataset import GUARD_POLICIES
from router import ExpertBank


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_router_fixed",
                    help="directory of episodes_*.jsonl from a NON-switching run")
    ap.add_argument("--ckpt", default="checkpoints/v2_guard6.pt")
    ap.add_argument("--out", default="checkpoints/router_sigma6.json")
    ap.add_argument("--max-episodes-per-guard", type=int, default=20)
    args = ap.parse_args()

    bank = ExpertBank(args.ckpt)
    sq = {g: [] for g in GUARD_POLICIES}
    counts = {g: 0 for g in GUARD_POLICIES}

    for fpath in sorted(Path(args.data).glob("episodes_*.jsonl")):
        with open(fpath) as fh:
            for line in fh:
                ep = json.loads(line)
                if ep.get("guard_switches"):
                    raise SystemExit(
                        f"{fpath} contains switching episodes; calibrate on "
                        "fixed-guard data only"
                    )
                g = ep["guard_policy"]
                if g not in sq or counts[g] >= args.max_episodes_per_guard:
                    continue
                counts[g] += 1
                idx = GUARD_POLICIES.index(g)
                steps = ep["steps"]
                for i in range(len(steps) - 1):
                    s = steps[i]
                    state = np.concatenate([s["x_b"], s["x_l"], s["x_g"]])
                    pred = bank.predict(state)[idx]
                    r = np.asarray(steps[i + 1]["u_g"]) - pred
                    sq[g].append(float(r @ r))

    table = {}
    for g in GUARD_POLICIES:
        if not sq[g]:
            raise SystemExit(f"no samples for guard {g!r} under {args.data}")
        # Three degrees of freedom per residual, so the per-axis sigma is
        # sqrt(mean(‖r‖²)/3).
        table[g] = float(np.sqrt(np.mean(sq[g]) / 3.0))
        print(f"{g:16s} sigma = {table[g]:.6g} m/s^2  ({len(sq[g])} samples)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(table, fh, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
