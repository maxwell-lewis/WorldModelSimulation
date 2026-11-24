#!/usr/bin/env python
"""
Targeted GATE2 re-screen for a single TEST scenario over EXTRA BO seeds.

The 1-seed 2B screen flagged near/mid as TOO_HARD (BO seed 0 never reached
feasibility). The full 2C uses 5 BO seeds, so a borderline tier may be
solvable-but-unlucky rather than truly too-hard. This script runs the remaining
BO seeds for ONE scenario, EARLY-STOPPING the moment a seed reaches feasibility
(d_BG >= 80 AND d_BL <= 5), and writes a per-scenario result that
merge_rescreen.py folds back into novelty_screen.json.

Only GATE2 is re-run here; GATE1 (no train config solves out-of-box) was already
established in the original screen and does not depend on the BO seed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bo.run_bo import run_bo_once
from experiments.transfer_bo import sims_to_feasible
from experiments.transfer_scenarios import register_transfer_scenarios


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    register_transfer_scenarios()
    out = Path(args.out or (ROOT / "results" / "transfer" / f"_rescreen_{args.scenario}.json"))

    per_seed = []
    passed = False
    first_feasible_seed = None
    first_sims = None
    for seed in args.seeds:
        trace = run_bo_once(args.scenario, args.budget, "constrained", opt_seed=seed)
        s2f = sims_to_feasible(trace)
        best = min(trace, key=lambda r: r["score"])
        rec = {
            "opt_seed": seed,
            "sims_to_feasible": s2f,
            "best_d_BL_min": float(best["d_BL_min"]),
            "best_d_BG_min": float(best["d_BG_min"]),
        }
        per_seed.append(rec)
        print(f"[rescreen] {args.scenario} BO seed={seed}: sims_to_feasible={s2f} "
              f"best_dBL={best['d_BL_min']:.3g} best_dBG={best['d_BG_min']:.3g}",
              flush=True)
        # Stream after every seed so progress survives an interruption.
        out.write_text(json.dumps({
            "scenario": args.scenario,
            "budget": args.budget,
            "extra_seeds_run": [r["opt_seed"] for r in per_seed],
            "per_seed": per_seed,
            "gate2_passes_on_extra_seeds": passed,
        }, indent=2))
        if s2f is not None:
            passed = True
            first_feasible_seed = seed
            first_sims = s2f
            print(f"[rescreen] {args.scenario} PASSES GATE2 on seed {seed} "
                  f"(sims_to_feasible={s2f}); early-stopping.", flush=True)
            break

    out.write_text(json.dumps({
        "scenario": args.scenario,
        "budget": args.budget,
        "extra_seeds_run": [r["opt_seed"] for r in per_seed],
        "per_seed": per_seed,
        "gate2_passes_on_extra_seeds": passed,
        "first_feasible_seed": first_feasible_seed,
        "first_feasible_sims": first_sims,
    }, indent=2))
    print(f"[rescreen] {args.scenario} done. gate2_passes_on_extra_seeds={passed}. "
          f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
