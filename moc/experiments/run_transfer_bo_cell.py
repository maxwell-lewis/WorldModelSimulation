#!/usr/bin/env python
"""
Run ONE BO cell (a single scenario × {cold|warm}) of the 2C transfer experiment
and stream it to results/transfer/runs/<scen>__bo_<mode>.json.

Split out from run_transfer_experiment.py so the four free, simulator-only BO
cells (near/far × cold/warm) can run as parallel background jobs while the paid
agent conditions wait on the DeepSeek top-up. Uses the SAME run_bo_condition,
evaluate(), BOUNDS, budget and feasibility definition as the bundled runner, so
the output files are drop-in for analyze_transfer.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from oracle.evaluate import BOUNDS
from experiments.transfer_scenarios import register_transfer_scenarios
from experiments.transfer_bo import run_bo_condition


def clamp_to_bounds(cfg: dict) -> tuple[dict, list[str]]:
    """Project a config into the BOUNDS box (skopt rejects x0 outside the space).

    The agent's banked winning configs can exceed the shared search box (notably
    wL_vel, which the skill advertises as <=100 but never enforces). Warm-start BO
    can only reuse configs it can REPRESENT, so we clamp each param into [lo, hi].
    Returns (clamped_config, notes) where notes records every clamp for the report
    caveat (the search-space asymmetry: BO cannot reach the agent's out-of-box
    tactic, so warm-start is a deliberately conservative 'naive reuse' control)."""
    out: dict = {}
    notes: list[str] = []
    for name, v in cfg.items():
        lo, hi, scale = BOUNDS[name]
        cv = max(lo, min(hi, v))
        if scale == "integer":
            cv = int(round(cv))
        if cv != v:
            notes.append(f"{name}: {v} -> {cv} (bounds {lo}..{hi})")
        out[name] = cv
    return out, notes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--mode", choices=["cold", "warm"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--budget", type=int, default=300)
    ap.add_argument("--train-configs",
                    default=str(ROOT / "results" / "transfer" / "train_best_configs.json"))
    ap.add_argument("--out", default=str(ROOT / "results" / "transfer" / "runs"))
    args = ap.parse_args()

    register_transfer_scenarios()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    x0_configs = None
    clamp_notes: dict[str, list[str]] = {}
    if args.mode == "warm":
        raw = json.loads(Path(args.train_configs).read_text())
        x0_configs = []
        for scen, cfg in raw.items():
            clamped, notes = clamp_to_bounds(cfg)
            x0_configs.append(clamped)
            if notes:
                clamp_notes[scen] = notes
        if clamp_notes:
            print(f"[bo-cell] warm seeds clamped to BOUNDS: {clamp_notes}", flush=True)

    print(f"[bo-cell] {args.scenario} mode={args.mode} seeds={args.seeds} "
          f"budget={args.budget} x0={'-' if x0_configs is None else len(x0_configs)}",
          flush=True)
    result = run_bo_condition(args.scenario, args.mode, args.budget, args.seeds,
                              x0_configs=x0_configs, verbose=True)
    if args.mode == "warm":
        result["warm_seed_clamp_notes"] = clamp_notes
    path = out_dir / f"{args.scenario}__bo_{args.mode}.json"
    path.write_text(json.dumps(result, indent=2, default=str))
    print(f"[bo-cell] done. median_sims_to_feasible={result['median_sims_to_feasible']} "
          f"reach={result['n_reached']}/{result['n_total']}. wrote {path}", flush=True)


if __name__ == "__main__":
    main()
