#!/usr/bin/env python
"""Pilot C BO baseline: BO over the 10 BOUNDS params + 2 relative waypoints
(6 extra dims). Same pinned-scenario semantics as study_lib's enforcement
(passive Lady, T_sim=900, seed=7, scenario ICs), same constrained objective.

  .venv/bin/python experiments/pilot_waypoints_bo.py --scenario lqdg_interposed_near \
      --opt-seeds 0 1 2 3 4 --budget 300
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from skopt import gp_minimize
from skopt.space import Real

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# NOTE: importing the module does NOT register the held-out scenarios;
# main() must call register_transfer_scenarios() explicitly.
from experiments.transfer_scenarios import register_transfer_scenarios
from oracle.evaluate import (
    SCENARIOS, BOUNDS, PARAM_NAMES, composite_score, _objective,
)
from bo.run_bo import make_skopt_space, _coerce_config
from experiments.transfer_bo import sims_to_feasible, best_dbl_at_budget
from lbg_core.simulate import Params, simulate

WP_RANGE = 400.0          # waypoint offsets (m), relative to Lady
D_BG_FEASIBLE = 80.0
OUT = ROOT / "results" / "transfer" / "runs"


def eval_with_waypoints(cfg: dict, wps: list[float], scen: dict) -> dict:
    """Mirror study_lib._make_pinned_simulate semantics exactly, plus waypoints."""
    p = Params()
    for k, v in cfg.items():
        setattr(p, k, v)
    p.guard_policy = scen["guard_policy"]
    p.guard_policy_kwargs = dict(scen.get("guard_policy_kwargs", {}))
    p.d_min = float(scen.get("d_min", 80.0))
    p.lady_static = False   # passive Lady
    p.lady_impulse_prob = 0.0
    p.seed = 7
    p.T_sim = 900.0
    p.use_CBF = True
    p.waypoints = [list(wps[:3]), list(wps[3:])]
    p.wp_radius = 10.0
    logs, _ = simulate(p,
                       B0=np.asarray(scen["B0"], float),
                       L0=np.asarray(scen["L0"], float),
                       G0=np.asarray(scen["G0"], float))
    d_BL = float(np.min(logs.d_BL))
    d_BG = float(np.min(logs.d_BG))
    raw = composite_score(d_BL, d_BG)
    obj = float(_objective(d_BL, d_BG, raw, "constrained"))
    return {"score": obj, "raw_score": raw, "d_BL_min": d_BL, "d_BG_min": d_BG,
            "feasible": bool(d_BG >= D_BG_FEASIBLE)}


def run_bo_waypoints_once(scenario_name: str, budget: int, opt_seed: int) -> list[dict]:
    scen = SCENARIOS[scenario_name]
    space = make_skopt_space() + [
        Real(-WP_RANGE, WP_RANGE, name=f"wp{i}") for i in range(6)
    ]
    trace: list[dict] = []

    def objective_fn(x: list) -> float:
        cfg = _coerce_config(x[:len(PARAM_NAMES)])
        wps = [float(v) for v in x[len(PARAM_NAMES):]]
        res = eval_with_waypoints(cfg, wps, scen)
        prev = trace[-1]["best_so_far_score"] if trace else math.inf
        trace.append({
            "eval_index": len(trace),
            "config": {**cfg, "waypoints": [wps[:3], wps[3:]]},
            **res,
            "best_so_far_score": float(min(prev, res["score"])),
        })
        return float(res["score"])

    # n_initial_points + #BO iterations == n_calls; clamp so small smoke-test
    # budgets (e.g. the 5-eval micro-run) don't exceed n_calls (mirrors
    # bo/run_bo.py's run_bo_once). No effect at the real budget=300.
    n_init = min(12, max(1, budget))
    gp_minimize(func=objective_fn, dimensions=space, n_calls=budget,
                n_initial_points=n_init, acq_func="EI",
                initial_point_generator="random",
                random_state=int(opt_seed), base_estimator="GP", n_jobs=1)
    return trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--opt-seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--budget", type=int, default=300)
    args = ap.parse_args()

    register_transfer_scenarios()

    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"{args.scenario}__bo_waypoints.json"
    done = json.loads(out_path.read_text()) if out_path.exists() else {
        "scenario": args.scenario, "mode": "waypoints", "budget": args.budget,
        "opt_seeds": [], "per_seed": [],
    }
    for seed in args.opt_seeds:
        if seed in done["opt_seeds"]:      # checkpoint: per-seed resume
            continue
        trace = run_bo_waypoints_once(args.scenario, args.budget, seed)
        best = trace[int(np.argmin([r["score"] for r in trace]))]
        done["per_seed"].append({
            "opt_seed": seed, "n_evals": len(trace),
            "sims_to_feasible": sims_to_feasible(trace),
            "best_dbl_at_50": best_dbl_at_budget(trace, 50),
            "best_d_BL_min": float(best["d_BL_min"]),
            "best_d_BG_min": float(best["d_BG_min"]),
            "trace": trace,
        })
        done["opt_seeds"].append(seed)
        out_path.write_text(json.dumps(done, indent=2))
        print(f"[bo-wp] {args.scenario} seed={seed}: "
              f"s2f={done['per_seed'][-1]['sims_to_feasible']} "
              f"dbl@50={done['per_seed'][-1]['best_dbl_at_50']}", flush=True)


if __name__ == "__main__":
    main()
