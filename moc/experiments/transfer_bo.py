"""
BO baselines for the transfer experiment: COLD and WARM-started.

Both use the SAME evaluate(), BOUNDS, constrained objective, and budget as the
original study. The headline metric is sims-to-FEASIBLE at the agent's fixed
definition (d_BG >= 80 m AND d_BL <= 5 m) — computed directly from the trace, NOT
an oracle-relative target (this experiment uses no oracle).

  - COLD : standard uninformed BO (12 random init, then GP/EI), budget 300.
  - WARM : seeded with the TRAINING scenarios' best configs (the agent-banked
           winning_configs) as initial design points. To keep the budget
           STRUCTURE identical and the control STRONG, warm uses a 12-point
           initial design too: the K train configs + (12-K) random points, then
           GP/EI for the remainder. The ONLY difference from cold is that K of the
           initial points are the past good configs instead of random — i.e.
           "naive reuse of past configs", the non-LLM amortization control.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from skopt import gp_minimize

from oracle.evaluate import PARAM_NAMES, BOUNDS, evaluate
from bo.run_bo import make_skopt_space, _coerce_config, run_bo_once

D_BG_FEASIBLE = 80.0
D_BL_GOAL = 5.0


def _config_to_x(cfg: dict) -> list:
    """Order a config dict into the skopt dimension list (PARAM_NAMES order),
    coercing Kkoz to int so it matches the Integer dimension."""
    x = []
    for name in PARAM_NAMES:
        v = cfg[name]
        _, _, scale = BOUNDS[name]
        x.append(int(round(v)) if scale == "integer" else float(v))
    return x


def sims_to_feasible(trace: list[dict]) -> int | None:
    """First eval (1-based) with d_BG_min >= 80 AND d_BL_min <= 5. None if never."""
    for row in trace:
        if row["d_BG_min"] >= D_BG_FEASIBLE and row["d_BL_min"] <= D_BL_GOAL:
            return int(row["eval_index"]) + 1   # 1-based, comparable to agent sims
    return None


def best_dbl_at_budget(trace: list[dict], budget: int) -> float | None:
    """Best (lowest) d_BL_min among the first ``budget`` evals that respect the
    keep-out (d_BG_min >= 80). None if no keep-out-safe eval in budget. This is
    the matched-budget headline metric: unlike binary sims-to-feasible@cap it
    is comparable across methods with different budgets."""
    safe = [r["d_BL_min"] for r in trace[:budget] if r["d_BG_min"] >= D_BG_FEASIBLE]
    return float(min(safe)) if safe else None


def run_bo_once_warm(scenario_name: str,
                     budget: int,
                     x0_configs: list[dict],
                     opt_seed: int,
                     n_total_initial: int = 12,
                     objective: str = "constrained") -> list[dict[str, Any]]:
    """One WARM BO run: x0 = train configs, padded to ``n_total_initial`` with
    random points, then GP/EI. Returns the full eval trace (oracle schema)."""
    space = make_skopt_space()
    x0 = [_config_to_x(c) for c in x0_configs]
    n_random = max(1, n_total_initial - len(x0))   # skopt needs >= 1 random

    trace: list[dict[str, Any]] = []

    def objective_fn(x: list) -> float:
        cfg = _coerce_config(x)
        res = evaluate(cfg, scenario_name, objective=objective)
        idx = len(trace)
        prev_best = trace[-1]["best_so_far_score"] if trace else math.inf
        bsf = float(min(prev_best, res["score"]))
        trace.append({
            "eval_index": idx,
            "config": cfg,
            "score": float(res["score"]),
            "raw_score": float(res["raw_score"]),
            "d_BL_min": float(res["d_BL_min"]),
            "d_BG_min": float(res["d_BG_min"]),
            "feasible": bool(res["feasible"]),
            "best_so_far_score": bsf,
        })
        return float(res["score"])

    _ = gp_minimize(
        func=objective_fn,
        dimensions=space,
        n_calls=budget,
        x0=x0,                       # pre-evaluated warm-start design points
        n_initial_points=n_random,   # extra random points to fill the 12-pt design
        acq_func="EI",
        initial_point_generator="random",
        random_state=int(opt_seed),
        base_estimator="GP",
        n_jobs=1,
    )
    return trace


def run_bo_condition(scenario_name: str,
                     mode: str,
                     budget: int,
                     opt_seeds: list[int],
                     x0_configs: list[dict] | None = None,
                     verbose: bool = True) -> dict[str, Any]:
    """Run COLD or WARM BO over several optimizer seeds; aggregate sims-to-feasible.

    Returns a dict with per-seed sims_to_feasible and reach-rate, plus per-seed
    traces for streaming to disk.
    """
    assert mode in ("cold", "warm")
    per_seed: list[dict[str, Any]] = []
    for seed in opt_seeds:
        if mode == "cold":
            trace = run_bo_once(scenario_name, budget, "constrained", opt_seed=seed)
        else:
            if not x0_configs:
                raise ValueError("warm BO requires x0_configs (train best configs)")
            trace = run_bo_once_warm(scenario_name, budget, x0_configs, opt_seed=seed)
        s2f = sims_to_feasible(trace)
        best_idx = int(np.argmin([r["score"] for r in trace]))
        best = trace[best_idx]
        per_seed.append({
            "opt_seed": int(seed),
            "n_evals": len(trace),
            "sims_to_feasible": s2f,
            "best_d_BL_min": float(best["d_BL_min"]),
            "best_d_BG_min": float(best["d_BG_min"]),
            "best_dbl_at_50": best_dbl_at_budget(trace, 50),
            "trace": trace,
        })
        if verbose:
            print(f"  [bo-{mode}] {scenario_name} seed={seed}: "
                  f"sims_to_feasible={s2f} best_dBL={best['d_BL_min']:.3g} "
                  f"best_dBG={best['d_BG_min']:.3g}", flush=True)

    reached = [p["sims_to_feasible"] for p in per_seed if p["sims_to_feasible"] is not None]
    return {
        "scenario": scenario_name,
        "mode": mode,
        "budget": budget,
        "opt_seeds": list(opt_seeds),
        "per_seed": per_seed,
        "sims_to_feasible_raw": [p["sims_to_feasible"] for p in per_seed],
        "n_reached": len(reached),
        "n_total": len(per_seed),
        "median_sims_to_feasible": (float(np.median(reached)) if reached else None),
    }
