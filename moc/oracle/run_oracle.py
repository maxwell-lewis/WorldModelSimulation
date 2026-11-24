"""
Run the CMA-ES oracle: an uninformed compute-heavy search over controller
configs to find the best-achievable score per scenario.

  - Operates on the shared evaluate() / BOUNDS / SCENARIOS in oracle/evaluate.py
  - CMA-ES via the `cma` package, IPOP-style restarts (population doubles each
    restart) up to --restarts; total simulations bounded by --budget.
  - Search runs in normalized [0,1]^d latent space; physical configs are
    decoded by config_from_vector (handles log / linear / integer scales).
  - Lady is static and impulses are off (via evaluate.py), so every evaluate()
    call is deterministic; we still do a self-check before optimizing.
  - Logs the FULL trace per scenario: every evaluation with its config, raw
    score, optimizer-objective, d_BL_min, d_BG_min, feasible, and best-so-far.
  - Writes per-scenario JSON + a top-level summary.json + prints a report.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import cma

from oracle.evaluate import (
    BOUNDS,
    SCENARIOS,
    PARAM_NAMES,
    evaluate,
    is_capture,
    config_from_vector,
    default_config,
    vector_from_config,
)


HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE.parent / "oracle_results"


# -----------------------------------------------------------------------------
# Determinism self-check.
# -----------------------------------------------------------------------------
def determinism_check(scenario_name: str, objective: str) -> None:
    """Run the default config twice; abort if raw_score differs."""
    cfg = default_config()
    r1 = evaluate(cfg, scenario_name, objective=objective)
    r2 = evaluate(cfg, scenario_name, objective=objective)
    if r1["raw_score"] != r2["raw_score"]:
        raise RuntimeError(
            f"Determinism check FAILED on scenario {scenario_name!r}: "
            f"raw_score {r1['raw_score']} != {r2['raw_score']}"
        )
    print(f"  [determinism] {scenario_name}: raw_score={r1['raw_score']:.6f} "
          f"(identical on two runs)")


# -----------------------------------------------------------------------------
# Per-scenario CMA-ES with IPOP restarts.
# -----------------------------------------------------------------------------
def run_cma_on_scenario(scenario_name: str,
                        budget: int,
                        objective: str,
                        n_restarts: int = 3,
                        sigma0: float = 0.25,
                        random_seed: int = 0,
                        verbose: bool = False) -> dict[str, Any]:
    """
    Run CMA-ES (IPOP) on a single scenario.

    Returns a dict with the full evaluation trace plus the best config/metrics.
    """
    d = len(PARAM_NAMES)
    rng = np.random.default_rng(random_seed)

    trace: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    def objective_fn(u: np.ndarray) -> float:
        """Wrap evaluate() so each CMA call appends a trace row."""
        nonlocal best
        cfg = config_from_vector(u)
        res = evaluate(cfg, scenario_name, objective=objective)
        idx = len(trace)
        prev_best = best["score"] if best is not None else math.inf
        if res["score"] < prev_best:
            best = {"eval_index": idx, "config": cfg, **res}
            best_so_far = res["score"]
        else:
            best_so_far = prev_best
        trace.append({
            "eval_index": idx,
            "config": cfg,
            "score": res["score"],
            "raw_score": res["raw_score"],
            "d_BL_min": res["d_BL_min"],
            "d_BG_min": res["d_BG_min"],
            "feasible": res["feasible"],
            "best_so_far_score": float(best_so_far),
        })
        return res["score"]

    # Warm-start the very first run from the search-space midpoint (in latent
    # u space — corresponds to physical defaults() midpoint).  Subsequent
    # restarts re-sample a fresh x0 randomly in [0,1]^d.
    base_popsize = 4 + int(3 * math.log(d))   # CMA default heuristic
    inc_popsize = 2                            # IPOP doubling factor

    used_budget = 0
    restart = 0
    while used_budget < budget and restart <= n_restarts:
        popsize = base_popsize * (inc_popsize ** restart)
        remaining = budget - used_budget
        if remaining < popsize:
            # not enough budget for a full generation -- stop
            break

        if restart == 0:
            x0 = vector_from_config(default_config())
        else:
            x0 = rng.uniform(0.0, 1.0, size=d)

        opts = {
            "bounds": [[0.0] * d, [1.0] * d],
            "popsize": popsize,
            "maxfevals": remaining,
            "verbose": -9 if not verbose else 1,
            "seed": int(rng.integers(1, 2**31 - 1)),
            "tolx": 1e-7,
            "tolfun": 1e-8,
        }
        es = cma.CMAEvolutionStrategy(list(x0), sigma0, opts)
        evals_before = len(trace)
        while not es.stop() and (len(trace) - evals_before) < remaining:
            xs = es.ask()
            need = remaining - (len(trace) - evals_before)
            if len(xs) > need:
                xs = xs[:need]
            fs = [objective_fn(np.asarray(x)) for x in xs]
            try:
                es.tell(xs, fs)
            except Exception:
                # Population truncated below CMA's min: bail this restart.
                break
        used_budget = len(trace)
        restart += 1

    # Self-efficiency stats (WARM-STARTED — first restart x0 = default config).
    #
    # These are informational only; they are NOT directly comparable to BO's
    # sims-to-target because BO uses an uninformed random initial design.
    # The headline efficiency comparison lives on bo_results/, not here.
    #
    # The previous "evals_to_within_5pct_of_best" metric was computed on the
    # constrained-objective score directly.  That score is in the 1e5+
    # penalty regime for infeasible configs, so when the optimizer never
    # reaches feasibility (or "final best" itself sits in the penalty
    # regime), every infeasible eval trivially clears `final_best * 1.05`,
    # giving a falsely instantaneous "convergence".  We now compute the
    # stat over the cumulative best FEASIBLE d_BL_min instead, which is
    # well-defined regardless of objective mode.
    self_eff = _compute_self_efficiency(trace, tol_pct=0.05)

    return {
        "scenario": scenario_name,
        "objective": objective,
        "budget": budget,
        "n_restarts_used": restart,
        "n_evals": len(trace),
        "best": best,
        "self_efficiency_warm_started": self_eff,
        "trace": trace,
    }


def _compute_self_efficiency(trace: list[dict[str, Any]],
                             tol_pct: float = 0.05) -> dict[str, Any]:
    """
    Capture-based self-efficiency stats, computed from a trace.

    A *capture* is ``is_capture(d_BL_min, d_BG_min)``: the run reached the
    Lady (simulate() stops at d_BL < 1 m) with d_BG_min >= 80 m. Below 1 m the
    d_BL_min value is only the landing point of the last 0.2 s step, so no
    stat here ranks by it. Among captures the remaining quality axis is Guard
    clearance, d_BG_min (higher is better).

    Returns (``sims_*`` are 1-based simulation counts):
      evals_to_first_feasible        0-based index of the first d_BG >= 80 eval
      n_captures                     number of capturing evals
      sims_to_first_capture          first capturing sim; None if none
      best_capture_d_BG_min          max d_BG_min over capturing evals
      sims_to_within_pct_of_best_capture_d_BG
                                     first capturing sim with d_BG_min >=
                                     (1 - tol_pct) * best_capture_d_BG_min
      tol_pct

    All are *warm-started*: the first CMA restart's x0 is the default-config
    midpoint. BO provides the uninformed sample-efficiency baseline.
    """
    evals_to_first_feasible = next(
        (r["eval_index"] for r in trace if r.get("feasible")), None)
    caps = [(i + 1, float(r["d_BG_min"])) for i, r in enumerate(trace)
            if is_capture(r["d_BL_min"], r["d_BG_min"])]
    out: dict[str, Any] = {
        "evals_to_first_feasible": evals_to_first_feasible,
        "n_captures": len(caps),
        "sims_to_first_capture": caps[0][0] if caps else None,
        "best_capture_d_BG_min": max(d for _, d in caps) if caps else None,
        "sims_to_within_pct_of_best_capture_d_BG": None,
        "tol_pct": tol_pct,
        "note": (
            "WARM-STARTED self-efficiency: oracle's first CMA restart uses "
            "the default-config midpoint as x0. Not directly comparable to "
            "BO sims-to-capture (BO uses an uninformed random initial design)."
        ),
    }
    if caps:
        thr = (1.0 - tol_pct) * out["best_capture_d_BG_min"]
        out["sims_to_within_pct_of_best_capture_d_BG"] = next(
            n for n, d in caps if d >= thr)
    return out


# -----------------------------------------------------------------------------
# Reporting + saving.
# -----------------------------------------------------------------------------
def save_scenario_result(result: dict[str, Any], out_dir: Path) -> Path:
    """Write one scenario's result dict to ``out_dir/<scenario>.json``; return the path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result['scenario']}.json"
    path.write_text(json.dumps(result, indent=2, default=str))
    return path


def print_report(results: list[dict[str, Any]]) -> None:
    """Print the per-scenario oracle summary table to stdout."""
    print()
    print("=" * 96)
    print("ORACLE REPORT")
    print("Self-efficiency columns are WARM-STARTED (first CMA x0 = default")
    print("config) and not directly comparable to BO sims-to-target.")
    print("=" * 96)
    hdr = (f"{'scenario':<22} {'raw_score':>11} {'d_BL':>7} {'d_BG':>7} "
           f"{'feas':>5} {'1stCap*':>8} {'nCap':>5} {'capBG':>7} {'5%BG*':>6} {'n_evals':>8}")
    print(hdr)
    print("(* = warm-started)")
    print("-" * 96)
    for r in results:
        b = r["best"] or {}
        se = r.get("self_efficiency_warm_started", {}) or {}
        print(
            f"{r['scenario']:<22} "
            f"{b.get('raw_score', float('nan')):>11.2f} "
            f"{b.get('d_BL_min', float('nan')):>7.2f} "
            f"{b.get('d_BG_min', float('nan')):>7.2f} "
            f"{str(bool(b.get('feasible', False))):>5} "
            f"{str(se.get('sims_to_first_capture')):>8} "
            f"{str(se.get('n_captures')):>5} "
            f"{(se.get('best_capture_d_BG_min') or float('nan')):>7.2f} "
            f"{str(se.get('sims_to_within_pct_of_best_capture_d_BG')):>6} "
            f"{r['n_evals']:>8}"
        )
    print("=" * 96)


# -----------------------------------------------------------------------------
# CLI.
# -----------------------------------------------------------------------------
def main():
    """CLI: run the CMA-ES oracle over the requested scenarios and write results."""
    ap = argparse.ArgumentParser(
        description="Run CMA-ES oracle on LBG controller-config space."
    )
    ap.add_argument("--budget", type=int, default=2000,
                    help="Max simulator evaluations per scenario (default 2000).")
    ap.add_argument("--objective", choices=["constrained", "soft"],
                    default="constrained",
                    help="Optimizer objective (default constrained: feasibility-first).")
    ap.add_argument("--scenario", default="all",
                    help="Scenario name or 'all' (default all).")
    ap.add_argument("--restarts", type=int, default=3,
                    help="Number of CMA IPOP restarts (default 3).")
    ap.add_argument("--sigma0", type=float, default=0.25,
                    help="Initial CMA step size in [0,1] latent box (default 0.25).")
    ap.add_argument("--seed", type=int, default=0,
                    help="RNG seed for CMA restart x0s & internal CMA seed (default 0).")
    ap.add_argument("--out", default=str(RESULTS_DIR),
                    help=f"Output directory (default {RESULTS_DIR}).")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.scenario == "all":
        names = list(SCENARIOS.keys())
    else:
        if args.scenario not in SCENARIOS:
            raise SystemExit(f"Unknown scenario {args.scenario!r}; "
                             f"choices: {list(SCENARIOS) + ['all']}")
        names = [args.scenario]

    print(f"[oracle] scenarios = {names}")
    print(f"[oracle] budget    = {args.budget}  objective = {args.objective}  "
          f"restarts = {args.restarts}")

    # Determinism self-check on the first scenario:
    print("[oracle] determinism self-check ...")
    determinism_check(names[0], args.objective)

    results: list[dict[str, Any]] = []
    for name in names:
        print(f"\n[oracle] running scenario {name!r} ...")
        t0 = time.time()
        res = run_cma_on_scenario(
            scenario_name=name,
            budget=args.budget,
            objective=args.objective,
            n_restarts=args.restarts,
            sigma0=args.sigma0,
            random_seed=args.seed,
            verbose=args.verbose,
        )
        res["elapsed_s"] = time.time() - t0
        path = save_scenario_result(res, out_dir)
        print(f"  -> {res['n_evals']} evals, "
              f"best raw_score={res['best']['raw_score']:.3f}, "
              f"d_BL_min={res['best']['d_BL_min']:.2f}, "
              f"d_BG_min={res['best']['d_BG_min']:.2f}, "
              f"feasible={res['best']['feasible']}, "
              f"{res['elapsed_s']:.1f}s, saved to {path}")
        results.append(res)

    # Build a summary index (no traces — those live in per-scenario files).
    summary = {
        "_warning": (
            "Oracle self-efficiency stats are WARM-STARTED: the first CMA "
            "restart's x0 is the default-config midpoint. Do NOT use them as "
            "an uninformed-search baseline against the agent. The oracle is "
            "the TARGET-SETTER for the efficiency comparison; BO "
            "(bo_results/) provides the uninformed-baseline numbers."
        ),
        "objective": args.objective,
        "budget": args.budget,
        "restarts": args.restarts,
        "scenarios": {
            r["scenario"]: {
                "best_raw_score": r["best"]["raw_score"],
                "best_score": r["best"]["score"],
                "best_d_BL_min": r["best"]["d_BL_min"],
                "best_d_BG_min": r["best"]["d_BG_min"],
                "best_feasible": r["best"]["feasible"],
                "best_config": r["best"]["config"],
                "n_evals": r["n_evals"],
                "self_efficiency_warm_started": r.get(
                    "self_efficiency_warm_started"
                ),
                "best_capture_d_BG_min": (r.get("self_efficiency_warm_started")
                                          or {}).get("best_capture_d_BG_min"),
                "elapsed_s": r["elapsed_s"],
            }
            for r in results
        },
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\n[oracle] wrote summary -> {summary_path}")
    print_report(results)


if __name__ == "__main__":
    main()
