"""
Bayesian-Optimization baseline for the LBG controller-config search.

This is the sample-efficiency competitor the LLM agent must beat. The
*headline* claim of the paper is that the agent reaches comparable solutions
in FEWER simulations than uninformed/surrogate search. BO is the strong,
honest baseline, so configuration uses competent library defaults, not
per-scenario hand-tuning.

LIBRARY / CONFIG  (one configuration used for all scenarios)
------------------------------------------------------------
  - scikit-optimize gp_minimize
  - GP surrogate with Matern kernel (skopt default Matern, nu=5/2)
  - Expected Improvement (EI) acquisition
  - Initial design: 12 random points (default Sobol-ish design via skopt)
  - Search space: shared BOUNDS in oracle.evaluate
        log-uniform priors for the order-of-magnitude weights
        (wL_pos, wL_vel, wU, wKOZ) — matches oracle's log handling exactly
        integer dim for Kkoz (a count, not a weight)
  - Bandit budget per BO run: --budget (default 300)

OPTIMIZER-SEED HANDLING  (distinct from simulator seeds)
--------------------------------------------------------
  The simulator is deterministic in this setup (passive Lady in
  oracle/evaluate.py), so the evaluate() call has no randomness.  BO itself
  IS stochastic: its random initial design and acquisition-function
  optimization depend on a random seed.  We therefore run BO with multiple
  OPTIMIZER seeds (default 5, --opt_seeds) per scenario and report the
  efficiency curve as mean across seeds with a min/max band.  These seeds
  control BO, NOT the simulator.

TARGETS  (the core deliverable)
-------------------------------
  simulate() ends a run on the first step with d_BL < 1 m, so a d_BL_min
  below 1 m only says where the last 0.2 s step landed. Matching the oracle's
  best d_BL to 5% (the original target) was unreachable noise. Now:
      capture      = d_BL_min < 1 m  AND  d_BG_min >= 80 m   (is_capture)
      d_BG_target  = capture AND d_BG_min >= (1 - tol) * oracle best capture d_BG
  where the oracle best capture d_BG is the max d_BG_min over the oracle's
  capturing evals (oracle_results/summary.json, best_capture_d_BG_min).
  Per BO run, sims-to-X is the 1-based count of simulations up to the first
  eval meeting X (None if never). Reach-rate, median and mean ± std are
  reported per scenario. `--rescore` recomputes all of it from the saved
  per-seed traces without simulating.

OUTPUTS
-------
  - bo_results/<scenario>__seed<S>.json    full per-seed traces (oracle schema)
  - bo_results/summary.json                 aggregated stats per scenario
  - bo_results/figs/<scenario>.png          efficiency curve plots
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))

# skopt is noisy about scipy.optimize convergence warnings during GP fitting;
# silence them so they don't drown out our own logging.
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*The objective has been evaluated.*")

from skopt import gp_minimize
from skopt.space import Integer, Real

from oracle.evaluate import (
    BOUNDS,
    D_BG_FEASIBLE_THRESHOLD,
    D_BL_CAPTURE,
    PARAM_NAMES,
    SCENARIOS,
    evaluate,
    is_capture,
)


HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE.parent / "bo_results"
ORACLE_RESULTS_DIR = HERE.parent / "oracle_results"


# -----------------------------------------------------------------------------
# Search space — one set of skopt Dimension objects, matching BOUNDS.
# log-uniform prior is the skopt-idiomatic way to do log-space search; it
# matches the oracle's `10**(log10(lo) + u*(log10(hi)-log10(lo)))` decoding
# exactly. Kkoz stays as Integer (count, not a weight).
# -----------------------------------------------------------------------------
def make_skopt_space():
    """Build the skopt search-space list (one dimension per BOUNDS parameter)."""
    dims = []
    for name in PARAM_NAMES:
        lo, hi, scale = BOUNDS[name]
        if scale == "log":
            dims.append(Real(lo, hi, prior="log-uniform", name=name))
        elif scale == "linear":
            dims.append(Real(lo, hi, prior="uniform", name=name))
        elif scale == "integer":
            dims.append(Integer(int(lo), int(hi), name=name))
        else:
            raise ValueError(f"unknown scale {scale!r} for {name}")
    return dims


def _coerce_config(x: list) -> dict[str, float]:
    """Map skopt's per-dim list to a config dict with native Python primitives."""
    cfg: dict[str, float] = {}
    for i, name in enumerate(PARAM_NAMES):
        v = x[i]
        # skopt returns numpy scalars for Real dims and ints for Integer dims;
        # coerce so JSON serialization stays clean.
        if isinstance(v, (np.integer,)):
            cfg[name] = int(v)
        elif isinstance(v, (np.floating,)):
            cfg[name] = float(v)
        else:
            cfg[name] = v
    return cfg


# -----------------------------------------------------------------------------
# Per-scenario, per-opt-seed BO run.
# -----------------------------------------------------------------------------
def run_bo_once(scenario_name: str,
                budget: int,
                objective: str,
                opt_seed: int,
                n_initial_points: int = 12) -> list[dict[str, Any]]:
    """
    One BO run on `scenario_name` with the given optimizer seed.
    Returns the full evaluation trace (oracle-compatible schema).
    """
    space = make_skopt_space()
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

    # Note: n_initial_points + #BO iterations == n_calls.  With n_calls=budget,
    # BO does (budget - n_initial_points) GP-guided evals after the random
    # warm-up.  If budget is too small for the initial design, skopt errors.
    n_init = min(n_initial_points, max(1, budget))
    _ = gp_minimize(
        func=objective_fn,
        dimensions=space,
        n_calls=budget,
        n_initial_points=n_init,
        acq_func="EI",                  # Expected Improvement
        initial_point_generator="random",
        random_state=int(opt_seed),
        # base_estimator defaults to GP w/ Matern in skopt — we keep the default
        # explicitly here for clarity:
        base_estimator="GP",
        n_jobs=1,
    )
    return trace


# -----------------------------------------------------------------------------
# Target computation: from oracle_results/summary.json.
# -----------------------------------------------------------------------------
def load_oracle_summary(path: Path | None = None) -> dict[str, Any]:
    """Load oracle_results/summary.json, then top up from per-scenario JSONs.

    The oracle writes summary.json only after ALL scenarios finish, so during a
    long oracle run we may have per-scenario `<name>.json` files on disk but
    no fresh summary.  This fallback scans oracle_results/*.json (excluding
    summary itself) and synthesizes scenarios entries from each file's `best`
    field so BO has authoritative targets for finished scenarios even mid-run.
    """
    if path is None:
        path = ORACLE_RESULTS_DIR / "summary.json"

    summary: dict[str, Any]
    if path.exists():
        summary = json.loads(path.read_text())
        summary.setdefault("scenarios", {})
    else:
        summary = {"_missing_summary": True, "_path": str(path), "scenarios": {}}

    # Top up from per-scenario JSONs in the same directory.
    scen_dir = path.parent
    if scen_dir.exists():
        for p in sorted(scen_dir.glob("*.json")):
            if p.name == "summary.json":
                continue
            try:
                rec = json.loads(p.read_text())
            except Exception:
                continue
            name = rec.get("scenario") or p.stem
            best = rec.get("best") or {}
            if not best:
                continue
            # Only fill in / overwrite if summary.json was missing this scenario
            # OR per-scenario file is newer (e.g., oracle re-ran a scenario):
            existing = summary["scenarios"].get(name)
            per_file_entry = {
                "best_raw_score": best.get("raw_score"),
                "best_score":     best.get("score"),
                "best_d_BL_min":  best.get("d_BL_min"),
                "best_d_BG_min":  best.get("d_BG_min"),
                "best_feasible":  best.get("feasible"),
                "best_config":    best.get("config"),
                "best_capture_d_BG_min": (rec.get("self_efficiency_warm_started")
                                          or {}).get("best_capture_d_BG_min"),
                "n_evals":        rec.get("n_evals"),
                "elapsed_s":      rec.get("elapsed_s"),
                "_source_file":   str(p),
            }
            if existing is None:
                summary["scenarios"][name] = per_file_entry
            else:
                # Prefer the per-scenario file when its n_evals exceeds the
                # summary's record (i.e., a newer/larger run wrote it):
                ex_n = existing.get("n_evals") or 0
                pf_n = per_file_entry["n_evals"] or 0
                if pf_n > ex_n:
                    summary["scenarios"][name] = per_file_entry
    return summary


def compute_targets(oracle_summary: dict[str, Any],
                    scenario: str,
                    tol: float) -> dict[str, float | None]:
    """Per-scenario targets.

    simulate() stops the run once d_BL < 1 m, so below that radius d_BL_min
    only records where the last 0.2 s step landed; matching the oracle's best
    d_BL to 5% is chasing that landing point. The targets are instead:

      capture        is_capture(d_BL_min, d_BG_min): reached the Lady
                     (d_BL_min < D_BL_CAPTURE) with d_BG_min >= 80 m.
      d_BG_target    a capture whose Guard clearance is within ``tol`` of the
                     oracle's best capture clearance:
                     d_BG_min >= (1 - tol) * oracle best_capture_d_BG_min.

    ``d_BG_target`` is None when the oracle has no capture for the scenario.
    """
    s = oracle_summary.get("scenarios", {}).get(scenario) or {}
    best_bg = s.get("best_capture_d_BG_min")
    if best_bg is None:
        best_bg = (s.get("self_efficiency_warm_started") or {}).get("best_capture_d_BG_min")
    return {
        "capture_radius": D_BL_CAPTURE,
        "feasibility_threshold": D_BG_FEASIBLE_THRESHOLD,
        "oracle_best_capture_d_BG_min": best_bg,
        "d_BG_target": (1.0 - tol) * float(best_bg) if best_bg is not None else None,
    }


def simulations_to_capture(trace: list[dict[str, Any]]) -> int | None:
    """1-based count of sims up to and including the first capture."""
    return next((i + 1 for i, r in enumerate(trace)
                 if is_capture(r["d_BL_min"], r["d_BG_min"])), None)


def simulations_to_dBG_target(trace: list[dict[str, Any]],
                              d_BG_target: float | None) -> int | None:
    """1-based count of sims up to the first capture with d_BG_min >= d_BG_target."""
    if d_BG_target is None:
        return None
    return next((i + 1 for i, r in enumerate(trace)
                 if is_capture(r["d_BL_min"], r["d_BG_min"])
                 and r["d_BG_min"] >= d_BG_target), None)


def best_capture_d_BG_curve(trace: list[dict[str, Any]]) -> list[float]:
    """Running max of d_BG_min over captures; NaN before the first capture."""
    out, run = [], math.nan
    for r in trace:
        if is_capture(r["d_BL_min"], r["d_BG_min"]):
            run = r["d_BG_min"] if math.isnan(run) else max(run, r["d_BG_min"])
        out.append(run)
    return out


# -----------------------------------------------------------------------------
# Aggregation across opt-seeds.
# -----------------------------------------------------------------------------
def aggregate_seed_traces(per_seed_traces: list[list[dict[str, Any]]]
                          ) -> dict[str, Any]:
    """
    Mean / min / max curves across opt-seeds over the shortest common prefix:
    best-so-far optimizer score, and best-so-far capture d_BG_min (NaN-aware;
    a seed contributes once it has captured).
    """
    if not per_seed_traces:
        return {"length": 0, "x": [], "mean": [], "min": [], "max": [],
                "std": [], "per_seed_final": [], "capture_d_BG": {}}
    min_len = min(len(t) for t in per_seed_traces)
    bsf = np.array(
        [[r["best_so_far_score"] for r in t[:min_len]] for t in per_seed_traces]
    )  # (n_seeds, min_len)
    cap = np.array([best_capture_d_BG_curve(t)[:min_len] for t in per_seed_traces])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN columns
        cap_stats = {
            "mean": np.nanmean(cap, axis=0).tolist(),
            "min": np.nanmin(cap, axis=0).tolist(),
            "max": np.nanmax(cap, axis=0).tolist(),
            "n_captured": (~np.isnan(cap)).sum(axis=0).tolist(),
        }
    return {
        "length": int(min_len),
        "x": list(range(min_len)),
        "mean": bsf.mean(axis=0).tolist(),
        "min": bsf.min(axis=0).tolist(),
        "max": bsf.max(axis=0).tolist(),
        "std": bsf.std(axis=0).tolist(),
        "per_seed_final": [float(t[-1]["best_so_far_score"]) for t in per_seed_traces],
        "capture_d_BG": cap_stats,
    }


def _reach_stats(vals: list[int | None]) -> dict[str, Any]:
    reached = [v for v in vals if v is not None]
    return {
        "raw": vals,
        "n_reached": len(reached),
        "n_total": len(vals),
        "mean": float(np.mean(reached)) if reached else None,
        "std": float(np.std(reached)) if reached else None,
        "median": float(np.median(reached)) if reached else None,
        "min": int(min(reached)) if reached else None,
        "max": int(max(reached)) if reached else None,
    }


def seed_summary(trace: list[dict[str, Any]], targets: dict[str, Any],
                 opt_seed: int, elapsed_s: float | None) -> dict[str, Any]:
    """Per-seed summary, derived from the trace alone."""
    best_idx = int(np.argmin([r["score"] for r in trace]))
    best_row = trace[best_idx]
    caps = [r["d_BG_min"] for r in trace if is_capture(r["d_BL_min"], r["d_BG_min"])]
    return {
        "opt_seed": int(opt_seed),
        "n_evals": len(trace),
        "elapsed_s": elapsed_s,
        "best_eval_index": best_idx,
        "best_score": float(best_row["score"]),
        "best_raw_score": float(best_row["raw_score"]),
        "best_d_BL_min": float(best_row["d_BL_min"]),
        "best_d_BG_min": float(best_row["d_BG_min"]),
        "best_feasible": bool(best_row["feasible"]),
        "n_captures": len(caps),
        "best_capture_d_BG_min": float(max(caps)) if caps else None,
        "sims_to_capture": simulations_to_capture(trace),
        "sims_to_dBG_target": simulations_to_dBG_target(trace, targets["d_BG_target"]),
    }


def summarize_scenario(scenario_name: str, objective: str, budget: int,
                       tol: float, opt_seeds: list[int],
                       targets: dict[str, Any],
                       per_seed_traces: list[list[dict[str, Any]]],
                       per_seed_summary: list[dict[str, Any]],
                       oracle_summary: dict[str, Any]) -> dict[str, Any]:
    """Aggregate per-seed results into the scenario record."""
    final_bests = [p["best_raw_score"] for p in per_seed_summary]
    oracle_best_raw = (oracle_summary.get("scenarios", {})
                       .get(scenario_name, {}).get("best_raw_score"))
    cap_bg = [p["best_capture_d_BG_min"] for p in per_seed_summary
              if p["best_capture_d_BG_min"] is not None]
    ob_bg = targets.get("oracle_best_capture_d_BG_min")
    return {
        "scenario": scenario_name,
        "objective": objective,
        "budget": budget,
        "tol": tol,
        "opt_seeds": list(opt_seeds),
        "targets": targets,
        "per_seed": per_seed_summary,
        "aggregated_best_so_far": aggregate_seed_traces(per_seed_traces),
        "sims_to_capture": _reach_stats([p["sims_to_capture"] for p in per_seed_summary]),
        "sims_to_dBG_target": _reach_stats([p["sims_to_dBG_target"] for p in per_seed_summary]),
        "final_best_capture_d_BG_min": {
            "n_captured": len(cap_bg),
            "mean": float(np.mean(cap_bg)) if cap_bg else None,
            "std": float(np.std(cap_bg)) if cap_bg else None,
            "min": float(min(cap_bg)) if cap_bg else None,
            "max": float(max(cap_bg)) if cap_bg else None,
            "pct_of_oracle": (float(np.mean(cap_bg) / ob_bg)
                              if cap_bg and ob_bg else None),
        },
        "final_best_raw_score": {
            "mean": float(np.mean(final_bests)),
            "std":  float(np.std(final_bests)),
            "min":  float(min(final_bests)),
            "max":  float(max(final_bests)),
            "pct_of_oracle": (
                float(np.mean(final_bests) / oracle_best_raw)
                if oracle_best_raw and oracle_best_raw > 0 else None
            ),
        },
        "oracle_best_raw_score": oracle_best_raw,
    }


# -----------------------------------------------------------------------------
# Per-scenario driver.
# -----------------------------------------------------------------------------
def run_bo_on_scenario(scenario_name: str,
                       budget: int,
                       objective: str,
                       opt_seeds: list[int],
                       tol: float,
                       oracle_summary: dict[str, Any],
                       out_dir: Path,
                       n_initial_points: int = 12,
                       verbose: bool = True) -> dict[str, Any]:
    """Run BO N times (one per opt-seed), aggregate, save, return scenario dict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = compute_targets(oracle_summary, scenario_name, tol)

    per_seed_traces: list[list[dict[str, Any]]] = []
    per_seed_summary: list[dict[str, Any]] = []
    for seed in opt_seeds:
        if verbose:
            print(f"  [bo] {scenario_name}  opt_seed={seed} ...", flush=True)
        t0 = time.time()
        trace = run_bo_once(scenario_name, budget, objective, opt_seed=seed,
                            n_initial_points=n_initial_points)
        elapsed = time.time() - t0
        per_seed_traces.append(trace)
        ss = seed_summary(trace, targets, seed, float(elapsed))
        per_seed_summary.append(ss)

        seed_path = out_dir / f"{scenario_name}__seed{seed}.json"
        seed_path.write_text(json.dumps(
            {"scenario": scenario_name, "objective": objective,
             "budget": budget, "opt_seed": seed, "tol": tol,
             "targets": targets, "trace": trace, "summary": ss},
            indent=2, default=str,
        ))
        if verbose:
            print(f"    -> saved {seed_path.name}  "
                  f"best_raw={ss['best_raw_score']:.2f}  "
                  f"nCap={ss['n_captures']}  capBG={ss['best_capture_d_BG_min']}  "
                  f"sims_to_capture={ss['sims_to_capture']}  "
                  f"sims_to_dBG_target={ss['sims_to_dBG_target']}  "
                  f"({elapsed:.1f}s)", flush=True)

    return summarize_scenario(scenario_name, objective, budget, tol, opt_seeds,
                              targets, per_seed_traces, per_seed_summary,
                              oracle_summary)


def rescore_scenario(scenario_name: str, tol: float,
                     oracle_summary: dict[str, Any],
                     out_dir: Path) -> dict[str, Any] | None:
    """Re-derive targets and stats from saved per-seed traces (no simulation).

    Rewrites each seed file's ``targets`` and ``summary`` in place; the trace
    is never modified. Returns None when no seed files exist.
    """
    files = sorted(out_dir.glob(f"{scenario_name}__seed*.json"),
                   key=lambda p: int(p.stem.rsplit("seed", 1)[1]))
    if not files:
        return None
    targets = compute_targets(oracle_summary, scenario_name, tol)
    traces, summaries, seeds = [], [], []
    objective = budget = None
    for p in files:
        rec = json.loads(p.read_text())
        old = rec.get("summary") or {}
        ss = seed_summary(rec["trace"], targets, rec["opt_seed"], old.get("elapsed_s"))
        rec["targets"], rec["summary"], rec["tol"] = targets, ss, tol
        p.write_text(json.dumps(rec, indent=2, default=str))
        traces.append(rec["trace"]); summaries.append(ss); seeds.append(rec["opt_seed"])
        objective, budget = rec["objective"], rec["budget"]
    res = summarize_scenario(scenario_name, objective, budget, tol, seeds,
                             targets, traces, summaries, oracle_summary)
    el = [s["elapsed_s"] for s in summaries if s["elapsed_s"] is not None]
    res["elapsed_s"] = float(sum(el)) if el else None
    return res


# -----------------------------------------------------------------------------
# Report + plot.
# -----------------------------------------------------------------------------
def print_report(results: list[dict[str, Any]]) -> None:
    """Per-scenario table: sims-to-capture and sims-to-d_BG-target across seeds."""
    def _s(st):
        if st["mean"] is None:
            return "N/A"
        return f"{st['median']:.0f} ({st['mean']:.0f}±{st['std']:.0f})"
    print()
    print("=" * 104)
    print("BO REPORT  (sims are 1-based counts; median (mean±std) over seeds that reached; "
          "capture = d_BL<1 m AND d_BG>=80 m)")
    print("=" * 104)
    print(f"{'scenario':<22} {'oracle capBG':>12} {'dBG tgt':>8} {'BO capBG(mean)':>15} "
          f"{'sims→capture':>18} {'reach':>6} {'sims→dBG tgt':>18} {'reach':>6}")
    print("-" * 104)
    for r in results:
        t = r["targets"]
        ob = t.get("oracle_best_capture_d_BG_min")
        dt = t.get("d_BG_target")
        fb = r["final_best_capture_d_BG_min"]
        sc, sd = r["sims_to_capture"], r["sims_to_dBG_target"]
        print(f"{r['scenario']:<22} "
              f"{(f'{ob:.2f}' if ob is not None else 'N/A'):>12} "
              f"{(f'{dt:.2f}' if dt is not None else 'N/A'):>8} "
              f"{(format(fb['mean'], '.2f') if fb['mean'] is not None else 'N/A'):>15} "
              f"{_s(sc):>18} {sc['n_reached']}/{sc['n_total']:<4} "
              f"{_s(sd):>18} {sd['n_reached']}/{sd['n_total']:<4}")
    print("=" * 104)


def render_figure(result: dict[str, Any],
                  out_path: Path) -> None:
    """Best-so-far capture d_BG_min vs #simulations: BO mean + min/max band
    over seeds that have captured, with the oracle best and the target."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    agg = result["aggregated_best_so_far"]
    cap = agg["capture_d_BG"]
    x = np.asarray(agg["x"]) + 1
    mean, lo, hi = (np.asarray(cap[k], dtype=float) for k in ("mean", "min", "max"))

    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    ax.plot(x, mean, label="BO mean best capture d_BG (seeds that captured)",
            color="C0", lw=2)
    ax.fill_between(x, lo, hi, color="C0", alpha=0.18,
                    label="BO min/max across seeds")
    t = result.get("targets", {})
    if t.get("oracle_best_capture_d_BG_min") is not None:
        ax.axhline(t["oracle_best_capture_d_BG_min"], color="k", ls=":", lw=1.2,
                   label="oracle best capture d_BG")
    if t.get("d_BG_target") is not None:
        ax.axhline(t["d_BG_target"], color="C3", ls="--", lw=1.2,
                   label=f"target ({result['tol']*100:.0f}% below oracle)")
    for v in result["sims_to_capture"]["raw"]:
        if v is not None:
            ax.axvline(v, color="C2", lw=0.8, alpha=0.6)
    ax.plot([], [], color="C2", lw=0.8, label="first capture, per seed")
    ax.set_xlabel("# simulations")
    ax.set_ylabel("best capture d_BG_min [m]  ↑ higher is better")
    ax.set_title(f"BO — {result['scenario']}  "
                 f"(opt_seeds={len(result['opt_seeds'])}, budget={result['budget']})")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


# -----------------------------------------------------------------------------
# CLI.
# -----------------------------------------------------------------------------
def main():
    """CLI: run the BO baseline over the requested scenarios and write results."""
    ap = argparse.ArgumentParser(
        description="Run the BO baseline on LBG controller-config space."
    )
    ap.add_argument("--budget", type=int, default=300,
                    help="Max simulator evaluations per BO run (default 300).")
    ap.add_argument("--tol", type=float, default=0.05,
                    help="Target tolerance (target = oracle_best*(1+tol); default 0.05).")
    ap.add_argument("--opt_seeds", type=int, default=5,
                    help="Number of optimizer-seed BO repeats per scenario "
                         "(default 5). These randomize BO's design+acquisition, "
                         "NOT the simulator (which is deterministic).")
    ap.add_argument("--seed_start", type=int, default=0,
                    help="First opt seed; subsequent seeds increment by 1 (default 0).")
    ap.add_argument("--objective", choices=["constrained", "soft"],
                    default="constrained",
                    help="Optimizer objective (default constrained: feasibility-first).")
    ap.add_argument("--scenario", default="all",
                    help="Scenario name or 'all' (default all).")
    ap.add_argument("--n_initial_points", type=int, default=12,
                    help="Random points BO draws before fitting the GP (default 12).")
    ap.add_argument("--out", default=str(RESULTS_DIR),
                    help=f"Output directory (default {RESULTS_DIR}).")
    ap.add_argument("--oracle_summary", default=str(ORACLE_RESULTS_DIR / "summary.json"),
                    help=f"Path to oracle summary JSON for target computation.")
    ap.add_argument("--rescore", action="store_true",
                    help="Recompute targets/stats from saved per-seed traces in --out; no BO runs.")
    ap.add_argument("--no_figs", action="store_true",
                    help="Skip rendering matplotlib figures.")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figs"
    fig_dir.mkdir(parents=True, exist_ok=True)

    oracle_summary = load_oracle_summary(Path(args.oracle_summary))
    if oracle_summary.get("_missing"):
        print(f"[bo] WARNING: oracle summary not found at {oracle_summary['_path']}.")
        print(f"[bo]          targets / pct-of-oracle stats will be N/A.")

    if args.scenario == "all":
        names = list(SCENARIOS.keys())
    else:
        if args.scenario not in SCENARIOS:
            raise SystemExit(f"Unknown scenario {args.scenario!r}; "
                             f"choices: {list(SCENARIOS) + ['all']}")
        names = [args.scenario]

    opt_seeds = list(range(args.seed_start, args.seed_start + args.opt_seeds))

    print(f"[bo] scenarios = {names}")
    print(f"[bo] budget = {args.budget}  objective = {args.objective}  "
          f"tol = {args.tol}  opt_seeds = {opt_seeds}")

    results: list[dict[str, Any]] = []
    for name in names:
        if args.rescore:
            res = rescore_scenario(name, args.tol, oracle_summary, out_dir)
            if res is None:
                print(f"[bo] rescore: no seed files for {name}, skipped")
                continue
            results.append(res)
            if not args.no_figs:
                render_figure(res, fig_dir / f"{name}.png")
            continue
        print(f"\n[bo] === scenario: {name} ===", flush=True)
        t0 = time.time()
        res = run_bo_on_scenario(
            scenario_name=name,
            budget=args.budget,
            objective=args.objective,
            opt_seeds=opt_seeds,
            tol=args.tol,
            oracle_summary=oracle_summary,
            out_dir=out_dir,
            n_initial_points=args.n_initial_points,
            verbose=True,
        )
        res["elapsed_s"] = time.time() - t0
        results.append(res)

        if not args.no_figs:
            fig_path = fig_dir / f"{name}.png"
            try:
                render_figure(res, fig_path)
                print(f"  [bo] wrote figure -> {fig_path}", flush=True)
            except Exception as e:
                print(f"  [bo] figure render failed: {e}", flush=True)

    # Top-level summary across scenarios.
    summary = {
        "objective": args.objective,
        "budget": args.budget,
        "tol": args.tol,
        "opt_seeds": opt_seeds,
        "n_initial_points": args.n_initial_points,
        "library": "scikit-optimize",
        "surrogate": "GP (Matern)",
        "acquisition": "EI",
        "scenarios": {
            r["scenario"]: {
                "oracle_best_raw_score": r.get("oracle_best_raw_score"),
                "final_best_raw_score": r["final_best_raw_score"],
                "opt_seeds": r["opt_seeds"],
                "budget": r["budget"],
                "sims_to_capture": r["sims_to_capture"],
                "sims_to_dBG_target": r["sims_to_dBG_target"],
                "final_best_capture_d_BG_min": r["final_best_capture_d_BG_min"],
                "targets": r["targets"],
                "elapsed_s": r["elapsed_s"],
            }
            for r in results
        },
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str))
    print(f"\n[bo] wrote summary -> {summary_path}")
    print_report(results)


if __name__ == "__main__":
    main()
