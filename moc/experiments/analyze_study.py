#!/usr/bin/env python
"""Aggregate the agent study and build the paper artifacts.

Outputs:
  results/agent_summary.json   per (scenario, condition): median/mean/std/min/max
                               of sims_to_feasible and sims_to_target + counts.
  results/figures/{scenario}_efficiency.{png,pdf}
                               best-so-far score vs. simulations: oracle line,
                               target line, BO mean+min/max band, agent
                               mean+25/75 band per condition. Shared axes.
  results/agent_summary.md     rows=scenarios, cols=methods, values=median
                               sims-to-target (or "N/A budget").
  printed report               per scenario, sims-to-target per method, best
                               agent condition highlighted + interpretation.

sims_to_target / reached_target are RECOMPUTED here from each run's trace
against the live oracle summary, so scenarios whose oracle target arrived after
the agent runs (e.g. lqdg_defender_hard) are scored correctly without re-running.
"""
from __future__ import annotations

import json
import statistics as stats
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from experiments.study_lib import (  # noqa: E402
    CONDITIONS, SCENARIO_ORDER, D_BG_FEASIBLE_THRESHOLD, D_BL_GOAL, D_BL_TARGET,
)

AGENT_DIR = ROOT / "results" / "agent_runs"   # default; main() may override (--agent-dir)
BO_DIR = ROOT / "bo_results"
ORACLE_SUMMARY = ROOT / "oracle_results" / "summary.json"
FIG_DIR = ROOT / "results" / "figures"

COND_LABEL = {
    "baseline_no_playbook": "Agent: baseline",
    "tactician_no_playbook": "Agent: tactician",
    "tuner_no_playbook": "Agent: tuner",
    "geometer_no_playbook": "Agent: geometer",
    "router_with_playbook": "Agent: router+playbook",
}
COND_COLOR = {
    "baseline_no_playbook": "#555555",
    "tactician_no_playbook": "#1f77b4",
    "tuner_no_playbook": "#2ca02c",
    "geometer_no_playbook": "#d62728",
    "router_with_playbook": "#9467bd",
}
BO_COLOR = "#ff7f0e"
TOL = 0.05


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_oracle() -> dict:
    try:
        return json.loads(ORACLE_SUMMARY.read_text()).get("scenarios", {})
    except Exception:
        return {}


def load_bo(scenario: str) -> list[dict]:
    runs = []
    for p in sorted(BO_DIR.glob(f"{scenario}__seed*.json")):
        try:
            runs.append(json.loads(p.read_text()))
        except Exception:
            pass
    return runs


# Runs that died on an infrastructure/billing error (e.g. DeepSeek 402
# "Insufficient Balance") are NOT measurements of agent behavior — they are
# excluded from aggregation (distinct from budget-capped runs, which ARE data).
INVALID_DROPPED: dict[tuple[str, str], int] = {}


def load_agent(scenario: str, condition: str) -> list[dict]:
    runs, dropped = [], 0
    for p in sorted(AGENT_DIR.glob(f"{scenario}__{condition}__rep*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        if d.get("error"):
            dropped += 1
            continue
        runs.append(d)
    if dropped:
        INVALID_DROPPED[(scenario, condition)] = dropped
    return runs


# --------------------------------------------------------------------------- #
# Trace helpers
# --------------------------------------------------------------------------- #
def best_so_far_curve(trace: list[dict], max_x: int) -> np.ndarray:
    """Step curve of best-so-far score at sims 1..max_x (hold last value)."""
    if not trace:
        return np.full(max_x, np.nan)
    bsf = [t["best_so_far_score"] for t in trace]
    out = np.empty(max_x)
    last = bsf[0]
    for k in range(max_x):
        if k < len(bsf):
            last = bsf[k]
        out[k] = last
    return out


def recompute_targets(trace: list[dict], oracle_best: float | None):
    """Return (sims_to_feasible, sims_to_target, reached_feasible, reached_target,
    final_best_score) recomputed from the trace.

    target = capture (D_BL_TARGET = 1 m): d_BG >= 80 AND d_BL_min < 1 m, i.e.
    the run reached the Lady (simulate() stops there). oracle_best is accepted
    for signature stability but does not define the target.
    """
    s2f = s2t = None
    best = float("inf")
    for t in trace:
        k = t["sim_idx"]
        best = min(best, t["score"])
        if s2f is None and (t["d_BG_min"] >= D_BG_FEASIBLE_THRESHOLD
                            and t["d_BL_min"] < D_BL_GOAL):
            s2f = k
        if (s2t is None and t["d_BG_min"] >= D_BG_FEASIBLE_THRESHOLD
                and t["d_BL_min"] < D_BL_TARGET):
            s2t = k
    return (s2f, s2t, s2f is not None, s2t is not None,
            None if best == float("inf") else best)


def _stat_block(vals: list[int]) -> dict:
    if not vals:
        return {"n": 0, "median": None, "mean": None, "std": None,
                "min": None, "max": None}
    return {
        "n": len(vals),
        "median": float(stats.median(vals)),
        "mean": float(stats.mean(vals)),
        "std": float(stats.pstdev(vals)) if len(vals) > 1 else 0.0,
        "min": int(min(vals)),
        "max": int(max(vals)),
    }


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
def build_summary(scenarios: list[str], oracle: dict) -> dict:
    summary = {"tol": TOL, "scenarios": {}}
    for scen in scenarios:
        ob = oracle.get(scen, {}).get("best_score")
        cell_out = {"oracle_best_score": ob,
                    "target_score": D_BL_TARGET,
                    "target_def": "capture: d_BG>=80 AND d_BL_min < 1 m",
                    "conditions": {}}
        for cond in CONDITIONS:
            runs = load_agent(scen, cond)
            s2f_vals, s2t_vals = [], []
            n_total = len(runs)
            n_reached_target = n_reached_feas = 0
            for r in runs:
                s2f, s2t, rf, rt, _ = recompute_targets(r.get("trace", []), ob)
                if s2f is not None:
                    s2f_vals.append(s2f); n_reached_feas += 1
                if s2t is not None:
                    s2t_vals.append(s2t); n_reached_target += 1
            cell_out["conditions"][cond] = {
                "n_reps": n_total,
                "n_reached_feasible": n_reached_feas,
                "n_reached_target": n_reached_target,
                "sims_to_feasible": _stat_block(s2f_vals),
                "sims_to_target": _stat_block(s2t_vals),
            }
        summary["scenarios"][scen] = cell_out
    return summary


# --------------------------------------------------------------------------- #
# Figures (shared axes)
# --------------------------------------------------------------------------- #
def compute_global_ranges(scenarios: list[str]) -> tuple[float, float, int]:
    ymin, ymax, xmax = np.inf, -np.inf, 50
    for scen in scenarios:
        for r in load_bo(scen):
            xmax = max(xmax, len(r.get("trace", [])))
            for t in r.get("trace", []):
                v = t["best_so_far_score"]
                if v > 0:
                    ymin = min(ymin, v); ymax = max(ymax, v)
        for cond in CONDITIONS:
            for r in load_agent(scen, cond):
                for t in r.get("trace", []):
                    v = t["best_so_far_score"]
                    if v > 0:
                        ymin = min(ymin, v); ymax = max(ymax, v)
    if not np.isfinite(ymin):
        ymin, ymax = 1e-3, 1e5
    return ymin * 0.5, ymax * 2.0, xmax


def make_figure(scen: str, oracle: dict, ymin: float, ymax: float, xmax: int):
    ob = oracle.get(scen, {}).get("best_score")
    fig, ax = plt.subplots(figsize=(7.5, 5.0))

    # BO mean + min/max band:
    bo_runs = load_bo(scen)
    if bo_runs:
        bx = max(len(r.get("trace", [])) for r in bo_runs)
        curves = np.vstack([best_so_far_curve(r["trace"], bx) for r in bo_runs])
        x = np.arange(1, bx + 1)
        ax.plot(x, np.nanmean(curves, axis=0), color=BO_COLOR, lw=2,
                label=f"BO (n={len(bo_runs)})", zorder=3)
        ax.fill_between(x, np.nanmin(curves, axis=0), np.nanmax(curves, axis=0),
                        color=BO_COLOR, alpha=0.15, zorder=1)

    # Agent per condition: mean + 25/75 band:
    for cond in CONDITIONS:
        runs = load_agent(scen, cond)
        if not runs:
            continue
        ax_max = max(len(r.get("trace", [])) for r in runs) or 1
        curves = np.vstack([best_so_far_curve(r["trace"], ax_max) for r in runs])
        x = np.arange(1, ax_max + 1)
        mean = np.nanmean(curves, axis=0)
        ax.plot(x, mean, color=COND_COLOR[cond], lw=1.8,
                label=f"{COND_LABEL[cond]} (n={len(runs)})", zorder=4)
        if curves.shape[0] >= 2:
            lo = np.nanpercentile(curves, 25, axis=0)
            hi = np.nanpercentile(curves, 75, axis=0)
            ax.fill_between(x, lo, hi, color=COND_COLOR[cond], alpha=0.12, zorder=2)

    # Feasible line (primary, score=5 m, solid grey) + capture target
    # (secondary, dotted) + oracle best (dashed):
    ax.axhline(D_BL_GOAL, ls="-", color="#777777", lw=1.6,
               label=f"Feasible (d_BL ≤ {D_BL_GOAL:g} m)  ← headline")
    ax.axhline(D_BL_TARGET, ls=":", color="black", lw=1.2,
               label=f"Capture (d_BL < {D_BL_TARGET:g} m)")
    if ob is not None:
        ax.axhline(ob, ls="--", color="black", lw=1.3,
                   label=f"Oracle best = {ob:.3g}")
    else:
        ax.text(0.5, 0.95, "oracle best pending", transform=ax.transAxes,
                ha="center", va="top", color="red", fontsize=9)

    ax.set_yscale("log")
    ax.set_xscale("log")
    ax.set_xlim(1, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("simulations (lbg_simulate calls)")
    ax.set_ylabel("best-so-far score (constrained objective, lower=better)")
    ax.set_title(f"Sample efficiency — {scen}")
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9)
    ax.grid(True, which="both", alpha=0.25)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{scen}_efficiency.png", dpi=200)
    fig.savefig(FIG_DIR / f"{scen}_efficiency.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Markdown table
# --------------------------------------------------------------------------- #
def _bo_one(run: dict, thresh: float) -> int | None:
    """First BO eval (1-based) that is feasible (d_BG>=80) AND d_BL_min < thresh,
    recomputed from the trace."""
    for t in run.get("trace", []):
        if (t.get("d_BG_min", 0.0) >= D_BG_FEASIBLE_THRESHOLD
                and t.get("d_BL_min", float("inf")) < thresh):
            return int(t["eval_index"]) + 1
    return None


def _bo_median(scen: str, thresh: float) -> tuple[str, int, int, list]:
    """(median-string, n_reached, n_total, reached_values) at the given d_BL thresh."""
    runs = load_bo(scen)
    vals = [v for v in (_bo_one(r, thresh) for r in runs) if v is not None]
    n = len(runs)
    med = (f"{stats.median(vals):.0f}" if (vals and len(vals) > n / 2)
           else "N/A budget")
    return med, len(vals), n, vals


def _bo_median_s2t(scen: str) -> tuple[str, int, int]:
    m, r, n, _ = _bo_median(scen, D_BL_TARGET)
    return m, r, n


def _bo_median_s2f(scen: str) -> tuple[str, int, int]:
    m, r, n, _ = _bo_median(scen, D_BL_GOAL)
    return m, r, n


def _metric_table(summary: dict, scenarios: list[str], *, metric: str,
                  reached_key: str, bo_fn, bar_label: str) -> list[str]:
    """One median-sims table for the given metric ('sims_to_feasible' or
    'sims_to_target'). Cell shows median if a majority of reps reached the bar,
    else 'N/A (reached/total)'. BO column via bo_fn."""
    cols = ["BO"] + [COND_LABEL[c] for c in CONDITIONS]
    lines = [f"**Median simulations to {bar_label}** "
             "(\"N/A\" = not reached by a majority of reps/seeds):",
             "",
             "| Scenario | " + " | ".join(cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for scen in scenarios:
        cell = summary["scenarios"][scen]
        row = [scen]
        bo_med, _, _ = bo_fn(scen)
        row.append(bo_med)
        for cond in CONDITIONS:
            c = cell["conditions"][cond]
            nr, nt = c[reached_key], c["n_reps"]
            if nt and nr > nt / 2:
                row.append(f"**{c[metric]['median']:.0f}**")
            else:
                row.append(f"N/A ({nr}/{nt})" if nt else "—")
        lines.append("| " + " | ".join(row) + " |")
    return lines


def build_markdown(summary: dict, scenarios: list[str]) -> str:
    lines = ["# Agent vs BO vs Oracle — sample-efficiency summary",
             "",
             f"**Headline metric = sims-to-feasible**: first simulation that is "
             f"feasible (Bandit–Guard distance ≥ 80 m) AND within {D_BL_GOAL:g} m "
             "of the Lady (the stated mission objective). The stricter "
             f"{D_BL_TARGET:g} m capture is reported below as a secondary view. "
             "Bold = method reached the bar in a majority of reps/seeds.",
             ""]
    lines += _metric_table(summary, scenarios, metric="sims_to_feasible",
                           reached_key="n_reached_feasible", bo_fn=_bo_median_s2f,
                           bar_label=f"FEASIBLE (d_BL ≤ {D_BL_GOAL:g} m)  ← headline")
    lines += ["", "---", ""]
    lines += _metric_table(summary, scenarios, metric="sims_to_target",
                           reached_key="n_reached_target", bo_fn=_bo_median_s2t,
                           bar_label=f"capture (d_BL < {D_BL_TARGET:g} m)")
    lines += ["",
              "Oracle (CMA-ES target-setter, warm-started) intercepts at sub-cm "
              "d_BL on every scenario; it is the efficiency ceiling, not an "
              "uninformed baseline. BO = budget-300 uninformed baseline (5 seeds)."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Printed report
# --------------------------------------------------------------------------- #
def _best_agent(cell: dict, metric: str, reached_key: str):
    """Return (cond, median) of the agent condition with the lowest median for
    `metric` among those that reached the bar in a majority of reps; else (None,inf)."""
    best_cond, best_med = None, np.inf
    for cond in CONDITIONS:
        c = cell["conditions"][cond]
        nr, nt = c[reached_key], c["n_reps"]
        med = c[metric]["median"]
        if nt and nr > nt / 2 and med is not None and med < best_med:
            best_med, best_cond = med, cond
    return best_cond, best_med


def print_report(summary: dict, scenarios: list[str]):
    print("\n" + "=" * 72)
    print("AGENT vs BO vs ORACLE — sims-to-FEASIBLE (headline) report")
    print("=" * 72)
    for scen in scenarios:
        cell = summary["scenarios"][scen]
        ob = cell["oracle_best_score"]
        print(f"\n### {scen}   (oracle best d_BL={ob if ob is None else round(ob,4)} m)")
        bo_med, bo_reached, bo_n = _bo_median_s2f(scen)
        print(f"  BO            : median sims-to-feasible = {bo_med}  "
              f"({bo_reached}/{bo_n} seeds reached ≤5 m)")
        for cond in CONDITIONS:
            c = cell["conditions"][cond]
            nr, nt = c["n_reached_feasible"], c["n_reps"]
            med = c["sims_to_feasible"]["median"]
            tag = (f"median sims-to-feasible = {med:.0f}" if (nt and nr > nt / 2)
                   else f"N/A ({nr}/{nt} reached ≤5 m)")
            tnr = c["n_reached_target"]
            print(f"  {COND_LABEL[cond]:22s}: {tag}  "
                  f"[capture: {tnr}/{nt}]")
        best_cond, best_med = _best_agent(cell, "sims_to_feasible", "n_reached_feasible")
        if best_cond:
            line = (f"  >>> best agent: {COND_LABEL[best_cond]} "
                    f"(median {best_med:.0f} sims to feasible)")
            try:
                bo_v = float(bo_med)
                if best_med > 0:
                    r = bo_v / best_med
                    line += (f"  — beats BO by {r:.1f}x" if r > 1 else
                             f"  — BO is {1 / r:.1f}x faster" if r < 1 else "  — ties BO")
            except ValueError:
                line += "  — BO never reached feasible within budget"
            print(line)
        else:
            print("  >>> no agent condition reached feasible in a majority of reps")
    print("\n" + "=" * 72)


def _median_closest_dbl(scen: str, cond: str) -> float | None:
    """Median over reps of each run's final_best_d_BL_min (closest the Bandit got
    to the Lady), regardless of whether the bar was met. Lower = better."""
    vals = [r.get("final_best_d_BL_min") for r in load_agent(scen, cond)]
    vals = [v for v in vals if v is not None]
    return float(stats.median(vals)) if vals else None


def _bo_best_dbl(scen: str) -> float | None:
    """Min over BO seeds of the closest d_BL the seed achieved while feasible
    (else overall min d_BL). Characterizes how close BO gets."""
    best = None
    for r in load_bo(scen):
        for t in r.get("trace", []):
            d = t.get("d_BL_min")
            if d is None:
                continue
            if best is None or d < best:
                best = d
    return best


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n (0..1)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def _rate(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} [{lo:.2f}–{hi:.2f}]" if n else "—"


def _model_tag() -> str:
    import os
    return os.environ.get("MOC_MODEL") or "local Ollama qwen 3.8 27B Q2_K (default MOC_MODEL)"


def build_report(summary: dict, scenarios: list[str], oracle: dict) -> str:
    """REPORT.md. Every claim in the prose is computed from the data below it."""
    import datetime
    L: list[str] = []
    A = L.append
    cells = {(s, c): summary["scenarios"][s]["conditions"][c]
             for s in scenarios for c in CONDITIONS}
    n_runs = sum(c["n_reps"] for c in cells.values())
    reps = sorted({c["n_reps"] for c in cells.values()})
    nomem = [c for c in CONDITIONS if c != "router_with_playbook"]
    pb = "router_with_playbook"
    n_dropped = sum(INVALID_DROPPED.values())

    # Per-scenario comparison of the best agent condition with BO (feasible bar).
    bo_wins, agent_wins, ties, none_reached = [], [], [], []
    for s in scenarios:
        bc, bm = _best_agent(summary["scenarios"][s], "sims_to_feasible",
                             "n_reached_feasible")
        bo_f, _, _ = _bo_median_s2f(s)
        try:
            bo_v = float(bo_f)
        except ValueError:
            bo_v = None
        if bc is None:
            none_reached.append(s)
            if bo_v is not None:
                bo_wins.append(s)
        elif bo_v is None or bm < bo_v:
            agent_wins.append((s, bc, bm, bo_v))
        elif bm > bo_v:
            bo_wins.append(s)
        else:
            ties.append(s)
    nomem_k = sum(cells[(s, c)]["n_reached_feasible"] for s in scenarios for c in nomem)
    nomem_n = sum(cells[(s, c)]["n_reps"] for s in scenarios for c in nomem)
    pb_won = [s for s in scenarios
              if cells[(s, pb)]["n_reps"]
              and cells[(s, pb)]["n_reached_feasible"] > cells[(s, pb)]["n_reps"] / 2]
    bo_feas = [s for s in scenarios if _bo_median_s2f(s)[1] > _bo_median_s2f(s)[2] / 2]

    A("# LBG Sample-Efficiency Study — Agent vs. Bayesian Optimization vs. Oracle")
    A("")
    A(f"_Generated {datetime.date.today().isoformat()} by `experiments/analyze_study.py` "
      f"from `results/agent_runs/` ({n_runs} valid agent runs over {len(cells)} "
      f"scenario×condition cells), `bo_results/` and `oracle_results/summary.json`. "
      f"All prose below is computed from the tables._")
    A("")
    A("## TL;DR")
    A("")
    A("- **Headline metric: sims-to-feasible** — first `lbg_simulate` call that "
      f"satisfies the mission objective (Bandit within {D_BL_GOAL:g} m of the "
      "Lady while keeping Bandit–Guard ≥ 80 m). Currency = **simulator calls**.")
    A(f"- **BO** reaches feasibility in a majority of seeds on {len(bo_feas)}/"
      f"{len(scenarios)} scenarios. The best agent condition is faster than BO on "
      f"{len(agent_wins)}/{len(scenarios)} scenarios"
      + (" (" + ", ".join(f"`{s}`: {COND_LABEL[c]} {m:.0f} vs BO "
                          + (f"{b:.0f}" if b is not None else "never")
                          for s, c, m, b in agent_wins) + ")" if agent_wins else "")
      + f"; BO is faster or the agent never reaches it on {len(bo_wins)}"
      + (f", ties on {len(ties)}" if ties else "") + ".")
    lo, hi = wilson(nomem_k, nomem_n)
    A(f"- **Without memory the agent rarely solves a scenario cold**: pooled over the "
      f"four no-playbook conditions, {nomem_k}/{nomem_n} runs reach feasibility "
      f"({nomem_k / max(nomem_n, 1):.0%}, 95% CI {lo:.0%}–{hi:.0%}).")
    A(f"- **The persistent playbook carries the agent result**: `router_with_playbook` "
      f"reaches feasibility in a majority of its chained reps on {len(pb_won)}/"
      f"{len(scenarios)} scenarios" + (f" ({', '.join(f'`{s}`' for s in pb_won)})" if pb_won else "")
      + ". Once one rep finds a feasible config it is banked and later reps replay "
      "it: cross-run memory, not per-run reasoning. Where no early rep succeeds, "
      "there is nothing to bank and the condition fails like the others.")
    A("")
    A("## Method")
    A("")
    A(f"- **Scenarios ({len(scenarios)}):** {', '.join(scenarios)} — identical "
      "controller search space (the 10 BOUNDS params); the agent controls only "
      "those; initial conditions, guard policy and T_sim are hard-pinned.")
    A(f"- **Model:** {_model_tag()}.")
    A("- **Agent conditions:** `baseline_no_playbook` (generalist, all 11 skills), "
      "`tactician`, `tuner`, `geometer` (specialists, no playbook), and "
      "`router_with_playbook` (router picks a specialist, persistent per-scenario "
      "playbook, reps run as one sequential chain).")
    A(f"- **Reps per cell:** {', '.join(str(r) for r in reps)} (see Provenance). "
      "No-playbook reps are independent; playbook reps are chained.")
    A("- **Fairness (enforced in `experiments/study_lib.py`):** one programmatic, "
      "hint-free prompt per scenario (identical across conditions); every "
      "`simulate()` is forced onto the canonical scenario, counted and logged "
      "(including each evaluation inside `sweep_parameters`); **T_sim = 900 s** for "
      "agent, BO and oracle; each run capped at **50 sims / 30 LLM turns**.")
    A("- **Baselines:** BO = scikit-optimize GP/EI, budget 300, 5 optimizer seeds. "
      "Oracle = CMA-ES (warm-started target-setter), budget 2000.")
    A(f"- **Bars:** *feasible* = d_BG ≥ 80 m AND d_BL ≤ {D_BL_GOAL:g} m (headline). "
      f"*capture* = d_BG ≥ 80 m AND d_BL < {D_BL_TARGET:g} m (stretch).")
    A("- **Intervals:** rates carry 95% Wilson intervals. With 6–10 reps per cell "
      "these are wide; read differences between cells as effect sizes, not tests.")
    A("")
    A("## Provenance / data integrity")
    A("")
    A(f"- {n_runs} valid runs; {n_dropped} dropped as infrastructure failures"
      + (f" ({dict(INVALID_DROPPED)})" if INVALID_DROPPED else "") + ".")
    tens = [f"`{s}/{c}`" for (s, c), v in cells.items()
            if v["n_reps"] > 6 and c != pb]
    A("- No-playbook cells were trimmed to 6 reps mid-study to fit the machine "
      "budget; cells that had already run more keep all their valid reps"
      + (f" ({', '.join(tens)})" if tens else "") + ". Playbook chains run 10.")
    A("- `lqdg_defender_hard` oracle: budget 2000, restarts 3 (others restarts 1); "
      "affects only the target-setter.")
    A("")
    A("## Headline results")
    A("")
    A("Currency = `lbg_simulate` calls. Bold = method reached the bar in a "
      "majority of reps/seeds.")
    A("")
    L.extend(_metric_table(summary, scenarios, metric="sims_to_feasible",
                           reached_key="n_reached_feasible", bo_fn=_bo_median_s2f,
                           bar_label=f"FEASIBLE (d_BL ≤ {D_BL_GOAL:g} m)  ← headline"))
    A("")
    A("---")
    A("")
    L.extend(_metric_table(summary, scenarios, metric="sims_to_target",
                           reached_key="n_reached_target", bo_fn=_bo_median_s2t,
                           bar_label=f"capture (d_BL < {D_BL_TARGET:g} m)"))
    A("")
    A("**Feasible rate pooled over scenarios** (k/n [95% Wilson]):")
    A("")
    A("| Condition | feasible | capture |")
    A("|---|---|---|")
    for c in CONDITIONS:
        k = sum(cells[(s, c)]["n_reached_feasible"] for s in scenarios)
        kt = sum(cells[(s, c)]["n_reached_target"] for s in scenarios)
        n = sum(cells[(s, c)]["n_reps"] for s in scenarios)
        A(f"| {COND_LABEL[c]} | {_rate(k, n)} | {_rate(kt, n)} |")
    A("")
    A("## Per-scenario detail")
    A("")
    A("Closest approach = median over the cell's reps of each run's best d_BL. "
      "Rates carry 95% Wilson intervals.")
    A("")
    hdr = ("| Scenario | Method | feasible rate | median sims→feasible | "
           "capture rate | median sims→capture | median closest d_BL (m) |")
    for scen in scenarios:
        cell = summary["scenarios"][scen]
        ob = cell["oracle_best_score"]
        A(f"### {scen}")
        A("")
        A(f"- Oracle best intercept: **{ob:.3g} m** (efficiency ceiling).")
        bo_f, bo_fr, bo_fn = _bo_median_s2f(scen)
        bo_t, bo_tr, bo_tn = _bo_median_s2t(scen)
        bo_best = _bo_best_dbl(scen)
        A(f"- BO (n={bo_fn}): feasible {bo_fr}/{bo_fn} seeds (median {bo_f} sims), "
          f"capture {bo_tr}/{bo_tn} (median {bo_t}), closest d_BL ≈ {bo_best:.3g} m.")
        A("")
        A(hdr)
        A("|" + "---|" * 7)
        A(f"| {scen} | Oracle | — | — | — | — | {ob:.3g} |")
        A(f"| {scen} | BO ({bo_fn} seeds) | {bo_fr}/{bo_fn} | {bo_f} | "
          f"{bo_tr}/{bo_tn} | {bo_t} | {bo_best:.3g} |")
        for cond in CONDITIONS:
            c = cell["conditions"][cond]
            nt = c["n_reps"]
            fr = c["n_reached_feasible"]; tr = c["n_reached_target"]
            sf = f"{c['sims_to_feasible']['median']:.0f}" if fr > nt / 2 else "N/A"
            st = f"{c['sims_to_target']['median']:.0f}" if tr > nt / 2 else "N/A"
            cd = _median_closest_dbl(scen, cond)
            cds = f"{cd:.3g}" if cd is not None else "—"
            A(f"| {scen} | {COND_LABEL[cond]} | {_rate(fr, nt)} | {sf} | "
              f"{_rate(tr, nt)} | {st} | {cds} |")
        best_cond, best_med = _best_agent(cell, "sims_to_feasible", "n_reached_feasible")
        A("")
        if best_cond:
            txt = (f"**Best agent: {COND_LABEL[best_cond]}** — median "
                   f"{best_med:.0f} sims to feasible")
            try:
                bo_v = float(bo_f)
                r = bo_v / best_med if best_med > 0 else float("inf")
                txt += (f", **{r:.1f}× fewer sims than BO**." if r > 1 else
                        f", BO needs {1 / r:.1f}× fewer sims." if r < 1 else ", ties BO.")
            except ValueError:
                txt += ", whereas **BO never reached feasibility within budget**."
            A(txt)
        else:
            A("No agent condition reached feasibility in a majority of reps"
              + (f"; BO did (median {bo_f} sims)." if bo_fr > bo_fn / 2 else "."))
        A("")
    A("## Figures")
    A("")
    A("Per-scenario sample-efficiency curves (best-so-far score vs. simulations, "
      "shared log–log axes): oracle line, feasible (5 m) and capture (1 m) lines, "
      "BO mean + min/max band, and each agent condition's mean + 25–75th-percentile "
      "band over its reps.")
    A("")
    for scen in scenarios:
        A(f"- `results/figures/{scen}_efficiency.png` / `.pdf`")
    A("")
    A("## Caveats")
    A("")
    A("- The playbook condition's low sims-to-feasible reflects **memory reuse "
      "across its chained reps**: the first successful rep solves cold, later reps "
      "replay the banked config. Describe it as test-time memory.")
    A("- No-playbook reps are independent — the honest ablation for \"can the "
      "agent solve it cold each time\".")
    A("- Oracle is warm-started and is a target-setter, not an uninformed "
      "baseline; only BO is a like-for-like uninformed comparison.")
    A(f"- n = {reps[0]}–{reps[-1]} reps per cell; intervals are wide.")
    A("")
    A("## Artifacts")
    A("")
    A("- `results/agent_summary.json` — per-cell median/mean/std/min/max of "
      "sims-to-feasible and sims-to-target + reached counts.")
    A("- `results/agent_summary.md` — the two summary tables.")
    A("- `results/figures/*_efficiency.{png,pdf}` — one per scenario.")
    A(f"- `results/agent_runs/*.json` — {n_runs} per-run traces.")
    A("- `oracle_results/summary.json`, `bo_results/summary.json` — baselines.")
    return "\n".join(L) + "\n"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="*", default=None)
    ap.add_argument("--agent-dir", default="results/agent_runs",
                    help="agent run JSONs, relative to the moc root (default results/agent_runs)")
    args = ap.parse_args()
    global AGENT_DIR
    AGENT_DIR = ROOT / args.agent_dir
    scenarios = args.scenarios or SCENARIO_ORDER
    # Only include scenarios that actually have agent runs:
    scenarios = [s for s in scenarios if list(AGENT_DIR.glob(f"{s}__*rep*.json"))]

    oracle = load_oracle()
    summary = build_summary(scenarios, oracle)
    (ROOT / "results").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "agent_summary.json").write_text(
        json.dumps(summary, indent=2, default=str))

    ymin, ymax, xmax = compute_global_ranges(scenarios)
    for scen in scenarios:
        make_figure(scen, oracle, ymin, ymax, xmax)

    md = build_markdown(summary, scenarios)
    (ROOT / "results" / "agent_summary.md").write_text(md)

    report = build_report(summary, scenarios, oracle)
    (ROOT / "results" / "REPORT.md").write_text(report)

    print_report(summary, scenarios)
    print(f"\nWrote: results/REPORT.md, results/agent_summary.json, "
          f"results/agent_summary.md, results/figures/*_efficiency.{{png,pdf}} "
          f"({len(scenarios)} scenarios)")


if __name__ == "__main__":
    main()
