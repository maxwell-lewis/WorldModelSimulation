#!/usr/bin/env python
"""
Analysis + figures for the four-way transfer experiment (run after 2C).

Headline metric = best d_BL at matched budget (50 sims, keep-out-safe). Per the study's
honesty rule, runs that did NOT reach feasibility are NOT dropped: they are
right-CENSORED at the method's budget (agent: sim_cap; BO: budget) so they pull
the median UP rather than vanishing. Reach-rate (k/n) is reported alongside every
median so a censored median is never mistaken for a real solve time. Sims-to-feasible
(censored) is the secondary metric.

Outputs:
  results/transfer/transfer_summary.json   — per scenario/method medians + rates.
  results/transfer/transfer_summary.md      — the summary table + interpretation.
  results/transfer/figures/transfer_advantage.{png,pdf} — headline figure.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.transfer_bo import best_dbl_at_budget

TIER_ORDER = {"near": 0, "mid": 1, "far": 2}
METHODS = ["agent_frozen_reasoning", "agent_no_memory", "bo_cold", "bo_warm"]
METHOD_LABEL = {
    "agent_frozen_reasoning": "agent + playbook",
    "agent_no_memory": "agent (no playbook)",
    "bo_cold": "BO cold",
    "bo_warm": "BO warm",
}


def _censored_median(values_or_none: list, cap: int) -> tuple[float, int, int]:
    """Median with non-reach (None) right-censored at ``cap``. Returns
    (median, n_reached, n_total)."""
    n_total = len(values_or_none)
    reached = [v for v in values_or_none if v is not None]
    censored = [(v if v is not None else cap) for v in values_or_none]
    med = float(np.median(censored)) if censored else float("nan")
    return med, len(reached), n_total


def _agent_stats(reps: list[dict], sim_cap: int) -> dict:
    vals = [r["sims_to_feasible"] for r in reps]
    med, k, n = _censored_median(vals, sim_cap)
    return {"median_sims_to_feasible_censored": med, "n_reached": k, "n_total": n,
            "cap": sim_cap, "raw": vals}


def _bo_stats(bo: dict) -> dict:
    vals = bo["sims_to_feasible_raw"]
    med, k, n = _censored_median(vals, bo["budget"])
    return {"median_sims_to_feasible_censored": med, "n_reached": k, "n_total": n,
            "cap": bo["budget"], "raw": vals}


MATCH_BUDGET = 50


def _agent_dbl50(reps: list[dict]) -> list:
    return [best_dbl_at_budget(r.get("trace", []), MATCH_BUDGET) for r in reps]


def _bo_dbl50(bo: dict) -> list:
    return [best_dbl_at_budget(p["trace"], MATCH_BUDGET) for p in bo["per_seed"]]


def main():
    out = ROOT / "results" / "transfer"
    results = json.loads((out / "transfer_results.json").read_text())

    summary = {}
    for scen, rec in results.items():
        # The agent budget (censoring cap) is recorded per scenario by the runner.
        # Fall back to a run file, then to 150 (the transfer-experiment default).
        sim_cap = rec.get("agent_sim_cap")
        if sim_cap is None:
            run_files = sorted((out / "runs").glob(f"{scen}__agent_*__rep*.json"))
            if run_files:
                sim_cap = json.loads(run_files[0].read_text()).get("sim_cap", 150)
            else:
                sim_cap = 150
        summary[scen] = {
            "tier": rec["tier"],
            "agent_frozen_reasoning": _agent_stats(rec["agent_frozen_reasoning"], sim_cap),
            "agent_no_memory": _agent_stats(rec["agent_no_memory"], sim_cap),
            "bo_cold": _bo_stats(rec["bo_cold"]),
            "bo_warm": _bo_stats(rec["bo_warm"]),
        }
        # Add matched-budget headline metrics
        for method_key, reps in [("agent_frozen_reasoning", rec["agent_frozen_reasoning"]),
                                  ("agent_no_memory", rec["agent_no_memory"])]:
            vals = _agent_dbl50(reps)
            summary[scen][method_key]["best_dbl_at_50_raw"] = vals
            summary[scen][method_key]["median_best_dbl_at_50"] = (
                float(np.median([v for v in vals if v is not None]))
                if any(v is not None for v in vals) else None
            )
        for method_key, bo in [("bo_cold", rec["bo_cold"]), ("bo_warm", rec["bo_warm"])]:
            vals = _bo_dbl50(bo)
            summary[scen][method_key]["best_dbl_at_50_raw"] = vals
            summary[scen][method_key]["median_best_dbl_at_50"] = (
                float(np.median([v for v in vals if v is not None]))
                if any(v is not None for v in vals) else None
            )
    (out / "transfer_summary.json").write_text(json.dumps(summary, indent=2))

    scen_order = sorted(summary, key=lambda s: TIER_ORDER.get(summary[s]["tier"], 9))

    # --- headline table: best d_BL at matched budget (50 sims, keep-out-safe) ---
    lines = ["# Transfer experiment — four-way comparison\n",
             "## Headline: best d_BL at matched budget (50 sims, keep-out-safe)\n",
             "| Test scenario | Tier | agent+playbook | agent (no pb) | BO cold | BO warm |",
             "|---|---|---|---|---|---|"]
    for scen in scen_order:
        s = summary[scen]
        cells = []
        for m in METHODS:
            st = s[m]
            median = st['median_best_dbl_at_50']
            n_safe = sum(1 for v in st['best_dbl_at_50_raw'] if v is not None)
            n_total = len(st['best_dbl_at_50_raw'])
            if median is not None:
                cells.append(f"{median:.2f} ({n_safe}/{n_total})")
            else:
                cells.append(f"n/a ({n_safe}/{n_total})")
        lines.append(f"| {scen} | {s['tier']} | " + " | ".join(cells) + " |")

    # --- secondary table: sims-to-feasible (censored) ---
    lines += ["\n## Secondary: sims-to-feasible (censored)\n",
              "| Test scenario | Tier | agent+playbook | agent (no pb) | BO cold | BO warm |",
              "|---|---|---|---|---|---|"]
    for scen in scen_order:
        s = summary[scen]
        cells = []
        for m in METHODS:
            st = s[m]
            cells.append(f"{st['median_sims_to_feasible_censored']:.0f} "
                         f"({st['n_reached']}/{st['n_total']})")
        lines.append(f"| {scen} | {s['tier']} | " + " | ".join(cells) + " |")

    # --- honest interpretation ---
    lines += ["\n## Interpretation (agent+playbook vs BO-warm, the key control)\n"]
    for scen in scen_order:
        s = summary[scen]
        ap = s["agent_frozen_reasoning"]["median_sims_to_feasible_censored"]
        bw = s["bo_warm"]["median_sims_to_feasible_censored"]
        apk = s["agent_frozen_reasoning"]["n_reached"]
        bwk = s["bo_warm"]["n_reached"]
        if ap < bw:
            verdict = (f"agent+playbook BEATS BO-warm ({ap:.0f} vs {bw:.0f}) — "
                       f"semantic transfer beyond warm-starting")
        elif ap > bw:
            verdict = (f"BO-warm beats agent+playbook ({bw:.0f} vs {ap:.0f})")
        else:
            verdict = (f"agent+playbook TIES BO-warm ({ap:.0f}) — "
                       f"reasoning ≈ warm-start only")
        lines.append(f"- **{scen}** ({s['tier']}): {verdict}; "
                     f"reach {apk}/{ap and s['agent_frozen_reasoning']['n_total']} "
                     f"vs {bwk}/{s['bo_warm']['n_total']}.")
    (out / "transfer_summary.md").write_text("\n".join(lines))
    print("\n".join(lines))

    # --- headline figure: median sims-to-feasible vs novelty tier, 4 lines ---
    tiers = [summary[s]["tier"] for s in scen_order]
    x = list(range(len(scen_order)))
    fig, ax = plt.subplots(figsize=(7, 5))
    for m in METHODS:
        y = [summary[s][m]["median_sims_to_feasible_censored"] for s in scen_order]
        ax.plot(x, y, marker="o", label=METHOD_LABEL[m])
        for xi, s in zip(x, scen_order):
            st = summary[s][m]
            ax.annotate(f"{st['n_reached']}/{st['n_total']}",
                        (xi, st["median_sims_to_feasible_censored"]),
                        fontsize=7, xytext=(0, 5), textcoords="offset points",
                        ha="center")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}\n{s}" for t, s in zip(tiers, scen_order)])
    ax.set_ylabel("median sims-to-feasible (censored at budget)")
    ax.set_xlabel("novelty tier")
    ax.set_title("Transfer advantage vs. novelty tier (lower = better)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    figdir = out / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(figdir / "transfer_advantage.png", dpi=150)
    fig.savefig(figdir / "transfer_advantage.pdf")
    print(f"\n[analyze] wrote {figdir}/transfer_advantage.png/.pdf")


if __name__ == "__main__":
    main()
