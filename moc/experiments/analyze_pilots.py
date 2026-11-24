#!/usr/bin/env python
"""
Pilot-battery aggregator for the transfer study (Pilots A/B/C).

Walks ``results/transfer/runs/`` and groups everything found there by
scenario x method. Designed to run WHILE the pilot batteries are still
producing files: it must never crash on partial data, on a file that is
mid-write (truncated JSON), or on a method/scenario combination that hasn't
landed yet — those simply don't appear in the tables.

Methods recognized (only those with >=1 data point are included):
  bo_cold, bo_warm, bo_warm_agent, bo_waypoints          (BO cells)
  agent_no_memory, agent_frozen_reasoning,
  agent_waypoints, agent_frozen_reasoning_seeded          (agent reps)

Two headline tables (scenarios x methods):
  1. best d_BL @ 50 sims (matched-budget, keep-out-safe), median (n_safe/n).
  2. sims-to-feasible, censored median at the method's own budget (k/n reached).

Plus gate verdicts for Pilot B (bo_warm_agent vs bo_warm) and Pilot C
(agent_waypoints / bo_waypoints vs bo_cold on far+mid, and the near solve
check), and a backend + exclusion audit section.

Error-handling rule (agent rep records only): a record with a non-null
``error`` is EXCLUDED as a failed run, EXCEPT when the error string contains
"maximum number of turns" -- those are turn-capped runs from before a
bugfix; they are valid capped runs with an intact trace and are kept.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.analyze_transfer import _censored_median
from experiments.transfer_bo import best_dbl_at_budget

try:
    from experiments.transfer_scenarios import TEST_TIER
except Exception:
    TEST_TIER = {}

MATCH_BUDGET = 50
TURN_CAP_MARKER = "maximum number of turns"

METHOD_ORDER = [
    "bo_cold", "bo_warm", "bo_warm_agent", "bo_waypoints",
    "agent_no_memory", "agent_frozen_reasoning",
    "agent_waypoints", "agent_frozen_reasoning_seeded",
    "agent_seeded_auto", "agent_v3", "agent_v4", "agent_v5", "agent_v6",
    "agent_v7", "agent_v8", "agent_v9", "agent_v10", "agent_v11",
]

# Canonical 3-tier denominator used by the gate rules below (near/mid/far),
# independent of how much data has landed so far.
CANONICAL_SCENARIOS = list(TEST_TIER.keys()) or [
    "lqdg_interposed_near", "lqdg_interposed_mid", "lqdg_interposed_far",
]


def _tier(scen: str) -> str:
    return TEST_TIER.get(scen, "other")


def _tier_rank(scen: str) -> int:
    return {"near": 0, "mid": 1, "far": 2}.get(_tier(scen), 9)


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_runs(runs_dir: Path):
    """Walk runs_dir and bucket every recognizable run file.

    Returns:
      bo_data: {(scenario, method): bo_cell_dict}
      agent_records: {(scenario, method): [included record dicts]}
      backends: set of llm_backend values seen (over ALL agent records,
                included or excluded, so mixed-backend data can't be missed)
      excluded_error_count: agent records dropped for a non-turn-cap error
      turn_capped_count: agent records kept despite a turn-cap error
      skipped_files: [(filename, reason)] — unparseable / unrecognized files
    """
    bo_data: dict[tuple[str, str], dict] = {}
    agent_records: dict[tuple[str, str], list[dict]] = defaultdict(list)
    backends: set[str] = set()
    excluded_error_count = 0
    turn_capped_count = 0
    skipped_files: list[tuple[str, str]] = []

    for f in sorted(runs_dir.glob("*.json")):
        if f.name.endswith("__agent_prior_configs.json"):
            continue
        try:
            d = json.loads(f.read_text())
        except (json.JSONDecodeError, OSError, UnicodeDecodeError) as e:
            skipped_files.append((f.name, f"unreadable/partial: {e}"))
            continue

        if isinstance(d, dict) and "per_seed" in d and "mode" in d:
            scen = d.get("scenario")
            mode = d.get("mode")
            if not scen or not mode:
                skipped_files.append((f.name, "BO file missing scenario/mode"))
                continue
            method = "bo_" + mode
            bo_data[(scen, method)] = d
        elif isinstance(d, dict) and "condition" in d and "rep" in d:
            scen = d.get("scenario")
            method = d.get("condition")
            if not scen or not method:
                skipped_files.append((f.name, "agent file missing scenario/condition"))
                continue
            backend = d.get("llm_backend") or "unknown/deepseek-era"
            backends.add(backend)
            err = d.get("error")
            if err:
                if TURN_CAP_MARKER in str(err):
                    turn_capped_count += 1
                else:
                    excluded_error_count += 1
                    continue
            agent_records[(scen, method)].append(d)
        else:
            skipped_files.append((f.name, "unrecognized schema"))

    return bo_data, agent_records, backends, excluded_error_count, turn_capped_count, skipped_files


# --------------------------------------------------------------------------
# Per-cell stats
# --------------------------------------------------------------------------

def _bo_cell_stats(bo: dict) -> dict:
    budget = bo["budget"]
    s2f_vals = [p.get("sims_to_feasible") for p in bo["per_seed"]]
    s2f_med, k, n = _censored_median(s2f_vals, budget)

    dbl_vals = []
    dbl_budget = min(MATCH_BUDGET, budget)
    for p in bo["per_seed"]:
        v = p.get("best_dbl_at_50")
        if v is None:
            v = best_dbl_at_budget(p.get("trace", []), dbl_budget)
        dbl_vals.append(v)
    n_safe = sum(1 for v in dbl_vals if v is not None)
    dbl_med = float(np.median([v for v in dbl_vals if v is not None])) if n_safe else None

    return {
        "s2f_median": s2f_med, "s2f_k": k, "s2f_n": n, "s2f_cap": budget,
        "dbl50_median": dbl_med, "dbl50_n_safe": n_safe, "dbl50_n": len(dbl_vals),
        "s2f_raw": s2f_vals, "dbl50_raw": dbl_vals,
    }


def _agent_cell_stats(records: list[dict]) -> dict:
    # Use each record's own sim_cap as its censoring cap; fall back to 150
    # (the transfer-experiment default) if absent, and censor at the MAX cap
    # seen so runs with differing caps are still comparable within the cell.
    caps = [r.get("sim_cap", 150) for r in records]
    cap = max(caps) if caps else 150
    s2f_vals = [r.get("sims_to_feasible") for r in records]
    s2f_med, k, n = _censored_median(s2f_vals, cap)

    dbl_vals = []
    for r in records:
        dbl_budget = min(MATCH_BUDGET, r.get("sim_cap", 150))
        dbl_vals.append(best_dbl_at_budget(r.get("trace", []), dbl_budget))
    n_safe = sum(1 for v in dbl_vals if v is not None)
    dbl_med = float(np.median([v for v in dbl_vals if v is not None])) if n_safe else None

    return {
        "s2f_median": s2f_med, "s2f_k": k, "s2f_n": n, "s2f_cap": cap,
        "dbl50_median": dbl_med, "dbl50_n_safe": n_safe, "dbl50_n": len(dbl_vals),
        "s2f_raw": s2f_vals, "dbl50_raw": dbl_vals,
    }


def build_stats(bo_data, agent_records):
    stats: dict[tuple[str, str], dict] = {}
    for key, bo in bo_data.items():
        stats[key] = _bo_cell_stats(bo)
    for key, records in agent_records.items():
        if records:
            stats[key] = _agent_cell_stats(records)
    return stats


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def _fmt_dbl(cell: dict | None) -> str:
    if cell is None:
        return "insufficient data"
    med, n_safe, n = cell["dbl50_median"], cell["dbl50_n_safe"], cell["dbl50_n"]
    if med is None:
        return f"n/a ({n_safe}/{n})"
    return f"{med:.2f} ({n_safe}/{n})"


def _fmt_s2f(cell: dict | None) -> str:
    if cell is None:
        return "insufficient data"
    med, k, n = cell["s2f_median"], cell["s2f_k"], cell["s2f_n"]
    if med != med:  # NaN (empty)
        return f"n/a ({k}/{n})"
    return f"{med:.0f} ({k}/{n})"


def render_tables(stats: dict, scenarios: list[str], methods: list[str]) -> list[str]:
    lines = []
    header = "| Test scenario | Tier | " + " | ".join(methods) + " |"
    sep = "|---|---|" + "---|" * len(methods)

    lines.append("## Headline: best d_BL @ 50 sims (matched budget, keep-out-safe), "
                  "median (n_safe/n)\n")
    lines.append(header)
    lines.append(sep)
    for scen in scenarios:
        row = [_fmt_dbl(stats.get((scen, m))) for m in methods]
        lines.append(f"| {scen} | {_tier(scen)} | " + " | ".join(row) + " |")

    lines.append("\n## Sims-to-feasible, censored median (k reached / n), "
                  "censored at each method's budget\n")
    lines.append(header)
    lines.append(sep)
    for scen in scenarios:
        row = [_fmt_s2f(stats.get((scen, m))) for m in methods]
        lines.append(f"| {scen} | {_tier(scen)} | " + " | ".join(row) + " |")

    return lines


# --------------------------------------------------------------------------
# Gate A: agent_frozen_reasoning_seeded vs agent_no_memory and bo_warm
# --------------------------------------------------------------------------

def gate_a(stats: dict) -> list[str]:
    lines = ["## Pilot A gate: agent_frozen_reasoning_seeded vs agent_no_memory and bo_warm\n",
             "Per-scenario, the seeded condition (1) beats agent_no_memory if it reaches "
             "feasibility in more reps OR has a lower median best-d_BL@50, and (2) "
             "matches/beats bo_warm if its median best-d_BL@50 is <= bo_warm's "
             "(budget-matched metric; ties count as match). Spec gate: PASS requires "
             "BOTH clauses on >= 2/3 scenarios.\n"]

    def _ok(v):
        return v is not None and v == v

    wins_nm = wins_bw = n_scen = 0
    for scen in CANONICAL_SCENARIOS:
        seeded = stats.get((scen, "agent_frozen_reasoning_seeded"))
        nomem = stats.get((scen, "agent_no_memory"))
        warm = stats.get((scen, "bo_warm"))
        if not seeded or not nomem or not warm:
            lines.append(f"- **{scen}**: insufficient data")
            continue
        n_scen += 1
        s_dbl = seeded.get("dbl50_median")
        n_dbl = nomem.get("dbl50_median")
        w_dbl = warm.get("dbl50_median")
        nm_win = (seeded["s2f_k"] > nomem["s2f_k"]) or (
            _ok(s_dbl) and _ok(n_dbl) and s_dbl < n_dbl)
        bw_win = _ok(s_dbl) and _ok(w_dbl) and s_dbl <= w_dbl
        wins_nm += int(nm_win)
        wins_bw += int(bw_win)
        fmt = lambda v: f"{v:.2f}" if _ok(v) else "n/a"
        lines.append(
            f"- **{scen}**: vs no-memory reach {seeded['s2f_k']}/{seeded['s2f_n']} vs "
            f"{nomem['s2f_k']}/{nomem['s2f_n']}, dbl@50 {fmt(s_dbl)} vs {fmt(n_dbl)} -> "
            f"{'WIN' if nm_win else 'no win'}; vs bo_warm dbl@50 {fmt(w_dbl)} -> "
            f"{'match/beat' if bw_win else 'worse'}")

    if n_scen == 0:
        overall = "insufficient data"
    elif wins_nm >= 2 and wins_bw >= 2:
        overall = "gate PASS"
    else:
        overall = "gate FAIL"
    lines.append(f"\n**Pilot A overall: {overall}** (beats no-memory {wins_nm}/{n_scen}; "
                 f"matches/beats bo_warm {wins_bw}/{n_scen})")
    return lines


# --------------------------------------------------------------------------
# Gate B: bo_warm_agent vs bo_warm
# --------------------------------------------------------------------------

def gate_b(stats: dict) -> list[str]:
    lines = ["## Pilot B gate: bo_warm_agent vs bo_warm\n",
             "Per-scenario: agent-seeded wins if its median sims-to-feasible "
             "(censored) OR its median best_dbl@50 beats bo_warm's (lower is "
             "better for both). Overall gate PASS requires a win in >=2/3 of "
             "{near, mid, far}.\n"]
    wins = 0
    scens_with_data = 0
    for scen in CANONICAL_SCENARIOS:
        a = stats.get((scen, "bo_warm_agent"))
        b = stats.get((scen, "bo_warm"))
        if not a or not b:
            lines.append(f"- **{scen}**: insufficient data")
            continue
        scens_with_data += 1
        s2f_win = (a["s2f_median"] == a["s2f_median"] and b["s2f_median"] == b["s2f_median"]
                   and a["s2f_median"] < b["s2f_median"])
        dbl_win = (a["dbl50_median"] is not None and b["dbl50_median"] is not None
                   and a["dbl50_median"] < b["dbl50_median"])
        agent_better = s2f_win or dbl_win
        if agent_better:
            wins += 1
        verdict = "bo_warm_agent better" if agent_better else "bo_warm better/tie"
        lines.append(
            f"- **{scen}**: s2f {a['s2f_median']:.0f} vs {b['s2f_median']:.0f}; "
            f"dbl@50 {a['dbl50_median'] if a['dbl50_median'] is not None else 'n/a'} vs "
            f"{b['dbl50_median'] if b['dbl50_median'] is not None else 'n/a'} -> {verdict}"
        )

    if scens_with_data == 0:
        overall = "insufficient data"
    elif wins >= 2:
        overall = "gate PASS"
    elif scens_with_data < len(CANONICAL_SCENARIOS):
        overall = "insufficient data"
    else:
        overall = "gate FAIL"
    lines.append(f"\n**Pilot B overall: {overall}** ({wins}/{scens_with_data} scenarios "
                 f"with data won, {len(CANONICAL_SCENARIOS)} scenarios total)")
    return lines


# --------------------------------------------------------------------------
# Gate V3: agent_v3 (auto-seed + GP-EI surrogate skill + continuation)
# vs bo_warm — the beat-BO headline gate.
# --------------------------------------------------------------------------

def _gate_vs_bo_warm(stats: dict, method: str, title: str,
                     baselines: list[str]) -> list[str]:
    """Generic beat-BO gate: ``method`` vs bo_warm on median best_dbl@50
    (win on <=), PASS >=2/3 canonical scenarios. ``baselines`` are extra
    methods whose dbl@50 is shown for context."""
    lines = [f"## {title}\n",
             "Headline: median best_dbl@50 (budget-matched, lower is better); "
             f"{method} wins a scenario on dbl@50 <= bo_warm's. Censored "
             "sims-to-feasible shown as secondary (cross-cap: agent 50 vs BO "
             "300 — not directly comparable). Overall PASS requires >=2/3 of "
             "{near, mid, far}. Continuation adds LLM turns, never sims, so "
             "dbl@50 stays budget-matched.\n"]
    wins = 0
    scens_with_data = 0
    for scen in CANONICAL_SCENARIOS:
        a = stats.get((scen, method))
        b = stats.get((scen, "bo_warm"))
        if not a or not b:
            lines.append(f"- **{scen}**: insufficient data")
            continue
        scens_with_data += 1
        dbl_win = (a["dbl50_median"] is not None and b["dbl50_median"] is not None
                   and a["dbl50_median"] <= b["dbl50_median"])
        if dbl_win:
            wins += 1
        verdict = f"{method} wins" if dbl_win else "bo_warm better"
        ctx = []
        for base in baselines:
            c = stats.get((scen, base))
            if c and c.get("dbl50_median") is not None:
                ctx.append(f"{base} {c['dbl50_median']:.2f}")
        ctx_str = f" ({', '.join(ctx)})" if ctx else ""
        lines.append(
            f"- **{scen}**: dbl@50 "
            f"{a['dbl50_median'] if a['dbl50_median'] is not None else 'n/a'} vs "
            f"{b['dbl50_median'] if b['dbl50_median'] is not None else 'n/a'}; "
            f"s2f {a['s2f_median']:.0f} vs {b['s2f_median']:.0f} "
            f"-> {verdict}{ctx_str}"
        )

    if scens_with_data == 0:
        overall = "insufficient data"
    elif wins >= 2:
        overall = "gate PASS"
    elif scens_with_data < len(CANONICAL_SCENARIOS):
        overall = "insufficient data"
    else:
        overall = "gate FAIL"
    lines.append(f"\n**{title.split(':')[0]} overall: {overall}** "
                 f"({wins}/{scens_with_data} scenarios with data won, "
                 f"{len(CANONICAL_SCENARIOS)} scenarios total)")
    return lines


def gate_v4(stats: dict) -> list[str]:
    return _gate_vs_bo_warm(
        stats, "agent_v4",
        "V4 gate: agent_v4 (warm burst + surrogate-first) vs bo_warm",
        baselines=["agent_v3", "agent_seeded_auto"])


def gate_v5(stats: dict) -> list[str]:
    return _gate_vs_bo_warm(
        stats, "agent_v5",
        "V5 gate: agent_v5 (adaptive widen-on-plateau) vs bo_warm",
        baselines=["agent_v4", "agent_v3"])


def gate_v6(stats: dict) -> list[str]:
    return _gate_vs_bo_warm(
        stats, "agent_v6",
        "V6 gate: agent_v6 (boundary-aware adaptive) vs bo_warm",
        baselines=["agent_v5", "agent_v4", "agent_v3"])


def gate_v7(stats: dict) -> list[str]:
    return _gate_vs_bo_warm(
        stats, "agent_v7",
        "V7 gate: agent_v7 (merit-anchored boundary) vs bo_warm",
        baselines=["agent_v6", "agent_v5", "agent_v3"])


def gate_v8(stats: dict) -> list[str]:
    return _gate_vs_bo_warm(
        stats, "agent_v8",
        "V8 gate: agent_v8 (gradient boundary crossing) vs bo_warm",
        baselines=["agent_v7", "agent_v6", "agent_v3"])


def gate_v9(stats: dict) -> list[str]:
    return _gate_vs_bo_warm(
        stats, "agent_v9",
        "V9 gate: agent_v9 (deficit-scaled ladder) vs bo_warm",
        baselines=["agent_v8", "agent_v7", "agent_v3"])


def gate_v10(stats: dict) -> list[str]:
    return _gate_vs_bo_warm(
        stats, "agent_v10",
        "V10 gate: agent_v10 (dual-basin mix) vs bo_warm",
        baselines=["agent_v9", "agent_v8", "agent_v5"])


def gate_v11(stats: dict) -> list[str]:
    return _gate_vs_bo_warm(
        stats, "agent_v11",
        "V11 gate: agent_v11 (crossing-provenance refine gate) vs bo_warm",
        baselines=["agent_v10", "agent_v9", "agent_v5"])


def gate_v3(stats: dict) -> list[str]:
    lines = ["## V3 gate: agent_v3 vs bo_warm (beat-BO headline)\n",
             "Headline: median best_dbl@50 (budget-matched, lower is better); "
             "agent_v3 wins a scenario on dbl@50 <= bo_warm's. Censored "
             "sims-to-feasible shown as secondary (cross-cap: agent 50 vs BO "
             "300 — not directly comparable). Overall PASS requires >=2/3 of "
             "{near, mid, far}. Continuation adds LLM turns, never sims, so "
             "dbl@50 stays budget-matched.\n"]
    wins = 0
    scens_with_data = 0
    for scen in CANONICAL_SCENARIOS:
        a = stats.get((scen, "agent_v3"))
        b = stats.get((scen, "bo_warm"))
        v2 = stats.get((scen, "agent_seeded_auto"))
        if not a or not b:
            lines.append(f"- **{scen}**: insufficient data")
            continue
        scens_with_data += 1
        dbl_win = (a["dbl50_median"] is not None and b["dbl50_median"] is not None
                   and a["dbl50_median"] <= b["dbl50_median"])
        if dbl_win:
            wins += 1
        verdict = "agent_v3 wins" if dbl_win else "bo_warm better"
        v2_str = ""
        if v2 and v2.get("dbl50_median") is not None:
            v2_str = f" (v2 seeded_auto dbl@50 {v2['dbl50_median']:.2f})"
        lines.append(
            f"- **{scen}**: dbl@50 "
            f"{a['dbl50_median'] if a['dbl50_median'] is not None else 'n/a'} vs "
            f"{b['dbl50_median'] if b['dbl50_median'] is not None else 'n/a'}; "
            f"s2f {a['s2f_median']:.0f} vs {b['s2f_median']:.0f} "
            f"-> {verdict}{v2_str}"
        )

    if scens_with_data == 0:
        overall = "insufficient data"
    elif wins >= 2:
        overall = "gate PASS"
    elif scens_with_data < len(CANONICAL_SCENARIOS):
        overall = "insufficient data"
    else:
        overall = "gate FAIL"
    lines.append(f"\n**V3 overall: {overall}** ({wins}/{scens_with_data} scenarios "
                 f"with data won, {len(CANONICAL_SCENARIOS)} scenarios total)")
    return lines


# --------------------------------------------------------------------------
# Gate C: near solve check + waypoints vs bo_cold on far/mid
# --------------------------------------------------------------------------

def _any_feasible_near(bo_data, agent_records) -> str:
    scen = "lqdg_interposed_near"
    best = None  # (method, sims)
    n_checked = 0
    for (s, m), bo in bo_data.items():
        if s != scen:
            continue
        for p in bo["per_seed"]:
            n_checked += 1
            sv = p.get("sims_to_feasible")
            if sv is not None and (best is None or sv < best[1]):
                best = (m, sv)
    for (s, m), records in agent_records.items():
        if s != scen:
            continue
        for r in records:
            n_checked += 1
            sv = r.get("sims_to_feasible")
            if sv is not None and (best is None or sv < best[1]):
                best = (m, sv)
    if best is None:
        return f"No method reached feasibility on {scen} ({n_checked} runs checked)."
    return f"**{best[0]}** reached feasibility on {scen} in {best[1]} sims (fastest of {n_checked} runs checked)."


def gate_c(stats: dict, bo_data, agent_records) -> list[str]:
    lines = ["## Pilot C gate\n",
             "### (a) Near solve check\n"]
    lines.append(_any_feasible_near(bo_data, agent_records))

    lines.append("\n### (b) agent_waypoints / bo_waypoints vs bo_cold on far + mid\n")
    lines.append("A (scenario, waypoints-method) pair is a win if its median "
                 "best-d_BL@50 (budget-matched, keep-out-safe) beats bo_cold's on "
                 "the same scenario. Censored sims-to-feasible is NOT used here: "
                 "the methods have different budgets (agent sim_cap 50 vs BO 300), "
                 "so cross-cap censored medians are not comparable — a lower cap "
                 "would win by construction. "
                 "Verdict: gate PASS if >=1 win is observed anywhere in "
                 "{far, mid} x {agent_waypoints, bo_waypoints}.\n")
    far_mid = [s for s in CANONICAL_SCENARIOS if _tier(s) in ("far", "mid")]
    wins = 0
    comparisons = 0
    for scen in far_mid:
        cold = stats.get((scen, "bo_cold"))
        for method in ("agent_waypoints", "bo_waypoints"):
            m = stats.get((scen, method))
            if not cold or not m:
                lines.append(f"- **{scen}** / {method}: insufficient data")
                continue
            m_dbl = m.get("dbl50_median")
            c_dbl = cold.get("dbl50_median")
            if (m_dbl is None or c_dbl is None
                    or m_dbl != m_dbl or c_dbl != c_dbl):   # None/NaN guard
                lines.append(f"- **{scen}** / {method}: insufficient data "
                             f"(no keep-out-safe evals within budget)")
                continue
            comparisons += 1
            win = m_dbl < c_dbl
            if win:
                wins += 1
            verdict = "beats bo_cold" if win else "does not beat bo_cold"
            lines.append(f"- **{scen}** / {method}: dbl@50 {m_dbl:.2f} vs "
                         f"bo_cold {c_dbl:.2f} -> {verdict}")

    if comparisons == 0:
        overall = "insufficient data"
    elif wins >= 1:
        overall = "gate PASS"
    else:
        overall = "gate FAIL"
    lines.append(f"\n**Pilot C(b) overall: {overall}** ({wins}/{comparisons} comparisons won)")
    return lines


# --------------------------------------------------------------------------
# Audit section
# --------------------------------------------------------------------------

def render_audit(backends, excluded_error_count, turn_capped_count, skipped_files) -> list[str]:
    lines = ["## Backend + exclusion audit\n",
             f"- LLM backends seen across agent records: `{sorted(backends)}`",
             f"- Agent records EXCLUDED as failed runs (non-null error, not a "
             f"turn-cap): {excluded_error_count}",
             f"- Agent records KEPT as valid turn-capped runs (error contains "
             f"\"{TURN_CAP_MARKER}\"): {turn_capped_count}"]
    if skipped_files:
        lines.append(f"- Run files skipped (unparseable / unrecognized): {len(skipped_files)}")
        for name, reason in skipped_files:
            lines.append(f"  - `{name}`: {reason}")
    else:
        lines.append("- Run files skipped (unparseable / unrecognized): 0")
    return lines


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", type=Path, default=ROOT / "results" / "transfer" / "runs")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "transfer" / "PILOTS.md")
    args = ap.parse_args()

    runs_dir = args.runs_dir
    if not runs_dir.exists():
        print(f"[analyze_pilots] runs dir {runs_dir} does not exist yet — writing "
              f"empty report", flush=True)
        runs_dir.mkdir(parents=True, exist_ok=True)

    bo_data, agent_records, backends, excluded_error_count, turn_capped_count, skipped_files = (
        load_runs(runs_dir))

    print(f"[analyze_pilots] BO cells: {len(bo_data)}, agent cells: {len(agent_records)}")
    print(f"[analyze_pilots] llm_backend values seen: {sorted(backends)}")
    print(f"[analyze_pilots] agent records excluded (error, non-turn-cap): "
          f"{excluded_error_count}")
    print(f"[analyze_pilots] agent records kept (turn-capped, valid): {turn_capped_count}")
    if skipped_files:
        print(f"[analyze_pilots] skipped {len(skipped_files)} unreadable/unrecognized files: "
              f"{skipped_files}")

    stats = build_stats(bo_data, agent_records)

    scenarios_present = sorted(
        {s for (s, _m) in stats.keys()},
        key=lambda s: (_tier_rank(s), s),
    )
    methods_present = [m for m in METHOD_ORDER
                       if any((s, m) in stats for s in scenarios_present)]

    lines = ["# Pilot battery results (transfer study)\n",
             f"Runs dir: `{runs_dir}`\n",
             f"Scenarios with data: {scenarios_present or 'none yet'}\n",
             f"Methods with data: {methods_present or 'none yet'}\n"]

    if not methods_present:
        lines.append("\nNo run data found yet — this report will fill in as "
                     "results/transfer/runs/ populates.\n")
    else:
        lines += render_tables(stats, scenarios_present, methods_present)
        lines.append("")
        lines += gate_a(stats)
        lines.append("")
        lines += gate_b(stats)
        lines.append("")
        lines += gate_c(stats, bo_data, agent_records)
        lines.append("")
        lines += gate_v3(stats)
        lines.append("")
        lines += gate_v4(stats)
        lines.append("")
        lines += gate_v5(stats)
        lines.append("")
        lines += gate_v6(stats)
        lines.append("")
        lines += gate_v7(stats)
        lines.append("")
        lines += gate_v8(stats)
        lines.append("")
        lines += gate_v9(stats)
        lines.append("")
        lines += gate_v10(stats)
        lines.append("")
        lines += gate_v11(stats)

    lines.append("")
    lines += render_audit(backends, excluded_error_count, turn_capped_count, skipped_files)

    out_text = "\n".join(lines) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(out_text)
    print(f"\n[analyze_pilots] wrote {args.out}")
    print(out_text)


if __name__ == "__main__":
    main()
