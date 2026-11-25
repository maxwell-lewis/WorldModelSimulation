#!/usr/bin/env python
"""Supervisory live arm vs config-only study: writes results/LIVE_REPORT.md.

Per scenario:
- live and live_imagine: captures / feasible over flights, median checkpoints,
  reconfigurations, imagine calls, unknown tool calls, wall minutes, router picks;
- specialist picks per arm;
- config-only reference:
  - first-sim capture share over conditions A-D, reps 0-5 (deploy without
    tuning; trace[0] of each record);
  - capture within 50 sims, per condition;
- default-config flight (no agent).

One error rule on both sides: records with `error` set are skipped (counted per
side); study records without a `trace` are reported as dropped. Missing keys
count as 0. The live table also reports median d_BG_min of captures, the
checkpoint trigger mix, median checkpoint spacing and early-ended supervision.
"""
from __future__ import annotations

import collections
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.study_lib import CONDITIONS, SCENARIO_ORDER  # noqa: E402
from live.session import LiveSession  # noqa: E402

AD = [c for c in CONDITIONS if c != "router_with_playbook"]


def load(d: Path) -> list[dict]:
    out = []
    for f in sorted(d.glob("*.json")):
        try:
            r = json.loads(f.read_text())
        except (ValueError, OSError):
            continue
        if isinstance(r, dict):
            out.append(r)
    return out


def captured_sim(t) -> bool:
    if not isinstance(t, dict):
        return False
    return t.get("d_BL_min", 1e9) < 1.0 and t.get("d_BG_min", 0.0) >= 80.0


def _med(rs: list[dict], key: str) -> float:
    vals = [r.get(key) or 0 for r in rs]
    return st.median(vals)


def _sum(rs: list[dict], key: str) -> int:
    return int(sum(r.get(key) or 0 for r in rs))


def ended_early(r: dict) -> bool:
    """Supervision ended early: the conversation stopped (reply without a tool call,
    or the turn budget ran out) while the flight was still running.

    Heuristic from the checkpoints: Flight.finish() flies the rest of the flight
    after the agent stops, so the last logged checkpoint is not the end of the
    flight (last t < t_end_s). Excluded: the checkpoint cap was hit (n_checkpoints
    >= cap, or an auto "cap" entry, which means the cap, not the agent, ended
    supervision). With no checkpoints at all and a flight that ran, it counts."""
    cps = r.get("checkpoints") or []
    cap = r.get("checkpoint_cap") or 25
    if len(cps) >= cap or any(c.get("auto") == "cap" for c in cps):
        return False
    last_t = float(cps[-1].get("t") or 0.0) if cps else 0.0
    return float(r.get("t_end_s") or 0.0) > last_t + 1e-6


def main() -> int:
    live = {arm: load(ROOT / "results" / d) for arm, d in
            (("live", "live_runs"), ("live_imagine", "live_runs_imagine"))}
    errors = {"live": 0, "study": 0}
    study_all = [r for r in load(ROOT / "results" / "agent_runs")]
    study = [r for r in study_all if not r.get("error")]
    errors["study"] = len(study_all) - len(study)
    no_trace = sum(1 for r in study if not r.get("trace"))
    lines = ["# Supervisory live arm vs config-only", ""]
    lines += ["| Scenario | Arm | Flights | Captured | Feasible | Median checkpoints | "
              "Median reconfigs | Imagine calls | Unknown tool calls | Median wall (min) | "
              "Median d_BG_min of captures (m) | Median checkpoint spacing (s) | "
              "Supervision ended early | Trigger mix |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    picks_rows = []
    for scen in SCENARIO_ORDER:
        for arm, recs in live.items():
            scen_recs = [r for r in recs if r.get("scenario") == scen]
            rs = [r for r in scen_recs if not r.get("error")]
            errors["live"] += len(scen_recs) - len(rs)
            if not rs:
                continue
            picks = collections.Counter(r.get("specialist") or "?" for r in rs)
            caps = [r for r in rs if r.get("captured")]
            dbg = (f"{st.median(r['d_BG_min'] for r in caps if r.get('d_BG_min') is not None):.0f}"
                   if any(r.get("d_BG_min") is not None for r in caps) else "-")
            gaps = [b["t"] - a["t"] for r in rs for a, b in
                    zip(r.get("checkpoints") or [], (r.get("checkpoints") or [])[1:])]
            spacing = f"{st.median(gaps):.0f}" if gaps else "-"
            mix = collections.Counter(c.get("trigger") or "?" for r in rs
                                      for c in r.get("checkpoints") or [])
            mix_s = ", ".join(f"{k} {v}" for k, v in mix.most_common()) or "-"
            early = sum(ended_early(r) for r in rs)
            lines.append(
                f"| {scen} | {arm} | {len(rs)} | {sum(bool(r.get('captured')) for r in rs)} | "
                f"{sum(bool(r.get('feasible')) for r in rs)} | {_med(rs, 'n_checkpoints'):.0f} | "
                f"{_med(rs, 'reconfigurations'):.0f} | {_sum(rs, 'imagine_calls')} | "
                f"{_sum(rs, 'unknown_tool_calls')} | {_med(rs, 'elapsed_s') / 60:.1f} | "
                f"{dbg} | {spacing} | {early} | {mix_s} |")
            picks_rows.append(f"| {scen} | {arm} | "
                              f"{', '.join(f'{k} {v}' for k, v in picks.most_common())} |")
    lines += ["", f"Error records skipped: live {errors['live']}, config-only study {errors['study']}",
              f"Config-only records without a trace (dropped from first-sim counts): {no_trace}", "", "## Specialist picks", "",
              "| Scenario | Arm | Picks |", "| --- | --- | --- |"] + picks_rows
    lines += ["", "## Config-only reference", "",
              "| Scenario | A-D first-sim captures | Capture within 50 sims (per condition) | Default flight |",
              "| --- | --- | --- | --- |"]
    for scen in SCENARIO_ORDER:
        ad = [r for r in study if r.get("scenario") == scen and r.get("condition") in AD
              and r.get("rep", 99) < 6 and r.get("trace")]
        first = sum(captured_sim(r["trace"][0]) for r in ad)
        per = []
        for c in CONDITIONS:
            rs = [r for r in study if r.get("scenario") == scen and r.get("condition") == c
                  and (r.get("rep", 99) < 6 or c == "router_with_playbook")]
            if rs:
                per.append(f"{c.split('_')[0]} {sum(r.get('sims_to_target') is not None for r in rs)}/{len(rs)}")
        s = LiveSession(scen)
        rep = s.advance(float("inf"))
        dflt = "capture" if (rep["d_bl_min"] < 1.0 and rep["d_bg_min"] >= 80.0) else (
            f"miss (d_BL_min {rep['d_bl_min']:.1f} m, d_BG_min {rep['d_bg_min']:.1f} m)")
        lines.append(f"| {scen} | {first}/{len(ad)} | {'; '.join(per)} | {dflt} |")
    out = ROOT / "results" / "LIVE_REPORT.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
