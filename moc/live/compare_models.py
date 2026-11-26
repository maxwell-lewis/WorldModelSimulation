#!/usr/bin/env python
"""Compare live-supervision flights across supervisor models.

Reads the live records of each arm and writes results/LIVE_MODELS_REPORT.md:
local qwen at the overnight cadence (results/live_runs, arm "live"), local qwen
at the fast cadence (results/live_runs_fast) and Opus 5.5 through fly_cli at the
fast cadence (results/live_runs_claude). The default-settings flight (no
supervisor) is the reference row for each scenario.
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from live.session import LiveSession  # noqa: E402

SCENARIOS = ["pd", "lqdg", "lqdg_defender_easy", "lqdg_hybrid", "lqdg_defender_hard"]
ARMS = [  # (label, directory, arm field, checkpoint spacing)
    ("qwen, 20-120 s", "live_runs", "live", "agent-set, 60 s default"),
    ("qwen, 20-30 s", "live_runs_fast", "live", "20-30 s"),
    ("Opus 5.5, 20-30 s", "live_runs_claude", "live_claude", "20-30 s"),
    ("Opus 5.5 + notes, 20-30 s", "live_runs_claude_mem", "live_claude_mem",
     "20-30 s; reads earlier pilots' notes"),
]
KEEP_OUT_M = 80.0


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def rate(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} [{100 * lo:.0f}-{100 * hi:.0f}%]"


def first_change_t(rec: dict):
    prev = 0.0
    for c in rec.get("checkpoints") or []:
        if c.get("changes"):
            return prev
        prev = c["t"]
    return None


def load(dirname: str, arm: str) -> list[dict]:
    out = []
    for f in sorted((ROOT / "results" / dirname).glob("*.json")):
        r = json.loads(f.read_text())
        if r.get("arm") == arm and not r.get("error"):
            out.append(r)
    return out


def med(xs, fmt="{:.1f}"):
    xs = [x for x in xs if x is not None]
    return fmt.format(st.median(xs)) if xs else "-"


def main() -> None:
    arms = {label: load(d, a) for label, d, a, _ in ARMS}
    lines = ["# Live supervision: supervisor model comparison", "",
             "Feasible = d_BL_min <= 5 m and d_BG_min >= 80 m (the study's headline bar); "
             "capture = d_BL_min < 1 m. Breach = d_BG_min < 80 m. Each Opus flight is a fresh "
             "Claude Code subagent (no memory across flights) flying through `live/fly_fast.sh`; "
             "it sees the same briefing as the local model, without the imagine tool and with a "
             "thrust-free `propagate` look-ahead instead. First change = flight time of the "
             "first `set_controller` that changed a setting, median over flights that made one; "
             "the qwen imagine arm (`results/live_runs_imagine`) is in LIVE_REPORT.md.", "",
             "## Arms", "", "| Arm | Records | Checkpoint spacing |", "| --- | --- | --- |"]
    for label, d, _, spacing in ARMS:
        lines.append(f"| {label} | `results/{d}` ({len(arms[label])}) | {spacing} |")

    lines += ["", "## Pooled over scenarios", "",
              "| Arm | Flights | Feasible | Captured | Breaches | Median d_BL_min (m) | "
              "Median reconfigs | Median first change (s) |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for label, *_ in ARMS:
        rs = arms[label]
        lines.append(
            f"| {label} | {len(rs)} | {rate(sum(bool(r['feasible']) for r in rs), len(rs))} | "
            f"{sum(bool(r['captured']) for r in rs)} | "
            f"{sum(r['d_BG_min'] < KEEP_OUT_M for r in rs)} | "
            f"{med([r['d_BL_min'] for r in rs])} | {med([r['reconfigurations'] for r in rs], '{:.0f}')} | "
            f"{med([first_change_t(r) for r in rs], '{:.0f}')} |")

    lines += ["", "## Per scenario", "",
              "| Scenario | Arm | Flights | Feasible | Breaches | Median d_BL_min (m) | "
              "Best d_BL_min (m) | Median d_BG_min (m) | Median reconfigs | Median first change (s) |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for scen in SCENARIOS:
        rep = LiveSession(scen).advance(float("inf"))
        lines.append(f"| {scen} | default settings | 1 | "
                     f"{int(rep['d_bl_min'] <= 5 and rep['d_bg_min'] >= KEEP_OUT_M)}/1 | "
                     f"{int(rep['d_bg_min'] < KEEP_OUT_M)} | {rep['d_bl_min']:.1f} | "
                     f"{rep['d_bl_min']:.1f} | {rep['d_bg_min']:.1f} | 0 | - |")
        for label, *_ in ARMS:
            rs = [r for r in arms[label] if r["scenario"] == scen]
            if not rs:
                continue
            lines.append(
                f"| {scen} | {label} | {len(rs)} | {sum(bool(r['feasible']) for r in rs)}/{len(rs)} | "
                f"{sum(r['d_BG_min'] < KEEP_OUT_M for r in rs)} | "
                f"{med([r['d_BL_min'] for r in rs])} | {min(r['d_BL_min'] for r in rs):.1f} | "
                f"{med([r['d_BG_min'] for r in rs])} | "
                f"{med([r['reconfigurations'] for r in rs], '{:.0f}')} | "
                f"{med([first_change_t(r) for r in rs], '{:.0f}')} |")

    lines += ["", "## Opus flights", "",
              "| Scenario | Rep | d_BL_min (m) | d_BG_min (m) | Feasible | Reconfigs | First change (s) |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in sorted(arms[ARMS[2][0]], key=lambda r: (SCENARIOS.index(r["scenario"]), r["rep"])):
        fc = first_change_t(r)
        lines.append(f"| {r['scenario']} | {r['rep']} | {r['d_BL_min']:.1f} | {r['d_BG_min']:.1f} | "
                     f"{'yes' if r['feasible'] else 'no'} | {r['reconfigurations']} | "
                     f"{'-' if fc is None else f'{fc:.0f}'} |")

    mem = arms[ARMS[3][0]]
    if mem:
        nomem = {r["scenario"]: r for r in arms[ARMS[2][0]] if r["rep"] == 5}
        lines += ["", "## Notes chains (Opus + notes)", "",
                  "Each scenario is one chain. Flight 1 is the no-notes rep-5 flight, whose own "
                  "final report seeds `results/live_runs_claude_mem/notes/{scenario}.md`; each later "
                  "pilot reads the file and appends its notes for the next. Cells: d_BL_min / "
                  "d_BG_min (m); F = feasible, C = captured, B = keep-out breach.", "",
                  "| Scenario | Flight 1 (no notes) | Flight 2 | Flight 3 | Flight 4 | Flight 5 |",
                  "| --- | --- | --- | --- | --- | --- |"]

        def cell(r):
            tag = "".join(t for t, on in (("C", r["captured"]), ("F", r["feasible"]),
                                          ("B", r["d_BG_min"] < KEEP_OUT_M)) if on)
            return f"{r['d_BL_min']:.1f} / {r['d_BG_min']:.0f}" + (f" {tag}" if tag else "")
        for scen in SCENARIOS:
            chain = [nomem.get(scen)] + [next((r for r in mem if r["scenario"] == scen
                                               and r["rep"] == k), None) for k in range(1, 5)]
            lines.append(f"| {scen} | " + " | ".join(cell(r) if r else "-" for r in chain) + " |")

    out = ROOT / "results" / "LIVE_MODELS_REPORT.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
