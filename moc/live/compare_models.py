#!/usr/bin/env python
"""Compare live-supervision flights across supervisor models.

Reads the live records of each arm and writes results/LIVE_MODELS_REPORT.md:
local qwen at the overnight cadence (results/live_runs, arm "live"), local qwen
at the fast cadence (results/live_runs_fast) and Opus 5.5 through fly_cli at the
fast cadence (results/live_runs_claude), Opus with per-scenario notes chains
(results/live_runs_claude_mem), and Opus on jittered held-out starts with and
without the frozen notes (results/live_runs_claude_ic), and Opus flying blind
(Guard law not named; unseen and switching Guards) with and without the
universal notes (results/live_runs_claude_blind). The default-settings
flight (no supervisor) is the reference row for each scenario.
"""
from __future__ import annotations

import functools
import json
import re
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from live import scripted_pass  # noqa: E402
from live.session import LIVE_SCENARIOS, LiveSession  # noqa: E402

SCENARIOS = ["pd", "lqdg", "lqdg_defender_easy", "lqdg_hybrid", "lqdg_defender_hard"]
BLIND_SCENARIOS = SCENARIOS + list(LIVE_SCENARIOS)
ARMS = [  # (label, directory, arm field, checkpoint spacing)
    ("qwen, 20-120 s", "live_runs", "live", "agent-set, 60 s default"),
    ("qwen, 20-30 s", "live_runs_fast", "live", "20-30 s"),
    ("Opus 5.5, 20-30 s", "live_runs_claude", "live_claude", "20-30 s"),
    ("Opus 5.5 + notes, 20-30 s", "live_runs_claude_mem", "live_claude_mem",
     "20-30 s; reads earlier pilots' notes"),
    ("Opus 5.5, new starts", "live_runs_claude_ic", "live_claude_ic",
     "20-30 s; jittered Lady/Guard start (ic_seed), no notes"),
    ("Opus 5.5 + frozen notes, new starts", "live_runs_claude_ic", "live_claude_ic_notes",
     "20-30 s; jittered start, reads the frozen chain notes"),
    ("Opus 5.5 + playbook, new starts", "live_runs_claude_ic", "live_claude_ic_playbook",
     "20-30 s; jittered start, reads a <=25-line playbook distilled from the notes"),
    ("Opus 5.5, blind", "live_runs_claude_blind", "live_claude_blind",
     "20-30 s; jittered start, Guard law not named, imagine + guard_fit, no notes"),
    ("Opus 5.5 + universal notes, blind", "live_runs_claude_blind", "live_claude_blind_notes",
     "20-30 s; as blind, reads one notes file covering all known Guards"),
    ("Opus 5.5 + growing notes, blind (sentinel)", "live_runs_claude_blind",
     "live_claude_blind_chain",
     "20-30 s; as blind, universal notes plus blind pilots' own reports, appended flight by flight"),
    ("Opus 5.5 + universal notes v2, blind", "live_runs_claude_blind", "live_claude_blind_v2",
     "20-30 s; as blind, second edition of the notes (grown notes curated, Guard re-check rule)"),
    ("Opus 5.5 + universal notes + re-check rule, blind", "live_runs_claude_blind",
     "live_claude_blind_v1w",
     "20-30 s; as blind, first edition plus only the re-check rule (no notes on unseen Guards)"),
    ("Opus 5.5, blind, Guard in front", "live_runs_claude_blind", "live_claude_blind_btw",
     "20-30 s; as blind with no notes, the Guard starts between the Bandit and the Lady"),
    ("Opus 5.5 + universal notes v2, blind, Guard in front", "live_runs_claude_blind",
     "live_claude_blind_v2_btw",
     "20-30 s; as blind with the second edition, the Guard starts between the Bandit and the Lady"),
]
# A final report that names a law change, and the ways pilots say there was none.
NAMED_CHANGE = re.compile(r"chang|switch|->|\bthen\b|\buntil\b|after that", re.I)
NO_CHANGE = re.compile(r"no (sign of a |law )*change|never (switched|changed)", re.I)
KEEP_OUT_M = 80.0


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p for b and c discordant pairs."""
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def fisher(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher p for the table [[a, b], [c, d]]."""
    r1, r2, c1, n = a + b, c + d, a + c, a + b + c + d
    pr = lambda x: math.comb(r1, x) * math.comb(r2, c1 - x) / math.comb(n, c1)  # noqa: E731
    p0 = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, c1 - r2), min(r1, c1) + 1) if pr(x) <= p0 * (1 + 1e-9)))


HELD_OUT_SEED = 21      # seeds from here on: used by no notes file
HINDSIGHT_SEED = 41     # seeds from here on: starts chosen by live/scripted_pass.py --search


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


@functools.lru_cache(maxsize=None)
def scripted(scen: str, seed: int, geometry: str = "behind") -> dict:
    """The scripted fast pass (no language model) on one start."""
    return scripted_pass.fly(scen, seed, geometry)


def cell(r: dict) -> str:
    tag = "".join(t for t, on in (("C", r["captured"]), ("F", r["feasible"]),
                                  ("B", r["d_BG_min"] < KEEP_OUT_M)) if on)
    return f"{r['d_BL_min']:.1f} / {r['d_BG_min']:.0f}" + (f" {tag}" if tag else "")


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
    for scen in SCENARIOS:   # the blind arms' other Guards are in the blind table below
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

        for scen in SCENARIOS:
            chain = [nomem.get(scen)] + [next((r for r in mem if r["scenario"] == scen
                                               and r["rep"] == k), None) for k in range(1, 5)]
            lines.append(f"| {scen} | " + " | ".join(cell(r) if r else "-" for r in chain) + " |")

    ic_no, ic_notes, ic_pb = arms[ARMS[4][0]], arms[ARMS[5][0]], arms[ARMS[6][0]]
    if ic_no or ic_notes or ic_pb:
        lines += ["", "## New starts: no notes vs frozen notes vs playbook", "",
                  "Each row is one held-out start (`LiveSession(scenario, ic_seed)`: Lady and Guard "
                  "positions shifted up to 150 m per axis) that no flight in the notes used, so a "
                  "copied command timeline cannot work. Both arms fly the same start; the notes arm "
                  "reads a frozen copy of the chain notes (`results/live_runs_claude_ic/notes_frozen`) "
                  "and does not add to it. The playbook arm reads a <=25-line rules-only summary of the "
                  "same notes written by one summariser agent per scenario "
                  "(`results/live_runs_claude_ic/playbooks`). Cells as in the chain table.", "",
                  "| Scenario | Seed | Default settings | No notes | Frozen notes | Playbook |",
                  "| --- | --- | --- | --- | --- | --- |"]
        seeds = sorted({(r["scenario"], r["ic_seed"]) for r in ic_no + ic_notes + ic_pb},
                       key=lambda k: (SCENARIOS.index(k[0]), k[1]))
        for scen, seed in seeds:
            rep = LiveSession(scen, seed).advance(float("inf"))
            dflt = {"d_BL_min": rep["d_bl_min"], "d_BG_min": rep["d_bg_min"],
                    "captured": rep["d_bl_min"] < 1.0,
                    "feasible": rep["d_bl_min"] <= 5 and rep["d_bg_min"] >= KEEP_OUT_M}
            pick = lambda rs: next((r for r in rs if r["scenario"] == scen  # noqa: E731
                                    and r["ic_seed"] == seed), None)
            lines.append(f"| {scen} | {seed} | {cell(dflt)} | "
                         f"{cell(pick(ic_no)) if pick(ic_no) else '-'} | "
                         f"{cell(pick(ic_notes)) if pick(ic_notes) else '-'} | "
                         f"{cell(pick(ic_pb)) if pick(ic_pb) else '-'} |")

    bl_no, bl_notes = arms[ARMS[7][0]], arms[ARMS[8][0]]
    if bl_no or bl_notes:
        lines += ["", "## Blind Guard: no notes vs universal notes", "",
                  "The briefing names neither the scenario nor the Guard's law and says the law "
                  "may change. `sentinel` and `zem_dg` are laws no note covers; the `switch_*` "
                  "Guards change law once (`switch_def_lqdg`: defender to lqdg when the Bandit is "
                  "within 400 m of the Lady; `switch_pd_hybrid`: pd to hybrid at 300 s; the `_tNN` "
                  "ones change at NN s, before a first fast pass can arrive). Pilots have `imagine` (world model, 4 calls) "
                  "and `guard_fit` (observed Guard thrust against the five known laws). The notes "
                  "arm reads `results/live_runs_claude_ic/notes_universal.md`, written by one "
                  "curator agent from the five per-scenario notes files. Guess = the Guard the "
                  "pilot named in its final report. No oracle covers the four live-only Guards, "
                  "so a miss there may be a start that cannot be won. Cells as in the chain "
                  "table.", "",
                  "| Guard (hidden) | Seed | Default settings | Scripted pass | No notes | Guess | Universal notes | Guess |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        seeds = sorted({(r["scenario"], r["ic_seed"]) for r in bl_no + bl_notes},
                       key=lambda k: (BLIND_SCENARIOS.index(k[0]), k[1]))
        for scen, seed in seeds:
            rep = LiveSession(scen, seed).advance(float("inf"))
            dflt = {"d_BL_min": rep["d_bl_min"], "d_BG_min": rep["d_bg_min"],
                    "captured": rep["d_bl_min"] < 1.0,
                    "feasible": rep["d_bl_min"] <= 5 and rep["d_bg_min"] >= KEEP_OUT_M}
            row = [scen, str(seed), cell(dflt), cell(scripted(scen, seed))]
            for rs in (bl_no, bl_notes):
                r = next((r for r in rs if r["scenario"] == scen and r["ic_seed"] == seed), None)
                row += [cell(r) if r else "-",
                        (r.get("guard_guess") or "-").replace("|", "/") if r else "-"]
            lines.append("| " + " | ".join(row) + " |")

    chain = sorted(arms[ARMS[9][0]], key=lambda r: r["ic_seed"])
    if chain:
        lines += ["", "## Unseen Guard: notes that grow (sentinel)", "",
                  "A chain on the `sentinel` Guard, which no original note covers. The notes file is "
                  "the universal notes plus a section of blind pilots' own reports against Guards "
                  "that fit no known law (`results/live_runs_claude_ic/notes_universal_chain.md`). "
                  "It starts with the four such reports from the blind test above (two sentinel, "
                  "two zem_dg); each chain pilot flies a new start and its report is appended for "
                  "the next. Rows are in flight order. Pilots still do not know the Guard's name.", "",
                  "| Flight | Seed | Default settings | Scripted pass | Result | Capture time (s) | Guess |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for i, r in enumerate(chain, 1):
            rep = LiveSession(r["scenario"], r["ic_seed"]).advance(float("inf"))
            dflt = {"d_BL_min": rep["d_bl_min"], "d_BG_min": rep["d_bg_min"],
                    "captured": rep["d_bl_min"] < 1.0,
                    "feasible": rep["d_bl_min"] <= 5 and rep["d_bg_min"] >= KEEP_OUT_M}
            lines.append(f"| {i} | {r['ic_seed']} | {cell(dflt)} | {cell(scripted(r['scenario'], r['ic_seed']))} | {cell(r)} | "
                         f"{r['t_end_s']:.0f} | " if r["captured"] else
                         f"| {i} | {r['ic_seed']} | {cell(dflt)} | {cell(scripted(r['scenario'], r['ic_seed']))} | {cell(r)} | - | ")
            lines[-1] += (r.get("guard_guess") or "-").replace("|", "/") + " |"

    v2 = arms[ARMS[10][0]]
    if v2:
        lines += ["", "## Notes second edition, and a Guard that turns into the Lady-racer", "",
                  "The second edition (`results/live_runs_claude_ic/notes_universal_v2.md`) is the "
                  "grown notes above curated by one agent back into one file, with a rule to "
                  "re-run `guard_fit` during the flight. Rows pair it with the first edition on the "
                  "same start. In the `switch_*_sentinel_t80` rows the Guard flies a known law for "
                  "80 s and then the unseen `sentinel` law, which reaches the Lady before a first "
                  "fast pass can; the other rows check the second edition on starts the first "
                  "edition already flew. The middle column is the first edition with only the "
                  "re-check rule added (`notes_universal_v1w.md`): it separates that rule from "
                  "what the second edition says about Guards outside the five laws.", "",
                  "| Guard (hidden) | Seed | Default settings | Scripted pass | First edition | Guess | "
                  "First edition + re-check rule | Guess | Second edition | Guess |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        v1w = arms[ARMS[11][0]]
        for r in sorted(v2, key=lambda r: (BLIND_SCENARIOS.index(r["scenario"]), r["ic_seed"])):
            scen, seed = r["scenario"], r["ic_seed"]
            rep = LiveSession(scen, seed).advance(float("inf"))
            dflt = {"d_BL_min": rep["d_bl_min"], "d_BG_min": rep["d_bg_min"],
                    "captured": rep["d_bl_min"] < 1.0,
                    "feasible": rep["d_bl_min"] <= 5 and rep["d_bg_min"] >= KEEP_OUT_M}
            row = [scen, str(seed), cell(dflt), cell(scripted(scen, seed))]
            same = lambda rs: next((q for q in rs if q["scenario"] == scen  # noqa: E731
                                    and q["ic_seed"] == seed), None)
            for x in (same(bl_notes), same(v1w), r):
                row += [cell(x) if x else "-",
                        (x.get("guard_guess") or "-").replace("|", "/") if x else "-"]
            lines.append("| " + " | ".join(row) + " |")

    def default_cell(scen, seed, geometry="behind"):
        rep = LiveSession(scen, seed, geometry).advance(float("inf"))
        return cell({"d_BL_min": rep["d_bl_min"], "d_BG_min": rep["d_bg_min"],
                     "captured": rep["d_bl_min"] < 1.0,
                     "feasible": rep["d_bl_min"] <= 5 and rep["d_bg_min"] >= KEEP_OUT_M})

    v1w = arms[ARMS[11][0]]
    editions = (("No notes", bl_no), ("First edition", bl_notes),
                ("First edition + re-check rule", v1w), ("Second edition", v2))
    targets = (("sentinel", "Lady-racer (`sentinel`)"), ("zem", "Norm-capped interceptor (`zem_dg`)"))
    forced = lambda rs, key: [r for r in rs if r["scenario"].startswith("switch_")  # noqa: E731
                              and r["scenario"].endswith(f"_{key}_t80")]
    if any(forced(v2, key) for key, _ in targets):
        lines += ["", "## Law change at 80 s to a law the first edition does not describe, pooled", "",
                  "All `switch_*_t80` starts whose second law is outside the five known laws. "
                  "Seeds below 41 were kept only if a scripted fast pass, flown without "
                  "re-planning, was breached before reaching the Lady. Seeds 41 and above were "
                  "chosen by the hindsight search (next section) with no agent flight in view. "
                  "Seeds 21 and above were used by no notes file. Each cell: feasible flights "
                  "(95 % interval); flights whose final report names a law change.", "",
                  "| Second law | Scripted pass | " + " | ".join(n for n, _ in editions) + " |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for key, label in targets + (("", "Both"),):
            starts = sorted({(r["scenario"], r["ic_seed"]) for k, _ in targets if key in ("", k)
                             for r in forced(v2, k)})
            row = [label, rate(sum(scripted(*st_)["feasible"] for st_ in starts), len(starts))]
            for _, rs in editions:
                sel = [r for k, _ in targets if key in ("", k) for r in forced(rs, k)]
                named = sum(bool(NAMED_CHANGE.search(g)) and not NO_CHANGE.search(g)
                            for g in ((r.get("guard_guess") or "") for r in sel))
                row.append(f"{rate(sum(r['feasible'] for r in sel), len(sel))}; change named "
                           f"{named}/{len(sel)}" if sel else "-")
            lines.append("| " + " | ".join(row) + " |")

        def paired(rs_a, rs_b, key="", seed_min=0):
            """(a only, b only, pairs) over law-change starts both arms flew."""
            fa = {(r["scenario"], r["ic_seed"]): r["feasible"] for k, _ in targets if key in ("", k)
                  for r in forced(rs_a, k) if r["ic_seed"] >= seed_min}
            fb = {(r["scenario"], r["ic_seed"]): r["feasible"] for k, _ in targets if key in ("", k)
                  for r in forced(rs_b, k) if r["ic_seed"] >= seed_min}
            both = sorted(set(fa) & set(fb))
            return (sum(fa[k] and not fb[k] for k in both), sum(fb[k] and not fa[k] for k in both),
                    len(both))

        lines += ["", "Paired on the same starts (exact McNemar, two-sided):", ""]
        for (na, ra), (nb, rb), key, what in (
                (editions[1], editions[3], "", "all law-change starts"),
                (editions[1], editions[3], "sentinel", "Lady-racer starts"),
                (editions[1], editions[2], "sentinel", "Lady-racer starts"),
                (editions[2], editions[3], "sentinel", "Lady-racer starts"),
                (editions[1], editions[3], "zem", "interceptor starts"),
                (editions[1], editions[2], "zem", "interceptor starts"),
                (editions[2], editions[3], "zem", "interceptor starts")):
            a_only, b_only, n_pairs = paired(ra, rb, key)
            if n_pairs:
                lines.append(f"- {na} against {nb}, {what}: {n_pairs} pairs, {b_only} won only by "
                             f"the {nb.lower()}, {a_only} only by the {na.lower()}, "
                             f"p = {mcnemar(a_only, b_only):.3g}.")

        # The second edition absorbed blind reports from seeds 9-20, so Lady-racer starts on those
        # seeds are not held out for it. Every interceptor start is on seed 21 or above.
        held = lambda rs: [r for r in forced(rs, "sentinel") if r["ic_seed"] >= HELD_OUT_SEED]  # noqa: E731
        seen = lambda rs: [r for r in forced(rs, "sentinel") if r["ic_seed"] < HELD_OUT_SEED]  # noqa: E731
        lines += ["", f"Lady-racer starts split by seed (seeds {HELD_OUT_SEED} and above were used by no "
                  "notes file; the second edition drew on reports from seeds 9 to 20):", "",
                  "| Lady-racer starts | " + " | ".join(n for n, _ in editions[1:]) + " |",
                  "| --- | --- | --- | --- |"]
        for label, pick in ((f"Held out (seed >= {HELD_OUT_SEED})", held),
                            (f"Not held out for the second edition (seed < {HELD_OUT_SEED})", seen)):
            lines.append("| " + " | ".join([label] + [
                rate(sum(r["feasible"] for r in pick(rs)), len(pick(rs))) for _, rs in editions[1:]]) + " |")
        lines += ["", "Paired on the held-out Lady-racer starts only:", ""]
        for (na, ra), (nb, rb) in ((editions[1], editions[3]), (editions[1], editions[2]),
                                   (editions[2], editions[3])):
            a_only, b_only, n_pairs = paired(ra, rb, "sentinel", HELD_OUT_SEED)
            lines.append(f"- {na} against {nb}: {n_pairs} pairs, {b_only} won only by the "
                         f"{nb.lower()}, {a_only} only by the {na.lower()}, "
                         f"p = {mcnemar(a_only, b_only):.3g}.")

    btw_no, btw_v2 = arms[ARMS[12][0]], arms[ARMS[13][0]]
    if btw_no or btw_v2:
        lines += ["", "## Guard between the Bandit and the Lady", "",
                  "Every flight above starts the Guard 440-750 m behind the Bandit. Here it starts "
                  "on the Bandit-Lady line, 35-65 % of the way to the Lady, shifted up to 100 m per "
                  "axis (`--geometry between`); the laws are known ones. The second edition has one "
                  "untested line about this layout. Seeds were used by no notes file. No oracle "
                  "covers this layout, so a miss may be a start that cannot be won.", "",
                  "| Guard (hidden) | Seed | Default settings | Scripted pass | No notes | Guess | Second edition | Guess |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for scen, seed in sorted({(r["scenario"], r["ic_seed"]) for r in btw_no + btw_v2},
                                 key=lambda k: (BLIND_SCENARIOS.index(k[0]), k[1])):
            row = [scen, str(seed), default_cell(scen, seed, "between"),
                   cell(scripted(scen, seed, "between"))]
            for rs in (btw_no, btw_v2):
                r = next((r for r in rs if r["scenario"] == scen and r["ic_seed"] == seed), None)
                row += [cell(r) if r else "-",
                        (r.get("guard_guess") or "-").replace("|", "/") if r else "-"]
            lines.append("| " + " | ".join(row) + " |")

    SPECIALISTS = ("tactician", "tuner", "geometer")
    spec = {k: load("live_runs_claude_blind", f"live_claude_blind_spec_{k}") for k in SPECIALISTS}
    if any(spec.values()):
        picks_file = ROOT / "results" / "live_router_picks.json"
        picks = {(q["scenario"], q["ic_seed"], q["geometry"]): q["pick"]
                 for q in (json.loads(picks_file.read_text()) if picks_file.exists() else [])}
        geo = lambda r: r.get("geometry") or "behind"  # noqa: E731
        all_starts = sorted({(r["scenario"], r["ic_seed"], geo(r)) for rs in spec.values() for r in rs},
                            key=lambda k: (k[2], BLIND_SCENARIOS.index(k[0]), k[1]))
        starts = [k for k in all_starts if k[1] < HINDSIGHT_SEED]
        find = lambda rs, st_: next((r for r in rs if (r["scenario"], r["ic_seed"], geo(r)) == st_),  # noqa: E731
                                    None)
        lines += ["", "## Specialists against the generalist", "",
                  "The hypothesis of the Mixture-of-Claws abstract, in the supervisory setting. The "
                  "generalist reads the whole second edition and has every command. Each specialist "
                  "reads only its sections of that file (`notes_v2_<name>.md`), has a system-prompt "
                  "bias, and may use only its commands: Tactician (controller method, safety rules, "
                  "tactics, law change, manoeuvres; guard_fit), Tuner (controller method, open "
                  "questions on settings; guard_fit), Geometer (controller method, watching and "
                  "identifying the Guard, behaviour types, race check; guard_fit, propagate, "
                  "imagine). The router read only the t = 0 briefing and named one specialist; its "
                  "column shows that specialist's flight. The six starts were chosen because the "
                  "generalist's first flight had won three and lost three, which favours the "
                  "specialists; the repeat column is a second generalist flight on each start, "
                  "flown after that choice, and is the fair comparison. One flight per cell.", "",
                  "| Guard (hidden) | Seed | Layout | Scripted pass | Generalist, first flight | "
                  "Generalist, repeat | Tactician | Tuner | Geometer | Router pick |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        repeat = load("live_runs_claude_blind", "live_claude_blind_v2_repeat")
        tally = {k: [0, 0] for k in ("Generalist, first flight", "Generalist, repeat", *SPECIALISTS,
                                     "Best specialist", "Router")}

        def count(name, r):
            if r is not None:
                tally[name][0] += bool(r["feasible"])
                tally[name][1] += 1

        for st_ in starts:
            gen = find(v2 if st_[2] == "behind" else btw_v2, st_)
            flown = {k: find(spec[k], st_) for k in SPECIALISTS}
            pick = picks.get(st_)
            row = [st_[0], str(st_[1]), "Guard " + ("behind" if st_[2] == "behind" else "in front"),
                   cell(scripted(*st_)), cell(gen) if gen else "-",
                   cell(find(repeat, st_)) if find(repeat, st_) else "-"]
            row += [cell(flown[k]) if flown[k] else "-" for k in SPECIALISTS]
            row.append(f"{pick}: {cell(flown[pick])}" if pick and flown.get(pick) else pick or "-")
            lines.append("| " + " | ".join(row) + " |")
            count("Generalist, first flight", gen)
            count("Generalist, repeat", find(repeat, st_))
            for k in SPECIALISTS:
                count(k, flown[k])
            if all(flown.values()):
                count("Best specialist", max(flown.values(), key=lambda r: r["feasible"]))
            if pick and flown.get(pick):
                count("Router", flown[pick])
        lines += ["", "Feasible: " + "; ".join(f"{k} {a}/{b}" for k, (a, b) in tally.items() if b) + ".",
                  "Best specialist = at least one of the three was feasible on that start (an upper "
                  "bound no router can beat)."]
        lines += ["", "The interface refuses a command outside a specialist's set, so the recorded tool "
                  "traces contain none."]

        hs_file = ROOT / "results" / "hindsight_search.json"
        hs = {(q["scenario"], q["ic_seed"]): q
              for q in (json.loads(hs_file.read_text()) if hs_file.exists() else [])}
        new = [k for k in all_starts if k[1] >= HINDSIGHT_SEED]
        if hs and new:
            n_win = sum(q["legs_feasible"] > 0 for q in hs.values())
            n_plain = sum(q["plain_feasible"] for q in hs.values())
            n_need = sum(q["legs_feasible"] > 0 and not q["plain_feasible"] for q in hs.values())
            leg_wins: dict = {}
            for q in hs.values():
                for signs, secs in q.get("feasible_legs", []):
                    leg_wins[(tuple(signs), secs)] = leg_wins.get((tuple(signs), secs), 0) + 1
            n_fixed = max(leg_wins.values(), default=0)
            lines += ["", "## Winnable law-change starts chosen by a hindsight search", "",
                      "`live/scripted_pass.py --search`: on every law-change start of seeds 41-60 "
                      f"({len(hs)} starts, seen by no notes file and no earlier flight) the scripted "
                      "pass is flown after one opening leg, full thrust toward one of the 8 far "
                      "corners for 20 to 200 s, for all 64 legs, against the real Guard. It uses the "
                      "Guard's future, so it is not a pilot; it shows which starts can be won. "
                      f"The plain scripted pass is feasible on {n_plain} of {len(hs)}; some leg is "
                      f"feasible on {n_win} of {len(hs)}; {n_need} are winnable and need more than "
                      "the plain pass. No single leg does this: the best one, flown on every start, "
                      f"is feasible on {n_fixed} of {len(hs)}, so the winning opening has to be chosen "
                      "per start. The test set is the two lowest winnable seeds per scenario that the "
                      "plain pass loses, fixed before any agent flew them. One flight per cell.", "",
                      "| Guard (hidden) | Seed | Scripted pass | Winning legs of 64 | No notes | "
                      "First edition | + re-check rule | Second edition (generalist) | Tactician | "
                      "Tuner | Geometer | Router pick |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
            cols = (("No notes", bl_no), ("First edition", bl_notes), ("+ re-check rule", v1w),
                    ("Second edition", v2), *((k.capitalize(), spec[k]) for k in SPECIALISTS))
            t2 = {name: [0, 0] for name, _ in cols}
            t2.update({"Best specialist": [0, 0], "Router": [0, 0]})
            for st_ in new:
                row = [st_[0], str(st_[1]), cell(scripted(*st_)),
                       str(hs[st_[:2]]["legs_feasible"]) if st_[:2] in hs else "-"]
                for name, rs in cols:
                    r = find(rs, st_)
                    row.append(cell(r) if r else "-")
                    if r:
                        t2[name][0] += bool(r["feasible"])
                        t2[name][1] += 1
                flown = {k: find(spec[k], st_) for k in SPECIALISTS}
                pick = picks.get(st_)
                row.append(f"{pick}: {cell(flown[pick])}" if pick and flown.get(pick) else pick or "-")
                if all(flown.values()):
                    t2["Best specialist"][0] += any(r["feasible"] for r in flown.values())
                    t2["Best specialist"][1] += 1
                if pick and flown.get(pick):
                    t2["Router"][0] += bool(flown[pick]["feasible"])
                    t2["Router"][1] += 1
                lines.append("| " + " | ".join(row) + " |")
            lines += ["", "Feasible: " + "; ".join(f"{k} {rate(a, b)}" for k, (a, b) in t2.items() if b) + "."]

            # Fair pooled comparison: the generalist's repeat on the six selected starts (its
            # first flight chose them), its only flight on the hindsight-chosen starts.
            fair = lambda st_: (find(repeat, st_) if st_[1] < HINDSIGHT_SEED  # noqa: E731
                                else find(v2, st_))
            pool = [st_ for st_ in all_starts if fair(st_) and all(find(spec[k], st_) for k in SPECIALISTS)]
            g = sum(fair(st_)["feasible"] for st_ in pool)
            per = {k: sum(find(spec[k], st_)["feasible"] for st_ in pool) for k in SPECIALISTS}
            sp = sum(per.values())
            best = sum(any(find(spec[k], st_)["feasible"] for k in SPECIALISTS) for st_ in pool)
            routed = [find(spec[picks[st_]], st_) for st_ in pool if picks.get(st_)]
            lines += ["", f"Pooled with the six selected starts above ({len(pool)} starts; the "
                      "generalist's repeat flight stands for it on those six): "
                      f"generalist {rate(g, len(pool))}; "
                      + "; ".join(f"{k.capitalize()} {rate(v, len(pool))}" for k, v in per.items())
                      + f"; all specialist flights {rate(sp, 3 * len(pool))}; at least one "
                      f"specialist {rate(best, len(pool))}; router {rate(sum(r['feasible'] for r in routed), len(routed))}."]
            lines += ["", "Tests (exact, two-sided): specialist flights against generalist flights, "
                      f"Fisher p = {fisher(sp, 3 * len(pool) - sp, g, len(pool) - g):.3g}."]
            for k in SPECIALISTS:
                b_ = sum(find(spec[k], st_)["feasible"] and not fair(st_)["feasible"] for st_ in pool)
                c_ = sum(fair(st_)["feasible"] and not find(spec[k], st_)["feasible"] for st_ in pool)
                lines.append(f"{k.capitalize()} against the generalist, paired: {b_} starts won only by "
                             f"the {k}, {c_} only by the generalist, McNemar p = {mcnemar(b_, c_):.3g}.")
            b_ = sum(any(find(spec[k], st_)["feasible"] for k in SPECIALISTS) and not fair(st_)["feasible"]
                     for st_ in pool)
            c_ = sum(fair(st_)["feasible"] and not any(find(spec[k], st_)["feasible"] for k in SPECIALISTS)
                     for st_ in pool)
            lines.append(f"At least one specialist against the generalist, paired: {b_} to {c_}, "
                         f"McNemar p = {mcnemar(b_, c_):.3g}.")
            lines += ["", "## Adversary knowledge by Guard type", "",
                      "All law-change starts (both selections), by what the agent's notes say about "
                      "Guards outside the five known laws: nothing (first edition, Tuner), a rule to "
                      "re-check only, or behaviour types and manoeuvres (second edition, Tactician, "
                      "Geometer). Each cell: feasible flights; median end time and median minimum "
                      "Guard distance of the feasible ones.", "",
                      "| Agent | Notes on unseen Guards | Lady-racer starts | Interceptor starts |",
                      "| --- | --- | --- | --- |"]

            def by_type(rs, key):
                sel = forced(rs, key)
                win = [r for r in sel if r["feasible"]]
                if not sel:
                    return "-"
                tail = (f"; {med([r['t_end_s'] for r in win], '{:.0f}')} s, "
                        f"{med([r['d_BG_min'] for r in win], '{:.0f}')} m") if win else ""
                return f"{len(win)}/{len(sel)}{tail}"

            for name, rs, knows in (("No notes", bl_no, "none"), ("First edition", bl_notes, "none"),
                                    ("First edition + re-check rule", v1w, "re-check rule only"),
                                    ("Second edition (generalist)", v2, "types and manoeuvres"),
                                    ("Tactician", spec["tactician"], "manoeuvres"),
                                    ("Geometer", spec["geometer"], "types and tests"),
                                    ("Tuner", spec["tuner"], "none")):
                lines.append(f"| {name} | {knows} | {by_type(rs, 'sentinel')} | {by_type(rs, 'zem')} |")
            w = lambda rs, key: (sum(r["feasible"] for r in forced(rs, key)), len(forced(rs, key)))  # noqa: E731
            for key, label in targets:
                a1, n1 = (sum(x) for x in zip(w(spec["tactician"], key), w(spec["geometer"], key)))
                a0, n0 = w(spec["tuner"], key)
                lines.append("")
                lines.append(f"{label}: specialists whose slice covers unseen Guards {a1}/{n1}, the "
                             f"Tuner {a0}/{n0}, Fisher p = {fisher(a1, n1 - a1, a0, n0 - a0):.3g}.")
            pk = [picks[st_] for st_ in all_starts if picks.get(st_)]
            lines.append("Router picks: " + ", ".join(f"{k} {pk.count(k)}" for k in SPECIALISTS)
                         + f" of {len(pk)}.")

    scan_file = ROOT / "results" / "scripted_pass_scan.json"
    if scan_file.exists():
        rows = json.loads(scan_file.read_text())
        lines += ["", "## Scripted pass on starts that were not selected", "",
                  "`live/scripted_pass.py --scan`: the scripted fast pass (no language model, no "
                  "knowledge of the Guard) on every seed from 21 to 40, which no notes file has "
                  "seen. It shows how often a prepared procedure alone meets both bars, and so how "
                  "much the start filter of the law-change test removed.", "",
                  "| Guard | Start layout | Feasible | Captured |", "| --- | --- | --- | --- |"]
        for scen, geo in scripted_pass.SCAN:
            rs = [r for r in rows if r["scenario"] == scen and r["geometry"] == geo]
            lines.append(f"| {scen} | Guard {'behind' if geo == 'behind' else 'in front'} | "
                         f"{rate(sum(r['feasible'] for r in rs), len(rs))} | "
                         f"{sum(r['captured'] for r in rs)}/{len(rs)} |")

    blind_arms = [(lab, arms[lab]) for lab, _, arm, _ in ARMS if arm.startswith("live_claude_blind")]
    if any(rs for _, rs in blind_arms):
        calls = lambda r, tool: sum(t["tool"] == tool for t in r["tool_trace"])  # noqa: E731
        lines += ["", "## Tool use on hidden-Guard flights", "",
                  "`guard_fit` and `imagine` calls per flight, from the tool trace. `imagine` is "
                  "capped at 4 per flight. It forecasts against one of six learned Guard models, "
                  "named in the briefing: `pd`, `lqdg`, `lqdg_defender`, `lqdg_hybrid`, and learned "
                  "models of `sentinel` and `zem_dg`, the two laws no notes file describes.", "",
                  "| Arm | Flights | guard_fit calls, median (range) | Flights using imagine | "
                  "imagine calls | Feasible with imagine | Feasible without |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for lab, rs in blind_arms + [("All hidden-Guard flights", [r for _, rs in blind_arms for r in rs])]:
            if not rs:
                continue
            gf = [calls(r, "guard_fit") for r in rs]
            im = [r for r in rs if r.get("imagine_calls")]
            no = [r for r in rs if not r.get("imagine_calls")]
            lines.append(f"| {lab} | {len(rs)} | {st.median(gf):.0f} ({min(gf)}-{max(gf)}) | "
                         f"{len(im)} | {sum(r['imagine_calls'] for r in im)} | "
                         f"{sum(r['feasible'] for r in im)}/{len(im)} | "
                         f"{sum(r['feasible'] for r in no)}/{len(no)} |")

        # Which learned Guard model the pilots asked about, by the flight's Guard.
        groups = (("is or becomes the Lady-racer (`sentinel`)", lambda s: "sentinel" in s),
                  ("is or becomes the interceptor (`zem_dg`)", lambda s: "zem" in s),
                  ("stays within the five known laws", lambda s: "sentinel" not in s and "zem" not in s))
        every = [r for _, rs in blind_arms for r in rs]
        models = ("pd", "lqdg", "lqdg_defender", "lqdg_hybrid", "sentinel", "zem_dg")
        lines += ["", "`imagine` calls by the Guard model asked about, all hidden-Guard flights above.", "",
                  "| The flight's Guard | Calls | " + " | ".join(models) + " |",
                  "| --- | --- | " + " | ".join("---" for _ in models) + " |"]
        for lab, pick in groups:
            asked = [e.get("guard_model") for r in every if pick(r["scenario"])
                     for e in (r.get("imagine_log") or [])]
            lines.append(f"| {lab} | {len(asked)} | "
                         + " | ".join(str(asked.count(m)) for m in models) + " |")

    # Repeat flights: a second flight of the same arm on the same start.
    rep_arms = (("First edition", "live_claude_blind_notes"),
                ("First edition + re-check rule", "live_claude_blind_v1w"),
                ("Second edition", "live_claude_blind_v2"))
    key = lambda r: (r["scenario"], r["ic_seed"])  # noqa: E731
    reps = {lab: {key(r): r for r in load("live_runs_claude_blind", arm + "_repeat")}
            for lab, arm in rep_arms}
    if any(reps.values()):
        first = {lab: {key(r): r for sfx in ("_btw", "") for r in load("live_runs_claude_blind", arm + sfx)}
                 for lab, arm in rep_arms}     # _btw: the Guard-in-front starts of the same arm
        starts = sorted({k for d in reps.values() for k in d}, key=lambda k: (k[1] < HINDSIGHT_SEED, k))
        lines += ["", "## Run-to-run variation: repeat flights", "",
                  "A second flight of the same arm on the same start, by a fresh agent with the same "
                  "prompt and notes file. Seeds 41 and above are the second test set (every arm "
                  "repeated on all 8 starts); the earlier rows are the second-edition repeats flown "
                  "for the specialist comparison. Each cell: first flight -> repeat.", "",
                  "| Start | Seed | " + " | ".join(lab for lab, _ in rep_arms) + " |",
                  "| --- | --- | --- | --- | --- |"]
        for st_ in starts:
            row = [st_[0], str(st_[1])]
            for lab, _ in rep_arms:
                a, b = first[lab].get(st_), reps[lab].get(st_)
                row.append(f"{cell(a)} -> {cell(b)}" if a and b else "-")
            lines.append("| " + " | ".join(row) + " |")
        lines += ["", "| Arm | Group | Pairs | Same outcome | First flight feasible | Repeat feasible | "
                  "Both | Neither |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        groups = (("second set, Lady-racer", lambda k: k[1] >= HINDSIGHT_SEED and "sentinel" in k[0]),
                  ("second set, interceptor", lambda k: k[1] >= HINDSIGHT_SEED and "zem" in k[0]),
                  ("second set, all", lambda k: k[1] >= HINDSIGHT_SEED),
                  ("every repeat", lambda k: True))
        total = {g: [0, 0, 0, 0, 0, 0] for g, _ in groups}
        for lab, _ in rep_arms:
            for g, pick in groups:
                pairs = [(first[lab][k]["feasible"], reps[lab][k]["feasible"])
                         for k in reps[lab] if k in first[lab] and pick(k)]
                if not pairs:
                    continue
                c = [len(pairs), sum(a == b for a, b in pairs), sum(a for a, _ in pairs),
                     sum(b for _, b in pairs), sum(a and b for a, b in pairs),
                     sum(not a and not b for a, b in pairs)]
                total[g] = [x + y for x, y in zip(total[g], c)]
                lines.append(f"| {lab} | {g} | {c[0]} | {rate(c[1], c[0])} | {c[2]} | {c[3]} | {c[4]} | {c[5]} |")
        for g, c in total.items():
            lines.append(f"| All three arms | {g} | {c[0]} | {rate(c[1], c[0])} | {c[2]} | {c[3]} | {c[4]} | {c[5]} |")
        lines += ["", "Both flights of each second-set cell pooled (16 flights per arm, 8 per Guard type):", "",
                  "| Arm | Lady-racer starts | Interceptor starts | All 8 starts |", "| --- | --- | --- | --- |"]
        for lab, _ in rep_arms:
            row = [lab]
            for pick in (lambda k: "sentinel" in k[0], lambda k: "zem" in k[0], lambda k: True):
                fl = [d[k]["feasible"] for d in (first[lab], reps[lab]) for k in reps[lab]
                      if k[1] >= HINDSIGHT_SEED and k in first[lab] and pick(k)]
                row.append(rate(sum(fl), len(fl)))
            lines.append("| " + " | ".join(row) + " |")

    rs_file = ROOT / "results" / "rule_supervisor.json"
    if rs_file.exists():
        rsd = json.loads(rs_file.read_text())
        tn, ev = rsd.get("tune"), rsd.get("eval")
        if tn and ev:
            leg = lambda g: (f"k_main {g[0]:+.0f}, k_lat {g[1]:+.0f}, {g[2]:.0f} s" if g  # noqa: E731
                             else "no leg (none beat the plain pass)")
            lines += ["", "## Rule-based adaptive supervisor (no language model)", "",
                      "`live/rule_supervisor.py`: the scripted pass with a check-in every 25 s; the first "
                      "time no known law fits the last 20 s (guard_fit residual above 1 mm/s^2) it flies "
                      "one hold-off leg and resumes the pass. The leg was tuned on "
                      f"{tn['dev_starts']} development starts (seeds 61-80, flown by nobody else), where "
                      f"the plain script is feasible on {tn['dev_plain_feasible']}. One leg for every "
                      f"unexplained Guard: {leg(tn['rule_one_leg']['all'])} "
                      f"({tn['dev_one_leg_feasible']} of {tn['dev_starts']} on the development starts). "
                      f"One leg per thrust class: {leg(tn['rule_two_legs']['high'])} when the Guard's mean "
                      f"thrust is above 60 mm/s^2, {leg(tn['rule_two_legs']['low'])} otherwise "
                      f"({tn['dev_two_legs_feasible']} of {tn['dev_starts']}).", "",
                      "| Test starts | Starts | Scripted pass | Rule, one leg | Rule, two legs |",
                      "| --- | --- | --- | --- | --- |"]
            names = {"law_change_19": "Law change to an undescribed law (the agents' 19 starts)",
                     "hidden_guard": "Hidden Guard, no early change to an undescribed law",
                     "hindsight_80": "Hindsight grid, seeds 41-60"}
            for k, d in ev.items():
                lines.append(f"| {names[k]} | {d['starts']} | " + " | ".join(
                    rate(d[a]["feasible"], d["starts"]) for a in ("scripted", "one_leg", "two_legs")) + " |")
            for k in ("law_change_19", "hindsight_80"):
                for typ, lab in (("sentinel", "Lady-racer"), ("zem", "interceptor")):
                    cnt = {a: (sum(f["feasible"] for f in ev[k][a]["flights"] if typ in f["scenario"]),
                               sum(1 for f in ev[k][a]["flights"] if typ in f["scenario"]))
                           for a in ("scripted", "one_leg", "two_legs")}
                    lines.append(f"| {names[k]}: {lab} | {cnt['scripted'][1]} | " + " | ".join(
                        rate(*cnt[a]) for a in ("scripted", "one_leg", "two_legs")) + " |")
            if tn and ev:
                rb = {(f["scenario"], f["ic_seed"]): f["feasible"] for f in ev["law_change_19"]["two_legs"]["flights"]}
                lines += ["", "Paired with the agents on the 19 law-change starts (rule only, agent only, "
                          "exact McNemar p):"]
                for lab, rs in editions[1:]:
                    ag = {(r["scenario"], r["ic_seed"]): r["feasible"] for k, _ in targets for r in forced(rs, k)}
                    both = sorted(set(ag) & set(rb))
                    for typ, name in (("", "all"), ("sentinel", "Lady-racer"), ("zem", "interceptor")):
                        ks = [k for k in both if typ in k[0]]
                        b_, c_ = sum(rb[k] and not ag[k] for k in ks), sum(ag[k] and not rb[k] for k in ks)
                        lines.append(f"- {lab}, {name} ({len(ks)} starts): rule {sum(rb[k] for k in ks)}, "
                                     f"agent {sum(ag[k] for k in ks)}; {b_} to {c_}, p = {mcnemar(b_, c_):.3g}")
        if rsd.get("noise"):
            lines += ["", "Navigation noise on the Guard state seen by the rule (white, per axis and per "
                      "0.2 s sample; the flight itself uses true states). `rms` is guard_fit's statistic, "
                      "`mean` averages the thrust difference over the 20 s window first. Law-change "
                      "flights are the 19 test starts; known-law flights are the hidden-Guard starts on "
                      "the five known laws, where the rule should never fire.", "",
                      "| Statistic | Position sigma (m) | Velocity sigma (m/s) | Fired at the first check "
                      "after the change | Fired before the change | Thrust class right | Feasible | "
                      "False alarms on known laws | Known-law feasible |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
            for r in rsd["noise"]:
                n, kn = r["law_change_flights"], r["known_law_flights"]
                lines.append(f"| {r['statistic']} | {r['sigma_pos_m']:g} | {r['sigma_vel_m_s']:g} | "
                             f"{r['fired_at_first_check_after_change']}/{n} | {r['fired_before_change']}/{n} | "
                             f"{r['class_right']}/{r['fired_at_first_check_after_change']} | {r['feasible']}/{n} | "
                             f"{r['known_law_false_alarms']}/{kn} | {r['known_law_feasible']}/{kn} |")

    out = ROOT / "results" / "LIVE_MODELS_REPORT.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
