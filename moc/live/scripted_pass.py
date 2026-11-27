"""Scripted fast pass: the non-LLM baseline for the live flights.

One committed pass at the Lady with every axis under sign control, the method
the pilot notes teach, flown by a fixed rule with no language model and no
knowledge of the Guard. Each axis's far waypoint is set to the sign of the
zero-effort miss (the Bandit-Lady offset both craft would have at the pass if
neither thrust again, under HCW drift); the pass time is the earliest time at
which full thrust on the longest axis covers its miss. It never re-plans
around the Guard and never brakes. After the pass it keeps its last thrust
direction until the flight ends.

This is "preparation without inference": what a prepared procedure achieves
with nobody watching the Guard. `compare_models.py` reports it next to the
supervised arms.

Run: .venv-live/bin/python live/scripted_pass.py SCENARIO SEED [GEOMETRY]
     .venv-live/bin/python live/scripted_pass.py --scan    # unfiltered starts,
         seeds 21-40 -> results/scripted_pass_scan.json (read by compare_models)
     .venv-live/bin/python live/scripted_pass.py --search  # hindsight search,
         seeds 41-60 -> results/hindsight_search.json
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lbg  # noqa: E402
from live.session import LiveSession  # noqa: E402

U_MAX = 0.03            # Bandit per-axis thrust (m/s^2)
FAR_M = 1000.0          # far-waypoint distance: only its sign matters
KEEP_OUT_M = 80.0
STEP_S = (5.0, 1.0, 0.2)        # re-plan period: cruise, last 25 s, last 6 s


def _plan(n: float, rel: np.ndarray, main: int) -> tuple[float, np.ndarray]:
    """Pass time and per-axis thrust signs from the Lady-minus-Bandit state."""
    t_go, miss = 4.0, rel[:3]
    for t_go in np.arange(0.4, 600.0, 0.4 if abs(rel[main]) < 150 else 2.0):
        miss = (np.asarray(lbg.hcw_discretized(n, float(t_go))[0]) @ rel)[:3]
        if abs(miss[main]) <= 0.5 * U_MAX * t_go * t_go:
            break
    sign = np.sign(miss)
    sign[sign == 0] = 1.0
    if abs(rel[main]) > 5.0:
        sign[main] = np.sign(rel[main])     # never brake on the long axis
    return float(t_go), sign


def fly(scenario: str, ic_seed: int, geometry: str = "behind",
        opening: tuple[tuple[float, float, float], float] | None = None) -> dict:
    """One scripted flight. `opening` = (signs, seconds) first thrusts toward the
    far corner with those per-axis signs for that long, then flies the pass."""
    s = LiveSession(scenario, ic_seed, geometry)
    p = s.params
    n = p.n_mean_motion() if callable(p.n_mean_motion) else p.n_mean_motion
    x_b, x_l = (np.asarray(s.ics[k], float) for k in ("B0", "L0"))
    main = int(np.argmax(np.abs(x_l[:3] - x_b[:3])))
    t, best, t_pass, last = 0.0, np.inf, 0.0, None
    if opening is not None:
        signs, t = opening
        s.set_params({"waypoints": [[float(FAR_M * v) for v in signs]], "wp_radius": 1})
        s.advance(t)
        logs = s.logs()
        x_b, x_l = np.asarray(logs["X_B"][-1], float), np.asarray(logs["X_L"][-1], float)
    while not s.terminal:
        t_go, sign = _plan(n, x_l - x_b, main)
        wp = [float(FAR_M * v) for v in sign]
        if wp != last:
            s.set_params({"waypoints": [wp], "wp_radius": 1})
            last = wp
        t += STEP_S[0] if t_go > 25 else STEP_S[1] if t_go > 6 else STEP_S[2]
        s.advance(t)
        logs = s.logs()
        x_b, x_l = np.asarray(logs["X_B"][-1], float), np.asarray(logs["X_L"][-1], float)
        d_bl = float(np.linalg.norm(x_l[:3] - x_b[:3]))
        if d_bl < best:
            best, t_pass = d_bl, t
        if d_bl > best + 60.0:              # past the Lady: hold course to the end
            break
    rep = s.advance(float("inf"))
    d_bl_min, d_bg_min = float(rep["d_bl_min"]), float(rep["d_bg_min"])
    return {"scenario": scenario, "ic_seed": ic_seed, "geometry": geometry,
            "opening": opening and [list(opening[0]), opening[1]],
            "d_BL_min": d_bl_min, "d_BG_min": d_bg_min, "t_pass_s": round(t_pass, 1),
            "captured": d_bl_min < 1.0,
            "feasible": d_bl_min <= 5.0 and d_bg_min >= KEEP_OUT_M,
            "breach": d_bg_min < KEEP_OUT_M}


SCAN_SEEDS = range(21, 41)      # seeds no notes file has seen
SCAN = ([(s, "behind") for s in ("sentinel", "zem_dg", "switch_def_sentinel_t80",
                                  "switch_lqdg_sentinel_t80", "switch_def_zem_t80",
                                  "switch_lqdg_zem_t80")]
        + [(s, "between") for s in ("pd", "lqdg", "lqdg_defender_easy", "lqdg_defender_hard",
                                    "lqdg_hybrid")])


def _fly(job):
    return fly(*job)


# Hindsight search: the scripted pass after one opening leg, tried on the real
# Guard (law change included) for every leg in a fixed grid. A start where some
# leg wins is winnable; the search is a lower bound, not the best a pilot can do.
OPENING_SIGNS = [(a, b, c) for a in (-1.0, 1.0) for b in (-1.0, 1.0) for c in (-1.0, 1.0)]
OPENING_S = (20.0, 40.0, 60.0, 80.0, 100.0, 120.0, 160.0, 200.0)
SEARCH_SEEDS = range(41, 61)
SEARCH = [(s, "behind") for s in ("switch_def_sentinel_t80", "switch_lqdg_sentinel_t80",
                                  "switch_def_zem_t80", "switch_lqdg_zem_t80")]


def _search_one(job) -> dict:
    scen, seed, geo = job
    plain = fly(scen, seed, geo)
    wins, best = [], None
    for signs in OPENING_SIGNS:
        for secs in OPENING_S:
            r = fly(scen, seed, geo, (signs, secs))
            if r["feasible"]:
                wins.append(r["opening"])
            if r["d_BG_min"] >= KEEP_OUT_M and (best is None or r["d_BL_min"] < best["d_BL_min"]):
                best = r
    return {"scenario": scen, "ic_seed": seed, "geometry": geo,
            "plain_feasible": plain["feasible"], "plain_d_BL_min": plain["d_BL_min"],
            "plain_d_BG_min": plain["d_BG_min"], "legs_tried": len(OPENING_SIGNS) * len(OPENING_S),
            "legs_feasible": len(wins), "feasible_legs": wins,
            "best_clean_d_BL_min": best and best["d_BL_min"]}


def search(jobs=None, workers: int = 10) -> list[dict]:
    jobs = jobs or [(scen, seed, geo) for scen, geo in SEARCH for seed in SEARCH_SEEDS]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_search_one, jobs))


def scan() -> list[dict]:
    """Every scan scenario on every scan seed, with no selection of starts."""
    jobs = [(scen, seed, geo) for scen, geo in SCAN for seed in SCAN_SEEDS]
    with ProcessPoolExecutor(8) as ex:
        return list(ex.map(_fly, jobs))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["--scan"]:
        out = ROOT / "results" / "scripted_pass_scan.json"
        out.write_text(json.dumps(scan(), indent=1))
        print("written:", out)
    elif a[:1] == ["--search"]:         # [SCENARIO SEED GEOMETRY ...] or the default grid
        jobs = [(a[i], int(a[i + 1]), a[i + 2]) for i in range(1, len(a), 3)] or None
        res = search(jobs)
        if jobs is None:
            out = ROOT / "results" / "hindsight_search.json"
            out.write_text(json.dumps(res, indent=1))
            print("written:", out)
        for r in res:
            print("%-26s s%-3d plain=%d legs_ok=%2d/%d" % (
                r["scenario"], r["ic_seed"], r["plain_feasible"], r["legs_feasible"], r["legs_tried"]))
    else:
        print(fly(a[0], int(a[1]), a[2] if len(a) > 2 else "behind"))
