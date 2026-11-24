"""Capture-based targets: shared definition across oracle, BO and the study.

simulate() stops at d_BL < 1 m, so any d_BL_min below 1 m is one outcome
(capture); targets must not rank by it. Run: python tests/test_capture_targets.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oracle.evaluate import D_BL_CAPTURE, is_capture  # noqa: E402
from oracle.run_oracle import _compute_self_efficiency  # noqa: E402
from bo.run_bo import (  # noqa: E402
    compute_targets, simulations_to_capture, simulations_to_dBG_target,
    best_capture_d_BG_curve,
)
from experiments.study_lib import Recorder  # noqa: E402


def row(i, d_bl, d_bg, score=None):
    return {"eval_index": i, "d_BL_min": d_bl, "d_BG_min": d_bg,
            "feasible": d_bg >= 80, "score": d_bl if score is None else score,
            "raw_score": 0.0, "best_so_far_score": 0.0, "config": {}}


TRACE = [row(0, 30.0, 200.0),   # feasible, no capture
         row(1, 0.9, 79.9),     # capture radius, guard too close
         row(2, 0.95, 100.0),   # capture #1
         row(3, 0.01, 90.0),    # capture, tiny d_BL is NOT better
         row(4, 0.5, 150.0)]    # capture, best clearance


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    check("capture radius is the simulator's 1 m stop", D_BL_CAPTURE == 1.0)
    check("is_capture boundaries", is_capture(0.999, 80.0) and not is_capture(1.0, 500.0)
          and not is_capture(0.1, 79.99))
    check("sims_to_capture is 1-based", simulations_to_capture(TRACE) == 3)
    check("dBG target picks clearance, not d_BL",
          simulations_to_dBG_target(TRACE, 0.95 * 150.0) == 5)
    check("dBG target None -> None", simulations_to_dBG_target(TRACE, None) is None)
    curve = best_capture_d_BG_curve(TRACE)
    check("capture curve NaN before first capture", curve[0] != curve[0] and curve[1] != curve[1])
    check("capture curve running max", curve[2:] == [100.0, 100.0, 150.0])

    se = _compute_self_efficiency(TRACE, tol_pct=0.05)
    check("oracle stats", se["sims_to_first_capture"] == 3 and se["n_captures"] == 3
          and se["best_capture_d_BG_min"] == 150.0
          and se["sims_to_within_pct_of_best_capture_d_BG"] == 5)
    none = _compute_self_efficiency([row(0, 30.0, 200.0)])
    check("oracle stats without capture", none["sims_to_first_capture"] is None
          and none["best_capture_d_BG_min"] is None)

    t = compute_targets({"scenarios": {"pd": {"best_capture_d_BG_min": 200.0}}}, "pd", 0.05)
    check("BO targets", t["d_BG_target"] == 190.0 and t["capture_radius"] == 1.0)
    t2 = compute_targets({"scenarios": {"pd": {"self_efficiency_warm_started":
                                                {"best_capture_d_BG_min": 100.0}}}}, "pd", 0.05)
    check("BO targets fall back to self-efficiency", t2["d_BG_target"] == 95.0)
    check("BO targets without oracle", compute_targets({}, "pd", 0.05)["d_BG_target"] is None)

    rec = Recorder("pd", sim_cap=10, oracle_best=None, d_BG_target=0.95 * 150.0)
    for r in TRACE:
        rec.record({}, r["score"], 0.0, r["d_BL_min"], r["d_BG_min"], r["feasible"])
    check("study recorder: capture", rec.sims_to_target == 3)
    check("study recorder: dBG target", rec.sims_to_dBG_target == 5)

    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
