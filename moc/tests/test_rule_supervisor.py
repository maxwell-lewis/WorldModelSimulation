"""The rule-based supervisor: the scripted pass plus one branch on the guard_fit residual.

Run: .venv-live/bin/python tests/test_rule_supervisor.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live import rule_supervisor as rs  # noqa: E402
from live import scripted_pass  # noqa: E402

LEG = {"all": [-1.0, -1.0, 60.0]}


def main() -> int:
    # A known law never fires, and the pass is then the scripted pass. (After the pass the two
    # re-plan at different instants, because check-ins add re-plan times, so only the pass and
    # the outcome are compared.)
    plain = scripted_pass.fly("lqdg", 11, "behind")
    ruled = rs.fly("lqdg", 11, "behind", LEG)
    assert ruled["fired"] is None
    assert abs(ruled["d_BL_min"] - plain["d_BL_min"]) < 1e-6
    assert ruled["feasible"] == plain["feasible"]

    # A change to an undescribed law at 80 s is seen at the 100 s check-in.
    r = rs.fly("switch_def_sentinel_t80", 41, "behind", LEG)
    assert abs(r["fired"]["t_s"] - 100.0) < 1e-6
    assert r["fired"]["class"] == "high" and r["fired"]["residual_mm_s2"] > rs.RESID_MM
    assert r["feasible"]            # one of the Lady-racer test starts the rule wins

    # 1 cm of position noise: guard_fit's per-step statistic fires at the first check-in on a
    # known law; the window average does not.
    noisy = dict(sigma_pos=0.01, noise_seed=0)
    assert abs(rs.fly("lqdg", 11, "behind", LEG, stat="rms", **noisy)["fired"]["t_s"] - 25.0) < 1e-6
    assert rs.fly("lqdg", 11, "behind", LEG, stat="mean", **noisy)["fired"] is None
    print("rule supervisor: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
