"""lbg.MocSession through live.session.LiveSession: a flight advanced in
segments equals one-shot simulate(); knobs change the flight; scenario keys
are rejected.

Run: .venv-live/bin/python tests/test_live_session.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from live.session import LiveSession, default_config  # noqa: E402
from lbg_core.simulate import simulate  # noqa: E402
from oracle.evaluate import BOUNDS, SCENARIOS, _params_from_config  # noqa: E402


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    check("default_config has the 10 knobs", sorted(default_config()) == sorted(BOUNDS))

    for name in ("pd", "lqdg_hybrid"):
        s = LiveSession(name)
        t = 0.0
        while not s.terminal:
            t += 45.0
            s.advance(t)
        scen = SCENARIOS[name]
        p = _params_from_config(default_config(), scen, seed=0)
        ref, ref_score = simulate(p, scen["B0"], scen["L0"], scen["G0"])
        live = s.logs()
        check(f"{name}: segmented == simulate (d_BL)", np.array_equal(np.asarray(live["d_BL"]), ref.d_BL))
        check(f"{name}: segmented == simulate (d_BG)", np.array_equal(np.asarray(live["d_BG"]), ref.d_BG))
        u_live = np.asarray(live["U_B"], dtype=float).reshape(-1, 3).T
        check(f"{name}: segmented == simulate (U_B)",
              u_live.shape == ref.U_B.shape and np.array_equal(u_live, ref.U_B))
        check(f"{name}: segmented == simulate (score)", float(live["score"]) == float(ref_score))

    s = LiveSession("pd")
    r = s.peek()
    check("peek at start", r["reason"] == "start" and r["t"] == 0.0 and len(r["x_b"]) == 6)
    r = s.advance(60.0)
    check("advance 60 s", r["reason"] == "time" and abs(r["t"] - 60.0) < 1e-9)
    try:
        s.set_params({"d_min": 10.0})
        check("d_min rejected", False)
    except ValueError as e:
        check("d_min rejected", "d_min" in str(e) and "not a tunable" in str(e))
    s.set_params({"wL_pos": 400.0})
    a = s.advance(float("inf"))
    b = LiveSession("pd")
    b.advance(float("inf"))
    check("knob changed the flight", not np.array_equal(np.asarray(s.logs()["d_BL"]),
                                                       np.asarray(b.logs()["d_BL"])))
    check("terminal after inf", a["terminal"] and s.terminal)

    try:
        LiveSession("nope")
        check("unknown scenario rejected", False)
    except ValueError:
        check("unknown scenario rejected", True)

    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
