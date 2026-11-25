"""Flight: the live tool layer around a LiveSession. No LLM.

Run: .venv-live/bin/python tests/test_live_flight.py
"""
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from live import flight as fl  # noqa: E402
from live.flight import Flight  # noqa: E402
from live.session import LiveSession  # noqa: E402


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    f = Flight(LiveSession("pd"))
    v = f.start_view()
    check("start view at t=0", v["t_s"] == 0.0 and v["trigger"] == "start" and not v["flight_over"])
    check("start view has states", len(v["bandit"]) == 6 and len(v["guard"]) == 6)

    for bad in ({"params": {"d_min": 10}}, {"params": {"wL_pos": 1e9}}, {}):
        try:
            f.set_controller(**bad)
            check(f"rejects {bad}", False)
        except ValueError:
            check(f"rejects {bad}", True)
    out = f.set_controller(params={"wL_pos": 90, "Kkoz": 5.6}, waypoints=[[0, 0, 40]])
    check("settings updated", out["settings"]["wL_pos"] == 90.0 and out["settings"]["Kkoz"] == 6
          and out["settings"]["waypoints"] == [[0.0, 0.0, 40.0]])
    check("reconfiguration counted", f.reconfigurations == 1)

    r = f.continue_flight(next_s=5)
    check("next_s clamped up to 20", abs(r["t_s"] - 20.0) < 1e-6 and r["trigger"] == "time")
    r = f.continue_flight(next_s=500)
    check("next_s clamped down to 120", abs(r["t_s"] - 140.0) < 1e-6)
    check("checkpoint log", len(f.checkpoints) == 2 and f.checkpoints[0]["changes"]
          and f.checkpoints[0]["next_s"] == 20.0)

    # Per-checkpoint turn cap: a 5th turn at one checkpoint auto-continues.
    calls = []
    gated = f.gate("hcw_propagate", lambda **kw: calls.append(kw) or {"x": 1})
    for _ in range(fl.TURNS_PER_CHECKPOINT):
        f.on_turn()
    check("within cap runs the tool", gated(a=1) == {"x": 1} and len(calls) == 1)
    f.on_turn()
    t_before = f.s.t
    out = gated(a=2)
    check("over cap auto-continues", out.get("auto_continued") and len(calls) == 1
          and abs(f.s.t - t_before - 60.0) < 1e-6 and f.auto_continues == 1)
    check("auto checkpoint marked", f.checkpoints[-1]["auto"] is True)

    # Checkpoint cap: flies to the end, and the final segment is logged.
    g = Flight(LiveSession("pd"))
    old = fl.CHECKPOINT_CAP
    fl.CHECKPOINT_CAP = 2
    try:
        g.continue_flight(30)
        r = g.continue_flight(30)
    finally:
        fl.CHECKPOINT_CAP = old
    check("checkpoint cap ends the flight", r["flight_over"] and g.s.terminal and "note" in r)
    check("cap segment logged as its own entry",
          len(g.checkpoints) == 3 and g.checkpoints[-1]["auto"] == "cap"
          and g.checkpoints[-1]["next_s"] is None and "d_bl" in g.checkpoints[-1]
          and g.checkpoints[-1]["trigger"] == r["trigger"])
    over = g.gate("set_controller", g.set_controller)(params={"wL_pos": 50})
    check("tools after the end say so", over.get("flight_over") is True)

    h = Flight(LiveSession("pd"))
    h.finish()
    rec = h.record()
    check("finish flies to the end", h.s.terminal)
    for key in ("t_end_s", "d_BL_min", "d_BG_min", "reached_lady", "captured", "feasible", "breach",
                "checkpoints", "n_checkpoints", "reconfigurations", "auto_continues", "llm_turns",
                "qp_failures", "final_settings"):
        check(f"record has {key}", key in rec)
    check("captured implies keep-out", (not rec["captured"]) or rec["d_BG_min"] >= 80.0)

    # record() on forced logs: capture / breach / feasible / neither.
    cases = [
        ("captured", 0.5, 90.0, dict(reached=True, captured=True, feasible=True, breach=False)),
        ("reached but breached", 0.5, 70.0, dict(reached=True, captured=False, feasible=False,
                                                breach=True)),
        ("feasible not captured", 3.0, 85.0, dict(reached=False, captured=False, feasible=True,
                                                 breach=False)),
        ("neither", 10.0, 85.0, dict(reached=False, captured=False, feasible=False,
                                    breach=False)),
    ]
    for label, dbl, dbg, want in cases:
        q = Flight(LiveSession("pd"))
        calls_n = [0]

        def stub(dbl=dbl, dbg=dbg, calls_n=calls_n):
            calls_n[0] += 1
            return {"d_BL": np.array([dbl + 5.0, dbl]), "d_BG": np.array([dbg + 5.0, dbg]),
                    "qp_failures": 0}

        q.s.logs = stub
        rr = q.record()
        check(f"record {label}: reached_lady", rr["reached_lady"] is want["reached"])
        check(f"record {label}: captured", rr["captured"] is want["captured"])
        check(f"record {label}: feasible", rr["feasible"] is want["feasible"])
        check(f"record {label}: breach", rr["breach"] is want["breach"])
        check(f"record {label}: logs read once", calls_n[0] == 1)

    # Rejections: each bad call raises ValueError and leaves settings and checkpoints unchanged.
    rj = Flight(LiveSession("pd"))
    rejects = [
        ("NaN param", lambda: rj.set_controller(params={"wL_pos": float("nan")})),
        ("inf param", lambda: rj.set_controller(params={"wL_pos": float("inf")})),
        ("int overflow param", lambda: rj.set_controller(params={"Kkoz": 10 ** 400})),
        ("string param", lambda: rj.set_controller(params={"wL_pos": "abc"})),
        ("non-dict params", lambda: rj.set_controller(params=[("wL_pos", 1)])),
        ("wL_pos below minimum", lambda: rj.set_controller(params={"wL_pos": 0.5})),
        ("bad waypoint shape", lambda: rj.set_controller(waypoints=[[0, 0]])),
        ("too-far waypoint", lambda: rj.set_controller(waypoints=[[2001, 0, 0]])),
        ("NaN waypoint", lambda: rj.set_controller(waypoints=[[float("nan"), 0, 0]])),
        ("11 waypoints", lambda: rj.set_controller(waypoints=[[0, 0, 0]] * 11)),
        ("wp_radius 0", lambda: rj.set_controller(wp_radius=0)),
        ("wp_radius 500", lambda: rj.set_controller(wp_radius=500)),
        ("wp_radius NaN", lambda: rj.set_controller(wp_radius=float("nan"))),
        ("guard_within_m 0", lambda: rj.continue_flight(guard_within_m=0)),
        ("lady_within_m -5", lambda: rj.continue_flight(lady_within_m=-5)),
        ("guard_within_m NaN", lambda: rj.continue_flight(guard_within_m=float("nan"))),
    ]
    for label, fn in rejects:
        before_s = copy.deepcopy(rj.settings)
        before_cp = len(rj.checkpoints)
        try:
            fn()
            ok = False
        except ValueError:
            ok = True
        except Exception:
            ok = False
        check(f"rejects {label} with ValueError", ok)
        check(f"rejected {label} leaves settings", rj.settings == before_s)
        check(f"rejected {label} leaves checkpoints", len(rj.checkpoints) == before_cp)

    # Lists are copied, not aliased: mutating a returned view does not reach the flight.
    rc = rj.set_controller(waypoints=[[1, 2, 3]])
    rc["settings"]["waypoints"][0][0] = 999.0
    check("settings returned by copy", rj.settings["waypoints"][0][0] == 1.0)

    # next_s NaN or None behaves like the 60 s default.
    for label, val in (("NaN", float("nan")), ("None", None)):
        nf = Flight(LiveSession("pd"))
        rn = nf.continue_flight(next_s=val)
        check(f"next_s {label} gives 60 s", abs(rn["t_s"] - 60.0) < 1e-6
              and nf.checkpoints[-1]["next_s"] == 60.0)

    # The session receives the knobs: same overrides on a fresh session give identical logs.
    overrides = {"wL_pos": 90.0, "Kkoz": 6}
    sf = Flight(LiveSession("pd"))
    sf.set_controller(params=overrides)
    sf.continue_flight(next_s=40)
    s_ref = LiveSession("pd")
    s_ref.set_params(overrides)
    s_ref.advance(40.0)
    s_def = LiveSession("pd")
    s_def.advance(40.0)
    check("session got the params (identical to direct set_params)",
          np.array_equal(sf.s.logs()["d_BL"], s_ref.logs()["d_BL"]))
    check("the params change the trajectory (differs from defaults)",
          not np.array_equal(sf.s.logs()["d_BL"], s_def.logs()["d_BL"]))

    # continue_flight is exempt from the turn cap.
    cf = Flight(LiveSession("pd"))
    gc = cf.gate("continue_flight", cf.continue_flight)
    for _ in range(6):
        cf.on_turn()
    t0 = cf.s.t
    oc = gc(next_s=30)
    check("continue_flight exempt from turn cap",
          abs(cf.s.t - t0 - 30.0) < 1e-6 and "auto_continued" not in oc
          and cf.auto_continues == 0)

    # --- final-fix tests -------------------------------------------------
    # (a) waypoints / wp_radius inside params move to their arguments.
    g = Flight(LiveSession("pd"))
    o = g.set_controller(params={"wL_pos": 80, "waypoints": [[0, 0, 30]], "wp_radius": 12})
    check("a: waypoints/wp_radius lifted out of params",
          o["settings"]["waypoints"] == [[0.0, 0.0, 30.0]] and o["settings"]["wp_radius"] == 12.0
          and o["settings"]["wL_pos"] == 80.0)
    g2 = Flight(LiveSession("pd"))
    o = g2.set_controller(params={"waypoints": [[1, 1, 1]], "wp_radius": 12},
                          waypoints=[[0, 0, 50]], wp_radius=7)
    check("a: explicit argument wins",
          o["settings"]["waypoints"] == [[0.0, 0.0, 50.0]] and o["settings"]["wp_radius"] == 7.0)
    # (b) flat knobs.
    g3 = Flight(LiveSession("pd"))
    o = g3.set_controller(wL_pos=70, params={"wL_vel": 5})
    check("b: flat knob merged", o["settings"]["wL_pos"] == 70.0 and o["settings"]["wL_vel"] == 5.0)
    try:
        g3.set_controller(bogus=1)
        check("b: unknown kwarg rejected", False)
    except ValueError as e:
        check("b: unknown kwarg names allowed keys + hint",
              "wL_pos" in str(e) and "params" in str(e))
    # (c) repeated waypoints are dropped, no restart, no reconfiguration.
    g4 = Flight(LiveSession("pd"))
    g4.set_controller(waypoints=[[0, 0, 40]])
    n = g4.reconfigurations
    o = g4.set_controller(waypoints=[[0, 0, 40]])
    check("c: same route -> no change note", o.get("note") == "no change" and g4.reconfigurations == n)
    o = g4.set_controller(params={"wL_pos": 90}, waypoints=[[0, 0, 40]])
    check("c: repeat dropped, other knob applied",
          g4.reconfigurations == n + 1 and "waypoints" not in g4._changes[-1]
          and o["settings"]["wL_pos"] == 90.0)
    # u_B_last and velocity rounding.
    h = Flight(LiveSession("pd"))
    check("u_B_last zeros at start", h.start_view()["u_B_last"] == [0.0, 0.0, 0.0])
    r = h.continue_flight(next_s=30)
    ul = h.s.logs()["U_B"][-1]
    check("u_B_last is the last applied control",
          len(r["u_B_last"]) == 3 and all(abs(a - b) < 1e-5 for a, b in zip(r["u_B_last"], ul)))
    check("velocities rounded to 4 dp, positions 2 dp",
          all(round(c, 4) == c for c in r["bandit"][3:]) and all(round(c, 2) == c for c in r["bandit"][:3]))
    # env parsing.
    import os, subprocess
    check("_env_int default", fl._env_int("MOC_NOPE_X", 25) == 25)
    os.environ["MOC_T_INT"] = "15"
    check("_env_int parses", fl._env_int("MOC_T_INT", 25) == 15)
    os.environ["MOC_T_INT"] = "abc"
    check("_env_int bad -> default", fl._env_int("MOC_T_INT", 25) == 25)
    cp = subprocess.run([sys.executable, "-c",
                         "from live import flight as f; print(f.CHECKPOINT_CAP)"],
                        capture_output=True, text=True, cwd=str(ROOT),
                        env=dict(os.environ, MOC_LIVE_CHECKPOINT_CAP="15"))
    check("env sets CHECKPOINT_CAP", cp.stdout.strip() == "15")
    check("record carries checkpoint_cap", Flight(LiveSession("pd")).record()["checkpoint_cap"] == fl.CHECKPOINT_CAP)

    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
