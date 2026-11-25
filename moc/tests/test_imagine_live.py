"""imagine from the live state: request carries the CURRENT states and a
clamped horizon, effort quick; 8-call cap; failures still count.

Run: .venv-live/bin/python tests/test_imagine_live.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from live import imagine_live as il  # noqa: E402
from live.flight import Flight  # noqa: E402
from live.session import LiveSession  # noqa: E402

FULL = {"ok": True, "outcome": "capture", "t_end_s": 101.0, "min_d_GB_m": 140.0,
        "t_min_d_GB_s": 50.0, "d_BL_at_min_d_GB_m": 300.0, "max_closing_speed_GB_mps": 1.2,
        "t_first_inside_m": {"300": 10.0, "150": 40.0, "80": None}, "t_inside_80m_s": 0.0,
        "min_d_BL_m": 0.9, "fight_s": 0.0, "engagements": 0, "wall_s": 30.0,
        "waypoints": [[1, 2, 3]], "notes": []}


_ORIG_CALL = il._call


def main() -> int:
    try:
        return _run()
    finally:
        il._call = _ORIG_CALL


def _run() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    reqs = []
    il._call = lambda req: (reqs.append(req) or (dict(FULL), None))
    f = Flight(LiveSession("lqdg"))
    f.s.advance(60.0)
    tool = il.make_imagine_live(f)
    out = tool(guard_model="lqdg", horizon_s=500)
    st = f.s.peek()
    check("request carries the current states", reqs[0]["x_b"] == st["x_b"] and reqs[0]["x_g"] == st["x_g"])
    check("horizon clamped to 180", reqs[0]["t_max"] == 180.0 and out["horizon_s"] == 180.0)
    check("effort quick", reqs[0]["effort"] == "quick")
    check("agent view hides waypoints", "waypoints" not in out and out["outcome"] == "capture")
    check("reports t_now", abs(out["t_now_s"] - 60.0) < 1e-6)
    check("call counted", f.imagine_calls == 1 and out["imagine_calls_used"] == 1 and len(f.imagine_log) == 1)

    tool(guard_model="lqdg", horizon_s=10)
    check("horizon clamped to 60", reqs[1]["t_max"] == 60.0)
    try:
        tool(guard_model="nope")
        check("bad guard_model rejected", False)
    except ValueError:
        check("bad guard_model rejected", True)
    check("rejected call not counted", f.imagine_calls == 2)

    il._call = lambda req: (None, "imagine timed out after 180 s")
    try:
        tool(guard_model="lqdg")
        check("failure raises", False)
    except RuntimeError:
        check("failure raises", True)
    check("failure counted", f.imagine_calls == 3 and f.imagine_log[-1]["ok"] is False)

    il._call = lambda req: (dict(FULL), None)
    while f.imagine_calls < il.IMAGINE_LIVE_CAP:
        tool(guard_model="pd")
    try:
        tool(guard_model="pd")
        check("cap enforced", False)
    except ValueError:
        check("cap enforced", True)

    # horizon hardening, on a fresh flight so the counts above stay as written
    reqs2 = []
    il._call = lambda req: (reqs2.append(req) or (dict(FULL), None))
    g = Flight(LiveSession("lqdg"))
    tool2 = il.make_imagine_live(g)
    tool2(guard_model="lqdg", horizon_s=float("nan"))
    check("horizon NaN falls back to 120", reqs2[-1]["t_max"] == 120.0)
    tool2(guard_model="lqdg", horizon_s=None)
    check("horizon None falls back to 120", reqs2[-1]["t_max"] == 120.0)
    try:
        tool2(guard_model="lqdg", horizon_s="abc")
        check("horizon 'abc' rejected", False)
    except ValueError:
        check("horizon 'abc' rejected", True)
    check("rejected horizon not counted", g.imagine_calls == 2)

    import os
    os.environ["MOC_T_F"] = "90"
    check("_env_float parses", il._env_float("MOC_T_F", 120.0, 60.0, 180.0) == 90.0)
    os.environ["MOC_T_F"] = "999"
    check("_env_float clamps", il._env_float("MOC_T_F", 120.0, 60.0, 180.0) == 180.0)
    os.environ["MOC_T_F"] = "x"
    check("_env_float bad -> default", il._env_float("MOC_T_F", 120.0, 60.0, 180.0) == 120.0)
    cp = subprocess.run([sys.executable, "-c",
                         "from live import imagine_live as i; print(i.HORIZON_DEFAULT_S)"],
                        capture_output=True, text=True, cwd=str(ROOT),
                        env=dict(os.environ, MOC_LIVE_IMAGINE_HORIZON="90"))
    check("env sets HORIZON_DEFAULT_S", cp.stdout.strip() == "90.0")

    # _call error paths, real _call with subprocess.run and the interpreter lookup stubbed
    il._call = _ORIG_CALL
    import types

    def run_with(fake):
        saved = (il.subprocess.run, il._sk._python, il._sk._script)
        il.subprocess.run, il._sk._python, il._sk._script = fake, (lambda: "py"), (lambda: "/tmp/x.py")
        try:
            return il._call({"t_max": 60.0})
        finally:
            il.subprocess.run, il._sk._python, il._sk._script = saved

    def cp(stdout="", stderr="", rc=0):
        return types.SimpleNamespace(stdout=stdout, stderr=stderr, returncode=rc)

    def raiser(exc):
        def f(*a, **k):
            raise exc
        return f

    out, err = run_with(lambda *a, **k: cp(json.dumps({"ok": True, "outcome": "capture"}) + "\n"))
    check("_call ok path", out == {"ok": True, "outcome": "capture"} and err is None)
    out, err = run_with(lambda *a, **k: cp("warming up\n" + json.dumps({"ok": True}) + "\n\n"))
    check("_call parses last stdout line", out == {"ok": True} and err is None)
    out, err = run_with(raiser(subprocess.TimeoutExpired("py", 180)))
    check("_call timeout", out is None and "timed out" in err)
    out, err = run_with(raiser(FileNotFoundError("no py")))
    check("_call OSError", out is None and "could not launch imagine" in err and "no py" in err)
    out, err = run_with(lambda *a, **k: cp("not json\n", "boom trace", 3))
    check("_call bad JSON -> exit code + stderr", out is None and "code 3" in err and "boom trace" in err)
    out, err = run_with(lambda *a, **k: cp("", "segv", 139))
    check("_call empty stdout", out is None and "code 139" in err)
    out, err = run_with(lambda *a, **k: cp(json.dumps({"ok": False, "error": "no model"}), "", 1))
    check("_call ok=false uses its error", out is None and err == "no model")
    out, err = run_with(lambda *a, **k: cp(json.dumps([1, 2]), "", 0))
    check("_call non-dict JSON", out is None and "code 0" in err)

    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
