"""imagine skill: pinning, budget, cache and every subprocess failure mode,
with a fake train-side script (no torch, no checkpoint).
Run: python tests/test_imagine_skill.py"""
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import experiments.study_lib as sl  # noqa: E402
from oracle.evaluate import SCENARIOS  # noqa: E402

FAKE = r'''
import json, sys, time, os
req = json.loads(sys.stdin.read())
log = os.environ["FAKE_LOG"]
with open(log, "a") as f:
    f.write(json.dumps(req) + "\n")
mode = os.environ.get("FAKE_MODE", "ok")
if mode == "sleep":
    time.sleep(5)
if mode == "badjson":
    print("not json at all", flush=True)
    sys.stderr.write("warn: odd\n")
    sys.exit(0)
if mode == "crash":
    print("garbage", flush=True)
    sys.stderr.write("Traceback: boom\n")
    sys.exit(1)
print(json.dumps({"ok": True, "scenario": req["scenario"],
                  "outcome": "truncated" if mode == "truncated" else "capture", "t_end_s": 600.0,
                  "min_d_GB_m": 150.04, "t_min_d_GB_s": 321.07, "d_BL_at_min_d_GB_m": 412.33,
                  "max_closing_speed_GB_mps": 1.23456,
                  "t_first_inside_m": {"300": 200.04, "150": 321.07, "80": None},
                  "t_inside_80m_s": 0.0, "min_d_BL_m": 0.4,
                  "seed": 0, "ckpt": "/x/guard_moe.pt", "max_abs_u_requested": 0.03,
                  "fight_s": 0.0, "engagements": 0,
                  "waypoints": [[-300.0, 0.0, 200.0]], "path_lady_rel": [],
                  "guard_model": req["guard_model"], "effort": req["effort"],
                  "ckpt_sha256": "x" * 64, "wall_s": 0.1, "notes": []}))
'''


def _load_skill():
    spec = importlib.util.spec_from_file_location("skill_imagine", ROOT / "skills" / "imagine" / "skill.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        script = tmp / "fake_imagine.py"
        script.write_text(FAKE)
        log = tmp / "calls.jsonl"
        os.environ.update(LBG_TRAIN_PYTHON=sys.executable, LBG_IMAGINE_SCRIPT=str(script),
                          FAKE_LOG=str(log), FAKE_MODE="ok")
        sk = _load_skill()

        def calls():
            return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []

        # --- outside a study: scenario argument required, validated
        sl.ACTIVE_RECORDER = None
        check("no scenario outside study -> error", sk.run(guard_model="pd")["ok"] is False)
        out = sk.run(guard_model="pd", scenario="lqdg")
        check("free mode uses named scenario ICs",
              out["ok"] and calls()[-1]["x_g"] == SCENARIOS["lqdg"]["G0"])

        # --- in a study: pinned scenario wins over agent-supplied fields
        rec = sl.Recorder("pd", sim_cap=5, oracle_best=None)
        sl.ACTIVE_RECORDER = rec
        out = sk.run(guard_model="lqdg", scenario="hj_reachability",
                     bandit_init=[1, 2, 3, 0, 0, 0])
        req = calls()[-1]
        check("pinned: ok", out["ok"] and out["max_closing_speed_GB_mps"] == 1.235)
        check("pinned: scenario ICs, agent ICs ignored",
              req["x_b"] == SCENARIOS["pd"]["B0"] and req["scenario"] == "pd")
        check("counted once", rec.imagine_calls == 1 and len(rec.imagine_log) == 1)
        check("sims untouched", rec.sim_count == 0)
        check("budget reported", out["imagine_calls_used"] == 1 and out["imagine_cap"] == 5)

        n_before = len(calls())
        again = sk.run(guard_model="lqdg")
        check("cache: no rerun, not counted",
              again["cached"] is True and len(calls()) == n_before and rec.imagine_calls == 1)

        # --- agent-facing fields only; the rest goes to the recorder log
        check("agent result: rounded predictor fields",
              out["min_d_GB_m"] == 150.0 and out["t_min_d_GB_s"] == 321.1
              and out["d_BL_at_min_d_GB_m"] == 412.3
              and out["t_first_inside_m"] == {"300": 200.0, "150": 321.1, "80": None})
        check("agent result: no waypoints/path/ckpt",
              not ({"waypoints", "path_lady_rel", "ckpt", "ckpt_sha256",
                    "max_abs_u_requested", "seed"} & set(out)))
        full = rec.imagine_log[0]  # the real call (the cache hit above appended after it)
        check("imagine_log keeps the full dict",
              full["waypoints"] == [[-300.0, 0.0, 200.0]] and "path_lady_rel" in full
              and full["ckpt_sha256"] == "x" * 64 and full["guard_model"] == "lqdg"
              and full["effort"] == "quick" and "wall_s" in full)
        check("cached call logs small entry",
              (sk.run(guard_model="lqdg"), rec.imagine_log[-1].get("cached"))[1] is True
              and "waypoints" not in rec.imagine_log[-1])

        # --- validation
        check("unknown guard_model", sk.run(guard_model="hj_reachability")["ok"] is False)
        check("unknown effort", sk.run(guard_model="pd", effort="turbo")["ok"] is False)

        # --- budget cap: 4 more distinct calls fill it, the next is refused
        for g in ["pd", "sentinel", "lqdg_hybrid", "zem_dg"]:
            sk.run(guard_model=g)
        check("five used", rec.imagine_calls == 5)
        capped = sk.run(guard_model="lqdg_defender")
        check("sixth refused", capped["ok"] is False and "budget" in capped["error"]
              and rec.imagine_calls == 5)

        # --- failure modes (fresh recorder each, so the cap is not in the way)
        sl.ACTIVE_RECORDER = rec2 = sl.Recorder("pd", sim_cap=5, oracle_best=None)
        os.environ["LBG_TRAIN_PYTHON"] = "/nonexistent/python"
        miss = sk.run(guard_model="pd", effort="normal")
        check("missing interpreter -> error, not counted",
              miss["ok"] is False and "interpreter" in miss["error"] and rec2.imagine_calls == 0)
        os.environ["LBG_TRAIN_PYTHON"] = sys.executable

        os.environ["FAKE_MODE"] = "crash"
        crash = sk.run(guard_model="pd", effort="normal")
        check("crash -> error with stderr tail",
              crash["ok"] is False and "boom" in crash.get("stderr_tail", "")
              and rec2.imagine_calls == 1)

        os.environ["FAKE_MODE"] = "badjson"
        bad = sk.run(guard_model="lqdg", effort="normal")
        check("exit 0 non-JSON -> invalid JSON error + stderr_tail",
              bad["ok"] is False and "invalid JSON from imagine" in bad["error"]
              and "odd" in bad.get("stderr_tail", ""))

        os.environ["FAKE_MODE"] = "sleep"
        sk.SUBPROCESS_TIMEOUT_S = 0.5
        slow = sk.run(guard_model="sentinel", effort="normal")
        check("timeout -> error", slow["ok"] is False and "timed out" in slow["error"])
        check("timeout carries stderr_tail key", "stderr_tail" in slow)

        # --- truncated results are returned, never cached
        os.environ["FAKE_MODE"] = "truncated"
        sl.ACTIVE_RECORDER = r_t = sl.Recorder("pd", sim_cap=5, oracle_best=None)
        n_t = len(calls())
        t1 = sk.run(guard_model="pd", effort="normal")
        t2 = sk.run(guard_model="pd", effort="normal")
        check("truncated: returned, not cached, repeat reruns and counts",
              t1["ok"] and t1["outcome"] == "truncated" and not t2.get("cached")
              and len(calls()) == n_t + 2 and r_t.imagine_calls == 2)

        # --- fresh recorders in sequence: no stale cache hit across runs
        os.environ["FAKE_MODE"] = "ok"
        sk.SUBPROCESS_TIMEOUT_S = 300.0
        sl.ACTIVE_RECORDER = r_a = sl.Recorder("pd", sim_cap=5, oracle_best=None)
        first = sk.run(guard_model="zem_dg", effort="quick")
        n_a = len(calls())
        check("rec A first call counted", first["ok"] and r_a.imagine_calls == 1)
        del r_a
        import gc
        gc.collect()
        sl.ACTIVE_RECORDER = r_b = sl.Recorder("pd", sim_cap=5, oracle_best=None)
        second = sk.run(guard_model="zem_dg", effort="quick")
        check("rec B first call runs subprocess and counts",
              len(calls()) == n_a + 1 and r_b.imagine_calls == 1 and not second.get("cached"))
        hit = sk.run(guard_model="zem_dg", effort="quick")
        check("cached result has current calls_used",
              hit["cached"] is True and hit["imagine_calls_used"] == 1)
        sl.ACTIVE_RECORDER = None

    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
