"""Blind live flights: live-only Guards, the blind briefing, guard_fit and the
stored imagine results of fly_cli.

Run: .venv-live/bin/python tests/test_live_blind.py
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from live import fly_cli, guard_fit, scripted_pass  # noqa: E402
from live.flight import Flight  # noqa: E402
from live.session import LIVE_SCENARIOS, LiveSession, jittered_ics  # noqa: E402

CLI = [sys.executable, str(ROOT / "live" / "fly_cli.py")]


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    # -- live-only Guards fly ---------------------------------------------
    for name in LIVE_SCENARIOS:
        rep = LiveSession(name).advance(float("inf"))
        check(f"{name}: flies to the end", np.isfinite(rep["d_bl_min"]) and np.isfinite(rep["d_bg_min"]))

    sw, pd = LiveSession("switch_pd_hybrid"), LiveSession("pd")
    sw.advance(400.0)
    pd.advance(400.0)
    g_sw, g_pd = np.asarray(sw.logs()["X_G"]), np.asarray(pd.logs()["X_G"])
    k = int(round(300.0 / sw.params.dt))        # the step at t = 300 s flies the second law
    check("switch_pd_hybrid: Guard equals pd up to the switch", np.array_equal(g_sw[:k + 1], g_pd[:k + 1]))
    check("switch_pd_hybrid: Guard differs after the switch", not np.allclose(g_sw[k + 50], g_pd[k + 50]))

    # -- start geometry ----------------------------------------------------
    behind, between = jittered_ics(9), jittered_ics(9, "between")
    check("geometry: 'behind' is the default and seeds are unchanged",
          behind == jittered_ics(9, "behind") and behind["G0"][:3] == [-416.7, -135.2, 224.6])
    b, l, g = (np.array(between[k][:3]) for k in ("B0", "L0", "G0"))
    check("geometry between: same Lady, Guard nearer the Lady than the Bandit is",
          between["L0"] == behind["L0"] and np.linalg.norm(g - l) < np.linalg.norm(b - l)
          and np.linalg.norm(g - b) < np.linalg.norm(l - b))
    try:
        LiveSession("pd", None, "between")
        needs_seed = False
    except ValueError:
        needs_seed = True
    check("geometry between needs a seed", needs_seed)

    # -- scripted pass (non-LLM baseline) ----------------------------------
    a, b = scripted_pass.fly("pd", 16), scripted_pass.fly("pd", 16)
    check("scripted pass: deterministic, feasible against pd on seed 16",
          a == b and a["feasible"] and a["d_BG_min"] >= 80.0)
    check("scripted pass: loses to a Guard that turns into the Lady-racer",
          not scripted_pass.fly("switch_def_sentinel_t80", 9)["feasible"])

    leg = ((-1.0, -1.0, -1.0), 40.0)
    a, b = (scripted_pass.fly("switch_def_sentinel_t80", 9, opening=leg) for _ in range(2))
    check("scripted pass: an opening leg is replayed exactly and changes the flight",
          a == b and a["opening"] == [list(leg[0]), leg[1]]
          and a["d_BL_min"] != scripted_pass.fly("switch_def_sentinel_t80", 9)["d_BL_min"])
    one = scripted_pass._search_one(("pd", 16, "behind"))
    check("hindsight search: counts winning legs and keeps the plain result",
          one["plain_feasible"] and one["legs_tried"] == 64
          and one["legs_feasible"] == len(one["feasible_legs"]))

    # -- guard_fit ---------------------------------------------------------
    for scen, law in (("pd", "pd"), ("lqdg", "lqdg"), ("lqdg_defender_hard", "lqdg_defender_a0.7"),
                      ("lqdg_defender_easy", "lqdg_defender_a0.3"), ("lqdg_hybrid", "lqdg_hybrid_a0.3")):
        s = LiveSession(scen)
        s.advance(120.0)
        out = guard_fit.fit(s, window_s=60.0, windows=2)
        w = out["windows"][-1]
        check(f"guard_fit {scen}: true law fits exactly",
              w["rms_residual_mm_s2"][law] < 1e-3)
        check(f"guard_fit {scen}: true law is among the best fits",
              w["rms_residual_mm_s2"][w["best_fit"]] < 1e-3)

    s = LiveSession("zem_dg")
    s.advance(120.0)
    w = guard_fit.fit(s, 60.0, 1)["windows"][-1]
    check("guard_fit zem_dg: no known law fits", min(w["rms_residual_mm_s2"].values()) > 1.0)

    sw.advance(420.0)
    wins = guard_fit.fit(sw, 60.0, 7)["windows"]
    check("guard_fit switch: seven windows, oldest first",
          len(wins) == 7 and wins[0]["from_t_s"] == 0.0 and wins[-1]["to_t_s"] == 420.0)
    check("guard_fit switch: pd explains the Guard before 300 s",
          all(w["rms_residual_mm_s2"]["pd"] < 1e-3 for w in wins[:5]))
    check("guard_fit switch: pd stops explaining it after 300 s",
          all(w["rms_residual_mm_s2"]["pd"] > 1e-2 for w in wins[5:]))
    seen = {}

    def fake(h):
        seen.update(h)
        return {"law": "pd", "confidence": 0.9}

    out = guard_fit.fit(sw, 60.0, 2, recogniser=fake)
    check("guard_fit recogniser: gets the history, result is reported",
          out["recogniser"] == {"law": "pd", "confidence": 0.9}
          and seen["x_g"].shape == (len(seen["u_g_observed"]) + 1, 6) and seen["dt"] == sw.params.dt)
    check("guard_fit recogniser: a failing plug-in is reported, not raised",
          "error" in guard_fit.fit(sw, 60.0, 2, recogniser=lambda h: 1 / 0)["recogniser"])
    os.environ[guard_fit.RECOGNISER_ENV] = "json:dumps"     # any importable callable
    check("guard_fit recogniser: resolved from the environment",
          "recogniser" in guard_fit.fit(sw, 60.0, 1))
    del os.environ[guard_fit.RECOGNISER_ENV]
    check("guard_fit: no recogniser, no key", "recogniser" not in guard_fit.fit(sw, 60.0, 1))
    check("guard_fit: no history yet is an error, not a crash",
          guard_fit.fit(LiveSession("pd")).get("ok") is False)

    # -- CLI: blind briefing -----------------------------------------------
    with tempfile.TemporaryDirectory() as d:
        st = str(Path(d) / "s.json")
        p = subprocess.run(CLI + ["prompt", "--state", st, "--scenario", "sentinel", "--blind"],
                           capture_output=True, text=True)
        text = p.stdout
        check("blind prompt: prints a briefing", p.returncode == 0 and "Objective:" in text)
        check("blind prompt: no scenario or policy line",
              "Scenario:" not in text and "Guard policy:" not in text and "sentinel" not in
              text.split("Objective:")[1])
        check("blind prompt: says the Guard is unknown", "policy is not given" in text)
        check("blind prompt: lists the new commands", "guard_fit" in text and "imagine" in text)
        check("blind state is stored", json.loads(Path(st).read_text())["blind"] is True)
        p2 = subprocess.run(CLI + ["briefing", "--state", st], capture_output=True, text=True)
        check("briefing reprints the same text and keeps the state",
              p2.stdout == text and json.loads(Path(st).read_text())["actions"] == [])
        p = subprocess.run(CLI + ["prompt", "--state", st, "--scenario", "zem_dg"],
                           capture_output=True, text=True)
        check("live-only scenario needs --blind", p.returncode != 0)
        subprocess.run(CLI + ["prompt", "--state", st, "--scenario", "pd", "--blind", "--ic-seed", "9",
                              "--geometry", "between"], capture_output=True, text=True)
        subprocess.run(CLI + ["continue", "--state", st, "--next-s", "20"], capture_output=True, text=True)
        out = str(Path(d) / "rec.json")
        subprocess.run(CLI + ["record", "--state", st, "--out", out], capture_output=True, text=True)
        rec = json.loads(Path(out).read_text())
        subprocess.run(CLI + ["prompt", "--state", st, "--scenario", "pd", "--blind", "--ic-seed", "9",
                              "--tools", "guard_fit"], capture_output=True, text=True)
        subprocess.run(CLI + ["continue", "--state", st, "--next-s", "20"], capture_output=True, text=True)
        no = subprocess.run(CLI + ["propagate", "--state", st], capture_output=True, text=True)
        yes = subprocess.run(CLI + ["guard_fit", "--state", st], capture_output=True, text=True)
        check("tool subset: a command outside it is refused, one inside it runs",
              json.loads(no.stdout)["ok"] is False and "windows" in yes.stdout
              and len(json.loads(Path(st).read_text())["actions"]) == 2)
        check("geometry is stored and replayed",
              rec["geometry"] == "between" and rec["ics"] == between)
        p = subprocess.run(CLI + ["prompt", "--state", st, "--scenario", "pd"],
                           capture_output=True, text=True)
        check("named prompt unchanged: names the Guard, no new commands",
              "Guard policy: pd." in p.stdout and "guard_fit" not in p.stdout)

    # -- imagine: stored results replay without the world model -------------
    def boom(_flight):
        raise AssertionError("world model must not run on replay")

    real = fly_cli.imagine_live.make_imagine_live
    fly_cli.imagine_live.make_imagine_live = boom
    try:
        stored = ["imagine", {"guard_model": "pd", "horizon_s": None, "result": {"x": 1}, "wall_s": 2.0}]
        st = {"scenario": "pd", "ic_seed": None,
              "actions": [stored, ["continue", {"next_s": 30.0, "lady_within_m": None,
                                                "guard_within_m": None, "stop_on_cbf": False}]]}
        flight = fly_cli._rebuild(st)
        check("imagine replay: counted, world model not called",
              flight.imagine_calls == 1 and flight.s.t == 30.0)
        flight = Flight(LiveSession("pd"))
        for _ in range(fly_cli.IMAGINE_CLI_CAP):
            fly_cli._apply(flight, *stored, replay=True)
            flight.turns_since_checkpoint = 0
        try:
            fly_cli._apply(flight, *stored, replay=True)
            capped = False
        except ValueError:
            capped = True
        check("imagine: capped per flight", capped)
    finally:
        fly_cli.imagine_live.make_imagine_live = real

    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
