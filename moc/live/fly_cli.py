#!/usr/bin/env python
"""Fly one supervisory live flight from the command line, one decision per call.

For an external agent (e.g. a Claude Code subagent) as the supervisor. Each call
replays the flight from t = 0 through every earlier action, applies the new one
and prints the checkpoint report as JSON. The Rust Session is deterministic and
segment-invariant, so the replay is the same flight.

  fly_cli.py prompt   --state F --scenario S [--ic-seed K] [--geometry G] [--blind]  # write state, print briefing
  fly_cli.py briefing --state F                    # reprint the briefing of an existing state
  fly_cli.py set      --state F --json '{"params": {...}, "waypoints": [...], "wp_radius": 30}'
  fly_cli.py continue --state F [--next-s 30] [--lady-within M] [--guard-within M] [--stop-on-cbf]
  fly_cli.py propagate --state F --seconds 120     # thrust-free HCW look-ahead, all three craft
  fly_cli.py view     --state F                    # current report, no action
  fly_cli.py imagine  --state F --guard-model M [--horizon-s 120]   # world-model look-ahead (blind flights)
  fly_cli.py guard_fit --state F [--window-s 60] [--windows 4]      # observed Guard thrust vs known laws
  fly_cli.py record   --state F --out PATH [--model NAME] [--rep N] [--arm A] [--memory-file M]
                      [--guard-guess TEXT]

A --blind briefing names neither the scenario nor the Guard policy; the
live-only scenarios (session.LIVE_SCENARIOS) can only be flown blind.

The same Flight gate as the in-process arm applies: more than TURNS_PER_CHECKPOINT
non-continue calls at one checkpoint auto-continue the flight.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lbg  # noqa: E402
from live import flight as fl  # noqa: E402
from live.flight import Flight  # noqa: E402
from live import guard_fit, imagine_live  # noqa: E402
from live.live_lib import build_blind_prompt, build_live_prompt, live_system_prompt  # noqa: E402
from live.session import ALL_SCENARIOS, GEOMETRIES, LIVE_SCENARIOS, LiveSession  # noqa: E402

PROPAGATE_MAX_S = 300.0
IMAGINE_CLI_CAP = 4
CLI_NOTE = (
    "\n\nCommand mapping for this session (you call these through the shell, one per "
    "decision): set_controller -> `set --json '{...}'` (same arguments as JSON: params, "
    "waypoints, wp_radius); continue_flight -> `continue --next-s N [--lady-within M] "
    "[--guard-within M] [--stop-on-cbf]`; the only look-ahead tool is `propagate --seconds N` "
    "(thrust-free HCW prediction of all three craft from the current states). Each command "
    "counts as one turn."
)
BLIND_NOTE = (
    " Two more commands are available on this flight: `imagine --guard-model M "
    f"[--horizon-s N]` (M one of {list(imagine_live._sk.GUARD_MODELS)}; a learned world-model "
    "planner flies the next 60-180 s against that learned Guard model and returns the predicted "
    f"outcome and a Guard threat timeline; at most {IMAGINE_CLI_CAP} calls per flight, ~1-2 min "
    "wall each) and `guard_fit [--window-s 60] [--windows 4]` (compares the Guard's observed "
    f"thrust so far with these known laws: {[c[0] for c in guard_fit.CANDIDATES]}; RMS "
    "difference per time window)."
)


def _jdefault(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _save(path: Path, st: dict) -> None:
    path.write_text(json.dumps(st, default=_jdefault))


OPTIONAL_TOOLS = ("propagate", "imagine", "guard_fit")   # a pilot profile may lack some


def _session(st: dict) -> LiveSession:
    return LiveSession(st["scenario"], st.get("ic_seed"), st.get("geometry") or "behind")


def _rebuild(st: dict) -> Flight:
    flight = Flight(_session(st))
    for kind, kwargs in st["actions"]:
        _apply(flight, kind, kwargs, replay=True)
    return flight


def _imagine(flight: Flight, kwargs: dict) -> dict:
    """World-model look-ahead. The result is kept in the action itself, so a
    replay returns it without running the world model again."""
    if flight.imagine_calls >= IMAGINE_CLI_CAP:
        raise ValueError(f"imagine budget exhausted ({IMAGINE_CLI_CAP} calls per flight)")
    if "result" in kwargs:
        flight.imagine_calls += 1
        flight.imagine_wall_s += kwargs.get("wall_s", 0.0)
        return kwargs["result"]
    t0 = time.time()
    view = imagine_live.make_imagine_live(flight)(kwargs["guard_model"], kwargs.get("horizon_s"))
    view["imagine_cap"] = IMAGINE_CLI_CAP
    kwargs["result"], kwargs["wall_s"] = view, time.time() - t0
    return view


def _propagate(flight: Flight, seconds: float) -> dict:
    p = flight.s.params
    n = p.n_mean_motion() if callable(p.n_mean_motion) else p.n_mean_motion
    a_d, _ = lbg.hcw_discretized(n, p.dt)
    a_d = np.asarray(a_d)
    rep = flight.s.peek()
    xs = {k: np.asarray(rep[k], float) for k in ("x_b", "x_l", "x_g")}
    steps = int(round(seconds / p.dt))
    d_bl, d_bg = [], []
    for _ in range(steps):
        xs = {k: a_d @ v for k, v in xs.items()}
        d_bl.append(float(np.linalg.norm(xs["x_b"][:3] - xs["x_l"][:3])))
        d_bg.append(float(np.linalg.norm(xs["x_b"][:3] - xs["x_g"][:3])))
    i, j = int(np.argmin(d_bl)), int(np.argmin(d_bg))
    r = lambda v: [round(float(c), 2 if n < 3 else 4) for n, c in enumerate(v)]  # noqa: E731
    return {"note": "thrust-free drift of all three craft (the Guard and the Bandit's "
                    "controller are NOT modelled)",
            "from_t_s": round(flight.s.t, 1), "seconds": seconds,
            "bandit": r(xs["x_b"]), "lady": r(xs["x_l"]), "guard": r(xs["x_g"]),
            "d_BL_min_m": round(d_bl[i], 1), "t_d_BL_min_s": round(flight.s.t + (i + 1) * p.dt, 1),
            "d_BG_min_m": round(d_bg[j], 1), "t_d_BG_min_s": round(flight.s.t + (j + 1) * p.dt, 1)}


def _apply(flight: Flight, kind: str, kwargs: dict, replay: bool = False):
    flight.on_turn()
    if kind == "noop_error":   # a rejected call: it cost the turn, changed nothing
        return None
    if kind == "set":
        return flight.gate("set_controller", flight.set_controller)(**kwargs)
    if kind == "continue":
        return flight.gate("continue_flight", flight.continue_flight)(**kwargs)
    if kind == "propagate":
        return flight.gate("propagate", lambda seconds: _propagate(flight, seconds))(**kwargs)
    if kind == "imagine":
        return flight.gate("imagine", lambda: _imagine(flight, kwargs))()
    if kind == "guard_fit":   # read-only: a replay only needs the turn bookkeeping
        return flight.gate("guard_fit", lambda **kw: None if replay else guard_fit.fit(flight.s, **kw))(**kwargs)
    raise ValueError(f"unknown action {kind}")


def _act(path: Path, kind: str, kwargs: dict) -> None:
    st = _load(path)
    flight = _rebuild(st)
    try:
        out = _apply(flight, kind, kwargs)
    except (ValueError, TypeError, RuntimeError) as e:
        # A rejected call still costs the turn (as in the in-process arm).
        st["actions"].append(["noop_error", {}])
        st["errors"] = st.get("errors", 0) + 1
        _save(path, st)
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
        return
    st["actions"].append([kind, kwargs])
    st["trace"].append({"turn": len(st["actions"]), "tool": kind})
    _save(path, st)
    print(json.dumps(out, default=_jdefault))


def _briefing(scenario: str, blind: bool, flight: Flight) -> str:
    if blind:
        d_min = float(ALL_SCENARIOS[scenario].get("d_min", 80.0))
        return (live_system_prompt() + CLI_NOTE + BLIND_NOTE + "\n\n" +
                build_blind_prompt(flight.start_view(), d_min))
    return (live_system_prompt() + CLI_NOTE + "\n\n" +
            build_live_prompt(scenario, flight.start_view(), imagine=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prompt", "briefing", "set", "continue", "propagate", "imagine",
                                    "guard_fit", "view", "record"])
    ap.add_argument("--state", required=True)
    ap.add_argument("--scenario")
    ap.add_argument("--ic-seed", type=int, help="shift the Lady/Guard start (session.jittered_ics)")
    ap.add_argument("--geometry", default="behind", choices=GEOMETRIES,
                    help="start layout: Guard behind the Bandit, or between it and the Lady "
                         "(needs --ic-seed)")
    ap.add_argument("--blind", action="store_true",
                    help="briefing without the scenario name or the Guard policy")
    ap.add_argument("--tools", help="prompt: comma list of the optional commands this pilot may "
                                    "use (propagate, imagine, guard_fit); default all")
    ap.add_argument("--specialist", help="record: the specialist profile the pilot flew as")
    ap.add_argument("--guard-model")
    ap.add_argument("--horizon-s", type=float)
    ap.add_argument("--window-s", type=float, default=60.0)
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--guard-guess", help="the Guard the supervisor said it faced (record)")
    ap.add_argument("--json")
    ap.add_argument("--next-s", type=float)
    ap.add_argument("--lady-within", type=float)
    ap.add_argument("--guard-within", type=float)
    ap.add_argument("--stop-on-cbf", action="store_true")
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--out")
    ap.add_argument("--model", default="claude")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--arm", default="live_claude")
    ap.add_argument("--memory-file", help="notes from earlier flights the supervisor was given")
    a = ap.parse_args()
    path = Path(a.state)

    if a.cmd == "prompt":
        if not a.scenario:
            sys.exit("--scenario required")
        if a.scenario in LIVE_SCENARIOS and not a.blind:
            sys.exit(f"{a.scenario} is a live-only scenario: fly it with --blind")
        flight = Flight(LiveSession(a.scenario, a.ic_seed, a.geometry))
        tools = None
        if a.tools is not None:
            tools = [t for t in a.tools.split(",") if t]
            bad = [t for t in tools if t not in OPTIONAL_TOOLS]
            if bad:
                sys.exit(f"--tools: unknown {bad}; choose from {list(OPTIONAL_TOOLS)}")
        _save(path, {"scenario": a.scenario, "ic_seed": a.ic_seed, "geometry": a.geometry,
                     "blind": a.blind, "tools": tools, "actions": [], "trace": [], "t0": time.time()})
        print(_briefing(a.scenario, a.blind, flight))
        return
    if a.cmd == "briefing":   # reprint for a pilot who must not see the scenario name
        st = _load(path)
        print(_briefing(st["scenario"], bool(st.get("blind")), Flight(_session(st))))
        return
    if a.cmd == "set":
        try:
            kwargs = json.loads(a.json or "{}")
        except ValueError as e:
            print(json.dumps({"ok": False, "error": f"bad JSON: {e}"}))
            return
        if not isinstance(kwargs, dict):
            print(json.dumps({"ok": False, "error": "--json must be an object"}))
            return
        _act(path, "set", kwargs)
        return
    if a.cmd == "continue":
        kw = {"next_s": a.next_s if a.next_s is not None else fl.NEXT_S_DEFAULT,
              "lady_within_m": a.lady_within, "guard_within_m": a.guard_within,
              "stop_on_cbf": a.stop_on_cbf}
        _act(path, "continue", kw)
        return
    if a.cmd in OPTIONAL_TOOLS:
        allowed = _load(path).get("tools")
        if allowed is not None and a.cmd not in allowed:
            print(json.dumps({"ok": False, "error": f"{a.cmd} is not among this flight's commands "
                                                    f"(set, continue, view, {', '.join(allowed)})"}))
            return
    if a.cmd == "propagate":
        s = a.seconds if a.seconds is not None else 120.0
        if not (0 < s <= PROPAGATE_MAX_S):
            print(json.dumps({"ok": False, "error": f"--seconds must be in (0, {PROPAGATE_MAX_S:g}]"}))
            return
        _act(path, "propagate", {"seconds": s})
        return
    if a.cmd == "imagine":
        if a.guard_model not in imagine_live._sk.GUARD_MODELS:
            print(json.dumps({"ok": False, "error": "--guard-model must be one of "
                                                    f"{list(imagine_live._sk.GUARD_MODELS)}"}))
            return
        _act(path, "imagine", {"guard_model": a.guard_model, "horizon_s": a.horizon_s})
        return
    if a.cmd == "guard_fit":
        _act(path, "guard_fit", {"window_s": a.window_s, "windows": a.windows})
        return
    st = _load(path)
    flight = _rebuild(st)
    if a.cmd == "view":
        print(json.dumps(flight._view(flight.s.peek()), default=_jdefault))
        return
    # record
    flight.finish()
    memory = Path(a.memory_file).read_text() if a.memory_file else None
    scen = ALL_SCENARIOS[st["scenario"]]
    imagines = [{k: v for k, v in kw.items()} for kind, kw in st["actions"]
                if kind == "imagine" and "result" in kw]
    rec = {"scenario": st["scenario"], "arm": a.arm, "rep": a.rep, "model": a.model,
           "memory": memory, "ic_seed": st.get("ic_seed"),
           "geometry": st.get("geometry") or "behind", "ics": flight.s.ics,
           "blind": bool(st.get("blind")), "guard_guess": a.guard_guess,
           "guard_truth": {"policy": scen["guard_policy"],
                           "kwargs": scen.get("guard_policy_kwargs", {})},
           "specialist": a.specialist, "tools": st.get("tools"), "imagine_enabled": bool(st.get("blind")),
           "imagine_calls": len(imagines), "imagine_log": imagines, **flight.record(),
           "tool_trace": st["trace"], "rejected_calls": st.get("errors", 0),
           "next_s_max": fl.NEXT_S_MAX, "next_s_default": fl.NEXT_S_DEFAULT,
           "elapsed_s": time.time() - st.get("t0", time.time()), "error": None}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1, default=_jdefault))
    print(json.dumps({k: rec[k] for k in ("scenario", "d_BL_min", "d_BG_min", "captured",
                                          "feasible", "n_checkpoints", "reconfigurations")}))


if __name__ == "__main__":
    main()
