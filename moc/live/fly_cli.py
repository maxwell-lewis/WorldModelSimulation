#!/usr/bin/env python
"""Fly one supervisory live flight from the command line, one decision per call.

For an external agent (e.g. a Claude Code subagent) as the supervisor. Each call
replays the flight from t = 0 through every earlier action, applies the new one
and prints the checkpoint report as JSON. The Rust Session is deterministic and
segment-invariant, so the replay is the same flight.

  fly_cli.py prompt   --state F --scenario S [--ic-seed K]  # write state, print briefing
  fly_cli.py set      --state F --json '{"params": {...}, "waypoints": [...], "wp_radius": 30}'
  fly_cli.py continue --state F [--next-s 30] [--lady-within M] [--guard-within M] [--stop-on-cbf]
  fly_cli.py propagate --state F --seconds 120     # thrust-free HCW look-ahead, all three craft
  fly_cli.py view     --state F                    # current report, no action
  fly_cli.py record   --state F --out PATH [--model NAME] [--rep N] [--arm A] [--memory-file M]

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
from live.live_lib import build_live_prompt, live_system_prompt  # noqa: E402
from live.session import LiveSession  # noqa: E402

PROPAGATE_MAX_S = 300.0
CLI_NOTE = (
    "\n\nCommand mapping for this session (you call these through the shell, one per "
    "decision): set_controller -> `set --json '{...}'` (same arguments as JSON: params, "
    "waypoints, wp_radius); continue_flight -> `continue --next-s N [--lady-within M] "
    "[--guard-within M] [--stop-on-cbf]`; the only look-ahead tool is `propagate --seconds N` "
    "(thrust-free HCW prediction of all three craft from the current states). Each command "
    "counts as one turn."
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


def _rebuild(st: dict) -> Flight:
    flight = Flight(LiveSession(st["scenario"], st.get("ic_seed")))
    for kind, kwargs in st["actions"]:
        _apply(flight, kind, kwargs)
    return flight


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


def _apply(flight: Flight, kind: str, kwargs: dict):
    flight.on_turn()
    if kind == "noop_error":   # a rejected call: it cost the turn, changed nothing
        return None
    if kind == "set":
        return flight.gate("set_controller", flight.set_controller)(**kwargs)
    if kind == "continue":
        return flight.gate("continue_flight", flight.continue_flight)(**kwargs)
    if kind == "propagate":
        return flight.gate("propagate", lambda seconds: _propagate(flight, seconds))(**kwargs)
    raise ValueError(f"unknown action {kind}")


def _act(path: Path, kind: str, kwargs: dict) -> None:
    st = _load(path)
    flight = _rebuild(st)
    try:
        out = _apply(flight, kind, kwargs)
    except (ValueError, TypeError) as e:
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prompt", "set", "continue", "propagate", "view", "record"])
    ap.add_argument("--state", required=True)
    ap.add_argument("--scenario")
    ap.add_argument("--ic-seed", type=int, help="shift the Lady/Guard start (session.jittered_ics)")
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
        _save(path, {"scenario": a.scenario, "ic_seed": a.ic_seed, "actions": [], "trace": [],
                     "t0": time.time()})
        flight = Flight(LiveSession(a.scenario, a.ic_seed))
        print(live_system_prompt() + CLI_NOTE + "\n\n" +
              build_live_prompt(a.scenario, flight.start_view(), imagine=False))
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
    if a.cmd == "propagate":
        s = a.seconds if a.seconds is not None else 120.0
        if not (0 < s <= PROPAGATE_MAX_S):
            print(json.dumps({"ok": False, "error": f"--seconds must be in (0, {PROPAGATE_MAX_S:g}]"}))
            return
        _act(path, "propagate", {"seconds": s})
        return
    st = _load(path)
    flight = _rebuild(st)
    if a.cmd == "view":
        print(json.dumps(flight._view(flight.s.peek()), default=_jdefault))
        return
    # record
    flight.finish()
    memory = Path(a.memory_file).read_text() if a.memory_file else None
    rec = {"scenario": st["scenario"], "arm": a.arm, "rep": a.rep, "model": a.model,
           "memory": memory, "ic_seed": st.get("ic_seed"), "ics": flight.s.ics,
           "specialist": None, "imagine_enabled": False, **flight.record(),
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
