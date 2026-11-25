"""One live flight: the tools the supervising agent calls, and their caps.

The agent never commands thrust. It re-sets the MPC/ECBF knobs
(set_controller) and flies on to its next checkpoint (continue_flight).
Every tool goes through `gate`, which enforces the per-checkpoint turn cap
(auto-continuing 60 s on the current settings) and answers "flight over"
once the flight has ended. Bad inputs raise ValueError and leave state
unchanged.
Spec: docs/superpowers/specs/2026-11-24-supervisory-live-control-design.md
"""
from __future__ import annotations

import copy
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from oracle.evaluate import BOUNDS, PARAM_NAMES  # noqa: E402

def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        v = float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) and v > 0 else default


# Checkpoint spacing. The env overrides exist for the faster-cadence follow-up
# (MOC_LIVE_NEXT_S_MAX=30, MOC_LIVE_NEXT_S_DEFAULT=30); unset, the overnight values hold.
NEXT_S_MIN = 20.0
NEXT_S_MAX = max(NEXT_S_MIN, _env_float("MOC_LIVE_NEXT_S_MAX", 120.0))
NEXT_S_DEFAULT = min(max(_env_float("MOC_LIVE_NEXT_S_DEFAULT", 60.0), NEXT_S_MIN), NEXT_S_MAX)


CHECKPOINT_CAP = _env_int("MOC_LIVE_CHECKPOINT_CAP", 25)   # overnight risk rule: 15
TURNS_PER_CHECKPOINT = 4
D_KEEPOUT = 80.0
MAX_WAYPOINTS = 10
WAYPOINT_LIMIT_M = 2000.0
WP_RADIUS_MIN_M = 1.0
WP_RADIUS_MAX_M = 200.0


def _r(x, nd=1):
    return None if x is None else round(float(x), nd)


def _finite(x, what: str) -> float:
    """Convert to a finite float or raise ValueError (never TypeError/OverflowError)."""
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError(f"{what} must be a number, got {x!r}") from e
    if not math.isfinite(v):
        raise ValueError(f"{what} must be finite, got {x!r}")
    return v


def _trigger_m(x, what: str):
    if x is None:
        return None
    v = _finite(x, what)
    if v <= 0:
        raise ValueError(f"{what} must be > 0, got {x!r}")
    return v


def _clean_next_s(x) -> float:
    if x is None:
        return NEXT_S_DEFAULT
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError(f"next_s must be a number, got {x!r}") from e
    if not math.isfinite(v):
        return NEXT_S_DEFAULT
    return min(max(v, NEXT_S_MIN), NEXT_S_MAX)


class Flight:
    def __init__(self, session):
        self.s = session
        p = session.params
        self.settings = {n: getattr(p, n) for n in PARAM_NAMES}
        self.settings["waypoints"] = [list(map(float, w)) for w in (p.waypoints or [])]
        self.settings["wp_radius"] = float(p.wp_radius)
        self.checkpoints: list[dict] = []
        self.turns_total = 0
        self.turns_since_checkpoint = 0
        self.reconfigurations = 0
        self.auto_continues = 0
        self.imagine_calls = 0
        self.imagine_wall_s = 0.0
        self.imagine_log: list[dict] = []
        self._changes: list[dict] = []
        self._tools: list[str] = []

    # -- hooks -------------------------------------------------------------
    def on_turn(self) -> None:
        self.turns_total += 1
        self.turns_since_checkpoint += 1

    # -- views -------------------------------------------------------------
    def _u_b_last(self) -> list:
        try:
            u = self.s.logs()["U_B"]
            if len(u):
                return [round(float(c), 5) for c in u[-1]]
        except (KeyError, TypeError, ValueError, IndexError):
            pass
        return [0.0, 0.0, 0.0]

    def _view(self, rep: dict) -> dict:
        def state(x):
            return [_r(c, 2 if i < 3 else 4) for i, c in enumerate(x)]
        return {
            "t_s": _r(rep["t"]),
            "trigger": rep["reason"],
            "flight_over": bool(rep["terminal"]),
            "bandit": state(rep["x_b"]),
            "lady": state(rep["x_l"]),
            "guard": state(rep["x_g"]),
            "u_B_last": self._u_b_last(),
            "d_BL_m": _r(rep["d_bl"]),
            "d_BG_m": _r(rep["d_bg"]),
            "closing_BG_mps": _r(rep["closing_bg"], 3),
            "closing_BL_mps": _r(rep["closing_bl"], 3),
            "cbf_active_frac_since_last": _r(rep["cbf_frac_since_last"], 2),
            "keepout_breach_since_last": bool(rep["breach_since_last"]),
            "d_BL_min_so_far_m": _r(rep["d_bl_min"]),
            "d_BG_min_so_far_m": _r(rep["d_bg_min"]),
            "time_left_s": _r(self.s.params.T_sim - rep["t"]),
            "settings": copy.deepcopy(self.settings),
            "checkpoints_used": len(self.checkpoints),
            "checkpoint_cap": CHECKPOINT_CAP,
        }

    def start_view(self) -> dict:
        return self._view(self.s.peek())

    # -- tools -------------------------------------------------------------
    def set_controller(self, params: dict | None = None, waypoints: list | None = None,
                       wp_radius: float | None = None, **knobs) -> dict:
        if params is not None and not isinstance(params, dict):
            raise ValueError("params must be a dict of knob name -> value")
        extra = [k for k in knobs if k not in BOUNDS]
        if extra:
            raise ValueError(f"unknown argument(s) {extra}; allowed: params, waypoints, "
                             f"wp_radius, or knobs {PARAM_NAMES}. Put knobs under `params`, "
                             "or pass them flat.")
        params = dict(params or {})
        # Shape traps: waypoints / wp_radius inside params move to their arguments
        # (an explicit argument wins); flat knobs merge into params (params wins).
        if "waypoints" in params:
            w = params.pop("waypoints")
            waypoints = waypoints if waypoints is not None else w
        if "wp_radius" in params:
            r_ = params.pop("wp_radius")
            wp_radius = wp_radius if wp_radius is not None else r_
        for k, v in knobs.items():
            params.setdefault(k, v)
        overrides: dict = {}
        for k, v in params.items():
            if k not in BOUNDS:
                raise ValueError(f"{k} is not tunable; choose from {PARAM_NAMES}")
            lo, hi, kind = BOUNDS[k]
            fv = _finite(v, k)
            val = int(round(fv)) if kind == "integer" else fv
            if not lo <= val <= hi:
                raise ValueError(f"{k}={val} outside [{lo}, {hi}]")
            overrides[k] = val
        if waypoints is not None:
            if not isinstance(waypoints, (list, tuple)) or len(waypoints) > MAX_WAYPOINTS:
                raise ValueError(f"waypoints must be a list of at most {MAX_WAYPOINTS} "
                                 "[x, y, z] entries")
            wps = []
            for w in waypoints:
                if not isinstance(w, (list, tuple)) or len(w) != 3:
                    raise ValueError("each waypoint is [x, y, z] metres from the Lady")
                c = [_finite(ci, "waypoint coordinate") for ci in w]
                if any(abs(ci) > WAYPOINT_LIMIT_M for ci in c):
                    raise ValueError(f"waypoint coordinates must satisfy |c| <= "
                                     f"{WAYPOINT_LIMIT_M} m, got {w!r}")
                wps.append(c)
            if wps != self.settings["waypoints"]:   # re-sending the same route must not restart it
                overrides["waypoints"] = wps
        if wp_radius is not None:
            r = _finite(wp_radius, "wp_radius")
            if not WP_RADIUS_MIN_M <= r <= WP_RADIUS_MAX_M:
                raise ValueError(f"wp_radius={r} outside [{WP_RADIUS_MIN_M}, {WP_RADIUS_MAX_M}]")
            overrides["wp_radius"] = r
        if not overrides:
            if waypoints is not None:   # only a repeat of the current route: not a reconfiguration
                return {"settings": copy.deepcopy(self.settings), "t_s": _r(self.s.t),
                        "note": "no change"}
            raise ValueError("nothing to change: pass params, waypoints or wp_radius")
        self.s.set_params(overrides)
        self.settings.update(copy.deepcopy(overrides))
        self.reconfigurations += 1
        self._changes.append(copy.deepcopy(overrides))
        return {"settings": copy.deepcopy(self.settings), "t_s": _r(self.s.t)}

    def continue_flight(self, next_s: float = NEXT_S_DEFAULT, guard_within_m: float | None = None,
                        lady_within_m: float | None = None, stop_on_cbf: bool = False) -> dict:
        ns = _clean_next_s(next_s)
        g = _trigger_m(guard_within_m, "guard_within_m")
        l_ = _trigger_m(lady_within_m, "lady_within_m")
        return self._continue(ns, g, l_, bool(stop_on_cbf), auto=False)

    def _log_checkpoint(self, rep, next_s, guard, lady, stop, auto) -> None:
        self.checkpoints.append({
            "t": rep["t"], "trigger": rep["reason"], "next_s": next_s, "auto": auto,
            "triggers": {"guard_within_m": guard, "lady_within_m": lady,
                         "stop_on_cbf": bool(stop)},
            "changes": self._changes, "tools": self._tools,
            "turns": self.turns_since_checkpoint,
            "d_bl": rep["d_bl"], "d_bg": rep["d_bg"], "cbf_frac": rep["cbf_frac_since_last"],
        })
        self._changes, self._tools, self.turns_since_checkpoint = [], [], 0

    def _continue(self, next_s, guard_within_m, lady_within_m, stop_on_cbf, auto) -> dict:
        if self.s.terminal:
            return {"flight_over": True, **self.record_brief()}
        rep = self.s.advance(self.s.t + next_s, guard_within_m, lady_within_m, stop_on_cbf)
        self._log_checkpoint(rep, next_s, guard_within_m, lady_within_m, stop_on_cbf, auto)
        view = self._view(rep)
        if not rep["terminal"] and len(self.checkpoints) >= CHECKPOINT_CAP:
            rep = self.s.advance(float("inf"))
            self._log_checkpoint(rep, None, None, None, False, "cap")
            view = self._view(rep)
            view["note"] = (f"checkpoint cap ({CHECKPOINT_CAP}) reached: the flight ran to the "
                            "end on the current settings")
        return view

    def gate(self, name: str, fn):
        def run(**kwargs):
            if self.s.terminal:
                return {"flight_over": True, **self.record_brief(),
                        "note": "The flight has ended. Stop calling tools and reply with a "
                                "one-line summary."}
            if name != "continue_flight" and self.turns_since_checkpoint > TURNS_PER_CHECKPOINT:
                self.auto_continues += 1
                report = self._continue(NEXT_S_DEFAULT, None, None, False, auto=True)
                return {"auto_continued": True, "report": report,
                        "note": (f"More than {TURNS_PER_CHECKPOINT} turns at one checkpoint: the "
                                 f"flight continued {NEXT_S_DEFAULT:.0f} s on the current "
                                 f"settings. {name} was not run.")}
            self._tools.append(name)
            return fn(**kwargs)
        return run

    # -- end ---------------------------------------------------------------
    def finish(self) -> None:
        if not self.s.terminal:
            self.s.advance(float("inf"))

    def record_brief(self, logs: dict | None = None) -> dict:
        if logs is None:
            logs = self.s.logs()
        d_bl = float(np.min(logs["d_BL"])) if len(logs["d_BL"]) else None
        d_bg = float(np.min(logs["d_BG"])) if len(logs["d_BG"]) else None
        return {"t_end_s": float(self.s.t), "d_BL_min": d_bl, "d_BG_min": d_bg}

    def record(self) -> dict:
        logs = self.s.logs()
        brief = self.record_brief(logs)
        d_bl, d_bg = brief["d_BL_min"], brief["d_BG_min"]
        ok_bg = d_bg is not None and d_bg >= D_KEEPOUT
        return {
            **brief,
            "reached_lady": d_bl is not None and d_bl < 1.0,
            "captured": d_bl is not None and d_bl < 1.0 and ok_bg,
            "feasible": d_bl is not None and d_bl < 5.0 and ok_bg,
            "breach": d_bg is not None and d_bg < D_KEEPOUT,
            "checkpoints": copy.deepcopy(self.checkpoints),
            "n_checkpoints": len(self.checkpoints),
            "checkpoint_cap": CHECKPOINT_CAP,
            "reconfigurations": self.reconfigurations,
            "auto_continues": self.auto_continues,
            "llm_turns": self.turns_total,
            "qp_failures": int(logs["qp_failures"]),
            "final_settings": copy.deepcopy(self.settings),
        }
