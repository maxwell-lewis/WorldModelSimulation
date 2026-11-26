"""Supervisory live flight: the router picks a specialist, that specialist
supervises one 900 s flight through the Flight tools.

The agent loop is the study's own (agent.loop.run_agent); only its base
system prompt is swapped for the live one, inside this process, for the
duration of the call. No study module is edited.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import loop as loop_mod  # noqa: E402
from agent.loop import AgentConfig, run_agent  # noqa: E402
from agent.registry import Skill, SkillRegistry  # noqa: E402
from agent.router import route  # noqa: E402
from agent.specialists import ALL_SPECIALISTS  # noqa: E402  (key check only)
from live import flight as fl  # noqa: E402
from live import imagine_live  # noqa: E402
from live.flight import Flight  # noqa: E402
from live.session import LiveSession  # noqa: E402
from experiments.study_lib import build_prompt as build_study_prompt  # noqa: E402
from oracle.evaluate import BOUNDS  # noqa: E402

READ_ONLY_SKILLS = ["hcw_propagate", "analyze_geometry", "mpc_solve", "safety_check"]
TOTAL_TURNS = 75

LIVE_BIAS: dict[str, str] = {
    "tactician": (
        "You are the TACTICIAN specialist. Your strength is rapid tactical iteration: commit to "
        "an approach (direct, cross-track flank with z waypoints, radial dive, along-track drift), "
        "fly it for a checkpoint or two, read the report, and when it is not working switch to a "
        "different approach rather than tweaking the same one. Lean on geometric intuition: which "
        "axis is clear of the Guard, from where the Bandit can approach the Lady. Shape approaches "
        "with waypoints."),
    "tuner": (
        "You are the TUNER specialist. Your strength is methodical adjustment of the controller. "
        "Change one setting at a time, fly to the next checkpoint, and compare d_BL, d_BG and the "
        "closing speeds with the previous checkpoint before the next change. Don't guess, measure. "
        "If a change shows no effect, try a different setting. Common useful settings: wL_pos, "
        "wL_vel, wKOZ, cbf_k0, cbf_k1, gammaK, wp_radius."),
    "geometer": (
        "You are the GEOMETER specialist. Your strength is reasoning about orbital mechanics and "
        "HCW dynamics BEFORE committing to settings. Use hcw_propagate on the current states to "
        "predict free-flight motion of the Bandit, Lady and Guard. Use mpc_solve to query what the "
        "controller would do at the current state with your candidate weights. Use safety_check to "
        "verify candidate accelerations against the CBF. Only change settings when you have a "
        "physics-grounded hypothesis. The energy-matching condition (dot_y_0 = -2 n x_0) is often "
        "relevant."),
}
assert set(LIVE_BIAS) == set(ALL_SPECIALISTS)


def arm_name(imagine: bool) -> str:
    return "live_imagine" if imagine else "live"


def default_out_dir(imagine: bool) -> Path:
    return ROOT / "results" / ("live_runs_imagine" if imagine else "live_runs")


def record_path(out_dir: Path, scenario: str, imagine: bool, rep: int) -> Path:
    return Path(out_dir) / f"{scenario}__{arm_name(imagine)}__rep{rep}.json"


def _tunables_text(defaults: dict) -> str:
    rows = [f"  - {k}: [{lo:g}, {hi:g}] ({kind}), now {defaults[k]:g}"
            for k, (lo, hi, kind) in BOUNDS.items()]
    return "\n".join(rows)


def live_system_prompt() -> str:
    return (
        "You supervise a Bandit spacecraft during ONE live close-proximity flight "
        "(Lady-Bandit-Guard, HCW dynamics, LVLH frame: x radial, y along-track, "
        "z cross-track; metres and m/s). A model-predictive controller with an ECBF "
        "safety filter flies the Bandit every 0.2 s; you cannot command thrust "
        "directly. The flight is paused while you think.\n"
        "At each checkpoint you see the current states, distances and closing speeds "
        "(closing speeds are positive when the distance is shrinking). u_B_last is the "
        "last control the controller applied, [ux, uy, uz] in m/s^2. "
        "You may:\n"
        "  1. change the controller with set_controller (tunable weights and gains, "
        "and waypoints given as [x, y, z] offsets from the Lady, flown in order);\n"
        "  2. use the look-ahead tools on the CURRENT states from the report "
        "(mpc_solve needs the current guard_state and u_prev: pass u_B_last as u_prev, "
        "otherwise it uses defaults that do not match the live controller);\n"
        f"  3. call continue_flight to fly to your next checkpoint: next_s {fl.NEXT_S_MIN:.0f}-{fl.NEXT_S_MAX:.0f} s, "
        "optionally stopping early when the Guard comes within guard_within_m, the "
        "Lady within lady_within_m, or the safety filter engages (stop_on_cbf).\n"
        "There is no simulator for what-if runs: the only real flight is this one. "
        f"Budget: at most {fl.TURNS_PER_CHECKPOINT} turns per checkpoint (after that the "
        f"flight continues {fl.NEXT_S_DEFAULT:.0f} s on its own) and {fl.CHECKPOINT_CAP} "
        "checkpoints; after the last one the flight finishes on its current settings. "
        "End every checkpoint with continue_flight. "
        f"Total budget: {TOTAL_TURNS} turns per flight. Replying without a tool call ends "
        "supervision for good: the rest of the flight is then flown on the current settings. "
        "When the flight is over, reply with a one-line summary and stop."
    )


_STUDY_LAST_LINE = "Find a controller configuration that achieves this."


def build_live_prompt(scenario: str, start_view: dict, imagine: bool) -> str:
    # Shared objective text is the config-only study's own, minus its last line.
    study = build_study_prompt(scenario, imagine=False)
    lines = study.split("\n")
    assert lines[-1] == _STUDY_LAST_LINE, "study prompt's final line changed"
    shared = "\n".join(lines[:-1])
    text = (
        f"{shared}\n"
        "The flight is paused at t = 0 s on the default controller settings. "
        "Tunable settings (range, scale, current value):\n"
        f"{_tunables_text(start_view['settings'])}\n"
        f"Checkpoint report at t = 0 s:\n{json.dumps(start_view)}"
    )
    if imagine:
        text += ("\nYou also have `imagine`, a learned world-model look-ahead from the current "
                 "state (no simulation of your own controller).")
    return text


def build_blind_prompt(start_view: dict, d_min: float = 80.0) -> str:
    """The live briefing without the scenario name or the Guard's policy."""
    return (
        "The Guard's policy is not given and may change during the flight.\n"
        f"The Guard enforces a keep-out radius d_min = {d_min:.0f} m "
        "(the minimum Bandit-Guard distance you must respect).\n"
        "Lady is passive: she never thrusts and drifts under HCW dynamics. "
        "Simulation horizon T_sim = 900 s.\n"
        "Objective: get the Bandit within 5 m of the Lady while keeping the "
        "Bandit-Guard distance >= 80 m.\n"
        "The flight is paused at t = 0 s on the default controller settings. "
        "Tunable settings (range, scale, current value):\n"
        f"{_tunables_text(start_view['settings'])}\n"
        f"Checkpoint report at t = 0 s:\n{json.dumps(start_view)}"
    )


def _tool(name: str, description: str, parameters: dict, fn) -> Skill:
    return Skill(name=name, description=description, parameters=parameters, body="",
                 folder=ROOT / "live", run_fn=fn, metadata={})


SET_CONTROLLER_PARAMS = {
    "type": "object",
    "properties": {
        "params": {"type": "object", "description": "Any subset of the tunable settings.",
                   "properties": {k: {"type": "number"} for k in BOUNDS}},
        "waypoints": {"type": "array", "description": "[[x, y, z], ...] offsets from the Lady, m.",
                      "items": {"type": "array", "items": {"type": "number"}}},
        "wp_radius": {"type": "number", "description": "Switch to the next waypoint within this many m."},
    },
    "required": [],
}

CONTINUE_PARAMS = {
    "type": "object",
    "properties": {
        "next_s": {"type": "number", "description": f"Seconds to fly before the next checkpoint, {fl.NEXT_S_MIN:.0f}-{fl.NEXT_S_MAX:.0f}."},
        "guard_within_m": {"type": "number", "description": "Stop early if the Guard comes this close."},
        "lady_within_m": {"type": "number", "description": "Stop early if the Lady is this close."},
        "stop_on_cbf": {"type": "boolean", "description": "Stop early when the safety filter engages."},
    },
    "required": [],
}


def build_live_registry(flight: Flight, imagine: bool) -> SkillRegistry:
    full = SkillRegistry(ROOT / "skills")
    full.load_all()
    reg = SkillRegistry(full.skills_dir)
    for name in READ_ONLY_SKILLS:
        s = full.skills[name]
        reg.skills[name] = replace(s, run_fn=flight.gate(name, s.run_fn))
    for name, s in full.skills.items():
        if s.metadata.get("mandatory") and name not in reg.skills:
            reg.skills[name] = s
    reg.skills["set_controller"] = _tool(
        "set_controller",
        "Change the controller's tunable settings and/or waypoints for the rest of the flight.",
        SET_CONTROLLER_PARAMS, flight.gate("set_controller", flight.set_controller))
    reg.skills["continue_flight"] = _tool(
        "continue_flight",
        "Fly on to the next checkpoint and get its report.",
        CONTINUE_PARAMS, flight.gate("continue_flight", flight.continue_flight))
    if imagine:
        reg.skills["imagine"] = _tool(
            "imagine", imagine_live.DESCRIPTION, imagine_live.PARAMETERS,
            flight.gate("imagine", imagine_live.make_imagine_live(flight)))
    return reg


@contextlib.contextmanager
def _swapped_system_prompt(text: str):
    old = loop_mod._SYSTEM_PROMPT
    loop_mod._SYSTEM_PROMPT = text
    try:
        yield
    finally:
        loop_mod._SYSTEM_PROMPT = old


def _json_default(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def _write(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(rec, indent=1, default=_json_default))
    os.replace(tmp, path)


def _tool_trace(trace, registry) -> tuple[list[dict], int]:
    steps, unknown = [], 0
    for st in trace or []:
        if st.role != "tool":
            continue
        ok = bool((st.tool_result or {}).get("ok", False))
        steps.append({"turn": st.iteration, "tool": st.tool_name, "ok": ok})
        if registry is None or st.tool_name not in registry.skills:
            unknown += 1
    return steps, unknown


def _join_err(a, b):
    return b if a is None else f"{a} | {b}"


def run_live_flight(scenario: str, imagine: bool, rep: int, out_dir: Path,
                    total_turns: int = TOTAL_TURNS, verbose: bool = True) -> dict:
    t0 = time.time()
    path = record_path(out_dir, scenario, imagine, rep)
    flight = Flight(LiveSession(scenario))
    goal = build_live_prompt(scenario, flight.start_view(), imagine)
    specialist, final, error, trace, registry = None, "", None, [], None
    router_turns = 0
    prev_hook = loop_mod.on_llm_turn
    loop_mod.on_llm_turn = flight.on_turn
    try:
        specialist = route(goal)
        router_turns = 1
        registry = build_live_registry(flight, imagine)
        extra = (LIVE_BIAS[specialist]
                 + "\n\nIn this live flight only the tools listed below exist; ignore any "
                   "mention of other skills. Never ask for a simulation: fly the real one.")
        with _swapped_system_prompt(live_system_prompt()):
            final, trace = run_agent(goal, registry,
                                     AgentConfig(max_iterations=total_turns, verbose=verbose),
                                     extra_system=extra)
    except Exception as e:  # noqa: BLE001 — recorded; the launcher decides
        error = f"{type(e).__name__}: {e}"
    finally:
        loop_mod.on_llm_turn = prev_hook
    try:
        flight.finish()
        tool_trace, unknown = _tool_trace(trace, registry)
        brec = flight.record()
        rec = {
            "scenario": scenario, "arm": arm_name(imagine), "rep": rep, "specialist": specialist,
            "router_turns": router_turns,
            "imagine_enabled": imagine, "goal": goal,
            **brec,
            "outcome": "capture" if brec["reached_lady"] else "timeout",
            "tool_trace": tool_trace, "unknown_tool_calls": unknown,
            "imagine_calls": flight.imagine_calls, "imagine_wall_s": flight.imagine_wall_s,
            "imagine_log": flight.imagine_log,
            "imagine_horizon_default_s": imagine_live.HORIZON_DEFAULT_S,
            "turn_cap": total_turns, "elapsed_s": time.time() - t0,
            "final_answer": (final or "")[:2000], "error": error,
        }
        _write(path, rec)
    except Exception as e:  # noqa: BLE001 — a missing file would hide the failure
        rec = {"scenario": scenario, "arm": arm_name(imagine), "rep": rep,
               "specialist": specialist, "router_turns": router_turns,
               "imagine_enabled": imagine, "turn_cap": total_turns,
               "elapsed_s": time.time() - t0,
               "error": _join_err(error, f"{type(e).__name__}: {e}")}
        _write(path, rec)
    return rec
