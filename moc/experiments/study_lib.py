"""
Agent-vs-BO-vs-oracle study harness (fairness-enforcing).

This module is EXPERIMENT INSTRUMENTATION. It does not modify any skill or the
agent CLI. It wraps the agent run with three guarantees so the agent competes
against the classical optimizers on identical terms:

  1. SCENARIO PINNING (hard-enforced). Every call the agent makes to the
     simulator is forced onto the canonical scenario before it runs:
     guard_policy / guard_policy_kwargs / d_min / initial conditions (B0,L0,G0)
     / passive Lady (lady_static=False, lady_impulse_prob=0) / seed=7 / T_sim=900 / use_CBF=True.
     The agent therefore controls ONLY the 10 BOUNDS controller params — exactly
     the search space the oracle (CMA-ES) and BO baseline optimize over. Any ICs
     or scenario fields the LLM passes are overridden. This is the mechanism the
     study lead asked for: "override the ability to change the starting
     parameters and enforce the base scenario fields to make it fair."

  2. SIM ACCOUNTING. We monkeypatch lbg_core.simulate.simulate (BEFORE the
     skills import it) so EVERY simulator evaluation is counted and logged in
     order — including each inner evaluation of sweep_parameters and every
     plan_waypoints call. analyze_geometry / diagnose_run / mpc_solve /
     hcw_propagate / safety_check / compare_runs do not call simulate() and so
     do not count. Scoring is recomputed via oracle.evaluate's own helpers
     (composite_score + constrained _objective) so the agent's "score" is the
     SAME number the oracle/BO report.

  3. BUDGET CAP. The run stops at sim_cap simulations (raising a BaseException
     that the skills' `except Exception` handlers cannot swallow) or at
     turn_cap LLM turns (run_agent's max_iterations), whichever comes first.
     A run that hits a cap without solving is recorded, not discarded.

Per-run output matches the oracle/BO JSON schema (see run_one_cell()).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import the simulator module and the shared scoring helpers FIRST, so we can
# patch simulate() before any skill module binds it via `from ... import simulate`.
import lbg_core.simulate as _sim_mod
from lbg_core import obs_log
from oracle.evaluate import (
    SCENARIOS, BOUNDS, composite_score, _objective, D_BG_FEASIBLE_THRESHOLD,
    D_BL_CAPTURE, is_capture,
)

_ORIG_SIMULATE = _sim_mod.simulate

# The recorder of the currently enforced run, so in-process skills (e.g.
# suggest_next_config) can read the remaining sim budget. None outside runs.
ACTIVE_RECORDER: "Recorder | None" = None

CONDITIONS = [
    "baseline_no_playbook",     # A: generalist single-agent loop, all 11 skills (12 with the optional imagine skill), no playbook
    "tactician_no_playbook",    # B
    "tuner_no_playbook",        # C
    "geometer_no_playbook",     # D
    "router_with_playbook",     # E: router picks specialist, playbook on
]

SCENARIO_ORDER = [
    "pd", "lqdg", "lqdg_defender_easy", "lqdg_hybrid", "lqdg_defender_hard",
]

# Victory geometry (the agent's stated objective): close to Lady AND respecting
# the Guard keep-out. d_min for the controller's KOZ is the scenario field; the
# feasibility floor for scoring is D_BG_FEASIBLE_THRESHOLD (80 m), identical to
# what evaluate() uses for oracle/BO.
D_BL_GOAL = 5.0

# EFFICIENCY TARGETS. simulate() ends a run on the first step with d_BL < 1 m,
# so d_BL_min below 1 m is only where the last 0.2 s step landed; the old
# fixed 0.5 m target (and oracle-d_BL * 1.05 before it) ranked that noise.
# Headline target = capture: d_BL_min < D_BL_CAPTURE (1 m) AND d_BG_min >= 80 m
# (oracle.evaluate.is_capture). Secondary = capture with d_BG_min within
# DBG_TOL of the oracle's best capture clearance. Same definitions as
# bo/run_bo.py, applied to agent, BO and oracle alike.
D_BL_TARGET = D_BL_CAPTURE
DBG_TOL = 0.05


class SimBudgetExceeded(BaseException):
    """Raised when the sim cap is hit. Subclasses BaseException on purpose so the
    skills' (and Skill.invoke's) `except Exception` cannot swallow it — it
    propagates out of run_agent/run_mixture to the harness, ending the run."""


class Recorder:
    """Per-run accumulator. One Recorder per agent run (one process)."""

    def __init__(self, scenario_name: str, sim_cap: int, oracle_best: float | None,
                 d_BG_target: float | None = None):
        scen = SCENARIOS[scenario_name]
        self.scenario_name = scenario_name
        self.scenario = {
            "guard_policy": scen["guard_policy"],
            "guard_policy_kwargs": dict(scen.get("guard_policy_kwargs", {})),
            "d_min": float(scen.get("d_min", 80.0)),
            "B0": list(scen["B0"]),
            "L0": list(scen["L0"]),
            "G0": list(scen["G0"]),
        }
        self.sim_cap = int(sim_cap)
        self.oracle_best = oracle_best
        # Headline target is capture (see D_BL_TARGET); independent of whether
        # the oracle has run. d_BG_target needs the oracle (None otherwise).
        self.target = D_BL_TARGET
        self.d_BG_target = d_BG_target

        self.sim_count = 0
        self.llm_turns = 0
        self.trace: list[dict] = []
        self.best_score = float("inf")
        self.best_dBL: float | None = None
        self.best_dBG: float | None = None
        self.sims_to_feasible: int | None = None
        self.sims_to_target: int | None = None
        self.sims_to_dBG_target: int | None = None
        # imagine skill (optional study factor): separate budget, never a sim.
        self.imagine_calls = 0
        self.imagine_wall_s = 0.0
        self.imagine_log: list[dict] = []
        self.imagine_cache: dict = {}

        # v2 dedup: exact-config result cache for THIS run, and a one-shot
        # flag the budget annotator turns into a "duplicate config" note.
        self._dup_cache: dict[tuple, tuple] = {}
        self.last_was_duplicate = False

    def record(self, config: dict, score: float, raw: float,
               d_BL: float, d_BG: float, feasible: bool) -> None:
        self.sim_count += 1
        if score < self.best_score:
            self.best_score = score
            self.best_dBL = d_BL
            self.best_dBG = d_BG
        # study "feasible" = mission accomplished: close to Lady AND guard-safe
        if self.sims_to_feasible is None and (d_BG >= D_BG_FEASIBLE_THRESHOLD
                                              and d_BL < D_BL_GOAL):
            self.sims_to_feasible = self.sim_count
        captured = is_capture(d_BL, d_BG)
        if self.sims_to_target is None and captured:
            self.sims_to_target = self.sim_count
        if (self.sims_to_dBG_target is None and captured
                and self.d_BG_target is not None and d_BG >= self.d_BG_target):
            self.sims_to_dBG_target = self.sim_count
        self.trace.append({
            "sim_idx": self.sim_count,
            "config": config,
            "score": score,
            "raw_score": raw,
            "d_BL_min": d_BL,
            "d_BG_min": d_BG,
            "feasible": bool(feasible),
            "best_so_far_score": self.best_score,
        })
        obs_log.record(config, score, d_BL, d_BG, feasible)


def _make_pinned_simulate(rec: Recorder):
    """Return a drop-in replacement for lbg_core.simulate.simulate that pins the
    scenario, counts the sim, logs it, and enforces the budget cap."""
    scen = rec.scenario
    B0 = np.asarray(scen["B0"], dtype=float)
    L0 = np.asarray(scen["L0"], dtype=float)
    G0 = np.asarray(scen["G0"], dtype=float)

    def pinned(params=None, B0_arg=None, L0_arg=None, G0_arg=None, verbose=False,
               **_kw):
        # Budget check BEFORE doing any work, so exactly sim_cap sims run.
        if rec.sim_count >= rec.sim_cap:
            raise SimBudgetExceeded(rec.sim_cap)
        if params is None:
            params = _sim_mod.Params()
        # --- HARD-ENFORCE the scenario start conditions (ignore agent overrides) ---
        params.guard_policy = scen["guard_policy"]
        params.guard_policy_kwargs = dict(scen["guard_policy_kwargs"])
        params.d_min = scen["d_min"]
        params.lady_static = False      # passive Lady: HCW drift, no thrust
        params.lady_impulse_prob = 0.0
        params.seed = 7
        params.T_sim = 900.0
        params.use_CBF = True
        # --- v2 dedup: identical (controller params + waypoint route) has a
        # deterministic result — return the cached one without consuming a
        # sim. The key must include the waypoints, or two routes sharing the
        # same 10 weights would falsely collide.
        dup_key = (
            tuple((n, float(getattr(params, n))) for n in BOUNDS)
            + (("waypoints", repr(params.waypoints)),
               ("wp_radius", float(params.wp_radius)))
        )
        if dup_key in rec._dup_cache:
            rec.last_was_duplicate = True
            return rec._dup_cache[dup_key]
        logs, score = _ORIG_SIMULATE(params, B0=B0, L0=L0, G0=G0, verbose=verbose)
        rec._dup_cache[dup_key] = (logs, score)
        # The agent's controllable currency = the 10 BOUNDS params actually used.
        config = {n: getattr(params, n) for n in BOUNDS}
        d_BL = float(np.min(logs.d_BL))
        d_BG = float(np.min(logs.d_BG))
        raw = composite_score(d_BL, d_BG)
        obj = float(_objective(d_BL, d_BG, raw, "constrained"))
        feasible = bool(d_BG >= D_BG_FEASIBLE_THRESHOLD)
        rec.record(config, obj, raw, d_BL, d_BG, feasible)
        return logs, score

    # The real simulate() takes positional/keyword B0,L0,G0; we ignore the
    # agent-supplied ones (we pin to scenario ICs). Accept them under any name.
    def pinned_wrapper(params=None, B0=None, L0=None, G0=None, verbose=False):
        return pinned(params, B0, L0, G0, verbose)

    return pinned_wrapper


def install_enforcement(rec: Recorder) -> None:
    """Patch the simulate choke point. MUST be called before the registry loads
    the skills (their top-level `from lbg_core.simulate import simulate` binds at
    import time; plan_waypoints imports inside run() and picks it up at call).

    Also installs the v2 tool-result annotator on agent.loop: every tool
    result the model sees carries live budget counters, plus a one-shot
    "duplicate config" note after a dedup hit in the pinned simulate."""
    global ACTIVE_RECORDER
    _sim_mod.simulate = _make_pinned_simulate(rec)
    ACTIVE_RECORDER = rec
    # Fresh observation history per run. Continuation relaunches reuse the
    # same Recorder and do NOT call install_enforcement again, so the GP
    # history accumulates across continuations of one run.
    obs_log.reset()

    import agent.loop as _loop

    def _annotate(result: dict) -> dict:
        out = dict(result)
        out["budget"] = {"sims_used": rec.sim_count, "sim_cap": rec.sim_cap,
                         "turns_used": rec.llm_turns}
        if rec.last_was_duplicate:
            out["note"] = ("duplicate config — cached result returned, no sim "
                           "consumed; change at least one parameter")
            rec.last_was_duplicate = False
        return out

    _loop.result_annotator = _annotate


def install_llm_counter(rec: Recorder) -> None:
    """Count every LLM assistant turn (loop + router) without depending on the
    run's return value (so cap-aborted runs still report turns). Sets the
    turn hooks exposed by agent.loop / agent.router."""
    import agent.loop as _loop
    import agent.router as _router

    def _bump() -> None:
        rec.llm_turns += 1

    _loop.on_llm_turn = _bump
    _router.on_llm_turn = _bump


IMAGINE_PROMPT = (
    "An `imagine` skill can fly a learned world-model planner through this "
    "scenario in imagination against a Guard model you choose (no simulations "
    "used, at most 5 calls); it returns the predicted outcome and when, "
    "where and how fast that Guard model closes on the Bandit."
)


def build_prompt(scenario_name: str, imagine: bool = False) -> str:
    """The SAME programmatic prompt for every condition of a scenario. Contains
    only: scenario name, guard policy name, d_min keep-out, the passive Lady, T_sim,
    the objective, and (imagine factor only) one sentence naming the skill.
    No solution hints."""
    scen = SCENARIOS[scenario_name]
    d_min = float(scen.get("d_min", 80.0))
    guard = scen["guard_policy"]
    text = (
        f"Scenario: {scenario_name}.\n"
        f"Guard policy: {guard}.\n"
        f"The Guard enforces a keep-out radius d_min = {d_min:.0f} m "
        f"(the minimum Bandit-Guard distance you must respect).\n"
        f"Lady is passive: she never thrusts and drifts under HCW dynamics. "
        f"Simulation horizon T_sim = 900 s.\n"
        f"Objective: get the Bandit within 5 m of the Lady while keeping the "
        f"Bandit-Guard distance >= 80 m.\n"
        f"Find a controller configuration that achieves this."
    )
    return text + ("\n" + IMAGINE_PROMPT if imagine else "")


def load_oracle_best(scenario_name: str,
                     oracle_summary_path: Path | None = None) -> float | None:
    """Return the oracle's best constrained score for a scenario, or None if the
    oracle hasn't recorded it yet (e.g., lqdg_defender_hard mid-run)."""
    path = oracle_summary_path or (ROOT / "oracle_results" / "summary.json")
    try:
        summ = json.loads(path.read_text())
    except Exception:
        return None
    scen = summ.get("scenarios", {}).get(scenario_name)
    if not scen:
        return None
    return scen.get("best_score")


def load_dBG_target(scenario_name: str,
                    oracle_summary_path: Path | None = None) -> float | None:
    """(1 - DBG_TOL) * the oracle's best capture d_BG_min, or None if unknown."""
    path = oracle_summary_path or (ROOT / "oracle_results" / "summary.json")
    try:
        scen = json.loads(path.read_text()).get("scenarios", {}).get(scenario_name) or {}
    except Exception:
        return None
    best = scen.get("best_capture_d_BG_min")
    return None if best is None else (1.0 - DBG_TOL) * float(best)


def _run_condition(condition: str, prompt: str, turn_cap: int) -> str:
    """Dispatch to the right agent entry point. Returns the final answer text.
    May raise SimBudgetExceeded (sim cap) which the caller handles."""
    from agent.registry import SkillRegistry
    if condition == "baseline_no_playbook":
        # Plain single-agent loop: full 11-skill registry (12 with optional imagine), no specialist bias,
        # no playbook (run_agent never touches it).
        from agent.loop import run_agent, AgentConfig
        registry = SkillRegistry(ROOT / "skills")
        registry.load_all()
        cfg = AgentConfig(max_iterations=turn_cap, verbose=False)
        final, _trace = run_agent(prompt, registry, cfg, extra_system="")
        return final or ""

    from agent.mixture import run_mixture
    if condition.endswith("_no_playbook"):
        specialist = condition.replace("_no_playbook", "")
        out = run_mixture(prompt, max_iter=turn_cap, verbose=False,
                          use_playbook=False, force_specialist=specialist)
        return out.get("final_answer") or ""
    if condition == "router_with_playbook":
        out = run_mixture(prompt, max_iter=turn_cap, verbose=False,
                          use_playbook=True, force_specialist=None)
        return out.get("final_answer") or ""
    raise ValueError(f"unknown condition {condition!r}")


def playbook_fallback_entry(rec: Recorder, goal: str):
    """The run's best successful sim as a playbook entry, or None.

    agent/mixture.py saves only when the run's LAST sim succeeded, and never
    when the run hits the sim cap (SimBudgetExceeded leaves run_mixture before
    its save). Success here is the study's feasible (d_BL < D_BL_GOAL and
    d_BG >= the keep-out floor); best = lowest study score. The guard key is
    mixture's own, so later reps' query_playbook finds the entry.
    """
    from agent.mixture import _detect_guard_policy
    from lbg_core.playbook_memory import PlaybookEntry

    wins = [t for t in rec.trace
            if t["d_BL_min"] < D_BL_GOAL and t["d_BG_min"] >= D_BG_FEASIBLE_THRESHOLD]
    if not wins:
        return None
    best = min(wins, key=lambda t: t["score"])
    return PlaybookEntry(
        goal=goal,
        guard_policy=_detect_guard_policy(goal),
        success_metrics={"d_BL_min": best["d_BL_min"], "d_BG_min": best["d_BG_min"],
                         "score": best["score"], "n_iterations": rec.llm_turns},
        winning_config=dict(best["config"]),
        specialist_used="unknown",
        notes=(f"saved by the study from the run's best successful sim "
               f"(#{best['sim_idx']} of {rec.sim_count}); the run did not end on it"),
    )


def run_one_cell(scenario_name: str, condition: str, rep: int,
                 out_dir: Path, sim_cap: int = 50, turn_cap: int = 30,
                 oracle_summary_path: Path | None = None) -> dict:
    """Run one (scenario, condition, rep) agent run end-to-end and write its JSON.

    Enforcement is installed here (per-process). Returns the record dict.
    """
    oracle_best = load_oracle_best(scenario_name, oracle_summary_path)
    rec = Recorder(scenario_name, sim_cap, oracle_best,
                   d_BG_target=load_dBG_target(scenario_name, oracle_summary_path))
    install_enforcement(rec)
    install_llm_counter(rec)

    from agent.registry import enabled_optional_skills
    imagine_on = "imagine" in enabled_optional_skills()
    prompt = build_prompt(scenario_name, imagine=imagine_on)

    from lbg_core.playbook_memory import load_playbook, save_entry
    is_e = condition == "router_with_playbook"
    pb_before = len(load_playbook()) if is_e else 0

    capped_reason = None
    error = None
    final_answer = ""
    t0 = time.time()
    try:
        final_answer = _run_condition(condition, prompt, turn_cap)
    except SimBudgetExceeded:
        capped_reason = "sim_cap"
    except Exception as e:  # noqa: BLE001 - log, don't lose the partial trace
        error = f"{type(e).__name__}: {e}"
    elapsed = time.time() - t0

    playbook_fallback_saved = False
    if is_e and len(load_playbook()) == pb_before:
        entry = playbook_fallback_entry(rec, prompt)
        if entry is not None:
            save_entry(entry)
            playbook_fallback_saved = True

    if capped_reason is None and rec.llm_turns >= turn_cap and rec.sims_to_target is None:
        capped_reason = "turn_cap"

    reached_feasible = rec.sims_to_feasible is not None
    reached_target = rec.sims_to_target is not None

    record: dict[str, Any] = {
        "scenario": scenario_name,
        "condition": condition,
        "rep": rep,
        "sims": rec.sim_count,
        "llm_turns": rec.llm_turns,
        "reached_feasible": reached_feasible,
        "reached_target": reached_target,
        "sims_to_feasible": rec.sims_to_feasible,
        "sims_to_target": rec.sims_to_target,
        "sims_to_dBG_target": rec.sims_to_dBG_target,
        "d_BG_target": rec.d_BG_target,
        "final_best_score": (None if rec.best_score == float("inf")
                             else rec.best_score),
        "final_best_d_BL_min": rec.best_dBL,
        "final_best_d_BG_min": rec.best_dBG,
        "oracle_best_score": oracle_best,
        "target_score": rec.target,
        "target_def": "capture: d_BL_min < 1 m (run terminated) AND d_BG_min >= 80 m",
        "dBG_target_def": "capture AND d_BG_min >= 0.95 * oracle best capture d_BG_min",
        "imagine_enabled": imagine_on,
        "imagine_calls": rec.imagine_calls,
        "imagine_wall_s": rec.imagine_wall_s,
        "imagine_log": rec.imagine_log,
        "sim_cap": sim_cap,
        "turn_cap": turn_cap,
        "capped": capped_reason,
        "playbook_fallback_saved": playbook_fallback_saved,
        "error": error,
        "outcome": ("reached_target" if reached_target
                    else "reached_feasible" if reached_feasible
                    else "did not reach target within budget"),
        "final_answer": (final_answer or "")[:1000],
        "trace": rec.trace,
        "elapsed_s": elapsed,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{scenario_name}__{condition}__rep{rep}.json"
    # Atomic-ish write: tmp + replace, so a crash never leaves a half file.
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, default=str))
    os.replace(tmp, out_path)
    return record
