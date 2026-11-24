"""
Transfer-experiment agent runner (fairness-identical to the original study).

Reuses experiments.study_lib's enforcement (scenario pinning, sim accounting,
budget caps) and the SAME per-run JSON schema, but adds the two transfer agent
conditions and exposes the full LLM trace so the playbook builder can reflect on
a solve:

  - "agent_frozen_reasoning": router picks a specialist; the FROZEN train-only
    reasoning playbook is retrieved by signature similarity and injected as
    analogical material. No saving (the playbook stays frozen).
  - "agent_no_memory": identical pipeline, no reasoning injected (the honest
    ablation for the agent's baseline cold skill).
  - "agent_waypoints": tactician specialist forced (subset includes
    plan_waypoints), with a mechanics-only system-prompt bias explaining the
    waypoint tool. No reasoning playbook injected; strategy stays the agent's.
  - "agent_seeded_auto" (v2): frozen reasoning + the harness itself runs the
    banked seed config as counted sim #1 (prompt adherence not load-bearing).
  - "agent_v3": agent_seeded_auto + the suggest_next_config GP-EI surrogate
    skill + turn-cap continuation (relaunch on the same Recorder with a
    condensed carry-over prompt until the sim budget is spent). Adds turns,
    never sims — best_dbl@50 stays budget-matched.
  - "agent_v4": agent_v3 + a mechanical shrunk-box WARM BURST (harness runs a
    9-config local surrogate batch around the seed as counted sims 2-10 —
    bo_warm's warm design, but local) + surrogate-first workflow bias (LLM
    re-centers bursts; manual sims only for tactic switches).
  - "agent_v5": agent_v4 with the surrogate's ADAPTIVE widen-on-plateau mode
    (tight box around best safe config while improving; box doubles toward
    global on plateau — mechanical, so escaping a local trap never depends
    on prompt adherence; unites v4-local near wins with v3-global far wins).
  - "agent_v6": agent_v5 with BOUNDARY-AWARE adaptive mode: GP fits a smooth
    hinge merit (no cliff at d_BG=80) and near-miss configs (d_BG in
    [75,80)) anchor a tight boundary-crossing box — the banked far/mid seeds
    sit 4-6 cm INSIDE the keep-out, which safe-only anchoring treated as
    "nothing safe" and the constrained score made repellent to the GP.
  - "agent_v7": agent_v6 with MERIT anchoring: the anchor is the minimum
    hinge-merit config of the whole near-safe pool, so a violating seed at
    d_BL 18 outranks a safe config at d_BL 52 — v6's far reps that crossed
    into a bad safe config abandoned the seed basin containing d_BL<1.
  - "agent_v8": agent_v7 with GRADIENT boundary crossing: when the anchor
    still violates the keep-out and >=12 local samples exist, the skill fits
    a linear d_BG model on the perturbation cloud and leads each burst with
    +grad(d_BG) ladder steps — v7's far flop reps skimmed d_BG 79.97-80.00
    for 40+ isotropic draws without ever crossing deliberately.
  - "agent_v9": agent_v8 with the ladder FIXED: targets scale to the actual
    boundary deficit (need x 1.5/3, plus a d_BL-aware rung along grad d_BG
    orthogonalized against grad d_BL) instead of fixed 0.6-2.5 m steps that
    all clipped onto one point; the fine/coarse sigma mix now applies ONLY
    under a violating anchor (v8 halved exploration under near's safe
    anchor — the near-cell regression 10.94 -> 14.13).
  - "agent_v10": agent_v9 with a DUAL-BASIN mix: under a SAFE out-of-box
    anchor, half the burst draws come from a v5-style clipped shrunk-box GP
    instead of jitter — near's sub-1 m solutions live IN-BOX (v5 median
    6.49) while jitter-only plateaus in the banked-seed basin at 11-13.
  - "agent_v11": agent_v10 with a crossing-provenance REFINE GATE: when the
    history carries >=10 near-miss violating observations (d_BG in [75,80)),
    the safe anchor is a CROSSING and every draw refines its basin (dual mix
    suppressed) — v10's mix diverted half the draws in-box post-cross and
    far softened 4.45 -> 13.22; seed-safe histories (near, 1-7 such obs)
    keep the dual mix.

The agent never writes to the playbook here, so a test (held-out) solve can never
leak into the frozen memory.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from agent import llm_backend
from agent.loop import run_agent, AgentConfig
from agent.registry import SkillRegistry
from agent.router import route
from agent.specialists import ALL_SPECIALISTS
from agent.mixture import _filtered_registry

from lbg_core.playbook_memory import (
    query_reasoning, format_reasoning_for_prompt,
)

from experiments.study_lib import (
    Recorder, install_enforcement, install_llm_counter, build_prompt,
    SimBudgetExceeded, D_BG_FEASIBLE_THRESHOLD, D_BL_GOAL,
)
from experiments.transfer_scenarios import make_signature

ROOT = Path(__file__).resolve().parent.parent
SKILLS_DIR = ROOT / "skills"

AGENT_CONDITIONS = ["agent_frozen_reasoning", "agent_no_memory",
                    "agent_waypoints", "agent_frozen_reasoning_seeded",
                    "agent_seeded_auto", "agent_v3", "agent_v4", "agent_v5",
                    "agent_v6", "agent_v7", "agent_v8", "agent_v9",
                    "agent_v10", "agent_v11"]

# Mechanics-only nudge for the waypoint condition: tells the agent HOW the
# waypoint tool works, not WHAT route to fly (strategy stays the agent's).
_WAYPOINT_BIAS = (
    "The plan_waypoints skill is available. Waypoints are [x, y, z] offsets "
    "in meters RELATIVE TO THE LADY's position; the Bandit visits them in "
    "order (switching within wp_radius) before closing on the Lady. Routes "
    "that cannot be expressed by the 10 controller weights alone CAN be "
    "expressed as waypoint sequences."
)

# v3: mechanics-only nudge for the surrogate skill (strategy stays the agent's).
_V3_BIAS = (
    "The suggest_next_config skill is available: it fits a GP-EI surrogate "
    "(the same one classical Bayesian optimization uses) on THIS run's "
    "simulation history and proposes+evaluates up to 10 configs in ONE tool "
    "call (each counted against your sim budget). Once you have identified a "
    "promising region, prefer it over hand-picked single lbg_simulate calls "
    "— use fixed_params to pin knobs you have reasoned about and let the GP "
    "search the rest. Your goal per sim budget: drive the keep-out-safe "
    "(d_BG_min >= 80) d_BL_min as low as possible."
)


def _continuation_block(rec: Recorder) -> str:
    """Condensed carry-over context for a relaunch after a turn-cap ending."""
    import json as _json
    top = sorted(rec.trace, key=lambda r: r["score"])[:5]
    lines = [
        f"  sim {r['sim_idx']}: d_BL_min={r['d_BL_min']:.2f}m "
        f"d_BG_min={r['d_BG_min']:.2f}m score={r['score']:.6g} "
        f"config={_json.dumps(r['config'])}"
        for r in top
    ]
    return (
        "CONTINUATION: your previous session ended at the turn limit; this "
        "is the SAME run continuing with the SAME simulation budget "
        f"({rec.sim_count} of {rec.sim_cap} sims already used, "
        f"{rec.sim_cap - rec.sim_count} left).\n"
        "Best configs so far (by score, lower better):\n"
        + "\n".join(lines) + "\n"
        "Continue optimizing from here: minimize keep-out-safe "
        "(d_BG_min >= 80) d_BL_min. Prefer suggest_next_config for numeric "
        "refinement (many sims per turn). Re-running an identical config "
        "returns a cached result and wastes a turn."
    )


def _collect_diagnostics(llm_trace) -> list[str]:
    """Pull diagnose_run / compare_runs textual outputs from the LLM trace."""
    out: list[str] = []
    for step in llm_trace:
        if step.role == "tool" and step.tool_name in ("diagnose_run", "compare_runs"):
            res = step.tool_result or {}
            # Keep a compact textual view of the diagnosis.
            txt = res.get("diagnosis") or res.get("summary") or str(res)
            out.append(str(txt))
    return out


def _best_feasible_config(rec: Recorder) -> tuple[dict | None, dict | None]:
    """Best feasible sim (d_BG>=80 AND d_BL<=D_BL_GOAL), lowest d_BL. Returns
    (config, evidence) or (None, None) if the run never reached feasibility."""
    best = None
    for row in rec.trace:
        if (row["d_BG_min"] >= D_BG_FEASIBLE_THRESHOLD
                and row["d_BL_min"] <= D_BL_GOAL):
            if best is None or row["d_BL_min"] < best["d_BL_min"]:
                best = row
    if best is None:
        return None, None
    evidence = {
        "d_BL_min": best["d_BL_min"],
        "d_BG_min": best["d_BG_min"],
        "sims_to_feasible": rec.sims_to_feasible,
    }
    return dict(best["config"]), evidence


# Margins defining a "valuable" one-axis near-miss (see the failure-recording
# design): close enough to feasibility that the miss pinpoints the binding
# constraint, not just a random bad run.
_FAIL_DBL_MAX = 30.0    # couldn't-close: safe (d_BG>=80) but 5 < d_BL <= 30
_FAIL_DBG_MIN = 60.0    # cut-keep-out: closed (d_BL<=5) but 60 <= d_BG < 80


def _best_valuable_failure(traces: list[list[dict]]
                           ) -> tuple[dict | None, dict | None, int | None]:
    """Mine the single most instructive NON-feasible near-miss across all build
    attempts. A valuable failure misses feasibility on exactly ONE axis within a
    modest margin:

      - couldn't-close : d_BG >= 80 but 5 < d_BL <= 30  (margin = d_BL - 5)
      - cut-keep-out   : d_BL <= 5  but 60 <= d_BG < 80 (margin = 80 - d_BG)

    The winner is the candidate closest to the feasibility corner (smallest
    margin). Returns (config, evidence, trace_index) or (None, None, None) if no
    instructive failure exists (we then write no failure entry — honest)."""
    best = None  # (margin, config, evidence, trace_index)
    for ti, trace in enumerate(traces):
        for row in trace:
            d_BL, d_BG = row["d_BL_min"], row["d_BG_min"]
            feasible_mission = (d_BG >= D_BG_FEASIBLE_THRESHOLD and d_BL <= D_BL_GOAL)
            if feasible_mission:
                continue
            axis = None
            margin = None
            if d_BG >= D_BG_FEASIBLE_THRESHOLD and D_BL_GOAL < d_BL <= _FAIL_DBL_MAX:
                axis, margin = "d_BL (could not close on the Lady)", d_BL - D_BL_GOAL
            elif d_BL <= D_BL_GOAL and _FAIL_DBG_MIN <= d_BG < D_BG_FEASIBLE_THRESHOLD:
                axis, margin = "d_BG (cut inside the Guard keep-out)", D_BG_FEASIBLE_THRESHOLD - d_BG
            if axis is None:
                continue
            if best is None or margin < best[0]:
                evidence = {
                    "d_BL_min": d_BL,
                    "d_BG_min": d_BG,
                    "sims_to_feasible": None,
                    "failure_axis": axis,
                    "margin": float(margin),
                }
                best = (margin, dict(row["config"]), evidence, ti)
    if best is None:
        return None, None, None
    return best[1], best[2], best[3]


def run_transfer_agent(scenario_name: str,
                       condition: str,
                       rep: int,
                       sim_cap: int = 50,
                       turn_cap: int = 30,
                       reasoning_path: str | Path | None = None,
                       k_retrieve: int = 3,
                       force_specialist: str | None = None,
                       model: str = "haiku",
                       max_continuations: int = 4,
                       verbose: bool = False) -> tuple[dict, Recorder, list]:
    """Run one recorded transfer agent cell. Returns (record, recorder, llm_trace).

    ``condition`` in {"agent_frozen_reasoning", "agent_no_memory"}. The builder
    also calls this with "agent_build" (== no reasoning, used to solve a train
    scenario cold before reflecting on it). ``force_specialist`` bypasses the
    router (used by the builder for robust train solves).
    """
    use_reasoning = condition in ("agent_frozen_reasoning",
                                  "agent_frozen_reasoning_seeded",
                                  "agent_seeded_auto", "agent_v3", "agent_v4",
                                  "agent_v5", "agent_v6", "agent_v7", "agent_v8",
                                  "agent_v9", "agent_v10", "agent_v11")
    use_seed_config = (condition == "agent_frozen_reasoning_seeded")
    use_auto_seed = condition in ("agent_seeded_auto", "agent_v3", "agent_v4",
                                  "agent_v5", "agent_v6", "agent_v7", "agent_v8",
                                  "agent_v9", "agent_v10", "agent_v11")
    use_waypoints = (condition == "agent_waypoints")
    # surrogate skill + turn-cap continuation (shared by v3/v4/v5)
    use_surrogate = condition in ("agent_v3", "agent_v4", "agent_v5",
                                  "agent_v6", "agent_v7", "agent_v8",
                                  "agent_v9", "agent_v10", "agent_v11")
    # v4/v5 additionally run a mechanical warm burst pre-agent; v5's burst and
    # workflow use the skill's adaptive widen-on-plateau mode.
    use_warm_burst = condition in ("agent_v4", "agent_v5", "agent_v6",
                                   "agent_v7", "agent_v8", "agent_v9",
                                   "agent_v10", "agent_v11")
    use_v5 = condition in ("agent_v5", "agent_v6", "agent_v7", "agent_v8",
                           "agent_v9", "agent_v10", "agent_v11")
    # v6: boundary-aware adaptive (smooth hinge merit + near-miss anchoring)
    use_v6 = condition in ("agent_v6", "agent_v7", "agent_v8", "agent_v9",
                           "agent_v10", "agent_v11")
    # v7: merit-anchored boundary mode (best hinge merit beats first-safe)
    use_v7 = condition in ("agent_v7", "agent_v8", "agent_v9", "agent_v10",
                           "agent_v11")
    # v8: gradient boundary-crossing (fit d_BG on the local cloud, step +grad)
    use_v8 = (condition == "agent_v8")
    # v9: deficit-scaled ladder + d_BL-aware rung + mix gated on violation
    use_v9 = condition in ("agent_v9", "agent_v10", "agent_v11")
    # v10: dual-basin mix under a safe out-of-box anchor
    use_v10 = condition in ("agent_v10", "agent_v11")
    # v11: crossing-provenance refine gate on the dual mix
    use_v11 = (condition == "agent_v11")

    rec = Recorder(scenario_name, sim_cap, oracle_best=None)
    install_enforcement(rec)
    install_llm_counter(rec)

    prompt = build_prompt(scenario_name)

    if use_waypoints and force_specialist is None:
        force_specialist = "tactician"   # subset includes plan_waypoints

    # Router picks a specialist (identical for both agent conditions), unless
    # the caller forces one.
    specialist_name = force_specialist or route(prompt)
    specialist = ALL_SPECIALISTS[specialist_name]

    full_registry = SkillRegistry(SKILLS_DIR)
    full_registry.load_all()
    allowed_skills = list(specialist.skill_subset)
    if use_surrogate:
        allowed_skills.append("suggest_next_config")
    sub_registry = _filtered_registry(full_registry, allowed_skills)

    extra_system = specialist.system_prompt_bias
    if use_waypoints:
        extra_system += "\n\n" + _WAYPOINT_BIAS
    if use_surrogate:
        extra_system += "\n\n" + _V3_BIAS
    n_retrieved = 0
    entries = []
    if use_reasoning:
        sig = make_signature(scenario_name)
        entries = query_reasoning(sig, k=k_retrieve, path=reasoning_path)
        n_retrieved = len(entries)
        block = format_reasoning_for_prompt(entries)
        if block:
            extra_system += "\n\n" + block

    if use_seed_config or use_auto_seed:
        import json as _json
        cfgs = _json.loads((ROOT / "results" / "transfer"
                            / "train_best_configs.json").read_text())
        seed_cfg = None
        if entries:
            scen_key = entries[0].get("train_scenario") if isinstance(entries[0], dict) \
                else getattr(entries[0], "train_scenario", None)
            seed_cfg = cfgs.get(scen_key) if isinstance(cfgs, dict) else None
        if seed_cfg is None and isinstance(cfgs, dict) and cfgs:
            seed_cfg = next(iter(cfgs.values()))
        if seed_cfg and use_seed_config:
            extra_system += (
                "\n\nSEED CONFIG (banked from the most similar training "
                "scenario — run this EXACT config as your FIRST simulation, "
                "then adapt from what you observe):\n"
                + _json.dumps(seed_cfg)
            )
        if seed_cfg and use_auto_seed:
            # v2: the harness runs the seed itself as counted sim #1 through
            # the SAME enforced skill path the agent uses — prompt adherence
            # is no longer load-bearing (sonnet edited the "EXACT config"
            # in 6/6 v1 reps). The agent starts from the diagnosis.
            seed_result = full_registry.invoke("lbg_simulate", dict(seed_cfg))
            extra_system += (
                "\n\nSEED SIMULATION ALREADY RUN: your first simulation "
                "(sim 1 of your budget) was executed for you with the banked "
                "config from the most similar training scenario.\n"
                "Config used:\n" + _json.dumps(seed_cfg) + "\n"
                "Result:\n" + _json.dumps(seed_result) + "\n"
                "Do NOT re-run this exact config (it would return a cached "
                "duplicate). Diagnose it (diagnose_run with its run_id) and "
                "adapt from here."
            )
        if seed_cfg and use_warm_burst:
            # v4/v5: mechanical WARM BURST — the harness itself runs a
            # shrunk-box surrogate batch around the seed (counted sims
            # 2..N+1), matching bo_warm's warm design point-for-point but
            # local instead of global-random. The agent starts from a 10-sim
            # local map. v5 uses the skill's adaptive mode so subsequent
            # bursts widen mechanically on plateau.
            burst_args = {"n_suggestions": 9, "evaluate": True,
                          "seed": int(rep)}
            if use_v5:
                burst_args["adaptive"] = True
                if use_v6:
                    burst_args["boundary"] = True
                if use_v7:
                    burst_args["merit_anchor"] = True
                if use_v8:
                    burst_args["gradient_boundary"] = True
                if use_v9:
                    burst_args["deficit_ladder"] = True
                if use_v10:
                    burst_args["dual_basin"] = True
                if use_v11:
                    burst_args["refine_gate"] = True
            else:
                burst_args.update({"center_config": dict(seed_cfg),
                                   "shrink": 0.3})
            burst = full_registry.invoke("suggest_next_config", burst_args)
            ev = burst.get("evaluated", []) if isinstance(burst, dict) else []
            top3 = sorted(ev, key=lambda r: r.get("score", float("inf")))[:3]
            if use_v5:
                adaptive_call = ("adaptive=true, boundary=true, merit_anchor=true, deficit_ladder=true, dual_basin=true, refine_gate=true"
                                 if use_v11
                                 else "adaptive=true, boundary=true, merit_anchor=true, deficit_ladder=true, dual_basin=true"
                                 if use_v10
                                 else "adaptive=true, boundary=true, merit_anchor=true, deficit_ladder=true"
                                 if use_v9
                                 else "adaptive=true, boundary=true, merit_anchor=true, gradient_boundary=true"
                                 if use_v8
                                 else "adaptive=true, boundary=true, merit_anchor=true"
                                 if use_v7
                                 else "adaptive=true, boundary=true" if use_v6
                                 else "adaptive=true")
                workflow = (
                    f"WORKFLOW FOR YOU: keep calling suggest_next_config "
                    f"with {adaptive_call} (n_suggestions 5-10). It manages "
                    "the search box mechanically — tight around the best "
                    "keep-out-safe config while improving, automatically "
                    "widening to a global search on plateau"
                    + (", and crossing the keep-out boundary from near-miss "
                       "configs (d_BG just under 80)" if use_v6 else "")
                    + " — so simply keep calling it. Override "
                    "center_config/shrink only for a deliberate tactic jump. "
                    "Use lbg_simulate manually only to test a qualitatively "
                    "different tactic, and refine_to_boundary when the best "
                    "config sits near the keep-out boundary (d_BG_min just "
                    "under or over 80)."
                )
            else:
                workflow = (
                    "WORKFLOW FOR YOU: keep calling suggest_next_config in "
                    "bursts (n_suggestions 5-10), re-centering center_config "
                    "on the best config so far; tighten shrink toward 0.1 "
                    "when improving, widen toward 1.0 (or drop "
                    "center_config) when plateaued. Use lbg_simulate "
                    "manually only to test a qualitatively different tactic, "
                    "and refine_to_boundary when the best config sits near "
                    "the keep-out boundary (d_BG_min just under or over 80)."
                )
            extra_system += (
                "\n\nWARM BURST ALREADY RUN: after the seed, the harness ran "
                f"a local surrogate burst of {len(ev)} configs around the "
                "seed — all counted against your budget. Top results (by "
                "score):\n" + _json.dumps(top3) + "\n"
                "Full burst history is available to suggest_next_config "
                "automatically. " + workflow
            )

    cfg = AgentConfig(model=model, max_iterations=turn_cap, verbose=verbose)

    capped_reason = None
    error = None
    final_answer = ""
    llm_trace: list = []
    n_launches = 0
    t0 = time.time()
    # v3 continuation: a turn-cap ending relaunches the agent on the SAME
    # Recorder (same enforcement, dup cache, obs_log history) with a condensed
    # carry-over prompt, until the sim budget is spent. Adds TURNS, never
    # SIMS — sim_cap is enforced at the simulate chokepoint, so the
    # budget-matched best_dbl@50 metric is untouched.
    cur_extra = extra_system
    while True:
        n_launches += 1
        sims_before = rec.sim_count
        try:
            fa, tr = run_agent(prompt, sub_registry, cfg,
                               extra_system=cur_extra)
            llm_trace.extend(tr)
            final_answer = fa or final_answer
        except SimBudgetExceeded:
            capped_reason = "sim_cap"
            break
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"
            break
        if not use_surrogate:
            break
        if rec.sim_count >= sim_cap:
            capped_reason = "sim_cap"
            break
        if rec.sims_to_target is not None:      # capture target reached (d_BL < 1 m, d_BG >= 80 m)
            break
        if n_launches > max_continuations:
            break
        if n_launches >= 2 and rec.sim_count == sims_before:
            break                                # zero-progress continuation
        if verbose:
            print(f"[v3] continuation {n_launches}: "
                  f"{rec.sim_count}/{sim_cap} sims used, relaunching")
        cur_extra = extra_system + "\n\n" + _continuation_block(rec)
    elapsed = time.time() - t0

    if capped_reason is None and rec.llm_turns >= turn_cap and rec.sims_to_target is None:
        capped_reason = "turn_cap"

    reached_feasible = rec.sims_to_feasible is not None
    reached_target = rec.sims_to_target is not None

    record: dict[str, Any] = {
        "scenario": scenario_name,
        "condition": condition,
        "rep": rep,
        "specialist": specialist_name,
        "llm_backend": f"ollama/{llm_backend.resolve_model(cfg.model)}",
        "n_reasoning_entries_injected": n_retrieved,
        "sims": rec.sim_count,
        "llm_turns": rec.llm_turns,
        "reached_feasible": reached_feasible,
        "reached_target": reached_target,
        "sims_to_feasible": rec.sims_to_feasible,
        "sims_to_target": rec.sims_to_target,
        "final_best_score": (None if rec.best_score == float("inf") else rec.best_score),
        "final_best_d_BL_min": rec.best_dBL,
        "final_best_d_BG_min": rec.best_dBG,
        "target_score": rec.target,
        "target_def": "capture: d_BL_min < 1 m (run terminated) AND d_BG_min >= 80 m",
        "sim_cap": sim_cap,
        "turn_cap": turn_cap,
        "n_launches": n_launches,
        "capped": capped_reason,
        "error": error,
        "outcome": ("reached_target" if reached_target
                    else "reached_feasible" if reached_feasible
                    else "did not reach target within budget"),
        "final_answer": (final_answer or "")[:1000],
        "trace": rec.trace,
        "elapsed_s": elapsed,
    }
    return record, rec, llm_trace
