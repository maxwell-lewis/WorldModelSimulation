"""
Mixture-of-Claws orchestrator.

Flow:
  1. Router picks a specialist based on the goal.
  2. The chosen specialist runs against the goal (a normal run_agent call
     with restricted skill subset and biased system prompt).
  3. If the run succeeds (d_BL_min < goal_threshold AND d_BG_min >= goal_threshold),
     write the winning config to the playbook.
  4. Return result.

This is intentionally simple — single specialist per goal, no debate, no
voting. The 'mixture' aspect is in the routing across goals over time.
"""
from __future__ import annotations
import argparse
import re
from pathlib import Path

from .loop import run_agent, AgentConfig
from .registry import SkillRegistry
from .specialists import ALL_SPECIALISTS
from .router import route
from lbg_core.playbook_memory import (
    load_playbook, save_entry, query_playbook, format_for_prompt,
    PlaybookEntry,
)


def _filtered_registry(full_registry: SkillRegistry,
                        allowed: list[str]) -> SkillRegistry:
    """Return a new SkillRegistry exposing only the allowed skill names.

    Skills marked ``metadata: mandatory`` (e.g. the caveman_mode directive)
    are always included, regardless of the specialist's skill_subset.
    """
    sub = SkillRegistry(full_registry.skills_dir)
    for name in allowed:
        if name in full_registry.skills:
            sub.skills[name] = full_registry.skills[name]
    for name, skill in full_registry.skills.items():
        if skill.metadata.get("mandatory") and name not in sub.skills:
            sub.skills[name] = skill
    return sub


def _detect_guard_policy(goal: str) -> str:
    """Best-effort extraction of the guard_policy mentioned in the goal."""
    for name in ["lqdg_hybrid", "lqdg_defender", "lqdg", "pd", "hj_reachability"]:
        if name in goal.lower():
            return name
    return "pd"


def _detect_thresholds(goal: str) -> tuple[float | None, float | None]:
    """Extract d_BL goal and d_BG goal from a natural-language goal."""
    bl = bg = None
    m = re.search(r"within\s+(\d+(?:\.\d+)?)\s*meters?\s+(?:of\s+)?(?:the\s+)?lady",
                  goal.lower())
    if m: bl = float(m.group(1))
    m = re.search(r"d_bg\s*above\s*(\d+(?:\.\d+)?)", goal.lower())
    if m: bg = float(m.group(1))
    m2 = re.search(r"d_bg\s*>=?\s*(\d+(?:\.\d+)?)", goal.lower())
    if m2 and bg is None: bg = float(m2.group(1))
    return bl, bg


def run_mixture(goal: str, max_iter: int = 12, verbose: bool = True,
                use_playbook: bool = True,
                force_specialist: str | None = None) -> dict:
    """Route a goal to one specialist, run it, and record any winning config.

    Args:
        goal: natural-language objective (guard policy + d_BL/d_BG targets).
        max_iter: max agent iterations.
        verbose: print routing/progress.
        use_playbook: consult/append the persistent playbook memory.
        force_specialist: bypass the router with a named specialist, or ``None``.

    Returns:
        dict with keys ``goal, specialist, succeeded, final_answer,
        n_assistant_turns, n_tool_calls, last_sim_result``.
    """
    skills_dir = Path(__file__).resolve().parent.parent / "skills"
    full_registry = SkillRegistry(skills_dir)
    full_registry.load_all()

    # Step 1: pick specialist (router or forced override)
    if force_specialist is not None:
        if force_specialist not in ALL_SPECIALISTS:
            raise ValueError(
                f"Unknown specialist: {force_specialist!r}. "
                f"Available: {sorted(ALL_SPECIALISTS.keys())}"
            )
        specialist_name = force_specialist
        if verbose:
            print(f"\n[OVERRIDE] -> {specialist_name} (router bypassed)")
    else:
        specialist_name = route(goal)
        if verbose:
            print(f"\n[ROUTER] -> {specialist_name}")
    specialist = ALL_SPECIALISTS[specialist_name]
    if verbose:
        print(f"[SPECIALIST] {specialist.description}")

    # Step 2: build the restricted registry
    sub_registry = _filtered_registry(full_registry, specialist.skill_subset)
    if verbose:
        print(f"[SPECIALIST {specialist_name}] skills: "
              f"{sorted(sub_registry.skills.keys())}")

    # Step 3: build the extra system prompt (specialist bias + playbook memory)
    guard_policy = _detect_guard_policy(goal)
    extra_system = specialist.system_prompt_bias
    if use_playbook:
        memory = query_playbook(guard_policy, max_results=3)
        if memory:
            extra_system += "\n\n" + format_for_prompt(memory)

    # Step 4: run the specialist
    config = AgentConfig(max_iterations=max_iter, verbose=verbose)
    final, trace = run_agent(
        goal, sub_registry, config, extra_system=extra_system,
    )

    # Step 5: extract result and write to playbook on success
    last_sim_result = None
    last_sim_args = None
    for step in reversed(trace):
        if step.role == "tool" and step.tool_name in (
                "lbg_simulate", "plan_waypoints"):
            last_sim_result = step.tool_result
            last_sim_args = step.tool_args
            break

    succeeded = False
    if last_sim_result and last_sim_result.get("ok"):
        bl_goal, bg_goal = _detect_thresholds(goal)
        bl_goal = bl_goal or 5.0
        bg_goal = bg_goal or 80.0
        d_bl = last_sim_result.get("d_BL_min", float("inf"))
        d_bg = last_sim_result.get("d_BG_min", 0)
        if d_bl <= bl_goal and d_bg >= bg_goal:
            succeeded = True
            entry = PlaybookEntry(
                goal=goal,
                guard_policy=guard_policy,
                success_metrics={
                    "d_BL_min": d_bl,
                    "d_BG_min": d_bg,
                    "score": last_sim_result.get("score"),
                    "n_iterations": len([s for s in trace if s.role == "assistant"]),
                },
                winning_config=last_sim_args or {},
                specialist_used=specialist_name,
                notes=final[:200] if final else "",
            )
            save_entry(entry)
            if verbose:
                print(f"\n[MIXTURE] saved winning config to playbook "
                      f"({len(load_playbook())} total entries)")

    return {
        "goal": goal,
        "specialist": specialist_name,
        "succeeded": succeeded,
        "final_answer": final,
        "n_assistant_turns": len([s for s in trace if s.role == "assistant"]),
        "n_tool_calls": len([s for s in trace if s.role == "tool"]),
        "last_sim_result": last_sim_result,
    }


def main():
    """CLI: run the Mixture-of-Claudes orchestrator on one goal."""
    ap = argparse.ArgumentParser()
    ap.add_argument("goal")
    ap.add_argument("--max-iter", type=int, default=12)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--no-playbook", action="store_true")
    ap.add_argument(
        "--specialist",
        choices=["tactician", "tuner", "geometer"],
        default=None,
        help="Force a specific specialist instead of using the router."
    )
    args = ap.parse_args()
    out = run_mixture(
        args.goal, args.max_iter, not args.quiet,
        not args.no_playbook,
        force_specialist=args.specialist,
    )
    print("\n=== Final answer ===")
    print(out["final_answer"])
    print(f"\n[summary] specialist={out['specialist']}, "
          f"succeeded={out['succeeded']}, "
          f"turns={out['n_assistant_turns']}, "
          f"tools={out['n_tool_calls']}")


if __name__ == "__main__":
    main()
