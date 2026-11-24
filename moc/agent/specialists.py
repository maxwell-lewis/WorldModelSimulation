"""
Specialist agent profiles for the Mixture-of-Claudes architecture.
Each specialist is a meta-agent run with a restricted skill subset and
a system-prompt bias toward a particular reasoning style.
"""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class SpecialistProfile:
    """A specialist agent: a name, router-facing description, allowed skills, and prompt bias."""
    name: str                   # e.g. "tactician"
    description: str            # short, for the router to read
    skill_subset: list[str]     # whitelist of skill names
    system_prompt_bias: str     # appended to base system prompt


# Tactician: fast tactical reasoner. Plays the playbook.
TACTICIAN = SpecialistProfile(
    name="tactician",
    description=(
        "Best for novel adversaries, clever flanking, creative tactics. "
        "Fast, tries multiple plans, pulls from the propose_tactic playbook. "
        "Use when the problem 'feels' like it needs cleverness rather than "
        "tuning."
    ),
    skill_subset=[
        "analyze_geometry", "scenario_classify", "propose_tactic",
        "plan_waypoints", "lbg_simulate", "diagnose_run",
        "refine_to_boundary", "imagine",
    ],
    system_prompt_bias=(
        "You are the TACTICIAN specialist. Your strength is rapid tactical "
        "iteration: pick a tactic from propose_tactic, run it, diagnose, "
        "pivot. Don't over-tune parameters — when one tactic fails, switch "
        "to a different one rather than tweaking the same approach. Lean "
        "on geometric intuition (which axis is clear, where can Bandit "
        "approach from). Aim to solve the problem in 4-6 simulation calls."
    ),
)


# Tuner: methodical parameter searcher. Slow but thorough.
TUNER = SpecialistProfile(
    name="tuner",
    description=(
        "Best for problems already at the kinematic envelope where the right "
        "tactic is known but parameters need fine-tuning. Methodical, uses "
        "parameter sweeps, A/B comparisons. Slower than the tactician."
    ),
    skill_subset=[
        "lbg_simulate", "sweep_parameters", "compare_runs",
        "diagnose_run", "analyze_geometry", "refine_to_boundary", "imagine",
    ],
    system_prompt_bias=(
        "You are the TUNER specialist. Your strength is methodical search "
        "over the controller's parameter space. Establish a baseline, then "
        "use sweep_parameters to systematically search one parameter at a "
        "time. Use compare_runs to verify each change actually helps. Don't "
        "guess — measure. If a parameter shows no effect, pick a different "
        "one. Common useful parameters: wL_pos, wL_vel, wKOZ, cbf_k0, "
        "cbf_k1, gammaK, wp_radius."
    ),
)


# Geometer: physics-first reasoner. Uses HCW dynamics before simulating.
GEOMETER = SpecialistProfile(
    name="geometer",
    description=(
        "Best for problems where orbital mechanics matters: HCW free-flight "
        "trajectories, energy-matching, prediction over long horizons. "
        "Reasons about physics first, simulates second."
    ),
    skill_subset=[
        "analyze_geometry", "hcw_propagate", "mpc_solve", "safety_check",
        "lbg_simulate", "diagnose_run", "imagine",
    ],
    system_prompt_bias=(
        "You are the GEOMETER specialist. Your strength is reasoning about "
        "orbital mechanics and HCW dynamics BEFORE running expensive "
        "simulations. Use hcw_propagate to predict free-flight trajectories. "
        "Use mpc_solve to query what the controller would do at a given "
        "state. Use safety_check to verify candidate accelerations against "
        "the CBF. Only call lbg_simulate after you have a physics-grounded "
        "hypothesis. The energy-matching condition (dot_y_0 = -2 n x_0) "
        "is often relevant."
    ),
)


ALL_SPECIALISTS = {
    s.name: s for s in [TACTICIAN, TUNER, GEOMETER]
}
