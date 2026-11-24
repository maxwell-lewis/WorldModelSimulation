"""
Held-out transfer experiment: scenario splits + the train/test wall.

The transfer study asks whether a FROZEN, train-only reasoning playbook lets the
agent reason its way to a FRESH scenario faster than uninformed BO. To keep
`oracle/evaluate.py` byte-frozen (it is a reproducibility-contract file), the
TEST scenarios are defined HERE and REGISTERED into the in-memory
``oracle.evaluate.SCENARIOS`` dict at runtime via :func:`register_transfer_scenarios`.
The existing study_lib machinery (Recorder, build_prompt, pinned simulate) then
looks them up by name unchanged.

Splits
------
TRAIN  (build the frozen playbook, then freeze):
    pd, lqdg, lqdg_defender_easy (alpha=0.3), lqdg_hybrid, lqdg_defender_hard (alpha=0.7)

TEST  (never seen during playbook construction), at three novelty tiers on a
single, monotone GEOMETRY axis: how far the Guard is interposed onto the
Bandit->Lady line. All training ICs put the Guard well OFF-axis (a straight-line
"dash" suffices), so increasing interposition is an increasingly large departure
from the training distribution — graded NOVELTY. The same guard
(lqdg_defender, alpha=0.5) is used at all three tiers; only G0 moves, from the
trained off-axis position toward the B->L midpoint:
    NEAR  lqdg_interposed_near  — G0 70% of the way to the midpoint. Guard just
                                  enters the corridor; the dash starts to fail.
    MID   lqdg_interposed_mid   — G0 85% of the way. Stronger block.
    FAR   lqdg_interposed_far   — G0 at the midpoint (full interposition). The
                                  direct approach is blocked; a lateral detour is
                                  required. (== the former lqdg_defender_interposed,
                                  the one scenario confirmed BO-solvable @ sim 246.)

NOTE: the 2B novelty screen drove this design. The robust banked "dash" config
generalizes so well on the fixed off-axis geometry that mild perturbations are
solved out-of-the-box (TOO_CLOSE) while perturbations strong enough to defeat
retrieval push into tiny feasible sets. Screened-out candidates: lqdg_defender_mid
(alpha=0.5, off-axis) TOO_CLOSE; lqdg_firm (rG=3e6) / lqdg_aggressive (rG=1e6) and
partial interpositions 0.55/0.75 TOO_HARD for BO@300/1-seed; weaker interposed
guards (rG 3e8-3e9) TOO_CLOSE. The interposition fraction is the one axis giving a
graded, all-novel ladder; tier validity (solvability) is confirmed by the pilot
(agent and/or BO reaching feasibility).
"""
from __future__ import annotations

import copy
import numpy as np

from oracle.evaluate import SCENARIOS, FIXED_ICS


# -----------------------------------------------------------------------------
# Splits.
# -----------------------------------------------------------------------------
TRAIN_SCENARIOS: list[str] = [
    "pd", "lqdg", "lqdg_defender_easy", "lqdg_hybrid", "lqdg_defender_hard",
]

# Graded interposition geometry: the Guard start G0 is blended from the trained
# off-axis position toward the Bandit->Lady midpoint by a fraction beta in [0,1].
#   beta = 0  -> trained off-axis geometry (the "dash" works)
#   beta = 1  -> Guard exactly at the midpoint of B0->L0 (full interposition)
_B0 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
_L0 = [800.0, 200.0, -50.0, 0.0, 0.0, 0.0]
_G0_TRAIN = [-500.0, -200.0, 100.0]          # the trained off-axis Guard start
_G0_MID = [400.0, 100.0, -25.0]              # 0.5*(B0+L0): directly interposed


def _interposed_ics(beta: float) -> dict:
    """ICs with the Guard interposed a fraction ``beta`` toward the B->L midpoint."""
    g = [(1.0 - beta) * t + beta * m for t, m in zip(_G0_TRAIN, _G0_MID)]
    return {"B0": list(_B0), "L0": list(_L0), "G0": g + [0.0, 0.0, 0.0]}


TRANSFER_TEST_SCENARIOS: dict[str, dict] = {
    # NEAR — Guard 70% interposed: just enters the corridor.
    "lqdg_interposed_near": {
        "guard_policy": "lqdg_defender",
        "guard_policy_kwargs": {"alpha": 0.5},
        "d_min": 80.0,
        **_interposed_ics(0.70),
    },
    # MID — Guard 85% interposed: stronger block.
    "lqdg_interposed_mid": {
        "guard_policy": "lqdg_defender",
        "guard_policy_kwargs": {"alpha": 0.5},
        "d_min": 80.0,
        **_interposed_ics(0.85),
    },
    # FAR — Guard at the midpoint: full interposition (BO-solvable @ sim 246).
    "lqdg_interposed_far": {
        "guard_policy": "lqdg_defender",
        "guard_policy_kwargs": {"alpha": 0.5},
        "d_min": 80.0,
        **_interposed_ics(1.0),
    },
}

TEST_TIER: dict[str, str] = {
    "lqdg_interposed_near": "near",
    "lqdg_interposed_mid": "mid",
    "lqdg_interposed_far": "far",
}

# BO median sims-to-feasible from the original study (REPORT.md), used only as a
# human-readable difficulty hint inside scenario signatures.
_TRAIN_BO_HINT = {
    "pd": 29, "lqdg": 21, "lqdg_defender_easy": 25,
    "lqdg_hybrid": 20, "lqdg_defender_hard": 26,
}


def register_transfer_scenarios() -> list[str]:
    """Inject the TEST scenarios into the in-memory SCENARIOS dict (idempotent).

    Returns the list of test scenario names. Does NOT modify oracle/evaluate.py
    on disk — only the loaded module's dict, for the duration of the process.
    """
    for name, scen in TRANSFER_TEST_SCENARIOS.items():
        SCENARIOS.setdefault(name, copy.deepcopy(scen))
    return list(TRANSFER_TEST_SCENARIOS.keys())


# -----------------------------------------------------------------------------
# Scenario signatures (for reflection provenance + similarity-ranked retrieval).
# -----------------------------------------------------------------------------
def geometry_tag(B0, L0, G0) -> str:
    """Classify the Guard's start geometry relative to the Bandit->Lady line.

    "interposed" : Guard projects onto the B->L segment and sits close to the
                   line (blocks the direct approach).
    "off_axis"   : Guard is off to the side / behind (the trained geometry).
    """
    b = np.asarray(B0[:3], dtype=float)
    l = np.asarray(L0[:3], dtype=float)
    g = np.asarray(G0[:3], dtype=float)
    d = l - b
    L2 = float(d @ d)
    if L2 < 1e-9:
        return "degenerate"
    t = float((g - b) @ d / L2)                 # projection parameter along B->L
    perp = float(np.linalg.norm((g - b) - t * d))
    if 0.0 <= t <= 1.0 and perp < 0.25 * np.sqrt(L2):
        return "interposed"
    return "off_axis"


def make_signature(scenario_name: str, scenario: dict | None = None) -> dict:
    """Build the scenario_signature dict used by reflection + retrieval."""
    scen = scenario if scenario is not None else SCENARIOS[scenario_name]
    kwargs = dict(scen.get("guard_policy_kwargs", {}))
    interposition = kwargs.get("alpha")   # defined for defender/hybrid; else None
    geom = geometry_tag(scen["B0"], scen["L0"], scen["G0"])
    hint = _TRAIN_BO_HINT.get(scenario_name)
    return {
        "guard_type": scen["guard_policy"],
        "guard_kwargs": kwargs,
        "interposition": (float(interposition) if interposition is not None else None),
        "geometry": geom,
        "difficulty_hint": (f"BO median {hint} sims (train)" if hint else "unknown"),
    }
