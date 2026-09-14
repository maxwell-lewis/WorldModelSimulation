"""lbg_simulate skill -- runs the full Lady-Bandit-Guard simulation.

Single source of truth for the 10-dim search space is `oracle.evaluate.BOUNDS`.
This module:
  - builds its JSON parameter schema (PARAMETERS) from BOUNDS at import time,
  - asserts every BOUNDS name is a real Params field (loud failure on drift),
  - in run(), forwards every BOUNDS-name kwarg to Params via setattr.

If you need a new search dimension, add it to BOUNDS and add a matching field
to lbg_core.simulate.Params. This skill picks it up with no further edits.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from lbg_core.simulate import simulate, Params
from lbg_core.run_cache import store_run, new_run_id
from oracle.evaluate import BOUNDS


# Loud failure at import time on a phantom BOUNDS name (vs silent no-op via
# setattr). Catches drift the moment someone adds an entry to BOUNDS without
# the matching Params field.
_probe = Params()
for _name in BOUNDS:
    if not hasattr(_probe, _name):
        raise ImportError(
            f"oracle.evaluate.BOUNDS exposes {_name!r}, but lbg_core.simulate."
            f"Params has no such field. The search space and the simulator "
            f"are out of sync — add the field to Params or remove the BOUNDS "
            f"entry."
        )


# Short, human-readable descriptions for each BOUNDS parameter. The bounds
# themselves are tacked on by _bounds_schema_entry() so the LLM sees the
# legal range. Keys MUST match BOUNDS keys.
_BOUNDS_DOC: dict[str, str] = {
    "wL_pos":          "MPC weight on Bandit-Lady position tracking error.",
    "wL_vel":          "MPC weight on Bandit-Lady velocity tracking error.",
    "wU":              "MPC control-effort weight (per-axis quadratic).",
    "wKOZ":            "MPC penalty weight on the keep-out-zone slack vs Guard.",
    "terminal_factor": "Multiplier on the terminal-stage cost block (last Hp step).",
    "gammaK":          "Soft-KOZ linearization slope in the MPC. Lower = stricter.",
    "Kkoz":            "Number of predictive keep-out constraints in the MPC horizon.",
    "buffer_extra":    "Extra distance beyond d_min where KOZ constraints activate (m).",
    "cbf_k0":          "ECBF position gain.",
    "cbf_k1":          "ECBF velocity gain.",
}


def _bounds_schema_entry(name: str) -> dict:
    lo, hi, scale = BOUNDS[name]
    typ = "integer" if scale == "integer" else "number"
    default_val = getattr(_probe, name)
    desc = _BOUNDS_DOC.get(name, name)
    return {
        "type": typ,
        "minimum": int(lo) if scale == "integer" else float(lo),
        "maximum": int(hi) if scale == "integer" else float(hi),
        "description": (
            f"{desc} Default {default_val}. Scale={scale}. "
            f"Legal range [{lo}, {hi}]."
        ),
    }


# Hand-defined non-BOUNDS parameters: initial conditions, scenario fields,
# legacy guard knobs. These are NOT in the CMA-ES search space and stay
# hand-defined here.
_NON_BOUNDS_SCHEMA: dict[str, dict] = {
    "bandit_init": {
        "type": "array",
        "items": {"type": "number"},
        "description": "6-vector LVLH state [rx, ry, rz, vx, vy, vz] for Bandit. Default [0,0,0,0,0,0].",
    },
    "lady_init": {
        "type": "array",
        "items": {"type": "number"},
        "description": "6-vector LVLH state for Lady. Default [800, 200, -50, 0, 0, 0].",
    },
    "guard_init": {
        "type": "array",
        "items": {"type": "number"},
        "description": "6-vector LVLH state for Guard. Default [-500, -200, 100, 0, 0, 0].",
    },
    "T_sim": {
        "type": "number",
        "description": "Total simulation time in seconds. Default 900 (15 min).",
    },
    "use_CBF": {
        "type": "boolean",
        "description": "Whether to apply the hard CBF safety-projection layer. Default true.",
    },
    "lady_impulse_prob": {
        "type": "number",
        "description": "Per-step probability that Lady fires a random evasive impulse. Default 0.02. Ignored when lady_static is true.",
    },
    "lady_static": {
        "type": "boolean",
        "description": (
            "If true, freeze Lady completely at her initial state — no HCW drift and "
            "no random evasive impulses. The Bandit MPC also predicts Lady as static "
            "over the horizon. Use this for deterministic evaluation (every call with "
            "identical params gives an identical score) for tuning, A/B comparison, or "
            "reproducing a result. Default false."
        ),
    },
    "seed": {
        "type": "integer",
        "description": "RNG seed for Lady's random impulses. Default 7. No effect when lady_static is true.",
    },
    "guard_kp": {
        "type": "number",
        "description": "Legacy PD-policy proportional gain. Used only when guard_policy=='pd' and no kp is in guard_policy_kwargs. Default 2e-4.",
    },
    "guard_policy": {
        "type": "string",
        "enum": ["pd", "lqdg", "lqdg_defender", "lqdg_hybrid", "hj_reachability"],
        "description": (
            "Which Guard adversary to use. "
            "'pd' — PD-toward-midpoint of Bandit and Lady. "
            "'lqdg' — zero-sum LQ differential game vs Bandit. "
            "'lqdg_defender' — Lady-aware LQDG anchored to a point on the Bandit-Lady line. "
            "'lqdg_hybrid' — defender-by-default with opportunistic LQDG interception."
        ),
    },
    "guard_policy_kwargs": {
        "type": "object",
        "description": "Optional kwargs forwarded to the Guard policy constructor (e.g., {'alpha': 0.3} for lqdg_defender). Defaults to {}.",
    },
    "d_min": {
        "type": "number",
        "description": "Guard keep-out radius in meters — the d_BG floor the Bandit must respect. Default 80.",
    },
}


# The full JSON schema for run(). Built once at import time from BOUNDS plus
# the hand-defined non-BOUNDS fields. The registry picks this up via
# module.PARAMETERS in preference to the SKILL.md frontmatter.
PARAMETERS: dict = {
    "type": "object",
    "properties": {
        **{name: _bounds_schema_entry(name) for name in BOUNDS},
        **_NON_BOUNDS_SCHEMA,
    },
    "required": [],
}


def run(
    bandit_init: list | None = None,
    lady_init: list | None = None,
    guard_init: list | None = None,
    T_sim: float = 900.0,
    use_CBF: bool = True,
    lady_impulse_prob: float = 0.02,
    lady_static: bool = False,
    seed: int = 7,
    guard_kp: float = 2.0e-4,
    guard_policy: str = "pd",
    guard_policy_kwargs: dict | None = None,
    d_min: float | None = None,
    **bounds_kwargs,
) -> dict:
    """Run a full LBG simulation from optional ICs/parameter overrides; returns metrics plus a cache ``run_id``.

    The ``**bounds_kwargs`` accepts exactly the parameters in ``oracle.evaluate.BOUNDS``
    (the schema-from-BOUNDS contract that keeps this path identical to ``evaluate()``).
    """
    p = Params(
        T_sim=T_sim,
        use_CBF=use_CBF,
        lady_impulse_prob=lady_impulse_prob,
        lady_static=lady_static,
        seed=seed,
        guard_kp=guard_kp,
        guard_policy=guard_policy,
        guard_policy_kwargs=guard_policy_kwargs or {},
    )
    if d_min is not None:
        p.d_min = float(d_min)
    # Forward every BOUNDS-name kwarg the caller passed to Params via setattr.
    # No parallel enumeration — if it's in BOUNDS it gets wired, else dropped.
    for name in BOUNDS:
        if name in bounds_kwargs:
            _, _, scale = BOUNDS[name]
            val = bounds_kwargs[name]
            if scale == "integer":
                val = int(val)
            setattr(p, name, val)

    B0 = np.array(bandit_init, dtype=float) if bandit_init else None
    L0 = np.array(lady_init, dtype=float) if lady_init else None
    G0 = np.array(guard_init, dtype=float) if guard_init else None

    logs, score = simulate(p, B0=B0, L0=L0, G0=G0)

    rid = new_run_id()
    store_run(rid, {"logs": logs, "params": p, "score": score})

    d_BL_min = float(np.min(logs.d_BL))
    d_BG_min = float(np.min(logs.d_BG))
    n_steps = int(logs.U_B.shape[1])
    cbf_count = int(np.sum(logs.cbf_active))
    final_dBL = float(logs.d_BL[-1])

    if d_BG_min < p.d_min:
        verdict = "VIOLATED Guard keep-out zone"
    elif d_BL_min < 30:
        verdict = "successful close rendezvous"
    elif d_BL_min < 100:
        verdict = "moderate rendezvous"
    else:
        verdict = "failed to reach Lady"

    summary = (
        f"{verdict}: d_BL_min={d_BL_min:.1f}m, d_BG_min={d_BG_min:.1f}m, "
        f"score={score:.0f}, ran {n_steps} steps, CBF active {cbf_count} times."
    )

    return {
        "score": float(score),
        "d_BL_min": d_BL_min,
        "d_BG_min": d_BG_min,
        "cbf_activations": cbf_count,
        "final_d_BL": final_dBL,
        "n_steps": n_steps,
        "summary": summary,
        "run_id": rid,
    }


if __name__ == "__main__":
    out = run()
    print(out)
