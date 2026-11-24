"""
Shared evaluation interface for the LBG controller-config search.

Used by:
  - oracle/run_oracle.py    (CMA-ES uninformed search)
  - bo/run_bo.py            (Bayesian Optimization baseline, later)
  - the LLM agent           (later)

All three call `evaluate(config_dict, scenario, n_seeds=1, objective=...)`
so that comparisons are apples-to-apples.

Simplifications for the first version:
  - Lady is PASSIVE: no thrust, she drifts under HCW (lady_static=False,
    lady_impulse_prob=0.0). The simulator draws no random numbers, so it is
    deterministic — no seed averaging needed. (The original MoC study froze
    the Lady with lady_static=True; the Rust simulator does not support that.)
  - Initial conditions are FIXED (FIXED_ICS below). The search is purely over
    the 10-dim controller-config space defined in BOUNDS.

Score conventions (lower-is-better throughout):
  raw_score = d_BL_min**2 + 1e6 / (d_BG_min + 0.1)   # the simulator's score
  score     = optimizer-objective, either:
                "soft":         raw_score
                "constrained":  feasibility-first penalty (see _objective)
"""

from __future__ import annotations

from typing import Any
import numpy as np

from lbg_core.simulate import Params, simulate


# -----------------------------------------------------------------------------
# Search-space bounds.
#
# Each entry: name -> (low, high, scale)
#   scale == "log"     : search in log10-space, decode as 10**u for u in [log10(low), log10(high)]
#   scale == "linear"  : search in linear space directly
#   scale == "integer" : search in linear space, round to int when passed to simulate
#
# Defaults shown in comments come from lbg_core.simulate.Params.
# wKOZ in particular spans many orders of magnitude (default 1e8) and is the
# canonical log-scaled weight.  Kkoz is an integer count (0..Hp); we keep it
# in linear-integer space rather than log because it's a count, not a weight.
# -----------------------------------------------------------------------------
BOUNDS: dict[str, tuple[float, float, str]] = {
    "wL_pos":          (1.0,    1000.0,   "log"),       # default 30
    "wL_vel":          (0.1,    100.0,    "log"),       # default 5
    "wU":              (1e-7,   1e-2,     "log"),       # default 5e-5
    "wKOZ":            (1e4,    1e12,     "log"),       # default 1e8 — wide log range
    "terminal_factor": (1.0,    50.0,     "linear"),    # default 8
    "gammaK":          (0.5,    10.0,     "linear"),    # default 2.0
    "Kkoz":            (0,      30,       "integer"),   # default 8 (integer, not a weight)
    "buffer_extra":    (0.0,    200.0,    "linear"),    # default 60
    "cbf_k0":          (0.1,    20.0,     "linear"),    # default 2.0
    "cbf_k1":          (0.1,    20.0,     "linear"),    # default 3.0
}

PARAM_NAMES: list[str] = list(BOUNDS.keys())


# -----------------------------------------------------------------------------
# Fixed initial conditions (LVLH 6-vectors: [x, y, z, vx, vy, vz]).
# These match the existing simulator defaults — the off-axis geometry already
# in use throughout the project.
# -----------------------------------------------------------------------------
FIXED_ICS: dict[str, list[float]] = {
    "B0": [0.0,    0.0,    0.0,   0.0, 0.0, 0.0],
    "L0": [800.0,  200.0,  -50.0, 0.0, 0.0, 0.0],
    "G0": [-500.0, -200.0, 100.0, 0.0, 0.0, 0.0],
}


# -----------------------------------------------------------------------------
# Scenarios.
#
# A scenario fixes the guard policy + its kwargs and the feasibility threshold
# d_min (collision-avoidance distance). ICs are shared across scenarios.
#
# Note on lqdg_defender alpha: x_def = alpha*x_B + (1-alpha)*x_L.
#   alpha->0  : defender point sits at Lady → guard hugs Lady (hard for Bandit)
#   alpha->1  : defender point sits at Bandit → guard chases Bandit (easier for
#               Bandit, who can dodge sideways and slip past)
# The user-provided labels "easy=0.3"/"hard=0.7" are recorded as-is; if smoke
# results suggest the convention is inverted, swap them in one line here.
# -----------------------------------------------------------------------------
SCENARIOS: dict[str, dict[str, Any]] = {
    "pd": {
        "guard_policy": "pd",
        "guard_policy_kwargs": {},
        "d_min": 80.0,
        **FIXED_ICS,
    },
    "lqdg": {
        "guard_policy": "lqdg",
        "guard_policy_kwargs": {},
        "d_min": 80.0,
        **FIXED_ICS,
    },
    "lqdg_defender_easy": {
        "guard_policy": "lqdg_defender",
        "guard_policy_kwargs": {"alpha": 0.3},
        "d_min": 80.0,
        **FIXED_ICS,
    },
    "lqdg_hybrid": {
        "guard_policy": "lqdg_hybrid",
        "guard_policy_kwargs": {"alpha": 0.3},
        "d_min": 80.0,
        **FIXED_ICS,
    },
    "hj_reachability": {
        "guard_policy": "hj_reachability",
        "guard_policy_kwargs": {"alpha": 0.3},
        "d_min": 80.0,
        **FIXED_ICS,
    },
    "lqdg_defender_hard": {
        "guard_policy": "lqdg_defender",
        "guard_policy_kwargs": {"alpha": 0.7},
        "d_min": 80.0,
        **FIXED_ICS,
    },
}

D_BG_FEASIBLE_THRESHOLD: float = 80.0

# Capture radius. simulate() ends the run on the first step with d_BL < 1 m
# (crates/lbg-moc/src/lib.rs), so d_BL_min < 1 means "reached the Lady" and
# its exact value below 1 m is only where the last 0.2 s step happened to
# land. Targets must therefore treat any d_BL_min < D_BL_CAPTURE as one
# outcome, never rank configs by it.
D_BL_CAPTURE: float = 1.0


def is_capture(d_BL_min: float, d_BG_min: float) -> bool:
    """Mission success: reached the Lady (run terminated) with the Guard kept
    at or beyond the feasibility floor throughout."""
    return bool(d_BL_min < D_BL_CAPTURE and d_BG_min >= D_BG_FEASIBLE_THRESHOLD)
# Large constant the constrained-mode penalty adds for infeasibility — bigger
# than any feasible d_BL can plausibly reach (d_BL bounded by ~|L0|≈826 m).
_CONSTRAINED_PENALTY_BASE: float = 1.0e5


# -----------------------------------------------------------------------------
# Default config: midpoint (in search space) of every bound.
# -----------------------------------------------------------------------------
def default_config() -> dict[str, float]:
    """Midpoint config in *search* space (log-mid for log dims, linear-mid otherwise)."""
    cfg = {}
    for name, (lo, hi, scale) in BOUNDS.items():
        if scale == "log":
            cfg[name] = float(np.sqrt(lo * hi))            # geometric mid
        elif scale == "integer":
            cfg[name] = int(round(0.5 * (lo + hi)))
        else:
            cfg[name] = float(0.5 * (lo + hi))
        # clip to bounds for safety
        if scale == "integer":
            cfg[name] = int(np.clip(cfg[name], lo, hi))
        else:
            cfg[name] = float(np.clip(cfg[name], lo, hi))
    return cfg


# -----------------------------------------------------------------------------
# Encode/decode between a CMA-ES latent vector u ∈ [0,1]^d and the physical
# config dict.  CMA-ES sees a normalized box; the decode handles log + integer
# semantics.  Vector order is PARAM_NAMES.
# -----------------------------------------------------------------------------
def config_from_vector(u: np.ndarray | list[float]) -> dict[str, float]:
    """Map latent u ∈ [0,1]^d to physical config dict."""
    u = np.asarray(u, dtype=float)
    if u.shape[0] != len(PARAM_NAMES):
        raise ValueError(f"vector length {u.shape[0]} != {len(PARAM_NAMES)} params")
    cfg: dict[str, float] = {}
    for i, name in enumerate(PARAM_NAMES):
        lo, hi, scale = BOUNDS[name]
        ui = float(np.clip(u[i], 0.0, 1.0))
        if scale == "log":
            cfg[name] = float(10.0 ** (np.log10(lo) + ui * (np.log10(hi) - np.log10(lo))))
        elif scale == "integer":
            v = lo + ui * (hi - lo)
            cfg[name] = int(np.clip(round(v), int(lo), int(hi)))
        else:  # linear
            cfg[name] = float(lo + ui * (hi - lo))
    return cfg


def vector_from_config(cfg: dict[str, float]) -> np.ndarray:
    """Inverse of config_from_vector — useful for warm-starts at known defaults."""
    u = np.zeros(len(PARAM_NAMES))
    for i, name in enumerate(PARAM_NAMES):
        lo, hi, scale = BOUNDS[name]
        v = cfg[name]
        if scale == "log":
            u[i] = (np.log10(v) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
        else:
            u[i] = (v - lo) / (hi - lo)
    return np.clip(u, 0.0, 1.0)


# -----------------------------------------------------------------------------
# Pure helpers.
# -----------------------------------------------------------------------------
def composite_score(d_BL_min: float, d_BG_min: float) -> float:
    """The simulator's score: lower is better. Mirrors lbg_core.simulate."""
    return float(d_BL_min ** 2 + 1.0e6 / (d_BG_min + 0.1))


def _objective(d_BL_min: float, d_BG_min: float, raw_score: float,
               objective: str) -> float:
    """Return optimizer-objective from sim metrics.

    "soft":        the composite score directly.
    "constrained": feasibility-first — every infeasible config (d_BG_min <
                   D_BG_FEASIBLE_THRESHOLD) ranks worse than every feasible
                   one, and within infeasible, smaller violation wins.  Within
                   feasible: every capture (d_BL < 1 m, run stopped) beats
                   every non-capture, captures are ranked by Guard clearance
                   (0.5 * 80 / d_BG, in (0, 0.5]), non-captures by d_BL
                   (always >= 1). Below 1 m d_BL is only where the last step
                   landed, so it must not rank captures.
    """
    if objective == "soft":
        return float(raw_score)
    if objective == "constrained":
        if d_BG_min >= D_BG_FEASIBLE_THRESHOLD:
            if d_BL_min < D_BL_CAPTURE:
                return float(0.5 * D_BG_FEASIBLE_THRESHOLD / d_BG_min)
            return float(d_BL_min)
        violation = D_BG_FEASIBLE_THRESHOLD - d_BG_min     # > 0
        # base + slope*violation; slope chosen so a 1m violation > best feasible
        return float(_CONSTRAINED_PENALTY_BASE + 100.0 * violation)
    raise ValueError(f"unknown objective {objective!r}; expected 'soft' or 'constrained'")


def _params_from_config(config: dict[str, float], scenario: dict[str, Any],
                        seed: int) -> Params:
    """Build a Params object, applying the passive-Lady settings.

    Asserts every BOUNDS name is an actual Params field, and that the
    deterministic-Lady simplification fields exist.  setattr would otherwise
    silently create a new attribute that simulate() would never read — turning
    a misspelled bound name into a dead search dimension we'd never notice.
    """
    p = Params()
    # Loud failure on a misspelled BOUNDS key (vs silent no-op via setattr).
    for name in PARAM_NAMES:
        if not hasattr(p, name):
            raise AttributeError(
                f"Params has no field {name!r} — check BOUNDS names against "
                "lbg_core.simulate.Params"
            )
        if name not in config:
            raise KeyError(f"config missing required param: {name}")
        setattr(p, name, config[name])
    # Scenario-level fields are part of Params too:
    for required in ("guard_policy", "guard_policy_kwargs", "d_min",
                     "lady_static", "lady_impulse_prob", "seed"):
        if not hasattr(p, required):
            raise AttributeError(
                f"Params has no field {required!r} — check lbg_core.simulate.Params"
            )
    p.guard_policy = scenario["guard_policy"]
    p.guard_policy_kwargs = dict(scenario.get("guard_policy_kwargs", {}))
    p.d_min = float(scenario.get("d_min", p.d_min))
    # Passive Lady (applied for every evaluate() call): HCW drift, no thrust.
    p.lady_static = False
    p.lady_impulse_prob = 0.0
    p.seed = int(seed)
    return p


# -----------------------------------------------------------------------------
# The shared evaluate() function — the contract every optimizer calls into.
# -----------------------------------------------------------------------------
def evaluate(config: dict[str, float],
             scenario: str | dict[str, Any],
             n_seeds: int = 1,
             objective: str = "constrained") -> dict[str, Any]:
    """
    Run the simulator with `config` against `scenario` and return metrics.

    Args:
        config: dict of physical controller params (matching PARAM_NAMES).
        scenario: scenario name (key in SCENARIOS) or an explicit scenario dict.
        n_seeds: number of simulator seeds to average over.  Since the
            simulator is deterministic with the passive Lady,
            n_seeds=1 is sufficient.  The argument is preserved for forward
            compatibility — multiple seeds average raw scores and take the
            worst d_BL_min / d_BG_min (most pessimistic) for feasibility.
        objective: "constrained" (default) or "soft".

    Returns:
        {"score": float, "d_BL_min": float, "d_BG_min": float,
         "feasible": bool, "raw_score": float}
    """
    if isinstance(scenario, str):
        if scenario not in SCENARIOS:
            raise KeyError(f"unknown scenario {scenario!r}; choices: {list(SCENARIOS)}")
        scen = SCENARIOS[scenario]
    else:
        scen = scenario

    B0 = np.asarray(scen["B0"], dtype=float)
    L0 = np.asarray(scen["L0"], dtype=float)
    G0 = np.asarray(scen["G0"], dtype=float)

    d_BL_mins: list[float] = []
    d_BG_mins: list[float] = []
    raw_scores: list[float] = []

    for s in range(n_seeds):
        params = _params_from_config(config, scen, seed=7 + s)
        logs, _sim_raw = simulate(params, B0=B0, L0=L0, G0=G0, verbose=False)
        d_BL_seed = float(np.min(logs.d_BL))
        d_BG_seed = float(np.min(logs.d_BG))
        # Recompute raw via the shared composite_score helper rather than
        # trusting simulate()'s returned value, so there is exactly one
        # authoritative score formula in the codebase (this module).  If the
        # two ever diverged it would silently break cross-component comparisons.
        d_BL_mins.append(d_BL_seed)
        d_BG_mins.append(d_BG_seed)
        raw_scores.append(composite_score(d_BL_seed, d_BG_seed))

    # Aggregate: mean raw score; pessimistic minima for feasibility.
    raw_score = float(np.mean(raw_scores))
    d_BL_min = float(np.min(d_BL_mins))         # closest Bandit ever got
    d_BG_min = float(np.min(d_BG_mins))         # nearest Bandit ever got to Guard
    feasible = bool(d_BG_min >= D_BG_FEASIBLE_THRESHOLD)
    score = _objective(d_BL_min, d_BG_min, raw_score, objective)

    return {
        "score": score,
        "d_BL_min": d_BL_min,
        "d_BG_min": d_BG_min,
        "feasible": feasible,
        "raw_score": raw_score,
    }
