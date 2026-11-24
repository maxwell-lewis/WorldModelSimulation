"""
sweep_parameters — one-axis parameter sweep over the LBG simulator.

Routes execution through the same machinery as oracle.evaluate.evaluate():
- builds Params via oracle.evaluate._params_from_config
- applies the lady_static / lady_impulse_prob / fixed-seed determinism
- scores with oracle.evaluate.composite_score
- the same feasibility threshold (D_BG_FEASIBLE_THRESHOLD)

Previously this skill spawned a ProcessPoolExecutor. That broke when the
skill was invoked from the agent harness (silent worker failures → every
future.result() raised → exception branch wrote float('inf') / NaN). The
sim is deterministic with lady_static=True (the default evaluate() applies),
so we run sequentially and isolate failures per-value.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from typing import Any

import numpy as np

from lbg_core.simulate import Params, simulate
from lbg_core.run_cache import store_run, new_run_id
from oracle.evaluate import (
    BOUNDS,
    SCENARIOS,
    FIXED_ICS,
    D_BG_FEASIBLE_THRESHOLD,
    _params_from_config,
    _objective,
    composite_score,
    default_config,
)


# Scenario fields we route into the oracle's scenario dict.
_SCENARIO_KEYS = ("guard_policy", "guard_policy_kwargs", "d_min")
# IC fields we route into the oracle's scenario dict (it reads B0/L0/G0).
_IC_ALIASES = {
    "bandit_init": "B0",
    "lady_init":   "L0",
    "guard_init":  "G0",
}
# Extra Params fields we let callers override per-sweep via base_kwargs even
# though they're not in BOUNDS. Anything not in this set, not in BOUNDS, and
# not a scenario/IC key gets reported as "unused" so misspellings are loud.
_EXTRA_PARAMS_KEYS = (
    "T_sim", "use_CBF", "lady_static", "lady_impulse_prob", "seed",
    "Hp", "Hu", "u_max", "du_max", "waypoints", "wp_radius",
    "guard_kp", "guard_kv",
)


def _build_config_and_scenario(base_kwargs: dict,
                               parameter_name: str,
                               value) -> tuple[dict, dict, dict]:
    """Slice base_kwargs into (config, scenario_dict, extra_overrides).

    - config       : full BOUNDS-keyed dict (defaults filled), with parameter_name
                     overridden if it's a BOUNDS key.
    - scenario_dict: scenario-name lookup if 'scenario' key present, else built
                     from guard_policy / guard_policy_kwargs / d_min / ICs in
                     base_kwargs, falling back to FIXED_ICS.
    - extra        : leftover Params fields (T_sim, etc.) the caller wants to
                     override on top of the oracle-built Params.
    """
    bk = dict(base_kwargs or {})

    # Scenario by name shortcut:
    scen_name = bk.pop("scenario", None)
    if scen_name is not None:
        if scen_name not in SCENARIOS:
            raise KeyError(f"unknown scenario {scen_name!r}; choices: {list(SCENARIOS)}")
        scenario = dict(SCENARIOS[scen_name])
    else:
        scenario = {}

    # Scenario-level fields override the named scenario:
    for k in _SCENARIO_KEYS:
        if k in bk:
            scenario[k] = bk.pop(k)
    # IC aliases (bandit_init -> B0, etc.):
    for alias, target in _IC_ALIASES.items():
        if alias in bk:
            scenario[target] = bk.pop(alias)

    # Fill IC defaults if scenario didn't supply them:
    for ic_key in ("B0", "L0", "G0"):
        scenario.setdefault(ic_key, FIXED_ICS[ic_key])
    # Default guard policy if neither scenario name nor explicit field set it:
    scenario.setdefault("guard_policy", "pd")
    scenario.setdefault("guard_policy_kwargs", {})
    scenario.setdefault("d_min", 80.0)

    # Build the BOUNDS-keyed config, defaults first, then overrides from bk,
    # then the swept value if it is a BOUNDS key.
    config = default_config()
    for name in list(BOUNDS):
        if name in bk:
            _, _, scl = BOUNDS[name]
            v = bk.pop(name)
            config[name] = int(v) if scl == "integer" else float(v)
    if parameter_name in BOUNDS:
        _, _, scl = BOUNDS[parameter_name]
        config[parameter_name] = int(value) if scl == "integer" else float(value)

    # Anything left in bk is an extra Params-level override:
    extra: dict[str, Any] = {}
    for k in list(bk.keys()):
        if k in _EXTRA_PARAMS_KEYS:
            extra[k] = bk.pop(k)
    if bk:
        # Surface remaining unknown keys as a warning string in the extra dict
        # under a sentinel — caller wraps it into the response.
        extra["__unknown_keys__"] = sorted(bk.keys())

    return config, scenario, extra


def _evaluate_one(parameter_name: str,
                  value,
                  base_kwargs: dict,
                  sweep_label: str,
                  objective: str) -> dict:
    """Run a single sim using oracle.evaluate's machinery, cache it, return a row."""
    config, scenario, extra = _build_config_and_scenario(
        base_kwargs, parameter_name, value
    )

    # Sweeps over non-BOUNDS Params fields: parameter_name may not be in BOUNDS
    # (e.g. swept over T_sim, or wp_radius). Apply the override post-build.
    p = _params_from_config(config, scenario, seed=int(extra.get("seed", 7)))

    if parameter_name not in BOUNDS:
        if hasattr(p, parameter_name):
            setattr(p, parameter_name, value)
        else:
            raise AttributeError(
                f"Params has no field {parameter_name!r}; cannot sweep it. "
                f"Known BOUNDS: {sorted(BOUNDS)}; known extras: {_EXTRA_PARAMS_KEYS}"
            )

    # Apply any extra Params-level overrides on top:
    for k, v in extra.items():
        if k.startswith("__"):
            continue
        if hasattr(p, k):
            setattr(p, k, v)

    B0 = np.asarray(scenario["B0"], dtype=float)
    L0 = np.asarray(scenario["L0"], dtype=float)
    G0 = np.asarray(scenario["G0"], dtype=float)

    logs, _sim_raw = simulate(p, B0=B0, L0=L0, G0=G0, verbose=False)
    d_BL_min = float(np.min(logs.d_BL))
    d_BG_min = float(np.min(logs.d_BG))
    raw_score = composite_score(d_BL_min, d_BG_min)
    score = float(_objective(d_BL_min, d_BG_min, raw_score, objective))
    feasible = bool(d_BG_min >= D_BG_FEASIBLE_THRESHOLD)

    rid = new_run_id()
    store_run(rid, {
        "logs": logs,
        "params": p,
        "score": raw_score,
        "label": f"{sweep_label}_{parameter_name}={value}",
    })

    return {
        "value": value,
        "score": score,
        "raw_score": raw_score,
        "d_BL_min": d_BL_min,
        "d_BG_min": d_BG_min,
        "feasible": feasible,
        "run_id": rid,
        "unknown_keys": extra.get("__unknown_keys__"),
    }


def _resolve_values(parameter_name: str,
                    values,
                    scale: str,
                    mode: str,
                    base_kwargs: dict) -> tuple[list[float], str, float]:
    """Resolve the list of physical values to evaluate.

    Returns (physical_values, effective_scale, reference_value).
    - In scale='log' mode, `values` are log10-multipliers around a reference
      (default value from Params), so v_physical = reference * 10**v.
    - In scale='linear' mode, `values` are physical values directly.
    - In mode='explore' with no values, we default to 5 log-spaced multipliers
      [-2, -1, 0, 1, 2] (4 orders of magnitude span around the default).
    """
    # Determine reference value: caller-provided base value if any, else Params default.
    reference = None
    if base_kwargs and parameter_name in base_kwargs:
        reference = float(base_kwargs[parameter_name])
    else:
        probe = Params()
        if hasattr(probe, parameter_name):
            reference = float(getattr(probe, parameter_name))
    if reference is None or reference == 0.0:
        reference = 1.0

    if values is None or (isinstance(values, (list, tuple)) and len(values) == 0):
        if mode != "explore":
            raise ValueError("mode='refine' requires an explicit non-empty `values` list")
        # Default explore sweep: log-spaced multipliers, 4 orders of magnitude.
        log_values = [-2.0, -1.0, 0.0, 1.0, 2.0]
        physical = [reference * (10.0 ** v) for v in log_values]
        return physical, "log", reference

    if scale == "log":
        physical = [reference * (10.0 ** float(v)) for v in values]
        return physical, "log", reference

    # Linear / default:
    physical = [float(v) for v in values]
    return physical, "linear", reference


def _classify_monotone(values: list[float], scores: list) -> str:
    """Return 'increasing' | 'decreasing' | 'non-monotone' | 'flat'.

    Sorts by value first, then inspects the score-vs-value direction across
    consecutive pairs. None scores are skipped.
    """
    pairs = [(v, s) for v, s in zip(values, scores) if s is not None]
    if len(pairs) < 2:
        return "flat"
    pairs.sort(key=lambda p: p[0])
    diffs = [pairs[i + 1][1] - pairs[i][1] for i in range(len(pairs) - 1)]
    eps = 1e-6 * (abs(pairs[0][1]) + 1.0)
    if all(abs(d) < eps for d in diffs):
        return "flat"
    if all(d > -eps for d in diffs):
        return "increasing"
    if all(d < eps for d in diffs):
        return "decreasing"
    return "non-monotone"


def _build_recommendation(values: list[float],
                          scores: list,
                          feasible: list,
                          best_idx: int) -> tuple[str, bool]:
    """Recommendation string + saturation bool.

    Saturation is computed from the best-among-evaluated index regardless of
    feasibility — "best at endpoint" is a diagnostic about the sweep range,
    not the feasibility subset.
    """
    sorted_pairs = sorted([(v, i) for i, v in enumerate(values)])
    sorted_indices = [i for _, i in sorted_pairs]
    pos = sorted_indices.index(best_idx)
    saturated = (pos == 0 or pos == len(sorted_indices) - 1)

    any_feasible = any(f for f in feasible if f)
    best_v = values[best_idx]
    endpoint_hint = ""
    if pos == len(sorted_indices) - 1:
        endpoint_hint = (f"best at upper endpoint (value={best_v:g}) — extend "
                        f"sweep upward to confirm whether the score keeps "
                        f"improving")
    elif pos == 0:
        endpoint_hint = (f"best at lower endpoint (value={best_v:g}) — extend "
                        f"sweep downward to confirm whether the score keeps "
                        f"improving")
    else:
        endpoint_hint = f"best at value={best_v:g} (interior minimum)"

    if not any_feasible:
        return (f"no feasible value found in range ({endpoint_hint}) — widen "
                f"sweep or relax constraint (e.g., raise wKOZ / cbf gains)"), saturated
    return endpoint_hint, saturated


# ---------------------------------------------------------------------------
# Skill entry point.
# ---------------------------------------------------------------------------

def run(parameter_name: str,
        values: list | None = None,
        base_kwargs: dict | None = None,
        sweep_label: str = "sweep",
        scale: str = "linear",
        mode: str = "explore",
        objective: str = "constrained",
        **_ignored) -> dict:
    """Sweep `parameter_name` and return per-value metrics + recommendation."""
    if not parameter_name:
        return {"ok": False, "error": "parameter_name is required"}
    if mode not in ("explore", "refine"):
        return {"ok": False, "error": f"mode must be 'explore' or 'refine', got {mode!r}"}
    if scale not in ("linear", "log"):
        return {"ok": False, "error": f"scale must be 'linear' or 'log', got {scale!r}"}
    if objective not in ("constrained", "soft"):
        return {"ok": False, "error": f"objective must be 'constrained' or 'soft', got {objective!r}"}

    base_kwargs = dict(base_kwargs or {})

    try:
        physical_values, eff_scale, reference = _resolve_values(
            parameter_name, values, scale, mode, base_kwargs
        )
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    rows: list[dict] = []
    errors: list[str | None] = []
    unknown_keys_seen: set[str] = set()

    for v in physical_values:
        try:
            row = _evaluate_one(parameter_name, v, base_kwargs, sweep_label, objective)
            rows.append(row)
            errors.append(None)
            if row.get("unknown_keys"):
                unknown_keys_seen.update(row["unknown_keys"])
        except Exception as e:
            rows.append({
                "value": v,
                "score": None,
                "raw_score": None,
                "d_BL_min": None,
                "d_BG_min": None,
                "feasible": None,
                "run_id": None,
                "unknown_keys": None,
            })
            errors.append(f"{type(e).__name__}: {e}")

    scores = [r["score"] for r in rows]
    raw_scores = [r["raw_score"] for r in rows]
    d_BL = [r["d_BL_min"] for r in rows]
    d_BG = [r["d_BG_min"] for r in rows]
    feas = [r["feasible"] for r in rows]
    run_ids = [r["run_id"] for r in rows]
    err_count = sum(1 for e in errors if e is not None)

    # Pick best: prefer minimum score among feasible; fall back to minimum
    # score overall if nothing feasible.
    feasible_idx = [i for i, f in enumerate(feas) if f and scores[i] is not None]
    if feasible_idx:
        best_idx = min(feasible_idx, key=lambda i: scores[i])
    else:
        scored_idx = [i for i, s in enumerate(scores) if s is not None]
        best_idx = (min(scored_idx, key=lambda i: scores[i])
                    if scored_idx else 0)

    best_value = physical_values[best_idx]
    best_score = scores[best_idx]
    best_run_id = run_ids[best_idx]

    monotone = _classify_monotone(physical_values, scores)
    recommendation, saturation = _build_recommendation(
        physical_values, scores, feas, best_idx
    )

    summary_score = (f"{best_score:.0f}" if isinstance(best_score, (int, float))
                     else "n/a")
    summary = (
        f"Best {parameter_name}={best_value:g} (score={summary_score}, "
        f"run {best_run_id}, scale={eff_scale}, mode={mode}). "
        f"{recommendation}. Errors: {err_count}/{len(physical_values)}."
    )

    out = {
        "ok": True,
        "parameter_name": parameter_name,
        "values": list(physical_values),
        "scale": eff_scale,
        "mode": mode,
        "objective": objective,
        "reference_value": reference,
        "scores": scores,
        "raw_scores": raw_scores,
        "d_BL_min": d_BL,
        "d_BG_min": d_BG,
        "feasible": feas,
        "run_ids": run_ids,
        "best_value": best_value,
        "best_score": best_score,
        "best_run_id": best_run_id,
        "monotone": monotone,
        "saturation": saturation,
        "recommendation": recommendation,
        "error_count": err_count,
        "errors": errors,
        "summary": summary,
    }
    if unknown_keys_seen:
        out["unused_base_kwargs"] = sorted(unknown_keys_seen)
    return out
