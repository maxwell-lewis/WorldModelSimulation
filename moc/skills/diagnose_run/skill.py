"""
diagnose_run — convert a raw LBG simulation log into structured diagnostics
that describe what happened and suggest where the run went wrong.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from lbg_core.run_cache import load_run


# Threshold tunables for pattern detection
_LATCH_BUFFER = 30.0          # Guard within d_min + buffer = "latched"
_LATCH_FRACTION = 0.50        # ...for at least this fraction of steps
_OVERSHOOT_VELOCITY = 0.5     # m/s rel-velocity at d_BL_min above this = overshoot
_SATURATION_FRACTION = 0.40   # > this fraction of steps at u_max = saturation pattern
_CBF_ACTIVE_FRACTION = 0.10   # > this fraction = significant CBF intervention
_RENDEZVOUS_THRESHOLD = 30.0  # d_BL_min below this = success

# Quantitative-recommendation thresholds:
_REC_OVERSHOOT_VELOCITY = 1.0       # m/s above this triggers a wL_vel recommendation
_REC_KOZ_REACHED_THRESHOLD = 5.0    # d_BL_min below this = "Bandit reached Lady"
_REC_CBF_ACTIVE_HIGH = 0.10         # CBF firing this often = "binding but losing"

# Default Params values used when params is unavailable on the cached run:
_DEFAULTS = {
    "wL_pos": 30.0, "wL_vel": 5.0, "wU": 5e-5, "wKOZ": 1e8,
    "terminal_factor": 8.0, "gammaK": 2.0, "cbf_k0": 2.0, "cbf_k1": 3.0,
    "buffer_extra": 60.0, "Kkoz": 8, "u_max": 0.03, "du_max": 0.02,
    "T_sim": 900.0, "d_min": 80.0,
}


def _classify_magnitude(multiplier: float) -> str:
    """Map a multiplicative factor to a coarse magnitude label."""
    m = abs(multiplier) if multiplier > 1.0 else (1.0 / abs(multiplier) if multiplier else 1.0)
    if m < 3.0:
        return "small"
    if m < 10.0:
        return "moderate"
    if m < 100.0:
        return "large"
    return "extreme"


def _get_param(params, name: str) -> float:
    """Read a Params field, falling back to the documented default."""
    if params is not None and hasattr(params, name):
        return float(getattr(params, name))
    return float(_DEFAULTS.get(name, 1.0))


def _classify_direction(unit_vec: np.ndarray) -> str:
    """Project a 3-vector onto LVLH axes and label the dominant direction."""
    if np.linalg.norm(unit_vec) < 1e-9:
        return "indeterminate"
    components = np.abs(unit_vec)
    axes = ["radial (+x)" if unit_vec[0] > 0 else "radial (-x)",
            "along-track (+y)" if unit_vec[1] > 0 else "along-track (-y)",
            "cross-track (+z)" if unit_vec[2] > 0 else "cross-track (-z)"]
    return axes[int(np.argmax(components))]


def _detect_dominant_hcw_mode(rel_traj: np.ndarray, dt: float) -> dict:
    """
    Detect the dominant feature of relative-position-over-time:
      - "drift" — secular along-track growth (HCW unforced drift mode)
      - "oscillation" — bounded periodic (HCW circulating mode)
      - "forced" — driven by controls, no clear free-flight pattern
    """
    if rel_traj.shape[1] < 4:
        return {"mode": "too_short", "evidence": ""}

    y = rel_traj[1, :]
    t = np.arange(len(y)) * dt
    slope = float(np.polyfit(t, y, 1)[0])
    residual = y - np.polyval([slope, np.mean(y)], t)
    osc_amp = float(np.std(residual))

    if abs(slope) > 0.5 and abs(slope * t[-1]) > 2 * osc_amp:
        return {
            "mode": "drift",
            "slope_y_mps": slope,
            "evidence": f"along-track drifting at {slope:+.2f} m/s, "
                        f"dominates oscillation amplitude {osc_amp:.0f}m",
        }
    if osc_amp > 50.0:
        return {
            "mode": "oscillation",
            "amplitude_m": osc_amp,
            "evidence": f"bounded HCW oscillation, amplitude ~{osc_amp:.0f}m",
        }
    return {
        "mode": "forced",
        "evidence": "no large free-flight pattern visible; trajectory tracks "
                    "the controller's drive",
    }


def run(run_id: str, **_ignored) -> dict:
    """Diagnose a cached simulation run (failure modes, constraint violations, phase breakdown) by ``run_id``."""
    payload = load_run(run_id)
    if payload is None:
        return {
            "ok": False,
            "error": f"run_id {run_id!r} not found in cache",
        }

    logs = payload["logs"]
    params = payload.get("params")
    score = payload.get("score")
    dt = params.dt if params is not None else 0.2

    X_B = logs.X_B
    X_L = logs.X_L
    X_G = logs.X_G
    U_B = logs.U_B
    d_BL = logs.d_BL
    d_BG = logs.d_BG
    cbf_active = logs.cbf_active
    N = len(d_BL)

    # === Closest-approach geometry ===
    k_BL_min = int(np.argmin(d_BL))
    k_BG_min = int(np.argmin(d_BG))
    t_BL_min = k_BL_min * dt
    t_BG_min = k_BG_min * dt

    rB = X_B[:3, k_BL_min]; vB = X_B[3:, k_BL_min]
    rL = X_L[:3, k_BL_min]; vL = X_L[3:, k_BL_min]
    rel_pos_BL = rL - rB
    rel_vel_BL = vL - vB
    d_BL_min = float(np.linalg.norm(rel_pos_BL))
    rel_speed_at_BL_min = float(np.linalg.norm(rel_vel_BL))

    rB_g = X_B[:3, k_BG_min]; vB_g = X_B[3:, k_BG_min]
    rG = X_G[:3, k_BG_min]; vG = X_G[3:, k_BG_min]
    rel_pos_BG = rG - rB_g
    d_BG_min = float(np.linalg.norm(rel_pos_BG))
    n_BG = rel_pos_BG / max(d_BG_min, 1e-9)
    guard_dir_at_BG_min = _classify_direction(n_BG)

    n_BL = rel_pos_BL / max(d_BL_min, 1e-9)
    bandit_approach_dir = _classify_direction(n_BL)

    # === Control authority statistics ===
    u_max_param = params.u_max if params is not None else 0.03
    du_max_param = params.du_max if params is not None else 0.02
    sat_steps = int(np.sum(np.any(np.abs(U_B) > u_max_param * 0.99, axis=0)))
    sat_fraction = sat_steps / max(N, 1)

    if N >= 2:
        dU = np.diff(U_B, axis=1)
        rate_steps = int(np.sum(np.any(np.abs(dU) > du_max_param * 0.99, axis=0)))
        rate_fraction = rate_steps / max(N - 1, 1)
    else:
        rate_fraction = 0.0

    total_dv = float(np.sum(np.linalg.norm(U_B, axis=0)) * dt)

    # === CBF activation analysis ===
    cbf_count = int(np.sum(cbf_active))
    cbf_fraction = cbf_count / max(N, 1)
    cbf_near_BL_min = bool(np.any(cbf_active[max(0, k_BL_min - 25):
                                             min(N, k_BL_min + 25)]))

    # === HCW mode in relative B-L trajectory ===
    rel_BL_traj = (X_L[:3, :N] - X_B[:3, :N])
    hcw_mode = _detect_dominant_hcw_mode(rel_BL_traj, dt)

    # === Guard latch test ===
    latch_radius = (params.d_min if params is not None else 80.0) + _LATCH_BUFFER
    latch_steps = int(np.sum(d_BG <= latch_radius))
    latch_fraction = latch_steps / max(N, 1)
    guard_latched = bool(latch_fraction >= _LATCH_FRACTION)

    # === Overshoot test ===
    bandit_overshot = bool(rel_speed_at_BL_min > _OVERSHOOT_VELOCITY and
                           d_BL_min > 50.0)

    # === Pattern collection ===
    patterns = {
        "guard_latched": {
            "value": guard_latched,
            "evidence": f"Guard within {latch_radius:.0f}m of Bandit for "
                        f"{latch_fraction*100:.0f}% of run",
        },
        "bandit_overshot": {
            "value": bandit_overshot,
            "evidence": f"relative speed at d_BL_min was "
                        f"{rel_speed_at_BL_min:.2f} m/s",
        },
        "cbf_deflected_near_lady": {
            "value": cbf_near_BL_min,
            "evidence": f"CBF active in 5-second window around closest "
                        f"Bandit-Lady approach",
        },
        "saturation_heavy": {
            "value": bool(sat_fraction > _SATURATION_FRACTION),
            "evidence": f"control saturated at u_max for "
                        f"{sat_fraction*100:.0f}% of steps",
        },
        "rate_limited_heavy": {
            "value": bool(rate_fraction > _SATURATION_FRACTION),
            "evidence": f"control rate-limited at du_max for "
                        f"{rate_fraction*100:.0f}% of steps",
        },
        "cbf_active_significant": {
            "value": bool(cbf_fraction > _CBF_ACTIVE_FRACTION),
            "evidence": f"CBF active on {cbf_fraction*100:.0f}% of steps",
        },
    }

    # === Primary failure-mode classification ===
    if d_BL_min < _RENDEZVOUS_THRESHOLD and d_BG_min >= (params.d_min if params else 80.0):
        primary = "successful_rendezvous"
    elif guard_latched and d_BL_min > 100:
        primary = "latched_guard"
    elif bandit_overshot:
        primary = "overshoot"
    elif cbf_near_BL_min and d_BL_min > 50:
        primary = "cbf_deflection"
    elif patterns["saturation_heavy"]["value"] and d_BL_min > 100:
        primary = "saturation_limit"
    elif d_BG_min > (params.d_min if params else 80) + 50 and d_BL_min > 200:
        primary = "clean_avoidance"
    else:
        primary = "mixed"

    # === Recommendations (structured: knob, direction, magnitude) ===
    # Build a list of per-knob recommendations grounded in this run's metrics
    # and the actual values used (not module defaults), so an LLM can act on
    # them without estimating magnitudes itself.
    d_min_param = _get_param(params, "d_min")
    recommendations: list[dict] = []
    notes: list[str] = []

    # --- Rule 1: Overshoot — increase wL_vel by (v/1.0)^2 multiplier.
    # Use a slightly lower d_BL_min gate than the primary detector so a
    # successful-but-fast rendezvous still gets a "tighten settling" hint.
    if (rel_speed_at_BL_min > _REC_OVERSHOOT_VELOCITY and
            d_BL_min > _REC_KOZ_REACHED_THRESHOLD and
            d_BL_min < 500.0):
        wL_vel_used = _get_param(params, "wL_vel")
        multiplier = max(2.0, (rel_speed_at_BL_min / 1.0) ** 2)
        suggested = wL_vel_used * multiplier
        recommendations.append({
            "knob": "wL_vel",
            "direction": "increase",
            "current_default_or_used": wL_vel_used,
            "suggested_value": suggested,
            "magnitude": _classify_magnitude(multiplier),
            "reasoning": (
                f"closing speed {rel_speed_at_BL_min:.2f} m/s at d_BL_min — "
                f"raise wL_vel by ~{multiplier:.0f}x to penalize residual "
                f"approach velocity at Lady."
            ),
        })
        # Alternative knob: terminal_factor (settle harder at horizon end).
        term_used = _get_param(params, "terminal_factor")
        recommendations.append({
            "knob": "terminal_factor",
            "direction": "increase",
            "current_default_or_used": term_used,
            "suggested_value": term_used * 3.0,
            "magnitude": "moderate",
            "reasoning": (
                "alternative to wL_vel — increases weight on the final MPC "
                "step so the controller plans to come to rest at the goal."
            ),
        })

    # --- Rule 2: KOZ violation AND reached Lady — Bandit succeeded but unsafe.
    if d_BG_min < d_min_param and d_BL_min < _REC_KOZ_REACHED_THRESHOLD:
        buffer_used = _get_param(params, "buffer_extra")
        wKOZ_used = _get_param(params, "wKOZ")
        recommendations.append({
            "knob": "buffer_extra",
            "direction": "increase",
            "current_default_or_used": buffer_used,
            "suggested_value": buffer_used + 60.0,
            "magnitude": "moderate",
            "reasoning": (
                f"Bandit reached Lady (d_BL={d_BL_min:.1f}m) but violated "
                f"keep-out (d_BG={d_BG_min:.1f}m < {d_min_param:.0f}m). "
                f"Widen the activation buffer so KOZ engages earlier."
            ),
        })
        recommendations.append({
            "knob": "wKOZ",
            "direction": "increase",
            "current_default_or_used": wKOZ_used,
            "suggested_value": wKOZ_used * 10.0,
            "magnitude": "large",
            "reasoning": (
                "alternative — raise the keep-out penalty weight 10x so the "
                "MPC prefers a wider berth around Guard."
            ),
        })

    # --- Rule 3: KOZ violation, did NOT reach Lady — Bandit being deflected.
    elif d_BG_min < d_min_param and d_BL_min >= _REC_KOZ_REACHED_THRESHOLD:
        if cbf_fraction > _REC_CBF_ACTIVE_HIGH:
            # CBF is binding but failing — raise gains 3-10x.
            for knob in ("cbf_k0", "cbf_k1"):
                used = _get_param(params, knob)
                recommendations.append({
                    "knob": knob,
                    "direction": "increase",
                    "current_default_or_used": used,
                    "suggested_value": used * 5.0,
                    "magnitude": "moderate",
                    "reasoning": (
                        f"CBF active on {cbf_fraction*100:.0f}% of steps "
                        f"but d_BG_min={d_BG_min:.1f}m violated the keep-out. "
                        f"Raising {knob} (5x) tightens the safety filter."
                    ),
                })
        else:
            # CBF rarely activated — primary issue is wKOZ not binding.
            wKOZ_used = _get_param(params, "wKOZ")
            recommendations.append({
                "knob": "wKOZ",
                "direction": "increase",
                "current_default_or_used": wKOZ_used,
                "suggested_value": wKOZ_used * 50.0,
                "magnitude": "large",
                "reasoning": (
                    f"d_BG_min={d_BG_min:.1f}m violated keep-out but CBF "
                    f"fired only {cbf_fraction*100:.0f}% of the time — the "
                    f"predictive keep-out cost isn't binding. Raise wKOZ 50x."
                ),
            })

    # --- Rule 4: Failed to reach Lady, no overshoot, no KOZ violation.
    #   Likely underactuated tracking — boost wL_pos. Also consider T_sim.
    elif (d_BL_min > 100.0 and
          rel_speed_at_BL_min <= _REC_OVERSHOOT_VELOCITY and
          d_BG_min >= d_min_param):
        wL_pos_used = _get_param(params, "wL_pos")
        recommendations.append({
            "knob": "wL_pos",
            "direction": "increase",
            "current_default_or_used": wL_pos_used,
            "suggested_value": wL_pos_used * 8.0,
            "magnitude": "moderate",
            "reasoning": (
                f"d_BL_min={d_BL_min:.0f}m with no overshoot — Bandit isn't "
                f"reaching Lady. Boost wL_pos ~8x to pull harder on the goal."
            ),
        })
        T_sim_used = _get_param(params, "T_sim")
        if T_sim_used < 1500.0:
            recommendations.append({
                "knob": "T_sim",
                "direction": "increase",
                "current_default_or_used": T_sim_used,
                "suggested_value": min(T_sim_used * 2.0, 3000.0),
                "magnitude": "moderate",
                "reasoning": (
                    "alternative — Bandit may simply run out of time. "
                    "Double the simulation horizon."
                ),
            })

    # --- Saturation-heavy hint: too aggressive a tracker.
    if patterns["saturation_heavy"]["value"] and d_BL_min > 100.0:
        wL_pos_used = _get_param(params, "wL_pos")
        recommendations.append({
            "knob": "wL_pos",
            "direction": "decrease",
            "current_default_or_used": wL_pos_used,
            "suggested_value": wL_pos_used * 0.3,
            "magnitude": "moderate",
            "reasoning": (
                f"controller saturated at u_max on "
                f"{sat_fraction*100:.0f}% of steps yet d_BL_min={d_BL_min:.0f}m"
                f" — reduce wL_pos so the optimizer can plan smoother."
            ),
        })

    # --- Successful rendezvous: no recommendations to give.
    if primary == "successful_rendezvous":
        recommendations = []

    # --- Narrative notes that don't fit the structured form.
    if primary == "latched_guard":
        notes.append(
            "Guard latched onto Bandit — direct approach blocked. Consider "
            "a tactical waypoint with cross-track or anti-orbit geometry to "
            "break Guard's tracking (propose_tactic)."
        )
    if patterns["rate_limited_heavy"]["value"]:
        notes.append(
            "Controller hitting the rate limit a lot — consider raising du_max."
        )
    if hcw_mode["mode"] == "drift":
        notes.append(
            "Bandit-Lady relative motion has strong secular along-track "
            "drift. Consider an initial radial offset satisfying the "
            "energy-matching condition: dot_y_0 = -2 n x_0."
        )

    # === Build human-readable summary line ===
    verdict_text = {
        "successful_rendezvous": "SUCCESS: clean rendezvous",
        "latched_guard": "FAILURE: Guard latched onto Bandit",
        "overshoot": "FAILURE: Bandit flew past Lady too fast",
        "cbf_deflection": "FAILURE: safety filter blocked the rendezvous",
        "saturation_limit": "FAILURE: controller saturated, couldn't keep up",
        "clean_avoidance": "FAILURE: Bandit avoided Guard but didn't try Lady",
        "mixed": "MIXED: no single failure mode dominates",
    }[primary]
    summary = (
        f"{verdict_text}. d_BL_min={d_BL_min:.0f}m at t={t_BL_min:.0f}s "
        f"(approach from {bandit_approach_dir}); d_BG_min={d_BG_min:.0f}m "
        f"at t={t_BG_min:.0f}s (Guard {guard_dir_at_BG_min}); "
        f"score={score:.0f}."
    )

    return {
        "ok": True,
        "run_id": run_id,
        "summary": summary,
        "primary_failure_mode": primary,
        "metrics": {
            "d_BL_min": d_BL_min,
            "d_BG_min": d_BG_min,
            "score": float(score) if score is not None else None,
            "t_d_BL_min_s": t_BL_min,
            "t_d_BG_min_s": t_BG_min,
            "u_saturated_fraction": sat_fraction,
            "rate_limited_fraction": rate_fraction,
            "cbf_active_fraction": cbf_fraction,
            "cbf_active_count": cbf_count,
            "total_delta_v_mps": total_dv,
            "n_steps": int(N),
        },
        "geometry": {
            "approach_direction_at_d_BL_min": n_BL.tolist(),
            "approach_label_at_d_BL_min": bandit_approach_dir,
            "guard_direction_at_d_BG_min": n_BG.tolist(),
            "guard_label_at_d_BG_min": guard_dir_at_BG_min,
            "relative_speed_at_d_BL_min_mps": rel_speed_at_BL_min,
            "BL_separation_when_BG_min_m": float(np.linalg.norm(
                X_L[:3, k_BG_min] - X_B[:3, k_BG_min])),
        },
        "patterns": patterns,
        "hcw_mode": hcw_mode,
        "recommendations": recommendations,
        "notes": notes,
    }
