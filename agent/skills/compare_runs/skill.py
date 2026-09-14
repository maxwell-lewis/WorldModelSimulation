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
    """Load a cached simulation run by ``run_id`` and return its comparison-ready metric summary."""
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

    # === Recommendations ===
    recommendations = []
    if primary == "latched_guard":
        recommendations.append(
            "Guard stuck close to Bandit. Direct approach blocked. "
            "Try a tactical waypoint that uses cross-track or anti-orbit "
            "geometry to break Guard's tracking. Suggest: propose_tactic "
            "with the current state."
        )
    if primary == "overshoot":
        recommendations.append(
            "Bandit flew past Lady at high relative speed. Increase "
            "wL_vel (velocity-tracking weight) or set a rendezvous-mode "
            "waypoint near Lady to settle."
        )
    if primary == "cbf_deflection":
        recommendations.append(
            "CBF safety filter intervened during the rendezvous attempt. "
            "Either approach Lady from a direction that avoids Guard's "
            "interpose corridor, or weaken CBF gains (cbf_k0, cbf_k1)."
        )
    if primary == "saturation_limit":
        recommendations.append(
            "Controller spent most of the run at thrust saturation. "
            "Reduce wL_pos (less aggressive tracking) or extend T_sim."
        )
    if primary == "clean_avoidance":
        recommendations.append(
            "Bandit played it safe and never attempted Lady. Reduce wKOZ "
            "or add a waypoint pointing toward Lady to encourage a try."
        )
    if patterns["rate_limited_heavy"]["value"]:
        recommendations.append(
            "Controller is hitting the rate limit a lot. Consider raising du_max."
        )
    if hcw_mode["mode"] == "drift":
        recommendations.append(
            "Bandit-Lady relative motion has a strong secular along-track "
            "drift. Consider an initial radial offset that satisfies "
            "the energy-matching condition: dot_y_0 = -2 n x_0."
        )

    if not recommendations:
        recommendations.append(
            "No specific issue detected. Try parameter sweep or alternate "
            "tactics from propose_tactic."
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
    }
