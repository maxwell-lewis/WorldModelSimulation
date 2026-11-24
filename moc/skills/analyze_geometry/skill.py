"""
analyze_geometry — instantaneous geometric analysis of LBG state.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np


_AXES = [("radial", 0), ("along-track", 1), ("cross-track", 2)]


def _dominant_axis_label(v: np.ndarray) -> str:
    if np.linalg.norm(v) < 1e-9:
        return "indeterminate"
    i = int(np.argmax(np.abs(v)))
    sign = "+" if v[i] > 0 else "-"
    return f"{_AXES[i][0]} ({sign})"


def _interposition_metrics(rB, rL, rG):
    """
    Project Guard's offset from Bandit onto the B→L unit vector.
    Returns (along_fraction, perp_distance, score).
    score = central * lateral_factor, both in [0,1].
    """
    seg = rL - rB
    seg_len = float(np.linalg.norm(seg))
    if seg_len < 1e-9:
        return 0.0, float(np.linalg.norm(rG - rB)), 0.0
    seg_hat = seg / seg_len
    rGB = rG - rB
    along = float(rGB @ seg_hat) / seg_len   # 0=at Bandit, 1=at Lady
    proj = rB + along * seg
    perp = float(np.linalg.norm(rG - proj))
    if along < 0 or along > 1:
        return along, perp, 0.0
    central = 1.0 - 2.0 * abs(along - 0.5)              # 1 at midpoint
    lateral_factor = max(0.0, 1.0 - perp / max(seg_len * 0.5, 1.0))
    return along, perp, float(central * lateral_factor)


def _clear_corridor_scores(rB: np.ndarray, rG: np.ndarray, d_min: float) -> dict:
    """
    For each LVLH axis, estimate how 'clear' that axis is for an
    approach maneuver.  A corridor is 'clear' if Guard is well off-axis
    at the current position.
    """
    BG = rG - rB
    bg_norm = max(float(np.linalg.norm(BG)), 1e-9)
    out = {}
    for label, idx in _AXES:
        # The axis-component of Guard relative to Bandit:
        on_axis = abs(BG[idx])                          # how far Guard is along this axis
        off_axis = float(np.linalg.norm(np.delete(BG, idx)))
        # Clear if Guard is far OFF this axis (we're moving along it
        # without Guard in the way) AND Guard is not also close along it.
        # Score: high when off_axis >> d_min, low when on_axis is small
        # (Guard right in front).
        clearance = off_axis / max(d_min, 1.0)
        proximity_along = max(d_min - on_axis, 0.0) / max(d_min, 1.0)
        score = max(0.0, min(1.0, clearance - proximity_along))
        out[label] = round(score, 3)
    return out


def _energy_match_check(x_B: np.ndarray, x_L: np.ndarray,
                        n_orbit: float = 1.13e-3) -> dict:
    """
    Energy-matching condition:
        If dot_y_0 - dot_y_L = -2 n (x_0 - x_L) then no secular drift.
    Returns the residual; small magnitude = energy-matched.
    """
    dx = x_B[0] - x_L[0]            # radial offset
    dvy = x_B[4] - x_L[4]           # along-track velocity diff
    expected = -2 * n_orbit * dx
    residual = dvy - expected
    return {
        "radial_offset_m": float(dx),
        "rel_along_track_velocity_mps": float(dvy),
        "energy_matched_velocity_mps": float(expected),
        "residual_mps": float(residual),
        "energy_matched": bool(abs(residual) < 0.01),
    }


def run(bandit_state: list, lady_state: list, guard_state: list,
        d_min: float = 80.0, **_ignored) -> dict:
    """Compute LBG geometry diagnostics (ranges, interposition, keep-out margins) from the three 6-state vectors."""
    xB = np.array(bandit_state, dtype=float)
    xL = np.array(lady_state, dtype=float)
    xG = np.array(guard_state, dtype=float)
    rB, vB = xB[:3], xB[3:]
    rL, vL = xL[:3], xL[3:]
    rG, vG = xG[:3], xG[3:]

    BL = rL - rB
    BG = rG - rB
    LG = rG - rL
    d_BL = float(np.linalg.norm(BL))
    d_BG = float(np.linalg.norm(BG))
    d_LG = float(np.linalg.norm(LG))

    # Lady bearing from Bandit
    if d_BL > 1e-9:
        n_BL = BL / d_BL
        lady_bearing = _dominant_axis_label(n_BL)
        bandit_closing_lady = float(n_BL @ (vB - vL))    # +ve if approaching
    else:
        n_BL = np.zeros(3); lady_bearing = "coincident"; bandit_closing_lady = 0.0

    # Guard direction from Bandit
    if d_BG > 1e-9:
        n_BG = BG / d_BG
        guard_bearing = _dominant_axis_label(n_BG)
        guard_closing_bandit = float(n_BG @ (vG - vB))    # +ve if Guard approaching
    else:
        n_BG = np.zeros(3); guard_bearing = "coincident"; guard_closing_bandit = 0.0

    # Time-to-intercept estimate (very naive)
    if guard_closing_bandit > 1e-3:
        t_intercept = (d_BG - d_min) / guard_closing_bandit
    else:
        t_intercept = float("inf")

    along_frac, perp_dist, interp_score = _interposition_metrics(rB, rL, rG)
    corridors = _clear_corridor_scores(rB, rG, d_min)
    em = _energy_match_check(xB, xL)

    # Build a one-line summary
    if interp_score > 0.5:
        interp_text = f"Guard strongly interposing (score {interp_score:.2f})"
    elif interp_score > 0.25:
        interp_text = f"Guard partially interposing (score {interp_score:.2f})"
    else:
        interp_text = f"Guard not interposing (score {interp_score:.2f})"

    summary = (
        f"d_BL={d_BL:.0f}m (Lady to {lady_bearing}), "
        f"d_BG={d_BG:.0f}m (Guard to {guard_bearing}), "
        f"d_LG={d_LG:.0f}m. {interp_text}. "
        f"Bandit→Lady closing rate {bandit_closing_lady:+.2f} m/s; "
        f"Guard→Bandit closing rate {guard_closing_bandit:+.2f} m/s."
    )

    return {
        "ok": True,
        "summary": summary,
        "separations": {
            "d_BL": d_BL,
            "d_BG": d_BG,
            "d_LG": d_LG,
            "d_BL_radial": float(BL[0]),
            "d_BL_along": float(BL[1]),
            "d_BL_cross": float(BL[2]),
            "safety_margin_m": d_BG - d_min,
        },
        "bearings": {
            "lady_from_bandit_unit": n_BL.tolist(),
            "lady_from_bandit_axis": lady_bearing,
            "guard_from_bandit_unit": n_BG.tolist(),
            "guard_from_bandit_axis": guard_bearing,
        },
        "closing_rates": {
            "bandit_closing_lady_mps": bandit_closing_lady,
            "guard_closing_bandit_mps": guard_closing_bandit,
            "time_to_intercept_s": t_intercept if t_intercept != float("inf") else None,
        },
        "interposition": {
            "along_BL_fraction": along_frac,
            "perpendicular_distance_m": perp_dist,
            "score": interp_score,
        },
        "corridors": corridors,
        "energy_matching_BL": em,
    }
