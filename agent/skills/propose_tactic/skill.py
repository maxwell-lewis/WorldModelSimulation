"""
propose_tactic — generate a ranked list of tactical maneuver plans (with
concrete waypoints) for Bandit, given current state and Guard policy class.

Each tactic encodes a piece of orbital mechanics or game-theoretic prior.
The ranking depends on (a) how well the tactic plays against the named
Guard class and (b) how well it suits the current geometry.

This is the most domain-knowledge-dense of the skills.  It's intentionally
written to be opinionated: the numbers below were derived from the LBG
game's specific scales (d_min=80m, u_max=0.03 m/s², Hp=60 steps, T_sim=15min).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np


# Mean motion at 400km LEO (used for the energy-matching tactic):
_N_ORBIT = 1.13e-3  # rad/s


# Base-rate suitability of each tactic vs each Guard class.
# Values in [0, 1]; higher = better fit on average for that class.
_BASE_SUITABILITY = {
    "direct_approach":      {"pd": 0.55, "lqdg": 0.10, "lqdg_defender": 0.05, "lqdg_hybrid": 0.05, "hj_reachability": 0.10, "unknown": 0.30},
    "cross_track_flank":    {"pd": 0.80, "lqdg": 0.50, "lqdg_defender": 0.55, "lqdg_hybrid": 0.55, "hj_reachability": 0.50, "unknown": 0.65},
    "anti_orbit_dive":      {"pd": 0.50, "lqdg": 0.75, "lqdg_defender": 0.45, "lqdg_hybrid": 0.40, "hj_reachability": 0.75, "unknown": 0.60},
    "energy_match_drift":   {"pd": 0.30, "lqdg": 0.55, "lqdg_defender": 0.35, "lqdg_hybrid": 0.30, "hj_reachability": 0.55, "unknown": 0.40},
    "burn_and_coast":       {"pd": 0.45, "lqdg": 0.50, "lqdg_defender": 0.50, "lqdg_hybrid": 0.75, "hj_reachability": 0.50, "unknown": 0.45},
}


def _interposition_score(rB, rL, rG):
    seg = rL - rB
    seg_len = float(np.linalg.norm(seg))
    if seg_len < 1e-9:
        return 0.0, 0.0
    seg_hat = seg / seg_len
    rGB = rG - rB
    along = float(rGB @ seg_hat) / seg_len
    if along < 0 or along > 1:
        return along, 0.0
    proj = rB + along * seg
    perp = float(np.linalg.norm(rG - proj))
    central = 1.0 - 2.0 * abs(along - 0.5)
    lateral_factor = max(0.0, 1.0 - perp / max(seg_len * 0.5, 1.0))
    return along, float(central * lateral_factor)


def _cross_track_offset_sign(rB, rG):
    """Pick +z or -z such that we move AWAY from Guard's z-component."""
    return -1.0 if rG[2] > rB[2] else 1.0


def _build_tactics(rB, rL, rG, vB, vL, vG, d_min: float):
    """
    Build the full list of candidate tactics with current-geometry waypoints
    and parameter overrides.  Each tactic returns a dict with name, rationale,
    waypoints, wp_radius, param_overrides.
    """
    BL = rL - rB
    BG = rG - rB
    d_BL = float(np.linalg.norm(BL))
    d_BG = float(np.linalg.norm(BG))
    along_frac, interp_score = _interposition_score(rB, rL, rG)

    tactics = []

    # ---- 1. Direct approach ----
    tactics.append({
        "name": "direct_approach",
        "rationale": (
            "Track Lady directly, no waypoints. Best when Guard isn't "
            "interposing (interposition_score < 0.25) or is far away."
        ),
        "waypoints": [],
        "wp_radius": 10.0,
        "param_overrides": {},
    })

    # ---- 2. Cross-track flank ----
    z_sign = _cross_track_offset_sign(rB, rG)
    dz = z_sign * 200.0   # 200 m out-of-plane on the safe side
    tactics.append({
        "name": "cross_track_flank",
        "rationale": (
            f"Insert a waypoint at Lady + (0, 0, {dz:+.0f})m to climb "
            f"out-of-plane (Guard at z={rG[2]:.0f}; we go {z_sign:+.0f}). "
            "Forces Guard to rotate his interposition out of plane; PD "
            "Guard tends to lag in cross-track because his initial v_z "
            "is small."
        ),
        "waypoints": [[0.0, 0.0, dz]],
        "wp_radius": 25.0,
        "param_overrides": {"wL_pos": 50.0},
    })

    # ---- 3. Anti-orbit dive ----
    # HCW elliptical free-flight: a +radial offset with the right
    # along-track offset makes Bandit naturally orbit "around" Lady.
    # Pick Δr = +100, Δy = -400 (trailing position, high orbit).
    tactics.append({
        "name": "anti_orbit_dive",
        "rationale": (
            "Set a waypoint trailing Lady (-y) and slightly higher (+x). "
            "From there, free HCW ellipse carries Bandit forward and down "
            "toward Lady without sustained thrust — exploits orbital "
            "mechanics that Guard's policies don't model. Particularly "
            "effective against LQDG which expects continuous thrust signatures."
        ),
        "waypoints": [[100.0, -400.0, 0.0], [0.0, 0.0, 0.0]],
        "wp_radius": 30.0,
        "param_overrides": {"wL_pos": 20.0, "wU": 1e-4},
    })

    # ---- 4. Energy-match drift ----
    # Pick a small radial offset whose along-track offset is energy-matched.
    # If we set offset (dx, dy, 0), we want dot_y to satisfy dot_y = -2 n dx
    # for a free orbit. We can't control velocity at a waypoint, but we
    # can pick (dx, dy) so an honest free-flight from there reaches Lady.
    # Heuristic: small dx (50m), dy chosen so tangent of the ellipse points at Lady.
    dx = 50.0
    dy = -2.0 * _N_ORBIT * dx * 200.0   # drift over 200s ≈ small
    tactics.append({
        "name": "energy_match_drift",
        "rationale": (
            f"Position waypoint at Lady + ({dx:+.0f}, {dy:+.0f}, 0)m: a "
            f"radial offset with along-track velocity that satisfies the "
            f"HCW energy-matching condition dot_y_0 = -2n*x_0. From there "
            "Bandit drifts on a closed ellipse rather than a secular drift, "
            "minimizing thrust signature. Best vs LQDG (fewer policy-feedback "
            "triggers) but slower than active approaches."
        ),
        "waypoints": [[dx, dy, 0.0], [0.0, 0.0, 0.0]],
        "wp_radius": 25.0,
        "param_overrides": {"wU": 5e-4, "wL_pos": 15.0},
    })

    # ---- 5. Burn and coast ----
    # Aggressive overshoot waypoint at 2x Lady's position, then snap to Lady.
    overshoot = [float(BL[0] * 1.5), float(BL[1] * 1.5), 0.0]   # 50% past Lady on the line
    tactics.append({
        "name": "burn_and_coast",
        "rationale": (
            "Set a waypoint 50% past Lady on the Bandit-Lady line. Bandit's "
            "MPC saturates thrust toward this aggressive target. Once Bandit "
            "passes Lady (waypoint switches), inertia carries through. "
            "Designed to outpace LQDG's linear feedback before it settles "
            "into its optimal regime."
        ),
        "waypoints": [overshoot, [0.0, 0.0, 0.0]],
        "wp_radius": 50.0,
        "param_overrides": {"wL_pos": 80.0, "du_max": 0.03},  # slightly higher rate
    })

    return tactics, d_BL, d_BG, interp_score


def _adjust_suitability(name: str, base: float,
                         d_BL: float, d_BG: float, interp_score: float,
                         guard_policy: str) -> tuple[float, str]:
    """
    Modify base suitability based on current geometry.  Returns (score, reason).
    """
    score = base
    notes = []

    # Direct approach is great when Guard isn't in the way:
    if name == "direct_approach":
        if interp_score < 0.25:
            score += 0.30
            notes.append("Guard not interposing — direct path is open.")
        elif interp_score > 0.5:
            score -= 0.30
            notes.append("Guard strongly interposing — direct fails.")

    # Cross-track flank wants Guard in-plane and Lady not too far:
    if name == "cross_track_flank":
        # Check whether Guard is mostly in-plane (small |z|)
        # Approximation: if interposition is high, this tactic helps.
        if interp_score > 0.4:
            score += 0.15
            notes.append("Guard interposing in-plane — cross-track breaks it.")

    # Anti-orbit dive needs enough range to set up an ellipse (>500m):
    if name == "anti_orbit_dive":
        if d_BL > 500:
            score += 0.10
            notes.append(f"Long range (d_BL={d_BL:.0f}m) suits HCW ellipse.")
        elif d_BL < 200:
            score -= 0.30
            notes.append(f"Short range (d_BL={d_BL:.0f}m); ellipse won't develop.")

    # Energy-match is for cases where Bandit has time:
    if name == "energy_match_drift":
        if guard_policy == "lqdg" and d_BG > d_min_default():
            score += 0.10
            notes.append("Low-thrust profile against LQDG.")

    # Burn-and-coast needs not to be already close (otherwise overshoot is bad):
    if name == "burn_and_coast":
        if d_BL < 200:
            score -= 0.20
            notes.append(f"Short range (d_BL={d_BL:.0f}m); overshoot risks flyby.")
        if guard_policy == "lqdg_hybrid":
            score += 0.10
            notes.append("Hybrid Guard's mode-switch lag is exploitable by sudden moves.")

    return max(0.0, min(1.0, score)), "; ".join(notes) if notes else "geometry-neutral"


def d_min_default() -> float:
    """Return the default Guard keep-out radius (metres)."""
    return 80.0


def run(bandit_state: list, lady_state: list, guard_state: list,
        guard_policy: str, n_tactics: int = 3, d_min: float = 80.0,
        **_ignored) -> dict:
    """Propose up to ``n_tactics`` candidate tactics (waypoints + parameter overrides) for the given guard policy."""
    if guard_policy not in ("pd", "lqdg", "lqdg_defender", "lqdg_hybrid", "hj_reachability", "unknown"):
        return {"ok": False, "error": f"Unknown guard_policy: {guard_policy!r}"}
    n_tactics = max(1, min(5, int(n_tactics)))

    xB = np.array(bandit_state, dtype=float)
    xL = np.array(lady_state, dtype=float)
    xG = np.array(guard_state, dtype=float)
    rB, vB = xB[:3], xB[3:]
    rL, vL = xL[:3], xL[3:]
    rG, vG = xG[:3], xG[3:]

    tactics, d_BL, d_BG, interp_score = _build_tactics(
        rB, rL, rG, vB, vL, vG, d_min)

    # Compute suitability per tactic given guard_policy and geometry:
    ranked = []
    for t in tactics:
        base = _BASE_SUITABILITY[t["name"]][guard_policy]
        score, geom_note = _adjust_suitability(
            t["name"], base, d_BL, d_BG, interp_score, guard_policy)
        t = {**t,
             "suitability_score": round(score, 3),
             "rationale": t["rationale"] + f"  [Geometry: {geom_note}]"}
        ranked.append(t)

    # Sort by suitability descending
    ranked.sort(key=lambda t: -t["suitability_score"])
    top = ranked[:n_tactics]

    summary = "Top tactics: " + " > ".join(
        f"{t['name']}({t['suitability_score']:.2f})" for t in top
    )

    return {
        "ok": True,
        "guard_policy": guard_policy,
        "geometry_summary": {
            "d_BL": d_BL,
            "d_BG": d_BG,
            "interposition_score": interp_score,
        },
        "tactics": top,
        "all_ranked": [{"name": t["name"], "score": t["suitability_score"]}
                       for t in ranked],
        "summary": summary,
    }
