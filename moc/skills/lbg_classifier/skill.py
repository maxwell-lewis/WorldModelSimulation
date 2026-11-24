"""scenario_classify skill -- heuristic LBG-regime classifier."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np


def _interposition_score(rB: np.ndarray, rL: np.ndarray, rG: np.ndarray) -> float:
    """
    Return a value in [0, 1] indicating how 'between' Guard is on the
    Bandit->Lady line. 1.0 = Guard projects onto the segment near the midpoint
    AND is laterally close to it. 0 = Guard is nowhere near the line.
    """
    seg = rL - rB
    seg_len = float(np.linalg.norm(seg))
    if seg_len < 1e-9:
        return 0.0
    seg_hat = seg / seg_len
    rGB = rG - rB
    # Projection along segment, normalized to [0,1] if Guard projects inside it
    t = float(rGB @ seg_hat) / seg_len
    if t < 0 or t > 1:
        return 0.0   # Guard not in the segment span
    # Lateral distance from segment
    proj_pt = rB + t * seg
    lateral = float(np.linalg.norm(rG - proj_pt))
    # Score: max when t≈0.5 and lateral is small relative to seg length
    central = 1.0 - 2.0 * abs(t - 0.5)            # 1 at midpoint, 0 at endpoints
    lateral_factor = max(0.0, 1.0 - lateral / max(seg_len * 0.5, 1.0))
    return central * lateral_factor


def run(
    bandit_state: list,
    lady_state: list,
    guard_state: list,
    d_min: float = 80.0,
    **_ignored,
) -> dict:
    """Classify the LBG scenario (guard intent, difficulty band) from the three 6-state vectors."""
    xB = np.array(bandit_state, dtype=float)
    xL = np.array(lady_state, dtype=float)
    xG = np.array(guard_state, dtype=float)

    rB, vB = xB[:3], xB[3:]
    rL, vL = xL[:3], xL[3:]
    rG, vG = xG[:3], xG[3:]

    d_BL = float(np.linalg.norm(rB - rL))
    d_BG = float(np.linalg.norm(rB - rG))
    d_LG = float(np.linalg.norm(rL - rG))

    # Closing rate toward Lady (+ = closing, - = opening)
    if d_BL > 1e-6:
        n_BL = (rL - rB) / d_BL
        closing_BL = float(n_BL @ (vL - vB))   # negative if Bandit catching up
        bandit_to_lady_speed = -closing_BL     # +ve if Bandit closing
    else:
        bandit_to_lady_speed = 0.0

    # Guard closing on Bandit?
    if d_BG > 1e-6:
        n_BG = (rB - rG) / d_BG
        bandit_opening_from_guard = float(n_BG @ (vB - vG))  # +ve if separating
    else:
        bandit_opening_from_guard = 0.0

    # Lady speed (in LVLH). Free drift would be small; impulses give big speed.
    lady_speed = float(np.linalg.norm(vL))

    # Geometry: is Guard interposing?
    interp = _interposition_score(rB, rL, rG)

    # --- Decide regime ---
    notes = []

    # 1. Bandit at risk: Guard close AND closing
    if d_BG < d_min + 30 and bandit_opening_from_guard < 0.05:
        regime = "bandit_at_risk"
        confidence = min(1.0, (d_min + 30 - d_BG) / 30.0)
        reasoning = (
            f"Bandit is {d_BG:.0f}m from Guard (keep-out {d_min:.0f}m), "
            f"and Bandit's outward rate is only {bandit_opening_from_guard:+.3f} m/s. "
            "Emergency clearance recommended."
        )
        overrides = {
            "wKOZ": 1e10,
            "wL_pos": 5.0,
            "use_CBF": True,
            "comment": "Suspend pursuit; clear Guard; cbf_k0 and cbf_k1 should stay aggressive."
        }
        return _bundle(regime, confidence, reasoning, overrides, locals())

    # 2. Rendezvous window: Bandit very close to Lady, low rate
    if d_BL < 50 and abs(bandit_to_lady_speed) < 1.5:
        regime = "rendezvous_window"
        confidence = 1.0 - d_BL / 50.0
        reasoning = (
            f"Bandit {d_BL:.0f}m from Lady with closing rate "
            f"{bandit_to_lady_speed:+.2f} m/s — final-approach geometry."
        )
        overrides = {
            "wL_pos": 100.0,
            "wL_vel": 30.0,
            "wU": 1e-3,
            "comment": "Tight tracking; high effort weight to soften final approach."
        }
        return _bundle(regime, confidence, reasoning, overrides, locals())

    # 3. Guard interposing
    if interp > 0.4 and d_BG < d_BL + 100:
        regime = "guard_interposing"
        confidence = interp
        reasoning = (
            f"Interposition score {interp:.2f}; Guard projects onto Bandit→Lady "
            f"segment. d_BL={d_BL:.0f}m, d_BG={d_BG:.0f}m."
        )
        overrides = {
            "wKOZ": 1e9,
            "wL_pos": 50.0,
            "comment": "Increase keep-out penalty; consider lateral approach via "
                       "out-of-plane (cross-track) motion."
        }
        return _bundle(regime, confidence, reasoning, overrides, locals())

    # 4. Lady evading
    if lady_speed > 0.5:
        regime = "lady_evading"
        confidence = min(1.0, lady_speed / 2.0)
        reasoning = (
            f"Lady moving at {lady_speed:.2f} m/s in LVLH — well above passive-drift "
            "expectations. Likely firing impulses."
        )
        overrides = {
            "wL_pos": 50.0,
            "wL_vel": 15.0,
            "comment": "Lead the target — increase velocity-tracking weight to "
                       "anticipate Lady's drift."
        }
        return _bundle(regime, confidence, reasoning, overrides, locals())

    # 5. Stalemate: far from Lady, Guard interposed, slow geometry
    if d_BL > 500 and interp > 0.2 and bandit_to_lady_speed < 0.5:
        regime = "stalemate"
        confidence = min(1.0, interp + 0.3)
        reasoning = (
            f"Long range to Lady ({d_BL:.0f}m), partial interposition, slow closing rate. "
            "Consider repositioning via free-drift orbit mechanics."
        )
        overrides = {
            "wL_pos": 10.0,
            "wU": 1e-4,
            "comment": "Reduce tracking aggressiveness; let HCW geometry do work."
        }
        return _bundle(regime, confidence, reasoning, overrides, locals())

    # 6. Default: stable pursuit
    regime = "stable_pursuit"
    confidence = 0.6
    reasoning = (
        f"Standard pursuit: d_BL={d_BL:.0f}m, d_BG={d_BG:.0f}m, "
        f"closing rate {bandit_to_lady_speed:+.2f} m/s, interposition {interp:.2f}. "
        "No special regime indicated."
    )
    overrides = {
        "comment": "Default config (wL_pos=30, wKOZ=1e8) should work."
    }
    return _bundle(regime, confidence, reasoning, overrides, locals())


def _bundle(regime, confidence, reasoning, overrides, lcls):
    """Bundle the result with the geometry signals."""
    return {
        "regime": regime,
        "confidence": float(confidence),
        "reasoning": reasoning,
        "suggested_overrides": overrides,
        "geometry": {
            "d_BL": lcls["d_BL"],
            "d_BG": lcls["d_BG"],
            "d_LG": lcls["d_LG"],
            "bandit_to_lady_speed": lcls["bandit_to_lady_speed"],
            "bandit_opening_from_guard": lcls["bandit_opening_from_guard"],
            "lady_speed": lcls["lady_speed"],
            "interposition_score": lcls["interp"],
        },
    }


if __name__ == "__main__":
    cases = [
        ("Initial setup",
         [0, 0, 0, 0, 0, 0],
         [800, 200, -50, 0, 0, 0],
         [-500, -200, 100, 0, 0, 0]),
        ("Bandit at risk",
         [85, 0, 0, -0.3, 0, 0],
         [800, 200, -50, 0, 0, 0],
         [0, 0, 0, 0, 0, 0]),
        ("Guard interposing",
         [0, 0, 0, 0, 0, 0],
         [1000, 0, 0, 0, 0, 0],
         [500, 30, 0, 0, 0, 0]),
        ("Rendezvous window",
         [780, 195, -48, 0.1, 0.05, 0.0],
         [800, 200, -50, 0, 0, 0],
         [-500, -200, 100, 0, 0, 0]),
        ("Lady evading",
         [0, 0, 0, 0, 0, 0],
         [800, 200, -50, 1.5, 0.5, 0.0],
         [-500, -200, 100, 0, 0, 0]),
    ]
    for name, B, L, G in cases:
        out = run(B, L, G)
        print(f"\n=== {name} ===")
        print(f"  regime: {out['regime']}  (confidence {out['confidence']:.2f})")
        print(f"  reasoning: {out['reasoning']}")
        print(f"  d_BL={out['geometry']['d_BL']:.0f}m, d_BG={out['geometry']['d_BG']:.0f}m, "
              f"interp={out['geometry']['interposition_score']:.2f}")
        print(f"  overrides: {out['suggested_overrides']}")
