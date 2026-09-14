"""Relative-degree-2 Exponential Control Barrier Function (ECBF) safety
filter — the paper's safety layer, keeping the Bandit outside a keep-out
sphere around the Guard.

Barrier: h(x) = ‖r‖² − R_ko², with r = r_B − r_G (relative degree 2 in the
Bandit's acceleration). The ECBF condition

    ḧ + k1·ḣ + k0·h ≥ 0

is a single halfspace constraint linear in u_B:

    ḧ = 2(‖ṙ‖² + r·(Δa_HCW + u_B − u_G))

We take û_G = 0 and absorb the worst case ‖u_G‖ ≤ u_clip into a margin term
(2‖r‖·u_clip subtracted from the budget). Filtering = analytic projection of
the commanded u_B onto the halfspace {u : 2 rᵀu ≥ b}, then per-axis box clip
(the box clip can re-violate slightly; acceptable for a soft-real-time
filter and reported via the trigger count).
"""
from __future__ import annotations

import numpy as np

MU = 3.986004418e14
R_E = 6378e3


def hcw_accel(x: np.ndarray, n: float) -> np.ndarray:
    """Continuous HCW acceleration for a 6-state (no control)."""
    rx, ry, rz, vx, vy, vz = x
    return np.array([
        3 * n * n * rx + 2 * n * vy,
        -2 * n * vx,
        -n * n * rz,
    ])


class EcbfFilter:
    def __init__(self, r_keepout: float, u_max: float = 0.05,
                 k0: float = 2.5e-3, k1: float = 0.1,
                 altitude_km: float = 400.0, guard_u_clip: float = 0.0):
        # Gains from double poles at 0.05 s⁻¹ (k0 = p², k1 = 2p): far from
        # the barrier the k0·h term dominates the closing-rate term, so the
        # constraint only binds on genuine approach to the keep-out. The
        # worst-case guard-thrust margin defaults OFF (û_G = 0) — with it,
        # the filter binds a kilometer out and dictates the trajectory.
        self.r_ko = r_keepout
        self.u_max = u_max
        self.k0 = k0
        self.k1 = k1
        self.guard_u_clip = guard_u_clip
        r0 = R_E + altitude_km * 1000.0
        self.n = float(np.sqrt(MU / r0**3))
        self.triggers = 0

    def filter(self, u_cmd, x_b, x_g) -> np.ndarray:
        """Project the commanded Bandit acceleration onto the ECBF halfspace."""
        if self.r_ko <= 0.0:
            return np.asarray(u_cmd, dtype=float)
        x_b = np.asarray(x_b, dtype=float)
        x_g = np.asarray(x_g, dtype=float)
        r = x_b[:3] - x_g[:3]
        v = x_b[3:] - x_g[3:]
        d = float(np.linalg.norm(r))
        h = d * d - self.r_ko * self.r_ko
        hdot = 2.0 * float(r @ v)
        da = hcw_accel(x_b, self.n) - hcw_accel(x_g, self.n)
        # ḧ = 2(‖v‖² + r·(Δa + u_B − u_G)); condition ḧ + k1 ḣ + k0 h ≥ 0
        # → 2 rᵀ u_B ≥ b, with worst-case guard thrust as extra margin.
        margin = 2.0 * d * self.guard_u_clip
        b = (
            -2.0 * float(v @ v)
            - 2.0 * float(r @ da)
            - self.k1 * hdot
            - self.k0 * h
            + margin
        )
        a = 2.0 * r
        u = np.asarray(u_cmd, dtype=float)
        slack = float(a @ u) - b
        if slack < 0.0:
            # Minimal-norm correction onto the halfspace boundary.
            self.triggers += 1
            u = u - slack * a / float(a @ a)
        return np.clip(u, -self.u_max, self.u_max)
