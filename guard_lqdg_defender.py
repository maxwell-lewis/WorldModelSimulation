"""
LQDG-Defender Guard policy.

Lady-aware variant of the LQDG saddle-point game. Instead of playing on
z = x_B - x_G (Bandit relative to Guard), Guard plays on

    z = x_G - x_def,    x_def = alpha * x_B + (1 - alpha) * x_L

That is: Guard wants to be NEAR the "defender point" x_def, which sits
at fraction alpha along the Bandit→Lady line measured from Lady. With
alpha = 0.4 (default), the defender point is 40% of the way from Lady
toward Bandit, biased toward Lady. Bandit can drag the defender point
around by maneuvering — Guard then chases that dragged point — but the
anchor remains Lady-relative, so Guard naturally clusters near Lady
when Bandit is far away.

Math sketch
-----------
Defender-point dynamics (Lady is uncontrolled):
    x_def_{k+1} = alpha * (A_d x_B + B_d u_B) + (1 - alpha) * A_d x_L
                = A_d x_def + alpha * B_d u_B

Relative dynamics (z = x_G - x_def):
    z_{k+1} = A_d z + B_d u_G - alpha * B_d u_B

This has the OPPOSITE sign for u_G's coupling vs the standard LQDG
dynamics z_E_{k+1} = A_d z_E - B_d u_G + B_d u_B (where z_E = x_B - x_G).
A change of variable z_E = -z, u_B' = alpha * u_B reduces our problem
to the existing solver's form, so we reuse `solve_lqdg_riccati`. The
returned K_G needs the opposite sign to give a stabilizing feedback in
the new coordinates, which we handle by storing -K_G internally so the
`u = -self.K_G @ z` formula matches the existing LQDGGuard convention.
"""

from __future__ import annotations
import numpy as np

from .dynamics import hcw_discretized
from .guard_policy import GuardPolicy, register_guard_policy
from .guard_lqdg import solve_lqdg_riccati


@register_guard_policy
class LQDGDefenderGuard(GuardPolicy):
    """Lady-aware LQDG defender; tracks a point on the Bandit-Lady line."""
    name = "lqdg_defender"

    def __init__(
        self,
        q_pos: float = 1.0,
        q_vel: float = 100.0,
        rG_diag: float = 1.0e8,
        rB_diag: float = 1.0e8,
        gamma: float = 3.0,
        alpha: float = 0.4,
        n_mean_motion: float | None = None,
        dt: float = 0.2,
        altitude_km: float = 400.0,
        u_clip: float = 0.05,
        gamma_max: float = 100.0,
    ):
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")

        if n_mean_motion is None:
            mu = 3.986004418e14
            R_E = 6378e3
            r0 = R_E + altitude_km * 1000.0
            n_mean_motion = float(np.sqrt(mu / r0**3))
        self.n = float(n_mean_motion)
        self.dt = float(dt)
        self.u_clip = float(u_clip)
        self.alpha = float(alpha)

        Q = np.diag([q_pos]*3 + [q_vel]*3)
        R_G = rG_diag * np.eye(3)
        R_B = rB_diag * np.eye(3)

        A_d, B_d = hcw_discretized(self.n, self.dt)
        self.A_d = A_d
        self.B_d = B_d

        gamma_used = gamma
        ok = False
        for _ in range(20):
            P, K_G_raw, K_B_raw, ok = solve_lqdg_riccati(
                A_d, B_d, Q, R_G, R_B, gamma_used)
            if ok:
                break
            gamma_used = min(gamma_used * 1.5, gamma_max)
            if gamma_used >= gamma_max:
                P, K_G_raw, K_B_raw, ok = solve_lqdg_riccati(
                    A_d, B_d, Q, R_G, R_B, gamma_used)
                break
        if not ok:
            raise RuntimeError(
                f"LQDGDefender Riccati did not converge even at gamma={gamma_used}. "
                "Try increasing rG_diag or rB_diag, or decreasing q_pos."
            )

        self.P = P
        # Store negated gain so the public formula `u = -self.K_G @ z`
        # produces the stabilizing feedback for our flipped dynamics:
        self.K_G = -K_G_raw
        self.K_B = K_B_raw
        self.gamma_used = gamma_used
        self.gamma_requested = gamma
        self.q_pos = q_pos
        self.q_vel = q_vel
        self.rG_diag = rG_diag
        self.rB_diag = rB_diag

    # --- GuardPolicy interface ---

    def _defender_point(self, x_B: np.ndarray, x_L: np.ndarray) -> np.ndarray:
        """Full 6-vector defender state x_def = alpha*x_B + (1-alpha)*x_L."""
        return self.alpha * x_B + (1.0 - self.alpha) * x_L

    def _compute_u_G(self, x_B: np.ndarray, x_L: np.ndarray,
                      x_G: np.ndarray) -> np.ndarray:
        x_def = self._defender_point(x_B, x_L)
        z = x_G - x_def
        u = -self.K_G @ z
        return np.clip(u, -self.u_clip, self.u_clip)

    def compute_acceleration(self, x_B, x_L, x_G, t):
        return self._compute_u_G(x_B, x_L, x_G)

    def predict_horizon(self, x_B, x_L, x_G, A_d, B_d, Hp):
        """
        Roll Guard's policy forward Hp steps. Bandit is FROZEN at its
        current state (matching LQDG/PD prediction conventions); Lady
        drifts freely under HCW; Guard follows the defender feedback.
        """
        XL_pred = np.zeros((6, Hp))
        xl = x_L.copy()
        for ii in range(Hp):
            xl = A_d @ xl
            XL_pred[:, ii] = xl

        XG_pred = np.zeros((6, Hp))
        xg = x_G.copy()
        x_B_frozen = x_B.copy()
        for ii in range(Hp):
            x_def = self.alpha * x_B_frozen + (1.0 - self.alpha) * XL_pred[:, ii]
            z = xg - x_def
            u = -self.K_G @ z
            u = np.clip(u, -self.u_clip, self.u_clip)
            xg = A_d @ xg + B_d @ u
            XG_pred[:, ii] = xg
        return XG_pred

    def describe(self):
        return {
            "name": self.name,
            "alpha": self.alpha,
            "q_pos": self.q_pos,
            "q_vel": self.q_vel,
            "rG_diag": self.rG_diag,
            "rB_diag": self.rB_diag,
            "gamma_requested": self.gamma_requested,
            "gamma_used": self.gamma_used,
            "u_clip": self.u_clip,
            "K_G_norm": float(np.linalg.norm(self.K_G)),
            "P_norm": float(np.linalg.norm(self.P)),
        }
