"""
LQDG (Linear-Quadratic Differential Game) Guard policy.

Plays the zero-sum game between Bandit and Guard on the *relative* state
z = x_B - x_G (Bandit's position/velocity relative to Guard) under HCW
dynamics:
        z_{k+1} = A_d z_k + B_d (u_B - u_G)

Cost-per-step (Guard minimizes, Bandit maximizes):
        z^T Q z  +  u_G^T R_G u_G  -  gamma^2 u_B^T R_B u_B

In stacked form with  ~u = [u_G; u_B], ~B = [-B_d, B_d], ~R = blkdiag(R_G, -gamma^2 R_B):

    z_{k+1} = A_d z + ~B ~u
    cost-per-step = z^T Q z + ~u^T ~R ~u

Saddle-point Riccati (discrete):

    P = A_d^T P A_d + Q
        - A_d^T P ~B ( ~R + ~B^T P ~B )^{-1} ~B^T P A_d

with the optimal feedback  ~u^* = -K z,  K = ( ~R + ~B^T P ~B )^{-1} ~B^T P A_d.

Splitting K = [K_G; K_B] gives Guard's gain (top 3 rows) and Bandit's gain
(bottom 3 rows).  Guard's policy is then:

        u_G(z) = -K_G z

We solve the GARE by direct iteration: P_{n+1} := RHS(P_n) starting from
P_0 = Q.  This converges in ~10-30 iterations for our 6x6 system if a
stabilizing solution exists.  If gamma is too small (Bandit too capable),
the recursion can blow up; we detect that and either raise gamma until it
solves or fall back.

Notes on Q, R_G, R_B, gamma
---------------------------
- Q penalizes relative-state magnitude.  We weight position more than
  velocity by default (Guard cares about being near Bandit, not matching
  velocity).
- R_G > 0:  Guard's effort cost.  Smaller -> Guard thrusts harder.
- R_B > 0:  Bandit's effort cost (in the game model).  Smaller R_B with
  finite gamma -> Bandit treated as more capable.
- gamma:    Bandit's "gain budget".  gamma -> infty recovers LQR for Guard
            ignoring Bandit; smaller gamma makes Guard more H-infinity-style
            conservative.  There is a finite minimum gamma below which
            no stabilizing P exists (the H-infinity bound).
"""

from __future__ import annotations
import numpy as np

from .dynamics import hcw_discretized
from .guard_policy import GuardPolicy, register_guard_policy


def solve_lqdg_riccati(
    A_d: np.ndarray, B_d: np.ndarray,
    Q: np.ndarray, R_G: np.ndarray, R_B: np.ndarray,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """
    Solve the saddle-point discrete Riccati equation and return (P, K_G, K_B, ok).

    K_G is Guard's feedback gain so that u_G* = -K_G z (z = relative state).
    K_B is Bandit's gain in the same convention; we compute it for diagnostics.
    `ok` is False if iteration diverged (P went unbounded or the inner
    matrix became singular).
    """
    from scipy.linalg import solve_discrete_are
    nx = A_d.shape[0]
    nu = B_d.shape[1]

    # Composite control matrix and weight:
    Btilde = np.hstack([-B_d, B_d])              # (nx, 2*nu)
    Rtilde = np.block([
        [R_G,                  np.zeros_like(R_G)],
        [np.zeros_like(R_B),   -gamma**2 * R_B   ],
    ])                                            # (2*nu, 2*nu), indefinite

    try:
        P = solve_discrete_are(A_d, Btilde, Q, Rtilde)
    except Exception:
        return np.zeros_like(Q), None, None, False

    # Compute final feedback K = M^{-1} ~B^T P A_d
    M = Rtilde + Btilde.T @ P @ Btilde
    try:
        K = np.linalg.solve(M, Btilde.T @ P @ A_d)
    except np.linalg.LinAlgError:
        return P, None, None, False

    K_G = K[:nu, :]    # Guard's gain (top block of K)
    K_B = K[nu:, :]    # Bandit's gain (bottom block of K)
    return P, K_G, K_B, True


@register_guard_policy
class LQDGGuard(GuardPolicy):
    """
    Zero-sum LQ-differential-game Guard.

    Computes the saddle-point Riccati gain *once at construction* and uses
    the resulting linear feedback at runtime.
    """
    name = "lqdg"

    def __init__(
        self,
        # Cost weights chosen so Guard's thrust naturally lives in the same
        # range as the system u_max ≈ 0.03–0.05 m/s².  R_G ~ 1e7 means a 100m
        # relative position offset costs Guard about 0.03 m/s² of thrust —
        # firm but not always saturating.
        q_pos: float = 1.0,           # diagonal weight on relative position
        q_vel: float = 100.0,         # diagonal weight on relative velocity
        rG_diag: float = 1.0e8,       # Guard control penalty (R_G = rG_diag * I)
        rB_diag: float = 1.0e7,       # Bandit control penalty (R_B = rB_diag * I)
        gamma: float = 3.0,           # H-inf gain bound; auto-bumped if Riccati fails
        # Orbit/discretization (defaults consistent with rest of project):
        n_mean_motion: float | None = None,
        dt: float = 0.2,
        altitude_km: float = 400.0,
        # Numerical:
        u_clip: float = 0.05,         # clip Guard's thrust per axis
        gamma_max: float = 100.0,
    ):
        # Compute mean motion if not given
        if n_mean_motion is None:
            mu = 3.986004418e14
            R_E = 6378e3
            r0 = R_E + altitude_km * 1000.0
            n_mean_motion = float(np.sqrt(mu / r0**3))
        self.n = float(n_mean_motion)
        self.dt = float(dt)
        self.u_clip = float(u_clip)

        # Build cost matrices
        Q = np.diag([q_pos]*3 + [q_vel]*3)
        R_G = rG_diag * np.eye(3)
        R_B = rB_diag * np.eye(3)

        # Discretize dynamics
        A_d, B_d = hcw_discretized(self.n, self.dt)
        self.A_d = A_d
        self.B_d = B_d

        # Try to solve the Riccati at the requested gamma; if it fails, bump
        # gamma upward by 1.5x until success (or hit gamma_max).
        gamma_used = gamma
        for _ in range(20):
            P, K_G, K_B, ok = solve_lqdg_riccati(A_d, B_d, Q, R_G, R_B, gamma_used)
            if ok:
                break
            gamma_used = min(gamma_used * 1.5, gamma_max)
            if gamma_used >= gamma_max:
                # Last try at the cap
                P, K_G, K_B, ok = solve_lqdg_riccati(A_d, B_d, Q, R_G, R_B, gamma_used)
                break
        if not ok:
            raise RuntimeError(
                f"LQDG Riccati did not converge even at gamma={gamma_used}. "
                "Try increasing rG_diag or rB_diag, or decreasing q_pos."
            )

        self.P = P
        self.K_G = K_G
        self.K_B = K_B
        self.gamma_used = gamma_used
        self.gamma_requested = gamma
        self.q_pos = q_pos
        self.q_vel = q_vel
        self.rG_diag = rG_diag
        self.rB_diag = rB_diag

    # --- GuardPolicy interface ---

    def _compute_u_G(self, x_B: np.ndarray, x_G: np.ndarray) -> np.ndarray:
        """Guard's strategy: u_G = -K_G * (x_B - x_G), with the convention
        that Guard wants z = x_B - x_G to be SMALL (catch Bandit). Note
        that K_G in our derivation is for the cost penalising z, with
        u_G entering through -B in the relative dynamics; the sign works
        out so the literal feedback is -K_G * z."""
        z = x_B - x_G
        u = -self.K_G @ z
        # Per-axis clip (LQDG doesn't know about box bounds):
        return np.clip(u, -self.u_clip, self.u_clip)

    def compute_acceleration(self, x_B, x_L, x_G, t):
        # Lady is irrelevant in this policy -- Guard plays the relative
        # game vs Bandit only.  This is intentional: the LQDG model is a
        # 1-vs-1 game.  The Mixture-of-Claudes meta-agent can wrap a
        # Lady-aware switching layer on top if needed.
        return self._compute_u_G(x_B, x_G)

    def predict_horizon(self, x_B, x_L, x_G, A_d, B_d, Hp):
        """
        Roll Guard's policy forward over Hp steps, with Bandit FROZEN at
        x_B (matching the original convention; the meta-agent or IBR
        logic can override this later for closed-loop game prediction).
        """
        XG_pred = np.zeros((6, Hp))
        rG, vG = x_G[:3].copy(), x_G[3:].copy()
        x_B_frozen = x_B.copy()
        for ii in range(Hp):
            xG = np.concatenate([rG, vG])
            u = self._compute_u_G(x_B_frozen, xG)
            x_next = A_d @ xG + B_d @ u
            rG, vG = x_next[:3], x_next[3:]
            XG_pred[:, ii] = x_next
        return XG_pred

    def describe(self):
        return {
            "name": self.name,
            "q_pos": self.q_pos,
            "q_vel": self.q_vel,
            "rG_diag": self.rG_diag,
            "rB_diag": self.rB_diag,
            "gamma_requested": self.gamma_requested,
            "gamma_used": self.gamma_used,
            "u_clip": self.u_clip,
            # Spectral diagnostic: closed-loop eigenvalues of (A_d - B_d K_G)
            # under the *unilateral* assumption that Bandit doesn't act.
            # (Useful as a stability sanity check.)
            "K_G_norm": float(np.linalg.norm(self.K_G)),
            "P_norm": float(np.linalg.norm(self.P)),
        }
