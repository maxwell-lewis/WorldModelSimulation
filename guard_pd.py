"""
PD-toward-midpoint Guard policy.

This is the original `luca_1` policy: Guard tracks the midpoint of (Bandit, Lady)
with a PD controller. Reactive, not strategic. Useful as a baseline.
"""

import numpy as np
from .guard_policy import GuardPolicy, register_guard_policy


@register_guard_policy
class PDGuard(GuardPolicy):
    """Guard that tracks an interposition point with a proportional-derivative law."""
    name = "pd"

    def __init__(self, kp: float = 2.0e-4, kv: float = 2.0e-3):
        self.kp = float(kp)
        self.kv = float(kv)

    def compute_acceleration(self, x_B, x_L, x_G, t):
        rG, vG = x_G[:3], x_G[3:]
        r_mid = 0.5 * (x_B[:3] + x_L[:3])
        return self.kp * (r_mid - rG) - self.kv * vG

    def predict_horizon(self, x_B, x_L, x_G, A_d, B_d, Hp):
        """
        Predict over the horizon by rolling forward the PD policy with
        Lady drifting freely and Bandit FROZEN at its current position.
        This matches the original luca_1 prediction convention exactly.
        """
        # Roll out Lady freely:
        XL_pred = np.zeros((6, Hp))
        x = x_L.copy()
        for ii in range(Hp):
            x = A_d @ x
            XL_pred[:, ii] = x

        # Roll out Guard with PD, Bandit frozen. The state is kept as one
        # 6-vector (no per-step concatenate); the arithmetic and its order are
        # unchanged, so the rollout is bit-identical to the original loop.
        XG_pred = np.zeros((6, Hp))
        kp, kv = self.kp, self.kv
        rB_frozen = x_B[:3]
        xG = x_G.copy()
        for ii in range(Hp):
            r_mid = 0.5 * (rB_frozen + XL_pred[:3, ii])
            aG = kp * (r_mid - xG[:3]) - kv * xG[3:]
            xG = A_d @ xG + B_d @ aG
            XG_pred[:, ii] = xG
        return XG_pred

    def describe(self):
        return {"name": self.name, "kp": self.kp, "kv": self.kv}
