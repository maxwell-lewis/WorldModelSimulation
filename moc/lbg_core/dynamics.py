"""HCW dynamics from the Rust core (``lbg_dynamics::hcw_discretized``).

State x = [rx, ry, rz, vx, vy, vz] (LVLH, m, m/s); control u = acceleration
(m/s^2). Rust uses the exact closed-form ZOH discretization, which matches
the original expm-based version to ~1e-12.
"""
import numpy as np

import lbg


def hcw_discretized(n: float, dt: float):
    """Zero-order-hold discretization of HCW: returns (A_d 6x6, B_d 6x3)."""
    a, b = lbg.hcw_discretized(float(n), float(dt))
    return np.asarray(a), np.asarray(b)
