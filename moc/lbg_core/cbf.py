"""Hard ECBF safety projection from the Rust core (``lbg_moc::cbf_project``).

    min ||u - u_cmd||^2   s.t.  n_hat^T u >= rhs,  |u_i| <= u_max

Solved exactly (KKT walk over the box breakpoints), identical to the original
quadprog version to 1e-16, including its fallback when no box point satisfies
the half-space.
"""
import numpy as np

import lbg


def cbf_project(u_cmd: np.ndarray, n_hat: np.ndarray, rhs: float,
                u_max: float) -> np.ndarray:
    """Return u_safe for the CBF projection QP."""
    return np.asarray(lbg.moc_cbf_project(
        np.asarray(u_cmd, float).tolist(), np.asarray(n_hat, float).tolist(),
        float(rhs), float(u_max)))
