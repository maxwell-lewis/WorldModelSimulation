"""hcw_propagate skill -- HCW linear propagation with optional constant control."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from lbg_core.dynamics import hcw_discretized


# Constants used by the HCW frame:
MU_EARTH = 3.986004418e14   # m^3/s^2
R_EARTH = 6378e3            # m


def run(
    state: list,
    duration: float,
    acceleration: list | None = None,
    dt: float = 0.2,
    altitude_km: float = 400.0,
    **_ignored,
) -> dict:
    """Free-drift propagate a 6-state under HCW dynamics for ``duration`` s; returns the final state/position/velocity."""
    if len(state) != 6:
        raise ValueError(f"state must be a 6-vector, got length {len(state)}")
    x = np.array(state, dtype=float)
    a = np.array(acceleration if acceleration is not None else [0., 0., 0.],
                 dtype=float)

    r0 = R_EARTH + altitude_km * 1000.0
    n = float(np.sqrt(MU_EARTH / r0**3))
    A_d, B_d = hcw_discretized(n, dt)

    n_steps = int(round(duration / dt))
    for _ in range(n_steps):
        x = A_d @ x + B_d @ a

    return {
        "final_state": x.tolist(),
        "final_position": x[:3].tolist(),
        "final_velocity": x[3:].tolist(),
        "delta_position": (x[:3] - np.array(state[:3])).tolist(),
        "n_steps_integrated": n_steps,
        "mean_motion_n": n,
    }


if __name__ == "__main__":
    # Smoke test: a static-y spacecraft at +800m radial should oscillate
    # back toward zero radial position over half an orbital period.
    out = run(state=[800, 0, 0, 0, 0, 0], duration=2700.0)  # ~half orbit
    print(out)
