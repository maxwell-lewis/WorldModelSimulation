"""safety_check skill -- ECBF projection for the Bandit-Guard keep-out zone."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from lbg_core.cbf import cbf_project


def run(
    bandit_state: list,
    guard_state: list,
    u_cmd: list,
    guard_accel: list | None = None,
    d_min: float = 80.0,
    u_max: float = 0.03,
    cbf_k0: float = 2.0,
    cbf_k1: float = 3.0,
    **_ignored,
) -> dict:
    """Project a commanded control through the CBF safety filter; returns the safe control and slack."""
    if len(bandit_state) != 6 or len(guard_state) != 6:
        raise ValueError("bandit_state and guard_state must be 6-vectors")
    if len(u_cmd) != 3:
        raise ValueError("u_cmd must be a 3-vector")

    rB = np.array(bandit_state[:3], dtype=float)
    vB = np.array(bandit_state[3:], dtype=float)
    rG = np.array(guard_state[:3], dtype=float)
    vG = np.array(guard_state[3:], dtype=float)
    u = np.array(u_cmd, dtype=float)
    aG = np.array(guard_accel if guard_accel is not None else [0., 0., 0.], dtype=float)

    rBG = rB - rG
    d_BG = float(np.linalg.norm(rBG))
    if d_BG < 1e-9:
        return {
            "is_safe": False,
            "u_safe": [0.0, 0.0, 0.0],
            "h_value": -d_min,
            "h_dot": 0.0,
            "rhs": float("inf"),
            "correction_norm": float(np.linalg.norm(u)),
            "warning": "Bandit and Guard coincident; safety undefined.",
        }

    n_hat = rBG / d_BG
    h_value = d_BG - d_min
    h_dot = float(n_hat @ (vB - vG))
    rhs = -float(n_hat @ aG) - cbf_k1 * h_dot - cbf_k0 * h_value

    # Is u_cmd already safe?
    cbf_lhs = float(n_hat @ u)
    box_ok = bool(np.all(np.abs(u) <= u_max + 1e-9))
    is_safe = (cbf_lhs >= rhs - 1e-9) and box_ok

    if is_safe:
        u_safe = u.copy()
    else:
        u_safe = cbf_project(u, n_hat, rhs, u_max)

    correction = float(np.linalg.norm(u_safe - u))

    return {
        "is_safe": is_safe,
        "u_safe": u_safe.tolist(),
        "h_value": h_value,
        "h_dot": h_dot,
        "rhs": rhs,
        "n_hat": n_hat.tolist(),
        "d_BG": d_BG,
        "correction_norm": correction,
    }


if __name__ == "__main__":
    # Bandit close to Guard, closing FAST. The CBF rhs becomes positive,
    # demanding active outward thrust. Thrusting toward Guard must be rejected.
    print("Test 1 — closing fast at thin margin, thrusting toward Guard:")
    print("  Expected: UNSAFE, projection thrusts radially OUTWARD.")
    out = run(
        bandit_state=[85, 0, 0, -1.0, 0, 0],   # h=5m, closing at 1 m/s
        guard_state=[0, 0, 0, 0, 0, 0],
        u_cmd=[-0.03, 0, 0],
    )
    for k, v in out.items():
        print(f"  {k}: {v}")

    print("\nTest 2 — h=2m, closing at 2 m/s (very dangerous):")
    out2 = run(
        bandit_state=[82, 0, 0, -2.0, 0, 0],
        guard_state=[0, 0, 0, 0, 0, 0],
        u_cmd=[0.0, 0, 0],   # no thrust at all
    )
    for k, v in out2.items():
        print(f"  {k}: {v}")

    print("\nTest 3 — comfortable margin (h=20m), any u is fine:")
    out3 = run(
        bandit_state=[100, 0, 0, 0, 0, 0],
        guard_state=[0, 0, 0, 0, 0, 0],
        u_cmd=[-0.03, 0, 0],
    )
    print(f"  is_safe={out3['is_safe']}, h={out3['h_value']}, rhs={out3['rhs']:.2f}")
