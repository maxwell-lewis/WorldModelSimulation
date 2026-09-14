"""mpc_solve skill -- single-step LBG MPC quadratic-program solve."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from lbg_core.dynamics import hcw_discretized
from lbg_core.prediction import prediction_matrices, move_blocking_matrix
from lbg_core.mpc_qp import MPCBuilder
from lbg_core.simulate import _solve_qp, Params


def run(
    bandit_state: list,
    lady_state: list,
    guard_state: list | None = None,
    u_prev: list | None = None,
    Hp: int = 60,
    Hu: int = 12,
    wL_pos: float = 30.0,
    wL_vel: float = 5.0,
    wU: float = 5e-5,
    wKOZ: float = 1e8,
    u_max: float = 0.03,
    du_max: float = 0.02,
    d_min: float = 80.0,
    enable_KOZ: bool = True,
    **_ignored,
) -> dict:
    """Solve a single MPC step for the Bandit and return the optimal control plus predicted trajectory."""
    if len(bandit_state) != 6 or len(lady_state) != 6:
        raise ValueError("bandit_state and lady_state must be 6-vectors")
    xB = np.array(bandit_state, dtype=float)
    xL_now = np.array(lady_state, dtype=float)
    if guard_state is None:
        guard_state = [-500., -200., 100., 0., 0., 0.]
    xG = np.array(guard_state, dtype=float)
    u_pre = np.array(u_prev if u_prev is not None else [0., 0., 0.], dtype=float)

    # Build the same machinery the simulator uses:
    p = Params(Hp=Hp, Hu=Hu, wL_pos=wL_pos, wL_vel=wL_vel, wU=wU, wKOZ=wKOZ,
               u_max=u_max, du_max=du_max, d_min=d_min)
    n = p.n_mean_motion
    dt = p.dt
    A_d, B_d = hcw_discretized(n, dt)
    Phi, Gamma = prediction_matrices(A_d, B_d, Hp)
    Tmat = move_blocking_matrix(Hp, Hu, nu=3)

    Q = np.diag([wL_pos, wL_pos, wL_pos, wL_vel, wL_vel, wL_vel])
    Qbar = np.kron(np.eye(Hp), Q)
    Qbar[(Hp - 1) * 6:, (Hp - 1) * 6:] *= p.terminal_factor
    Rbar = wU * np.eye(3 * Hu)

    # --- Predict Lady over horizon (free drift) ---
    XL_pred = np.zeros((6, Hp))
    x = xL_now.copy()
    for ii in range(Hp):
        x = A_d @ x
        XL_pred[:, ii] = x
    X_L_stack = XL_pred.T.flatten()

    # --- Predict Guard over horizon (PD toward midpoint, frozen Bandit) ---
    XG_pred = np.zeros((6, Hp))
    rG = xG[:3].copy(); vG = xG[3:].copy()
    rB_now = xB[:3]
    for ii in range(Hp):
        r_mid = 0.5 * (rB_now + XL_pred[:3, ii])
        aG_pred = p.guard_kp * (r_mid - rG) - p.guard_kv * vG
        xG_next = A_d @ np.concatenate([rG, vG]) + B_d @ aG_pred
        rG, vG = xG_next[:3], xG_next[3:]
        XG_pred[:, ii] = xG_next

    # --- Decide KOZ activation (buffer logic from main loop) ---
    d_BG_now = float(np.linalg.norm(xB[:3] - xG[:3]))
    if not enable_KOZ or d_BG_now > p.d_min + p.buffer_extra:
        Kkoz_use = 0
    else:
        Kkoz_use = min(p.Kkoz, Hp)

    # --- Build & solve QP ---
    builder = MPCBuilder(Phi, Gamma, Tmat, Qbar, Rbar, Hp, Hu)
    H, f, A_ineq, b_ineq, lb, ub, dimU, dimS = builder.build_qp(
        x0=xB, X_L_stack=X_L_stack,
        u_max=u_max, du_max=du_max, u_prev=u_pre,
        XG_pred=XG_pred, Kkoz=Kkoz_use,
        dmin=d_min, gammaK=p.gammaK, w_KOZ=wKOZ,
    )
    z_star, ok = _solve_qp(H, f, A_ineq, b_ineq, lb, ub)

    if not ok:
        return {
            "success": False,
            "u_cmd": [0.0, 0.0, 0.0],
            "error": "QP solver failed",
        }

    u_cmd = z_star[:dimU][:3]
    slack_max = float(np.max(z_star[dimU:])) if dimS > 0 else 0.0

    # Predict end-of-horizon Bandit-Lady distance under this plan:
    # lifted: X_pred = Phi @ x0 + Gamma @ T @ U_block
    U_block = z_star[:dimU]
    X_pred = Phi @ xB + Gamma @ Tmat @ U_block
    rB_end = X_pred[(Hp - 1) * 6:(Hp - 1) * 6 + 3]
    rL_end = XL_pred[:3, -1]
    pred_dBL_end = float(np.linalg.norm(rB_end - rL_end))

    return {
        "success": True,
        "u_cmd": u_cmd.tolist(),
        "slack_max": slack_max,
        "predicted_d_BL_horizon_end": pred_dBL_end,
        "kkoz_active": int(Kkoz_use),
        "d_BG_now": d_BG_now,
    }


if __name__ == "__main__":
    out = run(
        bandit_state=[0, 0, 0, 0, 0, 0],
        lady_state=[800, 200, -50, 0, 0, 0],
        guard_state=[-500, -200, 100, 0, 0, 0],
    )
    print("MPC step from origin toward Lady at (800, 200, -50):")
    for k, v in out.items():
        print(f"  {k}: {v}")
    print()


    out2 = run(
        bandit_state=[100, 0, 0, 0, 0, 0],
        lady_state=[800, 200, -50, 0, 0, 0],
        guard_state=[20, 0, 0, 0, 0, 0],
    )
    print("MPC step with Guard nearby (Kkoz should fire):")
    for k, v in out2.items():
        print(f"  {k}: {v}")
