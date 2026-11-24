"""mpc_solve skill -- single-step LBG MPC quadratic-program solve."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


import numpy as np

import lbg
from lbg_core.dynamics import hcw_discretized
from lbg_core.simulate import Params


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
    """Solve a single MPC step for the Bandit and return the optimal control plus predicted trajectory.

    The QP is built and solved in Rust (lbg.moc_mpc_step), the same code the
    closed-loop simulator runs. The Guard prediction is the PD guard's, as in
    the original skill.
    """
    if len(bandit_state) != 6 or len(lady_state) != 6:
        raise ValueError("bandit_state and lady_state must be 6-vectors")
    xB = np.array(bandit_state, dtype=float)
    xL_now = np.array(lady_state, dtype=float)
    if guard_state is None:
        guard_state = [-500., -200., 100., 0., 0., 0.]
    xG = np.array(guard_state, dtype=float)
    u_pre = np.array(u_prev if u_prev is not None else [0., 0., 0.], dtype=float)

    p = Params(Hp=Hp, Hu=Hu, wL_pos=wL_pos, wL_vel=wL_vel, wU=wU, wKOZ=wKOZ,
               u_max=u_max, du_max=du_max, d_min=d_min, guard_policy="pd")
    pj = p.to_json()
    A_d, _ = hcw_discretized(p.n_mean_motion, p.dt)

    # Passive Lady: free drift over the horizon.
    XL_pred = np.zeros((6, Hp))
    x = xL_now.copy()
    for ii in range(Hp):
        x = A_d @ x
        XL_pred[:, ii] = x
    X_L_stack = XL_pred.T.flatten()

    XG_pred = lbg.moc_predict_guard(pj, xB.tolist(), xL_now.tolist(), xG.tolist())

    d_BG_now = float(np.linalg.norm(xB[:3] - xG[:3]))
    if not enable_KOZ or d_BG_now > p.d_min + p.buffer_extra:
        Kkoz_use = 0
    else:
        Kkoz_use = min(p.Kkoz, Hp)

    out = lbg.moc_mpc_step(pj, xB.tolist(), X_L_stack.tolist(), XG_pred,
                           u_pre.tolist(), Kkoz_use)
    if not out["ok"]:
        return {
            "success": False,
            "u_cmd": [0.0, 0.0, 0.0],
            "error": "QP solver failed",
        }

    z_star = np.asarray(out["z"])
    dimU, dimS = out["dim_u"], out["dim_s"]
    u_cmd = z_star[:3]
    slack_max = float(np.max(z_star[dimU:])) if dimS > 0 else 0.0

    X_pred = np.asarray(out["x_pred"])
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
