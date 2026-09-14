"""Dump golden fixtures from the Python reference implementation.

Mirrors guard_pd.py / guard_lqdg.py / guard_lqdg_defender.py exactly
(inlined, relative imports removed). hcw_discretized uses the standard
augmented-matrix expm trick.
"""
import json
import numpy as np
from scipy.linalg import expm, solve_discrete_are

MU = 3.986004418e14
R_E = 6378e3
ALT_KM = 400.0
DT = 0.2


def mean_motion(altitude_km=ALT_KM):
    r0 = R_E + altitude_km * 1000.0
    return float(np.sqrt(MU / r0**3))


def hcw_discretized(n, dt):
    A = np.zeros((6, 6))
    A[:3, 3:] = np.eye(3)
    A[3, 0] = 3 * n**2
    A[5, 2] = -n**2
    A[3, 4] = 2 * n
    A[4, 3] = -2 * n
    B = np.zeros((6, 3))
    B[3:, :] = np.eye(3)
    M = np.zeros((9, 9))
    M[:6, :6] = A
    M[:6, 6:] = B
    Md = expm(M * dt)
    return Md[:6, :6], Md[:6, 6:]


def solve_lqdg_riccati(A_d, B_d, Q, R_G, R_B, gamma):
    nu = B_d.shape[1]
    Btilde = np.hstack([-B_d, B_d])
    Rtilde = np.block([
        [R_G, np.zeros_like(R_G)],
        [np.zeros_like(R_B), -gamma**2 * R_B],
    ])
    try:
        P = solve_discrete_are(A_d, Btilde, Q, Rtilde)
    except Exception:
        return np.zeros_like(Q), None, None, False
    M = Rtilde + Btilde.T @ P @ Btilde
    try:
        K = np.linalg.solve(M, Btilde.T @ P @ A_d)
    except np.linalg.LinAlgError:
        return P, None, None, False
    return P, K[:nu, :], K[nu:, :], True


def solve_with_bump(A_d, B_d, Q, R_G, R_B, gamma, gamma_max=100.0):
    gamma_used = gamma
    ok = False
    for _ in range(20):
        P, K_G, K_B, ok = solve_lqdg_riccati(A_d, B_d, Q, R_G, R_B, gamma_used)
        if ok:
            break
        gamma_used = min(gamma_used * 1.5, gamma_max)
        if gamma_used >= gamma_max:
            P, K_G, K_B, ok = solve_lqdg_riccati(A_d, B_d, Q, R_G, R_B, gamma_used)
            break
    assert ok
    return P, K_G, K_B, gamma_used


n = mean_motion()
A_d, B_d = hcw_discretized(n, DT)

# --- sample states (deterministic) ---
SAMPLES = [
    dict(x_B=[1500.0, -800.0, 200.0, 0.5, -0.3, 0.1],
         x_L=[10.0, 20.0, -5.0, 0.01, -0.02, 0.005],
         x_G=[700.0, -300.0, 80.0, -0.2, 0.1, -0.05]),
    dict(x_B=[-400.0, 1200.0, -150.0, -0.8, 0.2, 0.3],
         x_L=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
         x_G=[100.0, 500.0, -50.0, 0.05, -0.4, 0.02]),
    dict(x_B=[50.0, -60.0, 10.0, 1.2, 0.9, -0.4],
         x_L=[-20.0, 15.0, 8.0, -0.03, 0.04, -0.01],
         x_G=[30.0, -20.0, 5.0, 0.6, -0.7, 0.2]),
]
HP = 50

# --- PD policy ---
KP, KV = 2.0e-4, 2.0e-3


def pd_u(x_B, x_L, x_G):
    r_mid = 0.5 * (x_B[:3] + x_L[:3])
    return KP * (r_mid - x_G[:3]) - KV * x_G[3:]


def pd_horizon(x_B, x_L, x_G, Hp):
    XL = np.zeros((6, Hp))
    x = x_L.copy()
    for i in range(Hp):
        x = A_d @ x
        XL[:, i] = x
    XG = np.zeros((6, Hp))
    xG = x_G.copy()
    rB = x_B[:3]
    for i in range(Hp):
        r_mid = 0.5 * (rB + XL[:3, i])
        aG = KP * (r_mid - xG[:3]) - KV * xG[3:]
        xG = A_d @ xG + B_d @ aG
        XG[:, i] = xG
    return XG


# --- LQDG ---
Q = np.diag([1.0] * 3 + [100.0] * 3)
R_G = 1.0e8 * np.eye(3)
R_B_lqdg = 1.0e7 * np.eye(3)
P_l, KG_l, KB_l, gu_l = solve_with_bump(A_d, B_d, Q, R_G, R_B_lqdg, 3.0)
U_CLIP = 0.05


def lqdg_u(x_B, x_G):
    u = -KG_l @ (x_B - x_G)
    return np.clip(u, -U_CLIP, U_CLIP)


def lqdg_horizon(x_B, x_G, Hp):
    XG = np.zeros((6, Hp))
    xG = x_G.copy()
    for i in range(Hp):
        u = lqdg_u(x_B, xG)
        xG = A_d @ xG + B_d @ u
        XG[:, i] = xG
    return XG


# --- LQDG-Defender ---
R_B_def = 1.0e8 * np.eye(3)
ALPHA = 0.4
P_d, KG_d_raw, KB_d, gu_d = solve_with_bump(A_d, B_d, Q, R_G, R_B_def, 3.0)
KG_d = -KG_d_raw


def defender_u(x_B, x_L, x_G):
    x_def = ALPHA * x_B + (1 - ALPHA) * x_L
    z = x_G - x_def
    u = -KG_d @ z
    return np.clip(u, -U_CLIP, U_CLIP)


def defender_horizon(x_B, x_L, x_G, Hp):
    XL = np.zeros((6, Hp))
    xl = x_L.copy()
    for i in range(Hp):
        xl = A_d @ xl
        XL[:, i] = xl
    XG = np.zeros((6, Hp))
    xg = x_G.copy()
    for i in range(Hp):
        x_def = ALPHA * x_B + (1 - ALPHA) * XL[:, i]
        z = xg - x_def
        u = np.clip(-KG_d @ z, -U_CLIP, U_CLIP)
        xg = A_d @ xg + B_d @ u
        XG[:, i] = xg
    return XG


def L(a):
    return np.asarray(a).tolist()


out = {
    "meta": {"mu": MU, "R_E": R_E, "altitude_km": ALT_KM, "dt": DT, "n": n,
             "numpy": np.__version__, "hp": HP},
    "dynamics": {"A_d": L(A_d), "B_d": L(B_d)},
    "pd": {
        "kp": KP, "kv": KV,
        "samples": [
            {"x_B": s["x_B"], "x_L": s["x_L"], "x_G": s["x_G"],
             "u_G": L(pd_u(np.array(s["x_B"]), np.array(s["x_L"]), np.array(s["x_G"]))),
             "predict_horizon": L(pd_horizon(np.array(s["x_B"]), np.array(s["x_L"]), np.array(s["x_G"]), HP))}
            for s in SAMPLES
        ],
    },
    "lqdg": {
        "q_pos": 1.0, "q_vel": 100.0, "rG_diag": 1.0e8, "rB_diag": 1.0e7,
        "gamma_requested": 3.0, "gamma_used": gu_l, "u_clip": U_CLIP,
        "P": L(P_l), "K_G": L(KG_l), "K_B": L(KB_l),
        "samples": [
            {"x_B": s["x_B"], "x_L": s["x_L"], "x_G": s["x_G"],
             "u_G": L(lqdg_u(np.array(s["x_B"]), np.array(s["x_G"]))),
             "predict_horizon": L(lqdg_horizon(np.array(s["x_B"]), np.array(s["x_G"]), HP))}
            for s in SAMPLES
        ],
    },
    "lqdg_defender": {
        "q_pos": 1.0, "q_vel": 100.0, "rG_diag": 1.0e8, "rB_diag": 1.0e8,
        "gamma_requested": 3.0, "gamma_used": gu_d, "alpha": ALPHA, "u_clip": U_CLIP,
        "P": L(P_d), "K_G": L(KG_d), "K_B": L(KB_d),
        "samples": [
            {"x_B": s["x_B"], "x_L": s["x_L"], "x_G": s["x_G"],
             "u_G": L(defender_u(np.array(s["x_B"]), np.array(s["x_L"]), np.array(s["x_G"]))),
             "predict_horizon": L(defender_horizon(np.array(s["x_B"]), np.array(s["x_L"]), np.array(s["x_G"]), HP))}
            for s in SAMPLES
        ],
    },
}

import os
os.makedirs("/home/maxwell/RustroverProjects/WorldModelSimulation/tests/fixtures", exist_ok=True)
path = "/home/maxwell/RustroverProjects/WorldModelSimulation/tests/fixtures/reference.json"
with open(path, "w") as f:
    json.dump(out, f)
print("wrote", path)
print("gamma_used lqdg:", gu_l, "defender:", gu_d)
print("||K_G|| lqdg:", np.linalg.norm(KG_l), "defender:", np.linalg.norm(KG_d))
