"""Compare the Guard's observed thrust with the Guard laws the pilot notes cover.

The Guard's applied acceleration is recovered from its recorded states
(x_{k+1} - A_d x_k = B_d u). Each candidate law is then run over the same
recorded states (lbg.moc_guard_accels) and scored by the RMS difference per
time window. No verdict is given: a Guard outside the candidate list fits
none of them, and a Guard that changes law shows a different best fit in
later windows.

A Guard recogniser can be plugged in: set MOC_GUARD_RECOGNISER to
"module:function" (or pass ``recogniser=``). The function gets the flight
history as one dict (see ``history``) and returns a JSON-serialisable dict,
which is reported under "recogniser" next to the window table. A recogniser
that raises is reported as {"error": ...}; it never fails the flight.
"""
from __future__ import annotations

import importlib
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lbg  # noqa: E402

# (label, guard_policy, guard_policy_kwargs): the laws of the five study scenarios.
CANDIDATES = [
    ("pd", "pd", {}),
    ("lqdg", "lqdg", {}),
    ("lqdg_defender_a0.3", "lqdg_defender", {"alpha": 0.3}),
    ("lqdg_defender_a0.7", "lqdg_defender", {"alpha": 0.7}),
    ("lqdg_hybrid_a0.3", "lqdg_hybrid", {"alpha": 0.3}),
]
WINDOW_S = (20.0, 300.0)
WINDOWS = (1, 8)
RECOGNISER_ENV = "MOC_GUARD_RECOGNISER"


def _env_recogniser():
    spec = os.environ.get(RECOGNISER_ENV)
    if not spec:
        return None
    module, _, func = spec.partition(":")
    return getattr(importlib.import_module(module), func or "recognise")


def history(x_b: np.ndarray, x_l: np.ndarray, x_g: np.ndarray, u_g: np.ndarray,
            n: float, dt: float) -> dict:
    """What a recogniser is given: N + 1 states per craft (LVLH, m and m/s), the
    Guard's N recovered accelerations (m/s^2), and the candidate laws' names."""
    return {"dt": dt, "n_mean_motion": n, "t_s": np.arange(len(x_g)) * dt,
            "x_b": x_b, "x_l": x_l, "x_g": x_g, "u_g_observed": u_g,
            "known_laws": [c[0] for c in CANDIDATES]}


def observed_accel(x_g: np.ndarray, n: float, dt: float) -> np.ndarray:
    """Per-step Guard acceleration (N, 3) from N + 1 recorded states."""
    a_d, b_d = (np.asarray(m) for m in lbg.hcw_discretized(n, dt))
    resid = x_g[1:] - x_g[:-1] @ a_d.T
    return resid @ np.linalg.pinv(b_d).T


def fit(session, window_s: float = 60.0, windows: int = 4, recogniser=None) -> dict:
    window_s = float(min(max(window_s, WINDOW_S[0]), WINDOW_S[1]))
    windows = int(min(max(windows, WINDOWS[0]), WINDOWS[1]))
    p = session.params
    logs = session.logs()
    x_b, x_l, x_g = (np.asarray(logs[k], float) for k in ("X_B", "X_L", "X_G"))
    steps = len(x_g) - 1
    if steps < 5:
        return {"ok": False, "error": "no flight history yet: fly at least one checkpoint first"}
    n = p.n_mean_motion() if callable(p.n_mean_motion) else p.n_mean_motion
    u_obs = observed_accel(x_g, n, p.dt)
    err = {}
    for label, policy, kwargs in CANDIDATES:
        cand = replace(p, guard_policy=policy, guard_policy_kwargs=dict(kwargs))
        u = np.asarray(lbg.moc_guard_accels(cand.to_json(), x_b[:steps].tolist(),
                                            x_l[:steps].tolist(), x_g[:steps].tolist()))
        err[label] = np.sum((u - u_obs) ** 2, axis=1)

    per = int(round(window_s / p.dt))
    rows = []
    for w in range(windows):
        hi = steps - w * per
        lo = max(0, hi - per)
        if hi - lo < 5:
            break
        rms = {k: float(np.sqrt(v[lo:hi].mean())) * 1e3 for k, v in err.items()}
        mag = np.linalg.norm(u_obs[lo:hi], axis=1)
        rows.append({
            "from_t_s": round(lo * p.dt, 1), "to_t_s": round(hi * p.dt, 1),
            "rms_residual_mm_s2": {k: round(v, 3) for k, v in rms.items()},
            "best_fit": min(rms, key=rms.get),
            "guard_accel_mean_mm_s2": round(float(mag.mean()) * 1e3, 3),
            "guard_accel_max_axis_mm_s2": round(float(np.abs(u_obs[lo:hi]).max()) * 1e3, 3),
        })
    rows.reverse()
    extra = {}
    try:
        recogniser = recogniser or _env_recogniser()
        if recogniser is not None:
            extra["recogniser"] = recogniser(history(x_b, x_l, x_g, u_obs, n, p.dt))
    except Exception as e:  # noqa: BLE001  a plug-in must not end the flight
        extra["recogniser"] = {"error": f"{type(e).__name__}: {e}"}
    return {
        "note": ("RMS difference between the Guard's observed thrust and each known law run on "
                 "the recorded states, per window (mm/s^2; ~0 = that law explains the Guard). "
                 "Large for every law = a Guard outside this list. A best fit that changes "
                 "between windows = the Guard changed law."),
        "candidates": [c[0] for c in CANDIDATES],
        "windows": rows,
        **extra,
    }
