"""Skill: simulate the Bandit tracking a sequence of waypoints.

Imports the simulator (``lbg_core.simulate``) and the run cache
(``lbg_core.run_cache``); exposes ``run(...)`` for the agent. Used by the agent
loop as an alternative to ``lbg_simulate`` when a tactic prescribes explicit
waypoints. Writes full trajectory logs to the cache and returns a ``run_id`` for
``diagnose_run`` / ``compare_runs`` to inspect.
"""


def run(
        waypoints: list,
        bandit_init: list | None = None,
        lady_init: list | None = None,
        guard_init: list | None = None,
        T_sim: float = 1800.0,
        wL_pos: float = 30.0,
        wL_vel: float = 5.0,
        wU: float = 5e-5,
        wKOZ: float = 1e8,
        wp_radius: float = 10.0,
        guard_policy: str = "pd",
        guard_policy_kwargs: dict | None = None,
        cbf_k0: float = 2.0,
        cbf_k1: float = 3.0,
        gammaK: float = 2.0,
        Kkoz: int = 8,
        buffer_extra: float = 60.0,
        **_ignored,
) -> dict:
    """Simulate the Bandit tracking ``waypoints``; returns metrics plus a cache ``run_id``."""
    import numpy as np
    from lbg_core.simulate import Params, simulate
    from lbg_core.run_cache import store_run, new_run_id

    p = Params()
    p.waypoints = waypoints
    p.wp_radius = wp_radius
    p.T_sim = T_sim
    p.wL_pos = wL_pos
    p.wL_vel = wL_vel
    p.wU = wU
    p.wKOZ = wKOZ
    p.guard_policy = guard_policy
    p.guard_policy_kwargs = guard_policy_kwargs or {}
    p.cbf_k0 = cbf_k0
    p.cbf_k1 = cbf_k1
    p.gammaK = gammaK
    p.Kkoz = Kkoz
    p.buffer_extra = buffer_extra

    B0_array = np.array(bandit_init) if bandit_init else None
    L0_array = np.array(lady_init) if lady_init else None
    G0_array = np.array(guard_init) if guard_init else None

    logs, score = simulate(params=p, B0=B0_array, L0=L0_array, G0=G0_array)

    rid = new_run_id()
    store_run(rid, {"logs": logs, "params": p, "score": score})

    d_BG_min = float(np.min(logs.d_BG))
    d_BL_min = float(np.min(logs.d_BL))
    final_d_BL = float(logs.d_BL[-1])

    if d_BG_min < 80.0:
        summary = f"VIOLATED Guard keep-out zone: d_BG_min={d_BG_min:.1f}m, d_BL_min={d_BL_min:.1f}m. Score={score:.0f}"
    elif d_BL_min < 5.0:
        summary = f"SUCCESSFUL capture via waypoints: d_BL_min={d_BL_min:.1f}m, d_BG_min={d_BG_min:.1f}m. Score={score:.0f}"
    else:
        summary = f"Failed to reach Lady: d_BL_min={d_BL_min:.1f}m, d_BG_min={d_BG_min:.1f}m. Score={score:.0f}"

    return {
        "ok": True,
        "run_id": rid,
        "score": float(score),
        "d_BL_min": d_BL_min,
        "d_BG_min": d_BG_min,
        "cbf_activations": int(np.sum(logs.cbf_active)),
        "final_d_BL": final_d_BL,
        "n_steps": int(logs.X_B.shape[1]),
        "waypoints_visited": len(waypoints),
        "guard_policy": guard_policy,
        "summary": summary,
    }
