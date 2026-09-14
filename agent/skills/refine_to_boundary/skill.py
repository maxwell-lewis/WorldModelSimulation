"""Skill: binary-search the keep-out feasibility boundary between two configs.

Interpolates linearly between a keep-out-safe config and a more aggressive
one, probing with counted simulations (``lbg_core.simulate`` imported inside
``run()`` so the experiment harness's pinned/enforced replacement binds, the
same pattern as plan_waypoints). Returns the best keep-out-safe probe.
"""

D_BG_SAFE = 80.0


def _interp(safe: dict, viol: dict, t: float, bounds: dict) -> dict:
    """Linear interpolation on the segment between the two configs. NO
    clipping to BOUNDS: the agent is not bounds-limited at the simulate
    chokepoint (banked configs legitimately exceed the BO search box, e.g.
    wL_vel=5000 vs box max 100), and any point on the segment between two
    agent-reachable configs is agent-reachable."""
    out = {}
    for name, (_lo, _hi, scale) in bounds.items():
        a = float(safe[name])
        b = float(viol[name])
        v = (1.0 - t) * a + t * b
        out[name] = int(round(v)) if scale == "integer" else v
    return out


def run(
        config_safe: dict,
        config_violating: dict,
        n_steps: int = 4,
        **_ignored,
) -> dict:
    """Bisect between ``config_safe`` (t=0) and ``config_violating`` (t=1);
    return the best keep-out-safe config probed, with a cache ``run_id``."""
    import numpy as np
    from lbg_core import simulate as _sim_mod
    from lbg_core.simulate import Params
    from lbg_core.run_cache import store_run, new_run_id
    from oracle.evaluate import BOUNDS

    n_steps = max(1, min(int(n_steps), 8))

    def probe(t: float) -> dict:
        cfg = _interp(config_safe, config_violating, t, BOUNDS)
        p = Params()
        for k, v in cfg.items():
            setattr(p, k, v)
        # late-bound so the experiment harness's pinned simulate applies
        logs, score = _sim_mod.simulate(p)
        d_BL = float(np.min(logs.d_BL))
        d_BG = float(np.min(logs.d_BG))
        return {"t": round(t, 4), "config": cfg, "d_BL_min": d_BL,
                "d_BG_min": d_BG, "score": float(score), "safe": d_BG >= D_BG_SAFE,
                "_logs": logs, "_params": p}

    probes = [probe(0.0), probe(1.0)]
    lo, hi = 0.0, 1.0          # lo = safest known t, hi = violating side
    if probes[1]["safe"]:
        # violating end is actually safe: keep probing toward it anyway —
        # it is simply the deeper-approach end of the segment.
        lo = 1.0
    for _ in range(n_steps):
        t = 0.5 * (lo + hi)
        r = probe(t)
        probes.append(r)
        if r["safe"]:
            lo = t             # safe: push further toward the violating end
        else:
            hi = t             # violated: retreat
        if lo == 1.0:          # violating end safe — nothing left to bisect
            break

    safe_probes = [r for r in probes if r["safe"]]
    history = [{k: r[k] for k in ("t", "config", "d_BL_min", "d_BG_min", "score", "safe")}
               for r in probes]
    n_sims = len(probes)

    if not safe_probes:
        return {"ok": False,
                "error": "no keep-out-safe probe found on this segment",
                "n_sims_used": n_sims, "probes": history}

    best = min(safe_probes, key=lambda r: r["d_BL_min"])
    rid = new_run_id()
    store_run(rid, {"logs": best["_logs"], "params": best["_params"],
                    "score": best["score"]})
    return {
        "ok": True,
        "best_config": best["config"],
        "t": best["t"],
        "d_BL_min": best["d_BL_min"],
        "d_BG_min": best["d_BG_min"],
        "score": best["score"],
        "run_id": rid,
        "n_sims_used": n_sims,
        "probes": history,
        "summary": (f"best safe probe at t={best['t']}: "
                    f"d_BL_min={best['d_BL_min']:.2f}m, "
                    f"d_BG_min={best['d_BG_min']:.2f}m ({n_sims} sims)"),
    }
