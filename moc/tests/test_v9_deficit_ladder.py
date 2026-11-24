"""agent_v9 skill-level tests: deficit-scaled gradient ladder + d_BL-aware
crossing rung + sigma-mix gated on a VIOLATING anchor (v8 applied the fine/
coarse mix even when the anchor was safe — the near-cell regression).

No network, no real sims (evaluate=False throughout).

Run directly:
    python tests/test_v9_deficit_ladder.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.registry import SkillRegistry
from oracle.evaluate import BOUNDS, PARAM_NAMES
from lbg_core import obs_log

D_BG_SAFE = 80.0
HINGE = lambda dbl, dbg: dbl + 10.0 * max(0.0, 80.5 - dbg)


def load_skill():
    reg = SkillRegistry(ROOT / "skills")
    reg.load_all()
    return reg.skills["suggest_next_config"].run_fn


def reset_state(run_fn):
    obs_log.reset()
    run_fn.__globals__["_LOCAL_OBS"].clear()
    run_fn.__globals__["_ADAPT"].update(prev_best=None, shrink=0.3, n_obs=0)


def mid_config(scale_pos: float = 0.5) -> dict:
    cfg = {}
    for n, (lo, hi, scale) in BOUNDS.items():
        v = lo + scale_pos * (hi - lo)
        cfg[n] = int(round(v)) if scale == "integer" else float(v)
    return cfg


def dlog(cfg, anchor, name):
    return float(np.log10(float(cfg[name])) - np.log10(float(anchor[name])))


def violating_cloud(rng, n=16):
    """Anchor + local cloud, all violating. Planted linear structure:
    d_BG rises equally with log10(wKOZ) and log10(wL_pos);
    d_BL rises with log10(wL_pos) ONLY (so the d_BL-aware rung should
    shift its crossing onto the wKOZ axis)."""
    seed_cfg = mid_config(0.5)
    seed_cfg["wL_vel"] = 5000.0          # out-of-box (banked-seed regime)
    rows = [{"config": seed_cfg, "score": 1e5 + 5,
             "d_BL_min": 15.0, "d_BG_min": 79.955, "feasible": False}]
    for _ in range(n):
        c = {k: (float(v) * float(rng.lognormal(0, 0.01)) if float(v) > 0
                 else v) for k, v in seed_cfg.items()}
        c["Kkoz"] = max(1, int(round(float(c["Kkoz"]))))
        dbg = (79.955 + 20.0 * dlog(c, seed_cfg, "wKOZ")
               + 20.0 * dlog(c, seed_cfg, "wL_pos"))
        dbl = 15.0 + 100.0 * dlog(c, seed_cfg, "wL_pos")
        dbg = min(dbg, 79.995)           # whole cloud stays violating
        rows.append({"config": c, "score": 1e5 + 5, "d_BL_min": float(dbl),
                     "d_BG_min": float(dbg), "feasible": False})
    return seed_cfg, rows


def safe_cloud(rng, n=16):
    """Out-of-box anchor, whole cloud SAFE (d_BG >= 80.02) — the near-cell
    regime where v8's sigma mix wrongly kicked in."""
    seed_cfg = mid_config(0.5)
    seed_cfg["wL_vel"] = 5000.0
    rows = [{"config": seed_cfg, "score": 12.0, "d_BL_min": 12.0,
             "d_BG_min": 80.02, "feasible": True}]
    for _ in range(n):
        c = {k: (float(v) * float(rng.lognormal(0, 0.01)) if float(v) > 0
                 else v) for k, v in seed_cfg.items()}
        c["Kkoz"] = max(1, int(round(float(c["Kkoz"]))))
        rows.append({"config": c, "score": 13.0, "d_BL_min": 13.0,
                     "d_BG_min": 80.03, "feasible": True})
    return seed_cfg, rows


def true_anchor(rows):
    near = [o for o in rows if o["d_BG_min"] >= 75.0]
    return min(near, key=lambda o: HINGE(o["d_BL_min"], o["d_BG_min"]))


def main():
    run = load_skill()

    # (a) deficit-scaled ladder: 3 DISTINCT rungs, every per-param move
    # inside the ~12% clip cap, crossing gains scale with the deficit
    reset_state(run)
    rng = np.random.default_rng(7)
    seed_cfg, hist = violating_cloud(rng)
    out = run(n_suggestions=6, evaluate=False, history=hist,
              adaptive=True, boundary=True, merit_anchor=True,
              deficit_ladder=True, seed=30)
    assert out["ok"], out
    note = out.get("note", "")
    assert "deficit-scaled" in note, f"ladder note missing: {note}"
    anchor = true_anchor(hist)
    acfg = anchor["config"]
    deficit = max(0.0, D_BG_SAFE - anchor["d_BG_min"]) + 0.005
    rungs = out["proposed"][:3]
    keys = {tuple(round(float(c[p]), 6) for p in PARAM_NAMES) for c in rungs}
    assert len(keys) == 3, f"rungs collapsed: {rungs}"
    for c in rungs:
        for p in PARAM_NAMES:
            if BOUNDS[p][2] == "integer":
                continue
            move = abs(np.log10(float(c[p])) - np.log10(float(acfg[p])))
            assert move <= 0.051, f"rung exceeds clip cap on {p}: {move:.4f}"
    # planted-model predicted d_BG gain: 20*dlog(wKOZ) + 20*dlog(wL_pos)
    gain = lambda c: (20.0 * dlog(c, acfg, "wKOZ")
                      + 20.0 * dlog(c, acfg, "wL_pos"))
    g1, g2, g3 = (gain(c) for c in rungs)
    assert g1 > deficit * 0.9, f"rung1 does not cross: gain {g1} vs {deficit}"
    assert g2 > g1, f"ladder not monotone: {g1} vs {g2}"
    assert abs(g1 - deficit * 1.5) < deficit * 0.75, \
        f"rung1 gain {g1:.4f} far from target {deficit * 1.5:.4f}"
    print("  (a) deficit-scaled ladder OK")

    # (b) d_BL-aware rung: third rung crosses with LESS predicted d_BL
    # damage than rung1 (planted d_BL depends on wL_pos only)
    cost = lambda c: 100.0 * dlog(c, acfg, "wL_pos")
    assert g3 > deficit * 0.9, f"d_BL-aware rung does not cross: {g3}"
    assert cost(rungs[2]) < cost(rungs[0]) - 1e-9, \
        f"d_BL-aware rung not cheaper: {cost(rungs[2])} vs {cost(rungs[0])}"
    print("  (b) d_BL-aware rung OK")

    # (c) sparse cloud (<12 local pts): no ladder, plain jitter still works
    reset_state(run)
    out = run(n_suggestions=3, evaluate=False, history=hist[:8],
              adaptive=True, boundary=True, merit_anchor=True,
              deficit_ladder=True, seed=31)
    assert out["ok"], out
    assert "deficit-scaled" not in out.get("note", ""), out.get("note")
    print("  (c) sparse fallback OK")

    # (e) weak real-world gradient: the step must SCALE to the cap
    # preserving direction (per-component clipping distorted the direction
    # and lost the crossing — v8 failure), max per-param move == 0.08 dex
    reset_state(run)
    rng = np.random.default_rng(13)
    seed_cfg2 = mid_config(0.5)
    seed_cfg2["wL_vel"] = 5000.0
    hist_w = [{"config": seed_cfg2, "score": 1e5 + 5,
               "d_BL_min": 13.0, "d_BG_min": 79.960, "feasible": False}]
    for _ in range(16):
        c = {k: (float(v) * float(rng.lognormal(0, 0.01)) if float(v) > 0
                 else v) for k, v in seed_cfg2.items()}
        c["Kkoz"] = max(1, int(round(float(c["Kkoz"]))))
        # weak planted gradient (0.4 m/dex like the real far cloud):
        # crossing needs a step far beyond the cap
        dbg = (79.960 + 0.4 * dlog(c, seed_cfg2, "wKOZ")
               + 0.1 * dlog(c, seed_cfg2, "wL_pos"))
        dbg = min(dbg, 79.995)
        hist_w.append({"config": c, "score": 1e5 + 5, "d_BL_min": 13.0,
                       "d_BG_min": float(dbg), "feasible": False})
    out = run(n_suggestions=6, evaluate=False, history=hist_w,
              adaptive=True, boundary=True, merit_anchor=True,
              deficit_ladder=True, seed=33)
    assert out["ok"], out
    assert "deficit-scaled" in out.get("note", ""), out.get("note")
    anchor2 = true_anchor(hist_w)
    ac2 = anchor2["config"]
    r0 = out["proposed"][0]
    moves = {p: np.log10(float(r0[p])) - np.log10(float(ac2[p]))
             for p in PARAM_NAMES if BOUNDS[p][2] != "integer"}
    mx = max(abs(m) for m in moves.values())
    assert abs(mx - 0.08) < 1e-6, f"capped step not at 0.08 dex: {mx}"
    # direction preserved: dominant axis is the planted one (wKOZ) and the
    # weak axis keeps its fitted ratio (~0.25), not a clipped-flat profile
    assert abs(moves["wKOZ"]) == max(abs(m) for m in moves.values())
    ratio = abs(moves["wL_pos"]) / abs(moves["wKOZ"])
    assert ratio < 0.5, f"direction distorted (flat clip profile): {ratio}"
    print("  (e) direction-preserving cap OK")

    # (d) sigma-mix gating: with a SAFE anchor, deficit_ladder must leave
    # the jitter untouched — identical proposals to the no-flag call
    rng = np.random.default_rng(11)
    _, hist_safe = safe_cloud(rng)
    reset_state(run)
    base = run(n_suggestions=4, evaluate=False, history=hist_safe,
               adaptive=True, boundary=True, merit_anchor=True, seed=42)
    reset_state(run)
    v9 = run(n_suggestions=4, evaluate=False, history=hist_safe,
             adaptive=True, boundary=True, merit_anchor=True,
             deficit_ladder=True, seed=42)
    assert base["ok"] and v9["ok"]
    assert base["proposed"] == v9["proposed"], \
        "deficit_ladder changed jitter draws under a SAFE anchor"
    # contrast: v8's gradient_boundary DID alter the draws (the regression)
    reset_state(run)
    v8 = run(n_suggestions=4, evaluate=False, history=hist_safe,
             adaptive=True, boundary=True, merit_anchor=True,
             gradient_boundary=True, seed=42)
    assert v8["proposed"] != base["proposed"], \
        "expected v8 sigma-mix regression to reproduce (test premise broken)"
    print("  (d) sigma-mix gated on violating anchor OK")

    print("PASS — agent_v9 deficit ladder")


if __name__ == "__main__":
    main()
