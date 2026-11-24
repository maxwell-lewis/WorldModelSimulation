"""agent_v10 skill-level tests: dual-basin mix. Under a SAFE out-of-box
anchor the proposal batch splits between unclipped jitter around the anchor
(the crossed/banked basin) and a v5-style clipped shrunk-box GP (the in-box
basin that near's sub-1 m solutions live in — v5 medians 6.49 vs the
jitter-only plateau at 11-13). Violating anchors keep the v9 deficit-ladder
path byte-identical.

No network, no real sims (evaluate=False throughout).

Run directly:
    python tests/test_v10_dual_basin.py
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

WLV_HI = BOUNDS["wL_vel"][1]           # 100.0 — box max, seed sits at 5000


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


def safe_cloud(rng, n=16):
    """Out-of-box anchor, whole cloud SAFE — the near-cell regime."""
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


def violating_cloud(rng, n=16):
    seed_cfg = mid_config(0.5)
    seed_cfg["wL_vel"] = 5000.0
    rows = [{"config": seed_cfg, "score": 1e5 + 5,
             "d_BL_min": 15.0, "d_BG_min": 79.955, "feasible": False}]
    for _ in range(n):
        c = {k: (float(v) * float(rng.lognormal(0, 0.01)) if float(v) > 0
                 else v) for k, v in seed_cfg.items()}
        c["Kkoz"] = max(1, int(round(float(c["Kkoz"]))))
        dbg = (79.955 + 20.0 * dlog(c, seed_cfg, "wKOZ")
               + 20.0 * dlog(c, seed_cfg, "wL_pos"))
        rows.append({"config": c, "score": 1e5 + 5, "d_BL_min": 15.0,
                     "d_BG_min": float(min(dbg, 79.995)), "feasible": False})
    return seed_cfg, rows


def main():
    run = load_skill()

    # (a) SAFE out-of-box anchor + dual_basin: batch contains BOTH basins —
    # jitter configs stay out-of-box (wL_vel ~5000), GP-box configs are
    # fully inside BOUNDS
    rng = np.random.default_rng(23)
    _, hist = safe_cloud(rng)
    reset_state(run)
    out = run(n_suggestions=6, evaluate=False, history=hist,
              adaptive=True, boundary=True, merit_anchor=True,
              deficit_ladder=True, dual_basin=True, seed=50)
    assert out["ok"], out
    assert "dual-basin" in out.get("note", ""), out.get("note")
    props = out["proposed"]
    oob = [c for c in props if float(c["wL_vel"]) > WLV_HI]
    inbox = [c for c in props
             if all(BOUNDS[p][0] - 1e-9 <= float(c[p]) <= BOUNDS[p][1] + 1e-9
                    for p in PARAM_NAMES)]
    assert len(oob) >= 2, f"jitter half missing: {len(oob)}/{len(props)}"
    assert len(inbox) >= 2, f"in-box half missing: {len(inbox)}/{len(props)}"
    print("  (a) dual-basin split OK")

    # (b) violating anchor: dual_basin must be a NO-OP — proposals identical
    # to the v9 deficit-ladder call
    rng = np.random.default_rng(29)
    _, hist_v = violating_cloud(rng)
    reset_state(run)
    v9 = run(n_suggestions=6, evaluate=False, history=hist_v,
             adaptive=True, boundary=True, merit_anchor=True,
             deficit_ladder=True, seed=51)
    reset_state(run)
    v10 = run(n_suggestions=6, evaluate=False, history=hist_v,
              adaptive=True, boundary=True, merit_anchor=True,
              deficit_ladder=True, dual_basin=True, seed=51)
    assert v9["ok"] and v10["ok"]
    assert v9["proposed"] == v10["proposed"], \
        "dual_basin changed the violating-anchor (deficit ladder) path"
    print("  (b) violating-anchor path unchanged OK")

    # (c) without dual_basin the safe-anchor batch is jitter-only
    # (the v9 near plateau this flag exists to fix)
    rng = np.random.default_rng(23)
    _, hist2 = safe_cloud(rng)
    reset_state(run)
    base = run(n_suggestions=6, evaluate=False, history=hist2,
               adaptive=True, boundary=True, merit_anchor=True,
               deficit_ladder=True, seed=50)
    assert all(float(c["wL_vel"]) > WLV_HI for c in base["proposed"]), \
        "premise broken: v9 safe-anchor batch should be jitter-only"
    print("  (c) v9 jitter-only premise OK")

    print("PASS — agent_v10 dual-basin mix")


if __name__ == "__main__":
    main()
