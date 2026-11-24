"""agent_v11 skill-level tests: crossing-provenance refine gate. v10's
dual-basin mix recovered near (all-safe seed history -> in-box GP finds the
sub-1 m basin) but diluted far: after a rep crosses from a violating basin,
the safe anchor turned the mix on and diverted half the draws away from
refinement (far 4.45 -> 13.22). No d_BL threshold separates the regimes
(far best-safe 0.92-21.6 overlaps near 0.18-15.07); the NEAR-MISS VIOLATING
count does (far 22-30 obs with d_BG in [75,80) vs near 1-7). refine_gate
suppresses the dual mix when that count reaches 10.

No network, no real sims (evaluate=False throughout).

Run directly:
    python tests/test_v11_refine_gate.py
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


def perturbed(rng, seed_cfg):
    c = {k: (float(v) * float(rng.lognormal(0, 0.01)) if float(v) > 0
             else v) for k, v in seed_cfg.items()}
    c["Kkoz"] = max(1, int(round(float(c["Kkoz"]))))
    return c


def crossed_history(rng, n_viol=20, n_safe=6):
    """Far-like post-cross history: a big near-miss violating cloud
    (d_BG 79.94-79.99) plus a few SAFE crossings, best-merit point safe.
    Anchor = the safe crossing at d_BL 14."""
    seed_cfg = mid_config(0.5)
    seed_cfg["wL_vel"] = 5000.0
    rows = []
    for _ in range(n_viol):
        rows.append({"config": perturbed(rng, seed_cfg), "score": 1e5 + 5,
                     "d_BL_min": 15.0, "d_BG_min": 79.97, "feasible": False})
    for i in range(n_safe):
        rows.append({"config": perturbed(rng, seed_cfg), "score": 14.0 + i,
                     "d_BL_min": 14.0 + i, "d_BG_min": 80.05,
                     "feasible": True})
    return rows


def seedsafe_history(rng, n=16):
    """Near-like history: everything safe, no violating cloud."""
    seed_cfg = mid_config(0.5)
    seed_cfg["wL_vel"] = 5000.0
    rows = [{"config": seed_cfg, "score": 12.0, "d_BL_min": 12.0,
             "d_BG_min": 80.02, "feasible": True}]
    for _ in range(n):
        rows.append({"config": perturbed(rng, seed_cfg), "score": 13.0,
                     "d_BL_min": 13.0, "d_BG_min": 80.03, "feasible": True})
    return rows


def split(props):
    oob = [c for c in props if float(c["wL_vel"]) > WLV_HI]
    inbox = [c for c in props
             if all(BOUNDS[p][0] - 1e-9 <= float(c[p]) <= BOUNDS[p][1] + 1e-9
                    for p in PARAM_NAMES)]
    return oob, inbox


def main():
    run = load_skill()
    FLAGS = dict(adaptive=True, boundary=True, merit_anchor=True,
                 deficit_ladder=True, dual_basin=True)

    # (a) crossed provenance (20 near-miss violating obs) + refine_gate:
    # dual mix OFF — every draw jitters the crossed basin, none in-box
    rng = np.random.default_rng(3)
    hist_x = crossed_history(rng)
    reset_state(run)
    out = run(n_suggestions=6, evaluate=False, history=hist_x,
              refine_gate=True, seed=60, **FLAGS)
    assert out["ok"], out
    assert "refine" in out.get("note", ""), out.get("note")
    oob, inbox = split(out["proposed"])
    assert len(inbox) == 0, f"refine gate leaked in-box draws: {len(inbox)}"
    assert len(oob) == len(out["proposed"])
    print("  (a) crossed provenance -> pure refinement OK")

    # (b) seed-safe provenance (no violating cloud) + refine_gate:
    # dual mix stays ON — both basins present (the near recovery)
    rng = np.random.default_rng(5)
    hist_s = seedsafe_history(rng)
    reset_state(run)
    out = run(n_suggestions=6, evaluate=False, history=hist_s,
              refine_gate=True, seed=61, **FLAGS)
    assert out["ok"], out
    assert "dual-basin" in out.get("note", ""), out.get("note")
    oob, inbox = split(out["proposed"])
    assert len(oob) >= 2 and len(inbox) >= 2, \
        f"dual mix suppressed on seed-safe history: {len(oob)}/{len(inbox)}"
    print("  (b) seed-safe provenance -> dual mix stays OK")

    # (c) v10 premise: same crossed history WITHOUT refine_gate keeps the
    # dual mix on (the far dilution this flag exists to stop)
    rng = np.random.default_rng(3)
    hist_x2 = crossed_history(rng)
    reset_state(run)
    out = run(n_suggestions=6, evaluate=False, history=hist_x2,
              seed=60, **FLAGS)
    _, inbox = split(out["proposed"])
    assert len(inbox) >= 2, "premise broken: v10 should mix on crossed hist"
    print("  (c) v10 dilution premise OK")

    print("PASS — agent_v11 refine gate")


if __name__ == "__main__":
    main()
