"""suggest_next_config surrogate skill: proposals in-bounds, out-of-box history
filtered, sparse-history fallback, and — critically — sim accounting through the
harness's pinned simulate (no evaluate() bypass, budget clamp respected).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.registry import SkillRegistry
from oracle.evaluate import BOUNDS, PARAM_NAMES
import experiments.study_lib as study_lib
from experiments.study_lib import Recorder, install_enforcement
from lbg_core import obs_log


def load_skill():
    reg = SkillRegistry(ROOT / "skills")
    reg.load_all()
    skill = reg.skills["suggest_next_config"]
    return skill.run_fn


def reset_state(run_fn):
    obs_log.reset()
    run_fn.__globals__["_LOCAL_OBS"].clear()


def in_bounds(cfg: dict) -> bool:
    return all(BOUNDS[n][0] <= float(cfg[n]) <= BOUNDS[n][1] for n in PARAM_NAMES)


def mid_config(scale_pos: float = 0.5) -> dict:
    cfg = {}
    for n, (lo, hi, scale) in BOUNDS.items():
        v = lo + scale_pos * (hi - lo)
        cfg[n] = int(round(v)) if scale == "integer" else float(v)
    return cfg


def fake_history(n: int) -> list[dict]:
    rows = []
    for i in range(n):
        cfg = mid_config(0.2 + 0.6 * i / max(1, n - 1))
        rows.append({"config": cfg, "score": 1e5 + 10.0 * i,
                     "d_BL_min": 50.0 + i, "d_BG_min": 70.0, "feasible": False})
    return rows


class FakeLogs:
    def __init__(self, d_bl: float, d_bg: float):
        self.d_BL = np.array([d_bl, d_bl + 1.0])
        self.d_BG = np.array([d_bg, d_bg + 1.0])


def main() -> None:
    run = load_skill()

    # (a) GP branch: >=4 in-bounds history -> n proposals, in-bounds, no dups
    reset_state(run)
    hist = fake_history(6)
    out = run(n_suggestions=3, evaluate=False, history=hist, seed=0)
    assert out["ok"], out
    assert len(out["proposed"]) == 3
    hist_keys = {tuple(round(float(h["config"][n]), 6) for n in PARAM_NAMES)
                 for h in hist}
    for cfg in out["proposed"]:
        assert in_bounds(cfg), f"proposal out of BOUNDS: {cfg}"
        assert isinstance(cfg["Kkoz"], int)
        key = tuple(round(float(cfg[n]), 6) for n in PARAM_NAMES)
        assert key not in hist_keys, "proposal duplicates history"
    assert out["n_history_used"] == 6
    print("  (a) GP branch OK")

    # (a2) fixed_params pinned in every proposal
    out = run(n_suggestions=3, evaluate=False, history=hist,
              fixed_params={"gammaK": 0.5}, seed=0)
    assert out["ok"], out
    assert all(abs(c["gammaK"] - 0.5) < 1e-12 for c in out["proposed"])
    bad = run(n_suggestions=1, evaluate=False, history=hist,
              fixed_params={"nope": 1.0})
    assert not bad["ok"] and "nope" in bad["error"]
    print("  (a2) fixed_params OK")

    # (b) out-of-bounds history point filtered from fit, no crash
    reset_state(run)
    oob = dict(mid_config(0.5))
    oob["wL_vel"] = 5000.0   # banked seeds legitimately exceed the box
    hist_b = fake_history(5) + [{"config": oob, "score": 42.0}]
    out = run(n_suggestions=2, evaluate=False, history=hist_b, seed=1)
    assert out["ok"], out
    assert out["n_history_used"] == 5
    assert out["n_history_out_of_bounds"] == 1
    print("  (b) out-of-bounds filter OK")

    # (c) sparse history -> space-sampling fallback, still valid configs
    reset_state(run)
    out = run(n_suggestions=3, evaluate=False, history=fake_history(2), seed=2)
    assert out["ok"], out
    assert "note" in out and "in-bounds observations" in out["note"]
    assert len(out["proposed"]) == 3
    assert all(in_bounds(c) for c in out["proposed"])
    print("  (c) sparse-history fallback OK")

    # (e) shrunk box: proposals confined to shrink×range around center
    reset_state(run)
    import math
    center = mid_config(0.5)
    shrink = 0.2
    out = run(n_suggestions=4, evaluate=False, history=fake_history(6),
              center_config=center, shrink=shrink, seed=6)
    assert out["ok"], out
    assert "search_box" in out
    for cfg in out["proposed"]:
        for n, (lo, hi, scale) in BOUNDS.items():
            v, c = float(cfg[n]), min(max(float(center[n]), lo), hi)
            if scale == "log":
                half = shrink * (math.log10(hi) - math.log10(lo)) / 2
                assert abs(math.log10(v) - math.log10(c)) <= half + 1e-9, \
                    f"{n}={v} outside log shrunk box around {c}"
            elif scale == "linear":
                half = shrink * (hi - lo) / 2
                assert abs(v - c) <= half + 1e-9, \
                    f"{n}={v} outside shrunk box around {c}"
            else:
                half = shrink * (hi - lo) / 2
                assert abs(v - c) <= half + 1.0, \
                    f"{n}={v} outside integer shrunk box around {c}"
    print("  (e) shrunk-box proposals OK")

    # (f) out-of-box center is clipped into the full box
    reset_state(run)
    center_oob = mid_config(0.5)
    center_oob["wL_vel"] = 5000.0     # box max is 100
    out = run(n_suggestions=3, evaluate=False, history=fake_history(6),
              center_config=center_oob, shrink=0.2, seed=7)
    assert out["ok"], out
    hi = BOUNDS["wL_vel"][1]
    assert all(float(c["wL_vel"]) <= hi + 1e-9 for c in out["proposed"]), \
        "out-of-box center not clipped"
    bad = run(n_suggestions=1, evaluate=False, center_config={"nope": 1})
    assert not bad["ok"] and "center_config" in bad["error"]
    print("  (f) clipped center OK")

    # (g) adaptive widen-on-plateau: tight around best safe, doubles on
    # plateau, resets on improvement / new run
    reset_state(run)
    adapt = run.__globals__["_ADAPT"]
    adapt.update(prev_best=None, shrink=0.3, n_obs=0)
    safe_hist = fake_history(5)
    safe_hist.append({"config": mid_config(0.55), "score": 200.0,
                      "d_BL_min": 20.0, "d_BG_min": 90.0, "feasible": True})
    out = run(n_suggestions=2, evaluate=False, history=safe_hist,
              adaptive=True, seed=8)
    assert out["ok"], out
    assert out["adaptive"]["shrink"] == 0.3 and \
        out["adaptive"]["center"] == "best_safe", out["adaptive"]
    # same history again -> plateau -> widen to 0.6
    out = run(n_suggestions=2, evaluate=False, history=safe_hist,
              adaptive=True, seed=9)
    assert out["adaptive"]["shrink"] == 0.6, out["adaptive"]
    # again -> 1.0 = global
    out = run(n_suggestions=2, evaluate=False, history=safe_hist,
              adaptive=True, seed=10)
    assert out["adaptive"]["shrink"] == 1.0 and \
        out["adaptive"]["center"] == "global", out["adaptive"]
    # improvement (better safe point) -> reset tight
    improved = safe_hist + [{"config": mid_config(0.42), "score": 150.0,
                             "d_BL_min": 12.0, "d_BG_min": 91.0,
                             "feasible": True}]
    out = run(n_suggestions=2, evaluate=False, history=improved,
              adaptive=True, seed=11)
    assert out["adaptive"]["shrink"] == 0.3, out["adaptive"]
    # no safe point at all -> global
    adapt.update(prev_best=None, shrink=0.3, n_obs=0)
    out = run(n_suggestions=2, evaluate=False, history=fake_history(5),
              adaptive=True, seed=12)
    assert out["adaptive"]["shrink"] == 1.0, out["adaptive"]
    print("  (g) adaptive widen-on-plateau OK")

    # (h) boundary-aware adaptive: near-miss violator anchors a tight
    # boundary-crossing box instead of triggering global
    reset_state(run)
    adapt = run.__globals__["_ADAPT"]
    adapt.update(prev_best=None, shrink=0.3, n_obs=0)
    near_miss_hist = fake_history(5)   # all d_BG=70 (deep violators)
    near_miss_hist.append({"config": mid_config(0.57), "score": 1e5 + 5,
                           "d_BL_min": 16.1, "d_BG_min": 79.95,
                           "feasible": False})
    # safe-only mode: no safe point -> global
    out = run(n_suggestions=2, evaluate=False, history=near_miss_hist,
              adaptive=True, seed=13)
    assert out["adaptive"]["shrink"] == 1.0, out["adaptive"]
    # boundary mode: near-miss anchor -> shrink 0.15
    adapt.update(prev_best=None, shrink=0.3, n_obs=0)
    out = run(n_suggestions=2, evaluate=False, history=near_miss_hist,
              adaptive=True, boundary=True, seed=14)
    assert out["adaptive"]["shrink"] == 0.15, out["adaptive"]
    assert out["adaptive"]["center"] == "near_safe_violating", out["adaptive"]
    assert out["adaptive"]["mode"] == "boundary"
    # proposals hug the near-miss config (tight box)
    anchor = near_miss_hist[-1]["config"]
    for cfg in out["proposed"]:
        for n, (lo, hi, scale) in BOUNDS.items():
            if scale != "linear":
                continue
            c = min(max(float(anchor[n]), lo), hi)
            assert abs(float(cfg[n]) - c) <= 0.15 * (hi - lo) / 2 + 1e-9
    # once a SAFE point exists, boundary mode anchors on it like v5
    adapt.update(prev_best=None, shrink=0.3, n_obs=0)
    safe_now = near_miss_hist + [{"config": mid_config(0.62),
                                  "score": 15.0, "d_BL_min": 15.0,
                                  "d_BG_min": 80.5, "feasible": True}]
    out = run(n_suggestions=2, evaluate=False, history=safe_now,
              adaptive=True, boundary=True, seed=15)
    assert out["adaptive"]["center"] == "best_safe", out["adaptive"]
    assert out["adaptive"]["shrink"] == 0.3, out["adaptive"]
    print("  (h) boundary-aware adaptive OK")

    # (i) out-of-box anchor -> UNCLIPPED jitter, not a clipped GP box
    reset_state(run)
    adapt.update(prev_best=None, shrink=0.3, n_obs=0)
    oob_anchor = mid_config(0.5)
    oob_anchor["wL_vel"] = 5000.0     # box max 100 — banked-seed regime
    hist_i = fake_history(5)
    hist_i.append({"config": oob_anchor, "score": 1e5 + 5,
                   "d_BL_min": 16.1, "d_BG_min": 79.95, "feasible": False})
    out = run(n_suggestions=4, evaluate=False, history=hist_i,
              adaptive=True, boundary=True, seed=16)
    assert out["ok"], out
    assert out["adaptive"]["center"] == "out_of_box_jitter", out["adaptive"]
    assert "UNCLIPPED" in out.get("note", ""), out.get("note")
    hi_wlv = BOUNDS["wL_vel"][1]
    for cfg in out["proposed"]:
        v = float(cfg["wL_vel"])
        assert v > hi_wlv, f"jitter clipped wL_vel to box: {v}"
        assert 5000 * 0.9 <= v <= 5000 * 1.1, f"jitter too wide: {v}"
    print("  (i) out-of-box unclipped jitter OK")

    # (j) merit anchor: violating seed with better hinge merit outranks a
    # worse safe config (v6 far failure mode)
    reset_state(run)
    adapt.update(prev_best=None, shrink=0.3, n_obs=0)
    seed_cfg = mid_config(0.5); seed_cfg["wL_vel"] = 5000.0
    hist_j = fake_history(4)
    hist_j.append({"config": seed_cfg, "score": 1e5 + 5,          # merit ~23.9
                   "d_BL_min": 18.5, "d_BG_min": 79.96, "feasible": False})
    hist_j.append({"config": mid_config(0.63), "score": 52.0,     # merit 52
                   "d_BL_min": 52.0, "d_BG_min": 85.0, "feasible": True})
    # safe-first (v6): anchors the safe 52 config
    out = run(n_suggestions=2, evaluate=False, history=hist_j,
              adaptive=True, boundary=True, seed=17)
    assert out["adaptive"]["center"] == "best_safe", out["adaptive"]
    # merit anchor (v7): violating seed wins -> unclipped jitter around it
    adapt.update(prev_best=None, shrink=0.3, n_obs=0)
    out = run(n_suggestions=2, evaluate=False, history=hist_j,
              adaptive=True, boundary=True, merit_anchor=True, seed=18)
    assert out["adaptive"]["center"] == "out_of_box_jitter", out["adaptive"]
    assert all(float(c["wL_vel"]) > 100 for c in out["proposed"])
    # and once the safe config is BETTER by merit, it anchors normally
    adapt.update(prev_best=None, shrink=0.3, n_obs=0)
    hist_j2 = hist_j + [{"config": mid_config(0.68), "score": 9.0,
                         "d_BL_min": 9.0, "d_BG_min": 86.0, "feasible": True}]
    out = run(n_suggestions=2, evaluate=False, history=hist_j2,
              adaptive=True, boundary=True, merit_anchor=True, seed=19)
    assert out["adaptive"]["center"] == "best_safe", out["adaptive"]
    print("  (j) merit anchor OK")

    # (k) gradient boundary crossing: linear d_BG cloud -> +grad ladder steps
    reset_state(run)
    adapt.update(prev_best=None, shrink=0.3, n_obs=0)
    import numpy as _np
    rng = _np.random.default_rng(0)
    seed_cfg = mid_config(0.5); seed_cfg["wL_vel"] = 5000.0
    hist_k = [{"config": seed_cfg, "score": 1e5 + 5,
               "d_BL_min": 18.5, "d_BG_min": 79.96, "feasible": False}]
    # synthetic local cloud: d_BG rises with log10(wKOZ) (planted gradient)
    for _ in range(16):
        c = {k: (float(v) * float(rng.lognormal(0, 0.01)) if float(v) > 0
                 else v) for k, v in seed_cfg.items()}
        c["Kkoz"] = max(1, int(round(float(c["Kkoz"]))))
        dbg = 79.90 + 20.0 * (_np.log10(c["wKOZ"]) - _np.log10(seed_cfg["wKOZ"]))
        dbg = min(dbg, 79.99)          # keep the whole cloud violating
        hist_k.append({"config": c, "score": 1e5 + 5, "d_BL_min": 18.5,
                       "d_BG_min": float(dbg), "feasible": False})
    out = run(n_suggestions=5, evaluate=False, history=hist_k,
              adaptive=True, boundary=True, merit_anchor=True,
              gradient_boundary=True, seed=20)
    assert out["ok"], out
    assert "+grad(d_BG)" in out.get("note", ""), out.get("note")
    # first proposals = gradient steps: wKOZ must move UP (planted direction)
    anchor_wkoz = None
    best = min((h for h in hist_k if h["d_BG_min"] >= 75),
               key=lambda o: o["d_BL_min"] + 10*max(0, 80.5-o["d_BG_min"]))
    anchor_wkoz = float(best["config"]["wKOZ"])
    g0 = float(out["proposed"][0]["wKOZ"])
    assert g0 > anchor_wkoz, f"gradient step did not raise wKOZ: {g0} vs {anchor_wkoz}"
    # sparse cloud -> no gradient candidates, plain jitter note
    adapt.update(prev_best=None, shrink=0.3, n_obs=0)
    out = run(n_suggestions=3, evaluate=False, history=hist_k[:6],
              adaptive=True, boundary=True, merit_anchor=True,
              gradient_boundary=True, seed=21)
    assert "+grad(d_BG)" not in out.get("note", "")
    print("  (k) gradient boundary crossing OK")

    # (d) accounting: evaluation flows through the PINNED simulate — counted,
    # recorded, clamped. Fake the underlying simulator for speed.
    reset_state(run)
    rec = Recorder("pd", sim_cap=5, oracle_best=None)
    install_enforcement(rec)
    calls = {"n": 0}

    def fake_orig(params, B0=None, L0=None, G0=None, verbose=False):
        calls["n"] += 1
        return FakeLogs(30.0 - calls["n"], 90.0), 900.0 + calls["n"]

    orig = study_lib._ORIG_SIMULATE
    study_lib._ORIG_SIMULATE = fake_orig
    try:
        out = run(n_suggestions=3, evaluate=True, history=fake_history(6),
                  seed=3)
        assert out["ok"], out
        assert out["n_sims_used"] == 3
        assert rec.sim_count == 3, f"sim_count={rec.sim_count} (bypass?)"
        assert len(rec.trace) == 3
        assert calls["n"] == 3
        assert len(out["evaluated"]) == 3
        assert all("run_id" in r for r in out["evaluated"])
        assert "best_config" in out

        # clamp: only 2 sims left in the cap of 5
        out2 = run(n_suggestions=6, evaluate=True, seed=4)
        assert out2["ok"], out2
        assert out2["n_sims_used"] == 2, out2["n_sims_used"]
        assert rec.sim_count == 5

        # exhausted: proposals only, zero sims
        out3 = run(n_suggestions=2, evaluate=True, seed=5)
        assert out3["ok"], out3
        assert out3["n_sims_used"] == 0
        assert "budget exhausted" in out3.get("note", "")
        assert rec.sim_count == 5
    finally:
        study_lib._ORIG_SIMULATE = orig
        import lbg_core.simulate as _sim_mod
        _sim_mod.simulate = orig
        import agent.loop as _loop
        _loop.result_annotator = None
        study_lib.ACTIVE_RECORDER = None
        reset_state(run)
    print("  (d) pinned-path accounting + clamp OK")

    print("test_suggest_next_config: ALL PASS")


if __name__ == "__main__":
    main()
