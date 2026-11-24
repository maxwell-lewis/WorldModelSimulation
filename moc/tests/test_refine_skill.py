"""Offline tests for the refine_to_boundary skill.

The skill line-searches between a keep-out-safe config and a violating (or
merely deeper) config, running each probe through the (enforced, counted)
simulate path, and returns the best keep-out-safe probe. Tests run under
the same install_enforcement harness the experiments use — no network.

Run directly:
    python tests/test_refine_skill.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.study_lib import Recorder, install_enforcement, SimBudgetExceeded
from oracle.evaluate import BOUNDS

SCENARIO = "lqdg"

# Safe endpoint = the banked train config for this scenario (known feasible:
# d_BG >= 80 on the lqdg train scenario). Aggressive endpoint = same config
# with the CBF gains and KOZ weight slashed — the knobs the pilot traces
# showed control the safety/closing trade-off.
AGGRESSIVE_CFG_DELTA = {"cbf_k0": 0.02, "cbf_k1": 0.5, "wKOZ": 1e6}


def _configs():
    import json
    banked = json.loads(
        (ROOT / "results" / "transfer" / "train_best_configs.json").read_text())
    safe = {n: banked["lqdg"][n] for n in BOUNDS}
    aggressive = dict(safe)
    aggressive.update(AGGRESSIVE_CFG_DELTA)
    return safe, aggressive


def _fresh(sim_cap: int):
    from agent.registry import SkillRegistry
    rec = Recorder(SCENARIO, sim_cap=sim_cap, oracle_best=None)
    install_enforcement(rec)
    reg = SkillRegistry(ROOT / "skills")
    reg.load_all()
    return rec, reg


def test_returns_best_safe_probe():
    safe, aggressive = _configs()
    rec, reg = _fresh(sim_cap=10)
    res = reg.invoke("refine_to_boundary", {
        "config_safe": safe, "config_violating": aggressive, "n_steps": 3,
    })
    assert res.get("ok"), res
    assert res["d_BG_min"] >= 80.0, f"returned an unsafe config: {res}"
    assert set(res["best_config"].keys()) == set(BOUNDS)
    assert res["n_sims_used"] <= 3 + 2   # probes + (at most) both endpoints
    assert rec.sim_count == res["n_sims_used"]
    assert "run_id" in res
    assert isinstance(res.get("probes"), list) and res["probes"]
    print("PASS — returns best keep-out-safe probe with run_id")


def test_endpoint_reuse_via_dedup():
    """Endpoints the agent already simulated must not cost extra sims: the
    skill runs them through the same pinned path, so the v2 dedup cache
    absorbs the repeats."""
    safe, aggressive = _configs()
    rec, reg = _fresh(sim_cap=12)
    r1 = reg.invoke("lbg_simulate", safe)
    assert r1.get("ok"), r1
    n0 = rec.sim_count
    res = reg.invoke("refine_to_boundary", {
        "config_safe": safe, "config_violating": aggressive, "n_steps": 2,
    })
    assert res.get("ok"), res
    # safe endpoint was cached -> total new sims <= violating endpoint + probes
    assert rec.sim_count - n0 <= 1 + 2, (
        f"dedup did not absorb the already-run endpoint: used {rec.sim_count - n0}")
    print("PASS — already-simulated endpoint absorbed by dedup")


def test_respects_sim_cap():
    """SimBudgetExceeded must escape the skill (BaseException contract) so
    the harness ends the run rather than the skill eating the cap."""
    safe, aggressive = _configs()
    rec, reg = _fresh(sim_cap=1)
    try:
        reg.invoke("refine_to_boundary", {
            "config_safe": safe, "config_violating": aggressive, "n_steps": 4,
        })
        raise AssertionError("expected SimBudgetExceeded to propagate")
    except SimBudgetExceeded:
        pass
    assert rec.sim_count == 1
    print("PASS — sim cap propagates out of the skill")


def main():
    test_returns_best_safe_probe()
    test_endpoint_reuse_via_dedup()
    test_respects_sim_cap()
    print("\nPASS — refine_to_boundary skill")


if __name__ == "__main__":
    main()
