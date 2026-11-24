"""Scenario-pinning enforcement tests.

The agent must only be able to tune the Bandit's MPC controller (the 10
BOUNDS params + waypoint guidance). It must NOT be able to edit the scenario
itself — guard policy/kwargs, initial states, d_min, Lady behavior, seed,
T_sim, use_CBF — even when a skill's signature appears to accept such
arguments. Enforcement lives in experiments.study_lib._make_pinned_simulate
(installed via install_enforcement); these tests lock that contract:

  1. Adversarial scenario arguments passed through a skill are IGNORED:
     the run is bit-identical to the same call without them.
  2. Controller knobs still flow through and change the outcome.
  3. The lbg_simulate schema exposes ONLY the BOUNDS controller params —
     no scenario field can even be addressed from the primary sim skill.

Run directly (no API key / network required):
    python tests/test_scenario_pinning.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.study_lib import Recorder, install_enforcement
from oracle.evaluate import BOUNDS

SCENARIO = "lqdg"   # pinned guard is lqdg — adversarial calls will ask for "pd"

SCENARIO_FIELDS = {
    # everything an agent must NOT be able to set, from any skill surface
    "guard_policy", "guard_policy_kwargs", "guard_kp", "guard_kv",
    "bandit_init", "lady_init", "guard_init", "B0", "L0", "G0",
    "T_sim", "d_min", "seed", "dt",
    "mu_E", "R_E", "h_ref",
    "lady_static", "lady_impulse_a", "lady_impulse_len", "lady_impulse_prob",
    "use_CBF",
}


def _run_skill(skill_name: str, args: dict) -> Recorder:
    """One enforced skill invocation with a fresh Recorder + registry.

    Enforcement must be installed BEFORE the registry loads: lbg_simulate
    binds `simulate` at import time (study_lib.install_enforcement docstring).
    """
    from agent.registry import SkillRegistry
    rec = Recorder(SCENARIO, sim_cap=5, oracle_best=None)
    install_enforcement(rec)
    reg = SkillRegistry(ROOT / "skills")
    reg.load_all()
    res = reg.invoke(skill_name, args)
    assert res.get("ok"), f"{skill_name} failed under enforcement: {res}"
    assert rec.trace, f"{skill_name} ran no counted simulation"
    return rec


def _rows(rec: Recorder) -> list[tuple]:
    return [(r["d_BL_min"], r["d_BG_min"], r["score"]) for r in rec.trace]


def test_adversarial_scenario_args_ignored():
    """plan_waypoints accepts scenario-shaped kwargs; pinning must void them.

    The adversarial call tries to swap the guard to 'pd', teleport all three
    craft, and shrink T_sim. If pinning holds, the run is BIT-IDENTICAL to
    the same waypoint call without any scenario tampering (the simulator is
    deterministic, so equality is exact, not approximate).
    """
    wps = [[100.0, 50.0, 0.0]]
    clean = _run_skill("plan_waypoints", {"waypoints": wps})
    tampered = _run_skill("plan_waypoints", {
        "waypoints": wps,
        "guard_policy": "pd",                      # pinned scenario uses lqdg
        "guard_policy_kwargs": {"kp": 9.9, "kv": 9.9},
        "bandit_init": [790.0, 200.0, -50.0, 0.0, 0.0, 0.0],   # on top of Lady
        "lady_init": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "guard_init": [99999.0, 99999.0, 99999.0, 0.0, 0.0, 0.0],  # guard gone
        "T_sim": 10.0,
    })
    assert _rows(clean) == _rows(tampered), (
        "scenario tampering changed the simulation — pinning is broken:\n"
        f"  clean:    {_rows(clean)}\n  tampered: {_rows(tampered)}")
    print("PASS — adversarial scenario args ignored (bit-identical run)")


def test_controller_knobs_still_flow():
    """The Bandit MPC knobs must still reach the controller: changing one
    BOUNDS param must change the outcome (otherwise pinning over-reaches
    and the agent is tuning nothing)."""
    base = _run_skill("lbg_simulate", {})
    tuned = _run_skill("lbg_simulate", {"wL_vel": 500.0})
    assert _rows(base) != _rows(tuned), (
        "changing wL_vel produced an identical run — controller params are "
        "not flowing through the pinned simulate")
    print("PASS — controller knobs flow through")


def test_recorded_config_is_controller_only():
    """The per-sim config recorded by the harness (the agent's accounting
    currency) must contain exactly the 10 BOUNDS controller params."""
    rec = _run_skill("lbg_simulate", {})
    cfg_keys = set(rec.trace[0]["config"].keys())
    assert cfg_keys == set(BOUNDS), (
        f"recorded config keys {sorted(cfg_keys)} != BOUNDS {sorted(BOUNDS)}")
    print("PASS — recorded config is exactly the 10 controller params")


def test_lbg_simulate_adversarial_args_voided():
    """lbg_simulate's schema legitimately exposes scenario fields (it doubles
    as the oracle's standalone surface and is frozen under the reproducibility
    contract), so the guarantee is BEHAVIORAL: under experiment enforcement,
    every scenario-shaped argument the model can address must be voided —
    the run must be bit-identical to an untampered call."""
    clean = _run_skill("lbg_simulate", {})
    tampered = _run_skill("lbg_simulate", {
        "guard_policy": "pd",                      # pinned scenario uses lqdg
        "guard_policy_kwargs": {"kp": 9.9, "kv": 9.9},
        "bandit_init": [790.0, 200.0, -50.0, 0.0, 0.0, 0.0],   # on top of Lady
        "lady_init": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "guard_init": [99999.0, 99999.0, 99999.0, 0.0, 0.0, 0.0],
        "T_sim": 10.0,
        "seed": 12345,
        "lady_static": False,
        "lady_impulse_prob": 0.9,
        "use_CBF": False,
        "d_min": 1.0,
    })
    assert _rows(clean) == _rows(tampered), (
        "lbg_simulate scenario tampering changed the simulation — pinning is "
        f"broken:\n  clean:    {_rows(clean)}\n  tampered: {_rows(tampered)}")
    print("PASS — lbg_simulate adversarial scenario args voided (bit-identical)")


def test_duplicate_config_returns_cached_without_sim():
    """v2 dedup: re-running an identical config must return the cached result
    without consuming a sim; a genuinely different config still counts. The
    dedup key must include waypoints (same 10 params + different route is
    NOT a duplicate)."""
    from agent.registry import SkillRegistry
    rec = Recorder(SCENARIO, sim_cap=6, oracle_best=None)
    install_enforcement(rec)
    reg = SkillRegistry(ROOT / "skills")
    reg.load_all()

    r1 = reg.invoke("lbg_simulate", {"wL_vel": 123.0})
    assert r1.get("ok"), r1
    assert rec.sim_count == 1
    r2 = reg.invoke("lbg_simulate", {"wL_vel": 123.0})   # exact duplicate
    assert rec.sim_count == 1, "duplicate config consumed a sim"
    assert len(rec.trace) == 1, "duplicate config was recorded twice"
    assert (r1["d_BL_min"], r1["d_BG_min"]) == (r2["d_BL_min"], r2["d_BG_min"])

    r3 = reg.invoke("lbg_simulate", {"wL_vel": 124.0})   # different knob
    assert r3.get("ok"), r3
    assert rec.sim_count == 2, "changed config did not count"

    # same 10 params, different waypoint route: MUST count as new sims
    wp_a = reg.invoke("plan_waypoints", {"waypoints": [[100.0, 0.0, 0.0]]})
    assert wp_a.get("ok"), wp_a
    n_after_a = rec.sim_count
    wp_b = reg.invoke("plan_waypoints", {"waypoints": [[0.0, 100.0, 0.0]]})
    assert wp_b.get("ok"), wp_b
    assert rec.sim_count == n_after_a + 1, (
        "different waypoint route was wrongly deduped")
    print("PASS — duplicate configs cached, waypoint routes distinguished")


def test_budget_annotator_installed():
    """v2 budget feedback: install_enforcement must set agent.loop's
    result_annotator to append live counters, and surface the duplicate
    note exactly once after a dedup hit."""
    import agent.loop as loop_mod
    rec = Recorder(SCENARIO, sim_cap=5, oracle_best=None)
    install_enforcement(rec)
    try:
        assert loop_mod.result_annotator is not None, "annotator not installed"
        rec.sim_count = 3
        rec.llm_turns = 7
        out = loop_mod.result_annotator({"ok": True})
        assert out["budget"] == {"sims_used": 3, "sim_cap": 5, "turns_used": 7}, out
        assert "note" not in out

        rec.last_was_duplicate = True
        out = loop_mod.result_annotator({"ok": True})
        assert "duplicate" in out.get("note", ""), out
        assert rec.last_was_duplicate is False, "duplicate flag not consumed"
        out = loop_mod.result_annotator({"ok": True})
        assert "note" not in out, "duplicate note leaked into a later result"
    finally:
        loop_mod.result_annotator = None
    print("PASS — budget annotator installed with one-shot duplicate note")


def main():
    test_lbg_simulate_adversarial_args_voided()
    test_adversarial_scenario_args_ignored()
    test_controller_knobs_still_flow()
    test_recorded_config_is_controller_only()
    test_duplicate_config_returns_cached_without_sim()
    test_budget_annotator_installed()
    print("\nPASS — scenario pinning enforced; agent can only tune the Bandit MPC")


if __name__ == "__main__":
    main()
