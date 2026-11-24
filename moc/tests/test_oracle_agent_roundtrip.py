"""Oracle/skill measurement-validity test.

Confirms that calling the lbg_simulate skill with the oracle's best_config
reproduces the oracle's reported (d_BL_min, d_BG_min) byte-for-byte.

This is the acceptance criterion for the BOUNDS-drift refactor: if any
scenario fails the 1e-6 assertion, the oracle's search space and the skill's
exposed parameters have drifted again.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import importlib.util

from oracle.evaluate import BOUNDS, SCENARIOS, evaluate
from lbg_core.simulate import Params


def _load_skill():
    spec = importlib.util.spec_from_file_location(
        "lbg_simulate_skill", ROOT / "skills" / "lbg_simulate" / "skill.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_via_skill(skill_mod, best_config: dict, scenario_name: str) -> dict:
    """Invoke the skill the way the agent would: pass all BOUNDS params as
    kwargs, plus the scenario fields explicitly so the skill builds Params
    identical to oracle.evaluate._params_from_config()."""
    scen = SCENARIOS[scenario_name]
    kwargs = {
        # All 10 BOUNDS knobs:
        **{name: best_config[name] for name in BOUNDS},
        # Scenario:
        "guard_policy": scen["guard_policy"],
        "guard_policy_kwargs": dict(scen.get("guard_policy_kwargs", {})),
        "d_min": scen["d_min"],
        # ICs:
        "bandit_init": list(scen["B0"]),
        "lady_init":   list(scen["L0"]),
        "guard_init":  list(scen["G0"]),
        # Deterministic-Lady simplifications applied by evaluate():
        "lady_static": True,
        "lady_impulse_prob": 0.0,
        "seed": 7,  # evaluate() uses seed = 7 + s with s=0 when n_seeds=1
    }
    return skill_mod.run(**kwargs)


def _per_param_diff(skill_mod, best_config: dict, scenario_name: str) -> dict:
    """Build a Params via both paths and diff every BOUNDS field. Used only
    when the d_BL/d_BG assertion fails — it pinpoints the drift."""
    scen = SCENARIOS[scenario_name]
    # Oracle path:
    from oracle.evaluate import _params_from_config
    p_oracle = _params_from_config(best_config, scen, seed=7)
    # Skill path:
    p_skill = Params(
        T_sim=900.0,
        use_CBF=True,
        lady_impulse_prob=0.0,
        lady_static=True,
        seed=7,
        guard_kp=2.0e-4,
        guard_policy=scen["guard_policy"],
        guard_policy_kwargs=dict(scen.get("guard_policy_kwargs", {})),
    )
    p_skill.d_min = scen["d_min"]
    for name in BOUNDS:
        if name in best_config:
            _, _, scale = BOUNDS[name]
            val = best_config[name]
            if scale == "integer":
                val = int(val)
            setattr(p_skill, name, val)
    diffs = {}
    for name in BOUNDS:
        a, b = getattr(p_oracle, name), getattr(p_skill, name)
        if a != b:
            diffs[name] = (a, b)
    return diffs


def _check_scenario(skill_mod, scenario_name: str, best_config: dict,
                    oracle_summary: dict, tol: float = 1e-6) -> bool:
    print(f"\n=== {scenario_name} ===")
    a = evaluate(best_config, scenario_name, objective="constrained")
    b = _run_via_skill(skill_mod, best_config, scenario_name)

    print(f"  oracle  evaluate(): d_BL_min={a['d_BL_min']:.6f}  d_BG_min={a['d_BG_min']:.6f}  raw_score={a['raw_score']:.3f}")
    print(f"  skill   run():      d_BL_min={b['d_BL_min']:.6f}  d_BG_min={b['d_BG_min']:.6f}  score={b['score']:.3f}")
    print(f"  recorded best:      d_BL_min={oracle_summary['best_d_BL_min']:.6f}  d_BG_min={oracle_summary['best_d_BG_min']:.6f}")

    dL = abs(a["d_BL_min"] - b["d_BL_min"])
    dG = abs(a["d_BG_min"] - b["d_BG_min"])
    ok = dL < tol and dG < tol
    if ok:
        print(f"  PASS  |ΔdBL|={dL:.2e}  |ΔdBG|={dG:.2e}")
    else:
        print(f"  FAIL  |ΔdBL|={dL:.2e}  |ΔdBG|={dG:.2e}  (tol={tol})")
        diffs = _per_param_diff(skill_mod, best_config, scenario_name)
        if diffs:
            print("  Per-param drift (oracle_value vs skill_value):")
            for name, (oa, ob) in diffs.items():
                print(f"    {name:<18} oracle={oa!r}  skill={ob!r}")
        else:
            print("  Per-param check: all Params fields agree — drift is elsewhere.")
    return ok


def main() -> int:
    summary_path = ROOT / "oracle_results" / "summary.json"
    if not summary_path.exists():
        print(f"oracle_results/summary.json not found at {summary_path}")
        return 2

    summary = json.loads(summary_path.read_text())
    scenarios_to_test = ["lqdg_hybrid", "lqdg", "lqdg_defender_easy", "pd", "hj_reachability"]

    skill_mod = _load_skill()
    print(f"Loaded skill from {skill_mod.__file__}")
    print(f"BOUNDS keys: {sorted(BOUNDS)}")
    print(f"Skill schema keys: {sorted(skill_mod.PARAMETERS['properties'].keys())}")

    results: dict[str, bool] = {}
    for name in scenarios_to_test:
        scen_summary = summary["scenarios"].get(name)
        if scen_summary is None:
            print(f"\n=== {name} ===\n  SKIP — not in summary.json")
            continue
        if "best_config" not in scen_summary:
            print(f"\n=== {name} ===\n  SKIP — no best_config (oracle did not finish)")
            continue
        results[name] = _check_scenario(
            skill_mod, name, scen_summary["best_config"], scen_summary
        )

    print("\n=== summary ===")
    for k, v in results.items():
        print(f"  {k:<22} {'PASS' if v else 'FAIL'}")

    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
