"""
Benchmark harness: run a battery of scenarios and compare the mixture
architecture against a single-agent baseline.

Each scenario is a dict with goal, expected difficulty, expected solver
("any", "tactician", "tuner", "geometer"). Output is a JSON report.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

# Make the repo root importable when run as a standalone script.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import run_mixture, run_agent, AgentConfig, SkillRegistry


# Scenario battery — keep it modest so the benchmark runs in reasonable time.
SCENARIOS = [
    {
        "name": "pd_easy",
        "goal": "The guard is a pd guard. Intercept Lady within 5 meters while keeping d_BG above 80m.",
        "difficulty": "easy",
    },
    {
        "name": "lqdg_medium",
        "goal": "The guard is an lqdg guard. Intercept Lady within 5 meters while keeping d_BG above 80m.",
        "difficulty": "medium",
    },
    {
        "name": "lqdg_defender_hard",
        "goal": "The guard is an lqdg_defender guard. Intercept Lady within 5 meters while keeping d_BG above 80m.",
        "difficulty": "hard",
    },
    {
        "name": "lqdg_hybrid_relaxed",
        "goal": "The guard is an lqdg_hybrid guard. Intercept Lady within 5 meters while keeping d_BG above 50m.",
        "difficulty": "medium",
    },
    {
        "name": "lqdg_hybrid_kinematic_envelope",
        "goal": "The guard is an lqdg_hybrid guard. Intercept Lady within 5 meters while keeping d_BG above 80m.",
        "difficulty": "envelope",   # expected to fail or be tight
    },
]


def run_baseline(scenario: dict, max_iter: int) -> dict:
    """Run the single-agent baseline (full skill set, no router, no specialist bias)."""
    skills_dir = Path(__file__).resolve().parent.parent / "skills"
    registry = SkillRegistry(skills_dir)
    registry.load_all()
    config = AgentConfig(max_iterations=max_iter, verbose=False)
    t0 = time.time()
    final, trace = run_agent(scenario["goal"], registry, config)
    elapsed = time.time() - t0
    # Extract last sim result:
    last_sim = None
    for step in reversed(trace):
        if step.role == "tool" and step.tool_name in (
                "lbg_simulate", "plan_waypoints"):
            last_sim = step.tool_result
            break
    return {
        "scenario": scenario["name"],
        "agent": "baseline",
        "elapsed_s": elapsed,
        "n_assistant_turns": len([s for s in trace if s.role == "assistant"]),
        "n_tool_calls": len([s for s in trace if s.role == "tool"]),
        "last_sim_result": last_sim,
        "final": final[:500] if final else "",
    }


def run_battery(scenarios: list, max_iter: int = 12,
                output_path: str = "benchmark_results.json",
                force_specialist: str | None = None,
                use_playbook: bool = True) -> list[dict]:
    results = []
    for scenario in scenarios:
        print(f"\n========== {scenario['name']} ==========")
        # Run mixture
        print("[MIXTURE]")
        try:
            t0 = time.time()
            mix = run_mixture(
                scenario["goal"], max_iter, verbose=False,
                use_playbook=use_playbook,
                force_specialist=force_specialist,
            )
            mix_elapsed = time.time() - t0
            mix["elapsed_s"] = mix_elapsed
            mix["scenario"] = scenario["name"]
            mix["agent"] = "mixture"
            mix["forced_specialist"] = force_specialist
            mix["used_playbook"] = use_playbook
            results.append(mix)
            print(f"  -> specialist={mix['specialist']}, "
                  f"succeeded={mix['succeeded']}, "
                  f"elapsed={mix_elapsed:.1f}s, "
                  f"turns={mix['n_assistant_turns']}")
        except Exception as e:
            print(f"  -> ERROR: {e}")
            results.append({
                "scenario": scenario["name"],
                "agent": "mixture",
                "error": str(e),
            })

        # Run baseline
        print("[BASELINE]")
        try:
            base = run_baseline(scenario, max_iter)
            results.append(base)
            print(f"  -> elapsed={base['elapsed_s']:.1f}s, "
                  f"turns={base['n_assistant_turns']}")
        except Exception as e:
            print(f"  -> ERROR: {e}")
            results.append({
                "scenario": scenario["name"],
                "agent": "baseline",
                "error": str(e),
            })

    Path(output_path).write_text(json.dumps(results, indent=2, default=str))
    print(f"\nWrote {output_path}")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-iter", type=int, default=12)
    ap.add_argument("--out", default=None,
                    help="Output JSON path. Defaults to benchmark_results[_<specialist>].json")
    ap.add_argument(
        "--specialist",
        choices=["tactician", "tuner", "geometer"],
        default=None,
        help="Force all mixture runs to use a specific specialist."
    )
    ap.add_argument(
        "--no-playbook",
        action="store_true",
        help="Disable persistent playbook memory across runs.",
    )
    args = ap.parse_args()

    if args.out is None:
        suffix = f"_{args.specialist}" if args.specialist else ""
        if args.no_playbook:
            suffix += "_nopb"
        args.out = f"benchmark_results{suffix}.json"

    run_battery(SCENARIOS, args.max_iter, args.out,
                force_specialist=args.specialist,
                use_playbook=not args.no_playbook)


if __name__ == "__main__":
    main()
