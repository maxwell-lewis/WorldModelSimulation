#!/usr/bin/env python
"""
STEP 2C — the four-way transfer comparison (run AFTER the 2B screen is approved).

On each VALID held-out test scenario, measure sims-to-feasible (d_BG >= 80 AND
d_BL <= 5 — the headline metric) under four methods, all sharing the same
evaluate(), BOUNDS, T_sim and feasibility definition:

  1. agent_frozen_reasoning : upgraded agent + FROZEN train-only reasoning
                              playbook injected as analogical material. 10 reps.
  2. agent_no_memory        : same agent, empty playbook, cold. 10 reps.
  3. bo_cold                : uninformed BO, budget 300, 5 seeds.
  4. bo_warm                : BO seeded with the train scenarios' best configs as
                              initial design points, budget 300, 5 seeds.

Agent currency = lbg_simulate calls (sweep-internal evals counted by study_lib),
hint-free programmatic prompts, 50-sim / 30-turn cap — identical to the study.

The agent NEVER writes to the playbook here, so a held-out solve cannot leak into
the frozen memory. Every run streams to results/transfer/runs/ as it completes.

  --pilot       : 1 agent rep / 2 BO seeds (smoke before the full run).
  --scenarios   : override the auto-selected (screen-passing) test scenarios.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.transfer_scenarios import register_transfer_scenarios, TEST_TIER
from experiments.transfer_lib import run_transfer_agent
from experiments.transfer_bo import run_bo_condition


def _passing_scenarios(screen_path: Path) -> list[str]:
    if not screen_path.exists():
        raise SystemExit(f"No screen results at {screen_path}; run screen_transfer.py first.")
    screen = json.loads(screen_path.read_text())
    return [s for s, r in screen.items() if r.get("passes_screen")]


def _write(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="*", default=None,
                    help="Test scenarios to run (default: those that passed 2B).")
    ap.add_argument("--reasoning-path",
                    default=str(ROOT / "results" / "transfer" / "reasoning_playbook_frozen.json"))
    ap.add_argument("--train-configs",
                    default=str(ROOT / "results" / "transfer" / "train_best_configs.json"))
    ap.add_argument("--agent-reps", type=int, default=10)
    ap.add_argument("--bo-seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--bo-budget", type=int, default=300)
    ap.add_argument("--sim-cap", type=int, default=50)
    ap.add_argument("--turn-cap", type=int, default=30)
    ap.add_argument("--pilot", action="store_true",
                    help="1 agent rep / 2 BO seeds, for a smoke test.")
    ap.add_argument("--skip-bo", action="store_true",
                    help="Reuse existing runs/<scen>__bo_<mode>.json (produced by "
                         "run_transfer_bo_cell.py) instead of recomputing BO. Use "
                         "this when the free BO cells were run separately.")
    ap.add_argument("--out", default=str(ROOT / "results" / "transfer"))
    args = ap.parse_args()

    register_transfer_scenarios()
    out = Path(args.out)
    runs_dir = out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    scenarios = args.scenarios or _passing_scenarios(out / "novelty_screen.json")
    if not scenarios:
        raise SystemExit("No valid (screen-passing) test scenarios to run.")

    agent_reps = 1 if args.pilot else args.agent_reps
    bo_seeds = [0, 1] if args.pilot else args.bo_seeds
    reasoning_path = Path(args.reasoning_path)
    train_configs_map = json.loads(Path(args.train_configs).read_text())
    x0_configs = list(train_configs_map.values())

    print(f"[2C] scenarios={scenarios}  agent_reps={agent_reps}  bo_seeds={bo_seeds}  "
          f"pilot={args.pilot}")
    print(f"[2C] frozen playbook = {reasoning_path}")
    print(f"[2C] warm-start x0 = {len(x0_configs)} train configs")

    summary = {}
    for scen in scenarios:
        tier = TEST_TIER.get(scen)
        print(f"\n[2C] ===== {scen} (tier={tier}) =====", flush=True)
        scen_rec = {"tier": tier, "agent_frozen_reasoning": [], "agent_no_memory": []}

        # Conditions 1 & 2: agent with / without the frozen reasoning playbook.
        for condition in ("agent_frozen_reasoning", "agent_no_memory"):
            for rep in range(agent_reps):
                record, _rec, _trace = run_transfer_agent(
                    scen, condition=condition, rep=rep,
                    sim_cap=args.sim_cap, turn_cap=args.turn_cap,
                    reasoning_path=(reasoning_path if condition == "agent_frozen_reasoning" else None),
                    verbose=False,
                )
                _write(record, runs_dir / f"{scen}__{condition}__rep{rep}.json")
                scen_rec[condition].append({
                    "rep": rep, "sims_to_feasible": record["sims_to_feasible"],
                    "reached_feasible": record["reached_feasible"],
                    "final_best_d_BL_min": record["final_best_d_BL_min"],
                    "final_best_d_BG_min": record["final_best_d_BG_min"],
                    "n_reasoning_entries_injected": record["n_reasoning_entries_injected"],
                })
                print(f"  [{condition}] rep={rep} sims_to_feasible={record['sims_to_feasible']} "
                      f"reached={record['reached_feasible']} "
                      f"best_dBL={record['final_best_d_BL_min']:.3g}", flush=True)

        # Conditions 3 & 4: BO cold and warm. With --skip-bo, reuse the cell files
        # produced by run_transfer_bo_cell.py (which clamps warm seeds to BOUNDS);
        # otherwise compute here.
        if args.skip_bo:
            cold_path = runs_dir / f"{scen}__bo_cold.json"
            warm_path = runs_dir / f"{scen}__bo_warm.json"
            if not (cold_path.exists() and warm_path.exists()):
                raise SystemExit(f"--skip-bo set but missing {cold_path} or {warm_path}")
            bo_cold = json.loads(cold_path.read_text())
            bo_warm = json.loads(warm_path.read_text())
            print(f"  [bo] reused {cold_path.name} & {warm_path.name}", flush=True)
        else:
            bo_cold = run_bo_condition(scen, "cold", args.bo_budget, bo_seeds)
            _write(bo_cold, runs_dir / f"{scen}__bo_cold.json")
            bo_warm = run_bo_condition(scen, "warm", args.bo_budget, bo_seeds,
                                       x0_configs=x0_configs)
            _write(bo_warm, runs_dir / f"{scen}__bo_warm.json")
        scen_rec["bo_cold"] = bo_cold
        scen_rec["bo_warm"] = bo_warm
        scen_rec["agent_sim_cap"] = args.sim_cap

        summary[scen] = scen_rec
        _write(summary, out / ("transfer_results_pilot.json" if args.pilot
                               else "transfer_results.json"))

    print(f"\n[2C] done. Wrote {out}/transfer_results"
          f"{'_pilot' if args.pilot else ''}.json")


if __name__ == "__main__":
    main()
