#!/usr/bin/env python
"""
STEP 2B — novelty screening (the validity gate for the transfer experiment).

For each proposed TEST scenario, decide whether it is genuinely NOVEL — i.e. NOT
a relabeled duplicate of a training scenario — by two gates:

  GATE 1 (not too close): take each TRAIN scenario's best banked config and run it
          DIRECTLY (one evaluate() call) on the TEST scenario. If ANY train config
          already reaches feasibility (d_BG >= 80 AND d_BL <= 5) out-of-the-box,
          the test scenario is TOO CLOSE — pure retrieval would solve it. FLAG it.

  GATE 2 (still solvable): run uninformed BO at budget 300 on the test scenario.
          If BO reaches feasibility, it is solvable. If even BO cannot, the
          scenario is TOO HARD (not novel-but-fair) — FLAG it.

A test scenario PASSES only if it clears BOTH gates: no single train config solves
it directly, AND BO reaches feasibility. Results stream to
results/transfer/novelty_screen.json and a markdown table is printed.

Uses the SAME evaluate(), BOUNDS, constrained objective and feasibility
definition as the main study. No oracle.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from oracle.evaluate import evaluate
from bo.run_bo import run_bo_once
from experiments.transfer_bo import sims_to_feasible, D_BG_FEASIBLE, D_BL_GOAL
from experiments.transfer_scenarios import (
    register_transfer_scenarios, TRANSFER_TEST_SCENARIOS, TEST_TIER,
)


def screen_train_configs(test_scenario: str, train_configs: dict[str, dict]) -> dict:
    """GATE 1: run each train config once on the test scenario. Returns per-config
    metrics and whether ANY train config solved it out-of-the-box."""
    per_config = {}
    any_solved = False
    for scen, cfg in train_configs.items():
        res = evaluate(cfg, test_scenario, objective="constrained")
        d_BL, d_BG = float(res["d_BL_min"]), float(res["d_BG_min"])
        solved = bool(d_BG >= D_BG_FEASIBLE and d_BL <= D_BL_GOAL)
        any_solved = any_solved or solved
        per_config[scen] = {"d_BL_min": d_BL, "d_BG_min": d_BG, "solved": solved}
        print(f"    [gate1] {test_scenario} <- train[{scen}]: "
              f"d_BL={d_BL:.3g} d_BG={d_BG:.3g} solved={solved}", flush=True)
    return {"any_train_config_solves": any_solved, "per_train_config": per_config}


def screen_bo(test_scenario: str, budget: int, seeds: list[int]) -> dict:
    """GATE 2: uninformed BO at the given budget. Solvable if any seed reaches
    feasibility."""
    per_seed = []
    for seed in seeds:
        trace = run_bo_once(test_scenario, budget, "constrained", opt_seed=seed)
        s2f = sims_to_feasible(trace)
        best = min(trace, key=lambda r: r["score"])
        per_seed.append({"opt_seed": seed, "sims_to_feasible": s2f,
                         "best_d_BL_min": float(best["d_BL_min"]),
                         "best_d_BG_min": float(best["d_BG_min"])})
        print(f"    [gate2] {test_scenario} BO seed={seed}: sims_to_feasible={s2f} "
              f"best_dBL={best['d_BL_min']:.3g} best_dBG={best['d_BG_min']:.3g}",
              flush=True)
    reached = [p["sims_to_feasible"] for p in per_seed if p["sims_to_feasible"] is not None]
    return {"bo_solves": len(reached) > 0, "bo_budget": budget,
            "bo_min_sims_to_feasible": (min(reached) if reached else None),
            "per_seed": per_seed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-configs",
                    default=str(ROOT / "results" / "transfer" / "train_best_configs.json"))
    ap.add_argument("--bo-budget", type=int, default=300)
    ap.add_argument("--bo-seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--out", default=str(ROOT / "results" / "transfer" / "novelty_screen.json"))
    args = ap.parse_args()

    register_transfer_scenarios()
    train_configs = json.loads(Path(args.train_configs).read_text())
    print(f"[screen] train configs from {args.train_configs}: {list(train_configs)}")
    print(f"[screen] test scenarios: {list(TRANSFER_TEST_SCENARIOS)}")

    results = {}
    for test in TRANSFER_TEST_SCENARIOS:
        print(f"\n[screen] === {test} (tier={TEST_TIER.get(test)}) ===", flush=True)
        g1 = screen_train_configs(test, train_configs)
        g2 = screen_bo(test, args.bo_budget, args.bo_seeds)
        passes = (not g1["any_train_config_solves"]) and g2["bo_solves"]
        results[test] = {
            "tier": TEST_TIER.get(test),
            **g1, **g2,
            "passes_screen": passes,
            "verdict": ("PASS" if passes
                        else "TOO_CLOSE" if g1["any_train_config_solves"]
                        else "TOO_HARD"),
        }
        Path(args.out).write_text(json.dumps(results, indent=2))

    # --- markdown table ---
    print("\n\n### 2B novelty-screening table\n")
    print("| Test scenario | Tier | Train config solves out-of-box? | BO@{} solves? | Best train d_BL (min) | BO min sims→feasible | Verdict |".format(args.bo_budget))
    print("|---|---|---|---|---|---|---|")
    for test, r in results.items():
        best_train_dbl = min(c["d_BL_min"] for c in r["per_train_config"].values())
        tc = "YES (too close)" if r["any_train_config_solves"] else "no"
        bo = "yes" if r["bo_solves"] else "NO (too hard)"
        print(f"| {test} | {r['tier']} | {tc} | {bo} | {best_train_dbl:.3g} | "
              f"{r['bo_min_sims_to_feasible']} | {r['verdict']} |")
    print(f"\n[screen] wrote {args.out}")


if __name__ == "__main__":
    main()
