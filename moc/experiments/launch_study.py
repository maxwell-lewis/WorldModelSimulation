#!/usr/bin/env python
"""Schedule the agent study across processes.

  - Non-E conditions (baseline/tactician/tuner/geometer, all --no-playbook):
    every (scenario, condition, rep) is independent -> run concurrently.
  - router_with_playbook (E): reps within a scenario must run SEQUENTIALLY so
    the per-scenario playbook accumulates coherently; different scenarios' E
    chains run in parallel. Each E scenario uses its own playbook file.

Concurrency is bounded by --max-parallel. Each cell is a separate
`run_one_agent_cell.py` subprocess that streams its own JSON to results/.

Usage:
  python experiments/launch_study.py --mode pilot   # 1 rep/cell
  python experiments/launch_study.py --mode full --reps 10
  python experiments/launch_study.py --scenarios pd lqdg --conditions baseline_no_playbook
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.study_lib import CONDITIONS, SCENARIO_ORDER  # noqa: E402

CELL = ROOT / "experiments" / "run_one_agent_cell.py"
PY = sys.executable


def _log_path(logs_dir: Path, scenario: str, condition: str, rep: int) -> Path:
    return logs_dir / f"{scenario}__{condition}__rep{rep}.log"


def cell_cmd(scenario: str, condition: str, rep: int, out_dir: Path,
             sim_cap: int, turn_cap: int, playbook_path: str | None,
             imagine: bool) -> list[str]:
    cmd = [PY, str(CELL), "--scenario", scenario, "--condition", condition,
           "--rep", str(rep), "--out-dir", str(out_dir),
           "--sim-cap", str(sim_cap), "--turn-cap", str(turn_cap)]
    if playbook_path:
        cmd += ["--playbook-path", playbook_path]
    if imagine:
        cmd += ["--imagine"]
    return cmd


def run_cell(scenario: str, condition: str, rep: int, out_dir: Path,
             logs_dir: Path, sim_cap: int, turn_cap: int,
             playbook_path: str | None, imagine: bool = False) -> tuple[str, int]:
    """Run one cell as a subprocess; return (label, returncode)."""
    label = f"{scenario}/{condition}/rep{rep}"
    cmd = cell_cmd(scenario, condition, rep, out_dir, sim_cap, turn_cap,
                   playbook_path, imagine)
    logf = _log_path(logs_dir, scenario, condition, rep)
    with open(logf, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"  [done rc={rc}] {label}", flush=True)
    return label, rc


def run_e_chain(scenario: str, reps: int, out_dir: Path, logs_dir: Path,
                sim_cap: int, turn_cap: int,
                imagine: bool = False) -> list[tuple[str, int]]:
    """Run a scenario's router_with_playbook reps sequentially against a shared,
    fresh per-scenario playbook file."""
    pb = out_dir / f"_playbook_{scenario}.json"
    if pb.exists():
        pb.unlink()  # start each scenario's E memory from scratch
    results = []
    for rep in range(reps):
        results.append(run_cell(scenario, "router_with_playbook", rep, out_dir,
                                logs_dir, sim_cap, turn_cap, str(pb), imagine))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--reps", type=int, default=None,
                    help="Reps per cell (default 1 for pilot, 10 for full).")
    ap.add_argument("--scenarios", nargs="*", default=None)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--max-parallel", type=int, default=8)
    ap.add_argument("--sim-cap", type=int, default=50)
    ap.add_argument("--turn-cap", type=int, default=30)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--logs-dir", default=None)
    ap.add_argument("--imagine", action="store_true")
    args = ap.parse_args()

    reps = args.reps if args.reps is not None else (1 if args.mode == "pilot" else 10)
    scenarios = args.scenarios or SCENARIO_ORDER
    conditions = args.conditions or CONDITIONS
    suffix = "_imagine" if args.imagine else ""
    out_dir = Path(args.out_dir or ROOT / "results" / f"agent_runs{suffix}")
    logs_dir = Path(args.logs_dir or ROOT / "results" / f"agent_logs{suffix}")
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    non_e = [c for c in conditions if c != "router_with_playbook"]
    do_e = "router_with_playbook" in conditions

    print(f"[launch] mode={args.mode} reps={reps} "
          f"scenarios={scenarios} conditions={conditions} imagine={args.imagine}")
    print(f"[launch] max_parallel={args.max_parallel} "
          f"sim_cap={args.sim_cap} turn_cap={args.turn_cap}")
    total = len(scenarios) * len(non_e) * reps + (len(scenarios) * reps if do_e else 0)
    print(f"[launch] total cells = {total}")

    t0 = time.time()
    results: list[tuple[str, int]] = []
    with ThreadPoolExecutor(max_workers=args.max_parallel) as ex:
        futs = []
        # Independent non-E cells:
        for scen in scenarios:
            for cond in non_e:
                for rep in range(reps):
                    futs.append(ex.submit(run_cell, scen, cond, rep, out_dir,
                                          logs_dir, args.sim_cap, args.turn_cap,
                                          None, args.imagine))
        # E chains (one future per scenario, sequential reps inside):
        if do_e:
            for scen in scenarios:
                futs.append(ex.submit(run_e_chain, scen, reps, out_dir,
                                      logs_dir, args.sim_cap, args.turn_cap,
                                      args.imagine))
        for fut in as_completed(futs):
            r = fut.result()
            if isinstance(r, list):
                results.extend(r)
            else:
                results.append(r)

    ok = sum(1 for _, rc in results if rc == 0)
    print(f"\n[launch] completed {len(results)} cells in {time.time()-t0:.0f}s "
          f"({ok} rc=0, {len(results)-ok} nonzero)")
    bad = [lbl for lbl, rc in results if rc != 0]
    if bad:
        print("[launch] nonzero return codes:")
        for lbl in bad:
            print(f"    {lbl}")


if __name__ == "__main__":
    main()
