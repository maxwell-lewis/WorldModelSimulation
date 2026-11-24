#!/usr/bin/env python
"""Schedule the agent study across processes.

  - Non-E conditions (baseline/tactician/tuner/geometer, all --no-playbook):
    every (scenario, condition, rep) is independent -> run concurrently.
  - router_with_playbook (E): reps within a scenario must run SEQUENTIALLY so
    the per-scenario playbook accumulates coherently; different scenarios' E
    chains run in parallel. Each E scenario uses its own playbook file.

Concurrency is bounded by --max-parallel. Each cell is a separate
`run_one_agent_cell.py` subprocess that streams its own JSON to results/.

Long runs: --skip-existing resumes a killed run (a router_with_playbook chain
continues from its first missing rep and keeps its playbook). The launcher
checks that Ollama answers before starting, and stops launching new cells
once a cell fails on an infrastructure error (Ollama unreachable / died /
timed out): such records do not count as done, so a resume reruns them.
Long E chains are submitted first so they do not form the tail.

Usage:
  python experiments/launch_study.py --mode pilot   # 1 rep/cell
  python experiments/launch_study.py --mode full --reps 10
  python experiments/launch_study.py --mode full --skip-existing   # resume
  python experiments/launch_study.py --scenarios pd lqdg --conditions baseline_no_playbook
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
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


# Record errors that say the LLM server was unavailable, not what the agent did.
INFRA_ERRORS = ("URLError", "RemoteDisconnected", "ConnectionRefusedError",
                "ConnectionResetError", "TimeoutError", "IncompleteRead")
RC_SKIPPED_DONE = -100   # not launched: record already present (--skip-existing)
RC_ABORTED = -101        # not launched: an earlier cell hit an infra error


def is_infra_error(error: str | None) -> bool:
    return bool(error) and error.startswith(INFRA_ERRORS)


def _record_path(out_dir: Path, scenario: str, condition: str, rep: int) -> Path:
    return out_dir / f"{scenario}__{condition}__rep{rep}.json"


def _record_error(path: Path) -> str | None:
    try:
        return json.loads(path.read_text()).get("error")
    except (OSError, ValueError):
        return None


def cell_done(out_dir: Path, scenario: str, condition: str, rep: int) -> bool:
    """A cell is done when its record exists and did not fail on infrastructure."""
    path = _record_path(out_dir, scenario, condition, rep)
    return path.exists() and not is_infra_error(_record_error(path))


def ollama_reachable(timeout: float = 5.0) -> bool:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    try:
        with urllib.request.urlopen(host + "/api/tags", timeout=timeout):
            return True
    except OSError:
        return False


def run_cell(scenario: str, condition: str, rep: int, out_dir: Path,
             logs_dir: Path, sim_cap: int, turn_cap: int,
             playbook_path: str | None, imagine: bool = False,
             skip_existing: bool = False,
             abort: threading.Event | None = None) -> tuple[str, int]:
    """Run one cell as a subprocess; return (label, returncode).

    Not launched (rc RC_SKIPPED_DONE / RC_ABORTED) when the record exists and
    ``skip_existing`` is set, or when ``abort`` is set. A record whose error is
    an infrastructure error sets ``abort``.
    """
    label = f"{scenario}/{condition}/rep{rep}"
    if skip_existing and cell_done(out_dir, scenario, condition, rep):
        return label, RC_SKIPPED_DONE
    if abort is not None and abort.is_set():
        return label, RC_ABORTED
    cmd = cell_cmd(scenario, condition, rep, out_dir, sim_cap, turn_cap,
                   playbook_path, imagine)
    logf = _log_path(logs_dir, scenario, condition, rep)
    with open(logf, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    err = _record_error(_record_path(out_dir, scenario, condition, rep))
    if is_infra_error(err) and abort is not None:
        abort.set()
        print(f"  [ABORT] {label}: {err[:100]} -- no new cells will start", flush=True)
    print(f"  [done rc={rc}] {label}", flush=True)
    return label, rc


def run_e_chain(scenario: str, reps: int, out_dir: Path, logs_dir: Path,
                sim_cap: int, turn_cap: int,
                imagine: bool = False, skip_existing: bool = False,
                abort: threading.Event | None = None) -> list[tuple[str, int]]:
    """Run a scenario's router_with_playbook reps sequentially against a shared
    per-scenario playbook file. Fresh runs reset the playbook; with
    ``skip_existing`` a chain that already has done reps keeps it and continues
    from the missing ones."""
    pb = out_dir / f"_playbook_{scenario}.json"
    started = skip_existing and any(cell_done(out_dir, scenario, "router_with_playbook", r)
                                    for r in range(reps))
    if pb.exists() and not started:
        pb.unlink()  # start each scenario's E memory from scratch
    results = []
    for rep in range(reps):
        results.append(run_cell(scenario, "router_with_playbook", rep, out_dir,
                                logs_dir, sim_cap, turn_cap, str(pb), imagine,
                                skip_existing=skip_existing, abort=abort))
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
    ap.add_argument("--skip-existing", action="store_true",
                    help="Resume: skip cells whose record exists (infra-error records rerun).")
    args = ap.parse_args()

    reps = args.reps if args.reps is not None else (1 if args.mode == "pilot" else 10)
    scenarios = args.scenarios or SCENARIO_ORDER
    conditions = args.conditions or CONDITIONS
    suffix = "_imagine" if args.imagine else ""
    out_dir = Path(args.out_dir or ROOT / "results" / f"agent_runs{suffix}")
    logs_dir = Path(args.logs_dir or ROOT / "results" / f"agent_logs{suffix}")
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    if not ollama_reachable():
        sys.exit("[launch] Ollama is not answering (start `ollama serve`); nothing launched.")

    non_e = [c for c in conditions if c != "router_with_playbook"]
    do_e = "router_with_playbook" in conditions

    print(f"[launch] mode={args.mode} reps={reps} "
          f"scenarios={scenarios} conditions={conditions} imagine={args.imagine}")
    print(f"[launch] max_parallel={args.max_parallel} "
          f"sim_cap={args.sim_cap} turn_cap={args.turn_cap} skip_existing={args.skip_existing}")
    total = len(scenarios) * len(non_e) * reps + (len(scenarios) * reps if do_e else 0)
    print(f"[launch] total cells = {total}", flush=True)

    abort = threading.Event()
    t0 = time.time()
    results: list[tuple[str, int]] = []
    with ThreadPoolExecutor(max_workers=args.max_parallel) as ex:
        futs = []
        # E chains first (one future per scenario, sequential reps inside):
        # they are the longest jobs, so starting them last makes them the tail.
        if do_e:
            for scen in scenarios:
                futs.append(ex.submit(run_e_chain, scen, reps, out_dir,
                                      logs_dir, args.sim_cap, args.turn_cap,
                                      args.imagine, args.skip_existing, abort))
        # Independent non-E cells:
        for scen in scenarios:
            for cond in non_e:
                for rep in range(reps):
                    futs.append(ex.submit(run_cell, scen, cond, rep, out_dir,
                                          logs_dir, args.sim_cap, args.turn_cap,
                                          None, args.imagine, args.skip_existing, abort))
        for fut in as_completed(futs):
            r = fut.result()
            if isinstance(r, list):
                results.extend(r)
            else:
                results.append(r)

    ran = [(l, rc) for l, rc in results if rc not in (RC_SKIPPED_DONE, RC_ABORTED)]
    skipped = sum(rc == RC_SKIPPED_DONE for _, rc in results)
    aborted = sum(rc == RC_ABORTED for _, rc in results)
    ok = sum(1 for _, rc in ran if rc == 0)
    print(f"\n[launch] ran {len(ran)} cells in {time.time()-t0:.0f}s "
          f"({ok} rc=0, {len(ran)-ok} nonzero); {skipped} already done, {aborted} not started")
    bad = [lbl for lbl, rc in ran if rc != 0]
    if bad:
        print("[launch] nonzero return codes:")
        for lbl in bad:
            print(f"    {lbl}")
    if abort.is_set():
        print("[launch] ABORTED on an infrastructure error. Restart Ollama, then rerun "
              "with --skip-existing to resume.")
        sys.exit(2)


if __name__ == "__main__":
    main()
