#!/usr/bin/env python
"""Launch the supervisory live arm: scenarios x {live_imagine, live} x reps,
each flight its own process (live/run_one_flight.py). Same robustness as
experiments/launch_study.py: --skip-existing resume, Ollama preflight, no new
flights after an infrastructure error (exit 2).

Run with the live venv: .venv-live/bin/python live/launch_live.py --reps 6 --max-parallel 2 --skip-existing
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.launch_study import (  # noqa: E402
    INFRA_ERRORS, RC_ABORTED, RC_SKIPPED_DONE, ollama_reachable,
)
from experiments.study_lib import SCENARIO_ORDER  # noqa: E402
from live.live_lib import arm_name, default_out_dir, record_path  # noqa: E402

FLIGHT = ROOT / "live" / "run_one_flight.py"
PY = sys.executable
ARMS = ["live_imagine", "live"]
FLIGHT_TIMEOUT_S = 5400   # wall bound per flight; a timed-out flight has no record and is re-run on resume
# agent.llm_backend.chat raises RuntimeError("ollama: ...") on server errors (OOM,
# model-load failure); a 500 that persists after its retry is an HTTPError.
LIVE_INFRA_ERRORS = INFRA_ERRORS + ("HTTPError", "RuntimeError: ollama")


def is_live_infra_error(error: str | None) -> bool:
    return bool(error) and error.startswith(LIVE_INFRA_ERRORS)


def flight_cmd(scenario: str, rep: int, imagine: bool, out_dir: Path, turn_cap: int) -> list[str]:
    cmd = [PY, str(FLIGHT), "--scenario", scenario, "--rep", str(rep),
           "--out-dir", str(out_dir), "--turn-cap", str(turn_cap)]
    return cmd + (["--imagine"] if imagine else [])


def _error(path: Path) -> str | None:
    try:
        return json.loads(path.read_text()).get("error")
    except (OSError, ValueError, AttributeError):
        return None


def flight_done(out_dir: Path, scenario: str, imagine: bool, rep: int) -> bool:
    path = record_path(out_dir, scenario, imagine, rep)
    return path.exists() and not is_live_infra_error(_error(path))


def run_flight(scenario: str, rep: int, imagine: bool, out_dir: Path, logs_dir: Path,
               turn_cap: int, skip_existing: bool = False,
               abort: threading.Event | None = None) -> tuple[str, int]:
    label = f"{scenario}/{arm_name(imagine)}/rep{rep}"
    if skip_existing and flight_done(out_dir, scenario, imagine, rep):
        return label, RC_SKIPPED_DONE
    if abort is not None and abort.is_set():
        return label, RC_ABORTED
    logf = Path(logs_dir) / f"{scenario}__{arm_name(imagine)}__rep{rep}.log"
    rpath = record_path(out_dir, scenario, imagine, rep)
    rpath.unlink(missing_ok=True)   # a stale (infra-error) record must not be misread
    with open(logf, "w") as f:
        try:
            rc = subprocess.run(flight_cmd(scenario, rep, imagine, out_dir, turn_cap),
                                stdout=f, stderr=subprocess.STDOUT,
                                timeout=FLIGHT_TIMEOUT_S).returncode
        except subprocess.TimeoutExpired:
            rc = -9
            print(f"  [TIMEOUT] {label}", flush=True)
            rpath.unlink(missing_ok=True)
            return label, rc
    err = _error(rpath)
    if is_live_infra_error(err) and abort is not None:
        abort.set()
        print(f"  [ABORT] {label}: {err[:100]} -- no new flights will start", flush=True)
    print(f"  [done rc={rc}] {label}", flush=True)
    return label, rc


def jobs(scenarios: list[str], arms: list[str], reps: int) -> list[tuple[str, int, bool]]:
    order = [a for a in ARMS if a in arms]   # imagine arm first: longer flights
    return [(s, r, a == "live_imagine") for a in order for s in scenarios for r in range(reps)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--scenarios", nargs="*", default=None)
    ap.add_argument("--arms", nargs="*", default=ARMS, choices=ARMS)
    ap.add_argument("--max-parallel", type=int, default=2)
    ap.add_argument("--turn-cap", type=int, default=75)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args(argv)
    if not ollama_reachable():
        print("[launch_live] Ollama is not answering; start it first", flush=True)
        return 2
    scenarios = args.scenarios or SCENARIO_ORDER
    todo = jobs(scenarios, args.arms, args.reps)
    abort = threading.Event()
    t0 = time.time()
    print(f"[launch_live] {len(todo)} flights, arms={args.arms} reps={args.reps} "
          f"max_parallel={args.max_parallel} skip_existing={args.skip_existing}", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.max_parallel) as ex:
        futs = []
        for scen, rep, imagine in todo:
            out_dir = default_out_dir(imagine)
            logs_dir = ROOT / "results" / ("live_logs_imagine" if imagine else "live_logs")
            out_dir.mkdir(parents=True, exist_ok=True)
            logs_dir.mkdir(parents=True, exist_ok=True)
            futs.append(ex.submit(run_flight, scen, rep, imagine, out_dir, logs_dir,
                                  args.turn_cap, args.skip_existing, abort))
        results = [f.result() for f in futs]
    ran = sum(rc not in (RC_SKIPPED_DONE, RC_ABORTED) for _, rc in results)
    skipped = sum(rc == RC_SKIPPED_DONE for _, rc in results)
    not_started = sum(rc == RC_ABORTED for _, rc in results)
    print(f"\n[launch_live] ran {ran} flights in {time.time() - t0:.0f}s; {skipped} already done, "
          f"{not_started} not started", flush=True)
    return 2 if abort.is_set() else 0


if __name__ == "__main__":
    sys.exit(main())
