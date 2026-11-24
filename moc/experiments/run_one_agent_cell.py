#!/usr/bin/env python
"""Run ONE (scenario, condition, rep) agent cell in its own process and stream
its JSON to disk. Isolated here so a crash in one cell can't touch the others,
and so the simulate() monkeypatch / playbook path are process-local.

Playbook isolation:
  - *_no_playbook conditions: a throwaway unique PLAYBOOK_PATH, because
    run_mixture() saves winning configs UNCONDITIONALLY on success (not gated by
    use_playbook). The throwaway keeps those writes from polluting condition E
    or racing other processes.
  - router_with_playbook: a shared per-scenario playbook file (passed via
    --playbook-path); the launcher runs that scenario's reps sequentially so the
    memory accumulates coherently.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "agent_runs"))
    ap.add_argument("--sim-cap", type=int, default=50)
    ap.add_argument("--turn-cap", type=int, default=30)
    ap.add_argument("--playbook-path", default=None,
                    help="Override PLAYBOOK_PATH (used for router_with_playbook).")
    args = ap.parse_args()

    # Pin BLAS to 1 thread per process (many cells run in parallel).
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    # Playbook path: shared file for E, throwaway for everything else.
    if args.playbook_path:
        os.environ["PLAYBOOK_PATH"] = args.playbook_path
    else:
        tmp = (Path("/tmp") /
               f"study_pb_{args.scenario}_{args.condition}_rep{args.rep}_{os.getpid()}.json")
        os.environ["PLAYBOOK_PATH"] = str(tmp)

    # Import AFTER env is set (study_lib patches simulate at run_one_cell time).
    from experiments.study_lib import run_one_cell

    rec = run_one_cell(
        scenario_name=args.scenario,
        condition=args.condition,
        rep=args.rep,
        out_dir=Path(args.out_dir),
        sim_cap=args.sim_cap,
        turn_cap=args.turn_cap,
    )
    print(f"[cell] {args.scenario}/{args.condition}/rep{args.rep}: "
          f"sims={rec['sims']} turns={rec['llm_turns']} "
          f"outcome={rec['outcome']} "
          f"best_score={rec['final_best_score']} "
          f"capped={rec['capped']} err={rec['error']} "
          f"({rec['elapsed_s']:.0f}s)")


if __name__ == "__main__":
    main()
