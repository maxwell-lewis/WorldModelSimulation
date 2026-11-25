#!/usr/bin/env python
"""Run ONE supervisory live flight in its own process and write its record.

Usage: .venv-live/bin/python live/run_one_flight.py --scenario pd --rep 0 [--imagine]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--rep", type=int, required=True)
    ap.add_argument("--imagine", action="store_true")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--turn-cap", type=int, default=None)
    args = ap.parse_args()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    os.environ.pop("MOC_OPTIONAL_SKILLS", None)   # the live registry adds imagine itself

    from live.live_lib import TOTAL_TURNS, default_out_dir, run_live_flight

    out_dir = Path(args.out_dir) if args.out_dir else default_out_dir(args.imagine)
    rec = run_live_flight(args.scenario, args.imagine, args.rep, out_dir, total_turns=args.turn_cap or TOTAL_TURNS)
    print(f"[flight] {args.scenario}/{rec['arm']}/rep{args.rep}: specialist={rec['specialist']} "
          f"captured={rec.get('captured')} d_BL_min={rec.get('d_BL_min')} d_BG_min={rec.get('d_BG_min')} "
          f"checkpoints={rec.get('n_checkpoints')} turns={rec.get('llm_turns')} "
          f"imagine={rec.get('imagine_calls')} err={rec['error']} ({rec['elapsed_s']:.0f}s)")


if __name__ == "__main__":
    main()
