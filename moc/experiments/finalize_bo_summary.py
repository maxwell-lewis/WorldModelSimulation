#!/usr/bin/env python
"""Rebuild bo_results/summary.json from ALL per-seed files on disk.

Kept as an entry point; the work is now ``bo/run_bo.py --rescore``, which
recomputes the capture targets (d_BL < 1 m AND d_BG >= 80 m) and the d_BG
target (within 5% of the oracle's best capture clearance) from each saved
per-seed trace. The old 0.5 m intercept and oracle*1.05 targets are gone:
simulate() stops at d_BL < 1 m, so both ranked the landing point of the last
step. Per-seed traces are never modified; their ``targets``/``summary``
fields are rewritten.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bo.run_bo import main  # noqa: E402

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "--rescore", *sys.argv[1:]]
    main()
