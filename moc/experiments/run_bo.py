#!/usr/bin/env python
"""Entry point: run the Bayesian-optimization baseline.

Thin wrapper around :func:`bo.run_bo.main`. It puts the repo root on
``sys.path`` so the ``bo`` / ``oracle`` packages resolve regardless of the
current working directory, then delegates to the BO baseline's CLI (all flags
pass through).

The BO baseline itself is unchanged; this only provides a single, discoverable
launch point under ``experiments/``. Equivalent to ``python -m bo.run_bo``.
It reads ``oracle_results/summary.json`` to define its per-scenario targets, so
run the oracle first.

Usage:
    python experiments/run_bo.py --scenario pd --opt_seeds 1 --budget 50
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bo.run_bo import main

if __name__ == "__main__":
    main()
