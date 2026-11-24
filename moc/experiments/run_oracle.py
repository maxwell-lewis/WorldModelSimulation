#!/usr/bin/env python
"""Entry point: run the CMA-ES oracle.

Thin wrapper around :func:`oracle.run_oracle.main`. It puts the repo root on
``sys.path`` so the ``oracle`` package resolves regardless of the current
working directory, then delegates to the oracle's CLI (all flags pass through).

The oracle itself is unchanged; this only provides a single, discoverable
launch point under ``experiments/``. Equivalent to ``python -m oracle.run_oracle``.

Usage:
    python experiments/run_oracle.py --scenario pd --budget 100
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oracle.run_oracle import main

if __name__ == "__main__":
    main()
