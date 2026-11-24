#!/usr/bin/env python
"""Entry point: run the Mixture-of-Claudes agent on a single goal.

Thin wrapper around :func:`agent.mixture.main`. It puts the repo root on
``sys.path`` so ``agent`` / ``lbg_core`` / ``skills`` resolve regardless of the
current working directory, then delegates to the orchestrator's CLI.

Usage:
    python experiments/run_agent.py "The guard is a pd guard. Intercept Lady \\
        within 5 meters while keeping d_BG above 80m." --no-playbook

Uses the Claude Agent SDK, authenticated via the ambient Claude Code /
subscription login (no API key wrangling here).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.mixture import main

if __name__ == "__main__":
    main()
