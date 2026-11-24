"""Process-local per-run observation log: (config, score, metrics) history.

Bridge between the experiment harness (study_lib.Recorder, which records every
counted simulation) and skills that need the current run's search history —
notably suggest_next_config, which fits a GP on it. In-memory only, reset at
the start of each recorded run (install_enforcement), so unlike run_cache it
can never leak observations across reps or scenarios.
"""
from __future__ import annotations

_OBS: list[dict] = []


def reset() -> None:
    _OBS.clear()


def record(config: dict, score: float, d_BL: float, d_BG: float,
           feasible: bool) -> None:
    _OBS.append({
        "config": dict(config),
        "score": float(score),
        "d_BL_min": float(d_BL),
        "d_BG_min": float(d_BG),
        "feasible": bool(feasible),
    })


def observations() -> list[dict]:
    return list(_OBS)
