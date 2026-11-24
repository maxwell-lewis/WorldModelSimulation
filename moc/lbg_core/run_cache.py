"""
Lightweight run cache for sharing full simulation logs between skills.

When `lbg_simulate` runs, it stashes the full Logs object plus the parameters
under a unique run_id. Other skills (diagnose_run, compare_runs) can then
look the data up by run_id without re-running the sim.

Storage: in-process dict + on-disk pickle fallback (so the cache survives
across separate skill imports if the user's setup has them in different
processes — unusual but possible).

Run IDs are short, human-readable strings like "run_a3f1" so the agent
can refer to them naturally in conversation.
"""

from __future__ import annotations

import pickle
import secrets
import tempfile
from pathlib import Path


_CACHE_DIR = Path(tempfile.gettempdir()) / "moc_run_cache"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# In-process cache (faster than disk):
_MEM_CACHE: dict[str, dict] = {}


def new_run_id() -> str:
    """Return a fresh short run id."""
    return f"run_{secrets.token_hex(2)}"


def store_run(run_id: str, payload: dict) -> None:
    """Cache a run's full data. payload should contain logs, params, score, etc."""
    _MEM_CACHE[run_id] = payload
    p = _CACHE_DIR / f"{run_id}.pkl"
    try:
        with open(p, "wb") as f:
            pickle.dump(payload, f)
    except Exception:
        # Disk failure isn't fatal; we still have the in-memory copy.
        pass


def load_run(run_id: str) -> dict | None:
    """Look up a run by id. Returns None if not found."""
    if run_id in _MEM_CACHE:
        return _MEM_CACHE[run_id]
    p = _CACHE_DIR / f"{run_id}.pkl"
    if p.exists():
        try:
            with open(p, "rb") as f:
                payload = pickle.load(f)
            _MEM_CACHE[run_id] = payload
            return payload
        except Exception:
            return None
    return None


def list_runs() -> list[str]:
    """All known run ids."""
    seen = set(_MEM_CACHE.keys())
    for p in _CACHE_DIR.glob("run_*.pkl"):
        seen.add(p.stem)
    return sorted(seen)


def clear_runs(older_than_seconds: float | None = None) -> int:
    """Drop cached runs. Returns count removed. None = drop all."""
    import time
    n = 0
    for run_id in list(_MEM_CACHE.keys()):
        del _MEM_CACHE[run_id]
        n += 1
    for p in _CACHE_DIR.glob("run_*.pkl"):
        if older_than_seconds is None or (time.time() - p.stat().st_mtime) > older_than_seconds:
            try:
                p.unlink()
            except Exception:
                pass
    return n
