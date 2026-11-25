"""imagine from the live flight state (supervisory arm).

Reuses skills/imagine/skill.py's interpreter lookup, request protocol and
agent view, but sends the session's CURRENT states and a short look-ahead
(t_max = horizon_s). No caching: the state differs on every call. The agent
sees only the predictor summary (no waypoints). Times are seconds from now.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("imagine_skill_impl", ROOT / "skills" / "imagine" / "skill.py")
_sk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sk)

IMAGINE_LIVE_CAP = 8
def _env_float(name: str, default: float, lo: float, hi: float) -> float:
    try:
        v = float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default
    return min(max(v, lo), hi) if math.isfinite(v) else default


HORIZON_MIN_S, HORIZON_MAX_S = 60.0, 180.0
HORIZON_DEFAULT_S = _env_float("MOC_LIVE_IMAGINE_HORIZON", 120.0, HORIZON_MIN_S, HORIZON_MAX_S)
LIVE_DEADLINE_S = 120.0
LIVE_TIMEOUT_S = 180.0

DESCRIPTION = (
    f"Look ahead from the CURRENT flight state with the learned world model: a "
    f"world-model planner flies the next horizon_s seconds (60-180, default {HORIZON_DEFAULT_S:.0f}) "
    "against a learned model of the Guard you choose, and returns the predicted "
    "outcome and a Guard threat timeline (closest Guard approach and when, closing "
    "speed, first time inside 300/150/80 m). Times are seconds from now. The planner "
    "is not your controller: treat it as a forecast of the Guard's behaviour, not of "
    f"your settings. Max {IMAGINE_LIVE_CAP} calls per flight; ~30-90 s wall each; "
    "the flight stays paused while it runs."
)

PARAMETERS = {
    "type": "object",
    "properties": {
        "guard_model": {"type": "string", "enum": list(_sk.GUARD_MODELS),
                        "description": "Learned Guard model closest to this scenario's Guard."},
        "horizon_s": {"type": "number", "description": f"Look-ahead seconds, 60-180 (default {HORIZON_DEFAULT_S:.0f})."},
    },
    "required": ["guard_model"],
}


def _clean_horizon(x) -> float:
    """None or non-finite -> default; non-numeric -> ValueError; else clamp."""
    if x is None:
        return HORIZON_DEFAULT_S
    try:
        v = float(x)
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError(f"horizon_s must be a number, got {x!r}") from e
    if not math.isfinite(v):
        return HORIZON_DEFAULT_S
    return min(max(v, HORIZON_MIN_S), HORIZON_MAX_S)


def _call(req: dict) -> tuple[dict | None, str | None]:
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    script = _sk._script()
    try:
        p = subprocess.run([_sk._python(), script], input=json.dumps(req), capture_output=True,
                           text=True, timeout=LIVE_TIMEOUT_S, env=env, cwd=str(Path(script).parent))
    except subprocess.TimeoutExpired:
        return None, f"imagine timed out after {LIVE_TIMEOUT_S:.0f} s"
    except OSError as e:
        return None, f"could not launch imagine: {e}"
    lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
    try:
        out = json.loads(lines[-1]) if lines else None
    except json.JSONDecodeError:
        out = None
    if not isinstance(out, dict) or not out.get("ok"):
        msg = out.get("error") if isinstance(out, dict) else None
        return None, msg or f"imagine exited with code {p.returncode}: {p.stderr[-300:]}"
    return out, None


def make_imagine_live(flight):
    def run(guard_model: str, horizon_s: float = HORIZON_DEFAULT_S) -> dict:
        if guard_model not in _sk.GUARD_MODELS:
            raise ValueError(f"guard_model must be one of {list(_sk.GUARD_MODELS)}")
        h = _clean_horizon(horizon_s)
        if flight.imagine_calls >= IMAGINE_LIVE_CAP:
            raise ValueError(f"imagine budget exhausted ({IMAGINE_LIVE_CAP} calls per flight)")
        st = flight.s.peek()
        req = {"x_b": st["x_b"], "x_l": st["x_l"], "x_g": st["x_g"], "guard_model": guard_model,
               "effort": "quick", "seed": _sk.SEED, "deadline_s": LIVE_DEADLINE_S, "t_max": h}
        t0 = time.time()
        full, err = _call(req)
        wall = time.time() - t0
        flight.imagine_calls += 1
        flight.imagine_wall_s += wall
        entry = {**(full or {}), "t_now_s": st["t"], "horizon_s": h, "guard_model": guard_model,
                 "ok": full is not None, "call_wall_s": wall}
        if full is None:
            entry["error"] = err
        flight.imagine_log.append(entry)
        if full is None:
            raise RuntimeError(err)
        view = _sk._agent_view(full)
        view.pop("ok", None)
        view.pop("scenario", None)
        view.update(t_now_s=st["t"], horizon_s=h, imagine_calls_used=flight.imagine_calls,
                    imagine_cap=IMAGINE_LIVE_CAP)
        return view
    return run
