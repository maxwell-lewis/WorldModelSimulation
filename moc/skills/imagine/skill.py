"""imagine skill — runs train/imagine.py (root venv, torch) as a subprocess.

The scenario is always the pinned one during a study run (ACTIVE_RECORDER);
agent-supplied initial states are ignored. Imagination never touches the
simulation budget; it has its own cap (IMAGINE_CAP) and is logged on the
Recorder. Spec: docs/superpowers/specs/2026-11-23-imagine-skill-design.md
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # moc/
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

GUARD_MODELS = ["pd", "lqdg", "lqdg_defender", "sentinel", "lqdg_hybrid", "zem_dg"]
EFFORTS = ["quick", "normal"]
IMAGINE_CAP = 5
SUBPROCESS_TIMEOUT_S = 300.0
DEADLINE_S = 240.0
SEED = 0
_CACHE: dict = {}


def _python() -> str:
    return os.environ.get("LBG_TRAIN_PYTHON", str(REPO / ".venv" / "bin" / "python"))


def _script() -> str:
    return os.environ.get("LBG_IMAGINE_SCRIPT", str(REPO / "train" / "imagine.py"))


def _r(x, nd=1):
    return None if x is None else round(float(x), nd)


def _agent_view(full: dict) -> dict:
    """The fields the agent sees: the predictor summary only. Waypoints, the
    sampled path, checkpoint identity etc. stay in the recorder log."""
    first = full.get("t_first_inside_m") or {}
    return {
        "ok": True,
        "scenario": full.get("scenario"),
        "guard_model": full.get("guard_model"),
        "effort": full.get("effort"),
        "outcome": full.get("outcome"),
        "t_end_s": _r(full.get("t_end_s")),
        "min_d_GB_m": _r(full.get("min_d_GB_m")),
        "t_min_d_GB_s": _r(full.get("t_min_d_GB_s")),
        "d_BL_at_min_d_GB_m": _r(full.get("d_BL_at_min_d_GB_m")),
        "max_closing_speed_GB_mps": _r(full.get("max_closing_speed_GB_mps"), 3),
        "t_first_inside_m": {k: _r(v) for k, v in first.items()},
        "t_inside_80m_s": _r(full.get("t_inside_80m_s")),
        "min_d_BL_m": _r(full.get("min_d_BL_m")),
        "fight_s": _r(full.get("fight_s")),
        "engagements": full.get("engagements"),
        "wall_s": _r(full.get("wall_s")),
        "notes": full.get("notes", []),
    }


def _err(msg: str, **extra) -> dict:
    return {"ok": False, "error": msg, **extra}


def _scenario(scenario):
    """(name, B0, L0, G0, recorder-or-None). The pinned study scenario wins."""
    rec = None
    for mod_name in ("study_lib", "experiments.study_lib"):
        mod = sys.modules.get(mod_name)
        rec = getattr(mod, "ACTIVE_RECORDER", None) if mod else None
        if rec is not None:
            break
    if rec is not None:
        s = rec.scenario
        return rec.scenario_name, list(s["B0"]), list(s["L0"]), list(s["G0"]), rec
    from oracle.evaluate import SCENARIOS

    if scenario is None:
        raise ValueError("scenario is required outside a study run")
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choices: {list(SCENARIOS)}")
    s = SCENARIOS[scenario]
    return scenario, list(s["B0"]), list(s["L0"]), list(s["G0"]), None


def run(guard_model: str, effort: str = "quick", scenario: str | None = None,
        **_ignored) -> dict:
    if guard_model not in GUARD_MODELS:
        return _err(f"guard_model must be one of {GUARD_MODELS}")
    if effort not in EFFORTS:
        return _err(f"effort must be one of {EFFORTS}")
    try:
        name, b0, l0, g0, rec = _scenario(scenario)
    except ValueError as e:
        return _err(str(e))

    key = (name, guard_model, effort, SEED)
    cache = rec.imagine_cache if rec is not None else _CACHE
    if key in cache:
        hit = {**cache[key], "cached": True}
        if rec is not None:
            hit["imagine_calls_used"] = rec.imagine_calls
            hit["imagine_cap"] = IMAGINE_CAP
            rec.imagine_log.append({"cached": True, "guard_model": guard_model,
                                    "effort": effort})
        return hit
    if rec is not None and rec.imagine_calls >= IMAGINE_CAP:
        return _err(f"imagine budget exhausted ({IMAGINE_CAP} calls per run)")

    py, script = _python(), _script()
    if not Path(py).exists():
        return _err(f"train interpreter not found: {py} (set LBG_TRAIN_PYTHON)")
    req = {"x_b": b0, "x_l": l0, "x_g": g0, "guard_model": guard_model,
           "effort": effort, "seed": SEED, "deadline_s": DEADLINE_S, "scenario": name}
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="2")
    t0 = time.time()
    try:
        p = subprocess.run([py, script], input=json.dumps(req), capture_output=True,
                           text=True, timeout=SUBPROCESS_TIMEOUT_S, env=env,
                           cwd=str(Path(script).parent))
        out = None
        bad_json = False
        lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
        if lines:
            try:
                out = json.loads(lines[-1])
            except json.JSONDecodeError:
                out = None
                bad_json = True
        if p.returncode == 0 and bad_json:
            result = _err("invalid JSON from imagine", stderr_tail=p.stderr[-800:])
        elif p.returncode != 0 or not isinstance(out, dict) or not out.get("ok"):
            msg = out.get("error") if isinstance(out, dict) else None
            result = _err(msg or f"imagine exited with code {p.returncode}",
                          stderr_tail=p.stderr[-800:])
        else:
            result = out
    except subprocess.TimeoutExpired as e:
        tail = e.stderr or ""
        if isinstance(tail, bytes):
            tail = tail.decode("utf-8", "replace")
        result = _err(f"imagine timed out after {SUBPROCESS_TIMEOUT_S:.0f} s",
                      stderr_tail=tail[-800:])
    except OSError as e:
        result = _err(f"could not launch imagine: {e}", stderr_tail="")
    wall = time.time() - t0

    full = result if result.get("ok") else None
    if full is not None:
        result = _agent_view(full)
    if rec is not None:
        rec.imagine_calls += 1
        rec.imagine_wall_s += wall
        entry = {**(full or {}), "guard_model": guard_model, "effort": effort,
                 "ok": bool(result.get("ok")), "outcome": result.get("outcome"),
                 "call_wall_s": wall, "after_sim": rec.sim_count}
        if full is None:
            entry["error"] = result.get("error")
        entry.setdefault("wall_s", wall)
        rec.imagine_log.append(entry)
        result["imagine_calls_used"] = rec.imagine_calls
        result["imagine_cap"] = IMAGINE_CAP
    if result.get("ok") and result.get("outcome") != "truncated":
        cache[key] = {k: v for k, v in result.items()
                      if k not in ("cached", "imagine_calls_used", "imagine_cap")}
    return result
