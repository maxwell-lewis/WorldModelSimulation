"""Delta-v of the stored flights: python live/delta_v.py

Replays every blind flight from the check-in log of its record, flies the scripted pass and the default controller on the same starts, and flies
one winning opening leg per winnable start of the hindsight search. Delta-v is the integral
of the norm of the Bandit's thrust acceleration, given both over the whole flight and up to
the closest approach to the Lady. Writes results/live_delta_v.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from live import scripted_pass  # noqa: E402
from live.session import LiveSession  # noqa: E402

KEEP_OUT_M = 80.0


def measure(s) -> dict:
    """Outcome and delta-v of a finished session."""
    L = s.logs()
    dt = float(s.params.dt)
    u = np.linalg.norm(np.asarray(L["U_B"], float)[:, :3], axis=1)
    d_bl, d_bg = np.asarray(L["d_BL"], float), np.asarray(L["d_BG"], float)
    k = int(np.argmin(d_bl))
    return {"t_end_s": round(float(s.t), 1), "t_pass_s": round(k * dt, 1),
            "d_BL_min": float(d_bl.min()), "d_BG_min": float(d_bg.min()),
            "feasible": bool(d_bl.min() <= 5.0 and d_bg.min() >= KEEP_OUT_M),
            "dv_total": round(float(u.sum() * dt), 3),
            "dv_to_pass": round(float(u[:k].sum() * dt), 3)}


class _Keep(LiveSession):
    last = None

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        _Keep.last = self


def scripted(scen: str, seed: int, geo: str, opening=None) -> dict:
    scripted_pass.LiveSession = _Keep
    scripted_pass.fly(scen, seed, geo, opening)
    return measure(_Keep.last)


def default(scen: str, seed: int, geo: str) -> dict:
    s = LiveSession(scen, seed, geo)
    s.advance(float("inf"))
    return measure(s)


def replay(rec: dict):
    """Fly a stored flight again from the check-in log of its record."""
    s = LiveSession(rec["scenario"], rec["ic_seed"], rec.get("geometry") or "behind")
    for cp in rec["checkpoints"]:
        for ch in cp["changes"]:
            s.set_params(ch)
        s.advance(cp["t"])
    s.advance(float("inf"))
    return s


def fly_job(job: tuple) -> dict:
    """One flight of the set, by kind. Runs in a worker process."""
    kind, arm, scen, seed, geo = job
    if kind == "agent":
        rec = json.loads((ROOT / "results" / "live_runs_claude_blind" / f"{scen}__{arm}__seed{seed}.json").read_text())
        m = measure(replay(rec))
        m["reproduced"] = bool(abs(rec["d_BL_min"] - m["d_BL_min"]) < 1e-6
                               and abs(rec["d_BG_min"] - m["d_BG_min"]) < 1e-6)
    elif kind == "scripted":
        m = scripted(scen, seed, geo)
    elif kind == "default":
        m = default(scen, seed, geo)
    else:
        m = scripted(scen, seed, geo, HINDSIGHT_LEG[(scen, seed)])
    return {"kind": kind, "arm": arm, "scenario": scen, "ic_seed": seed, "geometry": geo, **m}


HINDSIGHT_LEG = {(q["scenario"], q["ic_seed"]): (tuple(q["feasible_legs"][0][0]), q["feasible_legs"][0][1])
                 for q in json.loads((ROOT / "results" / "hindsight_search.json").read_text())
                 if q["feasible_legs"]}


def jobs() -> list[tuple]:
    out, starts = [], set()
    for f in sorted((ROOT / "results" / "live_runs_claude_blind").glob("*.json")):
        rec = json.loads(f.read_text())
        geo = rec.get("geometry") or "behind"
        out.append(("agent", rec["arm"], rec["scenario"], rec["ic_seed"], geo))
        starts.add((rec["scenario"], rec["ic_seed"], geo))
    for scen, seed, geo in sorted(starts):
        out += [("scripted", "scripted", scen, seed, geo), ("default", "default", scen, seed, geo)]
    return out + [("hindsight", "hindsight", scen, seed, "behind") for scen, seed in sorted(HINDSIGHT_LEG)]


def fly_all(workers: int = 10) -> list[dict]:
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(fly_job, jobs()))


def main() -> None:
    out = fly_all()
    bad = [r for r in out if r["kind"] == "agent" and not r["reproduced"]]
    print("agent flights not reproduced from the check-in log:", len(bad),
          [(r["arm"], r["scenario"], r["ic_seed"]) for r in bad][:6])
    (ROOT / "results" / "live_delta_v.json").write_text(json.dumps(out, indent=1))
    print(len(out), "flights ->", ROOT / "results" / "live_delta_v.json")


if __name__ == "__main__":
    main()
