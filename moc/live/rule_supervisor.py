"""Rule-based adaptive supervisor: guard_fit plus a fixed state machine, no language model.

The adaptive baseline the supervised arms are compared with. It flies the
scripted fast pass (`scripted_pass.py`) and, like the language-model supervisor,
checks in every 25 s and runs `guard_fit` on the last 20 s. The first time no
known law explains the Guard (best residual above 1 mm/s^2, the threshold the
pilot notes give) it flies one hold-off leg and then resumes the pass:

    leg corner  = main axis:    k_main * (toward the Lady)
                  other axes:   k_lat  * (away from the Guard, across the line to the Lady)
    leg length  = T seconds

The rule fires once. `--tune` picks (k_main, k_lat, T) on development starts
(seeds 61-80, flown by nobody else) and writes the choice; `--eval` flies the
frozen rule on the test starts. Two rules are tuned: one leg for every
unexplained Guard, and one leg per thrust class (the Guard's mean thrust in the
window, above or below 60 mm/s^2, which separates a Guard saturated on every
axis from a norm-capped one).

Navigation noise: `--eval` then repeats the test starts with white noise added to
the Guard states that guard_fit and the rule see (the flight itself is flown on
true states), and reports how often the rule still fires correctly.

Run: .venv-live/bin/python live/rule_supervisor.py --tune     # 2,000 flights, ~15 min
     .venv-live/bin/python live/rule_supervisor.py --eval     # test starts, then the noise sweep
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lbg  # noqa: E402
from live import guard_fit, scripted_pass as sp  # noqa: E402
from live.session import LiveSession  # noqa: E402

CHECK_S = 25.0
FIT_WINDOW_S = 20.0
RESID_MM = 1.0              # a known law fits below about 1 mm/s^2 (notes, W5)
THRUST_SPLIT_MM = 60.0      # mean Guard thrust: every axis saturated vs norm-capped
DEV_SEEDS = range(61, 81)
GRID = [(km, kl, t) for km in (1.0, -1.0) for kl in (1.0, -1.0)
        for t in (40.0, 60.0, 80.0, 100.0, 120.0, 160.0)]
LAW_CHANGE = ("switch_def_sentinel_t80", "switch_lqdg_sentinel_t80",
              "switch_def_zem_t80", "switch_lqdg_zem_t80")
OUT = ROOT / "results" / "rule_supervisor.json"


def _fit(s: LiveSession, sigma_pos: float, sigma_vel: float, rng, stat: str = "rms"
         ) -> tuple[float, float]:
    """Best known-law residual and Guard thrust level (mm/s^2) over the last window, from
    Guard states with optional white navigation noise. stat "rms" is guard_fit's own
    statistic (RMS of the per-step difference, mean per-step thrust); "mean" averages the
    difference and the thrust over the window first, which white noise largely cancels out of."""
    p, logs = s.params, s.logs()
    x_b, x_l, x_g = (np.asarray(logs[k], float) for k in ("X_B", "X_L", "X_G"))
    per = int(round(FIT_WINDOW_S / p.dt))
    x_b, x_l, x_g = x_b[-per - 1:], x_l[-per - 1:], x_g[-per - 1:].copy()
    if sigma_pos or sigma_vel:
        x_g[:, :3] += rng.normal(0.0, sigma_pos, (len(x_g), 3))
        x_g[:, 3:] += rng.normal(0.0, sigma_vel, (len(x_g), 3))
    n = p.n_mean_motion() if callable(p.n_mean_motion) else p.n_mean_motion
    u_obs = guard_fit.observed_accel(x_g, n, p.dt)
    best = np.inf
    for _, policy, kwargs in guard_fit.CANDIDATES:
        cand = replace(p, guard_policy=policy, guard_policy_kwargs=dict(kwargs))
        u = np.asarray(lbg.moc_guard_accels(cand.to_json(), x_b[:-1].tolist(),
                                            x_l[:-1].tolist(), x_g[:-1].tolist()))
        best = min(best, float(np.linalg.norm((u - u_obs).mean(0)) if stat == "mean"
                               else np.sqrt(np.sum((u - u_obs) ** 2, axis=1).mean())) * 1e3)
    thrust = np.linalg.norm(u_obs.mean(0)) if stat == "mean" else np.linalg.norm(u_obs, axis=1).mean()
    return best, float(thrust) * 1e3


def _leg(x_b, x_l, x_g, main: int, k_main: float, k_lat: float) -> list[float]:
    e = x_l[:3] - x_b[:3]
    e /= np.linalg.norm(e)
    d = x_b[:3] - x_g[:3]
    lat = d - (d @ e) * e
    sign = k_lat * np.where(lat >= 0.0, 1.0, -1.0)
    sign[main] = k_main * (1.0 if e[main] >= 0.0 else -1.0)
    return [float(sp.FAR_M * v) for v in sign]


def fly(scenario: str, ic_seed: int, geometry: str = "behind", rule: dict | None = None,
        sigma_pos: float = 0.0, sigma_vel: float = 0.0, noise_seed: int = 0,
        stat: str = "rms") -> dict:
    """One flight. `rule` = {"all": [k_main, k_lat, T]} or {"high": [...], "low": [...]};
    None flies the scripted pass with the check-ins but no leg."""
    s = LiveSession(scenario, ic_seed, geometry)
    p = s.params
    n = p.n_mean_motion() if callable(p.n_mean_motion) else p.n_mean_motion
    rng = np.random.default_rng([ic_seed, noise_seed])
    x_b, x_l = (np.asarray(s.ics[k], float) for k in ("B0", "L0"))
    main = int(np.argmax(np.abs(x_l[:3] - x_b[:3])))
    t, best, last, next_check, fired = 0.0, np.inf, None, CHECK_S, None
    side0, after_leg = float(np.sign((x_l - x_b)[main])), False
    while not s.terminal:
        t_go, sign = sp._plan(n, x_l - x_b, main)
        wp = [float(sp.FAR_M * v) for v in sign]
        if wp != last:
            s.set_params({"waypoints": [wp], "wp_radius": 1})
            last = wp
        t = min(t + (sp.STEP_S[0] if t_go > 25 else sp.STEP_S[1] if t_go > 6 else sp.STEP_S[2]),
                next_check if fired is None else np.inf)
        s.advance(t)
        logs = s.logs()
        x_b, x_l, x_g = (np.asarray(logs[k][-1], float) for k in ("X_B", "X_L", "X_G"))
        if fired is None and t >= next_check - 1e-9 and not s.terminal:
            next_check += CHECK_S
            resid, thrust = _fit(s, sigma_pos, sigma_vel, rng, stat)
            if resid > RESID_MM:
                cls = "high" if thrust > THRUST_SPLIT_MM else "low"
                fired = {"t_s": t, "residual_mm_s2": round(resid, 2),
                         "thrust_mm_s2": round(thrust, 1), "class": cls}
                leg = rule and (rule.get("all") or rule.get(cls))
                if leg:
                    s.set_params({"waypoints": [_leg(x_b, x_l, x_g, main, leg[0], leg[1])],
                                  "wp_radius": 1})
                    last = None
                    t += leg[2]
                    s.advance(t)
                    logs = s.logs()
                    x_b, x_l = (np.asarray(logs[k][-1], float) for k in ("X_B", "X_L"))
                    best, after_leg = np.inf, True
        d_bl = float(np.linalg.norm(x_l[:3] - x_b[:3]))
        best = min(best, d_bl)
        # Past the Lady: hold course to the end. After a leg the range can open before it
        # closes, so the Bandit must also have crossed the Lady on the long axis.
        if d_bl > best + 60.0 and not (after_leg and (x_l - x_b)[main] * side0 > 0.0):
            break
    rep = s.advance(float("inf"))
    d_bl_min, d_bg_min = float(rep["d_bl_min"]), float(rep["d_bg_min"])
    return {"scenario": scenario, "ic_seed": ic_seed, "geometry": geometry, "fired": fired,
            "d_BL_min": d_bl_min, "d_BG_min": d_bg_min,
            "feasible": d_bl_min <= 5.0 and d_bg_min >= sp.KEEP_OUT_M}


def _job(job):
    return fly(*job)


def _run(jobs, workers: int = 8) -> list[dict]:
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_job, jobs, chunksize=4))


def tune() -> dict:
    """Pick the leg on the development starts: best feasible count, shortest leg on ties."""
    starts = [(scen, seed) for scen in LAW_CHANGE for seed in DEV_SEEDS]
    res = _run([(scen, seed, "behind", {"all": list(g)}) for g in GRID for scen, seed in starts])
    table = np.array([r["feasible"] for r in res], bool).reshape(len(GRID), len(starts))
    cls = np.array([r["fired"]["class"] if r["fired"] else "none"
                    for r in res[:len(starts)]])
    pick = lambda mask: GRID[int(np.argmax(table[:, mask].sum(1) - 1e-3 * np.array(  # noqa: E731
        [g[2] for g in GRID]) / 160.0))]
    plain = _run([(scen, seed, "behind", None) for scen, seed in starts])
    ok0 = np.array([r["feasible"] for r in plain], bool)
    one, hi, lo = pick(cls != "none"), pick(cls == "high"), pick(cls == "low")
    # "No leg" is a candidate too: keep a leg only where it beats the plain pass.
    keep = lambda g, mask: (list(g) if table[GRID.index(g), mask].sum() > ok0[mask].sum()  # noqa: E731
                            else None)
    n_ok = lambda g, mask: int(table[GRID.index(g), mask].sum() if keep(g, mask)  # noqa: E731
                               else ok0[mask].sum())
    out = {
        "dev_starts": len(starts), "dev_fired": int((cls != "none").sum()),
        "dev_class_counts": {k: int((cls == k).sum()) for k in ("high", "low", "none")},
        "dev_plain_feasible": int(sum(r["feasible"] for r in plain)),
        "grid": [{"k_main": g[0], "k_lat": g[1], "leg_s": g[2], "feasible": int(table[i].sum()),
                  "feasible_high": int(table[i, cls == "high"].sum()),
                  "feasible_low": int(table[i, cls == "low"].sum())} for i, g in enumerate(GRID)],
        "dev_plain_by_class": {k: int(ok0[cls == k].sum()) for k in ("high", "low")},
        "rule_one_leg": {"all": keep(one, cls != "none")},
        "rule_two_legs": {"high": keep(hi, cls == "high"), "low": keep(lo, cls == "low")},
        "dev_one_leg_feasible": n_ok(one, cls != "none"),
        "dev_two_legs_feasible": n_ok(hi, cls == "high") + n_ok(lo, cls == "low"),
    }
    return out


def _test_starts() -> dict[str, list[tuple[str, int, str]]]:
    """The starts the supervised arms flew, read from their records, plus the hindsight grid."""
    blind = ROOT / "results" / "live_runs_claude_blind"
    law, hidden = set(), set()
    for f in blind.glob("*.json"):
        r = json.loads(f.read_text())
        key = (r["scenario"], int(r.get("ic_seed", r.get("rep"))), r.get("geometry", "behind"))
        if r["scenario"] in LAW_CHANGE and r.get("arm") == "live_claude_blind_v2":
            law.add(key)
        elif r.get("arm") == "live_claude_blind_notes" and r["scenario"] not in LAW_CHANGE:
            hidden.add(key)
    grid = [(scen, seed, "behind") for scen in LAW_CHANGE for seed in sp.SEARCH_SEEDS]
    return {"law_change_19": sorted(law), "hidden_guard": sorted(hidden), "hindsight_80": grid}


def evaluate(tuned: dict) -> dict:
    out = {}
    for name, starts in _test_starts().items():
        out[name] = {"starts": len(starts)}
        for label, rule in (("scripted", None), ("one_leg", tuned["rule_one_leg"]),
                            ("two_legs", tuned["rule_two_legs"])):
            res = _run([(*st, rule) for st in starts])
            out[name][label] = {"feasible": int(sum(r["feasible"] for r in res)),
                                "fired": int(sum(r["fired"] is not None for r in res)),
                                "flights": res}
    return out


NOISE = [(0.0, 0.0), (1e-3, 0.0), (1e-2, 0.0), (0.1, 0.0), (1.0, 0.0),
         (0.0, 1e-4), (0.0, 1e-3), (0.0, 1e-2)]
NOISE_DRAWS = 2


def noise(tuned: dict) -> list[dict]:
    """Detection and outcome of the two-leg rule under white navigation noise on the Guard
    state (position sigma in m, velocity sigma in m/s, per axis and per 0.2 s sample), for
    guard_fit's statistic and for the window-averaged one."""
    sets = _test_starts()
    change = sets["law_change_19"]
    known = [k for k in sets["hidden_guard"] if k[0] in
             ("pd", "lqdg", "lqdg_defender_easy", "lqdg_defender_hard", "lqdg_hybrid")]
    rows = []
    for stat in ("rms", "mean"):
        for sp_, sv in NOISE:
            draws = range(NOISE_DRAWS if (sp_ or sv) else 1)
            res = _run([(*st, tuned["rule_two_legs"], sp_, sv, d, stat) for d in draws for st in change])
            kn = _run([(*st, tuned["rule_two_legs"], sp_, sv, d, stat) for d in draws for st in known])
            on_time = [r for r in res if r["fired"] and 99.0 <= r["fired"]["t_s"] <= 101.0]
            rows.append({
                "statistic": stat, "sigma_pos_m": sp_, "sigma_vel_m_s": sv,
                "law_change_flights": len(res),
                "fired_at_first_check_after_change": len(on_time),
                "fired_before_change": sum(1 for r in res if r["fired"] and r["fired"]["t_s"] < 99.0),
                "class_right": sum(1 for r in on_time if (r["fired"]["class"] == "high")
                                   == ("sentinel" in r["scenario"])),
                "feasible": sum(r["feasible"] for r in res),
                "known_law_flights": len(kn),
                "known_law_false_alarms": sum(1 for r in kn if r["fired"]),
                "known_law_feasible": sum(r["feasible"] for r in kn),
            })
            print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    a = sys.argv[1:]
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    if a == ["--tune"]:
        data["tune"] = tune()
        print({k: v for k, v in data["tune"].items() if k != "grid"})
    elif a == ["--eval"]:
        data["eval"] = evaluate(data["tune"])
        for name, d in data["eval"].items():
            print(name, d["starts"], {k: (v["feasible"], v["fired"]) for k, v in d.items()
                                      if k != "starts"})
        OUT.write_text(json.dumps(data, indent=1))
        data["noise"] = noise(data["tune"])
    else:
        print(fly(a[0], int(a[1]), a[2] if len(a) > 2 else "behind",
                  json.loads(a[3]) if len(a) > 3 else None))
        sys.exit()
    OUT.write_text(json.dumps(data, indent=1))
    print("written:", OUT)
