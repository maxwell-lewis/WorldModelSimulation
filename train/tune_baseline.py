"""Controller-configuration search baseline — the config-layer arm of the
head-to-head comparison.

This is a faithful stand-in for the Mixture-of-Claws Tuner specialist: an
outer loop that adapts interpretable controller parameters per scenario
using full closed-loop simulations as its feedback signal (the same search
the LLM agent performs through its parameter-sweep and A/B skills, minus
the prose). Compare against the world-model planner, which transfers to new
scenarios ZERO-SHOT — no per-scenario adaptation episodes at all.

Protocol: sample N configurations over the planner's interpretable knobs
(braking authority, urgency weight, guard keep-out margin, horizon/replan),
score each on `tune_episodes` seeded tuning episodes (disjoint from the
evaluation seeds), select the best, then evaluate it on the standard
5-seed evaluation set. The tuning episodes are the adaptation budget the
config-layer approach must spend and the world model does not.
"""
from __future__ import annotations

import argparse

import numpy as np

import eval_task
from eval_task import run_episode


SEARCH_SPACE = {
    "A_BRAKE": [0.04, 0.06, 0.08],
    "URGENCY_W": [10.0, 20.0, 40.0],
    "KEEPOUT_MARGIN": [10.0, 25.0, 40.0],
    "horizon": [100, 150],
    "replan": [10, 20],
}


def apply_config(cfg: dict, args) -> None:
    eval_task.A_BRAKE = cfg["A_BRAKE"]
    eval_task.URGENCY_W = cfg["URGENCY_W"]
    eval_task.KEEPOUT_MARGIN = cfg["KEEPOUT_MARGIN"]
    args.horizon = cfg["horizon"]
    args.replan = cfg["replan"]


def episode_score(outcome: str, t: float, t_max: float) -> float:
    """Higher is better; captures ranked by speed, then non-intercepts."""
    if outcome == "capture":
        return 2.0 + (t_max - t) / t_max
    if outcome == "timeout":
        return 1.0
    return 0.0  # intercept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--challenge", required=True)
    ap.add_argument("--configs", type=int, default=8)
    ap.add_argument("--tune-episodes", type=int, default=2)
    ap.add_argument("--tune-seed", type=int, default=30000)
    ap.add_argument("--eval-episodes", type=int, default=5)
    ap.add_argument("--eval-seed", type=int, default=20000)
    ap.add_argument("--search-seed", type=int, default=0)
    args, extra = ap.parse_known_args()

    # Reuse eval_task's arg surface (incl. the preset loader) for env config.
    import sys
    sys.argv = ["eval_task.py", "--challenge", args.challenge] + extra
    eargs = build_eval_args()
    guard = eargs.guards.split(",")[0]

    rng = np.random.default_rng(args.search_seed)
    configs = []
    seen = set()
    while len(configs) < args.configs:
        cfg = {k: v[rng.integers(len(v))] for k, v in SEARCH_SPACE.items()}
        key = tuple(sorted(cfg.items()))
        if key not in seen:
            seen.add(key)
            configs.append(cfg)

    print(f"guard {guard} · {len(configs)} configs × {args.tune_episodes} tuning episodes")
    results = []
    budget = 0
    for ci, cfg in enumerate(configs):
        apply_config(cfg, eargs)
        scores = []
        for i in range(args.tune_episodes):
            outcome, t, _dv, _tr, _gb = run_episode(
                guard, "sim", args.tune_seed + i, eargs, None
            )
            budget += 1
            scores.append(episode_score(outcome, t, eargs.t_max))
        results.append((float(np.mean(scores)), cfg))
        print(f"  config {ci}: {cfg} → tune score {np.mean(scores):.3f}", flush=True)

    best_score, best_cfg = max(results, key=lambda r: r[0])
    print(f"best config (tune score {best_score:.3f}): {best_cfg}")
    print(f"adaptation budget spent: {budget} full episodes")

    apply_config(best_cfg, eargs)
    from collections import Counter
    counts: Counter = Counter()
    times = []
    for i in range(args.eval_episodes):
        outcome, t, _dv, _tr, _gb = run_episode(guard, "sim", args.eval_seed + i, eargs, None)
        counts[outcome] += 1
        if outcome == "capture":
            times.append(t)
    tc = f"{np.mean(times):.1f}s" if times else "—"
    print(
        f"EVAL tuned-config {guard}: capture {counts['capture']}/{args.eval_episodes}"
        f"  intercept {counts['intercept']}  timeout {counts['timeout']}"
        f"  mean t_capture {tc}"
    )


def build_eval_args():
    """Mirror eval_task's argument surface + challenge-preset loader without
    executing its benchmark loop (defaults kept in sync with eval_task.main)."""
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser()
    # mirror eval_task's arg surface (defaults kept in sync with eval_task.main)
    ap.add_argument("--ckpt", default="checkpoints/v0_long.pt")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20000)
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--replan", type=int, default=20)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--elites", type=int, default=8)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--planners", default="sim")
    ap.add_argument("--model-type", default="delta")
    ap.add_argument("--guards", default="pd")
    ap.add_argument("--r-capture", type=float, default=1.0)
    ap.add_argument("--dock-time", type=float, default=5.0)
    ap.add_argument("--r-intercept", type=float, default=1.0)
    ap.add_argument("--guard-frac-min", type=float, default=0.0)
    ap.add_argument("--guard-frac-max", type=float, default=0.6)
    ap.add_argument("--guard-jitter", type=float, default=100.0)
    ap.add_argument("--bandit-range-min", type=float, default=300.0)
    ap.add_argument("--bandit-range-max", type=float, default=700.0)
    ap.add_argument("--t-max", type=float, default=240.0)
    ap.add_argument("--guard-params", default=None)
    ap.add_argument("--lady-evasion-interval", type=float, default=0.0)
    ap.add_argument("--lady-evasion-dv", type=float, default=0.0)
    ap.add_argument("--ecbf-radius", type=float, default=0.0)
    ap.add_argument("--challenge", default=None)
    import sys
    eargs = ap.parse_args(sys.argv[1:])
    if eargs.challenge:
        p = Path(eargs.challenge)
        if not p.exists():
            p = Path(eval_task.__file__).parent / "challenges" / f"{eargs.challenge}.json"
        preset = json.loads(p.read_text())
        explicit = {a.lstrip("-").replace("-", "_") for a in sys.argv[1:] if a.startswith("--")}
        for key, value in preset.items():
            if key not in explicit:
                setattr(eargs, key, value)
    eval_task.R_INTERCEPT = eargs.r_intercept
    eval_task.R_CAPTURE = eargs.r_capture
    eval_task.DOCK_TIME = eargs.dock_time
    eval_task.ECBF_RADIUS = eargs.ecbf_radius
    return eargs


if __name__ == "__main__":
    main()
