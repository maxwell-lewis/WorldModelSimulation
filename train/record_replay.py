"""Record one MPC episode as a replay bundle for the 3D mission-replay page.

Runs the same CEM/MPC loop as ``eval_task.run_episode`` but logs every frame
and every plan the planner commits to, then writes the JSON blob the replay
artifact embeds::

    {guard, seed, outcome, t_end, dv, r_capture, dock_time, r_intercept, dt,
     min_gb, challenge, planner,
     frames: [{t, x_b, x_l, x_g, u_b, u_g}, ...],
     plans:  [{t, traj: [[bx,by,bz, lx,ly,lz, gx,gy,gz], ...]}, ...]}

``plans`` are the planner's *imagined* trajectories — through the learned
model for ``--planner model``, through the true simulator for ``--planner
sim`` — subsampled every ``PLAN_STRIDE`` steps to keep the payload small.

Example (sentinel guard, tuned config, learned-guard world model v2)::

    python record_replay.py --challenge sentinel_dock --planner model \
        --model-type physics --ckpt checkpoints/v2_guard6.pt \
        --horizon 100 --replan 20 --a-brake 0.04 --urgency 10 \
        --keepout-margin 10 --seed 20000 --out replay_sentinel.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import lbg
import eval_task
from eval_task import (
    basic_seeds,
    cem_plan,
    guidance_seeds_true,
)

PLAN_STRIDE = 5  # log every 5th predicted step of each plan


def _round(v, nd=3):
    return [round(float(x), nd) for x in v]


def plan_traj_model(rollout, x_b, x_l, x_g, seq):
    """Imagined B/L/G positions through the learned model."""
    u = torch.as_tensor(seq[None], dtype=torch.float64)
    out = []
    for k, (xb, xl, xg) in enumerate(rollout._rollout(x_b, x_l, x_g, u)):
        if k % PLAN_STRIDE == 0:
            out.append(
                _round(np.concatenate([xb[0, :3].numpy(), xl[0, :3].numpy(), xg[0, :3].numpy()]), 2)
            )
    return out


def plan_traj_sim(env, x_b, x_l, x_g, seq, t0):
    """Imagined B/L/G positions through the true simulator (a scratch env so
    the live episode is untouched)."""
    scratch = env
    saved = scratch.state()
    out = []
    scratch.set_state(list(x_b), list(x_l), list(x_g), t0)
    for k, u in enumerate(seq):
        r = scratch.step(np.asarray(u).tolist())
        if k % PLAN_STRIDE == 0:
            out.append(_round(list(r["x_b"][:3]) + list(r["x_l"][:3]) + list(r["x_g"][:3]), 2))
        if r["done"]:
            break
    scratch.set_state(list(saved[0]), list(saved[1]), list(saved[2]), saved[3])
    return out


def record(args) -> dict:
    env = lbg.Env(
        guard_policy=args.guard,
        guard_params=args.guard_params,
        t_max=args.t_max,
        r_capture=args.r_capture,
        dock_time=args.dock_time,
        r_intercept=args.r_intercept,
        guard_frac_min=args.guard_frac_min,
        guard_frac_max=args.guard_frac_max,
        guard_jitter=args.guard_jitter,
        bandit_range_min=args.bandit_range_min,
        bandit_range_max=args.bandit_range_max,
        max_separation=args.max_separation,
        guard_u_max=args.guard_u_max,
        lady_evasion_interval=args.lady_evasion_interval,
        lady_evasion_dv=args.lady_evasion_dv,
    )
    env.reset(args.seed)
    a_d, b_d = np.array(env.a_d), np.array(env.b_d)

    rollout = None
    plan_env = None
    if args.planner == "model":
        if args.model_type == "physics":
            rollout = eval_task.PhysicsRollout(
                args.ckpt, args.guard, a_d, b_d,
                r_intercept=args.r_intercept, r_capture=args.r_capture,
            )
        else:
            rollout = eval_task.ModelRollout(
                args.ckpt, args.guard,
                r_intercept=args.r_intercept, r_capture=args.r_capture,
            )
    else:
        plan_env = lbg.Env(
            guard_policy=args.guard, guard_params=args.guard_params,
            t_max=args.t_max, r_capture=args.r_capture, dock_time=args.dock_time,
            r_intercept=args.r_intercept,
        )
        plan_env.reset(args.seed)

    x_b0, x_l0, x_g0, _ = env.state()
    frames = [{
        "t": 0.0,
        "x_b": list(x_b0), "x_l": list(x_l0), "x_g": list(x_g0),
        "u_b": [0, 0, 0], "u_g": [0, 0, 0],
    }]
    plans: list[dict] = []
    min_gb = float(np.linalg.norm(np.asarray(x_g0[:3]) - np.asarray(x_b0[:3])))

    rng = np.random.default_rng(args.seed)
    mean = np.zeros((args.horizon, 3))
    outcome = None
    while outcome is None:
        x_b, x_l, x_g, t_now = env.state()
        d_bl_now = float(np.linalg.norm(np.asarray(x_b[:3]) - np.asarray(x_l[:3])))
        terminal = d_bl_now < 80.0
        horizon = 50 if terminal else args.horizon
        replan = 5 if terminal else args.replan
        if len(mean) != horizon:
            mean = np.vstack([mean, np.zeros((max(0, horizon - len(mean)), 3))])[:horizon]
        r_avoid = args.r_intercept + 40.0
        if args.planner == "sim":
            eval_batch = lambda cand: env.simulate_batch(x_b, x_l, x_g, cand.tolist())
            experts = guidance_seeds_true(x_b, x_l, x_g, a_d, b_d, horizon, r_avoid)
        else:
            eval_batch = lambda cand: rollout.eval_batch(x_b, x_l, x_g, cand)
            experts = rollout.guidance_seeds(x_b, x_l, x_g, horizon, r_avoid)
        seq, _ = cem_plan(
            eval_batch, mean, horizon, args.pop, args.elites, args.iters, rng,
            seeds=experts + basic_seeds(x_b, x_l, horizon),
        )

        traj = (plan_traj_model(rollout, x_b, x_l, x_g, seq) if args.planner == "model"
                else plan_traj_sim(plan_env, x_b, x_l, x_g, seq, t_now))
        plans.append({"t": round(t_now, 2), "traj": traj})

        for u in seq[:replan]:
            r = env.step(np.asarray(u).tolist())
            frames.append({
                "t": round(r["t"], 2),
                "x_b": _round(r["x_b"]), "x_l": _round(r["x_l"]), "x_g": _round(r["x_g"]),
                "u_b": _round(r["u_b"], 4), "u_g": _round(r["u_g"], 4),
            })
            gb = float(np.linalg.norm(np.asarray(r["x_g"][:3]) - np.asarray(r["x_b"][:3])))
            min_gb = min(min_gb, gb)
            if r["done"]:
                outcome = r["outcome"]
                break
        mean = np.vstack([seq[replan:], np.zeros((replan, 3))])

    return {
        "guard": args.guard,
        "seed": args.seed,
        "outcome": outcome,
        "t_end": round(env.t, 2),
        "dv": list(env.dv),
        "r_capture": args.r_capture,
        "dock_time": args.dock_time,
        "r_intercept": args.r_intercept,
        "dt": env.dt,
        "min_gb": round(min_gb, 2),
        "challenge": args.label,
        "planner": args.planner_label,
        "frames": frames,
        "plans": plans,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--guard", default="sentinel")
    ap.add_argument("--planner", choices=["sim", "model"], default="model")
    ap.add_argument("--model-type", choices=["delta", "physics"], default="physics")
    ap.add_argument("--ckpt", default="checkpoints/v2_guard6.pt")
    ap.add_argument("--seed", type=int, default=20000)
    ap.add_argument("--horizon", type=int, default=100)
    ap.add_argument("--replan", type=int, default=20)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--elites", type=int, default=8)
    ap.add_argument("--iters", type=int, default=3)
    # score-shaping knobs (the MoC tuner surface)
    ap.add_argument("--a-brake", type=float, default=None)
    ap.add_argument("--urgency", type=float, default=None)
    ap.add_argument("--keepout-margin", type=float, default=None)
    # env knobs — same surface as eval_task
    ap.add_argument("--r-capture", type=float, default=1.0)
    ap.add_argument("--dock-time", type=float, default=5.0)
    ap.add_argument("--r-intercept", type=float, default=1.0)
    ap.add_argument("--guard-frac-min", type=float, default=0.0)
    ap.add_argument("--guard-frac-max", type=float, default=0.6)
    ap.add_argument("--guard-jitter", type=float, default=100.0)
    ap.add_argument("--bandit-range-min", type=float, default=300.0)
    ap.add_argument("--bandit-range-max", type=float, default=700.0)
    ap.add_argument("--t-max", type=float, default=240.0)
    # Both are carried by the wide10k challenge preset. Without them the
    # recorder silently falls back to the 2 km spawn box and an uncapped
    # Guard, so the recorded episode is not the one eval_task benchmarked.
    ap.add_argument("--max-separation", type=float, default=2000.0)
    ap.add_argument("--guard-u-max", type=float, default=0.0,
                    help="0 = uncapped, matching eval_task")
    ap.add_argument("--guard-params", default=None)
    ap.add_argument("--lady-evasion-interval", type=float, default=0.0)
    ap.add_argument("--lady-evasion-dv", type=float, default=0.0)
    ap.add_argument("--challenge", default=None)
    ap.add_argument("--label", default="", help="challenge string shown in the replay HUD")
    ap.add_argument("--planner-label", default="", help="planner string shown in the replay HUD")
    ap.add_argument("--out", default="replay.json")
    args = ap.parse_args()

    if args.challenge:
        p = Path(args.challenge)
        if not p.exists():
            p = Path(__file__).parent / "challenges" / f"{args.challenge}.json"
        preset = json.loads(p.read_text())
        import sys
        explicit = {a.lstrip("-").replace("-", "_") for a in sys.argv[1:] if a.startswith("--")}
        for key, value in preset.items():
            if key == "guards":
                if "guard" not in explicit:
                    args.guard = value.split(",")[0]
            elif key not in explicit:
                setattr(args, key, value)
        print(f"challenge preset: {p.name} → {preset}")

    # eval_task's scoring reads these as module globals (same surface the
    # tuner adapts); keep the recorder's run identical to the benchmark's.
    eval_task.R_CAPTURE = args.r_capture
    eval_task.R_INTERCEPT = args.r_intercept
    eval_task.DOCK_TIME = args.dock_time
    if args.a_brake is not None:
        eval_task.A_BRAKE = args.a_brake
    if args.urgency is not None:
        eval_task.URGENCY_W = args.urgency
    if args.keepout_margin is not None:
        eval_task.KEEPOUT_MARGIN = args.keepout_margin

    ep = record(args)
    Path(args.out).write_text(json.dumps(ep))
    print(f"{ep['outcome']} t={ep['t_end']}s dv_b={ep['dv'][0]:.2f} m/s "
          f"min_gb={ep['min_gb']} m frames={len(ep['frames'])} plans={len(ep['plans'])} "
          f"→ {args.out}")


if __name__ == "__main__":
    main()
