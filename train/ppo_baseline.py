"""Model-free PPO baseline for the Bandit, on the same challenge the planner plays.

The policy sees relative states (Bandit-Lady, Guard-Bandit, Guard-Lady) in
symlog units, the guard one-hot (the planner gets it too), elapsed time and
dock dwell. One action is held for `--repeat` env ticks. Reward is a terminal
+10 capture, -10 intercept or timeout, plus shaping by the change in a
potential, which sums to phi(end) - phi(start). The potential rewards
progress toward Lady, dwell inside the dock sphere and distance from the
Guard. Training runs a curriculum (`CURRICULUM`): the dock sphere and spawn
range start easy and tighten to the real challenge as capture rate passes
`--advance`. Without it PPO never docks once and learns to flee the Guard.

    python train/ppo_baseline.py train --challenge wide10k --steps 50000000
    python train/ppo_baseline.py eval --ckpt checkpoints/ppo_wide10k.pt
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import lbg
from dataset import GUARD_POLICIES

TRAIN_SEED0 = 1_000_000  # far from every evaluation seed
OBS_DIM = 3 * 7 + len(GUARD_POLICIES) + 2
# (r_capture m, dock_time s, bandit_range_max m); the last stage is the challenge.
CURRICULUM = [(50.0, 1.0, 2000.0), (20.0, 2.0, 4000.0), (10.0, 3.0, 7000.0),
              (5.0, 5.0, 10000.0), (2.0, 5.0, 10000.0), (1.0, 5.0, 10000.0)]


def symlog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def load_challenge(name: str) -> dict:
    p = Path(name)
    if not p.exists():
        p = Path(__file__).parent / "challenges" / f"{name}.json"
    return json.loads(p.read_text())


def observe(x_b, x_l, x_g, t, dwell, guard_idx, cfg) -> np.ndarray:
    x_b, x_l, x_g = (np.asarray(v) for v in (x_b, x_l, x_g))
    parts = []
    for a, b in ((x_l, x_b), (x_g, x_b), (x_g, x_l)):
        rel = a - b
        parts += [symlog(rel[:3]), symlog(rel[3:]), [np.log1p(np.linalg.norm(rel[:3]))]]
    onehot = np.zeros(len(GUARD_POLICIES))
    onehot[guard_idx] = 1.0
    parts += [onehot, [t / cfg["t_max"], dwell / cfg["dock_time"]]]
    return np.concatenate(parts).astype(np.float32)


def potential(x_b, x_l, x_g, dwell, cfg, guard_w) -> float:
    d_bl = np.linalg.norm(np.asarray(x_b[:3]) - np.asarray(x_l[:3]))
    d_gb = np.linalg.norm(np.asarray(x_g[:3]) - np.asarray(x_b[:3]))
    # Log term for the final metres, linear term so that drifting away keeps
    # costing: under discounting a log alone makes fleeing nearly free.
    phi = -np.log1p(d_bl) - d_bl / 1000.0 + 2.0 * dwell / cfg["dock_time"]
    phi -= guard_w * np.clip(1.0 - d_gb / 100.0, 0.0, 1.0)
    return float(phi)


class VecEnv:
    """N lbg envs, guards dealt round-robin, auto-reset on episode end."""

    def __init__(self, n, cfg, repeat, gamma, guard_w, guards, seed0=TRAIN_SEED0):
        self.cfg, self.repeat, self.gamma, self.guard_w = cfg, repeat, gamma, guard_w
        self.guard_idx = [GUARD_POLICIES.index(guards[i % len(guards)]) for i in range(n)]
        self.next_seed = seed0
        self.done_stats: list[tuple[str, str, float]] = []
        self.set_cfg(cfg)

    def set_cfg(self, cfg):
        """Rebuild every env under `cfg`; running episodes are dropped."""
        self.cfg = cfg
        self.envs = [lbg.Env(guard_policy=GUARD_POLICIES[g], **cfg) for g in self.guard_idx]
        self.u_max = self.envs[0].u_max
        for e in self.envs:
            self._reset(e)

    def _reset(self, e):
        e.reset(self.next_seed)
        self.next_seed += 1

    def _obs(self, i):
        e = self.envs[i]
        x_b, x_l, x_g, t = e.state()
        return observe(x_b, x_l, x_g, t, e.dwell, self.guard_idx[i], self.cfg)

    def obs(self):
        return np.stack([self._obs(i) for i in range(len(self.envs))])

    def step(self, actions):
        rew = np.zeros(len(self.envs), dtype=np.float32)
        done = np.zeros(len(self.envs), dtype=np.float32)
        for i, (e, a) in enumerate(zip(self.envs, actions)):
            u = (np.clip(a, -1.0, 1.0) * self.u_max).tolist()
            x_b, x_l, x_g, _ = e.state()
            phi0 = potential(x_b, x_l, x_g, e.dwell, self.cfg, self.guard_w)
            for _ in range(self.repeat):
                r = e.step(u)
                if r["done"]:
                    break
            phi1 = potential(r["x_b"], r["x_l"], r["x_g"], r["dwell"], self.cfg, self.guard_w)
            # Undiscounted difference: gamma * phi1 - phi0 would pay
            # (1 - gamma) * |phi| per step for simply being far from Lady.
            rew[i] = phi1 - phi0
            if r["done"]:
                # The potential is kept at its true end value. Zeroing it would
                # pay out -phi0 on any ending, which makes fleeing to a distant
                # timeout worth more than a capture.
                rew[i] += {"capture": 10.0, "intercept": -10.0, "timeout": -10.0}[r["outcome"]]
                done[i] = 1.0
                self.done_stats.append((GUARD_POLICIES[self.guard_idx[i]], r["outcome"], r["t"]))
                self._reset(e)
        return self.obs(), rew, done


class RunningNorm:
    def __init__(self, dim):
        self.mean, self.var, self.n = np.zeros(dim), np.ones(dim), 1e-4

    def update(self, x):
        m, v, k = x.mean(0), x.var(0), len(x)
        tot = self.n + k
        delta = m - self.mean
        self.mean = self.mean + delta * k / tot
        self.var = (self.var * self.n + v * k + delta ** 2 * self.n * k / tot) / tot
        self.n = tot

    def __call__(self, x):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -10, 10).astype(np.float32)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, hidden=256):
        super().__init__()

        def mlp(out):
            return nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out))

        self.pi, self.v = mlp(3), mlp(1)
        self.log_std = nn.Parameter(torch.full((3,), -0.5))

    def dist(self, obs):
        return torch.distributions.Normal(self.pi(obs), self.log_std.exp())


def train(args):
    cfg = load_challenge(args.challenge)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    guards = args.guards.split(",")
    stages = CURRICULUM if args.curriculum else [CURRICULUM[-1]]

    def stage_cfg(k):
        r_cap, dock, rng_max = stages[k]
        return {**cfg, "r_capture": r_cap, "dock_time": dock, "bandit_range_max": rng_max,
                "max_separation": max(cfg["max_separation"], rng_max + 500.0)}

    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
    stage, stage_start = 0, 0
    venv = VecEnv(args.envs, stage_cfg(0), args.repeat, args.gamma, args.guard_w, guards,
                  seed0=TRAIN_SEED0 + 100_000 * args.seed)
    norm = RunningNorm(OBS_DIM)
    # Rewards are scaled by the running std of the discounted return, as in
    # CleanRL's NormalizeReward; unscaled returns of ~-8 let the value loss
    # swamp the policy gradient.
    ret_norm, disc_ret = RunningNorm(1), np.zeros(args.envs)
    net = ActorCritic()
    if args.init:
        net.load_state_dict(ck["net"])
        norm.mean, norm.var = ck["mean"], ck["var"]
    # The std floor keeps exploring: with no floor, run f's std collapsed from
    # 0.6 to 0.01 (1% of u_max) and it never left curriculum stage 0.
    lo_std, hi_std = np.log(args.min_std), np.log(args.max_std)
    with torch.no_grad():
        net.log_std.clamp_(lo_std, hi_std)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    n, T = args.envs, args.rollout
    obs = venv.obs()
    n_updates = args.steps // (n * T * args.repeat)
    t0, log = time.time(), []
    for upd in range(n_updates):
        frac = 1.0 - upd / n_updates
        for g in opt.param_groups:
            g["lr"] = args.lr * frac
        buf_o = np.zeros((T, n, OBS_DIM), np.float32)
        buf_a = np.zeros((T, n, 3), np.float32)
        buf_lp, buf_r, buf_d, buf_v = (np.zeros((T, n), np.float32) for _ in range(4))
        for k in range(T):
            norm.update(obs)
            o = norm(obs)
            with torch.no_grad():
                ot = torch.as_tensor(o)
                d = net.dist(ot)
                a = d.sample()
                buf_lp[k] = d.log_prob(a).sum(-1).numpy()
                buf_v[k] = net.v(ot).squeeze(-1).numpy()
            buf_o[k], buf_a[k] = o, a.numpy()
            obs, r, buf_d[k] = venv.step(buf_a[k])
            disc_ret = disc_ret * args.gamma + r
            ret_norm.update(disc_ret[:, None])
            disc_ret *= 1.0 - buf_d[k]
            buf_r[k] = r / np.sqrt(ret_norm.var[0] + 1e-8)
        with torch.no_grad():
            last_v = net.v(torch.as_tensor(norm(obs))).squeeze(-1).numpy()
        adv = np.zeros((T, n), np.float32)
        gae = np.zeros(n, np.float32)
        for k in reversed(range(T)):
            nv = last_v if k == T - 1 else buf_v[k + 1]
            delta = buf_r[k] + args.gamma * nv * (1 - buf_d[k]) - buf_v[k]
            gae = delta + args.gamma * args.lam * (1 - buf_d[k]) * gae
            adv[k] = gae
        ret = adv + buf_v
        O, A = torch.as_tensor(buf_o.reshape(T * n, -1)), torch.as_tensor(buf_a.reshape(T * n, -1))
        LP, ADV, RET = (torch.as_tensor(x.reshape(T * n)) for x in (buf_lp, adv, ret))
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        for _ in range(args.epochs):
            perm = torch.randperm(T * n)
            for s in range(0, T * n, args.minibatch):
                idx = perm[s:s + args.minibatch]
                d = net.dist(O[idx])
                ratio = (d.log_prob(A[idx]).sum(-1) - LP[idx]).exp()
                pg = -torch.min(ratio * ADV[idx],
                                ratio.clamp(1 - args.clip, 1 + args.clip) * ADV[idx]).mean()
                vl = 0.5 * (net.v(O[idx]).squeeze(-1) - RET[idx]).pow(2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pg + args.vf * vl - args.ent * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*net.pi.parameters(), net.log_std], 0.5)
                nn.utils.clip_grad_norm_(net.v.parameters(), 0.5)
                opt.step()
                with torch.no_grad():
                    net.log_std.clamp_(lo_std, hi_std)
        steps = (upd + 1) * n * T * args.repeat
        if (upd + 1) % args.log_every == 0 or upd == n_updates - 1:
            recent = venv.done_stats[-600:]
            outc = [o for _, o, _ in recent]
            line = {"steps": steps, "wall_s": round(time.time() - t0), "stage": stage,
                    "episodes": len(venv.done_stats),
                    "capture": outc.count("capture") / max(len(outc), 1),
                    "intercept": outc.count("intercept") / max(len(outc), 1),
                    "timeout": outc.count("timeout") / max(len(outc), 1),
                    "std": float(net.log_std.exp().mean())}
            log.append(line)
            print(json.dumps(line), flush=True)
            save(args.out, net, norm, args, cfg, log)
        recent = venv.done_stats[stage_start:][-600:]
        if (stage < len(stages) - 1 and len(recent) >= 300
                and sum(o == "capture" for _, o, _ in recent) / len(recent) >= args.advance):
            stage += 1
            venv.set_cfg(stage_cfg(stage))
            stage_start = len(venv.done_stats)
            obs = venv.obs()
            print(json.dumps({"steps": steps, "stage": stage, "cfg": stages[stage]}), flush=True)
    save(args.out, net, norm, args, cfg, log)


def save(path, net, norm, args, cfg, log):
    torch.save({"net": net.state_dict(), "mean": norm.mean, "var": norm.var,
                "repeat": args.repeat, "cfg": cfg, "args": vars(args), "log": log}, path)


def load(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = ActorCritic()
    net.load_state_dict(ck["net"])
    net.eval()
    norm = RunningNorm(OBS_DIM)
    norm.mean, norm.var = ck["mean"], ck["var"]
    return net, norm, ck


def run_episode(net, norm, cfg, repeat, guard, seed):
    """Deterministic (mean action) episode. Returns outcome, t, dv, min_gb."""
    e = lbg.Env(guard_policy=guard, **cfg)
    e.reset(seed)
    gi = GUARD_POLICIES.index(guard)
    min_gb = np.inf
    while True:
        x_b, x_l, x_g, t = e.state()
        o = norm(observe(x_b, x_l, x_g, t, e.dwell, gi, cfg)[None])
        with torch.no_grad():
            a = net.pi(torch.as_tensor(o))[0].numpy()
        u = (np.clip(a, -1.0, 1.0) * e.u_max).tolist()
        for _ in range(repeat):
            r = e.step(u)
            min_gb = min(min_gb, float(np.linalg.norm(np.subtract(r["x_g"][:3], r["x_b"][:3]))))
            if r["done"]:
                return r["outcome"], r["t"], e.dv[0], min_gb


def evaluate(args):
    net, norm, ck = load(args.ckpt)
    cfg = ck["cfg"]
    torch.set_num_threads(1)
    for guard in args.guards.split(","):
        rows = [run_episode(net, norm, cfg, ck["repeat"], guard, args.seed + i)
                for i in range(args.episodes)]
        outc = [r[0] for r in rows]
        if args.per_episode:
            for i, (o, t, dv, mg) in enumerate(rows):
                print(f"  {guard:<14} seed {args.seed + i}  {o:<9} t {t:7.1f}s  "
                      f"Δv_B {dv:6.2f} m/s  min_gb {mg:7.1f} m")
        caps = [r[1] for r in rows if r[0] == "capture"]
        tc = f"{np.mean(caps):6.1f}s" if caps else "     —"
        print(f"ppo    {guard:<15} capture {outc.count('capture'):3d}/{len(rows)}"
              f"  intercept {outc.count('intercept'):3d}  timeout {outc.count('timeout'):3d}"
              f"  mean t_capture {tc}  mean Δv_B {np.mean([r[2] for r in rows]):5.2f} m/s",
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--challenge", default="wide10k")
    t.add_argument("--guards", default=",".join(GUARD_POLICIES))
    t.add_argument("--steps", type=int, default=50_000_000, help="env ticks")
    t.add_argument("--envs", type=int, default=64)
    t.add_argument("--rollout", type=int, default=64, help="decisions per env per update")
    t.add_argument("--repeat", type=int, default=5, help="env ticks per decision")
    t.add_argument("--gamma", type=float, default=0.999)
    t.add_argument("--lam", type=float, default=0.95)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--minibatch", type=int, default=1024)
    t.add_argument("--clip", type=float, default=0.2)
    t.add_argument("--vf", type=float, default=0.5)
    t.add_argument("--ent", type=float, default=0.005)
    t.add_argument("--min-std", type=float, default=0.2, help="floor on action std (units of u_max)")
    t.add_argument("--max-std", type=float, default=1.0)
    t.add_argument("--init", default="", help="warm-start net and obs norm from a checkpoint")
    t.add_argument("--guard-w", type=float, default=1.0)
    t.add_argument("--curriculum", type=int, default=1, help="1: tighten the dock in stages")
    t.add_argument("--advance", type=float, default=0.5, help="capture rate that ends a stage")
    t.add_argument("--threads", type=int, default=8)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--log-every", type=int, default=40)
    t.add_argument("--out", default=str(Path(__file__).parent / "checkpoints" / "ppo_wide10k.pt"))
    e = sub.add_parser("eval")
    e.add_argument("--ckpt", default=str(Path(__file__).parent / "checkpoints" / "ppo_wide10k.pt"))
    e.add_argument("--guards", default=",".join(GUARD_POLICIES))
    e.add_argument("--episodes", type=int, default=5)
    e.add_argument("--seed", type=int, default=20000)
    e.add_argument("--per-episode", action="store_true")
    args = ap.parse_args()
    train(args) if args.cmd == "train" else evaluate(args)


if __name__ == "__main__":
    main()
