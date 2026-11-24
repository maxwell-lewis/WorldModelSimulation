"""Task-level world-model evaluation: MPC/CEM capture rates.

Runs the same CEM planner twice per episode set:
  - planner=sim   : candidate rollouts through the TRUE simulator
                    (lbg.Env.simulate_batch — the oracle upper bound)
  - planner=model : candidate rollouts through the learned world model

The gap between the two capture rates is the task-level quality measure of
the world model (spec: world-model evaluation item 4).

Requires the lbg extension (maturin develop) and a trained checkpoint.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path as _Path

import numpy as np
import torch

import lbg
from dataset import GUARD_POLICIES, POS_SCALE, U_SCALE, _state_scale
from dogfight import FIGHT, ModeArbiter, fight_seeds, home_value
from model import DeltaMLP
from robust import RobustRollout

R_CAPTURE = 1.0  # docking: Bandit must reach within 1 m of Lady
DOCK_TIME = 5.0  # ...and stay there continuously this long (no fly-bys)
R_INTERCEPT = 1.0
ECBF_RADIUS = 0.0  # >0: planner keep-out widens so the filter is a backstop
U_MAX = 0.05
DT = 0.2


A_BRAKE = 0.06  # braking authority for the glide-slope envelope, m/s²
# Tunable score weights — the controller-configuration surface a MoC-style
# Tuner agent adapts per scenario (see train/tune_baseline.py).
URGENCY_W = 20.0     # reward on brakeable closing speed
KEEPOUT_MARGIN = 25.0  # keep-out margin above the intercept sphere, m
DWELL_W = 50.0       # partial-dwell credit per step inside the dock sphere


def score_summary(s: dict) -> float:
    """Higher is better for Bandit.

    Rendezvous shaping: reward closing speed up to the braking envelope
    v = √(2·a·d) (urgency without guaranteed overshoot), penalize excess
    closing speed and perpendicular velocity (tangential drift the thrust
    budget can't shed — HCW Coriolis makes this expensive to accumulate).
    """
    if s["intercepted_step"] is not None:
        return -1e5 + s["intercepted_step"]
    # A capture that cuts through the ECBF keep-out will be blocked by the
    # safety filter at execution — award the bonus only to compliant paths.
    if s["captured_step"] is not None and s["min_gb"] >= ECBF_RADIUS:
        return 1e5 - 10.0 * s["captured_step"]
    rel_r = np.asarray(s["final_rel_r"])
    rel_v = np.asarray(s["final_rel_v"])
    d = np.linalg.norm(rel_r)
    v_close = -float(rel_v @ rel_r) / max(d, 1e-9)  # >0 when closing
    v_perp = np.sqrt(max(float(rel_v @ rel_v) - v_close * v_close, 0.0))
    v_ok = np.sqrt(2.0 * A_BRAKE * max(d - R_CAPTURE, 0.0))

    val = -d - 0.2 * s["min_bl"]
    val += URGENCY_W * min(v_close, v_ok)     # urgency: close as fast as brakeable
    val -= 300.0 * max(0.0, v_close - v_ok)   # overshoot guard
    val -= 100.0 * max(0.0, v_perp - 0.1 * v_ok - 0.2)  # kill tangential drift
    # Partial-dwell credit: time spent inside the dock sphere is progress
    # even when the full dock_time isn't reached within the horizon.
    val += DWELL_W * s.get("inside_steps", 0)
    # Soft keep-out around the Guard: margin above the intercept sphere, or
    # above the ECBF keep-out when the safety filter is active (so the
    # planner routes around the barrier instead of fighting it).
    keep_out = max(R_INTERCEPT + KEEPOUT_MARGIN, ECBF_RADIUS + 10.0)
    val -= 50.0 * max(0.0, keep_out - s["min_gb"])
    return val


THREAT_W = 1000.0   # penalty for the worst predicted Guard threat in the horizon
THREAT_TAU = 8.0    # s of Guard closing that count as danger distance
THREAT_M0 = 4.0     # danger margin above the intercept sphere when the Guard is not closing
CPA_W = 0.0         # penalty for a small Guard miss distance projected past the horizon
CPA_M = 30.0        # miss distance, m above the intercept sphere, at which the penalty ends
CPA_T = 300.0       # s: closest approaches further out than this are ignored


def threat(d_gb, closing):
    """Guard threat in [0, 1]: 1 at the intercept sphere, 0 outside a danger
    radius that grows with the Guard's closing speed. A Guard that sits still
    or drifts away only threatens within THREAT_M0 of the sphere, so a Guard
    parked beside Lady does not scare the Bandit off the dock."""
    reach = THREAT_M0 + THREAT_TAU * np.maximum(closing, 0.0)
    return np.clip(1.0 - (d_gb - R_INTERCEPT) / reach, 0.0, 1.0) ** 2


def score_race(s: dict) -> float:
    """Capture-seeking score: the legacy rendezvous shaping, with the static
    keep-out replaced by a closing-speed-aware threat penalty.

    Outcomes inside the horizon still dominate (+1e5 capture, -1e5
    intercept). The threat term is bounded by THREAT_W, well below what a
    capture is worth, and is zero for a Guard that is not closing, which is
    what stops the planner hovering outside a parked Guard until timeout.
    """
    if s["intercepted_step"] is not None:
        return -1e5 + s["intercepted_step"]
    if s["captured_step"] is not None:
        return 1e5 - 10.0 * s["captured_step"]
    rel_r = np.asarray(s["final_rel_r"])
    rel_v = np.asarray(s["final_rel_v"])
    d = np.linalg.norm(rel_r)
    v_close = -float(rel_v @ rel_r) / max(d, 1e-9)
    v_perp = np.sqrt(max(float(rel_v @ rel_v) - v_close * v_close, 0.0))
    v_ok = np.sqrt(2.0 * A_BRAKE * max(d - R_CAPTURE, 0.0))

    val = -d - 0.2 * s["min_bl"]
    val += URGENCY_W * min(v_close, v_ok)
    val -= 300.0 * max(0.0, v_close - v_ok)
    val -= 100.0 * max(0.0, v_perp - 0.1 * v_ok - 0.2)
    val += DWELL_W * s.get("inside_steps", 0)
    val -= THREAT_W * s["threat_max"]
    # Past the horizon: if both craft coast from the horizon end, how close
    # does the Guard pass? A head-on Bandit has to open this miss distance
    # long before the 10 s horizon can see the intercept.
    if CPA_W > 0.0 and s.get("cpa_miss") is not None:
        val -= CPA_W * float(np.clip(1.0 - (s["cpa_miss"] - R_INTERCEPT) / CPA_M, 0.0, 1.0)) ** 2
    return val


FIGHT_MISS_W = 20.0   # reward per metre of projected Guard miss distance
FIGHT_MISS_CAP = 50.0 # a miss wider than this is already won
FIGHT_OPEN_W = 50.0   # reward per m/s of Guard range opening at the horizon end
FIGHT_LADY_W = 0.1    # progress still counts, so a fight drifts toward Lady


def score_fight(s: dict) -> float:
    """FIGHT mode score: win position on the Guard rather than close on Lady.
    Bounded, and only ever flown while the arbiter's fly-home value says it
    beats racing."""
    if s["intercepted_step"] is not None:
        return -1e5 + s["intercepted_step"]
    if s["captured_step"] is not None:
        return 1e5 - 10.0 * s["captured_step"]
    val = FIGHT_MISS_W * min(s["cpa_miss"], FIGHT_MISS_CAP)
    val += FIGHT_OPEN_W * s["gb_open"]
    val -= FIGHT_LADY_W * float(np.linalg.norm(s["final_rel_r"]))
    val -= THREAT_W * s["threat_max"]
    return val


SCORE = score_summary


def guidance_u(x_b, x_l):
    """Velocity-tracking rendezvous law: fly the braking-envelope glide
    slope toward Lady. Verified to capture standalone; used as the expert
    seed candidate that CEM refines (e.g. bending around the Guard)."""
    rel_r = np.asarray(x_l[:3]) - np.asarray(x_b[:3])
    rel_v = np.asarray(x_l[3:6]) - np.asarray(x_b[3:6])
    d = np.linalg.norm(rel_r)
    los = rel_r / max(d, 1e-9)
    v_ok = np.sqrt(2.0 * A_BRAKE * max(d - 0.5 * R_CAPTURE, 0.0))
    v_des = min(v_ok, 12.0) * los
    return np.clip(0.2 * (v_des + rel_v), -U_MAX, U_MAX)


def evade_u(x_b, x_l, x_g, r_avoid):
    """Guidance law plus radial repulsion from the Guard — the seed CEM
    needs when the straight line runs through the intercept sphere."""
    u = guidance_u(x_b, x_l)
    away = np.asarray(x_b[:3]) - np.asarray(x_g[:3])
    d = np.linalg.norm(away)
    if d < r_avoid and d > 1e-9:
        u = u + (away / d) * U_MAX * (1.0 - d / r_avoid) * 2.0
    return np.clip(u, -U_MAX, U_MAX)


def guidance_seeds_true(x_b, x_l, x_g, a_d, b_d, horizon, r_avoid):
    """Open-loop expert sequences rolled through the TRUE Bandit/Lady
    dynamics: straight rendezvous and a guard-evading variant (Guard
    approximated as ballistic for seed construction only — the CEM's
    simulator evaluation uses the real guard policy)."""
    seqs = []
    for law in (lambda b, l, g: guidance_u(b, l), lambda b, l, g: evade_u(b, l, g, r_avoid)):
        xb, xl, xg = np.asarray(x_b), np.asarray(x_l), np.asarray(x_g)
        seq = np.zeros((horizon, 3))
        for k in range(horizon):
            u = law(xb, xl, xg)
            seq[k] = u
            xb = a_d @ xb + b_d @ u
            xl = a_d @ xl
            xg = a_d @ xg
        seqs.append(seq)
    return seqs


def dodge_seeds(x_b, x_g, horizon):
    """Full thrust across the Guard line of sight, four ways, for half the
    horizon then coasting. CEM refines them; without them a pop-64 search
    around the rendezvous seeds rarely finds a sideways break."""
    los = np.asarray(x_g[:3]) - np.asarray(x_b[:3])
    n = np.linalg.norm(los)
    if n < 1e-9:
        return []
    los = los / n
    a = np.cross(los, [0.0, 0.0, 1.0])
    if np.linalg.norm(a) < 1e-6:
        a = np.cross(los, [1.0, 0.0, 0.0])
    a = a / np.linalg.norm(a)
    b = np.cross(los, a)
    seeds = []
    for d in (a, -a, b, -b):
        seq = np.zeros((horizon, 3))
        seq[: horizon // 2] = np.clip(U_MAX * d / np.abs(d).max(), -U_MAX, U_MAX)
        seeds.append(seq)
    return seeds


def basic_seeds(x_b, x_l, horizon):
    los = np.asarray(x_l[:3]) - np.asarray(x_b[:3])
    n = np.linalg.norm(los)
    los = los / n if n > 1e-9 else np.zeros(3)
    burn = np.tile(U_MAX * los, (horizon, 1))
    return [burn, np.zeros((horizon, 3))]


def cem_plan(eval_batch, mean, horizon, pop, elites, iters, rng, seeds=(), score=None):
    score = score or SCORE
    std = np.full((horizon, 3), 0.5 * U_MAX)
    best_seq, best_score = mean, -np.inf
    for _ in range(iters):
        cand = mean[None] + std[None] * rng.standard_normal((pop, horizon, 3))
        cand = np.clip(cand, -U_MAX, U_MAX)
        cand[0] = mean  # keep the warm start in the population
        for j, s in enumerate(seeds):
            cand[1 + j] = s
        scores = np.array([score(s) for s in eval_batch(cand)])
        top = np.argsort(scores)[-elites:]
        if scores[top[-1]] > best_score:
            best_score = scores[top[-1]]
            best_seq = cand[top[-1]].copy()
        mean = cand[top].mean(axis=0)
        std = cand[top].std(axis=0) + 1e-4
    return best_seq, best_score


class ModelRollout:
    """Batch open-loop rollouts through the learned model with the same
    summary statistics the true simulator reports (endpoint distances; no
    segment check — the model predicts at dt resolution only)."""

    def __init__(
        self,
        ckpt: str,
        guard: str,
        r_intercept: float = R_INTERCEPT,
        r_capture: float = R_CAPTURE,
    ):
        self.model = DeltaMLP()
        self.model.load_state_dict(torch.load(ckpt, map_location="cpu"))
        self.model.eval()
        self.r_intercept = r_intercept
        self.r_capture = r_capture
        self.scale = torch.as_tensor(_state_scale(), dtype=torch.float32)
        onehot = np.zeros(len(GUARD_POLICIES), dtype=np.float32)
        onehot[GUARD_POLICIES.index(guard)] = 1.0
        self.onehot = torch.as_tensor(onehot)

    @torch.no_grad()
    def guidance_seeds(self, x_b, x_l, x_g, horizon, r_avoid) -> list[np.ndarray]:
        """Expert sequences (straight + guard-evading) rolled through the
        LEARNED model — including its predicted guard motion. The model
        branch never touches true dynamics; that's the point."""
        laws = (
            lambda b, l, g: guidance_u(b, l),
            lambda b, l, g: evade_u(b, l, g, r_avoid),
        )
        seqs = []
        for law in laws:
            state = np.concatenate([x_b, x_l, x_g])
            s = (torch.as_tensor(state, dtype=torch.float32) / self.scale)[None]
            onehot = self.onehot[None]
            seq = np.zeros((horizon, 3))
            for k in range(horizon):
                sm = (s * self.scale)[0].numpy()
                u = law(sm[0:6], sm[6:12], sm[12:18])
                seq[k] = u
                u_t = torch.as_tensor(u / U_SCALE, dtype=torch.float32)[None]
                s = s + self.model(s, u_t, onehot)
            seqs.append(seq)
        return seqs

    @torch.no_grad()
    def eval_batch(self, x_b, x_l, x_g, cand: np.ndarray) -> list[dict]:
        pop, horizon, _ = cand.shape
        state = np.concatenate([x_b, x_l, x_g])
        s = (torch.as_tensor(state, dtype=torch.float32) / self.scale).repeat(pop, 1)
        onehot = self.onehot.repeat(pop, 1)
        u_seq = torch.as_tensor(cand / U_SCALE, dtype=torch.float32)

        min_bl = torch.full((pop,), np.inf)
        min_gb = torch.full((pop,), np.inf)
        final_rel = torch.zeros(pop, 6)
        captured = torch.full((pop,), -1, dtype=torch.long)
        intercepted = torch.full((pop,), -1, dtype=torch.long)
        alive = torch.ones(pop, dtype=torch.bool)
        final_bl = torch.zeros(pop)
        final_vbl = torch.zeros(pop)
        dwell = torch.zeros(pop, dtype=torch.long)
        inside_steps = torch.zeros(pop, dtype=torch.long)
        dock_steps = max(1, round(DOCK_TIME / DT))

        for k in range(horizon):
            s = s + self.model(s, u_seq[:, k, :], onehot)
            sm = s * self.scale
            d_bl = torch.linalg.norm(sm[:, 0:3] - sm[:, 6:9], dim=1)
            d_gb = torch.linalg.norm(sm[:, 12:15] - sm[:, 0:3], dim=1)
            v_bl = torch.linalg.norm(sm[:, 3:6] - sm[:, 9:12], dim=1)
            min_bl = torch.minimum(min_bl, torch.where(alive, d_bl, min_bl))
            min_gb = torch.minimum(min_gb, torch.where(alive, d_gb, min_gb))
            final_bl = torch.where(alive, d_bl, final_bl)
            final_vbl = torch.where(alive, v_bl, final_vbl)
            rel = sm[:, 0:6] - sm[:, 6:12]
            final_rel = torch.where(alive[:, None], rel, final_rel)
            hit_int = alive & (d_gb < self.r_intercept)
            intercepted[hit_int] = k + 1
            alive = alive & ~hit_int
            inside = d_bl < self.r_capture
            inside_steps += (alive & inside).long()
            dwell = torch.where(alive & inside, dwell + 1, torch.zeros_like(dwell))
            hit_cap = alive & (dwell >= dock_steps)
            captured[hit_cap] = k + 1
            alive = alive & ~hit_cap
        return [
            {
                "min_bl": float(min_bl[i]),
                "min_gb": float(min_gb[i]),
                "final_bl": float(final_bl[i]),
                "final_vbl": float(final_vbl[i]),
                "final_rel_r": final_rel[i, 0:3].numpy(),
                "final_rel_v": final_rel[i, 3:6].numpy(),
                "captured_step": int(captured[i]) if captured[i] >= 0 else None,
                "intercepted_step": int(intercepted[i]) if intercepted[i] >= 0 else None,
                "inside_steps": int(inside_steps[i]),
            }
            for i in range(pop)
        ]


class PhysicsRollout:
    """World model v2 (physics-informed): exact (A_d, B_d) propagation for
    all craft; the only learned component is the guard's action û_g(state).
    Bandit/Lady prediction is exact by construction. Same interface as
    ModelRollout — the planner can't tell them apart."""

    def __init__(self, ckpt, guard, a_d, b_d,
                 r_intercept: float = 1.0, r_capture: float = 1.0):
        from load_guard_net import load_guard_net
        self.net = load_guard_net(ckpt)
        self.a_t = torch.as_tensor(a_d, dtype=torch.float64).T
        self.b_t = torch.as_tensor(b_d, dtype=torch.float64).T
        self.scale = torch.as_tensor(_state_scale(), dtype=torch.float64)
        onehot = np.zeros(len(GUARD_POLICIES), dtype=np.float32)
        onehot[GUARD_POLICIES.index(guard)] = 1.0
        self.onehot = torch.as_tensor(onehot)
        self.onehot_eye = torch.eye(len(GUARD_POLICIES), dtype=torch.float32)
        self.r_intercept = r_intercept
        self.r_capture = r_capture

        from router import ExpertBank

        self.bank = ExpertBank(ckpt)

    @torch.no_grad()
    def _rollout(self, x_b, x_l, x_g, u_seq, guard_index=None):
        """u_seq: (pop, H, 3) tensor float64. Yields (xb, xl, xg) per step."""
        pop = u_seq.shape[0]
        xb = torch.as_tensor(np.asarray(x_b), dtype=torch.float64).repeat(pop, 1)
        xl = torch.as_tensor(np.asarray(x_l), dtype=torch.float64).repeat(pop, 1)
        xg = torch.as_tensor(np.asarray(x_g), dtype=torch.float64).repeat(pop, 1)
        row = self.onehot if guard_index is None else self.onehot_eye[guard_index]
        onehot = row.repeat(pop, 1)
        for k in range(u_seq.shape[1]):
            state_norm = (torch.cat([xb, xl, xg], dim=1) / self.scale).to(torch.float32)
            u_g = (self.net(state_norm, onehot).to(torch.float64)) * U_SCALE
            xb = xb @ self.a_t + u_seq[:, k, :] @ self.b_t
            xl = xl @ self.a_t
            xg = xg @ self.a_t + u_g @ self.b_t
            yield xb, xl, xg

    @torch.no_grad()
    def eval_batch(self, x_b, x_l, x_g, cand: np.ndarray, guard_index=None) -> list[dict]:
        pop = cand.shape[0]
        u_seq = torch.as_tensor(np.clip(cand, -U_MAX, U_MAX), dtype=torch.float64)
        min_bl = torch.full((pop,), np.inf, dtype=torch.float64)
        min_gb = torch.full((pop,), np.inf, dtype=torch.float64)
        captured = torch.full((pop,), -1, dtype=torch.long)
        intercepted = torch.full((pop,), -1, dtype=torch.long)
        alive = torch.ones(pop, dtype=torch.bool)
        final_rel = torch.zeros(pop, 6, dtype=torch.float64)
        final_bl = torch.zeros(pop, dtype=torch.float64)
        dwell = torch.zeros(pop, dtype=torch.long)
        inside_steps = torch.zeros(pop, dtype=torch.long)
        dock_steps = max(1, round(DOCK_TIME / DT))
        threat_max = torch.zeros(pop, dtype=torch.float64)
        gb_prev = torch.as_tensor(np.asarray(x_g[:3]) - np.asarray(x_b[:3]),
                                  dtype=torch.float64).repeat(pop, 1)
        gb_end = torch.as_tensor(np.asarray(x_g) - np.asarray(x_b),
                                 dtype=torch.float64).repeat(pop, 1)
        k = 0
        for xb, xl, xg in self._rollout(x_b, x_l, x_g, u_seq, guard_index):
            k += 1
            d_bl = torch.linalg.norm(xb[:, :3] - xl[:, :3], dim=1)
            gb = xg[:, :3] - xb[:, :3]
            # Segment minimum over the step, as the env's intercept check does:
            # a fast head-on pass can tunnel the 1 m sphere between samples.
            w = gb - gb_prev
            t_min = (-(gb_prev * w).sum(1) / (w * w).sum(1).clamp_min(1e-18)).clamp(0.0, 1.0)
            d_gb = torch.linalg.norm(gb_prev + t_min[:, None] * w, dim=1)
            gb_prev = gb
            closing = -((xg[:, 3:] - xb[:, 3:]) * gb).sum(1) / d_gb.clamp_min(1e-9)
            th = torch.as_tensor(threat(d_gb.numpy(), closing.numpy()))
            threat_max = torch.where(alive, torch.maximum(threat_max, th), threat_max)
            min_bl = torch.minimum(min_bl, torch.where(alive, d_bl, min_bl))
            min_gb = torch.minimum(min_gb, torch.where(alive, d_gb, min_gb))
            final_bl = torch.where(alive, d_bl, final_bl)
            rel = xb - xl
            final_rel = torch.where(alive[:, None], rel, final_rel)
            hit_int = alive & (d_gb < self.r_intercept)
            intercepted[hit_int] = k
            alive = alive & ~hit_int
            inside = d_bl < self.r_capture
            inside_steps += (alive & inside).long()
            dwell = torch.where(alive & inside, dwell + 1, torch.zeros_like(dwell))
            hit_cap = alive & (dwell >= dock_steps)
            captured[hit_cap] = k
            alive = alive & ~hit_cap
            gb_end = torch.where(alive[:, None], torch.cat([gb, xg[:, 3:] - xb[:, 3:]], 1), gb_end)
        r, v = gb_end[:, :3], gb_end[:, 3:]
        t_cpa = (-(r * v).sum(1) / (v * v).sum(1).clamp_min(1e-12)).clamp(0.0, CPA_T)
        cpa_miss = torch.linalg.norm(r + t_cpa[:, None] * v, dim=1)
        gb_open = (r * v).sum(1) / torch.linalg.norm(r, dim=1).clamp_min(1e-9)
        return [
            {
                "min_bl": float(min_bl[i]),
                "min_gb": float(min_gb[i]),
                "final_bl": float(final_bl[i]),
                "final_vbl": float(torch.linalg.norm(final_rel[i, 3:6])),
                "final_rel_r": final_rel[i, 0:3].numpy(),
                "final_rel_v": final_rel[i, 3:6].numpy(),
                "captured_step": int(captured[i]) if captured[i] >= 0 else None,
                "intercepted_step": int(intercepted[i]) if intercepted[i] >= 0 else None,
                "inside_steps": int(inside_steps[i]),
                "threat_max": float(threat_max[i]),
                "cpa_miss": float(cpa_miss[i]),
                "gb_open": float(gb_open[i]),
            }
            for i in range(pop)
        ]

    @torch.no_grad()
    def guidance_seeds(self, x_b, x_l, x_g, horizon, r_avoid) -> list[np.ndarray]:
        laws = (
            lambda b, l, g: guidance_u(b, l),
            lambda b, l, g: evade_u(b, l, g, r_avoid),
        )
        seqs = []
        for law in laws:
            xb, xl, xg = (np.asarray(v, dtype=float) for v in (x_b, x_l, x_g))
            seq = np.zeros((horizon, 3))
            for k in range(horizon):
                u = law(xb, xl, xg)
                seq[k] = u
                # step one frame through the physics + guard net
                step_u = torch.as_tensor(u, dtype=torch.float64)[None, None, :]
                for nb, nl, ng in self._rollout(xb, xl, xg, step_u):
                    xb, xl, xg = nb[0].numpy(), nl[0].numpy(), ng[0].numpy()
            seqs.append(seq)
        return seqs

    @torch.no_grad()
    def imagine_home(self, x_b, x_l, x_g, seq, home_steps, r_avoid=41.0) -> float:
        """Fly `seq`, then fly home on the evade law, all against the learned
        Guard, and return the home_value of where that ends up."""
        xb, xl, xg = (np.asarray(v, dtype=float) for v in (x_b, x_l, x_g))
        dock_steps = max(1, round(DOCK_TIME / DT))
        dwell = 0
        gb_prev = xg[:3] - xb[:3]
        for k in range(len(seq) + home_steps):
            u = seq[k] if k < len(seq) else evade_u(xb, xl, xg, r_avoid)
            step_u = torch.as_tensor(np.clip(u, -U_MAX, U_MAX), dtype=torch.float64)[None, None, :]
            for nb, nl, ng in self._rollout(xb, xl, xg, step_u):
                xb, xl, xg = nb[0].numpy(), nl[0].numpy(), ng[0].numpy()
            gb = xg[:3] - xb[:3]
            w = gb - gb_prev
            t_min = np.clip(-(gb_prev @ w) / max(w @ w, 1e-18), 0.0, 1.0)
            if np.linalg.norm(gb_prev + t_min * w) < self.r_intercept:
                return home_value(None, k + 1, 0.0, 0.0)
            gb_prev = gb
            d_bl = np.linalg.norm(xb[:3] - xl[:3])
            dwell = dwell + 1 if d_bl < self.r_capture else 0
            if dwell >= dock_steps:
                return home_value(k + 1, None, d_bl, 0.0)
        d_gb = np.linalg.norm(gb)
        closing = -float((xg[3:] - xb[3:]) @ gb) / max(d_gb, 1e-9)
        return home_value(None, None, d_bl, float(threat(d_gb, closing)), THREAT_W)


def run_episode(guard, planner, seed, args, model_rollout=None, log=None, env=None):
    if env is None:
        env = lbg.Env(
            guard_policy=guard,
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
            lady_evasion_interval=args.lady_evasion_interval,
            lady_evasion_dv=args.lady_evasion_dv,
            switch_interval=args.switch_interval,
            switch_pool=args.switch_pool,
            max_separation=args.max_separation,
            guard_u_max=args.guard_u_max,
        )
        env.reset(seed)
    ecbf = None
    if args.ecbf_radius > 0.0:
        from safety import EcbfFilter
        ecbf = EcbfFilter(args.ecbf_radius, u_max=env.u_max)
    a_d, b_d = np.array(env.a_d), np.array(env.b_d)

    router = None
    if args.router != "oracle" and planner != "sim":
        from dataset import GUARD_POLICIES
        from router import GuardRouter, load_sigmas

        router = GuardRouter(
            n_guards=len(GUARD_POLICIES),
            sigmas=load_sigmas(args.router_sigma, GUARD_POLICIES),
            switch_rate=args.router_switch_rate,
            dt=DT,
        )

    rng = np.random.default_rng(seed)
    mean = np.zeros((args.horizon, 3))
    outcome = None
    min_gb = np.inf
    arbiter = None
    if getattr(args, "dogfight", False):
        arbiter = ModeArbiter(args.fight_margin, args.fight_dwell, args.fight_budget,
                              args.fight_stay_margin)
    while True:
        x_b, x_l, x_g, _t = env.state()
        # Terminal docking phase: short horizon + fast replan. Open-loop model
        # error at k=100 (~1.5 m) exceeds the 1 m dock radius; inside 80 m the
        # planner needs the k≤50 regime (~0.5 m) and 1 s feedback.
        d_bl_now = float(np.linalg.norm(np.asarray(x_b[:3]) - np.asarray(x_l[:3])))
        terminal = d_bl_now < 80.0
        horizon = 50 if terminal else args.horizon
        replan = 5 if terminal else args.replan
        # A closing Guard: execute less of each plan open loop, so the dodge
        # tracks the pursuer instead of committing to a 2 s old guess.
        gb = np.asarray(x_g) - np.asarray(x_b)
        d_gb_now = float(np.linalg.norm(gb[:3]))
        closing_now = -float(gb[3:] @ gb[:3]) / max(d_gb_now, 1e-9)
        threatened = threat(d_gb_now, 2.0 * closing_now) > 0.0
        if threatened:
            replan = min(replan, args.threat_replan)
        # A head-on Guard pass is decided 20-40 s before contact, well past a
        # 10 s horizon. Stretch the horizon through the predicted pass, so
        # the intercept itself (and the progress after it) is what is scored.
        t_contact = d_gb_now / closing_now if closing_now > 0.0 else np.inf
        if args.pass_window > 0.0 and t_contact < args.pass_window:
            horizon = max(horizon, min(round((t_contact + 10.0) / DT), args.pass_max_h))
            replan = min(replan, args.pass_replan)
            threatened = True
        # The arbiter only spends planning time on a Guard that is coming, or
        # on deciding when to break off a fight already under way.
        contested = arbiter is not None and arbiter.allowed and (
            arbiter.mode == FIGHT or t_contact < args.fight_window)
        if contested:
            threatened = True
            replan = min(replan, args.pass_replan)
        if len(mean) != horizon:
            mean = np.vstack([mean, np.zeros((max(0, horizon - len(mean)), 3))])[:horizon]
        r_avoid = args.r_intercept + 40.0
        if planner == "sim":
            eval_batch = lambda cand: env.simulate_batch(x_b, x_l, x_g, cand.tolist())
            experts = guidance_seeds_true(x_b, x_l, x_g, a_d, b_d, horizon, r_avoid)
        else:
            if router is not None:
                idx = (
                    [router.map_index]
                    if args.router == "map"
                    else router.plausible(args.router_threshold)
                )
                planning_rollout = RobustRollout(model_rollout, idx)
            else:
                planning_rollout = model_rollout
            eval_batch = lambda cand: planning_rollout.eval_batch(x_b, x_l, x_g, cand)
            experts = model_rollout.guidance_seeds(x_b, x_l, x_g, horizon, r_avoid)
        pop, elites, iters = args.pop, args.elites, args.iters
        if threatened:
            pop, iters = args.threat_pop or pop, args.threat_iters or iters
            elites = max(elites, pop // 8)
        def plan_race():
            return cem_plan(
                eval_batch, mean, horizon, pop, elites, iters, rng,
                seeds=experts + basic_seeds(x_b, x_l, horizon)
                + (dodge_seeds(x_b, x_g, horizon) if threatened and args.dodge_seeds else []),
            )[0]

        def plan_fight():
            h = max(args.fight_horizon, min(round((min(t_contact, 1e6) + 10.0) / DT), args.pass_max_h))
            m = np.vstack([mean, np.zeros((max(0, h - len(mean)), 3))])[:h]
            return cem_plan(eval_batch, m, h, pop, elites, iters, rng,
                            seeds=fight_seeds(x_b, x_g, h, U_MAX), score=score_fight)[0]

        if not contested:
            seq = plan_race()
        elif arbiter.due(_t):
            home = round(args.fight_home / DT)
            seq_race, seq_fight = plan_race(), plan_fight()
            v_race = model_rollout.imagine_home(x_b, x_l, x_g, seq_race, home, r_avoid)
            v_fight = model_rollout.imagine_home(x_b, x_l, x_g, seq_fight, home, r_avoid)
            seq = seq_fight if arbiter.decide(_t, v_race, v_fight) == FIGHT else seq_race
        else:
            seq = plan_fight() if arbiter.mode == FIGHT else plan_race()
        for u in seq[:replan]:
            if ecbf is not None:
                xb_now, _, xg_now, _ = env.state()
                u = ecbf.filter(u, xb_now, xg_now)
            if router is not None:
                xb_k, xl_k, xg_k, _ = env.state()
            r = env.step(np.asarray(u).tolist())
            if arbiter is not None:
                arbiter.tick(DT)
            xb_s, _, xg_s, _ = env.state()
            min_gb = min(min_gb, float(np.linalg.norm(np.asarray(xg_s[:3]) - np.asarray(xb_s[:3]))))
            if router is not None:
                from router import recover_u_g

                _, _, xg_next, _ = env.state()
                # u_G(k) is recovered from the step k -> k+1, and the experts
                # are evaluated at state k -- the state the Guard actually
                # acted on. Evaluating them at state k+1 instead would compare
                # an action against predictions made one step late, and would
                # disagree with the convention Task 7 calibrated the sigmas
                # under (steps[i]'s state paired with steps[i+1]'s u_g). The
                # residuals would inflate for every expert at once, so the
                # posterior would read under-confident and nothing would fail
                # loudly enough to notice.
                u_obs = recover_u_g(xg_k, xg_next, a_d, b_d)
                router.update(
                    u_obs,
                    model_rollout.bank.predict(np.concatenate([xb_k, xl_k, xg_k])),
                )
            if r["done"]:
                outcome = r["outcome"]
                break
        if outcome is not None:
            if arbiter is not None and log is not None:
                log.update(arbiter.summary())
            return outcome, env.t, env.dv[0], (ecbf.triggers if ecbf else 0), min_gb
        mean = np.vstack([seq[replan:], np.zeros((replan, 3))])


_ARGS = None
_ROLLOUTS: dict = {}


def _worker_init(args) -> None:
    global _ARGS, R_INTERCEPT, R_CAPTURE, DOCK_TIME, ECBF_RADIUS
    _ARGS = args
    R_INTERCEPT, R_CAPTURE = args.r_intercept, args.r_capture
    DOCK_TIME, ECBF_RADIUS = args.dock_time, args.ecbf_radius
    global SCORE, THREAT_W, THREAT_TAU, THREAT_M0, CPA_W, CPA_M, CPA_T
    SCORE = score_race if args.reward == "race" else score_summary
    THREAT_W, THREAT_TAU, THREAT_M0 = args.threat_w, args.threat_tau, args.threat_m0
    CPA_W, CPA_M, CPA_T = args.cpa_w, args.cpa_m, args.cpa_t
    if args.workers > 1:
        torch.set_num_threads(1)


def _model_rollout(guard: str):
    args = _ARGS
    if guard not in _ROLLOUTS:
        if args.model_type == "physics":
            probe = lbg.Env(guard_policy=guard)
            _ROLLOUTS[guard] = PhysicsRollout(
                args.ckpt, guard, np.array(probe.a_d), np.array(probe.b_d),
                r_intercept=args.r_intercept, r_capture=args.r_capture,
            )
        else:
            _ROLLOUTS[guard] = ModelRollout(
                args.ckpt, guard,
                r_intercept=args.r_intercept, r_capture=args.r_capture,
            )
    return _ROLLOUTS[guard]


def _job(job):
    planner, guard, seed = job
    mr = _model_rollout(guard) if planner == "model" else None
    log: dict = {}
    return run_episode(guard, planner, seed, _ARGS, mr, log), log


def build_parser() -> argparse.ArgumentParser:
    """eval_task's full CLI surface. Shared by main() and by callers that
    drive the planner programmatically (train/imagine.py), so they get every
    default instead of a hand-copied namespace that drifts."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/v0_long.pt")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20000)
    ap.add_argument("--horizon", type=int, default=50)
    ap.add_argument("--replan", type=int, default=10)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--elites", type=int, default=8)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--planners", default="sim,model")
    ap.add_argument("--model-type", choices=["delta", "physics"], default="delta")
    ap.add_argument("--guards", default=",".join(GUARD_POLICIES))
    # Challenge knobs (env defaults are the spec values):
    ap.add_argument("--r-capture", type=float, default=1.0)
    ap.add_argument("--dock-time", type=float, default=5.0)
    ap.add_argument("--r-intercept", type=float, default=1.0)
    ap.add_argument("--guard-frac-min", type=float, default=0.0)
    ap.add_argument("--guard-frac-max", type=float, default=0.6)
    ap.add_argument("--guard-jitter", type=float, default=100.0)
    # 1 m docking in 240 s bounds reachable starts (worst-case axis-aligned
    # authority 0.05 m/s² → d ≲ 720 m); default challenge range stays feasible.
    ap.add_argument("--bandit-range-min", type=float, default=300.0)
    ap.add_argument("--bandit-range-max", type=float, default=700.0)
    ap.add_argument("--t-max", type=float, default=240.0)
    ap.add_argument("--max-separation", type=float, default=2000.0)
    ap.add_argument("--guard-u-max", type=float, default=0.0,
                    help="Guard acceleration cap, m/s^2; 0 = uncapped")
    ap.add_argument("--guard-params", default=None,
                    help="JSON object of guard policy parameters")
    # Paper alignment: moving-target Lady + ECBF keep-out (0 = off).
    ap.add_argument("--lady-evasion-interval", type=float, default=0.0)
    ap.add_argument("--lady-evasion-dv", type=float, default=0.0)
    ap.add_argument("--ecbf-radius", type=float, default=0.0)
    # Named challenge preset (train/challenges/<name>.json or a path).
    # Explicit CLI flags still win over preset values.
    ap.add_argument("--per-episode", action="store_true",
                    help="print one line per episode — needed to pick a seed "
                         "to record a replay from")
    ap.add_argument("--challenge", default=None)
    ap.add_argument("--router", choices=["oracle", "map", "robust"], default="oracle",
                    help="oracle: ground-truth guard one-hot (upper bound). "
                         "map: router argmax. robust: minimax over the plausible set.")
    # Resolved against this file, not the cwd: every other documented
    # invocation in this repo runs from the repo root, where a bare
    # "checkpoints/..." does not exist. Only the oracle arm survives a
    # missing sigma file (it never loads one), so a cwd-dependent default
    # fails in exactly the two arms under test and not in the baseline.
    ap.add_argument("--router-sigma",
                    default=str(_Path(__file__).parent / "checkpoints" / "router_sigma6.json"))
    ap.add_argument("--router-switch-rate", type=float, default=1.0 / 40.0)
    ap.add_argument("--router-threshold", type=float, default=0.05)
    # Mid-episode guard switching. 0.0 = fixed guard, as before. This is
    # what makes the three router arms comparable on the case they exist
    # for: against a FIXED guard the posterior converges, |P| collapses to
    # a singleton, and oracle/map/robust are provably identical.
    ap.add_argument("--switch-interval", type=float, default=0.0,
                    help="mean seconds between mid-episode guard switches; 0 = off")
    ap.add_argument("--switch-pool", default=None,
                    help="comma-separated policies to switch among "
                         "(default: the whole registry)")
    ap.add_argument("--workers", type=int, default=1,
                    help="episodes run in parallel processes (one torch thread each)")
    ap.add_argument("--reward", choices=["legacy", "race"], default="legacy",
                    help="legacy: the original score_summary. race: see score_race")
    ap.add_argument("--threat-w", type=float, default=THREAT_W)
    ap.add_argument("--threat-tau", type=float, default=THREAT_TAU)
    ap.add_argument("--threat-m0", type=float, default=THREAT_M0)
    ap.add_argument("--threat-replan", type=int, default=10**9,
                    help="replan every N steps while the Guard threatens "
                         "(default: off, use --replan)")
    ap.add_argument("--cpa-w", type=float, default=CPA_W)
    ap.add_argument("--cpa-m", type=float, default=CPA_M)
    ap.add_argument("--cpa-t", type=float, default=CPA_T)
    ap.add_argument("--threat-pop", type=int, default=0,
                    help="CEM population while the Guard threatens (0 = --pop)")
    ap.add_argument("--threat-iters", type=int, default=0,
                    help="CEM iterations while the Guard threatens (0 = --iters)")
    ap.add_argument("--pass-window", type=float, default=0.0,
                    help="s: when a closing Guard is this close to contact, plan through the pass (0 = off)")
    ap.add_argument("--pass-max-h", type=int, default=250, help="longest pass horizon, steps")
    ap.add_argument("--pass-replan", type=int, default=5, help="replan interval during a pass, steps")
    ap.add_argument("--dodge-seeds", action="store_true",
                    help="add sideways-break CEM seeds while the Guard threatens")
    ap.add_argument("--dogfight", action="store_true",
                    help="let the world model choose between racing Lady and fighting the Guard")
    ap.add_argument("--fight-window", type=float, default=60.0,
                    help="s to Guard contact at which the arbiter starts comparing modes")
    ap.add_argument("--fight-margin", type=float, default=500.0,
                    help="imagined value FIGHT must win by before it is entered")
    ap.add_argument("--fight-stay-margin", type=float, default=500.0,
                    help="imagined value FIGHT must keep winning by to continue")
    ap.add_argument("--fight-dwell", type=float, default=5.0, help="s between mode decisions")
    ap.add_argument("--fight-budget", type=float, default=300.0,
                    help="s of fighting allowed per episode")
    ap.add_argument("--fight-horizon", type=int, default=100, help="shortest fight plan, steps")
    ap.add_argument("--fight-home", type=float, default=60.0,
                    help="s of imagined fly-home used to compare modes")
    return ap


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()

    # The router's experts ARE the physics model's GuardNet heads: it reads
    # them off `PhysicsRollout.bank`. `ModelRollout` (--model-type delta) has
    # no such attribute, so the combination below would build the router, plan
    # with it, and only then die with an AttributeError partway through the
    # first executed step. Reject it here, where the message can say why.
    if args.router != "oracle" and args.model_type != "physics":
        ap.error(
            f"--router {args.router} requires --model-type physics; the router's "
            "experts are the physics world model's guard heads, which the delta "
            "model does not have"
        )

    if args.reward == "race" and (args.model_type != "physics"
                                  or "sim" in args.planners.split(",")):
        ap.error("--reward race needs --planners model --model-type physics; "
                 "only PhysicsRollout reports the Guard threat it scores")
    if args.dogfight and (args.reward != "race" or args.router != "oracle"):
        ap.error("--dogfight needs --reward race and --router oracle")

    if args.challenge:
        import json as _json
        import sys as _sys
        p = _Path(args.challenge)
        if not p.exists():
            p = _Path(__file__).parent / "challenges" / f"{args.challenge}.json"
        preset = _json.loads(p.read_text())
        explicit = {a.lstrip("-").replace("-", "_") for a in _sys.argv[1:] if a.startswith("--")}
        for key, value in preset.items():
            if key not in explicit:
                setattr(args, key, value)
        print(f"challenge preset: {p.name} → {preset}")

    global R_INTERCEPT, R_CAPTURE, DOCK_TIME, ECBF_RADIUS
    R_INTERCEPT = args.r_intercept
    R_CAPTURE = args.r_capture
    DOCK_TIME = args.dock_time
    ECBF_RADIUS = args.ecbf_radius

    print(
        f"CEM: horizon={args.horizon} replan={args.replan} pop={args.pop} "
        f"elites={args.elites} iters={args.iters}; {args.episodes} episodes/guard; "
        f"reward={args.reward}"
    )
    jobs = [(planner, guard, args.seed + i)
            for planner in args.planners.split(",")
            for guard in args.guards.split(",")
            for i in range(args.episodes)]
    if args.workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(args.workers, _worker_init, (args,)) as pool:
            results = pool.map(_job, jobs, chunksize=1)
    else:
        _worker_init(args)
        results = [_job(j) for j in jobs]
    by_key = dict(zip(jobs, results))

    for planner in args.planners.split(","):
        for guard in args.guards.split(","):
            counts: Counter = Counter()
            cap_times, dvs, trigs = [], [], []
            for i in range(args.episodes):
                (outcome, t, dv, ntrig, min_gb), log = by_key[(planner, guard, args.seed + i)]
                if args.per_episode:
                    fight = (f"  fought {log['fight_s']:5.1f}s in {log['engagements']} engagements"
                             if log else "")
                    print(
                        f"  {guard:<14} seed {args.seed + i}  {outcome:<9} t {t:7.1f}s  "
                        f"Δv_B {dv:6.2f} m/s  min_gb {min_gb:7.1f} m{fight}",
                        flush=True,
                    )
                counts[outcome] += 1
                dvs.append(dv)
                trigs.append(ntrig)
                if outcome == "capture":
                    cap_times.append(t)
            tc = f"{np.mean(cap_times):6.1f}s" if cap_times else "     —"
            ecbf_note = (
                f"  ecbf_trig {np.mean(trigs):5.1f}/ep" if args.ecbf_radius > 0 else ""
            )
            print(
                f"{planner:<6} {guard:<15} capture {counts['capture']:2d}/{args.episodes}"
                f"  intercept {counts['intercept']:2d}  timeout {counts['timeout']:2d}"
                f"  mean t_capture {tc}  mean Δv_B {np.mean(dvs):5.2f} m/s{ecbf_note}"
            )


if __name__ == "__main__":
    main()
