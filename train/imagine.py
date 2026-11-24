"""Imagined MoC episodes for the `imagine` skill.

The world-model planner (eval_task.run_episode: CEM, terminal docking phase,
race/fight arbiter) flies a whole MoC scenario against a LEARNED Guard: Bandit
and Lady move under exact HCW, the Guard moves by one expert of the guard
bank. Nothing here touches the true Guard policy.

Spec: docs/superpowers/specs/2026-11-23-imagine-skill-design.md
CLI: one JSON request on stdin, one JSON result line on stdout.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

import lbg

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_CKPT = REPO / "export" / "guard_moe" / "checkpoints" / "guard_moe.pt"

# MoC rules (moc/lbg_core/simulate.py Params defaults; moc/oracle/evaluate.py).
MOC_U_MAX = 0.03       # Bandit per-axis acceleration limit, m/s²
MOC_KEEPOUT = 80.0     # keep-out radius; breaching it is the imagined loss, m
MOC_R_CAPTURE = 1.0    # MoC stops the run at d_BL < 1 m
MOC_T_MAX = 900.0      # s
DT = 0.2

MU = 3.986004418e14
R_E = 6378e3
ALT_KM = 400.0


def mean_motion() -> float:
    r0 = R_E + ALT_KM * 1000.0
    return float(np.sqrt(MU / r0**3))


def hcw_matrices() -> tuple[np.ndarray, np.ndarray]:
    a, b = lbg.hcw_discretized(mean_motion(), DT)
    return np.array(a, dtype=float), np.array(b, dtype=float)


def segment_closest(p0, p1) -> float:
    """Closest distance to the origin on the segment p0 -> p1 (lbg-env's
    anti-tunnelling check, crates/lbg-env/src/lib.rs::segment_closest)."""
    p0 = np.asarray(p0, dtype=float)
    w = np.asarray(p1, dtype=float) - p0
    ww = float(w @ w)
    s = float(np.clip(-(p0 @ w) / ww, 0.0, 1.0)) if ww > 0.0 else 0.0
    return float(np.linalg.norm(p0 + s * w))


class ImaginedEnv:
    """The surface of lbg.Env that eval_task.run_episode uses, with the Guard
    replaced by `guard_fn(x_b, x_l, x_g) -> u_G`. Step order and termination
    mirror lbg-env: Guard acts on the current state, Bandit is clipped, all
    three advance together, then segment checks; intercept wins ties.

    guard_fn's output is applied as returned (no clipping), matching
    PhysicsRollout._rollout, so the imagined Guard equals the planner's model."""

    def __init__(self, x_b, x_l, x_g, guard_fn, *, u_max=MOC_U_MAX,
                 r_capture=MOC_R_CAPTURE, r_intercept=MOC_KEEPOUT,
                 t_max=MOC_T_MAX, dt=DT, deadline=None, clock=time.monotonic):
        if abs(dt - DT) > 1e-12:
            raise ValueError("ImaginedEnv uses the project's dt = 0.2 s")
        self.a_d, self.b_d = hcw_matrices()
        self.x_b = np.asarray(x_b, dtype=float).copy()
        self.x_l = np.asarray(x_l, dtype=float).copy()
        self.x_g = np.asarray(x_g, dtype=float).copy()
        self.guard_fn = guard_fn
        self.u_max = float(u_max)
        self.r_capture = float(r_capture)
        self.r_intercept = float(r_intercept)
        self.dt = float(dt)
        self.max_steps = int(round(t_max / dt))
        self._deadline = deadline
        self._clock = clock
        self.t = 0.0
        self.steps = 0
        self.dv = [0.0, 0.0, 0.0]
        self.done = False
        self.outcome = None
        self.max_abs_u_requested = 0.0
        self.history = [(0.0, self.x_b.copy(), self.x_l.copy(), self.x_g.copy())]

    def state(self):
        return list(self.x_b), list(self.x_l), list(self.x_g), self.t

    def _result(self, u_b, u_g) -> dict:
        return {"x_b": list(self.x_b), "x_l": list(self.x_l), "x_g": list(self.x_g),
                "t": self.t, "u_b": [float(v) for v in u_b],
                "u_g": [float(v) for v in u_g], "done": self.done,
                "outcome": self.outcome, "dwell": 0.0}

    def step(self, u_b) -> dict:
        if self.done:
            raise RuntimeError("episode finished")
        if self._deadline is not None and self._clock() >= self._deadline:
            self.done, self.outcome = True, "truncated"
            return self._result(np.zeros(3), np.zeros(3))
        u_req = np.asarray(u_b, dtype=float)
        self.max_abs_u_requested = max(self.max_abs_u_requested, float(np.abs(u_req).max()))
        u_g = np.asarray(self.guard_fn(self.x_b, self.x_l, self.x_g), dtype=float)
        u_b = np.clip(u_req, -self.u_max, self.u_max)
        pb, pl, pg = self.x_b, self.x_l, self.x_g
        self.x_b = self.a_d @ pb + self.b_d @ u_b
        self.x_l = self.a_d @ pl
        self.x_g = self.a_d @ pg + self.b_d @ u_g
        self.dv[0] += float(np.linalg.norm(u_b)) * self.dt
        self.dv[2] += float(np.linalg.norm(u_g)) * self.dt
        self.t += self.dt
        self.steps += 1
        captured = segment_closest(pb[:3] - pl[:3], self.x_b[:3] - self.x_l[:3]) < self.r_capture
        intercepted = segment_closest(pg[:3] - pb[:3], self.x_g[:3] - self.x_b[:3]) < self.r_intercept
        if intercepted:
            self.outcome = "intercept"
        elif captured:
            self.outcome = "capture"
        elif self.steps >= self.max_steps:
            self.outcome = "timeout"
        self.done = self.outcome is not None
        self.history.append((self.t, self.x_b.copy(), self.x_l.copy(), self.x_g.copy()))
        return self._result(u_b, u_g)


# The published dogfight configuration (train/README.md, "Dogfight mode"),
# with MoC's rules substituted for the action layer's.
CANONICAL = dict(
    planners="model", model_type="physics", reward="race", router="oracle",
    threat_replan=1, dodge_seeds=True, pass_window=40.0, dogfight=True,
    r_capture=MOC_R_CAPTURE, dock_time=0.0, r_intercept=MOC_KEEPOUT,
    t_max=MOC_T_MAX, ecbf_radius=0.0, workers=1,
)
# CEM effort. "normal" = the published dogfight settings; "quick" is the
# cheaper default the skill uses (calibrated in Task 5).
EFFORT = {
    "quick": dict(pop=32, iters=2, threat_pop=64, threat_iters=3, replan=10),
    "normal": dict(pop=64, iters=3, threat_pop=256, threat_iters=6, replan=10),
}
A_BRAKE_AT_005 = 0.06   # eval_task.A_BRAKE, tuned at u_max = 0.05


def configure_moc_planner(effort: str = "quick"):
    """Planner args + module globals for MoC rules. Process-local: imagine.py
    runs as its own subprocess, so patching eval_task's globals is safe."""
    import eval_task as et

    if effort not in EFFORT:
        raise ValueError(f"effort must be one of {sorted(EFFORT)}, got {effort!r}")
    args = et.build_parser().parse_args([])
    for key, value in {**CANONICAL, **EFFORT[effort]}.items():
        setattr(args, key, value)
    et._worker_init(args)          # R_INTERCEPT, R_CAPTURE, DOCK_TIME, SCORE, THREAT_*, CPA_*
    et.U_MAX = MOC_U_MAX           # not set by _worker_init; read at call time everywhere
    et.A_BRAKE = A_BRAKE_AT_005 * MOC_U_MAX / 0.05
    return args


def load_rollout(ckpt, guard_model: str):
    """The planner's physics world model with `guard_model`'s expert selected."""
    import eval_task as et
    from dataset import GUARD_POLICIES

    if guard_model not in GUARD_POLICIES:
        raise ValueError(f"guard_model must be one of {GUARD_POLICIES}, got {guard_model!r}")
    a_d, b_d = hcw_matrices()
    roll = et.PhysicsRollout(str(ckpt), guard_model, a_d, b_d,
                             r_intercept=MOC_KEEPOUT, r_capture=MOC_R_CAPTURE)
    width = roll.bank.predict(np.zeros(18)).shape
    if width != (len(GUARD_POLICIES), 3):
        raise ValueError(f"{ckpt}: expert bank shape {width}, expected "
                         f"({len(GUARD_POLICIES)}, 3) for {GUARD_POLICIES}")
    return roll


def expert_guard_fn(rollout):
    """u_G for the rollout's selected expert, computed exactly as
    PhysicsRollout._rollout does (no clip), so the imagined world and the
    planner's model are the same Guard."""
    import torch
    from dataset import U_SCALE

    def fn(x_b, x_l, x_g):
        s = torch.as_tensor(np.concatenate([x_b, x_l, x_g]), dtype=torch.float64)[None]
        with torch.no_grad():
            u = rollout.net((s / rollout.scale).to(torch.float32),
                            rollout.onehot[None]).to(torch.float64) * U_SCALE
        return u[0].numpy()

    return fn


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rdp(pts: np.ndarray, eps: float) -> np.ndarray:
    """Ramer-Douglas-Peucker polyline simplification (keeps both ends)."""
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    length = np.linalg.norm(ab)
    if length < 1e-12:
        d = np.linalg.norm(pts - a, axis=1)
    else:
        d = np.linalg.norm(np.cross(pts - a, ab), axis=1) / length
    i = int(np.argmax(d))
    if d[i] <= eps:
        return np.vstack([a, b])
    left = _rdp(pts[: i + 1], eps)
    right = _rdp(pts[i:], eps)
    return np.vstack([left[:-1], right])


def thin_waypoints(path_rel, max_points: int = 6, cut_radius: float = 100.0):
    """Lady-relative Bandit path -> at most `max_points` waypoints.

    The path is cut where it first enters `cut_radius` (the MPC flies its own
    terminal approach). A path that simplifies to one straight segment means
    "fly direct" and returns []. Otherwise the start (the Bandit's own
    position) is dropped and the turning points plus the cut-off end remain.
    """
    pts = np.asarray(path_rel, dtype=float)
    inside = np.linalg.norm(pts, axis=1) < cut_radius
    if inside.any():
        pts = pts[: int(np.argmax(inside))]
    if len(pts) < 2:
        return []
    if len(_rdp(pts, 1.0)) <= 2:
        return []                       # straight within 1 m: fly direct
    # Cap the count by greedy splitting: always keep the point that deviates
    # most from the current polyline (RDP's top-down order, stopped at
    # max_points segments). Raising RDP's eps instead can jump from "too
    # many" straight to one segment when the turns are all about equal.
    idx = [0, len(pts) - 1]
    while len(idx) - 1 < max_points:
        best, best_d = None, 1.0
        for a, b in zip(idx[:-1], idx[1:]):
            if b - a < 2:
                continue
            seg = pts[a:b + 1]
            ab = pts[b] - pts[a]
            ln = np.linalg.norm(ab)
            d = (np.linalg.norm(seg - pts[a], axis=1) if ln < 1e-12
                 else np.linalg.norm(np.cross(seg - pts[a], ab), axis=1) / ln)
            j = int(np.argmax(d))
            if d[j] > best_d:
                best, best_d = a + j, d[j]
        if best is None:
            break
        idx = sorted(idx + [best])
    simp = pts[idx]
    return [[float(v) for v in w] for w in simp[1:]]


def threat_timeline(ts, xb, xl, xg, radii=(300.0, 150.0, 80.0)) -> dict:
    """Guard threat summary from a state history (rows = steps)."""
    ts = np.asarray(ts, dtype=float)
    d_gb = np.linalg.norm(np.asarray(xg)[:, :3] - np.asarray(xb)[:, :3], axis=1)
    d_bl = np.linalg.norm(np.asarray(xb)[:, :3] - np.asarray(xl)[:, :3], axis=1)
    k = int(np.argmin(d_gb))
    if len(ts) > 1:
        closing = -np.diff(d_gb) / np.diff(ts)
        max_close = max(0.0, float(closing.max()))
    else:
        max_close = 0.0
    first = {}
    for r in radii:
        idx = np.flatnonzero(d_gb < r)
        first[f"{int(r)}"] = float(ts[idx[0]]) if len(idx) else None
    return {"min_d_GB_m": float(d_gb[k]), "t_min_d_GB_s": float(ts[k]),
            "d_BL_at_min_d_GB_m": float(d_bl[k]),
            "max_closing_speed_GB_mps": max_close, "t_first_inside_m": first}


def imagine(x_b, x_l, x_g, guard_model, *, effort="quick", seed=0,
            deadline_s=240.0, t_max=MOC_T_MAX, ckpt=DEFAULT_CKPT, scenario=None) -> dict:
    import torch

    import eval_task as et

    torch.set_num_threads(2)
    t0 = time.monotonic()
    args = configure_moc_planner(effort)
    args.t_max = float(t_max)
    roll = load_rollout(ckpt, guard_model)
    env = ImaginedEnv(x_b, x_l, x_g, expert_guard_fn(roll), t_max=t_max,
                      deadline=(t0 + deadline_s) if deadline_s else None)
    log: dict = {}
    outcome, t_end, _dv, _trig, _min_gb = et.run_episode(
        guard_model, "model", int(seed), args, roll, log, env=env)

    ts = np.array([h[0] for h in env.history])
    xb = np.array([h[1] for h in env.history])
    xl = np.array([h[2] for h in env.history])
    xg = np.array([h[3] for h in env.history])
    rel = xb[:, :3] - xl[:, :3]
    d_gb = np.linalg.norm(xg[:, :3] - xb[:, :3], axis=1)
    notes = []
    if outcome == "truncated":
        notes.append(f"truncated at t={t_end:.1f} s by the {deadline_s} s wall-clock deadline; "
                     "outcome unknown beyond that")
    return {
        "ok": True,
        "scenario": scenario,
        "guard_model": guard_model,
        "effort": effort,
        "seed": int(seed),
        "ckpt": str(ckpt),
        "ckpt_sha256": file_sha256(ckpt),
        "outcome": outcome,
        "t_end_s": float(t_end),
        **threat_timeline(ts, xb, xl, xg),
        "t_inside_80m_s": float((d_gb < MOC_KEEPOUT).sum() * DT),
        "min_d_BL_m": float(np.linalg.norm(rel, axis=1).min()),
        "fight_s": float(log.get("fight_s", 0.0)),
        "engagements": int(log.get("engagements", 0)),
        "waypoints": thin_waypoints(rel[::5]),
        "path_lady_rel": [[float(ts[i]), *map(float, rel[i])] for i in range(0, len(ts), 50)],
        "max_abs_u_requested": float(env.max_abs_u_requested),
        "wall_s": float(time.monotonic() - t0),
        "notes": notes,
    }


_REQUEST_KEYS = {"x_b", "x_l", "x_g", "guard_model", "effort", "seed",
                 "deadline_s", "scenario", "t_max", "ckpt"}


def main() -> int:
    real_stdout = sys.stdout
    try:
        req = json.loads(sys.stdin.read())
        unknown = set(req) - _REQUEST_KEYS
        if unknown:
            raise ValueError(f"unknown request keys {sorted(unknown)}")
        for key in ("x_b", "x_l", "x_g"):
            if len(req.get(key) or []) != 6:
                raise ValueError(f"{key} must be a 6-vector")
        args = {k: v for k, v in req.items() if k not in ("x_b", "x_l", "x_g", "guard_model")}
        # Anything the planner or loaders print must not reach the JSON channel.
        with contextlib.redirect_stdout(sys.stderr):
            result = imagine(req["x_b"], req["x_l"], req["x_g"], req["guard_model"], **args)
        print(json.dumps(result), file=real_stdout, flush=True)
        return 0
    except Exception as e:  # noqa: BLE001 — report, never crash silently
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}),
              file=real_stdout, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
