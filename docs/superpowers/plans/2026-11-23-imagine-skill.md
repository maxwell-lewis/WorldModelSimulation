# `imagine` Skill Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add skill 12, `imagine`, which flies the world-model planner (exact HCW + learned Guard, CEM, race/fight arbiter) entirely in imagination from the pinned MoC scenario and returns the predicted outcome plus Lady-relative waypoints, behind an opt-in study factor.

**Architecture:** `train/imagine.py` (root `.venv`, torch) adds an `ImaginedEnv` with the same surface as `lbg.Env`, configures the existing planner (`eval_task.run_episode`) for MoC rules, and exposes a JSON-in/JSON-out CLI. `moc/skills/imagine/` calls that CLI as a subprocess, so `moc/.venv` stays torch-free. The skill is `optional` in its `SKILL.md`; the registry loads it only when `MOC_OPTIONAL_SKILLS` names it, which the study cell runner sets under `--imagine`.

**Tech Stack:** Python 3 (root `.venv`: torch, numpy, lbg; `moc/.venv`: numpy, pyyaml, lbg), pytest for `train/`, plain scripts for `moc/tests`, PyO3 module `lbg`.

**Spec:** `docs/superpowers/specs/2026-11-23-imagine-skill-design.md`

## Global Constraints

- **No git commits.** The user's standing rule: commit only when asked. Every task ends with a checkpoint that lists changed files instead of committing.
- Never run two heavy jobs in parallel; keep worker counts ≤ 10.
- MoC rules inside imagination: `u_max = 0.03` m/s², keep-out / imagined intercept `80.0` m, capture `1.0` m with `dock_time = 0`, `t_max = 900` s, `dt = 0.2` s.
- Guard bank order (`train/dataset.py::GUARD_POLICIES`): `["pd", "lqdg", "lqdg_defender", "sentinel", "lqdg_hybrid", "zem_dg"]`.
- Default checkpoint: `export/guard_moe/checkpoints/guard_moe.pt` (repo-relative).
- Shared MoC contract untouched: `evaluate()`, `BOUNDS`, `SCENARIOS`, the `lbg_simulate` schema, `Params`. `moc/tests/test_oracle_agent_roundtrip.py` must still PASS.
- `A_d, B_d` come only from `lbg.hcw_discretized(n, dt)` with `n = sqrt(3.986004418e14 / (6378e3 + 400e3)**3)`.
- Imagine budget: 5 calls per run; subprocess timeout 150 s; in-process deadline 100 s.
- Shell is zsh: use arrays for argument lists.

Paths used below:

```
REPO=/home/maxwell/RustroverProjects/WorldModelSimulation
S=/tmp/claude-1000/-home-maxwell-RustroverProjects-WorldModelSimulation/683ca2d3-e2e7-43b2-93a1-dcc48e3a3960/scratchpad
```

`train/` tests run from `train/` with `../.venv/bin/python -m pytest` (that puts `train/` on `sys.path`, which is how existing tests import `eval_task`). `moc/` tests run from `moc/` with `.venv/bin/python tests/<file>.py`.

## File Structure

| File | Responsibility |
|---|---|
| `train/eval_task.py` (modify) | `build_parser()` extracted from `main()`; `run_episode(..., env=None)` |
| `train/imagine.py` (create) | `ImaginedEnv`, MoC planner configuration, `imagine()`, `thin_waypoints()`, CLI |
| `train/tests/test_eval_task_injection.py` (create) | parser defaults, env injection |
| `train/tests/test_imagine.py` (create) | parity, constants, guard-model consistency, waypoints, determinism, truncation, CLI |
| `moc/agent/registry.py` (modify) | `enabled_optional_skills()`; skip `optional` skills unless enabled |
| `moc/skills/imagine/SKILL.md`, `skill.py` (create) | the skill: pinning, budget, cache, subprocess, error mapping |
| `moc/experiments/study_lib.py` (modify) | Recorder imagine fields; `build_prompt(..., imagine)`; record fields |
| `moc/agent/specialists.py` (modify) | `imagine` in each specialist's `skill_subset` |
| `moc/experiments/run_one_agent_cell.py`, `launch_study.py` (modify) | `--imagine` flag, separate default output dirs |
| `moc/tests/test_optional_skills.py`, `test_imagine_skill.py`, `test_imagine_study_factor.py` (create) | moc-side tests |
| `moc/CLAUDE.md`, `CLAUDE.md`, `train/README.md`, the spec (modify) | docs + implementation notes |

---

### Task 1: Make the planner injectable (`build_parser`, `run_episode(env=...)`)

**Files:**
- Modify: `train/eval_task.py` (`run_episode` at ~line 510; `main` at ~line 714)
- Test: `train/tests/test_eval_task_injection.py`

**Interfaces:**
- Produces: `eval_task.build_parser() -> argparse.ArgumentParser` (every flag and default `main()` had); `eval_task.run_episode(guard, planner, seed, args, model_rollout=None, log=None, env=None)` — when `env` is given it is used as-is (no construction, no `reset`).

- [ ] **Step 1: Record the pre-refactor baseline output**

```bash
cd $REPO/train
../.venv/bin/python eval_task.py --planners sim --guards pd,lqdg --episodes 2 --per-episode --t-max 60 > $S/eval_before.txt 2>&1
tail -6 $S/eval_before.txt
```

Expected: per-episode lines plus two summary lines (`sim pd ...`, `sim lqdg ...`).

- [ ] **Step 2: Write the failing tests**

Create `train/tests/test_eval_task_injection.py`:

```python
"""eval_task refactors for imagine: build_parser() and run_episode(env=...)."""
import numpy as np
import pytest

lbg = pytest.importorskip("lbg")
pytest.importorskip("torch")

import eval_task as et

B0 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
L0 = [800.0, 200.0, -50.0, 0.0, 0.0, 0.0]
G0 = [-500.0, -200.0, 100.0, 0.0, 0.0, 0.0]

# eval_task keeps planner settings in module globals; these tests change them
# (via _worker_init / configure_moc_planner). Restore after every test so the
# rest of the suite sees the action layer's values.
_ET_GLOBALS = ("U_MAX", "A_BRAKE", "R_INTERCEPT", "R_CAPTURE", "DOCK_TIME",
               "ECBF_RADIUS", "SCORE", "THREAT_W", "THREAT_TAU", "THREAT_M0",
               "CPA_W", "CPA_M", "CPA_T", "_ARGS")


@pytest.fixture(autouse=True)
def _restore_eval_task_globals():
    import eval_task
    saved = {k: getattr(eval_task, k) for k in _ET_GLOBALS}
    yield
    for k, v in saved.items():
        setattr(eval_task, k, v)


def test_build_parser_has_main_defaults():
    a = et.build_parser().parse_args([])
    assert (a.pop, a.elites, a.iters, a.horizon, a.replan) == (64, 8, 3, 50, 10)
    assert a.reward == "legacy" and a.router == "oracle" and a.dogfight is False
    assert a.r_intercept == 1.0 and a.t_max == 240.0 and a.threat_replan == 10**9


class _NoReset:
    """Proxy over a real lbg.Env that fails loudly if run_episode resets it."""

    def __init__(self, env):
        self._env = env

    def reset(self, seed):
        raise AssertionError("an injected env must not be reset")

    def __getattr__(self, name):
        return getattr(self._env, name)


def test_run_episode_flies_the_injected_env():
    args = et.build_parser().parse_args(
        ["--planners", "sim", "--t-max", "4", "--horizon", "10",
         "--replan", "5", "--pop", "8", "--iters", "1", "--dock-time", "0"])
    et._worker_init(args)
    real = lbg.Env(guard_policy="pd", t_max=4.0, r_capture=1.0, dock_time=0.0)
    real.set_state(B0, L0, G0, 0.0)
    outcome, t, _dv, _trig, _min_gb = et.run_episode("pd", "sim", 0, args, None, {},
                                                     env=_NoReset(real))
    assert outcome == "timeout"
    assert abs(t - 4.0) < 1e-9 and abs(real.t - 4.0) < 1e-9   # the injected env was stepped
```

- [ ] **Step 3: Run to verify they fail**

Run: `cd $REPO/train && ../.venv/bin/python -m pytest tests/test_eval_task_injection.py -q`
Expected: FAIL — `AttributeError: module 'eval_task' has no attribute 'build_parser'` and `TypeError: run_episode() got an unexpected keyword argument 'env'`.

- [ ] **Step 4: Extract `build_parser()`**

In `train/eval_task.py`, move the block in `main()` from `ap = argparse.ArgumentParser()` through the last `ap.add_argument("--fight-home", ...)` (the line before `args = ap.parse_args()`) into a new module-level function placed directly above `def main()`. Body unchanged, only re-indented:

```python
def build_parser() -> argparse.ArgumentParser:
    """eval_task's full CLI surface. Shared by main() and by callers that
    drive the planner programmatically (train/imagine.py), so they get every
    default instead of a hand-copied namespace that drifts."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/v0_long.pt")
    # ... every add_argument line exactly as it was in main(), in order ...
    ap.add_argument("--fight-home", type=float, default=60.0,
                    help="s of imagined fly-home used to compare modes")
    return ap
```

and at the top of `main()`:

```python
def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
```

(`ap.error(...)` calls later in `main()` keep working because `ap` is still the parser.)

- [ ] **Step 5: Add the `env` parameter to `run_episode`**

Change the signature and wrap construction + reset:

```python
def run_episode(guard, planner, seed, args, model_rollout=None, log=None, env=None):
    if env is None:
        env = lbg.Env(
            guard_policy=guard,
            # ... every keyword argument exactly as before ...
            guard_u_max=args.guard_u_max,
        )
        env.reset(seed)
    ecbf = None
```

Nothing else in the function changes.

- [ ] **Step 6: Run the tests**

Run: `cd $REPO/train && ../.venv/bin/python -m pytest tests/test_eval_task_injection.py -q`
Expected: `2 passed`.

Also confirm no cross-test leakage: `../.venv/bin/python -m pytest tests -q -p no:randomly 2>&1 | tail -2` → full suite passes.

- [ ] **Step 7: Prove behaviour is unchanged**

```bash
cd $REPO/train
../.venv/bin/python eval_task.py --planners sim --guards pd,lqdg --episodes 2 --per-episode --t-max 60 > $S/eval_after.txt 2>&1
diff $S/eval_before.txt $S/eval_after.txt && echo IDENTICAL
../.venv/bin/python -m pytest tests -q 2>&1 | tail -3
```

Expected: `IDENTICAL`; full `train/` suite passes (85 previously + 2 new).

- [ ] **Step 8: Checkpoint (no commit)** — changed: `train/eval_task.py`, `train/tests/test_eval_task_injection.py`.

---

### Task 2: `ImaginedEnv` with exact parity to `lbg.Env`

**Files:**
- Create: `train/imagine.py`
- Test: `train/tests/test_imagine.py`

**Interfaces:**
- Produces (module `imagine`): constants `MOC_U_MAX = 0.03`, `MOC_KEEPOUT = 80.0`, `MOC_R_CAPTURE = 1.0`, `MOC_T_MAX = 900.0`, `DT = 0.2`, `REPO`, `DEFAULT_CKPT`; `mean_motion() -> float`; `hcw_matrices() -> (np.ndarray 6x6, np.ndarray 6x3)`; `segment_closest(p0, p1) -> float`; class `ImaginedEnv(x_b, x_l, x_g, guard_fn, *, u_max=MOC_U_MAX, r_capture=MOC_R_CAPTURE, r_intercept=MOC_KEEPOUT, t_max=MOC_T_MAX, dt=DT, deadline=None, clock=time.monotonic)` with `state()`, `step(u_b) -> dict`, attributes `a_d, b_d, u_max, t, dv, steps, done, outcome, history, max_abs_u_requested`. `guard_fn(x_b, x_l, x_g) -> array(3)` (numpy 6-vectors in).

- [ ] **Step 1: Write the failing parity tests**

Create `train/tests/test_imagine.py`:

```python
"""train/imagine.py — imagined MoC episodes for the `imagine` skill."""
import time

import numpy as np
import pytest

lbg = pytest.importorskip("lbg")
torch = pytest.importorskip("torch")

import imagine as im

B0 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
L0 = [800.0, 200.0, -50.0, 0.0, 0.0, 0.0]
G0 = [-500.0, -200.0, 100.0, 0.0, 0.0, 0.0]

# eval_task keeps planner settings in module globals; these tests change them
# (via _worker_init / configure_moc_planner). Restore after every test so the
# rest of the suite sees the action layer's values.
_ET_GLOBALS = ("U_MAX", "A_BRAKE", "R_INTERCEPT", "R_CAPTURE", "DOCK_TIME",
               "ECBF_RADIUS", "SCORE", "THREAT_W", "THREAT_TAU", "THREAT_M0",
               "CPA_W", "CPA_M", "CPA_T", "_ARGS")


@pytest.fixture(autouse=True)
def _restore_eval_task_globals():
    import eval_task
    saved = {k: getattr(eval_task, k) for k in _ET_GLOBALS}
    yield
    for k, v in saved.items():
        setattr(eval_task, k, v)


def _law(x_b, x_l, k):
    d = np.asarray(x_l[:3]) - np.asarray(x_b[:3])
    return list(0.03 * d / max(np.linalg.norm(d), 1e-9)
                + np.array([0.0, 0.01 * np.sin(0.01 * k), 0.0]))


class _Replay:
    """guard_fn that returns the true Guard's u_g recorded from lbg.Env."""

    def __init__(self):
        self.next = None

    def __call__(self, x_b, x_l, x_g):
        u, self.next = self.next, None
        assert u is not None, "guard_fn called without a queued u_g"
        return u


def _run_pair(guard, b0, l0, g0, r_intercept, t_max):
    real = lbg.Env(guard_policy=guard, r_capture=1.0, dock_time=0.0,
                   r_intercept=r_intercept, t_max=t_max, u_max=0.03)
    real.set_state(b0, l0, g0, 0.0)
    rep = _Replay()
    env = im.ImaginedEnv(b0, l0, g0, rep, r_intercept=r_intercept, t_max=t_max)
    assert np.array_equal(np.array(real.a_d), env.a_d)
    assert np.array_equal(np.array(real.b_d), env.b_d)
    worst, k = 0.0, 0
    while True:
        x_b, x_l, _, _ = real.state()
        u = _law(x_b, x_l, k)
        r = real.step(u)
        rep.next = np.asarray(r["u_g"], dtype=float)
        ri = env.step(u)
        for key in ("x_b", "x_l", "x_g"):
            worst = max(worst, float(np.abs(np.asarray(r[key]) - np.asarray(ri[key])).max()))
        assert r["done"] == ri["done"] and r["outcome"] == ri["outcome"], (k, r["outcome"], ri["outcome"])
        k += 1
        if r["done"]:
            return r["outcome"], k, worst


@pytest.mark.parametrize("guard", ["pd", "lqdg"])
def test_parity_long_run(guard):
    outcome, steps, worst = _run_pair(guard, B0, L0, G0, r_intercept=1.0, t_max=300.0)
    assert worst < 1e-9, worst
    assert steps >= 2


def test_parity_forced_capture():
    b0 = [L0[0] + 0.5, L0[1], L0[2], 0.0, 0.0, 0.0]
    outcome, steps, worst = _run_pair("pd", b0, L0, G0, r_intercept=80.0, t_max=60.0)
    assert outcome == "capture" and steps == 1 and worst < 1e-9


def test_parity_forced_intercept():
    g0 = [60.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    outcome, steps, worst = _run_pair("lqdg", B0, L0, g0, r_intercept=80.0, t_max=60.0)
    assert outcome == "intercept" and steps == 1 and worst < 1e-9


def test_deadline_truncates_cleanly():
    env = im.ImaginedEnv(B0, L0, G0, lambda *a: np.zeros(3), deadline=0.0,
                         clock=lambda: 1.0)
    r = env.step([0.0, 0.0, 0.0])
    assert r["done"] and r["outcome"] == "truncated" and env.steps == 0
    with pytest.raises(RuntimeError):
        env.step([0.0, 0.0, 0.0])


def test_clips_and_records_requested_thrust():
    env = im.ImaginedEnv(B0, L0, G0, lambda *a: np.zeros(3))
    r = env.step([0.5, -0.5, 0.01])
    assert r["u_b"] == [0.03, -0.03, 0.01]
    assert env.max_abs_u_requested == pytest.approx(0.5)
    assert len(env.history) == 2
```

- [ ] **Step 2: Run to verify they fail**

Run: `cd $REPO/train && ../.venv/bin/python -m pytest tests/test_imagine.py -q`
Expected: collection error `ModuleNotFoundError: No module named 'imagine'`.

- [ ] **Step 3: Implement `ImaginedEnv`**

Create `train/imagine.py`:

```python
"""Imagined MoC episodes for the `imagine` skill.

The world-model planner (eval_task.run_episode: CEM, terminal docking phase,
race/fight arbiter) flies a whole MoC scenario against a LEARNED Guard: Bandit
and Lady move under exact HCW, the Guard moves by one expert of the guard
bank. Nothing here touches the true Guard policy.

Spec: docs/superpowers/specs/2026-11-23-imagine-skill-design.md
CLI: one JSON request on stdin, one JSON result line on stdout.
"""
from __future__ import annotations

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
    three advance together, then segment checks; intercept wins ties."""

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
```

- [ ] **Step 4: Run the tests**

Run: `cd $REPO/train && ../.venv/bin/python -m pytest tests/test_imagine.py -q`
Expected: `6 passed`. If a parity test fails on `outcome`, compare the step index where they diverge: the only legitimate source is the segment check — fix `ImaginedEnv`, never loosen the test.

- [ ] **Step 5: Checkpoint (no commit)** — changed: `train/imagine.py`, `train/tests/test_imagine.py`.

---

### Task 3: Configure the planner for MoC rules and bind the learned Guard

**Files:**
- Modify: `train/imagine.py` (append)
- Test: `train/tests/test_imagine.py` (append)

**Interfaces:**
- Consumes: `eval_task.build_parser`, `eval_task._worker_init`, `eval_task.PhysicsRollout`, `dataset.GUARD_POLICIES`, `dataset.U_SCALE` (Task 1 + existing).
- Produces: `CANONICAL: dict`, `EFFORT: dict[str, dict]`, `configure_moc_planner(effort="quick") -> argparse.Namespace`, `load_rollout(ckpt, guard_model) -> eval_task.PhysicsRollout`, `expert_guard_fn(rollout) -> callable(x_b, x_l, x_g) -> np.ndarray(3)`, `file_sha256(path) -> str`.

- [ ] **Step 1: Write the failing tests** (append to `train/tests/test_imagine.py`)

```python
import eval_task as et

CKPT = im.DEFAULT_CKPT
needs_ckpt = pytest.mark.skipif(not CKPT.exists(), reason=f"missing {CKPT}")


def test_configure_binds_moc_constants():
    args = im.configure_moc_planner("quick")
    assert et.U_MAX == 0.03
    assert et.R_INTERCEPT == 80.0 and et.R_CAPTURE == 1.0 and et.DOCK_TIME == 0.0
    assert et.SCORE is et.score_race
    assert et.A_BRAKE == pytest.approx(0.036)
    assert args.dogfight and args.reward == "race" and args.router == "oracle"
    assert args.model_type == "physics" and args.t_max == 900.0 and args.ecbf_radius == 0.0
    with pytest.raises(ValueError):
        im.configure_moc_planner("turbo")


@needs_ckpt
def test_load_rollout_rejects_unknown_guard_and_checks_width():
    with pytest.raises(ValueError):
        im.load_rollout(CKPT, "hj_reachability")
    roll = im.load_rollout(CKPT, "pd")
    assert roll.r_intercept == 80.0 and roll.r_capture == 1.0


@needs_ckpt
@pytest.mark.parametrize("guard", ["pd", "lqdg", "zem_dg"])
def test_expert_guard_fn_matches_planner_model(guard):
    roll = im.load_rollout(CKPT, guard)
    fn = im.expert_guard_fn(roll)
    xb, xl, xg = (np.asarray(v, dtype=float) for v in (B0, L0, G0))
    u_seq = torch.zeros((1, 1, 3), dtype=torch.float64)
    (_, _, xg1), = list(roll._rollout(xb, xl, xg, u_seq))
    a_d, b_d = im.hcw_matrices()
    expect = a_d @ xg + b_d @ fn(xb, xl, xg)
    assert np.allclose(xg1[0].numpy(), expect, atol=1e-9)
```

- [ ] **Step 2: Run to verify they fail**

Run: `cd $REPO/train && ../.venv/bin/python -m pytest tests/test_imagine.py -q -k "configure or rollout or guard_fn"`
Expected: FAIL — `AttributeError: module 'imagine' has no attribute 'configure_moc_planner'`.

- [ ] **Step 3: Implement** (append to `train/imagine.py`)

```python
import hashlib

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
    "quick": dict(pop=32, iters=2, threat_pop=64, threat_iters=3, replan=25),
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
    """û_G for the rollout's selected expert, computed exactly as
    PhysicsRollout._rollout does, so the imagined world and the planner's
    model are the same Guard."""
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
```

- [ ] **Step 4: Audit for other thrust/radius constants**

Run: `cd $REPO/train && grep -n "U_MAX\|A_BRAKE\|R_INTERCEPT\|0\.05\b" eval_task.py dogfight.py robust.py safety.py`
Expected: every `U_MAX` / `R_INTERCEPT` / `A_BRAKE` use is a module-global read at call time (covered by the patch) or a parameter fed from one (e.g. `fight_seeds(..., U_MAX)`). Any literal `0.05` that is a thrust limit in a code path used by `planner="model"` must be reported back before continuing — do not silently patch it.

- [ ] **Step 5: Run the tests**

Run: `cd $REPO/train && ../.venv/bin/python -m pytest tests/test_imagine.py -q`
Expected: all pass (`11 passed`; ckpt-dependent ones skip only if the checkpoint is missing — it should exist).

- [ ] **Step 6: Checkpoint (no commit)** — changed: `train/imagine.py`, `train/tests/test_imagine.py`.

---

### Task 4: `imagine()`, waypoint thinning, and the JSON CLI

**Files:**
- Modify: `train/imagine.py` (append)
- Test: `train/tests/test_imagine.py` (append)

**Interfaces:**
- Consumes: Tasks 2–3.
- Produces: `thin_waypoints(path_rel, max_points=6, cut_radius=100.0) -> list[list[float]]`; `imagine(x_b, x_l, x_g, guard_model, *, effort="quick", seed=0, deadline_s=100.0, t_max=MOC_T_MAX, ckpt=DEFAULT_CKPT, scenario=None) -> dict` (keys below); `main()` CLI: stdin JSON `{x_b, x_l, x_g, guard_model, effort?, seed?, deadline_s?, scenario?}` → one stdout JSON line; exit 0 on success, 2 on error with `{"ok": false, "error": ...}`.
- Result keys: `ok, scenario, guard_model, effort, seed, ckpt, ckpt_sha256, outcome, t_end_s, min_d_GB_m, t_inside_80m_s, min_d_BL_m, fight_s, engagements, waypoints, path_lady_rel, max_abs_u_requested, wall_s, notes`.

- [ ] **Step 1: Write the failing tests** (append)

```python
import json
import subprocess
import sys


def test_thin_waypoints_straight_line_is_fly_direct():
    path = np.linspace([-800.0, -200.0, 50.0], [0.0, 0.0, 0.0], 400)
    assert im.thin_waypoints(path) == []


def test_thin_waypoints_keeps_the_corner():
    leg1 = np.linspace([-800.0, 0.0, 0.0], [-800.0, 0.0, 600.0], 200)
    leg2 = np.linspace([-800.0, 0.0, 600.0], [0.0, 0.0, 0.0], 200)
    wps = im.thin_waypoints(np.vstack([leg1, leg2[1:]]))
    assert any(np.allclose(w, [-800.0, 0.0, 600.0], atol=1.0) for w in wps)
    assert all(np.linalg.norm(w) >= 100.0 for w in wps)


def test_thin_waypoints_caps_count_and_cuts_terminal_approach():
    t = np.linspace(0.0, 1.0, 2000)
    zig = np.stack([-900.0 + 700.0 * t, 300.0 * np.sign(np.sin(40.0 * t)) * (1 - t), 0.0 * t], 1)
    tail = np.linspace(zig[-1], [5.0, 5.0, 0.0], 100)
    wps = im.thin_waypoints(np.vstack([zig, tail]))
    assert 1 <= len(wps) <= 6
    assert all(np.linalg.norm(w) >= 100.0 for w in wps)


@needs_ckpt
def test_imagine_is_deterministic_and_bounded():
    kw = dict(effort="quick", seed=0, deadline_s=None, t_max=10.0)
    a = im.imagine(B0, L0, G0, "pd", **kw)
    b = im.imagine(B0, L0, G0, "pd", **kw)
    for r in (a, b):
        r.pop("wall_s")
    assert a == b
    assert a["ok"] and a["outcome"] == "timeout" and a["t_end_s"] == pytest.approx(10.0)
    assert a["max_abs_u_requested"] <= 0.03 + 1e-12     # planner never asks for more
    assert len(a["ckpt_sha256"]) == 64


@needs_ckpt
def test_imagine_deadline_returns_partial():
    r = im.imagine(B0, L0, G0, "lqdg", deadline_s=1e-6)
    assert r["ok"] and r["outcome"] == "truncated"
    assert any("truncated" in n for n in r["notes"])


@needs_ckpt
def test_cli_round_trip_and_errors():
    req = {"x_b": B0, "x_l": L0, "x_g": G0, "guard_model": "pd",
           "deadline_s": 1e-6, "scenario": "pd"}
    p = subprocess.run([sys.executable, str(im.HERE / "imagine.py")], input=json.dumps(req),
                       capture_output=True, text=True, timeout=120, cwd=str(im.HERE))
    assert p.returncode == 0, p.stderr[-500:]
    lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
    assert len(lines) == 1
    out = json.loads(lines[0])
    assert out["ok"] and out["scenario"] == "pd" and out["outcome"] == "truncated"
    bad = subprocess.run([sys.executable, str(im.HERE / "imagine.py")],
                         input=json.dumps({**req, "guard_model": "hj_reachability"}),
                         capture_output=True, text=True, timeout=120, cwd=str(im.HERE))
    assert bad.returncode == 2
    assert json.loads(bad.stdout.strip().splitlines()[-1])["ok"] is False
```

- [ ] **Step 2: Run to verify they fail**

Run: `cd $REPO/train && ../.venv/bin/python -m pytest tests/test_imagine.py -q -k "thin or imagine_ or cli"`
Expected: FAIL — `AttributeError: module 'imagine' has no attribute 'thin_waypoints'`.

- [ ] **Step 3: Implement** (append to `train/imagine.py`)

```python
import contextlib
import json
import sys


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
    eps = 1.0
    simp = _rdp(pts, eps)
    while len(simp) - 1 > max_points:
        eps *= 1.5
        simp = _rdp(pts, eps)
    if len(simp) <= 2:
        return []
    return [[float(v) for v in w] for w in simp[1:]]


def imagine(x_b, x_l, x_g, guard_model, *, effort="quick", seed=0,
            deadline_s=100.0, t_max=MOC_T_MAX, ckpt=DEFAULT_CKPT, scenario=None) -> dict:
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
        "min_d_GB_m": float(d_gb.min()),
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
```

Also: `imagine.py` imports `eval_task`/`dataset` lazily (inside functions) and runs with `cwd = train/`; when executed as a script, `sys.path[0]` is `train/`, so those imports resolve. Keep it that way.

- [ ] **Step 4: Run the tests**

Run: `cd $REPO/train && ../.venv/bin/python -m pytest tests/test_imagine.py -q`
Expected: all pass (`17 passed`).

- [ ] **Step 5: Checkpoint (no commit)** — changed: `train/imagine.py`, `train/tests/test_imagine.py`.

---

### Task 5: Calibrate effort and the deadline on the real 900 s scenario

Measurement task: decides `EFFORT["quick"]` and confirms the 100 s deadline. No new tests.

**Files:**
- Modify (only if the numbers require it): `train/imagine.py` (`EFFORT`)
- Modify: `docs/superpowers/specs/2026-11-23-imagine-skill-design.md` (append "Implementation notes")

- [ ] **Step 1: Time both efforts, full horizon, no deadline**

```bash
cd $REPO/train
for g in pd lqdg; do for e in quick normal; do
  print -r -- "{\"x_b\":[0,0,0,0,0,0],\"x_l\":[800,200,-50,0,0,0],\"x_g\":[-500,-200,100,0,0,0],\"guard_model\":\"$g\",\"effort\":\"$e\",\"deadline_s\":null,\"scenario\":\"$g\"}" \
    | ../.venv/bin/python imagine.py 2>/dev/null \
    | ../.venv/bin/python -c "import json,sys; r=json.loads(sys.stdin.read()); print('$g','$e',r['outcome'],round(r['t_end_s'],1),'wall',round(r['wall_s'],1),'minGB',round(r['min_d_GB_m'],1),'wps',len(r['waypoints']))"
done; done
```

Run sequentially (one at a time). Expected: four lines. Record them.

- [ ] **Step 2: Decide**

Rule: `quick` must finish a full 900 s imagination in ≤ 60 s wall on pd and lqdg. If it does not, halve `pop`/`threat_pop` and raise `replan` to 50 in `EFFORT["quick"]`, rerun Step 1 for `quick`, and repeat at most twice. If `normal` exceeds 100 s, that is acceptable (the deadline truncates it), but record it. Never change `normal` (it is the published configuration).

- [ ] **Step 3: Record**

Append to the spec:

```markdown
## Implementation notes (2026-11-23)

| guard/expert | effort | outcome | t_end (s) | wall (s) | min d_GB (m) | waypoints |
|---|---|---|---|---|---|---|
| ...four rows from Step 1... |

EFFORT["quick"] = {...final values...}. Deadline 100 s, subprocess timeout 150 s.
```

- [ ] **Step 4: Rerun Task 4's tests** if `EFFORT` changed: `cd $REPO/train && ../.venv/bin/python -m pytest tests/test_imagine.py -q` → all pass.

- [ ] **Step 5: Checkpoint (no commit)** — changed: spec (+ `train/imagine.py` if tuned).

---

### Task 6: Optional skills in the MoC registry

**Files:**
- Modify: `moc/agent/registry.py` (imports at top; `_load_one` ~line 119)
- Test: `moc/tests/test_optional_skills.py`

**Interfaces:**
- Produces: `agent.registry.enabled_optional_skills() -> set[str]` (from env `MOC_OPTIONAL_SKILLS`, comma-separated); a skill whose `SKILL.md` metadata has `optional: true` is loaded only if its name is in that set.

- [ ] **Step 1: Write the failing test**

Create `moc/tests/test_optional_skills.py`:

```python
"""Optional skills load only when MOC_OPTIONAL_SKILLS names them.
Run: python tests/test_optional_skills.py"""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.registry import SkillRegistry, enabled_optional_skills  # noqa: E402

SKILL_MD = """---
name: {name}
description: test skill {name}
metadata:
  optional: {optional}
---
body
"""


def _make(tmp: Path, name: str, optional: bool) -> None:
    d = tmp / name
    d.mkdir()
    (d / "SKILL.md").write_text(SKILL_MD.format(name=name, optional=str(optional).lower()))
    (d / "skill.py").write_text("def run(**kw):\n    return {'x': 1}\n")


def _load(tmp: Path) -> set[str]:
    reg = SkillRegistry(tmp)
    reg.load_all()
    return set(reg.skills)


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    saved = os.environ.pop("MOC_OPTIONAL_SKILLS", None)
    try:
        with tempfile.TemporaryDirectory() as t:
            tmp = Path(t)
            _make(tmp, "always", False)
            _make(tmp, "extra", True)
            check("default: optional skipped", _load(tmp) == {"always"})
            os.environ["MOC_OPTIONAL_SKILLS"] = " extra , other"
            check("parse env", enabled_optional_skills() == {"extra", "other"})
            check("enabled: optional loaded", _load(tmp) == {"always", "extra"})
            os.environ["MOC_OPTIONAL_SKILLS"] = ""
            check("empty env: skipped", _load(tmp) == {"always"})
    finally:
        os.environ.pop("MOC_OPTIONAL_SKILLS", None)
        if saved is not None:
            os.environ["MOC_OPTIONAL_SKILLS"] = saved
    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd $REPO/moc && .venv/bin/python tests/test_optional_skills.py`
Expected: `ImportError: cannot import name 'enabled_optional_skills'`.

- [ ] **Step 3: Implement**

In `moc/agent/registry.py` add `import os` to the imports, add below the imports:

```python
def enabled_optional_skills() -> set[str]:
    """Names of `optional: true` skills to load, from MOC_OPTIONAL_SKILLS
    (comma-separated). Optional skills are study factors (e.g. `imagine`):
    absent unless the run asks for them, so the default tool list is unchanged."""
    raw = os.environ.get("MOC_OPTIONAL_SKILLS", "")
    return {s.strip() for s in raw.split(",") if s.strip()}
```

In `_load_one`, immediately after the `if not name or not description: raise ...` check, insert:

```python
        if (fm.get("metadata") or {}).get("optional") and name not in enabled_optional_skills():
            print(f"  [registry] skipped optional skill: {name}")
            return
```

- [ ] **Step 4: Run the test and the existing registry users**

```bash
cd $REPO/moc
.venv/bin/python tests/test_optional_skills.py
.venv/bin/python tests/test_agent_offline.py | tail -3
.venv/bin/python tests/test_router_offline.py | tail -3
```

Expected: `ALL PASS`; the two existing tests pass unchanged.

- [ ] **Step 5: Checkpoint (no commit)** — changed: `moc/agent/registry.py`, `moc/tests/test_optional_skills.py`.

---

### Task 7: The `imagine` skill and Recorder bookkeeping

**Files:**
- Create: `moc/skills/imagine/SKILL.md`, `moc/skills/imagine/skill.py`
- Modify: `moc/experiments/study_lib.py` (`Recorder.__init__`)
- Test: `moc/tests/test_imagine_skill.py`

**Interfaces:**
- Consumes: `train/imagine.py` CLI (Task 4) — request/response keys exactly as listed there; `experiments.study_lib.ACTIVE_RECORDER` / `Recorder`; `oracle.evaluate.SCENARIOS`.
- Produces: `run(guard_model, effort="quick", scenario=None, **_ignored) -> dict`; module constants `GUARD_MODELS`, `EFFORTS`, `IMAGINE_CAP = 5`, `SUBPROCESS_TIMEOUT_S = 150.0`, `DEADLINE_S = 100.0`; env overrides `LBG_TRAIN_PYTHON` (interpreter), `LBG_IMAGINE_SCRIPT` (script path, tests only). Recorder gains `imagine_calls: int`, `imagine_wall_s: float`, `imagine_log: list[dict]`.

- [ ] **Step 1: Write the failing test**

Create `moc/tests/test_imagine_skill.py`:

```python
"""imagine skill: pinning, budget, cache and every subprocess failure mode,
with a fake train-side script (no torch, no checkpoint).
Run: python tests/test_imagine_skill.py"""
import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import experiments.study_lib as sl  # noqa: E402
from oracle.evaluate import SCENARIOS  # noqa: E402

FAKE = r'''
import json, sys, time, os
req = json.loads(sys.stdin.read())
log = os.environ["FAKE_LOG"]
with open(log, "a") as f:
    f.write(json.dumps(req) + "\n")
mode = os.environ.get("FAKE_MODE", "ok")
if mode == "sleep":
    time.sleep(5)
if mode == "crash":
    print("garbage", flush=True)
    sys.stderr.write("Traceback: boom\n")
    sys.exit(1)
print(json.dumps({"ok": True, "outcome": "capture", "t_end_s": 600.0,
                  "min_d_GB_m": 150.0, "t_inside_80m_s": 0.0, "min_d_BL_m": 0.4,
                  "fight_s": 0.0, "engagements": 0,
                  "waypoints": [[-300.0, 0.0, 200.0]], "path_lady_rel": [],
                  "guard_model": req["guard_model"], "effort": req["effort"],
                  "ckpt_sha256": "x" * 64, "wall_s": 0.1, "notes": []}))
'''


def _load_skill():
    spec = importlib.util.spec_from_file_location("skill_imagine", ROOT / "skills" / "imagine" / "skill.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        script = tmp / "fake_imagine.py"
        script.write_text(FAKE)
        log = tmp / "calls.jsonl"
        os.environ.update(LBG_TRAIN_PYTHON=sys.executable, LBG_IMAGINE_SCRIPT=str(script),
                          FAKE_LOG=str(log), FAKE_MODE="ok")
        sk = _load_skill()

        def calls():
            return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []

        # --- outside a study: scenario argument required, validated
        sl.ACTIVE_RECORDER = None
        check("no scenario outside study -> error", sk.run(guard_model="pd")["ok"] is False)
        out = sk.run(guard_model="pd", scenario="lqdg")
        check("free mode uses named scenario ICs",
              out["ok"] and calls()[-1]["x_g"] == SCENARIOS["lqdg"]["G0"])

        # --- in a study: pinned scenario wins over agent-supplied fields
        rec = sl.Recorder("pd", sim_cap=5, oracle_best=None)
        sl.ACTIVE_RECORDER = rec
        out = sk.run(guard_model="lqdg", scenario="hj_reachability",
                     bandit_init=[1, 2, 3, 0, 0, 0])
        req = calls()[-1]
        check("pinned: ok", out["ok"] and out["waypoints"] == [[-300.0, 0.0, 200.0]])
        check("pinned: scenario ICs, agent ICs ignored",
              req["x_b"] == SCENARIOS["pd"]["B0"] and req["scenario"] == "pd")
        check("counted once", rec.imagine_calls == 1 and len(rec.imagine_log) == 1)
        check("sims untouched", rec.sim_count == 0)
        check("budget reported", out["imagine_calls_used"] == 1 and out["imagine_cap"] == 5)

        n_before = len(calls())
        again = sk.run(guard_model="lqdg")
        check("cache: no rerun, not counted",
              again["cached"] is True and len(calls()) == n_before and rec.imagine_calls == 1)

        # --- validation
        check("unknown guard_model", sk.run(guard_model="hj_reachability")["ok"] is False)
        check("unknown effort", sk.run(guard_model="pd", effort="turbo")["ok"] is False)

        # --- budget cap: 4 more distinct calls fill it, the next is refused
        for g in ["pd", "sentinel", "lqdg_hybrid", "zem_dg"]:
            sk.run(guard_model=g)
        check("five used", rec.imagine_calls == 5)
        capped = sk.run(guard_model="lqdg_defender")
        check("sixth refused", capped["ok"] is False and "budget" in capped["error"]
              and rec.imagine_calls == 5)

        # --- failure modes (fresh recorder each, so the cap is not in the way)
        sl.ACTIVE_RECORDER = rec2 = sl.Recorder("pd", sim_cap=5, oracle_best=None)
        os.environ["LBG_TRAIN_PYTHON"] = "/nonexistent/python"
        miss = sk.run(guard_model="pd", effort="normal")
        check("missing interpreter -> error, not counted",
              miss["ok"] is False and "interpreter" in miss["error"] and rec2.imagine_calls == 0)
        os.environ["LBG_TRAIN_PYTHON"] = sys.executable

        os.environ["FAKE_MODE"] = "crash"
        crash = sk.run(guard_model="pd", effort="normal")
        check("crash -> error with stderr tail",
              crash["ok"] is False and "boom" in crash.get("stderr_tail", "")
              and rec2.imagine_calls == 1)

        os.environ["FAKE_MODE"] = "sleep"
        sk.SUBPROCESS_TIMEOUT_S = 0.5
        slow = sk.run(guard_model="sentinel", effort="normal")
        check("timeout -> error", slow["ok"] is False and "timed out" in slow["error"])
        sl.ACTIVE_RECORDER = None

    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd $REPO/moc && .venv/bin/python tests/test_imagine_skill.py`
Expected: `FileNotFoundError` for `skills/imagine/skill.py`.

- [ ] **Step 3: Add Recorder fields**

In `moc/experiments/study_lib.py`, `Recorder.__init__`, directly after `self.sims_to_dBG_target: int | None = None`:

```python
        # imagine skill (optional study factor): separate budget, never a sim.
        self.imagine_calls = 0
        self.imagine_wall_s = 0.0
        self.imagine_log: list[dict] = []
```

- [ ] **Step 4: Create `moc/skills/imagine/SKILL.md`**

```markdown
---
name: imagine
description: |
  Fly a learned world-model planner through this scenario IN IMAGINATION:
  exact orbital physics for Bandit and Lady, and a learned model of the Guard
  that you choose. The planner (sampling-based search with a race-or-fight
  arbiter) tries to reach the Lady while staying 80 m clear of the imagined
  Guard. Returns the predicted outcome (capture / intercept = keep-out breach /
  timeout / truncated), the closest imagined Guard pass, and the imagined path
  thinned to Lady-relative waypoints you can pass to plan_waypoints or
  lbg_simulate. Uses NO simulations from your budget, but has its own cap of
  5 calls per run and takes up to ~2 minutes. The Guard model is a learned
  approximation; if the real Guard is not one of the six models, pick the
  closest and treat the prediction as a hint, then verify with a real
  simulation.
parameters:
  type: object
  properties:
    guard_model:
      type: string
      enum: [pd, lqdg, lqdg_defender, sentinel, lqdg_hybrid, zem_dg]
      description: Which learned Guard model to imagine against.
    effort:
      type: string
      enum: [quick, normal]
      description: Planner search effort. quick (default) is faster; normal is the full published planner and may be truncated by the time limit.
  required: [guard_model]
metadata:
  optional: true
  domain: spacecraft-rendezvous
  cost: expensive
---

# imagine

Imagination, not simulation: the returned outcome is what the world-model
planner expects against the chosen Guard model. Feed `waypoints` to
`plan_waypoints` (or `lbg_simulate`'s waypoints) and check with a real run.
An empty `waypoints` list means the planner flew more or less straight in.
```

- [ ] **Step 5: Create `moc/skills/imagine/skill.py`**

```python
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
SUBPROCESS_TIMEOUT_S = 150.0
DEADLINE_S = 100.0
SEED = 0
_CACHE: dict = {}


def _python() -> str:
    return os.environ.get("LBG_TRAIN_PYTHON", str(REPO / ".venv" / "bin" / "python"))


def _script() -> str:
    return os.environ.get("LBG_IMAGINE_SCRIPT", str(REPO / "train" / "imagine.py"))


def _err(msg: str, **extra) -> dict:
    return {"ok": False, "error": msg, **extra}


def _scenario(scenario):
    """(name, B0, L0, G0, recorder-or-None). The pinned study scenario wins."""
    from experiments import study_lib

    rec = study_lib.ACTIVE_RECORDER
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

    key = (id(rec), name, guard_model, effort, SEED)
    if key in _CACHE:
        return {**_CACHE[key], "cached": True}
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
        lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
        if lines:
            try:
                out = json.loads(lines[-1])
            except json.JSONDecodeError:
                out = None
        if p.returncode != 0 or not isinstance(out, dict) or not out.get("ok"):
            msg = (out or {}).get("error") if isinstance(out, dict) else None
            result = _err(msg or f"imagine exited with code {p.returncode}",
                          stderr_tail=p.stderr[-800:])
        else:
            result = out
    except subprocess.TimeoutExpired:
        result = _err(f"imagine timed out after {SUBPROCESS_TIMEOUT_S:.0f} s")
    wall = time.time() - t0

    if rec is not None:
        rec.imagine_calls += 1
        rec.imagine_wall_s += wall
        rec.imagine_log.append({"guard_model": guard_model, "effort": effort,
                                "ok": bool(result.get("ok")),
                                "outcome": result.get("outcome"),
                                "wall_s": wall, "after_sim": rec.sim_count})
        result["imagine_calls_used"] = rec.imagine_calls
        result["imagine_cap"] = IMAGINE_CAP
    if result.get("ok"):
        _CACHE[key] = {k: v for k, v in result.items() if k != "cached"}
    return result
```

- [ ] **Step 6: Run the test**

Run: `cd $REPO/moc && .venv/bin/python tests/test_imagine_skill.py`
Expected: every line `PASS`, then `ALL PASS`.

- [ ] **Step 7: Checkpoint (no commit)** — changed: `moc/skills/imagine/*`, `moc/experiments/study_lib.py`, `moc/tests/test_imagine_skill.py`.

---

### Task 8: The study factor (`--imagine`)

**Files:**
- Modify: `moc/agent/specialists.py` (three `skill_subset` lists)
- Modify: `moc/experiments/study_lib.py` (`build_prompt`, `run_one_cell` record)
- Modify: `moc/experiments/run_one_agent_cell.py`, `moc/experiments/launch_study.py`
- Test: `moc/tests/test_imagine_study_factor.py`

**Interfaces:**
- Consumes: `agent.registry.enabled_optional_skills` (Task 6); Recorder imagine fields (Task 7).
- Produces: `study_lib.IMAGINE_PROMPT: str`; `study_lib.build_prompt(scenario_name, imagine=False) -> str`; `run_one_agent_cell.apply_imagine_env(enabled: bool) -> None`; `launch_study.cell_cmd(scenario, condition, rep, out_dir, sim_cap, turn_cap, playbook_path, imagine) -> list[str]`; record keys `imagine_enabled, imagine_calls, imagine_wall_s, imagine_log`.

- [ ] **Step 1: Write the failing test**

Create `moc/tests/test_imagine_study_factor.py`:

```python
"""--imagine study factor: prompt, specialists, registry gating, launcher.
Run: python tests/test_imagine_study_factor.py"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.registry import SkillRegistry  # noqa: E402
from agent.specialists import ALL_SPECIALISTS  # noqa: E402
from experiments import launch_study, run_one_agent_cell  # noqa: E402
from experiments.study_lib import IMAGINE_PROMPT, build_prompt  # noqa: E402


def _names() -> set[str]:
    reg = SkillRegistry(ROOT / "skills")
    reg.load_all()
    return set(reg.skills)


def main() -> int:
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        fails += 0 if cond else 1

    check("prompt off unchanged", IMAGINE_PROMPT not in build_prompt("pd"))
    check("prompt on adds sentence", build_prompt("pd", imagine=True).endswith(IMAGINE_PROMPT))
    check("every specialist lists imagine",
          all("imagine" in s.skill_subset for s in ALL_SPECIALISTS.values()))

    saved = os.environ.pop("MOC_OPTIONAL_SKILLS", None)
    try:
        check("registry off: no imagine", "imagine" not in _names())
        run_one_agent_cell.apply_imagine_env(True)
        check("cell env set", "imagine" in os.environ["MOC_OPTIONAL_SKILLS"].split(","))
        check("registry on: imagine loaded", "imagine" in _names())
        run_one_agent_cell.apply_imagine_env(True)
        check("idempotent", os.environ["MOC_OPTIONAL_SKILLS"].split(",").count("imagine") == 1)
    finally:
        os.environ.pop("MOC_OPTIONAL_SKILLS", None)
        if saved is not None:
            os.environ["MOC_OPTIONAL_SKILLS"] = saved

    on = launch_study.cell_cmd("pd", "tactician", 0, Path("/x"), 50, 30, None, True)
    off = launch_study.cell_cmd("pd", "tactician", 0, Path("/x"), 50, 30, None, False)
    check("launcher passes --imagine", "--imagine" in on and "--imagine" not in off)

    print("\nALL PASS" if not fails else f"\n{fails} FAILED")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
```

(`ALL_SPECIALISTS` is the name → `SpecialistProfile` dict in `moc/agent/specialists.py`.)

- [ ] **Step 2: Run to verify it fails**

Run: `cd $REPO/moc && .venv/bin/python tests/test_imagine_study_factor.py`
Expected: `ImportError: cannot import name 'IMAGINE_PROMPT'`.

- [ ] **Step 3: Specialists**

In `moc/agent/specialists.py`, append `"imagine"` to each of the three `skill_subset=[...]` lists (tactician, tuner, geometer). `_filtered_registry` keeps only names present in the full registry, so with the factor off nothing changes.

- [ ] **Step 4: Prompt and record**

In `moc/experiments/study_lib.py`:

```python
IMAGINE_PROMPT = (
    "An `imagine` skill can fly a learned world-model planner through this "
    "scenario in imagination against a Guard model you choose (no simulations "
    "used, at most 5 calls); it returns a predicted outcome and waypoints."
)
```

placed above `build_prompt`; change `build_prompt` to:

```python
def build_prompt(scenario_name: str, imagine: bool = False) -> str:
    """The SAME programmatic prompt for every condition of a scenario. Contains
    only: scenario name, guard policy name, d_min keep-out, the passive Lady, T_sim,
    the objective, and (imagine factor only) one sentence naming the skill.
    No solution hints."""
    scen = SCENARIOS[scenario_name]
    d_min = float(scen.get("d_min", 80.0))
    guard = scen["guard_policy"]
    text = (
        f"Scenario: {scenario_name}.\n"
        f"Guard policy: {guard}.\n"
        f"The Guard enforces a keep-out radius d_min = {d_min:.0f} m "
        f"(the minimum Bandit-Guard distance you must respect).\n"
        f"Lady is passive: she never thrusts and drifts under HCW dynamics. "
        f"Simulation horizon T_sim = 900 s.\n"
        f"Objective: get the Bandit within 5 m of the Lady while keeping the "
        f"Bandit-Guard distance >= 80 m.\n"
        f"Find a controller configuration that achieves this."
    )
    return text + ("\n" + IMAGINE_PROMPT if imagine else "")
```

In `run_one_cell`, replace `prompt = build_prompt(scenario_name)` with:

```python
    from agent.registry import enabled_optional_skills
    imagine_on = "imagine" in enabled_optional_skills()
    prompt = build_prompt(scenario_name, imagine=imagine_on)
```

and add to the `record` dict, after `"dBG_target_def": ...`:

```python
        "imagine_enabled": imagine_on,
        "imagine_calls": rec.imagine_calls,
        "imagine_wall_s": rec.imagine_wall_s,
        "imagine_log": rec.imagine_log,
```

Check `experiments/transfer_lib.py` for its own `build_prompt` call: `grep -n "build_prompt" moc/experiments/*.py`. Other callers keep the default `imagine=False` and need no change.

- [ ] **Step 5: Cell runner**

In `moc/experiments/run_one_agent_cell.py` add above `main()`:

```python
def apply_imagine_env(enabled: bool) -> None:
    """Opt this cell into the optional `imagine` skill (agent.registry reads
    MOC_OPTIONAL_SKILLS when it loads skills)."""
    if not enabled:
        return
    names = [s for s in os.environ.get("MOC_OPTIONAL_SKILLS", "").split(",") if s.strip()]
    if "imagine" not in names:
        names.append("imagine")
    os.environ["MOC_OPTIONAL_SKILLS"] = ",".join(names)
```

add the flag `ap.add_argument("--imagine", action="store_true", help="enable the optional imagine skill")`, and call `apply_imagine_env(args.imagine)` right after the BLAS-thread block (before `from experiments.study_lib import run_one_cell`).

- [ ] **Step 6: Launcher**

In `moc/experiments/launch_study.py` add:

```python
def cell_cmd(scenario: str, condition: str, rep: int, out_dir: Path,
             sim_cap: int, turn_cap: int, playbook_path: str | None,
             imagine: bool) -> list[str]:
    cmd = [PY, str(CELL), "--scenario", scenario, "--condition", condition,
           "--rep", str(rep), "--out-dir", str(out_dir),
           "--sim-cap", str(sim_cap), "--turn-cap", str(turn_cap)]
    if playbook_path:
        cmd += ["--playbook-path", playbook_path]
    if imagine:
        cmd += ["--imagine"]
    return cmd
```

Then:
- `run_cell(...)` gains a trailing parameter `imagine: bool = False` and builds `cmd = cell_cmd(scenario, condition, rep, out_dir, sim_cap, turn_cap, playbook_path, imagine)` (delete its old inline `cmd` lines).
- `run_e_chain(...)` gains `imagine: bool = False` and passes it to `run_cell`.
- Arguments: `ap.add_argument("--imagine", action="store_true")`; change the `--out-dir` and `--logs-dir` defaults to `None`, and after `parse_args()`:

```python
    suffix = "_imagine" if args.imagine else ""
    out_dir = Path(args.out_dir or ROOT / "results" / f"agent_runs{suffix}")
    logs_dir = Path(args.logs_dir or ROOT / "results" / f"agent_logs{suffix}")
```

(replacing the two existing `Path(args.out_dir)` / `Path(args.logs_dir)` lines), print `imagine={args.imagine}` in the `[launch]` header, and pass `args.imagine` in both `ex.submit(run_cell, ...)` and `ex.submit(run_e_chain, ...)` calls.

- [ ] **Step 7: Run the tests**

```bash
cd $REPO/moc
.venv/bin/python tests/test_imagine_study_factor.py
.venv/bin/python tests/test_scenario_pinning.py | tail -2
.venv/bin/python tests/test_agent_offline.py | tail -2
```

Expected: `ALL PASS`; existing tests unchanged.

- [ ] **Step 8: Checkpoint (no commit)** — changed: `moc/agent/specialists.py`, `moc/experiments/study_lib.py`, `moc/experiments/run_one_agent_cell.py`, `moc/experiments/launch_study.py`, `moc/tests/test_imagine_study_factor.py`.

---

### Task 9: End-to-end check, docs, full suites

**Files:**
- Modify: `docs/superpowers/specs/2026-11-23-imagine-skill-design.md` (implementation notes), `moc/CLAUDE.md`, `CLAUDE.md`, `train/README.md`

- [ ] **Step 1: Imagine through the real skill, then fly the waypoints for real**

Create `$S/e2e_imagine.py`:

```python
"""imagine (real subprocess + checkpoint) -> waypoints -> real MoC sim."""
import importlib.util
import json
import sys
from pathlib import Path

MOC = Path("/home/maxwell/RustroverProjects/WorldModelSimulation/moc")
sys.path.insert(0, str(MOC))
from oracle.evaluate import SCENARIOS  # noqa: E402
from skills.plan_waypoints.skill import run as plan_waypoints  # noqa: E402

spec = importlib.util.spec_from_file_location("sk", MOC / "skills/imagine/skill.py")
sk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sk)

for scen, expert in [("pd", "pd"), ("lqdg", "lqdg")]:
    im = sk.run(guard_model=expert, scenario=scen)
    print(scen, "imagined:", json.dumps({k: im.get(k) for k in
          ("ok", "outcome", "t_end_s", "min_d_GB_m", "min_d_BL_m", "waypoints", "wall_s", "error")}))
    if im.get("ok") and im["waypoints"]:
        s = SCENARIOS[scen]
        real = plan_waypoints(waypoints=im["waypoints"], bandit_init=s["B0"],
                              lady_init=s["L0"], guard_init=s["G0"], T_sim=900.0,
                              guard_policy=s["guard_policy"],
                              guard_policy_kwargs=s["guard_policy_kwargs"])
        print(scen, "real with waypoints:", json.dumps(real)[:600])
```

(`plan_waypoints.run` defaults to `T_sim=1800`; the call pins 900 s and the scenario's ICs and Guard. Its controller weights stay at the skill's defaults — this checks the route, not a tuned config.)

Run: `cd $REPO/moc && .venv/bin/python $S/e2e_imagine.py`
Expected: two `imagined:` lines with `ok: true` and wall ≤ 60 s each; for each non-empty waypoint list a `real with waypoints:` line. Record imagined vs real (outcome, d_BL min, d_BG min) — a mismatch is a finding to report, not a bug to hide.

- [ ] **Step 2: Append to the spec's implementation notes**

```markdown
End-to-end (real checkpoint, MoC sim):

| scenario | expert | imagined outcome / min d_GB | waypoints | real outcome with waypoints (d_BL min, d_BG min) | imagine wall (s) |
|---|---|---|---|---|---|
| pd | pd | ... | ... | ... | ... |
| lqdg | lqdg | ... | ... | ... | ... |
```

- [ ] **Step 3: Docs**

`moc/CLAUDE.md` — add a section after "Efficiency targets":

```markdown
## The `imagine` skill (optional study factor)

`skills/imagine/` runs `../train/imagine.py` under the repo-root venv (torch)
as a subprocess: the world-model planner flies the pinned scenario against a
learned Guard model the agent picks (pd, lqdg, lqdg_defender, sentinel,
lqdg_hybrid, zem_dg) and returns predicted outcome + Lady-relative waypoints.
It is `optional: true`: loaded only when `MOC_OPTIONAL_SKILLS` contains
`imagine` (`launch_study.py --imagine` / `run_one_agent_cell.py --imagine`
set it; results go to `results/agent_runs_imagine`). Own budget: 5 calls per
run, never counted as sims (`imagine_calls`, `imagine_wall_s` in records).
Env: `LBG_TRAIN_PYTHON` (default `../.venv/bin/python`). Three MoC scenarios
have Guards outside the learned bank (defender α 0.3/0.7, gated hybrid, hj):
that mismatch is part of the experiment. Spec:
`../docs/superpowers/specs/2026-11-23-imagine-skill-design.md`.
```

Root `CLAUDE.md`, in the "Mixture-of-Claws stage" list of conventions, add:

```markdown
- `imagine` (skill 12) bridges the layers: `train/imagine.py` flies the
  world-model planner in imagination under MoC rules (u_max 0.03, 80 m
  keep-out as the imagined loss, 900 s). It patches `eval_task` module
  globals, which is safe only because it always runs as its own process.
```

`train/README.md` — append a short section "Imagination for the MoC agent (`imagine.py`)" with the CLI usage line from Task 5 Step 1 and the pointer to the spec.

- [ ] **Step 4: Full suites, sequentially**

```bash
cd $REPO/train && ../.venv/bin/python -m pytest tests -q 2>&1 | tail -3
cd $REPO/moc && for t in tests/test_*.py; do .venv/bin/python $t > /dev/null 2>&1 && echo "OK   $t" || echo "FAIL $t"; done
```

Expected: `train/` all pass; every moc script `OK` (including `test_oracle_agent_roundtrip.py`). No Rust changed, so the Rust workspace is not rerun; say so in the report.

- [ ] **Step 5: Final checkpoint (no commit)** — report to the user: files changed across all tasks, Task 5 timings, Task 9 imagined-vs-real table, and any planner constant found in the Task 3 audit.
