"""train/imagine.py — imagined MoC episodes for the `imagine` skill."""
import json
import subprocess
import sys
import time

import numpy as np
import pytest

lbg = pytest.importorskip("lbg")
torch = pytest.importorskip("torch")

import eval_task as et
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


def test_threat_timeline_synthetic():
    # Guard approaches Bandit along x at 2 m/s then recedes; Lady fixed at 1000 m.
    dt = 0.2
    n = 1000
    ts = np.arange(n) * dt
    xb = np.zeros((n, 6))
    xl = np.zeros((n, 6)); xl[:, 0] = 1000.0
    xg = np.zeros((n, 6))
    xg[:, 0] = np.where(ts < 100.0, 400.0 - 2.0 * ts, 200.0 + 2.0 * (ts - 100.0) * 0.5)
    tl = im.threat_timeline(ts, xb, xl, xg)
    assert tl["t_min_d_GB_s"] == pytest.approx(100.0)
    assert tl["min_d_GB_m"] == pytest.approx(200.0)
    assert tl["d_BL_at_min_d_GB_m"] == pytest.approx(1000.0)
    assert tl["max_closing_speed_GB_mps"] == pytest.approx(2.0)
    f = tl["t_first_inside_m"]
    assert set(f) == {"300", "150", "80"}
    assert f["300"] == pytest.approx(50.2, abs=0.21)
    assert f["150"] is None and f["80"] is None


def test_threat_timeline_never_closing():
    ts = np.arange(5) * 0.2
    xb = np.zeros((5, 6)); xl = np.zeros((5, 6))
    xg = np.zeros((5, 6)); xg[:, 0] = 500.0 + 3.0 * ts
    tl = im.threat_timeline(ts, xb, xl, xg)
    assert tl["max_closing_speed_GB_mps"] == 0.0
    assert tl["t_min_d_GB_s"] == 0.0
    assert tl["t_first_inside_m"] == {"300": None, "150": None, "80": None}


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
    for k in ("t_min_d_GB_s", "d_BL_at_min_d_GB_m", "max_closing_speed_GB_mps",
              "t_first_inside_m", "waypoints", "path_lady_rel"):
        assert k in a
    assert set(a["t_first_inside_m"]) == {"300", "150", "80"}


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
    assert "t_min_d_GB_s" in out and "t_first_inside_m" in out
    bad = subprocess.run([sys.executable, str(im.HERE / "imagine.py")],
                         input=json.dumps({**req, "guard_model": "hj_reachability"}),
                         capture_output=True, text=True, timeout=120, cwd=str(im.HERE))
    assert bad.returncode == 2
    assert json.loads(bad.stdout.strip().splitlines()[-1])["ok"] is False
