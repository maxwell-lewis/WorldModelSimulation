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
