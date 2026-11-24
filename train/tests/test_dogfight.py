"""Dogfight mode: the arbiter's switching rules, the fight score and seeds,
and the imagined fly-home the arbiter compares modes with."""
import numpy as np
import pytest

lbg = pytest.importorskip("lbg")
torch = pytest.importorskip("torch")

import eval_task as et
from dogfight import FIGHT, RACE, ModeArbiter, fight_seeds, home_value


def arbiter(**kw):
    return ModeArbiter(**{"margin": 50.0, "dwell": 5.0, "budget": 20.0, **kw})


def test_starts_racing_and_needs_margin_to_fight():
    a = arbiter()
    assert a.mode == RACE
    assert a.decide(0.0, v_race=-100.0, v_fight=-60.0) == RACE
    assert a.decide(6.0, v_race=-100.0, v_fight=-40.0) == FIGHT


def test_holds_mode_for_dwell_then_returns_when_race_catches_up():
    a = arbiter()
    a.decide(0.0, -100.0, 0.0)
    assert a.due(4.9) is False
    assert a.due(5.0) is True
    assert a.decide(5.0, v_race=-100.0, v_fight=-80.0) == FIGHT  # inside the band
    assert a.decide(10.0, v_race=-80.0, v_fight=-80.0) == RACE


def test_budget_forces_race_for_the_rest_of_the_episode():
    a = arbiter(budget=1.0)
    a.decide(0.0, -100.0, 0.0)
    for _ in range(5):
        a.tick(0.2)
    assert a.allowed is False
    assert a.mode == RACE
    assert a.decide(50.0, -1e5, 0.0) == RACE


def test_summary_counts_engagements_and_fight_time():
    a = arbiter()
    a.decide(0.0, -100.0, 0.0)
    a.tick(0.2)
    a.decide(5.0, 0.0, 0.0)
    s = a.summary()
    assert s["engagements"] == 1
    assert s["fight_s"] == pytest.approx(0.2)


def test_home_value_ranks_capture_over_survival_over_intercept():
    capture = home_value(captured=100, intercepted=None, d_bl=0.5, threat_end=0.0)
    alive = home_value(captured=None, intercepted=None, d_bl=500.0, threat_end=0.0)
    hit = home_value(captured=None, intercepted=100, d_bl=1.0, threat_end=0.0)
    assert capture > alive > hit


def test_home_value_prefers_later_intercept():
    assert home_value(None, 200, 1.0, 0.0) > home_value(None, 100, 1.0, 0.0)


def test_fight_seeds_are_clipped_and_full_length():
    x_b = np.array([0.0, 0, 0, 1, 0, 0])
    x_g = np.array([100.0, 0, 0, -1, 0, 0])
    seeds = fight_seeds(x_b, x_g, 40, u_max=0.05)
    assert len(seeds) >= 8
    for s in seeds:
        assert s.shape == (40, 3)
        assert np.abs(s).max() <= 0.05 + 1e-12


def test_fight_seeds_handle_coincident_craft():
    x = np.zeros(6)
    assert fight_seeds(x, x, 10, u_max=0.05) == []


def _summary(**kw):
    base = dict(intercepted_step=None, captured_step=None, final_rel_r=np.array([500.0, 0, 0]),
                threat_max=0.0, cpa_miss=5.0, gb_open=0.0)
    return {**base, **kw}


def test_score_fight_outcomes_dominate():
    assert et.score_fight(_summary(intercepted_step=10)) < et.score_fight(_summary(cpa_miss=0.0, threat_max=1.0))
    assert et.score_fight(_summary(captured_step=10)) > et.score_fight(_summary(cpa_miss=500.0, gb_open=10.0))


def test_score_fight_rewards_position_on_the_guard():
    assert et.score_fight(_summary(cpa_miss=40.0)) > et.score_fight(_summary(cpa_miss=5.0))
    assert et.score_fight(_summary(gb_open=3.0)) > et.score_fight(_summary(gb_open=-3.0))
    assert et.score_fight(_summary(threat_max=0.0)) > et.score_fight(_summary(threat_max=0.5))


class _ZeroGuard:
    def __call__(self, state, onehot):
        return torch.zeros(state.shape[0], 3, dtype=torch.float32)


def _rollout():
    env = lbg.Env(guard_policy="pd")
    r = object.__new__(et.PhysicsRollout)
    r.net = _ZeroGuard()
    r.a_t = torch.as_tensor(np.array(env.a_d), dtype=torch.float64).T
    r.b_t = torch.as_tensor(np.array(env.b_d), dtype=torch.float64).T
    r.scale = torch.as_tensor(et._state_scale(), dtype=torch.float64)
    r.onehot = torch.zeros(6, dtype=torch.float32)
    r.r_intercept = 1.0
    r.r_capture = 1.0
    return r


def test_imagine_home_sees_an_intercept_past_the_plan_end():
    x_b = np.array([0.0, 0, 0, 5.0, 0, 0])
    x_l = np.array([5000.0, 0, 0, 5.0, 0, 0])
    x_g = np.array([60.0, 0, 0, 0.0, 0, 0])  # parked on the Bandit's path
    v_hit = _rollout().imagine_home(x_b, x_l, x_g, np.zeros((10, 3)), home_steps=100)
    assert v_hit < -1e4


def test_imagine_home_prefers_the_plan_that_leaves_the_guards_path():
    x_b = np.array([0.0, 0, 0, 5.0, 0, 0])
    x_l = np.array([5000.0, 0, 0, 5.0, 0, 0])
    x_g = np.array([60.0, 0, 0, 0.0, 0, 0])
    side = np.tile([0.0, 0.05, 0.0], (50, 1))
    r = _rollout()
    assert r.imagine_home(x_b, x_l, x_g, side, 100) > r.imagine_home(x_b, x_l, x_g, np.zeros((50, 3)), 100)


def test_stay_margin_ends_a_fight_that_only_wins_narrowly():
    a = arbiter(stay_margin=50.0)
    a.decide(0.0, -100.0, 0.0)
    assert a.decide(5.0, v_race=-100.0, v_fight=-20.0) == FIGHT
    assert a.decide(10.0, v_race=-100.0, v_fight=-60.0) == RACE
