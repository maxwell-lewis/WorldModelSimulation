"""The Guard's action is exactly recoverable, and the filter that rests on it."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from router import recover_u_g


def _dyn():
    import lbg

    # (A_d, B_d) live on an Env instance, not on the module.
    e = lbg.Env()
    return np.asarray(e.a_d), np.asarray(e.b_d)


def test_recovers_a_known_action_exactly():
    a_d, b_d = _dyn()
    x_g = np.array([120.0, -40.0, 7.0, 0.3, -0.1, 0.02])
    u = np.array([0.031, -0.017, 0.004])
    x_next = a_d @ x_g + b_d @ u
    assert np.allclose(recover_u_g(x_g, x_next, a_d, b_d), u, atol=1e-12)


def test_recovers_zero_for_a_drifting_guard():
    a_d, b_d = _dyn()
    x_g = np.array([-800.0, 300.0, 15.0, -0.4, 0.2, 0.0])
    x_next = a_d @ x_g
    assert np.allclose(recover_u_g(x_g, x_next, a_d, b_d), np.zeros(3), atol=1e-12)


from router import GuardRouter


def _router(n=3, switch_rate=0.0025):
    # sigma 0.005 m/s^2 -- a tenth of u_max, a plausible model error.
    return GuardRouter(n_guards=n, sigmas=np.full(n, 0.005), switch_rate=switch_rate)


PREDS = np.array([[0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 0.05]])


def test_converges_to_the_acting_guard():
    r = _router()
    for _ in range(50):
        b = r.update(PREDS[1], PREDS)
    assert r.map_index == 1
    assert b[1] > 0.99


def test_follows_a_switch():
    r = _router()
    for _ in range(100):
        r.update(PREDS[0], PREDS)
    assert r.map_index == 0
    steps = 0
    for _ in range(200):
        steps += 1
        b = r.update(PREDS[2], PREDS)
        if r.map_index == 2 and b[2] > 0.9:
            break
    assert r.map_index == 2, "router never re-acquired after the switch"
    assert steps <= 25, f"detection took {steps} steps, budget is 25"


def test_indistinguishable_guards_do_not_collapse():
    """Two experts predicting the same action must stay tied.

    Correct behaviour, not a bug to tune away: the evidence really does not
    separate them. It is also the reason the consumer of this posterior is a
    minimax over the plausible set rather than an argmax.
    """
    preds = np.array([[0.05, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.0, 0.05]])
    r = _router()
    for _ in range(200):
        b = r.update(preds[0], preds)
    assert abs(b[0] - b[1]) < 1e-6, b
    assert b[0] + b[1] > 0.99
    assert sorted(r.plausible()) == [0, 1]


def test_belief_never_underflows_to_zero():
    r = _router()
    for _ in range(5000):
        b = r.update(PREDS[0], PREDS)
    assert (b > 0).all(), "a collapsed hypothesis can never be re-acquired"


def test_plausible_is_never_empty():
    r = _router()
    r.update(np.array([9.0, 9.0, 9.0]), PREDS)  # absurd: every expert unlikely
    assert len(r.plausible()) >= 1


# Mildly separated experts: 0.005 apart with sigma 0.005, so the losing
# hypothesis takes a per-step likelihood hit of about e^-1 rather than the
# e^-100 that PREDS inflicts. That is the regime where the transition prior
# matters, because the floor is never reached.
MILD = np.array([[0.005, 0.0, 0.0], [0.0, 0.005, 0.0], [0.0, 0.0, 0.005]])


def test_transition_prior_holds_losers_above_the_floor():
    """The eps leak, not the floor, is what keeps a losing hypothesis alive.

    Without this test the transition prior has no coverage at all: at PREDS'
    10-sigma separation the loser's likelihood is e^-100, its belief lands far
    below the floor, and the floor alone catches it -- so eps could be zero and
    every other test would still pass.

    Under mild evidence the loser instead settles at an equilibrium set by eps:
    the leak feeds it eps/(N-1) each step and the likelihood ratio drains it,
    balancing well above the floor. With eps = 0 there is no leak, so it decays
    geometrically until the floor stops it, two orders of magnitude lower.
    """
    leaky = GuardRouter(n_guards=3, sigmas=np.full(3, 0.005), switch_rate=0.0025)
    for _ in range(500):
        b = leaky.update(MILD[0], MILD)
    assert b.argmax() == 0
    assert b[1:].min() > 1e-4, f"eps leak should hold losers near 1e-4, got {b}"

    # Same evidence, no transition prior: the losers fall to the floor.
    sealed = GuardRouter(n_guards=3, sigmas=np.full(3, 0.005), switch_rate=0.0)
    for _ in range(500):
        c = sealed.update(MILD[0], MILD)
    assert c.argmax() == 0
    assert c[1:].max() < 1e-5, f"with eps=0 losers should sink to the floor, got {c}"
    assert b[1] > 10.0 * c[1], "the transition prior must dominate the floor here"


def test_floor_prevents_underflow_when_the_prior_is_off():
    """With eps = 0 the floor is the only thing between a loser and zero.

    The existing underflow test cannot show this: it runs with eps at its
    default, and the leak alone keeps beliefs nonzero (measured ~9e-48), so the
    floor could be removed and it would still pass.
    """
    sealed = GuardRouter(n_guards=3, sigmas=np.full(3, 0.005), switch_rate=0.0)
    for _ in range(5000):
        b = sealed.update(PREDS[0], PREDS)
    assert (b > 0.0).all(), f"a hypothesis at exactly zero is unrecoverable: {b}"
    assert b[1:].max() <= 1e-6 + 1e-18, f"losers should be sitting on the floor: {b}"


def test_expert_bank_predicts_one_row_per_guard():
    pytest.importorskip("torch")
    ckpt = Path(__file__).resolve().parents[1] / "checkpoints" / "v2_guard6.pt"
    if not ckpt.exists():
        pytest.skip(f"no checkpoint at {ckpt}")
    from dataset import GUARD_POLICIES
    from router import ExpertBank

    bank = ExpertBank(str(ckpt))
    state = np.concatenate([
        [500.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [200.0, 50.0, 0.0, 0.0, 0.0, 0.0],
    ])
    preds = bank.predict(state)
    assert preds.shape == (len(GUARD_POLICIES), 3)
    assert np.isfinite(preds).all()
    # The experts must not all agree, or the router has nothing to work on.
    assert preds.std(axis=0).max() > 1e-6
