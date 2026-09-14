"""The minimax wrapper must be inert when the posterior has converged."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class _FakeRollout:
    """Stands in for PhysicsRollout: canned summaries per (guard, candidate)."""

    def __init__(self, table):
        self.table = table
        self.calls = []

    def eval_batch(self, x_b, x_l, x_g, cand, guard_index=None):
        self.calls.append(guard_index)
        return self.table[guard_index]


def _summary(final_bl, intercepted=None):
    return {
        "min_bl": final_bl,
        "min_gb": 1000.0,
        "final_bl": final_bl,
        "final_vbl": 0.0,
        "final_rel_r": np.array([final_bl, 0.0, 0.0]),
        "final_rel_v": np.array([0.0, 0.0, 0.0]),
        "captured_step": None,
        "intercepted_step": intercepted,
        "inside_steps": 0,
    }


def test_single_plausible_guard_is_passthrough():
    from eval_task import score_summary
    from robust import RobustRollout

    inner = _FakeRollout({0: [_summary(10.0), _summary(20.0)]})
    r = RobustRollout(inner, [0])
    out = r.eval_batch(None, None, None, np.zeros((2, 5, 3)))
    assert [score_summary(s) for s in out] == [
        score_summary(s) for s in inner.table[0]
    ]
    assert inner.calls == [0]


def test_worst_case_summary_is_selected_per_candidate():
    from eval_task import score_summary
    from robust import RobustRollout

    # Candidate 0 is safe under guard 0, fatal under guard 1; candidate 1 the
    # other way round. Minimax must judge each by the guard that kills it.
    inner = _FakeRollout({
        0: [_summary(5.0), _summary(5.0, intercepted=3)],
        1: [_summary(5.0, intercepted=3), _summary(5.0)],
    })
    r = RobustRollout(inner, [0, 1])
    out = r.eval_batch(None, None, None, np.zeros((2, 5, 3)))
    assert out[0]["intercepted_step"] == 3, "candidate 0 must be judged by guard 1"
    assert out[1]["intercepted_step"] == 3, "candidate 1 must be judged by guard 0"
    assert all(score_summary(s) < -1e4 for s in out)
