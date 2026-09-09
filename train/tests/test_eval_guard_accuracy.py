"""The R2/RMS scoring behind every published guard-accuracy number.

`eval_guard_accuracy.score` is the source of the gate figures in the README
and the ledger. Nothing checked it against an independent reference, so a
sign error or a wrong denominator would have silently produced the whole
write-up. These cases have answers known without running the code.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("torch")  # eval_guard_accuracy imports torch at module scope

from dataset import GUARD_POLICIES
from eval_guard_accuracy import score


def _onehots(guard_idx):
    return np.eye(len(GUARD_POLICIES), dtype=np.float32)[np.asarray(guard_idx)]


def _targets(seed=0, n=50):
    rng = np.random.default_rng(seed)
    return rng.normal(0, 0.3, (n, 3)).astype(np.float32)


def test_perfect_predictions_give_r2_one_and_zero_rms():
    u_gs = _targets()
    oh = _onehots([0] * 25 + [1] * 25)
    rows = score(u_gs.copy(), u_gs, oh)
    for name in (GUARD_POLICIES[0], GUARD_POLICIES[1]):
        assert rows[name]["r2"] == pytest.approx(1.0, abs=1e-12)
        assert rows[name]["rms"] == pytest.approx(0.0, abs=1e-12)
        assert rows[name]["n"] == 25


def test_predicting_the_per_guard_mean_gives_r2_zero():
    """R2 == 0 is exactly the 'no better than that guard's own mean' line
    the write-up leans on when it calls a negative R2 actively harmful."""
    u_gs = _targets(seed=1, n=60)
    guard = np.array([0] * 30 + [2] * 30)
    oh = _onehots(guard)
    preds = np.empty_like(u_gs)
    for i in (0, 2):
        m = guard == i
        preds[m] = u_gs[m].mean(0)
    rows = score(preds, u_gs, oh)
    assert rows[GUARD_POLICIES[0]]["r2"] == pytest.approx(0.0, abs=1e-6)
    assert rows[GUARD_POLICIES[2]]["r2"] == pytest.approx(0.0, abs=1e-6)


def test_known_constant_offset_case_worked_out_by_hand():
    """Four samples, one guard, targets chosen so the arithmetic is exact.

    targets (per axis) are [-1, 1] repeated, so each axis has mean 0 and
    SS_tot = 4 * 1 = 4 per axis -> 12 pooled over 3 axes.
    Predictions are targets + 0.5 everywhere: SS_res = 12 * 0.25 = 3.
    R2 = 1 - 3/12 = 0.75.  RMS = sqrt(mean(0.25)) = 0.5.
    Predicting a constant +2 offset instead: SS_res = 12 * 4 = 48,
    R2 = 1 - 48/12 = -3.0 -- the negative-R2 branch, also by hand.
    """
    u_gs = np.array([[-1.0, -1.0, -1.0],
                     [1.0, 1.0, 1.0],
                     [-1.0, -1.0, -1.0],
                     [1.0, 1.0, 1.0]], dtype=np.float32)
    oh = _onehots([0, 0, 0, 0])

    rows = score(u_gs + 0.5, u_gs, oh)
    assert rows[GUARD_POLICIES[0]]["r2"] == pytest.approx(0.75, abs=1e-6)
    assert rows[GUARD_POLICIES[0]]["rms"] == pytest.approx(0.5, abs=1e-6)

    rows = score(u_gs + 2.0, u_gs, oh)
    assert rows[GUARD_POLICIES[0]]["r2"] == pytest.approx(-3.0, abs=1e-6)
    assert rows[GUARD_POLICIES[0]]["rms"] == pytest.approx(2.0, abs=1e-6)


def test_r2_pools_across_axes_and_is_not_sklearns_per_axis_average():
    """Pins the documented convention. Axis 0 carries 100x the variance of
    the other two, so pooling gives it 100x the weight; `sklearn.r2_score`
    would weight all three axes equally. Predicting axis 1 at its mean and
    the other two perfectly: pooled SS_res = 4, SS_tot = 400 + 4 + 4 = 408,
    R2 = 1 - 4/408 = 0.990196. Per-axis average would be (1+0+1)/3 = 0.667.
    """
    u_gs = np.array([[-10.0, -1.0, -1.0],
                     [10.0, 1.0, 1.0],
                     [-10.0, -1.0, -1.0],
                     [10.0, 1.0, 1.0]], dtype=np.float32)
    preds = u_gs.copy()
    preds[:, 1] = 0.0  # axis 1 predicted at its mean, axes 0 and 2 perfect
    rows = score(preds, u_gs, _onehots([0, 0, 0, 0]))
    assert rows[GUARD_POLICIES[0]]["r2"] == pytest.approx(1.0 - 4.0 / 408.0,
                                                          abs=1e-6)
    assert rows[GUARD_POLICIES[0]]["r2"] != pytest.approx(2.0 / 3.0, abs=1e-3)


def test_all_row_aggregates_every_guard():
    u_gs = _targets(seed=2, n=40)
    oh = _onehots([0] * 20 + [3] * 20)
    rows = score(u_gs + 0.1, u_gs, oh)
    assert rows["ALL"]["n"] == 40
    assert rows["ALL"]["rms"] == pytest.approx(0.1, abs=1e-6)
    assert np.isnan(rows["ALL"]["r2"])


def test_saturation_fraction_counts_rows_at_the_clip():
    u_gs = np.array([[1.0, 0.0, 0.0],
                     [0.5, 0.5, 0.5],
                     [0.0, -1.0, 0.0],
                     [0.1, 0.1, 0.1]], dtype=np.float32)
    rows = score(u_gs.copy(), u_gs, _onehots([0, 0, 0, 0]))
    assert rows[GUARD_POLICIES[0]]["sat"] == pytest.approx(0.5)
