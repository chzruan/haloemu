"""Tests: shared across-box outlier policy + the v2 (variance-aware) r_ab guard.

Pure-synthetic (no cosma caches needed): the MAD clip / SEM imputation helpers
in :mod:`haloemu.properties.cleaning` and
:func:`haloemu.properties.bias_differential.driver.r_ab_guard_stats`.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from haloemu.properties.cleaning import (impute_high_sem,  # noqa: E402
                                         mad_clip_across_boxes)


# ---------------------------------------------------------------------------
# mad_clip_across_boxes
# ---------------------------------------------------------------------------


def test_mad_clip_drops_planted_outlier():
    # the im54-box2 pattern: one garbage box among 5 siblings
    boxes = np.array([1.19, 0.44, 1.30, 1.41, 1.25])
    V = np.tile(np.linspace(1.0, 2.0, 4)[None, None, :], (2, 5, 1)).copy()
    V[1, :, 0] = boxes                       # model 1, column 0 = outlier cell
    V[1, :, 1] += np.array([-0.02, 0.01, 0.0, 0.02, -0.01])  # benign scatter

    res = mad_clip_across_boxes(V, 4.5)
    assert res.clip_mask[1, 1, 0]            # box index 1 (0.44) dropped
    assert res.n_clipped[1, 0] == 1
    assert res.n_clipped.sum() == 1          # nothing else touched
    surv = np.array([1.19, 1.30, 1.41, 1.25])
    assert np.isclose(res.mean[1, 0], surv.mean())
    assert np.isclose(res.sem[1, 0], surv.std(ddof=1) / np.sqrt(4))
    assert res.n_used[1, 0] == 4
    # untouched cells: mean/SEM identical to plain across-box stats
    assert np.allclose(res.mean[0], V[0].mean(axis=0))
    assert np.allclose(res.sem[0], V[0].std(axis=0, ddof=1) / np.sqrt(5))


def test_mad_clip_degenerate_mad_zero_no_clip():
    # >= 3 identical values -> MAD = 0; naive rule would clip any deviation
    V = np.array([[[1.0], [1.0], [1.0], [1.0], [5.0]]])   # (1, 5, 1)
    res = mad_clip_across_boxes(V, 4.0)
    assert res.n_clipped.sum() == 0
    assert np.isclose(res.mean[0, 0], V[0, :, 0].mean())


def test_mad_clip_min_keep_guard():
    # clipping both outliers would leave 1 survivor < min_keep=2 -> no clip
    V = np.array([[[0.0], [10.0], [-10.0]]])              # (1, 3, 1)
    res = mad_clip_across_boxes(V, 0.5)
    assert res.n_clipped.sum() == 0
    assert res.n_used[0, 0] == 3


def test_mad_clip_nan_boxes_not_counted():
    V = np.array([[[1.0], [1.1], [np.nan], [0.9], [50.0]]])
    res = mad_clip_across_boxes(V, 4.0)
    assert res.n_clipped[0, 0] == 1                      # only the 50.0
    assert not res.clip_mask[0, 2, 0]                    # NaN is not "clipped"
    assert res.n_used[0, 0] == 3
    assert np.isclose(res.mean[0, 0], np.mean([1.0, 1.1, 0.9]))


def test_mad_clip_whole_box_escalation():
    # a failed ALS cube corrupts its whole row; only 3/8 columns deviate
    # beyond the per-cell rule, but the escalation drops the entire box
    # (M=8 models so the cross-model floor is active, as in the suite)
    rng = np.random.RandomState(2)
    V = np.tile(np.arange(1.0, 9.0)[None, None, :], (8, 5, 1))
    V += 0.01 * rng.randn(*V.shape)
    V[0, 1, :3] += np.array([4.0, -3.0, 5.0])            # wild in 3 columns
    V[0, 1, 3:] += 0.03                                  # mildly off elsewhere
    res = mad_clip_across_boxes(V, 5.0, box_frac_escalate=0.25)
    assert res.clip_mask[0, 1].all()                     # whole row dropped
    assert res.n_used[0].min() == 4 and res.n_used[0].max() == 4
    assert res.clip_mask.sum() == 8                      # nothing else
    assert res.n_clipped.sum() == res.clip_mask.sum()
    # escalation off: only the 3 wild columns go
    res2 = mad_clip_across_boxes(V, 5.0, box_frac_escalate=1.0)
    assert res2.clip_mask[0, 1, :3].all()
    assert not res2.clip_mask[0, 1, 3:].any()


def test_mad_clip_rejects_bad_k():
    V = np.zeros((1, 5, 1))
    with pytest.raises(ValueError):
        mad_clip_across_boxes(V, 0.0)
    with pytest.raises(ValueError):
        mad_clip_across_boxes(V, np.nan)


# ---------------------------------------------------------------------------
# impute_high_sem
# ---------------------------------------------------------------------------


def test_impute_high_sem_entry_to_column_median():
    rng = np.random.RandomState(0)
    Y = 1.0 + 0.01 * rng.randn(10, 3)
    E = np.full_like(Y, 0.005)
    Y[4, 1], E[4, 1] = 3.2, 1.5              # a garbage entry (huge SEM)
    Yi, mask = impute_high_sem(Y, E, 0.02)
    assert mask[4, 1] and mask.sum() == 1
    good = np.delete(Y[:, 1], 4)
    assert np.isclose(Yi[4, 1], np.median(good))
    # everything else (and Yerr, by contract) untouched
    assert np.array_equal(np.delete(Yi, 4 * 3 + 1), np.delete(Y, 4 * 3 + 1))


def test_impute_high_sem_all_flagged_column_falls_back():
    Y = np.array([[1.0, 2.0], [1.2, 2.2], [0.8, 1.8]])
    E = np.array([[0.001, 1.0], [0.001, 1.0], [0.001, 1.0]])
    Yi, mask = impute_high_sem(Y, E, 0.02)
    assert mask[:, 1].all() and not mask[:, 0].any()
    assert np.allclose(Yi[:, 1], np.median(Y[:, 1]))     # all-model median


def test_impute_high_sem_rejects_bad_clip():
    Y = np.zeros((2, 2))
    with pytest.raises(ValueError):
        impute_high_sem(Y, Y, -1.0)


# ---------------------------------------------------------------------------
# r_ab_guard_stats (v2)
# ---------------------------------------------------------------------------


def _sym(n, dev_pairs, sd_pairs=None):
    """Build a symmetric r_ab matrix (diag 1) + variance matrix from flats."""
    from haloemu.core.reduce import unflatten_sym
    R = unflatten_sym(1.0 + np.asarray(dev_pairs, float), n, diag=1.0)
    V = None
    if sd_pairs is not None:
        V = unflatten_sym(np.asarray(sd_pairs, float) ** 2, n, diag=0.0)
    return R, V


def test_guard_no_variance_matches_v1_rule():
    from haloemu.properties.bias_differential.driver import r_ab_guard_stats
    n = 4                                                  # 6 pairs
    R, _ = _sym(n, [0.01, -0.02, 0.06, 0.0, 0.01, -0.01])
    g = r_ab_guard_stats(R, None, tol=0.05)
    assert g["ok_raw"] is False and g["ok"] is False       # excess == dev
    assert np.isclose(g["max_dev"], 0.06)
    assert np.isclose(g["max_excess"], 0.06)
    assert np.isclose(g["frac_beyond_tol"], 1 / 6)


def test_guard_variance_debias_rescues_noisy_pair():
    from haloemu.properties.bias_differential.driver import r_ab_guard_stats
    n = 4
    dev = [0.01, -0.02, 0.06, 0.0, 0.01, -0.01]
    sd = [0.001, 0.001, 0.01, 0.001, 0.001, 0.001]         # noisy 3rd pair
    R, V = _sym(n, dev, sd)
    g = r_ab_guard_stats(R, V, tol=0.05)
    assert g["ok_raw"] is False                            # v1 would trip
    assert np.isclose(g["max_excess"], 0.06 - 2 * 0.01)
    assert g["ok"] is True                                 # v2 does not


def test_guard_confident_violation_still_trips():
    from haloemu.properties.bias_differential.driver import r_ab_guard_stats
    n = 4
    dev = [0.01, -0.02, 0.08, 0.0, 0.01, -0.01]
    sd = [0.001] * 6                                       # confidently wrong
    R, V = _sym(n, dev, sd)
    g = r_ab_guard_stats(R, V, tol=0.05)
    assert g["ok"] is False and g["ok_raw"] is False
    # ... unless frac_tol grants single-pair immunity (1/6 pairs beyond)
    g2 = r_ab_guard_stats(R, V, tol=0.05, frac_tol=0.2)
    assert g2["ok"] is True


def test_guard_nan_pairs_ignored():
    from haloemu.properties.bias_differential.driver import r_ab_guard_stats
    n = 4
    R, V = _sym(n, [0.01, np.nan, 0.02, 0.0, np.nan, -0.01],
                [0.001] * 6)
    g = r_ab_guard_stats(R, V, tol=0.05)
    assert g["n_pairs"] == 4
    assert g["ok"] is True and g["ok_raw"] is True


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
