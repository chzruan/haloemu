"""Anchor-free seed-score and covariance-preserving shrinkage identities."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from haloemu.properties.env_bias.data import N_MASS, N_REQUIRED_MASS, N_REQUIRED_TARGETS, N_TARGETS
from haloemu.properties.env_bias.noise_regularization import (
    DEFAULT_ALPHAS, _gaussian_covariance_scores, _pair_target_statistics,
    _winner, align_held_factors, choose_shrinkage, expand_noise_factors,
)


def _samples(n=5, n_box=5):
    rng = np.random.default_rng(8007)
    denominator = (1.2 + .1 * np.arange(n)[:, None, None]
                   + .05 * np.arange(N_MASS)[None, None, :] + .025 * rng.normal(size=(n, n_box, N_MASS)))
    ratios = np.array([-.5, .4, 1.3, 2.8])
    common = rng.normal(scale=.03, size=(1, n_box, N_MASS, 4))
    numerator = denominator[:, :, :, None] * ratios + common + rng.normal(scale=.02, size=(n, n_box, N_MASS, 4))
    return np.concatenate([numerator, denominator[:, :, :, None]], axis=3)


@pytest.mark.parametrize("alpha", [0., .25, .5, 1.])
def test_factor_expansion_preserves_every_marginal_and_shrinks_only_cross_models(alpha):
    rng = np.random.default_rng(77)
    factors = rng.normal(size=(4, 5, 3))
    factors -= factors.mean(axis=1, keepdims=True)
    expanded = expand_noise_factors(factors, alpha)
    if alpha == 0:
        assert expanded is factors
        np.testing.assert_array_equal(expanded, factors)
    else:
        assert expanded.shape == (4, 25, 3)
    for i in range(len(factors)):
        for j in range(len(factors)):
            scale = 1. if i == j else 1. - alpha
            np.testing.assert_allclose(expanded[i].T @ expanded[j], scale * factors[i].T @ factors[j], atol=1e-13)
    factors[1, :, -1] = np.nan
    masked = expand_noise_factors(factors, alpha)
    assert np.isnan(masked[1, :, -1]).all()
    np.testing.assert_array_equal(masked[:, :, :-1], expanded[:, :, :-1])


@pytest.mark.parametrize("alpha", [0., .25, 1.])
def test_held_private_block_preserves_full_measurement_variance_and_correct_cross_term(alpha):
    rng = np.random.default_rng(32)
    factors = rng.normal(size=(4, 5, 3))
    held = rng.normal(size=(5, 3))
    weights = rng.normal(size=(4, 3))
    expanded = expand_noise_factors(factors, alpha)
    prediction = np.sum(weights[:, None, :] * expanded, axis=0)
    physical_prediction = np.sum(weights[:, None, :] * factors, axis=0)
    aligned_prediction, aligned_held = align_held_factors(prediction, held, alpha, n_train=4)
    np.testing.assert_allclose(aligned_held.T @ aligned_held, held.T @ held, atol=1e-13)
    np.testing.assert_allclose(aligned_prediction.T @ aligned_held,
                               (1 - alpha) * physical_prediction.T @ held, atol=1e-13)
    np.testing.assert_allclose(aligned_prediction.T @ aligned_prediction, prediction.T @ prediction, atol=1e-13)
    if alpha == 0:
        np.testing.assert_array_equal(aligned_prediction, prediction)
        np.testing.assert_array_equal(aligned_held, held)
    else:
        np.testing.assert_array_equal(aligned_prediction[-5:], 0.)
        np.testing.assert_array_equal(aligned_held[5:-5], 0.)


def test_batched_held_alignment_missing_cells_and_original_fit_row_count():
    factors = np.arange(4 * 5 * 3, dtype=float).reshape(4, 5, 3)
    expanded = expand_noise_factors(factors, .5)
    predicted = np.stack([expanded.mean(axis=0), expanded[2]])
    held = np.stack([factors[0], factors[1]])
    held[0, :, 2] = np.nan
    p, h = align_held_factors(predicted, held, .5)
    assert p.shape == h.shape == (2, 30, 3)
    assert np.isnan(h[0, :, 2]).all()
    np.testing.assert_allclose(np.sum(h[1] ** 2, axis=0), np.sum(held[1] ** 2, axis=0))
    with pytest.raises(ValueError, match="n_train"):
        align_held_factors(predicted, held, .5, n_train=3)
    with pytest.raises(ValueError, match="unchanged"):
        align_held_factors(predicted, held, 0.)


def test_low_rank_covariance_score_matches_independent_full_matrix_calculation():
    rng = np.random.default_rng(131)
    factors = rng.normal(size=(7, 3))
    factors -= factors.mean(axis=1, keepdims=True)
    contrast = rng.normal(size=7)
    alphas = np.asarray([.001, .05, .5, 1.])
    computed = _gaussian_covariance_scores(factors, contrast, alphas)
    sample = factors @ factors.T
    diagonal = np.diag(np.diag(sample))
    expected = []
    for alpha in alphas:
        covariance = (1 - alpha) * sample + alpha * diagonal
        expected.append(.5 * (contrast @ np.linalg.solve(covariance, contrast)
                              + np.linalg.slogdet(covariance)[1] + 7 * np.log(2 * np.pi)) / 7)
    np.testing.assert_allclose(computed, expected, rtol=1e-10, atol=1e-11)


def test_paired_contrast_jacobian_and_single_box_covariance_use_training_seeds_only():
    samples = _samples()
    training, held = [0, 2, 4], (1, 3)
    factors, contrast = _pair_target_statistics(samples, training, held, 2)
    means = samples[:, training, 0].mean(axis=1)
    jacobian = np.zeros((len(samples), 5))
    jacobian[:, 2] = 1 / means[:, 4]
    jacobian[:, 4] = -means[:, 2] / means[:, 4] ** 2
    linear = np.einsum("nbi,ni->nb", samples[:, training, 0], jacobian)
    expected_covariance = np.cov(linear, ddof=1)
    np.testing.assert_allclose(factors @ factors.T, expected_covariance, atol=1e-14)
    expected_contrast = np.einsum("ni,ni->n", samples[:, 1, 0] - samples[:, 3, 0], jacobian) / np.sqrt(2)
    np.testing.assert_allclose(contrast, expected_contrast, atol=1e-14)
    poisoned = samples.copy()
    poisoned[:, 1, :, 4] *= 5.
    changed_factors, changed_contrast = _pair_target_statistics(poisoned, training, held, 2)
    np.testing.assert_array_equal(changed_factors, factors)
    assert not np.allclose(changed_contrast, contrast)


def test_selection_reproduces_all_pairs_and_ignores_unsupported_mass_bins():
    samples = _samples()
    valid = np.ones((len(samples), N_TARGETS), dtype=bool)
    alpha, diagnostic = choose_shrinkage(samples, valid)
    assert alpha in DEFAULT_ALPHAS
    assert len(diagnostic["pairs"]) == 10
    assert diagnostic["covariance_training_degrees_of_freedom"] == 2
    assert [tuple(item["held_seed_indices"]) for item in diagnostic["pairs"]] == list(combinations(range(5), 2))
    np.testing.assert_array_equal(diagnostic["target_indices"], np.arange(N_REQUIRED_TARGETS))
    np.testing.assert_allclose(diagnostic["mean_scores"], diagnostic["pair_scores"].mean(axis=0))
    assert alpha == _winner(diagnostic["alpha_grid"], diagnostic["mean_scores"])
    poisoned = samples.copy()
    poisoned[:, :, N_REQUIRED_MASS:] = np.nan
    another, other_diagnostic = choose_shrinkage(poisoned, valid)
    assert another == alpha
    np.testing.assert_array_equal(other_diagnostic["mean_scores"], diagnostic["mean_scores"])


def test_selection_is_invariant_to_seed_row_order_and_cosmology_ratio_offsets():
    samples = _samples()
    valid = np.ones((len(samples), N_TARGETS), dtype=bool)
    alpha, original = choose_shrinkage(samples, valid)
    reordered_alpha, reordered = choose_shrinkage(samples[::-1, [3, 0, 4, 1, 2]], valid[::-1])
    assert reordered_alpha == alpha
    np.testing.assert_allclose(reordered["mean_scores"], original["mean_scores"], atol=1e-12)
    shifted = samples.copy()
    # Add an arbitrary constant ratio per model/mass/quartile. Such shifts
    # change the unknown cosmology means without changing ratio noise.
    offset = np.arange(len(samples) * N_MASS * 4).reshape(len(samples), N_MASS, 4) * .03
    shifted[:, :, :, :4] += offset[:, None] * shifted[:, :, :, 4, None]
    shifted_alpha, shifted_diagnostic = choose_shrinkage(shifted, valid)
    assert shifted_alpha == alpha
    np.testing.assert_allclose(shifted_diagnostic["mean_scores"], original["mean_scores"], atol=1e-11)


def test_four_seed_score_and_missing_targets_are_explicit():
    samples = _samples(n_box=4)
    valid = np.ones((len(samples), N_TARGETS), dtype=bool)
    valid[0, :4] = False
    alpha, original = choose_shrinkage(samples, valid)
    assert original["covariance_training_degrees_of_freedom"] == 1
    assert len(original["pairs"]) == 6
    missing = samples.copy()
    missing[0, :, 0] = np.nan
    same_alpha, same = choose_shrinkage(missing, valid)
    assert same_alpha == alpha
    np.testing.assert_array_equal(same["mean_scores"], original["mean_scores"])
    np.testing.assert_array_equal(original["n_valid_cosmologies_per_target"][:4], len(samples) - 1)


def test_score_guards_and_tie_policy_do_not_hide_unavailable_information():
    samples = _samples()
    valid = np.ones((len(samples), N_TARGETS), dtype=bool)
    with pytest.raises(ValueError, match="at least four"):
        choose_shrinkage(samples[:, :3], valid)
    with pytest.raises(ValueError, match="distinct"):
        choose_shrinkage(samples, valid, alphas=[0., .5])
    with pytest.raises(ValueError, match="positive marginal"):
        choose_shrinkage(np.repeat(samples[:, :1], 5, axis=1), valid)
    assert _winner(np.array([.05, .5, 1.]), np.array([2., 2., 2.])) == 1.

