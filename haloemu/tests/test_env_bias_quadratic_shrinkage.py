"""Independent checks of the final covariance-prediction-loss selector."""

from itertools import combinations

import numpy as np
import pytest

from haloemu.properties.env_bias.data import N_MASS, N_REQUIRED_MASS, N_REQUIRED_TARGETS, N_TARGETS
from haloemu.properties.env_bias import noise_regularization as regularization


@pytest.fixture
def samples():
    rng = np.random.default_rng(1843)
    denominator = 1. + .04 * rng.normal(size=(6, 5, N_MASS))
    mean = np.asarray([.4, .9, 1.2, 1.5]) + .06 * rng.normal(size=(6, N_MASS, 4))
    numerator = (mean[:, None] * denominator[..., None]
                 + .025 * rng.normal(size=(1, 5, N_MASS, 4))
                 + .015 * rng.normal(size=(6, 5, N_MASS, 4)))
    return np.concatenate([numerator, denominator[..., None]], axis=3)


def _dense_pair_scores(samples, valid, grid):
    """Direct Jacobian/dense matrices, independent of selector helpers."""
    pairs = []
    targets = np.flatnonzero(valid[:, :N_REQUIRED_TARGETS].sum(axis=0) >= 2)
    for held in combinations(range(samples.shape[1]), 2):
        training = [i for i in range(samples.shape[1]) if i not in held]
        target_scores = []
        for target in targets:
            mass, q = divmod(target, 4)
            values = samples[valid[:, target], :, mass][:, :, [q, 4]]
            mean = values[:, training].mean(axis=1)
            jacobian = np.column_stack([1 / mean[:, 1], -mean[:, 0] / mean[:, 1] ** 2])
            deviations = np.sum((values[:, training] - mean[:, None]) * jacobian[:, None], axis=2)
            covariance = deviations @ deviations.T / (len(training) - 1)
            contrast = np.sum((values[:, held[0]] - values[:, held[1]]) * jacobian, axis=1) / np.sqrt(2)
            diagonal = np.diag(np.diag(covariance))
            target_scores.append([
                np.linalg.norm((1-alpha)*covariance + alpha*diagonal
                               - np.outer(contrast, contrast), ord="fro") ** 2 / len(values) ** 2
                for alpha in grid
            ])
        pairs.append(np.mean(target_scores, axis=0))
    return np.asarray(pairs)


def test_full_selector_matches_independent_dense_loss(samples):
    valid = np.ones((6, N_TARGETS), dtype=bool)
    valid[2:, 0] = False
    valid[:, 3] = False
    alpha, diagnostics = regularization.choose_quadratic_shrinkage(samples, valid)
    grid = diagnostics["alpha_grid"]
    expected = _dense_pair_scores(samples, valid, grid)
    np.testing.assert_allclose(diagnostics["pair_scores"], expected, rtol=3e-13, atol=1e-19)
    np.testing.assert_allclose(diagnostics["mean_scores"], expected.mean(axis=0), rtol=3e-13, atol=1e-19)
    np.testing.assert_allclose(diagnostics["pair_score_deltas"], expected-expected[:, -1:], rtol=5e-12, atol=2e-20)
    np.testing.assert_allclose(diagnostics["mean_score_deltas"], (expected-expected[:, -1:]).mean(axis=0), rtol=5e-12, atol=2e-20)
    assert alpha == grid[np.argmin(expected.mean(axis=0))]
    assert diagnostics["n_valid_cosmologies_per_target"][0] == 2
    assert 3 not in diagnostics["target_indices"]
    assert diagnostics["covariance_training_degrees_of_freedom"] == 2
    assert (diagnostics["pair_scores"] >= 0).all()
    assert np.array_equal(grid, regularization.QUADRATIC_ALPHAS)


def test_quadratic_helper_including_singular_alpha_zero():
    rng = np.random.default_rng(133)
    factors = rng.normal(size=(7, 2))
    factors[0] = 0.
    contrast = rng.normal(size=7)
    grid = np.asarray(regularization.QUADRATIC_ALPHAS)
    scores, deltas, coefficients = regularization._quadratic_covariance_scores(factors, contrast, grid)
    covariance = factors @ factors.T
    expected = np.asarray([
        np.sum(((1-alpha)*covariance + alpha*np.diag(np.diag(covariance))
                - np.outer(contrast, contrast)) ** 2) / 49
        for alpha in grid
    ])
    np.testing.assert_allclose(scores, expected, rtol=1e-14)
    np.testing.assert_allclose(deltas, expected-expected[-1], rtol=2e-14, atol=1e-15)
    assert coefficients[0] >= 0


def test_expected_quadratic_loss_is_covariance_error_plus_constant():
    factors = np.asarray([[.7, .2], [-.1, .9], [.5, -.3]])
    covariance = factors @ factors.T
    true_covariance = np.asarray([[1., .2, -.1], [.2, .8, .3], [-.1, .3, 1.2]])
    root = np.linalg.cholesky(true_covariance)
    # This finite symmetric distribution has E[d]=0 and E[d d.T]=C_true.
    contrasts = np.concatenate([np.sqrt(3)*root.T, -np.sqrt(3)*root.T])
    grid = np.asarray(regularization.QUADRATIC_ALPHAS)
    expected_loss = np.mean([
        regularization._quadratic_covariance_scores(factors, contrast, grid)[0]
        for contrast in contrasts
    ], axis=0)
    covariance_error = np.asarray([
        np.sum(((1-alpha)*covariance + alpha*np.diag(np.diag(covariance)) - true_covariance) ** 2) / 9
        for alpha in grid
    ])
    np.testing.assert_allclose(expected_loss-expected_loss[-1], covariance_error-covariance_error[-1], atol=3e-16)


def test_stable_delta_selects_when_full_scores_cannot_resolve_difference():
    grid = np.asarray(regularization.QUADRATIC_ALPHAS)
    scores, deltas, coefficients = regularization._quadratic_covariance_scores(
        np.full((3, 1), 1e-9), np.full(3, 1e3), grid)
    assert np.array_equal(scores, np.full_like(scores, scores[0]))
    winner, tolerance = regularization._quadratic_winner(grid, deltas, coefficients)
    assert winner == 0.
    assert tolerance < abs(deltas[0]) * 1e-12


def test_scale_relative_ties_and_exact_ties():
    grid = np.asarray([0., .5, 1.])
    factors, contrast = np.ones((3, 2)), np.full(3, 3.)
    outcomes = []
    for scale in (1., 1e-12):
        _, deltas, coefficients = regularization._quadratic_covariance_scores(
            scale*factors, scale*contrast, grid)
        outcomes.append(regularization._quadratic_winner(grid, deltas, coefficients))
    assert outcomes[0][0] == outcomes[1][0] == 0.
    assert outcomes[1][1] == pytest.approx(outcomes[0][1]*1e-48, rel=1e-14, abs=0.)
    _, deltas, coefficients = regularization._quadratic_covariance_scores(
        np.zeros((3, 2)), contrast, grid)
    assert regularization._quadratic_winner(grid, deltas, coefficients) == (1., 0.)


def test_zero_covariance_is_valid_and_alpha_zero_is_available(samples):
    samples = np.ones_like(samples)
    samples[..., :4] = [.5, .75, 1., 1.25]
    valid = np.ones((6, N_TARGETS), dtype=bool)
    alpha, diagnostics = regularization.choose_quadratic_shrinkage(samples, valid)
    assert alpha == 1.
    assert np.array_equal(diagnostics["mean_scores"], np.zeros(7))
    assert diagnostics["tie_tolerance"] == 0.
    assert regularization.choose_quadratic_shrinkage(samples, valid, alphas=(0.,))[0] == 0.


def test_held_seed_pair_cannot_change_its_training_jacobian(samples, monkeypatch):
    valid = np.ones((6, N_TARGETS), dtype=bool)
    recorded = []
    original = regularization._pair_target_statistics

    def record(values, training, held, target):
        result = original(values, training, held, target)
        if tuple(held) == (0, 1) and target == 0:
            recorded.append(tuple(value.copy() for value in result))
        return result

    monkeypatch.setattr(regularization, "_pair_target_statistics", record)
    regularization.choose_quadratic_shrinkage(samples, valid)
    changed = samples.copy()
    changed[:, 0, 0, 0] += np.arange(6) * .8
    changed[:, 1, 0, 4] *= 1.3
    regularization.choose_quadratic_shrinkage(changed, valid)
    assert len(recorded) == 2
    assert np.array_equal(recorded[0][0], recorded[1][0])
    assert not np.array_equal(recorded[0][1], recorded[1][1])


def test_permutation_offset_and_absolute_scale_invariance(samples):
    valid = np.ones((6, N_TARGETS), dtype=bool)
    alpha, original = regularization.choose_quadratic_shrinkage(samples, valid)
    cases = [samples[[4, 1, 5, 2, 0, 3]], samples[:, [2, 4, 1, 0, 3]]]
    shifted = samples.copy()
    offsets = np.arange(6*N_MASS*4).reshape(6, N_MASS, 4) / 37
    shifted[..., :4] += offsets[:, None] * shifted[..., 4:]
    cases.append(shifted)
    for values in cases:
        winner, diagnostics = regularization.choose_quadratic_shrinkage(values, valid)
        assert winner == alpha
        np.testing.assert_allclose(diagnostics["mean_scores"], original["mean_scores"], rtol=3e-12, atol=1e-18)
        np.testing.assert_allclose(diagnostics["mean_score_deltas"], original["mean_score_deltas"], rtol=4e-12, atol=1e-18)
    scaled = samples.copy()
    scaled[..., :4] *= 1e-8
    winner, diagnostics = regularization.choose_quadratic_shrinkage(scaled, valid)
    assert winner == alpha
    np.testing.assert_allclose(diagnostics["mean_scores"], original["mean_scores"]*1e-32, rtol=3e-12, atol=0.)
    assert diagnostics["tie_tolerance"] == pytest.approx(original["tie_tolerance"]*1e-32, rel=3e-12, abs=0.)


def test_diagnostic_bins_and_excluded_outer_row_do_not_enter(samples):
    valid = np.ones((6, N_TARGETS), dtype=bool)
    keep = np.arange(6) != 2
    alpha, original = regularization.choose_quadratic_shrinkage(samples[keep], valid[keep])
    changed = samples.copy()
    changed[:, :, N_REQUIRED_MASS:] = np.nan
    changed[2] = np.inf
    winner, diagnostics = regularization.choose_quadratic_shrinkage(changed[keep], valid[keep])
    assert winner == alpha
    assert np.array_equal(diagnostics["pair_scores"], original["pair_scores"])
    assert diagnostics["n_training_cosmologies"] == 5
    assert np.array_equal(diagnostics["target_indices"], np.arange(N_REQUIRED_TARGETS))


def test_four_seed_protocol_and_split_isolation(samples):
    _, diagnostics = regularization.choose_quadratic_shrinkage(samples[:, :4], np.ones((6, N_TARGETS), bool))
    assert diagnostics["covariance_training_degrees_of_freedom"] == 1
    assert diagnostics["pair_scores"].shape == (6, 7)
    for pair in diagnostics["pairs"]:
        assert len(pair["training_seed_indices"]) == len(pair["held_seed_indices"]) == 2
        assert not set(pair["training_seed_indices"]) & set(pair["held_seed_indices"])


@pytest.mark.parametrize("grid", [(), (0., 0.), (-.1, 1.), (0., 1.1), (np.nan,), (np.inf,)])
def test_invalid_grid_fails(samples, grid):
    with pytest.raises(ValueError):
        regularization.choose_quadratic_shrinkage(samples, np.ones((6, N_TARGETS), bool), alphas=grid)


def test_input_guards(samples):
    valid = np.ones((6, N_TARGETS), bool)
    for values, mask in [(samples[:1], valid[:1]), (samples[:, :3], valid),
                         (samples[:, :, :N_MASS - 1], valid), (samples, valid[:, :N_TARGETS - 1]),
                         (samples, np.zeros_like(valid))]:
        with pytest.raises(ValueError):
            regularization.choose_quadratic_shrinkage(values, mask)
    invalid = samples.copy()
    invalid[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite bias samples"):
        regularization.choose_quadratic_shrinkage(invalid, valid)
    invalid = samples.copy()
    invalid[..., 4] = 0.
    with pytest.raises(ValueError, match="mean b_allenv"):
        regularization.choose_quadratic_shrinkage(invalid, valid)
    with pytest.raises(ValueError, match="finite"):
        regularization._quadratic_covariance_scores(np.full((3, 2), np.inf), np.ones(3), (0., 1.))
    with pytest.raises(ValueError, match="finite"):
        regularization._quadratic_covariance_scores(np.full((3, 2), 1e200), np.ones(3), (0., 1.))
