"""The smooth measurement-error model: statistics, invariants and fold safety."""

import numpy as np
import pytest
from scipy import special

from haloemu.properties.env_bias.data import N_MASS, N_REQUIRED_MASS, N_REQUIRED_TARGETS, N_TARGETS
from haloemu.core.bundle import TrainingBundle
from haloemu.core.theta import standardize
from haloemu.properties.env_bias.data import THETA_KEYS
from haloemu.tests.test_env_bias_model import contract_meta
from haloemu.properties.env_bias.model import EnvironmentBiasModel
from haloemu.properties.env_bias.smooth_noise import (
    K_DOF, LOG_BIAS, LOG_VAR, N_BOX, SmoothNoiseModel, log_variance_targets, rescale,
)


def errors(rng, X, *, scale=0.02, slope=1.2):
    """Five-box errors whose true sigma depends smoothly on the first coordinate."""
    sigma = scale * np.exp(slope * X[:, :1]) * np.ones((1, N_TARGETS))
    draw = rng.chisquare(K_DOF, size=(len(X), N_TARGETS)) / K_DOF
    return sigma, sigma * np.sqrt(draw)


def test_degree_of_freedom_constants_match_the_five_box_design():
    assert K_DOF == N_BOX - 1 == 4
    assert LOG_BIAS == pytest.approx(special.digamma(2) - np.log(2))
    assert LOG_VAR == pytest.approx(np.pi ** 2 / 6 - 1)
    # The correction is what stops a median summary sitting under the truth.
    assert LOG_BIAS < 0 and np.exp(LOG_BIAS / 2) == pytest.approx(0.8736, abs=1e-4)


def test_log_variance_target_is_unbiased_and_carries_the_known_spread():
    rng = np.random.default_rng(11)
    sigma = 0.03
    draws = sigma * np.sqrt(rng.chisquare(K_DOF, size=(40000, N_TARGETS)) / K_DOF)
    y, noise = log_variance_targets(draws)
    assert noise == pytest.approx(np.sqrt(LOG_VAR))
    assert np.mean(y) == pytest.approx(np.log(sigma ** 2), abs=0.01)
    assert np.std(y) == pytest.approx(np.sqrt(LOG_VAR), rel=0.02)


def test_log_variance_targets_reject_bad_shapes_and_nonpositive_errors():
    with pytest.raises(ValueError):
        log_variance_targets(np.ones((4, 5)))
    bad = np.ones((4, N_TARGETS))
    bad[0, 0] = -1.0
    with pytest.raises(ValueError):
        log_variance_targets(bad)


@pytest.mark.parametrize("form,n_parameter", [("linear", 5), ("quadratic", 15)])
def test_smooth_model_recovers_the_true_error_better_than_five_boxes(form, n_parameter):
    rng = np.random.default_rng(4)
    X = rng.uniform(-1, 1, (60, 4))
    truth, measured = errors(rng, X)
    model = SmoothNoiseModel(form=form).fit(X, measured)
    modelled = model.predict(X)
    raw_error = np.std(np.log(measured / truth))
    smooth_error = np.std(np.log(modelled / truth))
    # A four-degree-of-freedom estimate scatters by sqrt(psi'(2))/2 in log sigma.
    assert raw_error == pytest.approx(np.sqrt(LOG_VAR) / 2, rel=0.05)
    # Pooling 60 cosmologies reaches the parameter-count limit of the fit.
    assert smooth_error == pytest.approx(
        np.sqrt(LOG_VAR * n_parameter / len(X)) / 2, rel=0.15)
    assert smooth_error < 0.55 * raw_error
    # Across all targets the amplitude is right: no systematic inflation.
    assert np.median(modelled / truth) == pytest.approx(1.0, rel=0.05)


def test_smooth_model_keeps_the_cosmology_dependence_a_constant_would_lose():
    rng = np.random.default_rng(5)
    X = rng.uniform(-1, 1, (60, 4))
    truth, measured = errors(rng, X, slope=1.5)
    modelled = SmoothNoiseModel(form="linear").fit(X, measured).predict(X)
    low, high = np.argmin(X[:, 0]), np.argmax(X[:, 0])
    # The true ratio between the quietest and noisiest cosmology is recovered,
    # not flattened to one pooled number.
    assert modelled[high, 0] / modelled[low, 0] == pytest.approx(
        truth[high, 0] / truth[low, 0], rel=0.3)


def test_masked_cells_stay_masked_and_never_borrow_another_target_rows():
    rng = np.random.default_rng(6)
    X = rng.uniform(-1, 1, (40, 4))
    _, measured = errors(rng, X)
    measured[3, -4:] = np.nan
    model = SmoothNoiseModel(form="linear").fit(X, measured)
    groups = {tuple(g["columns"]): g for g in model.groups_}
    assert len(model.groups_) == 2
    full = [g for g in model.groups_ if len(g["rows"]) == 40][0]
    partial = [g for g in model.groups_ if len(g["rows"]) == 39][0]
    assert set(partial["columns"]) == set(range(N_TARGETS - 4, N_TARGETS))
    assert 3 not in partial["rows"] and 3 in full["rows"]
    assert np.all(np.isfinite(model.predict(X)))


def test_prediction_ignores_the_error_of_a_cosmology_left_out_of_the_fit():
    rng = np.random.default_rng(7)
    X = rng.uniform(-1, 1, (40, 4))
    _, measured = errors(rng, X)
    train = np.arange(40) != 0
    reference = SmoothNoiseModel(form="linear").fit(X[train], measured[train]).predict(X[:1])
    corrupted = measured.copy()
    corrupted[0] *= 50.0
    other = SmoothNoiseModel(form="linear").fit(X[train], corrupted[train]).predict(X[:1])
    assert np.allclose(reference, other)


def test_rescale_preserves_the_covariance_diagonal_and_the_influence_gram():
    rng = np.random.default_rng(8)
    factors = rng.normal(size=(5, N_BOX, N_TARGETS))
    factors -= factors.mean(axis=1, keepdims=True)
    cov = np.einsum("nbj,nbk->njk", factors, factors)
    Yerr = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    sigma = Yerr * rng.uniform(0.5, 2.0, Yerr.shape)
    new_err, new_cov, new_factors = rescale(sigma, Yerr, cov, factors)
    assert np.allclose(new_err, sigma)
    assert np.allclose(np.diagonal(new_cov, axis1=1, axis2=2), sigma ** 2)
    assert np.allclose(np.einsum("nbj,nbk->njk", new_factors, new_factors), new_cov)
    # Correlations are untouched: only the amplitude moved.
    scale = 1 / np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
    correlation = cov * scale[:, :, None] * scale[:, None, :]
    new_scale = 1 / sigma
    assert np.allclose(new_cov * new_scale[:, :, None] * new_scale[:, None, :], correlation)


def test_rescale_keeps_masked_cells_missing():
    Yerr = np.full((2, N_TARGETS), 0.02)
    Yerr[1, -1] = np.nan
    sigma = np.full((2, N_TARGETS), 0.03)
    new_err, _, _ = rescale(sigma, Yerr)
    assert np.isnan(new_err[1, -1]) and new_err[0, 0] == 0.03


def synthetic_bundle(n=12):
    rng = np.random.default_rng(726)
    X = rng.uniform(-1, 1, (n, 4))
    Xn, mu, std = standardize(X, THETA_KEYS)
    pattern = np.tile([-1.5, -0.5, 0.2, 1.8], N_MASS)
    Y = 1 + (1 + .1 * X[:, :1]) * pattern
    E = np.full_like(Y, .05) * np.exp(.3 * X[:, :1])
    return TrainingBundle(X, Xn, mu, std, Y, E, np.arange(N_TARGETS), THETA_KEYS,
                          np.arange(1, n + 1), contract_meta(anchor={"X": np.zeros((1, 4))}))


def test_model_option_is_off_by_default_and_leaves_the_fit_untouched():
    b = synthetic_bundle()
    plain = EnvironmentBiasModel(variant="mass_pca").fit(b.X, b.Y, b.Yerr)
    assert plain.smooth_noise is None and plain.noise_model_ is None
    explicit = EnvironmentBiasModel(variant="mass_pca", smooth_noise=None).fit(b.X, b.Y, b.Yerr)
    assert np.allclose(plain.predict(b.X), explicit.predict(b.X))


def test_model_rejects_an_unknown_noise_form():
    with pytest.raises(ValueError):
        EnvironmentBiasModel(variant="mass_pca", smooth_noise="spline")


def test_fitted_model_smooths_its_own_training_errors_and_keeps_the_model():
    b = synthetic_bundle()
    fitted = EnvironmentBiasModel(variant="mass_pca", smooth_noise="linear").fit(b.X, b.Y, b.Yerr)
    assert fitted.noise_model_ is not None
    modelled = fitted.noise_model_.predict(b.X)
    assert modelled.shape == b.Yerr.shape and np.all(modelled > 0)
    # Each group carries the modelled error, not the raw five-box estimate.
    group = fitted.groups_[0]
    assert not np.allclose(group["engine"].E if hasattr(group["engine"], "E") else modelled[:, group["columns"]],
                           b.Yerr[np.ix_(group["rows"], group["columns"])])
