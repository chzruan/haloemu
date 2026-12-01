"""Post-fit covariance identities for held-out shared-seed measurements."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from haloemu.properties.env_bias.data import N_MASS, N_REQUIRED_MASS, N_REQUIRED_TARGETS, N_TARGETS
from haloemu.core.emulator import PCAGPEmulator, PerBinGPEmulator
from haloemu.core.gp import GPRegressor
from haloemu.core.theta import standardize
from haloemu.properties.env_bias.data import THETA_KEYS
from haloemu.properties.env_bias.model import EnvironmentBiasModel
from haloemu.properties.env_bias.residual_covariance import (
    gls_prediction_weights, prediction_noise_terms,
    shared_measurement_cross_covariance,
)
from haloemu.properties.env_bias.uncertainty import constant_mean_correction, constant_mean_state


def _kernel(X, Z, gp):
    difference = (X[:, None] - Z[None, :]) / np.exp(gp.params_["log_ell"])
    return np.exp(2 * gp.params_["log_amp"]) * np.exp(-.5 * np.sum(difference ** 2, axis=2))


def _direct_weights(gp, query):
    kernel = _kernel(gp._X, gp._X, gp)
    jitter = gp.jitter_floor ** 2 + np.exp(2 * gp.params_["log_jitter"])
    covariance = kernel + gp.observation_cov_ + np.eye(len(gp._X)) * jitter
    cross = _kernel(query, gp._X, gp)
    # Ordinary kriging: enforce sum(weights)=1 with an explicit multiplier.
    augmented = np.block([[covariance, np.ones((len(gp._X), 1))],
                          [np.ones((1, len(gp._X))), np.zeros((1, 1))]])
    right = np.vstack([cross.T, np.ones((1, len(query)))])
    return np.linalg.solve(augmented, right)[:-1].T, kernel, cross, jitter


def _fixed_gp(X, y, factors, index):
    gp = GPRegressor(kernel="expsquared", mean="constant", n_restarts=1, jitter_floor=.002)
    gp._X, gp._y = X.copy(), y.copy()
    gp._yerr = np.sqrt(np.sum(factors ** 2, axis=1))
    gp.observation_cov_ = factors @ factors.T
    gp.params_ = {"log_amp": np.log(.4 + .2 / (index + 1)),
                  "log_ell": np.log(np.array([.8, 1.2, .7, 1.5]) + .02 * index),
                  "log_jitter": np.log(.01), "mean0": np.asarray(.15)}
    gp.converged_ = True
    return gp


def _fixed_model(variant="global_pca"):
    """A known fitted state isolates estimator algebra from optimizer noise."""
    rng = np.random.default_rng(667)
    X = rng.normal(size=(6, 4))
    Xn, mean, scale = standardize(X, THETA_KEYS)
    Y = np.tile([-.4, .7, 1.2, 2.5], (6, N_MASS)) + .07 * rng.normal(size=(6, N_TARGETS))
    factors = .015 * rng.normal(size=(6, 5, N_TARGETS))
    factors -= factors.mean(axis=1, keepdims=True)
    model = EnvironmentBiasModel(variant=variant, shared_noise=True, mean_truncation_uncertainty=True)
    if variant == "per_target":
        groups = []
        for column in range(N_TARGETS):
            engine = PerBinGPEmulator(kernel="expsquared")
            engine.noise_factors_ = factors[:, :, column:column + 1]
            engine.n_t_ = 1
            engine.gps_ = [_fixed_gp(Xn, Y[:, column], factors[:, :, column], column)]
            groups.append({"columns": np.array([column]), "rows": np.arange(len(X)),
                           "x_mean": mean, "x_std": scale, "engine": engine,
                           "noise_factors": factors[:, :, column:column + 1],
                           "mean_states": [constant_mean_state(engine.gps_[0])]})
        model.groups_ = groups
    else:
        engine = PCAGPEmulator(n_components=2, kernel="expsquared")
        engine.mean_curve_ = Y.mean(axis=0)
        engine.weights_ = np.linspace(.7, 1.5, N_TARGETS)
        _, _, vectors = np.linalg.svd((Y - engine.mean_curve_) * engine.weights_, full_matrices=False)
        engine.components_ = vectors[:2]
        engine.n_t_ = N_TARGETS
        engine.coeff_noise_factors_ = (factors * engine.weights_[None, None, :]) @ engine.components_.T
        coefficients = ((Y - engine.mean_curve_) * engine.weights_) @ engine.components_.T
        engine.gps_ = [_fixed_gp(Xn, coefficients[:, k], engine.coeff_noise_factors_[:, :, k], k)
                       for k in range(2)]
        projection = (engine.components_.T @ engine.components_) * engine.weights_[None, :] / engine.weights_[:, None]
        discarded = np.eye(N_TARGETS) - projection
        mean_noise = discarded @ (factors.mean(axis=0).T @ factors.mean(axis=0)) @ discarded.T
        signal_noise = .0001 * (discarded @ discarded.T)
        model.groups_ = [{"columns": np.arange(N_TARGETS), "rows": np.arange(len(X)),
                          "x_mean": mean, "x_std": scale, "engine": engine,
                          "noise_factors": factors,
                          "mean_states": [constant_mean_state(gp) for gp in engine.gps_],
                          "truncation_covariance": mean_noise + signal_noise,
                          "uncertainty_diagnostics": {"discarded_mean_covariance": mean_noise,
                                                      "discarded_signal_covariance": signal_noise}}]
    return model, X, Y, factors


def test_gls_weights_match_augmented_kriging_with_dense_noise():
    model, X, _, _ = _fixed_model()
    group = model.groups_[0]
    query = (X[[1, 4]] + .03 - group["x_mean"]) / group["x_std"]
    for gp in group["engine"].gps_:
        expected, _, _, _ = _direct_weights(gp, query)
        np.testing.assert_allclose(gls_prediction_weights(gp, query), expected, atol=1e-12)
        np.testing.assert_allclose(expected.sum(axis=1), 1., atol=1e-12)


@pytest.mark.parametrize("variant", ["global_pca", "per_target"])
def test_pure_training_noise_decomposition_never_calls_predictions(monkeypatch, variant):
    model, X, _, factors = _fixed_model(variant)
    query = X[[1]] + .03
    monkeypatch.setattr(model, "predict", lambda *args, **kwargs: pytest.fail("prediction called"))
    monkeypatch.setattr(model, "predict_raw", lambda *args, **kwargs: pytest.fail("raw prediction called"))
    result = prediction_noise_terms(model, query)
    expected = np.zeros((1, 5, N_TARGETS))
    independent = np.zeros((1, N_TARGETS, N_TARGETS))
    for group in model.groups_:
        cols, engine = group["columns"], group["engine"]
        normalized_query = (query - group["x_mean"]) / group["x_std"]
        basis = np.eye(len(cols)) if variant == "per_target" else engine.components_ / engine.weights_[None, :]
        mode_factors = engine.noise_factors_ if variant == "per_target" else engine.coeff_noise_factors_
        local = np.zeros((5, len(cols)))
        local_independent = np.zeros((len(cols), len(cols)))
        for k, gp in enumerate(engine.gps_):
            weights, _, _, _ = _direct_weights(gp, normalized_query)
            noise = weights[0] @ mode_factors[:, :, k]
            local += np.outer(noise, basis[k])
            local_independent += np.outer(basis[k], basis[k]) * (noise @ noise)
        if variant != "per_target":
            retained = (engine.components_.T @ engine.components_) * engine.weights_[None, :] / engine.weights_[:, None]
            local += factors.mean(axis=0) @ (np.eye(N_TARGETS) - retained).T
            local_independent += group["uncertainty_diagnostics"]["discarded_mean_covariance"]
        expected[0, :, cols] = local.T
        independent[0][np.ix_(cols, cols)] = local_independent
    np.testing.assert_allclose(result["raw_noise_factors"], expected, atol=1e-12)
    np.testing.assert_allclose(result["independent_noise_covariance"], independent, atol=1e-12)


def test_noise_covariance_replacement_matches_direct_multioutput_estimator_mse():
    model, X, _, _ = _fixed_model()
    query = X[[2]] + .04
    terms = prediction_noise_terms(model, query)
    group, engine = model.groups_[0], model.groups_[0]["engine"]
    normalized_query = (query - group["x_mean"]) / group["x_std"]
    basis = engine.components_ / engine.weights_[None, :]
    independent_posterior = group["truncation_covariance"].copy()
    direct_signal_residual = group["uncertainty_diagnostics"]["discarded_signal_covariance"].copy()
    for k, gp in enumerate(engine.gps_):
        weights, kernel, cross, jitter = _direct_weights(gp, normalized_query)
        a = weights[0]
        prior = float(_kernel(normalized_query, normalized_query, gp)[0, 0])
        # Direct variance of a^T y - f_query, with independent latent modes.
        latent_and_jitter = prior - 2 * a @ cross[0] + a @ kernel @ a + jitter * (a @ a)
        direct_signal_residual += np.outer(basis[k], basis[k]) * latent_and_jitter
        _, posterior_variance = gp.predict(normalized_query)
        _, mean_variance = constant_mean_correction(gp, group["mean_states"][k], normalized_query)
        independent_posterior += np.outer(basis[k], basis[k]) * (posterior_variance[0] + mean_variance[0])
    physical_noise = terms["raw_noise_factors"][0].T @ terms["raw_noise_factors"][0]
    replacement = independent_posterior - terms["independent_noise_covariance"][0] + physical_noise
    direct = direct_signal_residual + physical_noise
    np.testing.assert_allclose(replacement, direct, atol=1e-12)
    assert np.linalg.eigvalsh(replacement).min() >= -1e-12
    assert not np.allclose(replacement, independent_posterior, atol=1e-10)


def test_cross_diagnostic_normalization_and_psd_do_not_change_predictions():
    model, X, _, factors = _fixed_model()
    query = X[[2]] + .02
    before = model.predict(query, return_var=True)
    held = factors[0] * 1.3
    diagnostic = shared_measurement_cross_covariance(model, query, held)
    changed = shared_measurement_cross_covariance(model, query, held * -2)
    after = model.predict(query, return_var=True)
    for left, right in zip(before, after):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_allclose(changed["cross_covariance"], -2 * diagnostic["cross_covariance"], atol=1e-13)
    prediction = diagnostic["normalized_prediction_noise_factors"][0]
    np.testing.assert_allclose(prediction.reshape(5, N_MASS, 4).sum(axis=2), 0., atol=1e-13)
    np.testing.assert_allclose(diagnostic["cross_covariance"][0], prediction.T @ held, atol=1e-13)
    joint = np.concatenate([prediction, held], axis=1)
    assert np.linalg.eigvalsh(joint.T @ joint).min() >= -1e-12
    assert np.linalg.eigvalsh(diagnostic["shared_noise_comparison_covariance"][0]).min() >= -1e-12


def test_noise_influences_match_perturbed_means_at_fixed_basis_and_hyperparameters():
    model, X, Y, factors = _fixed_model()
    query = X[[2]] + .02
    predicted = shared_measurement_cross_covariance(model, query, factors[0])
    epsilon = 1e-5
    for box in (0, 3):
        outputs = []
        for sign in (1, -1):
            perturbed = deepcopy(model)
            engine = perturbed.groups_[0]["engine"]
            shifted = Y + sign * epsilon * factors[:, box, :]
            engine.mean_curve_ = shifted.mean(axis=0)
            coefficients = ((shifted - engine.mean_curve_) * engine.weights_) @ engine.components_.T
            for k, gp in enumerate(engine.gps_):
                gp._y = coefficients[:, k]
                gp.__dict__.pop("_pred_fn", None)
            perturbed.groups_[0]["mean_states"] = [constant_mean_state(gp) for gp in engine.gps_]
            outputs.append(perturbed.predict(query)[0])
        derivative = (outputs[0] - outputs[1]) / (2 * epsilon)
        np.testing.assert_allclose(derivative, predicted["normalized_prediction_noise_factors"][0, box], atol=1e-9)


def test_missing_held_targets_remain_missing_without_polluting_valid_columns():
    model, X, _, factors = _fixed_model()
    held = factors[0].copy()
    clean = shared_measurement_cross_covariance(model, X[:1], held)
    held[:, -4:] = np.nan
    result = shared_measurement_cross_covariance(model, X[:1], held)
    assert np.isnan(result["cross_covariance"][:, :, -4:]).all()
    np.testing.assert_array_equal(result["cross_covariance"][:, :, :-4], clean["cross_covariance"][:, :, :-4])
    held[0, 0] = np.nan
    with pytest.raises(ValueError, match="across every box"):
        shared_measurement_cross_covariance(model, X[:1], held)
