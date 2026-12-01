"""Independent Gaussian-conditioning checks for opt-in shared-design noise."""

from __future__ import annotations

import pickle

import jax.numpy as jnp
import numpy as np
import pytest

from haloemu.core import emulator as engine
from haloemu.core.gp import GPRegressor, _build_gp


def _kernel(X, Z, params):
    distance = (X[:, None, :] - Z[None, :, :]) / np.exp(params["log_ell"])
    return np.exp(2 * params["log_amp"]) * np.exp(-.5 * np.sum(distance ** 2, axis=2))


def _data():
    X = np.array([[-1.2], [-.3], [.2], [.9], [1.7]])
    y = np.sin(X[:, 0]) + np.array([.04, -.02, .01, .03, -.01])
    factor = np.array([[.06, .02], [.05, .01], [.04, -.03], [.02, -.04], [-.01, -.05]])
    covariance = factor @ factor.T
    return X, y, covariance


def test_dense_gp_build_adds_jitter_once_and_matches_gaussian_conditioning():
    X, y, covariance = _data()
    params = {"log_amp": np.log(.8), "log_ell": np.log([.7]),
              "log_jitter": np.log(.025), "mean0": .15}
    floor = .008
    query = np.array([[-.6], [.5], [1.4]])
    ky = _kernel(X, X, params) + covariance + np.eye(len(X)) * (floor ** 2 + .025 ** 2)
    cross = _kernel(query, X, params)
    expected_mean = params["mean0"] + cross @ np.linalg.solve(ky, y - params["mean0"])
    expected_covariance = _kernel(query, query, params) - cross @ np.linalg.solve(ky, cross.T)
    gp = _build_gp({key: jnp.asarray(value) for key, value in params.items()},
                   jnp.asarray(X), jnp.sqrt(jnp.diag(covariance)), 2, 0, floor,
                   observation_cov=jnp.asarray(covariance))
    np.testing.assert_allclose(np.asarray(gp.covariance), ky, rtol=1e-13, atol=1e-14)
    conditioned = gp.condition(jnp.asarray(y), jnp.asarray(query / .7), diag=0.).gp
    np.testing.assert_allclose(np.asarray(conditioned.loc), expected_mean, atol=1e-12)
    np.testing.assert_allclose(np.asarray(conditioned.covariance), expected_covariance, atol=1e-12)
    double_counted = ky + np.diag(np.diag(covariance))
    assert not np.allclose(cross @ np.linalg.solve(double_counted, y - .15), expected_mean - .15)


def test_fitted_dense_gp_likelihood_latent_variance_and_pickle_match_direct_calculation():
    X, y, covariance = _data()
    model = GPRegressor(kernel="expsquared", n_restarts=1).fit(X, y, observation_cov=covariance)
    query = np.array([[-.6], [.5]])
    predicted, variance = model.predict(query)
    p = model.params_
    ky = _kernel(X, X, p) + covariance + np.eye(len(X)) * (
        model.jitter_floor ** 2 + np.exp(2 * p["log_jitter"]))
    cross = _kernel(query, X, p)
    residual = y - p["mean0"]
    expected_nll = .5 * (residual @ np.linalg.solve(ky, residual)
                          + np.linalg.slogdet(ky)[1] + len(y) * np.log(2 * np.pi))
    np.testing.assert_allclose(predicted, p["mean0"] + cross @ np.linalg.solve(ky, residual), atol=1e-11)
    np.testing.assert_allclose(variance, np.diag(_kernel(query, query, p) - cross @ np.linalg.solve(ky, cross.T)), atol=1e-11)
    np.testing.assert_allclose(model._nll, expected_nll, atol=1e-9)
    np.testing.assert_allclose(model._yerr ** 2, np.diag(covariance), atol=1e-15)
    reloaded = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(reloaded.observation_cov_, covariance)
    np.testing.assert_array_equal(reloaded.predict(query)[0], predicted)
    np.testing.assert_array_equal(reloaded.predict(query)[1], variance)


@pytest.mark.parametrize("problem", ["shape", "nonsymmetric", "indefinite", "nan", "sem"])
def test_dense_noise_rejects_inconsistent_covariance(problem):
    X, y, covariance = _data()
    error = np.sqrt(np.diag(covariance))
    if problem == "shape":
        covariance = covariance[:-1]
    elif problem == "nonsymmetric":
        covariance[0, 1] += .1
    elif problem == "indefinite":
        covariance[0, 0] = -.01
    elif problem == "nan":
        covariance[0, 0] = np.nan
    else:
        error *= 2
    with pytest.raises(ValueError, match="observation_cov"):
        GPRegressor().fit(X, y, error, observation_cov=covariance)


def test_legacy_pickle_without_dense_noise_attribute_predicts_identically():
    X, y, covariance = _data()
    model = GPRegressor(kernel="expsquared", n_restarts=1).fit(X, y, np.sqrt(np.diag(covariance)))
    query = np.array([[-.6], [.5]])
    expected = model.predict(query)
    del model.observation_cov_
    reloaded = pickle.loads(pickle.dumps(model))
    np.testing.assert_array_equal(reloaded.predict(query)[0], expected[0])
    np.testing.assert_array_equal(reloaded.predict(query)[1], expected[1])


@pytest.mark.parametrize("transform", ["none", "log", "sqrt", "arcsinh"])
@pytest.mark.parametrize("model_class", [engine.PCAGPEmulator, engine.PerBinGPEmulator])
def test_noise_factors_propagate_transforms_and_full_cross_design_covariance(monkeypatch, transform, model_class):
    class Recorder:
        def __init__(self, **kwargs):
            pass

        def fit(self, X, y, yerr, *, initial_params=None, observation_cov=None):
            self.observation_cov_ = np.asarray(observation_cov)
            self._yerr = np.asarray(yerr)
            return self

    monkeypatch.setattr(engine, "GPRegressor", Recorder)
    rng = np.random.default_rng(311)
    X = rng.normal(size=(6, 2))
    Y = 2. + .1 * rng.normal(size=(6, 3))
    factors = .02 * rng.normal(size=(6, 4, 3))
    factors -= factors.mean(axis=1, keepdims=True)
    error = np.sqrt(np.sum(factors ** 2, axis=1))
    kwargs = {"n_components": 2} if model_class is engine.PCAGPEmulator else {}
    model = model_class(transform=transform, n_restarts=1, **kwargs).fit(X, Y, error, noise_factors=factors)
    if transform == "log":
        derivative = 1 / Y
    elif transform == "sqrt":
        derivative = .5 / np.sqrt(Y)
    elif transform == "arcsinh":
        derivative = 1 / np.sqrt(np.median(abs(Y), axis=0) ** 2 + Y ** 2)
    else:
        derivative = np.ones_like(Y)
    projections = (model.components_ * model.weights_[None, :]
                   if model_class is engine.PCAGPEmulator else np.eye(Y.shape[1]))
    for mode, gp in enumerate(model.gps_):
        expected = np.empty((len(X), len(X)))
        for i in range(len(X)):
            for j in range(len(X)):
                target_covariance = factors[i].T @ factors[j]
                left, right = projections[mode] * derivative[i], projections[mode] * derivative[j]
                expected[i, j] = left @ target_covariance @ right
        np.testing.assert_allclose(gp.observation_cov_, expected, atol=1e-12)
        np.testing.assert_allclose(gp._yerr ** 2, np.diag(expected), atol=1e-12)
        assert np.max(abs(expected - np.diag(np.diag(expected)))) > 1e-8


def test_pca_factors_refuse_double_input_and_inconsistent_sem():
    X = np.arange(6.)[:, None]
    Y = np.ones((6, 3))
    factors = np.full((6, 4, 3), .1)
    model = engine.PCAGPEmulator()
    with pytest.raises(ValueError, match="at most one"):
        model.fit(X, Y, noise_factors=factors, Ycov=np.zeros((6, 3, 3)))
    with pytest.raises(ValueError, match="marginal variance"):
        model.fit(X, Y, np.full_like(Y, .5), noise_factors=factors)

