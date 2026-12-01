"""Joint ratio covariance and response-blind shared-noise adapter checks."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from haloemu.properties.env_bias.data import N_MASS, N_REQUIRED_MASS, N_REQUIRED_TARGETS, N_TARGETS
from haloemu.properties.env_bias.model import build_emulator
from haloemu.properties.env_bias.validation import run_loo
from haloemu.properties.env_bias.uncertainty import (
    constant_mean_state, constant_mean_correction, truncation_uncertainty,
)
from haloemu.tests.test_env_bias_model import bundle


def covariance_bundle():
    b = bundle(n=9)
    rng = np.random.default_rng(149)
    factors = rng.normal(0, .012, (9, 5, N_TARGETS))
    factors += rng.normal(0, .018, (1, 5, N_TARGETS))
    factors -= factors.mean(axis=1, keepdims=True)
    b.noise_factors = np.where(np.isfinite(b.Y)[:, None, :], factors, np.nan)
    b.Ycov = np.einsum("nbj,nbk->njk", b.noise_factors, b.noise_factors)
    b.Yerr = np.sqrt(np.diagonal(b.Ycov, axis1=1, axis2=2))
    b.meta["simulation_seed_pairing"] = {"verified": True}
    return b


@pytest.mark.parametrize("shared", [False, True])
def test_joint_covariance_adapter_and_fold_isolation(shared):
    b = covariance_bundle()
    a = build_emulator(b, variant="mass_pca", n_restarts=1,
        reconstruction_noise=1., mean_truncation_uncertainty=True, shared_noise=shared)
    for group in a.model.groups_:
        engine, rows, cols = group["engine"], group["rows"], group["columns"]
        projection = engine.components_ * engine.weights_[None, :]
        c = b.Ycov[np.ix_(rows, cols, cols)]
        expected = np.einsum("ki,nij,kj->nk", projection, c, projection)
        for k, gp in enumerate(engine.gps_):
            np.testing.assert_allclose(gp._yerr**2, expected[:, k], atol=1e-14)
            if shared:
                f = b.noise_factors[np.ix_(rows, np.arange(5), cols)] @ projection[k]
                np.testing.assert_allclose(gp.observation_cov_, f @ f.T, atol=1e-14)
            else:
                assert gp.observation_cov_ is None
    loo = run_loo(a, b, test_idx=[4], logger=lambda *_: None)
    changed = deepcopy(b)
    changed.Y[4] *= 100
    changed.Yerr[4] *= 20
    changed.Ycov[4] *= 400
    changed.noise_factors[4] *= 20
    other = run_loo(a, changed, test_idx=[4], logger=lambda *_: None)
    np.testing.assert_array_equal(loo["prediction"], other["prediction"])
    np.testing.assert_array_equal(loo["variance"], other["variance"])
    for group in loo["folds"][0]["groups"]:
        assert 5 not in group["training_imodels"] and 0 not in group["training_imodels"]
    mean, variance = a.predict(b.X[:1], return_var=True)
    covariance = a.predict_cov(b.X[:1])
    np.testing.assert_allclose(mean.reshape(1,N_MASS,4).mean(axis=2), 1)
    np.testing.assert_allclose(variance, np.diagonal(covariance, axis1=1, axis2=2), atol=1e-15)


def test_shared_fit_rejects_unverified_seed_pairing():
    b = covariance_bundle()
    b.meta["simulation_seed_pairing"]["verified"] = False
    with pytest.raises(ValueError, match="verified IC seed"):
        build_emulator(b, shared_noise=True)


def test_mean_marginalization_uses_dense_observation_covariance_once():
    noise = np.array([[.04, .01, .005], [.01, .09, .02], [.005, .02, .16]])
    gp = SimpleNamespace(kernel="expsquared", mean="constant", _X=np.zeros((3,1)),
        _y=np.array([.7,1.1,1.5]), _yerr=np.sqrt(np.diag(noise)), jitter_floor=0.,
        observation_cov_=noise, params_={"log_amp":np.log(1e-14), "log_ell":np.zeros(1),
                                       "log_jitter":np.log(1e-14), "mean0":0.})
    inverse_one = np.linalg.solve(noise, np.ones(3))
    shift, variance = constant_mean_correction(gp, constant_mean_state(gp), np.zeros((2,1)))
    np.testing.assert_allclose(shift, inverse_one @ gp._y / inverse_one.sum())
    np.testing.assert_allclose(variance, 1/inverse_one.sum())


def test_shared_discarded_mean_does_not_gain_independent_cosmologies():
    engine = SimpleNamespace(weights_=np.ones(2), components_=np.array([[1.,0.]]))
    Y = np.column_stack((np.arange(4), np.ones(4)))
    factors = np.tile(np.array([[[-.1,.2],[.1,-.2]]]),(4,1,1))
    cov = np.einsum("nbj,nbk->njk",factors,factors)
    errors = np.sqrt(np.diagonal(cov,axis1=1,axis2=2))
    result, detail = truncation_uncertainty(engine,Y,errors,Ycov=cov,noise_factors=factors)
    np.testing.assert_allclose(detail["discarded_signal_covariance"],0,atol=1e-15)
    np.testing.assert_allclose(result,np.diag([0,.08]),atol=1e-15)
