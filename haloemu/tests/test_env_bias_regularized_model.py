"""Fold isolation and covariance contracts of regularized shared-noise fits."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from haloemu.properties.env_bias.data import N_MASS, N_REQUIRED_MASS, N_REQUIRED_TARGETS, N_TARGETS
from haloemu.core.bundle import TrainingBundle
from haloemu.core.loo import loo_predict
from haloemu.core.theta import standardize
from haloemu.properties.env_bias.data import THETA_KEYS
from haloemu.tests.test_env_bias_model import contract_meta
from haloemu.properties.env_bias.model import EnvironmentBiasModel
from haloemu.properties.env_bias.residual_covariance import (
    prediction_noise_terms,
    shared_measurement_cross_covariance,
)
from haloemu.properties.env_bias.validation import run_loo


def _synthetic_bundle():
    """Independent ratio-of-means construction with shared and private noise."""
    rng = np.random.default_rng(72163)
    n, n_box = 9, 5
    X = rng.uniform(-0.8, 0.8, (n, 4))
    mass = np.arange(N_MASS)
    baseline = np.array([-.5, .5, 1.2, 2.8]) + mass[:, None] * [.06, .01, -.01, -.06]
    signal = (baseline[None]
              + X[:, 0, None, None] * [.15, -.05, .025, -.125]
              + X[:, 1, None, None] * [.025, -.01, -.025, .01])
    common = rng.normal(size=(n_box, N_MASS, 4))
    common -= common.mean(axis=-1, keepdims=True)
    private = rng.normal(size=(n, n_box, N_MASS, 4))
    private -= private.mean(axis=-1, keepdims=True)
    ratios = (signal[:, None]
              + .045 * (1 + .15 * X[:, 0, None, None, None]) * common[None]
              + .008 * private)
    denominator = ((1.25 + .18 * mass[None, None] + .04 * X[:, 2, None, None])
                   * (1 + .018 * rng.normal(size=(1, n_box, N_MASS))
                      + .01 * rng.normal(size=(n, n_box, N_MASS))))
    samples = np.concatenate((ratios * denominator[..., None], denominator[..., None]), axis=-1)
    means = samples.mean(axis=1)
    Y = (means[..., :4] / means[..., 4, None]).reshape(n, N_TARGETS)
    centered = samples - means[:, None]
    factors = (centered[..., :4] / means[:, None, :, 4, None]
               - centered[..., 4, None] * means[:, None, :, :4]
               / means[:, None, :, 4, None] ** 2)
    factors = factors.reshape(n, n_box, N_TARGETS) / np.sqrt(n_box * (n_box - 1))
    covariance = np.einsum("nbj,nbk->njk", factors, factors)
    errors = np.sqrt(np.diagonal(covariance, axis1=1, axis2=2))
    Xn, mean, std = standardize(X, THETA_KEYS)
    return TrainingBundle(
        X=X, Xn=Xn, x_mean=mean, x_std=std, Y=Y, Yerr=errors,
        coord=np.arange(N_TARGETS), theta_keys=THETA_KEYS, imodels=np.arange(1, n + 1),
        meta=contract_meta(simulation_seed_pairing={
            "verified": True, "ic_seeds": list(range(101, 106)), "anchor_used": False,
        }),
        Ycov=covariance, noise_factors=factors, auxiliary_samples=samples,
    )


def _configuration(**extra):
    return dict(variant="global_pca", n_restarts=1, reconstruction_noise=1.,
                shared_noise=True, mean_truncation_uncertainty=True, **extra)


@pytest.fixture(scope="module")
def synthetic():
    return _synthetic_bundle()


@pytest.fixture(scope="module")
def fixed_shrinkage_models(synthetic):
    held = 4
    keep = np.arange(len(synthetic.X)) != held
    fitted = {}
    for alpha in (None, 0., .4, 1.):
        options = {} if alpha is None else {"noise_shrinkage": alpha}
        fitted[alpha] = EnvironmentBiasModel(**_configuration(**options)).fit(
            synthetic.X[keep], synthetic.Y[keep], synthetic.Yerr[keep],
            Ycov=synthetic.Ycov[keep], noise_factors=synthetic.noise_factors[keep],
            auxiliary_samples=synthetic.auxiliary_samples[keep],
        )
    return held, keep, fitted


def test_zero_shrinkage_retains_legacy_factor_axis_and_bitwise_predictions(
    synthetic, fixed_shrinkage_models,
):
    held, keep, fitted = fixed_shrinkage_models
    implicit, explicit = fitted[None], fitted[0.]
    query = synthetic.X[held:held + 1]
    for first, second in zip(implicit.predict(query, return_var=True),
                             explicit.predict(query, return_var=True)):
        np.testing.assert_array_equal(first, second)
    assert explicit.noise_shrinkage_ == 0.
    for before, after in zip(implicit.groups_, explicit.groups_):
        cols, rows = after["columns"], after["rows"]
        original = synthetic.noise_factors[keep][np.ix_(rows, np.arange(5), cols)]
        assert after["noise_factors"].shape[1] == 5
        np.testing.assert_array_equal(after["noise_factors"], original)
        for old_gp, new_gp in zip(before["engine"].gps_, after["engine"].gps_):
            np.testing.assert_array_equal(old_gp.observation_cov_, new_gp.observation_cov_)
            np.testing.assert_array_equal(old_gp._yerr, new_gp._yerr)


def test_full_shrinkage_preserves_target_covariance_and_removes_mode_cross_design_noise(
    synthetic, fixed_shrinkage_models,
):
    _, keep, fitted = fixed_shrinkage_models
    model = fitted[1.]
    assert model.noise_shrinkage_ == 1.
    for group in model.groups_:
        rows, columns = group["rows"], group["columns"]
        observed = np.einsum("nbj,nbk->njk", group["noise_factors"], group["noise_factors"])
        expected = synthetic.Ycov[keep][np.ix_(rows, columns, columns)]
        np.testing.assert_allclose(observed, expected, rtol=1e-13, atol=1e-17)
        for gp in group["engine"].gps_:
            covariance = gp.observation_cov_
            np.testing.assert_array_equal(covariance - np.diag(np.diag(covariance)), 0.)
            np.testing.assert_allclose(np.diag(covariance), gp._yerr ** 2, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("alpha", [.4, 1.])
def test_normalized_covariance_and_held_private_noise_keep_full_measurement_sem(
    synthetic, fixed_shrinkage_models, alpha,
):
    held, keep, fitted = fixed_shrinkage_models
    model = fitted[alpha]
    query = synthetic.X[held:held + 1]
    mean, variance = model.predict(query, return_var=True)
    covariance = model.predict_cov(query)
    np.testing.assert_allclose(mean.reshape(1, N_MASS, 4).mean(axis=2), 1., atol=1e-14)
    np.testing.assert_allclose(variance, np.diagonal(covariance, axis1=1, axis2=2), atol=1e-14)
    np.testing.assert_allclose(covariance, covariance.swapaxes(1, 2), atol=1e-14)
    assert np.linalg.eigvalsh(covariance[0]).min() >= -1e-12
    for mass in range(N_MASS):
        np.testing.assert_allclose(covariance[:, 4*mass:4*mass+4].sum(axis=1), 0., atol=1e-14)

    terms = prediction_noise_terms(model, query)
    result = shared_measurement_cross_covariance(model, query, synthetic.noise_factors[held])
    # The query gets a new private block, disjoint from all training-private
    # blocks. It contributes full held SEM but no prediction-measurement cross.
    expected_axis = 5 * (int(keep.sum()) + 2)
    assert result["raw_prediction_noise_factors"].shape == (1, expected_axis, N_TARGETS)
    np.testing.assert_array_equal(result["raw_prediction_noise_factors"][:, -5:], 0.)
    np.testing.assert_array_equal(result["raw_prediction_noise_factors"][:, :-5], terms["raw_noise_factors"])
    np.testing.assert_allclose(result["held_measurement_variance"], synthetic.Yerr[held:held+1] ** 2, rtol=1e-13, atol=1e-17)
    expected_comparison = (result["prediction_noise_covariance"] + synthetic.Ycov[held:held+1]
                           - result["cross_covariance"] - result["cross_covariance"].swapaxes(1, 2))
    np.testing.assert_allclose(result["shared_noise_comparison_covariance"], expected_comparison, rtol=1e-12, atol=1e-15)
    assert np.linalg.eigvalsh(result["shared_noise_comparison_covariance"][0]).min() >= -1e-12
    bound = np.sqrt(np.diagonal(result["prediction_noise_covariance"], axis1=1, axis2=2)
                    * result["held_measurement_variance"])
    assert np.all(abs(result["cross_diagonal"]) <= bound + 1e-14)
    if alpha == 1.:
        np.testing.assert_array_equal(result["cross_covariance"], 0.)
    else:
        assert np.max(abs(result["cross_covariance"])) > 1e-12


@pytest.mark.parametrize("policy", ["seed_cv", "seed_cv_quadratic"])
def test_seed_cv_loo_excludes_every_held_response_channel_before_alpha_selection(synthetic, policy):
    held = 4
    artifact = SimpleNamespace(model=EnvironmentBiasModel(**_configuration(noise_shrinkage=policy)))
    clean = run_loo(artifact, synthetic, test_idx=[held], logger=lambda *_: None)
    poisoned = deepcopy(synthetic)
    poisoned.Y[held] += 1e4
    poisoned.Yerr[held] *= 1000
    poisoned.Ycov[held] *= 1000 ** 2
    poisoned.noise_factors[held] *= 1000
    poisoned.auxiliary_samples[held] = np.random.default_rng(83).normal(size=(5, N_MASS, 5)) * 1e6
    changed = run_loo(artifact, poisoned, test_idx=[held], logger=lambda *_: None)
    for key in ("prediction", "variance", "raw_prediction", "renormalization_shift"):
        np.testing.assert_array_equal(clean[key], changed[key])
    before, after = clean["folds"][0], changed["folds"][0]
    assert before["noise_shrinkage"] == after["noise_shrinkage"]
    assert (0 if policy == "seed_cv_quadratic" else .05) <= before["noise_shrinkage"] <= 1
    assert before["shrinkage_diagnostics"]
    assert before["held_imodel"] == synthetic.imodels[held]
    for group in before["groups"]:
        assert synthetic.imodels[held] not in group["training_imodels"]
    for result, bundle in ((clean, synthetic), (changed, poisoned)):
        diagnostic = result["shared_noise_diagnostic"]
        expected = (result["variance"][held] + bundle.Yerr[held] ** 2
                    - 2 * diagnostic["prediction_measurement_covariance_diagonal"][held])
        np.testing.assert_array_equal(diagnostic["comparison_variance"][held], expected)


class _AuxiliaryRecorder:
    def __init__(self, calls):
        self.calls = calls

    def fit(self, X, Y, Yerr, *, auxiliary_samples):
        self.calls.append((X.copy(), Y.copy(), Yerr.copy(), auxiliary_samples.copy()))
        self.value = Y.mean(axis=0)
        return self

    def predict(self, X, *, return_var=False):
        mean = np.tile(self.value, (len(X), 1))
        return (mean, np.ones_like(mean)) if return_var else mean


def test_core_loo_slices_auxiliary_rows_before_the_only_fold_fit(synthetic):
    calls = []
    held = 2
    keep = np.arange(len(synthetic.X)) != held
    loo_predict(lambda: _AuxiliaryRecorder(calls), synthetic.X, synthetic.Y, synthetic.Yerr,
                extra_fit_data={"auxiliary_samples": synthetic.auxiliary_samples},
                test_idx=[held], warm_start=False, response_blind=True, return_var=True,
                logger=lambda *_: None)
    assert len(calls) == 1
    for actual, complete in zip(calls[0], (synthetic.X, synthetic.Y, synthetic.Yerr, synthetic.auxiliary_samples)):
        np.testing.assert_array_equal(actual, complete[keep])


@pytest.mark.parametrize("case,error", [
    ("not_mapping", TypeError), ("wrong_rows", ValueError),
    ("reserved", ValueError), ("unsupported", TypeError),
])
def test_core_loo_rejects_invalid_auxiliary_channels_before_fitting(synthetic, case, error):
    calls = []
    values = {
        "not_mapping": [synthetic.auxiliary_samples],
        "wrong_rows": {"auxiliary_samples": synthetic.auxiliary_samples[:-1]},
        "reserved": {"Ycov": synthetic.Ycov},
        "unsupported": {"unknown_auxiliary": synthetic.auxiliary_samples},
    }[case]
    with pytest.raises(error):
        loo_predict(lambda: _AuxiliaryRecorder(calls), synthetic.X, synthetic.Y, synthetic.Yerr,
                    extra_fit_data=values, test_idx=[2], response_blind=True, logger=lambda *_: None)
    assert not calls
