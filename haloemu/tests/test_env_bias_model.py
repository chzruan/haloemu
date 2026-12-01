"""Scientific invariants of environment fits, fold isolation and composition."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from haloemu.core.bundle import TrainingBundle
from haloemu.core.loo import loo_predict
from haloemu.core.theta import standardize
from haloemu.properties.env_bias import model as module
from haloemu.properties.env_bias.composition import composition_comparison, mass_bin_bias
from haloemu.properties.env_bias.data import (
    DATA_CONTRACT, E1_ZERO_CROSSING_BIN, FRN1_THETA_KEYS, N_MASS, N_REQUIRED_MASS,
    N_TARGETS, THETA_KEYS,
)
from haloemu.properties.env_bias.model import (
    EnvironmentBiasArtifact, EnvironmentBiasModel, StaleArtifactError, build_emulator,
    renormalize,
)

TOP = N_TARGETS - 4


def contract_meta(gravity="LCDM", **extra):
    return {"support_notes": [], "data_contract": deepcopy(DATA_CONTRACT),
            "mass_bin_count": N_MASS, "gravity": gravity, **extra}
from haloemu.properties.env_bias.validation import run_loo, per_target_metrics


def bundle(n=10, gravity="LCDM"):
    keys = THETA_KEYS if gravity == "LCDM" else FRN1_THETA_KEYS
    rng = np.random.default_rng(726)
    X = rng.uniform(-1, 1, (n, len(keys)))
    Xn, mu, std = standardize(X, keys)
    # Signed E1, positive E2/E3/E4; an exact fixed-fraction sum rule.
    pattern = np.tile([-1.5, -0.5, 0.2, 1.8], N_MASS)
    Y = 1 + (1 + .1 * X[:, :1]) * pattern
    E = np.full_like(Y, .05)
    Y[2, -4:], E[2, -4:] = np.nan, np.nan
    return TrainingBundle(X, Xn, mu, std, Y, E, np.arange(N_TARGETS), keys,
                          np.arange(1, n + 1),
                          contract_meta(gravity, anchor={"X": np.zeros((1, len(keys)))}))


class RecordingEngine:
    def __init__(self, **hyper):
        self.hyper = hyper

    def fit(self, X, Y, Yerr):
        self.X, self.Y, self.E = X.copy(), Y.copy(), Yerr.copy()
        self.gps_ = [SimpleNamespace(converged_=True, jitter_floor=1e-6,
                                    params_={"log_jitter": np.log(1e-8)})]
        return self

    def predict(self, X, **kw):
        mean = np.tile(self.Y.mean(axis=0), (len(X), 1))
        var = np.tile(np.mean(self.E ** 2, axis=0) / len(self.Y), (len(X), 1))
        return (mean, var) if kw.get("return_var") else mean

    def predict_cov(self, X):
        _, var = self.predict(X, return_var=True)
        return np.stack([np.diag(v) for v in var])


@pytest.fixture
def recording(monkeypatch):
    monkeypatch.setattr(module, "PerBinGPEmulator", RecordingEngine)
    monkeypatch.setattr(module, "PCAGPEmulator", RecordingEngine)


def test_normalization_jacobian_covariance_and_signed_zero_targets():
    rng = np.random.default_rng(195)
    raw = np.tile([-0.3, 0.0, 1.4, 3.1], (2, N_MASS))
    raw[1] *= 1.02
    a = rng.normal(size=(N_TARGETS, N_TARGETS))
    cov = np.tile((a @ a.T)[None] * 1e-4, (2, 1, 1))
    mean, mapped = renormalize(raw, cov)
    np.testing.assert_allclose(mean.reshape(2, N_MASS, 4).mean(axis=2), 1, atol=1e-15)
    assert mean[0, 0] < 0 and mean[0, 1] == 0
    jac = np.empty((N_TARGETS, N_TARGETS))
    for j in range(N_TARGETS):
        step = np.zeros((1, N_TARGETS))
        step[0, j] = 1e-6
        plus = renormalize(raw[:1] + step, cov[:1])[0][0]
        minus = renormalize(raw[:1] - step, cov[:1])[0][0]
        jac[:, j] = (plus - minus) / 2e-6
    np.testing.assert_allclose(mapped[0], jac @ cov[0] @ jac.T, atol=2e-11)
    for m in range(N_MASS):
        block = mapped[:, 4*m:4*m+4, 4*m:4*m+4]
        np.testing.assert_allclose(block.sum(axis=2), 0, atol=1e-16)
        assert all(np.linalg.matrix_rank(c) <= 3 for c in block)
    assert np.linalg.eigvalsh(mapped[0]).min() > -1e-15
    with pytest.raises(ValueError, match="quartile mean"):
        renormalize(np.zeros((1, N_TARGETS)), cov[:1])
    with pytest.raises(ValueError, match=f"shape \\(n, {N_TARGETS}\\)"):
        renormalize(np.ones((1, 36)), np.zeros((1, 36, 36)))


@pytest.mark.parametrize("variant", module.VARIANTS)
def test_exact_training_rows_noise_once_and_no_anchor(recording, variant):
    b = bundle()
    a = build_emulator(b, variant=variant)
    assert a.model.n_restarts == 10
    for group in a.model.groups_:
        rows, cols = group["rows"], group["columns"]
        eng = group["engine"]
        np.testing.assert_array_equal(eng.Y, b.Y[np.ix_(rows, cols)])
        np.testing.assert_array_equal(eng.E, b.Yerr[np.ix_(rows, cols)])
        np.testing.assert_allclose(eng.X.mean(axis=0), 0, atol=1e-15)
        np.testing.assert_array_equal(group["x_mean"], b.X[rows].mean(axis=0))
        assert (2 not in rows) == bool(np.any(cols >= TOP))
        assert eng.hyper["kernel"] == "expsquared"
        assert eng.hyper["mean"] == "constant"
        assert eng.hyper["transform"] == "none"
    poisoned = deepcopy(b)
    poisoned.meta["anchor"]["X"][:] = 1e8
    other = build_emulator(poisoned, variant=variant)
    np.testing.assert_array_equal(a.predict(b.X), other.predict(b.X))
    bad = deepcopy(b)
    bad.imodels[0] = 0
    with pytest.raises(ValueError, match="anchors cannot enter"):
        build_emulator(bad)
    with pytest.raises(ValueError, match="design box"):
        a.predict(np.full(4, 100))


@pytest.mark.parametrize("variant", module.VARIANTS)
def test_loo_held_response_error_and_theta_scaling_are_isolated(recording, variant):
    b = bundle()
    a = build_emulator(b, variant=variant)
    clean = run_loo(a, b, test_idx=[4], logger=lambda *_: None)
    poisoned = deepcopy(b)
    poisoned.Y[4] *= 1e6
    poisoned.Yerr[4] *= 1e6
    changed = run_loo(a, poisoned, test_idx=[4], logger=lambda *_: None)
    np.testing.assert_array_equal(clean["prediction"], changed["prediction"])
    np.testing.assert_array_equal(clean["variance"], changed["variance"])
    poisoned.X[4] *= 1e6
    shifted = run_loo(a, poisoned, test_idx=[4], logger=lambda *_: None)
    for before, after in zip(clean["folds"][0]["groups"], shifted["folds"][0]["groups"]):
        assert 5 not in before["training_imodels"]
        np.testing.assert_array_equal(before["x_mean"], after["x_mean"])
        np.testing.assert_array_equal(before["x_std"], after["x_std"])


@pytest.mark.parametrize("variant", module.VARIANTS)
def test_real_suite_engine_variance_and_persistence(tmp_path, variant):
    b = bundle()
    a = build_emulator(b, variant=variant, n_restarts=1)
    pred, variance = a.predict(b.X[:1], return_var=True)
    cov = a.predict_cov(b.X[:1])
    np.testing.assert_allclose(variance, np.diagonal(cov, axis1=1, axis2=2), atol=1e-15)
    np.testing.assert_allclose(pred.reshape(1, N_MASS, 4).mean(axis=2), 1)
    assert pred[0, 0] < 0
    assert np.isfinite(variance).all()
    path = tmp_path / "artifact.pkl"
    a.save(path)
    restored = EnvironmentBiasArtifact.load(path)
    np.testing.assert_array_equal(pred, restored.predict(b.X[:1]))


def test_core_loo_variance_is_from_same_fold_and_unscored_rows_stay_nan():
    b = bundle()
    calls = []
    p, v = loo_predict(lambda: RecordingEngine(), b.X, b.Y[:, :4], b.Yerr[:, :4],
                       test_idx=[1], return_var=True, response_blind=True,
                       fold_callback=lambda i, e: calls.append((i, e)), logger=lambda *_: None)
    assert len(calls) == 1 and calls[0][0] == 1
    assert np.isnan(p[0]).all() and np.isnan(v[0]).all()
    expected, expected_var = calls[0][1].predict(b.X[1:2], return_var=True)
    np.testing.assert_array_equal(p[1], expected[0])
    np.testing.assert_array_equal(v[1], expected_var[0])


def test_absolute_metrics_remain_finite_at_zero_and_include_constant_baseline():
    Y = np.tile(np.linspace(-.02, .02, 8)[:, None], (1, N_TARGETS))
    Y[3] = 0
    E = np.full_like(Y, .01)
    rows, z = per_target_metrics(Y + .01, E ** 2, Y, E)
    assert all(np.isclose(r["loo_rmse"], .01) for r in rows)
    assert all(np.isclose(r["rms_z"], 1/np.sqrt(2)) for r in rows)
    assert np.isfinite(z).all()
    assert rows[0]["constant_baseline_rmse"] > .01
    assert not rows[-1]["required"]


def test_composition_uses_public_mass_route_and_propagates_correlated_bias():
    grid = np.linspace(12.5, 14.7, 23)
    bias = SimpleNamespace(theta_keys=THETA_KEYS, thresholds=grid,
                           meta={"redshift": .25},
                           predict=lambda _: (1 + .2 * (grid - 12))[None],
                           predict_cov=lambda _: np.full((1, len(grid), len(grid)), .0025))
    hmf = SimpleNamespace(coord=grid, predict=lambda _: np.exp(-(grid - 12.5))[None])
    calls = []

    class Registry:
        def load(self, prop, *args):
            return {"b_cum": bias, "hmf": hmf}[prop]

        def entry(self, prop, *args):
            return {"sha256": prop + "-test-pin"}

        def predict_mass(self, prop, gravity, z, theta, masses, **kw):
            calls.append((prop, masses.copy()))
            return 1 + .2 * (masses - 12)

    result = mass_bin_bias(Registry(), np.array([.3, .7, .96, .8]))
    assert calls[0][0] == "b_cum" and len(calls) == 1
    assert result["supported"].tolist() == [True] * (N_MASS - 1) + [False]
    assert np.isnan(result["mean"][-1])
    # A common additive bias uncertainty survives a number-weighted average.
    np.testing.assert_allclose(result["covariance"][:N_MASS - 1, :N_MASS - 1], .0025, atol=1e-11)
    rho = np.tile([-0.5, .5, 1.2, 2.8], (N_MASS, 1))
    anchor = {"b_q": rho * 2, "b_q_err": np.full((N_MASS, 4), .02)}
    compared = composition_comparison(rho, np.full((N_MASS, 4), .01), anchor, result)
    expected_var = result["mean"][:, None] ** 2 * .01 + rho ** 2 * result["variance"][:, None]
    np.testing.assert_allclose(compared["variance"], expected_var)
    # E1 crosses zero near log10M=13.4: bin 4 of the 0.2-dex grid.
    assert E1_ZERO_CROSSING_BIN == 4
    assert np.isnan(compared["fractional_residual"][E1_ZERO_CROSSING_BIN, 0])
    assert np.isfinite(compared["fractional_residual"][3, 0])


def test_constant_mean_uncertainty_recovers_weighted_mean_noise_limit():
    from haloemu.core.gp import GPRegressor
    from haloemu.properties.env_bias.uncertainty import constant_mean_state, constant_mean_correction
    gp = GPRegressor(kernel="expsquared", mean="constant")
    gp.params_ = {"log_amp": np.log(1e-12), "log_ell": np.zeros(4),
                  "log_jitter": np.log(1e-12), "mean0": 0.0}
    gp._X = np.arange(16).reshape(4, 4) / 10
    gp._y, gp._yerr = np.array([1., 1.2, .7, 1.1]), np.array([.1, .2, .3, .4])
    gp.jitter_floor = 0
    state = constant_mean_state(gp)
    shift, variance = constant_mean_correction(gp, state, np.zeros((2, 4)))
    weight = 1 / gp._yerr ** 2
    np.testing.assert_allclose(shift, weight @ gp._y / weight.sum())
    np.testing.assert_allclose(variance, 1 / weight.sum())


def test_constant_mean_marginalization_matches_gaussian_prior_limit():
    from haloemu.core.gp import GPRegressor
    from haloemu.properties.env_bias.uncertainty import constant_mean_state, constant_mean_correction
    gp = GPRegressor(kernel="expsquared", mean="constant")
    gp.params_ = {"log_amp": np.log(.7), "log_ell": np.log([.6]),
                  "log_jitter": np.log(.03), "mean0": .4}
    gp._X = np.array([[-1.], [-.2], [.3], [1.]])
    gp._y, gp._yerr = np.array([1., 1.2, .7, 1.1]), np.array([.1, .2, .3, .4])
    query = np.array([[-1.4], [.15]])
    shift, variance = constant_mean_correction(gp, constant_mean_state(gp), query)
    mean, latent_var = gp.predict(query)
    kernel = lambda x, y: .7**2 * np.exp(-.5 * ((x[:, None, 0] - y[None, :, 0])/.6)**2)
    prior = 1e5
    train = kernel(gp._X, gp._X) + prior
    train[np.diag_indices(4)] += gp._yerr**2 + .03**2 + gp.jitter_floor**2
    cross = kernel(query, gp._X) + prior
    expected_mean = cross @ np.linalg.solve(train, gp._y)
    expected_var = .7**2 + prior - np.einsum("ij,ji->i", cross, np.linalg.solve(train, cross.T))
    np.testing.assert_allclose(mean + shift, expected_mean, atol=2e-6)
    np.testing.assert_allclose(latent_var + variance, expected_var, atol=2e-6)


def test_truncation_subtracts_noise_and_keeps_only_sample_mean_noise():
    from haloemu.properties.env_bias.uncertainty import truncation_uncertainty
    engine = SimpleNamespace(weights_=np.ones(2), components_=np.array([[1., 0.]]))
    Y = np.array([[-1., -1.5], [-.3, -.5], [.3, .5], [1., 1.5]])
    E = np.full_like(Y, .1)
    cov, detail = truncation_uncertainty(engine, Y, E)
    np.testing.assert_allclose(cov, np.diag([0, Y[:, 1].var(ddof=1) - .01 + .01/4]))
    Y[:, 1] = 0
    cov, detail = truncation_uncertainty(engine, Y, E)
    np.testing.assert_allclose(detail["discarded_signal_covariance"], 0)
    np.testing.assert_allclose(cov, np.diag([0, .01/4]))


@pytest.mark.parametrize("weighted", [True, False])
def test_repaired_pca_retains_covariance_and_fold_configuration(weighted):
    b = bundle()
    a = build_emulator(b, variant="regional_pca", n_restarts=1,
                      reconstruction_noise=1.0, pca_weighted=weighted,
                      mean_truncation_uncertainty=True)
    # Missing high-mass cells cannot discard a valid low-mass cosmology.
    assert len(a.model.groups_[0]["rows"]) == len(b.X)
    mean, variance = a.predict(b.X[:1], return_var=True)
    covariance = a.predict_cov(b.X[:1])
    np.testing.assert_allclose(variance, np.diagonal(covariance, axis1=1, axis2=2))
    np.testing.assert_allclose(mean.reshape(1, N_MASS, 4).mean(2), 1)
    loo = run_loo(a, b, test_idx=[4], logger=lambda *_: None)
    # One PCA over the required bins (log10M<14) plus one group per upper bin.
    assert len(loo["folds"][0]["groups"]) == 1 + N_MASS - N_REQUIRED_MASS == 5
    assert a.model.groups_[0]["columns"].tolist() == list(range(4 * N_REQUIRED_MASS))
    for group in loo["folds"][0]["groups"]:
        assert "uncertainty_diagnostics" in group
        assert 5 not in group["training_imodels"]
    # The adapter must forward both switches into the held-out fold.
    expected = EnvironmentBiasModel(variant="regional_pca", n_restarts=1,
        reconstruction_noise=1.0, pca_weighted=weighted, mean_truncation_uncertainty=True)
    keep = np.arange(len(b.X)) != 4
    expected.fit(b.X[keep], b.Y[keep], b.Yerr[keep])
    em, ev = expected.predict(b.X[4:5], return_var=True)
    np.testing.assert_array_equal(loo["prediction"][4], em[0])
    np.testing.assert_array_equal(loo["variance"][4], ev[0])


def test_frn1_bundle_uses_five_theta_keys(recording):
    b = bundle(gravity="fRn1")
    a = build_emulator(b, variant="mass_pca")
    assert a.theta_keys == FRN1_THETA_KEYS and a.model.theta_keys == FRN1_THETA_KEYS
    assert a.predict(b.X[:2]).shape == (2, N_TARGETS)
    wrong = deepcopy(b)
    wrong.meta["gravity"] = "LCDM"
    with pytest.raises(ValueError, match="theta order"):
        build_emulator(wrong)


def test_superseded_bundles_and_artifacts_fail_with_a_clear_message(recording, tmp_path):
    old = bundle()
    old.meta.pop("data_contract")
    with pytest.raises(StaleArtifactError, match="build requires"):
        build_emulator(old)
    a = build_emulator(bundle(), variant="mass_pca")
    path = tmp_path / "current.pkl"
    a.save(path)
    assert EnvironmentBiasArtifact.load(path).predict(bundle().X[:1]).shape == (1, N_TARGETS)
    # A pre-2026-10-03 artifact: nine-bin meta, no contract, 36 fitted targets.
    stale = deepcopy(a)
    stale.meta.pop("data_contract")
    stale.meta["mass_bin_count"] = 9
    stale.save(tmp_path / "stale.pkl")
    with pytest.raises(StaleArtifactError, match="pre-2026-10-03.*superseded raw"):
        EnvironmentBiasArtifact.load(tmp_path / "stale.pkl")
    inspected = EnvironmentBiasArtifact.load(tmp_path / "stale.pkl", allow_stale=True)
    assert inspected.meta["mass_bin_count"] == 9
    with pytest.raises(StaleArtifactError, match="retrain"):
        inspected.predict(bundle().X[:1])
    from haloemu.properties.env_bias.validation import validate
    with pytest.raises(StaleArtifactError):
        validate(inspected, bundle(), loo={}, mass_bias={})
    nine_bin = deepcopy(a.model)
    nine_bin.groups_ = [g for g in nine_bin.groups_ if g["columns"].max() < 36]
    with pytest.raises(StaleArtifactError, match="fitted to 36 targets"):
        nine_bin.predict_raw(bundle().X[:1])


def test_released_artifacts_carry_their_development_verdicts():
    """The released emulators (2026-10-07) record a passed development under
    specification v4 and the status of their independent evidence."""
    from haloemu.registry import Registry

    reg = Registry()
    if reg.entry("env_bias_ratio", "LCDM", 0.25) is None:
        pytest.skip("env_bias_ratio is not registered in this checkout")
    for gravity in ("LCDM", "fRn1"):
        art = reg.load("env_bias_ratio", gravity, 0.25)
        acceptance = art.meta["acceptance"]
        assert acceptance["spec_file"] == "env_bias_acceptance_v4.json"
        assert acceptance["development"]["passed"] is True
        assert art.meta["release"]["independent_status"] in ("spent recheck, not evidence",
                                                             "read once: F6 pass, F5 fail")
