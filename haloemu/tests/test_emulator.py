"""Fast, no-disk tests for the core GP/PCA emulators (moved from
emulator_b_eff/tests, imports updated to haloemu).

Synthetic data only — these never touch the halocat caches, so they run in a
few seconds. They check: GP recovery of a smooth function, exact PCA
round-trip for full-rank data, the LOO comparison harness, and
save/load fidelity of the deployable emulator.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from haloemu.core.emulator import (  # noqa: E402
    PCAGPEmulator, PerBinGPEmulator, SavedEmulator)
from haloemu.core.gp import GPRegressor  # noqa: E402


def _synth(n=40, d=4, nt=12, rank=3, noise=0.0, seed=0):
    """Low-rank-in-threshold-space smooth b(>M)-like data."""
    rng = np.random.RandomState(seed)
    X = rng.randn(n, d)
    t = np.linspace(0, 1, nt)
    basis = np.column_stack(
        [np.sin((k + 1) * np.pi * t) for k in range(rank)])      # (nt, rank)
    W = rng.randn(d, rank) * 0.5
    # keep Y strictly positive and away from 0 (like real b(>M) > 1), so
    # fractional-error metrics are well-behaved.
    Y = 2.5 + 0.25 * (X @ W) @ basis.T
    if noise:
        Y = Y + noise * rng.randn(n, nt)
    return X, Y, t


def test_gp_recovers_smooth_function():
    rng = np.random.RandomState(1)
    X = rng.uniform(-2, 2, size=(80, 3))
    f = lambda Z: np.sin(Z[:, 0]) + 0.5 * Z[:, 1] ** 2 - Z[:, 2]
    y = f(X)
    gp = GPRegressor(n_restarts=3).fit(X, y, np.zeros_like(y))
    Xt = rng.uniform(-1.5, 1.5, size=(20, 3))
    mean, var = gp.predict(Xt)
    ytrue = f(Xt)
    rms = np.sqrt(np.mean((mean - ytrue) ** 2))
    # relative skill: GP must explain most of the signal variance in a
    # sparsely-sampled 3D box (rms well below the target's own spread).
    assert rms < 0.5 * np.std(ytrue), (rms, np.std(ytrue))
    assert np.all(var > 0)


def test_gp_restart_ensemble_is_bounded_and_multidimensional():
    rng = np.random.RandomState(19)
    X = rng.normal(size=(18, 4))
    y = np.sin(X[:, 0]) + 0.2 * X[:, 1]
    gp = GPRegressor(n_restarts=4).fit(
        X, y, np.full(y.shape, 0.02))
    starts = gp.restart_initial_points_
    assert starts.shape == (4, 7)
    ell = starts[1:, 1:5]
    assert np.all(np.ptp(ell, axis=1) > 0.0)
    assert np.ptp(starts[:, 0]) > 0.0
    assert np.ptp(starts[:, 5]) > 0.0
    lower = np.array([b[0] for b in gp.optimizer_bounds_[:6]])
    upper = np.array([b[1] for b in gp.optimizer_bounds_[:6]])
    assert np.all(starts[:, :6] <= upper)
    assert np.all(starts[:, :6] >= lower)


def test_pca_roundtrip_exact_for_fullrank():
    # rank-3 data -> 3 components reconstruct the training set exactly
    X, Y, _ = _synth(rank=3, noise=0.0)
    emu = PCAGPEmulator(n_components=3, n_restarts=1).fit(X, Y)
    # the PCA basis (not the GP) must reconstruct training residuals exactly
    mu = Y.mean(axis=0)
    R = Y - mu
    recon = (R @ emu.components_.T) @ emu.components_
    assert np.allclose(recon, R, atol=1e-9)


def test_pca_picks_low_rank():
    X, Y, _ = _synth(rank=3, noise=0.0)
    emu = PCAGPEmulator(var_target=0.999, n_restarts=1).fit(X, Y)
    assert len(emu.gps_) == 3
    assert emu.var_explained_[-1] >= 0.999


def test_both_emulators_predict_shapes():
    X, Y, _ = _synth(noise=0.01)
    Yerr = np.full_like(Y, 0.01)
    for emu in (PerBinGPEmulator(n_restarts=1).fit(X, Y, Yerr),
                PCAGPEmulator(n_restarts=1).fit(X, Y, Yerr)):
        mean, var = emu.predict(X[:5], return_var=True)
        assert mean.shape == (5, Y.shape[1])
        assert var.shape == (5, Y.shape[1])
        assert np.all(np.isfinite(mean))


def test_loo_harness_runs():
    from haloemu.core.loo import loo_predict, metrics
    X, Y, _ = _synth(n=16, noise=0.005)
    Yerr = np.full_like(Y, 0.005)
    Xn = (X - X.mean(0)) / X.std(0)
    pred = loo_predict(lambda: PCAGPEmulator(n_restarts=1),
                       Xn, Y, Yerr, label="t", logger=lambda *_: None)
    m = metrics(pred, Y)
    assert pred.shape == Y.shape
    assert m["rms"] < 0.5
    assert m["rms_per_threshold"].shape == (Y.shape[1],)


def test_empirical_box_covariance_inflates_correlated_leading_mode():
    from haloemu.core.statistics import mean_sem_n
    rng = np.random.RandomState(23)
    n, d, nc, nb = 14, 2, 5, 5
    X = rng.normal(size=(n, d))
    pattern = np.linspace(0.8, 1.2, nc)
    Y = 2.0 + (0.3 * X[:, 0])[:, None] * pattern[None, :]
    eps = rng.normal(scale=0.04, size=(n, nb, 1))
    eps -= eps.mean(axis=1, keepdims=True)
    Ybox = Y[:, None, :] + eps * pattern[None, None, :]
    Ym, Yerr, _ = mean_sem_n(Ybox, axis=1)
    np.testing.assert_allclose(Ym, Y, atol=1.0e-14)
    model = PCAGPEmulator(
        n_components=1, n_restarts=1, kernel="expsquared").fit(
        X, Ym, Yerr, Ybox=Ybox)
    assert model.coeff_error_model_ == "empirical-across-box-covariance"
    ratio = model.coeff_error_covariance_ratio_[:, 0]
    assert np.median(ratio) > 3.0


def test_empirical_box_covariance_uses_columnwise_counts():
    from haloemu.core.statistics import mean_sem_n

    rng = np.random.RandomState(29)
    n, d, nc, nb = 12, 3, 4, 5
    X = rng.normal(size=(n, d))
    coord = np.linspace(0.7, 1.3, nc)
    signal = (
        2.0 + 0.2 * X[:, :1] * coord[None, :]
        + 0.1 * X[:, 1:2] * coord[None, :] ** 2
    )
    Ybox = signal[:, None, :] + rng.normal(scale=0.03, size=(n, nb, nc))
    Ybox[::2, 0, 0] = np.nan
    Ybox[1::2, 1, 1] = np.nan
    Ybox[:, 2, 2] = np.nan
    Y, Yerr, n_col = mean_sem_n(Ybox, axis=1)
    model = PCAGPEmulator(
        n_components=2, weighted=True, n_restarts=1
    ).fit(X, Y, Yerr, Ybox=Ybox)

    finite = np.isfinite(Ybox)
    safe = np.where(finite, Ybox, 0.0)
    box_mean = safe.sum(axis=1) / n_col
    influence_columns = np.where(
        finite,
        (Ybox - box_mean[:, None, :])
        / n_col[:, None, :],
        0.0,
    )
    psi = model.components_ * model.weights_[None, :]
    influence_coeff = influence_columns @ psi.T
    n_active = np.any(finite, axis=2).sum(axis=1)
    expected = (
        n_active[:, None] / (n_active[:, None] - 1.0)
        * np.sum(influence_coeff ** 2, axis=1)
    )
    actual = np.column_stack([gp._yerr ** 2 for gp in model.gps_])
    np.testing.assert_allclose(actual, expected, rtol=2.0e-14, atol=0.0)


def test_shared_statistics_tracks_each_column_and_rejects_zero_sem():
    from haloemu.core.statistics import mean_sem_n, require_positive_sem
    values = np.array([[[1.0, 10.0], [2.0, np.nan], [3.0, 14.0]]])
    mean, sem, n = mean_sem_n(values, axis=1)
    assert np.array_equal(n[0], [3, 2])
    np.testing.assert_allclose(mean[0], [2.0, 12.0])
    assert np.all(np.isfinite(sem))
    with pytest.raises(ValueError, match="strictly positive"):
        require_positive_sem([[0.0]], [[3]], name="synthetic")


def test_saved_emulator_roundtrip(tmp_path):
    X, Y, t = _synth(noise=0.01)
    Yerr = np.full_like(Y, 0.01)
    x_mean, x_std = X.mean(0), X.std(0)
    Xn = (X - x_mean) / x_std
    model = PCAGPEmulator(n_restarts=1).fit(Xn, Y, Yerr)
    # legacy `thresholds=` keyword must still work and land in `coord`
    saved = SavedEmulator(model, x_mean=x_mean, x_std=x_std, thresholds=t,
                          theta_keys=("a", "b", "c", "d"), meta={"k": 1})
    assert np.array_equal(saved.coord, t)
    assert np.array_equal(saved.thresholds, t)        # read-only alias
    assert saved.coord_name == "log10M"
    p = tmp_path / "emu.pkl"
    saved.save(str(p))
    reloaded = SavedEmulator.load(str(p))
    # predict from RAW theta; reload must match bit-for-bit
    a = saved.predict(X[:5])
    b = reloaded.predict(X[:5])
    assert np.max(np.abs(a - b)) == 0.0
    assert reloaded.theta_keys == ("a", "b", "c", "d")


def test_saved_emulator_migrates_legacy_pickle_state():
    """Pre-haloemu pickles stored `thresholds` in __dict__ — __setstate__
    must migrate them to the generic `coord` (+ default coord_name)."""
    t = np.linspace(12.6, 14.0, 8)
    legacy_state = {"model": None, "x_mean": np.zeros(4), "x_std": np.ones(4),
                    "thresholds": t, "theta_keys": ("Omega_m", "h", "n_s", "S_8"),
                    "meta": {"redshift": 0.25}}
    emu = object.__new__(SavedEmulator)
    emu.__setstate__(legacy_state)
    assert np.array_equal(emu.coord, t)
    assert np.array_equal(emu.thresholds, t)
    assert emu.coord_name == "log10M"


def test_peak_emulator_arbitrary_theta(tmp_path):
    pytest.importorskip("colossus")
    from haloemu.properties.bias_cumulative.peak_emulator import (
        PeakHeightEmulator)
    thr = np.linspace(12.6, 14.0, 8)
    # baseline-only b_univ(ν) = 0.8 ln ν + 1.0 ; no residual GP
    emu = PeakHeightEmulator(
        coef=np.array([0.8, 1.0]), inner=None, x_mean=np.zeros(4),
        x_std=np.ones(4), thresholds=thr,
        theta_keys=("Omega_m", "h", "n_s", "S_8"), redshift=0.25, meta={})
    # arbitrary cosmology, not any design model
    b = emu.predict([0.305, 0.68, 0.96, 0.81])
    assert b.shape == (1, 8)
    assert np.all(np.isfinite(b))
    assert np.all(np.diff(b[0]) >= -1e-9)            # b(>M) increases with mass
    # vectorized
    B = emu.predict([[0.30, 0.67, 0.96, 0.80], [0.34, 0.70, 0.97, 0.78]])
    assert B.shape == (2, 8)
    # save / load roundtrip (same θ as `b`)
    p = tmp_path / "peak.pkl"
    emu.save(str(p))
    b_reload = PeakHeightEmulator.load(str(p)).predict([0.305, 0.68, 0.96, 0.81])
    assert np.allclose(b_reload, b, rtol=0, atol=1e-9)


def test_guarded_mass_continuation_is_continuous_monotone_and_bounded():
    pytest.importorskip("colossus")
    from haloemu.properties.bias_cumulative.peak_emulator import (
        PeakHeightEmulator)
    thr = np.linspace(12.6, 14.0, 10)
    emu = PeakHeightEmulator(
        coef=np.array([2.5, 1.3]), inner=None, x_mean=np.zeros(4),
        x_std=np.ones(4), thresholds=thr,
        theta_keys=("Omega_m", "h", "n_s", "S_8"), redshift=0.25, meta={})
    theta = [0.31, 0.677, 0.967, 0.83]
    b_cap = emu.predict(theta)[0][-1]
    # continuity: guarded continuation matches the emulator at the cap
    assert abs(emu.predict_mass(theta, [14.0])[0] - b_cap) < 1e-6
    # in-range targets reproduce the emulator at the trained thresholds
    assert np.allclose(emu.predict_mass(theta, thr), emu.predict(theta)[0],
                       atol=1e-6)
    # high-mass targets remain finite, positive, and monotone through the
    # explicitly validated public ceiling.
    high_mass = np.linspace(14.0, 15.0, 41)
    bhi = emu.predict_mass(theta, high_mass)
    assert bhi.shape == high_mass.shape
    assert np.all(np.isfinite(bhi)) and np.all(bhi > 0.0)
    assert np.all(np.diff(bhi) >= -1.0e-10)
    # The narrow lower consumer margin is finite and monotone; both sides
    # refuse to imply support beyond their explicit validation limits.
    lower = emu.predict_mass(theta, [12.5, 12.55])
    assert np.all(np.isfinite(lower)) and 0.0 < lower[0] <= lower[1]
    with pytest.raises(ValueError, match="limited to log10M>=12.5"):
        emu.predict_mass(theta, [12.49])
    with pytest.raises(ValueError, match="limited to log10M<=15"):
        emu.predict_mass(theta, [15.01])
    # multiple cosmologies use the same mass grid and preserve row ordering
    theta_batch = np.array([
        theta,
        [0.29, 0.69, 0.955, 0.79],
    ])
    bbatch = emu.predict_mass(theta_batch, [14.0, 14.5, 15.0])
    assert bbatch.shape == (2, 3)
    assert np.allclose(bbatch[0],
                       emu.predict_mass(theta_batch[0], [14.0, 14.5, 15.0]))
    assert np.all(np.isfinite(bbatch))
    # Preserve the historical one-row-matrix return shape.
    assert emu.predict_mass(theta_batch[:1], [14.0, 14.5]).shape == (2,)
    # extrapolate=False clamps to the cap value instead of extending
    assert abs(emu.predict_mass(theta, [15.0], extrapolate=False)[0]
               - b_cap) < 1e-6
    bbatch_clamped = emu.predict_mass(
        theta_batch, [14.0, 15.0], extrapolate=False)
    assert bbatch_clamped.shape == (2, 2)
    assert np.allclose(bbatch_clamped[:, 0], bbatch_clamped[:, 1])


@pytest.mark.parametrize("transform", ["none", "log", "arcsinh", "sqrt"])
def test_predict_cov_diagonal_matches_predict_var(transform):
    """``predict_cov``'s diagonal must equal ``predict(return_var=True)``.

    Regression: the delta-method map in ``predict_cov`` had no ``sqrt``
    branch, so a sqrt-transformed emulator returned its covariance in
    working space — a factor ~10 below the variance it reported.
    """
    X, Y, _ = _synth(n=24, d=3, nt=6, rank=2, noise=0.01, seed=7)
    Xn = (X - X.mean(0)) / X.std(0)
    model = PCAGPEmulator(transform=transform, n_components=2,
                          n_restarts=1).fit(Xn, Y, 0.01 * np.abs(Y))
    _, var = model.predict(Xn[:2], return_var=True)
    cov = model.predict_cov(Xn[:2])
    for i in range(2):
        np.testing.assert_allclose(np.diag(cov[i]), var[i], rtol=1e-10)


def test_unknown_transform_is_rejected():
    with pytest.raises(ValueError, match="unknown transform"):
        PCAGPEmulator(transform="cuberoot")


@pytest.mark.parametrize("transform", ["log", "sqrt"])
def test_positive_only_transform_reports_the_offending_entry(transform):
    """A non-positive target must fail by name, not as an SVD failure or a
    lone NaN column three layers downstream."""
    X, Y, _ = _synth(n=16, d=3, nt=5, rank=2, seed=3)
    Y[4, 2] = -0.5
    Xn = (X - X.mean(0)) / X.std(0)
    for cls in (PCAGPEmulator, PerBinGPEmulator):
        with pytest.raises(ValueError, match=r"strictly positive") as exc:
            cls(transform=transform, n_restarts=1).fit(Xn, Y, 0.01 * np.abs(Y))
        assert "(4, 2)" in str(exc.value)


def test_pktable_sigma_is_gr_only():
    """The PkTable sigma(M) route grows with the flat-LCDM D(z), so it must
    refuse f(R) rather than return a wrong sigma."""
    from haloemu.properties.bias_cumulative import peak_height as ph
    for fn, args in ((ph.sigma_of_M, (1e14, "fRn1", 0, 0.25)),
                     (ph.nu_of_logM, (14.0, "fRn1", 0, 0.25)),
                     (ph.nu_matrix, ("fRn1", 0.25, [1], [14.0]))):
        with pytest.raises(ValueError, match="GR-only"):
            fn(*args)


def test_gp_flags_a_fit_where_every_restart_diverged():
    rng = np.random.RandomState(11)
    X = rng.randn(12, 2)
    good = GPRegressor(n_restarts=2).fit(X, rng.randn(12), np.full(12, 0.1))
    assert good.converged_ is True
    bad = GPRegressor(n_restarts=2)
    with pytest.warns(RuntimeWarning, match="restarts diverged"):
        bad.fit(X, np.full(12, np.nan), np.full(12, 0.1))
    assert bad.converged_ is False
    assert bad.n_diverged_restarts_ == 2


def test_loo_warm_starts_folds_from_full_fit_and_subsets_boxes():
    from haloemu.core.loo import loo_predict

    class Recorder:
        instances = []

        def __init__(self):
            self.instances.append(self)

        def fit(self, X, Y, Yerr, *, warm_start=None, Ybox=None):
            self.warm_start = warm_start
            self.box_shape = None if Ybox is None else Ybox.shape
            self.mean = np.mean(Y, axis=0)
            return self

        def predict(self, X):
            return np.broadcast_to(self.mean, (len(X), self.mean.size))

    Recorder.instances = []
    X = np.arange(10.0).reshape(5, 2)
    Y = np.arange(15.0).reshape(5, 3)
    Yerr = np.ones_like(Y)
    Ybox = np.broadcast_to(Y[:, None, :], (5, 4, 3)).copy()
    loo_predict(Recorder, X, Y, Yerr, test_idx=[0, 2], Ybox=Ybox,
                logger=lambda *_: None)
    assert len(Recorder.instances) == 3
    full = Recorder.instances[0]
    assert full.warm_start is None and full.box_shape == (5, 4, 3)
    assert all(item.warm_start is full for item in Recorder.instances[1:])
    assert all(item.box_shape == (4, 4, 3)
               for item in Recorder.instances[1:])


def test_modified_gravity_bias_reach_ends_at_trained_edge():
    pytest.importorskip("colossus")
    from haloemu.properties.bias_cumulative.peak_emulator import (
        PeakHeightEmulator)
    thresholds = np.linspace(12.6, 14.0, 10)
    emu = PeakHeightEmulator(
        coef=np.array([2.5, 1.3]), inner=None,
        x_mean=np.zeros(5), x_std=np.ones(5), thresholds=thresholds,
        theta_keys=("Omega_m", "h", "n_s", "S_8", "logf_R0"),
        redshift=0.25, meta={"gravity": "fRn1"})
    theta = [0.31, 0.677, 0.967, 0.83, -5.0]
    assert np.isfinite(emu.predict_mass(theta, [thresholds[-1]])).all()
    for extrapolate in (True, False):
        with pytest.raises(ValueError, match="for this gravity"):
            emu.predict_mass(
                theta, [thresholds[-1] + 0.01], extrapolate=extrapolate)


def test_colossus_context_is_full_precision_thread_safe_and_restoring():
    pytest.importorskip("colossus")
    from concurrent.futures import ThreadPoolExecutor
    from colossus.cosmology import cosmology
    from haloemu.properties.bias_cumulative.peak_height import (
        colossus_cosmology, nu_logM_theta)

    try:
        prior = cosmology.getCurrent()
    except Exception:
        prior = None
    params = {"flat": True, "H0": 67.7, "Om0": 0.31, "Ob0": 0.049,
              "sigma8": 0.81, "ns": 0.967}
    sentinel = cosmology.setCosmology("haloemu_test_sentinel", params)
    theta = {"Omega_m": 0.31, "h": 0.677, "n_s": 0.967, "S_8": 0.83}
    theta_near = dict(theta)
    theta_near["Omega_m"] = np.nextafter(theta["Omega_m"], np.inf)
    try:
        with colossus_cosmology(theta) as first:
            first_name = first.name
            assert cosmology.getCurrent() is first
        assert cosmology.getCurrent() is sentinel
        with colossus_cosmology(theta_near) as second:
            second_name = second.name
        assert first_name != second_name
        assert cosmology.getCurrent() is sentinel
        mass = np.array([12.8, 13.5, 14.0])
        expected = [nu_logM_theta(mass, item, 0.25)
                    for item in (theta, theta_near)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            got = list(pool.map(
                lambda item: nu_logM_theta(mass, item, 0.25),
                (theta, theta_near)))
        np.testing.assert_array_equal(got[0], expected[0])
        np.testing.assert_array_equal(got[1], expected[1])
        assert cosmology.getCurrent() is sentinel
    finally:
        cosmology.setCurrent(prior)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
