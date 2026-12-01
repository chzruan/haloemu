"""MGBoostEmulator: composition semantics + the registered fRn1 artifacts."""

from __future__ import annotations

import os

import numpy as np
import pytest

from haloemu.core.emulator import PCAGPEmulator, SavedEmulator
from haloemu.properties.boost import MGBoostEmulator
from haloemu.properties.xi_mm import XiMMEmulator

ON_COSMA = os.path.isdir("<data>/degrace_pilot")


def _fit_inner(X5, T):
    Xn = (X5 - X5.mean(0)) / X5.std(0)
    model = PCAGPEmulator(n_components=2, n_restarts=1,
                          log_transform=False).fit(
        Xn, T, np.full_like(T, 1e-4))
    return model, X5.mean(0), X5.std(0)


def _base_artifact(coord):
    rng = np.random.RandomState(1)
    X = rng.uniform(0.2, 0.9, size=(24, 4))
    Y = (1.0 + X[:, :1]) @ np.ones((1, coord.size)) + coord[None, :] * 0.1
    model = PCAGPEmulator(n_components=2, n_restarts=1).fit(
        (X - X.mean(0)) / X.std(0), Y, np.full_like(Y, 1e-3))
    return SavedEmulator(model, x_mean=X.mean(0), x_std=X.std(0),
                         coord=coord,
                         theta_keys=("Omega_m", "h", "n_s", "S_8"),
                         meta={})


@pytest.mark.parametrize("mode", ["ratio", "additive"])
def test_boost_composition(mode):
    coord = np.linspace(1.0, 2.0, 5)
    base = _base_artifact(coord)
    rng = np.random.RandomState(2)
    X5 = np.column_stack([rng.uniform(0.2, 0.9, size=(24, 4)),
                          rng.uniform(-7, -4, size=24)])
    T = (np.full((24, 5), 1.1) if mode == "ratio"
         else np.full((24, 5), 0.02)) + 0.01 * X5[:, -1:][..., None][:, 0]
    model, mu, sd = _fit_inner(X5, T)
    emu = MGBoostEmulator(
        model, base_artifact=base, base_theta_keys=base.theta_keys,
        base_cols=np.arange(coord.size), mode=mode,
        x_mean=mu, x_std=sd, coord=coord, coord_name="r",
        theta_keys=("Omega_m", "h", "n_s", "S_8", "logf_R0"), meta={})

    th = X5[3]
    boost = model.predict(((th - mu) / sd)[None])[0]
    base_pred = np.asarray(base.predict(th[:4][None]))[0]
    got = emu.predict(th)[0]
    want = boost * base_pred if mode == "ratio" else base_pred + boost
    np.testing.assert_allclose(got, want, rtol=1e-10)

    # variance composition: scaled by base^2 for ratio, unchanged additive
    m, v = emu.predict(th, return_var=True)
    _, v_in = model.predict(((th - mu) / sd)[None], return_var=True)
    np.testing.assert_allclose(
        v, v_in * base_pred ** 2 if mode == "ratio" else v_in, rtol=1e-10)

    # covariance composition: outer(base, base) scaling for ratio
    cov = emu.predict_cov(th)
    cov_in = model.predict_cov(((th - mu) / sd)[None])
    want_cov = (cov_in * base_pred[None, :, None] * base_pred[None, None, :]
                if mode == "ratio" else cov_in)
    np.testing.assert_allclose(cov, want_cov, rtol=1e-10)


def test_boost_base_cols_subset():
    coord = np.linspace(1.0, 2.0, 5)
    base = _base_artifact(coord)
    rng = np.random.RandomState(3)
    X5 = np.column_stack([rng.uniform(0.2, 0.9, size=(24, 4)),
                          rng.uniform(-7, -4, size=24)])
    sub = np.array([0, 2, 4])
    T = np.full((24, sub.size), 1.05)
    model, mu, sd = _fit_inner(X5, T)
    emu = MGBoostEmulator(
        model, base_artifact=base, base_theta_keys=base.theta_keys,
        base_cols=sub, mode="ratio", x_mean=mu, x_std=sd,
        coord=coord[sub], coord_name="r",
        theta_keys=("Omega_m", "h", "n_s", "S_8", "logf_R0"), meta={})
    th = X5[0]
    base_full = np.asarray(base.predict(th[:4][None]))[0]
    got = emu.predict(th)[0]
    boost = model.predict(((th - mu) / sd)[None])[0]
    np.testing.assert_allclose(got, boost * base_full[sub], rtol=1e-10)


def _mult_block(eps):
    eps = np.asarray(eps, float)
    return {"version": 1, "mode": "multiplicative", "default_on": True,
            "correction": eps.tolist(),
            "correction_sem": np.zeros_like(eps).tolist()}


def _ximm_base(coord):
    """A base artifact whose ``predict`` honours ``seed_debias`` (like the
    deployed xi_mm/LCDM), with no block attached yet."""
    rng = np.random.RandomState(1)
    X = rng.uniform(0.2, 0.9, size=(24, 4))
    Y = (1.0 + X[:, :1]) @ np.ones((1, coord.size)) + coord[None, :] * 0.1
    model = PCAGPEmulator(n_components=2, n_restarts=1).fit(
        (X - X.mean(0)) / X.std(0), Y, np.full_like(Y, 1e-3))
    return XiMMEmulator(model, redshift=0.25, baseline="none",
                        x_mean=X.mean(0), x_std=X.std(0), coord=coord,
                        theta_keys=("Omega_m", "h", "n_s", "S_8"), meta={})


def _boost_over(base, coord, mode):
    rng = np.random.RandomState(2)
    X5 = np.column_stack([rng.uniform(0.2, 0.9, size=(24, 4)),
                          rng.uniform(-7, -4, size=24)])
    T = np.full((24, coord.size), 1.1 if mode == "ratio" else 0.02)
    model, mu, sd = _fit_inner(X5, T)
    emu = MGBoostEmulator(
        model, base_artifact=base, base_theta_keys=base.theta_keys,
        base_cols=np.arange(coord.size), mode=mode,
        x_mean=mu, x_std=sd, coord=coord, coord_name="r",
        theta_keys=("Omega_m", "h", "n_s", "S_8", "logf_R0"), meta={})
    return emu, X5[3]


@pytest.mark.parametrize("mode", ["ratio", "additive"])
def test_base_block_never_double_corrects(mode):
    """A base carrying an ACTIVE block must still contribute its FROZEN-SEED
    value to the composition.

    Regression for the 2026-08 double-correction: ``_base`` used to call
    ``base.predict()`` plainly, so a block-carrying base de-biased itself
    and the boost's own block then corrected the composed statistic a
    second time (up to ~5 % on xi_mm at the deployed epsilon).
    """
    coord = np.linspace(1.0, 2.0, 5)
    eps = np.linspace(1.02, 1.05, coord.size)
    base = _ximm_base(coord)
    emu, th = _boost_over(base, coord, mode)

    want = emu.predict(th)[0]                    # base has no block yet
    want_cov = emu.predict_cov(th)
    base.seed_debias_ = _mult_block(eps)         # base would now self-correct
    np.testing.assert_array_equal(emu.predict(th)[0], want)
    np.testing.assert_array_equal(emu.predict_cov(th), want_cov)

    # positive control: the BOOST's own block still acts, exactly once
    emu.seed_debias_ = _mult_block(eps)
    np.testing.assert_allclose(emu.predict(th)[0], want / eps, rtol=1e-12)
    np.testing.assert_array_equal(emu.predict(th, seed_debias=False)[0], want)


def test_plain_saved_emulator_base_is_neutralised():
    """Every curve artifact honours ``seed_debias``, so a block on a plain
    ``SavedEmulator`` base is neutralised in the composition like any other."""
    coord = np.linspace(1.0, 2.0, 5)
    base = _base_artifact(coord)                 # plain SavedEmulator
    emu, th = _boost_over(base, coord, "ratio")
    want = emu.predict(th)[0]
    base.seed_debias_ = _mult_block(np.full(coord.size, 1.03))
    np.testing.assert_array_equal(emu.predict(th)[0], want)


def test_boost_refuses_base_it_cannot_neutralise():
    """A base with a block but no ``seed_debias`` keyword is a
    double-correction waiting to happen — refuse instead of composing.

    Guards the case the shared contract cannot reach: an artifact class
    predating it, or one supplied from outside the suite.
    """
    coord = np.linspace(1.0, 2.0, 5)
    base = _base_artifact(coord)

    class LegacyBase:                            # predict() with no kwargs
        theta_keys = base.theta_keys
        coord = base.coord

        def predict(self, theta):
            return base.predict(theta, seed_debias=False)

    legacy = LegacyBase()
    emu, th = _boost_over(legacy, coord, "ratio")
    emu.predict(th)                              # fine while it has no block
    legacy.seed_debias_ = _mult_block(np.full(coord.size, 1.03))
    with pytest.raises(TypeError, match="twice"):
        emu.predict(th)


@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE artifacts not on disk")
def test_registered_frn1_boost_artifacts():
    from haloemu.registry import Registry
    reg = Registry()
    for prop, mode in (("hmf", "ratio"), ("pk_mm", "ratio"),
                       ("xi_mm", "additive")):
        art = reg.load(prop, "fRn1", 0.25)
        if not isinstance(art, MGBoostEmulator):
            pytest.skip(f"{prop}/fRn1 not yet retrained as mg-boost")
        assert art.mode == mode
        assert len(art.theta_keys) == 5
        assert art.theta_keys[-1] == "logf_R0"
        # composed prediction at the F5n1 fiducial is finite and sane
        from halocat.cosmology import get_cosmology
        th = np.array([get_cosmology("fRn1", 0)[k] for k in art.theta_keys])
        y = art.predict(th)[0]
        assert np.isfinite(y).all()
        if mode == "ratio":
            assert (y > 0).all()
        # at F5n1 the MG response must be a perturbation on the GR base,
        # not a rescaling by factors
        base = art._base(th[None])[0]
        rel = (y - base) / np.where(np.abs(base) > 0, np.abs(base), 1.0)
        assert np.nanmedian(np.abs(rel)) < 0.6