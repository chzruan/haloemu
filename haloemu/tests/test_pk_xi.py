"""pk_mm / xi_mm property tests: synthetic plugin round-trips (no disk) +
cosma-only checks against the real assemblers and registered artifacts."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from haloemu.core.bundle import TrainingBundle  # noqa: E402
from haloemu.properties.pk_mm import PkMMProperty  # noqa: E402
from haloemu.properties.xi_mm import XiMMProperty  # noqa: E402
from haloemu.registry import Registry, artifact_path  # noqa: E402

ON_COSMA = os.path.isdir(
    "<data>/degrace_pilot/gravity_LCDM")


def _curve_bundle(coord, kind, n=20, seed=5):
    """Smooth positive power-law-ish curves with θ-dependent amp + tilt."""
    rng = np.random.RandomState(seed)
    X = rng.uniform(-1, 1, size=(n, 4))
    lc = np.log10(coord)
    amp = (1e4 if kind == "pk" else 10.0) * np.exp(0.5 * X[:, 0])
    tilt = (-1.2 if kind == "pk" else -1.8) + 0.15 * X[:, 1]
    Y = amp[:, None] * 10.0 ** (tilt[:, None] * (lc - lc[0])[None, :])
    Yerr = 0.01 * Y
    x_mean, x_std = X.mean(0), X.std(0)
    return TrainingBundle(
        X=X, Xn=(X - x_mean) / x_std, x_mean=x_mean, x_std=x_std,
        Y=Y, Yerr=Yerr, coord=coord,
        theta_keys=("Omega_m", "h", "n_s", "S_8"),
        imodels=np.arange(1, n + 1),
        meta={"gravity": "LCDM", "redshift": 0.25, "quantity": kind,
              # synthetic θ are not physical cosmologies — no EH98 baseline
              "baseline": "none",
              "cache_key": "synthetic"})


@pytest.mark.parametrize("cls,kind,coord", [
    (PkMMProperty, "pk", np.logspace(-2, 1, 24)),
    (XiMMProperty, "xi", np.logspace(-1, 2, 24)),
])
def test_curve_plugin_build_predict_synthetic(cls, kind, coord):
    bundle = _curve_bundle(coord, kind)
    plugin = cls("LCDM", 0.25)
    art = plugin.build(bundle, n_restarts=1, logger=lambda *_: None)
    pred = art.predict(bundle.X)
    assert pred.shape == bundle.Y.shape
    assert np.isfinite(pred).all()
    if kind == "pk":                       # log-PCA guarantees positivity
        assert np.all(pred > 0)
    e = pred / bundle.Y - 1.0
    assert np.sqrt(np.mean(e ** 2)) < 0.05
    acc = plugin.validate(art, bundle)
    assert acc["n_train"] == bundle.X.shape[0]
    assert art.coord_name == plugin.coord_name


@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE caches not on disk")
def test_pk_xi_assemblers_real_data_smoke():
    from haloemu.properties.pk_mm import load_pk_training_data
    from haloemu.properties.xi_mm import load_xi_training_data
    pk = load_pk_training_data("LCDM", 0.25, imodels=[1, 2],
                               iboxes=[1, 2, 3, 4, 5],
                               logger=lambda *_: None)
    xi = load_xi_training_data("LCDM", 0.25, imodels=[1, 2],
                               iboxes=[1, 2, 3, 4, 5],
                               logger=lambda *_: None)
    assert np.all(pk.Y > 0) and np.isfinite(xi.Y).all()
    assert pk.meta["quantity"] == "pk_mm"
    assert xi.meta["fftlog_settings"]["pk_k_max"] == 6.0
    # v2 grid: fixed contiguous window, signed values kept
    assert xi.coord[-1] <= 125.0
    # REGRESSION (the (60,100) hole): the grid must be contiguous — the v1
    # all-positive trim silently removed every radius in (60, 100) Mpc/h
    gaps = np.diff(np.log(xi.coord))
    assert np.max(gaps) < 2.0 * np.median(gaps)
    assert ((xi.coord > 60) & (xi.coord < 100)).sum() >= 10


@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE caches not on disk")
def test_pk_xi_registered_artifacts_sane():
    for prop in ("pk_mm", "xi_mm"):
        if not os.path.exists(artifact_path(prop, "LCDM", 0.25)):
            pytest.skip(f"{prop} artifact not yet registered")
    reg = Registry()
    th = [0.31, 0.677, 0.967, 0.83]
    pk = reg.predict("pk_mm", "LCDM", 0.25, th)
    xi = reg.predict("xi_mm", "LCDM", 0.25, th)
    assert np.all(pk > 0) and np.isfinite(xi).all()
    r = np.asarray(reg.load("xi_mm", "LCDM", 0.25).coord)
    win = (r >= 30) & (r <= 60)
    # large-scale xi positive and falling with r below the crossing
    assert np.all(xi[0][r <= 60] > 0)
    assert xi[0][win][0] > xi[0][win][-1]
    # the (60,100) interval is genuinely on the grid (regression) and the
    # BAO peak region is sane: |xi| stays small but finite
    assert ((r > 60) & (r < 100)).sum() >= 10
    bao = (r >= 60) & (r <= 110)
    assert np.all(np.abs(xi[0][bao]) < 0.05)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
