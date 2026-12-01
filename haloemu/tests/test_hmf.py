"""hmf property tests: synthetic plugin round-trip (no disk) + cosma-only
checks against the real assembler and registered artifact."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from haloemu.core.bundle import TrainingBundle  # noqa: E402
from haloemu.properties.hmf import HMFProperty  # noqa: E402
from haloemu.registry import Registry, artifact_path  # noqa: E402

ON_COSMA = os.path.isdir(
    "<data>/degrace_pilot/gravity_LCDM")


def _synth_bundle(n=24, d=4, k=10, seed=0):
    """Schechter-ish synthetic n(>M): smooth in θ, positive, decreasing."""
    rng = np.random.RandomState(seed)
    X = rng.uniform(-1, 1, size=(n, d))
    left = np.linspace(12.5, 14.5, k)
    amp = 1e-4 * np.exp(0.4 * X[:, 0])                  # Omega_m-like
    tilt = 1.6 + 0.2 * X[:, 1]
    Y = amp[:, None] * 10.0 ** (-tilt[:, None] * (left - 12.5)[None, :])
    Yerr = 0.01 * Y
    x_mean, x_std = X.mean(0), X.std(0)
    return TrainingBundle(
        X=X, Xn=(X - x_mean) / x_std, x_mean=x_mean, x_std=x_std,
        Y=Y, Yerr=Yerr, coord=left,
        theta_keys=("Omega_m", "h", "n_s", "S_8"),
        imodels=np.arange(1, n + 1),
        meta={"gravity": "LCDM", "redshift": 0.25, "quantity": "n_gt_M",
              "cache_key": "synthetic"})


def test_hmf_plugin_build_predict_synthetic():
    bundle = _synth_bundle()
    plugin = HMFProperty("LCDM", 0.25)
    art = plugin.build(bundle, n_restarts=1, logger=lambda *_: None)
    pred = art.predict(bundle.X)
    assert pred.shape == bundle.Y.shape
    assert np.all(pred > 0)                              # log-space model
    e = pred / bundle.Y - 1.0
    assert np.sqrt(np.mean(e ** 2)) < 0.05               # smooth synthetic
    acc = plugin.validate(art, bundle)
    assert acc["n_train"] == bundle.X.shape[0]
    # full covariance is PSD-ish and matched in shape
    cov = art.predict_cov(bundle.X[:2])
    assert cov.shape == (2, bundle.Y.shape[1], bundle.Y.shape[1])


def test_hmf_plugin_no_gravity_restriction():
    # log-PCA is data-driven; fRn1 must construct (5-param θ comes later)
    plugin = HMFProperty("fRn1", 0.25)
    assert plugin.gravity == "fRn1"


@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE caches not on disk")
def test_hmf_assembler_real_data_smoke():
    from haloemu.properties.hmf import load_hmf_training_data
    bundle = load_hmf_training_data("LCDM", 0.25, imodels=[1, 2],
                                    iboxes=[1, 2, 3, 4, 5],
                                    logger=lambda *_: None)
    assert bundle.Y.shape[0] == 2
    assert np.all(bundle.Y > 0)
    assert np.all(np.diff(bundle.Y, axis=1) <= 0)        # cumulative decreasing
    assert bundle.meta["quantity"] == "n_gt_M"
    assert "cache_key" in bundle.meta


@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE caches not on disk")
def test_hmf_registered_artifact_sane():
    if not os.path.exists(artifact_path("hmf", "LCDM", 0.25)):
        pytest.skip("hmf artifact not yet registered")
    reg = Registry()
    art = reg.load("hmf", "LCDM", 0.25)
    n = reg.predict("hmf", "LCDM", 0.25, [0.31, 0.677, 0.967, 0.83])
    assert n.shape == (1, art.coord.size)
    assert np.all(n > 0)
    assert np.all(np.diff(n[0]) <= 0)                    # decreasing in M


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
