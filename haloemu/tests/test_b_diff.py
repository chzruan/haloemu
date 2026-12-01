"""Fast, dependency-free tests for the cumulative→differential inversion
(moved from b_diff/tests, imports updated to haloemu).

The core test is an analytic round-trip: build b(>x) and n̄(>x) from a KNOWN
differential bias b(x) and a known count density n(x), invert with
``numerics.convert``, and check both estimator forms recover b(x). No emulator,
colossus, or freyja needed.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from haloemu.properties.bias_differential import numerics, physics  # noqa: E402


def _analytic_case(x, a=1.0, s=1.5, k=2.0, x0=12.5):
    """Closed-form cumulative product for a linear b(x) and exponential n(x).

    n(x') ∝ e^{-k(x'-x0)} → n̄(>x) = e^{-k u}/k (u=x-x0); for b(x)=a+s·u one gets
    b(>x) = b(x) + s/k exactly. Recovering b(x) = b(>x) − s/k is the target.
    """
    u = x - x0
    nbar = np.exp(-k * u) / k
    b_true = a + s * u
    b_cum = b_true + s / k
    return nbar, nbar * b_cum, b_cum, b_true


def test_analytic_roundtrip_recovers_b():
    x = np.linspace(12.5, 15.0, 400)
    nbar, B, b_cum, b_true = _analytic_case(x)
    res = numerics.convert(x, b_cum, nbar)
    interior = (x > 12.7) & (x < 14.8)            # avoid one-sided edge bias
    for key in ("b_primary", "b_xform"):
        fe = np.abs(res[key][interior] / b_true[interior] - 1.0)
        assert fe.max() < 0.03, (key, fe.max())
    assert physics.xform_agreement(res["b_primary"][interior],
                                   res["b_xform"][interior]) < 0.03


def test_b_diff_below_b_cum():
    x = np.linspace(12.5, 15.0, 300)
    nbar, B, b_cum, b_true = _analytic_case(x)
    res = numerics.convert(x, b_cum, nbar)
    interior = (x > 12.7) & (x < 14.8)
    assert np.all(res["b_primary"][interior] <= b_cum[interior] + 1e-9)


def test_normalization_invariance_of_nbar():
    # b(x) must be invariant to a constant rescaling of n̄ (only its shape γ enters)
    x = np.linspace(12.5, 15.0, 300)
    nbar, B, b_cum, b_true = _analytic_case(x)
    r1 = numerics.convert(x, b_cum, nbar)
    r2 = numerics.convert(x, b_cum, 7.3 * nbar)    # rescale n̄ by a constant
    m = (x > 12.7) & (x < 14.8)
    assert np.allclose(r1["b_primary"][m], r2["b_primary"][m], rtol=1e-6)


def test_sanity_flags_catch_violations():
    x = np.linspace(12.5, 14.0, 20)
    good = physics.sanity_checks(x, b_diff=1 + (x - 12.5),
                                 b_cum=2 + (x - 12.5),
                                 B=np.exp(-(x - 12.5)))
    assert good["b_le_bcum"] and good["monotonic"] and good["boundary_ok"]
    bad = physics.sanity_checks(x, b_diff=3 + 0 * x,        # b > b_cum
                                b_cum=2 + 0 * x,
                                B=np.exp(+(x - 12.5)))      # B increasing (bad)
    assert not bad["b_le_bcum"]
    assert not bad["boundary_ok"]


def test_shrinkage_cov_psd():
    rng = np.random.default_rng(0)
    samples = rng.standard_normal((50, 8)) @ rng.standard_normal((8, 8))
    cov, shrink = numerics.shrinkage_cov(samples)
    assert cov.shape == (8, 8)
    assert np.allclose(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > -1e-10
    assert 0.0 <= shrink <= 1.0 or np.isnan(shrink)


# ---------------------------------------------------------------------------
# n̄ from the in-suite hmf artifact (post-swap route) — synthetic, no disk
# ---------------------------------------------------------------------------


def _synthetic_hmf_artifact(k=12, n=20, seed=3):
    """Tiny but real hmf-style artifact: log-PCA SavedEmulator over a
    Schechter-ish decreasing positive n(>M)."""
    from haloemu.core.emulator import PCAGPEmulator, SavedEmulator
    rng = np.random.RandomState(seed)
    X = rng.uniform(-1, 1, size=(n, 4))
    left = np.linspace(12.5, 14.7, k)
    amp = 1e-4 * np.exp(0.4 * X[:, 0])
    tilt = 1.4 + 0.2 * X[:, 1]
    curv = 0.25 + 0.05 * X[:, 2]
    u = (left - 12.5)[None, :]
    Y = amp[:, None] * 10.0 ** (-(tilt[:, None] * u + curv[:, None] * u ** 2))
    model = PCAGPEmulator(n_components=2, log_transform=True,
                          n_restarts=1).fit(
        (X - X.mean(0)) / X.std(0), Y, 0.005 * Y)
    art = SavedEmulator(model, x_mean=X.mean(0), x_std=X.std(0), coord=left,
                        theta_keys=("Omega_m", "h", "n_s", "S_8"),
                        meta={"redshift": 0.25, "quantity": "n_gt_M"})
    return art, X


def test_nbar_from_hmf_artifact_interp_and_tail():
    from haloemu.properties.bias_differential.nbar import (
        nbar_from_hmf_artifact)
    art, X = _synthetic_hmf_artifact()
    theta = X[0]
    x = np.round(np.arange(12.55, 15.2 + 1e-9, 0.05), 6)
    nbar = nbar_from_hmf_artifact(art, theta, x)
    assert nbar.shape == x.shape
    assert np.all(nbar > 0)
    assert np.all(np.diff(np.log10(nbar)) < 0)        # strictly decreasing
    # continuity at the cap: tail anchored to the in-range curve
    cap = art.coord[-1]
    below = nbar_from_hmf_artifact(art, theta, [cap - 1e-6])[0]
    above = nbar_from_hmf_artifact(art, theta, [cap + 1e-6])[0]
    assert abs(above / below - 1.0) < 1e-3
    # in-range values reproduce the artifact prediction on its own grid
    on_grid = nbar_from_hmf_artifact(art, theta, art.coord)
    assert np.allclose(on_grid, art.predict(theta)[0], rtol=1e-10)


def test_nbar_hmf_route_guards():
    import pytest
    from haloemu.properties.bias_differential.nbar import (
        nbar_cumulative, nbar_from_hmf_artifact)
    art, X = _synthetic_hmf_artifact()
    with pytest.raises(ValueError, match="below the hmf artifact"):
        nbar_from_hmf_artifact(art, X[0], [12.0])
    tail_max = art.coord[-1] + 0.5
    assert np.isfinite(nbar_from_hmf_artifact(art, X[0], [tail_max])).all()
    with pytest.raises(ValueError, match="above the fixed HMF tail"):
        nbar_from_hmf_artifact(art, X[0], [tail_max + 1.0e-4])
    with pytest.raises(ValueError, match="theta_keys mismatch"):
        nbar_cumulative(X[0], ("a", "b", "c", "d"), [13.0],
                        gravity="LCDM", redshift=0.25, hmf_artifact=art)


def test_hmf_schechter_tail_recovers_known_form_and_is_request_independent():
    from types import SimpleNamespace
    from haloemu.properties.bias_differential.nbar import (
        _log10_schechter_anchored,
        nbar_from_hmf_artifact,
    )
    grid = np.linspace(12.5, 14.7, 12)
    true_parameters = np.array([0.8, np.log(2.5), 0.55])
    logn = _log10_schechter_anchored(
        grid, grid[-1], -6.2, true_parameters
    )
    artifact = SimpleNamespace(
        coord=grid,
        predict=lambda theta: np.array([10.0 ** logn]),
    )

    # In-range interpolation does not pay for a nonlinear fit. The first tail
    # request validates the complete 0.5-dex span, and a later request reuses
    # that artifact-and-curve verdict regardless of its own endpoint.
    nbar_from_hmf_artifact(artifact, np.zeros(4), [13.0])
    spec = artifact._haloemu_hmf_tail_validation
    assert len(spec["curves"]) == 0
    first = nbar_from_hmf_artifact(artifact, np.zeros(4), [15.0])
    assert len(spec["curves"]) == 1
    predicted = np.r_[
        first,
        nbar_from_hmf_artifact(artifact, np.zeros(4), [15.2]),
    ]
    assert len(spec["curves"]) == 1

    tail_mass = np.array([15.0, 15.2])
    dx = tail_mass - grid[-1]
    alpha, log_q0, beta = true_parameters
    expected = 10.0 ** logn[-1] * 10.0 ** (-alpha * dx) * np.exp(
        -np.exp(log_q0) * (10.0 ** (beta * dx) - 1.0)
    )
    assert np.allclose(predicted, expected, rtol=1.0e-8)
    assert np.all(np.diff(predicted) < 0.0)


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
