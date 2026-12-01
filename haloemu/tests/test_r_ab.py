"""The threshold-pair stochasticity emulator ``r_ab``, the symmetric-matrix helpers of ``core/reduce.py`` and the r_ab
guard of the ``b_diff`` recipe.

The four tests were in ``test_phase3.py`` until 2026-11-12. That file was removed with the old xi_hh emulators because
one shared setup step imported ``haloemu.properties.xi_hh``; these tests concern kept code and were restored without
change on 2026-11-13 (review finding m10 of analysis/xihh_removal_review_20261112_v1). The two xi_hh tests of that file
are at the git tag v0.2.0.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from haloemu.core.reduce import flatten_sym, triu_pairs, unflatten_sym  # noqa: E402
from haloemu.registry import Registry, artifact_path  # noqa: E402

ON_COSMA = os.path.isdir(
    "<data>/degrace_pilot/gravity_LCDM")
THETA = [0.31, 0.677, 0.967, 0.83]


def test_flatten_unflatten_roundtrip():
    rng = np.random.RandomState(0)
    n = 7
    A = rng.randn(5, n, n)
    A = 0.5 * (A + np.swapaxes(A, 1, 2))
    v = flatten_sym(A)
    assert v.shape == (5, n * (n - 1) // 2)
    B = unflatten_sym(v, n, diag=1.0)
    iu, ju = triu_pairs(n)
    assert np.array_equal(B[:, iu, ju], A[:, iu, ju])
    assert np.array_equal(B, np.swapaxes(B, 1, 2))          # symmetric
    assert np.all(B[:, np.arange(n), np.arange(n)] == 1.0)  # fixed diag


def test_rab_emulator_synthetic_roundtrip():
    from haloemu.core.emulator import PCAGPEmulator
    from haloemu.properties.r_ab import RAbEmulator
    rng = np.random.RandomState(1)
    n_thr, n = 6, 20
    iu, ju = triu_pairs(n_thr)
    X = rng.uniform(-1, 1, size=(n, 4))
    Y = 1.0 + 0.01 * X[:, :1] @ np.ones((1, iu.size)) \
        + 0.002 * rng.randn(n, iu.size)
    model = PCAGPEmulator(n_components=1, n_restarts=1).fit(
        (X - X.mean(0)) / X.std(0), Y, np.full_like(Y, 0.002))
    art = RAbEmulator(model, x_mean=X.mean(0), x_std=X.std(0),
                      thresholds=np.linspace(12.6, 13.6, n_thr),
                      pair_i=iu, pair_j=ju,
                      theta_keys=("Omega_m", "h", "n_s", "S_8"), meta={})
    M = art.predict(X[:3])
    assert M.shape == (3, n_thr, n_thr)
    assert np.array_equal(M, np.swapaxes(M, 1, 2))
    assert np.all(M[:, np.arange(n_thr), np.arange(n_thr)] == 1.0)
    assert np.nanmax(np.abs(M - 1.0)) < 0.1


# ---------------------------------------------------------------------------
# cosma-only: registered artifacts + end-to-end recipes
# ---------------------------------------------------------------------------


def _need(*props):
    for prop in props:
        if not os.path.exists(artifact_path(prop, "LCDM", 0.25)):
            pytest.skip(f"{prop} artifact not registered")


@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE caches not on disk")
def test_rab_registered_artifact_sane():
    _need("r_ab")
    reg = Registry()
    M = reg.predict("r_ab", "LCDM", 0.25, THETA)
    assert M.shape[1] == M.shape[2]
    fin = np.isfinite(M[0])
    assert np.array_equal(M[0][fin], np.swapaxes(M, 1, 2)[0][fin])
    # stochasticity is small on the trained range
    assert np.nanmax(np.abs(M[0] - 1.0)) < 0.10


@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE caches not on disk")
def test_b_diff_guard_wired():
    pytest.importorskip("colossus")
    _need("b_cum", "hmf", "r_ab")
    reg = Registry()
    res = reg.predict("b_diff", "LCDM", 0.25, THETA, n_replays=10)
    assert res["r_ab_available"] is True
    assert "r_ab_max_dev" in res and np.isfinite(res["r_ab_max_dev"])
    assert res["r_ab_ok"] is True                    # LCDM: deterministic
