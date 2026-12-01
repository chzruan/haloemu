"""Monotone smooth fit, analytic differentiation, and replay covariance.

Pinned rule: NEVER finite-difference the noisy bias points. The derivative is
taken analytically from a monotone PCHIP fit of ``B(>x)`` vs ``n̄(>x)`` (primary)
and from PCHIP fits in ``x`` (for the x-form cross-check). Covariance is built by
Monte-Carlo replay through the whole pipeline (in ``driver``) and assembled here
with Ledoit–Wolf shrinkage (the emulator covariance is rank ≤ n_PCA, so the raw
empirical covariance is singular).
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from .physics import bias_weighted_count, b_diff_xform


def _strict_increasing(x, y):
    """Sort by x ascending and drop non-increasing duplicates (PCHIP needs a
    strictly increasing abscissa)."""
    order = np.argsort(x)
    xs, ys = np.asarray(x)[order], np.asarray(y)[order]
    keep = np.concatenate([[True], np.diff(xs) > 0])
    return xs[keep], ys[keep]


def dB_dnbar(nbar, B, nbar_query):
    """b(x) = dB/dn̄ from a monotone PCHIP fit of B vs n̄."""
    xs, ys = _strict_increasing(np.asarray(nbar, float), np.asarray(B, float))
    return PchipInterpolator(xs, ys).derivative()(np.asarray(nbar_query, float))


def dydx(x, y, x_query=None):
    """Analytic dy/dx from a PCHIP fit (x strictly increasing)."""
    x = np.asarray(x, float)
    xq = x if x_query is None else np.asarray(x_query, float)
    return PchipInterpolator(x, np.asarray(y, float)).derivative()(xq)


def convert(x_grid, b_cum, nbar):
    """Invert one cumulative curve to differential bias on ``x_grid``.

    Returns a dict with both estimator forms and the intermediates.
    """
    x = np.asarray(x_grid, float)
    bc = np.asarray(b_cum, float)
    nb = np.asarray(nbar, float)

    B = bias_weighted_count(nb, bc)
    b_primary = dB_dnbar(nb, B, nb)                  # dB/dn̄ at each grid n̄
    dbcum_dx = dydx(x, bc)
    gamma = -dydx(x, np.log(nb))                     # γ = −d ln n̄/dx
    b_xf = b_diff_xform(bc, dbcum_dx, gamma)
    return {"B": B, "gamma": gamma, "b_primary": np.asarray(b_primary),
            "b_xform": np.asarray(b_xf)}


def shrinkage_cov(samples):
    """Ledoit–Wolf shrinkage covariance of replay realizations ``(R, Nx)``.

    Returns ``(cov, shrinkage)``. Falls back to a diagonal + small ridge if
    sklearn is unavailable.
    """
    S = np.asarray(samples, float)
    try:
        from sklearn.covariance import LedoitWolf
        lw = LedoitWolf().fit(S)
        return np.asarray(lw.covariance_), float(lw.shrinkage_)
    except Exception:                                # noqa: BLE001
        emp = np.cov(S, rowvar=False)
        ridge = 1e-6 * np.trace(emp) / emp.shape[0]
        return emp + ridge * np.eye(emp.shape[0]), float("nan")
