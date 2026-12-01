"""Inversion identities and validity/sanity rules (cumulative → differential).

The effective bias of a threshold sample is the number-weighted mean of the
differential bias over that sample,

    b(>x) = [ ∫_x^∞ b(x') n(x') dx' ] / n̄(>x),     x ≡ log10 M.

Define the bias-weighted cumulative count

    B(>x) ≡ n̄(>x) · b(>x) = ∫_x^∞ b(x') n(x') dx',

which is linear in the measured quantity and the clean object to differentiate.
The differential bias is then

    PRIMARY (n̄-abscissa):  b(x) = dB/dn̄,
    CROSS-CHECK (x-form):   b(x) = b(>x) − (1/γ)·db(>x)/dx,   γ ≡ −d ln n̄/dx.

The two are algebraically identical, and both depend only on the HMF *shape* γ
(a constant scale on n̄ cancels in dB/dn̄), never on its normalization.

This module is pure algebra + checks; the smoothing/differentiation lives in
``numerics`` and the orchestration in ``driver``.
"""

from __future__ import annotations

import numpy as np


def bias_weighted_count(nbar, b_cum):
    """B(>x) = n̄(>x) · b(>x)."""
    return np.asarray(nbar, float) * np.asarray(b_cum, float)


def b_diff_xform(b_cum, dbcum_dx, gamma):
    """x-form differential bias: b(x) = b(>x) − (1/γ) db(>x)/dx."""
    return np.asarray(b_cum, float) - np.asarray(dbcum_dx, float) / np.asarray(
        gamma, float)


def sanity_checks(x_grid, b_diff, b_cum, B, *, atol=1e-6):
    """Pinned sanity predicates. Returns a dict of bools + offending indices.

    - ``b_le_bcum``  : b(x) ≤ b(>x) everywhere (the differential edge sits below
      the average over [x, ∞)).
    - ``monotonic``  : b(x) non-decreasing in x.
    - ``boundary_ok``: B(>x) decreases into the high-mass tail toward 0 (no
      fit blow-up) — checked as B monotone non-increasing in x and its last
      value being the smallest.
    """
    x = np.asarray(x_grid, float)
    bd = np.asarray(b_diff, float)
    bc = np.asarray(b_cum, float)
    Bv = np.asarray(B, float)

    le = bd <= bc + atol
    mono = np.diff(bd) >= -atol
    B_decr = np.diff(Bv) <= atol
    boundary_ok = bool(np.all(B_decr) and Bv[-1] <= Bv.min() + atol)

    return {
        "b_le_bcum": bool(np.all(le)),
        "b_le_bcum_violations": np.where(~le)[0],
        "monotonic": bool(np.all(mono)),
        "monotonic_violations": np.where(~mono)[0] + 1,
        "boundary_ok": boundary_ok,
    }


def xform_agreement(b_primary, b_xform):
    """Max fractional disagreement between the two algebraically-identical
    estimators (a fit/derivative-bug detector)."""
    p = np.asarray(b_primary, float)
    x = np.asarray(b_xform, float)
    return float(np.max(np.abs(p - x) / np.maximum(np.abs(p), 1e-12)))
