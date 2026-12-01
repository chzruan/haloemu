# Copied from ptbackbone ptbb/thrfit.py (commit 60c4046, sha256 4993a49d43abe29beee8b6b09ad5b558f032cd39aba784d2b423c6eb16d7ab1f) for haloemu's pt threshold emulators
# (haloemu/properties/pt_backbone/thrfit.py). Only the import lines marked below were changed (relative
# imports inside this subpackage); nothing else was edited. Origin: ptbackbone.
"""The const-law PT fit of the density thresholds and its covariance / test machinery as importable functions (a
documented copy of the module-level pieces of scripts/g_thr_nbar.py: `fit_scheme` with the const law, `whiten`,
`var_ratio`, `q_check`, the Sellentin-Heavens test of `scores`), for the seed-paired transfer test and the
reduced-reference re-score of the review round 2026-11-07 (scripts/emu_thr_transfer.py, scripts/emu_thr_refscore.py).
Verified against the archives: `fit_const` on the raw 100-box LCDM fiducial stack reproduces the hc archive's fid100
const-law b1E / alpha0 (tests/test_emu_thr.py::test_thrfit_reproduces_fid100).

Conventions (scripts/g_thr_nbar.py): xi = DD / RR - 1 per box of the cumulative top-N samples; pairs i <= j (j the
sparser) in all_pairs order; the fit bins SEL (centres >= 30, edges <= 120.5); the model xi = beta T beta + alpha0 C - 1,
beta = (1, b1L, b2L(b1L), 0, 0); the autos fitted together with one alpha0 (const law); the crosses predicted.
Covariance of a 5-box unit ('cal', no JK): the reference one-box covariance Cf1 (boxes outside the unit) x the per-pair
5-box / reference variance ratio (mean over the fit bins, clipped [0.1, 10]) / 5, scaled by the mean whitened box
scatter q; the 100-box fiducial: its own 100-box covariance / 100. Tests: Sellentin-Heavens p < 0.01 (nu = n_ref - 1).
"""
from __future__ import annotations

import h5py
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import f as fdist

from .pieces import b2_lazeyras_lagrangian, hartlap  # haloemu: relative import (the same functions as ptbb/fit/core.py)

R_MAX = 120.5


def all_pairs(nl):
    pi = np.array([i for i in range(nl) for j in range(i, nl)])
    pj = np.array([j for i in range(nl) for j in range(i, nl)])
    return pi, pj


def load_stack_q(path, levels):
    """q = 1 + xi = DD / RR per box of a product stack on the product levels `levels` (densest first), all pairs i <= j:
    (q [box, pair, r], iboxes, r_mid, r_edges, lg_nbar of the levels, N per box of the levels)."""
    lev = np.asarray(levels, int)
    pi, pj = all_pairs(lev.size)
    with h5py.File(path, "r") as f:
        ib = f["iboxes"][...]
        dd = f["DD_boxes"][...][:, :, lev[pi], lev[pj]].astype(float)
        rr = f["RR_boxes"][...][:, :, lev[pi], lev[pj]]
        r, edges = f["r"][...], f["r_edges"][...]
        lgn, N = f["requested_log10_nbar"][...][lev], f["target_counts"][...][lev]
    q = (dd / rr).transpose(0, 2, 1)
    return q, ib, r, edges, lgn, N


def fit_sel(r_mid, edges, rmin=30.0, rmax=R_MAX):
    return (r_mid >= rmin - 1e-6) & (edges[1:] <= rmax + 1e-6)


def beta_of(b1L):
    b = np.zeros((len(b1L), 5))
    b[:, 0], b[:, 1] = 1.0, b1L
    b[:, 2] = b2_lazeyras_lagrangian(b1L)[0]
    return b


def predict(beta, alpha0, T, C, pi, pj):
    return np.einsum("pi,ijr,pj->pr", beta[pi], T, beta[pj]) + float(alpha0) * C[None] - 1.0


def whiten(Cov, nsamp):
    Ci = hartlap(nsamp, Cov.shape[0]) * np.linalg.inv(Cov)
    return np.linalg.cholesky(0.5 * (Ci + Ci.T)).T


def ref_stats(X, SEL):
    """Reference statistics from the boxes X [n, pair, r]: one-box covariance on the fit bins, one-box variances."""
    return {"n": X.shape[0], "Cf1": np.stack([np.cov(X[:, p][:, SEL], rowvar=False) for p in range(X.shape[1])]), "V": X.var(0, ddof=1)}


def var_ratio_fit_zone(Xu, ref, SEL):
    """Per-pair variance ratio unit / reference on the fit zone (mean over the fit bins, clipped [0.1, 10])."""
    Vu = Xu.var(0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(ref["V"][:, SEL] > 0, Vu[:, SEL] / ref["V"][:, SEL], np.nan)
        r_ = np.nanmean(np.clip(q, 0.1, 10.0), axis=1)
    bad = ~np.isfinite(r_) | (r_ <= 0)
    r_[bad] = np.nanmedian(np.where(bad, np.nan, r_))
    return np.clip(r_, 0.1, 10.0)


def unit_whitening(Xu, ref, SEL):
    """The 'cal' whitening of a 5-box unit: W [pair, nr_sel, nr_sel] and the scale q (scripts/g_thr_nbar.py)."""
    n = Xu.shape[0]
    ratio = var_ratio_fit_zone(Xu, ref, SEL)
    W = np.stack([whiten(ref["Cf1"][p] * ratio[p] / n, ref["n"]) for p in range(Xu.shape[1])])
    D = (Xu - Xu.mean(0))[:, :, SEL]
    qv = np.array([np.sum((W[p] @ D[:, p].T) ** 2) for p in range(Xu.shape[1])]) / (n * (n - 1) * int(SEL.sum()))
    QM = float(np.mean(qv))
    return W / np.sqrt(QM), {"ratio": ratio, "q": qv, "QM": QM}


def fid_whitening(X, SEL):
    """The 100-box fiducial's whitening: its own covariance / n."""
    n = X.shape[0]
    return np.stack([whiten(np.cov(X[:, p][:, SEL], rowvar=False) / n, n) for p in range(X.shape[1])])


def fit_const(Mn, W, T, C, SEL, lgn, x0=None, max_nfev=3000):
    """The const-law fit of the autos together: (b1E [nl], alpha0, x). Mn [pair, r] the data (xi), W the whitening of
    the fit bins, T [5, 5, r], C [r] the tables (full r grid), lgn the levels (for the starting point)."""
    nl = len(lgn)
    pi, pj = all_pairs(nl)
    autos = np.flatnonzero(pi == pj)
    Ts, Cs = T[:, :, SEL], C[SEL]

    def resid(th):
        b = beta_of(th[:nl])
        mm = np.einsum("ai,ijr,aj->ar", b, Ts, b) + th[nl] * Cs[None] - 1
        return np.einsum("ars,as->ar", W[autos], Mn[autos][:, SEL] - mm).ravel()
    b0 = np.interp(np.asarray(lgn), [-5.0, -3.2], [1.9, 0.2])
    starts = [x0] if x0 is not None else [np.concatenate([s * b0, [20.0]]) for s in (0.7, 1.0, 1.4)]
    best = min((least_squares(resid, s, x_scale="jac", max_nfev=max_nfev) for s in starts), key=lambda r_: r_.cost)
    return 1.0 + best.x[:nl], float(best.x[nl]), best.x


def sh_test(Mn, pred, W, SEL, ns, p_crit=0.01):
    """Per-pair chi2/dof (Hartlap) and the Sellentin-Heavens p value / failure flag with nu = ns - 1."""
    D = (Mn - pred)[:, SEL]
    NR = int(SEL.sum())
    chi = np.array([np.sum((W[p] @ D[p]) ** 2) for p in range(Mn.shape[0])]) / NR
    nu = ns - 1.0
    T2 = chi * NR / hartlap(ns, NR)
    psh = fdist.sf(T2 * (nu - NR + 1) / (nu * NR), NR, nu - NR + 1)
    return chi, psh, psh < p_crit
