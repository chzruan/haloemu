# Copied from ptbackbone ptbb/emu/thrext.py (commit 60c4046, sha256 024b5edcb76e6bbdcdbe0d92b92c4ae4f619bed790c4a3a8ed710547060b2ccb) for haloemu's pt threshold emulators
# (haloemu/properties/pt_backbone/thrext.py). Only the import lines marked below were changed (relative
# imports inside this subpackage); nothing else was edited. Origin: ptbackbone.
"""Tinker-anchored extrapolation of the threshold bias emulators to sparser thresholds (route 1, 2026-11-08; USER REQUEST
"try route 1": extrapolate to lg n < -5.54, lg M_cut > ~14.4, towards 10^15, in peak height, anchored to the emulator).

Served emulators (ptbb.emu.thrbias; thr-v1.2 LCDM, thr-v1.3 fRn1) are trained on the 28 levels lg n = -2.905 ... -5.542 and
refuse other levels. This module adds, at PREDICTION time and without touching the artifacts, the rule

    b1E(n; theta) = R_edge(theta) x b1E_T10(> M_cut(n, theta); theta)        for lg n below the last trained level,

where b1E_T10(> M) is the number-weighted cumulative Tinker et al. (2010) bias above the mass cut,
int_M^inf n(M') b_T10(nu(M')) dM' / int_M^inf n(M') dM', with nu = delta_c / sigma(M) from the cosmology's LINEAR P(k) at
z = 0.25384 (top-hat sigma; delta_c = 1.686; the project's Delta = 263.4 x mean for these haloes: BDM virial masses at
z = 0.25), n(M) = the Tinker et al. (2008) mass function at the same Delta (its shape only: the normalisation cancels in the
ratio; the bias's number weighting changes b_cum by a few per cent against a mass weighting), and
R(n; theta) = b1E_emu(n; theta) / b1E_T10(> M_cut(n, theta); theta) is the emulator's ratio to that anchor on the trained
levels; R_edge is R over the sparsest trained levels (a weighted linear fit of ln R against lg n over the n_edge sparsest
levels or a lg n window, weighted by the emulator's LOO-calibrated errors; 'hold' = the weighted mean of ln R held constant
below the edge, 'slope' = a weighted linear fit continued); the join with the emulator's own value at the edge is an option
('none': the rule as it is, the small mismatch returned; 'full': the rule rescaled to meet the emulator at the edge; a dex
scale: that rescaling decays below the edge). alpha0 is held at the emulator's value. For a product (fRn1) state the LCDM part
is anchored with the LCDM cut at the same density (`mcut_lcdm_of_lgn`) and the fixed-density ratio is held at the edge
(review 2026-11-08 ext m5). The returned sigma_frac carries the emulator's edge error into the extrapolated levels in
quadrature with the rule's own error model (RULE_SIGMA; review ext M2). fRn1: the LCDM extrapolation at theta[:4] times the fixed-density ratio emulator held at its
last trained level (the product state's ratio part; the LCDM sigma(M) serves both gravities, the f(R) difference being
carried by that ratio). M_cut(n, theta): any callable lg n -> lg M_cut (the product's measured cuts for the tests; haloemu's
`mass_from_abundance(theta, n, extrapolate=True)` for the runtime path, precomputed by scripts/emu_thr_extrap_hmf.py; or, since
2026-11-11, the anchor's own abundance matching `TinkerAnchor.mcut_of_lgn`: the cut at which the Tinker08 n(> M) of the cosmology
equals n, from the linear P(k) alone, passed as both `mcut_of_lgn` and `mcut_lcdm_of_lgn`; validation scripts/emu_thr_extrap_am.py,
reports/EMU_thr_extrap.md section 6).
Validation and the recommended settings: reports/EMU_thr_extrap.md (scripts/emu_thr_extrap.py).
"""
from __future__ import annotations

import warnings

import numpy as np

from . import thrbias as TB  # haloemu: relative import

DELTA_C = 1.686
DELTA_MEAN = 263.4          # the project's overdensity of the BDM virial masses at z = 0.25 relative to the mean density
RHO_CRIT = 2.775e11         # h^2 Msun / Mpc^3
LGM_GRID = np.round(np.arange(11.5, 16.5 + 1e-9, 0.005), 4)
# Tinker et al. (2008) table 2 (Delta relative to the mean density) for f(sigma) = A [(sigma / b)^-a + 1] exp(-c / sigma^2)
_T08_DELTA = np.array([200, 300, 400, 600, 800, 1200, 1600, 2400, 3200], float)
_T08 = {"A": np.array([0.186, 0.200, 0.212, 0.218, 0.248, 0.255, 0.260, 0.260, 0.260]),
        "a": np.array([1.47, 1.52, 1.56, 1.61, 1.87, 2.13, 2.30, 2.53, 2.66]),
        "b": np.array([2.57, 2.25, 2.05, 1.87, 1.59, 1.51, 1.46, 1.44, 1.41]),
        "c": np.array([1.19, 1.27, 1.34, 1.45, 1.58, 1.80, 1.97, 2.24, 2.44])}


def tinker10_bias(nu, Delta=DELTA_MEAN):
    """Tinker et al. (2010) Eulerian b(nu) at the overdensity Delta (relative to the mean), as scripts/b1_formula_test.py."""
    y = np.log10(Delta)
    Aa = 1 + 0.24 * y * np.exp(-(4 / y) ** 4)
    a = 0.44 * y - 0.88
    C = 0.019 + 0.107 * y + 0.19 * np.exp(-(4 / y) ** 4)
    v = np.asarray(nu, float)
    return 1 - Aa * v**a / (v**a + DELTA_C**a) + 0.183 * v**1.5 + C * v**2.4


def tinker08_fsigma(sigma, z, Delta=DELTA_MEAN):
    """Tinker et al. (2008) f(sigma) at Delta (parameters interpolated in log Delta) with their redshift evolution."""
    x = np.log10(Delta)
    A0, a0, b0, c = (np.interp(x, np.log10(_T08_DELTA), _T08[k]) for k in ("A", "a", "b", "c"))
    alpha = 10 ** (-(0.75 / np.log10(Delta / 75.0)) ** 1.2)
    A, a, b = A0 * (1 + z) ** -0.14, a0 * (1 + z) ** -0.06, b0 * (1 + z) ** -alpha
    s = np.asarray(sigma, float)
    return A * ((s / b) ** -a + 1.0) * np.exp(-c / s**2)


def sigma_of_mass(lgm, k, pk, omega_m):
    """Top-hat sigma(M) from a linear P(k) (at the redshift of pk); lgm in log10(M / [Msun/h]); trapezoid in ln k."""
    k = np.asarray(k, float)
    pk = np.asarray(pk, float)
    R = (3 * 10.0 ** np.asarray(lgm, float) / (4 * np.pi * RHO_CRIT * omega_m)) ** (1 / 3)
    x = np.outer(R, k)
    W = 3 * (np.sin(x) - x * np.cos(x)) / x**3
    lnk = np.log(k)
    return np.sqrt(np.trapezoid(k[None] ** 3 * pk[None] * W**2, lnk, axis=1) / (2 * np.pi**2))


class TinkerAnchor:
    """The cumulative number-weighted Tinker10 bias above a mass cut for one cosmology: b_cum(lg M_cut), nu(lg M), and the
    Tinker08 cumulative abundance shape (unnormalised). Built from the linear P(k) at the target redshift."""

    def __init__(self, k, pk, omega_m, z, Delta=DELTA_MEAN, lgm_grid=LGM_GRID):
        self.omega_m, self.z, self.Delta = float(omega_m), float(z), float(Delta)
        self.lgm = np.asarray(lgm_grid, float)
        self.sigma = sigma_of_mass(self.lgm, k, pk, omega_m)
        self.nu = DELTA_C / self.sigma
        self.b = tinker10_bias(self.nu, Delta)
        lns_inv = -np.log(self.sigma)
        dlns_dlgm = np.gradient(lns_inv, self.lgm)                       # d ln sigma^-1 / d lg M
        # dn / d lg M ~ f(sigma) (rho_m / M) d ln sigma^-1 / d lg M  (rho_m / M = 1 / M up to the cancelled normalisation)
        self.dn_dlgm = tinker08_fsigma(self.sigma, z, Delta) / 10.0 ** self.lgm * dlns_dlgm
        # cumulative integrals from the top (trapezoid), as functions of the lower limit lg M_cut
        w = self.dn_dlgm
        wb = w * self.b
        dl = np.diff(self.lgm)
        # cumulative integrals from the TOP (no cancellation of two large numbers at the high-mass end; review 2026-11-08 ext m8)
        self._N_above = np.concatenate([np.cumsum((0.5 * (w[1:] + w[:-1]) * dl)[::-1])[::-1], [0.0]])     # int_{lgm}^{top} w
        self._B_above = np.concatenate([np.cumsum((0.5 * (wb[1:] + wb[:-1]) * dl)[::-1])[::-1], [0.0]])
        self.lgm_max_finite = float(self.lgm[np.flatnonzero(self._N_above > 0)[-1]]) if np.any(self._N_above > 0) else float(self.lgm[0])

    def n_above(self, lgm_cut):
        """Unnormalised cumulative abundance above the cut (the Tinker08 shape)."""
        return np.interp(np.asarray(lgm_cut, float), self.lgm, self._N_above)

    def n_cum(self, lgm_cut):
        """Tinker et al. (2008) cumulative abundance n(> M) in h^3 Mpc^-3 above the cut (rho_m = RHO_CRIT Omega_m)."""
        return RHO_CRIT * self.omega_m * self.n_above(lgm_cut)

    def mcut_of_lgn(self, lgn):
        """Abundance matching: lg M_cut at which this cosmology's Tinker08 n(> M) equals 10^lgn (linear interpolation of lg M in
        lg n on the mass grid; NaN outside the grid's abundances). A callable lg n -> lg M_cut for `extrapolate_bias` that needs
        the linear P(k) only: no measured cut, no HMF emulator, no upper mass limit below the grid's (2026-11-11). It is the
        LCDM-form cut of the density, i.e. what the anchor wants for both gravities (`mcut_lcdm_of_lgn`)."""
        x = np.atleast_1d(np.asarray(lgn, float))
        ok = self._N_above > 0
        ln = np.log10(RHO_CRIT * self.omega_m * self._N_above[ok])      # decreasing in mass
        out = np.interp(x, ln[::-1], self.lgm[ok][::-1])
        return np.where((x < ln[-1]) | (x > ln[0]) | ~np.isfinite(x), np.nan, out)

    def b_cum(self, lgm_cut):
        """Number-weighted Tinker10 bias of the haloes above lg M_cut (NaN where the cumulative abundance underflows, i.e. above
        lgm_max_finite, or where the cut is NaN)."""
        c = np.asarray(lgm_cut, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.interp(c, self.lgm, self._B_above) / np.interp(c, self.lgm, self._N_above)
        return np.where(np.isfinite(c) & (c <= self.lgm_max_finite), out, np.nan)

    def nu_of(self, lgm):
        return np.interp(np.asarray(lgm, float), self.lgm, self.nu)

    def b_point(self, lgm):
        """Tinker10 bias at the mass (no weighting)."""
        return tinker10_bias(self.nu_of(lgm), self.Delta)


def anchor_from_table(pk_table_path, omega_m, z, growth_fn=None, delta_mean=DELTA_MEAN):
    """TinkerAnchor from a z = 0 normalised P(k) table scaled to z by the LCDM growth (ptbb.theory.linear.growth)."""
    from .theory_linear import growth, read_pktable  # haloemu: relative import
    k, p0 = read_pktable(pk_table_path)
    D = growth(1 / (1 + z), omega_m, 1 - omega_m) / growth(1.0, omega_m, 1 - omega_m) if growth_fn is None else growth_fn(z)
    return TinkerAnchor(k, p0 * D**2, omega_m, z, delta_mean)


def ratio_to_anchor(b1E, lgn, mcut_of_lgn, anchor):
    """R(n) = b1E(n) / b_cum(M_cut(n)) on the given levels."""
    return np.asarray(b1E, float) / anchor.b_cum(mcut_of_lgn(np.asarray(lgn, float)))


def edge_rule(lgn_train, R_train, n_edge=5, mode="hold", weights=None, window=None):
    """The edge value (and slope) of ln R over the anchor levels: the n_edge sparsest trained levels, or the levels inside
    `window` = (lgn_lo, lgn_hi) (lgn_lo <= lg n <= lgn_hi). 'hold': the WEIGHTED MEAN of ln R over those levels (weights
    default 1), held constant below the edge; 'slope': a weighted linear fit of ln R against lg n, continued. Returns
    (lnR_edge, slope, lgn_edge, levels_used) with lnR_edge the rule's value AT the sparsest trained level lgn_edge (for 'hold'
    the mean itself; for 'slope' the fit evaluated there)."""
    lgn_train = np.asarray(lgn_train, float)
    R_train = np.asarray(R_train, float)
    lgn_edge = float(lgn_train.min())
    if window is not None:
        sel = np.flatnonzero((lgn_train >= window[0] - 1e-9) & (lgn_train <= window[1] + 1e-9) & np.isfinite(R_train))
    else:
        order = np.argsort(lgn_train)                       # sparsest first
        sel = order[:n_edge]
    if sel.size == 0:
        raise ValueError("no trained level inside the anchor window")
    x, y = lgn_train[sel], np.log(R_train[sel])
    w = np.ones(sel.size) if weights is None else np.asarray(weights, float)[sel]
    if mode == "hold" or sel.size < 2:
        return float(np.sum(w * y) / np.sum(w)), 0.0, lgn_edge, sel
    A = np.stack([np.ones_like(x), x - lgn_edge], 1)
    sw = np.sqrt(w)
    c, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
    return float(c[0]), float(c[1]), lgn_edge, sel


RULE_SIGMA = (0.015, 0.010)     # the rule's own error model: 1.5 % at the edge + 1.0 % per dex of distance, bracketing the measured over-prediction of +2.0 ... +2.6 %
                                # at the fiducials' five sparser levels and +2.1 ... +2.8 % at the LCDM cumulative samples to lg M 14.8 (reports/EMU_thr_extrap.md section 3c)


def extrapolate_bias(S, theta, lgn_new, anchor, mcut_of_lgn, *, n_edge=5, mode="hold", join="none", window=None, weights="loo",
                     mcut_new=None, mcut_lcdm_of_lgn=None, check_range="raise", lgm_max=None):
    """b1E of the served emulator S (direct or product) at thresholds lgn_new below (or inside) its trained range, with the
    Tinker-anchored rule below the sparsest trained level.
    anchor: TinkerAnchor of the cosmology (the LCDM P_L for both gravities). mcut_of_lgn: callable lg n -> lg M_cut of the
    SAMPLE (the gravity's own cuts) for the new thresholds (unless mcut_new gives them explicitly). mcut_lcdm_of_lgn: the LCDM
    cut at the same density for the anchor's R on the trained levels and for the LCDM part of a PRODUCT state (default
    mcut_of_lgn; for fRn1 pass the LCDM twin's cuts, review 2026-11-08 ext m5: the LCDM bias is anchored with an LCDM mass).
    The anchor levels: the n_edge sparsest trained levels, or `window` = (lgn_lo, lgn_hi); weights 'loo' = 1 / the emulator's
    LOO-calibrated fractional error at those levels (S['loo_sigma_frac']), None = unweighted, or an array per trained level.
    mode 'hold' = the weighted mean of ln R over the anchor levels held constant; 'slope' = the weighted linear fit continued.
    join: 'none' (the rule as it is; the mismatch with the emulator's own value at the edge is returned), 'full' (rescaled to
    meet the emulator at the edge), a dex scale (that rescaling decays below the edge).
    Guards (check_range 'raise' | 'warn' | 'ignore'): theta outside the training box (RangeError from the states), lgn_new
    denser than the densest trained level, a NaN cut or a cut above lgm_max (default anchor.lgm_max_finite; pass haloemu's
    served limit, 15.3, for its cuts) -> RangeError (or NaN with a warning).
    Returns a dict: b1E [len(lgn_new)] (the emulator itself where lgn_new is inside the trained range: interpolated in lg n,
    exact within 0.003 dex of a level), sigma_frac (the emulator's LOO-calibrated error over the anchor window carried to every
    extrapolated level, in quadrature with the rule's error RULE_SIGMA[0] + RULE_SIGMA[1] x the distance in dex; inside the
    range the emulator's per-level error; the emulator term is the rms LOO error over the anchor window's levels), alpha0 (held),
    R_train, levels_used, lnR_edge, slope, lgn_edge, join_mismatch,
    b_cum_new, mcut_new, rho_edge, b1E_train."""
    theta = np.asarray(theta, float)
    lgn_new = np.atleast_1d(np.asarray(lgn_new, float))
    lgn_tr = np.asarray(S["lgn"], float)                     # densest first
    lgn_edge = float(lgn_tr.min())
    i_edge = int(np.argmin(lgn_tr))
    if np.any(lgn_new > lgn_tr.max() + 1e-9):
        msg = f"lg n {lgn_new[lgn_new > lgn_tr.max() + 1e-9].tolist()} denser than the densest trained level {lgn_tr.max():.3f}: not extrapolated"
        if check_range == "raise":
            raise TB.RangeError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    if S.get("kind") == "product":
        bL, a0, _, _ = TB.evaluate(S["lcdm"], theta[:4], None, True, check_range, anchor)
        rho, _, _, _ = TB._direct(S["ratio"], theta, None, True, check_range)
        A = S["alpha0_state"]
        TB._check(A, theta, check_range)
        a0, _ = TB._alpha0(A, TB.scale_theta(theta, A["theta_lo"], A["theta_hi"])[None], True)
        b1_tr = bL * rho
        base_tr = bL
    else:
        b1_tr, a0 = TB.predict_bias(S, theta, check_range=check_range, anchor=anchor)
        rho = None
        base_tr = b1_tr
    mcL = mcut_of_lgn if mcut_lcdm_of_lgn is None else mcut_lcdm_of_lgn
    R_tr = ratio_to_anchor(base_tr, lgn_tr, mcL, anchor)              # the LCDM part's ratio to the anchor (LCDM cuts)
    loo = np.asarray(S.get("loo_sigma_frac", np.full(lgn_tr.size, np.nan)), float)
    if isinstance(weights, str) and weights == "loo":
        w = 1.0 / np.where(np.isfinite(loo) & (loo > 0), loo, np.nanmedian(loo) if np.isfinite(loo).any() else 1.0) ** 2
    else:
        w = None if weights is None else np.asarray(weights, float)
    lnR0, slope, _, used = edge_rule(lgn_tr, R_tr, n_edge=n_edge, mode=mode, weights=w, window=window)
    b_rule_edge = np.exp(lnR0) * anchor.b_cum(mcL(np.array([lgn_edge])))[0]
    mismatch = float(base_tr[i_edge] / b_rule_edge)
    mc_new = mcut_of_lgn(lgn_new) if mcut_new is None else np.atleast_1d(np.asarray(mcut_new, float))
    # the LCDM-part anchor at the new density uses the LCDM cut (a product state) or the sample's cut (a direct LCDM state)
    mcL_new = mcL(lgn_new) if (mcut_lcdm_of_lgn is not None and mcut_new is None) else mc_new
    lim = anchor.lgm_max_finite if lgm_max is None else float(lgm_max)
    bad = ~np.isfinite(mcL_new) | (mcL_new > lim + 1e-9)
    if np.any(bad & (lgn_new < lgn_edge)):
        msg = f"M_cut unavailable or above the served limit {lim:.2f} at lg n {lgn_new[bad].tolist()} (cuts {mcL_new[bad].tolist()})"
        if check_range == "raise":
            raise TB.RangeError(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
    bcum_new = anchor.b_cum(np.where(bad, np.nan, mcL_new))
    lnR_new = lnR0 + slope * (lgn_new - lgn_edge)
    if join == "full":
        corr = np.full(lgn_new.shape, mismatch)
    elif join == "none":
        corr = np.ones(lgn_new.shape)
    else:
        corr = 1.0 + (mismatch - 1.0) * np.exp(-np.maximum(lgn_edge - lgn_new, 0.0) / float(join))
    b_ext = corr * np.exp(lnR_new) * bcum_new                           # the LCDM-part extrapolation
    rho_edge = float(rho[i_edge]) if rho is not None else 1.0
    out_b = b_ext * rho_edge
    dist = np.maximum(lgn_edge - lgn_new, 0.0)
    sig_win = float(np.sqrt(np.nanmean(loo[used] ** 2))) if np.isfinite(loo[used]).any() else float("nan")   # the emulator's LOO error over the anchor window
    # the joined forms hang on the emulator's value at the edge level: its own held-out error replaces the window's there (recheck
    # 2026-11-12, R2: the joined extrapolation's error is the edge error plus the rule's own part); wj = the join's weight
    wj = np.ones(lgn_new.shape) if join == "full" else np.zeros(lgn_new.shape) if join == "none" else np.exp(-dist / float(join))
    sig_edge = float(loo[i_edge]) if np.isfinite(loo[i_edge]) else sig_win
    sig = np.sqrt((wj * sig_edge) ** 2 + ((1.0 - wj) * sig_win) ** 2 + (RULE_SIGMA[0] + RULE_SIGMA[1] * dist) ** 2)
    inside = lgn_new >= lgn_edge - 1e-12                               # inside the trained range: the emulator itself (interpolated in lg n;
    if inside.any():                                                   # a point within 3e-3 dex of a trained level takes that level's value)
        order = np.argsort(lgn_tr)
        out_b[inside] = np.exp(np.interp(lgn_new[inside], lgn_tr[order], np.log(b1_tr[order])))
        sig[inside] = np.interp(lgn_new[inside], lgn_tr[order], loo[order]) if np.isfinite(loo).all() else np.nan
        d = np.abs(lgn_new[inside][:, None] - lgn_tr[None])
        j = np.argmin(d, 1)
        snap = d[np.arange(j.size), j] < 3e-3
        vals = out_b[inside]
        vals[snap] = b1_tr[j[snap]]
        out_b[inside] = vals
    return {"b1E": out_b, "sigma_frac": sig, "alpha0": float(a0), "lgn": lgn_new, "inside": inside, "R_train": R_tr, "levels_used": used,
            "lnR_edge": lnR0, "slope": slope, "lgn_edge": lgn_edge, "join_mismatch": mismatch, "b_cum_new": bcum_new, "rho_edge": rho_edge,
            "b1E_train": b1_tr, "mcut_new": mc_new, "mcut_lcdm_new": mcL_new,
            "settings": {"n_edge": n_edge, "window": window, "mode": mode, "join": join, "weights": weights if isinstance(weights, str) or weights is None else "array"}}


def mcut_interpolator(lgn_known, lgm_known, extrapolate=False):
    """A callable lg n -> lg M_cut from tabulated (lg n, lg M_cut) pairs (linear in lg n inside the table; outside it NaN by
    default (extrapolate_bias then raises), or the linear continuation of the end segments when extrapolate=True)."""
    lgn_known = np.asarray(lgn_known, float)
    lgm_known = np.asarray(lgm_known, float)
    ok = np.isfinite(lgn_known) & np.isfinite(lgm_known)
    o = np.argsort(lgn_known[ok])
    x, y = lgn_known[ok][o], lgm_known[ok][o]

    def f(lgn):
        lgn = np.atleast_1d(np.asarray(lgn, float))
        out = np.interp(lgn, x, y)
        if not extrapolate:
            out = np.where((lgn < x[0] - 1e-9) | (lgn > x[-1] + 1e-9), np.nan, out)
        if extrapolate:
            lo = lgn < x[0]
            if lo.any():
                s = (y[1] - y[0]) / (x[1] - x[0])
                out[lo] = y[0] + s * (lgn[lo] - x[0])
            hi = lgn > x[-1]
            if hi.any():
                s = (y[-1] - y[-2]) / (x[-1] - x[-2])
                out[hi] = y[-1] + s * (lgn[hi] - x[-1])
        return out
    return f
