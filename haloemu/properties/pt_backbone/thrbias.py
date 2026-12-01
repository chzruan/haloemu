# Copied from ptbackbone ptbb/emu/thrbias.py (commit 2472e67, sha256 2e0aa6da6bc127a3697e1e66c128e683d460d5c768e426192df649242efb80fd) for haloemu's pt emulators
# (haloemu/properties/pt_backbone/thrbias.py; the transplant of the table emulator, 2026-11-19). Only the import lines marked below were changed (relative
# imports inside this subpackage); nothing else was edited. Origin: ptbackbone.
"""Emulators of the density-threshold best-fit bias (EMU_thr, 2026-11-07; thr-v1.1 after the review round
reviews/2026-11-07): the Eulerian b1 of the cumulative top-N samples at the 28 number-density levels lg n = -2.905 ...
-5.542 and the const-law counterterm amplitude alpha0, as functions of the cosmology theta, one emulator per gravity
(LCDM: theta = (Omega_m, h, n_s, S_8); fRn1: + logf_R0). With them the large-scale xi_hh(r >= 30 h^-1 Mpc | n_i, n_j) of
any pair of levels follows from the PT backbone: xi = beta_i T beta_j + alpha0 C - 1 with beta = (1, b1L, b2L(b1L), 0, 0),
b1L = b1E - 1 (scripts/g_thr_nbar.py).

Training data: the const-law PT fits (scripts/g_thr_nbar.py layout; scripts/emu_thr_bias.py --run, default
reports/G_thr_nbar28hc_<gravity>/results.json) of models 1-64 (5 boxes each; model 1 lacks the two densest levels, which
are MASKED, not filled) on the per-box xi carrying halocat's seed correction release v2 (hybrid_xi_ratio) for both
gravities (USER REQUIREMENT 2026-11-07). Noise: the scatter of the same fit over the 20 disjoint 5-box sets of the
gravity's fiducial (reports/G_thr_nbar28_<gravity>_fidsets): the fractional b1E scatter per level f_l and its correlation
across levels (the nested samples share haloes; shrunk toward the nested-sample model rho_ij = sqrt(N_j / N_i)), the
alpha0 scatter; scaled per model by a FRACTIONAL noise scale t_m (the model's median sigma_5 / |xi| of the autos at 30-60
over the fiducial control unit's; review 2026-11-07 methodology M2) and by one multiplier per level class (kappa_hybrid
for the levels lg n >= -4.2 whose pairs carry halocat's hybrid construction, kappa_ratioq for the others; review code M1 /
methodology M1), fitted by the marginal likelihood of the whole residual (fit_kappa).

Design (v1.1; the mass-bin backbone-bias emulator of mgrid-v1.1, ptbb.emu.core.PerBinEmulator, carried to levels):
  ln b1E(l, theta) = design(l, theta) . c          a low-order polynomial in the scaled level coordinate l (lg n) and
                                                   theta, by GENERALISED least squares with the noise covariance;
  residual R[m, l] = ln b1E - mean                 whitened by the Cholesky factor of the noise covariance Sigma =
                                                   diag(kappa f) Corr diag(kappa f) (noise-adjusted PCA: the coefficient
                                                   noise is then t_m^2 I, consistent with independent GPs), SVD across
                                                   levels, K components;
  coefficient c_k(theta) = GP in theta (ARD RBF)   one GP per component with the FIXED noise variance t_m^2 per model
                                                   (masked rows: the GLS covariance) plus a free white-noise term; a
                                                   component whose fixed noise exceeds cap_noise x its coefficient
                                                   variance is flagged and its noise capped (never inert by construction);
  b1E = exp(mean + sum_k c_k V_k)                  with V = Vt L^T the basis in the fractional metric;
  alpha0 = polynomial in theta + GP with the fixed noise (kappa_a sigma_alpha0 t_m)^2, kappa_a by the marginal likelihood.
  Errors: predict_bias(var=True) returns the LOO-CALIBRATED error (the held-out rms per level of the interior models,
  stored by the training script, added in quadrature to the GP's own variance); it excludes the error common to all
  training models (the one seed set and the correction's reference), which only the fiducial tests see.
  The fRn1 emulator can also be a PRODUCT: the LCDM emulator at theta4 times a ratio emulator trained on the paired
  per-model ratios b1E(fRn1 m) / b1E(LCDM m) (review science M1); predict_bias dispatches on S['kind']. The ratio state
  may use a subset of the theta components (S['input_cols']) and may carry pseudo-data rows (the physical limit
  ratio -> 1 as |f_R0| -> 0; S['pseudo_rows'] in the record), see scripts/emu_thr_bias.py --stage ratio-variants (2026-11-08).
`train` returns a plain dict (numpy arrays, lists, scalars) that pickles as a FINAL artifact (ptbb.emu.final
conventions); `predict_bias(S, theta)` and `predict_xi(S, theta, T, C, ...)` evaluate it; both refuse a theta outside the
training range (check_range).
"""
from __future__ import annotations

import os
import threading
import warnings
from collections import OrderedDict

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize

from .pieces import gp_kern, scale_theta  # haloemu: relative import (the same functions as ptbb/emu/core.py)
from .pieces import b2_lazeyras_lagrangian  # haloemu: relative import (the same function as ptbb/fit/core.py)

THETA_KEYS = {"LCDM": ("Omega_m", "h", "n_s", "S_8"), "fRn1": ("Omega_m", "h", "n_s", "S_8", "logf_R0")}
# mean designs: (max power of l alone, max power of l multiplying t_i, max power of l multiplying t_i t_j; -1 = none)
SPECS = {"l3_t1": (3, 1, -1), "l3_t1l2": (3, 2, -1), "l3_t2": (3, 2, 0), "l3_t3": (3, 3, 0), "l3_t2l1": (3, 2, 1), "l3_t2l": (3, 3, 3),
         "l4_t2": (4, 2, 0), "l4_t2l1": (4, 2, 1), "l2_t1": (2, 1, -1)}
DEFAULT_SPEC = "l4_t2l1"
LGN_HYBRID = -4.2       # halocat v2 above 29.556 h^-1 Mpc: hybrid for the pairs whose both levels have lg n >= -4.2
KAPPA_GRID = (0.2, 0.3, 0.45, 0.65, 1.0, 1.5)
KAPPA_A_GRID = (0.05, 0.07, 0.1, 0.14, 0.2, 0.3, 0.45, 0.65, 1.0, 1.5)


class RangeError(ValueError):
    """theta (or the level coordinate) outside the emulator's training range."""


# ---------------------------------------------------------------- design matrices
def mean_design(u, x, spec, phi_pow=2):
    """Rows for the mean model: u [n] the scaled level coordinate, x [n, d] the scaled theta; spec from SPECS (or a
    tuple (P, a, b)): u^p (p <= P), t_i u^p (p <= a), t_i t_j u^p (i <= j, p <= b). phi_pow > 2 (fRn1, d = 5): the
    LAST theta component (logf_R0) also enters as phi^p and phi^p u for 3 <= p <= phi_pow (the non-monotonic
    lg|f_R0| dependence of the fixed-density bias; review science M1)."""
    P, a, b = SPECS[spec] if isinstance(spec, str) else spec
    u = np.asarray(u, float)
    x = np.atleast_2d(np.asarray(x, float))
    d = x.shape[1]
    cols = [u**p for p in range(P + 1)]
    for p in range(a + 1):
        cols += [x[:, i] * u**p for i in range(d)]
    for p in range(b + 1):
        cols += [x[:, i] * x[:, j] * u**p for i in range(d) for j in range(i, d)]
    for p in range(3, int(phi_pow) + 1):
        cols += [x[:, -1] ** p, x[:, -1] ** p * u]
    return np.stack(cols, 1)


def theta_poly(x, deg):
    """1, t_i, t_i t_j (deg 0, 1, 2) of the scaled theta rows x [n, d]."""
    x = np.atleast_2d(np.asarray(x, float))
    d = x.shape[1]
    cols = [np.ones(x.shape[0])]
    if deg >= 1:
        cols += [x[:, i] for i in range(d)]
    if deg >= 2:
        cols += [x[:, i] * x[:, j] for i in range(d) for j in range(i, d)]
    return np.stack(cols, 1)


# ---------------------------------------------------------------- GP with a fixed per-point noise variance
def gp_fit_noise(t, y, nv, sn2_floor=None, ls_bounds=(0.1, 10.0)):
    """One GP in theta on y [n] (ARD RBF, signal variance sf2, FIXED noise variances nv [n] plus a free white noise
    sn2 >= sn2_floor), hyperparameters by the marginal likelihood (L-BFGS-B, two starts). Returns the plain state used
    by gp_pred_noise (t, alpha, hyperparameters, the training noise, the minimised nll up to constants)."""
    t, y, nv = np.asarray(t, float), np.asarray(y, float), np.asarray(nv, float)
    n, d = t.shape
    v = max(float(np.var(y)), 1e-12)
    nvm = float(np.mean(nv))
    floor = 1e-4 * v if sn2_floor is None else float(sn2_floor)

    def unpack(h):
        return np.exp(h[:d]), np.exp(h[d]), np.exp(h[d + 1])

    def nll(h):
        ls, sf2, sn2 = unpack(h)
        try:
            c = cho_factor(sf2 * gp_kern(t, t, ls) + np.diag(nv + sn2 + 1e-9 * sf2), lower=True)
        except np.linalg.LinAlgError:
            return 1e30
        return 0.5 * float(y @ cho_solve(c, y)) + float(np.sum(np.log(np.diag(c[0]))))
    lo_s = np.log(max(v - nvm, 1e-3 * v)) - 6
    bnds = [(np.log(ls_bounds[0]), np.log(ls_bounds[1]))] * d + [(lo_s, np.log(v) + 3), (np.log(floor), np.log(v) + 2)]
    sf0 = max(v - nvm, 0.3 * v)
    best = min((minimize(nll, np.r_[np.full(d, np.log(l0)), np.log(sf0), np.log(max(0.1 * v, floor))], method="L-BFGS-B",
                         bounds=bnds) for l0 in (0.5, 1.5)), key=lambda o: o.fun)
    ls, sf2, sn2 = unpack(best.x)
    Kf = sf2 * gp_kern(t, t, ls) + np.diag(nv + sn2 + 1e-9 * sf2)
    c = cho_factor(Kf, lower=True)
    return {"ls": ls, "sf2": float(sf2), "sn2": float(sn2), "t": t, "alpha": cho_solve(c, y), "nv": nv,
            "Kinv": cho_solve(c, np.eye(n)), "nll": float(best.fun), "sf2_at_lower_bound": bool(np.log(sf2) < lo_s + 1e-6),
            "ls_at_bound": [bool(abs(np.log(l_) - np.log(ls_bounds[0])) < 1e-6 or abs(np.log(l_) - np.log(ls_bounds[1])) < 1e-6) for l_ in ls],
            "ls_bounds": [float(ls_bounds[0]), float(ls_bounds[1])]}


def gp_pred_noise(g, tn, var=False):
    """Posterior mean (and variance, without the white noise) at the scaled theta rows tn [m, d]."""
    tn = np.atleast_2d(np.asarray(tn, float))
    ks = g["sf2"] * gp_kern(tn, g["t"], g["ls"])
    mu = ks @ g["alpha"]
    if not var:
        return mu
    v = g["sf2"] - np.einsum("ij,jk,ik->i", ks, g["Kinv"], ks)
    return mu, np.maximum(v, 0.0)


# ---------------------------------------------------------------- noise helpers
def noise_scale_frac(sig, xi, r_mid, sel, autos, r_lo=30.0, r_hi=60.0):
    """A unit's fractional xi noise: the median over its autos and the fit bins with r_lo <= r < r_hi of sigma_5 / |xi|.
    t_m = noise_scale_frac(model) / noise_scale_frac(the fiducial's 5-box control unit) is the per-model multiplier of
    the fidsets' fractional b1E scatter (review 2026-11-07 methodology M2: the absolute variance ratio s_m is
    anti-correlated with the fractional noise it stands for)."""
    s = np.asarray(sel, bool) & (np.asarray(r_mid) >= r_lo) & (np.asarray(r_mid) < r_hi)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = (np.asarray(sig, float) / np.abs(np.asarray(xi, float)))[np.asarray(autos, bool)][:, s]
    return float(np.nanmedian(q))


def nested_corr(N):
    """The shot-noise correlation of nested cumulative samples: rho_ij = sqrt(N_j / N_i) for N_j <= N_i (the sparser
    sample is a subset of the denser one)."""
    N = np.asarray(N, float)
    return np.sqrt(np.minimum(N[:, None], N[None, :]) / np.maximum(N[:, None], N[None, :]))


def shrink_corr(corr, target, lam=0.5):
    """(1 - lam) corr + lam target (review 2026-11-07 code m2: the 28 x 28 correlation from 20 sets has rank <= 19)."""
    C = (1 - lam) * np.asarray(corr, float) + lam * np.asarray(target, float)
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 1.0)
    return C


def lw_shrink_corr(rel):
    """Ledoit-Wolf (2004) shrinkage of the sample correlation of the rows of rel [n_sets, nl] toward the identity: the
    intensity lam* = min(1, sum_ij Var(s_ij) / sum_{i != j} s_ij^2) estimated from the sets (review 2026-11-08 emu M2: the
    paired-ratio noise is nearly diagonal; the nested-sample target of the unpaired b1E does not fit it). Returns (C, lam)."""
    X = np.asarray(rel, float)
    X = (X - X.mean(0)) / X.std(0, ddof=1)
    n = X.shape[0]
    S = X.T @ X / n
    off = ~np.eye(S.shape[0], dtype=bool)
    var_s = np.zeros_like(S)
    for k in range(n):
        var_s += (np.outer(X[k], X[k]) - S) ** 2
    var_s /= n**2
    lam = float(min(1.0, max(0.0, var_s[off].sum() / (S[off] ** 2).sum())))
    C = (1 - lam) * S + lam * np.eye(S.shape[0])
    C = 0.5 * (C + C.T)
    np.fill_diagonal(C, 1.0)
    return C, lam


def paired_ratio_noise(sets_num, sets_den, labels, exclude=("fs1-5",)):
    """The seed-paired noise of a fitted b1E ratio from two suites' disjoint 5-box sets with shared seeds: per level the
    fractional scatter (ddof 1) of ratio_j = b1E_num(set j) / b1E_den(set j) over the sets not in `exclude` (set 1 holds
    the unpaired F5n1 / F6n1 box 1), its raw correlation across levels, and the relative ratios. Returns
    (noise_frac [nl], corr_raw [nl, nl], rel [n_sets, nl], labels_used)."""
    keep = [i for i, lab in enumerate(labels) if lab not in exclude]
    rat = np.asarray(sets_num, float)[keep] / np.asarray(sets_den, float)[keep]
    rel = rat / rat.mean(0)
    return rel.std(0, ddof=1), np.corrcoef(rel.T), rel, [labels[i] for i in keep]


def lgf_noise_scale(lgf, ratio_at_minus6, lo=-6.0, hi=-5.0):
    """The per-twin scale of the paired noise against its F5n1 value: 1 at lg|f_R0| >= hi (-5, F5n1), ratio_at_minus6 at
    lg|f_R0| <= lo (-6, F6n1: the F6n1 / F5n1 paired-noise ratio), linear in lg|f_R0| between (review 2026-11-08 emu M1; a
    scalar per twin: the level shape stays F5n1's, since the whitening basis is shared across rows)."""
    x = np.clip((np.asarray(lgf, float) - lo) / (hi - lo), 0.0, 1.0)
    return ratio_at_minus6 + (1.0 - ratio_at_minus6) * x


# ---------------------------------------------------------------- training
def train(TH, B, A0, lgn, *, noise_frac, corr, a0_noise, scale=None, coord=None, spec=DEFAULT_SPEC, K=3, log=True,
          a0_deg=1, idx=None, record=None, kappa=(1.0, 1.0), kappa_a=1.0, level_class=None, phi_pow=2, cap_noise=0.9,
          corr_shrink=None, mean_weights="diag", ls_bounds=(0.1, 10.0), smooth_deg=None):
    """Train the two emulators.
    TH [n, d] theta rows; B [n, nl] b1E per level (NaN = not measured); A0 [n] alpha0; lgn [nl] the levels (densest
    first); noise_frac [nl] fractional 5-box scatter of b1E per level (fiducial sets); corr [nl, nl] its correlation
    across levels; a0_noise: 5-box scatter of alpha0; scale [n] per-model FRACTIONAL noise multiplier t_m (default 1);
    coord [n, nl]: level coordinate per model and level instead of lg n (NaN where B is); spec: the mean design (SPECS);
    K: PCA components (0 = mean only); log: emulate ln b1E (else b1E with relative residuals); a0_deg: degree of the
    alpha0 polynomial mean; idx: training rows (default all); kappa = (kappa_hybrid, kappa_ratioq): the noise
    multipliers of the two level classes (level_class [nl] bool, True = hybrid, default lgn >= LGN_HYBRID); kappa_a:
    the alpha0 noise multiplier; phi_pow: extra powers of the last theta component in the mean (fRn1); cap_noise: cap of
    the fixed noise of a component at this fraction of its coefficient variance (flagged); corr_shrink: (target, lam)
    to shrink the correlation; mean_weights: 'diag' (the mean by weighted least squares with 1 / (kappa f_l t_m), the
    residual being mostly cosmology dependence rather than noise, which the leave-one-out prefers) or 'gls' (the full
    noise covariance); ls_bounds: the GP length-scale bounds in scaled theta units (default (0.1, 10); the fit flags a
    length scale at a bound in S['gp_ls_at_bound']); smooth_deg (thr-v2.3, 2026-11-15; physics review of velthr v4, P-2): the
    residuals are projected onto the Legendre polynomials of degree <= smooth_deg in the scaled level coordinate (in the whitened
    metric) before the PCA, so every component V_k is that smooth in lg n (nested samples share most of their haloes: the bias of
    neighbouring levels cannot jump; without it the f(R) ratio's components carried the fits' level-to-level noise, 4-30x the LCDM
    emulator's second differences); the coordinate must be lg n (coord None). Returns the plain state dict (with 'nll_total', the
    marginal-likelihood objective of the noise multipliers, see fit_kappa)."""
    TH, B, A0, lgn = (np.asarray(a, float) for a in (TH, B, A0, lgn))
    n, nl = B.shape
    idx = np.arange(n) if idx is None else np.asarray(idx, int)
    scale = np.ones(n) if scale is None else np.asarray(scale, float)
    f = np.asarray(noise_frac, float)
    corr = np.asarray(corr, float)
    if corr_shrink is not None:
        corr = shrink_corr(corr, corr_shrink[0], corr_shrink[1])
    cls = (lgn >= LGN_HYBRID) if level_class is None else np.asarray(level_class, bool)
    kap = np.where(cls, float(kappa[0]), float(kappa[1]))
    fe = kap * f                                                 # effective fractional noise per level
    Sig = fe[:, None] * corr * fe[None, :]
    lo, hi = TH[idx].min(0), TH[idx].max(0)
    xt = scale_theta(TH[idx], lo, hi)
    ok = np.isfinite(B)
    if coord is not None:
        ok &= np.isfinite(np.asarray(coord, float))
    U = np.broadcast_to(lgn[None], (n, nl)) if coord is None else np.asarray(coord, float)
    ulo, uhi = float(np.nanmin(U[idx][ok[idx]])), float(np.nanmax(U[idx][ok[idx]]))
    us = 2 * (U - ulo) / (uhi - ulo) - 1
    spec_t = tuple(SPECS[spec] if isinstance(spec, str) else spec)
    # ---- per-row whitening (complete rows share L; masked rows use the sub-block)
    L = cholesky(Sig, lower=True)
    Linv = solve_triangular(L, np.eye(nl), lower=True)
    rows = []                                                    # (a, meas mask, Linv of the block, X, y)
    for a, i in enumerate(idx):
        m_ = ok[i]
        Lb = Linv if m_.all() else solve_triangular(cholesky(Sig[np.ix_(m_, m_)], lower=True), np.eye(int(m_.sum())), lower=True)
        X = mean_design(us[i][m_], np.repeat(xt[a][None], int(m_.sum()), 0), spec_t, phi_pow)
        y = np.log(B[i][m_]) if log else B[i][m_]
        rows.append((a, m_, Lb, X, y))
    # ---- the mean: weighted least squares (diag: 1 / (kappa f_l t_m); gls: the noise covariance per row, scaled by t_m)
    if mean_weights == "gls":
        Xw = np.concatenate([(Lb @ X) / scale[idx[a]] for a, m_, Lb, X, y in rows])
        yw = np.concatenate([(Lb @ y) / scale[idx[a]] for a, m_, Lb, X, y in rows])
    else:
        Xw = np.concatenate([X / (fe[m_] * scale[idx[a]])[:, None] for a, m_, Lb, X, y in rows])
        yw = np.concatenate([y / (fe[m_] * scale[idx[a]]) for a, m_, Lb, X, y in rows])
    if not log:                                                  # absolute noise of b1E = fractional x b1E (diagonal approx.)
        wB = np.concatenate([1.0 / B[idx[a]][m_] for a, m_, Lb, X, y in rows])
        Xw, yw = Xw * wB[:, None], yw * wB
    c, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    S = {"kind": "direct", "theta_lo": lo, "theta_hi": hi, "lgn": lgn, "u_lo": ulo, "u_hi": uhi, "coord": "lgn" if coord is None else "coord",
         "spec": spec, "spec_tuple": list(spec_t), "phi_pow": int(phi_pow), "log": bool(log), "K": int(K), "coef": c,
         "noise_frac": f, "corr": corr, "kappa": [float(kappa[0]), float(kappa[1])], "level_class": cls, "noise_frac_eff": fe,
         "noise_cov": Sig, "L": L, "scale": scale[idx], "idx": idx, "n_levels": int(nl), "cap_noise": float(cap_noise), "mean_weights": mean_weights}
    # ---- residuals, whitened; noise-adjusted PCA on the complete rows
    mean_all = np.full((len(idx), nl), np.nan)
    R = np.full((len(idx), nl), np.nan)
    for a, m_, Lb, X, y in rows:
        mean_all[a, m_] = X @ c
        R[a, m_] = (y - X @ c) if log else (B[idx[a]][m_] / (X @ c) - 1.0)
    S["mean_train"], S["resid_train"] = mean_all, R
    full = np.isfinite(R).all(1)
    Rw_full = R[full] @ Linv.T                                   # [n_full, nl], unit noise per coordinate x t_m
    S["smooth_deg"] = None if smooth_deg is None else int(smooth_deg)
    if smooth_deg is not None and K > 0:
        if coord is not None:
            raise ValueError("smooth_deg needs the level coordinate lg n (coord None)")
        if K > int(smooth_deg) + 1:                              # review 2026-11-15 (REVIEW_THR23_SS8 F3): the projected residuals have rank
            raise ValueError(f"K = {K} > smooth_deg + 1 = {int(smooth_deg) + 1}: the components beyond the polynomials' span would be "
                             "arbitrary null-space directions, not smooth in lg n")
        Aw = Linv @ np.polynomial.legendre.legvander(us[0], int(smooth_deg))   # the smooth basis, whitened [nl, d + 1]
        Pw = Aw @ np.linalg.pinv(Aw)                             # the orthogonal projector onto it in the whitened metric (symmetric)
        Rw_full = Rw_full @ Pw                                   # rows in span(Aw): the components V = Vt L^T are polynomials in lg n
    quad_rest = np.zeros(len(idx))                               # the whitened residual power outside the K components
    if K > 0:
        _, sv, Vt = np.linalg.svd(Rw_full, full_matrices=False)
        Vt = Vt[:K]
        V = Vt @ L.T                                             # basis in the fractional metric: R ~ c . V
        S["pca_Vw"], S["pca_V"] = Vt, V
        S["pca_ev"] = (sv**2 / np.sum(sv**2))[:min(8, sv.size)]
        Ctr = np.zeros((len(idx), K))
        Ncov = np.zeros((len(idx), K, K))                         # coefficient noise covariance per row (unit scale)
        for a, m_, Lb, X, y in rows:
            if m_.all():
                Ctr[a] = Vt @ (Linv @ R[a])
                Ncov[a] = np.eye(K)
                quad_rest[a] = float(np.sum((Linv @ R[a]) ** 2) - np.sum(Ctr[a] ** 2))
            else:                                                # masked levels (model 1): GLS on the measured ones
                Vm = V[:, m_]
                Wm = Lb.T @ Lb                                   # Sigma_mm^-1
                G = Vm @ Wm @ Vm.T
                Gi = np.linalg.inv(G)
                Ctr[a] = Gi @ (Vm @ Wm @ R[a][m_])
                Ncov[a] = Gi
                rw = Lb @ R[a][m_]
                quad_rest[a] = float(np.sum(rw**2) - Ctr[a] @ G @ Ctr[a])
        S["coef_train"], S["coef_noise_cov"] = Ctr, Ncov
        gps, flags = [], {}
        for k in range(K):
            nv = scale[idx] ** 2 * Ncov[:, k, k]
            vc = float(np.var(Ctr[:, k]))
            if np.mean(nv) > cap_noise * vc:                     # review code M1: never an inert component by construction
                fac = cap_noise * vc / float(np.mean(nv))
                flags[str(k)] = {"mean_fixed_noise": float(np.mean(nv)), "coef_var": vc, "capped_by": fac}
                nv = nv * fac
            gps.append(gp_fit_noise(xt, Ctr[:, k], nv, ls_bounds=ls_bounds))
        S["gps"], S["noise_flags"] = gps, flags
        S["gp_sf2_at_bound"] = [bool(g["sf2_at_lower_bound"]) for g in gps]
        S["gp_ls_at_bound"] = [g["ls_at_bound"] for g in gps]
        S["ls_bounds"] = [float(ls_bounds[0]), float(ls_bounds[1])]
        nll_gp = float(sum(g["nll"] for g in gps))
    else:
        S["pca_Vw"], S["pca_V"], S["coef_train"], S["gps"], S["noise_flags"] = np.zeros((0, nl)), np.zeros((0, nl)), np.zeros((len(idx), 0)), [], {}
        S["gp_sf2_at_bound"], S["gp_ls_at_bound"], S["ls_bounds"] = [], [], [float(ls_bounds[0]), float(ls_bounds[1])]
        for a, m_, Lb, X, y in rows:
            quad_rest[a] = float(np.sum((Lb @ R[a][m_]) ** 2))
        nll_gp = 0.0
    # the marginal-likelihood objective of the noise multipliers (fit_kappa): the K GPs + the remaining whitened
    # coordinates as pure noise t_m^2 + the Jacobian of the whitening (sum of log kappa over the measured levels)
    n_meas = np.array([int(m_.sum()) for a, m_, Lb, X, y in rows])
    logkap = np.array([float(np.sum(np.log(kap[m_]))) for a, m_, Lb, X, y in rows])
    S["nll_total"] = float(nll_gp + 0.5 * np.sum(quad_rest / scale[idx] ** 2) + np.sum(logkap)
                           + 0.5 * np.sum((n_meas - K) * np.log(scale[idx] ** 2)))
    S["quad_rest_mean"] = float(np.mean(quad_rest / scale[idx] ** 2 / np.maximum(n_meas - K, 1)))
    # ---- alpha0: polynomial mean + GP with the fixed noise
    Fa = theta_poly(xt, a0_deg)
    nva = (float(kappa_a) * float(a0_noise) * scale[idx]) ** 2
    wa = 1.0 / np.sqrt(nva)
    ca, *_ = np.linalg.lstsq(Fa * wa[:, None], A0[idx] * wa, rcond=None)
    ra = A0[idx] - Fa @ ca
    S["alpha0"] = {"deg": int(a0_deg), "coef": ca, "noise": float(a0_noise), "kappa_a": float(kappa_a), "gp": gp_fit_noise(xt, ra, nva, ls_bounds=ls_bounds)}
    S["loo_sigma_frac"] = np.full(nl, np.nan)                     # set by the training script after the leave-one-out
    S["loo_sigma_alpha0"] = float("nan")
    S["record"] = record or {}
    return S


def fit_kappa(grid=KAPPA_GRID, grid_a=None, **kw):
    """The noise multipliers (kappa_hybrid, kappa_ratioq) by the minimum of train(...)['nll_total'] over grid x grid, and
    kappa_a by the alpha0 GP's marginal likelihood over grid_a (default grid). Returns (kappa, kappa_a, table)."""
    tab = []
    best = None
    for kh in grid:
        for kq in grid:
            S = train(kappa=(kh, kq), **kw)
            tab.append({"kappa": [kh, kq], "nll_total": S["nll_total"], "flags": list(S["noise_flags"].keys()), "quad_rest_mean": S["quad_rest_mean"]})
            if best is None or S["nll_total"] < best[0]:
                best = (S["nll_total"], (kh, kq))
    taba = []
    besta = None
    for ka in (KAPPA_A_GRID if grid_a is None else grid_a):
        S = train(kappa=best[1], kappa_a=ka, **kw)
        taba.append({"kappa_a": ka, "nll": S["alpha0"]["gp"]["nll"]})
        if besta is None or S["alpha0"]["gp"]["nll"] < besta[0]:
            besta = (S["alpha0"]["gp"]["nll"], ka)
    return best[1], besta[1], {"grid": list(grid), "table": tab, "best": {"kappa": list(best[1]), "nll_total": best[0]},
                               "alpha0": {"table": taba, "best": {"kappa_a": besta[1], "nll": besta[0]}}}


# ---------------------------------------------------------------- prediction
def in_range(S, theta, tol=1e-9):
    """True when every theta component lies within the training range [theta_lo, theta_hi]."""
    th = np.asarray(theta, float)
    return bool(np.all(th >= np.asarray(S["theta_lo"]) - tol) and np.all(th <= np.asarray(S["theta_hi"]) + tol))


def _check(S, theta, check_range):
    if check_range == "ignore" or in_range(S, theta):
        return
    msg = (f"theta {np.asarray(theta, float).tolist()} outside the training range lo {np.asarray(S['theta_lo']).tolist()} "
           f"hi {np.asarray(S['theta_hi']).tolist()} (the mean is a quartic / quadratic polynomial: no extrapolation)")
    if check_range == "raise":
        raise RangeError(msg)
    warnings.warn(msg, RuntimeWarning, stacklevel=3)


def _inputs(S, theta):
    """The state's own inputs out of the full theta (S['input_cols']: a state trained on a subset of the components)."""
    theta = np.asarray(theta, float)
    cols = S.get("input_cols")
    return theta[np.asarray(cols, int)] if (cols is not None and theta.size != len(cols)) else theta


def _direct(S, theta, coord, use_gp, check_range):
    """(b1E, alpha0, GP fractional variance per level, GP variance of alpha0) of a direct state. A state trained on a
    subset of the theta components (S['input_cols'], e.g. the ratio emulator on (Omega_m, S_8, logf_R0)) takes the full
    theta and selects its inputs."""
    theta = _inputs(S, theta)
    _check(S, theta, check_range)
    x = scale_theta(theta, S["theta_lo"], S["theta_hi"])[None]
    lgn = np.asarray(S["lgn"], float)
    nl = lgn.size
    u = lgn if S["coord"] == "lgn" else np.asarray(coord, float)
    if u is None or np.asarray(u).size != nl:
        raise ValueError("this emulator needs the level coordinate per level (coord)")
    us = 2 * (u - S["u_lo"]) / (S["u_hi"] - S["u_lo"]) - 1
    mean = mean_design(us, np.repeat(x, nl, 0), tuple(S["spec_tuple"]), int(S.get("phi_pow", 2))) @ np.asarray(S["coef"])
    K = int(S["K"])
    g = np.zeros(nl)
    vln = np.zeros(nl)
    if use_gp and K > 0:
        V = np.asarray(S["pca_V"])
        for k in range(K):
            mu_k, v_k = gp_pred_noise(S["gps"][k], x, var=True)
            g = g + mu_k[0] * V[k]
            vln = vln + v_k[0] * V[k] ** 2
    b1E = np.exp(mean + g) if S["log"] else mean * (1 + g)
    vfrac = vln if S["log"] else vln / np.maximum(b1E, 1e-12) ** 2
    a0, va = _alpha0(S, x, use_gp)
    return b1E, a0, vfrac, va


def _alpha0(S, x, use_gp):
    A = S["alpha0"]
    a0 = float((theta_poly(x, int(A["deg"])) @ np.asarray(A["coef"]))[0])
    va = 0.0
    if use_gp:
        mu_a, va_ = gp_pred_noise(A["gp"], x, var=True)
        a0 += float(mu_a[0])
        va = float(va_[0])
    return a0, va


def _with_loo(S, b1E, a0, vfrac, va, var):
    if not var:
        return b1E, a0
    nl = b1E.size
    loo = np.asarray(S.get("loo_sigma_frac", np.full(nl, np.nan)), float)
    sig_frac = np.sqrt(vfrac + np.where(np.isfinite(loo), loo**2, 0.0))
    la = S.get("loo_sigma_alpha0", float("nan"))
    la = float(la) if la is not None else float("nan")
    return b1E, a0, sig_frac, float(np.sqrt(va + (la**2 if np.isfinite(la) else 0.0)))


# ---------------------------------------------------------------- the anchored form (thr-v2.0, 2026-11-11)
# b1E(n; theta) = R(nu, theta) x b_T10(> M_AM(n, theta); theta): the number-weighted cumulative Tinker et al. (2010) bias above the
# abundance-matched mass cut of the density (the Tinker et al. 2008 mass function; ptbb.emu.thrext.TinkerAnchor), times a smooth ratio
# R, a low-order polynomial in the cut's peak height nu and theta fitted to the training fits (train() with the target B / b_T10, the
# coordinate nu and K = 0: no PCA components, no Gaussian process). USER DECISION 2026-11-11 ("Smooth ratio form"): on halocat's seed
# correction release v3 the flexible form fits the five boxes' sample noise at the sparse levels (2 % at the fiducial, -5 % at the
# sparsest level); the smooth form gives 0.4 % there and has no free component per level. The anchor needs the cosmology's linear
# P(k): at prediction from ptbb.emu.runtime.linear_pk (CAMB, about 5 s, cached), or passed in.
_ANCHORS = OrderedDict()
_ANCHOR_LOCK = threading.RLock()
ANCHOR_CACHE_MAX = 256       # anchors kept (least recently used dropped): about 56 kB each


ANCHOR_SOURCES = ("camb", "tabemu")


def anchor_at(theta, z, delta_mean=263.4, source="camb"):
    """The TinkerAnchor of the LCDM cosmology theta[:4] at redshift z from the linear P(k) of `source`: 'camb' (default) the runtime
    linear P(k) (CAMB, about 5 s for a new cosmology; it uses the threads OMP_NUM_THREADS allows); 'tabemu' the table emulator's
    (ptbb.tabemu.api.linear_pk: milliseconds, inside the tabemu design box; reports/TABEMU_20261118.md part B). Cached per
    (theta[:4], z, delta_mean, source), the ANCHOR_CACHE_MAX most recently used (the 'camb' key is the one it always was)."""
    from . import runtime, thrext  # haloemu: relative import
    from .theory_linear import growth  # haloemu: relative import
    if source not in ANCHOR_SOURCES:
        raise ValueError(f"source {source!r}: one of {ANCHOR_SOURCES}")
    th = np.asarray(theta, float)[:4]
    key = tuple(np.round(th, 12).tolist()) + (float(z), float(delta_mean)) + (() if source == "camb" else (source,))
    with _ANCHOR_LOCK:
        if key in _ANCHORS:
            _ANCHORS.move_to_end(key)
            return _ANCHORS[key]
    if source == "tabemu":
        from . import tabemu_api as api  # haloemu: relative import
        k, pk = api.linear_pk(th, "emulated")
    else:
        k, pk = runtime.linear_pk(th)
    om = float(th[0])
    D = growth(1.0 / (1.0 + z), om, 1.0 - om) / growth(1.0, om, 1.0 - om)
    return _cache_anchor(key, thrext.TinkerAnchor(k, pk * D ** 2, om, z, delta_mean))


def _cache_anchor(key, anchor):
    """Store an anchor, dropping the least recently used beyond ANCHOR_CACHE_MAX; returns it."""
    with _ANCHOR_LOCK:
        _ANCHORS[key] = anchor
        _ANCHORS.move_to_end(key)
        while len(_ANCHORS) > ANCHOR_CACHE_MAX:
            _ANCHORS.popitem(last=False)
    return anchor


def clear_anchors(source: str = None) -> None:
    """Drop the cached anchors of one source ('camb' | 'tabemu'; None: all). ptbb.tabemu.api.clear_cache drops the 'tabemu' ones."""
    with _ANCHOR_LOCK:
        for key in list(_ANCHORS):
            src = key[-1] if isinstance(key[-1], str) else "camb"
            if source is None or src == source:
                del _ANCHORS[key]


def anchor_of(S, theta, source="camb"):
    """The anchor an anchored state (or the anchored LCDM part of a product state) wants at theta, from `source` (anchor_at); None for
    a state that takes no anchor. Pass it as predict_bias(..., anchor=...)."""
    A = S["lcdm"] if S.get("kind") == "product" else S
    if A.get("kind") != "anchored":
        return None
    return anchor_at(theta, A["anchor"]["z"], A["anchor"]["delta_mean"], source)


def check_anchor(S, theta, anchor, rtol=1e-6):
    """Raise ValueError when a caller's anchor is not the one of theta and of the anchored state S: its Omega_m against theta[0], its
    redshift and overdensity against S['anchor'] (an anchor of another cosmology would change b1E on the trained levels silently)."""
    want = (float(np.asarray(theta, float)[0]), float(S["anchor"]["z"]), float(S["anchor"]["delta_mean"]))
    have = (float(anchor.omega_m), float(anchor.z), float(anchor.Delta))
    for name, w, h in zip(("Omega_m", "z", "Delta"), want, have):
        if abs(h - w) > rtol * max(1.0, abs(w)):
            raise ValueError(f"the anchor passed in has {name} = {h}, the state and theta want {w}")


def anchor_coords(anchor, lgn):
    """(b_T10(> M_AM) [nl], nu(M_AM) [nl]) of the densities 10^lgn: the anchor's cumulative bias above its abundance-matched cut and the
    cut's peak height."""
    mc = np.asarray(anchor.mcut_of_lgn(np.asarray(lgn, float)), float)
    return np.asarray(anchor.b_cum(mc), float), np.asarray(anchor.nu_of(mc), float)


def train_anchored(TH, B, A0, lgn, anchors, *, z, spec="l3_t2", **kw):
    """The anchored state from the training fits: anchors = one TinkerAnchor per row of TH (the LCDM cosmology of the row). kw: the
    noise inputs of train() (noise_frac, corr, a0_noise, scale, kappa, kappa_a, a0_deg, idx, ...). The state's 'inner' is the plain
    train() state of R against nu (K = 0); alpha0 is its alpha0 model, unchanged from the direct form."""
    lgn = np.asarray(lgn, float)
    cc = [anchor_coords(a, lgn) for a in anchors]
    BT, NU = np.array([c[0] for c in cc]), np.array([c[1] for c in cc])
    inner = train(TH, np.asarray(B, float) / BT, A0, lgn, coord=NU, spec=spec, K=0, **kw)
    return {"kind": "anchored", "inner": inner, "lgn": lgn, "theta_lo": inner["theta_lo"], "theta_hi": inner["theta_hi"], "K": 0, "spec": spec,
            "nu_range": [float(np.nanmin(NU)), float(np.nanmax(NU))],   # the trained envelope of the coordinate (information; not enforced)
            "anchor": {"z": float(z), "delta_mean": float(anchors[0].Delta), "delta_c": 1.686,
                       "bias": "Tinker et al. (2010), number-weighted above the cut with the Tinker et al. (2008) mass function",
                       "cut": "abundance matching: Tinker et al. (2008) n(> M) = n (TinkerAnchor.mcut_of_lgn)",
                       "linear_power": "the cosmology's LCDM linear P(k) at z (training: the stored IC tables x the LCDM growth; prediction: "
                                       "ptbb.emu.runtime.linear_pk x the LCDM growth; they agree to 0.04 % in b_T10)"}}


def _anchored(S, theta, anchor, use_gp, check_range):
    """(b1E, alpha0, var_frac, var_alpha0) of an anchored state: the inner ratio at the anchor's nu, times the anchor's bias."""
    theta = np.asarray(theta, float)
    _check(S["inner"], theta, check_range)                       # before the linear P(k) is computed
    if anchor is not None:
        check_anchor(S, theta, anchor)
    a = anchor if anchor is not None else anchor_at(theta, S["anchor"]["z"], S["anchor"]["delta_mean"])
    bt, nu = anchor_coords(a, S["lgn"])
    R, a0, vfrac, va = _direct(S["inner"], theta, nu, use_gp, check_range)
    return R * bt, a0, vfrac, va


def evaluate(S, theta, coord=None, use_gp=True, check_range="raise", anchor=None):
    """(b1E, alpha0, var_frac, var_alpha0) of a direct or an anchored state (not a product)."""
    if S.get("kind") == "anchored":
        return _anchored(S, theta, anchor, use_gp, check_range)
    return _direct(S, theta, coord, use_gp, check_range)


def predict_bias(S, theta, coord=None, use_gp=True, var=False, check_range="raise", anchor=None):
    """(b1E [nl], alpha0) at theta (in the order of the artifact record's theta_keys). coord [nl]: the level coordinate
    when S['coord'] != 'lgn'. anchor: the TinkerAnchor of theta[:4] for an ANCHORED state (S['kind'] == 'anchored', thr-v2.0, or a
    product whose LCDM part is anchored); default: built from the runtime linear P(k) (CAMB, cached per theta). With var also (sigma_frac [nl], sigma_alpha0): the LOO-calibrated fractional error of b1E
    per level and the error of alpha0 (the held-out rms stored by the training script, in quadrature with the GP
    variance; theta-independent apart from the GP term; the error common to all training models is NOT included).
    check_range: 'raise' (default: RangeError outside the training range), 'warn' or 'ignore'.
    A PRODUCT state (S['kind'] == 'product', the fRn1 emulator as LCDM x ratio) evaluates the LCDM emulator at theta[:4]
    times the ratio emulator at theta, with the alpha0 model of S['alpha0_state'] (the direct fRn1 emulator's)."""
    if S.get("kind") == "product":
        theta = np.asarray(theta, float)
        A = S["alpha0_state"]
        _check(S["ratio"], _inputs(S["ratio"], theta), check_range)   # the f(R) ranges before the LCDM part computes a linear P(k)
        _check(A, theta, check_range)
        bL, _, vL, _ = evaluate(S["lcdm"], theta[:4], None, use_gp, check_range, anchor)
        rho, _, vr, _ = _direct(S["ratio"], theta, None, use_gp, check_range)
        a0, va = _alpha0(A, scale_theta(theta, A["theta_lo"], A["theta_hi"])[None], use_gp)
        return _with_loo(S, bL * rho, a0, vL + vr, va, var)
    b1E, a0, vfrac, va = evaluate(S, theta, coord, use_gp, check_range, anchor)
    return _with_loo(S, b1E, a0, vfrac, va, var)


def beta_of(b1E):
    """(1, b1L, b2L(b1L), 0, 0) per level from the Eulerian b1 (scripts/g_thr_nbar.py beta_of)."""
    b1L = np.asarray(b1E, float) - 1.0
    b = np.zeros((b1L.size, 5))
    b[:, 0], b[:, 1] = 1.0, b1L
    b[:, 2] = b2_lazeyras_lagrangian(b1L)[0]
    return b


def all_pairs(nl):
    """(pi, pj) of all i <= j among nl levels, in the order of scripts/g_thr_nbar.py (j the sparser member)."""
    pi = np.array([i for i in range(nl) for j in range(i, nl)])
    pj = np.array([j for i in range(nl) for j in range(i, nl)])
    return pi, pj


def xi_from_bias(b1E, alpha0, T, C, pi, pj):
    """xi [npair, nr] = beta_i T beta_j + alpha0 C - 1 (the const law: alpha_AB = alpha0 for every pair)."""
    b = beta_of(b1E)
    return np.einsum("pi,ijr,pj->pr", b[pi], np.asarray(T), b[pj]) + float(alpha0) * np.asarray(C)[None] - 1.0


def predict_xi(S, theta, T, C, pairs=None, levels=None, r_sel=None, coord=None, use_gp=True, check_range="raise"):
    """The large-scale xi_hh of the threshold pairs at theta through the PT backbone: T [5, 5, nr], C [nr] are the
    cosmology's lattice LPT tables bin-averaged on the r grid (scripts/g_thr_nbar.py `tables`, or
    ptbb.emu.runtime.xi_tables with the product's edges). levels: positions (into the emulator's 28 levels, densest
    first) of the unit's levels (default all 28); pairs = (pi, pj) into that level list (default all i <= j); r_sel:
    boolean [nr] of the bins to return (default all; the emulator is validated on r >= 30 h^-1 Mpc only).
    Returns (xi [npair, nr_sel], b1E of the unit's levels, alpha0)."""
    b1E, a0 = predict_bias(S, theta, coord=coord, use_gp=use_gp, check_range=check_range)
    if levels is not None:
        b1E = b1E[np.asarray(levels, int)]
    pi, pj = all_pairs(b1E.size) if pairs is None else (np.asarray(pairs[0], int), np.asarray(pairs[1], int))
    xi = xi_from_bias(b1E, a0, T, C, pi, pj)
    if r_sel is not None:
        xi = xi[:, np.asarray(r_sel, bool)]
    return xi, b1E, a0


# ---------------------------------------------------------------- artifacts
def artifact_path(gravity, repo=None):
    repo = repo or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return os.path.join(repo, "reports", "EMU_thr", f"final_emulator_{gravity}.pkl")


def load(gravity, repo=None, check_sha=True):
    """The FINAL emulator of a gravity (reports/EMU_thr/final_emulator_<gravity>.pkl) as the plain state."""
    from .pieces import load_final  # haloemu: relative import (the same function as ptbb/emu/final.py)
    return load_final(artifact_path(gravity, repo), check_sha=check_sha)
