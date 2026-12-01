# Copied from ptbackbone ptbb/velthr/emulator.py (branch velthr-m10-grid59-20261121, commit 0f0c682, sha256 df08155a7b8c1fbe5ed93d3933d0bc9a322faa0e0ef42fc6c0ca3788f6165a61) for haloemu's pt threshold velocity emulators
# (haloemu/properties/pt_backbone/velthr_emulator.py; the transplant of the m10 emulator velthr-m10-v6-grid59, 2026-11-23). Only the import lines marked below were changed (relative
# imports inside this subpackage); nothing else was edited. Origin: <data>/scratch/ptbackbone-m10grid59-20261121
# (a worktree of ptbackbone).
"""Emulation across cosmologies of one velocity moment: the small-scale target D at the bin centres (ptbb.smallscale.emulator's
WeightEmulator: PCA of D / its typical error over the training cosmologies, each weight a linear mean in theta plus an ARD GP with a
nugget) and the backbone nuisance (m10: eps, alpha10; a linear mean in theta plus a GP per component), and the composition

    M_emu = T (M_ref + S D) + (1 - T) M_PT,    M_ref = w M_PT + (1 - w) M_lin   (M_PT with the emulated nuisance)

on the bins (D on the fit bins from its coefficients through the r^2-weighted bin averages; 0 beyond them, where T = 0).
The per-pair support floor (floor_of; scripts/vel_emulate.py --floor): below it D is not emulated, the floor bin's value continues
down (expand) and the cells are flagged (predict's "below_floor"). predict(): the moment at a cosmology from a saved emulator file alone.
c20 (2026-11-14): the same composition with c20's backbone and reference (ptbb.velthr.model), the nuisance (eps, alpha10, a_s0, a_s2,
28 plateaus) emulated together."""
from __future__ import annotations

import json

import numpy as np

from .smallscale_emulator import WeightEmulator, _design, gp_fit, gp_pred, load_emulator  # haloemu: relative import
from . import velthr_model as model  # haloemu: relative import
from . import velthr_pipeline as pipeline  # haloemu: relative import
from .velthr_settings import Settings  # haloemu: relative import


def interior_mask(TH, layers=1):
    """No parameter at the design minimum or maximum (the project's hold-out rule; scripts/smallscale_emulate.py interior_mask)."""
    out = np.ones(len(TH), bool)
    for j in range(TH.shape[1]):
        u = np.unique(np.round(TH[:, j], 10))
        lo, hi = u[layers - 1], u[-layers]
        out &= (np.round(TH[:, j], 10) > lo) & (np.round(TH[:, j], 10) < hi)
    return out


class NuisanceEmulator:
    """Y [cosmology, k] (the nuisance per cosmology) at TH: per component a linear mean in theta (scaled to [-1, 1]) and a GP on the
    residual."""

    def __init__(self, TH, Y):
        self.lo, self.hi = TH.min(0), TH.max(0)
        x = self.scale(TH)
        self.beta = np.linalg.lstsq(_design(x), Y, rcond=None)[0]
        R = Y - _design(x) @ self.beta
        self.gps = [gp_fit(x, R[:, k]) for k in range(Y.shape[1])]

    def scale(self, th):
        return 2 * (np.atleast_2d(th) - self.lo) / (self.hi - self.lo) - 1

    def predict(self, th):
        x = self.scale(th)
        return _design(x) @ self.beta + np.column_stack([gp_pred(g, x) for g in self.gps])

    def to_arrays(self, pre="nuis_"):
        return {pre + "lo": self.lo, pre + "hi": self.hi, pre + "beta": self.beta, pre + "t": self.gps[0]["t"],
                pre + "ls": np.array([g["ls"] for g in self.gps]), pre + "sf2": np.array([g["sf2"] for g in self.gps]),
                pre + "sn2": np.array([g["sn2"] for g in self.gps]), pre + "alpha": np.array([g["alpha"] for g in self.gps]),
                pre + "chol": np.array([g["chol"] for g in self.gps])}

    @classmethod
    def from_arrays(cls, d, pre="nuis_"):
        em = cls.__new__(cls)
        em.lo, em.hi, em.beta = (np.asarray(d[pre + k]) for k in ("lo", "hi", "beta"))
        t = np.asarray(d[pre + "t"])
        em.gps = [{"ls": d[pre + "ls"][k], "sf2": float(d[pre + "sf2"][k]), "sn2": float(d[pre + "sn2"][k]), "alpha": d[pre + "alpha"][k],
                   "chol": d[pre + "chol"][k], "t": t} for k in range(em.beta.shape[1])]
        return em


def weighted_completion(Zc, obs, iw2, k: int, lam: float = 1.0, n_iter: int = 500, tol: float = 1e-8):
    """The missing cells of Zc [n, c] (measured where obs, inverse variances iw2) from a rank-k weighted factorisation Zc ~ W V fitted on
    the measured cells only: alternating ridge least squares of sum_obs iw2 (Zc - W V)^2 + lam (|W|^2 + |V|^2), each step exact, so the
    objective never increases (an unweighted SVD step on the filled matrix, the first version of 2026-11-14, diverged). A column with
    few measurements is pulled to zero, i.e. to the column's measured mean. Always a cold start (a warm start from an all-cosmology
    solution would leak a held-out cosmology into its fold). Returns (W V, iterations, relative objective change)."""
    Z0 = np.where(obs, Zc, 0.0)
    _, sv, Vt = np.linalg.svd(Z0, full_matrices=False)
    V = Vt[:k] * sv[:k, None] / np.sqrt(Z0.shape[0])
    eye = np.eye(k)
    wz = iw2 * Z0
    prev, rel = np.inf, np.inf
    for it in range(n_iter):
        A = np.matmul(V[None] * iw2[:, None, :], V.T[None]) + lam * eye[None]                      # [n, k, k]
        W = np.linalg.solve(A, (wz @ V.T)[..., None])[..., 0]
        A = np.matmul(W.T[None] * iw2.T[:, None, :], W[None]) + lam * eye[None]                    # [c, k, k]
        V = np.linalg.solve(A, (wz.T @ W)[..., None])[..., 0].T
        obj = float(np.sum(iw2 * (Z0 - W @ V) ** 2) + lam * (np.sum(W ** 2) + np.sum(V ** 2)))
        rel = (prev - obj) / max(obj, 1e-300)
        prev = obj
        if 0 <= rel < tol:
            break
    return W @ V, it + 1, rel


class ImputedWeightEmulator(WeightEmulator):
    """ptbb.smallscale.emulator.WeightEmulator with the basis fitted on ALL cosmologies, the cells a cosmology lacks imputed (2026-11-14,
    USER "make sure the emulator cover the full separation r range of the data, especially r_min"). The parent builds the mean and the
    principal components from the cosmologies that measure every cell, so a cell most of them lack (the sparse pairs' smallest
    separations) had to be cut (the support floor, its D continued flat below). Here the missing cells are completed by a rank-k_impute
    weighted factorisation of the measured cells (weighted_completion, in units of the median error), the mean and K components are
    taken from the completed matrix, and then the parent's steps: every cosmology's weights from its MEASURED cells only (complete
    ones by projection, the others by the parent's ridge), the linear mean and the GPs. The imputed values shape the basis, never a
    cosmology's weights. Saved state and prediction are the parent's. Each cell needs at least one measuring cosmology."""

    def __init__(self, TH, A, E, K: int, k_impute: int = 10, lam: float = 1.0, n_iter: int = 500, tol: float = 1e-8, row_weight=None,
                 noise_mult=None):
        n = A.shape[0]
        self.shape = A.shape[1:]
        X, S = A.reshape(n, -1), E.reshape(n, -1)
        obs = np.isfinite(X) & np.isfinite(S) & (S > 0)
        assert obs.any(0).all(), f"{int((~obs.any(0)).sum())} cells measured by no cosmology"
        self.sc = np.nanmedian(np.where(obs, S, np.nan), axis=0)
        rw = np.ones(n) if row_weight is None else np.asarray(row_weight, float)
        mu0 = np.nanmean(np.where(obs, X, np.nan), 0)
        Zc = np.where(obs, (X - mu0) / self.sc, 0.0)
        iw2 = np.where(obs, (self.sc / np.where(obs, S, 1.0)) ** 2, 0.0)
        self.k_impute = int(min(k_impute, K))
        if (~obs).any():
            fill, self.impute_iterations, self.impute_rel_change = weighted_completion(Zc, obs, iw2, self.k_impute, lam, n_iter, tol)
            Zc = np.where(obs, Zc, fill)
        else:
            self.impute_iterations, self.impute_rel_change = 0, 0.0
        self.impute_fraction = float((~obs).mean())
        Xf = mu0 + Zc * self.sc                                                          # the completed matrix (measured cells exact)
        self.mu = np.average(Xf, axis=0, weights=rw)
        _, sv, Vt = np.linalg.svd(np.sqrt(rw)[:, None] * (Xf - self.mu) / self.sc, full_matrices=False)
        self.K = K
        self.V = Vt[:K]
        self.variance_fraction = (sv ** 2 / np.sum(sv ** 2))[:K]
        W = ((Xf - self.mu) / self.sc) @ self.V.T
        med = np.median(W, axis=0)
        self.prior = np.maximum((1.4826 * np.median(np.abs(W - med), axis=0)) ** 2, 1e-12)
        for k in np.flatnonzero(~obs.all(1)):                              # measured cells only, own errors, ridge to the mean
            c = obs[k]
            s_ = S[k, c] / self.sc[c]
            M = np.vstack([self.V[:, c].T / s_[:, None], np.diag(1 / np.sqrt(self.prior))])
            b = np.r_[((X[k, c] - self.mu[c]) / self.sc[c]) / s_, np.zeros(K)]
            W[k] = np.linalg.lstsq(M, b, rcond=None)[0]
        self.W = W
        self.lo, self.hi = TH.min(0), TH.max(0)
        x = self.scale(TH)
        iw = 1.0 if noise_mult is None else 1.0 / np.sqrt(np.asarray(noise_mult, float))[:, None]
        self.beta = np.linalg.lstsq(iw * _design(x), iw * W, rcond=None)[0]
        Rr = W - _design(x) @ self.beta
        self.noise_mult = None if noise_mult is None else np.asarray(noise_mult, float)
        self.gps = [gp_fit(x, Rr[:, k], noise_mult=self.noise_mult) for k in range(K)]


class CellGPs:
    """The sparse block of the hybrid basis (v4, review 2026-11-14 A2 / B6): every cell its own model on the cosmologies that measure
    it, a mean in theta (scaled to [-1, 1] over the training design: linear with >= 2 (d + 1) measuring cosmologies, else a constant)
    plus an ARD GP with a white noise scaled per point by its error^2 (ptbb.smallscale.emulator.gp_fit). No imputation: a cosmology
    that does not measure a cell does not shape it."""

    def __init__(self, TH, X, E, lo=None, hi=None):
        TH = np.atleast_2d(np.asarray(TH, float))
        self.lo = TH.min(0) if lo is None else np.asarray(lo, float)
        self.hi = TH.max(0) if hi is None else np.asarray(hi, float)
        self.cells = []
        for c in range(X.shape[1]):
            m = np.isfinite(X[:, c]) & np.isfinite(E[:, c]) & (E[:, c] > 0)
            x = self.scale(TH[m])
            y = X[m, c]
            lin = m.sum() >= 2 * (TH.shape[1] + 1)
            Dm = _design(x) if lin else np.ones((x.shape[0], 1))
            beta = np.linalg.lstsq(Dm, y, rcond=None)[0]
            nm = (E[m, c] / np.median(E[m, c])) ** 2
            g = gp_fit(x, y - Dm @ beta, noise_mult=nm)
            self.cells.append({"beta": np.pad(beta, (0, TH.shape[1] + 1 - beta.size)), "t": x, "alpha": g["alpha"], "ls": g["ls"],
                               "sf2": g["sf2"], "sn2": g["sn2"], "n": int(m.sum())})

    def scale(self, th):
        return 2 * (np.atleast_2d(th) - self.lo) / (self.hi - self.lo) - 1

    def predict(self, th) -> np.ndarray:
        x = self.scale(th)
        out = np.empty((x.shape[0], len(self.cells)))
        for c, g in enumerate(self.cells):
            out[:, c] = _design(x) @ g["beta"] + gp_pred(g, x)
        return out

    def to_arrays(self, pre: str) -> dict:
        n = np.array([g["n"] for g in self.cells], int)
        return {pre + "lo": self.lo, pre + "hi": self.hi, pre + "n": n,
                pre + "beta": np.array([g["beta"] for g in self.cells]) if self.cells else np.zeros((0, self.lo.size + 1)),
                pre + "ls": np.array([g["ls"] for g in self.cells]) if self.cells else np.zeros((0, self.lo.size)),
                pre + "sf2": np.array([g["sf2"] for g in self.cells]), pre + "sn2": np.array([g["sn2"] for g in self.cells]),
                pre + "t": np.concatenate([g["t"] for g in self.cells]) if self.cells else np.zeros((0, self.lo.size)),
                pre + "alpha": np.concatenate([g["alpha"] for g in self.cells]) if self.cells else np.zeros(0)}

    @classmethod
    def from_arrays(cls, d, pre: str) -> "CellGPs":
        em = cls.__new__(cls)
        em.lo, em.hi = np.asarray(d[pre + "lo"]), np.asarray(d[pre + "hi"])
        n = np.asarray(d[pre + "n"], int)
        off = np.r_[0, np.cumsum(n)]
        t, al = np.asarray(d[pre + "t"]), np.asarray(d[pre + "alpha"])
        em.cells = [{"beta": d[pre + "beta"][c], "ls": d[pre + "ls"][c], "sf2": float(d[pre + "sf2"][c]), "sn2": float(d[pre + "sn2"][c]),
                     "t": t[off[c]:off[c + 1]], "alpha": al[off[c]:off[c + 1]], "n": int(n[c])} for c in range(n.size)]
        return em


class HybridEmulator:
    """D at the fit-bin centres [pair, NF] (v4): the complete basis (a WeightEmulator / DifferenceEmulator) on the cells keep_c, the
    sparse block's CellGPs on `cells` (LCDM: one set; fRn1: the LCDM part at theta[:4] plus the twin difference at theta), NaN
    elsewhere (not emulated: fewer than Settings.emu_min_models measuring cosmologies; flagged by predict's below_floor)."""

    def __init__(self, complete, keep_c, cells, cellL, cellD=None):
        self.complete, self.keep_c, self.cells, self.cellL, self.cellD = complete, np.asarray(keep_c, bool), np.asarray(cells, bool), cellL, cellD

    def predict(self, th, K: int = None) -> np.ndarray:
        th = np.atleast_2d(np.asarray(th, float))
        out = np.full((th.shape[0],) + self.keep_c.shape, np.nan)
        out[:, self.keep_c] = self.complete.predict(th, K).reshape(th.shape[0], -1)
        if self.cells.any():
            v = self.cellL.predict(th[:, :self.cellL.lo.size])
            if self.cellD is not None:
                v = v + self.cellD.predict(th)
            out[:, self.cells] = v
        return out

    def to_arrays(self) -> dict:
        d = {"hyb_keep_c": self.keep_c, "hyb_cells": self.cells, **self.cellL.to_arrays("cellL_")}
        if self.cellD is not None:
            d.update(self.cellD.to_arrays("cellD_"))
        return d


def floor_count(USED: np.ndarray, nmin: int, n_lin: int) -> np.ndarray:
    """The per-pair floor for the imputed basis: the first fit bin above which every bin is measured by at least nmin cosmologies
    (USED [cosmo, pair, NF]); must lie in the free node bins (<= n_lin), as floor_of."""
    nf = USED.shape[2]
    good = USED.sum(0) >= nmin
    k0 = np.array([next((k for k in range(nf) if good[p, k:].all()), nf) for p in range(USED.shape[1])])
    assert k0.max() <= n_lin, f"a floor above the free node bins ({k0.max()} > {n_lin})"
    return k0


def plateau_shift(st, dlin20) -> np.ndarray:  # c02: dlin02 (model.LIN_KEY), the same form
    """The nuisance-vector offset that turns the plateaus' f(R) - LCDM difference into the total asymptote's: p_l + lin20(r_inf) / 2 per
    level (c20(r -> inf) = lin20 + p_i + p_j), so the shift is dlin20 / 2 on the plateau coefficients of a constant (v5, review of v4
    P-3: the f(R) linear zero-lag overstates the dispersion, the plateaus cancel 3-8 % of S, and their difference was emulated to
    0.2-0.35 % of S; the total's difference is 0.0-0.5 %). Zero outside the plateau block."""
    L = model.Layout.of(st)
    out = np.zeros(L.slices()["size"])
    out[L.slices()["plat"]] = 0.5 * float(dlin20) * L.plateau_constant()
    return out


def coefficients(D_centres, BC):
    """Spline coefficients [pair, p] from D at the bin centres [pair, r] (D = BC c; BC [r, p] has full column rank)."""
    return np.linalg.lstsq(BC, D_centres.T, rcond=None)[0].T


def compose(moment, tb, b1E, alpha0, nuis, lin, coef, Bop, FIT, r, ST, pi, pj):
    """The moment on all bins [pair, nb] from the nuisance and the D coefficients; also (pt, ref). lin: M_lin (None: from tb, b1E and
    the nuisance, model.lin). With Settings.far_line the M_PT of the hand-over carries model.far_factor (by the pair's sparser level);
    the returned pt and the reference do not."""
    L = model.Layout.of(ST)
    pt = model.pt(moment, tb, b1E, alpha0, nuis, pi, pj, L)
    lin = model.lin(moment, tb, b1E, pi, pj, nuis, plateau=ST.lin_plateau, layout=L) if lin is None else lin
    ref = model.reference(model.ref_pt(moment, tb, b1E, alpha0, nuis, pi, pj, ST, L, pt), lin, r, ST.window)
    D = np.zeros_like(pt)
    D[:, FIT] = coef @ Bop.T
    T = model.taper(r, ST.taper)[None]
    S = tb.scale(moment)
    far = pt * model.far_factor(ST, r, model.levels_lgn()[np.maximum(pi, pj)]) if getattr(ST, "far_line", ()) else pt
    return T * (ref + S * D) + (1.0 - T) * far, pt, ref


def compose_D(moment, tb, b1E, alpha0, nuis, D, Bop, BC, FIT, r, ST, pi, pj):
    """compose() from D at the fit-bin centres [pair, NF] that may hold NaN (cells the hybrid basis does not emulate): they are set to 0
    for the coefficients (free node bins: indicator functions, so no other cell changes) and NaN in the moment; also (pt, ref, nan)."""
    nan = ~np.isfinite(D)
    M, pt, ref = compose(moment, tb, b1E, alpha0, nuis, None, coefficients(np.where(nan, 0.0, D), BC), Bop, FIT, r, ST, pi, pj)
    M[:, :D.shape[1]][nan] = np.nan
    return M, pt, ref, nan


def compose_m10(tb, b1E, alpha0, nuis, lin, coef, Bop, FIT, r, ST, pi, pj):
    return compose("m10", tb, b1E, alpha0, nuis, lin, coef, Bop, FIT, r, ST, pi, pj)


def floor_of(USED: np.ndarray, PRES: np.ndarray, share: float, n_lin: int) -> np.ndarray:
    """The per-pair support floor [pair]: the first fit bin above which every bin is used (supported) in at least `share` of the
    cosmologies that measure the pair (USED [cosmo, pair, NF], PRES [cosmo, pair]). Must lie in the free node bins (<= n_lin): the
    continued value of expand() then only sets free node parameters (code review 2026-11-14, finding 7)."""
    nf = USED.shape[2]
    good = USED.sum(0) / np.maximum(PRES.sum(0), 1)[:, None] >= share
    k0 = np.array([next((k for k in range(nf) if good[p, k:].all()), nf) for p in range(USED.shape[1])])
    assert k0.max() <= n_lin, f"a support floor above the free node bins ({k0.max()} > {n_lin}): expand() would distort the cubic"
    return k0


def expand(dk: np.ndarray, keep: np.ndarray, k0: np.ndarray) -> np.ndarray:
    """D at all fit-bin centres [pair, NF] from the kept cells dk (flattened in keep's order); below a pair's floor the floor bin's
    value."""
    out = np.full(keep.shape, np.nan)
    out[keep] = dk
    for p in np.flatnonzero((k0 > 0) & (k0 < keep.shape[1])):
        out[p, :k0[p]] = out[p, k0[p]]
    return out


class Saved:
    """A saved emulator (scripts/vel_emulate.py: <out>/emulator/emulator_<G>.npz) with everything predict() needs."""

    def __init__(self, path: str):
        d = np.load(path)
        self.path = path
        self.em = load_emulator(path)
        self.hybrid = "hyb_keep_c" in d.files
        if self.hybrid:
            self.em = HybridEmulator(self.em, d["hyb_keep_c"], d["hyb_cells"], CellGPs.from_arrays(d, "cellL_"),
                                     CellGPs.from_arrays(d, "cellD_") if "cellD_n" in d.files else None)
        self.fr = str(d["target"]) == "diff"
        if self.fr:
            self.neL, self.neD = NuisanceEmulator.from_arrays(d, "nuisL_"), NuisanceEmulator.from_arrays(d, "nuisD_")
            self.lo, self.hi = self.neD.lo, self.neD.hi
        else:
            self.ne = NuisanceEmulator.from_arrays(d, "nuis_")
            self.lo, self.hi = self.ne.lo, self.ne.hi
        self.settings = Settings.from_dict(json.loads(str(d["settings"])))
        self.K = int(d["K_saved"])
        self.k0, self.keep = np.asarray(d["floor_bin"]), np.asarray(d["keep"], bool)
        self.edges = np.asarray(d["edges"]) if "edges" in d.files else None
        self.bias_sha256 = str(d["bias_sha256"]) if "bias_sha256" in d.files else None

    def nuisance(self, th, lin20=None) -> np.ndarray:
        """The emulated nuisance at theta. fRn1 with Settings.fr_plateau_total (v5, physics review of v4 P-3): the difference emulator
        holds the plateaus' total-asymptote difference, so lin20 = (the linear asymptote of the f(R) cosmology, of its LCDM twin) is
        needed: Tables.inf[model.LIN_KEY[moment]] of the two, i.e. lin20 for c20 and lin02 for c02 (the argument keeps its name for
        the callers; ptbb.velthr.emulator.plateau_shift)."""
        th = np.asarray(th, float)
        if self.fr:
            nu = self.neL.predict(th[:4])[0] + self.neD.predict(th)[0]
            if self.settings.fr_plateau_total and self.settings.moment != "m10":
                assert lin20 is not None, "this f(R) emulator needs lin20 = (the cosmology's, its LCDM twin's) lin20(r_inf)"
                nu = nu - plateau_shift(self.settings, lin20[0] - lin20[1])
            return nu
        return self.ne.predict(th)[0]

    def predict(self, th, tb, b1E, alpha0, G: dict, K: int = None, check_range: bool = True, tb_twin=None) -> dict:
        """The moment (settings.moment: m10, c20) [pair, nb] at theta (the training's parameter order; fRn1 5-d) with the cosmology's tables tb and thr-v2.1 b1E, alpha0
        (the bias the emulator's D was trained against); also pt, ref, the nuisance and below_floor [pair, nb] (not emulated; v4 hybrid:
        the moment is NaN there)."""
        th = np.asarray(th, float)
        if check_range and (np.any(th < self.lo - 1e-9) or np.any(th > self.hi + 1e-9)):
            raise ValueError(f"theta {th} outside the training range {self.lo} - {self.hi}")
        if self.edges is not None:
            assert np.allclose(self.edges, G["edges"]), "the emulator's r grid is not G's"
        ST = self.settings
        basis, Bop, BC, FIT, NF = pipeline.basis_and_operator(G, ST)
        lk = model.LIN_KEY.get(ST.moment, "lin20")
        nu = self.nuisance(th, None if tb_twin is None else (tb.inf[lk], tb_twin.inf[lk]))
        below = np.zeros((G["pi"].size, G["r"].size), bool)
        if self.hybrid:
            M, pt, ref, nan = compose_D(ST.moment, tb, b1E, alpha0, nu, self.em.predict(th, K or self.K)[0], Bop, BC, FIT, G["r"], ST,
                                        G["pi"], G["pj"])
            below[:, FIT] = nan
        else:
            D = expand(self.em.predict(th, K or self.K)[0], self.keep, self.k0)
            M, pt, ref = compose(ST.moment, tb, b1E, alpha0, nu, None, coefficients(D, BC), Bop, FIT, G["r"], ST, G["pi"], G["pj"])
            below[:, FIT] = ~self.keep
        return {ST.moment: M, "pt": pt, "ref": ref, "nuis": nu, "below_floor": below}
