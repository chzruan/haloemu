# Copied from ptbackbone ptbb/smallscale/spline.py (commit 60c4046, sha256 32b6f520c0030e9fe62cf6c8feb53790d91858b565c6151ca4b3a8b271313fba) for haloemu's pt threshold emulators
# (haloemu/properties/pt_backbone/smallscale_spline.py). Nothing was edited (the file has no ptbb import). Origin: ptbackbone.
"""The curve A(ln r) and its penalised generalised-least-squares fit (review 2026-11-10, finding 3; re-check N1).

Below r_nodes: one value per measurement bin, fitted to the bin's ratio <xi_hh> / <xi_ref> (no deconvolution through the bin
average). Below r_nodes the product is these bin values, one per measurement bin; no curve is served inside the bins. With the bin
edges given (the production form, re-check N1) A is constant inside each bin, which only makes the bin average of A xi_ref equal the
bin value exactly. (Joining the bin values linearly in ln r, the form without edges, does not reproduce the bins at the exclusion
edge: 4-7 sigma rms; one cubic spline from 0.5 fitted through the bin averages dips below xi = -1 inside the bins in most pairs,
pilot of 2026-11-10.) Above the
last node bin: cubic B-splines on equal intervals of ln r from the last node centre up to the upper bin edge; the last node bin's
value is the cubic's value at its centre. The parameters, ordered by position, are the free node values and the cubic
coefficients; a first-difference penalty along that chain, lambda_k = 10^(a + b t_k) with t_k linear in ln r, sets the smoothing,
(a, b) by restricted maximum likelihood with the covariance known.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline


class Basis:
    def __init__(self, r_centres: np.ndarray, r_hi: float, r_nodes: float, dlnr: float, edges: np.ndarray = None):
        """edges: the bin edges (at least those of the node bins); given, A is constant inside each node bin (production)."""
        self.xn = np.log(r_centres[r_centres < r_nodes])        # node positions (the last one starts the cubic)
        self.ln_edges = None
        if edges is not None:
            self.ln_edges = np.log(np.asarray(edges, float)[: self.xn.size + 1])
            assert np.all(np.diff(self.ln_edges) > 0) and np.all((self.xn > self.ln_edges[:-1]) & (self.xn < self.ln_edges[1:]))
            assert abs(self.ln_edges[-1] - np.log(r_nodes)) < 1e-2, "the node bins must end at r_nodes"
        self.x0, self.x1 = self.xn[-1], np.log(r_hi)
        self.nseg = max(1, int(round((self.x1 - self.x0) / dlnr)))
        h = (self.x1 - self.x0) / self.nseg
        self.knots = self.x0 + h * np.arange(-3, self.nseg + 4)
        self.n_lin = self.xn.size - 1                          # free node values
        self.p = self.n_lin + self.nseg + 3

    def _cubic(self, x: np.ndarray) -> np.ndarray:
        return BSpline.design_matrix(np.clip(x, self.knots[3], self.knots[-4]), self.knots, 3).toarray()

    def design(self, x) -> np.ndarray:
        """Rows A(x) - 1 = row . c, x = ln r."""
        x = np.atleast_1d(np.asarray(x, float))
        M = np.zeros((x.size, self.p))
        if self.ln_edges is not None:                               # constant inside each node bin
            hi = x >= self.ln_edges[-1]
            if hi.any():
                M[hi, self.n_lin:] = self._cubic(x[hi])
            lo = np.flatnonzero(~hi)
            if lo.size:
                k = np.clip(np.searchsorted(self.ln_edges, x[lo], side="right") - 1, 0, self.n_lin)
                free = k < self.n_lin
                M[lo[free], k[free]] = 1.0
                M[np.ix_(lo[~free], np.arange(self.n_lin, self.p))] = self._cubic(np.array([self.x0]))[0][None]
            return M
        hi = x >= self.x0
        if hi.any():
            M[hi, self.n_lin:] = self._cubic(x[hi])
        lo = np.flatnonzero(~hi)
        if lo.size:
            end = self._cubic(np.array([self.x0]))[0]             # the cubic at the last node
            k = np.clip(np.searchsorted(self.xn, x[lo], side="right") - 1, 0, self.n_lin - 1)
            s = np.clip((x[lo] - self.xn[k]) / (self.xn[k + 1] - self.xn[k]), 0.0, 1.0)
            M[lo, k] += 1.0 - s
            last = k + 1 == self.n_lin
            M[lo[~last], k[~last] + 1] += s[~last]
            M[np.ix_(lo[last], np.arange(self.n_lin, self.p))] += s[last, None] * end[None]
        return M

    def positions(self) -> np.ndarray:
        """ln r of each parameter (the nodes; the cubic coefficients' Greville points)."""
        g = np.array([self.knots[k + 1:k + 4].mean() for k in range(self.nseg + 3)])
        return np.concatenate([self.xn[:-1], g])

    def plot_positions(self) -> np.ndarray:
        """ln r for drawing each parameter: the node centres and the cubic coefficients' Greville points with the knots clamped to
        the cubic's domain [x0, x1] (monotonic and inside the domain; positions() keeps the padded knots for the penalty)."""
        kc = np.clip(self.knots, self.x0, self.x1)
        g = np.array([kc[k + 1:k + 4].mean() for k in range(self.nseg + 3)])
        return np.concatenate([self.xn[:-1], g])

    def penalty_t(self) -> np.ndarray:
        xm = 0.5 * (self.positions()[:-1] + self.positions()[1:])
        return (xm - xm.min()) / (xm.max() - xm.min())


def bin_operator(basis: Basis, rq: np.ndarray, wq: np.ndarray, refq: np.ndarray, r_centres: np.ndarray = None):
    """B~[k, j] = <B_j xi_ref>_k / <xi_ref>_k (r^2-weighted averages over bin k) and <xi_ref>_k.

    With r_centres, the bins whose centre is a node (below the cubic part) get point rows instead: A at the node = the bin's ratio
    <xi_hh>_k / <xi_ref>_k. Fitting the nodes through the bin average deconvolves: across the exclusion edge the bin-averaged hats
    leak from the high node into the low bin and the fit pushes the low node negative (ringing; xi_small down to -40)."""
    assert np.all(refq > 0), "the reference is not positive inside a fit bin"
    X = np.log(rq).copy()
    if basis.ln_edges is not None:                                  # the rule includes both edges: keep a node bin's points in that bin
        for k in range(basis.xn.size):
            X[k] = np.clip(X[k], basis.ln_edges[k] + 1e-12, basis.ln_edges[k + 1] - 1e-12)
    Bq = basis.design(X.ravel()).reshape(rq.shape + (basis.p,))
    den = np.sum(wq * refq, axis=1)
    B = np.einsum("kq,kq,kqj->kj", wq, refq, Bq) / den[:, None]
    if r_centres is not None:
        nodes = np.log(r_centres) <= basis.x0 + 1e-12
        P = basis.design(np.log(r_centres[nodes]))
        if basis.ln_edges is not None:                              # constant in the bin: its average is the point value
            assert np.allclose(B[nodes], P, rtol=0, atol=1e-12), "the curve's bin average differs from the bin value below r_nodes"
        B[nodes] = P
    return B, den


def fixed_fit(B: np.ndarray, y: np.ndarray, cov: np.ndarray, t: np.ndarray, a: float, b: float) -> tuple:
    """chi^2 and edf of the penalised fit at fixed (a, b) (used to solve for the paired scale)."""
    W = np.linalg.inv(cov)
    W = 0.5 * (W + W.T)
    z = y - 1.0
    H0 = B.T @ W @ B
    Dm = np.diff(np.eye(B.shape[1]), axis=0)
    H = H0 + Dm.T @ ((10.0 ** (a + b * t))[:, None] * Dm)
    c = np.linalg.solve(H, B.T @ W @ z)
    r = z - B @ c
    return float(r @ W @ r), float(np.trace(np.linalg.solve(H, H0)))


def reml_fit(B: np.ndarray, y: np.ndarray, cov: np.ndarray, t: np.ndarray, agrid, bgrid) -> dict:
    """min (y - 1 - B c)^T C^-1 (y - 1 - B c) + sum_k lambda_k (c_{k+1} - c_k)^2, lambda_k = 10^(a + b t_k); (a, b) by REML."""
    W = np.linalg.inv(cov)
    W = 0.5 * (W + W.T)
    z = y - 1.0
    H0, rhs = B.T @ W @ B, B.T @ W @ z
    Dm = np.diff(np.eye(B.shape[1]), axis=0)
    AG = np.arange(agrid[0], agrid[1] + 1e-9, agrid[2])
    BG = np.arange(bgrid[0], bgrid[1] + 1e-9, bgrid[2])

    def solve(a, b):
        lam = 10.0 ** (a + b * t)
        Pl = Dm.T @ (lam[:, None] * Dm)
        H = H0 + Pl
        c = np.linalg.solve(H, rhs)
        r = z - B @ c
        chi2 = float(r @ W @ r)
        return c, chi2, chi2 + float(c @ Pl @ c) + float(np.linalg.slogdet(H)[1]) - float(np.sum(np.log(lam))), H

    crit = np.array([[solve(a, b)[2] for b in BG] for a in AG])
    ia, ib = np.unravel_index(int(np.argmin(crit)), crit.shape)
    c, chi2, _, H = solve(AG[ia], BG[ib])
    Hi = np.linalg.inv(H)
    return {"coef": c, "cov_coef": Hi, "chi2": chi2, "edf": float(np.trace(Hi @ H0)), "n": int(y.size), "a": float(AG[ia]), "b": float(BG[ib]),
            "at_grid_edge": bool(ia in (0, AG.size - 1) or ib == BG.size - 1)}
