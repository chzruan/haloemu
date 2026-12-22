# Copied from ptbackbone ptbb/smallscale/model.py (commit 2f4448a, sha256 5d2d9762aef16774bacbc5ea68347789fe69b4c6a2ae1d16a80737bb9a8b2b6c) for haloemu's pt emulators
# (haloemu/properties/pt_backbone/smallscale_model.py; copied again on 2026-12-19 for the new redshifts: it replaces the copy of commit 2472e67, sha256 43e5df943c48f407300e1e00887218edda65d62fd247102e6ba6a47a5c011773). Only the import lines marked below were changed (relative
# imports inside this subpackage) and ONE function was left out; nothing else was edited. Origin: <data>/ptbackbone (branch xi-z0505-20261217).
# Left out: emulated_backbone (it reads ptbackbone's repository and halocat's cosmology table; training only).
# Tables.load reads ptbackbone's stored tables of one simulation (its data root; since this copy at the redshift label `key`): haloemu's
# predictions never call it.
"""The perturbative pieces: the theory tables (lattice T, C and the linear xi), r^2-weighted bin averages, the backbone refit, and
the reference xi_ref = w xi_PT + (1 - w) b_i b_j xi_lin on the bins and inside them."""
from __future__ import annotations

import os
from dataclasses import dataclass

import h5py
import numpy as np

from . import thrfit  # haloemu: relative import
from .pieces import theory_table_dir  # haloemu: relative import (the same function as ptbb/config.py)
from .redshifts import zdir  # haloemu: relative import (the same function as ptbb/config.py)


def quadrature(edges: np.ndarray, npts: int = 41):
    """Points rq [bin, npts] and weights wq (sum 1 per bin) of the r^2-weighted bin average (trapezoid rule, scripts/g_thr_nbar.py)."""
    rq, wq = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        x = np.linspace(lo, hi, npts)
        tw = np.full(npts, x[1] - x[0])
        tw[[0, -1]] *= 0.5
        w = tw * x ** 2
        rq.append(x)
        wq.append(w / w.sum())
    return np.array(rq), np.array(wq)


def binavg(r: np.ndarray, y: np.ndarray, edges: np.ndarray, npts: int = 41) -> np.ndarray:
    """r^2-weighted bin average of y(r) [..., n_r] on the bins of `edges`."""
    rq, wq = quadrature(edges, npts)
    yq = np.apply_along_axis(lambda v: np.interp(rq.ravel(), r, v), -1, y).reshape(y.shape[:-1] + rq.shape)
    return np.sum(yq * wq, axis=-1)


@dataclass
class Tables:
    """One cosmology's lattice tables (xi = beta T beta + alpha0 C - 1) and linear xi, unbinned."""
    rl: np.ndarray
    T: np.ndarray
    C: np.ndarray
    rlin: np.ndarray
    xlin: np.ndarray

    @classmethod
    def load(cls, data_root: str, gravity: str, imodel: int, key: float = None) -> "Tables":
        """The stored tables of a simulated cosmology at the redshift label `key` (default: the one in force, ptbb.config.redshift_key)."""
        p = os.path.join(data_root, "theory", theory_table_dir(gravity, imodel, "lcdm" if gravity == "LCDM" else "fR"), zdir(key), "lpt_tables.h5")
        with h5py.File(p, "r") as f:
            return cls(f["lattice/r"][...], f["lattice/T/Xi00"][...], f["lattice/CT/Xi00"][...], f["linear/r"][...], f["linear/xi"][...])

    @classmethod
    def from_inputs(cls, inp: dict) -> "Tables":
        """The tables of one cosmology from its theory inputs (ptbb.tabemu.exact.theory_inputs, or their emulation: the same keys):
        what load() reads from lpt_tables.h5 (lattice/r, lattice/T/Xi00, lattice/CT/Xi00, linear/r, linear/xi)."""
        return cls(np.asarray(inp["r_lat"], float), np.asarray(inp["T_Xi00"], float), np.asarray(inp["CT_Xi00"], float),
                   np.asarray(inp["r_lin"], float), np.asarray(inp["lin_xi"], float))

    def at(self, r: np.ndarray):
        """T [5, 5, *r.shape], C, xi_lin at the points r."""
        rf = np.asarray(r).ravel()
        T = np.stack([[np.interp(rf, self.rl, self.T[i, j]) for j in range(5)] for i in range(5)]).reshape((5, 5) + np.shape(r))
        return T, np.interp(rf, self.rl, self.C).reshape(np.shape(r)), np.interp(rf, self.rlin, self.xlin).reshape(np.shape(r))

    def bins(self, edges: np.ndarray, npts: int = 41):
        return binavg(self.rl, self.T, edges, npts), binavg(self.rl, self.C, edges, npts), binavg(self.rlin, self.xlin, edges, npts)


def refit_backbone(xic: np.ndarray, X_data_raw: np.ndarray, X_ref_raw: np.ndarray, Tb: np.ndarray, Cb: np.ndarray, G: dict):
    """The training recipe (scripts/g_thr_nbar.py through ptbb.thrfit): 28 b1 + alpha0 fitted to the corrected means of the autos at
    29.556-120.5 h^-1 Mpc, the raw one-box covariance of the reference boxes scaled to the data boxes. Returns (b1E, alpha0)."""
    ref = thrfit.ref_stats(X_ref_raw, G["sel"])
    W, _ = thrfit.unit_whitening(X_data_raw, ref, G["sel"])
    b1E, a0, _ = thrfit.fit_const(xic, W, Tb, Cb, G["sel"], G["lgn"])
    return b1E, a0


def w_blend(r, blend) -> np.ndarray:
    """Weight of xi_PT in the reference: 0 at r <= blend[0], 1 at r >= blend[1], the C^2 quintic step in ln r between."""
    s = np.clip((np.log(np.asarray(r, float)) - np.log(blend[0])) / (np.log(blend[1]) - np.log(blend[0])), 0.0, 1.0)
    return s ** 3 * (10.0 - 15.0 * s + 6.0 * s ** 2)


def taper(r, tp) -> np.ndarray:
    """1 at r <= tp[0], 0 at r >= tp[1], the C^2 quintic step in r between."""
    s = np.clip((np.asarray(r, float) - tp[0]) / (tp[1] - tp[0]), 0.0, 1.0)
    return 1.0 - s ** 3 * (10.0 - 15.0 * s + 6.0 * s ** 2)


def xi_pt(beta_i, beta_j, alpha0, T, C):
    """xi_PT of one pair from tables T [5, 5, ...], C [...]."""
    return np.einsum("i,ij...,j->...", beta_i, T, beta_j) + alpha0 * C - 1.0


def xi_ref(r, pt, lin, b_i, b_j, blend):
    """xi_ref = w xi_PT + (1 - w) b_i b_j xi_lin at the points r (pt, lin: xi_PT and xi_lin there)."""
    w = w_blend(r, blend)
    return w * pt + (1.0 - w) * b_i * b_j * lin
