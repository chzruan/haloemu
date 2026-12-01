# Copied from ptbackbone ptbb/theory/fk_za.py (commit 93997be, sha256 c98a94220c1ea5e994eecdc778ba09fd639488a50233716574a7b985219663c5) for haloemu's pt threshold velocity emulators
# (haloemu/properties/pt_backbone/theory_fk_za.py). Only the import lines marked below were changed (relative
# imports inside this subpackage); nothing else was edited. Origin: ptbackbone.
"""The Gaussian (Zel'dovich-level) f(k) increments of the LPT velocity tables of a Hu-Sawicki f(R) cosmology (route F1 / F1ir of
ptbb.velthr, completing it for c20 / c02; USER 2026-11-14 "go ahead with c20, add the F1 Gaussian increments first").

ptbb.theory.fk_velocity corrects only the linear terms (Xi10's -2/3 u r xibar on the (1, b1) entries, Xi20 / Xi02's 2 u^2 A on the
(1, 1) entry). The tables also hold Gaussian terms of higher order in P: products of linear correlators, Zel'dovich-resummed, on the
b1, b1^2 and b2 entries (for Xi20, b1^2: xi_L 2u^2 A_par + 2 w^2 with w = -u r xibar / 3; b2: w^2; for Xi02, b1^2: xi_L 2u^2 A_perp;
the mapping ("shift") terms U_i A_dot g_j, ... on the b1 entry). In f(R), at linear order in the fields, the velocity is
u Psi' with Psi'(k) = [f(k) / f] Psi(k), so every Gaussian term is exact once each velocity leg carries f(k) / f. velocileptors
builds those terms from separate q-functions (VelocityMoments.setup_onedot / setup_twodots): Xdot, Ydot, Udot (one velocity leg)
and Xddot, Yddot (two), all with f = 1 and equal to Xlin, Ylin, Ulin of P. Here they are replaced by Xlin, Ylin, Ulin of
P_dv = (f(k) / f) P and P_vv = (f(k) / f)^2 P, in a Zel'dovich-level model (one_loop=False: every term is Gaussian), the v / s0 / s2
tables are rebuilt and the stock Zel'dovich tables of the same P subtracted:

    dT_n = T_n[ZA, P; P_dv, P_vv] - T_n[ZA, P; P, P]         (n = Xi10, Xi20, Xi02; [5, 5, nr] on the GSM's r; Xi00 unchanged)

The displacement (the resummation exponent), xi_L and U = <delta Delta> stay the density P's. The increment includes the linear terms
too, Zel'dovich-resummed (which also damps their BAO part, so the ad-hoc IR damping of F1ir is not needed for Xi20 / Xi02).

Limits:
- the one-loop terms keep the scalar f, as in fk_velocity (a first-order error in f(k)/f - 1);
- the shear and b3 entries are not incremented (their q-functions Xs2, Us2, V, Ub3 are quadratic in P and are not rebuilt): ptbb's
  threshold bias has bs = b3 = 0 (ptbb.emu.thrbias.beta_of), so they never enter;
- the low-k linear limits of the v / s columns (k < 1e-2, ptbb.theory.lpt) carry the same weights.
"""
from __future__ import annotations

import numpy as np

from .theory_lpt import MOMENTS, LPTTables  # haloemu: relative import

KMIN, KMAX, NK = 1e-3, 5.0, 250          # the settings of the stored tables (scripts/m4_model_tables.py, ptbb.emu.runtime)


def _qfuncs(g, wq):
    from velocileptors.Utils.qfuncfft import QFuncFFT
    qf = QFuncFFT(g.kq, g.pint * wq, qv=g.qint, oneloop=False, shear=False, third_order=False)
    return qf.Xlin, qf.Ylin, qf.Ulin


def za_tables(k, plz, f, aH, w=None, threads=1):
    """(T0, T1): the Zel'dovich-level LPTTables of (k, plz) with the scalar f (T0) and with the velocity q-functions of the f(k)-weighted
    spectra (T1; w = f(k)/f on k, held constant beyond k's range; None: T1 is T0 rebuilt by the same injection path with w = 1, the
    check that the injection reproduces the stock tables)."""
    from velocileptors.LPT.gaussian_streaming_model_fftw import GaussianStreamingModel
    k, plz = np.asarray(k, float), np.asarray(plz, float)
    g = GaussianStreamingModel(k, plz, kmin=KMIN, kmax=KMAX, nk=NK, threads=threads, one_loop=False)
    g.kq = np.logspace(g.extrap_min, g.extrap_max, g.N)          # CLEFT's k grid of pint (the GSM replaces g.kint by its own)
    assert g.pint.size == g.kq.size
    settings = {"kmin": KMIN, "kmax": KMAX, "nk": NK, "one_loop": False, "velocileptors": "3.1, LPT GaussianStreamingModel (ZA)"}
    T0 = LPTTables.from_gsm(g, f, aH, settings)
    lw = (lambda kk: np.ones_like(kk)) if w is None else (lambda kk: np.interp(np.log(kk), np.log(k), np.asarray(w, float)))  # noqa: E731
    wq = lw(g.kq)
    g.Xdot, g.Ydot, g.Udot = _qfuncs(g, wq)
    g.sigmadot = g.Xdot[-1]
    g.Xddot, g.Yddot, _ = _qfuncs(g, wq ** 2)
    g.sigmaddot = g.Xddot[-1]
    g.make_vtable(kmin=g.kmin, kmax=g.kmax, nk=g.nk)
    g.make_spartable(kmin=g.kmin, kmax=g.kmax, nk=g.nk)
    g.make_stracetable(kmin=g.kmin, kmax=g.kmax, nk=g.nk)
    g.convert_sigma_bases(basis="Legendre")
    wk = lw(g.kint)
    T1 = LPTTables.from_gsm(g, f, aH, settings, w_v=wk, w_vv=wk ** 2)
    return T0, T1


def za_increment(k, plz, f, aH, w, threads=1) -> dict:
    """{'r': [nr], 'Xi10' / 'Xi20' / 'Xi02': [5, 5, nr]} = T1 - T0 of za_tables (physical units, u = aH f); asserts Xi00 unchanged."""
    T0, T1 = za_tables(k, plz, f, aH, w, threads)
    assert np.array_equal(T0.T["Xi00"], T1.T["Xi00"])
    out = {"r": T0.r.copy()}
    for n in MOMENTS[1:]:
        out[n] = T1.T[n] - T0.T[n]
    return out
