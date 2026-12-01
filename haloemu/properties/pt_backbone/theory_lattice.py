# Copied from ptbackbone ptbb/theory/lattice.py (commit 885308e, sha256 7f9fa878a77b550032d4c213e81bbeb5e9a2e1f1e42332f7b5e91b74a0594a30) for haloemu's pt emulators
# (haloemu/properties/pt_backbone/theory_lattice.py). Only the import lines marked below were changed (relative
# imports inside this subpackage); nothing else was edited. Origin: ptbackbone.
"""Lattice-mode (finite periodic box) correction of the linear pieces of the backbone (M0).

Delta = (1/V) sum over lattice modes - continuum integral, both tapered smoothly at k_c = k_f * nmax
(tanh, relative width 0.25), for xi_L, r*xibar_L, A_par = sigma_u^2 - psi_r, A_perp = sigma_u^2 - psi_perp.
"""
from __future__ import annotations

import numpy as np

TAPER = 0.25


def _taper(k, kc):
    return 0.5 * (1 - np.tanh((k - kc) / (TAPER * kc)))


def _j0(x):
    return np.sin(x) / x


def _j1x(x):
    return (np.sin(x) / x - np.cos(x)) / x**2


def deltas(lt, r, L, nmax=16):
    kf = 2 * np.pi / L
    nm = int(np.ceil(1.8 * nmax))
    n = np.arange(-nm, nm + 1)
    nx, ny, nz = np.meshgrid(n, n, n, indexing="ij")
    nn = np.sqrt(nx**2 + ny**2 + nz**2).ravel()
    nn = nn[(nn > 0) & (nn <= nm)]
    kl = kf * nn
    wl = np.interp(kl, lt.k, lt.pk) / L**3 * _taper(kl, kf * nmax)
    kq = np.linspace(1e-6, 1.8 * kf * nmax, 40001)
    wq = np.interp(kq, lt.k, lt.pk) * kq**2 / (2 * np.pi**2) * np.gradient(kq) * _taper(kq, kf * nmax)
    out = {k_: np.zeros(r.size) for k_ in ("xi", "rxibar", "A_par", "A_perp")}
    for i0 in range(0, r.size, 64):
        rr = r[i0:i0 + 64, None]
        for kk, ww, sign in ((kl, wl, 1.0), (kq, wq, -1.0)):
            x = kk[None, :] * rr
            j0, j1x = _j0(x), _j1x(x)
            k2 = kk[None, :] ** 2
            out["xi"][i0:i0 + 64] += sign * (ww * j0).sum(1)
            out["rxibar"][i0:i0 + 64] += sign * rr[:, 0] * (ww * 3 * j1x).sum(1)
            out["A_par"][i0:i0 + 64] += sign * (ww / k2 * (1 / 3 - (j0 - 2 * j1x))).sum(1)
            out["A_perp"][i0:i0 + 64] += sign * (ww / k2 * (1 / 3 - j1x)).sum(1)
    sig_def = (wl / kl**2 / 3).sum() - np.trapezoid(np.interp(kq, lt.k, lt.pk) * _taper(kq, kf * nmax), kq) / (6 * np.pi**2)
    return out, float(sig_def)


def binned_deltas(lt, edges, L, nmax=16):
    x = np.concatenate([np.linspace(lo, hi, 41) for lo, hi in zip(edges[:-1], edges[1:])])
    dl, sig = deltas(lt, x, L, nmax)
    xx = x.reshape(-1, 41)
    return {k_: np.trapezoid(v.reshape(-1, 41) * xx**2, xx, axis=1) / np.trapezoid(xx**2, xx, axis=1)
            for k_, v in dl.items()}, sig


def table_delta(dl, u):
    D = {n: np.zeros((5, 5, dl["xi"].size)) for n in ("Xi00", "Xi10", "Xi20", "Xi02")}
    for (i, j) in ((0, 0), (0, 1), (1, 0), (1, 1)):
        D["Xi00"][i, j] += dl["xi"]
    v = -2.0 / 3.0 * u * dl["rxibar"]
    D["Xi10"][0, 0] += v
    D["Xi10"][0, 1] += 0.5 * v
    D["Xi10"][1, 0] += 0.5 * v
    D["Xi20"][0, 0] += 2 * u**2 * dl["A_par"]
    D["Xi02"][0, 0] += 2 * u**2 * dl["A_perp"]
    return D
