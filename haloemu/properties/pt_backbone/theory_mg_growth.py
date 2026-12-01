# Copied from ptbackbone ptbb/theory/mg_growth.py (commit 94ce26b, sha256 e510516c905497bdcf8c418ecd5d318493772a88ea3ae7914e4a3237dbdfa010) for haloemu's pt threshold emulators
# (haloemu/properties/pt_backbone/theory_mg_growth.py). Only the import lines marked below were changed (relative
# imports inside this subpackage); nothing else was edited. Origin: ptbackbone.
"""Scale-dependent LINEAR growth of Hu-Sawicki f(R) gravity (n = 1) on a flat LCDM background (G_mgrid_fRn1_fRgrowth).

Quasi-static, linear, no radiation (the convention of ptbb.theory.linear): in x = ln a,

    delta'' + (2 + dlnH/dlna) delta' = (3/2) Omega_m(a) G_eff(k, a) delta,
    G_eff = 1 + k^2 / (3 (k^2 + a^2 m^2(a))),
    m^2(a) = 1 / (3 f_RR) = (H0/c)^2 (Omega_m a^-3 + 4 Omega_L)^3 / (2 |f_R0| (Omega_m + 4 Omega_L)^2)    (n = 1),

with f_R = f_R0 (R0 / R)^2 in the high-curvature limit, R = 3 H0^2 (Omega_m a^-3 + 4 Omega_L), so f_RR = 2 |f_R0| R0^2 / R^3
(Hu & Sawicki 2007; fkpt, Aviles et al. 2023 eq. 18: M1 = 3 m^2; fkpt's models.c `mass_HS`). NOTE: the brief of 2026-11-07
wrote the denominator as 6 |f_R0|; the derivation and fkpt give 2 |f_R0| (lambda_C = 1/m = 7.6 h^-1 Mpc for |f_R0| = 1e-5,
Omega_m = 0.31, z = 0; the 6 would give 13 h^-1 Mpc). k in h/Mpc, H0/c = 1/2997.92458 h/Mpc.
Initial condition at a_init = 1/(1 + z_init) (the GLAM IC redshift, 100): the LCDM growing mode delta = D_LCDM(a_init),
delta' = f_LCDM(a_init) delta (the simulations start from LCDM Zel'dovich ICs at z_init; the f(R) term is negligible there:
a^2 m^2(a_init) ~ 1e9 (h/Mpc)^2 for |f_R0| = 1e-5). D_LCDM is the integral growing mode of ptbb.theory.linear.growth, so the
k -> 0 solution is that mode with no decaying-mode admixture.
Outputs: D_fR(k, a) / D_LCDM(a) (both normalised to the same ICs, so the ratio is 1 at a_init) and f(k, a) = dln delta / dln a.
All the k are integrated together as one first-order system (they are independent; DOP853, rtol 1e-10).
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from .theory_linear import growth, growth_rate  # haloemu: relative import

H0_C = 1.0 / 2997.92458          # H0 / c in h/Mpc
K_GRID = np.geomspace(1e-4, 100.0, 300)
Z_INIT = 100.0                   # GLAM IC redshift (Setup.dat 'Initial redshift' of the fiducial and the design models)


def mass2(a, om, fR0, ol=None):
    """m^2(a) in (h/Mpc)^2 for Hu-Sawicki n = 1 (high-curvature limit)."""
    ol = 1.0 - om if ol is None else ol
    a = np.asarray(a, dtype=np.float64)
    return H0_C**2 * (om * a**-3 + 4.0 * ol) ** 3 / (2.0 * abs(fR0) * (om + 4.0 * ol) ** 2)


def geff(k, a, om, fR0, ol=None):
    """G_eff / G = 1 + k^2 / (3 (k^2 + a^2 m^2)); k = inf gives 4/3."""
    k = np.asarray(k, dtype=np.float64)
    am2 = np.asarray(a) ** 2 * mass2(a, om, fR0, ol)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(np.isinf(k), 1.0, k**2 / (k**2 + am2))
    return 1.0 + frac / 3.0


def _rhs_factory(k, om, ol, fR0):
    k = np.asarray(k, dtype=np.float64)
    nk = k.size

    def rhs(x, y):
        a = np.exp(x)
        e2 = om * a**-3 + ol
        om_a = om * a**-3 / e2
        dlnh = -1.5 * om_a                      # dlnH/dlna for E^2 = om a^-3 + ol
        g = geff(k, a, om, fR0, ol) if fR0 is not None else np.ones(nk)
        d, dp = y[:nk], y[nk:]
        return np.concatenate([dp, -(2.0 + dlnh) * dp + 1.5 * om_a * g * d])
    return rhs


def solve_growth(k, om, fR0, a_out, *, ol=None, z_init=Z_INIT, rtol=1e-10, atol=1e-14):
    """Integrate the f(R) (fR0 given) or LCDM (fR0 None) linear growth for every k from a_init to each a in a_out.

    Returns dict: 'a' (na,), 'k' (nk,), 'D' (nk, na) the growth normalised as ptbb.theory.linear.growth at a_init,
    'f' (nk, na) = dln delta / dln a, 'D_lcdm' (na,) and 'f_lcdm' (na,) from the integral solution of linear.py, and
    'ratio' = D / D_lcdm (nk, na)."""
    ol = 1.0 - om if ol is None else ol
    k = np.atleast_1d(np.asarray(k, dtype=np.float64))
    a_out = np.atleast_1d(np.asarray(a_out, dtype=np.float64))
    order = np.argsort(a_out)
    a_init = 1.0 / (1.0 + z_init)
    if a_out.min() <= a_init:
        raise ValueError("a_out must be above a_init")
    d0, f0 = growth(a_init, om, ol), growth_rate(a_init, om, ol)
    y0 = np.concatenate([np.full(k.size, d0), np.full(k.size, f0 * d0)])
    sol = solve_ivp(_rhs_factory(k, om, ol, fR0), (np.log(a_init), np.log(a_out[order][-1])), y0, method="DOP853",
                    t_eval=np.log(a_out[order]), rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    D = np.empty((k.size, a_out.size))
    F = np.empty_like(D)
    D[:, order] = sol.y[:k.size]
    F[:, order] = sol.y[k.size:] / sol.y[:k.size]
    D_l = np.array([growth(a, om, ol) for a in a_out])
    f_l = np.array([growth_rate(a, om, ol) for a in a_out])
    return {"a": a_out, "k": k, "D": D, "f": F, "D_lcdm": D_l, "f_lcdm": f_l, "ratio": D / D_l[None, :]}


def growth_const_geff(om, a_out, g=4.0 / 3.0, *, ol=None, z_init=Z_INIT, rtol=1e-10, atol=1e-14):
    """Independent scalar ODE with a CONSTANT G_eff (the k -> infinity limit for g = 4/3), same ICs. Returns (D, f) at a_out."""
    ol = 1.0 - om if ol is None else ol
    a_out = np.atleast_1d(np.asarray(a_out, dtype=np.float64))
    a_init = 1.0 / (1.0 + z_init)
    d0, f0 = growth(a_init, om, ol), growth_rate(a_init, om, ol)

    def rhs(x, y):
        a = np.exp(x)
        e2 = om * a**-3 + ol
        om_a = om * a**-3 / e2
        return [y[1], -(2.0 - 1.5 * om_a) * y[1] + 1.5 * om_a * g * y[0]]
    order = np.argsort(a_out)
    sol = solve_ivp(rhs, (np.log(a_init), np.log(a_out[order][-1])), [d0, f0 * d0], method="DOP853",
                    t_eval=np.log(a_out[order]), rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    D = np.empty(a_out.size)
    F = np.empty(a_out.size)
    D[order], F[order] = sol.y[0], sol.y[1] / sol.y[0]
    return D, F


def fr_growth_table(om, logfR0, z, *, k=K_GRID, z_init=Z_INIT, ol=None):
    """D_fR(k, a) / D_LCDM(a) and f(k, a) at one redshift on the k grid; the scalars D_LCDM(a)/D_LCDM(1) and f_LCDM(a).

    Returns dict with 'k', 'ratio', 'f_k', 'D_ratio_lcdm', 'f_lcdm', 'a', 'logfR0', 'z_init', 'a2m2' (a^2 m^2 at a),
    'a2m2_init' (at a_init)."""
    a = 1.0 / (1.0 + z)
    s = solve_growth(k, om, 10.0**logfR0, [a], ol=ol, z_init=z_init)
    ol_ = 1.0 - om if ol is None else ol
    a_init = 1.0 / (1.0 + z_init)
    return {"k": s["k"], "ratio": s["ratio"][:, 0], "f_k": s["f"][:, 0], "D_ratio_lcdm": s["D_lcdm"][0] / growth(1.0, om, ol_),
            "f_lcdm": s["f_lcdm"][0], "a": a, "logfR0": float(logfR0), "z_init": float(z_init),
            "a2m2": float(a**2 * mass2(a, om, 10.0**logfR0, ol_)), "a2m2_init": float(a_init**2 * mass2(a_init, om, 10.0**logfR0, ol_))}


def ratio_on(k_target, table):
    """Interpolate the growth ratio of fr_growth_table onto k_target (log k; clamped to the end values: 1 below the grid,
    the k = 100 value, within 1e-5 of the G_eff = 4/3 limit, above it)."""
    return np.interp(np.log(np.asarray(k_target, dtype=np.float64)), np.log(table["k"]), table["ratio"])
