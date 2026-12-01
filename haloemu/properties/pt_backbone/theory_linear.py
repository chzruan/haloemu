# Copied from ptbackbone ptbb/theory/linear.py (commit 94ce26b, sha256 e9f67023d0db2c01154eeaffcadc5c4bde416001dfba480267a2233e7954b31d) for haloemu's pt threshold emulators
# (haloemu/properties/pt_backbone/theory_linear.py). Only the import lines marked below were changed (relative
# imports inside this subpackage); nothing else was edited. Origin: ptbackbone.
# Replaces the copy of commit 885308e (sha256 ab3715c8e171d64002a756f1a840f2389d257258d91c7100b477694b9a63978e) made on 2026-11-05: adds LinearTheory(pk_at_z=...) for the f(R) growth path; the LCDM path is unchanged.
"""Linear-theory anchors of context §4 for the GLAM fiducial.

P_L(k, z) = PkTable(k) [D(a)/D(1)]^2 (IC table at z = 0, LCDM growth without radiation, the
convention of the zcv / degrace_ic tools).  Units: k in h/Mpc, P in (Mpc/h)^3, r in Mpc/h,
aH in km s^-1 (Mpc/h)^-1, displacement statistics in (Mpc/h)^2.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad


def read_pktable(path):
    rows = [ln.split() for ln in open(path) if ln.strip() and not ln.lstrip().startswith("#")]
    return (np.array([float(r[0]) for r in rows]), np.array([float(r[1]) for r in rows]))


def E(a, om, ol):
    return np.sqrt(om / a**3 + ol + (1.0 - om - ol) / a**2)


def _growth_integral(a, om, ol):
    return quad(lambda x: 1.0 / (x * E(x, om, ol)) ** 3, 0.0, a, epsabs=0, epsrel=1e-11)[0]


def growth(a, om, ol):
    """Unnormalised D(a) = 5/2 Om E(a) int_0^a dx / (x E)^3 (LCDM, no radiation)."""
    return 2.5 * om * E(a, om, ol) * _growth_integral(a, om, ol)


def growth_rate(a, om, ol):
    """f = dlnD/dlna = -3/2 Om(a) + 1 / (a^2 E^3 I(a)) for the integral solution above."""
    e = E(a, om, ol)
    om_a = om / a**3 / e**2
    return -1.5 * om_a + 1.0 / (a**2 * e**3 * _growth_integral(a, om, ol))


class LinearTheory:
    def __init__(self, pk_path, om, ol, z, *, kmin_box=None, n_fft=4096, bao_damping=False, pk_table=None,
                 pk_at_z=False):
        """bao_damping=True: diagnostic IR-damped variant, P = P_nw + (P - P_nw) exp(-k^2 sigma_u^2),
        with P_nw a Gaussian smoothing of ln P in ln k (width 0.25 dex).  Investigation aid only
        (not a PT prediction): separates BAO-damping physics from convention errors in S1.
        pk_table=(k, P) gives the z = 0 table in memory instead of reading pk_path (runtime use).
        pk_at_z=True (G_mgrid_fRn1_fRgrowth, 2026-11-07): the table is ALREADY P_L(k, z) (e.g. with the scale-dependent
        f(R) growth applied) and is not scaled by D_ratio^2; f, aH and D_ratio stay the LCDM values of (om, ol, z)."""
        self.z = float(z)
        self.a = 1.0 / (1.0 + self.z)
        self.om, self.ol = om, ol
        self.D_ratio = growth(self.a, om, ol) / growth(1.0, om, ol)
        self.f = growth_rate(self.a, om, ol)
        self.aH = 100.0 * self.a * E(self.a, om, ol)
        if pk_table is None:
            k0, p0 = read_pktable(pk_path)
        else:
            k0, p0 = (np.asarray(v, dtype=np.float64) for v in pk_table)
        # log-k grid; power-law extrapolation as GLAM's Ppk (k at low end, k^-3 at high end)
        self.k = np.logspace(-5, 2, n_fft)
        lk0, lp0 = np.log(k0), np.log(p0)
        p = np.exp(np.interp(np.log(self.k), lk0, lp0))
        lo, hi = self.k < k0[0], self.k > k0[-1]
        p[lo] = p0[0] * (self.k[lo] / k0[0])
        p[hi] = p0[-1] * (self.k[hi] / k0[-1]) ** -3
        p *= np.exp(-(self.k / 20.0) ** 2)    # negligible at r > 0.5 Mpc/h; stops FFTLog ringing
        if kmin_box is not None:              # "box" variant: no modes below 2 pi / L
            p[self.k < kmin_box] = 0.0
        self.pk_at_z = bool(pk_at_z)
        self.pk = p * (1.0 if pk_at_z else self.D_ratio**2)
        self.bao_damping = bool(bao_damping)
        if bao_damping:
            from scipy.ndimage import gaussian_filter1d
            dlnk = np.log(self.k[1] / self.k[0])
            lnp_nw = gaussian_filter1d(np.log(np.maximum(self.pk, 1e-300)),
                                       0.25 * np.log(10.0) / dlnk, mode="nearest")
            p_nw = np.exp(lnp_nw)
            su2 = np.trapezoid(self.pk, self.k) / (6.0 * np.pi**2)
            self.pk = p_nw + (self.pk - p_nw) * np.exp(-self.k**2 * su2)
        self._tabulate()

    def _tabulate(self, r_grid=None):
        """Direct quadrature (FFTLog with mcfit mis-converges for the steep P/k^3 integrand).

        xi = 1/2pi^2 int k^2 P j0, xibar = 1/2pi^2 int k^2 P 3 j1(x)/x,
        psi_perp = 1/2pi^2 int P j1(x)/x, psi_r = 1/2pi^2 int P [j0 - 2 j1(x)/x], x = kr.
        """
        kq = np.concatenate([np.logspace(-5, -2, 3000, endpoint=False),
                             np.linspace(1e-2, 40.0, 400001)])
        Pq = np.exp(np.interp(np.log(kq), np.log(self.k), np.log(np.maximum(self.pk, 1e-300))))
        Pq[self.pk[np.searchsorted(self.k, kq).clip(0, self.k.size - 1)] == 0] = 0.0
        w = np.gradient(kq)                                   # trapezoid-like weights
        r = np.geomspace(0.1, 300.0, 700) if r_grid is None else np.asarray(r_grid)
        xi = np.empty_like(r); xib = np.empty_like(r); pp = np.empty_like(r); pr = np.empty_like(r)
        c = 1.0 / (2.0 * np.pi**2)
        for i0 in range(0, r.size, 25):
            rr = r[i0:i0 + 25, None]
            x = kq[None, :] * rr
            s, co = np.sin(x), np.cos(x)
            j0 = s / x
            j1x = (s / x - co) / x**2                          # j1(x)/x
            xi[i0:i0 + 25] = c * (w * kq**2 * Pq * j0).sum(1)
            xib[i0:i0 + 25] = c * (w * kq**2 * Pq * 3.0 * j1x).sum(1)
            pp[i0:i0 + 25] = c * (w * Pq * j1x).sum(1)
            pr[i0:i0 + 25] = c * (w * Pq * (j0 - 2.0 * j1x)).sum(1)
        self.r, self.xi, self.xibar, self.psi_perp, self.psi_r = r, xi, xib, pp, pr
        self.sigma_u2 = c / 3.0 * (w * Pq).sum()

    def at(self, name, r):
        return np.interp(r, self.r, getattr(self, name))

    # context §4 large-r limits
    def xi00_minus1(self, r, b_a, b_b):
        return b_a * b_b * self.at("xi", r)

    def xi10(self, r, b_a, b_b):
        return -2.0 / 3.0 * self.aH * self.f * r * 0.5 * (b_a + b_b) * self.at("xibar", r)

    def xi20(self, r):
        return 2.0 * (self.aH * self.f) ** 2 * (self.sigma_u2 - self.at("psi_r", r))

    def xi02(self, r):
        return 2.0 * (self.aH * self.f) ** 2 * (self.sigma_u2 - self.at("psi_perp", r))
