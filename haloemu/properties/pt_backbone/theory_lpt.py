# Copied from ptbackbone ptbb/theory/lpt.py (commit 8af1891, sha256 e811b70cf2e3f897835532de99b574709cb1344bd6ac9545461b6adf7bc86ebf) for haloemu's pt threshold emulators
# (haloemu/properties/pt_backbone/theory_lpt.py). Nothing was edited (the file has no ptbb import). Origin: ptbackbone.
# Re-copied 2026-11-15 (the copy of 2026-11-05 was of sha256 56f17908...): ptbackbone 9086a7d added LPTTables.from_gsm and the
# optional weights w_v, w_vv of _monomial_tables (ptbackbone's velocity emulators); with the defaults the tables are unchanged.
"""Bilinear one-loop LPT (CLEFT, velocileptors 3.1) tables T^(n)_ij(r) in the S1 conventions.

Source of the configuration-space statistics: velocileptors.LPT.gaussian_streaming_model_fftw.
GaussianStreamingModel.compute_cumulants, which Hankel-transforms the Fourier tables pktable,
vktable, s0, s2 (Legendre basis) into xi(r), v12(r), sigma12 (s0, s2).  These are DENSITY-WEIGHTED:
the GSM itself divides v and sigma by (1 + xi) (compute_xi_rsd), so in the S1 conventions

    Xi00 = 1 + xi,   Xi10 = aH f v,   Xi20 = (aH f)^2 (s0 + s2),   Xi02 = (aH f)^2 (s0 - s2/2)

(Xi20: n = r_hat, P2(1) = 1; Xi02: one transverse component, P2(0) = -1/2).  v and s are in
displacement units (h^-1 Mpc, f stripped); infall is v < 0, matching w = v_j - v_i, r = x_j - x_i.

Bias (Lagrangian, velocileptors): F = 1 + b1 d + (b2/2)(d^2 - <d^2>) + bs (s^2 - <s^2>) + b3 O3,
Eulerian b^E = 1 + b1.  beta = (1, b1, b2, bs, b3).  Monomial columns (1, b1, b1^2, b2, b1 b2, b2^2,
bs, b1 bs, b2 bs, bs^2, b3, b1 b3) map to symmetric T_ij with off-diagonal halves, the convention
velocileptors itself uses for tracer x matter (combine_bias_terms_pk_crossmatter: P_tm = tab[1] +
b1/2 tab[b1] + b2/2 tab[b2] + ...).  Auto = beta^T T beta, cross = beta_a^T T beta_b.

Per-monomial transforms replicate compute_cumulants line by line, except that velocileptors'
``loginterp`` (power-law extrapolation beyond the k table, nonlinear in the column) is applied
column by column.  The direct-vs-bilinear difference is measured in the validation (S2 report).

Counterterm tables (kept separate, one amplitude per (n, pair) in S3 variant i):
  ct_alpha (xi: alpha k^2 P_Zel), ct_alpha_v (v: alpha_v k P_Zel), ct_s0, ct_s2 (alpha_s0/2 P_Zel),
and the constant s2fog (plateau, folded into the free per-pair plateau).
"""
from __future__ import annotations

import numpy as np
import scipy.signal
import scipy.signal.windows

if not hasattr(scipy.signal, "tukey"):  # velocileptors 3.1 vs scipy >= 1.13
    scipy.signal.tukey = scipy.signal.windows.tukey

from velocileptors.LPT.gaussian_streaming_model_fftw import GaussianStreamingModel  # noqa: E402
from velocileptors.Utils.loginterp import loginterp  # noqa: E402

BETA = ("1", "b1", "b2", "bs", "b3")
MONOMIALS = ("1", "b1", "b1^2", "b2", "b1b2", "b2^2", "bs", "b1bs", "b2bs", "bs^2", "b3", "b1b3")
# monomial -> (i, j) in BETA, and the weight on T_ij (= T_ji): diagonal 1, off-diagonal 1/2
MONO_IJ = {"1": (0, 0), "b1": (0, 1), "b1^2": (1, 1), "b2": (0, 2), "b1b2": (1, 2), "b2^2": (2, 2),
           "bs": (0, 3), "b1bs": (1, 3), "b2bs": (2, 3), "bs^2": (3, 3), "b3": (0, 4),
           "b1b3": (1, 4)}
# columns used by compute_cumulants (1-based in the velocileptors tables); others are zero
COLS = {"xi": list(range(1, 13)), "v": [1, 2, 3, 4, 5, 7, 8, 11], "s0": [1, 2, 3, 4, 7],
        "s2": [1, 2, 3, 4, 7]}
MOMENTS = ("Xi00", "Xi10", "Xi20", "Xi02")


def monomial_values(beta):
    b1, b2, bs, b3 = beta[1], beta[2], beta[3], beta[4]
    return {"1": 1.0, "b1": b1, "b1^2": b1**2, "b2": b2, "b1b2": b1 * b2, "b2^2": b2**2, "bs": bs,
            "b1bs": b1 * bs, "b2bs": b2 * bs, "bs^2": bs**2, "b3": b3, "b1b3": b1 * b3}


def _transform(gsm, ell, integrand):
    q, x = gsm.sph_gsm.sph(ell, integrand * gsm.window)
    return np.interp(gsm.rint, q, x)


UNSTABLE_TAILS = []        # (column id) of tables whose high-k power-law extrapolation was zeroed


def _safe_loginterp(kv, col, kint, tag=None):
    if not np.any(col):
        return np.zeros_like(kint)
    with np.errstate(over="ignore", invalid="ignore"):
        out = loginterp(kv, col)(kint)
    hi = kint > kv[-1]
    # a column that crosses zero near k_max gets a growing power-law tail (seen for the b_s column of s2
    # in some high-sigma_u cosmologies: 1e23 at k = 1000); the tail is negligible when it decays, so zero it
    if not np.all(np.isfinite(out)) or np.any(np.abs(out[hi]) > np.abs(col[-1]) * (1 + 1e-9)):
        out = np.where(hi, 0.0, out)
        UNSTABLE_TAILS.append(tag)
    return out


class LPTTables:
    """Compute per-monomial configuration-space tables and the bilinear T^(n)_ij."""

    def __init__(self, k, p_lin_z, f, aH, *, kmin=1e-3, kmax=0.5, nk=100, threads=1, one_loop=True):
        self.f, self.aH = float(f), float(aH)
        self.settings = {"kmin": kmin, "kmax": kmax, "nk": nk, "kswitch": 1e-2,
                         "velocileptors": "3.1, LPT GaussianStreamingModel (one_loop, shear, "
                                          "third_order), CLEFT defaults (cutoff=10, jn=5, N=2000)"}
        self.settings["one_loop"] = bool(one_loop)
        self.gsm = GaussianStreamingModel(k, p_lin_z, kmin=kmin, kmax=kmax, nk=nk, threads=threads,
                                          one_loop=one_loop)
        self.r = self.gsm.rint.copy()
        self._monomial_tables()
        self._bilinear()

    @classmethod
    def from_gsm(cls, gsm, f, aH, settings, w_v=None, w_vv=None):
        """Tables from an already-built GaussianStreamingModel (ptbb.theory.fk_za: one whose velocity q-functions were replaced by those
        of f(k)-weighted spectra). w_v, w_vv on gsm.kint weight the low-k linear limits of the v and s0 / s2 columns (None: 1, i.e.
        exactly the constructor's tables for the same gsm)."""
        self = cls.__new__(cls)
        self.f, self.aH = float(f), float(aH)
        self.settings = dict(settings)
        self.gsm = gsm
        self.r = gsm.rint.copy()
        self._monomial_tables(w_v, w_vv)
        self._bilinear()
        return self

    # -- per-monomial (displacement units) ---------------------------------------------
    def _monomial_tables(self, w_v=None, w_vv=None):
        g = self.gsm
        w, kint, plin = g.weight, g.kint, g.plin
        plin_v = plin if w_v is None else plin * w_v
        plin_vv = plin if w_vv is None else plin * w_vv
        # velocileptors can overflow at the highest k node (exp(-k^2 (X+Y-sigma)/2) for large sigma_u, e.g.
        # high-sigma8 cosmologies): drop non-finite k rows before log-interpolation (no-op when all finite)
        ok = np.ones(g.pktable.shape[0], bool)
        for tab in (g.pktable, g.vktable, g.s0, g.s2):
            ok &= np.all(np.isfinite(tab), axis=1)
        self.settings["k_rows_dropped"] = int((~ok).sum())
        n_unst = len(UNSTABLE_TAILS)
        kv = g.pktable[ok, 0]
        pzel = g.pktable[ok, -1]
        lin = {"xi": {"1": plin, "b1": 2 * plin, "b1^2": plin},
               "v": {"1": -2 * plin_v / kint, "b1": -2 * plin_v / kint},
               "s0": {"1": -2.0 / 3.0 * plin_vv / kint**2},
               "s2": {"1": -4.0 / 3.0 * plin_vv / kint**2}}
        src = {"xi": (g.pktable[ok], 0, 1.0), "v": (g.vktable[ok], 1, 1.0), "s0": (g.s0[ok], 0, 1.0),
               "s2": (g.s2[ok], 2, -1.0)}
        last = lambda x: float(np.atleast_1d(x)[-1])          # noqa: E731  (ZA order: loop terms are int 0)
        zero_lag = {"1": last(g.Xddot) + last(g.Xloopddot), "b1": 2 * last(g.X10ddot),
                    "bs": 2 * last(g.Xs2ddot)}
        self.mono = {}
        for stat, (tab, ell, sign) in src.items():
            out = {}
            for c in COLS[stat]:
                name = MONOMIALS[c - 1]
                integ = w * _safe_loginterp(kv, tab[:, c], kint, (stat, name))
                if name in lin[stat]:
                    integ = integ + (1 - w) * lin[stat][name]
                out[name] = sign * _transform(g, ell, integ)
            if stat == "s0":
                for name, val in zero_lag.items():
                    out[name] = out.get(name, 0.0) + val
            self.mono[stat] = out
        self.settings["zeroed_tails"] = [list(t) for t in UNSTABLE_TAILS[n_unst:]]
        # counterterms (displacement units, unit amplitude)
        self.ct = {
            "alpha": _transform(g, 0, w * _safe_loginterp(kv, kv**2 * pzel, kint)),
            "alpha_v": _transform(g, 1, w * _safe_loginterp(kv, kv * pzel, kint)),
            "alpha_s0": _transform(g, 0, w * _safe_loginterp(kv, pzel, kint)),
            "alpha_s2": -_transform(g, 2, w * _safe_loginterp(kv, pzel, kint)),
        }

    # -- bilinear T^(n)_ij in physical S1 units ------------------------------------------
    def _sym(self, stat):
        T = np.zeros((5, 5, self.r.size))
        for name, tab in self.mono[stat].items():
            i, j = MONO_IJ[name]
            if i == j:
                T[i, i] += tab
            else:
                T[i, j] += 0.5 * tab
                T[j, i] += 0.5 * tab
        return T

    def _bilinear(self):
        u = self.aH * self.f
        xi, v, s0, s2 = self._sym("xi"), self._sym("v"), self._sym("s0"), self._sym("s2")
        T00 = xi.copy()
        T00[0, 0] += 1.0                       # Xi00 = 1 + xi
        self.T = {"Xi00": T00, "Xi10": u * v, "Xi20": u**2 * (s0 + s2), "Xi02": u**2 * (s0 - 0.5 * s2)}
        self.CT = {"Xi00": self.ct["alpha"], "Xi10": u * self.ct["alpha_v"],
                   "Xi20_s0": u**2 * self.ct["alpha_s0"], "Xi20_s2": u**2 * self.ct["alpha_s2"],
                   "Xi02_s0": u**2 * self.ct["alpha_s0"], "Xi02_s2": -0.5 * u**2 * self.ct["alpha_s2"]}

    def predict(self, n, beta_a, beta_b=None):
        beta_b = beta_a if beta_b is None else beta_b
        return np.einsum("i,ijr,j->r", np.asarray(beta_a, float), self.T[n], np.asarray(beta_b, float))

    def direct(self, beta):
        """velocileptors' own compute_cumulants for an auto pair, converted to Xi."""
        g, u = self.gsm, self.aH * self.f
        g.compute_cumulants(beta[1], beta[2], beta[3], beta[4], 0.0, 0.0, 0.0, 0.0, 0.0)
        return {"Xi00": 1.0 + g.xieft, "Xi10": u * g.veft, "Xi20": u**2 * (g.s0eft + g.s2eft),
                "Xi02": u**2 * (g.s0eft - 0.5 * g.s2eft)}

    def binavg(self, edges, arr):
        """r^2-weighted bin averages of arrays (..., nr) on self.r over S1 bin edges."""
        out = np.empty(arr.shape[:-1] + (len(edges) - 1,))
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
            x = np.linspace(lo, hi, 41)
            wgt = x**2 / np.trapezoid(x**2, x)
            vals = np.apply_along_axis(lambda y: np.interp(x, self.r, y), -1, arr)
            out[..., i] = np.trapezoid(vals * wgt, x, axis=-1)
        return out
