# Copied from ptbackbone ptbb/smallscale/predict.py (commit 2472e67, sha256 15e7c80adbe5302dee24e6ccb9d0bd2eea91bb6e35f6ccd768a2925070383e68) for haloemu's pt emulators
# (haloemu/properties/pt_backbone/smallscale_predict.py; the transplant of the table emulator, 2026-11-19). Only the import lines marked below were changed (relative
# imports inside this subpackage); nothing else was edited. Origin: ptbackbone.
# XiHH.__init__ reads ptbackbone's repository and data root (REPO, load_config, data.grid, output_dir, thrbias.load): haloemu never
# calls it; haloemu.properties.pt_backbone.threshold builds the predictor from the files stored with the released emulators.
"""xi_hh(r | n_i, n_j; theta) of the density-threshold samples at any r: the final small-scale emulator (smallscale-v6) composed with
the released PT backbone,

    xi_emu = T A xi_ref + (1 - T) xi_PT,   T = 1 below 40, 0 above 50 h^-1 Mpc (Settings.taper), floored at xi = -1,

for the 406 pairs of the 28 levels (lg n = -2.905 ... -5.542). Pieces, per cosmology theta (LCDM: 4 parameters; fRn1: 5, the last
logf_R0):
  - b1 (28 levels) and alpha0: the released threshold emulator (ptbb.emu.thrbias; thr-v2.1, the anchored form: a smooth ratio to the
    cumulative Tinker bias above the abundance-matched cut; its linear P(k) from CAMB, about 5 s, cached per theta);
  - the PT and linear tables at theta, or given: by default (tables="emulated", since 2026-11-19) from the table emulator
    (ptbb.tabemu.api, milliseconds, inside the design box; the bias anchor's linear P(k) from it too); tables="exact": the run-time
    path (ptbb.emu.runtime: CAMB, LPT, lattice; f(R) linear growth for fRn1; ~30-55 s). Given tables take the CAMB anchor;
  - A at the 26 bin centres from the final emulator (FILES below; ptbb.smallscale.emulator; ~1 ms), hence the 20 spline coefficients per pair.

Output r:
  - r=None (default): the 40 measurement bins (0.50-120.5 h^-1 Mpc), as r^2-weighted BIN AVERAGES, exactly the quantity the fits and
    the hold-out tests compare: the fit bins through the bin operators with T at the bin centres, xi_PT bin averages above;
  - r given: POINT values. 2.03 <= r <= 50.5: the spline curve, T(r) point by point; r > 50.5: xi_PT. Below 2.03, where the product is
    one value per measurement bin, xi is interpolated linearly in ln r between the bin values at the bin centres, joining the curve
    at 2.03 (user decision 2026-11-10; an approximation: its bin average is not exactly the bin value); between 0.50 and the first
    centre it holds the first bin value. r < 0.50 and r beyond the tables raise.
Inputs from the repository (grid, released emulators) and from <data_root>/smallscale/<v>/emulator (the final emulators).

Samples sparser than the trained edge (lg n < -5.542; the mass extrapolation, user's scheme of 2026-11-11, reports/EMU_thr_extrap.md
sections 6-8, slides/xihh_mass_extrapolation): `XiHH.predict_levels(theta, lg_nbar, r)`. Step 1, the bias of a new level: the
Tinker-anchored rule of ptbb.emu.thrext with the abundance-matched mass cut, joined to the emulator at the edge (EXTRAP_RULE). Step 2:
xi(r | i, j) = xi_emu(r | c(i), c(j)) b_i b_j / (b_c(i) b_c(j)) at every r, c = the level clipped to the trained edge, floored at -1.
Validated at the three fiducials on the five measured levels to lg n = -6.03 (mass cut 10^14.6): 2-5 % in xi at 5-50 h^-1 Mpc with a
bias about 2 % high; not below 5 h^-1 Mpc (the exclusion feature moves with mass); beyond 10^14.6 untested as thresholds (mass bins
at the LCDM fiducial: within 5 % to 10^14.8, 8-16 % high at 10^14.8-15.2 below 30 h^-1 Mpc).
"""
from __future__ import annotations

import os

import numpy as np

from . import thrfit  # haloemu: relative import
from . import smallscale_model as model  # haloemu: relative import
from . import source as data  # haloemu: relative import (haloemu's stand-in for ptbb.smallscale.data: the grid only)
from .smallscale_emulator import a_bins, coefficients, load_emulator  # haloemu: relative import
from .smallscale_pipeline import bin_operators  # haloemu: relative import
from .smallscale_settings import Settings, output_dir  # haloemu: relative import
from .smallscale_spline import Basis  # haloemu: relative import

REPO = __file__.rsplit("/ptbb/", 1)[0]
# the final emulators (smallscale-v6, 2026-11-11: halocat seed correction release v3.1 and thr-v2.1; the recipes of v4.1, user 2026-11-11):
# LCDM on the 68 training cosmologies; fRn1 on the 68 and F5 (boxes 2-5, with its
# LCDM partner on the same boxes; scripts/smallscale_emulate.py --gravity fRn1 --split --kscan 30 --extra F5). v4.0's emulator_fRn1_diff.npz
# (68 cosmologies) is superseded. HOLDOUT: the hold-out runs of the final emulators.
FILES = {"LCDM": "emulator_LCDM.npz", "fRn1": "emulator_fRn1_diff_plusF5.npz"}
HOLDOUT = {"LCDM": "emulate_LCDM.json", "fRn1": "emulate_fRn1_diff_plusF5_split.json"}


# the mass extrapolation: the released rule of the bias (reports/EMU_thr_extrap.md section 4) joined to the emulator at the edge, so that
# b_new / b_edge is the anchor's own ratio; the sparsest density served; the smallest r at which the scaled curve was validated
EXTRAP_RULE = dict(n_edge=5, window=(-4.3, -4.0), mode="hold", weights="loo", join="full")
LGN_EXTRAP_MIN = -7.5
R_EXTRAP_VALIDATED = 5.0
LGN_EXTRAP_VALIDATED = -6.031      # the sparsest measured level of the test (mass cut 10^14.6 at the fiducial)


def runtime_tables(theta, gravity: str, threads: int = 1) -> model.Tables:
    """The backbone's tables at theta from ptbb.emu.runtime (CAMB + LPT + lattice; f(R) linear growth for fRn1)."""
    from . import runtime  # haloemu: relative import
    th = np.asarray(theta, float)
    k, pk = runtime.linear_pk(th[:4])
    tab = runtime.lpt_tables(th[:4], k, pk, threads=threads, logfR0=float(th[4]) if gravity == "fRn1" else None)
    return model.Tables(tab["r"], tab["lattice"]["T"]["Xi00"], tab["lattice"]["CT"]["Xi00"], tab["linear"]["r"], tab["linear"]["xi"])


TABLE_SOURCES = ("exact", "emulated")


class XiHH:
    """The predictor of one gravity. predict(theta, r=None, tables=None) -> dict (see the module docstring).

    tables (the source of the theory inputs when predict() is given no tables): 'emulated' (default since 2026-11-19, user decision)
    the table emulator (ptbb.tabemu.api: the tables and the bias anchor's linear P(k) in milliseconds, inside the tabemu design box,
    r <= 300 h^-1 Mpc; reports/TABEMU_20261118.md part B); 'exact' the run-time path, runtime_tables and the CAMB bias anchor,
    40-70 s for a new cosmology. Tables passed to predict() / predict_levels() always take the CAMB anchor (as before)."""

    def __init__(self, gravity: str, data_root: str = None, settings: Settings = None, emulator_path: str = None, tables: str = "emulated"):
        from .source import load_config  # haloemu: relative import (haloemu's stand-in: it raises)
        from . import thrbias  # haloemu: relative import
        assert gravity in FILES, gravity
        assert tables in TABLE_SOURCES, tables
        self.tables = tables
        self.gravity = gravity
        self.ST = settings or Settings()
        self.data_root = data_root or load_config()["paths"]["data_root"]
        self.G = data.grid(REPO)
        self.path = emulator_path or os.path.join(output_dir(self.data_root, self.ST), "emulator", FILES[gravity])
        self.em = load_emulator(self.path)
        self.bias = thrbias.load(gravity, REPO)
        self._thrbias = thrbias
        R, E = self.G["r"], self.G["edges"]
        self.fit = R < self.ST.r_max
        self.rc = R[self.fit]
        self.nf = int(self.fit.sum())
        self.basis = Basis(self.rc, float(E[self.nf]), self.ST.r_nodes, self.ST.dlnr_cubic, edges=E)
        self.BC = self.basis.design(np.log(self.rc))
        self.nb = self.basis.xn.size                                         # the bins below r_nodes (6)
        self.r_join = float(np.exp(self.basis.ln_edges[-1]))                 # 2.03
        self.r_hi = float(E[self.nf])                                        # 50.5, the curve's upper end
        self.pi, self.pj, self.lg_nbar = self.G["pi"], self.G["pj"], self.G["lgn"]

    def _anchor_source(self, tables) -> str:
        """The bias anchor's linear P(k): the table emulator's when the tables are built from it here, CAMB otherwise."""
        return "tabemu" if tables is None and self.tables == "emulated" else "camb"

    def backbone(self, theta, source: str = None):
        """b1 (28 levels) and alpha0; source: the anchor's linear P(k) ('camb' | 'tabemu'). None: this predictor's own source, i.e.
        'tabemu' for tables='emulated' (the default since 2026-11-19) and 'camb' for tables='exact'. (VelThr.backbone defaults to
        'camb': VelThr has no predictor-level source; its predict passes the source explicitly.)"""
        th = np.asarray(theta, float)
        source = source or self._anchor_source(None)
        anchor = self._thrbias.anchor_of(self.bias, th, source) if source != "camb" else None
        b1, a0 = self._thrbias.predict_bias(self.bias, th, check_range="raise", anchor=anchor)
        return np.asarray(b1, float), float(a0)

    def tables_at(self, theta, threads: int = 1) -> model.Tables:
        """The backbone's tables at theta from this predictor's source (self.tables)."""
        if self.tables == "emulated":
            from . import tabemu_api as api  # haloemu: relative import
            return api.xi_tables(theta, self.gravity, "emulated")
        return runtime_tables(theta, self.gravity, threads)

    def predict(self, theta, r=None, tables: model.Tables = None, threads: int = 1) -> dict:
        th = np.asarray(theta, float)
        assert th.size == (4 if self.gravity == "LCDM" else 5), f"{self.gravity}: theta has {th.size} entries"
        lo, hi = self.em.lcdm.lo if hasattr(self.em, "lcdm") else self.em.lo, self.em.lcdm.hi if hasattr(self.em, "lcdm") else self.em.hi
        if np.any(th[:4] < lo - 1e-9) or np.any(th[:4] > hi + 1e-9):
            raise ValueError(f"theta {th} outside the training design {lo} - {hi}")
        b1, a0 = self.backbone(th, self._anchor_source(tables))
        tab = tables if tables is not None else self.tables_at(th, threads)
        beta = thrfit.beta_of(b1 - 1.0)
        coef = coefficients(self.em.predict(th)[0], self.BC)                 # [pair, 20]
        bo = bin_operators(tab, b1, a0, self.ST, self.G, np.ones(self.pi.size, bool))
        ok = np.array([o is not None for o in bo["ops"]])
        Ab = a_bins(coef, bo["ops"])                                         # A on the fit bins (bin averages)
        ref_bin = np.array([o[1] if o is not None else np.full(self.nf, np.nan) for o in bo["ops"]])
        Tc = model.taper(self.rc, self.ST.taper)
        xb = bo["pt_bins"].copy()                                            # the default output: bin averages on the 40 bins
        xb[:, :self.nf] = np.maximum(-1.0, Tc * Ab * ref_bin + (1.0 - Tc) * bo["pt_bins"][:, :self.nf])
        out = {"gravity": self.gravity, "theta": th, "b1": b1, "alpha0": a0, "pair_i": self.pi, "pair_j": self.pj, "lg_nbar": self.lg_nbar,
               "ok": ok, "settings": self.ST.to_dict(), "emulator": self.path}
        if r is None:
            out.update({"r": self.G["r"], "edges": self.G["edges"], "kind": "bin averages", "xi": xb})
            return out
        r = np.atleast_1d(np.asarray(r, float))
        if np.any(r < float(self.G["edges"][0]) - 1e-12) or np.any(r > min(tab.rl.max(), tab.rlin.max())):
            raise ValueError(f"r must lie in [{self.G['edges'][0]:.3f}, {min(tab.rl.max(), tab.rlin.max()):.1f}]")
        xi = np.full((self.pi.size, r.size), np.nan)
        Tq, Cq, xl = tab.at(r)
        pt = np.stack([model.xi_pt(beta[i], beta[j], a0, Tq, Cq) for i, j in zip(self.pi, self.pj)])
        ref = np.stack([model.xi_ref(r, pt[p], xl, b1[i], b1[j], self.ST.blend) for p, (i, j) in enumerate(zip(self.pi, self.pj))])
        Tw = model.taper(r, self.ST.taper)
        mid = (r >= self.r_join) & (r <= self.r_hi)
        A = 1.0 + coef @ self.basis.design(np.log(np.clip(r, self.r_join, self.r_hi))).T
        xi[:, mid] = np.maximum(-1.0, Tw[mid] * A[:, mid] * ref[:, mid] + (1.0 - Tw[mid]) * pt[:, mid])
        xi[:, r > self.r_hi] = pt[:, r > self.r_hi]
        low = r < self.r_join
        if low.any():                                                        # interpolate xi in ln r through the bin values
            j = self.join_values(coef, tab, b1, a0, beta)
            x_nodes = np.log(np.r_[self.rc[:self.nb], self.r_join])
            for p in range(self.pi.size):
                xi[p, low] = np.interp(np.log(r[low]), x_nodes, np.r_[xb[p, :self.nb], j[p]])
            xi[:, low] = np.maximum(-1.0, xi[:, low])
        xi[~ok] = np.nan
        out.update({"r": r, "kind": "point values (below 2.03: interpolated in ln r between the bin values)", "xi": xi})
        return out

    def predict_levels(self, theta, lg_nbar, r=None, tables: model.Tables = None, threads: int = 1) -> dict:
        """xi_hh of every pair of the samples at the number densities lg_nbar [h^3 Mpc^-3, log10]: each one a trained level (within
        3e-3 dex of one of the 28) or SPARSER than the trained edge, down to LGN_EXTRAP_MIN (the mass extrapolation of the module
        docstring). r as in predict(). Returns xi [pair, r] for the pairs i <= j of the requested samples (pair_i, pair_j index
        lg_nbar), b1 of the samples, which of them are extrapolated, the trained level each is clipped to, the abundance-matched mass
        cut and the bias error of the extrapolated ones, and `validity` (what was tested). Densities between two trained levels are
        refused: the emulator has no curve there."""
        from . import thrext  # haloemu: relative import
        th = np.asarray(theta, float)
        lg = np.atleast_1d(np.asarray(lg_nbar, float))
        edge = float(self.lg_nbar.min())
        c = np.empty(lg.size, int)
        new = lg < edge - 3e-3
        for k, x in enumerate(lg):
            if new[k]:
                if x < LGN_EXTRAP_MIN - 1e-9:
                    raise ValueError(f"lg n = {x} is below the sparsest density served ({LGN_EXTRAP_MIN})")
                c[k] = int(np.argmin(self.lg_nbar))
            else:
                j = int(np.argmin(np.abs(self.lg_nbar - x)))
                if abs(self.lg_nbar[j] - x) > 3e-3:
                    raise ValueError(f"lg n = {x} is inside the trained range but not one of the 28 trained levels (nearest {self.lg_nbar[j]:.3f}); "
                                     "the emulator has curves at the trained levels only")
                c[k] = j
        base = self.predict(th, r=r, tables=tables, threads=threads)
        b_tr = np.asarray(base["b1"], float)
        b, sig, lgm = b_tr[c].copy(), np.full(lg.size, np.nan), np.full(lg.size, np.nan)
        if new.any():
            S = self.bias
            A = (S["lcdm"] if S.get("kind") == "product" else S)["anchor"]
            anchor = self._thrbias.anchor_at(th, A["z"], A["delta_mean"], source=self._anchor_source(tables))
            cut = anchor.mcut_of_lgn
            ext = thrext.extrapolate_bias(S, th, lg[new], anchor, cut, mcut_lcdm_of_lgn=cut if self.gravity == "fRn1" else None, **EXTRAP_RULE)
            b[new], sig[new], lgm[new] = np.asarray(ext["b1E"], float), np.asarray(ext["sigma_frac"], float), np.asarray(cut(lg[new]), float)
        qi, qj = thrfit.all_pairs(lg.size)
        index = {(int(a), int(b_)): p for p, (a, b_) in enumerate(zip(self.pi, self.pj))}
        rows = np.array([index[(min(c[i], c[j]), max(c[i], c[j]))] for i, j in zip(qi, qj)])
        ratio = b[qi] * b[qj] / (b_tr[c[qi]] * b_tr[c[qj]])
        xi = np.maximum(-1.0, base["xi"][rows] * ratio[:, None])
        out = {k: base[k] for k in ("gravity", "theta", "alpha0", "r", "kind", "settings", "emulator") if k in base}
        if "edges" in base:
            out["edges"] = base["edges"]
        out.update({"lg_nbar": lg, "pair_i": qi, "pair_j": qj, "xi": xi, "b1": b, "extrapolated": new, "clipped_level_lg_nbar": self.lg_nbar[c],
                    "lgM_cut_abundance_matched": lgm, "b1_sigma_frac": sig, "ok": np.asarray(base["ok"])[rows],
                    "validity": {"extrapolation": bool(new.any()),
                                 "scheme": "b1 of a new level: the Tinker-anchored rule with the abundance-matched cut, joined at the trained edge; "
                                           "xi = the emulator's curve with the new level replaced by the edge level, times the linear bias ratio; floored at -1",
                                 "validated": f"lg n >= {LGN_EXTRAP_VALIDATED} (mass cut 10^14.6 at the fiducial), r >= {R_EXTRAP_VALIDATED:g} h^-1 Mpc, the three "
                                              "100-box fiducials: 2-5 % in xi at 5-50 h^-1 Mpc, the bias about 2 % high",
                                 "not_validated": f"r < {R_EXTRAP_VALIDATED:g} h^-1 Mpc for an extrapolated sample (the exclusion feature moves with mass: 6-16 % "
                                                  "at 2-5, wrong below 2); samples sparser than the validated density (mass bins at the LCDM fiducial: within "
                                                  "5 % to 10^14.8, 8-16 % high at 10^14.8-15.2 below 30 h^-1 Mpc); the error grows with the distance from the edge",
                                 "beyond_validated_density": (lg < LGN_EXTRAP_VALIDATED - 1e-9).tolist()}})
        return out

    def join_values(self, coef, tab, b1, a0, beta):
        """xi of the spline curve at r_nodes (2.03), where the interpolation below joins it."""
        r = np.array([self.r_join * (1 + 1e-9)])
        Tq, Cq, xl = tab.at(r)
        A = 1.0 + coef @ self.basis.design(np.log(r)).T
        Tw = model.taper(r, self.ST.taper)
        out = np.empty(self.pi.size)
        for p, (i, j) in enumerate(zip(self.pi, self.pj)):
            pt = model.xi_pt(beta[i], beta[j], a0, Tq, Cq)
            ref = model.xi_ref(r, pt, xl, b1[i], b1[j], self.ST.blend)
            out[p] = max(-1.0, float(Tw[0] * A[p, 0] * ref[0] + (1.0 - Tw[0]) * pt[0]))
        return out
