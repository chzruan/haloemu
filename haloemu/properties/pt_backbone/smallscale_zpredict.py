# Copied from ptbackbone ptbb/smallscale/zpredict.py (commit 2f4448a, sha256 f2803a1bca71fdcb67603f1e3d736437a0acc6c16890c7847ae7577fa4acc66d) for haloemu's pt emulators
# (haloemu/properties/pt_backbone/smallscale_zpredict.py; the new redshifts of the threshold emulators, 2026-12-19). Only the import lines marked below were changed (relative
# imports inside this subpackage); nothing else was edited. Origin: <data>/ptbackbone (branch xi-z0505-20261217).
# XiHHz.__init__ reads ptbackbone's repository and data root and halocat's density product (REPO, load_config, load_final, zdata): haloemu
# never calls it; haloemu.properties.pt_backbone.threshold_redshift builds the predictor from the files stored with the released
# emulators and gives it the released table emulators (tabemu_redshift). inputs_at, _seed_anchor, backbone, tables_at and
# predict_levels are ptbackbone's, unchanged.
"""xi_hh(r | n_i, n_j; theta) at the redshifts of December 2026 (keys 0.50, 0.75, 1.00): the predictor of z = 0.25 (ptbb.smallscale.predict.XiHH) with the
emulators of scripts/z_train_bias.py and scripts/z_smallscale.py.

    from ptbb.smallscale.zpredict import XiHHz
    P = XiHHz("fRn1", 0.50)
    out = P.predict(theta)               # the 40 measurement bins, bin averages; theta = (Omega_m, h, n_s, S_8[, logf_R0])
    out = P.predict(theta, r=[...])      # point values

The theory tables come from the table emulators (milliseconds; since 2026-12-19): for LCDM from those of z = 0.25 at a rescaled S_8 (ptbb.tabemu.zlcdm), for
f(R) from the redshift's own (<data_root>/tabemu_z<key>/emulator/tabemu_fRn1.npz; where that file does not exist yet they are computed, 40-120 s). The bias
anchor's linear P(k) is then the same emulated one. XiHHz(..., tables="exact") computes them at theta (CAMB + the one-loop code); tables= passes them in.
Sparser samples than the trained ones: predict_levels (the scheme of z = 0.25; tested by scripts/z_extrapolation_test.py)."""
from __future__ import annotations

import os

import numpy as np

from .redshifts import REDSHIFTS, zprod, ztag  # haloemu: relative import (the same table and functions as ptbb/config.py)
from .source import load_config  # haloemu: relative import (haloemu's stand-in: it raises)
from . import thrbias  # haloemu: relative import
from .pieces import load_final  # haloemu: relative import (the same function as ptbb/emu/final.py)
from . import smallscale_model as model  # haloemu: relative import
from .smallscale_emulator import load_emulator  # haloemu: relative import
from .smallscale_predict import REPO, XiHH  # haloemu: relative import
from .smallscale_settings import Settings  # haloemu: relative import
from .smallscale_spline import Basis  # haloemu: relative import
from .thrfit import all_pairs, fit_sel  # haloemu: relative import

FILES = {"LCDM": "emulator_LCDM.npz", "fRn1": "emulator_fRn1_plusF5.npz"}        # f(R): trained with F5 (user, 2026-12-17)


class XiHHz(XiHH):
    def __init__(self, gravity: str, key: float, data_root: str = None, tables: str = "emulated"):
        key = round(float(key), 2)
        if key not in REDSHIFTS or key == 0.25:
            raise ValueError(f"redshift key {key}: use one of {sorted(k for k in REDSHIFTS if k != 0.25)} (z = 0.25: ptbb.smallscale.predict.XiHH)")
        if tables not in ("emulated", "exact"):
            raise ValueError(f"tables {tables!r}: 'emulated' or 'exact'")
        self.key, self.z, self.gravity = key, REDSHIFTS[key]["z"], gravity
        self.ST = Settings()
        self.data_root = data_root or load_config()["paths"]["data_root"]
        self.table_emulator = os.path.join(self.data_root, f"tabemu_z{key:.2f}", "emulator", "tabemu_fRn1.npz") if gravity == "fRn1" else "ptbb.tabemu.zlcdm"
        self.tables = tables if (gravity == "LCDM" or os.path.exists(self.table_emulator)) else "exact"
        self._tabem, self._last = None, None
        self.path = os.path.join(self.data_root, "smallscale", zprod(key), "emulator", FILES[gravity])
        self.em = load_emulator(self.path)
        self.bias, self._thrbias = load_final(os.path.join(REPO, "reports", f"EMU_thr{ztag(key)}", f"final_emulator_{gravity}.pkl")), thrbias
        assert abs(self.bias["record"]["redshift"] - self.z) < 1e-9 and abs(float(np.load(self.path)["redshift"]) - self.z) < 1e-9, "emulators of different redshifts"
        from .source import zdata  # haloemu: relative import (haloemu's stand-in for ptbb.zdata: any use raises)
        x = zdata._ds().load_xi("LCDM", 0, zdata.BRACKET[key][0], boxes=[1])          # the bins and samples
        pi, pj = all_pairs(zdata.LEVELS.size)
        self.G = {"levels": zdata.LEVELS, "lgn": x["log10_nbar"][zdata.LEVELS], "r": x["r"], "edges": x["r_edges"], "sel": fit_sel(x["r"], x["r_edges"]), "pi": pi, "pj": pj,
                  "autos": np.flatnonzero(pi == pj)}
        R, E = self.G["r"], self.G["edges"]
        self.fit = R < self.ST.r_max
        self.rc, self.nf = R[self.fit], int(self.fit.sum())
        self.basis = Basis(self.rc, float(E[self.nf]), self.ST.r_nodes, self.ST.dlnr_cubic, edges=E)
        self.BC = self.basis.design(np.log(self.rc))
        self.nb = self.basis.xn.size
        self.r_join, self.r_hi = float(np.exp(self.basis.ln_edges[-1])), float(E[self.nf])
        self.pi, self.pj, self.lg_nbar = pi, pj, self.G["lgn"]

    def inputs_at(self, theta) -> dict:
        """The emulated theory inputs at theta (the dict of ptbb.tabemu.exact; the last one is kept)."""
        th = np.asarray(theta, float)
        key = tuple(np.round(th, 12).tolist())
        if self._last is None or self._last[0] != key:
            if self.gravity == "LCDM":
                from .tabemu_zlcdm import lcdm_inputs  # haloemu: relative import
                inp = lcdm_inputs(th, self.z)
            else:
                if self._tabem is None:
                    from . import tabemu_emulator as tab  # haloemu: relative import
                    self._tabem = tab.load(self.table_emulator)
                    assert abs(self._tabem.meta["z"] - self.z) < 1e-9, "the table emulator of another redshift"
                inp = self._tabem.inputs(th)
            self._last = (key, inp)
        return self._last[1]

    def _seed_anchor(self, theta, tables=None):
        """With emulated tables the bias anchor takes the linear P(k) of the same emulated inputs (ptbb.tabemu.exact.anchor). It is stored under the key
        that thrbias.anchor_at looks up for the source 'tabemu', so the code of z = 0.25 finds it (and does not ask the z = 0.25 emulator for it)."""
        if self._anchor_source(tables) != "tabemu":
            return
        from . import tabemu_exact as exact  # haloemu: relative import
        th = np.asarray(theta, float)
        A = (self.bias["lcdm"] if self.bias.get("kind") == "product" else self.bias)["anchor"]
        key = tuple(np.round(th[:4], 12).tolist()) + (float(A["z"]), float(A["delta_mean"]), "tabemu")
        self._thrbias._cache_anchor(key, exact.anchor(self.inputs_at(th), A["z"], A["delta_mean"]))

    def backbone(self, theta, source: str = None):
        if (source or self._anchor_source(None)) == "tabemu":
            self._seed_anchor(theta)
        return super().backbone(theta, source)

    def tables_at(self, theta, threads: int = 1) -> model.Tables:
        if self.tables == "emulated":
            return model.Tables.from_inputs(self.inputs_at(theta))
        from . import runtime  # haloemu: relative import
        th = np.asarray(theta, float)
        k, pk = runtime.linear_pk(th[:4])
        t = runtime.lpt_tables(th[:4], k, pk, z=self.z, threads=threads, logfR0=float(th[4]) if self.gravity == "fRn1" else None)
        return model.Tables(t["r"], t["lattice"]["T"]["Xi00"], t["lattice"]["CT"]["Xi00"], t["linear"]["r"], t["linear"]["xi"])

    def predict_levels(self, theta, lg_nbar, r=None, tables: model.Tables = None, threads: int = 1) -> dict:
        """xi_hh of samples sparser than the trained ones (lg n < -5.542), the scheme of z = 0.25 unchanged (XiHH.predict_levels): the bias from the Tinker
        relation at this redshift joined to the emulator at the edge, and the edge sample's curve times the ratio of the linear biases. Test against the
        five sparser measured samples (lg n = -5.64 ... -6.03) at the LCDM, F5 and F6 runs: scripts/z_extrapolation_test.py."""
        self._seed_anchor(theta, tables)
        out = super().predict_levels(theta, lg_nbar, r=r, tables=tables, threads=threads)
        v = out["validity"]
        out["validity"] = {"extrapolation": v["extrapolation"], "scheme": v["scheme"], "beyond_validated_density": v["beyond_validated_density"], "redshift": self.z,
                           "test": f"<data_root>/smallscale/z{self.key:.2f}/extrapolation_test.json (lg n >= -6.031, three 100-box runs)",
                           "not_validated": "r < 5 h^-1 Mpc for an extrapolated sample (the exclusion feature moves with mass); samples sparser than lg n = -6.031"}
        return out
