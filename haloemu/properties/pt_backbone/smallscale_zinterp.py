# Copied from ptbackbone ptbb/smallscale/zinterp.py (commit 2f4448a, sha256 2123a859fefa9477189faafc189a3ed1452b7a227316fac3a56a46e5f67059b8) for haloemu's pt emulators
# (haloemu/properties/pt_backbone/smallscale_zinterp.py; the new redshifts of the threshold emulators, 2026-12-19). Only the import lines marked below were changed (relative
# imports inside this subpackage); nothing else was edited. Origin: <data>/ptbackbone (branch xi-z0505-20261217).
# XiHHAtRedshift.__init__ builds ptbackbone's four predictors from its repository and data root: haloemu never calls it;
# haloemu.properties.pt_backbone.threshold_redshift gives the class the predictors of the released emulators. interpolate and
# XiHHAtRedshift.predict are ptbackbone's, unchanged.
"""xi_hh(r | n_i, n_j; theta, z) of the density-threshold samples at any redshift from 0.2538 to 0.9990 (user's plan of 2026-12-18).

    from ptbb.smallscale.zinterp import XiHHAtRedshift
    P = XiHHAtRedshift("fRn1")
    out = P.predict(theta, 0.6)                    # the 40 measurement bins; theta = (Omega_m, h, n_s, S_8[, logf_R0])
    out = P.predict(theta, 0.6, r=[...], lg_nbar=[-3.0, -6.0])     # point values; other samples (sparser than -5.542: extrapolated)

Emulators exist at four redshifts: 0.2538 (ptbb.smallscale.predict.XiHH, as served) and 0.5054, 0.7482, 0.9990 (ptbb.smallscale.zpredict.XiHHz).
Each one is evaluated at theta for the same samples (fixed number density) and the same r, and xi itself is interpolated in the scale factor with a
monotone piecewise cubic through the four values (scipy's PchipInterpolator: between two trained redshifts the result never leaves the range of their two
values); b1 and alpha0 likewise. Within 0.002 of a trained redshift the result is that emulator itself. Nothing is fitted and the fiducial run is not used.
Test against the 100-box runs at the snapshots between the trained redshifts: scripts/z_interp_test.py.

Until 2026-12-19 this was the cubic polynomial through the four values of ln(1 + xi). Below 2 Mpc/h, where close pairs are excluded and xi falls to -1 at
a radius that moves with redshift, that cubic overshot by large factors (found by the review of 2026-12-19; the test then started at 2 Mpc/h). The monotone
form cannot overshoot, and at 2-50 Mpc/h it is slightly closer to the 100-box runs than the cubic was.

Time: the theory tables of a new cosmology are needed at the four redshifts; all four come from the fast table emulators (ptbb.tabemu) unless given
(tables={0.50: ..., 0.75: ..., 1.00: ...}), about 2 s per redshift.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from .redshifts import REDSHIFTS  # haloemu: relative import (the same table as ptbb/config.py)

KEYS = (0.25, 0.50, 0.75, 1.00)
Z_RANGE = (REDSHIFTS[0.25]["z"], REDSHIFTS[1.00]["z"])
FLOOR = 1e-6


def interpolate(z_nodes, y, z):
    """y [node, ...], given at the redshifts z_nodes, at z: the monotone piecewise cubic (PCHIP) in the scale factor. Between two nodes the result stays
    within their two values."""
    a = 1.0 / (1.0 + np.asarray(z_nodes, float))
    o = np.argsort(a)
    return PchipInterpolator(a[o], np.asarray(y, float)[o], axis=0)(1.0 / (1.0 + float(z)))


class XiHHAtRedshift:
    def __init__(self, gravity: str, keys=KEYS, data_root: str = None):
        from .smallscale_predict import XiHH  # haloemu: relative import
        from .smallscale_zpredict import XiHHz  # haloemu: relative import
        self.gravity, self.keys = gravity, tuple(round(float(k), 2) for k in keys)
        self.z = np.array([REDSHIFTS[k]["z"] for k in self.keys])
        self.nodes = {k: (XiHH(gravity, data_root=data_root) if k == 0.25 else XiHHz(gravity, k, data_root=data_root)) for k in self.keys}
        first = self.nodes[self.keys[0]]
        assert all(np.allclose(n.lg_nbar, first.lg_nbar, atol=1e-6) and np.allclose(n.G["edges"], first.G["edges"]) for n in self.nodes.values()), "the emulators differ in samples or bins"
        self.lg_nbar, self.G = first.lg_nbar, first.G

    def predict(self, theta, z, r=None, lg_nbar=None, tables: dict = None, threads: int = 1) -> dict:
        """tables: {redshift label: ptbb.smallscale.model.Tables} for any of the trained redshifts (the others are computed). lg_nbar: the samples
        (default the 28 trained ones); samples sparser than -5.542 are extrapolated at each trained redshift as there (predict_levels)."""
        z = float(z)
        if not (self.z.min() - 2e-3 <= z <= self.z.max() + 2e-3):
            raise ValueError(f"z = {z} outside {self.z.min():.4f} ... {self.z.max():.4f}")
        tables = tables or {}
        near = np.flatnonzero(np.abs(self.z - z) <= 2e-3)
        use = [self.keys[int(near[0])]] if near.size else list(self.keys)
        out = []
        for k in use:
            n = self.nodes[k]
            out.append(n.predict(theta, r=r, tables=tables.get(k), threads=threads) if lg_nbar is None
                       else n.predict_levels(theta, lg_nbar, r=r, tables=tables.get(k), threads=threads))
        o = dict(out[0])
        if len(out) > 1:
            zs = [REDSHIFTS[k]["z"] for k in use]
            o["xi"] = interpolate(zs, [x["xi"] for x in out], z)
            o["xi"] = np.where(np.all([x["xi"] <= -1.0 + FLOOR for x in out], axis=0), -1.0, o["xi"])
            o["b1"] = interpolate(zs, [x["b1"] for x in out], z)
            o["alpha0"] = float(interpolate(zs, [x["alpha0"] for x in out], z))
            o["ok"] = np.all([x["ok"] for x in out], axis=0)
            for k in ("settings", "emulator", "validity", "b1_sigma_frac", "lgM_cut_abundance_matched"):
                o.pop(k, None)
        o.update({"z": z, "from_redshifts": [REDSHIFTS[k]["z"] for k in use], "method": "the emulator of this redshift" if len(out) == 1 else
                  "xi and b1 interpolated in the scale factor (monotone piecewise cubic) through the emulators of from_redshifts"})
        return o
