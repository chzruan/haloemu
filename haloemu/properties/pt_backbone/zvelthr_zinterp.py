# Copied from ptbackbone ptbb/velthr/zinterp.py (the state after the review of 2026-12-22: base commit 38e754a with that day's fixes on top; sha256 ae11cb1210c524b311961dc22b45230ac68e044ad88c1a518b7ca6faabea91bf) for
# haloemu's pairwise-velocity moments at any redshift from 0.25 to 1.00 (haloemu/properties/pt_backbone/zvelthr_zinterp.py). Copied again on
# 2026-12-22; the copy of 2026-12-21 had sha256 ead07bb6db3261091ca3c04205e2ec0b49465e40e5a0f3efc1b9cabc520e7e26. Only the import lines marked
# below were changed (relative imports inside this subpackage); nothing else was edited. Origin: <data>/ptbackbone (branch master).
# VelAtRedshift.__init__ and _node build ptbackbone's own predictors from its repository and data root: haloemu never calls them;
# haloemu.properties.pt_backbone.velocity_redshift gives the class the released emulators of the four redshifts (the z = 0.25 end:
# the emulators released at z = 0.25, on the continuation ptbackbone's z = 0.25 classes have, the rule). interpolate_cells,
# node_outputs, _all_nodes and predict_levels are ptbackbone's, unchanged. `interpolate` is haloemu's existing copy
# (smallscale_zinterp.py, from ptbb/smallscale/zinterp.py: the same function in ptbackbone today).
# ---- end of the header written for haloemu; below it the file is ptbackbone's but for the marked lines ----
"""The pairwise velocity moments of the density-threshold samples at any redshift from 0.2538 to 0.9990 (2026-12-21; the velocity
counterpart of ptbb.smallscale.zinterp for xi_hh, and the same method).

    from ptbb.velthr.zinterp import VelAtRedshift
    P = VelAtRedshift("fRn1")
    out = P.predict_levels(theta, 0.6)                              # the 28 trained samples; theta = (Omega_m, h, n_s, S_8[, logf_R0])
    out = P.predict_levels(theta, 0.6, lg_nbar=[-3.0, -6.0])        # other samples (sparser than -5.542: continued at each redshift)

Emulators exist at four redshifts: 0.2538 (ptbb.velthr.predict.VelThr and the classes of scripts/vel_msum_mdif_predict.py,
vel_m3_levels.py, vel_m4_levels.py) and 0.5054, 0.7482, 0.9990 (the same classes with key=...). Each one is evaluated at theta for the
same samples (fixed number density) on the same 59 shells, and every moment about zero (m10, m20, m02, m30, m12, m40, m22, m04) is
interpolated in the scale factor with the monotone piecewise cubic through the four values (scipy's PchipInterpolator: between two
trained redshifts the result never leaves the range of their two values). Then m_sum = m20 + m02, m_dif = m20 - m02 and
c20 = m20 - m10^2 are formed from the interpolated moments. Where that c20 is not positive it is returned as NaN and the cell is marked
in `c20_not_positive`, as the trained redshifts do (since 2026-12-22, review finding A5; until then the number was returned without a
mark); m20, m_sum and m_dif of such a cell are returned. Within 0.002 of a trained redshift the result is that redshift's own output,
unchanged, with that redshift's own `c20_not_positive`. Nothing is fitted and no fiducial run is used.

The minimum pair separation moves with redshift (at a fixed number density the haloes are heavier at low redshift), so a cell can be
empty at one trained redshift and filled at another. A cell is filled if it is filled at BOTH trained redshifts next to z; the curve
then runs through the trained redshifts that have it (with two of them it is a straight line in the scale factor).

Samples sparser than the trained edge (lg n < -5.542): each trained redshift continues them first, as it does when asked alone, and
the continued values are interpolated. At 0.5054, 0.7482 and 0.9990 the continuation is the argument `continuation` ('measured', the
default there, or 'rule'); at z = 0.2538 only the rule exists, so between 0.2538 and 0.5054 the default mixes the rule at the lower
end with the measured ratio at the upper end. Served down to lg n = -7.378, as at the new redshifts.

Test against the 100-box runs at the snapshots between the trained redshifts: scripts/z_vel_interp_test.py. Its part for sparser
samples (z = 0.604 and 0.883) is NOT an independent test of the default continuation: it uses boxes 6-100 of the LCDM run, the boxes
the measured ratio was fitted on at the neighbouring snapshots (0.4825 and 0.5290, 0.7482, 0.9990). The shells at 1.88 and 2.11 Mpc/h,
which the default continuation serves, are scored by no test at the trained redshifts (scripts/z_vel_sparse_test.py starts at 2.12
Mpc/h, the shell centre is 2.112; the test at other cosmologies starts at 5 Mpc/h). Between the redshifts the band 2-5 Mpc/h of that
part begins at 2.0 Mpc/h and so takes in the shell at 2.11 (about one cell in eight of the band), on the boxes of the fit; 1.88 lies
below every band of that script.
"""
from __future__ import annotations

import os
import sys

import numpy as np

from .redshifts import REDSHIFTS  # haloemu: relative import
from .smallscale_zinterp import interpolate  # haloemu: relative import

KEYS = (0.25, 0.50, 0.75, 1.00)
Z_RANGE = (REDSHIFTS[0.25]["z"], REDSHIFTS[1.00]["z"])
Z_TOL = 2e-3                                   # within this of a trained redshift: that redshift's own output
KINDS = ("m10", "second", "third", "fourth")
ABOUT_ZERO = {"m10": ("m10",), "second": ("m20", "m02"), "third": ("m30", "m12"), "fourth": ("m40", "m22", "m04")}
CONTINUATIONS = ("measured", "rule")


def interpolate_cells(z_nodes, y, z) -> np.ndarray:
    """y [node, ...] at the redshifts z_nodes, at z (inside their range). Cell by cell: the monotone cubic in the scale factor through
    the nodes where the cell has a value, if it has one at both nodes next to z; NaN otherwise."""
    zn = np.asarray(z_nodes, float)
    o = np.argsort(zn)
    zn, y = zn[o], np.asarray(y, float)[o]
    j = int(np.clip(np.searchsorted(zn, float(z)), 1, zn.size - 1))                      # the nodes next to z: j - 1 and j
    flat = y.reshape(zn.size, -1)
    fin = np.isfinite(flat)
    ok = fin[j - 1] & fin[j]
    code = (fin * (2 ** np.arange(zn.size))[:, None]).sum(0)
    out = np.full(flat.shape[1], np.nan)
    for c in np.unique(code[ok]):
        sel, use = ok & (code == c), (int(c) >> np.arange(zn.size)) & 1 == 1
        out[sel] = interpolate(zn[use], flat[use][:, sel], z)
    return out.reshape(y.shape[1:])


class VelAtRedshift:
    def __init__(self, gravity: str, keys=KEYS, kinds=KINDS):
        if gravity not in ("LCDM", "fRn1"):
            raise ValueError(f"gravity is 'LCDM' or 'fRn1', got {gravity!r}")
        if not set(kinds) <= set(KINDS):
            raise ValueError(f"kinds {kinds!r}: any of {KINDS}")
        self.gravity, self.keys, self.kinds = gravity, tuple(round(float(k), 2) for k in keys), tuple(kinds)
        self.z = np.array([REDSHIFTS[k]["z"] for k in self.keys])
        self.nodes = {k: self._node(k) for k in self.keys}
        first = self.nodes[self.keys[0]][self.kinds[0]]
        self.lg_nbar = np.asarray((first if self.kinds[0] == "m10" else first.m10).lg_nbar, float)
        self.r = np.asarray((first if self.kinds[0] == "m10" else first.m10).G["r"], float)
        for n in self.nodes.values():
            for kind, p in n.items():
                q = p if kind == "m10" else p.m10
                assert np.allclose(q.lg_nbar, self.lg_nbar, atol=1e-6) and np.allclose(q.G["r"], self.r), "the emulators differ in samples or shells"
        self._last = None

    def _node(self, key: float) -> dict:
        """The predictors of one trained redshift: {'m10': ..., 'second': ..., 'third': ..., 'fourth': ...} (those asked for)."""
        from .zvelthr_predict import REPO, VelThr  # haloemu: relative import
        from .zvelthr_zpredict import VelThrz  # haloemu: relative import
        scripts = os.path.join(REPO, "scripts")
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        kw = {} if key == 0.25 else {"key": key}
        out = {}
        if "m10" in self.kinds:
            out["m10"] = VelThr("m10", self.gravity) if key == 0.25 else VelThrz("m10", self.gravity, key)
        if "second" in self.kinds:
            from .zvelthr_msum_mdif import MsumMdif  # haloemu: relative import
            out["second"] = MsumMdif(self.gravity, **kw)
        if "third" in self.kinds:
            from .zvelthr_m3_levels import M3Levels  # haloemu: relative import
            out["third"] = M3Levels(self.gravity, **kw)
        if "fourth" in self.kinds:
            from .zvelthr_m4_levels import M4Levels  # haloemu: relative import
            out["fourth"] = M4Levels(self.gravity, **kw)
        return out

    def node_outputs(self, theta, key: float, lg_nbar, continuation: str = "measured") -> dict:
        """What the predictors of one trained redshift return for these samples: {kind: its dict}. z = 0.2538 has the rule alone."""
        lg = np.atleast_1d(np.asarray(lg_nbar, float))
        out = {}
        for kind, p in self.nodes[key].items():
            kw = {"continuation": continuation} if (key != 0.25 and kind in ("m10", "second")) else {}
            out[kind] = p.predict_levels(theta, lg, **kw)
        return out

    def _all_nodes(self, theta, lg, continuation) -> dict:
        tag = (tuple(np.round(np.asarray(theta, float), 12).tolist()), tuple(np.round(lg, 9).tolist()), continuation)
        if self._last is None or self._last[0] != tag:                      # the last call is kept: many redshifts at one cosmology
            self._last = (tag, {k: self.node_outputs(theta, k, lg, continuation) for k in self.keys})
        return self._last[1]

    def predict_levels(self, theta, z, lg_nbar=None, continuation: str = "measured", keep_nodes: bool = False) -> dict:
        """The moments about zero of every pair i <= j of the samples lg_nbar (default the 28 trained ones) at the redshift z, [pair, 59];
        NaN inside the minimum pair separation (module docstring). Keys: m10; m20, m02, msum, mdif, c20; m30, m12; m40, m22, m04 (those
        of the kinds this object was made with), pair_i, pair_j, r, lg_nbar, z, from_redshifts, method. With the second moments also
        `c20_not_positive` [pair, 59]: the cells where c20 = m20 - m10^2 is not positive and is returned as NaN (between the trained
        redshifts from the interpolated moments; at a trained redshift that redshift's own mark). keep_nodes: also `nodes`, the full
        outputs of the trained redshifts used, with their own marks and records."""
        z = float(z)
        if continuation not in CONTINUATIONS:
            raise ValueError(f"continuation {continuation!r}: one of {CONTINUATIONS}")
        if not (self.z.min() - Z_TOL <= z <= self.z.max() + Z_TOL):
            raise ValueError(f"z = {z} outside {self.z.min():.4f} ... {self.z.max():.4f}")
        lg = self.lg_nbar if lg_nbar is None else np.atleast_1d(np.asarray(lg_nbar, float))
        near = np.flatnonzero(np.abs(self.z - z) <= Z_TOL)
        if near.size:
            key = self.keys[int(near[0])]
            N = {key: self.node_outputs(theta, key, lg, continuation)}
        else:
            N = self._all_nodes(theta, lg, continuation)
        use = list(N)
        first = N[use[0]][self.kinds[0]]
        pi, pj = np.asarray(first["pair_i"]), np.asarray(first["pair_j"])
        out = {"pair_i": pi, "pair_j": pj, "r": self.r, "lg_nbar": lg, "z": z, "from_redshifts": [REDSHIFTS[k]["z"] for k in use],
               "continuation": continuation}
        for kind in self.kinds:
            for k in use:
                assert np.array_equal(N[k][kind]["pair_i"], pi) and np.array_equal(N[k][kind]["pair_j"], pj), "the pairs differ between the predictors"
            for m in ABOUT_ZERO[kind]:
                y = [np.asarray(N[k][kind][m], float) for k in use]
                out[m] = y[0] if len(use) == 1 else interpolate_cells(out["from_redshifts"], y, z)
        if "second" in self.kinds:
            if len(use) == 1:                                                # the trained redshift's own numbers, unchanged
                out.update({m: np.asarray(N[use[0]]["second"][m], float) for m in ("msum", "mdif", "c20")})
                out["c20_not_positive"] = np.asarray(N[use[0]]["second"]["c20_not_positive"], bool)
                if "m10" not in self.kinds:
                    out["m10"] = np.asarray(N[use[0]]["second"]["m10"], float)
            else:
                if "m10" not in self.kinds:
                    out["m10"] = interpolate_cells(out["from_redshifts"], [np.asarray(N[k]["second"]["m10"], float) for k in use], z)
                c20 = out["m20"] - out["m10"] ** 2
                with np.errstate(invalid="ignore"):
                    bad = np.isfinite(c20) & (c20 <= 0)                      # as the trained redshifts: no value, and the mark
                out.update({"msum": out["m20"] + out["m02"], "mdif": out["m20"] - out["m02"], "c20": np.where(bad, np.nan, c20),
                            "c20_not_positive": bad})
        out["method"] = ("the emulators of this redshift" if len(use) == 1 else
                         "each moment about zero interpolated in the scale factor (monotone piecewise cubic) through the emulators of from_redshifts; "
                         "msum, mdif and c20 formed from the interpolated m20, m02 and m10")
        if keep_nodes:
            out["nodes"] = N
        return out
