# Copied from ptbackbone ptbb/velthr/zpredict.py (the state after the review of 2026-12-22: base commit 38e754a with that day's fixes on top; sha256 c7fdaa854f0d1979354d7915e172c66e372ae0a563ac1ff97fbfb9aef913a74b)
# for haloemu's pairwise-velocity emulators at the redshifts 0.50, 0.75, 1.00 (haloemu/properties/pt_backbone/zvelthr_zpredict.py). Copied
# again on 2026-12-22; the copy of 2026-12-21 was of commit 5664a08, sha256 02c63db753a6bcadd3fade8f64fa8b2b462e4b8e4eb71a49ea906e68b8d48a23.
# Only the import lines marked below were changed (relative imports inside this subpackage); nothing else was edited. Origin: <data>/ptbackbone (branch master).
# VelThrz.__init__ reads ptbackbone's repository, data root and halocat's products (load_config, load_final, zsource.grid, the bias
# file's path): haloemu never calls it; haloemu.properties.pt_backbone.velocity_redshift builds the predictor from the files stored with
# the released emulators and gives it the released table emulators. inputs_at, tables_at, _seed_anchor, backbone, _inputs, predict,
# predict_levels, _measured, continuation_record, refuse_untested, check_file_redshift and the texts are ptbackbone's, unchanged.
# Not served: stored_tables (ptbackbone's stored tables) and tables='exact' (tabemu_exact.py holds no theory_inputs).
# zsource is haloemu's stand-in (source.py): any use raises.
# ---- end of the header written for haloemu; below it the file is ptbackbone's but for the marked lines ----
"""The mean infall m10(r | n_i, n_j; theta) of the density-threshold samples at the redshifts of December 2026 (keys 0.50, 0.75,
1.00): the predictor of z = 0.25 (ptbb.velthr.predict.VelThr) with the emulators trained per redshift (2026-12-20, PROGRESS.md).

    from ptbb.velthr.zpredict import VelThrz
    P = VelThrz("m10", "fRn1", 0.50)
    out = P.predict(theta)                              # [406 pairs, 59 bins], bin averages; theta = (Omega_m, h, n_s, S_8[, logf_R0])
    out = P.predict(theta, *P.stored_tables(0))         # with the stored theory tables of a training model or a fiducial run

What changes against z = 0.25, and nothing else:
  the emulator    <data_root>/velthr/m10/v6-grid59_z<key>/emulator/emulator_LCDM_line.npz, emulator_fRn1_line_lcdm.npz (the same
                  names: f(R) carries LCDM's straight-line coefficients);
  the bias        the bias emulator of the redshift, reports/EMU_thr_z<key>/final_emulator_<gravity>.pkl (the one the training used);
  the tables      emulated (default; milliseconds): LCDM from the table emulators of z = 0.25 at a rescaled S_8 (ptbb.tabemu.zlcdm), f(R)
                  from the redshift's own (<data_root>/tabemu_z<key>/emulator/tabemu_fRn1.npz); the bias anchor then takes the same
                  emulated linear P(k), as ptbb.smallscale.zpredict does. tables="exact": CAMB and the one-loop code at theta (minutes);
  the mask        the minimum pair separation uses the virial radius at the snapshot's own redshift, as the training data did
                  (ptbb.zvel.exclusion_radius), not halocat's z = 0.25.
The redshift is the argument `key`, not PTBB_REDSHIFT, so predictors of several redshifts can live in one process.

Samples sparser than the 28 trained ones (lg n < -5.542): predict_levels serves them down to LGN_TESTED = -7.378, the 45 most massive
haloes of a box, the sparsest sample measured at these redshifts (scripts/z_sparse_velocity.py, 2026-12-21); sparser is refused. By
default (continuation='measured'; USER 2026-12-21, after the review of that day) m10 of a pair with a sparser sample is the emulated
m10 of the edge pair times the ratio measured in the fiducial LCDM boxes of the redshift (ptbb.velthr.zmeasured); continuation='rule'
gives the continuation of z = 0.25 unchanged (ptbb.velthr.extrap; tested to -6.031 by scripts/z_vel_massextrap_test.py, TESTED below,
and beyond by scripts/z_vel_sparse_test.py). The moments beyond m10 have their own classes (scripts/vel_msum_mdif_predict.py,
vel_m3_levels.py, vel_m4_levels.py)."""
from __future__ import annotations

import os

import numpy as np

from .redshifts import REDSHIFTS, product_set, ztag; from .source import load_config  # haloemu: relative import
from . import thrbias  # haloemu: relative import
from .pieces import load_final  # haloemu: relative import
from . import velthr_source as data, velthr_extrap as extrap, velthr_model as model; from .source import zsource  # haloemu: relative import
from .velthr_emulator import Saved  # haloemu: relative import
from . import zvelthr_zmeasured as zmeasured  # haloemu: relative import
from .zvelthr_predict import DEFAULT_VERSION, REPO, VelThr, emulator_file  # haloemu: relative import

MOMENTS = ("m10",)
TABLES = ("emulated", "exact")
LGN_TESTED = zmeasured.LGN_SERVED       # -7.378, the 45 most massive haloes of a box: the sparsest sample measured at these redshifts
#                                         (scripts/z_sparse_velocity.py, 2026-12-21; until then -6.031, the sparsest of halocat's 33 samples)
LGN_HALOCAT = -6.031                    # the reach of the first tests (TESTED, TESTED_HIGHER below)
TESTED = {                # scripts/z_vel_massextrap_test.py, 2026-12-21: <data_root>/velthr/massextrap/z_test_m10_z<key>.json. The five measured
    #                       samples lg n = -5.640 ... -6.031 at the LCDM, F5 and F6 runs (boxes 6-100; the three share phases); rms of prediction /
    #                       data - 1 in per cent, ranges 2.12-5 / 5-10 / 10-30 / 30-60 / 60-150 h^-1 Mpc, lowest-highest of the three runs
    0.50: "one new member 1.5-2.4 / 1.4-2.9 / 1.2-2.2 / 1.4-2.5 / 2.8-3.7 % (hold 7-8 %); two new members 3.3-4.4 / 3.7-5.3 / 3.5-4.5 / 4.1-5.4 / "
          "4.1-5.3 % (hold 6-11 %)",
    0.75: "one new member 1.0-1.4 / 0.8-2.0 / 1.0-1.7 / 0.9-1.9 / 1.5-2.9 % (hold 5-8 %); two new members 1.5-2.7 / 2.4-3.7 / 6.3-6.5 / 6.4-7.2 / "
          "2.3-4.6 % (hold 7-11 %)",
    1.00: "one new member 1.1-2.1 / 1.2-2.4 / 1.1-1.7 / 0.8-1.1 / 1.1-1.2 % (hold 6-8 %); two new members 3.6-5.6 / 4.5-6.0 / 4.8-5.7 / 2.4-3.2 / "
          "2.3-3.1 % (hold 8-10 %)",
}

TESTED_HIGHER = {      # scripts/z_vel_massextrap_test_higher.py, 2026-12-21: <data_root>/velthr/massextrap/z_test_higher_z<key>.json. The same five
    #                    samples and three runs as TESTED; median |prediction / data - 1| in per cent over 2-5 / 5-10 / 10-43 / 43-153 h^-1 Mpc,
    #                    lowest-highest of the three runs (generated from the stored records, not typed)
    0.50: {
        "second": "one new sample: msum 1.5-2.4 / 1.0-1.7 / 0.7-1.6 / 0.1-0.4; mdif 1.8-2.3 / 1.3-1.6 / 1.8-2.5 / 0.7-1.4; c02 3.7-5.9 / 2.6-4.2 / 0.8-1.0 / 0.2-0.3; c20 11.6-26.2 / 6.3-17.0 / 0.9-1.7 / 0.2-0.5 %. Two new samples: msum 1.8-4.2 / 2.5-4.3 / 2.1-4.2 / 0.5-1.0; mdif 4.1-7.9 / 3.9-4.9 / 3.9-5.9 / 3.3-4.7; c02 7.8-21.3 / 5.8-26.9 / 2.4-5.1 / 0.8-1.0; c20 45.0-69.6 / 32.3-43.0 / 5.2-6.1 / 0.6-1.5 %",
        "third": "one new sample: m30 1.8-3.0 / 1.5-2.1 / 1.8-3.1 / 1.1-1.8; m12 2.9-3.5 / 2.8-2.9 / 1.2-2.0 / 1.6-3.3 %. Two new samples: m30 6.0-14.4 / 5.4-9.6 / 3.7-6.5 / 2.9-4.2; m12 7.5-11.6 / 8.0-12.5 / 3.9-5.5 / 2.9-6.4 %",
        "fourth": "one new sample: m40 2.9-5.7 / 3.1-3.4 / 2.8-4.3 / 1.0-1.9; m22 3.8-4.6 / 3.1-3.2 / 1.5-1.8 / 0.3-0.6; m04 6.8-7.4 / 6.5-7.7 / 2.2-2.7 / 0.4-0.8 %. Two new samples: m40 5.7-6.6 / 5.6-7.7 / 7.3-9.2 / 2.8-4.4; m22 12.1-31.6 / 8.5-12.7 / 5.8-8.9 / 2.0-2.4; m04 24.7-37.8 / 15.8-28.3 / 5.4-6.7 / 1.9-2.9 %",
    },
    0.75: {
        "second": "one new sample: msum 2.2-3.3 / 2.6-3.5 / 1.1-1.4 / 0.1-0.4; mdif 2.1-2.3 / 1.8-2.4 / 1.4-1.9 / 0.7-0.8; c02 5.1-7.5 / 4.7-7.1 / 0.8-1.1 / 0.2-0.5; c20 20.6-57.0 / 10.5-27.7 / 2.3-4.7 / 0.2-0.4 %. Two new samples: msum 1.4-2.3 / 2.5-3.2 / 1.2-2.5 / 0.5-0.8; mdif 3.4-4.1 / 2.2-4.0 / 3.3-3.5 / 3.5-4.1; c02 18.9-25.8 / 7.4-15.3 / 2.0-3.3 / 0.6-1.4; c20 29.8-49.3 / 18.6-34.8 / 5.0-10.0 / 0.9-1.2 %",
        "third": "one new sample: m30 2.7-2.9 / 2.7-2.8 / 2.0-2.1 / 0.9-1.1; m12 4.3-4.7 / 3.8-4.1 / 1.2-1.6 / 1.4-1.7 %. Two new samples: m30 4.1-6.8 / 7.6-10.9 / 3.7-4.3 / 6.4-6.9; m12 7.4-7.9 / 7.8-11.4 / 3.3-7.5 / 9.4-10.3 %",
        "fourth": "one new sample: m40 4.0-5.1 / 3.3-4.2 / 1.5-3.0 / 0.4-0.7; m22 4.6-5.5 / 5.5-7.3 / 1.8-3.1 / 0.4-1.2; m04 12.2-13.6 / 7.2-8.8 / 1.8-2.5 / 0.6-1.8 %. Two new samples: m40 5.7-13.1 / 8.5-9.7 / 6.2-8.0 / 2.2-2.8; m22 6.8-12.3 / 6.6-12.0 / 10.0-13.4 / 2.8-3.5; m04 23.8-33.8 / 40.9-43.5 / 8.7-11.4 / 2.7-5.2 %",
    },
    1.00: {
        "second": "one new sample: msum 3.6-4.3 / 3.7-4.3 / 1.1-1.5 / 0.1-0.4; mdif 3.7-4.2 / 3.7-4.9 / 2.6-2.8 / 0.8-0.9; c02 5.0-13.3 / 2.6-7.6 / 0.8-1.4 / 0.1-0.3; c20 51.9-60.6 / 27.1-32.0 / 3.7-3.8 / 0.2-0.4 %. Two new samples: msum 6.4-7.2 / 3.8-4.4 / 1.7-2.3 / 0.5-0.8; mdif 4.8-6.9 / 5.1-6.4 / 4.8-6.6 / 5.6-6.0; c02 12.2-29.9 / 9.0-12.4 / 3.2-4.9 / 0.7-1.2; c20 74.0-106.9 / 19.1-29.7 / 8.5-8.9 / 0.8-0.9 %",
        "third": "one new sample: m30 4.6-5.5 / 5.8-6.1 / 2.5-2.7 / 2.4-3.6; m12 6.4-6.5 / 4.5-5.2 / 1.7-2.3 / 1.5-2.4 %. Two new samples: m30 8.0-9.4 / 7.2-10.7 / 3.3-5.7 / 5.2-6.8; m12 10.4-13.9 / 6.1-7.5 / 3.3-6.2 / 3.4-6.7 %",
        "fourth": "one new sample: m40 5.6-5.8 / 6.8-7.3 / 3.6-4.2 / 0.5-0.7; m22 6.6-7.2 / 5.7-5.9 / 2.4-2.7 / 0.5-0.5; m04 12.2-13.1 / 9.8-10.0 / 2.2-2.6 / 0.4-0.6 %. Two new samples: m40 6.1-8.4 / 2.6-5.6 / 13.7-18.7 / 2.2-3.1; m22 6.5-14.4 / 10.0-16.8 / 13.0-15.2 / 2.3-2.5; m04 19.0-26.3 / 40.5-47.4 / 7.7-10.2 / 2.0-2.3 %",
    },
}
HIGHER_NOT_TESTED = ("m10 and c20 on the measured ratios (the default) at the shells 1.88 and 2.11 h^-1 Mpc: SERVED, and scored by no test (the "
                     "tests of the measured ratios start at 2.12 h^-1 Mpc, the shell centre is 2.112; the test at other cosmologies starts at "
                     "5); where the edge pair's emulated c20 is not positive the cell carries the rule's m20 (`c20_edge_not_positive`; in the "
                     "requests looked at on 2026-12-22 such cells lie at 1.06 to 3.76 h^-1 Mpc, most of them at 1.88 and 2.11); "
                     "inside the innermost fitted shell of the measured ratios (2.11 h^-1 Mpc at z = 0.505, 1.88 at 0.748 and 0.999) and, for the "
                     "moments on the rule, below 2 h^-1 Mpc (the edge pair's value is held); samples sparser than lg n = -7.378; cosmologies "
                     "outside the limits where accuracy is judged; redshifts between the trained ones. KNOWN LIMITS: the measured ratios were "
                     "fitted at the fiducial LCDM cosmology and fall with rising Omega_m (m10: 0.5-0.85 % per 0.01 in Omega_m for the 45 most "
                     "massive haloes, 0.3 for the 1000 most massive; see `other_cosmologies`); the transverse moment m02 and the third and fourth "
                     "moments are on the continuation of z = 0.25 (see `tested_beyond`); with continuation='rule' the radial dispersion c20 = "
                     "m20 - m10^2 of a pair with a sparser sample is not usable below 10 h^-1 Mpc (tens to hundreds of per cent)")


SCHEME = {
    "m10": "samples sparser than the trained edge: the emulated m10 of the edge pair times the ratio measured in the fiducial LCDM boxes of "
           "the redshift (ptbb.velthr.zmeasured, user 2026-12-21; continuation='rule' gives the continuation of z = 0.25)",
    "second": "samples sparser than the trained edge: m10 and c20 = the emulated values of the edge pair times the ratios measured in the "
              "fiducial LCDM boxes; m02 by the continuation of z = 0.25, unchanged; m20 = c20 + m10^2 (ptbb.velthr.zmeasured, user "
              "2026-12-21; continuation='rule' gives the continuation of z = 0.25 for all of them)",
    "third": "the continuation of z = 0.25, unchanged",
    "fourth": "the continuation of z = 0.25, unchanged",
}
from .zvelthr_zcontinuation_record import OTHER_COSMOLOGIES, TESTED_MEASURED_NEAR, TESTED_SPARSE  # noqa: E402     generated from the stored test records  # haloemu: relative import

#: the samples of TESTED_MEASURED_NEAR: the 2459, 1568 and 1000 most massive haloes of a box (group A of scripts/z_vel_sparse_test.py)
NEAR_RANGE = "lg n -5.640 to -6.031 (the 1000-2459 most massive haloes of a box), the default continuation (continuation='measured'): "


def continuation_record(key: float, kind: str) -> dict:
    """The validity record of the continuation to sparser samples of the 'second', 'third' or 'fourth' moments at a redshift of December
    2026 (the call classes of scripts/vel_msum_mdif_predict.py, vel_m3_levels.py, vel_m4_levels.py attach it to their output)."""
    key = round(float(key), 2)
    return {"redshift_key": key, "served_to": f"lg n >= {LGN_TESTED}", "scheme": SCHEME[kind],
            "tested": f"lg n >= {LGN_HALOCAT}, the continuation of z = 0.25 (continuation='rule'): " + TESTED_HIGHER[key][kind], "tested_beyond": f"lg n {LGN_HALOCAT} to {LGN_TESTED:.3f}: " + TESTED_SPARSE[key][kind],
            "tested_measured": (NEAR_RANGE + TESTED_MEASURED_NEAR[key][kind]) if kind in TESTED_MEASURED_NEAR[key] else
            "these moments are on the continuation of z = 0.25 under both names of the continuation: see `tested`",
            "other_cosmologies": OTHER_COSMOLOGIES[kind], "not_tested": HIGHER_NOT_TESTED}


def refuse_untested(key: float, lg_nbar, what: str) -> None:
    """ValueError for a sample sparser than the tested density at a redshift of December 2026 (nothing at z = 0.25)."""
    if round(float(key), 2) == 0.25:
        return
    lg = np.atleast_1d(np.asarray(lg_nbar, float))
    far = lg < LGN_TESTED - extrap.LGN_TOL
    if far.any():
        raise ValueError(f"lg n = {lg[far].tolist()}: sparser than lg n = {LGN_TESTED}, the sparsest sample the continuation of {what} was "
                         f"tested at at the redshift key {float(key):.2f}")


def check_file_redshift(z, key: float, path: str) -> None:
    """Refuse a saved emulator file of another redshift (review of 2026-12-21): the files of the second, third and fourth moments written
    from 2026-12-21 on carry "redshift_key" (and "product_set"); files written before carry none and are taken on trust."""
    if "redshift_key" in z.files and round(float(z["redshift_key"]), 2) != round(float(key), 2):
        raise ValueError(f"{path} was trained at the redshift key {float(z['redshift_key']):.2f}, the call asks for {float(key):.2f}")


class VelThrz(VelThr):
    def __init__(self, moment: str, gravity: str, key: float, data_root: str = None, emulator_path: str = None):
        key = round(float(key), 2)
        if key not in REDSHIFTS or key == 0.25:
            raise ValueError(f"redshift key {key}: use one of {sorted(k for k in REDSHIFTS if k != 0.25)} (z = 0.25: ptbb.velthr.predict.VelThr)")
        if moment not in MOMENTS or gravity not in ("LCDM", "fRn1"):
            raise ValueError(f"({moment}, {gravity}): the moments trained at the new redshifts are {MOMENTS}, the gravities LCDM and fRn1")
        self.key, self.z = key, float(REDSHIFTS[key]["z"])
        self.Z_RVIR = self.z
        self.moment, self.gravity = moment, gravity
        self.data_root = data_root or load_config()["paths"]["data_root"]
        self.version = DEFAULT_VERSION[moment]
        self.path = emulator_path or os.path.join(self.data_root, "velthr", moment, self.version + ztag(key), "emulator",
                                                  emulator_file(moment, self.version, gravity))
        self.sv = Saved(self.path)
        self.ST = self.sv.settings
        release = f"halocat-density-stats-z{key:.2f}{product_set(key)}-fade5-20"
        assert self.ST.moment == moment and self.ST.velocity_grid == "grid59", (self.ST.moment, self.ST.velocity_grid)
        assert self.ST.seed_release == release, f"{self.path} was trained on {self.ST.seed_release}, this redshift's data are {release}"
        self.grid_name = "grid59"
        self.G = zsource.grid(key)
        self.lg_nbar = np.asarray(self.G["lgn"], float)
        self.bias_path = os.path.join(REPO, "reports", f"EMU_thr{ztag(key)}", f"final_emulator_{gravity}.pkl")
        self.bias, self._thrbias = load_final(self.bias_path), thrbias
        assert abs(self.bias["record"]["redshift"] - self.z) < 1e-9, "the bias emulator of another redshift"
        sha = data.file_sha256(self.bias_path)
        if self.sv.bias_sha256 is not None and self.sv.bias_sha256 != sha:
            raise RuntimeError(f"{self.path} was trained against another bias emulator ({self.sv.bias_sha256[:12]}; served {sha[:12]})")
        self.table_emulator = (os.path.join(self.data_root, f"tabemu_z{key:.2f}", "emulator", "tabemu_fRn1.npz") if gravity == "fRn1"
                               else "ptbb.tabemu.zlcdm")
        self._tabem, self._last = None, None

    # ------------------------------------------------------------------ the theory tables
    def stored_tables(self, imodel: int):
        """(tb, None): the stored tables of a training model or a fiducial run (0: LCDM fiducial / F5, -1: F6) at this redshift."""
        return model.Tables.load(self.gravity, int(imodel), self.G["edges"], self.ST.quad_points, data_root=self.data_root,
                                 route=self.ST.fr_route, key=self.key), None

    def inputs_at(self, theta, tables: str = "emulated") -> dict:
        """The theory inputs at theta (the dict of ptbb.tabemu.exact; the last one is kept): emulated, or computed (tables="exact")."""
        if tables not in TABLES:
            raise ValueError(f"tables {tables!r}: one of {TABLES}")
        th = np.asarray(theta, float)
        tag = (tables,) + tuple(np.round(th, 12).tolist())
        if self._last is None or self._last[0] != tag:
            if tables == "exact":
                from . import tabemu_exact as exact  # haloemu: relative import
                inp = exact.theory_inputs(th, self.gravity, z=self.z)
            elif self.gravity == "LCDM":
                from .tabemu_zlcdm import lcdm_inputs  # haloemu: relative import
                inp = lcdm_inputs(th, self.z)
            else:
                if self._tabem is None:
                    from . import tabemu_emulator as tab  # haloemu: relative import
                    self._tabem = tab.load(self.table_emulator)
                    assert abs(self._tabem.meta["z"] - self.z) < 1e-9, "the table emulator of another redshift"
                inp = self._tabem.inputs(th)
            self._last = (tag, inp)
        return self._last[1]

    def tables_at(self, theta, tables: str = "emulated"):
        """(tb, None) at any theta of the design box, on this emulator's bins (ptbb.velthr.model.Tables.from_inputs)."""
        return model.Tables.from_inputs(self.inputs_at(theta, tables), self.G["edges"], self.ST.quad_points, route=self.ST.fr_route), None

    # ------------------------------------------------------------------ the bias
    def _seed_anchor(self, theta) -> None:
        """With emulated tables the bias anchor takes the linear P(k) of the same emulated inputs. It is stored under the key that
        thrbias.anchor_at looks up for the source 'tabemu' (ptbb.smallscale.zpredict._seed_anchor), so the code of z = 0.25 finds it."""
        from . import tabemu_exact as exact  # haloemu: relative import
        th = np.asarray(theta, float)
        A = (self.bias["lcdm"] if self.bias.get("kind") == "product" else self.bias)["anchor"]
        key = tuple(np.round(th[:4], 12).tolist()) + (float(A["z"]), float(A["delta_mean"]), "tabemu")
        self._thrbias._cache_anchor(key, exact.anchor(self.inputs_at(th, "emulated"), A["z"], A["delta_mean"]))

    def backbone(self, theta, source: str = "camb"):
        """b1 (28 samples) and alpha0 of the redshift's bias emulator; source: the anchor's linear P(k) ('camb' | 'tabemu')."""
        if source == "tabemu":
            self._seed_anchor(theta)
        return super().backbone(theta, source)

    def _inputs(self, theta, tb, tb_twin, tables):
        tb, tw, src = super()._inputs(theta, tb, tb_twin, tables)
        if src == "tabemu":
            self._seed_anchor(theta)
        return tb, tw, src

    # ------------------------------------------------------------------ the moment
    def predict(self, theta, tb=None, tb_twin=None, tables: str = "emulated") -> dict:
        """m10 [406, 59] (bin averages on halocat's grid59) at theta; NaN inside the minimum pair separation of this cosmology and
        redshift. tb: the cosmology's tables (stored_tables, or any Tables); None: built at theta from `tables`."""
        out = super().predict(theta, tb, tb_twin, tables)
        out.update({"redshift": self.z, "key": self.key})
        return out

    def predict_levels(self, theta, lg_nbar, tb=None, tb_twin=None, tables: str = "emulated", continuation: str = "measured") -> dict:
        """m10 of every pair i <= j of the samples at the number densities lg_nbar: each one of the 28 trained (within 3e-3 dex) or
        sparser than the trained edge down to LGN_TESTED = -7.378 (the 45 most massive haloes of a box). Sparser is refused (ValueError).
          continuation = 'rule': the continuation of z = 0.25 (VelThr.predict_levels: b1 of a new sample from the xi_hh rule joined to
            this redshift's bias emulator, the moment continued in ln b1, the edge pair's value below 2.12 h^-1 Mpc, the clip);
          continuation = 'measured' (default; user 2026-12-21): for a pair with a sparser sample, the emulated m10 of the edge pair
            (every sparser sample replaced by the edge sample) times the ratio measured in the fiducial LCDM boxes of this redshift
            (ptbb.velthr.zmeasured; two sparser samples: the product of the two ratios, each with the edge as partner). The rule's
            value is returned as `m10_rule`, its marks as `rule_held` and `rule_clipped`; `held` and `clipped` are then empty for
            these pairs (nothing is held at the edge pair's value or clipped), `ratio_held` marks the cells inside the innermost
            fitted shell (the ratio of that shell is used), `no_edge_value` the cells where the edge pair has no emulated value.
        Returns what VelThr.predict_levels returns, with the validity record of this redshift."""
        if continuation not in zmeasured.CONTINUATIONS:
            raise ValueError(f"continuation {continuation!r}: one of {zmeasured.CONTINUATIONS}")
        lg = np.atleast_1d(np.asarray(lg_nbar, float))
        _, new = extrap.clip_levels(lg, self.lg_nbar)
        far = lg < LGN_TESTED - extrap.LGN_TOL
        if far.any():
            raise ValueError(f"lg n = {lg[far].tolist()}: sparser than lg n = {LGN_TESTED}, the sparsest sample the continuation was tested "
                             f"at at z = {self.z:.3f} (the trained samples end at {self.lg_nbar.min():.3f})")
        out = super().predict_levels(theta, lg, tb, tb_twin, tables)
        v = out["validity"]
        out["validity"] = {"extrapolation": bool(new.any()), "redshift": self.z, "scheme": v["scheme"],
                           "tested": f"lg n >= {LGN_HALOCAT}, the rule, r >= 2.12 h^-1 Mpc, the three 100-box runs of this redshift (one test: they share "
                                     "phases), rms of prediction / data - 1 over 2.12-5 / 5-10 / 10-30 / 30-60 / 60-150 h^-1 Mpc: " + TESTED[self.key],
                           "not_tested": "r < 2.12 h^-1 Mpc for a new sample (the edge pair's value: 5-13 % off the measured mean); any cosmology "
                                         "other than the three runs; the cells flagged in `clipped` (none at the three runs)",
                           "n_clipped_cells": v["n_clipped_cells"],
                           "tested_beyond": f"lg n {LGN_HALOCAT} to {LGN_TESTED:.3f}: " + TESTED_SPARSE[self.key]["m10"],
                           "tested_measured": NEAR_RANGE + TESTED_MEASURED_NEAR[self.key]["m10"],
                           "other_cosmologies": OTHER_COSMOLOGIES["m10"],
                           "not_served": f"samples sparser than lg n = {LGN_TESTED:.3f}: no velocity data of such samples exist at this redshift",
                           "minimum_separation": v["minimum_separation"].replace("Bryan & Norman 1998", f"Bryan & Norman 1998 at z = {self.z:.4f}")
                           + "; in f(R) the abundance-matched cut is LCDM's, so at F5 the call returns 29-71 cells that lie inside the "
                             "minimum separation of the run's own catalogue (review of 2026-12-20)",
                           **({"large_scale_correction": "the straight-line correction beyond 43 h^-1 Mpc is the LCDM emulator's for both "
                                                         "gravities (scripts/z_vel_m10_common_line.py)"} if getattr(self.ST, "far_line", ()) else {})}
        out.update({"redshift": self.z, "key": self.key, "continuation": "rule"})
        if continuation == "measured" and new.any():
            self._measured(out, theta, lg, new, tb, tb_twin, tables)
        return out

    def _measured(self, out: dict, theta, lg: np.ndarray, new: np.ndarray, tb, tb_twin, tables: str) -> None:
        """The pairs with a sparser sample, in place: the emulated m10 of the edge pair (a second call with the edge sample added to
        the request) times the measured ratio (ptbb.velthr.zmeasured). Cells the rule leaves empty (inside the minimum separation of
        the sparser sample) stay empty."""
        o = super().predict_levels(theta, np.concatenate([lg, [self.lg_nbar.min()]]), tb, tb_twin, tables)
        rows = {(int(min(a, b)), int(max(a, b))): k for k, (a, b) in enumerate(zip(o["pair_i"], o["pair_j"]))}
        ref, n = np.asarray(o["m10"], float), lg.size                       # n: the edge sample in that call
        rule = np.array(out["m10"], float)
        m, pnew = rule.copy(), np.zeros(rule.shape[0], bool)
        for q, (a, b) in enumerate(zip(out["pair_i"], out["pair_j"])):
            a, b = int(a), int(b)
            if not (new[a] or new[b]):
                continue
            ea, eb = (n if new[a] else a), (n if new[b] else b)
            edge_pair = ref[rows[(min(ea, eb), max(ea, eb))]]
            m[q] = np.where(np.isfinite(rule[q]), edge_pair * np.exp(zmeasured.ln_rho_pair("m10", self.key, lg[a], lg[b])), np.nan)
            pnew[q] = True
        inner = np.asarray(self.G["r"], float) < float(zmeasured.T.TABLES["m10"][f"{self.key:.2f}"]["r_first_full"]) * (1 - 1e-9)
        held, clipped, row = np.asarray(out["held"], bool), np.asarray(out["clipped"], bool), pnew[:, None]
        out.update({"m10": m, "m10_rule": rule, "continuation": "measured", "rule_held": held, "rule_clipped": clipped,
                    "held": held & ~row, "clipped": clipped & ~row, "ratio_held": row & inner[None] & np.isfinite(m),
                    "no_edge_value": row & np.isfinite(rule) & ~np.isfinite(m)})
        v = out["validity"]
        v.update({"rule": v["scheme"], "scheme": SCHEME["m10"], "n_clipped_cells": int(out["clipped"].sum()),
                  "not_tested": "r < 2.12 h^-1 Mpc: the shells at 1.88 and 2.11 h^-1 Mpc are SERVED on the measured ratio and scored by no test "
                                "(the tests of the measured ratio start at 2.12 h^-1 Mpc, the shell centre is 2.112; the test at other "
                                "cosmologies starts at 5), and inside the innermost fitted shell (2.11 h^-1 Mpc at z = 0.505, 1.88 at 0.748 "
                                "and 0.999) the ratio of that shell is held (`ratio_held`); cosmologies outside the limits where accuracy "
                                "is judged; redshifts between the trained ones"})
