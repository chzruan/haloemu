# Copied from ptbackbone ptbb/velthr/predict.py (commit 5664a08, sha256 fbc42a05def4d4d8126d7afeaa9dce032c50239e7afd6c1b7ddd261175093072) for haloemu's pairwise-velocity emulators at the
# redshifts 0.50, 0.75, 1.00 (haloemu/properties/pt_backbone/zvelthr_predict.py; 2026-12-21). Only the import lines marked below were changed (relative imports inside this subpackage); nothing else was edited.
# Origin: <data>/ptbackbone (branch master).
# haloemu also holds an OLDER copy of this file, velthr_predict.py (commit 49ffc07, sha256 4a5b282e1f716f9a76b4d672834ea4245c183e6c867cf5571a307bf626c0679a): the z = 0.25 entries
# were released with it and run on it, and it is left as it is, so that no z = 0.25 answer can change. This copy serves the
# redshifts 0.50, 0.75 and 1.00 only.
# VelThr.__init__ reads ptbackbone's repository and data root: haloemu never calls it. Used here: the class as the base of VelThrz
# (zvelthr_zpredict.py): exclusion (the virial radius at Z_RVIR; it imports halocat.velocity_grids), backbone, _inputs, predict,
# predict_levels, and the module's constants. stored_tables reads ptbackbone's stored tables: not served.
# ---- end of the header written for haloemu; below it the file is ptbackbone's but for the marked lines ----
"""The threshold velocity moments m10, c20, c02 of the density-threshold samples (velthr; the default emulators: DEFAULT_VERSION, m10
v6-grid59 with the straight-line correction since 2026-11-23, c20 and c02 v5), at the 28 trained levels and, by the mass
extrapolation (2026-11-18, after the xi_hh scheme of ptbb.smallscale.predict; guarded 2026-11-20), at samples sparser than the trained
edge (lg n < -5.542), down to the moment's limit LGN_EXTRAP_MIN_BY_MOMENT. Sparser samples are refused (xi_hh keeps its own limit, -7.5):
  c20, c02  down to LGN_EXTRAP_MIN = -6.031, the sparsest density the extrapolation was tested at (USER 2026-11-20). VALIDATED there.
  m10       down to LGN_EXTRAP_CHECKED_M10 = -7.38 (USER 2026-11-23, "move the limit to 10^15"): a mass cut of 10^15 h^-1 Msun at the
            three fiducials (lg n = -7.372 LCDM and F6, -7.331 F5) with a margin of 0.008 dex. Validated to -6.031 as before; between
            -6.031 and -7.38 CHECKED AND ACCEPTED BY THE USER, NOT VALIDATED (the paragraph "m10 between -6.031 and -7.38" below).

  step 1  b1 of a new level: the xi_hh extrapolation's rule (the Tinker-anchored rule with the abundance-matched cut joined to the bias
          emulator at the edge: ptbb.velthr.extrap.bias_of_levels), the same b1 XiHH.predict_levels uses; alpha0 held;
  step 2  a pair with a new member: the emulator's moment continued in ln b1 of the new member with the exponent measured over the k
          sparsest trained levels up to the edge at a fixed partner (two new members: along one, then the other), k per moment
          (ptbb.velthr.extrap.SERVED: m10 4, c20 4, c02 8), chosen by the rule of scripts/vel_massextrap_test.py;
  guard   (2026-11-20, reports/VEL_thr_MASSEXTRAP_GUARD_20261120.md, USER "Clip + hold for two-new"):
          hold  the edge pair's value in the bins below the pair's hold radius: extrap.R_HOLD[moment] (2.12 h^-1 Mpc) with one new
                member, extrap.R_HOLD_TWO[moment] with two (5.04 h^-1 Mpc for c20 and c02; 2.12 for m10: Part E of the report);
          clip  in the other bins the ratio of the continued moment to the edge pair's is kept inside [1 / B, B], B =
                extrap.CLIP_B[moment] (one new member, two new members): twice the measured data's extreme of that ratio over 0.49
                dex. A sign change is clipped to M_edge / B. predict_levels returns the clipped cells (`clipped`): their values
                are bounded, not validated.
          Why: the form of 2026-11-18 was chosen and validated at the three fiducials only. Over the 1648 points of the tabemu
          design it left that interval in the bins at 2.47, 3.30 and 4.41 h^-1 Mpc: c20 at 847 points (up to 227 times the edge
          pair's value with one new member and 6.6e4 times with two), m10 at 11 points and c02 at 14.

Validated at the three 100-box fiducials on the five measured levels to lg n = -6.031 (mass cut 10^14.6), and against the measured
trained levels beyond two pretended edges (0.5-1.5 dex), at 2.12-150 h^-1 Mpc: reports/VEL_thr_MASSEXTRAP_20261118.md; the guarded
form at the fiducials (no cell clipped there), at pretended edges of the 136 training cosmologies and, for boundedness only, over the
1648 design points: reports/VEL_thr_MASSEXTRAP_GUARD_20261120.md, Parts D and E. A clipped value is bounded, not validated.

m10 between -6.031 and -7.38 (mass cuts 10^14.6 to 10^15 at the fiducials): the check of 2026-11-23, CHECK_M10_DIR (table.txt,
results.json, compare.log, compare_massbins.py). m10 ONLY; the three 100-box fiducials ONLY (LCDM, F5, F6; boxes 6-100; they share
phases, so they are not three independent tests); the limit lifted in a private script; the v5 emulator on mixed37 (the default m10 until 2026-11-23). The mass cuts
10^14.6 / 10^14.8 / 10^15.0 are lg n = -6.044 / -6.641 / -7.372 (LCDM), -5.987 / -6.594 / -7.331 (F5), -6.042 / -6.640 / -7.372 (F6).
Scored as m10 of the auto pairs of the mass bins [14.6, 14.8) and [14.8, 15.0), converted from the threshold pairs with the pair
weights of the xi_hh extrapolation (served to -7.5, validated to -6.031 itself), (emulator - data) / |data|:
  [14.6, 14.8)  the averages over 5-20 / 20-50 / 50-100 / 100-150 h^-1 Mpc within 3 % (-2.6 ... +2.2 %) and about 2 sigma (at most
                2.1) of the data; single r bins off by up to 12 % (the largest of each range and fiducial: 3.3-12.3 %).
  [14.8, 15.0)  NOT USABLE below about 13 h^-1 Mpc: the curve oscillates about the data by 20-35 % per r bin, and by -105 % in F6 at
                5.9 h^-1 Mpc, where the guard's clip engages (the cell at 5.88 h^-1 Mpc of the threshold pair (10^15, 10^15) is
                clipped AT all three FIDUCIALS, that of (10^14.8, 10^15) in LCDM and F6: "no fiducial cell is clipped" holds to
                -6.031 only). Above 20 h^-1 Mpc the
                infall is too weak by 2-8 % in every range average (data error 2.6-4.2 % per range). A bump of +26 to +36 % in the r
                bins at 51-57 h^-1 Mpc.
  > 10^15       the threshold sample itself (45 haloes per box) is too noisy below about 40 h^-1 Mpc to judge.
NOT checked: c20 and c02 (their limit stays -6.031); any cosmology other than the three fiducials. The 2.12-5 h^-1 Mpc range was
scored as a supplement only: [14.6, 14.8) +0.8 to +1.8 % on average with single r bins to 12-18 %; [14.8, 15.0) -8 and -10 % in F5
and F6 from 41 and 22 pooled pairs (too few in LCDM). The 59-bin emulator (v6-grid59) gave similar range averages.
Away from the fiducials nothing is known at these densities except that the unclipped continuation of m10 left the clip's interval at
156 / 1302 / 1639 of the 1648 design points at lg n = -6.5 / -7.0 / -7.5 (the guard report, B.2; the reason for the refusal of
2026-11-20), so the clip will act there often: read `clipped`. The clip's interval was measured over 0.49 dex beyond the edge; -7.38
is 1.84 dex beyond it.

The m10 emulator on halocat's grid59 bins (velthr-m10-v6-grid59, 59 bins, 2026-11-23) is THE DEFAULT m10 (USER 2026-11-23: "set this
new m10 emulator as the default one to predict m10"): VelThr("m10", gravity) loads <data_root>/velthr/m10/v6-grid59/emulator/
emulator_<gravity>_line.npz, the file with the straight-line correction of the large scales (Settings.far_line), as haloemu serves
it. The earlier m10, v5 on the 37 mixed37 bins: VelThr("m10", gravity, version="v5"). c20 and c02 are v5 on mixed37 as before, so
the three default predictors no longer share their bins (m10 59, c20 and c02 37): code that combines m10 with a dispersion bin by
bin must ask for m10 v5. emulator_path still names any saved file (e.g. emulator_<gravity>.npz of v6-grid59, without the correction).
The predictor takes the grid from the saved emulator's own settings (Settings.velocity_grid). The scheme above is used as it is (nothing
chosen again): with bin centres, r < 2.12 selects the 13 node bins of grid59, which end at the edge 2.2334. The validity record of a
grid59 emulator quotes what was measured for it: VALIDATED_GRID59 (the fiducial test repeated on grid59), CHECKED_GRID59 (the rows of the
check of 2026-11-23 for it), BELOW_HOLD and CLIPPED_AT_FIDUCIALS; v5's numbers are quoted beside them. The TRAINING default,
ptbb.velthr.settings.Settings.for_moment("m10") (mixed37), is unchanged.

The tables: VelThr.stored_tables(imodel) reads the stored LPT tables (and their f(k) corrections for fRn1) of a training model or a
fiducial (0: LCDM fiducial / F5, -1: F6), with the LCDM twin the f(R) dispersions need. At any other cosmology of the design box
(2026-11-19, reports/TABEMU_20261118.md part B): predict(theta) / predict_levels(theta, lg_nbar) with no tables build them from the
theory inputs of ptbb.tabemu.api, tables="emulated" (default when no tables are given: the table emulator, milliseconds, with the
bias anchor from its linear P(k)) or tables="exact" (the run-time path: CAMB, velocileptors, the f(k) pieces; 1-3 minutes).
"""
from __future__ import annotations

import os

import numpy as np

from . import velthr_source as data, velthr_extrap as extrap, velthr_model as model  # haloemu: relative import
from .velthr_emulator import Saved  # haloemu: relative import

REPO = __file__.rsplit("/ptbb/", 1)[0]
VERSION = "v5"                        # c20, c02, and m10 until 2026-11-23 (kept for older callers; the defaults are DEFAULT_VERSION)
DEFAULT_VERSION = {"m10": "v6-grid59", "c20": "v5", "c02": "v5"}     # the emulator VelThr(moment, gravity) loads (m10: USER 2026-11-23)
EMULATOR_FILE = {("m10", "v6-grid59"): {"LCDM": "emulator_LCDM_line.npz", "fRn1": "emulator_fRn1_line_lcdm.npz"}}
#                                       per (moment, version) and gravity; any other: emulator_{gravity}.npz. m10 v6-grid59: the file
#                                       with the straight-line correction (the plain file: emulator_path). ONE correction for both
#                                       gravities since 2026-11-25 (USER, after the independent review of that day): the fRn1 file
#                                       carries the LCDM emulator's coefficients (scripts/vel_m10_common_line.py), so that the two
#                                       emulators agree in the weak-field limit. emulator_fRn1_line.npz, with the coefficients fitted
#                                       to the fRn1 training set and served until then, is kept as the record


def emulator_file(moment: str, version: str, gravity: str) -> str:
    """The file name of the served emulator of (moment, version, gravity) inside <data_root>/velthr/<moment>/<version>/emulator."""
    return EMULATOR_FILE.get((moment, version), {}).get(gravity, f"emulator_{gravity}.npz")


LGN_EXTRAP_VALIDATED = -6.031         # the sparsest measured level of the test (mass cut 10^14.6 at the fiducial)
LGN_EXTRAP_MIN = LGN_EXTRAP_VALIDATED  # the sparsest density served (USER 2026-11-20 "Refuse beyond -6.031"; -7.5 until then, as xi_hh:
#                                        the continuation is unbounded beyond the tested density); within extrap.LGN_TOL, as the levels
#                                        Since 2026-11-23 the limit of c20 and c02 only: the limit is per moment, below
LGN_EXTRAP_CHECKED_M10 = -7.38        # m10 only (USER 2026-11-23): a mass cut of 10^15 h^-1 Msun at the fiducials (lg n = -7.372 LCDM
#                                        and F6, -7.331 F5) plus a margin. CHECKED at the three fiducials and accepted by the user,
#                                        NOT validated between -6.031 and here (CHECKED["m10"]; the module docstring)
LGN_EXTRAP_MIN_BY_MOMENT = {"m10": LGN_EXTRAP_CHECKED_M10, "c20": LGN_EXTRAP_MIN, "c02": LGN_EXTRAP_MIN}   # what predict_levels refuses below
CHECK_M10_DIR = "<data>/scratch/m10-massextrap-check-20261123"    # the check of 2026-11-23 (not rerun here). The
#                                       folder was DELETED in the clean-up of 2026-11-24 (found by the review of 2026-11-25): the numbers
#                                       quoted in CHECKED and CHECKED_GRID59 are all that is left of it. The same comparison redone with
#                                       haloemu's mass bins is kept: CHECK_M10_RESCORE
CHECK_M10_RESCORE = "<data>/halobias/analysis/pt_velocity_m10_grid59_release_20261123_v1/massbin_m10"
TWIN = {0: 0, -1: 0}                  # the LCDM twin of the f(R) fiducials F5 (0) and F6 (-1); training models: the same imodel
VALIDATED = {      # rms of prediction / data - 1 at the trained edge with the rule's b1 (scripts/vel_massextrap_test.py, the guarded form:
                   # test_guard.json), ranges 2.12-5 / 5-10 / 10-30 / 30-60 / 60-150 h^-1 Mpc, over the three fiducials; "hold" = the
                   # edge pair's own curve. No fiducial cell is clipped. One new member, and m10 throughout: the numbers of 2026-11-18,
                   # unchanged (test_guard_e.json, after the amendment of Part E).
    "m10": "one new member 2.2-2.5 / 1.3-2.4 / 0.9-1.4 / 1.5-1.8 / 1.0-2.2 % (hold 6-9 %); two new members 5-8 / 6-10 / 2.7-2.9 / 6-8 / "
           "2-4 % (hold 9-12 %)",
    "c20": "one new member 14-17 / 4.3-5.4 / 1.9-2.9 / 0.6-0.7 / 0.3-1.0 % (hold 20-23 / 2.6-3.9 / 1.7-2.4 / 0.9-1.1 / 0.8-1.4); two new "
           "members (the edge pair's value below 5.04 h^-1 Mpc) 26-35 / 12-23 / 5-11 / 1.5-4.5 / 0.7-1.8 %, WORSE than hold at 5-30 h^-1 "
           "Mpc (hold 5-12 / 2.2-3.6 %)",
    "c02": "one new member 9-13 / 3.4-4.7 / 1.7-2.9 / 0.6-1.5 / 0.3-0.4 % (hold 13-16 / 7.3-7.7 / 2.3-2.6 / 0.5-0.8 / 1.0-1.3); two new "
           "members (the edge pair's value below 5.04 h^-1 Mpc) 20-24 / 11.5-13.4 / 1.8-3.3 / 1.0-2.1 / 0.8-1.0 %, WORSE than hold at "
           "5-10 h^-1 Mpc (hold 7.7-8.5 %)",
}
CHECKED = {       # beyond LGN_EXTRAP_VALIDATED, down to the moment's limit: what a check found that is NOT the validation above. m10 only.
    "m10": "2026-11-23, m10 ONLY, the three 100-box fiducials ONLY (LCDM, F5, F6; boxes 6-100; they share phases: not three independent "
           "tests), the limit lifted in a private script, the v5 emulator on mixed37, the m10 served by default until 2026-11-23 (" + CHECK_M10_DIR + ": table.txt, "
           "results.json, compare.log, compare_massbins.py; that folder was deleted on 2026-11-24, the numbers here are its record; the "
           "re-score with haloemu's mass bins is kept in " + CHECK_M10_RESCORE + "). Mass cuts 10^14.6 / 10^14.8 / 10^15.0 h^-1 Msun are lg n = -6.044 / -6.641 / "
           "-7.372 (LCDM), -5.987 / -6.594 / -7.331 (F5), -6.042 / -6.640 / -7.372 (F6). Scored as m10 of the auto pairs of two mass bins "
           "(converted from the threshold pairs with the xi_hh extrapolation's pair weights), (emulator - data) / |data|. Bin [14.6, 14.8): "
           "the averages over 5-20 / 20-50 / 50-100 / 100-150 h^-1 Mpc within 3 % (-2.6 ... +2.2 %) and about 2 sigma (at most 2.1) of the "
           "data; single r bins off by up to 12 %. Bin [14.8, 15.0): NOT USABLE below about 13 h^-1 Mpc (the curve oscillates about the "
           "data by 20-35 % per r bin, -105 % in F6 at 5.9 h^-1 Mpc, where the clip engages: the cell at 5.88 h^-1 Mpc of the threshold pair "
           "(10^15, 10^15) is clipped at all three fiducials, that of (10^14.8, 10^15) in LCDM and F6); above 20 h^-1 Mpc the infall is too weak by 2-8 % "
           "in every range average (data error 2.6-4.2 % per range); a bump of +26 to +36 % in the r bins at 51-57 h^-1 Mpc. The threshold "
           "sample above 10^15 itself (45 haloes per box) is too noisy below about 40 h^-1 Mpc to judge. The 59-bin emulator (v6-grid59) "
           "gave similar range averages. NOT checked: c20, c02; any cosmology other than the three fiducials. Accepted by the USER "
           "2026-11-23 as the basis for serving m10 down to lg n = " + str(LGN_EXTRAP_CHECKED_M10) + "; this is not a validation",
}

# The m10 emulator on halocat's grid59 bins (velthr-m10-v6-grid59; the default of VelThr("m10", gravity) since 2026-11-23, as in
# haloemu). The scheme (SERVED, R_HOLD, R_HOLD_TWO, CLIP_B) was chosen with v5 on mixed37 and is NOT chosen again here.
VALIDATED_GRID59 = {   # the fiducial test of VALIDATED repeated for this emulator (scripts/vel_massextrap_test.py --grid grid59 [--emulator-suffix
                       # _line] --out-tag ...; the same ranges, the trained edge, the rule's b1, the three fiducials; no fiducial cell is
                       # clipped). "line": the file with the straight-line correction (Settings.far_line), "plain": without; they differ
                       # above 60 h^-1 Mpc only. Reported, not used to choose anything. Measured again on 2026-11-25 with the served
                       # files (--emulator-suffix served: one correction for both gravities, the edge pair's correction beyond the
                       # edge; <data_root>/velthr/massextrap/test_grid59_served.json): the same ranges to the digits printed here
    "m10": {"line": "one new member 2.4-3.1 / 1.2-2.4 / 1.0-1.9 / 1.6-2.5 / 0.8-1.6 % (hold 7-9 %); two new members 4.7-7.8 / 3.9-5.6 / "
                    "2.7-4.0 / 3.4-5.9 / 1.6-2.5 % (hold 9-13 %)",
            "plain": "one new member 2.4-3.1 / 1.2-2.4 / 1.0-1.9 / 1.6-2.5 / 1.0-1.8 % (hold 7-9 %); two new members 4.7-7.8 / 3.9-5.6 / "
                     "2.7-4.0 / 3.4-5.9 / 1.7-2.8 % (hold 9-13 %)"},
}
BELOW_HOLD = {"mixed37": "40-600 % off the measured 95-box mean there",
              "grid59": "10-23 % rms off the measured 95-box mean there at the fiducials, over the cells halocat's r_min mask leaves (the "
                        "cells inside the mask are not measured)"}
CHECKED_GRID59 = {     # what the check of 2026-11-23 (CHECK_M10_DIR, the rows "v6-grid59" of table.txt and results.json) found for this emulator
    "m10": " THIS EMULATOR (v6-grid59, the 59 grid59 bins), in the same check, with the file WITHOUT the straight-line correction (the "
           "correction changes the moment above 60 h^-1 Mpc only and was not part of the check): bin [14.6, 14.8): the averages over 5-20 / "
           "20-50 / 50-100 / 100-150 h^-1 Mpc within 5 % (-3.1 ... +4.5 %; at most 4.3 sigma of the data, F6 at 20-50 h^-1 Mpc), single r bins "
           "off by up to 11 %. Bin [14.8, 15.0): the range averages -0.8 ... +10.2 % (the infall too weak by 3-10 % at 5-50 h^-1 Mpc), single "
           "r bins off by up to 33 %, the rms per r bin 22-27 % at 5-10 h^-1 Mpc and 9-11 % at 10-20 h^-1 Mpc; no cell near -105 %. One "
           "fiducial cell is clipped: 5.95 h^-1 Mpc of the threshold pair (10^15, 10^15) at F6; none at LCDM and F5",
}
CLIPPED_AT_FIDUCIALS = {"mixed37": "cells at 5.88 h^-1 Mpc are clipped at the fiducials for mass cuts of 10^14.8 and 10^15), a mass cut "
                                   "above 10^14.8 is not usable below about 13 h^-1 Mpc",
                        "grid59": "one cell is clipped at the fiducials, at 5.95 h^-1 Mpc of the pair of two samples above 10^15 at F6), a "
                                  "mass bin above 10^14.8 scatters by 22-27 % rms per r bin below 10 h^-1 Mpc"}


class VelThr:
    """The predictor of one moment and gravity: predict(theta, tb) on the 406 trained pairs, predict_levels(theta, lg_nbar, tb) on any
    trained or sparser levels. The default emulator of a moment is DEFAULT_VERSION[moment]: m10 v6-grid59 with the straight-line
    correction, on halocat's 59 grid59 bins (since 2026-11-23); c20 and c02 v5 on the 37 mixed37 bins. version: another version of the
    moment (m10: "v5", the default until 2026-11-23, on mixed37). emulator_path: any saved emulator file (it wins over version). An
    emulator is served on the velocity grid named in its own settings (Settings.velocity_grid), so nb below is 59 or 37."""

    Z_RVIR = None      # the redshift of the virial radius in exclusion(): None = halocat's z = 0.25 (ptbb.velthr.zpredict sets the snapshot's)

    def __init__(self, moment: str, gravity: str, data_root: str = None, emulator_path: str = None, version: str = None):
        from .source import load_config; from .redshifts import redshift_key  # haloemu: relative import
        from . import thrbias  # haloemu: relative import
        assert moment in extrap.SERVED and gravity in ("LCDM", "fRn1"), (moment, gravity)
        if redshift_key() != 0.25:        # review 2026-12-20: with PTBB_REDSHIFT set, the stored tables and the grid below would be those of
            #                               that redshift while the emulator and the bias are those of z = 0.25 (wrong numbers, no error)
            raise RuntimeError(f"VelThr is the predictor of z = 0.25 and PTBB_REDSHIFT names {redshift_key()}: unset it, or use "
                               "ptbb.velthr.zpredict.VelThrz(moment, gravity, key) for that redshift")
        self.moment, self.gravity = moment, gravity
        root = data_root or load_config()["paths"]["data_root"]
        self.version = version or DEFAULT_VERSION[moment]
        name = emulator_file(moment, self.version, gravity)
        self.path = emulator_path or os.path.join(root, "velthr", moment, self.version, "emulator", name)
        self.sv = Saved(self.path)
        self.ST = self.sv.settings
        assert self.ST.moment == moment, (self.ST.moment, moment)
        self.grid_name = str(getattr(self.ST, "velocity_grid", "mixed37"))     # the grid the saved emulator was trained on
        self.G = data.grid(self.grid_name)
        self.lg_nbar = np.asarray(self.G["lgn"], float)
        self.bias = thrbias.load(gravity, REPO)
        self._thrbias = thrbias
        sha = data.file_sha256(thrbias.artifact_path(gravity, REPO))
        if self.sv.bias_sha256 is not None and self.sv.bias_sha256 != sha:
            raise RuntimeError(f"{self.path} was trained against another bias emulator ({self.sv.bias_sha256[:12]}; served {sha[:12]})")

    def stored_tables(self, imodel: int):
        """(tb, tb_twin) of a training model or a fiducial: this moment's tables (its f(R) route) and, for an f(R) dispersion, the LCDM twin's."""
        tb = model.Tables.load(self.gravity, int(imodel), self.G["edges"], self.ST.quad_points, route=self.ST.fr_route)
        tw = None
        if self.gravity == "fRn1" and self.moment != "m10" and self.ST.fr_plateau_total:
            tw = model.Tables.load("LCDM", TWIN.get(int(imodel), int(imodel)), self.G["edges"], self.ST.quad_points, route=self.ST.fr_route)
        return tb, tw

    def backbone(self, theta, source: str = "camb"):
        """b1 (28 levels) and alpha0 of the served bias; source: the anchor's linear P(k) (thrbias.anchor_at: 'camb' | 'tabemu')."""
        th = np.asarray(theta, float)
        anchor = self._thrbias.anchor_of(self.bias, th, source) if source != "camb" else None
        b1, a0 = self._thrbias.predict_bias(self.bias, th, check_range="raise", anchor=anchor)
        return np.asarray(b1, float), float(a0)

    def tables_at(self, theta, tables: str = "emulated"):
        """(tb, tb_twin) at any theta of the design box from the theory inputs (ptbb.tabemu.api; Tables.from_inputs): tables
        'emulated' the table emulator (milliseconds), 'exact' the run-time path (CAMB, velocileptors, the f(k) pieces: 1-3 minutes)."""
        from . import tabemu_api as api  # haloemu: relative import
        assert tables in api.SOURCES, tables
        twin = self.gravity == "fRn1" and self.moment != "m10" and bool(self.ST.fr_plateau_total)
        return api.velthr_tables(np.asarray(theta, float), self.gravity, self.G["edges"], self.ST.quad_points, self.ST.fr_route, tables, twin)

    def _inputs(self, theta, tb, tb_twin, tables):
        """(tb, tb_twin, the bias anchor's source): the tables given, or built at theta (tables_at; with the emulated tables the bias
        anchor is the table emulator's too, so that no CAMB run is left)."""
        if tb is not None:
            return tb, tb_twin, "camb"
        tb, tw = self.tables_at(theta, tables)
        return tb, tw, ("tabemu" if tables == "emulated" else "camb")

    def exclusion(self, theta, lg_nbar, pi, pj, source: str = "camb", lgM_cut=None):
        """(r_c [n_level], inside [pair, nb]; pairs (pi, pj) into lg_nbar) halocat's minimum pair separation at theta (user rule 2026-11-21,
        halocat.velocity_grids): r_c = 0.96 R_vir (Bryan & Norman 1998, z = 0.25) of each sample's mass cut, and the cells whose lower
        edge lies below r_min = 0.95 r_c of the pair's heavier member. halocat takes the mass cut from the catalogues; here it is the
        abundance-matched cut of the bias anchor (Tinker et al. 2008, the LCDM cosmology theta[:4]; lgM_cut overrides it where finite).
        Against halocat's stored r_c of the 68 training cosmologies it is +1.4 % (-1 ... +13 %) for LCDM and -0.6 % (-7 ... +20 %) for
        fRn1; a pair's first kept bin moves by at most one bin: LCDM never keeps a cell halocat masks, fRn1 keeps a median of 15
        such cells per cosmology (the f(R) mass function is not in the anchor) (review of 2026-11-25, finding B-1).
        [Correction, independent review of 2026-11-28, third-moment report B6: "LCDM never keeps a cell halocat masks" is not exact.
        At the 68 LCDM training cosmologies this mask keeps 76 cells that halocat masks (models 3 and 54), and it removes 2,226
        cells that halocat measures (the first measured shell of a pair, at 51 cosmologies); at the LCDM and F6 fiducials 12 of the
        21,790 measured cells fall inside it and get no value from any call path (0 at F5). The tests of the emulators use
        halocat's mask, so their statements "every measured cell gets a value" hold for the tests, not for the call.]"""
        from haloemu.core.halocat_copy import R_MIN_OVER_RC, RC_OVER_RVIR, r_vir_bryan_norman
        th = np.asarray(theta, float)
        lg = np.atleast_1d(np.asarray(lg_nbar, float))
        A = (self.bias["lcdm"] if self.bias.get("kind") == "product" else self.bias)["anchor"]
        anchor = self._thrbias.anchor_at(th, A["z"], A["delta_mean"], source=source)
        lgm = np.asarray(anchor.mcut_of_lgn(lg), float)
        if lgM_cut is not None:
            lgm = np.where(np.isfinite(lgM_cut), np.asarray(lgM_cut, float), lgm)
        r_c = RC_OVER_RVIR * (r_vir_bryan_norman(lgm, float(th[0])) if self.Z_RVIR is None else r_vir_bryan_norman(lgm, float(th[0]), z=self.Z_RVIR))
        lower = np.asarray(self.G["edges"], float)[:-1]
        return r_c, lower[None] < R_MIN_OVER_RC * np.fmax(r_c[np.asarray(pi, int)], r_c[np.asarray(pj, int)])[:, None]

    def predict(self, theta, tb=None, tb_twin=None, tables: str = "emulated") -> dict:
        """The moment [406, nb] on the emulator's bins (bin averages; mixed37: nb = 37, grid59: 59) at theta with the served bias (Saved.predict). tb (and tb_twin for
        an f(R) dispersion): the cosmology's tables (stored_tables, or any Tables); None: built at theta from `tables` (tables_at)."""
        tb, tb_twin, src = self._inputs(theta, tb, tb_twin, tables)
        b1, a0 = self.backbone(theta, src)
        out = self.sv.predict(np.asarray(theta, float), tb, b1, a0, self.G, tb_twin=tb_twin)
        if self.grid_name == "grid59":           # NaN inside the minimum pair separation of THIS cosmology (exclusion): the emulator's own
            r_c, inside = self.exclusion(theta, self.lg_nbar, self.G["pi"], self.G["pj"], src)   # empty cells are a fixed set, smaller
            #                                                                                      than any one cosmology's mask
            out[self.moment] = np.where(inside, np.nan, out[self.moment])
            out.update({"inside_r_min": inside, "r_c": r_c})
        out.update({"b1": b1, "alpha0": a0, "r": self.G["r"], "edges": self.G["edges"], "pair_i": self.G["pi"], "pair_j": self.G["pj"],
                    "lg_nbar": self.lg_nbar})
        return out

    def predict_levels(self, theta, lg_nbar, tb=None, tb_twin=None, tables: str = "emulated") -> dict:
        """The moment of every pair i <= j of the samples at the number densities lg_nbar [h^3 Mpc^-3, log10]: each a trained level (within
        3e-3 dex of one of the 28) or sparser than the trained edge down to the moment's limit LGN_EXTRAP_MIN_BY_MOMENT: -6.031 for c20
        and c02 (LGN_EXTRAP_MIN), -7.38 for m10 (LGN_EXTRAP_CHECKED_M10: a mass cut of 10^15 at the fiducials; validated to -6.031
        only, checked and accepted by the user beyond: the module docstring). Densities between two trained levels and densities more
        than 3e-3 dex below the moment's limit are refused (ValueError). Returns the moment
        [pair, nb] (key = the moment; nb = 37 on mixed37, 59 on grid59), pair_i, pair_j (into lg_nbar), b1, which samples are extrapolated, the trained level each is
        clipped to, the abundance-matched cut and the bias error of the new ones, below_floor (cells the emulator does not emulate:
        NaN), held [pair, nb] (cells of a pair with a new member that carry the edge pair's value), clipped [pair, nb] (cells whose
        continued value the guard's clip moved to the end of its interval: bounded, not validated), and `validity`: with `validated`
        (to -6.031), `checked` (m10: what the check of 2026-11-23 found between -6.031 and -7.38), `density_standard` (which part of
        the density range holds to which standard), `density_status` (the standard of each requested sample) and
        `beyond_validated_density`. tb, tb_twin, tables: as predict()."""
        th = np.asarray(theta, float)
        lg = np.atleast_1d(np.asarray(lg_nbar, float))
        lgn_min = LGN_EXTRAP_MIN_BY_MOMENT[self.moment]
        c, new = extrap.clip_levels(lg, self.lg_nbar, lgn_min)
        tb, tb_twin, src = self._inputs(th, tb, tb_twin, tables)
        b_tr, a0 = self.backbone(th, src)
        b, sig, lgm = b_tr[c].copy(), np.full(lg.size, np.nan), np.full(lg.size, np.nan)
        if new.any():
            b[new], sig[new], lgm[new] = extrap.bias_of_levels(self.bias, self.gravity, th, lg[new], source=src)
        E = extrap.extrapolate(self.sv, th, tb, b, c, new, b_tr, a0, self.G, tb_twin=tb_twin, full=True)
        M, pi, pj, below = E["M"], E["pi"], E["pj"], E["below_floor"]
        r_c, inside = None, None
        if self.grid_name == "grid59":           # as predict(): NaN inside the minimum pair separation at theta; a new sample takes its own cut
            r_c, inside = self.exclusion(th, lg, pi, pj, src, lgM_cut=lgm)
            M = np.where(inside, np.nan, M)
        scheme = extrap.SERVED[self.moment]
        r1, r2, (B1, B2) = extrap.R_HOLD[self.moment], extrap.R_HOLD_TWO[self.moment], extrap.CLIP_B[self.moment]
        beyond = lg < LGN_EXTRAP_VALIDATED - extrap.LGN_TOL
        g59 = self.grid_name == "grid59"                                     # the statements measured for this emulator's own grid
        val = VALIDATED[self.moment]
        if g59:
            val = (VALIDATED_GRID59[self.moment]["line" if getattr(self.ST, "far_line", ()) else "plain"] + " [this emulator on grid59, "
                   + ("with" if getattr(self.ST, "far_line", ()) else "without") + " the straight-line correction; the scheme was chosen "
                   "with the v5 emulator on mixed37, whose numbers are: " + VALIDATED[self.moment] + "]")
        low, clipfid = BELOW_HOLD[self.grid_name], CLIPPED_AT_FIDUCIALS[self.grid_name]
        checked = lgn_min < LGN_EXTRAP_VALIDATED                             # the moment is served beyond the validated density (m10)
        standard = {"validated": f"lg n >= {LGN_EXTRAP_VALIDATED} (mass cut 10^14.6 at the fiducial): the test of `validated`"}
        nv_more = bd_more = ""
        if checked:
            standard["checked, accepted by the user 2026-11-23 (NOT validated)"] = (
                f"{LGN_EXTRAP_VALIDATED} > lg n >= {lgn_min} (mass cuts 10^14.6 to 10^15 at the three fiducials; {self.moment} only): "
                "`checked`")
            nv_more = (f"; EVERYTHING at lg n < {LGN_EXTRAP_VALIDATED} (down to {lgn_min}, {self.moment} only): checked at the three "
                       "fiducials and accepted by the user 2026-11-23, not validated (`checked`); there the statement above that no "
                       "fiducial cell is clipped does NOT hold (" + clipfid + ", and no other cosmology was "
                       "looked at")
            bd_more = (f"; at lg n < {LGN_EXTRAP_VALIDATED}: bounded by the clip by construction, NOT screened over the design, and the "
                       "interval was measured over 0.49 dex beyond the edge only; the unclipped continuation left it at 156 / 1302 / 1639 "
                       "of the 1648 design points at lg n = -6.5 / -7.0 / -7.5 (the guard report, B.2), so away from the fiducials "
                       "expect many clipped cells: read `clipped`")
        standard["refused"] = f"lg n < {lgn_min} (by more than {extrap.LGN_TOL:g} dex)"
        status = np.where(~new, "trained", np.where(~beyond, "validated", "checked, accepted by the user 2026-11-23 (NOT validated)"))
        return {self.moment: M, "moment": self.moment, "gravity": self.gravity, "theta": th, "alpha0": a0, "r": self.G["r"],
                "edges": self.G["edges"], "kind": f"bin averages on {self.grid_name}", "lg_nbar": lg, "pair_i": pi, "pair_j": pj, "b1": b,
                "extrapolated": new, "clipped_level_lg_nbar": self.lg_nbar[c], "lgM_cut_abundance_matched": lgm, "b1_sigma_frac": sig,
                "below_floor": below, "held": E["held"], "clipped": E["clipped"], "emulator": self.path,
                **({} if inside is None else {"inside_r_min": inside, "r_c": r_c}),
                "validity": {"extrapolation": bool(new.any()),
                             "scheme": f"b1 of a new level: the xi_hh extrapolation's rule (Tinker-anchored, abundance-matched cut, joined at the "
                                       f"edge); the moment: the emulator's curve continued in ln b1 of the new member with the exponent measured "
                                       f"over the {scheme.split('-')[1]} sparsest trained levels ({scheme}); the edge pair's value held below "
                                       f"{r1:.2f} h^-1 Mpc (one new member) and below {r2:.2f} h^-1 Mpc (two new members); above, the ratio "
                                       f"to the edge pair's value clipped into [1/B, B], B = {B1} (one new member), {B2} (two)",
                             "validated": f"lg n >= {LGN_EXTRAP_VALIDATED} (mass cut 10^14.6 at the fiducial), r >= {r1} h^-1 Mpc, "
                                          f"the three 100-box fiducials: {val}",
                             "not_validated": f"r < {r1} h^-1 Mpc for an extrapolated sample (the edge pair's value; {low}"
                                              "); the cells flagged in `clipped`: their values are BOUNDED by the "
                                              "clip (twice the measured data's range of the ratio to the edge pair), not validated (no "
                                              "fiducial cell is clipped; at other cosmologies there is no data beyond the edge); away from "
                                              "the fiducials the accuracy is tested only at pretended edges of the training cosmologies "
                                              "(reports/VEL_thr_MASSEXTRAP_GUARD_20261120.md)" + nv_more,
                             "bounded": f"every pair with a new member, r >= {r1} h^-1 Mpc: within [1/B, B] of the edge pair's value at "
                                        "every cosmology (checked over the 1648 points of the tabemu design)" + bd_more,
                             "n_clipped_cells": int(E["clipped"].sum()),
                             **({} if inside is None else {
                                 "minimum_separation": "cells whose lower edge lies below 0.95 r_c of the pair's heavier sample at this "
                                                       "cosmology are NaN (`inside_r_min`, `r_c`): r_c = 0.96 R_vir (Bryan & Norman 1998) of "
                                                       "the abundance-matched mass cut (VelThr.exclusion; within one bin of halocat's mask of "
                                                       "the training cosmologies)"}),
                             **({} if not getattr(self.ST, "far_line", ()) else {
                                 "large_scale_correction": "a pair with a sample beyond the trained edge carries the straight-line correction "
                                                           "of its edge pair (the sparsest trained level), whatever the partner and the "
                                                           "density (since 2026-11-25)"}),
                             "served_to": f"lg n >= {lgn_min}" + (
                                 " (m10 only: a mass cut of 10^15 h^-1 Msun at the fiducials, lg n = -7.372 LCDM and F6, -7.331 F5; "
                                 "c20 and c02 stop at -6.031)" if checked else " (mass cut 10^14.6 at the fiducial)"),
                             "density_standard": standard,
                             "density_status": status.tolist(),
                             **({"checked": CHECKED[self.moment] + (CHECKED_GRID59[self.moment] if g59 else "")} if checked else {}),
                             "beyond_validated_density": beyond.tolist()}}
