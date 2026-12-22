"""The pairwise-velocity moments of the density-threshold samples at any redshift from 0.25 to 1.00 (LCDM and fRn1): the
emulators trained at 0.5054, 0.7482 and 0.9990 (user's decisions of 2026-12-21: the threshold labels only, the files in the
repository) and, since later that day ("go on with the redshift interpolation of the velocity moments"), the interpolation
between the four trained redshifts at fixed number density.

    reg.predict("vel_nbar_pt_m10", "LCDM", 0.7482, theta)                              # the 406 pairs, 59 shells
    reg.predict("vel_nbar_pt_c20", "fRn1", 0.5054, theta, lg_nbar=[-3.1, -5.542, -6.4])  # chosen samples, one sparser than the edge
    reg.predict("vel_nbar_pt_m40", "LCDM", 0.9990, theta, lg_nbar=[-3.1, -7.378], continuation="rule")
    reg.predict("vel_nbar_pt_m10", "LCDM", 0.62, theta)                                # between the trained redshifts

``z`` is the true redshift. Within 0.005 of 0.25 every velocity label is answered by the emulators released there, unchanged in
every number. Within 0.002 of 0.5054, 0.7482 or 0.9990 the sixteen threshold labels (``vel_nbar_pt_m10``; ``_msum_mdif``,
``_c20``, ``_c02``; ``_m30_m12``, ``_m30``, ``_m12``, ``_c30``, ``_c12``; ``_m40_m22_m04``, ``_m40``, ``_m22``, ``_m04``, ``_c40``,
``_c22``, ``_c04``) are answered by the emulators trained at that redshift, unchanged in every number. At any other redshift
from 0.2538 to 0.9990 they are interpolated between the four trained redshifts ("Between the trained redshifts" below). Outside
0.25-1.00 the labels raise. The kept 37-shell labels ``*_mixed37`` stay at z = 0.25. The mass-bin labels ``vel_massbin_*`` read
these labels at the redshift asked for since later on 2026-12-21 (:mod:`haloemu.properties.vel_massbin`, "Other redshifts").

Between the trained redshifts (ptbackbone ``ptbb/velthr/zinterp.py``, the copy :mod:`.zvelthr_zinterp`; nothing else)
----------------------------------------------------------------------------------------------------------------------
The emulators of the four redshifts are evaluated at the cosmology for the same samples (fixed number density) on the same 59
shells: at 0.5054, 0.7482, 0.9990 the entries described below, at the z = 0.25 end the emulators RELEASED at z = 0.25. Every
moment about zero (m10, m20, m02, m30, m12, m40, m22, m04) is interpolated in the scale factor with the monotone piecewise cubic
through the four values (:func:`.smallscale_zinterp.interpolate`, scipy's ``PchipInterpolator``, the function ``xi_hh_nbar_pt``
uses: between two trained redshifts the result never leaves the range of their two values). m_sum = m20 + m02, m_dif = m20 - m02,
c20 = m20 - m10^2 and the central forms c02, c30, c12, c40, c22, c04 are then formed FROM THE INTERPOLATED moments, with the
formulas of the trained redshifts. Nothing is fitted and no fiducial run is used.

- A cell (pair, shell) is filled if it is filled at BOTH trained redshifts next to z; the curve then runs through the trained
  redshifts that have it (two of them: a straight line in the scale factor). The minimum pair separation moves with redshift, so
  the redshifts differ in which cells are empty.
- Samples sparser than the trained edge are continued at each trained redshift first and then interpolated. At 0.5054, 0.7482,
  0.9990 the continuation is the keyword ``continuation`` ("measured", the default, or "rule"). THE z = 0.25 END IS ALWAYS THE
  RULE, for every moment: ptbackbone's z = 0.25 classes have the rule alone. (The label's own default AT z = 0.25, the measured
  ratio for c20, is not used for the interpolation, so the answer of a sparser sample steps where the interpolation takes over
  from the z = 0.25 emulators, at z = 0.2558: ``BETWEEN_KNOWN_LIMITS``.) So between 0.2538 and 0.5054 the default mixes the rule at
  the lower end with the measured ratio at the upper end. Served down to lg n = -7.378.
- The marks: a mark is set where it is set at either of the two trained redshifts next to z (a mark that only the new redshifts
  have is taken from the neighbours that have it); the marks that describe a returned number (``c20_not_positive``,
  ``c02_not_positive``, ``mdif_not_positive``, ``c40_not_positive``, ``c22_not_positive``; the value part of ``c20_caution``) are
  made again from the returned numbers, and ``edge_shell`` from the returned ``inside_r_min`` (``BETWEEN_MARKS``).
- Not returned between the redshifts (``BETWEEN_NOT_CARRIED``): the statements about one trained emulator and what is not
  interpolated (``b1E_err_frac``, ``alpha0_err``, ``lg_mass_cut``, ``r_c``, ``M_PT``, ``M_ref``, ``nuisance``, ``m10_rule``,
  ``rule``, the logarithmic targets, ``r_infall``, ``bbar``, ``b2_pair``). ``b1E`` (and ``alpha0`` of m10) are interpolated like
  ``xi_hh_nbar_pt`` does. What a trained redshift refuses (``tables="runtime"``, ``linear_pk``, ``far_line=False``,
  ``return_var``) is refused in between.
- Tolerances: haloemu's, those of ``xi_hh_nbar_pt``. The z = 0.25 emulators answer above 0.245 and up to 0.2558 (the registry's
  0.005 around 0.25, and 0.002 around their data's z = 0.2538; z = 0.245 itself is refused, because 0.25 - 0.245 comes out just
  above 0.005 in floating point, and 0.2451 is answered); ptbackbone's ``VelAtRedshift`` answers with them from 0.2518 to 0.2558
  and raises below. Around 0.5054, 0.7482 and 0.9990 both use 0.002. Inside a window the answer is the trained redshift's own,
  held over the window; at its edge the interpolation takes over with a small step (``BETWEEN_KNOWN_LIMITS``).
- What was tested and what was not: ``BETWEEN_TESTED``, ``BETWEEN_NOT_TESTED``, returned in ``validity`` of every interpolated
  result.

Written for haloemu: the thin layer between the suite of released emulators and the copied ptbackbone code of commit 5664a08
(three files and the interpolation copied again on 2026-12-22 after a review: the package record
``VELOCITY_REDSHIFT_SOURCE_RECOPIED_20261222``)
(:mod:`.zvelthr_zpredict` = ``ptbb/velthr/zpredict.py``, class ``VelThrz``; :mod:`.zvelthr_msum_mdif`, :mod:`.zvelthr_m3_levels`,
:mod:`.zvelthr_m4_levels` = the call classes of the second, third and fourth moments with their argument ``key``;
:mod:`.zvelthr_zmeasured` and its generated table and record). It holds no algorithm of its own: it stores the trained files in
haloemu's emulator objects, builds ptbackbone's predictors from them, gives them the released table emulators of the redshift
(:mod:`.tabemu_redshift`, as the xi emulators of these redshifts) and shapes the returned dictionaries. The classes extend those
of z = 0.25 (:mod:`.velocity`, :mod:`.velocity_second`, :mod:`.velocity_third`, :mod:`.velocity_fourth`), which are not changed.

What exists
-----------
Four entries per gravity and redshift label (0.50, 0.75, 1.00), the ingredients (the convention of ``xi_hh_nbar_pt_node``):

    ``vel_nbar_pt_m10_node``          the m10 emulator (velthr-m10-v6-grid59 trained at the redshift, with the straight-line
                                      correction of the large scales; the f(R) file carries the LCDM emulator's coefficients)
    ``vel_nbar_pt_msum_mdif_node``    the emulators of ln[(m20 +- m02) / b^2] (v3-grid59)
    ``vel_nbar_pt_m30_m12_node``      the emulators of ln(-m30 / bbar^3), ln(-m12 / bbar^3) (v2-grid59)
    ``vel_nbar_pt_m40_m22_m04_node``  the emulators of ln(m40 / bbar^4), ln(m22 / bbar^4), ln(m04 / bbar^4) (v2-grid59)

The sixteen labels above have no entry of their own at these redshifts: ``Registry.load(label, gravity, z)`` returns an object
(:class:`VelocityAtRedshift`) that reads the entry holding the label's moment and returns its dictionary with the redshift
asked for. The same 28 samples, 406 pairs and 59 shells as at z = 0.25; the same 68 training cosmologies.

What differs from z = 0.25 (ptbackbone ``ptbb/velthr/zpredict.py``; nothing else)
---------------------------------------------------------------------------------
- the emulators, and the bias emulator of the redshift (the file ``b_nbar_pt_node`` holds; a velocity file trained against
  another bias file is refused by its sha256);
- the theory tables: LCDM from the z = 0.25 table emulators at the amplitude S_8 D(z) / D(0.254), f(R) from the table emulator
  of the redshift (``tabemu_pt_node``); the bias anchor takes the linear P(k) of the same inputs. ONLY ``tables="emulated"``:
  the run-time path (CAMB, velocileptors), ``linear_pk``, ``predict_from_tables`` and ``far_line=False`` are not served here;
- the minimum pair separation uses the virial radius at the snapshot's own redshift, as the training data did;
- SAMPLES SPARSER THAN THE TRAINED EDGE (lg n < -5.542) are served down to lg n = -7.378 (the 45 most massive haloes of a
  box, the sparsest sample measured at these redshifts); sparser is refused. By default (``continuation=None`` or
  ``"measured"``; user 2026-12-21) BOTH m10 and c20 of a pair with a sparser sample are the emulated value of the edge pair
  times a ratio measured in the fiducial LCDM boxes of the redshift (:mod:`.zvelthr_zmeasured`; two sparser samples: the
  product of the two ratios, each with the edge as partner; inside the innermost fitted shell the ratio of that shell is
  held). m02 (= c02), the third and the fourth moments about zero keep the continuation of z = 0.25 ("the rule"); m20 = c20 +
  m10^2. ``continuation="rule"``: ptbackbone's rule for every moment. AT z = 0.25 THE DEFAULT IS DIFFERENT: there the measured
  ratio replaces c20 only and m10 stays on the rule (user's decision of 2026-12-08); z = 0.25 is not changed by this module.

What haloemu adds (as at z = 0.25, with the same formulas)
---------------------------------------------------------
The central moments c30 = m30 - 3 m10 c20 - m10^3, c12 = m12 - m10 c02, c40 = m40 - 4 m10 m30 + 6 m10^2 m20 - 3 m10^4,
c22 = m22 - 2 m10 m12 + m10^2 m02, c04 = m04, from the SERVED m10, m20 and m02 of the same call (so with the default
continuation from the measured m10 and c20) and the moments about zero. ptbackbone's third- and fourth-moment calls return the
rule's m10; with the measured continuation it is returned here as ``m10_rule`` and ``m10`` is the served one.

Units and conventions: as :mod:`.velocity` (r in Mpc/h, velocities in km/s at the snapshot's redshift; lg n = log10 of the
number density in (h/Mpc)^3; theta = (Omega_m, h, n_s, S_8[, logf_R0]); one cosmology per call). ``redshift`` in a node's own
dictionary is the label (0.50, 0.75, 1.00) and ``redshift_exact`` the snapshot's redshift; through the served labels
``redshift`` is the redshift asked for.
"""
from __future__ import annotations

import copy
import hashlib
import io
import threading

import numpy as np

from . import redshifts as RZ
from . import smallscale_zinterp as ZI
from . import tabemu as TE
from . import tabemu_redshift as TR
from . import thrbias as TB
from . import threshold_redshift as TZ
from . import velocity as V
from . import velocity_fourth as VF
from . import velocity_second as VS2
from . import velocity_third as VT
from . import velthr_extrap as VX
from . import zvelthr_m3 as ZM3
from . import zvelthr_m3_levels as ZML3
from . import zvelthr_m4 as ZM4
from . import zvelthr_m4_levels as ZML4
from . import zvelthr_msum_mdif as ZMM
from . import zvelthr_predict as ZVP
from . import zvelthr_zinterp as ZVI
from . import zvelthr_zmeasured as ZM
from . import zvelthr_zpredict as ZP
from .smallscale_emulator import WeightEmulator

#: the one redshift table (:mod:`.redshifts`): label -> the exact redshift of the training snapshot
REDSHIFTS = RZ.REDSHIFTS
LABELS = tuple(k for k in REDSHIFTS if k != 0.25)
GRAVITIES = V.GRAVITIES
THETA_KEYS = V.THETA_KEYS
#: the distance within which a trained redshift answers (that of the xi labels at these redshifts)
Z_MATCH = TZ.Z_MATCH
#: the entries of the new redshifts: the label that holds the m10 emulator and the three that hold the higher moments
M10_NODE = "vel_nbar_pt_m10_node"
SECOND_NODE = "vel_nbar_pt_msum_mdif_node"
THIRD_NODE = "vel_nbar_pt_m30_m12_node"
FOURTH_NODE = "vel_nbar_pt_m40_m22_m04_node"
NODE_LABELS = (M10_NODE, SECOND_NODE, THIRD_NODE, FOURTH_NODE)
#: served label -> (the entry that holds it at the new redshifts, the moment returned under the label's name; None: the whole
#: dictionary of the entry)
SERVED = {"vel_nbar_pt_m10": (M10_NODE, "m10"),
          "vel_nbar_pt_msum_mdif": (SECOND_NODE, None), "vel_nbar_pt_c20": (SECOND_NODE, "c20"), "vel_nbar_pt_c02": (SECOND_NODE, "c02"),
          "vel_nbar_pt_m30_m12": (THIRD_NODE, None), **{f"vel_nbar_pt_{m}": (THIRD_NODE, m) for m in ("m30", "m12", "c30", "c12")},
          "vel_nbar_pt_m40_m22_m04": (FOURTH_NODE, None),
          **{f"vel_nbar_pt_{m}": (FOURTH_NODE, m) for m in ("m40", "m22", "m04", "c40", "c22", "c04")}}
#: the labels kept at z = 0.25 only (the 37-shell emulators of 2026-11-17)
KEPT_AT_Z025 = (V.LABEL_M10_MIXED37, V.LABEL_C20_MIXED37, V.LABEL_C02_MIXED37)
#: the sparsest sample served (the 45 most massive haloes of a box) and the reach of the first tests (halocat's 33 samples)
LGN_SERVED = float(ZP.LGN_TESTED)
LGN_HALOCAT = float(ZP.LGN_HALOCAT)
LEVEL_SNAP_DEX = V.LEVEL_SNAP_DEX
CONTINUATIONS = tuple(ZM.CONTINUATIONS)
#: ptbackbone's state the code and the trained files were taken from
PTBACKBONE_COMMIT = "5664a08"
PTBACKBONE_BRANCH = "master"
RECORD = "analysis/pt_velocity_redshift_release_20261221_v1"
VERSIONS = {"m10": "velthr-m10-v6-grid59", "second": VS2.VERSION, "third": VT.VERSION, "fourth": VF.VERSION}
SEED_CORRECTION = ("halocat's rule of December 2026 on the pooled five-box means of the 68 training cosmologies (models 1-64 and 69-72) "
                   "at each redshift: every moment about zero times its own ratio (fiducial LCDM run, boxes 6-100 over the boxes 1-5 that "
                   "share the training seeds) to the power w(r), w rising from 0 at 5 Mpc/h to 1 at 20 Mpc/h (nothing corrected inside "
                   "5 Mpc/h); at the label 0.50 the ratio is taken at the exact redshift 0.5054, from the fiducial boxes interpolated between "
                   "the snapshots z = 0.4825 and 0.5290 (ptbackbone's set b); the training data are masked inside each training cosmology's "
                   "minimum pair separation; no correction at prediction time; seed_debias inert; compare with realisations 6-100 of the "
                   "fiducial runs, never boxes 1-5")
TABLES_NOTE = ("tables='emulated' only: LCDM theory inputs from the z = 0.25 table emulators (tabemu_pt, tabemu_pt_low_s8) at "
               "S_8 D(z) / D(0.254), f(R) from the table emulator of the redshift (tabemu_pt_node); the bias anchor from the same inputs. "
               "tables='runtime', linear_pk, predict_from_tables and far_line=False are not served at this redshift")
#: the limits known when these redshifts were released (ptbackbone PROGRESS.md, the sections of 2026-12-20 and 2026-12-21)
KNOWN_LIMITS = (
    "accuracy is judged and quoted only for cosmologies inside Omega_m 0.22-0.37, h 0.65-0.75, n_s 0.95-0.985, S_8 0.70-0.90, "
    "log10|f_R0| below -4.8 (limits set from observations)",
    "no leave-one-out was run at these redshifts: the measured accuracy is that at the 100-box runs (LCDM, F5, F6; one test, they share "
    "their initial conditions; beyond 5 Mpc/h, fully from 20 Mpc/h, these boxes are also the reference of the seed correction)",
    "samples sparser than the trained edge, the measured ratios (m10 and c20): fitted at the fiducial LCDM cosmology; they fall with "
    "rising Omega_m (m10: 0.5-0.85 per cent per 0.01 in Omega_m for the 45 most massive haloes of a box, 0.3 for the 1000 most "
    "massive), which a table fitted at one cosmology cannot follow: 3-6 per cent rms in m10 of the rarest sample over the judged "
    "cosmologies",
    "a pair of TWO sparser samples: m_sum and m_dif are 6-19 per cent off inside 10 Mpc/h; c20 15-28 per cent at 5-10 Mpc/h",
    "samples sparser than the trained edge, default continuation, the shells at 1.88 and 2.11 Mpc/h: served, and scored by no test (the "
    "tests of the measured ratio start at 2.12 Mpc/h; the shell centre is 2.112). Where the edge pair's emulated c20 is not positive "
    "the measured ratio has nothing to scale: m20 there is the rule's and the cell is marked c20_edge_not_positive (since 2026-12-22; "
    "before, m20 and m_sum came out negative in some of these cells)",
    "the transverse moment m02 (= c02) and the third and fourth moments of sparser samples are on the continuation of z = 0.25 (the "
    "rule), not on a measured ratio: their numbers at these redshifts are in validity['continuation']['tested'] and ['tested_beyond']",
    "the error bars given to m10 in training at 2.2-5 Mpc/h are about 10 per cent too small (a noise factor measured below 2.23 Mpc/h "
    "was used out to 5 Mpc/h)",
    "a common offset of 0.2 per cent (dense samples) to 0.8 per cent (sparse samples) at 5-10 Mpc/h left by the five training seeds",
    "F5, dense pairs, z = 0.748: m10 is 1.2-1.9 per cent low beyond 30 Mpc/h (the bias emulator there is about 1 per cent off)",
    "in f(R) the mass cut of a sparser sample is LCDM's, so at F5 29-71 cells that lie inside the run's own minimum pair separation "
    "are returned",
    "this is the answer of ONE trained redshift (within 0.002 of z = 0.5054, 0.7482, 0.9990); at any other redshift from 0.25 to 1.00 "
    "the labels are interpolated between the trained redshifts (since later on 2026-12-21; validity of such a result says what was "
    "tested)",
    "mass bins: the labels vel_massbin_* answer at these redshifts too since later on 2026-12-21, as the recipe of z = 0.25 on the "
    "threshold labels of the redshift asked for; their own test and limits are in validity['accuracy'] and validity['limits'] of such "
    "a result (the stored records of the entries released earlier that day still say that mass bins are refused)",
    "only the fast theory tables: at z = 1.00 the corner Omega_m above about 0.31 with S_8 within 0.02 of the lower edge 0.65 is "
    "refused (the rescaled amplitude is below the LCDM table emulators), and there is no run-time path to fall back on",
)
MARKS_MEASURED = {
    "ratio_held": "m10: cells of a pair with a sparser sample inside the innermost fitted shell of the measured ratio (2.11 Mpc/h at "
                  "z = 0.505, 1.88 at 0.748 and 0.999): the ratio of that shell is used",
    "no_edge_value": "m10: cells where the rule has a value but the edge pair has no emulated value: no value",
    "rule_held / rule_clipped / m10_rule": "the marks and the value of the rule for the same cells (returned beside the measured "
                                           "continuation); `held` and `clipped` are then empty for the pairs with a sparser sample",
    "measured_ratio_held": "second moments: cells of a pair with a sparser sample inside the innermost fitted shell of the measured "
                           "ratio of c20",
    "c20_edge_not_positive": "second moments: cells of a pair with a sparser sample where the edge pair's emulated c20 is not positive, so "
                             "that the measured ratio has nothing to scale: m20 there is the rule's (m10 stays the measured one; since "
                             "2026-12-22, before which m20 and m_sum came out negative in some of them; in the requests looked at that day "
                             "such cells lie at 1.06 to 3.76 Mpc/h, most of them at 1.88 and 2.11). "
                             "With the third and fourth moments it is returned as second_c20_edge_not_positive",
    "mdif_not_positive": "m_dif = m20 - m02 comes out at or below zero (c20 from the measured ratio and m02 from the rule do not have to "
                         "agree)",
    "rule": "second moments: ptbackbone's values (m10, msum, mdif, m20, c20) and marks (held, clipped, m10_held, c20_caution, "
            "c20_not_positive) of the rule for the same call",
    "c20_caution": "as at z = 0.25, and for every pair with a sparser sample below 10 Mpc/h and inside the innermost fitted shell",
}
RangeError = V.RangeError
RedshiftNotServed = TZ.RedshiftNotServed

# ---------------------------------------------------------------- between the trained redshifts (stage 2, 2026-12-21)
ALL_LABELS = (0.25,) + LABELS
#: the range of true redshift served (that of ``xi_hh_nbar_pt``)
Z_RANGE = TZ.Z_RANGE
#: ptbackbone's name of the moments an entry holds, and the entry of the new redshifts that holds each
KINDS = tuple(ZVI.KINDS)
NODE_OF_KIND = dict(zip(KINDS, NODE_LABELS))
KIND_OF_NODE = {v: k for k, v in NODE_OF_KIND.items()}
#: the label RELEASED AT z = 0.25 that returns the dictionary of each entry of the new redshifts: the z = 0.25 end of the
#: interpolation (called with the rule for every moment, as ptbackbone's z = 0.25 classes)
Z025_HOLDER = {M10_NODE: "vel_nbar_pt_m10", SECOND_NODE: "vel_nbar_pt_msum_mdif", THIRD_NODE: "vel_nbar_pt_m30_m12",
               FOURTH_NODE: "vel_nbar_pt_m40_m22_m04"}
#: ptbackbone's file the interpolation was copied from: identified by its sha256 (the package record
#: VELOCITY_ZINTERP_SOURCE_SHA256 holds the same value; a test compares the two, and both with ptbackbone's file where that is
#: on the machine). The copy in the tree is the one of 2026-12-22
BETWEEN_SOURCE = {"file": "ptbb/velthr/zinterp.py", "module": "zvelthr_zinterp.py",
                  "sha256": "ae11cb1210c524b311961dc22b45230ac68e044ad88c1a518b7ca6faabea91bf",
                  "ptbackbone_base_commit": "38e754a",
                  "state": "ptbackbone master, the base commit with the fixes after the review of 2026-12-22 on top",
                  "copied": "2026-12-22 (first copied 2026-12-21)"}
RECORD_BETWEEN = "analysis/pt_velocity_redshift_interp_20261221_v1"
METHOD_BETWEEN = ("each moment about zero interpolated in the scale factor (monotone piecewise cubic) through the emulators of "
                  "from_redshifts at fixed number density and separation; m_sum, m_dif, c20 and the other central moments formed from "
                  "the interpolated moments")
BETWEEN_INTERPOLATION = (
    "the emulators of the four trained redshifts (0.2538: the emulators released at z = 0.25; 0.5054, 0.7482, 0.9990) are evaluated at "
    "the cosmology for the same samples (fixed number density) on the same 59 shells; every moment about zero (m10, m20, m02, m30, m12, "
    "m40, m22, m04) is interpolated in the scale factor with the monotone piecewise cubic through the four values (scipy "
    "PchipInterpolator: between two trained redshifts the result stays within their two values); m_sum = m20 + m02, m_dif = m20 - m02, "
    "c20 = m20 - m10^2, c02 = m02, c30 = m30 - 3 m10 c20 - m10^3, c12 = m12 - m10 m02, c40 = m40 - 4 m10 m30 + 6 m10^2 m20 - 3 m10^4, "
    "c22 = m22 - 2 m10 m12 + m10^2 m02, c04 = m04 are formed from the interpolated moments (c20 and c02 are left empty where they are "
    "not positive, as at the trained redshifts); b1E (and alpha0 of m10) are interpolated the same way; nothing fitted, no fiducial run "
    "used. A cell (pair, shell) is filled if it is filled at BOTH trained redshifts next to the redshift asked; the curve then runs "
    "through the trained redshifts that have it (two of them: a straight line in the scale factor)")
BETWEEN_TOLERANCES = (
    "haloemu's, those of xi_hh_nbar_pt: the z = 0.25 emulators answer above z = 0.245 and up to 0.2558 (the registry's 0.005 around 0.25 "
    "and 0.002 around their data's z = 0.2538; z = 0.245 itself is refused, 0.25 - 0.245 being just above 0.005 in floating point, and "
    "0.2451 is answered), the emulators of 0.5054, 0.7482, 0.9990 within 0.002 of their redshift; everything else from 0.2558 to 0.9970 "
    "is interpolated. ptbackbone's VelAtRedshift uses 0.002 around each of the four and raises below 0.2518")
BETWEEN_CONTINUATION = (
    "samples sparser than the trained edge (lg n < -5.542) are continued at each trained redshift first and then interpolated like "
    "every other sample. At 0.5054, 0.7482, 0.9990 the continuation is the keyword (measured, the default: m10 and c20 from the ratio "
    "measured at that redshift; or rule). The z = 0.25 end is the rule for every moment under both names (ptbackbone's z = 0.25 "
    "classes have the rule alone; the default of the labels AT z = 0.25, the measured ratio for c20, is not used here). Between "
    "z = 0.2538 and 0.5054 the default therefore mixes the rule at the lower end with the measured ratio at the upper end. Served to "
    f"lg n = {LGN_SERVED}")
#: what ptbackbone's tests of the interpolation showed (scripts/z_vel_interp_test.py; the session of 2026-12-21). Every number: the
#: median of |prediction / measured - 1| in per cent over a class of pairs and a band of separation
BETWEEN_TESTED = {
    "measure": "median |prediction / measured - 1| in per cent over a class of pairs and a band of separation; measured = boxes 6-100 of "
               "the three 100-box runs (LCDM, F5, F6); dense pairs = both samples lg n >= -4.2",
    "judged_inside": "Omega_m 0.22-0.37, h 0.65-0.75, n_s 0.95-0.985, S_8 0.70-0.90, log10|f_R0| below -4.8 (limits set from "
                     "observations; nothing is quoted outside them)",
    "the_interpolation_alone": "no emulator: the MEASURED moments at the four trained redshifts through the same curve, against the "
                               "measured moments at z = 0.40, 0.60, 0.66, 0.85, 0.88. Dense pairs, all bands: m10 0.01-0.23, second "
                               "moments 0.01-0.39, third 0.02-0.39, fourth 0.01-0.70 per cent (a straight line between the two "
                               "neighbours: up to 0.5 / 0.8 / 1.1 / 1.3). The error of the data is NOT the yardstick for these numbers: "
                               "the trained redshifts and the snapshots in between are the same boxes, so most of their noise cancels. "
                               "At z = 0.40, 5-20 Mpc/h, the curve misses m10 of dense pairs by 0.12-0.15 per cent in the three runs, "
                               "with one sign (signed median -0.05 to -0.15; the error of the 95-box mean is 0.07), which is as large "
                               "as the emulators' own error in m10; at the other four snapshots 0.02-0.08",
    "the_emulators_at_the_three_runs": "the emulators through the interpolation at the cosmologies of the three runs: the 7 snapshots "
                                       "in between against the 3 trained redshifts 0.25, 0.75, 1.00; dense pairs, 5-20 Mpc/h, worst "
                                       "snapshot in between / worst trained redshift, per cent. LCDM: m10 0.21 / 0.10, m20 0.16 / 0.12, "
                                       "m02 0.23 / 0.30, c20 0.21 / 0.16, m30 0.35 / 0.39, m12 0.34 / 0.34, m40 0.40 / 0.69, m22 0.59 / "
                                       "0.93, m04 0.84 / 1.04. F5: m10 0.26 / 0.25, m20 0.39 / 0.31, m02 0.64 / 0.76, c20 0.63 / 0.56, "
                                       "m30 0.73 / 1.04, m12 0.48 / 0.45, m40 0.93 / 0.72, m22 0.97 / 1.02, m04 1.39 / 1.24. F6: m10 "
                                       "0.19 / 0.12, m20 0.30 / 0.17, m02 0.29 / 0.43, c20 0.36 / 0.23, m30 0.40 / 0.43, m12 0.34 / "
                                       "0.33, m40 0.60 / 1.03, m22 0.62 / 0.96, m04 0.77 / 0.92. In all three runs m10, m20 and c20 are "
                                       "worse between the trained redshifts than at them (m10 at z = 0.40: twice in LCDM; in F6 m10, "
                                       "m20 and c20 by 1.6 to 1.8 times), and in F5 also m40 and m04: the interpolation adds an error "
                                       "that is visible in the first and second moments (m12 is worse by 0.03 or less). Between the "
                                       "trained redshifts every one of these numbers stays below one per cent, except m04 in F5",
    "sparser_samples": "NOT an independent test of the default continuation: z = 0.604 and 0.883 are scored on boxes 6-100 of the LCDM "
                       "run, the boxes the measured ratio was fitted on at the neighbouring snapshots (0.4825 and 0.5290, 0.7482, "
                       "0.9990); the two snapshots themselves entered no fit. One sample sparser than the trained edge with a trained "
                       "partner, continuation='measured' (continuation='rule' in brackets): m10 0.2-2.2 per cent at 2-60 Mpc/h "
                       "(0.35-5.6); c20 at 5-20 Mpc/h 1.9-4.4 per cent (6-45). From the same record, at 5-20 Mpc/h: the moments that "
                       "stay on the rule, one sparser sample: m02 2.4-10.4, m30 1.4-7.5, m40 2.6-8.5 per cent, which is 1.7-2.9, "
                       "1.0-3.1 and 1.0-1.8 times the error of the data; a pair of TWO sparser samples, continuation='measured' "
                       "(rule): m10 1.5-5.5 (1.9-10.9), c20 4-15 (15-163) per cent. A cell where the predicted c20 is not positive "
                       "has no value and is left out of the c20 scores (record of 2026-12-22; until then it counted as an error "
                       "above 100 per cent)",
    "across_cosmologies": "an upper bound, emulator against emulator: z = 0.505 from the emulators of 0.25, 0.75 and 1.00 alone (a gap "
                          "twice as wide as any real one) against the emulator of 0.505, at the training cosmologies inside the judged "
                          "limits (8 LCDM, 6 f(R)); dense pairs, median over the cosmologies (the worst one in brackets): m10 0.29-0.52 "
                          "(0.86), m20 and m02 0.4-0.6 (1.2), c20 0.5-1.4 (2.3), third moments 0.6-1.0 (1.3), fourth 0.8-2.0 (2.8) per "
                          "cent",
    "records": "ptbackbone <data_root>/velthr/zinterp/test_data.json, test_fiducials.json, test_sparse.json, test_leave505.json; figure "
               "<data_root>/velthr/zinterp/figures/velocity_redshift_interpolation.pdf; scripts/z_vel_interp_test.py",
    "as_served_by_haloemu": f"compared with ptbackbone's own answers on the same inputs ({RECORD_BETWEEN}/README.md); no test against "
                            "data of its own",
}
BETWEEN_NOT_TESTED = (
    "other cosmologies than those of the three 100-box runs at redshifts in between: there are no data (the numbers across cosmologies "
    "are an upper bound from emulator against emulator)",
    "below 2 Mpc/h",
    "samples sparser than the trained edge at the shells 1.88 and 2.11 Mpc/h under the default continuation: they are SERVED and no "
    "test of the trained redshifts scores them (those tests start at 2.12 Mpc/h; the shell centre is 2.112); between the redshifts "
    "the band 2-5 Mpc/h of the test above takes in the shell at 2.11, on the boxes of the ratio's fit",
    "samples sparser than the trained edge between z = 0.25 and 0.505 (where the default mixes the rule with the measured ratio)",
    "the central moments c30, c12, c40, c22 formed from the interpolated moments (the tests scored the moments about zero and c20)",
)
BETWEEN_KNOWN_LIMITS = (
    "accuracy is judged and quoted only for cosmologies inside Omega_m 0.22-0.37, h 0.65-0.75, n_s 0.95-0.985, S_8 0.70-0.90, "
    "log10|f_R0| below -4.8 (limits set from observations)",
    "the interpolation cannot be better than the emulators it runs through: the limits of the trained redshifts hold here too "
    "(validity['per_trained_redshift'], and validity['known_limits_of_the_trained_redshifts'])",
    "a cell inside the minimum pair separation of either neighbouring trained redshift is empty: the minimum separation of a sample "
    "moves with redshift, and no value is made up for a redshift that has none",
    "samples sparser than the trained edge, z = 0.2558 to 0.5054, default continuation: the rule at the z = 0.25 end is mixed with the "
    "measured ratio at the 0.5054 end; not tested there",
    "a step at z = 0.2558, where the interpolation takes over from the z = 0.25 emulators (they answer for every z up to 0.2558 as "
    "at their data's z = 0.2538). Trained samples: the moments about zero step by 0.005-0.1 per cent (median over the cells at 5-60 "
    "Mpc/h; single cells up to 0.8 per cent, c20 up to 2 per cent). Samples sparser than the trained edge, default continuation: up "
    "to 0.2558 c20 follows the ratio measured at z = 0.25 (the default of the labels there), from there on the z = 0.25 end of the "
    "interpolation is the rule for every moment (as in ptbackbone), so c20 steps by 4.6 (LCDM) and 6.4 (fRn1) per cent and m20 by "
    "1.5-2 per cent for one sparser sample, c20 by 18-20 and m20 by 9-11 per cent for a pair of two (medians; single cells far more "
    "where c20 is close to zero); m10, m02, m30 and m40 of these pairs step by 0.01-0.5 per cent (medians). Against the RULE asked "
    "for at z = 0.2557 (continuation='rule' there; the answer at 0.2559 is still the default, which one per cent of the way from "
    "0.2538 to 0.5054 is the rule of z = 0.25 with one per cent of the measured ratio of 0.5054 mixed in) m20 and c20 of a sparser "
    f"sample step by 0.02-0.35 per cent (medians; one cosmology per gravity model; {RECORD_BETWEEN}/step_at_z0256.json)",
    "a small step at the edge of the window of EVERY trained redshift (0.002 around 0.5054, 0.7482, 0.9990): inside it the answer is "
    "the trained redshift's own emulator held over the window, 0.0021 away it is the curve through all four. At 5-60 Mpc/h, trained "
    "samples, medians: m10 0.02-0.04 per cent, m20, m02 and c20 0.035-0.08, m30 0.07-0.13, m40 0.10-0.17 (single cells: m10 up to 0.13, "
    "c20 up to 1.6, m40 up to 1.2); pairs with a sparser sample, default continuation: medians 0.001-0.4 per cent, single cells of c20 "
    f"up to 13 and of m02 up to 39 per cent where the moment is close to zero (one cosmology per gravity model; {RECORD_BETWEEN}/"
    "step_at_window_edges.json)",
    "all four trained redshifts enter every interpolated answer: a cosmology that one of them refuses is refused at every redshift in "
    "between (z = 1.00: the corner Omega_m above about 0.31 with S_8 within 0.02 of the lower edge 0.65)",
    "only the fast theory tables, as at the trained redshifts: tables='runtime', linear_pk, far_line=False and return_var are refused",
    "mass bins: the labels vel_massbin_* answer at these redshifts too since later on 2026-12-21, as the recipe of z = 0.25 on the "
    "threshold labels of the redshift asked for; their own test and limits are in validity['accuracy'] and validity['limits'] of such "
    "a result (the stored records of the entries released earlier that day still say that mass bins are refused)",
)
BETWEEN_MARKS = {
    "rule": "a mark [pair, shell] or [pair] is set where it is set at either of the two trained redshifts next to the redshift asked; a "
            "mark that only the redshifts 0.5054, 0.7482, 0.9990 return (ratio_held, no_edge_value, rule_held, rule_clipped, "
            "measured_ratio_held, second_measured_ratio_held, c20_edge_not_positive, second_c20_edge_not_positive) is taken from the "
            "neighbours that have it",
    "made_again_from_the_returned_numbers": "c20_not_positive, c02_not_positive, mdif_not_positive, c40_not_positive, c22_not_positive "
                                            "(the definitions of the trained redshifts on the interpolated moments); c20_caution is set "
                                            "at either neighbour OR where the returned m10^2 exceeds 2 c20 or c20 is not positive",
    "made_again_from_the_returned_mask": "edge_shell: the first shell outside inside_r_min as returned (the minimum separation of either "
                                         "neighbour)",
    "inside_r_min": "True where the cell is inside the minimum pair separation at either neighbouring trained redshift: no value there",
    "per_sample": "extrapolated, beyond_validated, clipped_level, clipped_level_lg_nbar, pair_extrapolated: the same at every trained "
                  "redshift (they depend on the number densities asked for only)",
    "meaning": "as at the trained redshifts (validity['per_trained_redshift'] has their records)",
}
#: keys of a trained redshift's dictionary that an interpolated result does not carry: statements about one trained emulator, and
#: quantities that are not interpolated
BETWEEN_NOT_CARRIED = ("b1E_err_frac", "alpha0_err", "lg_mass_cut", "r_c", "M_PT", "M_ref", "nuisance", "m10_rule", "rule", "ln_msum_b2",
                       "ln_mdif_b2", "ln_m30_b3", "ln_m12_b3", "ln_m40_b4", "ln_m22_b4", "ln_m04_b4", "b2_pair", "bbar", "b1_norm", "r_infall",
                       "pair_rows", "redshift_exact")
#: the per-sample keys of a trained redshift's dictionary (the same at every trained redshift: taken as they are)
_SAMPLE_KEYS = ("extrapolated", "beyond_validated", "clipped_level", "clipped_level_lg_nbar")
#: where the registry keeps the interpolator of its last request per gravity (as it keeps "hmf between redshifts"), and the lock
#: around its use (ptbackbone's class keeps the outputs of the trained redshifts of its last call: many redshifts at one cosmology)
_BETWEEN_KEY = "vel between redshifts"
_BETWEEN_LOCK = threading.RLock()


def check_continuation(continuation) -> str:
    """The name of the continuation: None means ``"measured"`` (ptbackbone's default at these redshifts)."""
    name = "measured" if continuation is None else continuation
    if name not in CONTINUATIONS:
        raise ValueError(f"continuation must be one of {CONTINUATIONS} (or None), not {continuation!r}")
    return name


def trained_label(z):
    """The label (0.50, 0.75, 1.00) of the trained redshift within 0.002 of ``z``, or None."""
    z = float(z)
    if not np.isfinite(z):
        return None
    for k in LABELS:
        if abs(float(REDSHIFTS[k]["z"]) - z) <= Z_MATCH:
            return k
    return None


def product_tag(label) -> str:
    """ptbackbone's folder suffix of a redshift label's products ('_z0.50b', '_z0.75', '_z1.00': the served set at 0.50 is b)."""
    label = round(float(label), 2)
    return f"_z{label:.2f}{RZ.SERVED_SET.get(label, '')}"


def seed_release(label) -> str:
    """The name of halocat's data release the emulators of a redshift label were trained on (ptbackbone's Settings.seed_release)."""
    label = round(float(label), 2)
    return f"halocat-density-stats-z{label:.2f}{RZ.SERVED_SET.get(label, '')}-fade5-20"


def served_bias_sha256(gravity: str, label) -> str:
    """The sha256 of the trained bias file of a redshift label (ptbackbone's file; the one ``b_nbar_pt_node`` holds)."""
    from . import REDSHIFT_TRAINED_SHA256
    return REDSHIFT_TRAINED_SHA256[f"reports/EMU_thr{product_tag(label)}/final_emulator_{gravity}.pkl"]


def recorded_sha256(node: str, gravity: str, label) -> str:
    """The sha256 of the trained velocity file recorded for an entry of the new redshifts."""
    from . import VELOCITY_REDSHIFT_TRAINED_FILE, VELOCITY_REDSHIFT_TRAINED_SHA256
    return VELOCITY_REDSHIFT_TRAINED_SHA256[VELOCITY_REDSHIFT_TRAINED_FILE[node][gravity].format(tag=product_tag(label))]


def _label(label):
    label = round(float(label), 2)
    if label not in LABELS:
        raise ValueError(f"redshift label {label}: one of {LABELS}")
    return label


def _refuse(tables, linear_pk, twin_linear_pk, far_line, return_var):
    """The refusals of the keywords that are not served at the new redshifts."""
    if return_var:
        raise NotImplementedError("the velocity emulators serve no predictive variance (return_var=True); the accuracy is in "
                                  "validity['accuracy']")
    if far_line is not None and far_line is not True:
        raise ValueError("far_line=False is not served at this redshift: ptbackbone holds no m10 emulator without the straight-line "
                         "correction there to compare with")
    if linear_pk is not None or twin_linear_pk is not None:
        raise ValueError("linear_pk is not served at this redshift: " + TABLES_NOTE)
    if TE.table_source(tables) != "emulated":
        raise ValueError(f"tables={tables!r} is not served at this redshift: " + TABLES_NOTE)


def _samples_asked(lg_nbar, extrapolate, lg_trained):
    """The requested samples as an array (None: the 28 trained ones), with the refusals of the z = 0.25 labels."""
    if lg_nbar is None:
        return None
    lgn = np.array(np.atleast_1d(lg_nbar), dtype=np.float64)
    if lgn.ndim != 1 or lgn.size == 0 or not np.all(np.isfinite(lgn)):
        raise ValueError("lg_nbar is a non-empty list of finite number densities (log10 of n in (h/Mpc)^3), or unset for the 406 "
                         f"pairs of the 28 trained levels; got shape {lgn.shape}")
    new = lgn < float(np.min(lg_trained)) - LEVEL_SNAP_DEX
    if new.any() and extrapolate is not None and not extrapolate:
        raise RangeError(f"lg n {lgn[new].tolist()} sparser than the sparsest trained level {np.min(lg_trained):.3f} and "
                         "extrapolate=False: leave extrapolate unset (or True) for the continuation")
    return lgn


# ================================================================ ptbackbone's predictors, built from the stored objects
class _PredictorZ(ZP.VelThrz):
    """ptbackbone's ``VelThrz`` (the m10 predictor of one redshift) built from the objects stored with haloemu's released
    emulator instead of ptbackbone's repository, data root and halocat. ``predict``, ``predict_levels``, ``_measured``,
    ``inputs_at``, ``tables_at``, ``_seed_anchor``, ``backbone``, ``_inputs`` and ``exclusion`` are ptbackbone's, unchanged; only
    the constructor differs: it is ``VelThrz.__init__`` with the ``Saved`` built from the stored bytes, the stored velocity grid
    and the stored bias state, and with the same refusals (another redshift's data release, another redshift's bias emulator, a
    velocity file trained against another bias file). The f(R) table emulator (``_tabem``) is given by
    :meth:`VelNbarPTM10NodeEmulator._ready` before every use."""

    def __init__(self, gravity: str, key: float, *, saved, grid: dict, bias_state: dict, label: str):
        key = _label(key)
        if gravity not in GRAVITIES:
            raise ValueError(f"gravity is 'LCDM' or 'fRn1', got {gravity!r}")
        self.key, self.z = key, float(REDSHIFTS[key]["z"])
        self.Z_RVIR = self.z
        self.moment, self.gravity = "m10", gravity
        self.data_root = None
        self.version = ZVP.DEFAULT_VERSION["m10"]
        self.path = label
        self.sv = saved
        self.ST = self.sv.settings
        assert self.ST.moment == "m10" and self.ST.velocity_grid == "grid59", (self.ST.moment, self.ST.velocity_grid)
        assert self.ST.seed_release == seed_release(key), f"{self.path} was trained on {self.ST.seed_release}, this redshift's data are {seed_release(key)}"
        self.grid_name = "grid59"
        self.G = grid
        self.lg_nbar = np.asarray(self.G["lgn"], float)
        self.bias_path = None
        self.bias, self._thrbias = bias_state, TB
        assert abs(self.bias["record"]["redshift"] - self.z) < 1e-9, "the bias emulator of another redshift"
        sha = served_bias_sha256(gravity, key)
        if self.sv.bias_sha256 is not None and self.sv.bias_sha256 != sha:
            raise RuntimeError(f"{self.path} was trained against another bias emulator ({self.sv.bias_sha256[:12]}; served {sha[:12]})")
        self.table_emulator = (f"haloemu {TR.NODE_LABEL}/fRn1/z{key:.2f}" if gravity == "fRn1" else
                               f"haloemu tabemu_zlcdm ({', '.join(TR.LCDM_PAIR.values())})")
        self._tabem, self._last = None, None


class _TwinBiasZ:
    """The LCDM twin's b1 that the f(R) call classes need, without the m10 composition (as :class:`.velocity_second._TwinBias`
    at z = 0.25): ``predict(th4)["b1"]`` is ``VelThrz.predict(th4)["b1"]`` and ``predict_levels(th4, lg, ...)["b1"]`` is
    ``VelThrz.predict_levels(th4, lg, ...)["b1"]`` (its refusals and first lines), on the LCDM m10 predictor ``P`` of the
    redshift. The bias does not depend on the continuation; the keyword is accepted because ptbackbone's classes pass it."""

    def __init__(self, P):
        self.P = P

    def predict(self, theta):
        b1, _ = self.P.backbone(np.asarray(theta, float), "tabemu")
        return {"b1": b1}

    def predict_levels(self, theta, lg_nbar, tb=None, tb_twin=None, tables: str = "emulated", continuation: str = "measured"):
        if continuation not in CONTINUATIONS:
            raise ValueError(f"continuation {continuation!r}: one of {CONTINUATIONS}")
        th = np.asarray(theta, float)
        lg = np.atleast_1d(np.asarray(lg_nbar, float))
        VX.clip_levels(lg, self.P.lg_nbar)
        far = lg < LGN_SERVED - VX.LGN_TOL
        if far.any():
            raise ValueError(f"lg n = {lg[far].tolist()}: sparser than lg n = {LGN_SERVED}, the sparsest sample the continuation was tested "
                             f"at at z = {self.P.z:.3f} (the trained samples end at {self.P.lg_nbar.min():.3f})")
        c, new = VX.clip_levels(lg, self.P.lg_nbar, ZVP.LGN_EXTRAP_MIN_BY_MOMENT["m10"])
        b_tr, _ = self.P.backbone(th, "tabemu")
        b = b_tr[c].copy()
        if new.any():
            b[new] = VX.bias_of_levels(self.P.bias, self.P.gravity, th, lg[new], source="tabemu")[0]
        return {"b1": b}


class _MsumMdifBytesZ(ZMM.MsumMdif):
    """ptbackbone's ``MsumMdif`` of one redshift built from the trained files stored with the released emulator and from the
    released m10 emulator of the redshift. ``predict``, ``predict_levels``, ``_measured`` and everything they call are
    ptbackbone's, unchanged; only the constructor differs (``MsumMdif.__init__`` with ``np.load(path)`` reading the stored
    bytes, ``self.m10`` the released m10 predictor and, for fRn1, ``self.m10_lcdm`` the LCDM twin's bias)."""

    def __init__(self, gravity: str, key: float, npz_lcdm: bytes, npz_fr: bytes = None, m10=None, m10_lcdm=None, label: str = ""):
        if gravity not in GRAVITIES:
            raise ValueError(f"gravity is 'LCDM' or 'fRn1', got {gravity!r}")
        self.key = _label(key)
        self.gravity = gravity
        z = np.load(io.BytesIO(npz_lcdm))
        ZP.check_file_redshift(z, self.key, f"{label} (the LCDM file)")
        self.L = {k: z[k] for k in VS2.LAYOUT_KEYS}
        self.r, self.pi, self.pj = z["r"], z["pi"], z["pj"]
        self.r_infall_max = float(z["r_infall_max"])
        self.blocks = self._load(z)
        self.diff = None
        if gravity == "fRn1":                                              # the difference blocks, on the LCDM layout
            zf = np.load(io.BytesIO(npz_fr))
            ZP.check_file_redshift(zf, self.key, f"{label} (the f(R) file)")
            for k in ("xn", "keep_in", "P_IN", "P_FIX", "j_lo", "j_core", "hand"):
                assert np.array_equal(zf[k], z[k]), f"the f(R) file was built on another layout ({k})"
            self.diff = self._load(zf)
            self.norm = str(zf["norm"]) if "norm" in zf.files else "own"
            if self.norm == "lcdm":
                self.m10_lcdm = m10_lcdm
        self.m10 = m10
        assert np.allclose(self.m10.G["r"], self.r)


class _M3BytesZ(ZML3.M3Levels):
    """ptbackbone's ``M3Levels`` of one redshift on the stored files and the released m10 emulator of the redshift (``M3.__init__``
    and the check of ``M3Levels.__init__`` on stored bytes); ``predict`` and ``predict_levels`` are ptbackbone's, unchanged."""

    def __init__(self, gravity: str, key: float, npz_lcdm: bytes, npz_fr: bytes = None, m10=None, m10_lcdm=None, label: str = ""):
        if gravity not in GRAVITIES:
            raise ValueError(f"gravity is 'LCDM' or 'fRn1', got {gravity!r}")
        self.gravity = gravity
        self.key = _label(key)
        z = np.load(io.BytesIO(npz_lcdm))
        ZP.check_file_redshift(z, self.key, f"{label} (the LCDM file)")
        self.L = {k: z[k] for k in ZM3.LAYOUT_KEYS}
        self.r, self.pi, self.pj, self.rows = z["r"], z["pi"], z["pj"], z["pair_rows"]
        self.r_infall_max = float(z["r_infall_max"])
        self.inward = str(z["inward"])
        self.blocks, self.diff, self.m10_lcdm = self._load(z), None, None
        if gravity == "fRn1":                                              # the difference blocks, on the LCDM layout
            zf = np.load(io.BytesIO(npz_fr))
            ZP.check_file_redshift(zf, self.key, f"{label} (the f(R) file)")
            for k in ZM3.LAYOUT_KEYS[1:]:
                assert np.array_equal(zf[k], z[k]), f"the f(R) file was built on another layout ({k})"
            assert str(zf["norm"]) == "lcdm" and str(zf["inward"]) == self.inward and np.array_equal(zf["pair_rows"], self.rows)
            self.diff, self.m10_lcdm = self._load(zf), m10_lcdm
        self.m10 = m10
        assert np.allclose(self.m10.G["r"], self.r)
        assert self.pi.size == 406 and np.array_equal(self.rows, np.arange(406)), "the continuation needs a file trained on all 28 samples"


def _m4_object(npz: bytes, m10, key: float, label: str):
    """ptbackbone's ``M4`` of one redshift from the trained file's bytes and the given m10 predictor (``M4.__init__`` with
    ``np.load(path)`` reading the stored bytes and no ``VelThrz``)."""
    z = np.load(io.BytesIO(npz))
    ZP.check_file_redshift(z, key, label)
    P = object.__new__(ZM4.M4)
    P.key, P.path = key, label
    P.dry_run, P.release = bool(z["dry_run"]), str(z["release"])
    if P.dry_run:
        raise ValueError("the stored file is a dry run on uncorrected data, not an emulator to serve")
    P.r, P.pi, P.pj, P.rows = z["r"], z["pi"], z["pj"], z["pair_rows"]
    P.block_names = [str(b) for b in z["blocks"]]
    P.blocks = {}
    for k in ZM4.TARGETS:
        P.blocks[k] = {}
        for b in P.block_names:
            em, cells = WeightEmulator.from_arrays(z, pre=f"{k}_{b}_"), z[f"{k}_{b}_cells"]
            em.shape = (int(cells.sum()), 1)
            P.blocks[k][b] = (em, cells, tuple(int(x) for x in z[f"{k}_{b}_shape"]))
    P.m10, P._lower = m10, None
    return P


class _M4BytesZ(ZML4.M4Levels):
    """ptbackbone's ``M4Levels`` of one redshift on the stored files and the released m10 emulator of the redshift
    (``M4.__init__``, ``M4fR.__init__`` and ``M4Levels.__init__`` on stored bytes, with M4fR's check that the f(R) file was
    built on this LCDM file, by the sha256 it records); ``predict`` and ``predict_levels`` are ptbackbone's, unchanged."""

    def __init__(self, gravity: str, key: float, npz_lcdm: bytes, npz_fr: bytes = None, m10=None, m10_lcdm=None, label: str = ""):
        if gravity not in GRAVITIES:
            raise ValueError(f"gravity is 'LCDM' or 'fRn1', got {gravity!r}")
        self.gravity, self.version = gravity, "v2-grid59"
        self.key = _label(key)
        L = _m4_object(npz_lcdm, m10 if gravity == "LCDM" else m10_lcdm, self.key, f"{label} (the LCDM file)")
        if gravity == "LCDM":
            self.P, self.m10_norm = L, None
        else:
            zf = np.load(io.BytesIO(npz_fr))
            ZP.check_file_redshift(zf, self.key, f"{label} (the f(R) file)")
            if "lcdm_file_sha256" in zf.files and str(zf["lcdm_file_sha256"]) != hashlib.sha256(npz_lcdm).hexdigest():
                raise ValueError(f"{label}: the f(R) file was built on another LCDM file (sha256 {str(zf['lcdm_file_sha256'])[:12]}...)")
            F = object.__new__(ZM4.M4fR)
            F.version, F.key, F.lcdm = self.version, self.key, L
            F.r, F.pi, F.pj, F.rows, F.release = L.r, L.pi, L.pj, L.rows, L.release
            assert np.allclose(zf["r"], F.r) and np.array_equal(zf["pair_rows"], F.rows), "the f(R) file was built on another grid"
            assert str(zf["norm"]) == "lcdm" and str(zf["gravity"]) == "fRn1" and str(zf["release"]) == F.release
            F.block_names = [str(b) for b in zf["blocks"]]
            F.diff = {}
            for k in ZM4.TARGETS:
                F.diff[k] = {}
                held = np.zeros(F.rows.size * F.r.size, bool)
                for _, cells, _ in L.blocks[k].values():
                    held |= cells
                for b in F.block_names:
                    em, cells = WeightEmulator.from_arrays(zf, pre=f"{k}_{b}_"), zf[f"{k}_{b}_cells"]
                    em.shape = (int(cells.sum()), 1)
                    assert not (cells & ~held).any(), f"{k}, table {b}: the f(R) file holds cells the LCDM file does not"
                    F.diff[k][b] = (em, cells, tuple(int(x) for x in zf[f"{k}_{b}_shape"]))
            F.m10, F._lower = m10, None
            self.P, self.m10_norm = F, m10_lcdm
        self.m10, self.r, self.pi, self.pj = self.P.m10, self.P.r, self.P.pi, self.P.pj
        assert np.allclose(self.m10.G["r"], self.r)
        assert self.pi.size == 406 and np.array_equal(self.P.rows, np.arange(406)), "the continuation needs a file trained on all 28 samples"


# ================================================================ the m10 entry of one trained redshift
class VelNbarPTM10NodeEmulator(V.VelNbarPTM10Emulator):
    """``vel_nbar_pt_m10_node``: the mean radial pairwise velocity m10 [km/s] of the 406 density-threshold pairs on the 59 grid59
    shells at one of the redshifts 0.5054, 0.7482, 0.9990 (labels 0.50, 0.75, 1.00): ptbackbone's velthr-m10-v6-grid59 trained at
    that redshift, on the bias emulator of the redshift. An ingredient of ``vel_nbar_pt_m10`` at that redshift; use that label
    (with the true redshift) for predictions.

    ``predict(theta, lg_nbar=None, pairs=None, extrapolate=None, continuation=None)``: the dictionary of ``vel_nbar_pt_m10`` at
    z = 0.25 (:class:`.velocity.VelNbarPTM10Emulator`), at this redshift; ``redshift`` is the label, ``redshift_exact`` the
    redshift of the snapshot. With ``lg_nbar`` the samples asked for, each a trained one (within 0.003 dex) or sparser than the
    trained edge down to lg n = -7.378. ``continuation`` None or "measured" (default): m10 of a pair with a sparser sample is
    the emulated m10 of its edge pair times the ratio measured in the fiducial LCDM boxes of this redshift, and the dictionary
    also has ``m10_rule``, ``rule_held``, ``rule_clipped`` (the rule's value and marks), ``ratio_held`` and ``no_edge_value``;
    "rule": the continuation of z = 0.25 (``held``, ``clipped``). ONLY ``tables="emulated"``; ``far_line`` only True."""

    LABEL = M10_NODE
    SERVES = "vel_nbar_pt_m10"
    SEED_TEXT = SEED_CORRECTION
    LGN_MIN = LGN_SERVED

    def __init__(self, state: dict, *, gravity: str, meta: dict, grid: dict, velocity_npz: bytes, label: float, levels):
        super().__init__(state, gravity=gravity, meta=meta, grid=grid, velocity_npz=velocity_npz)
        label = _label(label)
        A = (state["lcdm"] if state.get("kind") == "product" else state)["anchor"]
        z, dm = float(REDSHIFTS[label]["z"]), float(REDSHIFTS[label]["delta_mean"])
        if abs(float(A["z"]) - z) > 1e-9 or abs(float(A["delta_mean"]) - dm) > 1e-9 or abs(float(state["record"]["redshift"]) - z) > 1e-9:
            raise ValueError(f"the bias file is of z = {A['z']} with overdensity {A['delta_mean']}, the label {label} wants z = {z} and {dm}")
        rec = V.npz_record(self.velocity_npz)
        if rec["settings"].get("seed_release") != seed_release(label):
            raise ValueError(f"the trained file is of the data release {rec['settings'].get('seed_release')!r}, the label {label} wants "
                             f"{seed_release(label)!r}")
        if rec["bias_sha256"] != served_bias_sha256(self.gravity, label):
            raise ValueError(f"the trained file was trained against the bias file {rec['bias_sha256'][:12]}, the bias file of the label "
                             f"{label} is {served_bias_sha256(self.gravity, label)[:12]}")
        if self.velocity_sha256 != recorded_sha256(M10_NODE, self.gravity, label):
            raise ValueError(f"the trained file is not the one recorded for {M10_NODE}/{self.gravity} at the label {label}")
        self.label = label
        self.redshift = label                       # the label, as the registry addresses the entry
        self.z_exact = z
        self.delta_mean = dm
        self.rank_levels = np.asarray(levels, dtype=np.int64).copy()
        if self.rank_levels.shape != self.lg_nbar.shape:
            raise ValueError("one rank level per trained sample is needed")

    @property
    def levels(self):
        """halocat's rank levels of the trained samples (32 ... 5), densest first."""
        return np.asarray(self.rank_levels, dtype=np.int64)

    @property
    def version(self):
        return str(self.meta.get("version") or VERSIONS["m10"])

    # ---- ptbackbone's predictor and the table emulators of this redshift
    def predictor(self, far_line: bool = True) -> _PredictorZ:
        """ptbackbone's ``VelThrz`` on the stored objects (built once per loaded emulator)."""
        if not far_line:
            raise ValueError(f"{self.LABEL}: only the emulator with the straight-line correction is served at this redshift")
        if getattr(self, "_predictor_obj", None) is None:
            sv = self.saved(True)
            self._predictor_obj = _PredictorZ(self.gravity, self.label, saved=sv, grid=self._grid_dict(), bias_state=self.state, label=sv.path)
        return self._predictor_obj

    def table_emulator(self):
        """The released table emulators this redshift reads, put in use: LCDM the tuple of the two LCDM entries, fRn1 the f(R)
        table emulator of this redshift (:func:`.tabemu_redshift.in_use`)."""
        return TR.in_use(self, self.gravity, self.label)

    def _ready(self):
        """Put the released table emulators of this redshift in use and give ptbackbone's predictor the f(R) one (checked to be
        of this redshift)."""
        tab = TR.in_use(self, self.gravity, self.label)
        P = self.predictor()
        tabem = None
        if self.gravity == "fRn1":
            if abs(float(tab.z_exact) - self.z_exact) > 1e-9:
                raise RuntimeError(f"the table emulator in use is of z = {tab.z_exact}, the entry of z = {self.z_exact}")
            tabem = tab.emulator()
        if P._tabem is not tabem:
            P._tabem, P._last = tabem, None
        return tab

    def _fast(self, th):
        """The table emulators in use and the bias anchor of this redshift's emulated inputs stored (ptbackbone's
        ``VelThrz._seed_anchor``). A cosmology the table emulators do not cover raises ``RangeError``."""
        tab = self._ready()
        try:
            self.predictor()._seed_anchor(th)
        except TB.RangeError:
            raise
        except ValueError as exc:
            raise RangeError(f"{exc}; the fast theory tables do not cover this cosmology at z = {self.z_exact:.4f}, and no run-time "
                             "path is served for the velocity moments at this redshift") from exc
        return tab

    def _bias_with_errors(self, th, anchor="tabemu"):
        self._fast(th)                                 # the anchor of THIS redshift's inputs, whatever was stored since
        return TB.predict_bias(self.state, th, var=True, anchor=TB.anchor_of(self.state, th, "tabemu"))

    _refuse_keywords = staticmethod(lambda *a: _refuse(*a))

    def predict_from_tables(self, *a, **kw):
        raise NotImplementedError(f"{self.LABEL}: predict_from_tables is not served at this redshift: " + TABLES_NOTE)

    def runtime_tables(self, *a, **kw):
        raise NotImplementedError(f"{self.LABEL}: no run-time tables at this redshift: " + TABLES_NOTE)

    def emulated_tables(self, theta):
        """(tables, None) at theta from the table emulators of this redshift (ptbackbone's ``VelThrz.tables_at``)."""
        th = self._theta(theta)
        self._refuse_outside(th)
        self._fast(th)
        return self.predictor().tables_at(th, "emulated")

    # ---- the records
    def _theory_inputs(self):
        tab = TR.in_use(self, self.gravity, self.label)
        pair = TR.lcdm_pair(self)
        emu = {"lcdm_pair": [a.record() for a in pair], "lcdm_pair_sha256": TR.pair_sha256(a.emulator() for a in pair)}
        if self.gravity == "fRn1":
            emu["fRn1"] = tab.record()
        return {"tables": "emulated", "anchor_linear_pk": "the table emulators of this redshift", "table_emulator": emu,
                "redshift": self.z_exact, "note": TABLES_NOTE}

    def _validity_z(self, *, n_not_emulated, n_inside, record=None, continuation="measured", measured=False):
        st = self.settings
        minsep = dict(V.MINIMUM_SEPARATION)
        minsep["rule"] = minsep["rule"].replace("z = 0.25", f"z = {self.z_exact:.4f}, the snapshot's own redshift")
        minsep["limits"] = ("the limits quoted for z = 0.25 were measured there; at these redshifts: at the LCDM run of z = 0.748 the "
                            "call returns no cell the catalogue masks; at F5 it returns 29-71 cells that lie inside the minimum "
                            "separation of the run's own catalogue (the f(R) mass function is not in the cut)")
        minsep["n_cells_inside"] = None if n_inside is None else int(n_inside)
        r0, c0, c1, c2 = (float(x) for x in st.far_line)
        ext = dict(record) if record is not None else {
            "extrapolation": False, "redshift": self.z_exact, "served_to": f"lg n >= {LGN_SERVED}",
            "tested": f"lg n >= {LGN_HALOCAT}, the rule: " + ZP.TESTED[self.label],
            "tested_beyond": f"lg n {LGN_HALOCAT} to {LGN_SERVED:.3f}: " + ZP.TESTED_SPARSE[self.label]["m10"],
            "other_cosmologies": ZP.OTHER_COSMOLOGIES["m10"]}
        return {"version": self.version, "versions": {"bias": (self.meta.get("versions") or {}).get("bias"), "velocity": st.version},
                "label": self.SERVES, "moment": "m10", "definition": V.DEFINITION["m10"], "units": V.UNITS["m10"], "gravity": self.gravity,
                "kind": "pt_threshold_velocity", "what": self.meta.get("what"),
                "redshift": {"label": self.label, "z_exact": self.z_exact, "delta_mean": self.delta_mean,
                             "served_set": RZ.SERVED_SET.get(self.label, ""), "data_release": st.seed_release},
                "training_set": self.meta.get("training_set"), "training_models": self.training_models, "n_train": len(self.training_models),
                "held_out": "none", "seed_correction": SEED_CORRECTION,
                "seed_treatment": "data side (halocat's rule of December 2026 at this redshift); no correction at prediction time; "
                                  "seed_debias inert; compare with realisations 6-100 of the fiducial runs, never boxes 1-5",
                "lg_nbar_window": [float(self.lg_nbar.min()), float(self.lg_nbar.max())],
                "levels_window": [int(self.levels.min()), int(self.levels.max())],
                "lg_nbar_extrapolation_floor": LGN_SERVED, "lg_nbar_validated_floor": LGN_HALOCAT,
                "r_window_Mpc_h": [float(self.r_edges[0]), float(self.r_edges[-1])], "r_shells": int(self.r.size),
                "hand_over_Mpc_h": list(st.taper), "reference_window_Mpc_h": list(st.window),
                "far_line": {"applied": True, "r0_Mpc_h": r0, "coefficients": {"c0": c0, "c1": c1, "c2": c2},
                             "what": "above r0 the one-loop backbone of the hand-over is divided by 1 - s (r - r0) / 100, s = c0 + c1 l + "
                                     "c2 l^2, l = lg n + 4 of the pair's sparser sample (as at z = 0.25); the coefficients are those "
                                     "fitted for the LCDM emulator of this redshift, for both gravities",
                             "keyword": "far_line=False is not served at this redshift"},
                "minimum_separation": minsep,
                "extrapolation": ext,
                "continuation": {"name": continuation, "used": bool(measured), "scheme": ZP.SCHEME["m10"],
                                 "default_differs_from_z025": "at z = 0.25 m10 of a sparser sample stays on the rule; here the measured "
                                                              "ratio is the default (user 2026-12-21)",
                                 "marks": {k: MARKS_MEASURED[k] for k in ("ratio_held", "no_edge_value", "rule_held / rule_clipped / m10_rule")}},
                "not_emulated": {"n_cells": int(n_not_emulated),
                                 "rule": f"cells measured by fewer than {st.emu_min_models} training cosmologies are not emulated (NaN)"},
                "accuracy": dict(self.meta.get("accuracy_statement") or {}), "known_limits": list(KNOWN_LIMITS),
                "route_selection": {"served": "pt_threshold_velocity", "tables": "emulated",
                                    "fR_velocity_route": st.fr_route if self.gravity == "fRn1" else None,
                                    "growth": "fR" if self.gravity == "fRn1" else "lcdm"},
                "theory_inputs": self._theory_inputs(), "ptbackbone_commit": PTBACKBONE_COMMIT, "record": f"{RECORD}/README.md",
                "theta_window": {"lo": self.theta_lo.tolist(), "hi": self.theta_hi.tolist(), "keys": list(self.theta_keys)}}

    def _r_convention(self):
        return f"bin (r^2-weighted averages over halocat's {self.r.size} grid59 shells; r = the shell centres of the training data)"

    # ---- the call
    def predict(self, theta, *, lg_nbar=None, pairs=None, extrapolate=None, continuation=None, linear_pk=None, twin_linear_pk=None,
                return_var=False, seed_debias=None, threads=1, tables="emulated", far_line=None):
        cont = check_continuation(continuation)
        self._refuse_keywords(tables, linear_pk, twin_linear_pk, far_line, return_var)
        th = self._theta(theta)
        self._refuse_outside(th)                               # a theta outside the design, before anything is read
        lgn = _samples_asked(lg_nbar, extrapolate, self.lg_nbar)
        _, _, sig_tr, sig_a = self._bias_with_errors(th)       # (puts the table emulators in use and stores the anchor)
        P = self.predictor()
        n_r = self.r.size
        common = {"units": V.UNITS["m10"], "definition": V.DEFINITION["m10"], "theta": th, "theta_keys": tuple(self.theta_keys),
                  "gravity": self.gravity, "redshift": float(self.label), "redshift_exact": self.z_exact, "route": "pt_threshold_velocity",
                  "r_convention": self._r_convention(), "kind": "bin averages", "continuation": cont}
        if lgn is None:                                        # ptbackbone's VelThrz.predict: the 406 trained pairs
            o = P.predict(th)
            M, below = np.array(o["m10"], float), np.array(o["below_floor"], bool)
            inside = np.array(o["inside_r_min"], bool)
            pi, pj = self.pair_i.copy(), self.pair_j.copy()
            n = self.lg_nbar.size
            Mpt, Mref = np.array(o["pt"], float), np.array(o["ref"], float)
            if pairs is not None:
                sel, pi, pj = self._select_pairs(pairs, pi, pj, n)
                M, below, inside, Mpt, Mref = M[sel], below[sel], inside[sel], Mpt[sel], Mref[sel]
            cube = np.full((n, n, n_r), np.nan)
            cube[pi, pj] = M
            cube[pj, pi] = M
            validity = self._validity_z(n_not_emulated=int(below.sum()), n_inside=int(inside.sum()), continuation=cont)
            validity["pairs"] = {"n_pairs": int(pi.size), "convention": "pair_i, pair_j index lg_nbar; all i <= j, j the sparser member"}
            zeros = np.zeros(M.shape, bool)
            return {"moment": "m10", "m10": M, "cube": cube, "not_emulated": below, "r": self.r.copy(), "r_edges": self.r_edges.copy(),
                    "inside_r_min": inside, "r_c": np.array(o["r_c"], float), "pair_i": pi, "pair_j": pj,
                    "pair_keys": [(int(i), int(j)) for i, j in zip(pi, pj)], "lg_nbar": self.lg_nbar.copy(), "levels": self.levels.copy(),
                    "M_PT": Mpt, "M_ref": Mref, "nuisance": np.array(o["nuis"], float), "b1E": np.array(o["b1"], float),
                    "b1E_err_frac": np.asarray(sig_tr, float).copy(), "alpha0": float(o["alpha0"]), "alpha0_err": float(sig_a),
                    "extrapolated": np.zeros(n, bool), "clipped_level_lg_nbar": self.lg_nbar.copy(), "lg_mass_cut": np.full(n, np.nan),
                    "held": zeros.copy(), "clipped": zeros.copy(), "ratio_held": zeros.copy(), "no_edge_value": zeros.copy(),
                    "beyond_validated": np.zeros(n, bool), "validity": validity, **common}
        # ptbackbone's VelThrz.predict_levels on the requested samples
        o = P.predict_levels(th, lgn, None, None, "emulated", continuation=cont)
        M, below = np.array(o["m10"], float), np.array(o["below_floor"], bool)
        held, clipped_cells = np.array(o["held"], bool), np.array(o["clipped"], bool)
        inside = np.array(o["inside_r_min"], bool)
        pi, pj = np.array(o["pair_i"]), np.array(o["pair_j"])
        extrapolated = np.array(o["extrapolated"], bool)
        measured = cont == "measured" and bool(extrapolated.any())
        more = {"ratio_held": np.array(o["ratio_held"], bool) if measured else np.zeros(M.shape, bool),
                "no_edge_value": np.array(o["no_edge_value"], bool) if measured else np.zeros(M.shape, bool)}
        if cont == "measured":                                 # the rule beside it (equal to the served value without a sparser sample)
            more.update({"m10_rule": np.array(o["m10_rule"], float) if measured else M.copy(),
                         "rule_held": np.array(o["rule_held"], bool) if measured else held.copy(),
                         "rule_clipped": np.array(o["rule_clipped"], bool) if measured else clipped_cells.copy()})
        clipped = np.array(o["clipped_level_lg_nbar"], float)
        c = np.array([int(np.argmin(np.abs(self.lg_nbar - x))) for x in clipped])
        sig = np.where(extrapolated, np.asarray(o["b1_sigma_frac"], float), np.asarray(sig_tr, float)[c])
        n = lgn.size
        if pairs is not None:
            sel, pi, pj = self._select_pairs(pairs, pi, pj, n)
            M, below, held, clipped_cells, inside = M[sel], below[sel], held[sel], clipped_cells[sel], inside[sel]
            more = {k: v[sel] for k, v in more.items()}
        cube = np.full((n, n, n_r), np.nan)
        cube[pi, pj] = M
        cube[pj, pi] = M
        validity = self._validity_z(n_not_emulated=int(below.sum()), n_inside=int(inside.sum()), record=o["validity"], continuation=cont,
                                    measured=measured)
        validity["pairs"] = {"n_pairs": int(pi.size), "n_with_a_new_member": int((extrapolated[pi] | extrapolated[pj]).sum()),
                             "n_with_two_new_members": int((extrapolated[pi] & extrapolated[pj]).sum()),
                             "convention": "pair_i, pair_j index lg_nbar; all i <= j by default"}
        validity["n_cells"] = {"held": int(held.sum()), "clipped": int(clipped_cells.sum()), **{k: int(np.sum(v)) for k, v in more.items() if v.dtype == bool}}
        return {"moment": "m10", "m10": M, "cube": cube, "not_emulated": below, "r": self.r.copy(), "r_edges": self.r_edges.copy(),
                "inside_r_min": inside, "r_c": np.array(o["r_c"], float), "pair_i": pi, "pair_j": pj,
                "pair_keys": [(int(i), int(j)) for i, j in zip(pi, pj)], "lg_nbar": lgn, "levels": self._match_levels(lgn),
                "b1E": np.array(o["b1"], float), "b1E_err_frac": sig, "alpha0": float(o["alpha0"]), "alpha0_err": float(sig_a),
                "extrapolated": extrapolated, "clipped_level_lg_nbar": clipped,
                "lg_mass_cut": np.array(o["lgM_cut_abundance_matched"], float), "held": held, "clipped": clipped_cells, **more,
                "beyond_validated": lgn < LGN_HALOCAT - VX.LGN_TOL, "validity": validity, **common}


# ================================================================ the entries that hold the higher moments
class _HolderNode:
    """What a trained redshift other than 0.25 changes in the classes that hold the trained files of the second, third and fourth
    moments: the redshift, the entries read at prediction time (the m10 entry, the LCDM entry and the lower moments of the same
    redshift), the table emulators, ptbackbone's keyword ``continuation`` and the texts of the validity record."""

    KIND = ""            # "second" | "third" | "fourth": ptbackbone's name of the record of the continuation
    SERVES = ""          # the label of z = 0.25 this entry answers for
    MOD = None           # the z = 0.25 module of the moments (units, definitions, keys)
    DEFAULT_UNIT = ""
    ROUTE = ""
    CALLS = ("", "")     # ptbackbone's call for the 406 pairs and for chosen samples
    EXTRA_PAIR_KEYS = ()
    EXTRA_MASK_KEYS = ()
    _refuse_keywords = staticmethod(lambda *a: _refuse(*a))

    def _set_label(self, label):
        label = _label(label)
        if self.npz_sha256 != recorded_sha256(self.LABEL, self.gravity, label):
            raise ValueError(f"the trained file is not the one recorded for {self.LABEL}/{self.gravity} at the label {label}")
        self.label = label
        self.redshift = label                       # the label, as the registry addresses the entry
        self.z_exact = float(REDSHIFTS[label]["z"])

    # ---- the entries read at prediction time: those of this redshift
    def m10_emulator(self, gravity: str = None):
        return VS2._registry_of(self).load(M10_NODE, gravity or self.gravity, self.label)

    def lcdm_npz(self) -> bytes:
        if self.gravity == "LCDM":
            return self.npz
        lcdm = VS2._registry_of(self).load(self.LABEL, "LCDM", self.label)
        if lcdm.npz_sha256 != self.lcdm_npz_sha256 or hashlib.sha256(lcdm.npz).hexdigest() != self.lcdm_npz_sha256:
            raise RuntimeError(f"{self.LABEL}/LCDM at {self.label} does not hold the LCDM file this fRn1 entry was released with "
                               f"({self.lcdm_npz_sha256[:12]})")
        return lcdm.npz

    def second(self):
        return VS2._registry_of(self).load(SECOND_NODE, self.gravity, self.label)

    def third(self):
        return VS2._registry_of(self).load(THIRD_NODE, self.gravity, self.label)

    def _activate_tables(self):
        for g in sorted({"LCDM", self.gravity}):
            self.m10_emulator(g)._ready()

    def _build(self, cls):
        """ptbackbone's call class of this redshift on the stored files and the released m10 emulator of the redshift."""
        if hashlib.sha256(self.npz).hexdigest() != self.npz_sha256:
            raise RuntimeError("the stored trained file does not match its recorded sha256")
        self._activate_tables()
        m10 = VS2._M10Proxy(self.m10_emulator().predictor(True))
        twin = _TwinBiasZ(self.m10_emulator("LCDM").predictor(True)) if self.gravity == "fRn1" else None
        return cls(self.gravity, self.label, self.lcdm_npz(), self.npz if self.gravity == "fRn1" else None, m10=m10, m10_lcdm=twin,
                   label=f"haloemu {self.LABEL}/{self.gravity}/z{self.label:.2f}")

    @property
    def version(self):
        return str(self.meta.get("version") or VERSIONS[self.KIND])

    def _keep(self, key, o):
        """Store a result of ptbackbone's call (arrays read-only) among the last few; returns it."""
        for v in o.values():
            if isinstance(v, np.ndarray):
                v.setflags(write=False)
        self._results[key] = o
        while len(self._results) > VS2._CACHE_SIZE:
            self._results.popitem(last=False)
        return o

    # ---- the record
    def _validity_z(self, o, moment, label, lgn, cont):
        v = self._validity(o, moment, label, lgn)                       # the layout of z = 0.25, with its texts
        n_new = int(np.asarray(o["extrapolated"]).sum())
        rec = dict(o.get("ptbackbone_record") or ZP.continuation_record(self.label, self.KIND))
        v.update({
            "version": self.version, "redshift": {"label": self.label, "z_exact": self.z_exact, "served_set": RZ.SERVED_SET.get(self.label, ""),
                                                  "data_release": seed_release(self.label)},
            "method": "the method and settings of the z = 0.25 emulators, trained at this redshift on the m10 and bias emulators of "
                      "this redshift: " + v["method"],
            "training_run": self.meta.get("training_run"), "seed_correction": SEED_CORRECTION, "tables": TABLES_NOTE,
            "lg_nbar_extrapolation_floor": LGN_SERVED, "lg_nbar_validated_floor": LGN_HALOCAT,
            "accuracy": dict(self.meta.get("accuracy_statement") or {}),
            "continuation": {"name": cont, "used": bool(n_new), "n_new_samples": n_new,
                             "applied": o.get("continuation_applied", "rule" if n_new else None),
                             "n_samples_beyond_first_tests": int(np.asarray(o["beyond_validated"]).sum()),
                             "default_differs_from_z025": "at z = 0.25 the measured ratio replaces c20 only and m10 stays on the rule; "
                                                          "here BOTH m10 and c20 follow the measured ratio by default (user 2026-12-21)",
                             "central_moments": "c30, c12, c40, c22 are built in haloemu from the served m10, m20, m02 of the same call "
                                                "and the moments about zero (the formulas of z = 0.25)",
                             "form_of_the_rule": (VS2.CONTINUATION if self.KIND == "second" else self.MOD.CONTINUATION)["form"],
                             "marks": MARKS_MEASURED, **rec},
            "limits": list(KNOWN_LIMITS), "known_limits": list(KNOWN_LIMITS),
            "review": "ptbackbone's emulators and continuations at these redshifts had their reviews on 2026-12-20 and 2026-12-21 "
                      "(ptbackbone PROGRESS.md); the emulators as served in haloemu were compared with ptbackbone's own predictions "
                      f"({RECORD}/README.md) and have had no review of their own",
            "z025_texts_not_carried": "the accuracy numbers, the limits, the review and the training runs written for the z = 0.25 "
                                      "emulators are not statements about this redshift and are not repeated here; `masks` and `method` "
                                      "describe the same construction and are kept",
            "n_cells": {k: int(np.asarray(o[k], bool).sum()) for k in tuple(self.MOD.MASK_KEYS) + tuple(self.EXTRA_MASK_KEYS)
                        if k in o and o[k] is not None},
            "ptbackbone_commit": PTBACKBONE_COMMIT, "ptbackbone_branch": PTBACKBONE_BRANCH,
            "ptbackbone_call": self.CALLS[0] if lgn is None else self.CALLS[1], "record": f"{RECORD}/README.md"})
        v["inputs"] = {**v.get("inputs", {}), "m10": M10_NODE, "bias": "b_nbar_pt_node's files (through vel_nbar_pt_m10_node)",
                       "tables": "tabemu_pt and tabemu_pt_low_s8 (LCDM, z = 0.25, rescaled amplitude)"
                                 + ("; tabemu_pt_node of this redshift" if self.gravity == "fRn1" else "")}
        for k in ("second_moments", "third_moments"):
            if k in v["inputs"]:
                v["inputs"][k] = {"second_moments": SECOND_NODE, "third_moments": THIRD_NODE}[k]
        return v

    # ---- the call
    def predict(self, theta, *, lg_nbar=None, pairs=None, extrapolate=None, tables="emulated", seed_debias=None, return_var=False,
                threads=1, far_line=None, linear_pk=None, twin_linear_pk=None, moment=None, label=None, continuation=None):
        """ptbackbone's call of this redshift for the 406 trained pairs (no ``lg_nbar``) or for every pair i <= j of the samples
        asked for (trained ones within 0.003 dex, or sparser than the trained edge down to lg n = -7.378; sparser raises), at
        ONE cosmology, with the keys of the z = 0.25 label added. ``continuation``: None or "measured" (default: m10 and c20 of
        a pair with a sparser sample from the measured ratio; the other moments about zero on the rule) or "rule" (ptbackbone's
        rule for every moment). ``pairs``, ``extrapolate`` as at z = 0.25. ONLY ``tables="emulated"``; ``far_line=False``,
        ``linear_pk`` and ``return_var`` raise; ``seed_debias`` is inert."""
        cont = check_continuation(continuation)
        _refuse(tables, linear_pk, twin_linear_pk, far_line, return_var)
        th = np.array(self._theta(theta), dtype=np.float64)
        m10 = self.m10_emulator()
        m10._refuse_outside(th)
        lgn = _samples_asked(lg_nbar, extrapolate, m10.lg_nbar)
        for g in sorted({"LCDM", self.gravity}):                         # refuse a cosmology the fast tables do not cover
            self.m10_emulator(g)._fast(th if g == self.gravity else th[:4])
        o = self._raw(th, lgn, cont)
        out = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in o.items() if k != "ptbackbone_record"}
        if isinstance(out.get("rule"), dict):
            out["rule"] = {k: np.array(v, copy=True) for k, v in out["rule"].items()}
        lg_s = np.asarray(out["lg_nbar"], float)
        n = lg_s.size
        if pairs is not None:
            sel, qi, qj = V._VelocityPTEmulator._select_pairs(pairs, out["pair_i"], out["pair_j"], n)
            for k in tuple(self.MOD.PAIR_KEYS) + tuple(self.EXTRA_PAIR_KEYS):
                if k in out and out[k] is not None:
                    out[k] = np.asarray(out[k])[sel]
            if isinstance(out.get("rule"), dict):
                out["rule"] = {k: np.asarray(v)[sel] for k, v in out["rule"].items()}
            out["pair_i"], out["pair_j"] = qi, qj
        pi, pj = np.asarray(out["pair_i"], int), np.asarray(out["pair_j"], int)
        out.pop("continuation_applied", None)
        out.update({"continuation": cont, "moment": moment, "r_edges": np.asarray(self.r_edges, float).copy(),
                    "pair_keys": [(int(a), int(b)) for a, b in zip(pi, pj)], "levels": m10._match_levels(lg_s),
                    "b1E": np.asarray(out["b1"], float).copy(), "units": self.MOD.UNITS.get(moment, self.DEFAULT_UNIT),
                    "definition": self.MOD.DEFINITION.get(moment), "validity": self._validity_z(o, moment, label or self.SERVES, lgn, cont),
                    "theta": th, "theta_keys": tuple(self.theta_keys), "gravity": self.gravity, "redshift": float(self.label),
                    "redshift_exact": self.z_exact, "route": self.ROUTE, "kind": "bin averages",
                    "r_convention": "bin (r^2-weighted averages over halocat's 59 grid59 shells; r = the shell centres of the training data)"})
        if moment is not None:
            M = np.asarray(out[moment], float)
            cube = np.full((n, n, M.shape[1]), np.nan)
            cube[pi, pj] = M
            cube[pj, pi] = M
            out["cube"] = cube
        return out


def _first_shell(inside):
    """The first shell of each pair outside its minimum separation (the mark ``edge_shell`` as ptbackbone's ``predict`` defines it)."""
    has = ~np.asarray(inside, bool)
    edge, k0 = np.zeros(has.shape, bool), np.argmax(has, axis=1)
    sel = has.any(1) & (k0 > 0)
    edge[np.flatnonzero(sel), k0[sel]] = True
    return edge


class VelNbarPTMsumMdifNodeEmulator(_HolderNode, VS2.VelNbarPTMsumMdifEmulator):
    """``vel_nbar_pt_msum_mdif_node``: the two second-moment targets ln[(m20 +- m02) / b^2] of the 406 density-threshold pairs on
    the 59 grid59 shells at one of the redshifts 0.5054, 0.7482, 0.9990 (labels 0.50, 0.75, 1.00), holding ptbackbone's trained
    file (the fRn1 entry reads the LCDM entry's file of the same redshift at prediction time). An ingredient of
    ``vel_nbar_pt_msum_mdif``, ``vel_nbar_pt_c20`` and ``vel_nbar_pt_c02`` at that redshift; use those labels (with the true
    redshift) for predictions. ``predict`` returns ptbackbone's ``MsumMdif`` dictionary of the redshift (msum, mdif, m20, m02,
    c20, c02, m10 [n_pair, 59] and every mark; with a sparser sample and the measured continuation also ``rule``,
    ``measured_ratio_held``, ``c20_edge_not_positive``) with the keys of the z = 0.25 label added."""

    LABEL = SECOND_NODE
    KIND = "second"
    SERVES = "vel_nbar_pt_msum_mdif"
    MOD = VS2
    DEFAULT_UNIT = VS2.UNITS["m20"]
    ROUTE = "pt_threshold_velocity_second_moments"
    CALLS = ("MsumMdif.predict", "MsumMdif.predict_levels")
    EXTRA_PAIR_KEYS = ("mdif_not_positive", "measured_ratio_held", "c20_edge_not_positive")
    EXTRA_MASK_KEYS = ("mdif_not_positive", "measured_ratio_held", "c20_edge_not_positive")

    def __init__(self, *, gravity: str, meta: dict, npz: bytes, lcdm_npz_sha256: str = None, label: float):
        super().__init__(gravity=gravity, meta=meta, npz=npz, lcdm_npz_sha256=lcdm_npz_sha256)
        self._set_label(label)

    def predictor(self) -> _MsumMdifBytesZ:
        with self._lock:
            if self._obj is None:
                self._obj = self._build(_MsumMdifBytesZ)
            return self._obj

    def _raw(self, th, lgn, cont="measured"):
        """ptbackbone's dictionary at theta (and the samples, with the continuation), kept in memory for the last few calls."""
        key = (th.tobytes(), None if lgn is None else lgn.tobytes(), None if lgn is None else cont)
        with self._lock:
            hit = self._results.get(key)
            if hit is not None:
                self._results.move_to_end(key)
                return hit
            P = self.predictor()
            self._activate_tables()
            if lgn is None:
                o = P.predict(th)
                n, npair = int(np.asarray(o["lg_nbar"]).size), int(np.asarray(o["pair_i"]).size)
                zeros = np.zeros(np.shape(o["m20"]), bool)
                o.update({"extrapolated": np.zeros(n, bool), "pair_extrapolated": np.zeros(npair, bool), "clipped_level": np.arange(n),
                          "clipped": zeros.copy(), "held": zeros.copy(), "m10_held": zeros.copy(), "m10_clipped": zeros.copy(),
                          "beyond_validated": np.zeros(n, bool)})
            else:
                P.m10.last_clipped = None
                o = P.predict_levels(th, lgn, continuation=cont)
                o["m10_clipped"] = P.m10.last_clipped.copy()                   # of the served m10 (the last m10 call of ptbackbone's code)
                o["ptbackbone_record"] = o.pop("validity")
                o["continuation_applied"] = o.pop("continuation")
            o = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in o.items()}
            with np.errstate(invalid="ignore"):                                 # (haloemu: the two marks for every call)
                if "mdif_not_positive" not in o:
                    o["mdif_not_positive"] = np.isfinite(o["mdif"]) & (o["mdif"] <= 0)
            o.setdefault("measured_ratio_held", np.zeros(np.shape(o["m20"]), bool))
            o.setdefault("c20_edge_not_positive", np.zeros(np.shape(o["m20"]), bool))      # (ptbackbone returns it with a sparser sample
            return self._keep(key, o)                                                      #  on the measured ratio; haloemu: every call)


class VelNbarPTM30M12NodeEmulator(_HolderNode, VT.VelNbarPTM30M12Emulator):
    """``vel_nbar_pt_m30_m12_node``: the two third-moment targets of the 406 density-threshold pairs on the 59 grid59 shells at one
    of the redshifts 0.5054, 0.7482, 0.9990, holding ptbackbone's trained file. An ingredient of ``vel_nbar_pt_m30_m12``,
    ``_m30``, ``_m12``, ``_c30``, ``_c12`` at that redshift. ``predict`` returns ptbackbone's ``M3`` / ``M3Levels`` dictionary of
    the redshift with m10, m20, m02 of ``vel_nbar_pt_msum_mdif_node`` at the same call (the SERVED ones: with the measured
    continuation the measured m10 and m20; ptbackbone's own m10 of the rule is then ``m10_rule``), the rebuilt c30 and c12 and
    the keys of the z = 0.25 label."""

    LABEL = THIRD_NODE
    KIND = "third"
    SERVES = "vel_nbar_pt_m30_m12"
    MOD = VT
    DEFAULT_UNIT = VT.UNITS["m30"]
    ROUTE = "pt_threshold_velocity_third_moments"
    CALLS = ("M3.predict", "M3Levels.predict_levels")
    EXTRA_PAIR_KEYS = ("m10_rule", "mdif_not_positive", "second_measured_ratio_held", "second_c20_edge_not_positive")
    EXTRA_MASK_KEYS = ("mdif_not_positive", "second_measured_ratio_held", "second_c20_edge_not_positive")

    def __init__(self, *, gravity: str, meta: dict, npz: bytes, lcdm_npz_sha256: str = None, label: float):
        super().__init__(gravity=gravity, meta=meta, npz=npz, lcdm_npz_sha256=lcdm_npz_sha256)
        self._set_label(label)

    def predictor(self) -> _M3BytesZ:
        with self._lock:
            if self._obj is None:
                self._obj = self._build(_M3BytesZ)
            return self._obj

    def _raw(self, th, lgn, cont="measured"):
        """ptbackbone's dictionary at theta (and the samples) with the served lower moments of the second-moment entry of this
        redshift and c30, c12 added; kept in memory for the last few calls."""
        key = (th.tobytes(), None if lgn is None else lgn.tobytes(), None if lgn is None else cont)
        with self._lock:
            hit = self._results.get(key)
            if hit is not None:
                self._results.move_to_end(key)
                return hit
            P = self.predictor()
            self._activate_tables()
            if lgn is None:
                o = P.predict(th)
                n, npair = int(np.asarray(o["lg_nbar"]).size), int(np.asarray(o["pair_i"]).size)
                zeros = np.zeros(np.shape(o["m30"]), bool)
                o.update({"extrapolated": np.zeros(n, bool), "pair_extrapolated": np.zeros(npair, bool), "clipped_level": np.arange(n),
                          "clipped": zeros.copy(), "held": zeros.copy(), "m10_held": zeros.copy(), "beyond_validated": np.zeros(n, bool)})
            else:
                o = P.predict_levels(th, lgn)                                   # (the third moments are on the rule under both names)
                o["edge_shell"] = _first_shell(o["inside_r_min"])
                o["ptbackbone_record"] = o.pop("validity")
            o = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in o.items()}
            # the lower moments of the same pairs, as served, and the central third moments (haloemu: added)
            s = self.second()._raw(th, lgn, cont)
            _served_lower(o, s, "third-moment")
            m10, m20, m02 = (np.asarray(s[k], float) for k in ("m10", "m20", "m02"))
            with np.errstate(invalid="ignore"):
                c20 = m20 - m10 ** 2
                o["c30"], o["c12"] = o["m30"] - 3.0 * m10 * c20 - m10 ** 3, o["m12"] - m10 * m02
            has = ~np.asarray(o["inside_r_min"], bool)
            o.update({"m20": m20.copy(), "m02": m02.copy(), "second_no_value": has & np.isfinite(o["m30"]) & ~np.isfinite(m20),
                      "second_continued_inward": np.asarray(s["continued_inward"], bool).copy(),
                      "c20_not_positive": np.asarray(s["c20_not_positive"], bool).copy(), "c02_not_positive": np.asarray(s["c02_not_positive"], bool).copy(),
                      "m10_no_value": np.asarray(s["m10_no_value"], bool).copy(), "m10_clipped": np.asarray(s["m10_clipped"], bool).copy(),
                      "m10_held": np.asarray(s["m10_held"], bool).copy(),
                      "second_held": np.asarray(s["held"], bool).copy(), "second_clipped": np.asarray(s["clipped"], bool).copy(),
                      "mdif_not_positive": np.asarray(s["mdif_not_positive"], bool).copy(),
                      "second_measured_ratio_held": np.asarray(s["measured_ratio_held"], bool).copy(),
                      "second_c20_edge_not_positive": np.asarray(s["c20_edge_not_positive"], bool).copy(),
                      "continuation_applied": s.get("continuation_applied")})
            for name in ("continued_inward", "on_fixed_shells", "bridged"):
                o[name] = np.any([np.asarray(o[f"{k}_{name}"], bool) for k in ZM3.TARGETS], axis=0)
            return self._keep(key, o)


class VelNbarPTM40M22M04NodeEmulator(_HolderNode, VF.VelNbarPTM40M22M04Emulator):
    """``vel_nbar_pt_m40_m22_m04_node``: the three fourth-moment targets of the 406 density-threshold pairs on the 59 grid59 shells
    at one of the redshifts 0.5054, 0.7482, 0.9990, holding ptbackbone's trained file. An ingredient of
    ``vel_nbar_pt_m40_m22_m04``, ``_m40``, ``_m22``, ``_m04``, ``_c40``, ``_c22``, ``_c04`` at that redshift. ``predict`` returns
    ptbackbone's ``M4`` / ``M4fR`` / ``M4Levels`` dictionary of the redshift with the served lower moments of
    ``vel_nbar_pt_m30_m12_node`` at the same call, the rebuilt c40, c22, c04 and the keys of the z = 0.25 label."""

    LABEL = FOURTH_NODE
    KIND = "fourth"
    SERVES = "vel_nbar_pt_m40_m22_m04"
    MOD = VF
    DEFAULT_UNIT = VF.UNITS["m40"]
    ROUTE = "pt_threshold_velocity_fourth_moments"
    CALLS = ("M4.predict / M4fR.predict", "M4Levels.predict_levels")
    EXTRA_PAIR_KEYS = ("m10_rule", "mdif_not_positive", "second_measured_ratio_held", "second_c20_edge_not_positive")
    EXTRA_MASK_KEYS = ("mdif_not_positive", "second_measured_ratio_held", "second_c20_edge_not_positive")

    def __init__(self, *, gravity: str, meta: dict, npz: bytes, lcdm_npz_sha256: str = None, label: float):
        super().__init__(gravity=gravity, meta=meta, npz=npz, lcdm_npz_sha256=lcdm_npz_sha256)
        self._set_label(label)

    def predictor(self) -> _M4BytesZ:
        with self._lock:
            if self._obj is None:
                self._obj = self._build(_M4BytesZ)
            return self._obj

    def _raw(self, th, lgn, cont="measured"):
        """ptbackbone's dictionary at theta (and the samples) with the served lower moments of the third-moment entry of this
        redshift and c40, c22, c04 added; kept in memory for the last few calls."""
        key = (th.tobytes(), None if lgn is None else lgn.tobytes(), None if lgn is None else cont)
        with self._lock:
            hit = self._results.get(key)
            if hit is not None:
                self._results.move_to_end(key)
                return hit
            P = self.predictor()
            self._activate_tables()
            if lgn is None:
                o = P.predict(th)
                n, npair = int(np.asarray(o["lg_nbar"]).size), int(np.asarray(o["pair_i"]).size)
                zeros = np.zeros(np.shape(o["m40"]), bool)
                o.update({"extrapolated": np.zeros(n, bool), "pair_extrapolated": np.zeros(npair, bool), "clipped_level": np.arange(n),
                          "clipped": zeros.copy(), "held": zeros.copy(), "held_edge": zeros.copy(), "fixed_r_fallback": zeros.copy(),
                          "m10_held": zeros.copy(), "beyond_validated": np.zeros(n, bool)})
            else:
                o = P.predict_levels(th, lgn)                                   # (the fourth moments are on the rule under both names)
                o.pop("scheme", None)
                if not o.pop("edge_rule"):                                      # the served form: with the edge rule (2026-11-29)
                    raise RuntimeError("the continuation was called without its edge rule")
                o["edge_shell"] = _first_shell(o["inside_r_min"])
                o["ptbackbone_record"] = o.pop("validity")
            o = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in o.items()}
            # the lower moments of the same pairs, as served, and the central fourth moments (haloemu: added)
            t = self.third()._raw(th, lgn, cont)
            if not np.array_equal(np.asarray(t["inside_r_min"], bool), np.asarray(o["inside_r_min"], bool)):
                raise RuntimeError("the minimum-separation mask of the third-moment call is not that of the fourth-moment call")
            _served_lower(o, t, "fourth-moment")
            m10, m20, m02, m30, m12 = (np.asarray(t[k], float) for k in ("m10", "m20", "m02", "m30", "m12"))
            with np.errstate(invalid="ignore"):
                o["c40"] = o["m40"] - 4.0 * m10 * m30 + 6.0 * m10 ** 2 * m20 - 3.0 * m10 ** 4
                o["c22"] = o["m22"] - 2.0 * m10 * m12 + m10 ** 2 * m02
                o["c04"] = np.array(o["m04"], copy=True)
                has = ~np.asarray(o["inside_r_min"], bool)
                lower = np.isfinite(m10) & np.isfinite(m20) & np.isfinite(m02) & np.isfinite(m30) & np.isfinite(m12)
                o.update({"m20": m20.copy(), "m02": m02.copy(), "m30": m30.copy(), "m12": m12.copy(),
                          "lower_no_value": has & np.isfinite(o["m40"]) & ~lower,
                          "c40_not_positive": np.isfinite(o["c40"]) & ~(o["c40"] > 0), "c22_not_positive": np.isfinite(o["c22"]) & ~(o["c22"] > 0)})
            for mine, theirs in (("second_no_value", "second_no_value"), ("third_continued_inward", "continued_inward"),
                                 ("third_on_fixed_shells", "on_fixed_shells"), ("m10_no_value", "m10_no_value"), ("m10_clipped", "m10_clipped"),
                                 ("m10_held", "m10_held"), ("second_held", "second_held"), ("second_clipped", "second_clipped"),
                                 ("third_held", "held"), ("third_clipped", "clipped"), ("mdif_not_positive", "mdif_not_positive"),
                                 ("second_measured_ratio_held", "second_measured_ratio_held"),
                                 ("second_c20_edge_not_positive", "second_c20_edge_not_positive")):
                o[mine] = np.asarray(t[theirs], bool).copy()
            o["continuation_applied"] = t.get("continuation_applied")
            for name in ZM4.FLAGS:
                o[name] = np.any([np.asarray(o[f"{k}_{name}"], bool) for k in ZM4.TARGETS], axis=0)
            return self._keep(key, o)


def _served_lower(o, lower, what):
    """In place: ``o["m10"]`` becomes the SERVED m10 of the lower-moment call ``lower`` (the same pairs). ptbackbone's
    higher-moment calls return the rule's m10 for chosen samples (none for the 406 pairs of the fourth moments): it must equal
    the served one for every pair without a sparser sample, and for every pair under the rule; where the measured continuation
    replaced it, ptbackbone's is kept as ``m10_rule``."""
    if not (np.array_equal(lower["pair_i"], o["pair_i"]) and np.array_equal(lower["pair_j"], o["pair_j"])):
        raise RuntimeError(f"the lower-moment entry returned other pairs than the {what} call")
    served = np.asarray(lower["m10"], float)
    if "m10" in o:
        own = np.asarray(o["m10"], float)
        same = np.asarray(o["pair_extrapolated"], bool) & (lower.get("continuation_applied") == "measured")
        if not np.array_equal(served[~same], own[~same], equal_nan=True):
            raise RuntimeError(f"m10 of the lower-moment entry is not the m10 of the {what} call")
        if same.any():
            o["m10_rule"] = own.copy()
    o["m10"] = served.copy()


# ================================================================ between the trained redshifts: ptbackbone's interpolation
class _NodeCall:
    """One released emulator (one trained redshift, one kind of moment) as ptbackbone's ``VelAtRedshift`` calls its predictors:
    ``predict_levels(theta, lg_nbar, continuation)`` returns the emulator's own dictionary for those samples. At 0.5054, 0.7482,
    0.9990 with the continuation of the request; at the z = 0.25 end the emulator released at z = 0.25 with the rule for every
    moment, which is what ptbackbone's z = 0.25 classes return (its m10 has no other)."""

    def __init__(self, art, *, kind: str, z025: bool):
        self.art, self.kind, self.z025 = art, kind, z025

    def predict_levels(self, theta, lg_nbar, continuation="measured"):
        kw = {"lg_nbar": np.asarray(lg_nbar, float)}
        if not self.z025:
            kw["continuation"] = continuation
        elif self.kind != "m10":
            kw["continuation"] = "rule"
        return self.art.predict(theta, **kw)


class _Interpolator(ZVI.VelAtRedshift):
    """ptbackbone's ``VelAtRedshift`` on the released emulators. ``predict_levels`` (with ``interpolate_cells`` and
    ``_all_nodes``, which keeps the outputs of the trained redshifts of the last call) is ptbackbone's, unchanged. The
    constructor takes the predictors of the four redshifts ready-made (its check that they share samples and shells is
    ptbackbone's). ``node_outputs`` hands the continuation of the request to every kind of entry: ptbackbone hands it to its m10
    and second-moment classes only, because its third- and fourth-moment classes return nothing that depends on it; haloemu's
    third- and fourth-moment entries also return the served lower moments and their marks, which do. The moments ptbackbone's
    code reads from each kind are the same either way."""

    def __init__(self, gravity: str, nodes: dict, kinds, lg_nbar, r):
        self.gravity, self.keys, self.kinds = gravity, tuple(nodes), tuple(kinds)
        self.z = np.array([REDSHIFTS[k]["z"] for k in self.keys])
        self.nodes = {k: dict(v) for k, v in nodes.items()}
        self.lg_nbar, self.r = np.asarray(lg_nbar, float), np.asarray(r, float)
        for n in self.nodes.values():
            for p in n.values():
                if not (np.allclose(p.art.lg_nbar, self.lg_nbar, atol=1e-6) and np.allclose(p.art.r, self.r)):
                    raise RuntimeError("the emulators of the trained redshifts differ in samples or shells")
        self._last = None

    def node_outputs(self, theta, key: float, lg_nbar, continuation: str = "measured") -> dict:
        lg = np.atleast_1d(np.asarray(lg_nbar, float))
        return {kind: p.predict_levels(theta, lg, continuation) for kind, p in self.nodes[key].items()}


def _marks_of_neighbours(lo: dict, hi: dict, n_pair: int, n_r: int) -> dict:
    """The marks of an interpolated result: every boolean array [pair, shell] or [pair] of the two neighbouring trained
    redshifts' dictionaries, set where it is set at either (a mark only one of them returns is taken from that one)."""
    out = {}
    for k in dict.fromkeys(list(lo) + list(hi)):
        if k in _SAMPLE_KEYS:
            continue
        vs = [np.asarray(d[k]) for d in (lo, hi) if isinstance(d.get(k), np.ndarray) and d[k].dtype == bool and d[k].shape in ((n_pair, n_r), (n_pair,))]
        if vs and all(v.shape == vs[0].shape for v in vs):
            out[k] = np.logical_or.reduce(vs)
    return out


# ================================================================ the served labels at any redshift from 0.25 to 1.00
class VelocityAtRedshift:
    """What ``Registry.load(label, gravity, z)`` returns for a threshold velocity label at a true redshift between 0.25 and 1.00
    without an entry of that label.

    Within 0.002 of 0.5054, 0.7482 or 0.9990: the entry of that redshift which holds the label's moment, answering under the
    label's name. ``predict(theta, **kw)`` returns that entry's dictionary (the keywords of the z = 0.25 label and
    ``continuation``), with the label's moment under its name and as ``cube``, and with ``redshift`` (the redshift asked for),
    ``from_redshifts`` and ``method`` added, as ``xi_hh_nbar_pt`` does at a trained redshift. Within 0.002 of 0.2538 (z up to
    0.2558; the registry itself answers up to 0.255): the label as released at z = 0.25, with the same three keys added.

    Anywhere else in the range: the interpolation between the four trained redshifts (module text; ptbackbone's
    ``VelAtRedshift.predict_levels`` on the released emulators). ``predict(theta, lg_nbar=None, pairs=None, extrapolate=None,
    continuation=None)`` returns the moments about zero the label's entry holds ([n_pair, 59]; m10, and by order m20, m02, m30,
    m12, m40, m22, m04), the forms built from them (msum, mdif, c20, c02, c30, c12, c40, c22, c04), the label's moment as
    ``cube``, ``b1E``, the marks (``BETWEEN_MARKS``), ``redshift``, ``from_redshifts`` (four), ``method``, ``continuation`` and a
    ``validity`` record that says what was tested and what was not. ``continuation``: None or "measured" (default) or "rule", used
    at 0.5054, 0.7482, 0.9990; the z = 0.25 end is always the rule. ``tables="runtime"``, ``linear_pk``, ``far_line=False`` and
    ``return_var`` raise, as at the trained redshifts."""

    coord_name = "r"

    def __init__(self, registry, label: str, gravity: str, z: float):
        if label not in SERVED:
            raise ValueError(f"{label} is not a density-threshold velocity label served at the new redshifts ({sorted(SERVED)})")
        if gravity not in GRAVITIES:
            raise ValueError(f"{label} at the new redshifts is for {GRAVITIES}, not {gravity!r}")
        if not TZ.served_redshift(z):
            raise RedshiftNotServed(not_served_text(label, z))
        self._registry, self.LABEL, self.gravity, self.redshift = registry, label, gravity, float(z)
        self.node_label, self.MOMENT = SERVED[label]
        self.use = tuple(TZ.trained_labels_for(z))                   # one trained redshift (within 0.002 of it), or all four
        if 0.25 in self.use and any(registry.entry(Z025_HOLDER[n], gravity, 0.25) is None for n in {self.node_label, M10_NODE}):
            raise RedshiftNotServed(f"{label} at z = {z} needs the emulators released at z = 0.25, which this registry does not hold; the "
                                    "trained redshifts 0.5054, 0.7482 and 0.9990 (within 0.002) are served")
        key = self.use[0] if len(self.use) == 1 else None
        self.label = key                                             # the label of the one trained redshift that answers, or None
        self.z_exact = None if key is None else float(REDSHIFTS[key]["z"])
        self.from_redshifts = [float(REDSHIFTS[k]["z"]) for k in self.use]
        self.method = "the emulator of this redshift" if key is not None else METHOD_BETWEEN
        self.theta_keys = THETA_KEYS[gravity]
        node = self.node()
        self.meta = {"property": label, "gravity": gravity, "redshift": self.redshift, "from_redshifts": list(self.from_redshifts),
                     "from_labels": list(self.use), "method": self.method, "theta_keys": list(self.theta_keys), "held_by": self.node_label,
                     "version": node.version, "record": f"{RECORD if key in LABELS else RECORD_BETWEEN}/README.md"}
        if key is None:
            m10s = [self.holder(k, M10_NODE) for k in self.use]
            self.theta_lo = np.max([a.theta_lo for a in m10s], axis=0)
            self.theta_hi = np.min([a.theta_hi for a in m10s], axis=0)
            self.meta.update({"theta_bounds": [self.theta_lo.tolist(), self.theta_hi.tolist()],
                              "representation": "the emulators at z = " + ", ".join(f"{REDSHIFTS[k]['z']:.4f}" for k in ALL_LABELS)
                                                + "; between them every moment about zero interpolated in the scale factor at fixed "
                                                  "number density and separation",
                              "tested": dict(BETWEEN_TESTED), "not_tested": list(BETWEEN_NOT_TESTED)})

    def holder(self, label, node_label: str = None):
        """The released emulator that returns the whole dictionary of one kind of moment at one trained redshift: the entry
        ``node_label`` (default: the one that holds this label's moment) at 0.50, 0.75, 1.00; at 0.25 the label released there."""
        node_label = node_label or self.node_label
        if label == 0.25:
            return self._registry.load(Z025_HOLDER[node_label], self.gravity, 0.25)
        return self._registry.load(node_label, self.gravity, label)

    def node(self):
        """The released emulator that answers: at a trained redshift 0.5054, 0.7482, 0.9990 the entry of that redshift that holds
        the label's moment; within 0.002 of 0.2538 the label itself as released at z = 0.25; between the trained redshifts the
        entry of 0.5054 (for the grids, which are the same at all four; the answer is interpolated)."""
        if self.label == 0.25:
            return self._registry.load(self.LABEL, self.gravity, 0.25)
        return self._registry.load(self.node_label, self.gravity, LABELS[0] if self.label is None else self.label)

    def source(self):
        return self.node()

    def m10_emulator(self):
        return self.holder(LABELS[0] if self.label is None else self.label, M10_NODE)

    def __getattr__(self, name):
        if name in ("r", "r_edges", "coord", "lg_nbar", "levels", "pair_i", "pair_j", "pair_keys", "theta_lo", "theta_hi",
                    "training_models", "version"):
            return getattr(self.node(), name)
        raise AttributeError(name)

    def predict(self, theta, **kw):
        if self.label is None:
            return self._between(theta, **kw)
        if self.label == 0.25 or self.node_label == M10_NODE:
            out = self.node().predict(theta, **kw)
        else:
            for k in ("moment", "label"):
                if k in kw:
                    raise TypeError(f"{self.LABEL}.predict() got an unexpected keyword {k!r}")
            out = self.node().predict(theta, moment=self.MOMENT, label=self.LABEL, **kw)
        out = dict(out)
        out.update({"redshift": self.redshift, "from_redshifts": list(self.from_redshifts), "method": self.method})
        return out

    def predict_cov(self, theta, *, seed_debias=None):
        raise NotImplementedError("the velocity emulators serve no covariance")

    def predict_from_tables(self, *a, **kw):
        """Not served away from z = 0.25 (only the fast theory tables exist there): ``NotImplementedError`` with a sentence, at the
        trained redshifts 0.5054, 0.7482, 0.9990 and between them (review of 2026-12-22: it was an ``AttributeError``). Within 0.002
        of z = 0.2538 the call goes to the label as released at z = 0.25, where that label has the method."""
        if self.label == 0.25:
            fn = getattr(self.node(), "predict_from_tables", None)
            if fn is not None:
                return fn(*a, **kw)
            raise NotImplementedError(f"{self.LABEL} has no predict_from_tables at z = 0.25")
        where = "between the trained redshifts" if self.label is None else f"at the trained redshift {self.z_exact:.4f}"
        raise NotImplementedError(f"{self.LABEL}: predict_from_tables is not served at z = {self.redshift} ({where}): " + TABLES_NOTE)

    # ---- between the trained redshifts
    def _interpolator(self, kinds, lg_tr, r) -> _Interpolator:
        """ptbackbone's interpolator on the released emulators of the four redshifts, for the kinds of moment this label needs.
        The one of the last request is kept with the registry (per gravity), so that further redshifts at the same cosmology,
        samples and continuation reuse the outputs of the trained redshifts, as in ptbackbone; it is made again when another
        kind of moment is asked for or an entry was released again."""
        arts = {k: {q: self.holder(k, NODE_OF_KIND[q]) for q in kinds} for k in self.use}
        store = getattr(self._registry, "_cache", None)
        key = f"{_BETWEEN_KEY}/{self.gravity}"
        hit = store.get(key) if isinstance(store, dict) else None
        if (not isinstance(hit, _Interpolator) or hit.kinds != tuple(kinds) or hit.keys != tuple(self.use)
                or any(hit.nodes[k][q].art is not arts[k][q] for k in arts for q in kinds)):
            hit = _Interpolator(self.gravity, {k: {q: _NodeCall(a, kind=q, z025=(k == 0.25)) for q, a in d.items()} for k, d in arts.items()},
                                kinds, lg_tr, r)
            if isinstance(store, dict):
                store[key] = hit
        return hit

    def _between(self, theta, *, lg_nbar=None, pairs=None, extrapolate=None, continuation=None, tables="emulated", seed_debias=None,
                 return_var=False, threads=1, far_line=None, linear_pk=None, twin_linear_pk=None):
        cont = check_continuation(continuation)
        _refuse(tables, linear_pk, twin_linear_pk, far_line, return_var)
        kind = KIND_OF_NODE[self.node_label]
        kinds = KINDS[: KINDS.index(kind) + 1]
        m10s = {k: self.holder(k, M10_NODE) for k in self.use}
        first = m10s[LABELS[0]]
        th = np.array(first._theta(theta), dtype=np.float64)
        for art in m10s.values():
            art._refuse_outside(th)                                  # a cosmology outside the design, before anything is read
        lg_tr = np.asarray(first.lg_nbar, float)
        lgn = _samples_asked(lg_nbar, extrapolate, lg_tr)
        if lgn is not None:
            VX.clip_levels(lgn, lg_tr)                               # (a density between two trained samples raises, as at every redshift)
            far = lgn < LGN_SERVED - VX.LGN_TOL
            if far.any():
                raise ValueError(f"lg n = {lgn[far].tolist()}: sparser than lg n = {LGN_SERVED}, the sparsest sample the continuation was "
                                 f"tested at at the redshifts 0.5054, 0.7482, 0.9990 (the trained samples end at {lg_tr.min():.3f})")
        with _BETWEEN_LOCK:
            o = self._interpolator(kinds, lg_tr, first.r).predict_levels(th, self.redshift, lg_nbar=lgn, continuation=cont, keep_nodes=True)
        if list(o["from_redshifts"]) != list(self.from_redshifts):
            raise RuntimeError(f"the interpolation used the redshifts {o['from_redshifts']}, expected {self.from_redshifts}")
        N = o["nodes"]
        zs = np.array(self.from_redshifts)
        order = np.argsort(zs)
        j = int(np.clip(np.searchsorted(zs[order], self.redshift), 1, zs.size - 1))
        k_lo, k_hi = self.use[int(order[j - 1])], self.use[int(order[j])]          # the trained redshifts next to the one asked
        lo, hi, ref = N[k_lo][kind], N[k_hi][kind], N[LABELS[0]][kind]
        # copies: ptbackbone's dictionary hands back the arrays it keeps for the next request (the pairs of the trained redshifts'
        # outputs, the entry's own list of samples when none is asked for); a caller who changed one in place would change later
        # answers (review of 2026-12-22, finding B1)
        pi, pj = np.array(o["pair_i"], dtype=int), np.array(o["pair_j"], dtype=int)
        lg = np.array(o["lg_nbar"], dtype=np.float64)
        n, n_r = lg.size, int(np.asarray(o["r"]).size)
        M = {m: np.array(o[m], dtype=np.float64) for q in kinds for m in ZVI.ABOUT_ZERO[q]}
        marks = _marks_of_neighbours(lo, hi, pi.size, n_r)
        with np.errstate(invalid="ignore"):
            if "second" in kinds:                                    # the forms of the trained redshifts, from the interpolated moments
                c20 = M["m20"] - M["m10"] ** 2                       # ptbackbone's own form; since 2026-12-22 its c20 is empty where
                bad20, bad02 = np.isfinite(c20) & (c20 <= 0), np.isfinite(M["m02"]) & (M["m02"] <= 0)    # this is not positive
                if not (np.array_equal(bad20, np.asarray(o["c20_not_positive"], bool))
                        and np.array_equal(np.where(bad20, np.nan, c20), np.asarray(o["c20"], float), equal_nan=True)):
                    raise RuntimeError("c20 and its mark formed here are not those ptbackbone's interpolation returned")
                M.update({"msum": np.array(o["msum"], dtype=np.float64), "mdif": np.array(o["mdif"], dtype=np.float64),
                          "c20": np.where(bad20, np.nan, c20), "c02": np.where(bad02, np.nan, M["m02"])})
                value = np.isfinite(c20) & ((c20 <= 0) | (M["m10"] ** 2 > ZMM.C20_CAUTION * c20))
                marks.update({"c20_not_positive": bad20, "c02_not_positive": bad02,
                              "mdif_not_positive": np.isfinite(M["mdif"]) & (M["mdif"] <= 0)})
                if kind == "second":
                    marks["c20_caution"] = marks.get("c20_caution", np.zeros(c20.shape, bool)) | value
            if "third" in kinds:
                M["c30"] = M["m30"] - 3.0 * M["m10"] * c20 - M["m10"] ** 3
                M["c12"] = M["m12"] - M["m10"] * M["m02"]
            if "fourth" in kinds:
                M["c40"] = M["m40"] - 4.0 * M["m10"] * M["m30"] + 6.0 * M["m10"] ** 2 * M["m20"] - 3.0 * M["m10"] ** 4
                M["c22"] = M["m22"] - 2.0 * M["m10"] * M["m12"] + M["m10"] ** 2 * M["m02"]
                M["c04"] = M["m04"].copy()
                marks.update({"c40_not_positive": np.isfinite(M["c40"]) & ~(M["c40"] > 0),
                              "c22_not_positive": np.isfinite(M["c22"]) & ~(M["c22"] > 0)})
        if "edge_shell" in marks and "inside_r_min" in marks:
            marks["edge_shell"] = _first_shell(marks["inside_r_min"])
        one_only = int((np.isfinite(np.asarray(lo["m10"], float)) != np.isfinite(np.asarray(hi["m10"], float))).sum())
        extrapolated = np.array(ref["extrapolated"], bool)
        more = {"pair_extrapolated": extrapolated[pi] | extrapolated[pj]}
        marks.pop("pair_extrapolated", None)
        samples = {k: np.array(ref[k]) for k in _SAMPLE_KEYS if k in ref}
        b1 = np.asarray(ZI.interpolate(self.from_redshifts, [np.asarray(N[k][kind]["b1E"], float) for k in self.use], self.redshift), float)
        if pairs is not None:
            sel, pi, pj = V._VelocityPTEmulator._select_pairs(pairs, pi, pj, n)
            M = {k: v[sel] for k, v in M.items()}
            marks = {k: v[sel] for k, v in marks.items()}
            more = {k: v[sel] for k, v in more.items()}
        holder = self.holder(LABELS[0])
        if kind == "m10":
            moment, units, definition, route = "m10", V.UNITS["m10"], V.DEFINITION["m10"], "pt_threshold_velocity"
            more["alpha0"] = float(ZI.interpolate(self.from_redshifts, [float(N[k][kind]["alpha0"]) for k in self.use], self.redshift))
        else:
            moment, route = self.MOMENT, holder.ROUTE
            units, definition = holder.MOD.UNITS.get(moment, holder.DEFAULT_UNIT), holder.MOD.DEFINITION.get(moment)
        out = {"moment": moment, **M}
        if moment is not None:
            cube = np.full((n, n, n_r), np.nan)
            cube[pi, pj] = M[moment]
            cube[pj, pi] = M[moment]
            out["cube"] = cube
        n_new = int(extrapolated.sum())
        per_node = {f"{k:.2f}": {"z_exact": float(REDSHIFTS[k]["z"]), "version": (N[k][kind].get("validity") or {}).get("version"),
                             "continuation": "rule" if k == 0.25 else cont,
                             "validity": copy.deepcopy(N[k][kind].get("validity"))} for k in self.use}     # (a copy: finding B1)
        validity = {
            "label": self.LABEL, "moment": moment, "definition": definition, "units": units, "gravity": self.gravity, "kind": route,
            "redshift": self.redshift, "from_redshifts": list(self.from_redshifts), "from_labels": list(self.use),
            "neighbours": [float(REDSHIFTS[k_lo]["z"]), float(REDSHIFTS[k_hi]["z"])], "method": self.method,
            "interpolation": BETWEEN_INTERPOLATION, "tolerances": BETWEEN_TOLERANCES,
            "continuation": {"name": cont, "used": bool(n_new), "n_new_samples": n_new,
                             "at_each_trained_redshift": {f"{k:.2f}": ("rule" if k == 0.25 else cont) for k in self.use},
                             "mixed": bool(n_new and cont == "measured" and 0.25 in (k_lo, k_hi)),
                             "n_samples_beyond_first_tests": int(np.sum(lg < LGN_HALOCAT - VX.LGN_TOL)),
                             "served_to": f"lg n >= {LGN_SERVED}", "text": BETWEEN_CONTINUATION},
            "marks": dict(BETWEEN_MARKS),
            "tested": dict(BETWEEN_TESTED), "not_tested": list(BETWEEN_NOT_TESTED),
            "known_limits": list(BETWEEN_KNOWN_LIMITS), "known_limits_of_the_trained_redshifts": list(KNOWN_LIMITS),
            "per_trained_redshift": per_node,
            "not_served": TABLES_NOTE, "not_carried": list(BETWEEN_NOT_CARRIED),
            "seed_treatment": "data side at every trained redshift; no correction at prediction time; seed_debias inert; compare with "
                              "realisations 6-100 of the fiducial runs, never boxes 1-5",
            "cells": {"n_filled": int(np.isfinite(M["m10"]).sum()), "n_cells": int(M["m10"].size),
                      "n_filled_at_one_neighbour_only": one_only,
                      "rule": "filled where both trained redshifts next to the redshift asked have a value (counted on m10, before a "
                              "selection of pairs for n_filled_at_one_neighbour_only)"},
            "n_cells": {k: int(np.sum(v)) for k, v in marks.items()},
            "pairs": {"n_pairs": int(pi.size), "n_with_a_new_member": int((extrapolated[pi] | extrapolated[pj]).sum()),
                      "n_with_two_new_members": int((extrapolated[pi] & extrapolated[pj]).sum()),
                      "convention": "pair_i, pair_j index lg_nbar; all i <= j by default, j the sparser member"},
            "theta_window": {"lo": self.theta_lo.tolist(), "hi": self.theta_hi.tolist(), "keys": list(self.theta_keys)},
            "route_selection": {"served": route, "tables": "emulated", "growth": "fR" if self.gravity == "fRn1" else "lcdm"},
            "source": dict(BETWEEN_SOURCE), "ptbackbone_commit": PTBACKBONE_COMMIT, "record": f"{RECORD_BETWEEN}/README.md"}
        out.update({**marks, **more, **samples,
                    "r": np.array(o["r"], dtype=np.float64), "r_edges": np.array(ref["r_edges"], dtype=np.float64),
                    "pair_i": pi, "pair_j": pj, "pair_keys": [(int(a), int(b)) for a, b in zip(pi, pj)], "lg_nbar": lg,
                    "levels": np.array(ref["levels"]), "b1E": b1, "b1": b1.copy(), "extrapolated": extrapolated,
                    "continuation": cont, "units": units, "definition": definition, "validity": validity, "theta": th,
                    "theta_keys": tuple(self.theta_keys), "gravity": self.gravity, "redshift": self.redshift,
                    "from_redshifts": list(self.from_redshifts), "method": self.method, "route": route, "kind": "bin averages",
                    "r_convention": "bin (r^2-weighted averages over halocat's 59 grid59 shells; r = the shell centres of the training data)"})
        return out


def not_served_text(label: str, z) -> str:
    return (f"{label} is served from z = {Z_RANGE[0]} to {Z_RANGE[1]} (true redshift; the emulators of z = 0.25, 0.5054, 0.7482, 0.9990 "
            f"and the interpolation between them), got z = {z}")


def released(registry, label: str, gravity: str) -> bool:
    """Whether the entries of the new redshifts that hold ``label`` are released in this registry (all three redshifts)."""
    if label not in SERVED or gravity not in GRAVITIES:
        return False
    need = {SERVED[label][0], M10_NODE}
    return all(registry.entry(n, gravity, k) is not None for n in need for k in LABELS)


def at_redshift(registry, label: str, gravity: str, z: float):
    """What ``Registry.load(label, gravity, z)`` returns for a threshold velocity label at a redshift without an entry of that
    label: the object that answers at a true redshift between 0.25 and 1.00 (a trained redshift's own emulator within 0.002 of
    it, the interpolation between the trained redshifts elsewhere), or None where the entries of the new redshifts are not
    released in this registry (the registry then reports the missing emulator as it always did). A redshift outside the range
    raises :class:`RedshiftNotServed`, and so do the labels kept at z = 0.25 (``*_mixed37``) at any redshift away from 0.25."""
    if label in KEPT_AT_Z025:
        if not released(registry, "vel_nbar_pt_m10", gravity):
            return None
        raise RedshiftNotServed(f"{label} is kept at z = 0.25 only (the 37-shell emulators of 2026-11-17); asked: z = {z}. Between "
                                f"z = 0.25 and 1.00 use {label.replace('_mixed37', '')}")
    if not released(registry, label, gravity):
        return None
    return VelocityAtRedshift(registry, label, gravity, z)


__all__ = ["VelNbarPTM10NodeEmulator", "VelNbarPTMsumMdifNodeEmulator", "VelNbarPTM30M12NodeEmulator", "VelNbarPTM40M22M04NodeEmulator",
           "VelocityAtRedshift", "at_redshift", "released", "trained_label", "check_continuation", "not_served_text", "product_tag",
           "ALL_LABELS", "Z_RANGE", "KINDS", "NODE_OF_KIND", "KIND_OF_NODE", "Z025_HOLDER", "BETWEEN_SOURCE", "RECORD_BETWEEN", "METHOD_BETWEEN",
           "BETWEEN_INTERPOLATION", "BETWEEN_TOLERANCES", "BETWEEN_CONTINUATION", "BETWEEN_TESTED", "BETWEEN_NOT_TESTED",
           "BETWEEN_KNOWN_LIMITS", "BETWEEN_MARKS", "BETWEEN_NOT_CARRIED",
           "seed_release", "served_bias_sha256", "recorded_sha256", "REDSHIFTS", "LABELS", "GRAVITIES", "THETA_KEYS", "Z_MATCH", "M10_NODE",
           "SECOND_NODE", "THIRD_NODE", "FOURTH_NODE", "NODE_LABELS", "SERVED", "KEPT_AT_Z025", "LGN_SERVED", "LGN_HALOCAT", "CONTINUATIONS",
           "PTBACKBONE_COMMIT", "PTBACKBONE_BRANCH", "RECORD", "VERSIONS", "SEED_CORRECTION", "TABLES_NOTE", "KNOWN_LIMITS", "MARKS_MEASURED",
           "RangeError", "RedshiftNotServed"]
