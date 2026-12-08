"""The fourth moments of the pairwise velocity of density-threshold halo samples on halocat's 59 grid59 shells (LCDM and fRn1,
z = 0.25): ``vel_nbar_pt_m40_m22_m04`` (the trained files, held once), ``vel_nbar_pt_m40``, ``vel_nbar_pt_m22``,
``vel_nbar_pt_m04``, ``vel_nbar_pt_c40``, ``vel_nbar_pt_c22``, ``vel_nbar_pt_c04``. USER 2026-11-28: "haloemu first, then the
paper" (for the fourth moments); record ``analysis/pt_velocity_fourth_grid59_release_20261128_v1/``. The pattern is that of the
third moments (:mod:`.velocity_third`), whose classes are extended here; only what the fourth moments force is different.

Written for haloemu: the thin layer between haloemu's released emulators and the copied ptbackbone call path (:mod:`.velthr_m4`,
classes ``M4`` and ``M4fR``; :mod:`.velthr_m4_levels`, class ``M4Levels``). The algorithm is ptbackbone's; nothing is trained or
fitted here.

What is emulated (ptbackbone, files v2-grid59, master at 44238db)
-----------------------------------------------------------------
For the 406 pairs of the 28 density-threshold samples, y = ln(m / bbar^4) of the moments about zero m40 = <v_r^4>,
m22 = <v_r^2 v_t^2>, m04 = <v_t^4> (one transverse component; all positive; bbar the mean linear bias of the two samples) on ONE
tabulation: the 59 fixed shells in r (the user: "r / r_inf is not needed in this case", "use fixed shells", "no need for mix r
rules, just use one"). No r / r_infall axis, no zones, no fill from neighbouring pairs, no smoothing. Two tables per moment: A,
the cells measured by every cosmology that has the pair; B, the other cells that at least half of the cosmologies measure (the
shells near the minimum separation). fRn1: the LCDM emulators at theta[:4] plus an emulated difference ln(m_fR / m_LCDM), both
gravities divided by the LCDM twin's bbar^4. Every cell outside the minimum separation has a value: a cell in neither table is
served by a straight line in ln r and marked (``<moment>_continued_inward``, ``<moment>_bridged``).
Samples sparser than the trained edge (``lg_nbar``): the continuation the user chose ("yes, use r/r_inf inside 10 Mpc/h for the
continuation"): ln(m / bbar^4) carried at fixed r / r_infall inside, ln m at fixed r outside, hand-over 10-43 Mpc/h, with the
constants of the lower moments. The first version of that rule (fixed r everywhere) is not exposed here. Since 2026-11-29 the
continuation carries ptbackbone's edge rule (found by the independent review of 2026-11-28; USER: "yes to the continuation rule",
"yes, do the fix"): a sample just beyond the trained edge no longer jumps at a pair's first shells (``CONTINUATION["edge_rule"]``,
marks ``held_edge`` and ``fixed_r_fallback``). The trained files are the same; values of the 28 trained samples are unchanged.

What haloemu adds (not ptbackbone's)
------------------------------------
The central moments, from the SERVED lower moments of the same call of ``vel_nbar_pt_m30_m12`` (which carries m10, m20, m02 of
``vel_nbar_pt_msum_mdif`` and ``vel_nbar_pt_m10``):

    c40 = m40 - 4 m10 m30 + 6 m10^2 m20 - 3 m10^4,    c22 = m22 - 2 m10 m12 + m10^2 m02,    c04 = m04

taken as they come: NOT forced to be positive (for narrow halo samples c40 and c22 are small differences inside about 5 Mpc/h
and do come out negative in some cells: ``c40_not_positive``, ``c22_not_positive``). They have NO value where a lower moment has
none (``lower_no_value``). NB the orders were trained on different corrections of the shared phases: m40, m22, m04 and m30, m12
on halocat's vel59-raw-ratio-v3 (none inside 5 Mpc/h, full beyond 20), m10 and the second moments on an older one (applied from
about 2 Mpc/h outwards): below 20 Mpc/h c40 and c22 mix them. Also added: ``edge_shell`` for the call with ``lg_nbar`` and the
unions ``continued_inward``, ``bridged`` of the three moments' marks.

``predict(theta)`` is ``M4.predict`` / ``M4fR.predict`` (the 406 trained pairs); ``predict(theta, lg_nbar=[...])`` is
``M4Levels.predict_levels`` (trained levels within 0.003 dex or sparser than the trained edge, down to lg n = -7.38; TESTED TO
lg n = -6.031 ONLY). ONLY ``tables="emulated"``. Units: r in Mpc/h, fourth moments in (km/s)^4.
"""
from __future__ import annotations

import hashlib
import io

import numpy as np

from . import tabemu as TE
from . import velocity as V
from . import velocity_second as VS2
from . import velocity_third as VT
from . import velthr_m4 as M4P
from . import velthr_m4_levels as ML4
from .smallscale_emulator import WeightEmulator

REDSHIFT = 0.25
GRAVITIES = ("LCDM", "fRn1")
LABEL = "vel_nbar_pt_m40_m22_m04"
MOMENTS = ("m40", "m22", "m04", "c40", "c22", "c04")
LABELS = {m: f"vel_nbar_pt_{m}" for m in MOMENTS}
THIRD_LABEL, SECOND_LABEL, M10_LABEL = VT.LABEL, VT.SECOND_LABEL, VT.M10_LABEL
VERSION = "velthr-m4-v2-grid59"
PTBACKBONE_COMMIT = "44238db"
PTBACKBONE_BRANCH = "master"
THETA_KEYS = V.THETA_KEYS
LGN_EXTRAP_MIN = float(ML4.LGN_EXTRAP_MIN)                  # -7.38
LGN_EXTRAP_VALIDATED = float(ML4.LGN_EXTRAP_VALIDATED)      # -6.031
LEVEL_SNAP_DEX = V.LEVEL_SNAP_DEX
_CACHE_SIZE = 8

UNITS = {**{m: "(km/s)^4" for m in MOMENTS}, "m30": "(km/s)^3", "m12": "(km/s)^3", "m20": "(km/s)^2", "m02": "(km/s)^2", "m10": "km/s"}
DEFINITION = {
    "m40": "the fourth moment of the radial pairwise velocity about zero, <v_r^4> (emulated; positive)",
    "m22": "<v_r^2 v_t^2>, v_t one transverse component of the pairwise velocity, about zero (emulated; positive)",
    "m04": "<v_t^4>, v_t one transverse component, about zero (emulated; positive)",
    "c40": "the central fourth moment of the radial pairwise velocity, <(v_r - <v_r>)^4> = m40 - 4 m10 m30 + 6 m10^2 m20 - 3 m10^4, rebuilt "
           "from the emulated m40 and the served lower moments",
    "c22": "<(v_r - <v_r>)^2 v_t^2> = m22 - 2 m10 m12 + m10^2 m02, rebuilt from the emulated m22 and the served lower moments",
    "c04": "<v_t^4> (the transverse mean is zero): equal to m04",
}
MARKS4 = tuple(f"{k}_{n}" for k in M4P.TARGETS for n in M4P.FLAGS)
#: the arrays of a result whose first axis runs over the pairs, and those whose first axis runs over the samples
PAIR_KEYS = ("m40", "m22", "m04", "c40", "c22", "c04", "m30", "m12", "m20", "m02", "m10", "ln_m40_b4", "ln_m22_b4", "ln_m04_b4",
             "ln_m40_fR_over_LCDM", "ln_m22_fR_over_LCDM", "ln_m04_fR_over_LCDM", "bbar", "r_infall", "pair_i", "pair_j", "pair_rows",
             "inside_r_min", "not_covered", "edge_shell", "continued_inward", "bridged", *MARKS4, "lower_no_value", "c40_not_positive",
             "c22_not_positive", "second_no_value", "third_continued_inward", "third_on_fixed_shells", "m10_no_value", "pair_extrapolated",
             "clipped", "held", "held_edge", "fixed_r_fallback", "m10_held", "m10_clipped", "second_held", "second_clipped", "third_held",
             "third_clipped")
SAMPLE_KEYS = ("b1", "b1_norm", "lg_nbar", "extrapolated", "clipped_level", "beyond_validated")
MASK_KEYS = ("inside_r_min", "not_covered", "edge_shell", "continued_inward", "bridged", "lower_no_value", "c40_not_positive", "c22_not_positive",
             "second_no_value", "third_continued_inward", "third_on_fixed_shells", "m10_no_value", "clipped", "held", "held_edge", "fixed_r_fallback",
             "m10_held", "m10_clipped", "second_held", "second_clipped", "third_held", "third_clipped")

TABLES = "<data_root>/velthr/m4/v2-grid59"
SEED_CORRECTION = ("halocat's velocity seed-correction release vel59-raw-ratio-v3 on the pooled five-box means of the 68 training cosmologies "
                   "(models 1-64 and 69-72) on the grid59 shells: the RAW moments m40, m22, m04, each times its own fixed ratio of the LCDM "
                   "fiducial (boxes 6-100 over 1-5) to the power w(r): w = 0 inside 5 Mpc/h (uncorrected five-box means), w = 1 beyond "
                   "20 Mpc/h, faded in between. Minimum-separation mask kept; no correction at prediction time; seed_debias inert; compare "
                   "with realisations 6-100 of the fiducial suites, never boxes 1-5. NB c40 and c22 are built with the served m10, c20, c02 "
                   "(trained on an older correction: the full ratio from about 2 Mpc/h outwards) and m30, m12 (the same release as the "
                   "fourth moments): below 20 Mpc/h they mix two corrections")
TABLES_NOTE = VS2.TABLES_NOTE.replace("second-moment", "fourth-moment").replace("MsumMdif", "M4")
METHOD = ("the user's design (2026-11-28): targets ln(m / bbar^4) of the moments about zero m40, m22, m04 (bbar the mean b1 of the two samples, "
          "thr-v2.3) on ONE tabulation, the 59 fixed shells in r, no r / r_infall axis, no fill, no smoothing; two tables per moment (A: the "
          "cells measured by every cosmology that has the pair, 21,301 cells, basis from 67 cosmologies, 20 components; B: the other cells "
          "that at least half of the cosmologies measure, 553 cells, 18 complete cosmologies, 16 components); a cell in neither is served by "
          "a straight line in ln r. fRn1: the LCDM emulators at theta[:4] + an emulated difference of the matched runs, both divided by the "
          "LCDM twin's bbar^4. Samples beyond the trained edge: the continuation of the lower moments (fixed r / r_infall inside, fixed r "
          "outside, hand-over 10-43 Mpc/h; USER: 'yes, use r/r_inf inside 10 Mpc/h for the continuation'). FITTED in ptbackbone: the LCDM "
          "tables and the difference tables. IMPORTED: the bias emulator thr-v2.3, the m10 emulator (the minimum-separation mask; r_infall "
          "for the continuation). ADDED IN HALOEMU, nothing fitted: c40, c22, c04 from the served lower moments")
_B5 = "classes by the sparser sample (dense -> sparse), bands 0.5-2 | 2-5 | 5-10 | 10-43 | 43-130 Mpc/h, per cent"
ACCURACY = {
    "LCDM": {
        "leave_one_out": f"63 interior cosmologies, the bias emulator refitted without the left-out cosmology (Slurm 12454062; rms over "
                         f"cosmologies, median cell; {_B5}): m40 4.8/5.1/5.6/10 | 2.0/2.2/3.0/4.8 | 2.2/2.0/3.1/5.8 | 1.8/1.4/1.5/3.0 | "
                         "1.7/1.3/1.2/1.6; m22 5.9/7.1/8.1/16 | 2.0/2.6/3.6/6.5 | 1.8/1.9/3.0/5.6 | 1.5/1.1/1.3/2.5 | 1.2/1.1/1.1/1.3; m04 "
                         "9.1/14/17/31 | 3.2/4.5/7.0/13 | 1.4/1.9/3.7/7.8 | 0.94/0.78/1.3/2.9 | 1.1/0.81/1.0/1.4. Inside 10 Mpc/h this is "
                         "about the five-box error of the data it is compared with (m40 4.7/4.5/4.9/9.4 | 1.4/1.9/2.9/4.5 | 1.4/2.0/3.2/5.5), "
                         "beyond 10 Mpc/h below it. No measured cell without a prediction (0 of 1,377,973)",
        "by_shell_order": "leave-one-out, first shell of a pair outside its minimum separation, median |error|: m40 15/20/12/13 %, m22 "
                          "17/29/18/18 %, m04 27/40/31/32 %; second shell 8.0/7.8/4.8/6.1, 8.3/9.6/7.9/9.4, 15/18/16/18 %",
        "marked_cells": "leave-one-out: the cells served by the straight line (8081: 1143 / 2815 / 4123 in the three sparser classes) median "
                        "33/13/14 % (m40), 48/21/21 % (m22), 64/39/39 % (m04): ROUGH",
        "step_between_the_tables": "nothing joins table B to table A: the error of the change of ln m across the hand-over is 7.7 % (m40), "
                                   "8.7 % (m22), 15 % (m04) at the LCDM fiducial against 1.6 / 2.9 / 6.4 % between the next two shells "
                                   "(leave-one-out 9.5 / 14 / 28 against 4.6 / 7.2 / 16 %)",
        "fiducial": f"LCDM fiducial, boxes 6-100, median |emulator / data - 1| ({_B5}): m40 0.97/1.1/1.1/2.9 | 0.81/0.66/0.77/1.3 | "
                    "0.84/0.93/0.75/1.6 | 0.20/0.18/0.69/1.2 | 0.19/0.08/0.22/0.44; m22 1.8/2.0/2.2/3.5 | 1.2/1.1/1.7/2.5 | 1.3/1.4/1.3/2.4 | "
                    "0.29/0.23/0.55/1.1 | 0.16/0.09/0.24/0.37; m04 2.6/4.2/3.9/7.3 | 1.6/1.4/2.6/5.0 | 1.4/1.5/2.3/3.1 | 0.14/0.22/0.45/1.2 | "
                    "0.09/0.07/0.25/0.34. These boxes are the reference of the seed correction beyond 20 Mpc/h and partly at 5-20: no "
                    "significance quoted there",
        "model_1": "training model 1 (Omega_m = 0.15) lacks the two densest samples and is outside table A's basis: in-sample its m40 at "
                   "43-130 Mpc/h is 6.1/7.3/8.6/9.1 % from the emulator (the other 67: 0.16-0.35 %), inside its own five-box error (10-16 %)",
        "repeatability": "two equally valid fits of m40 (same data to 7e-15, same tables to 1e-11) differ by 0.07 % in the median inside "
                         "2 Mpc/h and up to about 1 % in single cells: the search for how smoothly one minor component varies with the "
                         "parameters ends in two places",
        "central_moments": "c40 and c22 as rebuilt here, against the LCDM fiducial's own c40 and c22 (boxes 6-100; the record's "
                           "massbin/tables.md), median |served / data - 1| at 0.5-2 | 2-5 | 5-10 | 10-43 | 43-153 Mpc/h, per cent, by the "
                           "class of the sparser sample (dense -> sparse): c40 4.1 | 1.9 | 0.66 | 0.22 | 0.19; 7.0 | 4.0 | 1.3 | 0.35 | 0.08; "
                           "17 | 14 | 2.8 | 1.1 | 0.21; 27 | 50 | 14 | 2.6 | 0.42; c22 3.1 | 1.9 | 1.2 | 0.32 | 0.16; 5.5 | 2.5 | 2.3 | 0.29 | "
                           "0.09; 10 | 6.2 | 2.2 | 0.76 | 0.21; 27 | 14 | 4.3 | 1.6 | 0.33. The data's c40 is positive in every cell; the "
                           "served c40 is NOT POSITIVE in 382 of 21,778 cells (1.8 %), all inside 8.5 Mpc/h and 355 of them in the "
                           "sparsest class (251 of its 1400 cells at 2-5 Mpc/h, where the data's c40 is 5 % of m40); c22 in 23 cells",
        "source": f"{TABLES}/tables.txt, tables_loo.txt (Slurm 12454062), summary.json"},
    "fRn1": {
        "leave_one_out": f"62 interior f(R) cosmologies (five parameters), the LCDM partner left out too (Slurm 12454296; {_B5}): m40 "
                         "4.8/5.7/6.7/12 | 2.6/2.7/3.6/5.5 | 2.5/2.2/3.2/5.9 | 1.7/1.4/1.8/3.3 | 1.7/1.5/1.5/1.8; m22 6.2/7.7/9.8/17 | "
                         "2.5/3.0/4.1/6.9 | 2.0/2.0/3.3/6.1 | 1.5/1.3/1.7/3.0 | 1.3/1.2/1.4/1.6; m04 11/14/19/33 | 4.2/4.9/8.0/14 | "
                         "1.8/2.2/4.0/8.7 | 1.2/1.2/1.9/3.5 | 1.1/1.0/1.4/1.8. The strongest third of lg |fR0| is up to twice worse at "
                         "2-10 Mpc/h for the dense classes (m40 at 2-5 Mpc/h 3.4/3.2/4.1/6.4 against 1.8/2.5/3.3/4.9 for the weakest). "
                         "First shell of a pair: 20/24/13/14 % (m40), 23/29/18/19 % (m22), 30/43/33/34 % (m04). No measured cell without a "
                         "prediction (0 of 1,351,436)",
        "fiducials": f"F5 and F6, boxes 6-100, median |emulator / data - 1| ({_B5}): F5 m40 1.8/1.6/2.9/3.7 | 1.4/1.1/1.5/2.1 | "
                     "1.3/0.80/1.6/1.8 | 0.26/0.58/0.70/1.4 | 0.13/0.31/0.25/0.44; F5 m04 4.9/4.3/6.8/8.6 | 3.9/2.1/3.7/6.7 | 2.9/1.4/2.7/4.5 | "
                     "0.96/0.50/0.77/1.2 | 0.29/0.38/0.28/0.48; F6 m40 2.3/1.6/2.1/4.0 | 0.88/0.67/0.87/1.8 | 1.4/1.1/1.1/1.8 | "
                     "0.40/0.43/0.79/1.2 | 0.44/0.50/0.53/0.63",
        "weak_field_end": "at lg |fR0| = -7 and the 68 design points' four parameters the f(R) emulators are BELOW the LCDM ones: signed "
                          "median -0.16 ... -1.4 % (m40) at 2-43 Mpc/h and -0.21 ... -0.46 % at 43-130 Mpc/h (m22 -0.26 ... -1.4 %, m04 "
                          "-0.43 ... -1.2 %); on the first shell of a pair 5.0-11 % (m40), 5.4-9.8 % (m22), 8.6-18 % (m04). A fit near "
                          "the LCDM limit sees a spurious f(R) signal of this size. NOT FIXED",
        "wrong_sign_at_F6": "beyond 43 Mpc/h the F6 data show m_fR / m_LCDM - 1 = +0.06 ... +0.25 %, and the emulated difference is lower "
                            "than the data's by up to 0.46 %: the emulated F6 effect is NEGATIVE for m40 in all four classes, for m22 in "
                            "the two denser ones, for m04 in one (the same offset as at the weak end)",
        "central_moments": "c40 and c22 as rebuilt here against the fiducials' own (boxes 6-100; the record's massbin/tables.md), bands "
                           "0.5-2 | 2-5 | 5-10 | 10-43 | 43-153 Mpc/h, per cent, by class (dense -> sparse): F5 c40 9.5 | 4.0 | 1.3 | 0.27 | "
                           "0.12; 14 | 7.0 | 1.5 | 0.98 | 0.28; 19 | 24 | 4.8 | 1.5 | 0.24; 31 | 67 | 18 | 2.9 | 0.42; F6 c40 10 | 2.5 | 1.9 | "
                           "0.58 | 0.47; 11 | 5.2 | 2.0 | 0.53 | 0.53; 20 | 18 | 4.4 | 1.2 | 0.56; 36 | 67 | 21 | 2.8 | 0.67; F5 c22 7.8 | 3.3 | "
                           "2.5 | 0.74 | 0.35; 12 | 3.2 | 2.2 | 0.49 | 0.22; 20 | 10 | 3.7 | 1.0 | 0.33; 31 | 33 | 6.9 | 1.9 | 0.38. The served "
                           "c40 is NOT POSITIVE in 586 (F5) and 610 (F6) of 21,778 cells (2.7 and 2.8 %), nearly all in the sparsest class "
                           "inside 10 Mpc/h; c22 in 80 and 90 cells",
        "source": f"{TABLES}/tables_fRn1.txt, tables_fRn1_loo.txt (Slurm 12454296), summary_fRn1.json"}}
CONTINUATION = {
    "status": f"samples sparser than the trained edge (lg n < -5.542) are served down to lg n = {LGN_EXTRAP_MIN}: TESTED TO lg n = "
              f"{LGN_EXTRAP_VALIDATED} ONLY, NOT VALIDATED BEYOND; `beyond_validated` marks the samples",
    "form": "the rule of the lower moments (nothing fitted; USER 2026-11-28: 'yes, use r/r_inf inside 10 Mpc/h for the continuation'): the "
            "pair's curve continued in ln b1 of the new sample at a fixed partner, slope over the 8 sparsest trained samples drawn from the "
            "edge curve; inside, ln(m / bbar^4) at fixed x = r / r_infall; outside, ln m at fixed r; hand-over 10-43 Mpc/h; two new samples: "
            "the sum of the two one-sample changes, the edge pair's moment held below 2.12 Mpc/h (`held`); guard at a factor 4.4 of the edge "
            "pair's moment (`clipped`). fRn1: the LCDM twin's bias divides the curves and measures the line",
    "edge_rule": "since 2026-11-29 (ptbackbone 44238db; found by the independent review of 2026-11-28; nothing fitted or retrained). (1) A "
                 "trained curve read at the new pair's r / r_infall may be read up to half a shell inside its first tabulated shell. (2) No "
                 "line is drawn from denser samples alone: a shell where the edge sample's own curve has no value takes the edge pair's "
                 "served value times the ratio continued / edge pair of the nearest shell outward (`held_edge`, counted in `held`). "
                 "BEFORE the rule a sample 0.005 dex beyond the edge jumped against the edge sample at a pair's first shells (r = 1.3-1.7 "
                 "Mpc/h): largest 129 / 67 / 77 % (m40 / m22 / m04) at the LCDM fiducial, single cells by factors at the training "
                 "cosmologies. WITH the rule: largest 0.6 % at the LCDM fiducial, 0.75 % (F5), 1.4 % (F6), 3.8-10 % at the 2 x 68 training "
                 "cosmologies. NOT CHANGED: a pair of TWO new samples just beyond the edge still differs from the edge pair by up to "
                 "4-9 % at 2.4-12 Mpc/h (17 % in m04 for fRn1; cause not looked for). In the test at the five measured samples only the "
                 "0.5-2 Mpc/h band of one new sample changes: LCDM m40 6.72 -> 6.67, m22 11.47 -> 11.76, m04 7.17 -> 7.01 %; F5 5.45 -> "
                 "5.12, 7.21 -> 6.93, 19.12 -> 19.03 %; F6 6.87 -> 7.26, 6.95 -> 6.41, 14.53 -> 14.33 % (13 of 16 changed entries better, "
                 "3 worse). The other numbers of this statement are those of the form before the rule (the test tables in the trained "
                 "folder were not rerun); source: ptbackbone PROGRESS.md, 'The edge rule of the fourth-moment continuation'",
    "fiducials": "the five measured samples beyond the trained edge, median |continued / data - 1| at 0.5-2 | 2-5 | 5-10 | 10-43 | 43-153 "
                 "Mpc/h, per cent. One new sample: LCDM m40 6.7/2.1/2.7/1.6/0.73, m22 11/4.9/3.2/2.1/0.76, m04 7.2/7.3/4.0/1.9/0.64; F5 m40 "
                 "5.4/4.3/3.6/2.2/1.1; F6 m40 6.9/2.8/2.5/1.5/0.78. Two new samples: LCDM m40 16/12/16/6.5/2.3, m22 52/20/18/11/2.8, m04 "
                 "61/39/29/15/1.8. No cell without a value; the guard moved 3 / 11 / 5 cells (LCDM / F5 / F6); between lg n = -6.5 and "
                 "-7.38 it moves about 1 % of the cells (a bound there, not a prediction)",
    "pretended_edges": "68 LCDM training cosmologies, pretended edge at level 17, median |continued / emulator - 1|, m40: one new sample "
                       "7.0/3.2/2.8/2.2/0.56 %, two new 15/8.6/6.7/4.9/1.5 %",
    "source": f"{TABLES}/massextrap_test_LCDM_rinf.txt, massextrap_test_fRn1_rinf.txt; ptbackbone scripts/vel_m4_levels.py"}
MASKS = {
    "inside_r_min": "the minimum-separation mask of the requested cosmology, from the m10 emulator: NaN there",
    "edge_shell": "the first shell outside the minimum separation: the largest errors (ACCURACY: by_shell_order)",
    "<moment>_continued_inward / continued_inward": "outside the minimum separation but inside the pair's first tabulated shell: the straight "
                                                    "line in ln r through its first two values. ROUGH (ACCURACY: marked_cells)",
    "<moment>_bridged / bridged": "a shell without a value between two tabulated shells: straight line in ln r",
    "not_covered": "outside the minimum separation and a fourth moment still has no value (expected nowhere)",
    "lower_no_value": "haloemu: a lower moment (m10, m20, m02, m30 or m12) has no value in a cell where the fourth moments have one: c40 and "
                      "c22 are NaN there, m40, m22, m04 (and c04) are given",
    "c40_not_positive / c22_not_positive": "haloemu: the rebuilt central moment is not positive there (a small difference of the raw "
                                           "moments; given as it comes)",
    "held": "cells of a pair of two new samples below 2.12 Mpc/h that carry the edge pair's fourth moments, and the cells of `held_edge`",
    "held_edge": "cells at a pair's first shells where the edge sample's own curve has no value: the edge pair's served value times the "
                 "ratio continued / edge pair of the nearest shell outward (the edge rule, 2026-11-29)",
    "fixed_r_fallback": "cells inside 43 Mpc/h of a pair whose fixed r / r_infall form has no value at any shell: carried at fixed r "
                        "(none in any test)",
    "clipped": "cells the guard moved to a factor 4.4 of the edge pair's moment: a bound, not a prediction",
    "m10_* / second_* / third_*": "the same marks of the lower-order calls of the same samples (c40 and c22 mix them)",
    "bbar / b1_norm": "the bias that divides the targets; for fRn1 the LCDM twin's, NOT b1's",
}
LIMITS = (
    "the first shells of a pair outside its minimum separation: leave-one-out median errors of 12-20 % (m40), 17-29 % (m22), 27-40 % "
    "(m04) on the first, 5-18 % on the second",
    "the step between the two tables of a moment (ACCURACY: step_between_the_tables)",
    "training model 1 is outside the basis of the main table (ACCURACY: model_1)",
    "the sparsest samples and m04: the leave-one-out error of the sparsest class inside 2 Mpc/h is 10 % (m40), 16 % (m22), 31 % (m04), "
    "about the five-box noise of the data",
    "fRn1: the weak-field end is offset (f(R) below LCDM by 0.2-1.4 %) and the emulated F6 effect has the wrong sign beyond 43 Mpc/h",
    "the continuation: two new samples are 12-60 % off inside 10 Mpc/h; one new sample 5-20 % inside 2 Mpc/h; tested to lg n = "
    f"{LGN_EXTRAP_VALIDATED} only; a pair of two new samples just beyond the edge differs from the edge pair by up to 4-9 % "
    "(CONTINUATION: edge_rule)",
    "mass bins with a corner beyond the trained edge are low by 7-15 % inside 5 Mpc/h (vel_massbin_m40, _m22, _m04); with the edge rule "
    "(2026-11-29) only their 0.5-2 Mpc/h band changes: narrow bins equal or better by up to 2.6 points, wide LCDM m40 bins WORSE (11.6 -> "
    "18.8 %, 15 bin pairs; not looked into)",
    "c40 and c22 are small differences of the raw moments inside about 10 Mpc/h (the data's median |c40 / m40| at 2-5 Mpc/h: 0.30 for "
    "the densest threshold samples, 0.05 for the sparsest, 0.13 for mass bins of 0.3-0.6 dex, 0.02-0.03 beyond the trained edge), so a "
    "few per cent of error in m40 and m10 m30 is 15-70 % in c40 there, and the served c40 is NOT POSITIVE in 1.8 % (LCDM) to 2.8 % (F6) "
    "of the cells of the threshold samples at the fiducials (18 % of the sparsest class's cells at 2-5 Mpc/h), although the true c40 "
    "is positive everywhere: READ m40, m22, m04 (ACCURACY: central_moments)",
    "c40 and c22 mix two corrections of the shared phases below 20 Mpc/h (SEED_CORRECTION)",
    "two equally valid fits of m40 differ by up to about 1 % in single cells (ACCURACY: repeatability)",
    "no smoothing; the minimum-separation mask is kept: no value inside it",
    "errors shared by all training cosmologies (the same five seeds, one correction) are seen by neither test")
REVIEW = ("independent review of 2026-11-28 (four reviewers; record README, 'Independent review, 2026-11-28'): no coding error found, "
          "haloemu equal to ptbackbone bit for bit, corrections made to the texts, the marks and the continuation (the edge rule, carried "
          "into haloemu on 2026-11-29). The carry-over of the edge rule itself was checked by the session that made it (ptbackbone "
          "reproduced bit for bit), not by a second reviewer")
TRAINING = {"LCDM": "ptbackbone scripts/vel_m4_emulate.py --real --loo none (halocat vel59-raw-ratio-v3) on a login node (2026-11-28, 23 s; the "
                    "file's summary.json records the script checksums and the release file's sha256); leave-one-out Slurm 12454062",
            "fRn1": "ptbackbone scripts/vel_m4_emulate_fR.py --real --loo none on a login node (2026-11-28; summary_fRn1.json); leave-one-out "
                    "Slurm 12454296"}
RangeError = V.RangeError


def _m4_object(npz: bytes, m10):
    """ptbackbone's ``M4`` built from the trained file's bytes and the given m10 predictor (``M4.__init__`` with ``np.load(path)``
    reading the stored bytes and no ``VelThr``)"""
    z = np.load(io.BytesIO(npz))
    P = object.__new__(M4P.M4)
    P.dry_run, P.release = bool(z["dry_run"]), str(z["release"])
    if P.dry_run:
        raise ValueError("the stored file is a dry run on uncorrected data, not an emulator to serve")
    P.r, P.pi, P.pj, P.rows = z["r"], z["pi"], z["pj"], z["pair_rows"]
    P.block_names = [str(b) for b in z["blocks"]]
    P.blocks = {}
    for k in M4P.TARGETS:
        P.blocks[k] = {}
        for b in P.block_names:
            em, cells = WeightEmulator.from_arrays(z, pre=f"{k}_{b}_"), z[f"{k}_{b}_cells"]
            em.shape = (int(cells.sum()), 1)
            P.blocks[k][b] = (em, cells, tuple(int(x) for x in z[f"{k}_{b}_shape"]))
    P.m10, P._lower = m10, None
    return P


class _M4Bytes(ML4.M4Levels):
    """ptbackbone's ``M4Levels`` built from the trained files stored with the released emulator instead of paths, and from the
    released m10 emulator instead of ``VelThr``. ``predict``, ``predict_levels`` and everything they call are ptbackbone's,
    unchanged; only the construction differs (``M4.__init__``, ``M4fR.__init__`` and ``M4Levels.__init__`` on stored bytes)."""

    def __init__(self, gravity: str, npz_lcdm: bytes, npz_fr: bytes = None, m10=None, m10_lcdm=None):
        if gravity not in GRAVITIES:
            raise ValueError(f"gravity is 'LCDM' or 'fRn1', got {gravity!r}")
        self.gravity, self.version = gravity, "v2-grid59"
        L = _m4_object(npz_lcdm, m10 if gravity == "LCDM" else m10_lcdm)    # (fRn1: the LCDM part needs the twin's bias only)
        if gravity == "LCDM":
            self.P, self.m10_norm = L, None
        else:
            zf = np.load(io.BytesIO(npz_fr))
            F = object.__new__(M4P.M4fR)
            F.version, F.lcdm = self.version, L
            F.r, F.pi, F.pj, F.rows, F.release = L.r, L.pi, L.pj, L.rows, L.release
            assert np.allclose(zf["r"], F.r) and np.array_equal(zf["pair_rows"], F.rows), "the f(R) file was built on another grid"
            assert str(zf["norm"]) == "lcdm" and str(zf["gravity"]) == "fRn1" and str(zf["release"]) == F.release
            F.block_names = [str(b) for b in zf["blocks"]]
            F.diff = {}
            for k in M4P.TARGETS:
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


def _check_npz(npz: bytes, gravity: str):
    d = np.load(io.BytesIO(npz))
    need = {"r", "pi", "pj", "pair_rows", "blocks", "release", "models"} | {f"{k}_{b}_cells" for k in M4P.TARGETS for b in ("A", "B")}
    missing = sorted(need - set(d.files))
    if missing:
        raise ValueError(f"the trained file lacks {missing}")
    if gravity == "fRn1" and (str(d["norm"]) != "lcdm" or str(d["gravity"]) != "fRn1"):
        raise ValueError("the fRn1 trained file is not a difference to LCDM divided by the LCDM twin's bias")
    if gravity == "LCDM" and ("norm" in d.files or bool(d["dry_run"])):
        raise ValueError("the LCDM trained file carries an f(R) normalisation or is a dry run")
    if [str(b) for b in d["blocks"]] != ["A", "B"] or int(np.asarray(d["pi"]).size) != 406:
        raise ValueError("not the served form: two tables per moment, all 28 samples")
    return {"n_pairs": int(np.asarray(d["pi"]).size), "n_shells": int(np.asarray(d["r"]).size), "models": [int(m) for m in d["models"]],
            "release": str(d["release"])}


class VelNbarPTM40M22M04Emulator(VT.VelNbarPTM30M12Emulator):
    """``vel_nbar_pt_m40_m22_m04``: the three fourth-moment targets of the 406 density-threshold pairs on the 59 grid59 shells (one
    gravity), holding ptbackbone's trained file (bytes; the fRn1 entry reads the LCDM entry's file at prediction time). ``predict``
    returns ptbackbone's ``M4`` / ``M4fR`` / ``M4Levels`` dictionary (m40, m22, m04, every mark) with the lower moments of
    ``vel_nbar_pt_m30_m12`` at the same call, the rebuilt c40, c22, c04, and the keys of the other velocity labels; see the module
    text. The six labels ``vel_nbar_pt_m40``, ``_m22``, ``_m04``, ``_c40``, ``_c22``, ``_c04`` read it. Persistence, grids and the
    registry handle are those of the third-moment class it extends."""

    LABEL = LABEL

    def __init__(self, *, gravity: str, meta: dict, npz: bytes, lcdm_npz_sha256: str = None):
        if gravity not in GRAVITIES:
            raise ValueError(f"gravity must be one of {GRAVITIES}, got {gravity!r}")
        self.gravity = str(gravity)
        self.meta = dict(meta)
        self.theta_keys = THETA_KEYS[self.gravity]
        self.npz = bytes(npz)
        self.npz_sha256 = hashlib.sha256(self.npz).hexdigest()
        self.npz_record = _check_npz(self.npz, self.gravity)
        if (self.gravity == "fRn1") != (lcdm_npz_sha256 is not None):
            raise ValueError("the fRn1 entry names the sha256 of the LCDM file it reads; the LCDM entry names none")
        self.lcdm_npz_sha256 = lcdm_npz_sha256
        self._init_transient()

    # ---- inputs read at prediction time
    def lcdm_npz(self) -> bytes:
        if self.gravity == "LCDM":
            return self.npz
        lcdm = VS2._registry_of(self).load(LABEL, "LCDM", self.redshift)
        if lcdm.npz_sha256 != self.lcdm_npz_sha256 or hashlib.sha256(lcdm.npz).hexdigest() != self.lcdm_npz_sha256:
            raise RuntimeError(f"{LABEL}/LCDM does not hold the LCDM file this fRn1 entry was released with ({self.lcdm_npz_sha256[:12]})")
        return lcdm.npz

    def third(self):
        """The released ``vel_nbar_pt_m30_m12`` of this gravity (m30, m12 and, through it, m10, m20, m02 of the same pairs)."""
        return VS2._registry_of(self).load(THIRD_LABEL, self.gravity, self.redshift)

    def predictor(self) -> _M4Bytes:
        """ptbackbone's ``M4Levels`` on the stored files and the released m10 emulator (built once per loaded emulator)."""
        with self._lock:
            if self._obj is None:
                if hashlib.sha256(self.npz).hexdigest() != self.npz_sha256:
                    raise RuntimeError("the stored trained file does not match its recorded sha256")
                self._activate_tables()
                m10 = VS2._M10Proxy(self.m10_emulator().predictor(True))
                twin = VS2._TwinBias(self.m10_emulator("LCDM").predictor(True)) if self.gravity == "fRn1" else None
                self._obj = _M4Bytes(self.gravity, self.lcdm_npz(), self.npz if self.gravity == "fRn1" else None, m10=m10, m10_lcdm=twin)
            return self._obj

    # ---- the call
    @staticmethod
    def _refuse_keywords(tables, linear_pk, twin_linear_pk, far_line, return_var):
        if return_var:
            raise NotImplementedError("the fourth-moment emulators serve no predictive variance (return_var=True); the accuracy is in "
                                      "validity['accuracy']")
        if far_line is not None:
            raise ValueError("far_line is a keyword of vel_nbar_pt_m10; the fourth-moment emulators take the lower moments as served")
        if linear_pk is not None or twin_linear_pk is not None:
            raise ValueError("linear_pk is not served by the fourth-moment emulators: " + TABLES_NOTE)
        if TE.table_source(tables) != "emulated":
            raise ValueError(f"tables={tables!r} is not served by the fourth-moment emulators: " + TABLES_NOTE)

    def _raw(self, th, lgn):
        """ptbackbone's dictionary at theta (and the samples) with the lower moments of vel_nbar_pt_m30_m12 and c40, c22, c04 added;
        kept in memory for the last few calls (shared by the six labels)."""
        key = (th.tobytes(), None if lgn is None else lgn.tobytes())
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
                o = P.predict_levels(th, lgn)
                o.pop("scheme", None)
                if not o.pop("edge_rule"):                                      # the served form: with the edge rule (2026-11-29)
                    raise RuntimeError("the continuation was called without its edge rule")
                has = ~np.asarray(o["inside_r_min"], bool)                      # edge_shell as M4.predict defines it (haloemu: added)
                edge, k0 = np.zeros(has.shape, bool), np.argmax(has, axis=1)
                sel = has.any(1) & (k0 > 0)
                edge[np.flatnonzero(sel), k0[sel]] = True
                o["edge_shell"] = edge
            o = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in o.items()}
            # the lower moments of the same pairs, as served, and the central fourth moments (haloemu: added)
            t = self.third()._raw(th, lgn)
            if not (np.array_equal(t["pair_i"], o["pair_i"]) and np.array_equal(t["pair_j"], o["pair_j"])):
                raise RuntimeError("vel_nbar_pt_m30_m12 returned other pairs than the fourth-moment call")
            if not np.array_equal(np.asarray(t["inside_r_min"], bool), np.asarray(o["inside_r_min"], bool)):
                raise RuntimeError("the minimum-separation mask of the third-moment call is not that of the fourth-moment call")
            m10, m20, m02, m30, m12 = (np.asarray(t[k], float) for k in ("m10", "m20", "m02", "m30", "m12"))
            if "m10" in o and not np.array_equal(m10, np.asarray(o["m10"], float), equal_nan=True):   # (M4Levels returns m10; M4 does not)
                raise RuntimeError("m10 of the third-moment call is not the m10 of the fourth-moment call")
            with np.errstate(invalid="ignore"):
                o["c40"] = o["m40"] - 4.0 * m10 * m30 + 6.0 * m10 ** 2 * m20 - 3.0 * m10 ** 4
                o["c22"] = o["m22"] - 2.0 * m10 * m12 + m10 ** 2 * m02
                o["c04"] = np.array(o["m04"], copy=True)
                has = ~np.asarray(o["inside_r_min"], bool)
                lower = np.isfinite(m10) & np.isfinite(m20) & np.isfinite(m02) & np.isfinite(m30) & np.isfinite(m12)
                o.update({"m10": m10.copy(), "m20": m20.copy(), "m02": m02.copy(), "m30": m30.copy(), "m12": m12.copy(),
                          "lower_no_value": has & np.isfinite(o["m40"]) & ~lower,
                          "c40_not_positive": np.isfinite(o["c40"]) & ~(o["c40"] > 0), "c22_not_positive": np.isfinite(o["c22"]) & ~(o["c22"] > 0)})
            for mine, theirs in (("second_no_value", "second_no_value"), ("third_continued_inward", "continued_inward"),
                                 ("third_on_fixed_shells", "on_fixed_shells"), ("m10_no_value", "m10_no_value"), ("m10_clipped", "m10_clipped"),
                                 ("second_held", "second_held"), ("second_clipped", "second_clipped"), ("third_held", "held"),
                                 ("third_clipped", "clipped")):
                o[mine] = np.asarray(t[theirs], bool).copy()
            for name in M4P.FLAGS:
                o[name] = np.any([np.asarray(o[f"{k}_{name}"], bool) for k in M4P.TARGETS], axis=0)
            for v in o.values():
                if isinstance(v, np.ndarray):
                    v.setflags(write=False)
            self._results[key] = o
            while len(self._results) > _CACHE_SIZE:
                self._results.popitem(last=False)
            return o

    def _validity(self, o, moment, label, lgn):
        n_new = int(np.asarray(o["extrapolated"]).sum())
        beyond = int(np.asarray(o["beyond_validated"]).sum())
        val = {"version": self.version, "label": label, "moment": moment, "definition": DEFINITION.get(moment), "units": UNITS.get(moment),
               "gravity": self.gravity, "kind": "pt_threshold_velocity_fourth_moments", "method": METHOD,
               "fitted": "nothing in haloemu; in ptbackbone the emulators of ln(m40 / bbar^4), ln(m22 / bbar^4), ln(m04 / bbar^4) (fRn1: of "
                         "their difference to LCDM)",
               "imported": "the mask and r_infall (vel_nbar_pt_m10), the bias (b_nbar_pt's files), m10, m20, m02, m30, m12 for c40 and c22 "
                           "(vel_nbar_pt_m30_m12, which reads vel_nbar_pt_msum_mdif), the theory tables (tabemu_pt)",
               "training_set": "models 1-64, 69-72 (68 cosmologies, 5 boxes each)", "training_models": self.training_models,
               "n_train": len(self.training_models), "training_run": TRAINING[self.gravity], "held_out": "none",
               "seed_correction": SEED_CORRECTION, "tables": TABLES_NOTE,
               "lg_nbar_window": [float(np.min(self.lg_nbar)), float(np.max(self.lg_nbar))],
               "lg_nbar_extrapolation_floor": LGN_EXTRAP_MIN, "lg_nbar_validated_floor": LGN_EXTRAP_VALIDATED,
               "r_window_Mpc_h": [float(self.r_edges[0]), float(self.r_edges[-1])], "r_shells": int(self.r.size),
               "accuracy": ACCURACY[self.gravity] if self.gravity == "LCDM" else {"LCDM_part": ACCURACY["LCDM"], **ACCURACY["fRn1"]},
               "continuation": dict(CONTINUATION, used=bool(n_new), n_new_samples=n_new, n_samples_beyond_validated=beyond),
               "masks": MASKS, "n_cells": {k: int(np.asarray(o[k], bool).sum()) for k in MASK_KEYS if k in o},
               "limits": list(LIMITS), "review": REVIEW,
               "inputs": {"m10": M10_LABEL, "second_moments": SECOND_LABEL, "third_moments": THIRD_LABEL,
                          "bias": "b_nbar_pt's files (through vel_nbar_pt_m10)", "tables": "tabemu_pt",
                          "trained_file_sha256": self.npz_sha256, "lcdm_trained_file_sha256": self.lcdm_npz_sha256},
               "ptbackbone_commit": PTBACKBONE_COMMIT, "ptbackbone_branch": PTBACKBONE_BRANCH,
               "ptbackbone_call": ("M4.predict" if self.gravity == "LCDM" else "M4fR.predict") if lgn is None else "M4Levels.predict_levels",
               "theta_window": {"lo": self.theta_lo.tolist(), "hi": self.theta_hi.tolist(), "keys": list(self.theta_keys)}}
        if moment in ("c40", "c22"):
            val["caution"] = (f"{moment} is rebuilt from moments of four orders trained on two corrections of the shared phases; for narrow samples "
                              "it is a small difference inside about 5 Mpc/h and is not forced to be positive (`{moment}_not_positive`); no "
                              "value where `lower_no_value`").replace("{moment}", moment)
        return val

    def predict(self, theta, *, lg_nbar=None, pairs=None, extrapolate=None, tables="emulated", seed_debias=None, return_var=False,
                threads=1, far_line=None, linear_pk=None, twin_linear_pk=None, moment=None, label=None, continuation=None):
        """ptbackbone's ``M4.predict(theta)`` / ``M4fR.predict(theta)`` (no ``lg_nbar``: the 406 pairs of the 28 trained levels) or
        ``M4Levels.predict_levels(theta, lg_nbar)`` (every pair i <= j of the requested samples: trained levels within 0.003 dex, or
        sparser than the trained edge down to lg n = -7.38, TESTED TO -6.031 ONLY), at ONE cosmology. Returns every key of the
        ptbackbone call, the additions of the module text (the lower moments, c40, c22, c04, their marks, the unions of the marks)
        and the keys of the other velocity labels (``moment``, ``cube``, ``r_edges``, ``pair_keys``, ``levels``, ``b1E``, ``units``,
        ``definition``, ``validity``, ...). ``pairs``, ``extrapolate`` as there. ONLY ``tables="emulated"``.
        ``continuation``: None or "measured" (the default since 2026-12-08, :mod:`.continuation_measured`): m20 of the pairs
        with a sample beyond the trained edge is the one of ``vel_nbar_pt_msum_mdif`` with that keyword, and c40 is rebuilt
        with it; the other moments about zero, c22 and c04 are not changed. "rule": ptbackbone's continuation throughout, as
        served until then."""
        rule = VS2.CM.check(continuation)
        self._refuse_keywords(tables, linear_pk, twin_linear_pk, far_line, return_var)
        th = np.array(self._theta(theta), dtype=np.float64)
        self.m10_emulator()._refuse_outside(th)
        lgn = None
        if lg_nbar is not None:
            lgn = np.array(lg_nbar, dtype=np.float64)
            if lgn.ndim != 1 or lgn.size == 0 or not np.all(np.isfinite(lgn)):
                raise ValueError("lg_nbar is a non-empty list of finite number densities (log10 of n in (h/Mpc)^3), or unset for the 406 "
                                 f"pairs of the 28 trained levels; got shape {lgn.shape}")
            new = lgn < float(np.min(self.lg_nbar)) - LEVEL_SNAP_DEX
            if new.any() and extrapolate is not None and not extrapolate:
                raise RangeError(f"lg n {lgn[new].tolist()} sparser than the sparsest trained level {np.min(self.lg_nbar):.3f} and "
                                 "extrapolate=False: leave extrapolate unset (or True) for the continuation")
        o = self._raw(th, lgn)
        out = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in o.items()}
        lg_s = np.asarray(out["lg_nbar"], float)
        n = lg_s.size
        measured = rule == "measured" and lgn is not None and bool(np.any(np.asarray(out["extrapolated"], bool)))
        if measured:                                                    # on every pair, before a selection: the marks are counted on these
            t = self.third().predict(th, lg_nbar=lgn, extrapolate=extrapolate, continuation="measured")
            if not (np.array_equal(t["pair_i"], out["pair_i"]) and np.array_equal(t["pair_j"], out["pair_j"])):
                raise RuntimeError("vel_nbar_pt_m30_m12 returned other pairs than the fourth-moment call")
            m10, m20, m30 = np.asarray(out["m10"], float), np.asarray(t["m20"], float), np.asarray(out["m30"], float)
            with np.errstate(invalid="ignore"):
                out["c40"] = np.asarray(out["m40"], float) - 4.0 * m10 * m30 + 6.0 * m10**2 * m20 - 3.0 * m10**4
            out["m20"] = m20.copy()
            out["c40_not_positive"] = np.isfinite(out["c40"]) & ~(out["c40"] > 0)
            if "c20_not_positive" in out:
                out["c20_not_positive"] = np.asarray(t["c20_not_positive"], bool).copy()
            o = dict(out)
        if pairs is not None:
            sel, qi, qj = V._VelocityPTEmulator._select_pairs(pairs, out["pair_i"], out["pair_j"], n)
            for k in PAIR_KEYS:
                if k in out and out[k] is not None:
                    out[k] = np.asarray(out[k])[sel]
            out["pair_i"], out["pair_j"] = qi, qj
        pi, pj = np.asarray(out["pair_i"], int), np.asarray(out["pair_j"], int)
        out["continuation"] = rule
        out.update({"moment": moment, "r_edges": np.asarray(self.r_edges, float).copy(), "pair_keys": [(int(a), int(b)) for a, b in zip(pi, pj)],
                    "levels": self.m10_emulator()._match_levels(lg_s), "b1E": np.asarray(out["b1"], float).copy(),
                    "units": UNITS.get(moment, UNITS["m40"]), "definition": DEFINITION.get(moment),
                    "validity": self._validity(o, moment, label or LABEL, lgn), "theta": th, "theta_keys": tuple(self.theta_keys),
                    "gravity": self.gravity, "redshift": float(self.redshift), "route": "pt_threshold_velocity_fourth_moments",
                    "kind": "bin averages", "r_convention": "bin (r^2-weighted averages over halocat's 59 grid59 shells; r = the shell centres "
                                                            "of the training data)"})
        if measured:
            out["validity"]["continuation"] = VS2.measured_validity(out["validity"].get("continuation", {}))
        if moment is not None:
            M = np.asarray(out[moment], float)
            cube = np.full((n, n, M.shape[1]), np.nan)
            cube[pi, pj] = M
            cube[pj, pi] = M
            out["cube"] = cube
        return out

    def predict_cov(self, theta, *, seed_debias=None):
        raise NotImplementedError("the fourth-moment emulators serve no covariance")


class _FourthMomentEmulator(VS2._SecondMomentEmulator):
    """``vel_nbar_pt_m40`` / ``_m22`` / ``_m04`` / ``_c40`` / ``_c22`` / ``_c04`` (one gravity): a small released object that reads
    ``vel_nbar_pt_m40_m22_m04`` at prediction time and returns its dictionary with the label's moment under its name and its
    ``cube`` [n, n, 59]."""

    def source(self) -> VelNbarPTM40M22M04Emulator:
        """The released ``vel_nbar_pt_m40_m22_m04`` of this gravity (the trained files)."""
        return VS2._registry_of(self).load(LABEL, self.gravity, self.redshift)

    @property
    def version(self):
        return str(self.meta.get("version") or VERSION)

    def predict_cov(self, theta, *, seed_debias=None):
        raise NotImplementedError("the fourth-moment emulators serve no covariance")


def _moment_class(m):
    return type(f"VelNbarPT{m.upper()}Emulator", (_FourthMomentEmulator,),
                {"MOMENT": m, "LABEL": LABELS[m], "__module__": __name__,
                 "__doc__": f"``{LABELS[m]}`` (since 2026-11-28): {DEFINITION[m]} [(km/s)^4] of the 406 density-threshold pairs on the 59 grid59 shells."})


VelNbarPTM40Emulator, VelNbarPTM22Emulator, VelNbarPTM04Emulator = (_moment_class(m) for m in ("m40", "m22", "m04"))
VelNbarPTC40Emulator, VelNbarPTC22Emulator, VelNbarPTC04Emulator = (_moment_class(m) for m in ("c40", "c22", "c04"))
EMULATOR_CLASSES = {"m40": VelNbarPTM40Emulator, "m22": VelNbarPTM22Emulator, "m04": VelNbarPTM04Emulator, "c40": VelNbarPTC40Emulator,
                    "c22": VelNbarPTC22Emulator, "c04": VelNbarPTC04Emulator}

__all__ = ["VelNbarPTM40M22M04Emulator", "VelNbarPTM40Emulator", "VelNbarPTM22Emulator", "VelNbarPTM04Emulator", "VelNbarPTC40Emulator",
           "VelNbarPTC22Emulator", "VelNbarPTC04Emulator", "EMULATOR_CLASSES", "LABEL", "LABELS", "MOMENTS", "THIRD_LABEL", "SECOND_LABEL",
           "M10_LABEL", "VERSION", "PTBACKBONE_COMMIT", "LGN_EXTRAP_MIN", "LGN_EXTRAP_VALIDATED", "UNITS", "DEFINITION", "PAIR_KEYS",
           "SAMPLE_KEYS", "MASK_KEYS", "SEED_CORRECTION", "TABLES_NOTE", "METHOD", "ACCURACY", "CONTINUATION", "MASKS", "LIMITS", "REVIEW",
           "TRAINING", "RangeError"]
