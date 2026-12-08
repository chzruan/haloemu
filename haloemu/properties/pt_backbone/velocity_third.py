"""The third moments of the pairwise velocity of density-threshold halo samples on halocat's 59 grid59 shells (LCDM and fRn1,
z = 0.25): ``vel_nbar_pt_m30_m12`` (the trained files, held once), ``vel_nbar_pt_m30``, ``vel_nbar_pt_m12``, ``vel_nbar_pt_c30``,
``vel_nbar_pt_c12``. USER 2026-11-28: "transplant the new emulators to haloemu"; record
``analysis/pt_velocity_third_grid59_release_20261128_v1/``. The pattern is that of the second moments (:mod:`.velocity_second`).
SERVED since the update of the same day (USER: "also update the third-moment files served by haloemu"): ptbackbone's files v2-grid59,
retrained on halocat's release vel59-raw-ratio-v3 (the fiducial ratio to the power w(r): uncorrected inside 5 Mpc/h, the full ratio
beyond 20 Mpc/h, faded in between); record ``analysis/pt_velocity_third_grid59_release_v3_20261128_v1/``. Names, interface and the
call path are unchanged; the first files (v1-grid59, the full ratio at every separation) are in git history only.

Written for haloemu: the thin layer between haloemu's released emulators and the copied ptbackbone call path (:mod:`.velthr_m3`,
class ``M3``; :mod:`.velthr_m3_levels`, class ``M3Levels``). The algorithm is ptbackbone's; nothing is trained or fitted here.

What is emulated (ptbackbone, v2-grid59, branch velthr-m4-20261128 at 9430c94)
----------------------------------------------------------------------------
For the 406 pairs of the 28 density-threshold samples on the 59 grid59 shells, the two targets y30 = ln(-m30 / bbar^3) and
y12 = ln(-m12 / bbar^3): m30 = <v_r^3>, m12 = <v_r v_t^2> (one transverse component), moments about zero, both negative; bbar the
mean linear bias of the two samples. Layout of the second moments (nodes in x = r / r_infall inside, fixed shells outside,
hand-over 10-43 Mpc/h), with the joined-neighbour fill of the training tables and no smoothing. fRn1: the LCDM emulators at
theta[:4] plus an emulated difference, both gravities divided by the LCDM twin's bbar^3. Every cell outside the minimum separation
has a value; three kinds are served by an extension and marked (``<moment>_on_fixed_shells``, ``<moment>_continued_inward``,
``<moment>_bridged``; :mod:`.velthr_m3`).

What haloemu adds (not ptbackbone's)
------------------------------------
The central moments, from the SERVED lower moments of the same call of ``vel_nbar_pt_msum_mdif`` (m10 is ``vel_nbar_pt_m10``'s):

    c30 = m30 - 3 m10 c20 - m10^3,   c12 = m12 - m10 c02,   with  c20 = m20 - m10^2,  c02 = m02

taken as they come (m20 - m10^2 and m02 also where vel_nbar_pt_c20 / _c02 blank a value that is not positive: marked
``c20_not_positive`` / ``c02_not_positive``, so no cell is lost for that reason). c30 and c12 have NO value where the second
moments have none (``second_no_value``: a dense pair without an infall minimum below 10 Mpc/h, which the second-moment emulators
do not serve and the third-moment ones do) or m10 has none. They are small differences of the raw moments inside a few Mpc/h:
read m30 and m12 first. NB the served m10, c20 and c02 were trained on an older correction of the shared phases (applied from about
2 Mpc/h outwards) than m30 and m12 (none inside 5 Mpc/h, full beyond 20): below 20 Mpc/h c30 and c12 mix two corrections. Also added: ``edge_shell`` for the call with ``lg_nbar``, and the unions ``continued_inward``,
``on_fixed_shells``, ``bridged`` of the two moments' marks.

``predict(theta)`` is ``M3.predict`` (the 406 trained pairs); ``predict(theta, lg_nbar=[...])`` is ``M3Levels.predict_levels``
(every pair of the requested samples: trained levels within 0.003 dex or sparser than the trained edge, down to lg n = -7.38;
TESTED TO lg n = -6.031 ONLY). ONLY ``tables="emulated"``, as the second moments. Units: r in Mpc/h, third moments in (km/s)^3.
"""
from __future__ import annotations

import hashlib
import io

import numpy as np

from haloemu.core.artifact import ArtifactIO  # noqa: F401  (the base of the classes reused below)

from . import tabemu as TE
from . import velocity as V
from . import velocity_second as VS2
from . import velthr_m3 as M3P
from . import velthr_m3_levels as ML

REDSHIFT = 0.25
GRAVITIES = ("LCDM", "fRn1")
LABEL = "vel_nbar_pt_m30_m12"
LABELS = {"m30": "vel_nbar_pt_m30", "m12": "vel_nbar_pt_m12", "c30": "vel_nbar_pt_c30", "c12": "vel_nbar_pt_c12"}
SECOND_LABEL = VS2.LABEL
M10_LABEL = VS2.M10_LABEL
VERSION = "velthr-m3-v2-grid59"
PREVIOUS_VERSION = "velthr-m3-v1-grid59"      # the first release of 2026-11-28 (git history only)
PTBACKBONE_COMMIT = "9430c94"
PTBACKBONE_BRANCH = "velthr-m4-20261128"
THETA_KEYS = V.THETA_KEYS
LGN_EXTRAP_MIN = float(ML.LGN_EXTRAP_MIN)                  # -7.38
LGN_EXTRAP_VALIDATED = float(ML.LGN_EXTRAP_VALIDATED)      # -6.031
LEVEL_SNAP_DEX = V.LEVEL_SNAP_DEX
LAYOUT_KEYS = M3P.LAYOUT_KEYS
_CACHE_SIZE = 8

UNITS = {"m30": "(km/s)^3", "m12": "(km/s)^3", "c30": "(km/s)^3", "c12": "(km/s)^3", "m20": "(km/s)^2", "m02": "(km/s)^2", "m10": "km/s"}
DEFINITION = {
    "m30": "the third moment of the radial pairwise velocity about zero, <v_r^3> (emulated; negative)",
    "m12": "<v_r v_t^2>, v_t one transverse component of the pairwise velocity, about zero (emulated; negative)",
    "c30": "the central third moment of the radial pairwise velocity, <(v_r - <v_r>)^3> = m30 - 3 m10 c20 - m10^3, rebuilt from the emulated "
           "m30 and the served m10 and second moments",
    "c12": "<(v_r - <v_r>) v_t^2> = m12 - m10 c02, rebuilt from the emulated m12 and the served m10 and second moments",
}
MARKS3 = tuple(f"{k}_{n}" for k in M3P.TARGETS for n in ("on_fixed_shells", "inward_fixed_shells", "continued_inward", "bridged"))
#: the arrays of a result whose first axis runs over the pairs, and those whose first axis runs over the samples
PAIR_KEYS = ("m30", "m12", "c30", "c12", "m20", "m02", "m10", "ln_m30_b3", "ln_m12_b3", "bbar", "r_infall", "pair_i", "pair_j", "pair_rows",
             "inside_r_min", "not_covered", "no_infall_minimum", "edge_shell", "continued_inward", "on_fixed_shells", "bridged", *MARKS3,
             "second_no_value", "second_continued_inward", "c20_not_positive", "c02_not_positive", "m10_no_value", "pair_extrapolated",
             "clipped", "held", "m10_held", "m10_clipped", "second_held", "second_clipped")
SAMPLE_KEYS = ("b1", "b1_norm", "lg_nbar", "extrapolated", "clipped_level", "beyond_validated")
MASK_KEYS = ("inside_r_min", "not_covered", "no_infall_minimum", "edge_shell", "continued_inward", "on_fixed_shells", "bridged",
             "second_no_value", "second_continued_inward", "c20_not_positive", "c02_not_positive", "m10_no_value", "clipped", "held",
             "m10_held", "m10_clipped", "second_held", "second_clipped")

TABLES = "<data_root>/velthr/m3/v2-grid59"
TABLES_FIRST = "<data_root>/velthr/m3/v1-grid59"
SEED_CORRECTION = ("halocat's velocity seed-correction release vel59-raw-ratio-v3 on the pooled five-box means of the 68 training cosmologies "
                   "(models 1-64 and 69-72) on the grid59 shells: the RAW moments m30 and m12, each times its own fixed ratio of the LCDM "
                   "fiducial (boxes 6-100 over 1-5) to the power w(r): w = 0 inside 5 Mpc/h (uncorrected five-box means), w = 1 beyond "
                   "20 Mpc/h (the full ratio), faded in between (w = s^3 (10 - 15 s + 6 s^2), s = ln(r / 5) / ln 4). Adopted by the user on "
                   "2026-11-28 after a test: inside about 5 Mpc/h the ratio of one fiducial is itself noisy and made the emulators worse. "
                   "Minimum-separation mask kept; no correction at prediction time; seed_debias inert; compare with realisations 6-100 of the "
                   "fiducial suites, never boxes 1-5. NB c30 and c12 are built with the served m10, c20 and c02 (vel_nbar_pt_m10, "
                   "vel_nbar_pt_msum_mdif), which were trained on an older correction (release vel59-ratio-v1: central moments, the full "
                   "ratio applied from about 2 Mpc/h outwards): below 20 Mpc/h c30 and c12 mix two corrections")
TABLES_NOTE = VS2.TABLES_NOTE.replace("second-moment", "third-moment").replace("MsumMdif", "M3")
METHOD = ("the user's design (2026-11-27/28): targets ln(-m30 / bbar^3) and ln(-m12 / bbar^3) (moments about zero; bbar the mean b1 of the two "
          "samples, thr-v2.3) on x = r / r_infall inside and on the fixed shells outside (the second-moment v3 layout and settings: nodes "
          "0.05 dex apart, core block, hand-over 10-43 Mpc/h, 25 dense pairs on fixed shells), r_infall read off the served m10 emulator in "
          "training and at call; the training tables completed inwards by the joined-neighbour rule; NO smoothing; the layout fixed with all "
          "68 cosmologies. Coverage: every cell outside the minimum separation has a value (a pair that loses its infall minimum is served "
          "from a block on fixed shells; shells inside the first node of the x grid by a straight line in ln r). fRn1 (2026-11-28): the LCDM "
          "emulators at theta[:4] + an emulated difference of the matched runs, block by block, both divided by the LCDM twin's bbar^3; the "
          "difference only where both runs are measured. FITTED in ptbackbone: the LCDM blocks and the difference blocks. IMPORTED: the m10 "
          "emulator (m10, r_infall, the minimum-separation mask), the bias emulator thr-v2.3. ADDED IN HALOEMU, nothing fitted: c30 and c12 "
          "from the served m10 and second moments")
ACCURACY = {
    "LCDM": {
        "leave_one_out": "63 interior cosmologies, the bias emulator refitted without the left-out cosmology (Slurm 12454059; rms over "
                         "cosmologies, median cell; classes by the sparser sample, dense -> sparse; bands 0.5-2 | 2-5 | 5-10 | 10-43 | 43-130 | "
                         "130-153 Mpc/h), per cent: m30 2.9/5.6/6.1/10 | 1.1/1.7/2.2/3.7 | 0.88/1.5/1.8/3.4 | 0.62/0.98/1.0/1.9 | 1.6/1.2/1.2/1.5 | "
                         "2.5/1.7/1.5/1.9; m12 4.0/6.7/8.4/16 | 1.4/1.8/2.7/5.2 | 0.87/1.3/1.7/3.3 | 0.59/0.77/0.85/1.6 | 1.2/1.1/1.0/1.4 | "
                         "2.0/1.4/1.4/2.0. 90th percentile over cells, m30: 13/52/22/20 | 1.7/2.6/3.5/8.3 | 1.5/1.9/3.5/7.9 | 0.99/1.3/2.0/5.0. "
                         "No measured cell without a prediction (0 of 1,377,973). Against the first files (v1-grid59, the full ratio at every "
                         "separation: m30 2.8/5.5/7.6/17 | 1.1/1.8/2.6/4.3 | 0.89/1.6/1.9/3.5 | 0.62/1.1/1.0/1.9; m12 4.0/7.9/12/23 | "
                         "1.4/1.9/3.1/6.1 | 0.86/1.4/1.9/4.2 | 0.59/0.78/0.86/1.7): better inside 10 Mpc/h for the three sparser classes, most "
                         "inside 2 Mpc/h; unchanged for the densest class and beyond 10 Mpc/h",
        "by_shell_order": "leave-one-out, first shell of a pair outside its minimum separation, median |error|: m30 9.5/20/11/11 %, m12 "
                          "13/25/17/17 % (first files 9.6/29/20/34 and 13/44/30/34; rms far larger: single cells near a sign change); second "
                          "shell m30 4.6/6.5/4.7/6.0 %, m12 7.3/8.7/7.1/8.8 % (first files 5.0/8.7/8.2/14 and 7.6/13/14/17). At the LCDM fiducial "
                          "the first shell is off by 18/16/11/6.8 % (m30) and 3.4/15/4.0/9.0 % (m12): one cell per pair, noisy",
        "marked_cells": "leave-one-out: pairs served on fixed shells (1045 cells) median 5-7 %; cells continued inwards by a straight line "
                        "(1171 cells) median 38/50/29 % (m30), 41/55/77 % (m12) per class: ROUGH (first files 47/53/175 and 74/76/89). Over "
                        "the 68 training cosmologies 1343 such cells, all at Omega_m <= 0.23 (the first one to four shells of a pair), "
                        "median 25/29/51 % (m30), 43/41/38 % (m12)",
        "fiducial": "LCDM fiducial, boxes 6-100, median |emulator / data - 1|, classes by the sparser sample (dense -> sparse), bands 0.5-2 | "
                    "2-5 | 5-10 | 10-43 | 43-130 | 130-153 Mpc/h, per cent: m30 0.97/1.1/1.7/3.2 | 0.29/0.37/0.76/1.4 | 0.74/0.51/0.35/0.86 | "
                    "0.17/0.21/0.55/0.64 | 0.50/0.43/0.58/0.82 | 1.5/0.29/0.49/0.77; m12 0.97/1.2/1.3/2.6 | 0.83/0.78/1.0/2.1 | "
                    "0.91/0.48/0.57/1.6 | 0.15/0.16/0.27/0.59 | 0.34/0.26/0.36/0.77 | 0.33/0.55/0.83/0.92. Against the first files (m30 "
                    "1.1/1.2/1.9/4.7 | 0.55/0.51/0.73/1.3 | 0.36/0.25/0.41/1.1 | 0.17/0.20/0.48/0.65; m12 2.1/2.0/4.2/8.9 | 0.64/0.63/0.90/2.2 "
                    "| 0.19/0.36/0.67/1.7 | 0.12/0.13/0.28/0.61): better inside 2 Mpc/h, the same beyond 43, WORSE at 5-10 Mpc/h for the "
                    "dense classes. These boxes are the reference of the seed correction beyond 20 Mpc/h and partly at 5-20 (the first "
                    "files were corrected onto them at every separation, which flattered their numbers): no significance quoted; inside "
                    "5 Mpc/h the training data are uncorrected, so the comparison there is with independent boxes",
        "sparsest_samples": "trained with and without the six sparsest samples (Slurm 12454060): the three denser classes are unchanged "
                            "within 0.2 points (m30 at 0.5-2 Mpc/h 2.8/5.8/6.1 against 2.9/5.6/6.1 per cent), all 28 stay",
        "source": f"{TABLES}/tables_loo.txt (Slurm 12454059), tables.txt, tables_to21.txt (Slurm 12454060); summary_loo.json"},
    "fRn1": {
        "leave_one_out": "62 interior f(R) cosmologies (five parameters), the LCDM twin and the LCDM bias emulator left out too (Slurm "
                         "12454061; rms over cosmologies, median cell; same classes and bands), per cent: m30 4.1/7.2/9.0/13 | 1.6/2.2/3.0/5.0 | "
                         "1.1/1.7/2.0/3.3 | 0.95/1.3/1.3/2.1 | 1.6/1.3/1.3/1.7 | 2.7/1.9/1.9/2.3; m12 5.9/7.5/11/21 | 1.9/2.2/3.5/6.7 | "
                         "1.0/1.5/1.9/3.6 | 0.85/1.0/1.1/1.9 | 1.3/1.1/1.2/1.7 | 2.1/1.5/1.6/2.3. First shell: m30 14/25/12/12 %, m12 "
                         "15/28/19/19 %. By lg |fR0| of the left-out cosmology (thirds), m30 at 0.5-2 | 2-5 | 5-10 | 10-43 Mpc/h: below -6.00 "
                         "2.8/4.9/5.8/10 | 1.1/1.9/2.1/3.6 | 0.83/1.6/1.8/3.2 | 0.82/0.87/1.1/1.8; -6.00 to -5.09 3.2/4.5/5.8/10 | "
                         "1.3/1.5/2.0/4.1 | 0.94/1.3/2.0/3.4 | 0.84/1.0/1.3/2.1; from -5.09 up 5.0/11/11/15 | 2.2/2.7/4.1/6.4 | "
                         "1.2/2.1/2.2/3.4 | 1.1/1.6/1.4/2.4: the strongest third is the worst. No measured cell without a prediction (0 of "
                         "1,351,436). Against the first files (m30 4.1/8.6/11/20 | 1.6/2.3/3.5/5.6 | 1.1/1.8/2.2/3.8 | 0.95/1.3/1.3/2.4; m12 "
                         "5.9/9.2/14/28 | 1.9/2.3/3.9/7.3 | 1.0/1.6/2.3/4.8 | 0.85/1.1/1.1/2.0): better inside 10 Mpc/h for the three sparser "
                         "classes, unchanged for the densest class and beyond 43 Mpc/h. The f(R) difference tables on r / r_infall were "
                         "refitted (each gravity is read at its own r_infall, so the correction does not cancel in the difference there); "
                         "those on fixed shells are the first files' to rounding",
        "fiducials": "F5 and F6, boxes 6-100, median |emulator / data - 1|, same classes and bands, per cent: F5 m30 1.1/3.1/3.0/4.7 | "
                     "0.52/0.53/0.69/1.5 | 0.93/0.47/0.75/1.0 | 0.24/0.51/0.57/0.69 | 0.51/0.25/0.43/0.82 | 1.6/0.33/0.48/0.64; F5 m12 "
                     "2.5/2.9/2.6/4.7 | 1.3/1.4/1.9/3.1 | 1.4/0.37/1.2/1.4 | 0.27/0.20/0.33/0.65 | 0.35/0.44/0.33/0.83 | "
                     "0.27/0.81/0.82/1.0; F6 m30 1.2/1.1/1.8/3.5 | 0.30/0.34/0.62/1.2 | 0.72/0.41/0.49/0.86 | 0.21/0.33/0.57/0.66 | "
                     "0.24/0.18/0.39/0.63 | 0.77/0.43/0.46/0.49; F6 m12 2.3/1.5/2.0/3.9 | 0.86/0.80/1.2/2.0 | 0.86/0.39/0.64/1.4 | "
                     "0.19/0.18/0.30/0.67 | 0.43/0.23/0.34/0.85 | 0.34/0.67/0.87/1.0. Against the first files: better inside 2 Mpc/h for the "
                     "sparse classes (F5 m12 13 -> 4.7), worse at 2-10 Mpc/h in several classes (F5 m12 0.93/0.86/1.1/2.3 -> 1.3/1.4/1.9/3.1 "
                     "at 2-5 Mpc/h)",
        "what_the_fiducial_test_is": "the F5 / F6 boxes share their seeds with the LCDM fiducial's boxes 6-100, the reference of the seed "
                                     "correction, and the prediction is the LCDM emulator at the fiducial plus the difference: only the "
                                     "emulated difference is tested on its own; NOT the accuracy at a new cosmology",
        "weak_field_end": "at lg |fR0| = -7 and the 68 design points' four parameters the f(R) emulators are 0.3-1.5 % from the LCDM ones beyond "
                          "2 Mpc/h (median |ratio - 1|; f(R) low), 5.0-9.0 % (m30) and 6.6-9.2 % (m12) on the first shell: a fit near the LCDM "
                          "limit sees a spurious f(R) signal of this size. NOT FIXED",
        "source": f"{TABLES}/tables_fRn1.txt, tables_fRn1_loo.txt (Slurm 12454061), summary_fRn1.json, summary_fRn1_loo.json"}}
CONTINUATION = {
    "status": f"samples sparser than the trained edge (lg n < -5.542) are served down to lg n = {LGN_EXTRAP_MIN}: TESTED TO lg n = "
              f"{LGN_EXTRAP_VALIDATED} ONLY, NOT VALIDATED BEYOND (no halo pairs are measured there); `beyond_validated` marks the samples",
    "form": "the second-moment rule carried over (nothing fitted): b1, m10, r_infall and the mask of every pair from the m10 emulator's "
            "continuation; the pair's curve continued in ln b1 of the new sample at a fixed partner, slope over the 8 sparsest trained samples "
            "drawn from the edge curve; inside, ln(-m / bbar^3) at fixed x = r / r_infall; outside, ln(-m) at fixed r; two new samples: the "
            "sum of the two one-sample changes, the edge pair's moment held below 2.12 Mpc/h (`held`); guard at a factor 4.4 of the edge "
            "pair's moment (`clipped`). The constants were chosen on the second moments and not re-tuned. fRn1: the LCDM twin's bias "
            "divides the curves and measures the line",
    "fiducials": "the five measured samples beyond the trained edge (lg n -5.640 ... -6.031), median |continued / data - 1|, bands 2-5 | 5-10 "
                 "| 10-43 | 43-153 Mpc/h, per cent (LCDM / F5 / F6). One new sample: m30 1.7/4.1/2.1 | 1.4/2.3/1.4 | 1.0/1.6/0.95 | "
                 "1.2/1.2/0.95; m12 3.4/4.1/4.0 | 3.1/2.4/2.9 | 1.5/1.8/1.7 | 1.3/1.9/1.6. Two new samples: m30 9.6/16/5.7 | 11/13/7.1 | "
                 "5.0/2.5/4.6 | 4.8/6.0/4.7; m12 17/28/15 | 11/12/13 | 5.0/7.3/6.7 | 4.1/4.0/3.8. Inside 2 Mpc/h 4-51 % (one new sample "
                 "7-14 %). Against the first files: one new sample better at every scale that changed (inside 2 Mpc/h 15-27 -> 7-14 %), "
                 "two new samples mixed and worse at 5-10 Mpc/h (LCDM m30 7.2 -> 11, F5 m30 3.6 -> 13). No cell without a value; the "
                 "guard moved none",
    "pretended_edges": "68 LCDM training cosmologies, pretended edges at levels 22 / 17, median |continued / emulator - 1| beyond 2 Mpc/h: "
                       "1.2-2.5 % (one new sample), 2-7 % (two)",
    "source": f"{TABLES}/massextrap_test_LCDM.txt, massextrap_test_fRn1.txt; ptbackbone scripts/vel_m3_levels.py"}
MASKS = {
    "inside_r_min": "the minimum-separation mask of the requested cosmology, from the m10 emulator: NaN there",
    "edge_shell": "the first shell outside the minimum separation: the largest errors (ACCURACY: by_shell_order)",
    "<moment>_on_fixed_shells / on_fixed_shells": "a pair of the x-grid set whose emulated m10 has no infall minimum inside 6 Mpc/h at this "
                                                  "cosmology (`no_infall_minimum`; dense pairs at low Omega_m): served from a block on fixed "
                                                  "shells below 43 Mpc/h; the switch is a jump of the size of the difference between the two",
    "<moment>_continued_inward / continued_inward": "outside the minimum separation but inside the pair's first emulated shell (x below the "
                                                    "first node of the x grid; Omega_m <= 0.23): the straight line in ln r through the "
                                                    "pair's first two emulated shells. ROUGH: median error 25-51 % (m30), 38-43 % (m12) at the "
                                                    "training cosmologies",
    "<moment>_bridged / bridged": "a shell without a value between two emulated shells: straight line in ln r (never seen set)",
    "not_covered": "outside the minimum separation and a third moment still has no value (expected nowhere)",
    "second_no_value": "haloemu: the second moments (vel_nbar_pt_msum_mdif) have no value in a cell where the third moments have one: c30, "
                       "c12, m20, m02 are NaN there, m30 and m12 are given",
    "second_continued_inward": "haloemu: the second moments of the cell are their own straight-line continuation",
    "c20_not_positive / c02_not_positive": "haloemu: m20 - m10^2 (m02) is not positive there; c30 / c12 use it as it comes",
    "m10_no_value": "the m10 emulator has no value outside the minimum separation: c30 and c12 are NaN",
    "held": "cells of a pair of two new samples below 2.12 Mpc/h that carry the edge pair's third moments",
    "clipped": "cells the guard moved to a factor 4.4 of the edge pair's moment: a bound, not a prediction",
    "m10_held / m10_clipped / second_held / second_clipped": "the same marks of the m10 and second-moment continuations of the same call "
                                                             "(c30 and c12 mix the three)",
    "bbar / b1_norm": "the bias that divides the targets; for fRn1 the LCDM twin's, NOT b1's",
}
LIMITS = (
    "the first shells of a pair outside its minimum separation: leave-one-out median errors of 10-25 % on the first (f(R) 12-28 %), "
    "5-9 % on the second (the first files: 10-45 % and 5-17 %)",
    "the 1343 straight-line cells at Omega_m <= 0.23 (`continued_inward`): median error 25-51 % (m30), 38-43 % (m12) at the training "
    "cosmologies, 29-50 % and 41-77 % in the leave-one-out",
    "c30 and c12 are small differences of the raw moments inside about 3 Mpc/h (for mass bins |c30 / m30| is 0.09-0.13 below 5 Mpc/h) and "
    "change sign near 2 Mpc/h for galaxy pairs: per-cent errors of m30, m10 and c20 become tens of per cent there; read m30 and m12",
    "c30 and c12 are built with the served m10, c20 and c02, which were trained on an older correction of the shared phases (applied from "
    "about 2 Mpc/h outwards) than m30 and m12 (none inside 5 Mpc/h, full beyond 20): below 20 Mpc/h they mix two corrections",
    "at 5-10 Mpc/h, where the correction is partial, the dense classes compare less well with the fiducial than the first files did (m30 "
    "0.36 -> 0.74 %, m12 0.19 -> 0.91 %); the first files' numbers there were flattered (corrected onto the same boxes), so how much of "
    "this is a real loss is not known",
    f"the continuation is tested to lg n = {LGN_EXTRAP_VALIDATED} only; two new samples inside 10 Mpc/h are 6-28 % off",
    "no smoothing of the training curves: the curves of the sparsest samples are visibly noisy",
    "the layout (pairs with an inner zone, first nodes) was fixed with all 68 cosmologies, also in the leave-one-out",
    "the minimum-separation mask is kept (USER 2026-11-27): no value inside it, though pairs exist there",
    "the f(R) curves do not go over to the LCDM ones at the weak end; the leave-one-out error grows with |fR0| (the strongest third of "
    "the design is 1.5-2 times worse inside 5 Mpc/h)",
    "c30 and c12 have no value for a dense pair without an infall minimum below 10 Mpc/h (`second_no_value`): the second-moment emulators "
    "serve nothing there",
    "errors shared by all training cosmologies (the same five seeds, one correction) are seen by neither test",
    "slopes in the parameters change suddenly where a shell crosses a node of the x grid; fine for sampling, not for numerical derivatives")
REVIEW = ("ptbackbone's third-moment code was read through by the main session on 2026-11-28 (no error found); no independent review; the "
          "emulators as served in haloemu have had no review of their own. The retrained files were compared with a test fit on the same "
          "data (ptbackbone scripts/vel_release_v3_check.py): training data equal to 7e-15, tables to 2e-12, predictions to a median 8e-6")
TRAINING = {"LCDM": "ptbackbone scripts/vel_m3_emulate.py --loo none (default --release vel59-raw-ratio-v3) on a login node (2026-11-28, 47 s; the "
                    "file's summary.json records the script checksums and the release file's sha256); leave-one-out Slurm 12454059 "
                    "(emulator_loo.npz) and 12454060 (emulator_to21.npz), not served",
            "fRn1": "ptbackbone scripts/vel_m3_emulate_fR.py --loo none on a login node (2026-11-28, 74 s; summary_fRn1.json); leave-one-out Slurm "
                    "12454061 (emulator_fRn1_loo.npz, not served)"}
RangeError = V.RangeError


class _M3Bytes(ML.M3Levels):
    """ptbackbone's ``M3Levels`` built from the trained files stored with the released emulator instead of a path, and from the
    released m10 emulator instead of ``VelThr("m10", gravity)``. ``predict``, ``predict_levels`` and everything they call are
    ptbackbone's, unchanged; only the constructor differs: it is ``M3.__init__`` (and the check of ``M3Levels.__init__``) with
    ``np.load(path)`` reading the stored bytes, ``self.m10`` the released m10 predictor and, for fRn1, ``self.m10_lcdm`` the LCDM
    twin's bias (:class:`.velocity_second._TwinBias`)."""

    def __init__(self, gravity: str, npz_lcdm: bytes, npz_fr: bytes = None, m10=None, m10_lcdm=None):
        if gravity not in GRAVITIES:
            raise ValueError(f"gravity is 'LCDM' or 'fRn1', got {gravity!r}")
        self.gravity = gravity
        z = np.load(io.BytesIO(npz_lcdm))
        self.L = {k: z[k] for k in LAYOUT_KEYS}
        self.r, self.pi, self.pj, self.rows = z["r"], z["pi"], z["pj"], z["pair_rows"]
        self.r_infall_max = float(z["r_infall_max"])
        self.inward = str(z["inward"])
        self.blocks, self.diff, self.m10_lcdm = self._load(z), None, None
        if gravity == "fRn1":                                              # the difference blocks, on the LCDM layout
            zf = np.load(io.BytesIO(npz_fr))
            for k in LAYOUT_KEYS[1:]:
                assert np.array_equal(zf[k], z[k]), f"the f(R) file was built on another layout ({k})"
            assert str(zf["norm"]) == "lcdm" and str(zf["inward"]) == self.inward and np.array_equal(zf["pair_rows"], self.rows)
            self.diff, self.m10_lcdm = self._load(zf), m10_lcdm
        self.m10 = m10
        assert np.allclose(self.m10.G["r"], self.r)
        assert self.pi.size == 406 and np.array_equal(self.rows, np.arange(406)), "the continuation needs a file trained on all 28 samples"


def _check_npz(npz: bytes, gravity: str):
    d = np.load(io.BytesIO(npz))
    need = set(LAYOUT_KEYS) | {"pi", "pj", "pair_rows", "r_infall_max", "inward"} | {f"{k}_{b}_cells" for k in M3P.TARGETS for b in M3P.BLOCKS}
    missing = sorted(need - set(d.files))
    if missing:
        raise ValueError(f"the trained file lacks {missing}")
    if gravity == "fRn1" and str(d["norm"]) != "lcdm":
        raise ValueError(f"the fRn1 trained file divides by the {d['norm']!r} bias, not the LCDM twin's")
    if gravity == "LCDM" and "norm" in d.files:
        raise ValueError("the LCDM trained file carries an f(R) normalisation")
    if str(d["inward"]) != "line" or str(d["fill"]) != "joined" or int(np.asarray(d["pi"]).size) != 406:
        raise ValueError("not the served form: straight-line rule inside the x grid, joined-neighbour fill, all 28 samples")
    return {"n_pairs": int(np.asarray(d["pi"]).size), "n_shells": int(np.asarray(d["r"]).size), "models": [int(m) for m in d["models"]]}


class VelNbarPTM30M12Emulator(VS2.VelNbarPTMsumMdifEmulator):
    """``vel_nbar_pt_m30_m12``: the two third-moment targets of the 406 density-threshold pairs on the 59 grid59 shells (one
    gravity), holding ptbackbone's trained file (bytes; the fRn1 entry reads the LCDM entry's file at prediction time). ``predict``
    returns ptbackbone's ``M3`` / ``M3Levels`` dictionary (m30, m12, every mark) with m10, m20, m02 of ``vel_nbar_pt_msum_mdif``
    at the same call, the rebuilt c30 and c12, and the keys of the other velocity labels; see the module text. The four labels
    ``vel_nbar_pt_m30``, ``_m12``, ``_c30``, ``_c12`` read it. Persistence, grids and the registry handle are those of the
    second-moment class it extends."""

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

    def second(self):
        """The released ``vel_nbar_pt_msum_mdif`` of this gravity (m10, m20, m02 of the same pairs)."""
        return VS2._registry_of(self).load(SECOND_LABEL, self.gravity, self.redshift)

    def predictor(self) -> _M3Bytes:
        """ptbackbone's ``M3Levels`` on the stored files and the released m10 emulator (built once per loaded emulator)."""
        with self._lock:
            if self._obj is None:
                if hashlib.sha256(self.npz).hexdigest() != self.npz_sha256:
                    raise RuntimeError("the stored trained file does not match its recorded sha256")
                self._activate_tables()
                m10 = VS2._M10Proxy(self.m10_emulator().predictor(True))
                twin = VS2._TwinBias(self.m10_emulator("LCDM").predictor(True)) if self.gravity == "fRn1" else None
                self._obj = _M3Bytes(self.gravity, self.lcdm_npz(), self.npz if self.gravity == "fRn1" else None, m10=m10, m10_lcdm=twin)
            return self._obj

    # ---- the call
    @staticmethod
    def _refuse_keywords(tables, linear_pk, twin_linear_pk, far_line, return_var):
        if return_var:
            raise NotImplementedError("the third-moment emulators serve no predictive variance (return_var=True); the accuracy is in "
                                      "validity['accuracy']")
        if far_line is not None:
            raise ValueError("far_line is a keyword of vel_nbar_pt_m10; the third-moment emulators take m10 as served (with its correction)")
        if linear_pk is not None or twin_linear_pk is not None:
            raise ValueError("linear_pk is not served by the third-moment emulators: " + TABLES_NOTE)
        if TE.table_source(tables) != "emulated":
            raise ValueError(f"tables={tables!r} is not served by the third-moment emulators: " + TABLES_NOTE)

    def _raw(self, th, lgn):
        """ptbackbone's dictionary at theta (and the samples) with the lower moments of vel_nbar_pt_msum_mdif and c30, c12 added;
        kept in memory for the last few calls (shared by the four labels)."""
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
                zeros = np.zeros(np.shape(o["m30"]), bool)
                o.update({"extrapolated": np.zeros(n, bool), "pair_extrapolated": np.zeros(npair, bool), "clipped_level": np.arange(n),
                          "clipped": zeros.copy(), "held": zeros.copy(), "m10_held": zeros.copy(), "beyond_validated": np.zeros(n, bool)})
            else:
                o = P.predict_levels(th, lgn)
                has = ~np.asarray(o["inside_r_min"], bool)                      # edge_shell as M3.predict defines it (haloemu: added)
                edge, k0 = np.zeros(has.shape, bool), np.argmax(has, axis=1)
                sel = has.any(1) & (k0 > 0)
                edge[np.flatnonzero(sel), k0[sel]] = True
                o["edge_shell"] = edge
            o = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in o.items()}
            # the lower moments of the same pairs, as served, and the central third moments (haloemu: added)
            s = self.second()._raw(th, lgn)
            if not (np.array_equal(s["pair_i"], o["pair_i"]) and np.array_equal(s["pair_j"], o["pair_j"])):
                raise RuntimeError("vel_nbar_pt_msum_mdif returned other pairs than the third-moment call")
            m10, m20, m02 = (np.asarray(s[k], float) for k in ("m10", "m20", "m02"))
            if not np.array_equal(m10, np.asarray(o["m10"], float), equal_nan=True):
                raise RuntimeError("m10 of the second-moment call is not the m10 of the third-moment call")
            with np.errstate(invalid="ignore"):
                c20 = m20 - m10 ** 2
                o["c30"], o["c12"] = o["m30"] - 3.0 * m10 * c20 - m10 ** 3, o["m12"] - m10 * m02
            has = ~np.asarray(o["inside_r_min"], bool)
            o.update({"m20": m20.copy(), "m02": m02.copy(), "second_no_value": has & np.isfinite(o["m30"]) & ~np.isfinite(m20),
                      "second_continued_inward": np.asarray(s["continued_inward"], bool).copy(),
                      "c20_not_positive": np.asarray(s["c20_not_positive"], bool).copy(), "c02_not_positive": np.asarray(s["c02_not_positive"], bool).copy(),
                      "m10_no_value": np.asarray(s["m10_no_value"], bool).copy(), "m10_clipped": np.asarray(s["m10_clipped"], bool).copy(),
                      "second_held": np.asarray(s["held"], bool).copy(), "second_clipped": np.asarray(s["clipped"], bool).copy()})
            for name in ("continued_inward", "on_fixed_shells", "bridged"):
                o[name] = np.any([np.asarray(o[f"{k}_{name}"], bool) for k in M3P.TARGETS], axis=0)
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
               "gravity": self.gravity, "kind": "pt_threshold_velocity_third_moments", "method": METHOD,
               "fitted": "nothing in haloemu; in ptbackbone the emulators of ln(-m30 / bbar^3) and ln(-m12 / bbar^3) (fRn1: of their difference)",
               "imported": "m10, r_infall, the mask (vel_nbar_pt_m10), the bias (b_nbar_pt's files), m20 and m02 for c30 and c12 "
                           "(vel_nbar_pt_msum_mdif), the theory tables (tabemu_pt)",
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
               "inputs": {"m10": M10_LABEL, "second_moments": SECOND_LABEL, "bias": "b_nbar_pt's files (through vel_nbar_pt_m10)",
                          "tables": "tabemu_pt", "trained_file_sha256": self.npz_sha256, "lcdm_trained_file_sha256": self.lcdm_npz_sha256},
               "ptbackbone_commit": PTBACKBONE_COMMIT, "ptbackbone_branch": PTBACKBONE_BRANCH,
               "ptbackbone_call": "M3.predict" if lgn is None else "M3Levels.predict_levels",
               "theta_window": {"lo": self.theta_lo.tolist(), "hi": self.theta_hi.tolist(), "keys": list(self.theta_keys)}}
        if moment in ("c30", "c12"):
            val["caution"] = (f"{moment} is a small difference of the raw moments inside a few Mpc/h and changes sign for some samples: use "
                              f"m{moment[1:]} with m10 and the second moments there; no value where `second_no_value` or `m10_no_value`")
        return val

    def predict(self, theta, *, lg_nbar=None, pairs=None, extrapolate=None, tables="emulated", seed_debias=None, return_var=False,
                threads=1, far_line=None, linear_pk=None, twin_linear_pk=None, moment=None, label=None, continuation=None):
        """ptbackbone's ``M3.predict(theta)`` (no ``lg_nbar``: the 406 pairs of the 28 trained levels) or
        ``M3Levels.predict_levels(theta, lg_nbar)`` (every pair i <= j of the requested samples: trained levels within 0.003 dex, or
        sparser than the trained edge down to lg n = -7.38, TESTED TO -6.031 ONLY), at ONE cosmology. Returns every key of the
        ptbackbone call, the additions of the module text (m20, m02, c30, c12, their marks, the unions of the marks) and the keys of
        :meth:`.velocity_second.VelNbarPTMsumMdifEmulator.predict` (``moment``, ``cube``, ``r_edges``, ``pair_keys``, ``levels``,
        ``b1E``, ``units``, ``definition``, ``validity``, ...). ``pairs``, ``extrapolate`` as there. ONLY ``tables="emulated"``.
        ``continuation``: None or "measured" (the default since 2026-12-08, :mod:`.continuation_measured`): m20 of the pairs
        with a sample beyond the trained edge is the one of ``vel_nbar_pt_msum_mdif`` with that keyword, and c30 is rebuilt
        with it; m30, m12 and c12 are not changed. "rule": ptbackbone's continuation throughout, as served until then."""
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
            s = self.second().predict(th, lg_nbar=lgn, extrapolate=extrapolate, continuation="measured")
            if not (np.array_equal(s["pair_i"], out["pair_i"]) and np.array_equal(s["pair_j"], out["pair_j"])):
                raise RuntimeError("vel_nbar_pt_msum_mdif returned other pairs than the third-moment call")
            m10, m20 = np.asarray(out["m10"], float), np.asarray(s["m20"], float)
            with np.errstate(invalid="ignore"):
                out["c30"] = np.asarray(out["m30"], float) - 3.0 * m10 * (m20 - m10**2) - m10**3
            out["m20"] = m20.copy()
            out["c20_not_positive"] = np.asarray(s["c20_not_positive"], bool).copy()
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
                    "units": UNITS.get(moment, UNITS["m30"]), "definition": DEFINITION.get(moment),
                    "validity": self._validity(o, moment, label or LABEL, lgn), "theta": th, "theta_keys": tuple(self.theta_keys),
                    "gravity": self.gravity, "redshift": float(self.redshift), "route": "pt_threshold_velocity_third_moments",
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
        raise NotImplementedError("the third-moment emulators serve no covariance")


class _ThirdMomentEmulator(VS2._SecondMomentEmulator):
    """``vel_nbar_pt_m30`` / ``_m12`` / ``_c30`` / ``_c12`` (one gravity): a small released object that reads ``vel_nbar_pt_m30_m12``
    at prediction time and returns its dictionary with the label's moment under its name and its ``cube`` [n, n, 59]."""

    def source(self) -> VelNbarPTM30M12Emulator:
        """The released ``vel_nbar_pt_m30_m12`` of this gravity (the trained files)."""
        return VS2._registry_of(self).load(LABEL, self.gravity, self.redshift)

    @property
    def version(self):
        return str(self.meta.get("version") or VERSION)

    def predict_cov(self, theta, *, seed_debias=None):
        raise NotImplementedError("the third-moment emulators serve no covariance")


class VelNbarPTM30Emulator(_ThirdMomentEmulator):
    """``vel_nbar_pt_m30`` (since 2026-11-28): <v_r^3> [(km/s)^3] of the 406 density-threshold pairs on the 59 grid59 shells."""

    MOMENT = "m30"
    LABEL = LABELS["m30"]


class VelNbarPTM12Emulator(_ThirdMomentEmulator):
    """``vel_nbar_pt_m12`` (since 2026-11-28): <v_r v_t^2> [(km/s)^3], one transverse component, of the 406 pairs on the 59 shells."""

    MOMENT = "m12"
    LABEL = LABELS["m12"]


class VelNbarPTC30Emulator(_ThirdMomentEmulator):
    """``vel_nbar_pt_c30`` (since 2026-11-28): the central third moment c30 = m30 - 3 m10 c20 - m10^3 [(km/s)^3], rebuilt in haloemu
    from the emulated m30 and the served m10 and second moments; returns also m30, m12, c12, m10, m20, m02 and every mark."""

    MOMENT = "c30"
    LABEL = LABELS["c30"]


class VelNbarPTC12Emulator(_ThirdMomentEmulator):
    """``vel_nbar_pt_c12`` (since 2026-11-28): c12 = m12 - m10 c02 [(km/s)^3], rebuilt in haloemu from the emulated m12 and the
    served m10 and m02."""

    MOMENT = "c12"
    LABEL = LABELS["c12"]


EMULATOR_CLASSES = {"m30": VelNbarPTM30Emulator, "m12": VelNbarPTM12Emulator, "c30": VelNbarPTC30Emulator, "c12": VelNbarPTC12Emulator}

__all__ = ["VelNbarPTM30M12Emulator", "VelNbarPTM30Emulator", "VelNbarPTM12Emulator", "VelNbarPTC30Emulator", "VelNbarPTC12Emulator",
           "EMULATOR_CLASSES", "LABEL", "LABELS", "SECOND_LABEL", "M10_LABEL", "VERSION", "PTBACKBONE_COMMIT", "LGN_EXTRAP_MIN",
           "LGN_EXTRAP_VALIDATED", "UNITS", "DEFINITION", "PAIR_KEYS", "SAMPLE_KEYS", "MASK_KEYS", "SEED_CORRECTION", "TABLES_NOTE", "METHOD",
           "ACCURACY", "CONTINUATION", "MASKS", "LIMITS", "REVIEW", "TRAINING", "RangeError"]
