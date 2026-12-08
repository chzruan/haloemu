"""The second moments of the pairwise velocity of density-threshold halo samples on halocat's 59 grid59 shells (LCDM and fRn1,
z = 0.25): ``vel_nbar_pt_msum_mdif``, ``vel_nbar_pt_c20``, ``vel_nbar_pt_c02``. USER 2026-11-27: carry ptbackbone's emulators of
ln[(m20 +- m02) / b^2] (v3-grid59, master 6a0f446) into haloemu, following the m10 transplant of 2026-11-23/25; plan
``analysis/pt_velocity_second_grid59_plan_20261127_v1/PLAN.md``, record ``analysis/pt_velocity_second_grid59_release_20261127_v1/``.

Written for haloemu: the thin layer between haloemu's released emulators and the copied ptbackbone call path
(:mod:`.velthr_msum_mdif`, class ``MsumMdif``). The algorithm is ptbackbone's; nothing is trained or fitted here.

What is emulated (ptbackbone)
-----------------------------
For the 406 pairs of the 28 density-threshold samples (lg n = -2.905 ... -5.542) on the 59 grid59 shells (0.5-153.3 Mpc/h), the
two targets ln[m_pm / b^2], m_pm = m20 +- m02 ("msum", "mdif"), m20 = c20 + m10^2 the radial second moment about zero, m02 = c02
the transverse one (one component), b the mean linear bias of the two samples. Inside about 10 Mpc/h the targets are emulated on
x = r / r_infall (fixed nodes, 0.05 dex), r_infall the most negative m10 inside 6 Mpc/h of the m10 emulator (in training and at
call); outside on the fixed shells; a hand-over at 10-43 Mpc/h. fRn1: the LCDM emulators at theta[:4] plus an emulated difference
d(theta5) of the matched f(R) and LCDM runs, both divided by the LCDM twin's b^2 (``norm = "lcdm"``). Then

    msum = m20 + m02,  mdif = m20 - m02,  m20 = (msum + mdif) / 2,  m02 = c02 = (msum - mdif) / 2,  c20 = m20 - m10^2,

with m10 from ``vel_nbar_pt_m10`` (the same emulator file ptbackbone's ``VelThr("m10", gravity)`` loads; checked bit for bit).

The labels
----------
``vel_nbar_pt_msum_mdif`` holds the trained files once: the LCDM entry ``emulator.npz`` (45 MB), the fRn1 entry
``emulator_fRn1.npz`` (47 MB) and, at prediction time, the LCDM entry's file. ``vel_nbar_pt_c20`` and ``vel_nbar_pt_c02`` are small
released objects that call it and return the same dictionary with their own moment under its name and its ``cube``. The last few
results are kept in memory by the shared object, so asking for c20 and c02 at the same cosmology costs one evaluation.

``predict(theta)`` is ``MsumMdif.predict`` (the 406 trained pairs); ``predict(theta, lg_nbar=[...])`` is ``MsumMdif.predict_levels``
with its served settings (slope over the 8 sparsest trained samples drawn from the edge curve, the sum form for two new samples,
the edge pair's m_pm held below 2.12 Mpc/h for two new samples, the guard at a factor 4.4 of the edge pair's m_pm): each sample a
trained level (within 0.003 dex) or sparser than the trained edge down to lg n = -7.38. TESTED TO lg n = -6.031 ONLY, NOT VALIDATED
BEYOND (no halo-pair second moments are measured there; samples sparser than -6.031 are marked ``beyond_validated``).

ONLY ``tables="emulated"``: the backbone tables and the bias anchor come from the released table emulator ``tabemu_pt`` (through
the m10 emulator), as in ptbackbone. ``tables="runtime"``, ``linear_pk``, ``predict_from_tables`` and ``far_line`` are not served
(ptbackbone's call path has no run-time route, so there is nothing to compare one with).

Cost. ptbackbone's fRn1 call evaluates the full LCDM m10 emulator at theta[:4] once in ``predict`` and twice in ``predict_levels``
only for the LCDM twin's b1. Here those calls are replaced by the bias call itself (``VelThr.backbone``; for new samples the first
lines of ``VelThr.predict_levels``: ``extrap.bias_of_levels``), :class:`_TwinBias`, which gives the same numbers bit for bit
(checked by the record at every case). The second composition of the 406 trained pairs inside the m10 continuation is ptbackbone's
copied code and is left as it is.

Units: r in Mpc/h, velocities in km/s (physical peculiar velocities at z = 0.25), second moments in (km/s)^2; theta = (Omega_m, h,
n_s, S_8) for LCDM and (Omega_m, h, n_s, S_8, logf_R0) for fRn1; one cosmology per call; a theta outside the design raises.
"""
from __future__ import annotations

import collections
import hashlib
import io
import threading

import numpy as np

from haloemu.core.artifact import ArtifactIO
from haloemu.core.theta import as_vector

from . import tabemu as TE
from . import continuation_measured as CM
from . import velocity as V
from . import velthr_extrap as VX
from . import velthr_msum_mdif as MM
from . import velthr_predict as VP

REDSHIFT = 0.25
GRAVITIES = ("LCDM", "fRn1")
LABEL = "vel_nbar_pt_msum_mdif"
LABELS = {"c20": "vel_nbar_pt_c20", "c02": "vel_nbar_pt_c02"}
M10_LABEL = "vel_nbar_pt_m10"
VERSION = "velthr-msum-mdif-v3-grid59"
PTBACKBONE_COMMIT = "6a0f446"
THETA_KEYS = V.THETA_KEYS
LGN_EXTRAP_MIN = float(MM.LGN_EXTRAP_MIN)                  # -7.38
LGN_EXTRAP_VALIDATED = float(MM.LGN_EXTRAP_VALIDATED)      # -6.031
LEVEL_SNAP_DEX = V.LEVEL_SNAP_DEX
LAYOUT_KEYS = ("r", "xn", "keep_in", "P_IN", "P_FIX", "j_lo", "j_core", "hand")
_CACHE_SIZE = 8

UNITS = {"msum": "(km/s)^2", "mdif": "(km/s)^2", "m20": "(km/s)^2", "m02": "(km/s)^2", "c20": "(km/s)^2", "c02": "(km/s)^2",
         "m10": "km/s"}
DEFINITION = {
    "msum": "m20 + m02: the radial plus one transverse second moment of the pairwise velocity about zero (emulated)",
    "mdif": "m20 - m02 (emulated)",
    "c20": "the radial pairwise velocity dispersion <v_r^2> - <v_r>^2 = m20 - m10^2, rebuilt from the two emulated targets and m10",
    "c02": "the second moment of one transverse component of the pairwise velocity, <v_t^2> = m02 = (msum - mdif) / 2 (its mean is zero)",
}
#: the arrays of a result whose first axis runs over the pairs, and those whose first axis runs over the samples
PAIR_KEYS = ("msum", "mdif", "m20", "m02", "c20", "c02", "m10", "ln_msum_b2", "ln_mdif_b2", "c20_caution", "c20_not_positive",
             "c02_not_positive", "edge_shell", "inside_r_min", "continued_inward", "m10_no_value", "not_covered", "no_infall_minimum",
             "b2_pair", "r_infall", "pair_i", "pair_j", "pair_extrapolated", "clipped", "held", "m10_held", "m10_clipped")
SAMPLE_KEYS = ("b1", "lg_nbar", "extrapolated", "clipped_level", "beyond_validated")
MASK_KEYS = ("c20_caution", "c20_not_positive", "c02_not_positive", "edge_shell", "inside_r_min", "continued_inward", "m10_no_value",
             "not_covered", "no_infall_minimum", "clipped", "held", "m10_held", "m10_clipped")

SEED_CORRECTION = ("halocat's velocity seed-correction release vel59-ratio-v1 on the pooled five-box means of the 68 training cosmologies "
                   "(models 1-64 and 69-72) on the grid59 shells, the correction from the 2.37 Mpc/h shell on (the fixed ratio of the LCDM "
                   "fiducial, boxes 6-100 over 1-5); the targets formed from its m10, c20, c02; no correction at prediction time; seed_debias "
                   "inert; compare with realisations 6-100 of the fiducial suites, never boxes 1-5")
TABLES_NOTE = ("tables='emulated' only: the theory inputs (backbone tables, bias anchor) from the released table emulator tabemu_pt through "
               "the m10 emulator vel_nbar_pt_m10, as ptbackbone's MsumMdif; tables='runtime', linear_pk, predict_from_tables and far_line "
               "are not served")
METHOD = ("the user's design (ptbackbone PROGRESS, 'SECOND MOMENTS ON grid59, LCDM', 2026-11-26): targets m_sum = m20 + m02 and m_dif = m20 - "
          "m02 (m20 = c20 + m10^2, m02 = c02), divided by b1^2 (thr-v2.3; the mean bias of the two samples for a pair), emulated as "
          "logarithms; r_infall = the most negative m10 inside 6 Mpc/h, read off the served m10 emulator in training and at call; two zones: "
          "fixed nodes in x = r / r_infall (0.05 dex) inside, fixed shells outside, hand-over 10-43 Mpc/h; 25 dense pairs without an infall "
          "minimum at every cosmology stay on fixed shells. fRn1 (2026-11-26, retrained 2026-11-27 after the review): ln mt_fR(theta5) = the "
          "LCDM emulator at theta5[:4] + an emulated difference d(theta5) of the matched f(R) and LCDM runs, block by block on the LCDM "
          "layout; both gravities divided by the LCDM twin's b1^2 (norm 'lcdm'), so no f(R) bias enters. FITTED in ptbackbone: the LCDM "
          "blocks (LCDM) and the difference blocks (fRn1). IMPORTED: the m10 emulator (m10, r_infall, the minimum-separation mask) and the "
          "bias emulator thr-v2.3 (its LCDM file is b_nbar_pt's)")
ACCURACY = {
    "LCDM": {
        "leave_one_out": "63 interior cosmologies, the bias emulator refitted without the left-out cosmology too (rms over cosmologies, median "
                         "cell; four classes by the sparser sample, dense -> sparse; bands 0.5-2 | 2-5 | 5-10 | 10-43 | 43-130 Mpc/h), per cent: "
                         "m_sum 1.0/2.8/3.8/6.6 | 0.56/0.91/1.2/2.3 | 0.42/0.74/0.90/1.7 | 0.37/0.46/0.47/0.82 | 0.41/0.43/0.43/0.55; "
                         "m_dif 1.6/4.0/4.9/9.0 | 0.89/1.3/1.9/3.0 | 0.59/0.93/1.3/2.3 | 0.37/0.67/0.91/1.6 | 0.74/0.81/0.85/1.2; "
                         "c02 2.0/5.0/7.7/15 | 0.74/1.4/2.4/6.0 | 0.48/0.99/1.4/3.2 | 0.46/0.57/0.58/1.1 | 0.39/0.40/0.40/0.54; "
                         "c20 3.1/9.7/15/23 | 1.0/2.3/5.5/14 | 0.60/1.2/2.1/5.5 | 0.37/0.61/0.81/1.7 | 0.44/0.48/0.49/0.68 (m10 from its own "
                         "leave-one-out)",
        "by_shell_order": "m_sum, median |error| / rms: first shell of a pair 3-12 / 15-60 %, second 1.5-3.9 / 4-9 %, from the fifth on 0.5-2.1 / "
                          "1.0-3.4 %",
        "c20_against_m10_squared_over_c20": "median error 0.2 % below 0.5, 1.5 % at 1-2, 3.1 % at 2-4, 5.9 % at 4-8, 15 % beyond 8: c20 is a small "
                                            "difference of large numbers there (c20_caution)",
        "not_positive": "rebuilt c20 not positive in 1590 of 1.38 million cells, c02 in 10 (leave-one-out)",
        "fiducial": "LCDM fiducial, boxes 6-100, median |emulator / data - 1|, same classes and bands, per cent: m_sum 0.37/1.1/1.0/1.7 | "
                    "0.21/0.46/0.39/0.82 | 0.13/0.10/0.19/0.47 | 0.08/0.06/0.20/0.31 | 0.07/0.08/0.17/0.21; m_dif 0.47/0.95/1.2/2.5 | "
                    "0.26/0.38/0.56/1.1 | 0.29/0.20/0.42/0.61 | 0.14/0.15/0.52/0.60 | 0.46/0.18/0.25/0.50; c20 0.79/3.8/3.5/4.4 | "
                    "0.42/1.1/3.0/6.6 | 0.27/0.24/0.99/2.3 | 0.13/0.09/0.41/0.68 | 0.12/0.10/0.18/0.26 (3 cells not positive). From 2.37 "
                    "Mpc/h out these boxes are also the reference of the seed correction, so no significance in units of the 95-box error is "
                    "quoted; beyond 10 Mpc/h the emulator is low by 0.03-0.24 % (m_sum) and 0.1-1.0 % (m_dif), mostly the fiducial runs' own "
                    "initial spectrum",
        "source": "ptbackbone PROGRESS.md (master 6a0f446) lines 3054-3070; <data_root>/velthr/msum_mdif/v3-grid59/tables.txt"},
    "fRn1": {
        "leave_one_out": "after the retrain of 2026-11-27: 62 cosmologies interior in the five parameters, the LCDM twin and the LCDM bias "
                         "emulator left out too (rms over cosmologies, median cell; classes dense -> sparse; bands 0.5-2 | 2-5 | 5-10 | 10-43 | "
                         "43-130 Mpc/h), per cent: m_sum 1.5/3.6/5.3/8.3 | 0.84/1.2/1.7/3.2 | 0.55/0.91/1.0/2.0 | 0.41/0.58/0.61/1.0 | "
                         "0.49/0.49/0.52/0.65; m_dif 2.7/5.8/6.9/11 | 1.3/1.8/2.4/4.0 | 0.78/1.3/1.5/2.5 | 0.56/1.0/1.2/2.0 | 0.87/0.80/0.87/1.3; "
                         "c02 2.8/5.8/9.8/17 | 1.1/1.9/3.2/7.2 | 0.61/1.3/1.7/3.8 | 0.48/0.72/0.80/1.4 | 0.49/0.49/0.52/0.65; c20 5.4/13/20/29 | "
                         "1.6/3.1/8.4/21 | 0.76/1.7/2.7/7.7 | 0.52/0.78/1.1/2.3 | 0.51/0.52/0.57/0.80 (130-153 Mpc/h: m_sum 0.53-0.61, m_dif "
                         "0.91-1.4). Tails, m_sum: 90th percentile over cells 4.9/21/16/16 | 1.2/1.8/2.6/6.8 | 1.1/1.2/2.1/4.9 | "
                         "0.54/0.80/1.1/2.5 | 0.55/0.53/0.61/0.85; largest cell 67/261/102/52 | 1.9/2.9/7.8/21 | 1.6/1.8/4.0/12 | "
                         "0.98/1.1/2.8/8.4 | 0.67/0.58/0.79/2.0 (m_dif inside 2 Mpc/h up to 10^4 %: cells with 20-24 pairs in five boxes, the "
                         "data's own noise). First shell of a pair outside its minimum separation, m_sum: median 5.0/15/8.7/7.5 %, rms "
                         "19/74/26/18 %. Rebuilt c20 not positive in 3187 cells (all but 43 inside 5 Mpc/h), c02 in 137",
        "fiducials": "F5 and F6, boxes 6-100, median |emulator / data - 1|, same classes and bands, per cent (m10 and r_infall from the "
                     "served m10 emulator): F5 m_sum 0.64/2.3/2.4/3.2 | 0.28/0.52/0.61/0.88 | 0.20/0.18/0.34/0.49 | 0.10/0.15/0.21/0.33 | "
                     "0.09/0.04/0.11/0.16; F5 m_dif 1.4/2.1/2.7/3.3 | 0.38/0.45/0.78/1.2 | 0.42/0.53/0.71/0.71 | 0.15/0.29/0.53/0.60 | "
                     "0.52/0.19/0.34/0.64; F5 c20 2.0/7.0/8.8/7.4 | 0.50/1.7/4.6/8.8 | 0.29/0.38/1.2/2.0 | 0.09/0.14/0.41/0.61 | "
                     "0.07/0.04/0.12/0.16; F6 m_sum 0.48/1.6/1.2/2.5 | 0.26/0.40/0.42/0.83 | 0.15/0.19/0.21/0.52 | 0.07/0.11/0.18/0.31 | "
                     "0.13/0.14/0.19/0.17; F6 m_dif 1.1/0.84/1.1/2.5 | 0.44/0.27/0.55/1.1 | 0.48/0.43/0.44/0.71 | 0.24/0.25/0.41/0.72 | "
                     "0.88/0.25/0.31/0.55; F6 c20 1.5/4.4/5.4/9.0 | 0.54/0.99/2.8/7.8 | 0.25/0.26/0.85/2.7 | 0.11/0.16/0.27/0.62 | "
                     "0.08/0.14/0.19/0.19. 99th percentile of m_sum: F5 21/38/42/72 | 1.6/1.6/3.5/17, F6 7.6/118/14/35 | 0.75/1.9/2.3/8.4 "
                     "(0.5-2 | 2-5 Mpc/h)",
        "what_the_fiducial_test_is": "the F5 / F6 boxes 6-100 have the seeds of the LCDM fiducial's boxes 6-100, the reference of the seed "
                                     "correction, and the prediction is the LCDM emulator at the fiducial plus the difference; only the emulated "
                                     "difference is tested on its own. The 0.04-0.19 % beyond 43 Mpc/h is NOT the accuracy at a new cosmology; "
                                     "the leave-one-out (0.49-0.65 %) is",
        "m_dif_beyond_43": "beyond 43 Mpc/h the offset of m_dif grows outwards: signed median -0.17 ... -0.52 % (F5) and -0.25 ... -0.88 % (F6) at "
                           "43-130, -0.68 ... -1.4 and -0.65 ... -1.3 % at 130-153 Mpc/h by class; the fiducials' own initial spectrum explains "
                           "-0.31 %; the LCDM fiducial shows the same (-0.28 / -0.71 %), so the excess is in the LCDM part. NOT UNDERSTOOD",
        "weak_field_end": "f(R) at the weak end of the design does NOT go over to LCDM (40 design points, lg |fR0| = -7 against the LCDM "
                          "emulators at the same four parameters): |ln ratio| of m_sum on the first six shells outside the minimum separation, "
                          "median 3.5/2.3/1.8/1.4/1.2/0.87 %, 99th percentile 23/15/12/11/8.7/6.3 %; signed median per band -0.75 | -0.43 | "
                          "-0.50 | -0.34 | -0.20 %. Half from the emulated difference, half from the r_infall of the fRn1 m10 emulator. A fit "
                          "near the LCDM limit sees a spurious f(R) signal of this size. NOT FIXED",
        "source": "ptbackbone PROGRESS.md (master 6a0f446) lines 3091-3100 (the scheme) and 3185-3216 (the numbers after the retrain of "
                  "2026-11-27; the earlier numbers of lines 3101-3119 are superseded); <data_root>/velthr/msum_mdif/v3-grid59/tables_fRn1.txt; "
                  "reports/REVIEW_MSUM_MDIF_FR_20261127.md"}}
CONTINUATION = {
    "status": f"samples sparser than the trained edge (lg n < -5.542) are served down to lg n = {LGN_EXTRAP_MIN}: TESTED TO lg n = "
              f"{LGN_EXTRAP_VALIDATED} ONLY, NOT VALIDATED BEYOND (no halo-pair second moments are measured there; -7.38 is 1.84 dex beyond "
              "the trained edge against the 0.49 dex of the tests, and the guard's bound was measured over those 0.49 dex); `beyond_validated` "
              "marks the samples",
    "form": "nothing fitted: from the m10 emulator's own continuation b1 of a new sample (the xi_hh rule), m10, r_infall and the "
            "minimum-separation mask of every pair; the pair's curve is the emulator's continued in ln b1 of the new sample at a fixed "
            "partner, the slope over the 8 sparsest trained samples DRAWN FROM the edge sample's own curve; inside, ln[m_pm / b^2] at fixed x "
            "= r / r_infall; outside, ln m_pm at fixed r; the emulators' hand-over between. Two new samples: the sum of the two one-sample "
            "changes from the edge pair, and below 2.12 Mpc/h the edge pair's m_pm at the same r (`held`). Guard: elsewhere m_pm kept within a "
            "factor 4.4 of the edge pair's m_pm at the same r (`clipped`); the bound is set by the data inside 2 Mpc/h and does NOT mean that a "
            "value beyond 5 Mpc/h lies within what data show",
    "fiducials": "the five measured samples beyond the trained edge (lg n -5.640 ... -6.031), median |continued / data - 1|, bands 0.5-2 | 2-5 "
                 "| 5-10 | 10-43 | 43-153 Mpc/h, per cent (LCDM / F5 / F6). One new sample: m_sum 6.7/8.7/9.3 | 1.7/2.9/2.1 | 1.0/1.9/1.2 | "
                 "0.77/0.96/0.64 | 0.39/0.30/0.13; m_dif 4.4/6.3/4.8 | 1.6/3.1/1.5 | 1.2/2.9/1.3 | 1.5/2.3/1.7 | 1.2/1.3/1.2; c02 20/23/36 | "
                 "4.6/4.6/5.6 | 2.5/3.2/3.5 | 0.87/1.1/0.94 | 0.30/0.26/0.18; c20 12/6.7/9.2 | 17/16/26 | 6.9/8.5/8.0 | 1.1/1.3/1.4 | "
                 "0.49/0.36/0.18. Two new samples: m_sum 5.9/27/4.7 | 8.3/7.0/6.6 | 2.6/3.6/4.4 | 2.7/1.4/2.8 | 0.82/0.88/0.84; m_dif "
                 "5.7/23/9.2 | 12/13/8.5 | 6.9/6.4/3.0 | 3.2/4.8/2.4 | 3.0/5.6/3.7; c02 48/57/64 | 17/40/30 | 17/21/19 | 5.9/8.1/5.5 | "
                 "0.73/0.88/0.79; c20 50/33/66 | 61/101/165 | 38/37/18 | 7.9/11/9.8 | 1.0/0.94/0.85. No measured cell without a value; the "
                 "guard moves none; 51 cells held; c20 not positive in 22-71 of 7700",
    "pretended_edges": "training cosmologies, pretended edges at levels 22 / 17 (the continuation alone: the emulators were trained on these "
                       "cosmologies), median |continued / emulator - 1|, same bands, per cent, m_sum: LCDM one new 2.9/2.2 | 1.2/0.88 | "
                       "1.0/0.66 | 0.84/0.46 | 0.24/0.13; two new 5.3/5.0 | 2.6/2.7 | 2.2/2.6 | 1.5/0.86 | 0.60/0.28; fRn1 one new 3.3/2.7 | "
                       "1.3/0.95 | 1.1/0.67 | 0.82/0.47 | 0.26/0.13; two new 6.6/6.0 | 3.2/2.8 | 2.8/2.2 | 1.6/0.93 | 0.66/0.29 (m_dif, edge "
                       "22: one new 3.3-3.8 | 1.5-1.6 | 1.4-1.5 | 1.3-1.4 | 0.87-0.89, two new 5.9-7.3 | 3.5-3.9 | 2.7-3.5 | 2.9-3.2 | "
                       "3.2-3.3). Tails at 2-5 Mpc/h, 99th percentile: one new 6.6-10 % (m_sum), 7.4-13 % (m_dif); two new 20-29 % and 22-34 "
                       "%. Worst cosmology's median, two new samples: inside 2 Mpc/h 54 % (LCDM, model 32) and 113 % (fRn1, model 48); at 2-5 "
                       "Mpc/h 6.7 and 13 %; m_dif beyond 43 Mpc/h 6.5 and 7.2 %. Against the five-box data (edge 22, one new sample, m_sum, "
                       "LCDM): 1.7 against the emulator's own 1.05 % at 2-5 Mpc/h, 0.91 against 0.27 % at 10-43",
    "screen": "at the trained edge, 68 training cosmologies and 128 / 192 design points: no cell without a value; the guard moves 0 / 3 cells "
              "(LCDM) and 4 / 8 (fRn1), at 1 and 8 points; c02 not positive in 107 / 181 (LCDM) and 420 / 1474 (fRn1) cells of 0.52 / 0.98 / "
              "0.52 / 1.48 million, c20 in 8096 / 14411 and 9907 / 26395. Without guard and hold, two new samples, ratio to the edge pair, "
              "1st ... 99th percentile: 2-5 Mpc/h 0.34-0.40 ... 1.5-1.9; 5-10 Mpc/h 1.02-1.06 ... 1.9-2.5, above the data's largest there "
              "(1.7-2.0): the guard (set by the data inside 2 Mpc/h) does not catch that",
    "beyond_minus_6p031": "between -6.031 and -7.38 the form is the same; NOT VALIDATED. Screen: the guard moves no cell at the fiducials and "
                          "0.7 % of the cells of the sparsest sample at the 128 / 192 design points; m_sum of a pair with a sample at -7.38 is "
                          "2.2 / 1.4 / 0.97 times its edge pair's at 2-10 / 10-43 / beyond 43 Mpc/h; rebuilt c20 not positive in 7-11 % of those "
                          "cells. Looked at also: the galaxy c20 / c02 of the HOD catalogues with this range (halobias "
                          "analysis/hod_velocity_c20_c02_grid59_20261127_v1)",
    "c20_of_a_pair_with_a_new_sample": "the rebuilt c20 of a pair with a new sample is not usable inside 10 Mpc/h (a small difference of large "
                                       "numbers); `c20_caution` is True there; below 2.12 Mpc/h its m10 is the edge pair's (`m10_held`)",
    "source": "ptbackbone PROGRESS.md (master 6a0f446) lines 3217-3248 (the form now served, after the review of 2026-11-27) and 3288-3292 "
              "(served to -7.38); scripts/vel_msum_mdif_predict.py (EXTRAP_K, LGN_EXTRAP_MIN, CLIP_B, R_HOLD, MsumMdif.predict_levels); "
              "<data_root>/velthr/msum_mdif/v3-grid59/massextrap_test_<gravity>.txt, massextrap_train_<gravity>.txt"}
MASKS = {
    "c20_caution": "m10^2 > 2 c20 or c20 not positive: c20 is a small difference of two large numbers, the errors of m20 and m10 magnified by "
                   "(1 + m10^2 / c20); use m20 and m10 instead; also True in continued_inward cells and, with lg_nbar, below 10 Mpc/h for every "
                   "pair with a new sample",
    "c20_not_positive": "the rebuilt c20 is not positive: returned as NaN in c20", "c02_not_positive": "m02 not positive: NaN in c02 (m02 is "
                                                                                                       "returned as it comes)",
    "edge_shell": "the first shell outside the minimum separation: the moments drop steeply there and the error is several times that of the "
                  "next shells",
    "inside_r_min": "the minimum-separation mask of the requested cosmology, from the m10 emulator (for fRn1 from the LCDM mass cut at "
                    "theta[:4]): NaN there",
    "continued_inward": "outside the minimum separation but inside the pair's first emulated shell: the straight line in ln r through the "
                        "pair's first two emulated shells (1-3 shells at 0.5-0.75 Mpc/h, at about a third of the design points); rough: median "
                        "error 12 % in m_sum, 19 % in m_dif against five-box data, 90th percentile 47 and 96 %",
    "m10_no_value": "outside the minimum separation but the m10 emulator has no value (its own never-emulated cells): the second moments are "
                    "given, c20 is not",
    "not_covered": "outside the minimum separation and the two targets have no value: a pair without an infall minimum below 10 Mpc/h",
    "no_infall_minimum": "[pair] the emulated m10 has no minimum inside 6 Mpc/h at this cosmology (dense pairs at low Omega_m: up to 0.177 "
                         "for LCDM and 0.198 for fRn1): no value below 10 Mpc/h and the outer zone alone at 10-43 Mpc/h; losing the minimum is "
                         "a jump of up to 2.6 % in m_sum at 10-43 Mpc/h in one small step of Omega_m",
    "held": "cells of a pair of two new samples below 2.12 Mpc/h that carry the edge pair's m_pm",
    "clipped": "cells the guard moved to a factor 4.4 of the edge pair's m_pm: a bound, not a prediction",
    "m10_held": "cells where the m10 continuation carries the edge pair's m10 (below 2.12 Mpc/h for every pair with a new sample): c20 there "
                "mixes that m10 with the m20 given here",
    "m10_clipped": "haloemu: cells where the m10 continuation's guard clipped m10 (vel_nbar_pt_m10's `clipped` of the same call); c20 there "
                   "uses a bounded m10",
    "b2_pair": "[pair] the b^2 that divides the targets; for fRn1 the LCDM twin's (norm 'lcdm'), NOT b1's",
}
LIMITS = (
    "two new samples inside 2 Mpc/h are held and stay unreliable (large worst cells and cosmologies); c02 of two new samples inside 10 Mpc/h is "
    "17-40 % off at the fiducials; the rebuilt c20 of any pair with a new sample is not usable inside 10 Mpc/h",
    f"samples sparser than lg n = {LGN_EXTRAP_VALIDATED} are served to {LGN_EXTRAP_MIN} but NOT VALIDATED; sparser than {LGN_EXTRAP_MIN} raises",
    "f(R) at the weak end of the design does not go over to LCDM (ACCURACY['fRn1']['weak_field_end'])",
    "the m_dif offset beyond 130 Mpc/h (-0.7 ... -1.4 %, partly not understood)",
    "slopes in the parameters change suddenly where a shell crosses a node of the x grid (straight-line interpolation in ln x, 0.05 dex) or "
    "the infall minimum moves by a shell, and the curves jump where the minimum-separation mask moves by a shell or the infall minimum is lost: "
    "fine for sampling, not for numerical derivatives",
    "the slope length 8 and the hold were chosen from the three fiducials (which share their seeds) and the pretended edges of the training "
    "cosmologies; no independent data exist beyond the trained edge",
    "errors shared by all training cosmologies (the same five seeds, one correction; an F5 test gives 0.3-2 % at 2-10 Mpc/h) are seen by "
    "neither the leave-one-out nor the fiducial test",
    "pairs INSIDE the minimum-separation mask exist in the data (the first masked shell holds 6-16 % of the pairs of the first shell outside, "
    "with second moments 2.5-4.7 times lower): no value is served there (USER 2026-11-27: keep the mask for now)")
REVIEW = ("independent review of 2026-11-27 (three reviewers: the f(R) training, the continuation, the call path; ptbackbone "
          "reports/REVIEW_MSUM_MDIF_FR_20261127.md): f(R) retrained (the difference only where both runs are measured), the continuation "
          "made to start on the edge curve (slope over 8 samples) with the hold for two new samples below 2.12 Mpc/h, no cell outside the "
          "minimum separation lost (m10_no_value, continued_inward); left open: the m_dif offset beyond 130 Mpc/h (A-4), the weak-field end "
          "(C-3), sudden slope changes (C-6), the guard beyond 5 Mpc/h (B-5). The LCDM v0 emulators had their own review on 2026-11-26. "
          "The emulators as served in haloemu have had no review of their own")
TRAINING = {"LCDM": "ptbackbone scripts/vel_msum_mdif_emulate.py --loo all at commit 7457546 (clean tree), Slurm 12432459",
            "fRn1": "ptbackbone scripts/vel_msum_mdif_emulate_fR.py --loo all, Slurm 12441864 (2026-11-27), on a tree at c00167f with modified "
                    "scripts: the training script's sha256 recorded in summary_fRn1.json (b8bd4fed...) equals the file committed at f3bfe61 and "
                    "6a0f446; scripts/vel_msum_mdif_predict.py changed after the start only in EXTRAP_K, R_HOLD and comments (ptbackbone "
                    "PROGRESS 3267-3269). Accepted and recorded (USER 2026-11-27)"}
RangeError = V.RangeError


# ---------------------------------------------------------------- ptbackbone's MsumMdif, built from the stored objects
class _TwinBias:
    """The LCDM twin's b1 the fRn1 call path needs, without the m10 composition: ``predict(th4)["b1"]`` is
    ``VelThr.predict(th4)["b1"]`` (= ``VelThr.backbone(th4, "tabemu")``) and ``predict_levels(th4, lg)["b1"]`` is
    ``VelThr.predict_levels(th4, lg)["b1"]`` (its first lines), on the LCDM m10 predictor ``P`` (the emulated tables' anchor)."""

    def __init__(self, P):
        self.P = P

    def predict(self, theta):
        b1, _ = self.P.backbone(np.asarray(theta, float), "tabemu")
        return {"b1": b1}

    def predict_levels(self, theta, lg_nbar):
        th = np.asarray(theta, float)
        lg = np.atleast_1d(np.asarray(lg_nbar, float))
        c, new = VX.clip_levels(lg, self.P.lg_nbar, VP.LGN_EXTRAP_MIN_BY_MOMENT["m10"])
        b_tr, _ = self.P.backbone(th, "tabemu")
        b = b_tr[c].copy()
        if new.any():
            b[new] = VX.bias_of_levels(self.P.bias, self.P.gravity, th, lg[new], source="tabemu")[0]
        return {"b1": b}


class _M10Proxy:
    """The released m10 predictor (``vel_nbar_pt_m10``'s ``VelThr``) as ``MsumMdif.m10``, remembering the `clipped` mask of its last
    ``predict_levels`` (MsumMdif passes on `held` as `m10_held` only)."""

    def __init__(self, P):
        self._P = P
        self.last_clipped = None

    def __getattr__(self, name):
        return getattr(self._P, name)

    def predict_levels(self, theta, lg_nbar, *a, **kw):
        o = self._P.predict_levels(theta, lg_nbar, *a, **kw)
        self.last_clipped = np.asarray(o["clipped"], bool).copy()
        return o


class _MsumMdifBytes(MM.MsumMdif):
    """ptbackbone's ``MsumMdif`` built from the trained files stored with the released emulator instead of a path, and from the
    released m10 emulator instead of ``VelThr("m10", gravity)``. ``predict``, ``predict_levels`` and everything they call are
    ptbackbone's, unchanged; only the constructor differs: it is ``MsumMdif.__init__`` with ``np.load(path)`` reading the stored bytes,
    ``self.m10`` the released m10 predictor and, for fRn1, ``self.m10_lcdm`` the LCDM twin's bias (:class:`_TwinBias`)."""

    def __init__(self, gravity: str, npz_lcdm: bytes, npz_fr: bytes = None, m10=None, m10_lcdm=None):
        if gravity not in GRAVITIES:
            raise ValueError(f"gravity is 'LCDM' or 'fRn1', got {gravity!r}")
        self.gravity = gravity
        z = np.load(io.BytesIO(npz_lcdm))
        self.L = {k: z[k] for k in LAYOUT_KEYS}
        self.r, self.pi, self.pj = z["r"], z["pi"], z["pj"]
        self.r_infall_max = float(z["r_infall_max"])
        self.blocks = self._load(z)
        self.diff = None
        if gravity == "fRn1":                                              # the difference blocks, on the LCDM layout
            zf = np.load(io.BytesIO(npz_fr))
            for k in ("xn", "keep_in", "P_IN", "P_FIX", "j_lo", "j_core", "hand"):
                assert np.array_equal(zf[k], z[k]), f"the f(R) file was built on another layout ({k})"
            self.diff = self._load(zf)
            self.norm = str(zf["norm"]) if "norm" in zf.files else "own"
            if self.norm == "lcdm":
                self.m10_lcdm = m10_lcdm
        self.m10 = m10
        assert np.allclose(self.m10.G["r"], self.r)


# ---------------------------------------------------------------- the released emulators
def _registry_of(obj):
    return TE._registry_of(obj)


def _check_npz(npz: bytes, gravity: str):
    d = np.load(io.BytesIO(npz))
    need = set(LAYOUT_KEYS) | {"pi", "pj", "r_infall_max"} | {f"{k}_{b}_cells" for k in ("sum", "dif") for b in MM.BLOCKS}
    missing = sorted(need - set(d.files))
    if missing:
        raise ValueError(f"the trained file lacks {missing}")
    if gravity == "fRn1" and str(d["norm"]) != "lcdm":
        raise ValueError(f"the fRn1 trained file divides by the {d['norm']!r} bias, not the LCDM twin's")
    if gravity == "LCDM" and "norm" in d.files:
        raise ValueError("the LCDM trained file carries an f(R) normalisation")
    return {"n_pairs": int(np.asarray(d["pi"]).size), "n_shells": int(np.asarray(d["r"]).size), "models": [int(m) for m in d["models"]]}


def measured_validity(continuation):
    """The ``validity["continuation"]`` of a call with ``continuation="measured"``: the text of the continuation in use (it still
    serves m10, m02 and the higher moments about zero) with the measured rule of c20 and m20 added."""
    return dict(continuation, name="measured",
                measured=dict(CM.VALIDITY, marks="for pairs with a sample beyond the trained edge: c20 and m20 follow the measured "
                              "rule in every cell; `held` and `clipped` describe m02 only; `c20_caution` is the mark of the pair of "
                              "trained samples the pair is clipped to, or c20 not positive, or r < 3 Mpc/h; the counts in `n_cells` are "
                              "of the returned values (all pairs of the call)"))


class VelNbarPTMsumMdifEmulator(ArtifactIO):
    """``vel_nbar_pt_msum_mdif``: the two second-moment targets of the 406 density-threshold pairs on the 59 grid59 shells (one
    gravity), holding ptbackbone's trained file (bytes; the fRn1 entry reads the LCDM entry's file at prediction time). ``predict``
    returns ptbackbone's ``MsumMdif`` dictionary (msum, mdif, m20, m02, c20, c02, m10 [n_pair, 59] and every mask) with the keys of
    the other velocity labels added; see the module text. ``vel_nbar_pt_c20`` and ``vel_nbar_pt_c02`` read it."""

    LABEL = LABEL
    redshift = REDSHIFT
    coord_name = "r"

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

    def _init_transient(self):
        self._registry = None
        self._obj = None
        self._results = collections.OrderedDict()
        self._lock = threading.RLock()

    # ---- persistence: the predictor and the kept results are rebuilt on demand; the registry handle is not stored
    def __getstate__(self):
        st = dict(self.__dict__)
        for k in ("_registry", "_obj", "_results", "_lock"):
            st.pop(k, None)
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        self._init_transient()

    def bind_registry(self, registry):
        """Called by ``Registry.load``: the registry this emulator reads vel_nbar_pt_m10, tabemu_pt and (fRn1) its LCDM entry from."""
        self._registry = registry

    # ---- inputs read at prediction time
    def m10_emulator(self, gravity: str = None):
        return _registry_of(self).load(M10_LABEL, gravity or self.gravity, self.redshift)

    def lcdm_npz(self) -> bytes:
        if self.gravity == "LCDM":
            return self.npz
        lcdm = _registry_of(self).load(LABEL, "LCDM", self.redshift)
        if lcdm.npz_sha256 != self.lcdm_npz_sha256 or hashlib.sha256(lcdm.npz).hexdigest() != self.lcdm_npz_sha256:
            raise RuntimeError(f"{LABEL}/LCDM does not hold the LCDM file this fRn1 entry was released with ({self.lcdm_npz_sha256[:12]})")
        return lcdm.npz

    def _activate_tables(self):
        for g in sorted({"LCDM", self.gravity}):
            TE.released(self, g, self.redshift)

    def predictor(self) -> _MsumMdifBytes:
        """ptbackbone's ``MsumMdif`` on the stored files and the released m10 emulator (built once per loaded emulator)."""
        with self._lock:
            if self._obj is None:
                if hashlib.sha256(self.npz).hexdigest() != self.npz_sha256:
                    raise RuntimeError("the stored trained file does not match its recorded sha256")
                self._activate_tables()
                m10 = _M10Proxy(self.m10_emulator().predictor(True))
                twin = _TwinBias(self.m10_emulator("LCDM").predictor(True)) if self.gravity == "fRn1" else None
                self._obj = _MsumMdifBytes(self.gravity, self.lcdm_npz(), self.npz if self.gravity == "fRn1" else None, m10=m10,
                                           m10_lcdm=twin)
            return self._obj

    # ---- grids
    @property
    def r(self):
        return np.asarray(np.load(io.BytesIO(self.npz))["r"], dtype=np.float64)

    @property
    def coord(self):
        return self.r

    @property
    def r_edges(self):
        return self.m10_emulator().r_edges

    @property
    def lg_nbar(self):
        return self.m10_emulator().lg_nbar

    @property
    def levels(self):
        return self.m10_emulator().levels

    @property
    def pair_i(self):
        return np.asarray(np.load(io.BytesIO(self.npz))["pi"], dtype=np.int64)

    @property
    def pair_j(self):
        return np.asarray(np.load(io.BytesIO(self.npz))["pj"], dtype=np.int64)

    @property
    def theta_lo(self):
        return self.m10_emulator().theta_lo

    @property
    def theta_hi(self):
        return self.m10_emulator().theta_hi

    @property
    def version(self):
        return str(self.meta.get("version") or VERSION)

    @property
    def training_models(self):
        return list(self.npz_record["models"])

    # ---- the call
    @staticmethod
    def _refuse_keywords(tables, linear_pk, twin_linear_pk, far_line, return_var):
        if return_var:
            raise NotImplementedError("the second-moment emulators serve no predictive variance (return_var=True); the accuracy is in "
                                      "validity['accuracy']")
        if far_line is not None:
            raise ValueError("far_line is a keyword of vel_nbar_pt_m10; the second-moment emulators take m10 as served (with its correction)")
        if linear_pk is not None or twin_linear_pk is not None:
            raise ValueError("linear_pk is not served by the second-moment emulators: " + TABLES_NOTE)
        if TE.table_source(tables) != "emulated":
            raise ValueError(f"tables={tables!r} is not served by the second-moment emulators: " + TABLES_NOTE)

    def _raw(self, th, lgn):
        """ptbackbone's dictionary at theta (and the samples), kept in memory for the last few calls (shared by c20 and c02)."""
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
                zeros = np.zeros(np.shape(o["m20"]), bool)
                o.update({"extrapolated": np.zeros(n, bool), "pair_extrapolated": np.zeros(npair, bool), "clipped_level": np.arange(n),
                          "clipped": zeros.copy(), "held": zeros.copy(), "m10_held": zeros.copy(), "m10_clipped": zeros.copy(),
                          "beyond_validated": np.zeros(n, bool)})
            else:
                P.m10.last_clipped = None
                o = P.predict_levels(th, lgn)
                o["m10_clipped"] = P.m10.last_clipped.copy()
            o = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v) for k, v in o.items()}
            for v in o.values():
                if isinstance(v, np.ndarray):
                    v.setflags(write=False)
            self._results[key] = o
            while len(self._results) > _CACHE_SIZE:
                self._results.popitem(last=False)
            return o

    def clear_results(self):
        """Forget the results kept in memory."""
        with self._lock:
            self._results.clear()

    def _validity(self, o, moment, label, lgn):
        n_new = int(np.asarray(o["extrapolated"]).sum())
        beyond = int(np.asarray(o["beyond_validated"]).sum())
        val = {"version": self.version, "label": label, "moment": moment, "definition": DEFINITION.get(moment),
               "units": UNITS.get(moment), "gravity": self.gravity, "kind": "pt_threshold_velocity_second_moments",
               "method": METHOD, "training_set": "models 1-64, 69-72 (68 cosmologies, 5 boxes each)", "training_models": self.training_models,
               "n_train": len(self.training_models), "training_run": TRAINING[self.gravity], "held_out": "none",
               "seed_correction": SEED_CORRECTION, "tables": TABLES_NOTE,
               "lg_nbar_window": [float(np.min(self.lg_nbar)), float(np.max(self.lg_nbar))],
               "lg_nbar_extrapolation_floor": LGN_EXTRAP_MIN, "lg_nbar_validated_floor": LGN_EXTRAP_VALIDATED,
               "r_window_Mpc_h": [float(self.r_edges[0]), float(self.r_edges[-1])], "r_shells": int(self.r.size),
               "accuracy": ACCURACY[self.gravity] if self.gravity == "LCDM" else {"LCDM_part": ACCURACY["LCDM"], **ACCURACY["fRn1"]},
               "continuation": dict(CONTINUATION, used=bool(n_new), n_new_samples=n_new, n_samples_beyond_validated=beyond),
               "masks": MASKS, "n_cells": {k: int(np.asarray(o[k], bool).sum()) for k in MASK_KEYS if k in o},
               "limits": list(LIMITS), "review": REVIEW,
               "inputs": {"m10": M10_LABEL, "m10_version": (self.m10_emulator().meta or {}).get("version"), "bias": "b_nbar_pt's files (through "
                          "vel_nbar_pt_m10)", "tables": "tabemu_pt", "trained_file_sha256": self.npz_sha256,
                          "lcdm_trained_file_sha256": self.lcdm_npz_sha256},
               "ptbackbone_commit": PTBACKBONE_COMMIT, "ptbackbone_call": "MsumMdif.predict" if lgn is None else "MsumMdif.predict_levels",
               "theta_window": {"lo": self.theta_lo.tolist(), "hi": self.theta_hi.tolist(), "keys": list(self.theta_keys)}}
        if moment == "c20":
            val["caution"] = ("c20 = m20 - m10^2 is a small difference of large numbers where m10^2 > 2 c20 (`c20_caution`): use m20 and m10 there; "
                              "c20 has no value where the rebuilt value is not positive (`c20_not_positive`) or m10 has none (`m10_no_value`)")
        if moment == "c02":
            val["caution"] = "c02 = m02 is NaN where m02 is not positive (`c02_not_positive`); `m02` itself is returned as it comes"
        return val

    def predict(self, theta, *, lg_nbar=None, pairs=None, extrapolate=None, tables="emulated", seed_debias=None, return_var=False,
                threads=1, far_line=None, linear_pk=None, twin_linear_pk=None, moment=None, label=None, continuation=None):
        """ptbackbone's ``MsumMdif.predict(theta)`` (no ``lg_nbar``: the 406 pairs of the 28 trained levels) or
        ``MsumMdif.predict_levels(theta, lg_nbar)`` (every pair i <= j of the requested samples: trained levels within 0.003 dex, or
        sparser than the trained edge down to lg n = -7.38, TESTED TO -6.031 ONLY, NOT VALIDATED BEYOND), at ONE cosmology. Returns
        every key of MsumMdif and ``moment``, ``cube`` (of ``moment``, when given), ``r_edges``, ``pair_keys``, ``levels`` (-1 for a
        new sample), ``b1E`` (= ``b1``), ``m10_clipped``, ``units``, ``definition``, ``validity``, ``theta``, ``theta_keys``,
        ``gravity``, ``redshift``, ``route``, ``r_convention``, ``kind``; the 406-pair call also returns zero ``extrapolated``,
        ``pair_extrapolated``, ``held``, ``clipped``, ``m10_held``, ``m10_clipped``, false ``beyond_validated`` and ``clipped_level``.
        ``pairs=(i, j)``: selected pairs of the samples; ``extrapolate=False``: refuse a sample beyond the trained edge.
        ONLY ``tables="emulated"`` (module text): ``tables="runtime"``, ``linear_pk``, ``far_line`` raise; ``seed_debias`` is inert;
        ``return_var`` raises. ``continuation``: None or "measured" (the default since 2026-12-08,
        :mod:`.continuation_measured`): c20 of a pair with a sample beyond the trained edge is the c20 of the pair with that
        sample replaced by the edge, times a ratio measured in the fiducial boxes; m20 = c20 + m10^2 with the served m10; msum,
        mdif and their logarithms follow; m10 and m02 keep ptbackbone's continuation. "rule": ptbackbone's continuation for
        every quantity, as served until then, bit for bit (the module text and ``validity["continuation"]`` describe it)."""
        rule = CM.check(continuation)
        self._refuse_keywords(tables, linear_pk, twin_linear_pk, far_line, return_var)
        th = np.array(self._theta(theta), dtype=np.float64)
        self.m10_emulator()._refuse_outside(th)
        lgn = None
        if lg_nbar is not None:
            lgn = np.array(lg_nbar, dtype=np.float64)
            if lgn.ndim != 1:
                raise ValueError(f"lg_nbar is a list of number densities (one dimension), got shape {lgn.shape}")
            if lgn.size == 0:
                raise ValueError("lg_nbar is empty: give at least one sample (log10 of the number density in (h/Mpc)^3), or leave lg_nbar "
                                 "unset for the 406 pairs of the 28 trained levels")
            if not np.all(np.isfinite(lgn)):
                raise ValueError("lg_nbar must be finite (log10 of the number density in (h/Mpc)^3)")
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
            self._measured_c20(th, out, lg_s, np.asarray(out["pair_i"], int), np.asarray(out["pair_j"], int))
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
                    "units": UNITS.get(moment, UNITS["m20"]), "definition": DEFINITION.get(moment),
                    "validity": self._validity(o, moment, label or LABEL, lgn), "theta": th, "theta_keys": tuple(self.theta_keys),
                    "gravity": self.gravity, "redshift": float(self.redshift), "route": "pt_threshold_velocity_second_moments",
                    "kind": "bin averages", "r_convention": "bin (r^2-weighted averages over halocat's 59 grid59 shells; r = the shell centres "
                                                            "of the training data)"})
        if measured:
            out["validity"]["continuation"] = measured_validity(out["validity"]["continuation"])
        if moment is not None:
            M = np.asarray(out[moment], float)
            cube = np.full((n, n, M.shape[1]), np.nan)
            cube[pi, pj] = M
            cube[pj, pi] = M
            out["cube"] = cube
        return out

    def _measured_c20(self, th, out, lg_s, pi, pj):
        """In place: m20, c20, msum, mdif (and their logarithms, ``c20_not_positive`` and ``c20_caution``) of the pairs with a
        sample beyond the trained edge, from the c20 of the pair of trained samples they are clipped to and the measured ratio.
        ``c20_caution`` of these pairs: the trained pair's own mark, or c20 not positive, or r below the tested 3 Mpc/h."""
        trained = self._raw(th, None)
        row = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(np.asarray(trained["pair_i"], int), np.asarray(trained["pair_j"], int)))}
        clip = np.asarray(out["clipped_level"], int)
        new = np.asarray(out["extrapolated"], bool)
        rows = np.flatnonzero(new[pi] | new[pj])
        if rows.size == 0:
            return
        base_rows = np.array([row[(min(clip[pi[k]], clip[pj[k]]), max(clip[pi[k]], clip[pj[k]]))] for k in rows])
        m10 = np.asarray(out["m10"], float)[rows]
        m02 = np.asarray(out["m02"], float)[rows]
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            base = np.asarray(trained["m20"], float)[base_rows] - np.asarray(trained["m10"], float)[base_rows] ** 2
            c20 = base * np.exp(CM.pair_ln_ratio("c20", lg_s[pi[rows]], lg_s[pj[rows]], np.asarray(out["r"], float)))
            has = np.isfinite(np.asarray(out["m20"], float)[rows]) & np.isfinite(m10)      # cells that had a value keep one
            m20 = np.where(has, c20 + m10**2, np.nan)
            old = {k: np.asarray(out[k], float)[rows] for k in ("msum", "mdif")}
            fresh = {"msum": m20 + m02, "mdif": m20 - m02}
            for k in ("msum", "mdif"):
                key = f"ln_{k}_b2"
                if key in out:
                    shifted = np.asarray(out[key], float)[rows] + np.log(fresh[k] / old[k])
                    out[key] = np.array(out[key], float)
                    out[key][rows] = np.where(np.isfinite(shifted), shifted, np.nan)
                out[k] = np.array(out[k], float)
                out[k][rows] = fresh[k]
            positive = has & (c20 > 0.0)
        out["m20"] = np.array(out["m20"], float)
        out["m20"][rows] = m20
        out["c20"] = np.array(out["c20"], float)
        out["c20"][rows] = np.where(positive, c20, np.nan)
        if "c20_not_positive" in out:
            out["c20_not_positive"] = np.array(out["c20_not_positive"], bool)
            out["c20_not_positive"][rows] = has & ~positive
        if "c20_caution" in out:
            untested = (np.asarray(out["r"], float) < CM.R_TESTED_FROM)[None, :]
            out["c20_caution"] = np.array(out["c20_caution"], bool)
            out["c20_caution"][rows] = has & (~positive | np.asarray(trained["c20_caution"], bool)[base_rows] | untested)

    def _theta(self, theta):
        return as_vector(theta, self.theta_keys)

    def predict_cov(self, theta, *, seed_debias=None):
        raise NotImplementedError("the second-moment emulators serve no covariance")


class _SecondMomentEmulator(ArtifactIO):
    """``vel_nbar_pt_c20`` / ``vel_nbar_pt_c02`` (one gravity): a small released object that reads ``vel_nbar_pt_msum_mdif`` at
    prediction time and returns its dictionary with the label's moment under its name and its ``cube`` [n, n, 59]."""

    MOMENT = ""
    LABEL = ""
    redshift = REDSHIFT
    coord_name = "r"

    def __init__(self, *, gravity: str, meta: dict):
        if gravity not in GRAVITIES:
            raise ValueError(f"gravity must be one of {GRAVITIES}, got {gravity!r}")
        self.gravity = str(gravity)
        self.meta = dict(meta)
        self.theta_keys = THETA_KEYS[self.gravity]
        self._registry = None

    def __getstate__(self):
        st = dict(self.__dict__)
        st["_registry"] = None
        return st

    def __setstate__(self, st):
        st.setdefault("_registry", None)
        self.__dict__.update(st)

    def bind_registry(self, registry):
        self._registry = registry

    def source(self) -> VelNbarPTMsumMdifEmulator:
        """The released ``vel_nbar_pt_msum_mdif`` of this gravity (the trained files)."""
        return _registry_of(self).load(LABEL, self.gravity, self.redshift)

    def m10_emulator(self):
        return self.source().m10_emulator()

    def table_emulator(self):
        """The released table emulator of this gravity (``tabemu_pt``), put in use."""
        return TE.released(self, self.gravity, self.redshift)

    @property
    def r(self):
        return self.source().r

    @property
    def coord(self):
        return self.source().r

    @property
    def r_edges(self):
        return self.source().r_edges

    @property
    def lg_nbar(self):
        return self.source().lg_nbar

    @property
    def levels(self):
        return self.source().levels

    @property
    def pair_i(self):
        return self.source().pair_i

    @property
    def pair_j(self):
        return self.source().pair_j

    @property
    def theta_lo(self):
        return self.source().theta_lo

    @property
    def theta_hi(self):
        return self.source().theta_hi

    @property
    def training_models(self):
        return self.source().training_models

    @property
    def version(self):
        return str(self.meta.get("version") or VERSION)

    def predict(self, theta, **kw):
        """The dictionary of ``vel_nbar_pt_msum_mdif.predict`` with this label's moment under its name and its ``cube``; the keywords
        are those of :meth:`VelNbarPTMsumMdifEmulator.predict` (ONLY ``tables="emulated"``)."""
        for k in ("moment", "label"):
            if k in kw:
                raise TypeError(f"{self.LABEL}.predict() got an unexpected keyword {k!r}")
        return self.source().predict(theta, moment=self.MOMENT, label=self.LABEL, **kw)

    def predict_cov(self, theta, *, seed_debias=None):
        raise NotImplementedError("the second-moment emulators serve no covariance")


class VelNbarPTC20Grid59Emulator(_SecondMomentEmulator):
    """``vel_nbar_pt_c20`` (since 2026-11-27): the radial pairwise velocity dispersion c20 = m20 - m10^2 [(km/s)^2] of the 406
    density-threshold pairs on the 59 grid59 shells, rebuilt from ptbackbone's second-moment emulators (v3-grid59) and
    ``vel_nbar_pt_m10``; returns also msum, mdif, m20, m02, c02, m10 and every mask. ONLY ``tables="emulated"``. The v5 emulator on
    37 shells is ``vel_nbar_pt_c20_mixed37``."""

    MOMENT = "c20"
    LABEL = LABELS["c20"]


class VelNbarPTC02Grid59Emulator(_SecondMomentEmulator):
    """``vel_nbar_pt_c02`` (since 2026-11-27): the second moment of one transverse pairwise velocity component c02 = m02 [(km/s)^2]
    of the 406 density-threshold pairs on the 59 grid59 shells, from ptbackbone's second-moment emulators (v3-grid59); returns also
    msum, mdif, m20, m02, c20, m10 and every mask. ONLY ``tables="emulated"``. The v5 emulator on 37 shells is
    ``vel_nbar_pt_c02_mixed37``."""

    MOMENT = "c02"
    LABEL = LABELS["c02"]


EMULATOR_CLASSES = {"c20": VelNbarPTC20Grid59Emulator, "c02": VelNbarPTC02Grid59Emulator}

__all__ = ["VelNbarPTMsumMdifEmulator", "VelNbarPTC20Grid59Emulator", "VelNbarPTC02Grid59Emulator", "EMULATOR_CLASSES", "LABEL", "LABELS",
           "M10_LABEL", "VERSION", "PTBACKBONE_COMMIT", "LGN_EXTRAP_MIN", "LGN_EXTRAP_VALIDATED", "UNITS", "DEFINITION", "PAIR_KEYS",
           "SAMPLE_KEYS", "MASK_KEYS", "SEED_CORRECTION", "TABLES_NOTE", "METHOD", "ACCURACY", "CONTINUATION", "MASKS", "LIMITS", "REVIEW",
           "TRAINING", "RangeError"]
