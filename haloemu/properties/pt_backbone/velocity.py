"""The released density-threshold velocity emulators ``vel_nbar_pt_m10``, ``vel_nbar_pt_c20`` and ``vel_nbar_pt_c02`` (LCDM and
fRn1, z = 0.25): ptbackbone's velthr (USER 2026-11-17: "transplant velthr v5 m10 c20 c02 into haloemu"; USER 2026-11-23:
"transplant the new version of m10 emulators to haloemu; don't forget the mass-extrapolation part").

TWO RADIAL GRIDS SINCE 2026-11-23. ``vel_nbar_pt_m10`` is velthr-m10-v6-grid59 on halocat's 59 grid59 shells (0.05-dex shells
from 0.5 to 50 Mpc/h, then 19 shells 5.4375 Mpc/h wide to 153.31; 13 shells below 2.12 Mpc/h). ``vel_nbar_pt_c20`` and
``vel_nbar_pt_c02`` are still velthr v5 on the 37 mixed37 shells, unchanged. The m10 emulator of v5 on the 37 mixed37 shells
is kept as ``vel_nbar_pt_m10_mixed37`` because ``vel_massbin_c20`` needs m10 on c20's shells; it is not the current m10.

SINCE 2026-11-27 the labels ``vel_nbar_pt_c20`` and ``vel_nbar_pt_c02`` serve the second moments on the 59 grid59 shells
(ptbackbone's emulators of ln[(m20 +- m02) / b^2], v3-grid59: :mod:`.velocity_second`, label ``vel_nbar_pt_msum_mdif``). The v5
emulators of this module on the 37 mixed37 shells are kept, byte for byte, as ``vel_nbar_pt_c20_mixed37`` and
``vel_nbar_pt_c02_mixed37`` (classes :class:`VelNbarPTC20Mixed37Emulator`, :class:`VelNbarPTC02Mixed37Emulator`); with
``vel_nbar_pt_m10_mixed37`` they are the complete 37-shell set of 2026-11-17. Where this module says c20 and c02 below, it means
these kept v5 emulators. ``vel_massbin_c20`` no longer reads ``vel_nbar_pt_m10_mixed37``.

Written for haloemu: the thin layer between haloemu's suite of released emulators and the copied ptbackbone code
(:mod:`.velthr_emulator`, :mod:`.velthr_model` and what they import). The algorithm is ptbackbone's; this module stores the
trained files inside haloemu's emulator objects, builds ptbackbone's ``Saved`` predictor from them (:class:`_SavedBytes`), builds
the backbone tables at any cosmology (:func:`runtime_velocity_tables`: ptbackbone stores them per simulation and has no runtime
path for them; :func:`tables_from_arrays` is its ``Tables.load`` with the file reads replaced by arrays), caches them and shapes
the returned dictionaries.

What they serve
---------------
The pairwise velocity moments of the 406 pairs (i <= j) of the 28 cumulative density-threshold samples of ``b_nbar_pt`` and
``xi_hh_nbar_pt`` (lg n = -2.905 ... -5.542, densest first), as r^2-weighted averages over the shells of the moment's grid (c20,
c02: the 37 shells of halocat's mixed37 grid, 0.5 ... 152.7 Mpc/h, 5 shells below 2.12 Mpc/h, logarithmic to 21.35, then
5.47 Mpc/h wide; m10: the 59 shells of halocat's grid59, above):

    m10  the mean radial pairwise velocity <v_r> [km/s] (negative: infall),
    c20  the radial dispersion <v_r^2> - <v_r>^2 [(km/s)^2],
    c02  the second moment of one transverse component <v_t^2> [(km/s)^2] (its mean is zero),

each M = T (M_ref + S D) + (1 - T) M_PT: M_PT the one-loop LPT backbone (velocileptors, the lattice correction) at the emulated
bias b1E, alpha0 of ``b_nbar_pt``'s trained files and an emulated nuisance vector; M_ref a reference (m10: M_PT blended into
linear theory below 16-40 Mpc/h; c20, c02: linear theory); S = u sigma_u (m10) or 2 u^2 sigma_u^2 (c20, c02), u = aHf; D the
small-scale factor, emulated across cosmologies (noise-weighted principal components with K = 20 plus a Gaussian process per
cell for the cells few cosmologies measure); T the hand-over (m10: 60-80 Mpc/h; c20, c02: 50-65). fRn1 = the LCDM emulators at
theta[:4] plus emulators of the matched f(R) - LCDM differences, with the f(R) velocity tables corrected for the
scale-dependent growth rate f(k) (m10: the IR-damped linear increments, route F1ir; c20, c02: the Gaussian Zel'dovich-level
increments, route F1za). Cells measured by fewer than 3 training cosmologies are not emulated: NaN, flagged in
``not_emulated`` (c20, c02: 28 cells for LCDM, 83 for fRn1, in the first shells of the sparsest pairs; m10 on grid59: 1571 and
1607, the same cells at every cosmology: the training data on grid59 are masked inside each training cosmology's minimum pair
separation, and these are the cells left to fewer than 3 of them).

m10 only, since 2026-11-25 (independent review of that day, USER decision): NO VALUE INSIDE THE MINIMUM PAIR SEPARATION OF THE
REQUESTED COSMOLOGY. The emulator's own empty cells are a fixed set, smaller than any one cosmology's excluded zone, so numbers
came back in cells where two haloes of the samples cannot both sit (593 / 680 / 557 cells at the LCDM / F5 / F6 fiducials). Now
every cell whose lower edge lies below r_min = 0.95 r_c of the pair's heavier (sparser) sample at the requested cosmology is NaN
and flagged in ``inside_r_min``; ``r_c`` [n_sample] is 0.96 R_vir (Bryan & Norman 1998) of each sample's abundance-matched mass
cut of the bias anchor (ptbackbone ``VelThr.exclusion``, with halocat's ``velocity_grids``; halocat itself takes the cut from the
catalogues, which do not exist at a new cosmology). So the empty cells of m10 are of two kinds: ``not_emulated`` (the fixed set)
and ``inside_r_min`` (the requested cosmology's; it contains most of the first kind). Limits: over the 68 training cosmologies
r_c is +1.4 per cent (-1 to +13) against halocat's for LCDM and -0.6 per cent (-7 to +20) for fRn1, and a pair's first returned
shell moves by at most one shell; LCDM never returns a cell halocat masks (and gives up a median of 30 cells per cosmology that
halocat keeps); fRn1 returns a median of 15 cells per cosmology that halocat masks (111 at F5), because the f(R) mass function is
not in the cut (ptbackbone reports/REVIEW_M10_GRID59_20261125.md, 2.1).

m10 only: the straight-line correction of the large scales (ptbackbone ``Settings.far_line``, USER 2026-11-23). Above
r0 = 43 Mpc/h the M_PT of the hand-over is divided by 1 - s (r - r0) / 100, s = c0 + c1 l + c2 l^2 with l = lg n + 4 of the
pair's sparser sample; the four coefficients were fitted to the training cosmologies' mean residual of the backbone and are in
the trained file's settings. M_ref, D and the nuisance are untouched, so the moment changes only where the hand-over lets M_PT
in (above 60 Mpc/h). It is ON by default (USER 2026-11-24 and again 2026-11-25); ``predict(theta, far_line=False)`` composes
without it and equals ptbackbone's emulator file without the correction (the two trained files differ in that setting only).
Since 2026-11-25 there is ONE correction for both gravities: the served fRn1 file carries the LCDM emulator's coefficients
(43, -0.01230958, -0.00455482, +0.00044415), so that the two emulators agree for a very weak f(R) field; until then the fRn1
coefficients were fitted to the fRn1 training set. Its standing (the same review): the coefficients were fitted to training
data that all share the factor from fiducial boxes 6-100; the fitted slope is 1.2-1.6 times the combined noise for dense
samples and below 1 for sparse ones; its uncertainty is about 0.6 / 0.9 / 1.0-1.5 per cent at 100 / 130 / 150 Mpc/h.

The backbone tables at theta and the linear P(k) of the bias anchor come, since 2026-11-19, from the released table emulator
``tabemu_pt`` (:mod:`.tabemu`, ptbackbone's tabemu: milliseconds; ``tables="emulated"``, the default, as in ptbackbone). With
``tables="runtime"`` they come, as until then, from :mod:`.runtime` (CAMB with the DEGRACE IC settings, velocileptors, the
lattice correction; the Hu-Sawicki growth for fRn1) plus, for fRn1, the f(k) increments of :mod:`.theory_fk_velocity` and
:mod:`.theory_fk_za`: about 40-70 s for a new theta, cached here (the three moments of one gravity share them). Ready-made
tables go to ``predict_from_tables``.
ptbackbone built its training tables from each simulation's own IC power spectrum, not from CAMB; ``predict(linear_pk=(k, P))``
takes a given z = 0 spectrum. At the fiducials the two spectra give moments that differ by a few tenths of a per cent (the
release record, analysis/pt_velocity_threshold_release_20261117_v1/).

Samples sparser than the trained edge (lg n < -5.542) are served on request, by ptbackbone's mass extrapolation of 2026-11-18
in its guarded form of 2026-11-20 (:mod:`.velthr_extrap`, :mod:`.velthr_predict`; copied again on 2026-11-23 from the branch
velthr-m10-grid59-20261121 at 0f0c682, where ``VelThr("m10", gravity)`` loads the m10 emulator served here by default, and on
2026-11-25 from master at 49ffc07): ``predict(theta, lg_nbar=[...])``, the keyword of ``xi_hh_nbar_pt``. The density limit
is per moment: c20 and c02 down to lg n = -6.031, the sparsest density the scheme was tested at (VALIDATED there); m10 down to
lg n = -7.38 (a mass cut of 10^15 Msun/h at the fiducials), of which only the part down to -6.031 is validated: between -6.031
and -7.38 m10 was CHECKED at the three fiducials (which share their phases) and accepted by the user on 2026-11-23, NOT
validated (``validity["extrapolation"]["checked"]`` says what the check found and where it fails; ``beyond_validated`` marks
the samples). The bias
of a new sample is the rule of the xi_hh extrapolation (the Tinker-anchored rule with the abundance-matched cut, joined to the bias
emulator at the edge), so xi and the velocities see the same b1; the moment of a pair with a new member is the emulator's own moment
continued in ln b1 of the new member, with the exponent measured over the k sparsest trained levels up to the edge at a fixed
partner (m10 and c20: k = 4; c02: k = 8; two new members: along one, then the other). The guard: the edge pair's value is held below
2.12 Mpc/h (one new member; two for m10) and below 5.04 Mpc/h (c20 and c02 with two new members); above, the ratio of the continued
moment to the edge pair's value is clipped into [1 / B, B], B per moment and class (``CLIP_B``), a sign change to M_edge / B. The
masks ``held`` and ``clipped`` say where; a clipped value is a bound, not a prediction. m10 since 2026-11-25: a pair with a
sample beyond the trained edge carries the large-scale correction of its edge pair, whatever the partner and the density (the
continuation is made on the curves without the correction and the edge pair's ratio with / without is applied afterwards; until
then the correction's step from level to level was continued too, to -5 per cent at 150 Mpc/h for two samples at lg n = -7.38);
and a new sample takes its own mass cut for the minimum pair separation. Samples sparser than the moment's limit
are refused (``xi_hh_nbar_pt`` keeps its own limit -7.5). Validated, down to -6.031, at the three 100-box fiducials at r >= 2.12
Mpc/h, where no cell is clipped
(ptbackbone reports/VEL_thr_MASSEXTRAP_20261118.md and VEL_thr_MASSEXTRAP_GUARD_20261120.md; the numbers are in
``validity["extrapolation"]``). The guard exists because the unguarded form ran away at 2.12-5 Mpc/h away from the fiducials (found
by this transplant's first record, 2026-11-19).

Units and conventions: r in Mpc/h; velocities in km/s (physical peculiar velocities at z = 0.25); lg n = log10 of the number
density in (h/Mpc)^3; theta = (Omega_m, h, n_s, S_8) for LCDM and (Omega_m, h, n_s, S_8, logf_R0) for fRn1; one cosmology per
call; a theta outside the training design raises. Training data: the five-box means of the 68 training cosmologies (models
1-64 and 69-72) carrying halocat's velocity seed correction, release v2-velslope for c20 and c02 (and the kept v5 m10) and
release vel59-ratio-v1 for m10 (the grid59 product); no correction at prediction time, ``seed_debias`` is accepted and inert;
compare with realisations 6-100 of the fiducial suites, never with boxes 1-5.
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import io
import json
import threading
from types import SimpleNamespace

import numpy as np

from haloemu.core.artifact import ArtifactIO
from haloemu.core.theta import as_vector

from . import runtime as RT
from . import tabemu as TE
from . import tabemu_api as API
from . import thrbias as TB
from . import velthr_emulator as VE
from . import velthr_extrap as VX
from . import velthr_model as VM
from . import velthr_predict as VP
from . import velthr_source as VS
from .theory_fk_velocity import pieces as fk_pieces
from .theory_fk_velocity import table_correction
from .theory_fk_za import za_tables
from .theory_linear import LinearTheory
from .theory_mg_growth import fr_growth_table, ratio_on

REDSHIFT = 0.25
GRAVITIES = ("LCDM", "fRn1")
MOMENTS = ("m10", "c20", "c02")
LABELS = {m: f"vel_nbar_pt_{m}" for m in MOMENTS}
THETA_KEYS = {g: tuple(k) for g, k in TB.THETA_KEYS.items()}
#: the bias emulator each velocity emulator was trained against (the files of ``b_nbar_pt``) and the velocity version
BIAS_VERSIONS = {"LCDM": "thr-v2.1", "fRn1": "thr-v2.3"}
VELOCITY_VERSION = "v5"                    # c20, c02 and the kept v5 m10 (vel_nbar_pt_m10_mixed37)
#: the velthr version and the radial grid of each velthr class of this module since 2026-11-23 (m10: v6-grid59 on 59 shells; c20,
#: c02: v5 on 37). Since 2026-11-27 the c20 and c02 classes serve the labels vel_nbar_pt_c20_mixed37 and vel_nbar_pt_c02_mixed37;
#: the labels vel_nbar_pt_c20 and vel_nbar_pt_c02 are the second moments on 59 shells (velocity_second)
VELOCITY_VERSIONS = {"m10": "v6-grid59", "c20": "v5", "c02": "v5"}
VELOCITY_GRIDS = {"m10": "grid59", "c20": "mixed37", "c02": "mixed37"}
#: the label that keeps the v5 m10 emulator on the 37 mixed37 shells, not the current m10 (an input of vel_massbin_c20 from
#: 2026-11-23 to 2026-11-27; since then part of the kept 37-shell set with vel_nbar_pt_c20_mixed37 and vel_nbar_pt_c02_mixed37)
LABEL_M10_MIXED37 = "vel_nbar_pt_m10_mixed37"
#: the labels that keep the v5 c20 and c02 emulators on the 37 mixed37 shells since 2026-11-27 (vel_nbar_pt_c20 and vel_nbar_pt_c02
#: are then the second moments on the 59 shells, haloemu.properties.pt_backbone.velocity_second)
LABEL_C20_MIXED37 = "vel_nbar_pt_c20_mixed37"
LABEL_C02_MIXED37 = "vel_nbar_pt_c02_mixed37"
#: ptbackbone's state the velocity code was first copied from (the last velthr commit of v5 is ec88536, c02's); five of the files
#: were copied again on 2026-11-23 from the branch velthr-m10-grid59-20261121 (PTBACKBONE_COMMIT_GRID59)
PTBACKBONE_COMMIT = "93997be"
PTBACKBONE_COMMIT_GRID59 = "0f0c682"
#: ptbackbone master after the independent review of velthr-m10-v6-grid59 (2026-11-25): velthr_predict, velthr_extrap and
#: velthr_settings were copied again at this commit; the commit a result of vel_nbar_pt_m10 names
PTBACKBONE_COMMIT_REVIEW = "49ffc07"
UNITS = {"m10": "km/s", "c20": "(km/s)^2", "c02": "(km/s)^2"}
DEFINITION = {"m10": "the mean radial pairwise velocity <v_r> (negative: infall)",
              "c20": "the radial pairwise velocity dispersion <v_r^2> - <v_r>^2",
              "c02": "the second moment of one transverse component of the pairwise velocity, <v_t^2> (its mean is zero)"}
SEED_CORRECTION = ("halocat's velocity seed-correction release v2-velslope on the five-box means of the training cosmologies: m10 "
                   "corrected by the fixed ratio C = <fiducial 6-100> / <fiducial 1-5> from 2.12 Mpc/h; c20, c02 by the ratio or, for "
                   "pairs whose sparser level has lg n >= -4.5, by the scaled offset; uncorrected below 2.12 Mpc/h")
SEED_CORRECTION_GRID59 = ("halocat's velocity seed-correction release vel59-ratio-v1 on the pooled five-box means of the training "
                          "cosmologies on the grid59 shells: m10 corrected by the fixed ratio C = <fiducial 6-100> / <fiducial 1-5> of the "
                          "LCDM fiducial (pooled sums) in the shells whose lower edge is at or above 2 Mpc/h (the first corrected shell is "
                          "2.23-2.51 Mpc/h); uncorrected below; the training data are masked inside each training cosmology's minimum "
                          "pair separation (lower edge below 0.95 r_c of the pair's sparser sample)")
SEED_RELEASES = {"mixed37": "v2-velslope", "grid59": "vel59-ratio-v1"}
LEVEL_SNAP_DEX = 3e-3
#: the mass extrapolation (ptbackbone ``ptbb.velthr.extrap`` / ``ptbb.velthr.predict``, 2026-11-18, guarded 2026-11-20; copied at
#: 3bbb57f): the scheme served per moment; the radius below which the edge pair's value is held, with one new member and with two; the
#: clip B of the ratio to the edge pair (one new member, two new members); the sparsest density served per moment (c20, c02: the
#: validated one, -6.031; m10: -7.38 since 2026-11-23, validated to -6.031 only)
EXTRAP_SERVED = dict(VX.SERVED)
R_HOLD = {m: float(v) for m, v in VX.R_HOLD.items()}
R_HOLD_TWO = {m: float(v) for m, v in VX.R_HOLD_TWO.items()}
CLIP_B = {m: tuple(float(x) for x in v) for m, v in VX.CLIP_B.items()}
LGN_EXTRAP_MIN = float(VP.LGN_EXTRAP_MIN)
LGN_EXTRAP_VALIDATED = float(VP.LGN_EXTRAP_VALIDATED)
LGN_EXTRAP_CHECKED_M10 = float(VP.LGN_EXTRAP_CHECKED_M10)
LGN_EXTRAP_MIN_BY_MOMENT = {m: float(v) for m, v in VP.LGN_EXTRAP_MIN_BY_MOMENT.items()}
#: the standard of a sample sparser than the validated density (ptbackbone's own words in validity["extrapolation"]["density_status"])
CHECKED_STATUS = "checked, accepted by the user 2026-11-23 (NOT validated)"
#: the limits of the guarded form, said in every result with a new sample (``validity["extrapolation_guard"]["limits"]``): per
#: moment since 2026-11-23 (GUARD_LIMITS); c20, c02 and the kept v5 m10 keep the text of 2026-11-20
GUARD_LIMITS_V5 = (
    "a cell flagged in `clipped` holds the end of the interval (the edge pair's value times or divided by B): a bound, not a prediction",
    "nothing is validated below 2.12 Mpc/h: a pair with a new member carries the edge pair's value there (40-600 per cent off the 95-box data "
    "at the fiducials); `held` flags those cells and, for c20 and c02 with two new members, the cells at 2.12-5.04 Mpc/h too",
    f"nothing is served beyond lg n = {LGN_EXTRAP_VALIDATED} (a sparser sample raises; xi_hh_nbar_pt keeps its own limit -7.5)",
    "the cause of the unstable slope of the continuation at 2.5-4.4 Mpc/h is not repaired: the guard bounds its effect",
    "the accuracy is measured at the three fiducials (no cell clipped there) and at pretended edges of the training cosmologies; beyond the "
    "trained edge there is no data at any other cosmology",
    "for c20 and c02 with two new members the served form is still worse than the edge pair's curve at 5-30 and 5-10 Mpc/h at the fiducials")
GUARD_LIMITS_M10 = (
    GUARD_LIMITS_V5[0],
    "nothing is validated below 2.12 Mpc/h: a pair with a new member carries the edge pair's value there (the 13 grid59 shells whose "
    "centres are below 2.12 Mpc/h; 10-23 per cent rms off the 95-box data at the fiducials over the cells outside the fiducials' own "
    "minimum pair separation); `held` flags those cells; the cells inside the minimum pair separation of the requested cosmology are "
    "NaN (`inside_r_min`)",
    f"VALIDATED down to lg n = {LGN_EXTRAP_VALIDATED} only (a mass cut of 10^14.6 Msun/h at the fiducials). Between {LGN_EXTRAP_VALIDATED} and "
    f"{LGN_EXTRAP_CHECKED_M10} (mass cuts 10^14.6 to 10^15) m10 is served after a check at the three fiducials that the user accepted on "
    "2026-11-23: CHECKED, NOT VALIDATED (the three fiducials share their phases, so they are not three independent tests; no other "
    f"cosmology was looked at; `beyond_validated` marks these samples). A sample sparser than {LGN_EXTRAP_CHECKED_M10} raises; the kept v5 "
    f"c20 and c02 (vel_nbar_pt_c20_mixed37, vel_nbar_pt_c02_mixed37) stop at {LGN_EXTRAP_VALIDATED}; the second moments on the 59 shells "
    f"(vel_nbar_pt_c20, vel_nbar_pt_c02, since 2026-11-27) are served to {LGN_EXTRAP_CHECKED_M10}, tested to {LGN_EXTRAP_VALIDATED} only; "
    "xi_hh_nbar_pt keeps its own limit -7.5",
    "what the check found for this emulator (ptbackbone's record of 2026-11-23, m10 of the auto pairs of two mass bins): [14.6, 14.8) the "
    "averages over 5-20 / 20-50 / 50-100 / 100-150 Mpc/h within 5 per cent, single shells off by up to 11 per cent; [14.8, 15.0) the "
    "infall too weak by 3-10 per cent at 5-50 Mpc/h, single shells off by up to 33 per cent, by 22-27 per cent rms per shell at 5-10 "
    "Mpc/h and 9-11 at 10-20 (not usable shell by shell below about 20 Mpc/h); above 10^15 the simulations are too noisy below about 40 Mpc/h to judge (validity['extrapolation']['checked'] has "
    "the whole record, with the numbers of the v5 emulator, for which the check was first made)",
    f"beyond lg n = {LGN_EXTRAP_VALIDATED} the statement that no fiducial cell is clipped does not hold, and away from the fiducials the "
    "continuation is clipped at most design points near a mass cut of 10^15 (unclipped, it left the clip's interval at 156 / 1302 / 1639 "
    "of the 1648 design points at lg n = -6.5 / -7.0 / -7.5; the interval was measured over 0.49 dex beyond the edge, -7.38 is 1.84 dex "
    "beyond it): read `clipped`",
    GUARD_LIMITS_V5[3],
    "the accuracy is measured at the three fiducials (no cell clipped there down to lg n = -6.031) and at pretended edges of the training "
    "cosmologies; beyond the trained edge there is no data at any other cosmology")
GUARD_LIMITS = {"m10": GUARD_LIMITS_M10, "c20": GUARD_LIMITS_V5, "c02": GUARD_LIMITS_V5}
EXTRAPOLATION = {
    "bias": "b1 of a new sample: the rule of the xi_hh extrapolation (the Tinker-anchored rule with the abundance-matched cut, joined to "
            "the bias emulator at its sparsest trained level); the same b1 xi_hh_nbar_pt uses; alpha0 held",
    "moment": "a pair with a new member: the emulator's own moment continued in ln b1 of the new member, the exponent measured over the k "
              "sparsest trained levels up to the edge at a fixed partner (ln|M| linear in ln b1 where M keeps its sign over the k "
              "levels, M linear in ln b1 elsewhere; two new members: along one, then along the other); m10 and c20 k = 4, c02 k = 8",
    "guard": {m: f"the edge pair's value held below {R_HOLD[m]:.2f} Mpc/h (one new member) and below {R_HOLD_TWO[m]:.2f} Mpc/h (two new "
                 f"members); above, the ratio to the edge pair's value clipped into [1/B, B], B = {CLIP_B[m][0]} (one new member), "
                 f"{CLIP_B[m][1]} (two); a sign change clipped to M_edge / B" for m in MOMENTS},
    "guard_why": "the form of 2026-11-18 (a uniform hold below 2.12 Mpc/h, no clip, served to lg n = -7.5) was validated at the three fiducials "
                 "only; over the 1648 points of the table emulator's design it left the interval in the bins at 2.47, 3.30 and 4.41 Mpc/h: c20 "
                 "at 847 points (up to 227 times the edge pair's value with one new member, 6.6e4 times with two), m10 at 11, c02 at 14 "
                 "(ptbackbone reports/VEL_thr_MASSEXTRAP_GUARD_20261120.md; first seen in this transplant's record of 2026-11-19: c20 of "
                 "(-6.031, -6.031) 83 times the edge pair's value at fRn1 held-out point 71). The guarded form is inside the interval at all "
                 "1648 points",
    "served_to_lg_nbar": dict(LGN_EXTRAP_MIN_BY_MOMENT),
    "validated": {m: f"lg n >= {LGN_EXTRAP_VALIDATED} (mass cut 10^14.6 at the fiducial), r >= {R_HOLD[m]} Mpc/h, the three 100-box fiducials (rms "
                     f"of prediction / data - 1 at 2.12-5 / 5-10 / 10-30 / 30-60 / 60-150 Mpc/h): {VP.VALIDATED[m]}" for m in MOMENTS},
    "validated_m10_grid59": f"lg n >= {LGN_EXTRAP_VALIDATED} (mass cut 10^14.6 at the fiducial), r >= {R_HOLD['m10']} Mpc/h, the three 100-box "
                            "fiducials, the same test repeated for the served m10 emulator on the grid59 shells (2026-11-23; nothing of the "
                            "scheme was chosen again from it), with the straight-line correction: "
                            f"{VP.VALIDATED_GRID59['m10']['line']}; without it (far_line=False): {VP.VALIDATED_GRID59['m10']['plain']}; "
                            f"the v5 emulator on mixed37, with which the scheme was chosen: {VP.VALIDATED['m10']}",
    "checked": {"m10": f"{LGN_EXTRAP_VALIDATED} > lg n >= {LGN_EXTRAP_CHECKED_M10}: checked at the three fiducials and accepted by the user "
                       "2026-11-23, NOT validated. " + VP.CHECKED["m10"] + VP.CHECKED_GRID59["m10"]},
    "not_validated": "r < 2.12 Mpc/h for a pair with a new member (the edge pair's value; 40-600 per cent off the measured 95-box mean there); "
                     "the cells flagged in `clipped` (bounded by the clip, not validated; no fiducial cell is clipped)",
    "not_validated_m10_grid59": "r < 2.12 Mpc/h for a pair with a new member (the edge pair's value; 10-23 per cent rms off the measured "
                                "95-box mean there at the fiducials, over the cells outside the fiducials' own minimum pair separation); "
                                "the cells flagged in `clipped` (bounded by the clip, not validated; no fiducial cell is clipped for "
                                f"samples down to lg n = {LGN_EXTRAP_VALIDATED}, beyond it some are); every sample sparser than lg n = "
                                f"{LGN_EXTRAP_VALIDATED} (checked at the three fiducials and accepted by the user, not validated)",
    "limits": {m: list(v) for m, v in GUARD_LIMITS.items()},
    "caveat": "for pairs of TWO new members the dispersions hold the edge pair's value below 5.04 Mpc/h, and above it they are still worse than "
              "holding the edge pair's curve at the fiducials: c20 at 5-30 Mpc/h, c02 at 5-10 Mpc/h (the two-step continuation compounds the "
              "slope errors)",
    "reference": "ptbackbone reports/VEL_thr_MASSEXTRAP_20261118.md and reports/VEL_thr_MASSEXTRAP_GUARD_20261120.md (Parts C, D, E); "
                 "ptbb/velthr/extrap.py (extrapolate, clip_to_edge), ptbb/velthr/predict.py (VelThr.predict_levels)"}
#: m10 on grid59 since 2026-11-25: what `inside_r_min` and `r_c` are, and the limits of the rule (``validity["minimum_separation"]``)
MINIMUM_SEPARATION = {
    "rule": "a cell is NaN and flagged in `inside_r_min` when the lower edge of its shell lies below r_min = 0.95 r_c of the pair's "
            "heavier (sparser) sample at the requested cosmology; `r_c` [n_sample] = 0.96 R_vir (Bryan & Norman 1998, z = 0.25) of the "
            "sample's mass cut (halocat's rule of 2026-11-21, halocat.velocity_grids)",
    "mass_cut": "the abundance-matched cut of the bias anchor (Tinker et al. 2008 mass function at theta[:4]); a sample beyond the "
                "trained edge takes its own cut. halocat takes the cut from the catalogues, which do not exist at a new cosmology",
    "two_kinds_of_empty_cells": "`not_emulated`: the emulator's own fixed set (cells that fewer than 3 training cosmologies measure; the "
                                "same at every cosmology); `inside_r_min`: the cells inside the minimum pair separation of the requested "
                                "cosmology. Until 2026-11-25 only the first kind was empty, and numbers were returned inside the second "
                                "(593 / 680 / 557 cells at the LCDM / F5 / F6 fiducials, all in shells starting at 0.50-1.26 Mpc/h)",
    "limits": "against halocat's stored r_c of the 68 training cosmologies the abundance-matched r_c is +1.4 per cent (-1 to +13) for LCDM "
              "and -0.6 per cent (-7 to +20) for fRn1; a pair's first returned shell moves by at most one shell. LCDM never returns a "
              "cell halocat masks (and gives up a median of 30 cells per cosmology that halocat keeps); fRn1 returns a median of 15 "
              "cells per cosmology that halocat masks (111 at F5), because the f(R) mass function is not in the cut",
    "source": "ptbackbone ptbb/velthr/predict.py (VelThr.exclusion), reports/REVIEW_M10_GRID59_20261125.md section 2.1"}
_THETA_DECIMALS = 10
_CACHE_SIZE = 6
_LOCK = threading.Lock()
_CACHE: collections.OrderedDict = collections.OrderedDict()     # (gravity, theta key) -> runtime inputs and tables

RangeError = TB.RangeError


# ---------------------------------------------------------------- ptbackbone's Saved, read from bytes
class _SavedBytes(VE.Saved):
    """ptbackbone's ``Saved`` built from the bytes of the trained file stored with haloemu's released emulator instead of a
    path. ``nuisance`` and ``predict`` are ptbackbone's, unchanged; only the constructor differs: it is ``Saved.__init__`` with
    ``np.load(path)`` and ``load_emulator(path)`` reading the bytes."""

    def __init__(self, npz: bytes, label: str):
        d = np.load(io.BytesIO(npz))
        self.path = label
        self.em = VE.load_emulator(io.BytesIO(npz))
        self.hybrid = "hyb_keep_c" in d.files
        if self.hybrid:
            self.em = VE.HybridEmulator(self.em, d["hyb_keep_c"], d["hyb_cells"], VE.CellGPs.from_arrays(d, "cellL_"),
                                        VE.CellGPs.from_arrays(d, "cellD_") if "cellD_n" in d.files else None)
        self.fr = str(d["target"]) == "diff"
        if self.fr:
            self.neL, self.neD = VE.NuisanceEmulator.from_arrays(d, "nuisL_"), VE.NuisanceEmulator.from_arrays(d, "nuisD_")
            self.lo, self.hi = self.neD.lo, self.neD.hi
        else:
            self.ne = VE.NuisanceEmulator.from_arrays(d, "nuis_")
            self.lo, self.hi = self.ne.lo, self.ne.hi
        self.settings = VE.Settings.from_dict(json.loads(str(d["settings"])))
        self.K = int(d["K_saved"])
        self.k0, self.keep = np.asarray(d["floor_bin"]), np.asarray(d["keep"], bool)
        self.edges = np.asarray(d["edges"]) if "edges" in d.files else None
        self.bias_sha256 = str(d["bias_sha256"]) if "bias_sha256" in d.files else None


def npz_record(npz: bytes) -> dict:
    """The scalars of a trained velocity file: settings, K, models, the bias sha256 (and the LCDM one for fRn1), the target."""
    d = np.load(io.BytesIO(npz))
    return {"settings": json.loads(str(d["settings"])), "K": int(d["K_saved"]), "models": [int(m) for m in d["models"]],
            "bias_sha256": str(d["bias_sha256"]), "bias_sha256_lcdm": str(d["bias_sha256_lcdm"]) if "bias_sha256_lcdm" in d.files else None,
            "target": str(d["target"]), "emu_basis": str(d["emu_basis"]), "edges": np.asarray(d["edges"], float)}


# ---------------------------------------------------------------- ptbackbone's VelThr, built from the stored objects
def served_bias_sha256(gravity: str) -> str:
    """The sha256 of the trained bias file ``b_nbar_pt`` serves for a gravity (ptbackbone's file; ``TRAINED_SHA256``)."""
    from . import TRAINED_SHA256
    return TRAINED_SHA256[f"reports/EMU_thr/final_emulator_{gravity}.pkl"]


class _Predictor(VP.VelThr):
    """ptbackbone's ``VelThr`` built from the objects stored with haloemu's released emulator instead of ptbackbone's
    repository and data root. ``predict_levels``, ``backbone``, ``tables_at`` and ``_inputs`` are ptbackbone's, unchanged; only
    the constructor differs: it is ``VelThr.__init__`` with the ``Saved`` built from the stored bytes, the stored velocity grid
    and the stored bias state, and with the same refusal of a velocity file trained against another bias emulator than the one
    served (here: the bias file of ``b_nbar_pt``, by its sha256)."""

    def __init__(self, moment: str, gravity: str, *, saved, grid: dict, bias_state: dict, label: str):
        assert moment in VX.SERVED and gravity in GRAVITIES, (moment, gravity)
        self.moment, self.gravity = moment, gravity
        self.path = label
        self.sv = saved
        self.ST = self.sv.settings
        assert self.ST.moment == moment, (self.ST.moment, moment)
        self.grid_name = str(getattr(self.ST, "velocity_grid", "mixed37"))     # as VelThr.__init__: the grid the file was trained on
        assert grid.get("source", self.grid_name) == self.grid_name, (grid.get("source"), self.grid_name)
        self.G = grid
        self.lg_nbar = np.asarray(self.G["lgn"], float)
        self.bias = bias_state
        self._thrbias = TB
        sha = served_bias_sha256(gravity)
        if self.sv.bias_sha256 is not None and self.sv.bias_sha256 != sha:
            raise RuntimeError(f"{self.path} was trained against another bias emulator ({self.sv.bias_sha256[:12]}; served {sha[:12]})")


# ---------------------------------------------------------------- the backbone tables
def tables_from_arrays(lpt: dict, *, gravity: str, route: str, edges, npts: int = 41, fk_ir: dict = None, fk_za: dict = None,
                       label: str = "arrays") -> VM.Tables:
    """ptbackbone's ``ptbb.velthr.model.Tables.load`` with its three file reads replaced by arrays, line for line:

    - ``lpt``: the content of ``lpt_tables.h5`` as :func:`.runtime.lpt_tables` returns it (``r``, ``lattice`` {``T``, ``CT``},
      ``linear`` {``r``, ``xi``, ``xibar``, ``psi_r``, ``psi_perp``, ``sigma_u2``}, ``cosmology`` {``aHf`` ...});
    - ``fk_ir``: the content of ``fk_velocity_ir.h5`` (:func:`.theory_fk_velocity.pieces` with ``ir=True``), fRn1 only;
    - ``fk_za``: the content of ``fk_za.h5`` (``r``, ``u``, ``Xi10``, ``Xi20``, ``Xi02``), fRn1 with route F1za only.
    """
    cos = lpt["cosmology"]
    rt = np.asarray(lpt["r"], float)
    Tf = {n: np.asarray(lpt["lattice"]["T"][n], float) for n in ("Xi00", "Xi10", "Xi20", "Xi02")}
    CTf = {c: np.asarray(lpt["lattice"]["CT"][c], float) for c in ("Xi00", "Xi10", "Xi20_s0", "Xi20_s2", "Xi02_s0", "Xi02_s2")}
    L = {k: np.asarray(lpt["linear"][k], float) for k in ("r", "xi", "xibar", "psi_r", "psi_perp")}
    su2 = float(lpt["linear"]["sigma_u2"])
    u = float(cos["aHf"]) if "aHf" in cos else float(cos["aH"]) * float(cos["f"])
    assert rt[-1] >= VM.R_Z and L["r"][-1] >= VM.R_Z
    assert route in ("F0", "F1", "F1ir", "F1za"), route
    self_route = route if gravity != "LCDM" else "F0"
    p = label
    if self_route != "F0":
        if route == "F1":
            raise ValueError("route F1 (the linear increments without IR damping) is not served: the released emulators use F1ir / F1za")
        pc = fk_ir
        assert pc is not None, "fRn1 tables need the f(k) linear pieces (fk_ir)"
        assert bool(pc.get("ir", 0)) == (route in ("F1ir", "F1za")), ("fk_ir", pc.get("ir"))
        assert abs(pc["sigma_u2_0"] / su2 - 1) < 1e-6 and np.allclose(pc["r"], L["r"])
        if route == "F1za":
            fz = fk_za
            assert fz is not None, "route F1za needs the Gaussian f(k) increments (fk_za)"
            assert np.array_equal(np.asarray(fz["r"]), rt) and abs(float(fz["u"]) / u - 1) < 1e-12, "fk_za: not these tables' r or u"
            dT = {n: np.asarray(fz[n], float) for n in ("Xi10", "Xi20", "Xi02")}
        else:
            dT = table_correction(pc, rt, u)
        for n in ("Xi10", "Xi20", "Xi02"):
            Tf[n] = Tf[n] + dT[n]
        L.update({"xibar": pc["xibar_v"], "psi_r": pc["psi_r_v"], "psi_perp": pc["psi_perp_v"]})
        su2 = float(pc["sigma_u2_v"])
        p = p + f" + {'fk_velocity_ir' if route != 'F1za' else 'fk_velocity_ir + fk_za'} ({route})"
    T = {n: VM.binavg(rt, v, edges, npts) for n, v in Tf.items()}
    CT = {c: VM.binavg(rt, v, edges, npts) for c, v in CTf.items()}
    at = lambda t: np.array([[np.interp(VM.R_Z, rt, t[i, j]) for j in range(5)] for i in range(5)])  # noqa: E731
    inf = {"T00": at(Tf["Xi00"]), "T20": at(Tf["Xi20"]), "T02": at(Tf["Xi02"]), "C00": float(np.interp(VM.R_Z, rt, CTf["Xi00"])),
           "r": VM.R_Z, "lin20": 2 * u ** 2 * (su2 - np.interp(VM.R_Z, L["r"], L["psi_r"])),
           "lin02": 2 * u ** 2 * (su2 - np.interp(VM.R_Z, L["r"], L["psi_perp"]))}
    lin = {"rxibar": VM.binavg(L["r"], L["r"] * L["xibar"], edges, npts), "xi": VM.binavg(L["r"], L["xi"], edges, npts),
           "c20": VM.binavg(L["r"], 2 * u ** 2 * (su2 - L["psi_r"]), edges, npts),
           "c02": VM.binavg(L["r"], 2 * u ** 2 * (su2 - L["psi_perp"]), edges, npts)}
    return VM.Tables(p, u, su2, T, CT, inf, lin, self_route)


def tables_from_mapping(m: dict) -> VM.Tables:
    """A :class:`.velthr_model.Tables` from the bin-averaged arrays of one (``u``, ``su2``, ``T_<n>``, ``CT_<c>``, ``inf_<k>``,
    ``lin_<k>``, optional ``route``): the form of the stored reference files."""
    if isinstance(m, VM.Tables):
        return m
    try:
        T = {n: np.asarray(m[f"T_{n}"], float) for n in ("Xi00", "Xi10", "Xi20", "Xi02")}
        CT = {c: np.asarray(m[f"CT_{c}"], float) for c in ("Xi00", "Xi10", "Xi20_s0", "Xi20_s2", "Xi02_s0", "Xi02_s2")}
        inf = {k: (np.asarray(m[f"inf_{k}"], float) if np.ndim(m[f"inf_{k}"]) else float(m[f"inf_{k}"]))
               for k in ("T00", "T20", "T02", "C00", "r", "lin20", "lin02")}
        lin = {k: np.asarray(m[f"lin_{k}"], float) for k in ("rxibar", "xi", "c20", "c02")}
        return VM.Tables("given", float(m["u"]), float(m["su2"]), T, CT, inf, lin, str(m.get("route", "given")))
    except (KeyError, TypeError) as exc:
        raise ValueError("tables must be a velthr_model.Tables or a mapping with u, su2, T_<n>, CT_<c>, inf_<k>, lin_<k>") from exc


def _theta_key(theta):
    return tuple(float(x) for x in np.round(np.asarray(theta, dtype=np.float64), _THETA_DECIMALS))


def clear_velocity_cache():
    """Forget the cached runtime inputs and tables of this module."""
    with _LOCK:
        _CACHE.clear()


def _check_theta(theta, gravity):
    th = np.asarray(theta, dtype=np.float64).reshape(-1)
    if gravity not in GRAVITIES or th.size != len(THETA_KEYS[gravity]):
        raise ValueError(f"theta must have {len(THETA_KEYS.get(gravity, ()))} entries for {gravity!r}, got {th.size}")
    return th


def _inputs(gravity, th, k, pk, threads):
    """The runtime inputs of (gravity, theta) from a z = 0 linear P(k): the LPT tables of runtime.lpt_tables (the f(R) growth for
    fRn1); the f(k) pieces and the binned tables are added on demand."""
    logfR0 = float(th[4]) if gravity == "fRn1" else None
    k, pk = np.asarray(k, dtype=np.float64), np.asarray(pk, dtype=np.float64)
    tab = RT.lpt_tables(np.asarray(th, float)[:4], k, pk, threads=threads, logfR0=logfR0)
    return {"k": k, "pk": pk, "tab": tab, "tables": {}, "lock": threading.Lock()}


def _pk_tag(k, pk):
    h = hashlib.sha256(np.ascontiguousarray(np.asarray(k, dtype=np.float64)).tobytes())
    h.update(np.ascontiguousarray(np.asarray(pk, dtype=np.float64)).tobytes())
    return h.hexdigest()


def _entry(gravity, th, threads, k=None, pk=None):
    """The cached runtime inputs of (gravity, theta) with CAMB's z = 0 linear P(k) at theta[:4] (runtime.linear_pk) or the given
    one (cached under its sha256)."""
    given = k is not None or pk is not None
    key = (gravity,) + _theta_key(th) + ((_pk_tag(k, pk),) if given else ("camb",))
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
            return hit
    t = np.asarray(_theta_key(th), dtype=np.float64)
    if not given:
        k, pk = RT.linear_pk(t[:4])
    ent = _inputs(gravity, t, k, pk, threads)
    with _LOCK:
        _CACHE[key] = ent
        while len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
    return ent


def _fk_inputs(ent, need_za: bool):
    """The f(k) inputs of an fRn1 entry, as ptbackbone's scripts/vel_fk_tables.py made them for its stored tables: the f(R)
    P_L(k, z) of the LPT tables (runtime.lpt_tables' own expression), the IR-damped linear pieces (--ir) and, for route F1za,
    the Gaussian increments (--za, with that script's checks)."""
    cos = ent["tab"]["cosmology"]
    om, z, logfR0 = float(cos["Omega_m"]), float(cos["z"]), float(cos["logf_R0"])
    if "plz" not in ent:
        D, f, aH, a = RT.growth_factors(om, z)
        gt = fr_growth_table(om, logfR0, z)
        ent["plz"] = ent["pk"] * D ** 2 * ratio_on(ent["k"], gt) ** 2
    if "fk_ir" not in ent:
        pc = fk_pieces(ent["k"], ent["plz"], om, z, logfR0, ir=True)
        rel = pc["sigma_u2_0"] / float(ent["tab"]["linear"]["sigma_u2"]) - 1.0
        assert abs(rel) < 1e-6, f"the scalar-f sigma_u^2 {pc['sigma_u2_0']} differs from the tables' ({rel:.2e})"
        ent["fk_ir"] = pc
    if need_za and "fk_za" not in ent:
        pc, rt = ent["fk_ir"], np.asarray(ent["tab"]["r"], float)
        fz, aH = float(cos["f"]), float(cos["aH"])
        assert abs(float(pc["f_lcdm"]) / fz - 1) < 1e-10, (pc["f_lcdm"], fz)
        T0, T1 = za_tables(ent["k"], ent["plz"], fz, aH, pc["w"])
        for q in ("k_rows_dropped", "zeroed_tails"):
            assert T0.settings[q] == T1.settings[q], (q, T0.settings[q], T1.settings[q])
        assert np.array_equal(T0.T["Xi00"], T1.T["Xi00"])
        inc = {n: T1.T[n] - T0.T[n] for n in ("Xi10", "Xi20", "Xi02")}
        i300 = int(np.argmin(abs(T0.r - 300.0)))
        dlin = (pc["sigma_u2_v"] - np.interp(T0.r[i300], pc["r"], pc["psi_r_v"])) - (pc["sigma_u2_0"] - np.interp(T0.r[i300], pc["r"], pc["psi_r_0"]))
        za_lim = float(inc["Xi20"][0, 0, i300]) / (2 * (aH * fz) ** 2)
        # tolerance in units of sigma_u^2 (ptbackbone ptbb.theory.fk_za.large_r_check, 2026-11-18/19, user decision): the relative
        # form |za_lim / dlin - 1| < 0.02 failed for weak fields (logf_R0 <= -6.3: a small increment at high k, damped by the
        # resummation; 19 of the 70 stored cosmologies, 28 % of the tabemu design) while the mismatch stays below 0.25 % of sigma_u^2
        su2 = float(pc["sigma_u2_0"])
        assert abs(za_lim - dlin) <= 0.005 * su2, (f"the ZA large-r increment {za_lim} differs from the linear one {dlin} by "
                                                  f"{(za_lim - dlin) / su2:+.2e} sigma_u^2 (limit 0.005; relative {za_lim / dlin - 1:+.2e})")
        assert np.allclose(T0.r, rt, rtol=0, atol=1e-10), "ZA r grid differs from the LPT tables'"
        ent["fk_za"] = {"r": rt, "u": aH * fz, **inc}
    return ent


def runtime_velocity_tables(theta, gravity: str, route: str, edges, npts: int = 41, *, threads: int = 1) -> VM.Tables:
    """The velocity backbone tables at theta, bin-averaged on ``edges`` (cached per gravity, theta and route): ptbackbone's
    stored tables of one simulation (``lpt_tables.h5`` + ``fk_velocity_ir.h5`` + ``fk_za.h5``) made at runtime from CAMB's
    linear P(k) and read with :func:`tables_from_arrays`. About 30-55 s at a new theta (CAMB, velocileptors), plus about 10 s
    for route F1za. ptbackbone built its stored tables from each simulation's own IC power spectrum instead of CAMB: at the
    fiducials the two give tables within about 0.2 per cent and moments within 0.3 per cent of their scale S (the release record)."""
    th = _check_theta(theta, gravity)
    return _tables_for(_entry(gravity, th, threads), gravity, route, edges, npts)


def velocity_tables_from_linear_pk(theta, gravity: str, route: str, edges, k, pk, npts: int = 41, *, threads: int = 1) -> VM.Tables:
    """:func:`runtime_velocity_tables` from a given z = 0 linear P(k) (k in h/Mpc, P in (Mpc/h)^3; e.g. a simulation's own IC
    table, as ptbackbone's stored tables) instead of CAMB's; cached under the sha256 of (k, P)."""
    th = _check_theta(theta, gravity)
    return _tables_for(_entry(gravity, th, threads, k=k, pk=pk), gravity, route, edges, npts)


def _tables_for(ent, gravity, route, edges, npts):
    tkey = (route if gravity == "fRn1" else "F0", tuple(np.round(np.asarray(edges, float), 12)), int(npts))
    with ent["lock"]:
        hit = ent["tables"].get(tkey)
        if hit is not None:
            return hit
        if gravity == "fRn1":
            _fk_inputs(ent, need_za=route == "F1za")
        tb = tables_from_arrays(ent["tab"], gravity=gravity, route=route, edges=edges, npts=npts, fk_ir=ent.get("fk_ir"),
                                fk_za=ent.get("fk_za") if route == "F1za" else None, label="runtime")
        ent["tables"][tkey] = tb
        return tb


def _twin_linear_of(om, k, pk):
    """lin20, lin02 of the LCDM linear theory of a z = 0 P(k) at Omega_m (runtime.lpt_tables' LCDM path), u = aHf."""
    D, f, aH, a = RT.growth_factors(om, RT.Z_EXACT)
    u = aH * f
    lt = LinearTheory(None, om, 1.0 - om, RT.Z_EXACT, pk_table=(np.asarray(k, float), np.asarray(pk, float)))
    su2 = float(lt.sigma_u2)
    return {"lin20": 2 * u ** 2 * (su2 - np.interp(VM.R_Z, lt.r, lt.psi_r)), "lin02": 2 * u ** 2 * (su2 - np.interp(VM.R_Z, lt.r, lt.psi_perp))}


def lcdm_twin_linear(theta, *, k=None, pk=None, threads: int = 1) -> dict:
    """{'lin20', 'lin02'}: the linear dispersions at r_inf = 300 Mpc/h of the LCDM twin of an f(R) theta (its first four
    entries), as ptbackbone's ``Tables.load`` of the LCDM twin's stored tables gives them (``inf['lin20']``, ``inf['lin02']``):
    the LCDM linear theory of the z = 0 P(k) (CAMB's at theta[:4], cached, or the given k, pk), u = aHf. The f(R) dispersion
    emulators need them (``Saved.nuisance``: the plateaus' difference is the total asymptote's)."""
    th = np.asarray(theta, dtype=np.float64).reshape(-1)
    if k is not None or pk is not None:
        return _twin_linear_of(float(th[0]), k, pk)
    ent = _entry("fRn1", th, threads) if th.size == 5 else _entry("LCDM", th, threads)
    with ent["lock"]:
        if "twin_linear" not in ent:
            ent["twin_linear"] = _twin_linear_of(float(th[0]), ent["k"], ent["pk"])
        return dict(ent["twin_linear"])


# ---------------------------------------------------------------- the released emulators
class _VelocityPTEmulator(ArtifactIO):
    """One moment and gravity: the bias state of ``b_nbar_pt``'s trained file, the trained velocity file (bytes), the velocity
    grid and the metadata."""

    redshift = REDSHIFT
    coord_name = "r"
    #: set by the subclasses: the moment, the label, the velthr version and radial grid of the trained file, the seed-correction
    #: text, the limits of the mass extrapolation and the sparsest density this label serves
    MOMENT = ""
    LABEL = ""
    VERSION = VELOCITY_VERSION
    GRID_NAME = "mixed37"
    SEED_TEXT = SEED_CORRECTION
    LIMITS = GUARD_LIMITS_V5
    LGN_MIN = LGN_EXTRAP_MIN

    def __init__(self, state: dict, *, gravity: str, meta: dict, grid: dict, velocity_npz: bytes):
        if gravity not in GRAVITIES:
            raise ValueError(f"gravity must be one of {GRAVITIES}, got {gravity!r}")
        want = "product" if gravity == "fRn1" else "anchored"
        if state.get("kind") != want or (state["lcdm"] if want == "product" else state).get("kind") != "anchored":
            raise ValueError(f"{gravity}: the bias file must be the {want} kind of thr-v2.x, got {state.get('kind')!r}")
        self.state = state
        self.gravity = str(gravity)
        self.meta = dict(meta)
        self.theta_keys = THETA_KEYS[self.gravity]
        self.grid = {k: np.asarray(grid[k]) for k in VS.GRID_ARRAYS}
        self.velocity_npz = bytes(velocity_npz)
        self.velocity_sha256 = hashlib.sha256(self.velocity_npz).hexdigest()
        rec = npz_record(self.velocity_npz)
        st = rec["settings"]
        if st["moment"] != self.MOMENT or st["version"] != f"velthr-{self.MOMENT}-{self.VERSION}":
            raise ValueError(f"{self.LABEL}: the trained file is {st['version']}, not velthr-{self.MOMENT}-{self.VERSION}")
        if st.get("velocity_grid", "mixed37") != self.GRID_NAME:
            raise ValueError(f"{self.LABEL}: the trained file is on the grid {st.get('velocity_grid', 'mixed37')}, not {self.GRID_NAME}")
        if (rec["target"] == "diff") != (self.gravity == "fRn1"):
            raise ValueError(f"{self.LABEL}/{self.gravity}: the trained file's target is {rec['target']!r}")
        if not np.allclose(rec["edges"], self.grid["edges"], rtol=0, atol=1e-12):
            raise ValueError("the trained file's r grid is not the stored grid's")
        if np.max(np.abs(self.grid["lgn"] - np.asarray(state["lgn"], float))) > LEVEL_SNAP_DEX:
            raise ValueError("the velocity grid's levels are not the bias emulator's")
        self._saved_obj = None
        self._registry = None

    # ---- persistence: the predictor is rebuilt from the stored bytes; the registry handle is not stored
    def __getstate__(self):
        st = dict(self.__dict__)
        st["_saved_obj"] = None
        st["_registry"] = None
        for k in ("_predictor_obj", "_saved_plain", "_predictor_plain"):
            st.pop(k, None)                            # ptbackbone's VelThr and the objects of far_line=False, rebuilt on demand; never in the file
        return st

    def __setstate__(self, st):
        st.setdefault("_saved_obj", None)
        st.setdefault("_registry", None)
        self.__dict__.update(st)

    def bind_registry(self, registry):
        """Called by ``Registry.load``: the registry this emulator reads ``tabemu_pt`` from."""
        self._registry = registry

    def table_emulator(self):
        """The released table emulator of this gravity (``tabemu_pt``), put in use (:func:`.tabemu.released`)."""
        return TE.released(self, self.gravity, self.redshift)

    def saved(self, far_line: bool = True) -> _SavedBytes:
        """ptbackbone's ``Saved`` on the stored file (built once per loaded emulator). ``far_line=False`` (m10 only): the same
        trained arrays with ``Settings.far_line = ()``, which is ptbackbone's file without the straight-line correction (the two
        files differ in that setting only: checked at the release, release.json)."""
        if getattr(self, "_saved_obj", None) is None:
            if hashlib.sha256(self.velocity_npz).hexdigest() != self.velocity_sha256:
                raise RuntimeError("the stored velocity emulator file does not match its recorded sha256")
            self._saved_obj = _SavedBytes(self.velocity_npz, f"haloemu {self.LABEL}/{self.gravity} (sha256 {self.velocity_sha256})")
        if far_line:
            return self._saved_obj
        if getattr(self, "_saved_plain", None) is None:
            sv = _SavedBytes(self.velocity_npz, f"haloemu {self.LABEL}/{self.gravity} (sha256 {self.velocity_sha256}; far_line=False)")
            sv.settings = dataclasses.replace(sv.settings, far_line=())
            self._saved_plain = sv
        return self._saved_plain

    def predictor(self, far_line: bool = True) -> _Predictor:
        """ptbackbone's ``VelThr`` on the stored objects (built once per loaded emulator): its ``predict_levels`` is the
        mass extrapolation. ``far_line=False``: on :meth:`saved` without the straight-line correction."""
        name = "_predictor_obj" if far_line else "_predictor_plain"
        if getattr(self, name, None) is None:
            sv = self.saved(far_line)
            setattr(self, name, _Predictor(self.MOMENT, self.gravity, saved=sv, grid=self._grid_dict(), bias_state=self.state, label=sv.path))
        return getattr(self, name)

    def _far(self, far_line) -> bool:
        """Whether a call composes WITH the straight-line correction of the trained file: True unless ``far_line=False``. The
        keyword belongs to the emulator whose trained file carries the correction (vel_nbar_pt_m10); any other raises on it."""
        if far_line is None:
            return True
        if not self.settings.far_line:
            raise ValueError(f"{self.LABEL}: far_line is a keyword of vel_nbar_pt_m10 (velthr-m10-v6-grid59), whose trained file carries "
                             "the straight-line correction of the large scales; this emulator has none")
        if not isinstance(far_line, (bool, np.bool_)):
            raise ValueError("far_line must be True or False")
        return bool(far_line)

    @property
    def settings(self):
        """ptbackbone's frozen settings of the trained file (``ptbb.velthr.settings.Settings``)."""
        return self.saved().settings

    # ---- grids
    @property
    def r(self):
        """The shell centres of this emulator's grid (c20, c02: halocat's 37 mixed37 shells, 0.56 ... 150 Mpc/h; m10: its 59
        grid59 shells, 0.53 ... 150.6 Mpc/h)."""
        return np.asarray(self.grid["r"], dtype=np.float64)

    @property
    def r_edges(self):
        """The shell edges (mixed37: 38, 0.5 ... 152.7 Mpc/h; grid59: 60, 0.5 ... 153.31 Mpc/h)."""
        return np.asarray(self.grid["edges"], dtype=np.float64)

    @property
    def coord(self):
        return self.r

    @property
    def lg_nbar(self):
        """The 28 density levels, densest first (lg n = -2.905 ... -5.542; the levels of ``b_nbar_pt`` and ``xi_hh_nbar_pt``)."""
        return np.asarray(self.grid["lgn"], dtype=np.float64)

    @property
    def levels(self):
        """halocat's rank levels of the thresholds (32 ... 5), densest first."""
        return np.asarray(self.state["record"]["levels"], dtype=np.int64)

    @property
    def pair_i(self):
        return np.asarray(self.grid["pi"], dtype=np.int64)

    @property
    def pair_j(self):
        return np.asarray(self.grid["pj"], dtype=np.int64)

    @property
    def pair_keys(self):
        return [(int(i), int(j)) for i, j in zip(self.pair_i, self.pair_j)]

    @property
    def theta_lo(self):
        return np.asarray(self.saved().lo, dtype=np.float64)

    @property
    def theta_hi(self):
        return np.asarray(self.saved().hi, dtype=np.float64)

    @property
    def version(self):
        return str(self.meta.get("version") or f"{BIAS_VERSIONS[self.gravity]} + velthr-{self.MOMENT}-{self.VERSION}")

    @property
    def training_models(self):
        return [int(m) for m in self.meta.get("training_models", npz_record(self.velocity_npz)["models"])]

    # ---- inputs
    def _theta(self, theta):
        return as_vector(theta, self.theta_keys)

    def _check_range(self, th):
        TB.predict_bias(self.state, th, check_range="raise")
        self._check_velocity_range(th)

    def _check_velocity_range(self, th):
        sv = self.saved()
        if np.any(th < sv.lo - 1e-9) or np.any(th > sv.hi + 1e-9):
            raise RangeError(f"theta {th.tolist()} outside the velocity emulator's training range {sv.lo.tolist()} - {sv.hi.tolist()}")

    def _refuse_outside(self, th):
        """The refusals of :meth:`_check_range` without the bias anchor: the range checks ``thrbias.predict_bias`` makes before
        it computes the anchor, in its order, then the velocity emulator's range (no CAMB run on the emulated path)."""
        S = self.state
        if S.get("kind") == "product":
            TB._check(S["ratio"], TB._inputs(S["ratio"], th), "raise")
            TB._check(S["alpha0_state"], th, "raise")
            TB._check(S["lcdm"]["inner"], th[:4], "raise")
        else:
            TB._check(S["inner"], th, "raise")
        self._check_velocity_range(th)

    def _grid_dict(self) -> dict:
        return VS.set_grid(self.grid, self.GRID_NAME)

    def _twin_needed(self) -> bool:
        st = self.settings
        return self.gravity == "fRn1" and self.MOMENT != "m10" and bool(st.fr_plateau_total)

    def runtime_tables(self, theta, *, threads: int = 1) -> VM.Tables:
        """The backbone tables at theta from the runtime pipeline (cached): :func:`runtime_velocity_tables` with this
        emulator's route, grid and quadrature."""
        st = self.settings
        return runtime_velocity_tables(self._theta(theta), self.gravity, st.fr_route, self.r_edges, st.quad_points, threads=threads)

    def _theory_inputs(self, *, tables, anchor):
        """``validity["theory_inputs"]``: where the tables and the bias anchor's linear P(k) of a prediction came from."""
        emu = TE.released(self, self.gravity, self.redshift).record() if anchor == "tabemu" else None
        return {"tables": tables, "anchor_linear_pk": {"tabemu": "the table emulator tabemu_pt", "camb": "CAMB"}[anchor],
                "table_emulator": emu,
                "note": ("the default since 2026-11-19: the theory inputs from the table emulator (ptbackbone tabemu), inside its "
                         "design box, r = 0.5-300 Mpc/h; pass tables='runtime' for the run-time path (CAMB, velocileptors)"
                         if anchor == "tabemu" else
                         "the run-time path (CAMB for the anchor; CAMB and velocileptors for run-time tables); the default is "
                         "tables='emulated'")}

    def _match_levels(self, lgn):
        """halocat's rank level of each requested lg n within LEVEL_SNAP_DEX of a trained level, else -1."""
        tr = self.lg_nbar
        d = np.abs(np.asarray(lgn, float)[:, None] - tr[None])
        j = np.argmin(d, 1)
        snap = d[np.arange(j.size), j] < LEVEL_SNAP_DEX
        return np.where(snap, self.levels[j], -1).astype(np.int64)

    def _extrapolation_record(self, record=None):
        """``validity["extrapolation"]``: ptbackbone's own record of a ``predict_levels`` call, or, for the trained levels, that
        nothing is extrapolated and what would be validated."""
        if record is not None:
            return dict(record)
        if self.GRID_NAME == "grid59":
            return {"extrapolation": False, "validated": EXTRAPOLATION["validated_m10_grid59"], "checked": EXTRAPOLATION["checked"]["m10"],
                    "served_to": f"lg n >= {self.LGN_MIN}", "not_validated": EXTRAPOLATION["not_validated_m10_grid59"]}
        return {"extrapolation": False, "validated": EXTRAPOLATION["validated"][self.MOMENT], "not_validated": EXTRAPOLATION["not_validated"]}

    def _far_line_record(self, far):
        """``validity["far_line"]`` of an emulator whose trained file carries the straight-line correction."""
        r0, c0, c1, c2 = (float(x) for x in self.settings.far_line)
        return {"applied": bool(far), "r0_Mpc_h": r0, "coefficients": {"c0": c0, "c1": c1, "c2": c2},
                "what": "above r0 the one-loop backbone M_PT of the hand-over is divided by 1 - s (r - r0) / 100, s = c0 + c1 l + c2 l^2, "
                        "l = lg n + 4 of the pair's sparser sample; M_ref, D and the nuisance "
                        f"are untouched, so the moment changes only above the start of the hand-over ({self.settings.taper[0]:g} Mpc/h)",
                "beyond_the_trained_edge": "a pair with a sample sparser than the trained edge carries the correction of its edge pair (the "
                                           "sparsest trained level in place of each new sample), whatever the partner and the density (since "
                                           "2026-11-25)",
                "one_correction_for_both_gravities": "since 2026-11-25 the fRn1 emulator carries the LCDM emulator's coefficients (USER "
                                                     "decision after the independent review of that day), so that the two agree for a very "
                                                     "weak f(R) field; until then the fRn1 coefficients were fitted to the fRn1 training set",
                "standing": (self.meta.get("accuracy_statement") or {}).get("far_line_standing"),
                "keyword": "far_line=True (the default) composes with it; far_line=False without it, which is ptbackbone's emulator file "
                           "without the correction",
                "held_out": (self.meta.get("far_line") or {}).get("held_out")}

    def _validity(self, *, tables_source, n_not_emulated, anchor="camb", extrapolation=None, far=True, n_inside=None):
        st = self.settings
        more = {}
        if self.LGN_MIN < LGN_EXTRAP_VALIDATED:
            more["lg_nbar_validated_floor"] = LGN_EXTRAP_VALIDATED
        if st.far_line:
            more["far_line"] = self._far_line_record(far)
        if self.GRID_NAME == "grid59":
            more["minimum_separation"] = {**MINIMUM_SEPARATION, "n_cells_inside": None if n_inside is None else int(n_inside)}
        return {"version": self.version, "versions": {"bias": BIAS_VERSIONS[self.gravity], "velocity": st.version},
                "moment": self.MOMENT, "definition": DEFINITION[self.MOMENT], "units": UNITS[self.MOMENT], "gravity": self.gravity,
                "kind": "pt_threshold_velocity", "what": self.meta.get("what"), "training_set": self.meta.get("training_set"),
                "training_models": self.training_models, "n_train": len(self.training_models), "held_out": "none",
                "seed_correction": self.SEED_TEXT,
                "seed_treatment": f"data side (trained on halocat's velocity seed-correction release {SEED_RELEASES[self.GRID_NAME]}); no correction at "
                                  "prediction time; seed_debias inert; compare with realisations 6-100 of the fiducial suites, never boxes 1-5",
                "lg_nbar_window": [float(self.lg_nbar.min()), float(self.lg_nbar.max())],
                "levels_window": [int(self.levels.min()), int(self.levels.max())],
                "lg_nbar_extrapolation_floor": self.LGN_MIN, **more,
                "r_window_Mpc_h": [float(self.r_edges[0]), float(self.r_edges[-1])], "r_shells": int(self.r.size),
                "hand_over_Mpc_h": list(st.taper), "reference_window_Mpc_h": list(st.window),
                "extrapolation": self._extrapolation_record(extrapolation),
                "not_emulated": {"n_cells": int(n_not_emulated),
                                 "rule": f"cells measured by fewer than {st.emu_min_models} training cosmologies are not emulated (NaN)"},
                "accuracy": dict(self.meta.get("accuracy_statement") or {}),
                "route_selection": {"served": "pt_threshold_velocity", "tables": tables_source,
                                    "fR_velocity_route": st.fr_route if self.gravity == "fRn1" else None,
                                    "growth": None if tables_source is None else ("fR" if self.gravity == "fRn1" else "lcdm")},
                "theory_inputs": self._theory_inputs(tables=tables_source, anchor=anchor),
                "ptbackbone_commit": PTBACKBONE_COMMIT_REVIEW if self.GRID_NAME == "grid59" else PTBACKBONE_COMMIT,
                "theta_window": {"lo": self.theta_lo.tolist(), "hi": self.theta_hi.tolist(), "keys": list(self.theta_keys)}}

    def predict_from_tables(self, theta, tables, *, twin_linear=None, lg_nbar=None, pairs=None, extrapolate=None, tables_source="given",
                            return_var=False, seed_debias=None, far_line=None):
        """The dict of ``predict`` from ready-made backbone tables (a :class:`.velthr_model.Tables`, or a mapping of its
        bin-averaged arrays: :func:`tables_from_mapping`; they must be averaged on THIS emulator's shells); fRn1 c20 / c02 also
        need ``twin_linear`` = {'lin20', 'lin02'} of the LCDM twin (:func:`lcdm_twin_linear`). The bias anchor's linear P(k)
        comes from CAMB (given tables keep the anchor they always had, as in ptbackbone). ``lg_nbar``, ``pairs``,
        ``extrapolate``, ``far_line``: as in ``predict``."""
        self._no_var(return_var)
        far = self._far(far_line)
        th = self._theta(theta)
        self._check_range(th)
        tb = tables_from_mapping(tables)
        twin = None
        if self._twin_needed():
            if twin_linear is None:
                raise ValueError(f"{self.LABEL}/fRn1 needs twin_linear = {{'lin20', 'lin02'}} of the LCDM twin (lcdm_twin_linear(theta))")
            twin = SimpleNamespace(inf={k: float(twin_linear[k]) for k in ("lin20", "lin02")})
        return self._compose(th, tb, twin, tables_source=tables_source, anchor="camb", lg_nbar=lg_nbar, pairs=pairs, extrapolate=extrapolate,
                             far=far)

    def _bias_with_errors(self, th, anchor):
        """``thrbias.predict_bias(var=True)`` with the anchor of ``anchor`` (``"camb"``: the call as it always was)."""
        if anchor == "camb":
            return TB.predict_bias(self.state, th, var=True)
        return TB.predict_bias(self.state, th, var=True, anchor=TB.anchor_of(self.state, th, anchor))

    @staticmethod
    def _select_pairs(pairs, pi, pj, n):
        """(rows, qi, qj): the rows of the requested pairs among (pi, pj), all i <= j of n samples (as ``xi_hh_nbar_pt``)."""
        qi, qj = np.asarray(pairs[0], int).reshape(-1), np.asarray(pairs[1], int).reshape(-1)
        if qi.shape != qj.shape or qi.size == 0 or np.any(qi < 0) or np.any(qj < 0) or np.any(qi >= n) or np.any(qj >= n):
            raise ValueError(f"pairs must index the {n} requested samples (two equal-length integer arrays)")
        row = {(int(a), int(b_)): p for p, (a, b_) in enumerate(zip(pi, pj))}
        return np.array([row[(min(int(a), int(b_)), max(int(a), int(b_)))] for a, b_ in zip(qi, qj)]), qi, qj

    def _nonpositive(self, M):
        # a dispersion cannot be zero or negative; ptbackbone's emulator gives such values in some first shells of sparse pairs.
        # Counted here, served as emulated (never filtered)
        bad = np.isfinite(M) & (M <= 0)
        return {"n_cells": int(bad.sum()), "r_max_Mpc_h": float(self.r[np.where(bad)[1]].max()) if bad.any() else None,
                "note": "cells where the emulated dispersion is zero or negative (unphysical): found only below 1.4 Mpc/h, in pairs "
                        "with a sparse member, where the training means are noisy and not seed-corrected; served as emulated"}

    def _compose(self, th, tb, twin, *, tables_source, anchor, lg_nbar=None, pairs=None, extrapolate=None, far=True):
        """The dict of ``predict`` from the tables ``tb`` (a :class:`.velthr_model.Tables`), the LCDM twin's linear asymptotes
        ``twin`` (an object with ``inf`` {'lin20', 'lin02'}, or None) and the bias with the anchor of ``anchor`` (``"camb"``:
        ``thrbias.predict_bias`` as it always was called; ``"tabemu"``: the table emulator's linear P(k)). With ``lg_nbar`` the
        samples asked for (:meth:`_levels`: ptbackbone's ``VelThr.predict_levels``)."""
        if lg_nbar is not None:
            return self._levels(th, tb, twin, lg_nbar, pairs=pairs, extrapolate=extrapolate, tables_source=tables_source, anchor=anchor, far=far)
        b1E, a0, sig, sig_a = self._bias_with_errors(th, anchor)
        b1E, sig = np.asarray(b1E, float), np.asarray(sig, float)
        G = self._grid_dict()
        res = self.saved(far).predict(th, tb, b1E, float(a0), G, tb_twin=twin)
        M = np.array(res[self.MOMENT], float)
        below = np.array(res["below_floor"], bool)
        Mpt, Mref = np.array(res["pt"], float), np.array(res["ref"], float)
        pi, pj = self.pair_i.copy(), self.pair_j.copy()
        n = self.lg_nbar.size
        more = {}
        if self.GRID_NAME == "grid59":             # as ptbackbone's VelThr.predict since 2026-11-25: NaN inside the minimum pair separation
            r_c, inside = self.predictor(far).exclusion(th, self.lg_nbar, G["pi"], G["pj"], anchor)      # of THIS cosmology
            M = np.where(inside, np.nan, M)
            more = {"inside_r_min": np.array(inside, bool), "r_c": np.array(r_c, float)}
        if pairs is not None:
            sel, pi, pj = self._select_pairs(pairs, pi, pj, n)
            M, below, Mpt, Mref = M[sel], below[sel], Mpt[sel], Mref[sel]
            if more:
                more["inside_r_min"] = more["inside_r_min"][sel]
        cube = np.full((n, n, M.shape[1]), np.nan)
        cube[pi, pj] = M
        cube[pj, pi] = M
        validity = self._validity(tables_source=tables_source, n_not_emulated=int(below.sum()), anchor=anchor, far=far,
                                  n_inside=int(more["inside_r_min"].sum()) if more else None)
        validity["pairs"] = {"n_pairs": int(pi.size), "convention": "pair_i, pair_j index lg_nbar; all i <= j, j the sparser member"}
        if self.MOMENT != "m10":
            validity["nonpositive_dispersion"] = self._nonpositive(M)
        # every array returned is a copy (a caller who changed one in place must not change later predictions)
        return {"moment": self.MOMENT, self.MOMENT: M, "cube": cube, "not_emulated": below, "r": self.r.copy(), "r_edges": self.r_edges.copy(), **more,
                "kind": "bin averages", "pair_i": pi, "pair_j": pj, "pair_keys": [(int(i), int(j)) for i, j in zip(pi, pj)],
                "lg_nbar": self.lg_nbar.copy(),
                "levels": self.levels.copy(), "M_PT": Mpt, "M_ref": Mref,
                "nuisance": np.array(res["nuis"], float), "b1E": b1E, "b1E_err_frac": sig, "alpha0": float(a0), "alpha0_err": float(sig_a),
                "extrapolated": np.zeros(n, bool), "clipped_level_lg_nbar": self.lg_nbar.copy(), "lg_mass_cut": np.full(n, np.nan),
                "held": np.zeros(M.shape, bool), "clipped": np.zeros(M.shape, bool),
                "units": UNITS[self.MOMENT], "definition": DEFINITION[self.MOMENT], "validity": validity, "theta": th,
                "theta_keys": tuple(self.theta_keys), "gravity": self.gravity, "redshift": float(self.redshift), "route": "pt_threshold_velocity",
                "r_convention": self._r_convention()}

    def _r_convention(self):
        return f"bin (r^2-weighted averages over halocat's {self.r.size} {self.GRID_NAME} shells; r = the shell centres of the training data)"

    def _levels(self, th, tb, twin, lg_nbar, *, pairs, extrapolate, tables_source, anchor, far=True):
        """The dict of ``predict(lg_nbar=[...])``: ptbackbone's ``VelThr.predict_levels`` on the requested samples, each a trained
        level (within 0.003 dex) or sparser than the trained edge (the mass extrapolation). ``tb`` None with ``anchor="tabemu"``:
        ptbackbone builds the tables and the anchor from the table emulator in use (its default); else the given tables and the
        CAMB anchor."""
        lgn = np.array(np.atleast_1d(lg_nbar), dtype=np.float64).reshape(-1)      # a copy: it is returned
        if lgn.size == 0:
            raise ValueError("lg_nbar is empty: give at least one sample (log10 of the number density in (h/Mpc)^3), or leave lg_nbar "
                             "unset for the 406 pairs of the 28 trained levels")
        if not np.all(np.isfinite(lgn)):
            raise ValueError("lg_nbar must be finite (log10 of the number density in (h/Mpc)^3)")
        lgn_tr = self.lg_nbar
        new = lgn < float(lgn_tr.min()) - LEVEL_SNAP_DEX
        if new.any() and extrapolate is not None and not extrapolate:
            raise RangeError(f"lg n {lgn[new].tolist()} sparser than the sparsest trained level {lgn_tr.min():.3f} and "
                             "extrapolate=False: leave extrapolate unset (or True) for the mass extrapolation")
        if self.LGN_MIN > LGN_EXTRAP_MIN_BY_MOMENT[self.MOMENT]:   # a label kept at a tighter limit than ptbackbone's for its moment
            VX.clip_levels(lgn, lgn_tr, self.LGN_MIN)               # ptbackbone's own refusal, with this label's limit
        _, _, sig_tr, sig_a = self._bias_with_errors(th, anchor)
        P = self.predictor(far)
        o = P.predict_levels(th, lgn, None, None, "emulated") if anchor == "tabemu" else P.predict_levels(th, lgn, tb, twin)
        M, below = np.array(o[self.MOMENT], float), np.array(o["below_floor"], bool)
        held, clipped_cells = np.array(o["held"], bool), np.array(o["clipped"], bool)
        pi, pj = np.array(o["pair_i"]), np.array(o["pair_j"])
        b1, extrapolated = np.array(o["b1"], float), np.array(o["extrapolated"], bool)
        clipped = np.array(o["clipped_level_lg_nbar"], float)
        c = np.array([int(np.argmin(np.abs(lgn_tr - x))) for x in clipped])
        sig = np.where(extrapolated, np.asarray(o["b1_sigma_frac"], float), np.asarray(sig_tr, float)[c])
        n = lgn.size
        # ptbackbone's predict_levels on grid59 (since 2026-11-25): M is NaN inside the minimum pair separation at theta, with these keys
        inside = np.array(o["inside_r_min"], bool) if "inside_r_min" in o else None
        if pairs is not None:
            sel, pi, pj = self._select_pairs(pairs, pi, pj, n)
            M, below, held, clipped_cells = M[sel], below[sel], held[sel], clipped_cells[sel]
            inside = None if inside is None else inside[sel]
        cube = np.full((n, n, M.shape[1]), np.nan)
        cube[pi, pj] = M
        cube[pj, pi] = M
        validity = self._validity(tables_source=tables_source, n_not_emulated=int(below.sum()), anchor=anchor, extrapolation=o["validity"], far=far,
                                  n_inside=None if inside is None else int(inside.sum()))
        if self.LGN_MIN > LGN_EXTRAP_MIN_BY_MOMENT[self.MOMENT]:   # ptbackbone's record speaks of its own limit for the moment: say this label's
            validity["extrapolation"]["served_to_by_this_label"] = (
                f"lg n >= {self.LGN_MIN}: {self.LABEL} is kept at the limit it had until 2026-11-23 (a sparser sample raises); the limit "
                f"{LGN_EXTRAP_MIN_BY_MOMENT[self.MOMENT]} and the keys `checked`, `served_to`, `density_standard` of this record are ptbackbone's for the moment")
        validity["pairs"] = {"n_pairs": int(pi.size), "n_with_a_new_member": int((extrapolated[pi] | extrapolated[pj]).sum()),
                             "n_with_two_new_members": int((extrapolated[pi] & extrapolated[pj]).sum()),
                             "convention": "pair_i, pair_j index lg_nbar; all i <= j by default"}
        if extrapolated.any():                           # haloemu's summary of the guard, beside ptbackbone's record (which is left as it is)
            m = self.MOMENT
            validity["extrapolation_guard"] = {
                "hold_below_Mpc_h": {"one_new_member": R_HOLD[m], "two_new_members": R_HOLD_TWO[m]},
                "clip_B": {"one_new_member": CLIP_B[m][0], "two_new_members": CLIP_B[m][1]},
                "n_held_cells": int(held.sum()), "n_clipped_cells": int(clipped_cells.sum()),
                "masks": "`held`: the cells that carry the edge pair's value; `clipped`: the cells the clip moved to the end of its interval",
                "why": EXTRAPOLATION["guard_why"], "limits": list(self.LIMITS)}
        if self.MOMENT != "m10":
            validity["nonpositive_dispersion"] = self._nonpositive(M)
        more = {} if inside is None else {"inside_r_min": inside, "r_c": np.array(o["r_c"], float)}
        if self.LGN_MIN < LGN_EXTRAP_VALIDATED:           # a label served beyond the validated density (m10): which samples are beyond it
            beyond = np.array(o["validity"]["beyond_validated_density"], bool)
            more.update({"beyond_validated": beyond, "density_status": list(o["validity"]["density_status"])})
            validity["pairs"]["n_with_a_member_beyond_the_validated_density"] = int((beyond[pi] | beyond[pj]).sum())
            if beyond.any():
                validity["extrapolation_guard"]["beyond_validated_density"] = (
                    f"{int(beyond.sum())} of the samples are sparser than lg n = {LGN_EXTRAP_VALIDATED}: CHECKED at the three fiducials and "
                    "accepted by the user 2026-11-23, NOT validated (validity['extrapolation']['checked'])")
        return {"moment": self.MOMENT, self.MOMENT: M, "cube": cube, "not_emulated": below, "r": self.r.copy(), "r_edges": self.r_edges.copy(), **more,
                "kind": "bin averages", "pair_i": pi, "pair_j": pj, "pair_keys": [(int(i), int(j)) for i, j in zip(pi, pj)], "lg_nbar": lgn,
                "levels": self._match_levels(lgn), "b1E": b1, "b1E_err_frac": sig, "alpha0": float(o["alpha0"]), "alpha0_err": float(sig_a),
                "extrapolated": extrapolated, "clipped_level_lg_nbar": clipped,
                "lg_mass_cut": np.array(o["lgM_cut_abundance_matched"], float), "held": held, "clipped": clipped_cells,
                "units": UNITS[self.MOMENT], "definition": DEFINITION[self.MOMENT], "validity": validity, "theta": th,
                "theta_keys": tuple(self.theta_keys), "gravity": self.gravity, "redshift": float(self.redshift), "route": "pt_threshold_velocity",
                "r_convention": self._r_convention()}

    @staticmethod
    def _no_var(return_var):
        if return_var:
            raise NotImplementedError("the velocity emulators serve no predictive variance (return_var=True); the accuracy is in "
                                      "validity['accuracy']")

    def emulated_tables(self, theta):
        """(tables, twin) at theta from the table emulator in use: ptbackbone's ``api.velthr_tables`` with this emulator's
        grid, quadrature and f(R) route (``Tables.from_inputs``), and the LCDM twin's linear asymptotes an f(R) dispersion
        needs (``exact.twin``), else None. What ptbackbone's ``VelThr.tables_at(theta, "emulated")`` returns."""
        st = self.settings
        self.table_emulator()
        return API.velthr_tables(self._theta(theta), self.gravity, self.r_edges, st.quad_points, st.fr_route, "emulated", self._twin_needed())

    def predict(self, theta, *, lg_nbar=None, pairs=None, extrapolate=None, linear_pk=None, twin_linear_pk=None, return_var=False,
                seed_debias=None, threads=1, tables="emulated", far_line=None):
        """The moment's dict at ONE cosmology, on this emulator's shells (n_r = 59 for m10, 37 for c20 and c02).
        ``lg_nbar=[...]`` (the keyword of ``xi_hh_nbar_pt``): the pairs of a chosen set of
        samples, each a trained level (within 0.003 dex) or sparser than the trained edge, down to the moment's limit: lg n =
        -6.031 for c20 and c02, -7.38 for m10, of which only the part down to -6.031 is validated (the mass
        extrapolation in its guarded form: module text; ``extrapolate=False`` refuses it instead; a density between two trained
        levels or sparser than the limit raises); the dict then has the samples' ``lg_nbar``, ``levels`` (-1 for a new sample),
        ``b1E``, ``extrapolated``, ``clipped_level_lg_nbar``, ``lg_mass_cut``, the masks ``held`` and ``clipped`` [n_pair, n_r]
        (the cells that carry the edge pair's value; the cells the clip moved: bounds, not predictions; an empty list raises), for m10 also
        ``beyond_validated`` [n_sample] (True for a sample sparser than -6.031: checked at the three fiducials and accepted by
        the user, not validated) and ``density_status``, ptbackbone's record
        under ``validity["extrapolation"]`` and haloemu's summary under ``validity["extrapolation_guard"]``, and no ``M_PT``,
        ``M_ref``, ``nuisance``. ``pairs=(i, j)`` selects pairs of the samples. ``far_line`` (m10 only): True, the default,
        composes with the straight-line correction of the large scales the trained file carries; False without it (module
        text); ``validity["far_line"]`` records it; any other emulator raises on the keyword. m10 only, with or without ``lg_nbar``
        (since 2026-11-25): ``inside_r_min`` [n_pair, n_r], True where the cell lies inside the minimum pair separation of the
        requested cosmology (its lower edge below 0.95 r_c of the pair's heavier sample; the moment is NaN there), and ``r_c``
        [n_sample] in Mpc/h; ``validity["minimum_separation"]`` has the rule and its limits. ``tables="emulated"`` (the default since 2026-11-19, as in ptbackbone): the
        backbone tables, the LCDM twin's asymptotes and the linear P(k) of the bias anchor from the released table emulator
        ``tabemu_pt`` (tens of milliseconds at a new theta; inside its design box, which is the training design).
        ``tables="runtime"`` (``"exact"`` is the same): the run-time path, the only one until 2026-11-19 and unchanged (CAMB,
        velocileptors, the lattice correction; for fRn1 the f(R) growth and the f(k) increments; about 40-70 s at a new theta,
        then cached and shared by the three moments; ``threads`` for velocileptors).
        ``linear_pk=(k, P)``: a z = 0 linear P(k) (h/Mpc, (Mpc/h)^3) in place of CAMB's for run-time tables (cached under its
        sha256; ``twin_linear_pk`` the LCDM twin's for the f(R) dispersions, default the same); the bias anchor then uses CAMB,
        and ``tables`` is not read. ``seed_debias`` is inert; ``return_var`` is not served."""
        self._no_var(return_var)
        far = self._far(far_line)
        th = self._theta(theta)
        if linear_pk is None and TE.table_source(tables) == "emulated":
            self._refuse_outside(th)                           # refuse a theta outside the design before anything is read
            if lg_nbar is None:
                tb, twin = self.emulated_tables(th)
            else:                                              # ptbackbone's predict_levels builds them from the table emulator in use
                self.table_emulator()
                tb = twin = None
            return self._compose(th, tb, twin, tables_source="emulated", anchor="tabemu", lg_nbar=lg_nbar, pairs=pairs, extrapolate=extrapolate, far=far)
        self._check_range(th)                                  # refuse a theta outside the design before the tables
        if linear_pk is None:
            tb = self.runtime_tables(th, threads=threads)
            twin = lcdm_twin_linear(th, threads=threads) if self._twin_needed() else None
            src = "runtime"
        else:
            st = self.settings
            k, pk = linear_pk
            tb = velocity_tables_from_linear_pk(th, self.gravity, st.fr_route, self.r_edges, k, pk, st.quad_points, threads=threads)
            tk, tp = twin_linear_pk if twin_linear_pk is not None else (k, pk)
            twin = lcdm_twin_linear(th, k=tk, pk=tp) if self._twin_needed() else None
            src = "given linear P(k)"
        return self.predict_from_tables(th, tb, twin_linear=twin, lg_nbar=lg_nbar, pairs=pairs, extrapolate=extrapolate, tables_source=src,
                                        far_line=far_line)

    def predict_cov(self, theta, *, seed_debias=None):
        raise NotImplementedError("the velocity emulators serve no covariance")


class VelNbarPTM10Emulator(_VelocityPTEmulator):
    """``vel_nbar_pt_m10``: the mean radial pairwise velocity m10 [km/s] of the 406 density-threshold pairs on the 59 grid59
    shells (ptbackbone velthr-m10-v6-grid59 with the straight-line correction of the large scales, since 2026-11-23; fRn1
    route F1ir; halocat's seed-correction release vel59-ratio-v1). See the module docstring; ``predict(theta)`` returns a dict
    with ``m10`` [406, 59], ``cube`` [28, 28, 59], ``not_emulated``, ``r``, ``r_edges``, ``pair_i``, ``pair_j``, ``lg_nbar``,
    ``M_PT``, ``M_ref``, ``nuisance``, ``b1E``, ``alpha0``, ``units``, ``validity`` ... and, since 2026-11-25, ``inside_r_min``
    [406, 59] (the cells inside the minimum pair separation of the requested cosmology: NaN in ``m10``) and ``r_c`` [28];
    ``far_line=False`` composes without the correction (one correction for both gravities since 2026-11-25); ``lg_nbar=[...]`` serves samples down to lg n = -7.38 (validated to -6.031 only). c20 and c02 are on 37
    shells: the three moments no longer share their radial grid."""

    MOMENT = "m10"
    LABEL = LABELS["m10"]
    VERSION = VELOCITY_VERSIONS["m10"]
    GRID_NAME = VELOCITY_GRIDS["m10"]
    SEED_TEXT = SEED_CORRECTION_GRID59
    LIMITS = GUARD_LIMITS_M10
    LGN_MIN = LGN_EXTRAP_CHECKED_M10


class VelNbarPTM10Mixed37Emulator(_VelocityPTEmulator):
    """``vel_nbar_pt_m10_mixed37``: the m10 emulator of velthr v5 on the 37 mixed37 shells, the files ``vel_nbar_pt_m10`` served
    from 2026-11-17 to 2026-11-23 (byte for byte). Kept because ``vel_massbin_c20`` needs m10 on c20's shells (the sum of
    v_r^2 is N (c20 + m10^2)); it is NOT the current m10: use ``vel_nbar_pt_m10``. Served, as until 2026-11-23, down to
    lg n = -6.031 (ptbackbone's own limit for m10 is -7.38 since 2026-11-23; a sparser sample raises here)."""

    MOMENT = "m10"
    LABEL = LABEL_M10_MIXED37


class VelNbarPTC20Emulator(_VelocityPTEmulator):
    """``vel_nbar_pt_c20``: the radial pairwise velocity dispersion c20 [(km/s)^2] of the 406 density-threshold pairs on the 37
    mixed37 shells (ptbackbone velthr-c20-v5; fRn1 route F1za). ``predict(theta)`` returns ``c20`` [406, 37] and the keys of
    ``vel_nbar_pt_m10``."""

    MOMENT = "c20"
    LABEL = LABELS["c20"]


class VelNbarPTC02Emulator(_VelocityPTEmulator):
    """``vel_nbar_pt_c02``: the second moment of one transverse pairwise velocity component c02 [(km/s)^2] of the 406
    density-threshold pairs on the 37 mixed37 shells (ptbackbone velthr-c02-v5; fRn1 route F1za). ``predict(theta)`` returns
    ``c02`` [406, 37] and the keys of ``vel_nbar_pt_m10``."""

    MOMENT = "c02"
    LABEL = LABELS["c02"]


class VelNbarPTC20Mixed37Emulator(VelNbarPTC20Emulator):
    """``vel_nbar_pt_c20_mixed37``: the c20 emulator of velthr v5 on the 37 mixed37 shells, the trained files ``vel_nbar_pt_c20``
    served from 2026-11-17 to 2026-11-27 (byte for byte). Kept so that the 37-shell set (m10, c20, c02) stays complete; it is NOT
    the current c20: ``vel_nbar_pt_c20`` (the second moments on 59 shells). Served, as until 2026-11-27, down to lg n = -6.031."""

    LABEL = LABEL_C20_MIXED37


class VelNbarPTC02Mixed37Emulator(VelNbarPTC02Emulator):
    """``vel_nbar_pt_c02_mixed37``: the c02 emulator of velthr v5 on the 37 mixed37 shells, the trained files ``vel_nbar_pt_c02``
    served from 2026-11-17 to 2026-11-27 (byte for byte). Kept so that the 37-shell set stays complete; it is NOT the current c02:
    ``vel_nbar_pt_c02``. Served, as until 2026-11-27, down to lg n = -6.031."""

    LABEL = LABEL_C02_MIXED37


#: the velthr classes of this module by moment (c20, c02: the v5 classes; their labels are the _mixed37 ones since 2026-11-27)
EMULATOR_CLASSES = {"m10": VelNbarPTM10Emulator, "c20": VelNbarPTC20Emulator, "c02": VelNbarPTC02Emulator}

__all__ = ["VelNbarPTM10Emulator", "VelNbarPTC20Emulator", "VelNbarPTC02Emulator", "VelNbarPTM10Mixed37Emulator", "EMULATOR_CLASSES", "LABELS",
           "LABEL_M10_MIXED37", "VelNbarPTC20Mixed37Emulator", "VelNbarPTC02Mixed37Emulator", "LABEL_C20_MIXED37", "LABEL_C02_MIXED37", "VELOCITY_VERSIONS", "VELOCITY_GRIDS", "SEED_CORRECTION_GRID59", "SEED_RELEASES", "GUARD_LIMITS_V5",
           "GUARD_LIMITS_M10", "LGN_EXTRAP_MIN_BY_MOMENT", "LGN_EXTRAP_CHECKED_M10", "CHECKED_STATUS", "PTBACKBONE_COMMIT_GRID59", "MOMENTS", "GRAVITIES",
           "REDSHIFT", "THETA_KEYS", "UNITS", "DEFINITION", "SEED_CORRECTION", "BIAS_VERSIONS", "VELOCITY_VERSION", "PTBACKBONE_COMMIT",
           "tables_from_arrays", "tables_from_mapping", "runtime_velocity_tables", "velocity_tables_from_linear_pk", "lcdm_twin_linear",
           "clear_velocity_cache", "npz_record", "RangeError", "EXTRAPOLATION", "EXTRAP_SERVED", "R_HOLD", "R_HOLD_TWO", "CLIP_B",
           "GUARD_LIMITS", "LGN_EXTRAP_MIN", "LGN_EXTRAP_VALIDATED", "served_bias_sha256", "PTBACKBONE_COMMIT_REVIEW", "MINIMUM_SEPARATION"]
