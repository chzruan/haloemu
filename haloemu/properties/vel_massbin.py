"""``vel_massbin_m10``, ``vel_massbin_c20``, ``vel_massbin_c02``: the pairwise velocity moments of haloes in mass bins,
M(r | M_i, M_j), from the density-threshold PT velocity emulators (LCDM and fRn1; z = 0.25 and, since 2026-12-21, any true
redshift from 0.25 to 1.00: "Other redshifts" below).

USER, 2026-11-20: "write the plan for transplant the velocity mass-bin conversion; then execute in subagents". The velocity
counterpart of ``xi_hh_massbin``. Design: ``analysis/vel_massbin_plan_20261120_v1/PLAN.md``; comparison with the simulations:
``REPORT.md`` there, summarised in ``ACCURACY`` below and in ``validity['accuracy']`` of every result.

Method (a threshold-to-bin conversion; no trained number of its own)
--------------------------------------------------------------------
Pair-weighted sums add, as pair counts do. For two cumulative threshold samples x, y (number densities n_x, n_y) and a shell:

    N(x, y)   = n_x n_y <1 + xi>          the pair density,
    S1(x, y)  = N m10                     the sum of v_r,
    S2r(x, y) = N (c20 + m10^2)           the sum of v_r^2,
    S2t(x, y) = N c02                     the sum of v_t^2 (one transverse component; its mean is zero).

1. Mass edges to densities: x_e = lg n(>= M_e; theta) from the released mass function ``hmf``, exactly as ``xi_hh_massbin``
   (its ``edge_densities``).
2. The corners at the edge densities:
   - the moments of the threshold pairs from ``vel_nbar_pt_<moment>`` (bin averages on the 59 grid59 shells: m10 since
     2026-11-23; c20 and c02 since 2026-11-27, as m10 and m20 of ``vel_nbar_pt_c20`` and m02 of ``vel_nbar_pt_c02``; from
     2026-11-20 to 2026-11-27 c20 and c02 were on the 37 mixed37 shells with m10 from ``vel_nbar_pt_m10_mixed37``);
   - <1 + xi> on each of those shells from point values of ``xi_hh_nbar_pt``, averaged with r^2 weights between the shell's
     edges (Gauss-Legendre, ``QUAD_POINTS`` per shell);
   - between two trained levels both are interpolated bilinearly in (lg n_1, lg n_2), shell by shell: ln<1 + xi> (the
     interpolant of ``xi_hh_massbin``) and the quantities named by ``INTERPOLATION_VARIABLE``; exact at the levels;
   - an edge sparser than the trained edge (lg n < -5.542) is not interpolated: the emulators are asked for that density
     itself (their mass extrapolations; the velocity ones down to lg n = -7.38, validated (m10) or tested (c20, c02) to
     -6.031 only; sparser edges raise).
3. Thresholds to bins by the four-corner mixed difference of each sum T in (N, S1, S2r, S2t),

       T_bin = T(a1, a2) - T(b1, a2) - T(a1, b2) + T(b1, b2),   a = the lower mass edge (the denser sample), b = the upper,

   and the moments of the bin pair: m10 = S1_bin / N_bin, c20 = S2r_bin / N_bin - m10^2, c02 = S2t_bin / N_bin. The identity
   is exact for shell sums.

Layers: the numerics (``shell_quadrature``, ``shell_average``, ``interp_linear``, ``corner_values``, ``mixed_difference_sums``,
``moments_from_sums``, ``cell_status``) know nothing of the emulators; ``convert`` composes them from loaded emulators; the three
plugin classes serve the labels.

Units and conventions: masses as log10 of M in Msun/h (the catalogues' total mass); r in Mpc/h; velocities in km/s (physical
peculiar velocities at the redshift of the result, z = 0.25 unless another is asked for; m10 negative for infall); bins in
ascending mass; theta = (Omega_m, h, n_s, S_8[, logf_R0]); ONE cosmology per call.

Status of a cell (bin pair, shell), returned as ``status``:

    0  all four corners on trained levels or between them, r >= 2.12 Mpc/h
    1  a corner from the velocity mass extrapolation (lg n >= -6.031), r >= 2.12 Mpc/h, not flagged by its guard
    2  a corner from the mass extrapolation in a cell its guard marks ``held`` or ``clipped`` (a bound, not a prediction)
    3  r < 2.12 Mpc/h with all corners trained (the velocity emulators' node bins: 5 shells on mixed37, 13 on grid59; xi_hh's
       one value per measurement shell)
    4  m10 only: a corner sparser than the validated density (-7.38 <= lg n < -6.031: mass edges between about 10^14.6 and
       10^15 at the fiducials), r >= 2.12 Mpc/h, not flagged by the guard: CHECKED at the three fiducials and accepted by the
       user on 2026-11-23, NOT validated

Cells of status 2 and 3 are NaN unless ``allow_unvalidated=True`` (c20, c02 since 2026-11-27: status 2 only; status 3 is served);
cells of status 4 are served, with their status.

m10, since 2026-11-25: ``vel_nbar_pt_m10`` returns NaN in the cells inside the minimum pair separation of the requested
cosmology (lower edge of the shell below 0.95 r_c of the pair's heavier sample). From 2026-11-25 to 2026-11-27 a mass-bin cell with
such a corner was NaN whatever its status (``inside_r_min`` then meant "a corner inside"). SINCE 2026-11-27 (USER: "yes, make
vel_massbin_m10 follow the zero-pair rule") m10 follows the ZERO-PAIR RULE of c20 and c02 described below: such a corner counts as
zero pairs, ``inside_r_min`` marks the cells with all four corners inside (no pairs: NaN) and ``zero_pair_corner`` the cells where
the rule acts. Every m10 value served before is unchanged; the rule only fills cells that were empty. What does change in the rule's
cells are the pair weights served with m10: ``N_bin`` and ``xi_shell`` are now those of the pairs outside the mask (``N_bin`` = 0
where all four corners are inside, where ``weight_nonpositive`` is then True), and ``status`` in a few cells (a corner inside no
longer carries its guard flag). m10 KEEPS ITS OWN STATUS RULES: status 3 (r < 2.12 Mpc/h) is NaN by default
(``allow_unvalidated=True`` returns it) and every extrapolated cell below 2.12 Mpc/h is status 2. So by default the rule fills
cells only where they are not hidden: at the fiducials none with the default bins; at low Omega_m with mass edges near 10^15
Msun/h some cells of status 4 above 2.12 Mpc/h. Record: analysis/vel_massbin_m10_zero_pair_20261127_v1/.

c20 and c02 since 2026-11-27 (USER decisions on the plan analysis/pt_velocity_second_grid59_plan_20261127_v1/PLAN.md): on the 59
grid59 shells, from the second moments ``vel_nbar_pt_c20`` (m10 and m20 of one call; its m10 is ``vel_nbar_pt_m10``'s) and
``vel_nbar_pt_c02`` (m02). The sums are S2r = N m20 and S2t = N m02 with m20 and m02 taken directly and interpolated themselves
between two trained levels (``m20``, ``m02`` in ``corner_values``); c20 of a bin = S2r / N - (S1 / N)^2. ZERO PAIRS INSIDE THE
MINIMUM SEPARATION: a threshold pair inside its minimum separation (``inside_r_min`` of the threshold call) counts as zero pairs in
the four-corner difference (N = S1 = S2 = 0), and a corner between two levels counts as zero pairs wherever a level pair that
carries weight in it is inside; so a bin's curve runs down to the minimum separation of its two lower mass cuts (the rule of
ptbackbone's scripts/vel_msum_mdif_massbin_test.py and of the halo-model sums). ``inside_r_min`` is then the cells with all four
corners inside (no pairs) and ``zero_pair_corner`` the cells where the rule acts (some corners inside, not all). The cells below
2.12 Mpc/h (status 3) are SERVED by default for c20 and c02, marked by their status; status 2 for them is a corner the continuation
holds or clips (and, for c20, a corner whose m10 the m10 continuation holds or clips): the second-moment continuation of one new
sample holds nothing, so an extrapolated cell below 2.12 Mpc/h is not status 2 by itself. Status 4 (a corner beyond lg n = -6.031)
applies to c20 and c02 too: they are served to lg n = -7.38, tested to -6.031 only. ``vel_massbin_c20`` also returns
``c20_caution`` (m10_bin^2 > 2 c20_bin or c20_bin not positive: a small difference of large numbers). Since 2026-11-27 the bin m10
of ``vel_massbin_m10`` equals the m10 inside ``vel_massbin_c20`` for the same edges wherever both have a value.

The third and fourth moments (2026-11-28; ``THIRD_MOMENTS``, ``FOURTH_MOMENTS`` below) follow the zero-pair rule and the status rules
of c20 and c02. Two things a caller must know about them, both written down after the independent review of 2026-11-28
(analysis/pt_velocity_fourth_grid59_release_20261128_v1/README.md, "Independent review, 2026-11-28"):

SIGN MARKS (``SIGN_MARKS``; since 2026-11-28, values unchanged, nothing clipped or blanked). A bin value is a difference of four
threshold sums, each with its own emulator error, so a bin can come out with a sign that no set of pairs can have. Every label
that returns one of these quantities returns its mark [n_bin, n_bin, n_shell], True where the value is finite and has that sign:
``c40_not_positive``, ``c22_not_positive`` (the central moments, as the threshold labels ``vel_nbar_pt_c40`` / ``_c22`` do),
``m40_not_positive``, ``m22_not_positive``, ``m04_not_positive`` (averages of even powers; c04 equals m04, read
``m04_not_positive`` for it), ``m30_not_negative``, ``m12_not_negative`` (negative in every cell of the threshold emulators, which
emulate ln(-m)). The counts are ``validity["n_cells_<mark>"]``. With the default 0.1-dex bins c40 is marked in 5-6 per cent of the
cells with a value (a few of them beyond 5 Mpc/h) and the moments about zero in 1-20 cells per call, all below 2.12 Mpc/h.

THE STATUS DEPENDS ON THE LABEL, not only on the mass edges and the shell. A cell is status 2 (NaN by default) where the guard of
ANY threshold moment the label is built from holds or clips a corner: ``vel_massbin_m40`` looks at m40's guard alone,
``vel_massbin_c40`` at those of m10, m20, m30 and m40. For the same edges ``vel_massbin_c40["m40"]`` therefore has MORE empty cells
by default than ``vel_massbin_m40["m40"]`` (the reviewer's case with edges beyond the trained range: 36 against 12 cells of status
2); where both have a value they are the same number, and with ``allow_unvalidated=True`` they are equal in every cell. Not
changed: decide which label to read, and compare ``status`` of the label actually called.

Other redshifts (2026-12-21; record ``analysis/vel_massbin_redshift_20261221_v1/README.md``)
--------------------------------------------------------------------------------------------
USER, 2026-12-21: "the mass-bin labels if you need them at the new redshifts". ``reg.predict("vel_massbin_<q>", gravity, z,
theta, edges=..., allow_unvalidated=...)`` answers at any TRUE redshift z from 0.25 to 1.00 for the thirteen labels and both
gravity models, as ``xi_hh_massbin`` does since 2026-12-19: the same recipe on the three kinds of labels AT THAT REDSHIFT, the
threshold velocity labels ``vel_nbar_pt_*`` (the emulators trained at z = 0.5054, 0.7482, 0.9990 within 0.002 of them, the
interpolation between the four trained redshifts elsewhere), ``xi_hh_nbar_pt`` and ``hmf``. ``convert`` is NOT changed: the
numbers of a label at a redshift are those of ``convert`` called with the labels loaded at that redshift, bit for bit. The
labels have no entry of their own at another redshift (``VEL_RECIPES_AT_REDSHIFT`` in :mod:`haloemu.registry` lets them read the
three labels there). Within the registry's tolerance of 0.25 (above 0.245, to 0.255; z = 0.245 itself is refused) nothing changed: every number and every text.
Outside 0.25-1.00 the labels raise the error of the threshold labels (``RedshiftNotServed``). What differs away from 0.25:

- the result is passed through :func:`for_redshift`: ``redshift`` is the redshift asked for, ``from_redshifts`` (the trained
  redshifts used) and ``method`` are added, and ``validity`` carries the record of that redshift: the accuracy measured there
  (``ACCURACY_REDSHIFT``, not the z = 0.25 text), ``limits`` (``LIMITS_REDSHIFT``), ``mass_function``, the status sentences of
  ``STATUS_LABELS_REDSHIFT`` and the seed treatment of these redshifts. ``units``, ``definition`` and ``route`` do not name a
  redshift and are as at z = 0.25. A direct call of ``convert`` with the objects of another redshift returns the same arrays with
  the z = 0.25 texts: use the labels or ``predict_unregistered``;
- the mass function is trained from 10^12.5 to 10^14.2 Msun/h there (to 10^14.7 at z = 0.25): its continuation is switched on
  for a higher edge (``xi_hh_massbin.hmf_trained_max``), a lower edge is refused by the mass function;
- an edge sparser than the trained samples takes the threshold labels' DEFAULT continuation at that redshift (no keyword is
  passed and none is taken): m10 and c20 from the ratio measured in the fiducial boxes of each trained redshift, m02 and the
  third and fourth moments from the rule of z = 0.25; they serve such samples to lg n = -7.378. THE STATUS CODES AND THEIR
  LIMITS ARE THOSE OF z = 0.25 (``cell_status``, unchanged); what they mean at these redshifts, where the z = 0.25 checks behind
  status 4 were not repeated, is written in ``LIMITS_REDSHIFT["densities"]``;
- whatever the threshold labels refuse at these redshifts is refused: ``tables="runtime"`` (``ValueError``), ``return_var``;
- the step of the threshold labels at z = 0.2558 carries over to bins with an edge beyond the trained samples, and the mass
  function changes at z = 0.255 (``LIMITS_REDSHIFT["step_at_z0.2558"]``).
"""
from __future__ import annotations

import numpy as np

from haloemu.properties import xi_hh_massbin as MB
from haloemu.properties.base import DerivedProperty

MOMENTS = ("m10", "c20", "c02")
LABELS = {m: f"vel_massbin_{m}" for m in MOMENTS}
#: the threshold moments a mass-bin moment is built from (c20 needs the sum of v_r as well as the sum of v_r^2)
NEEDS = {"m10": ("m10",), "c20": ("m10", "m20"), "c02": ("m02",)}
UNITS = {"m10": "km/s", "c20": "(km/s)^2", "c02": "(km/s)^2"}
DEFINITION = {"m10": "the mean radial pairwise velocity <v_r> of the pairs of two mass bins (negative: infall)",
              "c20": "the radial pairwise velocity dispersion <v_r^2> - <v_r>^2 of the pairs of two mass bins",
              "c02": "the second moment of one transverse component of the pairwise velocity, <v_t^2>, of the pairs of two mass bins"}
#: default mass-bin edges: those of ``xi_hh_massbin``, 0.1 dex over [12.8, 14.1]
DEFAULT_EDGES = MB.DEFAULT_EDGES.copy()
STATUS_TRAINED, STATUS_EXTRAPOLATED, STATUS_EXTRAPOLATED_GUARDED, STATUS_SMALL_R, STATUS_CHECKED = 0, 1, 2, 3, 4
STATUS_LABELS = {
    STATUS_TRAINED: "all four corners on trained levels or between them, r >= 2.12 Mpc/h",
    STATUS_EXTRAPOLATED: "a corner from the velocity mass extrapolation (lg n >= -6.031), r >= 2.12 Mpc/h (c20, c02: any r), not flagged by its guard",
    STATUS_EXTRAPOLATED_GUARDED: "a corner from the mass extrapolation in a cell its guard marks held or clipped (a bound, not a prediction)",
    STATUS_SMALL_R: "r < 2.12 Mpc/h, all corners trained: the velocity emulators' node bins; xi_hh has one value per measurement shell "
                    "there (m10: NaN by default; c20, c02: served)",
    STATUS_CHECKED: "a corner sparser than the validated density (-7.38 <= lg n < -6.031), not flagged by the guard (m10: r >= 2.12 Mpc/h): "
                    "m10 checked at the three fiducials and accepted by the user 2026-11-23; c20, c02 served since 2026-11-27; not validated",
}
#: shells whose centre lies below this radius are the velocity emulators' unvalidated node bins [Mpc/h] (the first five of
#: mixed37; the first 13 of grid59, which end at the edge 2.2334)
R_SMALL = 2.12
#: the sparsest density the velocity mass extrapolation is validated at; c20 and c02 are served no further
LGN_EXTRAP_MIN = -6.031
LGN_EXTRAP_VALIDATED = LGN_EXTRAP_MIN
#: the sparsest density served per moment (m10: -7.38 since 2026-11-23, a mass edge of 10^15 Msun/h at the fiducials; c20, c02:
#: -7.38 since 2026-11-27; between -6.031 and -7.38 not validated: status 4)
LGN_EXTRAP_MIN_BY_MOMENT = {"m10": -7.38, "c20": -7.38, "c02": -7.38}
#: the released threshold emulator each mass-bin moment takes each threshold quantity from (since 2026-11-27 c20 takes m10 and m20
#: from one call of vel_nbar_pt_c20, whose m10 is vel_nbar_pt_m10's; c02 takes m02 from vel_nbar_pt_c02)
SOURCES = {"m10": {"m10": "vel_nbar_pt_m10"}, "c20": {"m10": "vel_nbar_pt_c20", "m20": "vel_nbar_pt_c20"},
           "c02": {"m02": "vel_nbar_pt_c02"}}
#: the moments whose threshold pairs inside their minimum separation count as zero pairs: c20 and c02 since 2026-11-27, m10 too since
#: the same day (USER 2026-11-27: "yes, make vel_massbin_m10 follow the zero-pair rule"; until then a m10 cell with such a corner was NaN)
ZERO_PAIRS_INSIDE = ("m10", "c20", "c02")
#: the moments with the status rules of the second moments (2026-11-27): status 3 served by default, and an extrapolated cell below
#: 2.12 Mpc/h status 2 only where flagged; m10 keeps its own (status 3 NaN by default; every extrapolated cell below 2.12 is status 2)
SECOND_MOMENTS = ("c20", "c02")
#: the third moments (2026-11-28, USER "transplant the new emulators to haloemu"): m30 = <v_r^3> and m12 = <v_r v_t^2> of the pairs of
#: two mass bins by the same four-corner difference of pair sums (N m30, N m12, the moments about zero interpolated themselves), and
#: the central c30 = m30 - 3 m10 c20 - m10^3, c12 = m12 - m10 c02 of the BIN pair from the bin's own m10, c20, c02 (all sums from one
#: call of the threshold label). They follow the zero-pair rule and the status rules of the second moments. Kept apart from MOMENTS so
#: that the three labels of 2026-11-20/27 and their records stay as they were
THIRD_MOMENTS = ("m30", "m12", "c30", "c12")
ALL_MOMENTS = MOMENTS + THIRD_MOMENTS
LABELS.update({m: f"vel_massbin_{m}" for m in THIRD_MOMENTS})
NEEDS_THIRD = {"m30": ("m30",), "m12": ("m12",), "c30": ("m10", "m20", "m30"), "c12": ("m10", "m02", "m12")}


def needs(moment):
    """the threshold moments a mass-bin moment is built from (NEEDS for the three labels of 2026-11-27, NEEDS_THIRD for the third moments)"""
    return NEEDS[moment] if moment in NEEDS else NEEDS_THIRD[moment] if moment in NEEDS_THIRD else NEEDS_FOURTH[moment]


UNITS.update({m: "(km/s)^3" for m in THIRD_MOMENTS})
DEFINITION.update({"m30": "the third moment of the radial pairwise velocity about zero, <v_r^3>, of the pairs of two mass bins",
                   "m12": "<v_r v_t^2> (one transverse component, about zero) of the pairs of two mass bins",
                   "c30": "the central third moment <(v_r - <v_r>)^3> = m30 - 3 m10 c20 - m10^3 of the pairs of two mass bins",
                   "c12": "<(v_r - <v_r>) v_t^2> = m12 - m10 c02 of the pairs of two mass bins"})
LGN_EXTRAP_MIN_BY_MOMENT.update({m: -7.38 for m in THIRD_MOMENTS})
SOURCES.update({"m30": {"m30": "vel_nbar_pt_m30"}, "m12": {"m12": "vel_nbar_pt_m12"},
                "c30": {"m10": "vel_nbar_pt_c30", "m20": "vel_nbar_pt_c30", "m30": "vel_nbar_pt_c30"},
                "c12": {"m10": "vel_nbar_pt_c12", "m02": "vel_nbar_pt_c12", "m12": "vel_nbar_pt_c12"}})
# (ZERO_PAIRS_INSIDE stays the three labels of 2026-11-27; the third moments follow the same rule through THIRD_MOMENTS)
RECORD_THIRD = "analysis/pt_velocity_third_grid59_release_v3_20261128_v1/massbin/README.md"   # (first release: ..._release_20261128_v1)
#: the fourth moments (2026-11-28, USER "haloemu first, then the paper"): m40 = <v_r^4>, m22 = <v_r^2 v_t^2>, m04 = <v_t^4> of the pairs
#: of two mass bins by the same four-corner difference of pair sums (N m40, N m22, N m04, the moments about zero interpolated
#: themselves), and the central c40 = m40 - 4 m10 m30 + 6 m10^2 m20 - 3 m10^4, c22 = m22 - 2 m10 m12 + m10^2 m02, c04 = m04 of the BIN
#: pair from the bin's own sums (all from one call of the threshold label). Zero-pair rule and status rules of the second moments.
FOURTH_MOMENTS = ("m40", "m22", "m04", "c40", "c22", "c04")
ALL_MOMENTS = ALL_MOMENTS + FOURTH_MOMENTS
LABELS.update({m: f"vel_massbin_{m}" for m in FOURTH_MOMENTS})
NEEDS_FOURTH = {"m40": ("m40",), "m22": ("m22",), "m04": ("m04",), "c40": ("m10", "m20", "m30", "m40"), "c22": ("m10", "m02", "m12", "m22"),
                "c04": ("m04",)}
UNITS.update({m: "(km/s)^4" for m in FOURTH_MOMENTS})
DEFINITION.update({"m40": "the fourth moment of the radial pairwise velocity about zero, <v_r^4>, of the pairs of two mass bins",
                   "m22": "<v_r^2 v_t^2> (one transverse component, about zero) of the pairs of two mass bins",
                   "m04": "<v_t^4> (one transverse component, about zero) of the pairs of two mass bins",
                   "c40": "the central fourth moment <(v_r - <v_r>)^4> = m40 - 4 m10 m30 + 6 m10^2 m20 - 3 m10^4 of the pairs of two mass bins",
                   "c22": "<(v_r - <v_r>)^2 v_t^2> = m22 - 2 m10 m12 + m10^2 m02 of the pairs of two mass bins",
                   "c04": "<v_t^4> of the pairs of two mass bins (equal to m04)"})
LGN_EXTRAP_MIN_BY_MOMENT.update({m: -7.38 for m in FOURTH_MOMENTS})
SOURCES.update({"m40": {"m40": "vel_nbar_pt_m40"}, "m22": {"m22": "vel_nbar_pt_m22"}, "m04": {"m04": "vel_nbar_pt_m04"},
                "c40": {k: "vel_nbar_pt_c40" for k in NEEDS_FOURTH["c40"]}, "c22": {k: "vel_nbar_pt_c22" for k in NEEDS_FOURTH["c22"]},
                "c04": {"m04": "vel_nbar_pt_c04"}})
RECORD_FOURTH = "analysis/pt_velocity_fourth_grid59_release_20261128_v1/massbin/README.md"
#: the sign marks of the third and fourth moments (2026-11-28, after the independent review of that day found such values served
#: without a mark): returned quantity -> (name of the mark, the sign that marks it). A mark is True where the value is finite and has
#: that sign; the value itself is returned as it comes (not clipped, not blanked). c40, c22 (central) and m40, m22, m04 (averages of
#: even powers) are positive for any set of pairs; m30 and m12 are negative in every cell the threshold emulators serve. c04 = m04.
SIGN_MARKS = {"c40": ("c40_not_positive", "not_positive"), "c22": ("c22_not_positive", "not_positive"),
              "m40": ("m40_not_positive", "not_positive"), "m22": ("m22_not_positive", "not_positive"),
              "m04": ("m04_not_positive", "not_positive"), "m30": ("m30_not_negative", "not_negative"),
              "m12": ("m12_not_negative", "not_negative")}
SIGN_MARKS_NOTE = (
    "a mass-bin value is a difference of four threshold sums, each with its own emulator error, and can come out with a sign that no "
    "set of pairs can have. Marks [n_bin, n_bin, n_shell], True where the value is finite and has that sign: c40_not_positive, "
    "c22_not_positive, m40_not_positive, m22_not_positive, m04_not_positive (c04 equals m04), m30_not_negative, m12_not_negative, in "
    "every label that returns the quantity; counts in n_cells_<mark>. The values are returned as they come: NOT clipped, NOT blanked. "
    "Do not filter the marked cells silently in a sum over bins (for c20, dropping the bins whose value was not positive biased a "
    "galaxy sum high by 8-13 per cent at 1-3 Mpc/h); read the moments about zero where a central moment is marked")
LEVEL_SNAP_DEX = MB.LEVEL_SNAP_DEX
#: Gauss-Legendre points per velocity shell for the r^2-weighted average of 1 + xi
QUAD_POINTS = 16
#: what is interpolated between two trained levels for the velocity part (fixed in step 1 of the plan by the synthetic test of
#: haloemu/tests/test_vel_massbin.py, before any comparison with simulations; PLAN.md, "Details fixed before any comparison")
INTERPOLATION_VARIABLES = ("moment", "raw", "weighted")
INTERPOLATION_VARIABLE = "moment"
INTERPOLANT = {
    "pair_density": "bilinear in (lg n_1, lg n_2) of ln<1 + xi>, linear in <1 + xi> where a corner is not positive (xi_hh_massbin's)",
    "moment": "bilinear in (lg n_1, lg n_2) of the threshold moments m10, c20, c02 themselves (since 2026-11-27, for the mass-bin c20 "
              "and c02, of m10, m20 and m02 themselves)",
    "raw": "bilinear in (lg n_1, lg n_2) of m10 and of the raw second moments c20 + m10^2, c02",
    "weighted": "bilinear in (lg n_1, lg n_2) of the pair-weighted moments <1 + xi> m10, <1 + xi> (c20 + m10^2), <1 + xi> c02",
}
#: measured against boxes 6-100 of the three fiducials. c20, c02: analysis/vel_massbin_plan_20261120_v1/REPORT.md, sections 3 and
#: 6 (unchanged). m10: measured on 2026-11-23 for the grid59 emulator with this module's own conversion
#: (analysis/pt_velocity_m10_grid59_release_20261123_v1/massbin_m10/tables.md) and again on 2026-11-25 with the emulator as served
#: after its independent review (analysis/pt_velocity_m10_review_20261125_v1/massbin_m10/: tables.md, before_now.md); ACCURACY_M10 is
#: that paragraph alone
ACCURACY_M10 = (
    "m10 (since 2026-11-23 on the 59 grid59 shells, from vel_nbar_pt_m10 = velthr-m10-v6-grid59 with the large-scale correction; "
    "that emulator was reviewed independently on 2026-11-25 and released again that day: beyond 52 Mpc/h the standing of its "
    "correction and its trend with Omega_m, in validity['accuracy'] of vel_nbar_pt_m10, apply here too; the numbers below were "
    "measured again on 2026-11-25 with the emulator as served): measured at the LCDM fiducial, F5 and F6 only (they share their "
    "phases), against "
    "boxes 6-100 of halocat's grid59 products, over 2.12-150 Mpc/h, for the 276 pairs of 23 bins between density levels (about 0.1 dex "
    "in mass; the edges given as densities, so the map from mass to density by hmf is not part of these numbers). Medians over the bin "
    "pairs of a class, with the noise of the simulations taken out, at 2.12-5 / 5-10 / 10-30 / 30-60 / 60-150 Mpc/h (0.0: not "
    "distinguishable from the noise; single pairs are 2-5 times worse): two bins below 1.9-2.4 / 1.0-1.2 / 0.5-0.8 / 0.4-0.7 / 0.0-0.2 per "
    "cent; a bin below with a bin above 2.3-2.9 / 1.5-1.7 / 0.8-1.1 / 0.7-1.3 / 0.0-0.7; two bins above 4.0-4.3 / 3.4-3.5 / 1.8-2.3 / "
    "1.3-2.0 / 0.0-1.1; the bin that contains lg n = -4.2: its crosses 3.0-3.5 / 1.7-2.5 / 1.0-1.4 / 0.7-1.1 / 0.0-1.8, its auto "
    "10.7-16.3 / 6.1-7.1 / 1.5-2.4 / 1.0-2.6 / 0.0-4.0 (the infall 1-5 per cent too strong below 10 Mpc/h); bins with an extrapolated "
    "edge inside the validated range (lg n >= -6.031): crosses 3.4-4.0 / 1.6-1.8 / 1.2-1.6 / 1.0-1.2 / 0.0-1.1, autos and pairs of two "
    "such bins 2.7-4.0 / 1.8-4.1 / 1.9-2.6 / 0.0-1.4 / 0.0-2.2. The bins and the shells are not those of the statement made for the v5 "
    "emulator on the 37 shells (0.1-dex mass bins; two bins below 0.8-1.7 / 0.3-0.9 / 0.3-0.8 / 0.2-0.8 per cent to 59.65 Mpc/h): the "
    "two sets of numbers are not like for like. Cells that are NaN by default (the 13 shells below 2.12 Mpc/h): class medians 3-21 per "
    "cent over the cells outside the minimum pair separation, single pairs up to several times the value. "
    "THE MINIMUM PAIR SEPARATION: since 2026-11-27 (USER request) a threshold cell inside the minimum pair separation of the requested "
    "cosmology counts as ZERO PAIRS (the rule of vel_massbin_c20 and vel_massbin_c02): a mass-bin cell has no value only where all four "
    "of its corners are inside (inside_r_min), and the cells where some are inside (zero_pair_corner) take the moments of the pairs "
    "outside the mask. Every m10 value served before is unchanged; in the rule's cells N_bin, xi_shell and weight_nonpositive are now "
    "those of the pairs outside the mask (N_bin = 0 where all four corners are inside; at the LCDM fiducial with the default bins N_bin "
    "changed in 735 cells, all with no m10 value before) and status changed in a few cells (1-12 cells per call at low Omega_m with "
    "edges near 10^15). The newly filled cells, against the fiducials' mass-bin data (boxes 6-100, edges on density levels, "
    "allow_unvalidated=True; all at 0.5-2 Mpc/h): median |model / data - 1| 13-20 per cent for bins of about 0.1 dex and 2.2-4.0 for "
    "bins of 0.3-0.6 dex (LCDM / F5 / F6), against 1.8-2.6 and 0.5-0.8 for the cells served before in the same shells; the data's bins "
    "hold pairs inside the mask that the model counts as zero; away from the fiducials no data (record "
    "analysis/vel_massbin_m10_zero_pair_20261127_v1/). From 2026-11-25 to 2026-11-27 a cell with any corner inside was NaN. "
    "Where the rule acts by default: this never touches a cell of status 0 or 1: over the 1648 cosmologies of the table emulator's design the "
    "minimum separation of a sample down to lg n = -6.031 stays below 2.2334 Mpc/h, the lower edge of the first shell returned by "
    "default. Cells of status 4 are touched at low Omega_m: the minimum separation of a sample at lg n = -7.0 / -7.38 exceeds 2.2334 "
    "Mpc/h at 125 / 206 of the 656 LCDM design cosmologies (190 / 300 of the 992 of fRn1) and reaches the shell 3.54-3.97 Mpc/h at "
    "Omega_m = 0.15; at the three fiducials no cell of status 0, 1 or 4 is empty. "
    "BEYOND THE VALIDATED DENSITY (status 4: a corner at -7.38 <= lg n < -6.031; CHECKED at the three fiducials and accepted by the user "
    "on 2026-11-23, NOT VALIDATED; no other cosmology was looked at; served as ordinary numbers, user decision 2026-11-25): mass bins "
    "between 10^14 and 10^15 Msun/h against catalogue measurements of boxes 6-100 (the reviewer's of 2026-11-25; the measurement of "
    "2026-11-23 was deleted, the two agree to the printed digits where both were scored), the mean of (emulator - data) / |data| over "
    "5-20 / 20-50 / 50-100 / 100-150 Mpc/h. [14.6, 14.8) auto: "
    "-1.8 to +0.7 / +2.4 to +3.8 / -0.5 to +0.6 / -2.0 to -0.5 per cent, single shells off by up to 10 per cent (the data's own error "
    "per shell is 2.4-4.8 per cent), and +0.9 to +6.3 per cent at 2.12-5 Mpc/h. [14.8, 15.0) auto: +2.5 to +6.2 / +6.8 to +9.3 / -0.4 "
    "to +2.0 / +0.2 to +3.5 per cent (the infall too weak below 50 Mpc/h), the scatter from shell to shell 16-18 per cent at 5-20 Mpc/h "
    "(22-25 at 5-10, 9-11 at 10-20) with single shells off by 30-33 per cent (the data's error per shell 5-13 per cent): not usable "
    "shell by shell below about 20 Mpc/h; no cell with enough pairs below 5 Mpc/h. Their cross: -0.3 to +3.6 / +3.6 to +5.1 / +1.5 to "
    "+2.0 / -1.8 to +1.0 per cent. The crosses of [14.8, 15.0) with lighter bins, where the data are good to 1-1.5 per cent per shell "
    "(found by the review of 2026-11-25): with [14.0, 14.2) the mean is +3.5 to +6.3 per cent and the rms 6.8-8.7 at 5-20 Mpc/h "
    "(single shells +12 to +17, rms 13-20 at 2.12-5 Mpc/h); with [14.2, 14.4) +3.4 to +7.6 and 6.6-8.2 (single shells +12 to +15, rms "
    "6.9-9.0 at 2.12-5 Mpc/h); beyond 20 Mpc/h their means are within -0.9 to +4.7 per cent. One cell is "
    "flagged by the guard (5.95 Mpc/h, the auto of [14.8, 15.0) at F6: NaN by default). hmf maps the edge 10^15 Msun/h to lg n = -7.36 "
    "(LCDM, F6) and -7.33 (F5), 0.01 dex denser than the catalogues (-7.37, -7.33): served at the three fiducials; where a mass edge "
    "falls below lg n = -7.38 the call raises. Away from the fiducials the guard clips at most design points near 10^15: those cells "
    "are status 2 (NaN by default). Since 2026-11-25 a bin with an edge beyond the trained edge carries the large-scale correction of "
    "its edge pair (until then the correction grew with the density, to -5 per cent at 150 Mpc/h for two samples at lg n = -7.38). "
    "The large-scale correction of vel_nbar_pt_m10 changes the mass-bin moments at 60-150 Mpc/h by 0.6 per cent (median; at most 2.9), "
    "about as much as the threshold moments (0.5; at most 1.8): it does not cancel in the conversion. With it the mean offset of the "
    "bins below lg n = -4.2 at 60-150 Mpc/h is +0.7 to +0.8 per cent, without it -0.2 to -0.3 per cent. Record: "
    "analysis/pt_velocity_m10_review_20261125_v1/massbin_m10/. ")
ACCURACY = (
    "Measured at the LCDM fiducial, F5 and F6 only, against boxes 6-100. c20 and c02 OF THE 37-SHELL RECIPE SERVED UNTIL 2026-11-27 (kept "
    "here for the record; since 2026-11-27 vel_massbin_c20 and vel_massbin_c02 are on the 59 shells and ACCURACY_SECOND_GRID59 applies): for "
    "0.1-dex bins at 2.12-59.65 Mpc/h. 60-150 Mpc/h is "
    "not tested end to end: there the validation of the threshold emulators vel_nbar_pt_* applies, and the conversion is the same "
    "arithmetic. The numbers are medians over the bin pairs of a class, with the noise of the simulations taken out, in the ranges "
    "2.12-5 / 5-10 / 10-30 / 30-59.65 Mpc/h; single pairs are 2-5 times worse. 'Below' and 'above' refer to the level cut of the "
    "threshold emulators at lg n = -4.2 (about 10^13.6-13.7 Msun/h at the fiducials). "
    + ACCURACY_M10 +
    "c20: two bins below 2.1-3.6 / 0.5-1.8 / 0.2-0.7 / 0.0-0.4 per cent; a bin below with a bin above 5.2-8.8 / 1.7-2.4 / 0.7-1.0 / "
    "0.2-0.4; two bins above 20-75 / 3-10 / 1.9-2.6 / 0.5-1.3 (below 5 Mpc/h single pairs are off by more than the value itself); "
    "the bin that contains lg n = -4.2: crosses 6.1-7.5 / 1.2-2.8 / 0.9-1.0 / 0.1-0.3, auto 7-15 / 0-2.5 / 2.2-5.0 / 0.5-1.3; an "
    "extrapolated edge: crosses 22-26 / 4.1-5.7 / 0.9-1.3 / 0.0-0.3, autos 23-39 per cent at 5-10 Mpc/h, 0.5-7.5 at 10-30, about 1 "
    "at 30-59.65 (NaN by default below 5.04 Mpc/h, where the guard holds). "
    "c02: two bins below 1.2-3.5 / 0.4-1.6 / 0.2-0.9 / 0.0-0.4 per cent; a bin below with a bin above 3.7-4.0 / 1.4-2.3 / 0.7-1.1 / "
    "0.2-0.5; two bins above 5.3-15 / 4.0-7.4 / 1.2-4.4 / 0.4-1.9; the bin that contains lg n = -4.2: crosses 3.5-4.4 / 0.7-1.8 / "
    "0.6-1.2 / 0.3-0.8, auto 4.4-6.9 / 2.5-5.8 / 1.5-4.4 / 0.6-1.7; an extrapolated edge: crosses 4.0-4.2 / 1.5-2.5 / 0.8-1.3 / "
    "0.2-0.5, autos 8-12 per cent at 5-10 Mpc/h, 0-3 at 10-30, about 1 at 30-59.65. "
    "No class has an amplitude offset above 1.5 per cent on the dense side; F5 is 0.5-1.5 per cent high in c20 and c02 below 10 Mpc/h. "
    "The conversion alone, applied to the measured threshold surface (measured on the 37 shells, for 0.1-dex mass bins), agrees with the "
    "measured bins to 0.01-0.06 per cent (class "
    "medians); it makes |m10| too large by 0.06 per cent (dense bins, F5 and F6) to 0.24 per cent (the auto of the bin at "
    "lg n = -4.2), the bias of the linear interpolation between levels; c20 and c02 show none. The differencing enlarges the errors "
    "of the threshold emulators by about n(>= lower edge) / n_bin, returned as 'enlargement' (3-4.6 for the default bins at the "
    "LCDM fiducial); wider bins are expected to do better, bins narrower than 0.1 dex and cosmologies far from the fiducial can be "
    "much worse. For c20 and c02 the edge 10^14.6 Msun/h is refused at the LCDM fiducial and at F6 (lg n = -6.045 and -6.043, beyond "
    "their floor -6.031) and served at F5; for m10 it is served (its floor is -7.38). Beyond 120.5 Mpc/h the pair weights use xi_hh_nbar_pt's PT backbone outside its "
    "measured range. Not measured: other bin widths, cosmologies away from the fiducials. Cells that are NaN by default (c20, c02): below "
    "2.12 Mpc/h (class medians 3-27 per cent, single pairs far worse) and the cells the extrapolation's guard holds or clips "
    "(12-290 per cent).")
#: c20 and c02 on the 59 grid59 shells (since 2026-11-27), copied from ptbackbone PROGRESS.md (master 6a0f446) lines 3277-3287 and
#: 3293-3300 (scripts/vel_msum_mdif_massbin_test.py, <data_root>/velthr/msum_mdif/v3-grid59/massbin/massbin_test_<gravity>.txt), with
#: haloemu's own re-score of the conversion as served (analysis/pt_velocity_second_grid59_release_20261127_v1/massbin/README.md)
ACCURACY_SECOND_GRID59 = (
    "c20 and c02 on the 59 grid59 shells (since 2026-11-27), from the second-moment emulators v3-grid59 (vel_nbar_pt_c20, vel_nbar_pt_c02; "
    "m10 from vel_nbar_pt_m10). Measured by ptbackbone at the LCDM fiducial, F5 and F6 only (they share their phases), against the "
    "fiducials' mass-bin data of boxes 6-100 (the stored pair counts and velocity sums of halocat's grid59 fiducial products, differenced "
    "in the same way), for bins between trained levels (the edges given as densities, so the map from mass to density by hmf is not part "
    "of these numbers), median |model / data - 1| at 2-5 | 5-10 | 10-43 Mpc/h, LCDM / F5 / F6: bins of 0.3-0.6 dex inside the trained "
    "range c20 4.0/6.8/4.5 | 0.9/1.2/1.2 | 0.24/0.38/0.32 per cent, c02 1.4/2.9/2.1 | 0.67/1.4/1.2 | 0.24/0.51/0.45 per cent; bins of about "
    "0.1 dex (between neighbouring levels, 0.07-0.13 dex) c20 14/20/20 | 3.8/4.6/4.5 | 0.61/0.87/0.84 per cent, c02 4.8/7.6/7.1 | "
    "2.2/3.5/3.4 | 0.66/1.1/0.96 per cent: a 0.1-dex bin holds 4-13 per cent of its thresholds' pairs and magnifies the emulators' "
    "shell-to-shell noise about tenfold inside 10 Mpc/h (`enlargement`). The xi_hh emulator adds almost nothing. No mass-bin accuracy "
    "below 2 Mpc/h is quoted (the test starts at 2 Mpc/h): the cells of status 3 are served, not validated as mass bins. ZERO PAIRS: "
    "a threshold pair inside its minimum separation counts as zero pairs (USER 2026-11-27: the curves 'should go down to much smaller "
    "scales where there are still data'); pairs INSIDE the minimum-separation mask exist in the data (the first masked shell holds 6-16 "
    "per cent of the pairs of the first shell outside, with second moments 2.5-4.7 times lower), so in the shells where the rule acts "
    "(`zero_pair_corner`) the bin's moments are those of its pairs outside the mask only. Beyond the trained edge the second-moment "
    "continuation is TESTED TO lg n = -6.031 ONLY, NOT VALIDATED BEYOND (status 4): the rebuilt c20 of a threshold pair with a new "
    "sample is not usable inside 10 Mpc/h, c02 of two new samples is 17-40 per cent off inside 10 Mpc/h at the fiducials. In a halo "
    "model (ptbackbone PROGRESS 3293-3300, halobias analysis/hod_velocity_c20_c02_grid59_20261127_v1): all hosts, all galaxy pairs, "
    "with the mass range continued to lg n = -7.38, c20 within 0.4-0.7 per cent at 3-5 and 0.1-0.5 per cent at 5-20 Mpc/h at the "
    "fiducials, c02 within 0.7-0.8 and 0.1-0.25 per cent; do NOT drop single cells whose differenced c20 is not positive (it biased the "
    "galaxy c20 high by 8-13 per cent at 1-3 Mpc/h). The haloemu conversion as served (default mass edges mapped by hmf, interpolation "
    "between levels) was compared with the same data on 2026-11-27: analysis/pt_velocity_second_grid59_release_20261127_v1/massbin/. "
    "Other bin widths and cosmologies away from the fiducials are not measured.")
#: the accuracy statement each mass-bin label returns in validity['accuracy']
ACCURACY_BY_MOMENT = {"m10": ACCURACY, "c20": ACCURACY_SECOND_GRID59, "c02": ACCURACY_SECOND_GRID59}
ACCURACY_THIRD_GRID59 = (
    "nothing fitted. With the retrained third-moment files (v2-grid59, halocat release vel59-raw-ratio-v3: uncorrected inside 5 Mpc/h, "
    "the full fiducial ratio beyond 20, faded in between; served since the update of 2026-11-28). The same conversion in ptbackbone "
    "(scripts/vel_m3_massbin_test.py; bins between trained levels, no interpolation) against the LCDM fiducial's own mass-bin data, "
    "boxes 6-100, median |converted / data - 1| at 2-5 | 5-10 | 10-43 | 43-153 Mpc/h, per cent: bins of 0.3-0.6 dex m30 1.5 | 1.0 | 0.4 | "
    "0.8, m12 1.3 | 1.0 | 0.4 | 0.7, c30 22 | 4.2 | 1.4 | 2.0, c12 26 | 3.4 | 1.4 | 1.1; bins of about 0.1 dex m30 5.2 | 2.6 | 1.3 | 0.9, "
    "m12 4.5 | 2.3 | 1.1 | 0.9, c30 48 | 10 | 3.9 | 2.7, c12 46 | 8.9 | 3.6 | 2.0; inside 2 Mpc/h m30 and m12 2.4-2.7 % (wide) and "
    "11-12 % (narrow), the central moments 33-139 %. Against the first files (v1-grid59, the full ratio at every separation): narrow "
    "bins better by up to a third inside 10 Mpc/h (m30 7.2 -> 5.2 at 2-5 Mpc/h), wide bins better inside 2 Mpc/h (4.1 -> 2.7) and "
    "slightly worse at 2-10 Mpc/h (m30 1.2 -> 1.5, 0.7 -> 1.0), where the correction of the training data is now partial and the first "
    "files had been tied to the same fiducial boxes. The central moments are small differences of the raw ones (median |c30 / m30| "
    "of the data 0.09-0.13 below 5 Mpc/h, 0.24-0.28 beyond), and they are built with m10, c20, c02 from emulators trained on an older "
    "correction (applied from about 2 Mpc/h outwards), so below 20 Mpc/h they mix two corrections: READ m30 AND m12. AS SERVED with "
    "the default 0.1-dex mass bins (independent review of 2026-11-28; LCDM (0.27, 0.72, 0.955, 0.79), LCDM (0.18, 0.76, 0.945, 0.70) "
    "and fRn1 (0.29, 0.66, 0.965, 0.80, -5.3)) m30 is not negative in 4-12 and m12 in 5-20 of about 9,300 cells per call, all below "
    "2.12 Mpc/h: marked `m30_not_negative`, `m12_not_negative` since 2026-11-28 (counts in validity), not clipped, not blanked. Bins with a corner "
    "beyond the trained edge: m30 6.8-9.6 % at 2-5 Mpc/h, 1.3-2.2 % at 10-43; the continuation is TESTED TO lg n = -6.031 ONLY (status "
    "4 beyond). In a halo model (halobias analysis/hod_velocity_c30_c12_grid59_v3_20261128_v1): hosts below 10^14, all galaxy pairs, "
    "m30 and m12 within 0.4-2.0 per cent at 1-3 Mpc/h and 0.1-0.6 per cent at 3-60 Mpc/h at LCDM, F5, F6 (first files: 0.5-1.1 and "
    "0.1-0.7). The haloemu conversion as served (default mass edges mapped by hmf, interpolation between levels) is compared with "
    "ptbackbone's at the trained levels in the record's massbin/ folder; other bin widths and cosmologies away from the fiducials are "
    "not measured.")
ACCURACY_BY_MOMENT.update({m: ACCURACY_THIRD_GRID59 for m in THIRD_MOMENTS})
ACCURACY_FOURTH_GRID59 = (
    "nothing fitted. The same conversion in ptbackbone (scripts/vel_m4_massbin_test.py; bins between trained levels, no interpolation) "
    "against the LCDM fiducial's own mass-bin data, boxes 6-100, median |converted / data - 1| at 0.5-2 | 2-5 | 5-10 | 10-43 | 43-153 "
    "Mpc/h, per cent. Bins inside the trained range: bins of 0.3-0.6 dex m40 2.6 | 1.5 | 1.4 | 0.55 | 0.29 (the data's own error 1.3 | "
    "0.82 | 0.71 | 0.54 | 0.50), m22 3.8 | 1.5 | 1.4 | 0.57 | 0.32, m04 5.8 | 2.6 | 2.0 | 0.57 | 0.28; bins of about 0.1 dex m40 8.8 | 5.0 | "
    "2.8 | 1.3 | 0.46, m22 10 | 4.7 | 2.8 | 1.3 | 0.46, m04 17 | 8.0 | 3.5 | 1.2 | 0.40; F5 and F6 alike (wide m40 5.3 | 3.4 | 1.9 | 0.80 | "
    "0.26 and 3.1 | 2.6 | 2.4 | 0.84 | 0.73). Bins with a corner beyond the trained edge (the continuation, fixed r / r_infall inside "
    "10 Mpc/h, with its edge rule since 2026-11-29): wide m40 19 | 8.3 | 3.8 | 1.9 | 0.55, m22 18 | 8.7 | 2.6 | 1.5 | 0.65, m04 15 | 7.5 | "
    "4.3 | 3.4 | 0.55; narrow m40 22 | 12 | 8.0 | 4.2 | 0.76, m04 37 | 17 | 9.8 | 4.1 | 1.0 (the edge rule changed the 0.5-2 Mpc/h band "
    "only: before it wide m40 12, m22 21, m04 22, narrow m40 23; the wide m40 bins got WORSE, 15 bin pairs, not looked into): LOW by "
    "7-15 % inside 5 Mpc/h; TESTED TO lg n = -6.031 ONLY (status 4 beyond). "
    "The central moments: for halo bins c40 and c22 are small differences of the raw moments inside about 5 Mpc/h (median |c40 / m40| "
    "of the data 0.13 at 2-5 Mpc/h for wide bins, 0.02-0.03 beyond the trained edge; |c22 / m22| 0.29 and 0.10) and are NOT forced to "
    "be positive: wide trained bins c40 16 | 15 | 2.7 | 0.82 | 0.27, c22 7.8 | 5.4 | 1.9 | 0.76 | 0.32, narrow c40 73 | 34 | 8.2 | 2.0 | "
    "0.45, beyond the edge 30-300 % inside 10 Mpc/h; the served c40 is not positive in 361 of 1767 (0.5-2 Mpc/h) and 241 of 1680 "
    "(2-5 Mpc/h) cells of the narrow trained bins and in 17 of 186 cells inside 5 Mpc/h of the wide ones (the data's is positive): READ m40, m22, m04. "
    "AS SERVED with the default 0.1-dex mass bins (independent review of 2026-11-28; LCDM (0.27, 0.72, 0.955, 0.79), LCDM (0.18, 0.76, "
    "0.945, 0.70) and fRn1 (0.29, 0.66, 0.965, 0.80, -5.3)) c40 is not positive in 509-582 of about 9,300 cells per call (5-6 per cent; "
    "146-198 of them at 2.12 Mpc/h or beyond, 12-27 beyond 5 Mpc/h, the farthest at 18.8 Mpc/h for Omega_m = 0.18), c22 in 197-257, and "
    "m40, m22, m04 in 0-4, 1-4 and 4-18 cells, all below 2.12 Mpc/h: marked `c40_not_positive`, `c22_not_positive`, `m40_not_positive`, "
    "`m22_not_positive`, `m04_not_positive` since 2026-11-28 (counts in validity; until then served without a mark), not clipped, not "
    "blanked. They are built from moments of four orders trained on two "
    "corrections of the shared phases (third and fourth: none inside 5 Mpc/h; m10 and the second moments: from about 2 Mpc/h), which "
    "mix below 20 Mpc/h. In a halo model with the satellites' offsets (halobias analysis/hod_velocity_m40_m22_m04_grid59_20261128_v1): "
    "all galaxy pairs, hosts below 10^14, m40, m22, m04 within about 1 per cent from 0.5 to 20 Mpc/h and 0.1-0.3 per cent beyond at "
    "LCDM, F5, F6; that halo-model library refuses negative central fourth moments of the bins it is given (see the record). The "
    "haloemu conversion as served (default mass edges mapped by hmf, interpolation between levels) is compared with ptbackbone's at the "
    "trained levels in the record's massbin/ folder; other bin widths and cosmologies away from the fiducials are not measured.")
ACCURACY_BY_MOMENT.update({m: ACCURACY_FOURTH_GRID59 for m in FOURTH_MOMENTS})


# ---------------------------------------------------------------------------------------------- numerics
def shell_quadrature(r_edges, npts=QUAD_POINTS):
    """Radii and weights of the r^2-weighted average over each shell: ``(r [n_shell, npts], w [n_shell, npts])`` with
    sum_k w[s, k] f(r[s, k]) = int f r^2 dr / int r^2 dr over shell s (Gauss-Legendre in r; the weights of a shell sum to one)."""
    e = np.asarray(r_edges, dtype=np.float64)
    if e.ndim != 1 or e.size < 2 or np.any(np.diff(e) <= 0.0) or e[0] < 0.0:
        raise ValueError("the shell edges must be non-negative and strictly increasing")
    x, w = np.polynomial.legendre.leggauss(int(npts))
    lo, hi = e[:-1, None], e[1:, None]
    r = 0.5 * (hi + lo) + 0.5 * (hi - lo) * x[None, :]
    wr = 0.5 * (hi - lo) * w[None, :] * r * r
    return r, wr / wr.sum(axis=1, keepdims=True)


def shell_average(values, weights):
    """The r^2-weighted shell averages of point values: ``values`` [..., n_shell * npts] at ``shell_quadrature``'s radii
    (flattened shell by shell), ``weights`` [n_shell, npts]. Returns [..., n_shell]."""
    w = np.asarray(weights, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if v.shape[-1] != w.size:
        raise ValueError(f"{v.shape[-1]} point values for {w.shape[0]} shells of {w.shape[1]} points")
    return np.sum(v.reshape(v.shape[:-1] + w.shape) * w, axis=-1)


def interp_linear(cube, lgn_nodes, x1, x2):
    """A quantity at paired density coordinates, per shell, bilinear in (x1, x2).

    ``cube`` [n_node, n_node, n_r] on the nodes ``lgn_nodes`` (lg n, strictly decreasing: densest first), symmetric in its
    first two axes; ``x1``, ``x2``: equal-length arrays of lg n inside the node range. At a node the node's value, bit for
    bit; a NaN corner that carries weight gives NaN. Returns [len(x1), n_r]. The bracketing is ``xi_hh_massbin``'s."""
    cube = np.asarray(cube, dtype=np.float64)
    nodes = np.asarray(lgn_nodes, dtype=np.float64)
    x1 = np.atleast_1d(np.asarray(x1, dtype=np.float64))
    x2 = np.atleast_1d(np.asarray(x2, dtype=np.float64))
    if nodes.ndim != 1 or nodes.size < 2 or np.any(np.diff(nodes) >= 0.0):
        raise ValueError("the density nodes must be strictly decreasing (densest first)")
    if cube.ndim != 3 or cube.shape[0] != nodes.size or cube.shape[1] != nodes.size:
        raise ValueError(f"the cube {cube.shape} does not match the {nodes.size} nodes")
    if x1.shape != x2.shape or x1.ndim != 1:
        raise ValueError("the paired coordinates must be one-dimensional arrays of one length")
    eps = 1e-9
    for x in (x1, x2):
        if np.any(x > nodes[0] + eps) or np.any(x < nodes[-1] - eps):
            raise ValueError("a density coordinate lies outside the nodes")
    asc = nodes[::-1]

    def bracket(x):
        j = np.clip(np.searchsorted(asc, x, side="right") - 1, 0, asc.size - 2)
        t = np.clip((x - asc[j]) / (asc[j + 1] - asc[j]), 0.0, 1.0)
        lo = asc.size - 1 - j
        return lo, lo - 1, t                                        # sparser node, denser node, weight of the denser one

    s1, d1, t1 = bracket(x1)
    s2, d2, t2 = bracket(x2)
    values = np.stack([cube[s1, s2], cube[d1, s2], cube[s1, d2], cube[d1, d2]])               # [4, P, n_r]
    weights = np.stack([(1 - t1) * (1 - t2), t1 * (1 - t2), (1 - t1) * t2, t1 * t2])[:, :, None]
    out = np.sum(np.where(weights > 0, weights * np.where(np.isnan(values), 0.0, values), 0.0), axis=0)
    used_nan = np.any(np.isnan(values) & (weights > 0), axis=0)
    return np.where(used_nan, np.nan, out)


def corner_values(q_cube, moment_cubes, lgn_nodes, x1, x2, variable=None):
    """The pair density and the per-pair raw moments of the threshold pairs at paired density coordinates.

    ``q_cube`` [n_node, n_node, n_r]: <1 + xi> on the nodes; ``moment_cubes``: a dict with any of ``m10``, ``c20`` (needs
    ``m10``), ``c02`` on the same nodes, or (since 2026-11-27) the moments about zero ``m20`` (in place of ``c20``) and ``m02``
    (in place of ``c02``), interpolated themselves. ``variable`` (default ``INTERPOLATION_VARIABLE``) names what is interpolated
    linearly between the nodes; the pair density is always ``xi_hh_massbin.interp_pair_density`` (ln q). Returns a dict of
    arrays [len(x1), n_r]: ``q`` and, per unit pair density, ``s1`` = m10, ``s2r`` = c20 + m10^2, ``s2t`` = c02 (those the
    given moments allow). All variables agree at the nodes."""
    variable = INTERPOLATION_VARIABLE if variable is None else variable
    if variable not in INTERPOLATION_VARIABLES:
        raise ValueError(f"the interpolation variable must be one of {INTERPOLATION_VARIABLES}, got {variable!r}")
    if "c20" in moment_cubes and "m10" not in moment_cubes:
        raise ValueError("c20 needs m10: the sum of v_r^2 is N (c20 + m10^2)")
    if ("c20" in moment_cubes and "m20" in moment_cubes) or ("c02" in moment_cubes and "m02" in moment_cubes):
        raise ValueError("give c20 or m20 (c02 or m02), not both")
    q_cube = np.asarray(q_cube, dtype=np.float64)
    cubes = {k: np.asarray(v, dtype=np.float64) for k, v in moment_cubes.items()}
    q = MB.interp_pair_density(q_cube, lgn_nodes, x1, x2)
    lin = lambda c: interp_linear(c, lgn_nodes, x1, x2)                                        # noqa: E731
    out = {"q": q}
    raw = {}
    if "m10" in cubes:
        raw["s1"] = cubes["m10"]
    if "c20" in cubes:
        raw["s2r"] = cubes["c20"] + cubes["m10"] ** 2
    if "c02" in cubes:
        raw["s2t"] = cubes["c02"]
    if "m20" in cubes:
        raw["s2r"] = cubes["m20"]
    if "m02" in cubes:
        raw["s2t"] = cubes["m02"]
    if "m30" in cubes:                                              # the third moments about zero (2026-11-28), interpolated themselves
        raw["s3r"] = cubes["m30"]
    if "m12" in cubes:
        raw["s3t"] = cubes["m12"]
    for key, name in (("s4r", "m40"), ("s4m", "m22"), ("s4t", "m04")):   # the fourth moments about zero (2026-11-28), interpolated themselves
        if name in cubes:
            raw[key] = cubes[name]
    if variable == "moment":
        for key, name in (("s3r", "m30"), ("s3t", "m12"), ("s4r", "m40"), ("s4m", "m22"), ("s4t", "m04")):
            if name in cubes:
                out[key] = lin(cubes[name])
        if "m10" in cubes:
            out["s1"] = lin(cubes["m10"])
        if "c20" in cubes:
            out["s2r"] = lin(cubes["c20"]) + out["s1"] ** 2
        if "c02" in cubes:
            out["s2t"] = lin(cubes["c02"])
        if "m20" in cubes:                                          # the moments about zero themselves (2026-11-27)
            out["s2r"] = lin(cubes["m20"])
        if "m02" in cubes:
            out["s2t"] = lin(cubes["m02"])
    elif variable == "raw":
        for key, c in raw.items():
            out[key] = lin(c)
    else:                                                           # the pair-weighted moments, divided by the pair density
        with np.errstate(divide="ignore", invalid="ignore"):
            for key, c in raw.items():
                out[key] = lin(q_cube * c) / q
    return out


def mixed_difference_sums(t_corner):
    """Bin-pair sums from threshold-pair sums by the four-corner mixed difference: ``t_corner`` [n_edge, n_edge, ...] (edges
    in ascending mass, symmetric) gives [n_edge - 1, n_edge - 1, ...], symmetrised (the sums run in another order for (i, j)
    and (j, i)). Integer input stays integer: exact for pair counts."""
    t = np.asarray(t_corner)
    if t.ndim < 2 or t.shape[0] != t.shape[1] or t.shape[0] < 2:
        raise ValueError(f"the corner array {t.shape} is not [n_edge, n_edge, ...] with at least two edges")
    g = t[:-1, :-1] - t[1:, :-1] - t[:-1, 1:] + t[1:, 1:]
    iu, ju = np.triu_indices(t.shape[0] - 1, k=1)
    g[ju, iu] = g[iu, ju]
    return g


def moments_from_sums(n_pairs, s1=None, s2r=None, s2t=None, s3r=None, s3t=None, s4r=None, s4m=None, s4t=None):
    """m10 = S1 / N, c20 = S2r / N - m10^2, c02 = S2t / N from the sums of a set of pairs (those given); NaN where N <= 0. Since
    2026-11-28 also m30 = S3r / N, m12 = S3t / N and, where the lower sums are given too, c30 = m30 - 3 m10 c20 - m10^3 and
    c12 = m12 - m10 c02."""
    n = np.asarray(n_pairs, dtype=np.float64)
    ok = n > 0
    safe = np.where(ok, n, 1.0)
    out = {}
    if s1 is not None:
        out["m10"] = np.where(ok, np.asarray(s1, dtype=np.float64) / safe, np.nan)
    if s2r is not None:
        if s1 is None:
            raise ValueError("c20 needs the sum of v_r as well as the sum of v_r^2")
        out["c20"] = np.where(ok, np.asarray(s2r, dtype=np.float64) / safe, np.nan) - out["m10"] ** 2
    if s2t is not None:
        out["c02"] = np.where(ok, np.asarray(s2t, dtype=np.float64) / safe, np.nan)
    if s3r is not None:
        out["m30"] = np.where(ok, np.asarray(s3r, dtype=np.float64) / safe, np.nan)
        if "c20" in out:
            out["c30"] = out["m30"] - 3.0 * out["m10"] * out["c20"] - out["m10"] ** 3
    if s3t is not None:
        out["m12"] = np.where(ok, np.asarray(s3t, dtype=np.float64) / safe, np.nan)
        if "c02" in out and "m10" in out:
            out["c12"] = out["m12"] - out["m10"] * out["c02"]
    # the fourth moments (2026-11-28): m40 = S4r / N, m22 = S4m / N, m04 = S4t / N and, where the lower sums are given too,
    # c40 = m40 - 4 m10 m30 + 6 m10^2 m20 - 3 m10^4, c22 = m22 - 2 m10 m12 + m10^2 m02; c04 = m04
    if s4r is not None:
        out["m40"] = np.where(ok, np.asarray(s4r, dtype=np.float64) / safe, np.nan)
        if "c20" in out and "m30" in out:
            m10 = out["m10"]
            out["c40"] = out["m40"] - 4.0 * m10 * out["m30"] + 6.0 * m10 ** 2 * (out["c20"] + m10 ** 2) - 3.0 * m10 ** 4
    if s4m is not None:
        out["m22"] = np.where(ok, np.asarray(s4m, dtype=np.float64) / safe, np.nan)
        if "c02" in out and "m12" in out and "m10" in out:
            out["c22"] = out["m22"] - 2.0 * out["m10"] * out["m12"] + out["m10"] ** 2 * out["c02"]
    if s4t is not None:
        out["m04"] = np.where(ok, np.asarray(s4t, dtype=np.float64) / safe, np.nan)
        out["c04"] = out["m04"].copy()
    return out


def cell_status(edge_extrapolated, r, corner_flagged=None, edge_checked=None, hold_small_r=True):
    """The status code of every cell [n_bin, n_bin, n_r] (see the module text). ``edge_extrapolated`` [n_edge]: True where
    the edge's sample comes from the mass extrapolation; ``r`` [n_r] the shell centres in Mpc/h; ``corner_flagged``
    [n_edge, n_edge, n_r]: True where the pair of the two edges' samples is ``held`` or ``clipped`` by the extrapolation's
    guard. An extrapolated cell below 2.12 Mpc/h is status 2 whether flagged or not (the guard holds every such cell).
    ``edge_checked`` [n_edge]: True where the edge's sample is sparser than the validated density (m10: checked, not
    validated); a cell with such a corner that would be status 1 is status 4. ``hold_small_r`` (m10, the default): an extrapolated
    cell below 2.12 Mpc/h is status 2 whether flagged or not; False (c20, c02 since 2026-11-27): only the flags make it status 2."""
    ext = np.asarray(edge_extrapolated, dtype=bool)
    r = np.asarray(r, dtype=np.float64)
    ne = ext.size
    flag = np.zeros((ne, ne, r.size), dtype=bool) if corner_flagged is None else np.asarray(corner_flagged, dtype=bool)
    if flag.shape != (ne, ne, r.size):
        raise ValueError(f"the corner flags {flag.shape} do not match {ne} edges and {r.size} shells")
    bin_ext = ext[:-1] | ext[1:]
    pair_ext = bin_ext[:, None] | bin_ext[None, :]
    cell_flag = flag[:-1, :-1] | flag[1:, :-1] | flag[:-1, 1:] | flag[1:, 1:]
    cell_flag = cell_flag | np.swapaxes(cell_flag, 0, 1)
    small = r < R_SMALL
    status = np.full(pair_ext.shape + (r.size,), STATUS_TRAINED, dtype=np.int8)
    status[:, :, small] = STATUS_SMALL_R
    status[pair_ext] = np.where(small[None, :], STATUS_EXTRAPOLATED_GUARDED, STATUS_EXTRAPOLATED) if hold_small_r else STATUS_EXTRAPOLATED
    status[pair_ext[:, :, None] & cell_flag] = STATUS_EXTRAPOLATED_GUARDED
    if edge_checked is not None:
        chk = np.asarray(edge_checked, dtype=bool)
        if chk.shape != ext.shape or np.any(chk & ~ext):
            raise ValueError("edge_checked must mark extrapolated edges only")
        bin_chk = chk[:-1] | chk[1:]
        pair_chk = bin_chk[:, None] | bin_chk[None, :]
        status[pair_chk[:, :, None] & (status == STATUS_EXTRAPOLATED)] = STATUS_CHECKED
    return status


def bins_from_corners(corner, n_edge):
    """The mass-bin moments from the corner values of ``corner_values`` (``q`` and any of ``s1``, ``s2r``, ``s2t``, each
    [n_edge, n_edge, n_r], edges in ascending mass) and the edge densities ``n_edge`` (strictly decreasing). Returns
    ``(moments, q_bin, n_bin)``: the dict of ``moments_from_sums``, the bins' <1 + xi> [n_bin, n_bin, n_r] (not floored) and
    the bins' abundances. The moments are NaN where the bins' pair density is not positive."""
    q_bin, n_bin = MB.mixed_difference(corner["q"], n_edge)                  # N_bin / (n_bin,1 n_bin,2)
    sums = {k: MB.mixed_difference(corner["q"] * corner[k], n_edge)[0] for k in ("s1", "s2r", "s2t", "s3r", "s3t", "s4r", "s4m", "s4t") if k in corner}
    return moments_from_sums(q_bin, **sums), q_bin, n_bin


# ---------------------------------------------------------------------------------------------- the composition
def _pair_cube(values, pair_i, pair_j, n, fill):
    cube = np.full((n, n, np.shape(values)[1]), fill, dtype=np.asarray(values).dtype)
    cube[pair_i, pair_j] = values
    cube[pair_j, pair_i] = values
    return cube


def convert(vel_arts, xi_art, hmf, theta, *, moment, edges=None, allow_unvalidated=False, tables="emulated", threads=1,
            seed_debias=None, variable=None):
    """One mass-bin velocity moment at ONE cosmology from loaded emulators.

    ``vel_arts``: a dict moment -> the loaded threshold emulator of that moment (those of ``NEEDS[moment]``, all on the same
    shells: ``SOURCES[moment]`` names the released ones); ``xi_art``:
    ``xi_hh_nbar_pt``; ``hmf``: the mass function. ``moment``: ``"m10"``, ``"c20"`` or ``"c02"``.
    ``edges``: ascending log10 M bin edges (default 0.1 dex over [12.8, 14.1]). The lowest edge must not lie below the mass
    cut of the densest trained level at this cosmology (raises); edges whose density is below the sparsest trained level
    (lg n < -5.542) are served by the emulators' mass extrapolations without a switch, down to lg n = -7.38 (m10 since
    2026-11-23, c20 and c02 since 2026-11-27; validated / tested to -6.031 only: cells with a corner beyond it are status 4,
    served and marked); a sparser edge raises, as the velocity emulators do. ``allow_unvalidated``: return the numbers of the
    cells of status 2 and 3 (c20, c02: status 2; their status 3 is served) instead of NaN. ``tables`` is passed on to the emulators (``"emulated"``, their default, or ``"runtime"``);
    ``seed_debias`` is passed on and changes nothing. ``variable``: the interpolation variable (default
    ``INTERPOLATION_VARIABLE``; for tests).

    Returns a dict: ``moment`` (its name), the moment under its name [n_bin, n_bin, n_r] (bins in ascending mass; n_r = 59;
    for c20 also the bins' ``m10`` and ``c20_caution``), ``r`` (the shell centres), ``r_edges``, ``kind``,
    ``bin_edges``, ``status`` (int8, the same
    shape), ``n_bin`` [(h/Mpc)^3], ``N_bin`` (the pair weight n_bin,1 n_bin,2 <1 + xi> of the bin pair and shell
    [(h/Mpc)^6]), ``xi_shell`` (the bins' shell-averaged xi), ``density_edge_coordinates`` (lg n at the edges),
    ``edge_extrapolated``, ``edge_beyond_validated`` (edges sparser than lg n = -6.031: m10 only), ``weight_nonpositive`` (cells where the mixed difference gave a pair weight <= 0: the moment is
    NaN there), for m10 ``inside_r_min`` (cells with a corner inside the minimum pair separation of the requested cosmology: NaN whatever
    their status), for c20 and c02 ``inside_r_min`` (all four corners inside: no pairs) and ``zero_pair_corner`` (the zero-pair rule acts), ``enlargement`` [n_bin] = n(>= lower edge) / n_bin, ``units``, ``definition``, ``validity``, ``theta``,
    ``theta_keys``, ``gravity``, ``redshift``, ``route``. The third and fourth moments (2026-11-28) also return the sign marks of
    ``SIGN_MARKS`` for every quantity in the result (``c40_not_positive``, ``c22_not_positive``, ``m40_not_positive``,
    ``m22_not_positive``, ``m04_not_positive``, ``m30_not_negative``, ``m12_not_negative``: True where the value is finite and has that
    sign; the value is returned as it comes), with ``validity["n_cells_<mark>"]`` and ``validity["sign_marks"]``. For them ``status``
    depends on the label (see the module text): a central label takes the guard marks of every moment it is built from."""
    if moment not in ALL_MOMENTS:
        raise ValueError(f"moment must be one of {ALL_MOMENTS}, got {moment!r}")
    need = needs(moment)
    missing = [m for m in need if m not in vel_arts]
    if missing:
        raise ValueError(f"vel_massbin_{moment} needs the threshold emulators of {need}; missing {missing}")
    theta = np.asarray(theta, dtype=np.float64)
    if theta.ndim == 2 and theta.shape[0] == 1:
        theta = theta[0]
    if theta.ndim != 1 or theta.size != len(xi_art.theta_keys):
        raise ValueError(f"vel_massbin_{moment} takes ONE cosmology per call, theta = {tuple(xi_art.theta_keys)}; got shape {theta.shape}")
    edges = DEFAULT_EDGES.copy() if edges is None else np.asarray(edges, dtype=np.float64).reshape(-1)
    if edges.size < 2 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0.0):
        raise ValueError("the mass-bin edges must be finite and strictly ascending (log10 M in Msun/h)")
    lead = vel_arts[need[-1]]
    levels = np.asarray(lead.lg_nbar, dtype=np.float64)                         # densest first
    if not np.allclose(np.asarray(xi_art.lg_nbar, dtype=np.float64), levels, rtol=0.0, atol=1e-9):
        raise RuntimeError("the velocity emulators and xi_hh_nbar_pt do not share their density levels")
    dense, sparse = float(levels[0]), float(levels[-1])
    x_e, hmf_continued = MB.edge_densities(hmf, theta, edges)
    if x_e[0] > dense + LEVEL_SNAP_DEX:
        raise ValueError(
            f"the lowest edge log10 M = {edges[0]:g} has lg n = {x_e[0]:.3f} at this cosmology, denser than the densest trained "
            f"level ({dense:.3f}); raise the lowest edge (the default edges start at {DEFAULT_EDGES[0]:g})")
    floor = LGN_EXTRAP_MIN_BY_MOMENT[moment]
    if x_e[-1] < floor - LEVEL_SNAP_DEX:
        bad = edges[x_e < floor - LEVEL_SNAP_DEX]
        raise ValueError(
            f"the edge log10 M = {bad[0]:g} has lg n = {x_e[x_e < floor - LEVEL_SNAP_DEX][0]:.3f} at this cosmology, "
            f"sparser than the sparsest density the velocity emulators serve ({floor}); lower the highest edge")
    ext = x_e < sparse - LEVEL_SNAP_DEX                                           # edges served by the mass extrapolation
    checked = x_e < LGN_EXTRAP_VALIDATED - LEVEL_SNAP_DEX                         # beyond the validated density (m10 only: status 4)
    x_use = np.clip(x_e, None, dense)
    x_use = np.where(~ext & (x_use < sparse), sparse, x_use)                      # within the snap distance of the edge level
    nodes = np.concatenate([levels, np.unique(x_e[ext])[::-1]]) if ext.any() else levels
    lg_kw = {"lg_nbar": nodes.tolist()} if ext.any() else {}

    # the threshold moments on the nodes, and the guard's flags
    cubes, inner, r_edges, r_out, inside_nodes = {}, {}, None, None, None
    flag = np.zeros((nodes.size, nodes.size, 0), dtype=bool)
    for m in need:
        res = vel_arts[m].predict(theta, tables=tables, threads=threads, seed_debias=seed_debias, **lg_kw)
        if not np.allclose(np.asarray(res["lg_nbar"], dtype=np.float64), nodes, rtol=0.0, atol=1e-9):
            raise RuntimeError("a velocity emulator returned other samples than those asked for")
        e = np.asarray(res["r_edges"], dtype=np.float64)
        if r_edges is None:
            r_edges, r_out = e, np.asarray(res["r"], dtype=np.float64)
            flag = np.zeros((nodes.size, nodes.size, r_out.size), dtype=bool)
        elif not np.array_equal(e, r_edges):
            raise RuntimeError("the velocity emulators do not share their shells")
        pi, pj = np.asarray(res["pair_i"], dtype=int), np.asarray(res["pair_j"], dtype=int)
        cubes[m] = _pair_cube(np.asarray(res[m], dtype=np.float64), pi, pj, nodes.size, np.nan)
        if m == "m10" and "m10_held" in res:  # m10 from a second-moment call (c20): the m10 continuation's own held / clipped cells
            marks = np.asarray(res["m10_held"], dtype=bool) | np.asarray(res["m10_clipped"], dtype=bool)
        elif m in ("m20", "m02") and "second_held" in res:   # second moments from a third-moment call (c30, c12): their own marks
            marks = np.asarray(res["second_held"], dtype=bool) | np.asarray(res["second_clipped"], dtype=bool)
        elif m in ("m30", "m12") and "third_held" in res:    # third moments from a fourth-moment call (c40, c22): their own marks
            marks = np.asarray(res["third_held"], dtype=bool) | np.asarray(res["third_clipped"], dtype=bool)
        else:
            marks = np.asarray(res["held"], dtype=bool) | np.asarray(res["clipped"], dtype=bool)
        flag |= _pair_cube(marks, pi, pj, nodes.size, False)
        if "inside_r_min" in res:            # vel_nbar_pt_m10 since 2026-11-25: NaN inside the minimum pair separation at theta
            ins = _pair_cube(np.asarray(res["inside_r_min"], dtype=bool), pi, pj, nodes.size, False)
            inside_nodes = ins if inside_nodes is None else inside_nodes | ins
        inner[m] = res.get("validity") or {}

    # <1 + xi> on the velocity shells: point values of xi_hh_nbar_pt, r^2-weighted between the shell edges
    rq, wq = shell_quadrature(r_edges, QUAD_POINTS)
    xres = xi_art.predict(theta, r=rq.ravel(), tables=tables, threads=threads, seed_debias=seed_debias, **lg_kw)
    if not np.allclose(np.asarray(xres["lg_nbar"], dtype=np.float64), nodes, rtol=0.0, atol=1e-9):
        raise RuntimeError("xi_hh_nbar_pt returned other samples than those asked for")
    q_cube = 1.0 + shell_average(np.asarray(xres["xi_hh"], dtype=np.float64), wq)

    # the corners, the mixed difference, the moments
    ne = edges.size
    g1, g2 = np.meshgrid(x_use, x_use, indexing="ij")
    corner = {k: v.reshape(ne, ne, r_out.size)
              for k, v in corner_values(q_cube, cubes, nodes, g1.ravel(), g2.ravel(), variable).items()}
    corner_flag = interp_linear(flag.astype(np.float64), nodes, g1.ravel(), g2.ravel()).reshape(ne, ne, r_out.size) > 0.0
    zero = moment in ZERO_PAIRS_INSIDE or moment in THIRD_MOMENTS or moment in FOURTH_MOMENTS
    second = moment in SECOND_MOMENTS or moment in THIRD_MOMENTS or moment in FOURTH_MOMENTS   # the status rules of the second moments
    ci = None                                # a corner (edge pair, shell) touched by a level pair inside its minimum separation
    if inside_nodes is not None:
        ci = interp_linear(inside_nodes.astype(np.float64), nodes, g1.ravel(), g2.ravel()).reshape(ne, ne, r_out.size) > 0.0
    if zero and ci is not None:              # since 2026-11-27: such a corner counts as zero pairs in the four-corner difference
        corner = {k: np.where(ci, 0.0, v) for k, v in corner.items()}
        corner_flag = corner_flag & ~ci
    n_edge = 10.0 ** x_e
    mom, q_bin, n_bin = bins_from_corners(corner, n_edge)
    status = cell_status(ext, r_out, corner_flag, checked, hold_small_r=not second)
    hide = (status == STATUS_EXTRAPOLATED_GUARDED) | ((status == STATUS_SMALL_R) & (not second))
    if not allow_unvalidated:
        mom = {k: np.where(hide, np.nan, v) for k, v in mom.items()}
    xi_inner = xres.get("validity") or {}
    validity = {
        "method": "mass edges to densities by the mass function; the pair density <1 + xi> and the velocity moments of the threshold "
                  "pairs at those densities; the four-corner mixed difference of the pair-weighted sums; the moments of the bin pair",
        "interpolant": {"pair_density": INTERPOLANT["pair_density"],
                        "velocity": INTERPOLANT[INTERPOLATION_VARIABLE if variable is None else variable]},
        "inputs": {"velocity": [str(getattr(vel_arts[m], "LABEL", f"vel_nbar_pt_{m}")) for m in need], "pair_weights": "xi_hh_nbar_pt", "mass_to_density": "hmf",
                   "versions": {"velocity": {m: inner[m].get("versions") for m in need}, "xi": xi_inner.get("versions")}},
        "pair_weights": f"<1 + xi> on each velocity shell: point values of xi_hh_nbar_pt, r^2-weighted between the shell's edges "
                        f"({QUAD_POINTS} Gauss-Legendre points); beyond 120.5 Mpc/h (the last {int(np.sum(r_edges[:-1] >= 120.5))} shells and part of the "
                        "one before) the point values are the PT backbone outside xi_hh_nbar_pt's measured range; below 2.03 Mpc/h xi_hh has one "
                        "value per measurement shell",
        "seed_treatment": "velocities: halocat's velocity seed-correction release vel59-ratio-v1 "
                          "on the data side (the threshold velocity emulators); xi: "
                          "release v3.1 (xi_hh_nbar_pt); the mass-to-density map: release v1 (hmf); no correction at prediction time; "
                          "compare with realisations 6-100 of the fiducial suites, never boxes 1-5",
        "status_labels": {int(k): v for k, v in STATUS_LABELS.items()},
        "unvalidated_cells": "returned" if allow_unvalidated else ("NaN (status 2; status 3 served; pass allow_unvalidated=True for the numbers)"
                                                                     if second else "NaN (status 2 and 3; pass allow_unvalidated=True for the numbers)"),
        "trained_lg_nbar_window": [sparse, dense],
        "lg_nbar_extrapolation_floor": floor,
        "lg_nbar_validated_floor": LGN_EXTRAP_VALIDATED,
        "mass_function_continuation_used": hmf_continued,
        "n_edges_extrapolated": int(ext.sum()),
        "n_edges_beyond_validated_density": int(checked.sum()),
        "n_cells_checked_not_validated": int(np.sum(status == STATUS_CHECKED)),
        "n_cells_guard_flagged": int(np.sum(status == STATUS_EXTRAPOLATED_GUARDED)),
        "extrapolation": {m: (inner[m].get("extrapolation") if "extrapolation" in inner[m] else inner[m].get("continuation"))
                          for m in need},                 # the second moments (2026-11-27) call their record `continuation`
        "extrapolation_guard": {m: inner[m].get("extrapolation_guard") for m in need},
        "accuracy": ACCURACY_BY_MOMENT[moment],
        "record": (RECORD_FOURTH if moment in FOURTH_MOMENTS else RECORD_THIRD if moment in THIRD_MOMENTS else
                   "analysis/pt_velocity_second_grid59_release_20261127_v1/massbin/README.md" if second else
                   "analysis/vel_massbin_plan_20261120_v1/REPORT.md"),
        "threshold_emulators": {**{str(getattr(vel_arts[m], "LABEL", f"vel_nbar_pt_{m}")): inner[m] for m in need}, "xi_hh_nbar_pt": xi_inner},
    }
    if moment in FOURTH_MOMENTS:             # (the text above names the release of m10 and the second moments only)
        validity["seed_treatment"] = validity["seed_treatment"].replace(
            "release vel59-ratio-v1 ", "release vel59-raw-ratio-v3 for the fourth and third moments (none inside 5 Mpc/h, the full fiducial "
            "ratio beyond 20) and vel59-ratio-v1 for m10 and the second moments ")
    elif moment in THIRD_MOMENTS:            # (2026-11-28, review (b)5: until then this line named vel59-ratio-v1 alone)
        validity["seed_treatment"] = validity["seed_treatment"].replace(
            "release vel59-ratio-v1 ", "release vel59-raw-ratio-v3 for the third moments m30 and m12 (none inside 5 Mpc/h, the full fiducial "
            "ratio beyond 20, faded in between) and vel59-ratio-v1 for m10, c20 and c02 (which enter c30 and c12 only) ")
    out = {"moment": moment, "r": r_out.copy(), "r_edges": r_edges.copy(), "kind": "bin averages", "bin_edges": edges.copy(),
           "status": status, "n_bin": n_bin, "N_bin": n_bin[:, None, None] * n_bin[None, :, None] * q_bin, "xi_shell": q_bin - 1.0,
           "density_edge_coordinates": x_e.copy(), "edge_extrapolated": ext.copy(), "edge_beyond_validated": checked.copy(),
           "weight_nonpositive": ~(q_bin > 0.0),
           "enlargement": n_edge[:-1] / n_bin, "units": UNITS[moment], "definition": DEFINITION[moment], "validity": validity,
           "theta": theta.copy(), "theta_keys": tuple(xi_art.theta_keys), "gravity": str(xi_art.gravity),
           "redshift": float(xi_art.redshift), "route": "pt_threshold_velocity_massbin"}
    out.update(mom)
    if moment == "c20":                      # a small difference of large numbers (the threshold rule, ptbackbone's C20_CAUTION = 2)
        with np.errstate(invalid="ignore"):
            out["c20_caution"] = np.isfinite(out["c20"]) & ((out["c20"] <= 0.0) | (out["m10"] ** 2 > 2.0 * out["c20"]))
    if moment in THIRD_MOMENTS or moment in FOURTH_MOMENTS:   # the sign marks (2026-11-28): the values stay as they come
        for name, (mark, sign) in SIGN_MARKS.items():
            if name in mom:
                v = np.asarray(out[name], dtype=np.float64)
                with np.errstate(invalid="ignore"):
                    out[mark] = np.isfinite(v) & (~(v > 0.0) if sign == "not_positive" else ~(v < 0.0))
                validity[f"n_cells_{mark}"] = int(out[mark].sum())
        validity["sign_marks"] = SIGN_MARKS_NOTE
    if zero and ci is not None:              # the cells without pairs (all four corners inside) and those where the rule acts
        all4 = ci[:-1, :-1] & ci[1:, :-1] & ci[:-1, 1:] & ci[1:, 1:]
        any4 = ci[:-1, :-1] | ci[1:, :-1] | ci[:-1, 1:] | ci[1:, 1:]
        all4, any4 = all4 | np.swapaxes(all4, 0, 1), any4 | np.swapaxes(any4, 0, 1)
        out["inside_r_min"] = all4
        out["zero_pair_corner"] = any4 & ~all4
        validity["n_cells_inside_minimum_separation"] = int(all4.sum())
        validity["n_cells_zero_pair_corner"] = int((any4 & ~all4).sum())
        validity["minimum_separation"] = (
            "a threshold pair inside its minimum pair separation at the requested cosmology (`inside_r_min` of the threshold call: the lower "
            "edge of the shell below 0.95 r_c of the pair's heavier sample) counts as ZERO PAIRS in the four-corner difference, and a corner "
            "between two levels counts as zero pairs wherever a level pair carrying weight in it is inside; `inside_r_min` marks the bin "
            "cells with all four corners inside (no pairs: NaN), `zero_pair_corner` those where some corners are inside (the bin's moments "
            "from its pairs outside the mask). In these cells `N_bin` and `xi_shell` are those of the pairs outside the mask (`N_bin` = 0 "
            "where all four corners are inside, `weight_nonpositive` True there): a caller who sums bins with `N_bin` as weights uses "
            "these. c20 and c02 since 2026-11-27; m10 since the same day (until then a m10 cell with any corner inside was NaN and N_bin "
            "counted the pairs inside the mask; every m10 value served before is unchanged)")
        validity["n_cells_zero_pair_corner_not_hidden"] = int((any4 & ~all4 & ~hide).sum())
    return out


# ---------------------------------------------------------------------------------------------- other redshifts (2026-12-21)
#: the record of the labels away from z = 0.25
RECORD_REDSHIFT = "analysis/vel_massbin_redshift_20261221_v1/README.md"
#: the cosmologies at which accuracy is quoted (those of ``xi_hh_massbin``: the limits the main observations allow)
ACCURACY_LIMITS = MB.ACCURACY_LIMITS
#: away from z = 0.25: this recipe, from the cosmology alone, against mass-bin velocity sums measured in the fiducial runs
#: (ptbackbone scripts/z_massbin_velocity_measure.py and z_massbin_velocity_test.py, 2026-12-21; the numbers are those of
#: <data_root>/massbin_z/test_velocity.json, printed again by analysis/vel_massbin_redshift_20261221_v1/quoted_numbers.py)
ACCURACY_REDSHIFT = (
    "Away from z = 0.25. Quoted only at cosmologies the main observations allow: " + ACCURACY_LIMITS + ". Measured on 2026-12-21 in "
    "ptbackbone: this conversion, from the cosmology alone (the threshold velocity labels, xi_hh_nbar_pt and hmf at the redshift, with "
    "allow_unvalidated=True), against the velocity sums of mass bins counted in boxes 6-55 of the LCDM fiducial run at z = 0.529 "
    "(between two trained redshifts: interpolated emulators; 50 boxes) and 0.748 (50 boxes), in its boxes 6-53 at z = 0.999 (48 boxes) "
    "and in boxes 6-40 of F5 at z = 0.748 (35 boxes); in effect one test, because the runs share their initial conditions. Bins of "
    "0.1 dex over 10^12.6-14.4 Msun/h and the "
    "same bins taken three at a time (0.3 dex), on the first 42 of the 59 shells (0.5-60.9 Mpc/h); cells with fewer than 20 pairs left "
    "out. Every number is the median of |prediction / measured - 1| in per cent over the cells of a class of bin pairs, INCLUDING the "
    "noise of the boxes, at 2-5 | 5-20 | 20-60 Mpc/h. Classes by the density of the bins' edges at the cosmology: 'low' bins are denser "
    "than lg n = -4.2 at their upper edge (lg n = -4.2 lies at 10^13.54, 13.45 and 13.35 Msun/h at the three redshifts), 'high' bins "
    "are sparser with every edge inside the trained samples (lg n >= -5.542), 'continued' pairs have a bin with an edge beyond the "
    "trained samples (the threshold labels' continuation). "
    "Bins of 0.3 dex, LCDM, z = 0.529 / 0.748 / 0.999. m10: two low bins 0.21 | 0.13 | 0.21 / 0.13 | 0.06 | 0.37 / 0.22 | 0.12 | 0.20; "
    "two high bins 0.58 | 0.51 | 0.50 / 0.34 | 0.26 | 0.33 / 0.49 | 0.47 | 0.35; continued 0.53 | 0.40 | 0.25 / 0.61 | 0.47 | 0.34 / "
    "0.53 | 0.44 | 0.33. c20: two low bins 1.6 | 0.42 | 0.06 / 0.6 | 0.24 | 0.14 / 1.2 | 0.38 | 0.13; two high bins 9.2 | 1.3 | 0.17 / "
    "8.1 | 0.8 | 0.22 / 3.7 | 0.8 | 0.15; continued 10.5 | 2.0 | 0.31 / 10.0 | 2.4 | 0.27 / 12.6 | 2.6 | 0.40. c02: two low bins "
    "1.1 | 0.56 | 0.09 / 0.8 | 0.35 | 0.15 / 1.1 | 0.20 | 0.15; two high bins 5.5 | 1.4 | 0.27 / 2.0 | 0.5 | 0.23 / 1.5 | 0.4 | 0.11; "
    "continued 6.3 | 1.0 | 0.36 / 3.5 | 1.1 | 0.27 / 5.6 | 1.7 | 0.40. The third and fourth moments about zero (m30, m12, m40, m22, "
    "m04), range over the five moments and the three redshifts: two low bins 0.8-3.0 | 0.3-1.1 | 0.07-0.53; two high bins 1.5-5.5 | "
    "0.9-3.5 | 0.3-0.8; continued 2.1-12.4 | 1.2-7.0 | 0.5-1.2. The central forms c30, c12 and c40 of high-mass bins below 5 Mpc/h are "
    "off by tens of per cent, as at z = 0.25 (small differences of the moments about zero): read m30, m12, m40, m22, m04. "
    "Bins of 0.1 dex, LCDM, range over the three redshifts. m10: two low bins 0.4-0.5 | 0.2-0.3 | 0.3-0.4, two high bins 1.0-1.3 | "
    "1.0-1.1 | 0.7-0.8, continued 1.0-1.3 | 0.8-1.1 | 0.7-0.8. c20: two low bins 3.0-3.4 | 0.6-0.7 | 0.1-0.2, two high bins 29-49 | "
    "4.6-6.8 | 0.6, continued 20-23 | 3.5-5.4 | 0.7-0.9. c02: two low bins 1.8-1.9 | 0.6-1.0 | 0.1-0.2, two high bins 8.7-12.5 | "
    "2.3-3.7 | 0.5-0.6, continued 6.8-10.2 | 2.4-4.3 | 0.6-1.0. "
    "F5 at z = 0.748, bins of 0.3 dex. m10: two low bins 0.38 | 0.41 | 1.20 (the F5 m10 emulator is 1.2 per cent small in size at "
    "20-60 Mpc/h there), two high bins 0.45 | 0.51 | 0.49, continued 0.43 | 0.62 | 0.47. c20: two low bins 2.6 | 0.56 | 0.33, two "
    "high bins 52 | 7.2 | 0.44 (the F5 c20 emulator of sparse samples at that redshift), continued 23 | 5.4 | 0.8. c02: two low bins "
    "2.1 | 1.1 | 0.5, two high bins 7.9 | 0.9 | 0.4, continued 6.3 | 1.8 | 0.5. "
    "Reading: for LCDM the mass bins at these redshifts, the interpolated one included, are about as good as the z = 0.25 statement of "
    "these labels; F5 at z = 0.748 is worse for c20 of high-mass bins inside 20 Mpc/h and for m10 of low-mass bins at 20-60 Mpc/h, the "
    "weak points of the threshold emulators there, not of the conversion. NOT TESTED: F6; F5 at any other redshift; separations "
    "beyond 60.9 Mpc/h and below 2 Mpc/h; mass edges above 10^14.4 Msun/h; other cosmologies (the mass function at the fiducial "
    "cosmology is built from the same run, so the mass-to-density step is not tested independently); the conversion alone on measured "
    "threshold samples at these redshifts (it is tested through galaxy samples in analysis/hod_velocity_ptemu_redshift_20261221_v1/). "
    "The differencing enlarges the errors of the threshold emulators by about n(>= lower edge) / n_bin, returned as 'enlargement'. At "
    "higher redshift a given mass is a sparser sample (the trained samples end near 10^14.27, 14.14 and 14.00 Msun/h at z = 0.505, "
    "0.748 and 0.999 at the fiducial cosmology), so the highest default bins meet the continuation sooner.")
#: the status codes away from z = 0.25: the same codes and the same rules (``cell_status`` is not changed); the sentences say
#: what the rules rest on at these redshifts, where the z = 0.25 checks named in ``STATUS_LABELS`` were not repeated
STATUS_LABELS_REDSHIFT = {
    STATUS_TRAINED: "all four corners on trained samples or between them, r >= 2.12 Mpc/h",
    STATUS_EXTRAPOLATED: "a corner from a sample sparser than the trained edge (the threshold labels' continuation at this redshift) with "
                         "lg n >= -6.031, r >= 2.12 Mpc/h (every moment but m10: any r), not marked held or clipped",
    STATUS_EXTRAPOLATED_GUARDED: "a corner from a sparser sample in a cell where the threshold label marks its continued value held or "
                                 "clipped (a bound, not a prediction); for m10 also every cell below 2.12 Mpc/h with such a corner",
    STATUS_SMALL_R: "r < 2.12 Mpc/h, all corners trained (m10: NaN by default; the other moments: served); mass bins were not compared "
                    "with measurements below 2 Mpc/h at these redshifts",
    STATUS_CHECKED: "a corner sparser than lg n = -6.031 (-7.38 <= lg n < -6.031), not marked held or clipped (m10: r >= 2.12 Mpc/h): "
                    "served and marked. The limit -6.031 is that of z = 0.25; at these redshifts it is not the limit of a test (see "
                    "validity['limits']['densities'])",
}
#: what a caller must know away from z = 0.25 beyond the accuracy text; returned as ``validity['limits']``
LIMITS_REDSHIFT = {
    "quoted_inside": ACCURACY_LIMITS,
    "densities": (
        "the status codes and their limits are those of z = 0.25 (the same rules, not changed); this is what they mean away from "
        "z = 0.25. An edge sparser than the trained samples (lg n < -5.542; at higher redshift this is a lower mass: about 10^14.27, "
        "14.14 and 14.00 Msun/h at z = 0.505, 0.748 and 0.999 at the fiducial cosmology) takes the DEFAULT continuation of the threshold "
        "labels at the redshift asked for (the mass-bin labels take no `continuation` keyword): m10 and c20 are the emulated value of "
        "the edge pair times a ratio measured in the fiducial LCDM boxes of each trained redshift 0.5054, 0.7482, 0.9990, while m02 "
        "(= c02) and the third and fourth moments follow the rule of z = 0.25; between two trained redshifts each trained redshift is "
        "continued first and then interpolated, and the z = 0.25 end is the rule for every moment. The threshold labels serve such "
        "samples to lg n = -7.378 (the mass-bin labels refuse an edge sparser than -7.38) and say what was tested of them as threshold "
        "samples in validity['threshold_emulators']. Status 1 against status 4: the limit lg n = -6.031 is the density the continuation "
        "was tested to at z = 0.25; at these redshifts no test stands behind it. As mass bins, bins with a continued edge were compared "
        "with measurements for mass edges up to 10^14.4 Msun/h (the 'continued' class of validity['accuracy']: lg n = -5.92, -6.29 and "
        "-6.76 at that edge at z = 0.529, 0.748 and 0.999 at the fiducial cosmology), so cells of status 4 were inside the test at "
        "z = 0.748 and 0.999, and a sparser edge was not tested at any redshift: read density_edge_coordinates, not the status alone. "
        "Status 2: the marks `held` and `clipped` of the threshold call. From z = 0.5054 upwards, with the default continuation, they "
        "come from the rule, which the third and fourth moments follow (4-72 cells per call in the calls looked at, with one to three "
        "continued edges); m10 and c20 from the measured ratio, and c02, set none there: the cells where the measured ratio is held at "
        "its innermost fitted shell (the threshold labels' marks `ratio_held` and `measured_ratio_held`; inside 2.11 Mpc/h at "
        "z = 0.505, 1.88 Mpc/h at 0.748 and 0.999) are NOT status 2. Between z = 0.2558 and 0.5054 the marks of the rule at the "
        "z = 0.25 end count too (a mark is set where it is set at either neighbouring trained redshift): 33-44 cells for c20 and the "
        "central forms that read m10, 3-4 for the other moments, in the same kind of call. For m10 every cell below 2.12 Mpc/h with "
        "a continued corner is status 2 all the same; for c20 from z = 0.5054 upwards such cells are served with status 1 or 4"),
    "step_at_z0.2558": (
        "the threshold velocity labels step at z = 0.2558, where their interpolation takes over from the emulators of z = 0.25, and the "
        "mass bins step with them. Trained samples: the moments about zero step by 0.005-0.1 per cent (medians at 5-60 Mpc/h). Samples "
        "sparser than the trained edge: up to z = 0.2558 c20 follows the ratio measured at z = 0.25, from there on the z = 0.25 end of "
        "the interpolation is the rule for every moment, so c20 of a threshold pair steps by 4.6 (LCDM) and 6.4 (fRn1) per cent for one "
        "sparser sample and by 18-20 per cent for a pair of two (m20 by 1.5-2 and 9-11 per cent; m10, m02, m30, m40 by 0.01-0.5 per "
        "cent). A mass bin with an "
        "edge beyond the trained samples carries this step (the numbers are those of the threshold samples, "
        "analysis/pt_velocity_redshift_interp_20261221_v1/step_at_z0256.json; the step of mass bins themselves is in the record of "
        "these labels). A second, smaller step lies at z = 0.255, where the registry stops answering with the labels released at "
        "z = 0.25: from there on the mass function is that of the redshift asked for (trained to 10^14.2 Msun/h and continued above; "
        "the one released at z = 0.25 is trained to 10^14.7), so the densities of the mass edges change slightly"),
    "minimum_separation": (
        "as at z = 0.25 a threshold pair inside its minimum pair separation counts as zero pairs. The minimum separation uses the "
        "virial radius at each trained snapshot's own redshift; between two trained redshifts a threshold cell is empty where it is "
        "inside the minimum separation at either of the two neighbouring trained redshifts"),
    "refused": (
        "a redshift outside 0.25-1.00; tables='runtime' and return_var=True (the threshold labels have only the fast theory tables "
        "and no predictive variance at these redshifts); a cosmology their fast tables do not cover (at z = 1.00 and at every "
        "interpolated redshift the corner Omega_m above about 0.31 with S_8 within 0.02 of the lower edge 0.65); a lowest edge below "
        "10^12.5 Msun/h (the mass function) or denser than the densest trained sample; an edge sparser than lg n = -7.38"),
    "not_tested": (
        "F6; F5 at any redshift but 0.748; separations beyond 60.9 Mpc/h and below 2 Mpc/h; mass edges above 10^14.4 Msun/h; other "
        "cosmologies than the fiducial ones; the conversion alone on measured threshold samples at these redshifts; samples sparser "
        "than the trained edge between z = 0.25 and 0.505, where the default mixes the rule with the measured ratio"),
    "threshold_emulators": "their own tests and known limits at this redshift: validity['threshold_emulators'][<label>]",
}
#: the seed treatment of the three inputs away from z = 0.25
SEED_TREATMENT_REDSHIFT = (
    "velocities: the seed-noise correction of each trained redshift on the training data (the threshold velocity emulators; their "
    "records are in validity['threshold_emulators']); xi: the same (xi_hh_nbar_pt: halocat's release v3.1 at z = 0.25, its plain ratio "
    "at the other trained redshifts); the mass-to-density map: the mass functions trained on seed-corrected counts (hmf); no correction "
    "at prediction time; compare with realisations 6-100 of the fiducial runs, never boxes 1-5")


def redshift_method(from_redshifts) -> str:
    """How a result away from z = 0.25 was made, in one sentence."""
    if len(from_redshifts) == 1:
        return ("the conversion on the emulators of this redshift (the threshold velocity labels and xi_hh_nbar_pt as trained within 0.002 "
                "of it: from_redshifts) and the mass function hmf at the redshift asked for")
    return ("the conversion on the threshold velocity labels and xi_hh_nbar_pt interpolated in the scale factor (monotone piecewise "
            "cubic, at fixed number density) through the emulators of from_redshifts, and the mass function hmf at the redshift asked for")


def for_redshift(out, vel_arts, xi_art, hmf, *, moment):
    """The result of ``convert`` as the labels return it. With the emulators released at z = 0.25 (they name no trained redshifts):
    ``out`` itself, untouched. Away from z = 0.25 (the objects the registry gives for that redshift, which carry
    ``from_redshifts``): a copy with ``from_redshifts`` and ``method`` added and the record of that redshift in ``validity``:
    ``accuracy`` (``ACCURACY_REDSHIFT`` in place of the z = 0.25 text), ``record``, ``status_labels``
    (``STATUS_LABELS_REDSHIFT``), ``seed_treatment``, and the new entries ``redshift``, ``from_redshifts``, ``redshift_method``,
    ``mass_function`` and ``limits`` (``LIMITS_REDSHIFT``). Every other entry of ``validity`` and every array is the recipe's."""
    from_redshifts = getattr(xi_art, "from_redshifts", None)        # set by the objects that answer away from z = 0.25
    if from_redshifts is None:
        return out
    from_redshifts = [float(z) for z in from_redshifts]
    for m in needs(moment):
        other = getattr(vel_arts[m], "from_redshifts", None)
        if other is None or [float(z) for z in other] != from_redshifts:
            raise RuntimeError(f"vel_massbin_{moment}: the velocity emulators and xi_hh_nbar_pt do not answer from the same trained "
                               f"redshifts ({other} and {from_redshifts})")
    hmf_meta = getattr(hmf, "meta", None) or {}
    out = dict(out)
    method = redshift_method(from_redshifts)
    validity = dict(out["validity"])
    validity.update({
        "redshift": float(out["redshift"]), "from_redshifts": list(from_redshifts), "redshift_method": method,
        "mass_function": {"redshift": float(getattr(hmf, "redshift", out["redshift"])), "representation": hmf_meta.get("representation"),
                          "trained_log10M_max": MB.hmf_trained_max(hmf), "record": hmf_meta.get("record")},
        "seed_treatment": SEED_TREATMENT_REDSHIFT,
        "status_labels": {int(k): v for k, v in STATUS_LABELS_REDSHIFT.items()},
        "limits": dict(LIMITS_REDSHIFT),
        "accuracy": ACCURACY_REDSHIFT,
        "record": RECORD_REDSHIFT,
    })
    out["validity"] = validity
    out.update({"from_redshifts": list(from_redshifts), "method": method})
    return out


def predict_unregistered(registry, gravity, theta, *, moment, redshift=0.25, **kw):
    """``convert`` on the released emulators of a registry, for use before the labels are in the inventory. Since 2026-12-21 at
    any true redshift from 0.25 to 1.00, as the labels: away from z = 0.25 the three kinds of labels are loaded at that redshift
    with the labels' own check of the range (outside it: ``RedshiftNotServed``) and the result carries the record of that
    redshift (:func:`for_redshift`). At z = 0.25 (within 0.005): as before."""
    if abs(float(redshift) - 0.25) > 0.005:                        # the range of the labels, with their error
        load = lambda prop: registry.load_dependency(f"vel_massbin_{moment}", prop, gravity, redshift)   # noqa: E731
    else:
        load = lambda prop: registry.load(prop, gravity, redshift)                                        # noqa: E731
    arts = {m: load(SOURCES[moment][m]) for m in needs(moment)}
    xi_art, hmf = load("xi_hh_nbar_pt"), load("hmf")
    return for_redshift(convert(arts, xi_art, hmf, theta, moment=moment, **kw), arts, xi_art, hmf, moment=moment)


class _VelMassBinProperty(DerivedProperty):
    """Shared behaviour of the labels (see the module text and :func:`convert`). Served at z = 0.25 and, since 2026-12-21, at
    any true redshift from 0.25 to 1.00 from the three kinds of labels at that redshift (:func:`for_redshift`)."""

    MOMENT = ""
    external_deps = ()

    def derive(self, deps: dict, theta, *, edges=None, allow_unvalidated=False, threads=1, seed_debias=None, return_var=False,
               tables="emulated"):
        if return_var:
            raise NotImplementedError(f"{self.name} serves no predictive variance (its threshold emulators have none)")
        arts = {m: deps[SOURCES[self.MOMENT][m]] for m in needs(self.MOMENT)}
        out = convert(arts, deps["xi_hh_nbar_pt"], deps["hmf"], theta, moment=self.MOMENT, edges=edges,
                      allow_unvalidated=allow_unvalidated, threads=threads, seed_debias=seed_debias, tables=tables)
        # away from z = 0.25 (2026-12-21): the same arrays, with the record of that redshift; at z = 0.25 the result itself
        return for_redshift(out, arts, deps["xi_hh_nbar_pt"], deps["hmf"], moment=self.MOMENT)


class VelMassBinM10Property(_VelMassBinProperty):
    """``vel_massbin_m10``: the mean radial pairwise velocity [km/s] of the pairs of two mass bins on the 59 grid59 shells
    (since 2026-11-23), from ``vel_nbar_pt_m10``, ``xi_hh_nbar_pt`` and ``hmf``; mass edges down to lg n = -7.38 (about
    10^15 Msun/h at the fiducials), cells with a corner beyond -6.031 marked status 4 (checked, not validated)."""

    name = "vel_massbin_m10"
    MOMENT = "m10"
    depends_on = ("vel_nbar_pt_m10", "xi_hh_nbar_pt", "hmf")


class VelMassBinC20Property(_VelMassBinProperty):
    """``vel_massbin_c20``: the radial pairwise velocity dispersion [(km/s)^2] of the pairs of two mass bins on the 59 grid59
    shells (since 2026-11-27), from ``vel_nbar_pt_c20`` (m10 and m20 of one call; its m10 is ``vel_nbar_pt_m10``'s),
    ``xi_hh_nbar_pt`` and ``hmf``; zero pairs inside the minimum separation; mass edges down to lg n = -7.38 (tested to -6.031)."""

    name = "vel_massbin_c20"
    MOMENT = "c20"
    depends_on = ("vel_nbar_pt_c20", "xi_hh_nbar_pt", "hmf")


class VelMassBinC02Property(_VelMassBinProperty):
    """``vel_massbin_c02``: the second moment of one transverse pairwise velocity component [(km/s)^2] of the pairs of two
    mass bins on the 59 grid59 shells (since 2026-11-27), from ``vel_nbar_pt_c02`` (m02), ``xi_hh_nbar_pt`` and ``hmf``; zero
    pairs inside the minimum separation; mass edges down to lg n = -7.38 (tested to -6.031)."""

    name = "vel_massbin_c02"
    MOMENT = "c02"
    depends_on = ("vel_nbar_pt_c02", "xi_hh_nbar_pt", "hmf")


PLUGIN_CLASSES = {"m10": VelMassBinM10Property, "c20": VelMassBinC20Property, "c02": VelMassBinC02Property}


class VelMassBinM30Property(_VelMassBinProperty):
    """``vel_massbin_m30``: <v_r^3> [(km/s)^3] of the pairs of two mass bins on the 59 grid59 shells (since 2026-11-28), from
    ``vel_nbar_pt_m30``, ``xi_hh_nbar_pt`` and ``hmf``; zero pairs inside the minimum separation; edges down to lg n = -7.38
    (tested to -6.031). A value that is not negative is returned as it comes and marked ``m30_not_negative``."""

    name = "vel_massbin_m30"
    MOMENT = "m30"
    depends_on = ("vel_nbar_pt_m30", "xi_hh_nbar_pt", "hmf")


class VelMassBinM12Property(_VelMassBinProperty):
    """``vel_massbin_m12``: <v_r v_t^2> [(km/s)^3] of the pairs of two mass bins (since 2026-11-28), from ``vel_nbar_pt_m12``; a
    value that is not negative is returned as it comes and marked ``m12_not_negative``."""

    name = "vel_massbin_m12"
    MOMENT = "m12"
    depends_on = ("vel_nbar_pt_m12", "xi_hh_nbar_pt", "hmf")


class VelMassBinC30Property(_VelMassBinProperty):
    """``vel_massbin_c30``: the central third moment m30 - 3 m10 c20 - m10^3 [(km/s)^3] of the pairs of two mass bins (since
    2026-11-28), from the sums N m10, N m20, N m30 of ``vel_nbar_pt_c30`` (one call); returns also the bins' m10, c20, m30 and
    the mark ``m30_not_negative``."""

    name = "vel_massbin_c30"
    MOMENT = "c30"
    depends_on = ("vel_nbar_pt_c30", "xi_hh_nbar_pt", "hmf")


class VelMassBinC12Property(_VelMassBinProperty):
    """``vel_massbin_c12``: m12 - m10 c02 [(km/s)^3] of the pairs of two mass bins (since 2026-11-28), from the sums N m10, N m02,
    N m12 of ``vel_nbar_pt_c12`` (one call); returns also the bins' m10, c02, m12 and the mark ``m12_not_negative``."""

    name = "vel_massbin_c12"
    MOMENT = "c12"
    depends_on = ("vel_nbar_pt_c12", "xi_hh_nbar_pt", "hmf")


#: the third-moment labels (kept apart from PLUGIN_CLASSES, which the second-moment release script walks)
PLUGIN_CLASSES_THIRD = {"m30": VelMassBinM30Property, "m12": VelMassBinM12Property, "c30": VelMassBinC30Property,
                        "c12": VelMassBinC12Property}

def _fourth_plugin(m):
    return type(f"VelMassBin{m.upper()}Property", (_VelMassBinProperty,),
                {"name": f"vel_massbin_{m}", "MOMENT": m, "depends_on": (f"vel_nbar_pt_{m}", "xi_hh_nbar_pt", "hmf"), "__module__": __name__,
                 "__doc__": f"``vel_massbin_{m}``: {DEFINITION[m]} [(km/s)^4] on the 59 grid59 shells (since 2026-11-28), from "
                            f"``vel_nbar_pt_{m}`` (one call), ``xi_hh_nbar_pt`` and ``hmf``; zero pairs inside the minimum separation; mass "
                            "edges down to lg n = -7.38 (tested to -6.031). Values with a sign no set of pairs can have are returned as "
                            "they come and marked (``SIGN_MARKS``: ``c40_not_positive``, ``c22_not_positive``, ``m40_not_positive``, "
                            "``m22_not_positive``, ``m04_not_positive``, ``m30_not_negative``, ``m12_not_negative``)."})


VelMassBinM40Property, VelMassBinM22Property, VelMassBinM04Property = (_fourth_plugin(m) for m in ("m40", "m22", "m04"))
VelMassBinC40Property, VelMassBinC22Property, VelMassBinC04Property = (_fourth_plugin(m) for m in ("c40", "c22", "c04"))
#: the fourth-moment labels (kept apart, as the third-moment ones)
PLUGIN_CLASSES_FOURTH = {"m40": VelMassBinM40Property, "m22": VelMassBinM22Property, "m04": VelMassBinM04Property,
                         "c40": VelMassBinC40Property, "c22": VelMassBinC22Property, "c04": VelMassBinC04Property}

__all__ = ["VelMassBinM40Property", "VelMassBinM22Property", "VelMassBinM04Property", "VelMassBinC40Property", "VelMassBinC22Property",
           "VelMassBinC04Property", "PLUGIN_CLASSES_FOURTH", "FOURTH_MOMENTS", "ACCURACY_FOURTH_GRID59", "NEEDS_FOURTH",
           "VelMassBinM10Property", "VelMassBinC20Property", "VelMassBinC02Property", "PLUGIN_CLASSES", "VelMassBinM30Property",
           "VelMassBinM12Property", "VelMassBinC30Property", "VelMassBinC12Property", "PLUGIN_CLASSES_THIRD", "THIRD_MOMENTS",
           "ALL_MOMENTS", "ACCURACY_THIRD_GRID59", "NEEDS_THIRD", "SIGN_MARKS", "SIGN_MARKS_NOTE", "needs", "convert",
           "predict_unregistered", "shell_quadrature", "shell_average", "interp_linear", "corner_values", "mixed_difference_sums",
           "moments_from_sums", "bins_from_corners", "cell_status", "MOMENTS", "LABELS", "NEEDS", "UNITS", "DEFINITION",
           "DEFAULT_EDGES", "STATUS_LABELS", "STATUS_TRAINED", "STATUS_EXTRAPOLATED", "STATUS_EXTRAPOLATED_GUARDED",
           "STATUS_SMALL_R", "STATUS_CHECKED", "R_SMALL", "LGN_EXTRAP_MIN", "LGN_EXTRAP_VALIDATED", "LGN_EXTRAP_MIN_BY_MOMENT", "SOURCES", "QUAD_POINTS", "INTERPOLATION_VARIABLE", "INTERPOLATION_VARIABLES",
           "INTERPOLANT", "ACCURACY", "ACCURACY_M10", "ACCURACY_SECOND_GRID59", "ACCURACY_BY_MOMENT", "ZERO_PAIRS_INSIDE",
           "for_redshift", "redshift_method", "ACCURACY_REDSHIFT", "ACCURACY_LIMITS", "RECORD_REDSHIFT", "STATUS_LABELS_REDSHIFT",
           "LIMITS_REDSHIFT", "SEED_TREATMENT_REDSHIFT"]
