# Caveats

The current HMF default is strict. It rejects theta outside its recorded
domain and masses outside 12.5–14.9 at z=0 or 12.5–14.7 at z=0.25. The
cumulative histogram ceiling remains 15.5. The recipe `b_diff` uses the
stored historical raw HMF it was validated with (fixed by its recorded
checksum), including its original tail; moving it to strict counts remains
unvalidated. See the [HMF guide](../hmf-clean-retrain.md).

!!! note "Removed on 2026-11-12"
    The old xi_hh emulators (`xi_hh`, `xi_hh_nbar` and their parts), `b_nbar_k0` and the pairwise-velocity
    emulators (`vel_<moment>`, `vel_nbar_<moment>`, `vel_binned`) are no longer served. The git tag `v0.2.0` is the
    last state with them. The halo correlation function is served by the
    [PT-backbone threshold emulators](../properties/pt-backbone.md), since 2026-11-12 under the plain labels
    `b_nbar` and `xi_hh_nbar` too ([not the emulators those labels named before](../properties/pt-backbone.md#the-plain-labels)).

Read these before interpreting any number. They are physics/design facts, not
bugs.

## Shared-seed offset (the frozen seeds)

All training cosmologies share **five** initial-condition seeds, and so do
boxes 1 to 5 of the LCDM fiducial (boxes 2 to 5 of F5 and F6; their box 1 is
an independent run). An emulator trained on the raw five-box means inherits
that one realisation of the cosmic variance: about +1 to +4 per cent in the
matter statistics at k below 0.1 h/Mpc or r above 30 Mpc/h. Leave-one-out
cannot see it; only the 100-box fiducial suites can.

Since the seed-corrected retrain (2026-10-24 to 2026-11-01) it is removed in
one of two ways per emulator, never both:

| treatment | emulators | `seed_debias` | compare with |
|---|---|---|---|
| on the data side (trained on halocat's corrected measurements, no block) | z = 0.25: `hmf` (halocat's release v1), `pk_mm`, `xi_mm` (release v2), both gravities; `b_nbar_pt`, `xi_hh_nbar_pt` and their plain labels `b_nbar`, `xi_hh_nbar` (both gravities; release v3.1) | changes nothing | realisations 6 to 100 of the fiducial suites, never boxes 1 to 5 |
| at prediction time (block on the emulator, default on) | `xi_mm` at z = 0.00 (both gravities) | on by default; pass `False` against boxes that share the design seeds | independent realisations with the default; boxes 1 to 5 with `seed_debias=False` |
| none | `b_cum`, `r_ab`, `xi_mm_smallr`, `env_bias_ratio`, `hmf` and `pk_mm` at z = 0.00 (`pk_mm` keeps its low-*k* anchor there), the recipe `hmf_extrap` (the stored product of 2026-09-03 only) | changes nothing | read the emulator's own validation |

A data-side emulator compared with fiducial boxes 1 to 5 shows the shared-seed
offset as a residual. That is the
correction working. The F5 and F6 suites are validation of the correction,
never calibration. The one use of F5 in training is an error term: the F5
paired scatter (`sigma_paired`, realisations 2-5) is added to the training
errors of `hmf` and the LCDM `pk_mm` / `xi_mm`, entering
no target, no correction vector and no training mean (decision D5.2; served
LCDM n(>M) moved by 0.006 per cent rms, 0.013 at most; numbers in
`FROZEN_SEED_CORRECTION.md`). Their realisations 6-100 share the seeds of LCDM 6-100,
the reference of every correction, so no comparison with them can show the
correction's own error (`sigma_common`); it is outside every served variance
and stated per emulator in `FROZEN_SEED_CORRECTION.md`. The record, with where each
statement is checked and the systematics that remain:
`FROZEN_SEED_CORRECTION.md` at the repository root.

## ξ near the BAO zero crossing

ξ fractional errors are meaningless where |ξ| < 0.01. The suite masks there and
quotes χ vs the across-box SEM instead. Don't divide by ξ in that band.

## The halo correlation function

`xi_hh_nbar` (the plain label of `xi_hh_nbar_pt` since 2026-11-12) serves ξ_hh of cumulative density-threshold samples only.
Its limits are on [its page](../properties/pt-backbone.md): the fiducials
are the best case; below 2.03 Mpc/*h* it is one value per measurement bin;
a density between two trained levels raises; samples sparser than the
trained edge are served by a mass extrapolation that is validated at
*r* ≥ 5 Mpc/*h* only; the 28 levels are ordered densest first under
`lg_nbar`; `r=` returns point values, not the values of the shells. ξ_hh in mass bins is `xi_hh_massbin`, the threshold-to-bin conversion of this emulator. Measured at the three fiducials only
(0.1-dex bins, 2.03-50 Mpc/*h*, medians over bin pairs; single pairs 2-5 times worse): 0.5-2 per cent for two bins below about
10^13.6 *M*⊙/*h* (F5 1.4-3.6), 1-3 per cent for a bin below with a bin above, 2-7 per cent for two bins above it, and 2-16 per
cent off for the auto of the bin across lg *n* = −4.2; narrow massive bins and cosmologies far from the fiducial can be much
worse (see [the PT-backbone page](../properties/pt-backbone.md#mass-bins-xi_hh_massbin)).
Pairwise velocities: the emulators removed on 2026-11-12 are not served (git tag `v0.2.0`). Since 2026-11-17
`vel_nbar_pt_m10`, `vel_nbar_pt_c20` and `vel_nbar_pt_c02` (ptbackbone's velthr: v6-grid59 for m10 since 2026-11-23, v5 for
c20 and c02) serve the moments of the 406 pairs of the
same 28 density-threshold samples, m10 on halocat's 59 shells and c20 and c02 on halocat's 37 shells (the two caveats
below): the trained levels and, since 2026-11-19, sparser samples by a
guarded mass extrapolation (`lg_nbar=[...]`; validated to lg *n* = −6.031 only, at *r* ≥ 2.12 Mpc/*h*; c20 and c02 are served
no further and a sparser
sample raises, although `xi_hh_nbar_pt` serves it; m10 is served to lg *n* = −7.38, the second caveat below; a pair with a new sample carries the edge pair's value below 2.12 Mpc/*h*, and
below 5.04 Mpc/*h* for the dispersions of pairs of two new samples (mask `held`); above, its ratio to the edge pair is clipped into
a fixed interval, and a cell flagged in `clipped` is a bound, not a prediction; the unguarded form ran away at 2.5-4.4 Mpc/*h* away
from the fiducials and the cause is not repaired; the dispersions of pairs of two new samples are worse than the edge pair's curve
at 5-30 / 5-10 Mpc/*h*); no interpolation in lg *n*, no mass bins; NaN in the first shells of the
sparsest pairs, which too few training cosmologies measure, and for m10, since 2026-11-25, in every cell inside the
minimum pair separation of the cosmology asked for
(see [the velocity page](../properties/pt-velocity.md)).

**Since 2026-11-27 the three velocity moments share their radial shells again.** `vel_nbar_pt_c20` and
`vel_nbar_pt_c02` (and `vel_massbin_c20`, `vel_massbin_c02`) are ptbackbone's second-moment emulators on the same 59
grid59 shells as m10 (from 2026-11-23 to 2026-11-27 they were on the 37 mixed37 shells). Samples to lg *n* = −7.38,
tested to −6.031 only; only `tables="emulated"`; c20 = m20 − m10² is a small difference of large numbers where
m10² > 2 c20 (`c20_caution`: use m20 and m10 there); fRn1 does not go over to ΛCDM at lg |*f*_R0| = −7 (a median 3.5 per
cent on the first shells). The v5 emulators on the 37 shells are `vel_nbar_pt_c20_mixed37`, `vel_nbar_pt_c02_mixed37`
and `vel_nbar_pt_m10_mixed37`: not the current ones (trained on the earlier seed-correction release of halocat), not
recommended for new work.

**The empty cells of m10 are of two kinds (since 2026-11-25).** `not_emulated`: the emulator's own fixed set, the cells
that fewer than three training cosmologies measure (1571 for ΛCDM, 1607 for fRn1; the same cells at every cosmology).
`inside_r_min`: the cells inside the minimum pair separation of the cosmology asked for, those whose lower edge lies
below 0.95 *r*_c of the pair's heavier sample, with *r*_c = 0.96 *R*_vir (Bryan & Norman) of the sample's
abundance-matched mass cut; `r_c` is returned. At the three fiducials 2176 cells are empty, all of them of the second
kind. Until 2026-11-25 only the first kind was empty, and numbers came back inside the second: 593 / 680 / 557 cells at
the ΛCDM / F5 / F6 fiducials, in shells starting at 0.50-1.26 Mpc/*h*, some of them positive or beyond 300 km/s. Now
0 / 111 / 0. This page called the empty cells "the cells inside halocat's *r*_min mask" of the training data; they
were not: that mask differs from cosmology to cosmology and is larger than the fixed set. Limits of the rule: halocat
takes the mass cut from the catalogues, which do not exist at a new cosmology; the abundance-matched cut gives an
*r*_c within one shell of halocat's over the 68 training cosmologies (+1.4 per cent on average for ΛCDM, −0.6 for
fRn1). ΛCDM never returns a cell halocat masks and gives up a median of 30 cells per cosmology that halocat keeps
(12 at the fiducial); fRn1 still returns a median of 15 cells per cosmology that halocat masks (111 at F5, at most a
pair's first shell), because the f(R) mass function is not in the cut.

**The m10 emulator on the 59 shells (velthr-m10-v6-grid59) was reviewed independently on 2026-11-25** (ptbackbone
`reports/REVIEW_M10_GRID59_20261125.md`). Three things changed after it, all decided by the user
([what changed](../properties/pt-velocity.md#what-changed-on-2026-11-25)); the changed code has had no review of its
own.

**m10 beyond lg *n* = −6.031 is checked, not validated.** Since 2026-11-23 `vel_nbar_pt_m10` serves samples down to
lg *n* = −7.38 (a mass cut of 10^15 *M*⊙/*h* at the fiducials), and `vel_massbin_m10` mass edges down to it (cells of
status 4). It is validated to −6.031 only. Between −6.031 and −7.38 it was checked at the three fiducials (which
share their phases) and accepted by the user 2026-11-23, not validated; no other cosmology was looked at. What the
check found: the mass bin [14.6, 14.8) is good to a few per cent on average, with single shells off by up to about
10 per cent; the bin [14.8, 15.0) is not usable shell by shell below about 20 Mpc/*h* (22-27 per cent rms per shell at
5-10 Mpc/*h*, 9-11 at 10-20) and its infall is too weak by several per cent above. The review of 2026-11-25 added the
crosses of [14.8, 15.0) with [14.0, 14.2) and [14.2, 14.4), where the data are good to 1-1.5 per cent per shell:
their mean is off by +3.5 to +7.6 per cent and their rms is 7-9 per cent at 5-20 Mpc/*h*, with single shells off by
+12 to +17 per cent. These cells stay served as ordinary numbers under status 4 (user decision 2026-11-25): read `status`.
Since 2026-11-25 a pair or bin with a sample beyond the trained edge carries the large-scale correction of its edge
pair (0.45 per cent at 150 Mpc/*h*); until then it reached 5 per cent for two samples at lg *n* = −7.38. A mass-bin cell
is empty (`inside_r_min`) where one of the threshold cells it is built from lies inside the minimum pair separation:
this never touches a cell of status 0 or 1, and it touches cells of status 4 at low Ω_m (the minimum separation of a
sample at lg *n* = −7.0 / −7.38 exceeds 2.23 Mpc/*h*, where the returned shells begin, at 125 / 206 of the 656 ΛCDM
cosmologies of the design and at 190 / 300 of the 992 of fRn1; none at the fiducials). Away from the fiducials the guard clips at most design points near a mass cut of 10^15: read `clipped`
(a clipped cell is a bound, not a prediction) and the keys `beyond_validated` and `density_status`
([the three standards of m10](../properties/pt-velocity.md#the-three-standards-of-m10)).

### m10 beyond about 50 Mpc/h: the large-scale correction, a trend with Omega_m, and the fiducials

Found 2026-11-24 (records: `analysis/hod_velocity_m10_grid59_20261123_v1/`, its README and `threshold_emulator_vs_data/`)
and corrected after the independent review of 2026-11-25 (ptbackbone `reports/REVIEW_M10_GRID59_20261125.md`). The
numbers "as served" below were measured with the emulator as it is served since 2026-11-25
(`analysis/pt_velocity_m10_review_20261125_v1/served_scores.json`).

**The large-scale correction is on by default; it is a 1 to 1.5 sigma effect.** Above 43 Mpc/*h* `vel_nbar_pt_m10`
divides its perturbative part by a straight line in *r* whose slope depends on the density of the pair's sparser
sample only: not on the cosmology and, since 2026-11-25, not on the gravity model (`far_line=False` returns the
prediction without it). At the fiducials it weakens the infall, from the densest to the sparsest quarter of the pairs,
by 0.67 / 0.56 / 0.42 / 0.26 per cent at 60-120 Mpc/*h* and by 1.42 / 1.18 / 0.88 / 0.54 per cent at 120-153 Mpc/*h*
(0.89 / 0.74 / 0.55 / 0.34 per cent in the shell at 102 Mpc/*h*, 1.62 / 1.34 / 1.01 / 0.62 at 151 Mpc/*h*). It stays on (user
decisions 2026-11-24 and 2026-11-25). Its standing, as the review found it:

- Its coefficients were fitted to training data that all share one factor: the ratio of fiducial boxes 6-100 to boxes
  1-5 of the seed correction. Resampling those 95 boxes and the five seeds, the reviewer found the fitted slope to be
  1.2-1.6 times the combined noise for dense samples and below 1 for sparse ones. The four density classes and the two
  gravities are one measurement, not several.
- Its uncertainty is about 0.6 / 0.9 / 1.0-1.5 per cent at 100 / 130 / 150 Mpc/*h* (this page said "about 0.5 per cent
  beyond 80 Mpc/*h*" until 2026-11-25). At 130-153 Mpc/*h* the uncertainty is as large as the correction.
- The statistic that decided for keeping it: over the 68 training cosmologies and all pairs, the mean of
  (data − emulator) in units of the full data error is within 0.1 with it and +0.45 at 80-153 Mpc/*h* without it (the
  ΛCDM emulator; fRn1 +0.4). The shared-noise error of that statistic is 0.42.
- The leave-one-out test and the three fiducials share the 95 boxes and cannot test it. The fiducial scores beyond
  52 Mpc/*h* with the correction are agreement inside the reference's own error (the 95-box error of a class mean is
  0.3-1.1 per cent per shell at 52-130 Mpc/*h* and 1.1-1.7 at 130-153), reached with a correction fitted to data that
  carry the same fluctuation. They are not a measured accuracy.
- AbacusSummit, the one independent check, shows a residual of the same sign that is one sigma from zero (−0.3 to
  −0.5 ± 0.5 per cent at 80-130 Mpc/*h*; its kept summary is
  `analysis/hod_velocity_m10_grid59_20261123_v1/slides_fiducial_pitfalls/data/abacus_m10_line_correction.json`). Only
  fiducial volume that is not in the ratio can decide.
- The galaxy *m*10 built from haloes of 10^13-10^14 *M*⊙/*h* sits 0.17-0.41 per cent below the catalogues at
  60-120 Mpc/*h* with the correction and 0.24-0.30 per cent above without it. These numbers are on the fiducials' own
  theory tables (below); as served the galaxy *m*10 was 0.52-0.76 per cent below. They were made on 2026-11-23/24, for
  F5 and F6 with the coefficients then fitted to the fRn1 set, and were not repeated.

**One correction for both gravities (since 2026-11-25).** Until then the coefficients were fitted per gravity: at
lg *n* = −3 the slope was −1.64 per cent per 100 Mpc/*h* for ΛCDM and −0.96 for fRn1. An f(R) model with a very weak
field is ΛCDM at these separations, yet it got another correction: the error of m10(F) / m10(ΛCDM) of dense samples
at F5 and F6 was +0.4 to +0.5 per cent beyond 80 Mpc/*h*, where the signal itself is 1.5-1.7 per cent (and 0.4 per
cent for the weakest fields of the training set). The served fRn1 emulator now carries the ΛCDM emulator's
coefficients, and that error is below 0.1 per cent (F5 +0.08 / +0.02, F6 0.00 / +0.03 per cent at 52-130 /
130-153 Mpc/*h*; the fiducials' own tables). What remains: in fRn1 the error of the densest quarter of the pairs at
80-130 Mpc/*h* against the training data runs with *f*_R0: +0.15 / −0.14 / −0.80 per cent for the weak / middle /
strong third of the training set, about 1 per cent from weak to strong fields. That trend belongs to the f(R)
backbone and is there whatever the correction; with the common correction weak fields are right and strong fields
are 0.8 per cent too weak.

**At 80-130 Mpc/*h* the error follows Ω_m.** The served emulator against the five-box training data of all 68 training
cosmologies (Ω_m = 0.15 to 0.445): the mean of emulator / data − 1 over pairs and shells, in per cent, the range over
the cosmologies:

| | all pairs | sparsest quarter of the pairs | densest quarter |
|---|---|---|---|
| ΛCDM | −2.7 to +2.6 | −4.0 to +4.3 | −0.6 to +0.8 |
| fRn1 | −2.9 to +2.4 | −4.4 to +4.2 | −1.4 to +0.9 |

The infall is too weak at low Ω_m and too strong at high Ω_m: the correlation of the all-pairs error with Ω_m is
+0.93 (ΛCDM) and +0.92 (fRn1), about +15 per cent per unit Ω_m (with *h*, *n*_s and *S*_8: below 0.25 in absolute
value). The trend crosses zero near Ω_m = 0.30, which is where the fiducials sit (0.3089): the fiducial score at
52-130 Mpc/*h* is the best case of the design, not a typical one. This is the emulator against its own training data,
so it does not say which of the two is off (the seed correction is one fixed ratio for all cosmologies); the review's
jackknife over the five seeds shows it is not seed noise. The correction, the same at every cosmology, does not remove
it. (Until 2026-11-25 this page quoted +1.6 to −1.4 per cent, from five cosmologies between Ω_m = 0.225 and 0.384.)

**The fiducial simulations were started from a slightly different linear spectrum.** The three 100-box fiducials (ΛCDM, F5,
F6) used a CAMB run with Ω_b *h*² = 0.0223 (the training runs: 0.0224), *H*0 = 100 *h* without the shift for neutrinos,
normalised by *A*_s; the emulators take (Ω_m, *h*, *n*_s, *S*_8) and assume the convention of the training runs. At the
fiducials the served `vel_nbar_pt_m10` is therefore weaker than the same emulator on the simulations' own theory tables by
0.21 / 0.35 / 0.45 per cent at 20-60 / 60-120 / 120-153 Mpc/*h* (the same for all pairs and for the three fiducials);
`xi_hh_nbar_pt` differs by 0.1-0.5 per cent, and the dispersions by 0.6-2 per cent below 2 Mpc/*h*. At training
cosmologies the two agree to about 0.1 per cent (band means up to 0.08-0.12 per cent, single cells up to 0.16; this
page said 0.03). A test at a fiducial should therefore use that fiducial's own theory tables (ptbackbone
`VelThr.stored_tables(0)`; in haloemu through `predict_from_tables` or `linear_pk=`, never by a default call), and a
sub-per-cent offset seen at the fiducials on large scales is not by itself a statement about the emulator.

The accuracy at a fiducial therefore depends on the tables. The median pair against the 95-box mean (boxes 6-100),
in per cent, with the correction:

| fiducial | theory tables | 2.12-10 | 10-30 | 30-52 | 52-130 | 130-153 Mpc/*h* |
|---|---|---|---|---|---|---|
| ΛCDM | the fiducial's own | 0.25 | 0.20 | 0.20 | 0.33 | 0.37 |
| ΛCDM | as served | 0.21 | 0.19 | 0.17 | 0.40 | 0.55 |
| F5 | the fiducial's own | 0.32 | 0.34 | 0.44 | 0.55 | 0.61 |
| F5 | as served | 0.29 | 0.41 | 0.67 | 0.82 | 0.92 |
| F6 | the fiducial's own | 0.29 | 0.22 | 0.25 | 0.30 | 0.33 |
| F6 | as served | 0.26 | 0.22 | 0.30 | 0.46 | 0.52 |

Until 2026-11-25 the documents and the text returned with every result gave the "own" rows and called them "as
served". As served, F5 at 30-52 Mpc/*h* has a mean offset of −0.64 per cent and an rms of 2.9 times the 95-box error.

## Redshift coverage

**z = 0.25** has all properties, **z = 0.00** the matter sector (`hmf`, `pk_mm`,
`xi_mm`). The mass function `hmf` is also served at
[any redshift from 0.25 to 1.00](../properties/hmf.md#any-redshift-from-025-to-100)
(since 2026-12-17), where z is the true redshift. Everything else raises — the
registry snaps only within `Z_TOL = 0.005`.

Limits of `hmf` between z = 0.25 and 1.00: from about z = 0.75 upward the
extrapolation above 10^14.7 is too high (8–29 per cent at 10^14.8–10^14.9 for z ≥ 0.85,
two to three errors of the fiducial runs); below 10^12.5 it is untested; f(R)
is tested there at F5 and F6 only.

## Parameter conventions

- θ order is fixed: `[Omega_m, h, n_s, S_8(, logf_R0)]`.
- **Pass S_8, not σ_8.** `S_8 = sigma_8 * sqrt(Omega_m / 0.3)`.
- Outside the [design ranges](../concepts/registry.md#design-validity-ranges) the
  GP may extrapolate and is unvalidated; strict HMF instead rejects the request.

## Where an emulator comes from

When in doubt, the manifest is the source of truth:
`reg.entry(prop, gravity, z)` gives the accuracy block, dependency pins, and the
code version that produced the trained emulator.
