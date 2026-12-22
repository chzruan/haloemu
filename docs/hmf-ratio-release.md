# Ratio halo mass function emulators (2026-10-01, fRn1 updated 2026-10-02)

> **Update, 2026-11-12.** The old xi_hh emulators (`xi_hh`, `xi_hh_nbar`, `b_nbar`,
> `xi_hh_excl`, ...), `b_nbar_k0` and the velocity recipes (`vel_binned`, ...) were removed from the suite
> (the git tag `v0.2.0` is the last state with them). Where this page names them as readers of a stored mass
> function it describes the state at its date; the one such reader left is `b_diff` (the historical raw emulator).

> **Update, 2026-10-24: retrained on seed-corrected counts.** The method
> below is unchanged; the training data are not. Both gravities are now
> trained on models 1-64 and 68-72 (64 before), with n(>M) of boxes 1 to 5
> corrected for the five shared seeds by halocat's release v1: the record's
> correction up to 10^14.2, its smooth part from 10^14.3 to 10^15.1, nothing
> above (treatment V2). That replaces the "No correction is applied"
> decision of the Limits section below. Held out, interior 56: LCDM 0.135 /
> 0.908 per cent below / from 10^14.2; fRn1 0.200 / 1.014. Against the
> fiducial boxes 6-100 over the trained thresholds: LCDM 0.218, F5 0.200, F6
> 0.223 per cent rms. The differential mass function steps up by 0.6-0.9
> per cent in the bin 10^14.2-14.3, and below 10^14.2 it carries the imprint
> of the record's edge-by-edge correction (new bins beyond 3 times their
> error at 10^13.1, 13.3, 13.5 and 13.8 in LCDM; rms over the trained bins
> 0.45 / 0.51 / 0.49 per cent against 0.39 / 0.38 / 0.45 before, LCDM / F5 /
> F6; `docs/properties/hmf.md`). No
> correction at prediction time. Record:
> `analysis/seedcorr_hmf_release_20261024_v1/` (`acceptance.md`); the
> treatment of every emulator: `FROZEN_SEED_CORRECTION.md`. The numbers in
> the sections below are those of the 2026-10-01/02 release.

Since 2026-10-01 the `hmf` emulators at z=0.25 (LCDM and fRn1) predict the
cumulative abundance through its ratio to an analytical formula. They are
trained on the same cleaned ("strict") five-box measurements as the direct
fit of 2026-09-09 that they replace; see
[the cleaned-catalogue guide](hmf-clean-retrain.md) for the cleaning and the
measurements.

User's instructions, 2026-10-01: "yes, update haloemu's HMF emulators
correspondingly", after the tests recorded in
`analysis/hmf_ratio_reference_20261001_v1/RESULTS.md`; then "for now,
ignore z=0 works (not needed), focus on z=0.25 only. remove the old HMF
emulators and replace with the new one trained today". Accordingly:

- z=0.25: the ratio emulator is the only mass function a `hmf` call can
  reach (retrained on seed-corrected counts on 2026-10-24, see the update
  above). The direct fit of 2026-09-09 and the historical raw emulator are
  no longer offered.
- z=0: not touched. It remains the direct fit of 2026-09-09 with its raw
  replay ([cleaned-catalogue guide](hmf-clean-retrain.md)).

**fRn1, 2026-10-02.** On the instruction "now improve the F5/LCDM ratio
emulator for the f(R) HMF" the fRn1 emulator was refitted: the measured
ratio to LCDM is divided by an analytical screening reference before it is
emulated (see Method). The LCDM emulator did not change. The tests that led
to this are in `analysis/hmf_fr_ratio_improve_20261002_v1/RESULTS.md`, the
build record in `analysis/hmf_fr_ratio_release_20261002_v1/RESULTS.md`.

**Low-mass continuation of the fRn1/LCDM ratio, 2026-10-02.** On the
instructions "use the Li & Hu form for the low-mass continuation" and "add
the low-mass continuation into the f(R) emulator and install it", the ratio
n_fR(>=M) / n_LCDM(>=M) is served below the lowest trained mass, down to
log10 M = 11, with `ratio_to_lcdm_mass(..., extrapolate=True)` (see Method
and Use). The fRn1 abundance itself is still not served below 12.5.

**Low-mass extrapolation of the LCDM mass function, 2026-12-17.** On the
user's request the LCDM abundance is served from 10^12.5 down to 10^11
Msun/h, at z=0 and z=0.25, with `extrapolate="low"` (or `"both"`, with the
high-mass side, at z=0.25). See Method; record
`analysis/hmf_lcdm_low_mass_extrapolation_20261217_v1/`.

**fRn1, mass in units of the screening mass, 2026-10-02.** On the
instruction "go ahead with the proper version" the quotient B / B_ref is
emulated by one Gaussian process over the five parameters and
log10(M / M_th), M_th the screening mass of the reference, instead of
eigen-curves in mass with one Gaussian process each (see Method). Where
the peak of B falls inside the trained masses (32 of the 64 design
cosmologies) it sits at a fixed distance below M_th (median 0.73 dex,
scatter 0.07), so in that coordinate it does not move with the field
strength. Everything else is
unchanged: the reference and its fitted numbers, the LCDM emulator, the
low-mass continuation. Record: `analysis/hmf_fr_mass_gp_release_20261002_v1/RESULTS.md`;
the tests that led to it: `analysis/hmf_fr_quotient_shape_20261002_v1/` and
`analysis/hmf_fr_screening_mass_coordinate_20261002_v1/` of the main checkout.

**High-mass continuation of the fRn1/LCDM ratio, 2026-10-03.** On the
instruction "we also need a reasonable high-mass extrapolation of the HMF
emulators. The current constant one looks obviously wrong for most
models", the ratio above 10^14.7 is no longer held at its last trained
value: it is the same Gaussian process continued in the mass coordinate,
times the reference, so that a strong-field ratio rises, peaks and returns
towards one as the screening reference does (see Method). n_fR(>=M) above
10^14.7 is the LCDM continuation times that ratio. Tested on the counts
above 10^14.7 of all 72 cosmologies and the fiducials
(`analysis/hmf_fr_high_mass_continuation_20261003_v1/` of the main
checkout, `high_mass_checks.json` of the record). The LCDM continuation is
unchanged.

**Floor of the continued ratio (version 2 of the rule), 2026-10-03.** The
review of the releases (`analysis/hmf_ratio_review_20261003_v1/REVIEW.md`,
finding R2) found that for the weakest fields the mass coordinate reached
above 10^14.7 lies beyond every training point, where the process returns
to its mean (0.99): 18 of the 64 design cosmologies were served a ratio
below one there (smallest 0.983), which no Hu-Sawicki f(R) model produces.
On the instruction "go ahead with the one pass" the continued ratio is now
floored at one, or at the emulated ratio at 10^14.7 if that is lower; 13
design cosmologies change, by up to 1.7 per cent, and the rms table below
does not (4.41 against 4.42 per cent on the design). Same fit, same
predictions on the trained masses bit for bit; record
`analysis/hmf_review_fixes_20261003_v1/`.

## What changed, and what did not

All rows are for z=0.25.

| Call | Before | Now |
|---|---|---|
| `reg.predict("hmf", ...)`, `predict_mass`, `mass_from_abundance` | direct fit of ln n | ratio emulator |
| `predict_mass(..., extrapolate=True)` | refused | continued above the highest trained mass, up to log10 M = 15.3 |
| `art.ratio_to_lcdm_mass(theta, log10M)` (fRn1) | - | n_fR / n_LCDM at any trained mass; with `extrapolate=True` from log10 M = 11 to 15.3 |
| `cleaning="raw"` (`route="legacy"` or `"extrap"`) | historical raw emulator | removed: raises |
| `route="direct"` | - | not offered: raises |
| `b_nbar`, `xi_hh`, `xi_hh_nbar`, `vel_binned`, `b_diff`, `xi_hh_excl` | - | unchanged, bit for bit |
| any `hmf` call at z=0 | direct fit of 2026-09-09 | unchanged, bit for bit |

Other released emulators were trained with the removed mass functions and
would change if those were deleted outright. They keep reading them as
stored inputs: copies stay inside each z=0.25 file and are handed out only
by their recorded checksums in the inventory `haloemu/manifest.json`.

| Emulators | Stored input | Recorded as |
|---|---|---|
| `b_nbar`, and through it `xi_hh`, `xi_hh_nbar`, the density route of `vel_binned` | cleaned direct fit of 2026-09-09 | `component="previous_default"` |
| `b_diff`, `xi_hh_excl`, `vel_binned`, the internal mass-threshold route of `xi_hh` | historical raw emulator | `component="historical_raw"` |

A bitwise comparison of every released prediction before and after the
update is in `analysis/hmf_ratio_release_20261001_v1/`.

Moving those emulators to the ratio emulator, after which the stored copies
could be deleted, is a separate decision:

- `b_nbar` would change by 0.03 per cent rms (0.2 per cent at most), and
  with it `xi_hh` and the density route of `vel_binned`.
- The raw-trained recipes would see a mass function that differs from
  theirs on the trained thresholds by 0.3-0.7 per cent (LCDM fiducial), up
  to 1.3 per cent (F5) and up to 1.8 per cent (F6); against the raw
  extrapolation route the difference reaches 2-3 per cent. The ratio
  emulator is not defined below 10^12.5 or above 10^15.3 Msun/h, where the
  raw emulator covers 10^11 to 10^16. Each recipe needs its own validation,
  possibly a retraining.

## Use

```python
from haloemu import get_registry

reg = get_registry()
art = reg.load("hmf", "LCDM", 0.25)
assert type(art).__name__ == "HMFRatioRouter"
assert art.meta["default_cleaning"] == art.meta["default_route"] == "strict"
assert art.meta["available_cleanings"] == ["strict"]

theta = [0.3089, 0.6774, 0.9667, 0.827914]                      # Omega_m, h, n_s, S_8
n = reg.predict("hmf", "LCDM", 0.25, theta)                     # 23 thresholds
n_m = reg.predict_mass("hmf", "LCDM", 0.25, theta, [13.0, 14.0])
m = art.mass_from_abundance(theta, n_m)

n_lo = reg.predict_mass("hmf", "LCDM", 0.25, theta, [11.0, 12.0], extrapolate="low")   # low-mass extrapolation
n_hi = reg.predict_mass("hmf", "LCDM", 0.25, theta, [15.0], extrapolate=True)
m_hi = art.mass_from_abundance(theta, n_hi, extrapolate=True)

fr = reg.load("hmf", "fRn1", 0.25)
theta5 = theta + [-5.0]                                          # ... , log10 |f_R0|
ratio = fr.ratio_to_lcdm_mass(theta5, [12.5, 13.0, 14.0])        # n_fR / n_LCDM, trained masses
ratio_low = fr.ratio_to_lcdm_mass(theta5, [11.0, 11.5, 12.0], extrapolate=True)   # Li & Hu continuation
```

Restart Python processes that hold an older emulator in memory.

## Method

- **LCDM, z=0.25.** r(M | theta) = n(>=M) / n_ref(>=M) of the 64 five-box means is
  decomposed into a mean curve and four eigen-curves (PCA weighted by the
  inverse median error; the ratio itself, not its logarithm), and each
  amplitude is a squared-exponential Gaussian process over
  (Omega_m, h, n_s, S_8). Errors of the training points come from the five
  boxes; ten optimiser starts. The prediction is r times n_ref.
- **Reference.** `haloemu.properties.hmf_reference`: Tinker et al. (2008)
  at the virial overdensity (Bryan & Norman 1998); linear spectrum from
  the Eisenstein & Hu (1998) transfer function with baryon oscillations,
  Omega_b h^2 = 0.0224, normalised to sigma_8 = S_8 / sqrt(Omega_m / 0.3);
  flat-LCDM growth factor; counts bounded at 10^15.5 Msun/h like the
  measurements. Numpy only, about 3.5 ms per cosmology.
- **fRn1.** B(M | theta_5) = n_fR(>=M) / n_LCDM(>=M), measured per box on
  pairs that share their initial conditions, is divided by an analytical
  reference B_ref and the quotient (0.93-1.10 over the design, where B
  itself spans 1.0-2.5) is emulated by one squared-exponential Gaussian
  process over six inputs, (Omega_m, h, n_s, S_8, log10 |f_R0|) and
  log10(M / M_th), with M_th the screening mass of the reference; the
  training points are all 23 thresholds of the 64 cosmologies (1472
  points), each with its five-box error and a fitted extra scatter, the
  thresholds treated as independent (`haloemu.properties.hmf_fr_mass_gp`).
  Fitted length scales in standard deviations of the inputs: 3.1 (Omega_m),
  25 (h), 30 (n_s), 8.7 (S_8), 0.52 (log10 |f_R0|), 0.29 (mass coordinate).
  Until 2026-10-02 the quotient was decomposed into a mean curve and eight
  eigen-curves in mass with one Gaussian process each. The prediction is the emulated
  quotient times B_ref times the LCDM emulator.
- **f(R) reference.** `haloemu.properties.hmf_fr_reference`: linear growth
  in Hu-Sawicki f(R) (n = 1) per wavenumber gives the unscreened enhancement
  eps(M) of sigma(M); screening is sigma_eff = sigma_LCDM [1 + A eps /
  (1 + (M / M_th)^beta)] with M_th = M_0 (|f_R(z)| / 1e-5)^p (Omega_m /
  0.3)^q; B_ref is the ratio of the Tinker et al. (2008) abundances for
  sigma_eff and sigma_LCDM. The five numbers are fitted to the 64 design
  cosmologies: log10 M_0 = 14.601, p = 1.293, q = -0.063, beta = 1.945,
  A = 0.886. About 15 ms per cosmology.
- **Continuation in mass.** Above the highest trained threshold the LCDM
  ratio to the formula is held at its last trained value, i.e. the formula
  is rescaled to pass through the last emulated point. For fRn1 (since
  2026-10-03) the ratio to LCDM is continued by its Gaussian process: at
  the mass coordinate log10(M / M_th) reached above 10^14.7 by a
  strong-field cosmology, cosmologies with a lower screening mass have
  trained points, so B(M) = Q(theta, log10 M/M_th) B_ref(M) is evaluated
  there as inside the trained range, floored at one (or at the emulated
  ratio at 10^14.7 if that is lower; version 2 of the rule); n_fR(>=M) is
  the LCDM continuation times B(M). The join at 10^14.7 is continuous in
  value and slope for B; n_fR inherits the slope break of the LCDM
  continuation (the ratio to the formula is held, its slope dropped: d ln n
  / d log10 M jumps by +1.9 per cent of itself at the median of the LCDM
  design, -2.6 to +7.8 over it, +1.5 at the fiducials, from one-sided
  slopes over 1e-4 dex; the 3.6, 8.7 and 3.3 per cent quoted here before
  were 0.02-dex secants, which include the curvature of a smooth curve). The rule is recorded in the
  metadata of the emulator file (`ratio_high_mass_continuation`); a file
  without the record holds the ratio, as before. Since 2026-10-18 both
  files also record `HIGH_MASS_SLOPE_JOIN`: over the first 0.2 dex above
  10^14.7 the continuation carries the slope of ln n of the emulated curve
  and returns to the held continuation at 10^14.9, so n(>=M) is continuous
  in slope (it moves there by at most 1.1 per cent, upwards in most of the
  design; record `analysis/hmf_slope_join_20261018_v1/`). The join is
  continuous in slope, not in curvature, and against the counts above
  10^14.7 it is neutral to slightly worse than the held ratio (review
  `analysis/hmf_slope_join_review_20261019_v1/`): a smoothness choice.
  Inside the window n_fR / n_LCDM differs from `ratio_to_lcdm_mass` by up
  to 0.2 per cent (each file carries its own join). Served only with
  `extrapolate=True`, up to log10 M = 15.3.
- **Low-mass extrapolation, LCDM.** Below M_j = 10^12.5 Msun/h
  dn/dM = q_j^(M/M_j) (dn/dM)_T08, with q_j the emulator over the formula in
  dn/dM at M_j (about 0.89-1.16 at z=0 and 0.82-1.27 at z=0.25 in 300 random
  cosmologies of the trained range), and n(>=M) is n_emu(>=M_j) plus the haloes between M and M_j. It
  runs down to 10^11 Msun/h, the lower end of the calibration of Tinker et
  al. (2008). No fitted number, no change at or above M_j; n(>=M) is
  continuous in value and slope, so dn/dM has no step. Its slope still
  changes at M_j, where the emulator rises towards low mass because the halo
  finder over-counts haloes of 200-500 particles. The departure from the
  formula fades in proportion to the mass, so that this excess is not carried
  to all lower masses. No measurement tests this part; if the true
  mass function stays at the level of the emulator at 10^13.0-10^13.4, n(>=M)
  here is 6-12 per cent too high at 10^12 and 10-12 per cent at 10^11
  (Omega_m 0.20-0.40).
  Served with `extrapolate="low"` or `"both"` only; the rule is in the code
  (`haloemu/properties/hmf_low_mass.py`), the emulator files are unchanged,
  and their stored route description still reads "below_native_support:
  never served".
- **Low-mass continuation of the fRn1/LCDM ratio.** Below M_j = 10^12.5
  the differential mass function follows the Li & Hu (2011) form, which is
  the screening reference above with its fitted numbers: the linear f(R)
  variance far below the screening mass. The ratio of the differential
  mass functions is R(M) = R_form(M) q_j^[(M / M_j)^beta]; q_j is the
  emulator over the form in the lowest trained bin (10^12.5-10^12.6) and
  beta = 1.945 the exponent with which the form switches the screening
  off, so the offset at the join is down to 11 per cent at 10^12 and 1 per
  cent at 10^11.5. The cumulative ratio follows by adding up haloes, B(M) =
  [B(M_j) N(M_j) + sum of R dN] / N(M), with N the Tinker et al. (2008)
  LCDM abundance as weights. The differential ratio is continuous at
  M_j; the slope of B changes there by 0.04 per dex rms over the design
  (0.09 at most). Served
  with `ratio_to_lcdm_mass(..., extrapolate=True)` down to log10 M = 11;
  the rule is recorded in the metadata of the emulator file
  (`ratio_continuation`) and compared with the code at every call. No
  measurement below 10^12.5 enters, and nothing tests it there.

## Validation

Scoring rule: each design cosmology is held out in turn and everything is
refitted without it. The headline is the 56 interior cosmologies; holding
out one of the eight boundary models (1, 18, 32, 35, 41, 43, 52, 54) is an
extrapolation and is listed separately. Fractional rms of n(>=M) in per
cent; the previous default in brackets.

| Emulator | interior, M < 10^14.2 | interior, M >= 10^14.2 | interior, all | boundary 8 | data error, M < 10^14.2 |
|---|---:|---:|---:|---:|---:|
| LCDM, z=0.25 | 0.134 (0.257) | 0.915 (0.904) | 0.481 (0.512) | 0.90 (1.70) | 0.19 |
| fRn1, z=0.25 (mass in units of the screening mass) | 0.208 (0.269) | 1.036 (1.181) | 0.559 (0.646) | 1.13 (1.21) | 0.18 |

The LCDM gain below 10^14.2 is significant (paired bootstrap over
cosmologies: -0.123 [-0.181, -0.068]), and so is the fRn1 gain (-0.060
[-0.095, -0.026]). Above 10^14.2 the five-box noise sets the error. The
same test at z=0 (not released) gave 0.135 (0.233) below 10^14.2 for
LCDM; it is kept in `validation.json`.

The fRn1 row is the emulator with the mass in units of the screening mass;
in brackets the eigen-curve emulator with the reference (earlier on
2026-10-02); with the ratio emulated without a reference (2026-10-01) it
was 0.463 / 1.676 / 0.944 / 1.59. The ratio to LCDM alone, rms of
emulated / measured - 1 in per cent (eigen-curve emulator in brackets):

| Test of the fRn1/LCDM ratio | M < 10^14.2 | M >= 10^14.2 | without the reference | error of the data |
|---|---:|---:|---:|---:|
| held out, 56 interior cosmologies | 0.17 (0.24) | 0.70 (1.00) | 0.43, 1.55 | 0.08, 0.94 |
| models 65-72, never trained on | 0.13 (0.16) | 0.44 (0.32) | 0.33, 1.03 | 0.07, 0.37 |
| F5 fiducial, 99 pairs of boxes | 0.09 (0.22) | 0.30 (0.69) | 0.38, 1.78 | 0.02, 0.10 |
| F6 fiducial, 99 pairs of boxes | 0.03 (0.07) | 0.10 (0.11) | 0.10, 0.32 | 0.01, 0.03 |

The held-out errors contain reproduced shared-seed content at all masses:
all design cosmologies share five initial conditions, and a process that
links neighbouring masses and cosmologies reproduces part of their common
fluctuation. Below 10^14.2 the LCDM held-out error (0.13 per cent) is under
the five-box error of the data (0.19) from 10^13.0 upwards, which no
prediction free of the box noise could do; at least 30 per cent of the
box-noise amplitude is reproduced there and at least 41 per cent above
10^14.2 (f(R) ratio: at least 25 per cent above). The independent numbers
are the fiducial ones (LCDM +0.3, +0.5 and +1.5 per cent at 10^14.5,
10^14.6 and 10^14.7 against boxes 6-100; 0.16 per cent rms below 10^14.2).
The quoted
variance of the ratio is close to calibrated on the held-out cosmologies
(rms of the pull 1.1 below 10^14.2, 0.9 above; F5 1.2, F6 1.0).

Fiducial cosmologies, which are not training points (rms over the trained
thresholds, per cent):

| Fiducial | boxes | ratio emulator | direct fit it replaces |
|---|---:|---:|---:|
| LCDM, z=0.25 | 100 | 0.35 | 0.54 |
| F5, z=0.25 | 100 | 0.20 | 0.63 |
| F6, z=0.25 | 100 | 0.38 | 0.62 |

F5 and F6 are the emulator with the mass in units of the screening mass;
the eigen-curve emulator with the reference gave 0.33 and 0.38, and without
the f(R) reference 0.78 and 0.45. What is left is within 0.3 per cent at
F5 up to 10^14.6 (+0.7 at 10^14.7) and within 0.5 per cent at F6 up to
10^14.6 (+1.4 at 10^14.7).

Continuation above the trained thresholds, emulator/data - 1 in per cent
(the data error of the box mean in brackets):

| log10 M | LCDM, z=0.25 | F5, z=0.25 | F6, z=0.25 |
|---|---:|---:|---:|
| 14.8 | +1.9 (0.6) | +1.2 (0.6) | +2.0 (0.6) |
| 14.9 | +3.2 (0.9) | +1.0 (0.9) | +3.1 (0.9) |
| 15.0 | +3.4 (1.4) | +1.5 (1.3) | +3.3 (1.4) |
| 15.1 | +1.3 (2.4) | -1.1 (2.3) | +1.2 (2.4) |
| 15.2 | +2.7 (4.5) | +0.6 (4.4) | +3.4 (4.4) |
| 15.3 | +1.7 (7.8) | +1.6 (7.7) | +1.1 (7.7) |

The continuation is high by 1-4 per cent for LCDM and F6. For F5 the
served abundance is within 1.6 per cent (rms 1.2; with the ratio to LCDM
held it was 2.5-9 per cent, rms 5.4), but that is a cancellation of two
opposite errors: the LCDM part is +1.4 to +3.4 per cent and the continued
ratio is -0.6 to -2.5 per cent (errors 0.1-1.4) at 10^14.7-10^15.2, so a
user of `ratio_to_lcdm_mass(..., extrapolate=True)` alone gets a ratio
about 2 per cent low at F5, and 2-5 per cent low for stronger fields at
10^15.0-10^15.3 (weighted means of the design counts with log10 |f_R0| >=
-5: -2.1, -4.9, -3.1 per cent at 10^15.0, 10^15.2, 10^15.3). About half of
the LCDM offset is inherited from the last trained threshold, where the
emulator is already 1.4 per cent high; a rule that holds the slope of the
ratio to the formula instead of its value is worse at the fiducial (rms
5.7 per cent against 2.5) and on the design (10.7 against 9.0), see
`analysis/hmf_review_fixes_20261003_v1/review_fixes_checks.txt`. The
ratio to LCDM alone above 10^14.7, emulator / counts - 1 in per cent, rms
over the thresholds 10^14.8-10^15.3 with at least 20 haloes:

| Rule for the ratio above 10^14.7 | 64 design cosmologies (five pairs; never trained there) | models 65-72 | F5 | F6 |
|---|---:|---:|---:|---:|
| held at its last trained value (until 2026-10-03) | 6.1 | 5.4 | 3.3 | 0.37 |
| quotient to the reference held | 4.6 | 4.5 | 3.3 | 0.36 |
| the process continued in log10 M/M_th, floored at one (released) | 4.4 | 3.6 | 1.8 | 0.29 |

By field strength (design and models 65-72 together): the process rule is
the best for log10 |f_R0| above -5 (6.8 against 9.5 per cent held), the
about the same as the others between -6 and -5 (2.2 held, 1.9 quotient
held, 1.9 process), and the same within 1 per cent
below -6, where the ratio is one anyway. At F5 it is 0.7 per cent low at
10^14.8 and 1.6-2.5 per cent low at 10^14.9-10^15.2 (the reference falls
slightly faster than the measured ratio); held, it was 0.7-6.6 per cent
high. On the design counts the process rule has the lowest rms of the three
rules at every threshold, but for the strongest fields it is low at the
highest masses (above). The floor of version 2 acts on the weakest fields
only and leaves every number of this section unchanged to the quoted
digits.

## Limits

- No absolute accuracy requirement was set; adoption is by user decision.
- All 64 design cosmologies share the same five initial conditions, so the
  held-out test cannot see their common fluctuation. Those five realisations
  are high above 10^13.9 Msun/h (+0.2 to +0.5 per cent up to 10^14.4, +1.5
  per cent at 10^14.5, +2.3 per cent at 10^14.7; within 0.1 per cent below
  10^13.8), and the emulator inherits about two thirds of it (+1.5 per
  cent at 10^14.7 against boxes 6-100). No correction is applied: one
  calibrated on half of the independent LCDM boxes and tested on the other
  half helps LCDM (rms above 10^13.9: 0.65 to 0.41 per cent) and F6 (0.71
  to 0.36) at z=0.25 and worsens F5 (0.39 to 0.49: the F5 emulator is only
  +0.26 per cent high there because its ratio part is low), and cannot be
  calibrated at z=0. First found with the emulator of 2026-10-01
  (`analysis/hmf_seed_correction_20261001_v1/RESULTS.md`), repeated with
  the released emulators on 2026-10-03
  (`analysis/hmf_review_fixes_20261003_v1/seed_offset_test_released.txt`);
  decision confirmed by the user on 2026-10-03, as was keeping the held
  LCDM continuation (the best of three rules tested there).
- LCDM: the errors of the training points include the correlation between
  mass thresholds (five boxes projected on each eigen-curve). The
  correlations between the eigen-curve amplitudes and between cosmologies
  are not modelled; treating the thresholds as independent changes the
  held-out error by 0.01 per cent. fRn1: the thresholds of one cosmology
  are treated as independent points of the Gaussian process.
- fRn1: the screening mass of the reference enters the inputs of the
  Gaussian process, so the five screening numbers are part of the emulator
  twice (reference and coordinate); a refit of the reference means a refit
  of the process.
- The fiducial boxes were used in earlier diagnostics; they are not a blind
  test.
- z=0 still uses the direct fit; a ratio emulator for z=0 was fitted and
  tested on 2026-10-01 but is not released.
- The earlier mass functions cannot be replayed at z=0.25 through `hmf`
  calls. Scripts that pass `cleaning="raw"` or a raw route there now raise;
  the review scripts of 2026-09-09 under `analysis/hmf_review*` and
  `analysis/hmf_strict_default_20260909_v1` are of that kind.
- The LCDM continuation above the trained masses is checked at the
  fiducial cosmology only; the fRn1 ratio above 10^14.7 is checked on the
  counts of all 72 cosmologies and the fiducials, which have few haloes
  there (errors of 0.3-8 per cent per threshold). Below 10^12.5 no
  abundance is served: the catalogues over-count haloes of 200-500
  particles there and no formula could be validated.
- The low-mass continuation of the fRn1/LCDM ratio is an extrapolation
  with the Li & Hu form, chosen by the user; the form is not calibrated
  below 10^12.5 by its authors or by this suite. For strong fields the
  emulator falls faster towards low mass at 10^12.5-10^13 than the form
  (0.11 against 0.05 per dex for F5), and the continuation flattens. For
  weak fields the cumulative ratio peaks at the lowest trained mass (F6:
  1.160). Fiducial values (F5 / F6): 1.088 / 1.160 at 10^12.5, 1.069 /
  1.120 at 10^12, 1.064 / 1.090 at 10^11.5, 1.060 / 1.079 at 10^11.
- The quoted variance (`return_var=True`, `predict_cov`) is the Gaussian
  process variance of the ratio scaled by the reference; it is not a
  calibrated total error, and for fRn1 it omits the LCDM emulator error.
- `xi_hh_excl.extract_s_samples` and `xi_hh_nbar_companions.run_training`
  load the default mass function when they rebuild their products; a
  rebuild would therefore use the ratio emulator and needs its own check.

## Record and return path

- Build and checks: `analysis/hmf_ratio_release_20261001_v1/` (`RESULTS.md`;
  `build.json` with the checksums of the two emulator files,
  `validation.json`, `candidate_checks.json`, the bitwise snapshots, the
  test logs and the test of the correlations between mass thresholds).
- Build code: `haloemu/campaigns/hmf_ratio_release.py`; emulator classes:
  `haloemu/properties/hmf_ratio.py`; reference:
  `haloemu/properties/hmf_reference.py`; tests: `haloemu/tests/test_hmf_ratio.py`.
- fRn1 with the mass in units of the screening mass (2026-10-02): build
  and checks in `analysis/hmf_fr_mass_gp_release_20261002_v1/`; build code
  `haloemu/campaigns/hmf_fr_mass_gp_release.py`; emulator class
  `haloemu/properties/hmf_fr_mass_gp.py`; tests
  `haloemu/tests/test_hmf_fr_mass_gp.py`. The high-mass continuation of
  the ratio was recorded in the same emulator on 2026-10-03
  (`high_mass_continuation.json`, `high_mass_checks.json`,
  `hmf_fr_high_mass_continuation.pdf` in that folder), and re-recorded
  with the floor (version 2) the same day after the review
  (`analysis/hmf_review_fixes_20261003_v1/`: `high_mass_continuation_v2.json`,
  `review_fixes_checks.json`, the version-2 evidence); the fit is that of
  `build.json`. Rebuilding needs the training table
  `analysis/hmf_clean_retrain_20260909_v1/inputs/targets-v2.hdf5` (not in
  git; checksum in the records) and the emulator files of the previous
  step on disk, in the order LCDM build, fRn1 build, `high_mass`.
- fRn1 with eigen-curves and the reference (earlier on 2026-10-02): build
  and checks in `analysis/hmf_fr_ratio_release_20261002_v1/`; build code
  `haloemu/campaigns/hmf_fr_ratio_release.py`; reference
  `haloemu/properties/hmf_fr_reference.py`; tests
  `haloemu/tests/test_hmf_fr_reference.py`. The continuation of the ratio
  was recorded in the same emulator afterwards (`continuation.json`,
  `continuation_checks.json`, `hmf_fr_ratio_continuation.pdf` in that
  folder); the fit and every prediction on the trained masses are those of
  `build.json`. Survey of published forms and the choice of the rule:
  `analysis/hmf_fr_literature_forms_20261002_v1/RESULTS.md`,
  `analysis/hmf_fr_low_mass_continuation_20261002_v1/RESULTS.md`.
- Exploratory tests that led to the choices (reference formula, speed,
  ratio or logarithm, continuation):
  `analysis/hmf_ratio_reference_20261001_v1/RESULTS.md`.
- The emulator files are under version control: reverting the release
  commit restores the direct fit of 2026-09-09 and the raw replay at
  z=0.25.
