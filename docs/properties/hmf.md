# HMF — `hmf`

The cumulative halo mass function for LCDM and fRn1, trained on the cleaned
("strict") catalogues.

| Redshift | Emulator | Class |
|---|---|---|
| 0.25 | **ratio emulator**, released 2026-10-01, retrained on seed-corrected counts 2026-10-24; the only mass function there | `HMFRatioRouter` |
| 0.00 | cleaned direct fit of ln n, released 2026-09-09; unchanged | `HMFStrictRouter` |
| any from 0.25 to 1.00 | interpolation in redshift between four trained redshifts (2026-12-17), [below](#any-redshift-from-025-to-100) | `HMFAtRedshift` |

At z=0.25 the emulated quantity is the ratio of the measured n(>=M) to the
Tinker et al. (2008) formula for virial masses, multiplied back by that
formula at prediction time. For fRn1 (since 2026-10-02) the ratio to LCDM
is emulated relative to an analytical screening reference, by one Gaussian
process over the cosmology and the mass in units of the screening mass of
that reference, and multiplied by the LCDM emulator. The [ratio guide](../hmf-ratio-release.md) has
the method, the validation and the record of the release.

**Training data (z = 0.25, since 2026-10-24).** Both gravities are trained
on models 1-64 and 68-72, with n(>M) of boxes 1 to 5 corrected for the five
shared seeds by halocat's release v1: the record's correction up to
10^14.2, its smooth part from 10^14.3 to 10^15.1, nothing above (treatment
V2). The fRn1 paired ratio is that of the raw boxes (the correction
cancels in it). No correction is applied at prediction time and
`seed_debias` changes nothing; compare with realisations 6-100 of the
fiducial suites, not with boxes 1 to 5
(`FROZEN_SEED_CORRECTION.md` at the repository root). Record:
`analysis/seedcorr_hmf_release_20261024_v1/`. Use
`get_registry()` or `Registry()` without a candidate or legacy root.

A complete example is:

```python
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from haloemu import get_registry

reg = get_registry()
art = reg.load("hmf", "LCDM", 0.25)
if (art.meta.get("default_cleaning") != "strict"
        or art.meta.get("default_route") != "strict"):
    raise RuntimeError("Expected the current strict HMF; check the installation and registry root")
theta = [0.31, 0.677, 0.967, 0.83]
n = reg.predict("hmf", "LCDM", 0.25, theta)                  # (1, 23)
n_mass = reg.predict_mass("hmf", "LCDM", 0.25, theta, [13.0, 14.0])
recovered_mass = art.mass_from_abundance(theta, n_mass)
n_high = reg.predict_mass("hmf", "LCDM", 0.25, theta, [15.0], extrapolate=True)
n_low = reg.predict_mass("hmf", "LCDM", 0.25, theta, [11.0, 12.0], extrapolate="low")   # extrapolation
```

The same calls accept `"fRn1"` with a fifth parameter `logf_R0`. Named
cosmology mappings use `art.theta_keys`; the fourth parameter is **S_8**,
not sigma_8. The emulators enforce their recorded theta bounds. If the
metadata check fails, inspect `haloemu.__file__` and the registry root, use
the updated package, and restart processes holding cached model objects.
At z=0.25 `type(art).__name__` is `HMFRatioRouter`.

| Redshift | Output for one cosmology | Trained log10 mass thresholds |
|---|---|---|
| 0.00 | `(1, 25)` | 12.5–14.9 |
| 0.25 | `(1, 23)` | 12.5–14.7 |

Both gravities use the same mass grid at each redshift. Query `art.coord`
for its exact thresholds. Masses use log10(M/[Msun/h]); density is in
(h/Mpc)^3. The historical name `n_gt_M` denotes the cumulative histogram
at or above each left edge, bounded above by inclusive log10 mass **15.5**.
From z = 0.25 to 1.00 the mass function is served at [any redshift](#any-redshift-from-025-to-100);
between 0 and 0.25 it is not.

## Mass range

- Between trained thresholds: monotonic interpolation of ln n in log10 M;
  `mass_from_abundance` inverts the same curve.
- Outside the trained thresholds the default raises.
- z=0.25 only: with `extrapolate=True`, `predict_mass` and
  `mass_from_abundance` continue the prediction above the highest trained
  threshold up to log10 M = 15.3: the ratio to the formula is held at its
  last trained value; for fRn1 (since 2026-10-03) the ratio to LCDM is
  continued by its Gaussian process in the mass coordinate, times the
  screening reference, floored at one, and n_fR is the LCDM continuation
  times that ratio. At the 100-box fiducials the continuation of the
  seed-corrected emulators is 1.8 (LCDM), 1.3 (F5) and 2.0 per cent (F6)
  rms over 14.8-15.3 (the earlier figures: 1–4 per cent high for LCDM and
  F6, F5 within 1.6 per cent through a cancellation). The slope of ln n jumps by a few per cent of itself at
  10^14.7 (the ratio to the formula is held, its slope dropped).
- **Low-mass extrapolation, LCDM only, z=0 and z=0.25 (2026-12-17).** With
  `extrapolate="low"`, `predict_mass` and `mass_from_abundance` also serve
  log10 M = 11 to 12.5. dn/dM returns smoothly from the emulator to the
  Tinker et al. (2008) formula, dn/dM = q^(M/10^12.5) (dn/dM)_T08 with q the
  emulator over the formula at 10^12.5, and n(>=M) follows by adding up
  haloes: continuous in value and slope at 12.5, no fitted number.
  `extrapolate="both"` gives the two sides together (z=0.25 only); `"high"`
  is the same as `True`, which still refuses masses below 12.5. No
  measurement of this suite tests the extrapolation; take it as uncertain by
  about 10 per cent. The lower limit is that of the calibration of the
  formula.
- For fRn1 no abundance is served below log10 M = 12.5.
- fRn1, z=0.25: the ratio to LCDM alone is available at arbitrary masses,
  `art.ratio_to_lcdm_mass(theta, log10M)`. With `extrapolate=True` it is
  continued by the process above 14.7 (to 15.3) and continued below
  12.5 down to log10 M = 11 with the Li & Hu (2011) form (the screening
  reference of the emulator). The low-mass part is an extrapolation that
  no measurement tests; see the [ratio guide](../hmf-ratio-release.md).

## Any redshift from 0.25 to 1.00

```python
n = reg.predict_mass("hmf", "LCDM", 0.6, theta, [12.5, 13.0, 14.0])
n = reg.predict_mass("hmf", "fRn1", 0.6, theta5, [11.0, 13.0, 15.0], extrapolate="both")
art = reg.load("hmf", "fRn1", 0.6)          # coord: 18 thresholds, 12.5-14.2
art.mass_from_abundance(theta5, [1.0e-4]); art.ratio_to_lcdm_mass(theta5, [13.0])
```

- `z` is the true redshift: 0.5 means z = 0.5. Within 0.005 of 0.25 the
  released z=0.25 emulator answers, with its own numbers and limits (its data
  are at z = 0.2538).
- Emulators with the recipe of z=0.25 were trained at z = 0.5054, 0.7482 and
  0.9990 (`hmf_node`, labels 0.50, 0.75, 1.00) on halocat's seed-corrected
  counts of models 1-64 and 69-72. At fixed mass, n over the Tinker et al.
  (2008) formula, relative to the same ratio of the LCDM fiducial run, is
  interpolated in the scale factor with the cubic through the four trained
  redshifts; the formula and the fiducial run are then put back. No fitted
  number. At a trained redshift the result is the emulator itself.
- Masses: 10^12.5-10^14.2. `extrapolate="high"` (or `True`) reaches 10^15.3 and
  `"low"` 10^11, `"both"` the two, for both gravities, with the rules of z=0.25
  applied at each trained redshift. (At z=0.25 itself the fRn1 abundance is
  not served below 12.5.)
- No variance is served.

Emulator against the fiducial runs (boxes 6-100), per cent rms below / from
10^14, up to 10^14.2; the tested snapshot of the LCDM run left out:

| z | LCDM | F5 | F6 |
|---|---:|---:|---:|
| 0.398 | 0.18 / 0.66 | 0.68 / 0.60 | 0.21 / 0.59 |
| 0.483 | 0.15 / 0.32 | 0.22 / 0.36 | 0.16 / 0.27 |
| 0.604 | 0.14 / 0.05 | 0.27 / 0.21 | 0.14 / 0.03 |
| 0.883 | 0.14 / 0.17 | 0.26 / 0.17 | 0.13 / 0.15 |

Limits: below 10^12.5 nothing tests the extrapolation; between the trained
redshifts f(R) is tested at F5 and F6 only. The high-mass extrapolation is too
high above 10^14.7 from about z = 0.75 upward. Emulator over the LCDM fiducial run
minus one, per cent (error of the run); F5 and F6 are similar:

| z | 10^14.7 | 10^14.8 | 10^14.9 | 10^15.0 |
|---|---:|---:|---:|---:|
| 0.604 | +0.1 (0.9) | +1.0 (1.6) | +0.4 (2.8) | -0.1 (4.9) |
| 0.748 | -0.6 (1.5) | +2.5 (2.6) | +2.7 (4.5) | +19.6 (8.9) |
| 0.883 | +0.0 (2.4) | +11.1 (4.3) | +25.2 (7.4) | - |
| 0.999 | +11.8 (3.8) | +15.1 (6.8) | +28.7 (13.1) | - |

The snapshots share their haloes, so this is one deviation of two to three errors.

Across z = 0.255, where the released z=0.25 emulator hands over, n changes by
0.2 to 0.6 per cent at 10^12.5-10^14.2 and by up to 1 to 2 per cent at 10^15.3: that emulator answers with its data of z = 0.2538 for every redshift up to
there, and from there on the true redshift counts. Record: `analysis/new_redshifts_20261217_v1/README.md`.

## Accuracy

Each design cosmology held out in turn, everything refitted; fractional rms
of n(>=M) over the 56 interior cosmologies (holding out one of the eight
boundary models is an extrapolation):

| Emulator | M < 10^14.2 | M >= 10^14.2 | all thresholds | 8 boundary models |
|---|---:|---:|---:|---:|
| LCDM, z=0.25 (ratio, seed-corrected counts, 2026-10-24) | 0.135% | 0.908% | 0.478% | 0.90% |
| fRn1, z=0.25 (ratio, mass in units of the screening mass, seed-corrected counts) | 0.200% | 1.014% | 0.546% | 1.14% |
| LCDM, z=0 (direct fit) | 0.233% | 1.351% | 0.788% | 1.49% |
| fRn1, z=0 (direct fit) | 0.490% | 2.146% | 1.280% | 2.07% |

Below 10^14.2 the error of the five-box training data is 0.15–0.19 per
cent; above it the five-box noise sets the held-out error. A held-out test
compares corrected data with corrected data and cannot see the correction
itself. At the fiducial cosmologies (not training points; the 95 boxes
6-100 at z=0.25, independent of the design seeds; the F5 and F6 boxes 6-100
share the seeds of LCDM 6-100, the reference of the correction, so they
cannot show its own error, `sigma_common`), rms residual in per cent:

| suite | all trained thresholds | below 10^14.2 | from 10^14.2 | continuation 14.8-15.3 |
|---|---:|---:|---:|---:|
| LCDM | 0.218 | 0.102 | 0.391 | 1.77 |
| F5 | 0.200 | 0.123 | 0.332 | 1.28 |
| F6 | 0.223 | 0.127 | 0.380 | 1.96 |

These rows depend on boxes 6-100 through the correction (its numerator).
The cumulative n(>M) improves, but the differential mass function carries
steps (review of 2026-11-01, finding F5; decisions D1.8 and D1.10 kept the
correction as it is):

| differential mass function, boxes 6-100 | LCDM | F5 | F6 |
|---|---:|---:|---:|
| rms over the trained bins, released emulator | 0.39 | 0.38 | 0.45 |
| rms over the trained bins, retrained | 0.45 | 0.51 | 0.49 |
| bin 10^14.2-14.3, retrained, per cent high | 0.585 | 0.889 | 0.548 |

Below 10^14.2 the change from the released emulator is, bin by bin, the
imprint of the record's edge-by-edge correction (correlation 0.99, slope
1.0); new bins beyond 3 times their error appear at 10^13.1, 13.3, 13.5 and
13.8 (LCDM). In the bin 10^14.2-14.3 (3-6 times its error) the switch to the
smooth part of the correction accounts for +0.27 of the +0.585 per cent of
LCDM; the rest is the same imprint. The cleaning rule itself is an
adopted decision. No absolute accuracy
requirement was set. `return_var=True` and `predict_cov` give the Gaussian
process variance (at z=0.25 of the ratio, scaled by the formula); this is
not a calibrated total error, and for fRn1 it omits the LCDM emulator error.

## Earlier emulators

**z=0.25.** The cleaned direct fit of 2026-09-09 and the historical raw
emulator were removed from the `hmf` calls on 2026-10-01 (user's
instruction). `route="direct"`, `cleaning="raw"`, `route="legacy"` and
`route="extrap"` raise. There is no replay of the earlier mass functions
through `predict`, `predict_mass`, `predict_cov` or `mass_from_abundance`.

**z=0.** Unchanged. The raw emulator remains reachable for historical
replay:

```python
raw = reg.predict("hmf", "LCDM", 0.0, theta, cleaning="raw", route="legacy")
raw_tail = reg.predict_mass("hmf", "LCDM", 0.0, theta, [15.0],
                            cleaning="raw", route="extrap")
```

Raw fine/extrapolation routes retain their historical 16.5 histogram
ceiling; arbitrary-mass `raw-extrap` serving is restricted to [11, 16].
Exact fits remain archived; `cleaning="exact"` is rejected. A bare
`route="legacy"` or `route="extrap"` also raises. Do not use raw replay
to bypass a mass-range error of the default.

## What other emulators use

One released recipe at z=0.25 was trained with a removed mass function and
still reads it as a stored input, so its numbers did not change on
2026-10-01:

| Recipe | Stored input | Recorded as |
|---|---|---|
| `b_diff` | historical raw emulator | `component="historical_raw"` |

Until 2026-11-12 the old xi_hh chain (`b_nbar`, `xi_hh`, `xi_hh_nbar`, the
exclusion emulators), `b_nbar_k0` and the velocity recipe `vel_binned` read
the current mass function or one of the two stored copies; they were
removed that day (git tag `v0.2.0`). The cleaned direct fit of 2026-09-09
stays stored in the files without a reader.

The copies live inside the z=0.25 HMF files and are handed out only by
their recorded checksums through `reg.load_dependency(consumer, "hmf",
gravity, z)`; the result or metadata field `hmf_dependency` names the
choice. Moving `b_diff` to the ratio emulator is a separate
decision that needs its own validation (the raw emulator differs from the
ratio emulator by 0.3–1.8 per cent on the trained thresholds and covers
masses the ratio emulator does not serve). The abundance helper `nbar_from_hmf_artifact` stays within the
trained thresholds.

Ordinary `train hmf` refuses to overwrite these emulator files. The build
code is `haloemu.campaigns.hmf_ratio_release`; it is separate from loading
a model. The 2026-09-03 extrapolation promotion and 2026-09-04 rollback are
historical raw-model decisions, retained in `DOCUMENTATION.md`.
