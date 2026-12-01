# Environment-quartile bias ratios — `env_bias_ratio`

The linear bias of the haloes in one environment quartile, relative to the
bias of all haloes of the same mass bin:

rho_q(M) = b_q(M) / b_allenv(M), q = E1 (emptiest quarter) … E4 (densest quarter).

Environment is the count of tracer haloes (fixed number density
8 x 10^-4 (h/Mpc)^3) inside a 10 Mpc/h sphere, ranked in 0.1-dex mass cells;
the bias is the 30-60 Mpc/h correlation bias (ratio of sums), z = 0.25.
Released 2026-10-07 for LCDM and f(R) (fRn1).

```python
rho = reg.predict("env_bias_ratio", "LCDM", 0.25, [0.31, 0.677, 0.967, 0.83])      # (1, 44)
rho_fr = reg.predict("env_bias_ratio", "fRn1", 0.25, [0.31, 0.677, 0.967, 0.83, -5.0])

art = reg.load("env_bias_ratio", "LCDM", 0.25)
mean, var = art.predict([0.31, 0.677, 0.967, 0.83], return_var=True)   # var includes the shared-phase term
latent = art.predict([0.31, 0.677, 0.967, 0.83], return_var=True, shared_phase=False)[1]
cov = art.predict_cov([0.31, 0.677, 0.967, 0.83])                       # (1, 44, 44)
```

- **Output**: `(1, 44)`, index `4 * mass_bin + quartile` with quartile 0-3 =
  E1-E4; mass bins 0-9 are 0.2-dex bins from log10 M = 12.5 to 14.5 and
  bin 10 is [14.5, 15.5) (`haloemu.properties.env_bias.data.MASS_EDGES`).
  The mean over the four quartiles of every bin is exactly 1.
- **Validated**: mass bins 0-6 only (log10 M below 13.9). Bins 7-10 are
  served but noise-limited; they were reported, never judged.
- **Representation**: one weighted PCA per mass bin (three modes at most)
  with a squared-exponential Gaussian process per mode over the
  standardised cosmology; the export's joint within-cosmology covariance
  enters the fit; predictions are projected onto the sum rule.
- **f(R)**: rho^fR(theta5) = rho^LCDM(theta4) + Delta(theta5). The LCDM part
  is an embedded copy of the released LCDM emulator (its checksum is recorded
  in the manifest); Delta is a
  Gaussian process over (Omega_m, h, n_s, S_8, log10|f_R0|) trained on the
  per-design difference of the two gravities, formed box by box because both
  gravities share their five initial phases per box index (the paired error
  is about 0.6 of the unpaired one).
- **Errors**: absolute in ratio units, never fractional (rho_E1 crosses zero
  near log10 M = 13.4). For f(R) the predicted variance also carries an
  inflation of the difference part by its own leave-one-out excess (0.017,
  0.011, 0.011, 0.019 for E1 to E4; see the revision below). The predicted
  variance includes a shared-phase term:
  all 68 training cosmologies share five initial phases, so the emulator
  reproduces their five-phase mean, which sits about 0.012 (LCDM) or 0.013
  (f(R)) from the many-phase mean. Pass `shared_phase=False` only when
  comparing with simulations that share those phases (design boxes 1-5).

## Accuracy

Leave-one-cosmology-out over the 68 designs (1-64 and 69-72), validated
bins, acceptance specification v4
(`haloemu/properties/env_bias_acceptance_v4.json`):

| Quantity | LCDM | f(R) (composed) |
|---|---|---|
| pooled rms z (1904 cells, each design with its own error) | 0.94 | 1.01 |
| excess error over the measurement noise, E1 / E2 / E3 / E4 | 0.000 / 0.000 / 0.000 / 0.000 | 0.017 / 0.000 / 0.005 / 0.011 |
| shared-phase term, rms over the validated cells | 0.012 | 0.013 |

Against independent realisations (anchor boxes that share no phase with the
design; rms residual in ratio units over the 28 validated cells):

| Anchor | rms residual | rms z | Verdict |
|---|---:|---:|---|
| LCDM fiducial, boxes 6-100 | 0.015 | 1.31 | would pass; **recheck, not evidence** (read before the term existed) |
| F6 (log10 abs f_R0 = -6), boxes 1 and 6-100 | 0.016 | 1.08 | pass |
| F5 (log10 abs f_R0 = -5), boxes 1 and 6-100 | 0.022 | 1.44 | **fail**, released by user decision |

## The F5 miss

At F5 the prediction misses mass bin 4 (log10 M 13.3-13.5) in a pattern of
its own: E1 +0.033, E2 +0.031, E3 -0.001, E4 -0.063 (4.1 sigma). The f(R)
effect on the bias ratios has its structure in mass there for field
strengths near F5, and the difference emulator carries an error of a few
hundredths in that bin. The E4 rms residual over the validated bins is
0.032 against the 0.03 the specification asked for; the other six bins give
0.023. The difference part alone misses 0.03 to 0.05 in E1 and E4 of mass
bins 2, 4 and 6 at F5, not only bin 4. The user released the emulator with
this stated in its support notes (`art.meta["support_notes"]`).

## Review and revision (2026-10-07)

A review by a session that took no part in the work
(`analysis/env_bias_review_20261007_v1/REVIEW.md`) found the served numbers
and records reproducible to the last bit, no wrong prediction, and gaps in
the error budget and the texts. The release was revised the same day without
changing any mean prediction:

| What changed | Why |
|---|---|
| the f(R) difference part's variance is inflated by its own leave-one-out excess over the paired noise, per quartile (design rows only) | its quoted error was low by a factor 2.8 at F5 and 1.6 at F6 against the phase-paired measurement |
| the LCDM release block names its independent check a recheck, not a pass | the boxes had been read under v3 before the shared-phase term existed |
| the support notes state the cells without cosmology information, the inherited error of the mass-only bias, the bin 4 E2 offset, the weak-field end and the dependence of the passes on the v4 rules | qualifications the user needs |
| the metadata is slimmed to provenance and verdicts and its checksum is recorded | the first files carried duplicated provenance and the anchors' measurements |

What a user should also know: the F6 pass and the LCDM recheck hold under
the v4 rules (shared-phase term in the variance, accuracy per quartile);
under the per-cell bound of v3, and without the term, they would not. The
development checks have no power below about 0.02 to 0.03 per cell, so the
excess error of zero quoted above is an absence of power, not a demonstrated
accuracy. Near the fiducial, rho_E2 of mass bin 4 is served about 0.03 high
against all three anchors. Cells where the leave-one-out error is not below
the design spread (E3 of bins 5 and 6; E2 and E3 of bins 7 to 10) are served
near the mean over the training cosmologies. As log10 abs f_R0 goes to -7
the f(R) prediction does not return exactly to the LCDM emulator (0.012 rms
at the fiducial, up to 0.07 at the high-Omega_m corner). The mass-only bias
that turns rho_q into b(M, E) is itself 0.2 to 0.8 per cent off at the LCDM
fiducial and up to 1.6 per cent at F5 and F6 in 0.2-dex bins.

## Records

Campaign folder `analysis/env_bias_ratio_20261005_v1/` (specification
history v2 to v4, development and independent records, release folder
`release_20261007/`); campaign page
`env-bias-strict-retrain-20261005.md` (development records, not in this repository);
measurements and their contract in halocat
(`docs/guide/environment-assembly-bias.md`, strict campaign of 2026-10-02).
