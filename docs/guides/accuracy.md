# Accuracy & acceptance tests

## Headline accuracy (z = 0.25)

| Property | ΛCDM | f(R) |
|---|---|---|
| `hmf` (strict, historical-56 subset) | grouped LOO RMS 0.511822 % | grouped LOO RMS 0.942675 % |
| `pk_mm` | held-out 0.44 % (k = 0.1–6), fiducial 0.39 % | composed boost held-out 0.37 %, fiducial 0.35–0.39 % |
| `xi_mm` | held-out masked RMS 0.74 %, 30–60 Mpc/h 0.62 %, BAO χ_rms 0.40 | composed boost 30–60 Mpc/h 0.60 %, below 30 Mpc/h 1.87 % |
| `xi_hh_nbar` (= `xi_hh_nbar_pt`), median pair at the fiducials (the best case) at 2–10 / 10–30 / 30–50 Mpc/*h* | 0.34 / 0.29 / 0.65 % | F5 1.01 / 0.40 / 0.76 %, F6 0.72 / 0.54 / 0.76 % (thr-v2.3 + smallscale-v8) |
| `b_cum` | interior LOO 0.39 % | interior LOO 0.85 % (direct 5-param GP) |

For the strict HMF at z=0.25 (ratio emulators, 2026-10-01), held-out RMS
over the 56 interior design cosmologies is 0.481% (LCDM) and 0.559% (fRn1,
emulator of 2026-10-02 with the screening reference and the mass in units
of the screening mass); below 10^14.2 Msun/h it is 0.13% (LCDM) and 0.21%
(fRn1). Holding out one of the eight boundary models is an extrapolation:
0.90% (LCDM), 1.13% (fRn1).
The direct fit they replaced had 0.767230% (LCDM) and 1.176020% (fRn1) over
all 64 models. At z=0 the strict HMF is still the direct fit of 2026-09-09:
all-64 LOO RMS 0.905847% (LCDM) and 1.402605% (fRn1).
Strict holdouts exclude the cosmology from every coupled model/preprocessing
component, while sharing the design phase construction. No independent-seed
or production physical-purity claim follows. Adoption is user-directed;
absolute budgets remain unspecified. Non-HMF accuracy rows retain their
prior scope and do not establish consistency with strict HMFs. See the
[HMF validation record](../hmf-clean-retrain.md) and
[tail errors, fiducial pulls and variance calibration](../properties/hmf.md).

The bias and, since 2026-10-03, the matter emulators `pk_mm`/`xi_mm` (both
gravities, z = 0.25) train on the 64-model design **plus five signal-weighted
supplemental pairs** (imodel 68–72); each artifact records its exact training
set in `meta["imodels"]`/`meta["train_supplement"]`. New training at z = 0.25
uses this set.

Live per-emulator numbers: `reg.entry(prop, gravity, z)["accuracy"]` or
[Registered emulators](../reference/artifacts.md). Every number with its
derivation is in `DOCUMENTATION.md`; the f(R) paper draft
the f(R) paper draft in its own repository (`<data>/haloemu-fR-paper/`) gives the published-form account.

## How accuracy is measured

- **Interior corner-excluded LOO** — leave-one-out over the design with the hull
  corners excluded (radius mode), so the metric reflects interpolation, not
  extrapolation to the design edges.
- **Fiducial OOS** — predicting the 100-box independent-seed fiducials (F5n1,
  F6n1; DESI-GR for ΛCDM). These are *sharp*: not limited by the 5-box sampling
  noise floor that flatters interior LOO.
- **Fractional vs χ** — fractional RMS where the quantity is sign-definite;
  χ = residual / SEM where it crosses zero (ξ near the BAO). χ < 1 means at or below the simulation noise floor.

## What the audit established (2026-06-16)

The HMF scores in this historical audit describe the preserved raw models.

A suite-wide kernel × mean × n_components × n_restarts ablation, judged on the
independent-seed fiducials, confirmed `expsquared` / `constant` is optimal
everywhere and most emulators sit at the noise floor. It released three
improvements and proved the rest already optimal:

- **ΛCDM `hmf`** `n_components` 3→4 — interior LOO 0.65 %→0.49 %.
- **f(R) `hmf`** `n_restarts` 3→10 — the "screened-tail weakness" was optimizer
  under-convergence, not design sampling: F6n1 fiducial χ 95→6.6, tail max
  27 %→0.67 %. Closed with zero new sims.
- A jitter floor (`jitter_floor_frac = 0.05`) for the f(R) small-*r* ξ_hh
  departure emulator (that emulator was removed on 2026-11-12).

`n_restarts = 10` is now the suite-wide default as convergence insurance.

## Rejected routes (recorded; do not re-implement)

- A seed-paired boost for f(R) `b_cum` (worse at the fiducial) — it stays direct.
- r-space / Hankel-hybrid anchoring of `xi_mm` on large scales (degrades the BAO).
- A linear mean for the f(R) `hmf` boost (trades F5n1 for F6n1; restarts is the
  real fix).
- `matern` kernel for any trained emulator (worse-to-catastrophic on these smooth
  targets). Note of 2026-12-06: the Matern kernels of those comparisons were built on the sum-of-absolute-differences distance, which is not a valid covariance in several dimensions; on the ordinary distance (the form since 2026-12-06) a Matern-5/2 kernel is about as good as `expsquared` and no better: `analysis/gp_kernel_distance_check_20261206_v1`.

## Open items

- **Shared-seed offset** (both gravities): removed on the data side for the
  retrained z = 0.25 emulators and the PT threshold emulators (compare them
  with fiducial boxes 6-100) and by a prediction-time block for z = 0.00
  `xi_mm`. See [Caveats](caveats.md).
- **Far from the fiducial** the PT threshold emulators keep each cosmology's
  own seed pattern (about 1–1.2 per cent for pairs with one dense level and
  2–4.5 per cent for two sparse levels at 2–10 Mpc/*h*), and no simulation
  can test it ([PT-backbone page](../properties/pt-backbone.md)).
- **Other limits of the default ξ_hh**: below 2.03 Mpc/*h* it is one value per measurement bin; samples sparser than
  the trained edge come from a mass extrapolation validated at *r* ≥ 5 Mpc/*h* only; the 28 levels are ordered densest
  first under `lg_nbar`.
- ξ_hh in mass bins (`xi_hh_massbin`, since 2026-11-13) is the threshold-to-bin conversion of `xi_hh_nbar_pt`. Measured at
  the three fiducials only (0.1-dex bins, 2.03-50 Mpc/*h*, medians over bin pairs; single pairs 2-5 times worse): 0.5-2 per
  cent for two bins below about 10^13.6 *M*⊙/*h* (F5 1.4-3.6), 1-3 per cent for a bin below with a bin above, 2-7 per cent
  for two bins above it, 2-16 per cent off for the auto of the bin across lg *n* = −4.2
  ([details](../properties/pt-backbone.md#mass-bins-xi_hh_massbin)).
- The pairwise-velocity emulators removed on 2026-11-12 are not served (git tag `v0.2.0` has them). Since 2026-11-17 the
  density-threshold velocity moments are `vel_nbar_pt_m10`, `vel_nbar_pt_c20`, `vel_nbar_pt_c02`. Since 2026-11-23 they are
  on two radial grids, and the numbers are those of ptbackbone's test records
  ([details](../properties/pt-velocity.md#accuracy)):

    | emulator | radial shells | median pair at the 100-box fiducials, per cent | held out |
    |---|---|---|---|
    | m10 (velthr-m10-v6-grid59, since 2026-11-23; reviewed independently 2026-11-25), as served | 59 | 0.2-0.7 at 10-52 Mpc/*h* and 0.4-0.9 at 52-153 Mpc/*h*; 0.2-0.3 at 2.12-10 Mpc/*h*; 1.5-2.4 below 2.12 Mpc/*h* | 0.8-2.0 times the five-box error |
    | the same on the fiducials' own theory tables (not what a default call uses) | 59 | 0.2-0.6 at 10-153 Mpc/*h*; 0.25-0.32 at 2.12-10 Mpc/*h* | |
    | c20, c02 since 2026-11-27 (the second moments v3-grid59; ΛCDM fiducial, median cell by class, c20) | 59 | 0.09-0.68 at 10-130 Mpc/*h*; 0.24-6.6 at 2-10 Mpc/*h*; 0.79-4.4 at 0.5-2 Mpc/*h* | leave-one-out, c20: 0.37-1.7 per cent at 10-43 Mpc/*h* (ΛCDM), 0.52-2.3 (fRn1) |
    | c20, c02 of the kept v5 labels (`_mixed37`) | 37 | 0.1-0.4 at 10-130 Mpc/*h*; 0.5-1.4 at 2.12-10 Mpc/*h*; 21-40 below 2.12 Mpc/*h* (noisy means of the sparse pairs) | 0.5-1.7 times the five-box error |

    Samples of m10 sparser than lg *n* = −6.031 (served to −7.38) are checked at the three fiducials and accepted by the
    user 2026-11-23, not validated ([Caveats](caveats.md)).

    Beyond about 50 Mpc/*h* three more points apply to m10 (2026-11-24, corrected after the independent review of
    2026-11-25;
    [Caveats](caveats.md#m10-beyond-about-50-mpch-the-large-scale-correction-a-trend-with-omega_m-and-the-fiducials)).
    Its large-scale correction is on by default: it is a 1 to 1.5 sigma effect, uncertain by about 0.6 / 0.9 / 1.0-1.5
    per cent at 100 / 130 / 150 Mpc/*h*, and the fiducial scores beyond 52 Mpc/*h* with it are agreement inside the
    reference's own error, not a measured accuracy. At 80-130 Mpc/*h* the error against the training data follows Ω_m
    over the design: −2.7 to +2.6 per cent for all pairs, −4.0 to +4.3 for the sparsest quarter of the pairs and −0.6 to
    +0.8 for the densest quarter (ΛCDM); it is zero near Ω_m = 0.30, where the fiducials sit, so the fiducial numbers
    there are the best case of the design. And the fiducial simulations were started from a slightly different linear
    spectrum, so the emulator as served is 0.2-0.45 per cent weaker at the fiducials beyond 20 Mpc/*h* than on the
    fiducials' own theory tables: the table has both rows. In fRn1 the hold-out class means at 10-52 Mpc/*h* (1.8-2.0)
    hide the densest class of pairs at 2.6-2.9 times the five-box error.
