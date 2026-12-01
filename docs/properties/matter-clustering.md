# Matter clustering — `pk_mm`, `xi_mm`

The matter power spectrum and correlation function.

```python
pk = reg.predict("pk_mm", "LCDM", 0.25, [0.31, 0.677, 0.967, 0.83])   # (1, 147)
xi = reg.predict("xi_mm", "LCDM", 0.25, [0.31, 0.677, 0.967, 0.83])   # (1, 113) SIGNED
```

| Key | Output | Coordinate | Units |
|---|---|---|---|
| `pk_mm` | `(1, 147)` | *k* in *h*/Mpc | (Mpc/*h*)³ |
| `xi_mm` | `(1, 113)` | *r* in Mpc/*h* | dimensionless, **signed** |

The `xi_mm` support is *r* ∈ [2.04, 124.8] Mpc/*h*.

## Representation

- `pk_mm` = emulated **boost over EH98 linear theory**. At z = 0.00 the
  **low-*k* limb is anchored to *P*_lin** below *k* = 0.03 *h*/Mpc (blended to
  fully emulated by 0.1). At z = 0.25 the anchor was removed on 2026-10-26:
  the emulator is trained on seed-corrected data and the free fit is better
  below *k* = 0.1 against the independent fiducial boxes.
- `xi_mm` = EH98 ξ_lin + emulated **Δξ** (signed; crosses zero near the BAO).

See [Representations](../concepts/representations.md).

## Training set (z = 0.25)

Since 2026-10-26 (the seed-corrected retrain, accepted as `d006231`):

| emulator | training rows | fiducial row |
|---|---|---|
| `pk_mm` LCDM | models 1–64 and 69–72, boxes 1 to 5 corrected by halocat's release v2 (Zel'dovich control below *k* = 1 *h*/Mpc; model 68 has no control term) | the record's applied reference (`extras/q_ref_cv`, from boxes 6–100) |
| `xi_mm` LCDM | the transforms of the same corrected spectra | the transform of the mean applied spectrum |
| `pk_mm`, `xi_mm` f(R) boosts | the raw seed-paired ratio (P) and difference (ξ) of models 1–64 and 68–72, composed on the corrected LCDM base | none |

No correction is applied at prediction time; `seed_debias` changes nothing.
The supplement runs print their wavenumbers with one digit fewer, so the
P(k) loader (`pk_mm.assemble_pk`) places them on the design grid
(differences up to 4e-6 relative). z = 0 has no supplement and no
corrected data and is unchanged (1–64, the anchor, the `xi_mm` block).
Record: `analysis/seedcorr_matter_release_20261026_v1/`.

## Accuracy (z = 0.25)

Held-out (leave-one-cosmology-out on the interior design cosmologies,
against the corrected data) and fiducial residuals of the seed-corrected
emulators, rms in per cent; ξ always as the transform of a mean spectrum.
Full tables: the record's `acceptance.md`.

| emulator | held-out | fiducial (raw suites) |
|---|---|---|
| `pk_mm` ΛCDM, k = 0.1–6 h/Mpc | 0.41 | 0.22 (boxes 6–100) |
| `pk_mm` f(R), composed, k = 0.1–6 | 0.35 | F5 0.23, F6 0.20 (boxes 1–100) |
| `xi_mm` ΛCDM, masked | 0.54 | in sample (fiducial row); split-half 0.19 at 30–60 Mpc/h, BAO χ 1.26 |
| `xi_mm` f(R), composed, 30–60 / below 30 | 0.39 / 1.86 | F5 0.19, F6 0.24 at 30–60 Mpc/h (boxes 1–100; 0.32 / 0.34 against boxes 6–100); BAO χ 1.60 / 1.75 (boxes 1–100; 1.40 / 1.55 against 6–100) |

The earlier release (2026-10-03) had 0.44 / 0.37 held out and 0.39 / 0.39 /
0.35 at the fiducials for `pk_mm`, and 1.06 / 1.09 for `xi_mm` at 30–60
Mpc/h on the same truth (the 0.15 / 0.12 quoted for it then scored the mean
of per-box transforms, which is 1.35 per cent of ξ lower there).

Rows that got worse in the retrain, every family (review of 2026-11-01; per
cent rms unless stated; mass bins: mean residual of ξ at the fiducial
cosmology, every cell that moved away from zero by 0.6 points or more):

| row | released | retrained |
|---|---|---|
| `xi_mm` composed F5, 2–5 / 5–10 Mpc/h, boxes 1–100 | 0.17 / 0.29 | 0.19 / 0.41 |
| halo chain, all pairs, 2–10 Mpc/h, ΛCDM / F5 / F6 | 2.55 / 2.95 / 2.64 | 2.87 / 3.41 / 2.86 |
| halo chain, dense pairs, 2–10 Mpc/h, F5 | 0.38 | 0.44 |
| mass bin [13.6,13.7] auto, ΛCDM, 30–40.5 Mpc/h | +0.4 | +4.5 |
| mass bins [13.2,13.3] × [13.6,13.7], ΛCDM, 30–40.5 Mpc/h | +0.4 | +1.4 |
| mass bin [12.8,12.9] auto, F5, 2–10 / 10–30 Mpc/h | −3.3 / −3.2 | −3.9 / −3.8 |
| mass bin [13.2,13.3] auto, F5, 10–30 Mpc/h | +0.9 | +2.4 |
| mass bins [12.8,12.9] × [13.6,13.7], F5, 10–30 Mpc/h | −2.1 | −2.8 |
| mass bins [13.2,13.3] × [13.6,13.7], F5, 10–30 Mpc/h | +0.5 | +1.8 |
| differential mass function, boxes 6–100, rms over the trained bins, ΛCDM / F5 / F6 | 0.39 / 0.38 / 0.45 | 0.45 / 0.51 / 0.49 |
| HOD central–central pairs, 0.5–2 Mpc/h, mean, ΛCDM / F5 | +5.50 / +9.67 | +5.59 / +10.20 |

The composed F5 ξ: the boost is the released one bit for bit and the ΛCDM
base moved, which removed a partial cancellation. The causes of the other
rows are in `DOCUMENTATION.md` §7 (note of 2026-10-26), §8j and §6.

A PCA of the ratio R = P/P_lin itself was tested against the released PCA of
ln R and is worse at every component count (0.70 vs 0.44 per cent at K = 8),
because R spans 2.6–12 at k = 1 h/Mpc across the design.

!!! warning "ξ near the BAO zero crossing"
    Fractional errors are meaningless where |ξ| < 0.01. The suite masks that
    region and reports χ vs the across-box SEM instead. Don't divide by ξ there.

## Redshift

Registered at **z = 0.25 and z = 0.00** for both gravities.

## f(R)

Both are `MGBoostEmulator` emulators composed with the checksum-fixed ΛCDM base —
multiplicative ratio for `pk_mm`, additive Δξ for `xi_mm`.

## Shared-seed offset

At z = 0.25 both emulators are trained on data corrected for the five shared
seeds: compare them with the fiducial boxes 6–100, never with boxes 1–5
alone. The correction's own error (`sigma_common`, 0.011–0.093 per cent of
P and 0.017–0.752 per cent of ξ on the corrected bins) is not in the served
variance, and no F5 or F6 comparison can see it: their boxes 6–100 share the
seeds of ΛCDM 6–100, the reference of the correction. At z = 0.00 `pk_mm` keeps its low-*k* anchor and `xi_mm` its
prediction-time block (pass `seed_debias=False` against boxes that share the
design seeds). See `FROZEN_SEED_CORRECTION.md` at the repository root
and [Caveats](../guides/caveats.md).

## Evidence scripts

`pk_xi_validation.py` (the Phase-2 `[pk-gate]`/`[xi-gate]` log tags),
`fRn1_fiducial_oos.py`, `k_sweep.py`, `ablation_sweep.py`.
