# Halo bias — `b_cum`, `b_diff`

## `b_cum` — cumulative effective bias *b*(>*M*)

Linear bias of a sample selected above a mass threshold.

```python
b = reg.predict("b_cum", "LCDM", 0.25, [0.31, 0.677, 0.967, 0.83])   # (1, 30)
# fRn1 returns (1, 31)

art = reg.load("b_cum", "LCDM", 0.25)
b_at = art.predict_mass([0.31, 0.677, 0.967, 0.83],
                        np.array([13.2, 14.3]))   # arbitrary masses; LCDM tail above 14
```

- **Output**: `(1, 30)` for ΛCDM, `(1, 31)` for *f(R)*.
- **Coordinate**: log₁₀*M* thresholds (`art.coord` / `art.thresholds`).
- **Representation**: peak-height *b*(ν) polynomial baseline + residual GP.
  LCDM has a guarded empirical high-mass continuation in a **Tinker-2010**
  basis (shape frozen, normalisation anchored) above log₁₀*M* = 14.
- **f(R)**: a **direct 5-parameter** peak-height GP (the seed-paired boost was
  tested and is worse — `fRn1_bD_boost_evidence.py`). Its public reach ends
  at the trained edge: no screened high-mass continuation is assumed.

Accuracy: interior-LOO 0.39 % (ΛCDM), 0.62 % (f(R)). Both train on the
64-model design plus the five signal-weighted supplemental pairs
(imodel 68–72); the f(R) emulator additionally trains on the measured
b(>M) of the two fiducial realisations (F5n1 + F6n1, 57 boxes each — the
2026-07 ξ_hh campaign found the design alone cannot constrain the b
mass-slope that the narrow-bin ξ_hh conversion amplifies ×2–6, so the
fiducials are **calibration points**, not held-out tests, for this
emulator). The amplified statistic is recorded in the manifest
(`interior_loo_binb_*`).

## `b_diff` — differential bias *b*(*M*) (derived)

A **derived** property: the cumulative→differential inversion of `b_cum` via the
number-weighted-mean identity, with a Monte-Carlo replay covariance.

The HMF ingredient is explicitly pinned to the preserved historical raw
component (`res["hmf_dependency"]`), including its original high-mass tail.
Direct HMF predictions remain strict. For fRn1 use `logM_hi=14.0`; the
pre-existing cumulative-bias cap still applies to that gravity.

```python
res = reg.predict("b_diff", "LCDM", 0.25, [0.31, 0.677, 0.967, 0.83])
res["x_grid"], res["b_diff"], res["b_err"], res["cov"]
res["checks"]          # b_le_bcum, monotonic, boundary_ok
res.get("r_ab_ok")     # validity guard (if r_ab is available)
```

- It resolves `b_cum` (and optionally `r_ab`) through the registry and runs the
  inversion recipe; there is nothing to train.
- The inversion needs *n̄*(>*M*), which comes from the **in-suite `hmf`
  emulator** (resolved through the registry) — a swap, accepted after testing, off the former
  external freyja dependency, so `b_diff` predicts with no non-PyPI packages.
  freyja remains only as an optional cross-check.
- A built-in `r_ab` validity guard flags where the differential bias is
  trustworthy.

Write the result to disk via the CLI:

```bash
python -m haloemu.cli predict b_diff \
    --theta 0.31,0.677,0.967,0.83 --out b_diff.hdf5
```

## Redshift

Both registered at **z = 0.25** only.

## Shared seeds

`b_cum` (and so `b_diff`) is trained on the raw five-box means of the
training cosmologies, which share five initial-condition seeds; it was not
retrained on seed-corrected data and carries no correction. The
density-threshold bias `b_nbar` (since 2026-11-12 the plain label of
`b_nbar_pt`, see [PT-backbone threshold emulators](pt-backbone.md)) is trained on
seed-corrected data (halocat's release v3.1); the density-threshold bias that
carried the label before, and `b_nbar_k0`, were removed on 2026-11-12. See
`FROZEN_SEED_CORRECTION.md` at the repository root.

## Legacy shims

The standalone `emulator_b_eff` (b(>M) GP) and `b_diff` packages predate the
registry and remain importable for backward compatibility; new work should use
the registry keys `b_cum` / `b_diff`.
