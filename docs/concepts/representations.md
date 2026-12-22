# Representations

What you call `predict()` on is rarely the raw quantity — each emulator targets
the most learnable representation and reconstructs the physical quantity on the
way out. Knowing the representation explains the accuracy behaviour and the
caveats.

## ΛCDM

| Property | Emulated target | Reconstruction |
|---|---|---|
| `hmf` | z=0.25 (since 2026-10-01): ratio of the cleaned n(>=M) to the Tinker et al. (2008) formula, weighted PCA of the ratio + per-component GP. z=0: strict weighted log-PCA + per-component GP | z=0.25: ratio times the formula through `HMFRatioRouter`, bounded unless `extrapolate=True`. Any z from 0.25 to 1.00: ln of that ratio, relative to the LCDM fiducial run, interpolated in the scale factor between four trained redshifts (`HMFAtRedshift`). z=0: bounded strict density through `HMFStrictRouter` |
| `pk_mm` | boost over EH98 linear theory | low-*k* limb **anchored to *P*_lin** below *k* = 0.03 *h*/Mpc, blended to fully-emulated by 0.1 (both redshifts before the seed-corrected retrain; since 2026-10-26 at z = 0.00 only, see below) |
| `xi_mm` | EH98 ξ_lin + emulated Δξ | signed sum; ξ crosses zero near the BAO |
| `b_cum` | peak-height *b*(ν) polynomial + residual GP | LCDM-only empirical Tinker-basis continuation above log₁₀*M* = 14; modified gravity stops at its trained edge |
| `b_nbar_pt`, `xi_hh_nbar_pt` | the Eulerian bias of density-threshold samples as a ratio to a Tinker (2010) anchor; ξ_hh as an emulated small-scale factor on a one-loop LPT backbone | see [PT-backbone threshold emulators](../properties/pt-backbone.md) |

The [HMF guide](../hmf-clean-retrain.md) gives its current support and
validation; historical raw routes require explicit `cleaning="raw"`.

## f(R) — seed-paired boosts {#boosts}

The 64 *f(R)* design models reuse the **same five initial-condition seeds** as
their ΛCDM twins. Differencing the matched-seed pair cancels most of the cosmic
variance, so the *f(R)* emulators emulate the **modified-gravity boost**, not the
absolute quantity, and compose it onto its ΛCDM base emulator (fixed by a recorded checksum):

$$X_{f(R)}(\theta_5) = B(\theta_5)\, X_{\Lambda\mathrm{CDM}}(\theta_5[:4])$$

| Property | Boost form | Class |
|---|---|---|
| `hmf` | strict mean-of-five-paired-ratios boost with its strict LCDM base; at z=0.25 (since 2026-10-02) the paired ratio is emulated relative to an analytical screening reference, by one Gaussian process over the cosmology and the mass in units of the screening mass, and the base is the LCDM ratio emulator | `HMFRatioRouter` with `HMFScreenedMassGPEmulator` (z=0.25), `HMFStrictRouter` (z=0) |
| `pk_mm` | multiplicative ratio | `MGBoostEmulator` |
| `xi_mm` | **additive** Δξ (ξ crosses zero) | `MGBoostEmulator` |
| `b_cum` | **direct** 5-parameter peak-height GP; no public continuation above its trained cap | `PeakHeightEmulator` |

The boost emulator embeds its ΛCDM base and **records its sha256 checksum**, so a base
retrain forces re-pin. Whether each property prefers the boost or a direct
5-parameter GP was decided empirically (`fRn1_boost_evidence.py`): the boost
wins where the seed-pairing cancels variance, the direct GP wins where the
target is intrinsically smooth in θ (`b_cum`).

!!! note "Why b_cum goes direct"
    The cumulative bias `b_cum` is a smooth, high-S/N function of θ; the
    seed-paired difference adds noise without cancelling much, so the direct
    five-parameter GP wins.

## Anchoring and masks

- **Shared-seed offset.** At z = 0.25 the matter emulators and the mass
  function (and the PT threshold emulators) are
  trained on seed-corrected data, so no anchor or block is needed there;
  the `pk_mm` low-*k* anchor was removed at z = 0.25 on 2026-10-26. At
  z = 0.00 `pk_mm` keeps the anchor (it ties the boost to linear theory on
  large scales) and `xi_mm` its prediction-time block (an r-space anchor
  and a Hankel-of-anchored-*P*(*k*) hybrid were tested and rejected: they
  degrade the BAO). See [Caveats](../guides/caveats.md).
- ξ fractional error is meaningless where |ξ| < 0.01 (the BAO zero crossing); the
  suite masks there and quotes χ vs the across-box SEM instead.
