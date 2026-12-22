# f(R) gravity — the `fRn1` suite

The *f(R)* (*n* = 1) twin campaign re-runs the 64 ΛCDM design cosmologies with a
fifth parameter `logf_R0 = log10(|f_R0|) ∈ [−7, −4]`, reusing the matched ΛCDM
initial-condition seeds. Address it with `gravity="fRn1"` and a 5-parameter θ:

```python
th5 = [0.31, 0.677, 0.967, 0.83, -5.0]   # [Omega_m, h, n_s, S_8, logf_R0]
xi  = reg.predict("xi_mm", "fRn1", 0.25, th5)
```

Every acceptance test of the ΛCDM sections runs unchanged at the `fRn1` key.

## How the f(R) emulators are built

Most *f(R)* emulators model the **modified-gravity boost** over the matched ΛCDM
twin, not the absolute quantity, because the shared seeds let the difference
cancel cosmic variance:

$$X_{f(R)}(\theta_5) = B(\theta_5)\, X_{\Lambda\mathrm{CDM}}(\theta_5[:4])$$

| Property | f(R) representation |
|---|---|
| `hmf` | z=0.25 (since 2026-10-02): strict paired ratio to LCDM divided by an analytical screening reference (`hmf_fr_reference`), emulated by one Gaussian process over the cosmology and the mass in units of the screening mass, times the reference and the LCDM ratio emulator (`HMFScreenedMassGPEmulator` inside `HMFRatioRouter`); the ratio alone is continued below 12.5 down to 11 with the Li & Hu (2011) form (`ratio_to_lcdm_mass(..., extrapolate=True)`); from z=0.25 to 1.00 (since 2026-12-17) the abundance is interpolated between emulators of the same kind at z = 0.2538, 0.5054, 0.7482 and 0.9990, and served below 12.5 on request ([HMF](properties/hmf.md#any-redshift-from-025-to-100)); z=0: strict paired-ratio boost with the direct LCDM fit (`HMFStrictRouter`) |
| `pk_mm` | multiplicative boost |
| `xi_mm` | additive Δξ boost |
| `b_nbar`, `xi_hh_nbar` (= `b_nbar_pt`, `xi_hh_nbar_pt`) | the ΛCDM emulator times (bias) or plus (small-scale factor) an emulated f(R) part; [their page](properties/pt-backbone.md) |
| `b_cum` | direct 5-parameter peak-height GP |

Boost emulators **record the sha256 checksum** of their ΛCDM base, fixing
exactly which file is used; retraining the base forces
the checksum to be re-recorded. The choice of boost vs direct GP per property is evidence-based — see
[Representations](concepts/representations.md#boosts).

## Fiducial references

Two 100-box fiducials at the GR fiducial background, with **independent** seeds
(not limited by the 5-box sampling floor):

- **F5n1** — `logf_R0 = −5` (`get_cosmology("fRn1", 0)`).
- **F6n1** — `logf_R0 = −6` (`get_cosmology("fRn1", -1)`).

These provide historical raw-HMF and matter reference tests.
The new strict HMF campaign does not claim independent-seed validation. For
the fRn1 `b_cum`, F5n1 is a **calibration point** since the 2026-07 accuracy
campaign: its measured b(>M) enters the training (the design alone cannot
constrain the b mass-slope; see [bias](properties/bias.md)). F5 (boxes 2-5)
is also a training cosmology of the f(R) small-scale part of `xi_hh_nbar_pt`.

## Accuracy (z = 0.25)

- Composed boosts **0.5–0.9 %** LOO.
- Strict `hmf` all-64 grouped LOO RMS is **1.176020%** at z=0.25
  (**1.402605%** at z=0); see [HMF](properties/hmf.md). Historical raw
  fiducial scores do not describe the strict fits.
- ξ_hh of density-threshold pairs at the fiducials (the best case), median
  pair at 2–10 / 10–30 / 30–50 Mpc/*h*: F5 1.01 / 0.40 / 0.76 %, F6
  0.72 / 0.54 / 0.76 % (thr-v2.3 + smallscale-v8 since 2026-11-15;
  [PT-backbone page](properties/pt-backbone.md)). Below
  2.03 Mpc/*h* it is one value per measurement bin; samples sparser than the
  trained edge come from a mass extrapolation validated at *r* ≥ 5 Mpc/*h* only.
- The old f(R) xi_hh chain and the f(R) velocity emulators were removed on
  2026-11-12; their accuracy statements are on this page at the git tag
  `v0.2.0`. Since 2026-11-17 the density-threshold velocity moments of fRn1
  are served by `vel_nbar_pt_m10`, `vel_nbar_pt_c20`, `vel_nbar_pt_c02`
  ([the velocity page](properties/pt-velocity.md); F5 / F6 accuracy there).
  Since 2026-11-23 the fRn1 m10 is on 59 radial shells (velthr-m10-v6-grid59,
  reviewed independently on 2026-11-25) and, since 2026-11-27, c20 and c02 too
  (ptbackbone's second-moment emulators: the ΛCDM emulators plus the emulated
  f(R) − ΛCDM difference, both divided by the ΛCDM twin's b̄²; at the weak end
  of the design, lg |*f*_R0| = −7, they do NOT go over to ΛCDM: a median 3.5 per
  cent on the first shells, see the velocity page). Since 2026-11-25
  the fRn1 m10 carries the ΛCDM emulator's large-scale correction (one
  correction for both gravities: the two emulators agree for a very weak field;
  fRn1 changed by up to 0.8 per cent beyond 60 Mpc/*h*), and it returns no
  value inside the minimum pair separation of the cosmology asked for; the
  mass cut behind that separation is abundance-matched with a ΛCDM mass
  function, so a few cells that the f(R) simulations' own masks exclude are
  still returned (111 at F5). F5 / F6 as served: the median pair within
  0.3-0.7 per cent of the 95-box mean at 2.12-52 Mpc/*h* (F5) and 0.2-0.3
  (F6), 0.8-0.9 (F5) and 0.5 (F6) beyond; `vel_nbar_pt_m10_mixed37` is
  the v5 m10 emulator on the 37 shells, not the current m10 (with
  `vel_nbar_pt_c20_mixed37` and `vel_nbar_pt_c02_mixed37`, the kept 37-shell set).

## Improving the f(R) emulators with new simulations

64 design points are sparse in 5D. A campaign-era learning-curve experiment
on the high even velocity moments (the emulators were removed on 2026-11-12;
the script is in git history) showed the design is in the undersampled
regime: adding new *f(R)* + ΛCDM simulation pairs gave roughly a **10–15 % χ
reduction for +8 pairs and 20–25 % for +16**.

A **sequential maximin infill** design provides an ordered list of new 5D
cosmologies, each filling the largest remaining hole, **biased toward the
chameleon screening transition** (`logf_R0 ~ −5.5` to `−6`, where the response is
steepest):

```bash
python haloemu/campaigns/generate_frn1_infill.py \
    --n-new 64 --out doc/frn1_infill_design.csv
```

Each row is one simulation pair — the *f(R)* run at the five parameters plus a
matched-seed ΛCDM twin at the four background parameters, with new IC seeds
(`ibox ≥ 6`). Run the top *K* for whatever budget you have. Full recipe and
numbers: `doc/frn1_new_runs_velocity.tex` and the methods paper.

## Caveats specific to f(R)

- The shared-seed offset affects `fRn1` as ΛCDM (the twins share the
  seeds). At z = 0.25 the f(R) emulators are the seed-corrected ΛCDM base
  times boosts fitted on the raw seed-paired ratios; the F5 and F6 suites
  validate the correction and never calibrate it. See
  [Caveats](guides/caveats.md).
- Near the GR limit `logf_R0 → −7` the *f(R)* response → ΛCDM, so the boost
  carries little information there.
