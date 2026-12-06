# Registered emulators

Generated from `haloemu/manifest.json` — the live source of truth. Regenerate with `haloemu list` or `reg.list()`.

**50 registered entries (trained emulators + derived recipes)**: 28 since the removal of the old xi_hh and velocity emulators on 2026-11-12 (the git tag `v0.2.0` lists the 74 entries before it), the four recipe entries of the plain labels `b_nbar` and `xi_hh_nbar` added the same day, the two of `xi_hh_massbin` (2026-11-13), the six density-threshold velocity emulators `vel_nbar_pt_<moment>` (2026-11-17) the two of the table emulator `tabemu_pt` (2026-11-19), the six recipe entries of `vel_massbin_<moment>` (2026-11-20) and the two of `vel_nbar_pt_m10_mixed37` (2026-11-23, when the two entries of `vel_nbar_pt_m10` were replaced by the emulator on 59 radial shells). The two entries of `halo_dispersion` were added on 2026-12-06. This table was not brought up to date for the entries added between 2026-11-23 and that day (the later velocity emulators and their mass-bin recipes): `haloemu list` gives them all. Columns: key, kind, emulator class (or `recipe`), and a representative accuracy metric.

| Key | Kind | Class | Accuracy (sample) |
|---|---|---|---|
| `b_cum/LCDM/z0.25` | trained | `PeakHeightEmulator` | in_sample_rms_frac=0.363%; in_sample_max_frac=3.030% |
| `b_cum/fRn1/z0.25` | trained | `PeakHeightEmulator` | in_sample_rms_frac=0.501%; in_sample_max_frac=4.912% |
| `b_diff/LCDM/z0.25` | derived | `recipe` | xihh_factorization_ratio=1 +0.36% +/- 2.34% (LCDM z=0.25 sweep, r in [30,60] Mpc/h); swap_bdiff_shift_support_rms=0.001009 |
| `b_diff/fRn1/z0.25` | derived | `recipe` | validation=exercised through the xi_hh factorization + full-scale gates (bin_average_bias uses the same b_cum->b_diff inversion); xihh_factorization_ratio=1 +0.15% +/- 3.19% (fRn1 z=0.25 sweep, r in [30,60] Mpc/h) |
| `b_nbar/LCDM/z0.25` | derived | `recipe` | the plain label of `b_nbar_pt` (2026-11-12): the same numbers; see [PT-backbone threshold emulators](../properties/pt-backbone.md#the-plain-labels) |
| `b_nbar/fRn1/z0.25` | derived | `recipe` | the plain label of `b_nbar_pt` (2026-11-12): the same numbers; see [PT-backbone threshold emulators](../properties/pt-backbone.md#the-plain-labels) |
| `b_nbar_pt/LCDM/z0.25` | trained | `BNbarPTEmulator` | see [PT-backbone threshold emulators](../properties/pt-backbone.md) |
| `b_nbar_pt/fRn1/z0.25` | trained | `BNbarPTEmulator` | see [PT-backbone threshold emulators](../properties/pt-backbone.md) |
| `env_bias_ratio/LCDM/z0.25` | trained | `EnvironmentBiasArtifact` | recheck_rms_residual=0.01504; recheck_rms_z=1.311 |
| `env_bias_ratio/fRn1/z0.25` | trained | `EnvironmentCompositionArtifact` | F6_independent_rms_residual=0.01644; F5_independent_rms_residual=0.02197 |
| `halo_dispersion/LCDM/z0.25` | trained | `HaloDispersionEmulator` | loo_median_rms_frac_below_14.6=0.045%; loo_scatter_rms_frac_below_14.6=0.759%; see [Halo velocity dispersion](../properties/halo-dispersion.md) |
| `halo_dispersion/fRn1/z0.25` | trained | `HaloDispersionEmulator` | loo_median_rms_frac_below_14.6=0.120%; loo_scatter_rms_frac_below_14.6=1.197%; see [Halo velocity dispersion](../properties/halo-dispersion.md) |
| `hmf/LCDM/z0.00` | trained | `HMFStrictRouter` | status=user_directed_adoption; absolute_criterion=None |
| `hmf/LCDM/z0.25` | trained | `HMFRatioRouter` | absolute_criterion=None; held_out_all64_rms_percent=0.5485 |
| `hmf/fRn1/z0.00` | trained | `HMFStrictRouter` | status=user_directed_adoption; absolute_criterion=None |
| `hmf/fRn1/z0.25` | trained | `HMFRatioRouter` | absolute_criterion=None; held_out_all64_rms_percent=0.6511 |
| `hmf_extrap/LCDM/z0.25` | derived | `recipe` | note=Prompt 3-5 evidence: GP truncation pull(>15) std 1.6; n(>M) frac half-bands z=0.25-scale in fits/bands_summary.json and fr_screening_fits; regression checks in extrap/regression.json |
| `hmf_extrap/fRn1/z0.25` | derived | `recipe` | note=Prompt 3-5 evidence: GP truncation pull(>15) std 1.6; n(>M) frac half-bands z=0.25-scale in fits/bands_summary.json and fr_screening_fits; regression checks in extrap/regression.json |
| `pk_mm/LCDM/z0.00` | trained | `PkMMEmulator` | in_sample_rms_frac=4.797%; in_sample_rms_frac_emulated_win=0.330% |
| `pk_mm/LCDM/z0.25` | trained | `PkMMEmulator` | in_sample_rms_frac=0.289%; in_sample_rms_frac_emulated_win=0.314% |
| `pk_mm/fRn1/z0.00` | trained | `MGBoostEmulator` | in_sample_rms_frac=4.798%; in_sample_rms_frac_emulated_win=0.333% |
| `pk_mm/fRn1/z0.25` | trained | `MGBoostEmulator` | in_sample_rms_frac=4.647%; in_sample_rms_frac_emulated_win=0.472% |
| `r_ab/LCDM/z0.25` | trained | `RAbEmulator` | in_sample_rms_abs=0.003163; in_sample_z_rms=1.682 |
| `r_ab/fRn1/z0.25` | trained | `RAbEmulator` | in_sample_rms_abs=0.03176; median_abs_sem=0.002116 |
| `tabemu_pt/LCDM/z0.25` | trained | `PTTableEmulator` | the table emulator of the PT threshold emulators' theory inputs (2026-11-19); see [The table emulator](../properties/pt-backbone.md#the-table-emulator-tabemu_pt) |
| `tabemu_pt/fRn1/z0.25` | trained | `PTTableEmulator` | the same for fRn1 (it carries a copy of the LCDM emulator) |
| `vel_nbar_pt_c02/LCDM/z0.25` | trained | `VelNbarPTC02Grid59Emulator` | since 2026-11-27 the second moment c02 = m02 on the 59 shells, read from `vel_nbar_pt_msum_mdif` (a small object); see [PT-backbone threshold velocity emulators](../properties/pt-velocity.md) |
| `vel_nbar_pt_c02/fRn1/z0.25` | trained | `VelNbarPTC02Grid59Emulator` | the same for fRn1 |
| `vel_nbar_pt_c20/LCDM/z0.25` | trained | `VelNbarPTC20Grid59Emulator` | since 2026-11-27 c20 = m20 − m10² on the 59 shells, read from `vel_nbar_pt_msum_mdif` and `vel_nbar_pt_m10`; see [PT-backbone threshold velocity emulators](../properties/pt-velocity.md) |
| `vel_nbar_pt_c20/fRn1/z0.25` | trained | `VelNbarPTC20Grid59Emulator` | the same for fRn1 |
| `vel_nbar_pt_msum_mdif/LCDM/z0.25` | trained | `VelNbarPTMsumMdifEmulator` | ptbackbone's second-moment emulators v3-grid59 (2026-11-27): the trained file `emulator.npz`, held once; see [the second moments](../properties/pt-velocity.md#the-second-moments-on-the-59-shells-vel_nbar_pt_c20-vel_nbar_pt_c02-vel_nbar_pt_msum_mdif) |
| `vel_nbar_pt_msum_mdif/fRn1/z0.25` | trained | `VelNbarPTMsumMdifEmulator` | the same for fRn1: `emulator_fRn1.npz` (the emulated difference), with the LCDM entry's file read at prediction time |
| `vel_nbar_pt_c20_mixed37/LCDM/z0.25` | trained | `VelNbarPTC20Mixed37Emulator` | the v5 c20 emulator on the 37 shells (what `vel_nbar_pt_c20` served from 2026-11-17 to 2026-11-27, byte for byte); not the current c20 |
| `vel_nbar_pt_c20_mixed37/fRn1/z0.25` | trained | `VelNbarPTC20Mixed37Emulator` | the same for fRn1 |
| `vel_nbar_pt_c02_mixed37/LCDM/z0.25` | trained | `VelNbarPTC02Mixed37Emulator` | the v5 c02 emulator on the 37 shells (what `vel_nbar_pt_c02` served from 2026-11-17 to 2026-11-27, byte for byte); not the current c02 |
| `vel_nbar_pt_c02_mixed37/fRn1/z0.25` | trained | `VelNbarPTC02Mixed37Emulator` | the same for fRn1 |
| `vel_nbar_pt_m10/LCDM/z0.25` | trained | `VelNbarPTM10Emulator` | since 2026-11-23 ptbackbone's velthr-m10-v6-grid59 on 59 radial shells (c20 and c02 too since 2026-11-27); samples to lg *n* = −7.38, validated to −6.031 only; reviewed independently and released again on 2026-11-25 (NaN inside the minimum pair separation of the requested cosmology; one large-scale correction for both gravities); see [PT-backbone threshold velocity emulators](../properties/pt-velocity.md) |
| `vel_nbar_pt_m10/fRn1/z0.25` | trained | `VelNbarPTM10Emulator` | the same for fRn1; since 2026-11-25 from the trained file `emulator_fRn1_line_lcdm.npz` (the fRn1 emulator with the ΛCDM emulator's large-scale correction) |
| `vel_nbar_pt_m10_mixed37/LCDM/z0.25` | trained | `VelNbarPTM10Mixed37Emulator` | the v5 m10 emulator on the 37 shells (what `vel_nbar_pt_m10` served from 2026-11-17 to 2026-11-23), an input of `vel_massbin_c20` until 2026-11-27; not the current m10; see [PT-backbone threshold velocity emulators](../properties/pt-velocity.md) |
| `vel_nbar_pt_m10_mixed37/fRn1/z0.25` | trained | `VelNbarPTM10Mixed37Emulator` | the same for fRn1 |
| `xi_hh_nbar/LCDM/z0.25` | derived | `recipe` | the plain label of `xi_hh_nbar_pt` (2026-11-12): the same numbers; see [PT-backbone threshold emulators](../properties/pt-backbone.md#the-plain-labels) |
| `xi_hh_nbar/fRn1/z0.25` | derived | `recipe` | the plain label of `xi_hh_nbar_pt` (2026-11-12): the same numbers; see [PT-backbone threshold emulators](../properties/pt-backbone.md#the-plain-labels) |
| `xi_hh_massbin/LCDM/z0.25` | derived | `recipe` | ξ_hh in mass bins: the threshold-to-bin conversion of `xi_hh_nbar_pt` with `hmf` (2026-11-13); see [Mass bins](../properties/pt-backbone.md#mass-bins-xi_hh_massbin) |
| `xi_hh_massbin/fRn1/z0.25` | derived | `recipe` | the same for fRn1 |
| `vel_massbin_m10/LCDM/z0.25` | derived | `recipe` | m10 in mass bins: the threshold-to-bin conversion of `vel_nbar_pt_m10` with `xi_hh_nbar_pt` and `hmf` (2026-11-20); since 2026-11-23 on 59 radial shells, with status 4 for cells beyond lg *n* = −6.031 (checked, not validated); since 2026-11-25 the key `inside_r_min`; see [Mass bins](../properties/pt-velocity.md#mass-bins-vel_massbin) |
| `vel_massbin_m10/fRn1/z0.25` | derived | `recipe` | the same for fRn1 |
| `vel_massbin_c20/LCDM/z0.25` | derived | `recipe` | c20 in mass bins: the threshold-to-bin conversion of `vel_nbar_pt_c20` with `xi_hh_nbar_pt` and `hmf` (2026-11-20); since 2026-11-27 on the 59 shells from the second moments (m10 and m20 of one call), zero pairs inside the minimum separation; see [Mass bins](../properties/pt-velocity.md#mass-bins-vel_massbin) |
| `vel_massbin_c20/fRn1/z0.25` | derived | `recipe` | the same for fRn1 |
| `vel_massbin_c02/LCDM/z0.25` | derived | `recipe` | c02 in mass bins: the threshold-to-bin conversion of `vel_nbar_pt_c02` with `xi_hh_nbar_pt` and `hmf` (2026-11-20); since 2026-11-27 on the 59 shells (m02), zero pairs inside the minimum separation; see [Mass bins](../properties/pt-velocity.md#mass-bins-vel_massbin) |
| `vel_massbin_c02/fRn1/z0.25` | derived | `recipe` | the same for fRn1 |
| `xi_hh_nbar_pt/LCDM/z0.25` | trained | `XiHHNbarPTEmulator` | see [PT-backbone threshold emulators](../properties/pt-backbone.md) |
| `xi_hh_nbar_pt/fRn1/z0.25` | trained | `XiHHNbarPTEmulator` | see [PT-backbone threshold emulators](../properties/pt-backbone.md) |
| `xi_mm/LCDM/z0.00` | trained | `XiMMEmulator` | in_sample_rms_frac_masked=0.793%; in_sample_rms_frac_linwin_masked=0.553% |
| `xi_mm/LCDM/z0.25` | trained | `XiMMEmulator` | in_sample_rms_frac_masked=0.222%; in_sample_rms_frac_linwin_masked=0.167% |
| `xi_mm/fRn1/z0.00` | trained | `MGBoostEmulator` | in_sample_rms_frac_masked=0.606%; in_sample_rms_frac_linwin_masked=0.347% |
| `xi_mm/fRn1/z0.25` | trained | `MGBoostEmulator` | in_sample_rms_frac_masked=1.025%; in_sample_rms_frac_linwin_masked=2.082% |
| `xi_mm_smallr/LCDM/z0.25` | trained | `XiMMEmulator` | in_sample_median_abs_frac=0.035%; in_sample_max_abs_frac=0.782% |
| `xi_mm_smallr/fRn1/z0.25` | trained | `MGBoostEmulator` | in_sample_median_abs_frac=0.034%; in_sample_max_abs_frac=0.773% |

!!! note
    Accuracy keys vary by property: `*_frac` are fractional (shown as %), `*_chi_*` are χ = residual/SEM (dimensionless), `*_abs` are in the quantity's own units. The full block per emulator is `reg.entry(prop, gravity, z)["accuracy"]`.

!!! note "The default ξ_hh"
    `xi_hh_nbar` and `b_nbar` are the plain labels of `xi_hh_nbar_pt` and `b_nbar_pt`. Limits
    ([details](../properties/pt-backbone.md)): the fiducials are the best case of its accuracy; below 2.03 Mpc/*h* it is one value per measurement bin; samples sparser than the trained edge come from a mass extrapolation validated at *r* ≥ 5 Mpc/*h* only; the 28 levels are ordered densest first under `lg_nbar`.
