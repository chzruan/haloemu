# Scripts of the paper figures

The scripts that drew the figures of the paper presenting the *f(R)* emulators
(draft of 2026-12-01; reference to be added), as they were run. They are given
as the record of how each figure was made: every one of them reads simulation
measurements, perturbation-theory tables or MCMC chains that are not part of
this repository, and some import the measurement package `halocat` or the
perturbation-theory code `ptbackbone` (`ptbb`), which are not public. Paths to
those inputs are written `<data>/...`.

The plotting style is `haloemu/campaigns/chz-paper.mplstyle` with
`haloemu/campaigns/paper_style.py`. The campaign scripts run from the top of the
repository, e.g. `python haloemu/campaigns/plot_hmf_ratio.py --help`.

| Fig. | File | Script | Reads |
|---|---|---|---|
| 1 | `cosmo_params_fRn1.pdf` | `haloemu/campaigns/plot_cosmo_params.py` | the cosmological parameters of the simulations (`halocat`) |
| 2 | `noise_reduction_f5.pdf` | `haloemu/campaigns/plot_noise_reduction_f5.py` | the measurements of the F5 and F6 fiducial suites and the corrections for the shared initial phases (`halocat`) |
| 3 | `pk_mm_data_vs_emulator_fRn1.pdf` | `haloemu/campaigns/plot_pk_mm.py` | the measured *P*(*k*) of the training cosmologies and fiducial suites (`halocat`); the released `pk_mm` emulators |
| 4, 5, 6 | `hmf_signal_fRn1.pdf`, `hmf_data_vs_emulator_fRn1.pdf`, `hmf_fr_ratio_continuation_fRn1.pdf` | `haloemu/campaigns/plot_hmf_ratio.py` | the training mass functions corrected for the shared phases (`targets-seedcorr-v1-V2.hdf5`) and the per-realisation mass functions (`hmf-all-boxes.hdf5`); the released `hmf` emulators |
| 7 | `xihh_pt_tables_fRn1.pdf` | `paper_figs/plot_xihh_pt_tables.py` | the one-loop tables and small-scale fits stored by `ptbackbone` for the fiducial cosmologies |
| 8 | `xihh_pt_fullrange_fRn1.pdf` | `paper_figs/plot_xihh_pt_fullrange.py` | the same stored arrays and the training measurements; evaluates the emulator with `ptbb` |
| 9 | `xihh_massbin_pt_fRn1.pdf` | `paper_figs/plot_xihh_massbin_pt.py` | the arrays of the test of `xi_hh_massbin` against the F5 and F6 suites (`arrays_A2_fRn1_imodel{0,-1}.npz`) |
| 10 | `fr_recovery_smin_F5_vol8.pdf`, `fr_recovery_smin_F6_vol8.pdf` | `paper_figs/fr_recovery/plot_smin_cosmo.py <folder> F5_vol8 F6_vol8 --paper` (written as `<prefix><name>_smin_cosmo.pdf`, renamed in the paper) | the MCMC chains of the recovery tests (read with `getdist`) |
| 11 | `fr_recovery_design_{M2,M36,M3}_smin0p9_cosmo.pdf` | `paper_figs/fr_recovery/plot_smin_cosmo.py <folder> M2 M36 M3 --single 0.9 --paper --prefix fr_recovery_design_` | the same |

`paper_figs/fr_recovery/` holds the plotting script of Figs 10 and 11 with the
modules it imports from its campaign folder (`plot_extra`, `fm_contract`,
`fm_models`, `fm_s09`, `fm_halo`); the chains are looked for beside them.
Each script names its inputs and options in its own header.
