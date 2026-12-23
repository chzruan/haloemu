# Properties overview

Every property is one registry key per `(gravity, redshift)`. Shapes below are
for a single θ (leading axis 1); pass a stack of θ for batched output.

| Key | Kind | Output (z = 0.25) | Coordinate |
|---|---|---|---|
| [`hmf`](hmf.md) | trained, strict default; any redshift from 0.25 to 1.00 by interpolation | `(1, 23)` at z=0.25; `(1, 25)` at z=0; `(1, 18)` in between 0.25 and 1.00, (h/Mpc)³ | native log₁₀*M* left edges |
| [`b_cum`](bias.md) | trained | `(1, 30)` *b*(>*M*) — ΛCDM; `(1, 31)` *f(R)* | log₁₀*M* thresholds |
| [`b_diff`](bias.md) | derived | dict: `x_grid`, `b_diff`, `b_err`, `cov`, checks | log₁₀*M* |
| [`pk_mm`](matter-clustering.md) | trained | `(1, 147)` *P*(*k*), (Mpc/*h*)³ | *k* in *h*/Mpc |
| [`xi_mm`](matter-clustering.md) | trained | `(1, 113)` ξ(*r*), **signed** | *r* in Mpc/*h* |
| [`r_ab`](halo-clustering.md) | trained | `(1, 30, 30)` cross-correlation coefficient matrix | threshold pairs |
| [`env_bias_ratio`](environment-bias.md) | trained | `(1, 44)` rho_q = b_q / b_allenv, four environment quartiles per mass bin; variance includes the shared-phase term | index 4 x mass bin + quartile; `MASS_EDGES` |
| [`halo_dispersion`](halo-dispersion.md) | trained (since 2026-12-06; LCDM and fRn1) | dict: `sigma_1d` and `sigma_3d` (median velocity dispersion of a halo's bound particles, km/s), `x`, `scatter` (of ln σ within a 0.1-dex mass bin), `x_err`, `scatter_err`, `v_ref`, `log10m`, `continued`, `extrapolated`, each `(cosmologies, masses)`; `log10m=[...]` for chosen masses, `extrapolate="low"`, `"high"` or `"both"` for 11.95 to 15.45; `predict_mass` gives one quantity | log₁₀ *M*tot, 26 bin centres 12.45 ... 14.95 (trained range 12.4 to 15.0) |
| [`vel_massbin_onesided`](onesided-velocity.md#mass-bins-vel_massbin_onesided) | recipe (added 2026-12-22; LCDM and fRn1; **z = 0.25 only**): the threshold-to-bin conversion, for ordered pairs, of `vel_nbar_pt_onesided` and `vel_nbar_pt_onesided_second` with `xi_hh_nbar_pt` and `hmf` | dict: `w`, `par`, `perp` `(n_bin, n_bin, 59)` of the member in mass bin *a* with a partner in bin *b* (the mean velocity towards the partner, km/s; the mean square velocity along and across the pair, (km/s)²), `var_par`, `m10`, `N_bin`, `n_bin`, marks, `validity`; `edges=[...]` (the last may be `inf`), marks for cells built by the rule and for impossible values | log₁₀*M* bin edges, *r* (59 shells) |
| [`vel_nbar_pt_onesided_second`](onesided-velocity.md#the-second-moments-of-density-threshold-samples-vel_nbar_pt_onesided_second) | trained (added 2026-12-22; LCDM and fRn1; z = 0.25 only) | dict: `par`, `perp` `(28, 28, 59)` in (km/s)²: the mean square velocity along and across the pair of the member of sample *i* with a partner in sample *j* | `lg_nbar` (member, partner), *r* |
| [`vel_nbar_pt_onesided`](onesided-velocity.md) | recipe on `vel_nbar_pt_m10` and the trained `vel_nbar_pt_onesided_share` (added 2026-12-22; LCDM and fRn1; **z = 0.25 only**) | dict: `w` `(28, 28, 59)`, the mean velocity of the member of sample *i* towards its partner in sample *j* (km/s, positive for infall; `w[i, j] + w[j, i] = -m10[i, j]`), `w_first`, `w_second`, `m10` `(406, 59)`, `share` `(28, 28, 59)`, the marks `no_share`, `filled_share`, `not_emulated`, `inside_r_min`, `validity`; `lg_nbar=[...]` for any of the 33 trained samples; cells of two rare samples at small separations are built by a rule (`fill=True`, the default) | `lg_nbar` pairs, *r* (59 shells) |
| [`b_nbar`](pt-backbone.md#the-plain-labels) | recipe (the plain label of `b_nbar_pt`, since 2026-11-12) | the dictionary of `b_nbar_pt` with `validity["plain_label"]` | `lg_nbar` |
| [`xi_hh_nbar`](pt-backbone.md#the-plain-labels) | recipe (the plain label of `xi_hh_nbar_pt`, since 2026-11-12) | the dictionary of `xi_hh_nbar_pt` with `validity["plain_label"]` | `lg_nbar` pairs, *r* |
| [`xi_hh_massbin`](pt-backbone.md#mass-bins-xi_hh_massbin) | recipe (the threshold-to-bin conversion of `xi_hh_nbar_pt` with `hmf`, since 2026-11-13); [any redshift from 0.25 to 1.00](pt-backbone.md#mass-bins-at-other-redshifts-z-025-to-100-since-2026-12-19) since 2026-12-19, from the three labels at that redshift | dict: `xi_hh` `(n_bin, n_bin, n_r)` in mass bins of ascending mass, `bin_edges`, `r`, `n_bin`, `b_bin`, `status`, `enlargement`, `validity` | mass-bin pairs, *r*; default edges 0.1 dex over [12.8, 14.1] |
| [`vel_massbin_m10`, `vel_massbin_c20`, `vel_massbin_c02`](pt-velocity.md#mass-bins-vel_massbin) | recipes (the threshold-to-bin conversion of `vel_nbar_pt_<moment>` with `xi_hh_nbar_pt` and `hmf`, since 2026-11-20); [any redshift from 0.25 to 1.00](pt-velocity.md#mass-bins-at-other-redshifts-z-025-to-100-released-2026-12-21) since 2026-12-21, from the three kinds of labels at that redshift | dict: the moment under its name `(n_bin, n_bin, n_shell)` in mass bins of ascending mass (since 2026-11-23 59 shells for m10, 37 for c20 and c02), `bin_edges`, `r`, `r_edges`, `n_bin`, `N_bin`, `status` (4: a mass edge beyond lg *n* = −6.031, not validated), `enlargement`, `edge_beyond_validated`, `validity`; since 2026-11-27 c20 and c02 on 59 shells with zero pairs inside the minimum separation (`zero_pair_corner`) | mass-bin pairs, the 59 grid59 shells; default edges 0.1 dex over [12.8, 14.1] |
| [`b_nbar_pt`](pt-backbone.md) | trained (ptbackbone thr-v2.1 for LCDM, thr-v2.3 for fRn1); [any redshift from 0.25 to 1.00](pt-backbone.md#other-redshifts-z-025-to-100-released-2026-12-19) by interpolation since 2026-12-19 | dict: `b1E` `(28,)` of the cumulative density-threshold samples, `b1E_err_frac` (the held-out error, an upper bound), `alpha0`, `alpha0_err`, `lg_nbar`, `levels`, `validity`; `lg_nbar=` inside the range, `extrapolate=True` for sparser samples (to lg *n* = −7.5); one θ per call, about 0.05 s per new θ (the anchor's *P*(*k*) from `tabemu_pt`; `tables="runtime"`: CAMB, about 5 s) | 28 levels lg *n* = −2.905 ... −5.542 (halocat rank levels 32 ... 5) |
| [`xi_hh_nbar_pt`](pt-backbone.md) | trained (ptbackbone thr-v2.1 / thr-v2.3 (fRn1) + smallscale-v8; LCDM and fRn1); [any redshift from 0.25 to 1.00](pt-backbone.md#other-redshifts-z-025-to-100-released-2026-12-19) by interpolation since 2026-12-19 | dict: `xi` `(406, 40)` and the cube `xi_hh` `(28, 28, 40)` of the threshold pairs (an emulated small-scale factor on the one-loop LPT backbone), `ok`, `b1E`, `alpha0`, `validity`; `r=` for point values; `lg_nbar=[...]` for chosen samples, each a trained level or sparser than the trained edge (the mass extrapolation); one θ per call, about 0.4 s per new θ (the backbone tables from `tabemu_pt`; `tables="runtime"`: CAMB and velocileptors, 30-55 s) | 40 shells 0.50-120.5 Mpc/*h* (bin averages) or any *r* in 0.50-300; the same 28 levels |
| [`tabemu_pt`](pt-backbone.md#the-table-emulator-tabemu_pt) | trained (ptbackbone's table emulator, since 2026-11-19; LCDM and fRn1) | `(1, n_columns)`: the emulated theory inputs of the PT threshold emulators as one flat vector (50,265 numbers for LCDM, 69,354 for fRn1); `reg.load(...).inputs(theta)` gives them as a dict: the linear *P*(*k*) of the bias anchor, the one-loop LPT tables with the lattice correction, the linear pieces, for fRn1 the *f*(*k*) pieces. The default source of the theory inputs of `b_nbar_pt`, `xi_hh_nbar_pt` and `vel_nbar_pt_<moment>`; milliseconds per θ; raises outside the design box | block columns (`columns`); tables on *r* = 0.5-300 Mpc/*h* |

## Registered keys

- **Both gravities** (`LCDM`, `fRn1`) are registered for every property at
  **z = 0.25**.
- The **matter sector** (`hmf`, `pk_mm`, `xi_mm`) is additionally registered at
  **z = 0.00**.
- `r_ab`, the bias emulators, the PT threshold emulators and `halo_dispersion`
  are **not** registered at z = 0.
- **Removed on 2026-11-12** (the git tag `v0.2.0` has them): `xi_hh`, the
  density-threshold chain that `xi_hh_nbar` and `b_nbar` named until then
  (the two labels now serve the PT emulators), `xi_hh_smallr`,
  `xi_hh_bin_smallr`, `xi_hh_excl`, `b_nbar_k0`, and the velocity emulators
  `vel_<moment>`, `vel_nbar_<moment>`, `vel_binned`
  ([what was removed](halo-clustering.md)). Since 2026-11-17 the density-threshold
  velocity moments are served by `vel_nbar_pt_m10`, `vel_nbar_pt_c20` and
  `vel_nbar_pt_c02` ([the velocity page](pt-velocity.md)); since 2026-11-19 also
  for samples sparser than the trained edge, with `lg_nbar=[...]` as for
  `xi_hh_nbar_pt` ([the mass extrapolation](pt-velocity.md#mass-extrapolation-samples-sparser-than-the-trained-edge)).
  Since 2026-11-23 the three moments do not share their radial shells:
  `vel_nbar_pt_m10` is ptbackbone's velthr-m10-v6-grid59 on 59 shells (`m10`
  `(406, 59)`; samples down to lg *n* = −7.38, validated to −6.031 only),
  `vel_nbar_pt_c20` and `vel_nbar_pt_c02` were velthr v5 on 37 shells.
  Since 2026-11-27 they are the second moments on the 59 shells (`(406, 59)`;
  samples down to −7.38, tested to −6.031 only; only `tables="emulated"`), read
  from `vel_nbar_pt_msum_mdif`, which holds the trained files
  ([what changed](pt-velocity.md#what-changed-on-2026-11-27)); the v5 emulators
  are `vel_nbar_pt_c20_mixed37`, `vel_nbar_pt_c02_mixed37` and
  `vel_nbar_pt_m10_mixed37`, not the current ones.
- Since 2026-11-19 the PT threshold emulators (`b_nbar_pt`, `xi_hh_nbar_pt`,
  `vel_nbar_pt_<moment>` and the recipes on them) take their theory inputs from
  the table emulator `tabemu_pt` by default; `tables="runtime"` keeps CAMB and
  velocileptors ([the switch](pt-backbone.md#theory-inputs-and-cost)).

The authoritative live list is `haloemu list` (or
[Reference → Registered emulators](../reference/artifacts.md)).

## Picking a property

- **Number density vs mass** → `hmf`.
- **Linear bias of a mass-selected sample** → `b_cum` (cumulative, >*M*) or
  `b_diff` (differential, at *M*).
- **Matter power / correlation** → `pk_mm`, `xi_mm`.
- **Halo–halo correlation of density-threshold samples** → `xi_hh_nbar`
  (with the bias `b_nbar`; the same emulators as `xi_hh_nbar_pt` and `b_nbar_pt`).
  Limits ([details](pt-backbone.md)): the fiducials are the best case of its accuracy; below 2.03 Mpc/*h* it is one value per measurement bin; samples sparser than the trained edge come from a mass extrapolation validated at *r* ≥ 5 Mpc/*h* only; the 28 levels are ordered densest first under `lg_nbar`. Pairwise velocities are not served.
- **Halo–halo correlation in mass bins** → [`xi_hh_massbin`](pt-backbone.md#mass-bins-xi_hh_massbin), the
  threshold-to-bin conversion of `xi_hh_nbar_pt` (since 2026-11-13); its accuracy is measured at the three fiducials only.
  Since 2026-12-19 also at [any redshift from 0.25 to 1.00](pt-backbone.md#mass-bins-at-other-redshifts-z-025-to-100-since-2026-12-19)
  (*z* is the true redshift), with an accuracy statement of its own there (measured at the ΛCDM fiducial at three
  redshifts and at F5 at one); at higher redshift the highest default bins meet the extrapolation to sparser samples sooner.
- **The velocity of each member of a pair (kSZ)** → [`vel_massbin_onesided`](onesided-velocity.md#mass-bins-vel_massbin_onesided)
  for mass bins: the mean velocity of each member towards its partner and its mean square velocity along and across the
  pair (added 2026-12-22). For density-threshold samples `vel_nbar_pt_onesided` (the released `m10` times an emulated
  share) and `vel_nbar_pt_onesided_second`. *z* = 0.25 only; edges up to lg *n* = −6.031 (about 10^14.6), the top bin
  may be open; accuracy measured at the three fiducial runs (medians and 95th percentiles in the guide) and on 8 (ΛCDM)
  and 6 (*f(R)*) left-out training runs; pairs of two bins above about 10^14 inside 12 Mpc/*h* are for sums over bins only.
- **Pairwise velocity moments in mass bins** → [`vel_massbin_m10`, `vel_massbin_c20`, `vel_massbin_c02`](pt-velocity.md#mass-bins-vel_massbin),
  the threshold-to-bin conversion of `vel_nbar_pt_<moment>` (since 2026-11-20). Since 2026-11-23 m10 is on 59 shells and
  c20 and c02 on 37. Accuracy measured at the three fiducials only: m10 at 2.12-150 Mpc/*h*; c20 and c02 at
  2.12-59.65 Mpc/*h*, 60-150 Mpc/*h* not tested end to end. For m10 a mass edge may reach lg *n* = −7.38 (about
  10^15 *M*⊙/*h* at the fiducials); beyond −6.031 it is checked at the three fiducials and accepted by the user
  2026-11-23, not validated.
  Since 2026-12-21 also at [any redshift from 0.25 to 1.00](pt-velocity.md#mass-bins-at-other-redshifts-z-025-to-100-released-2026-12-21)
  (*z* is the true redshift; all thirteen mass-bin velocity labels), with an accuracy statement of its own there
  (measured at the ΛCDM fiducial at three redshifts and at F5 at one, to 60.9 Mpc/*h*); the status codes keep the limits
  of *z* = 0.25, which are not test limits there.
