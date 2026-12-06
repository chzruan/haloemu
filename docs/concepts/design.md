# Suite design

## The simulation design

The DEGRACE-pilot design is **64 cosmologies** sampling the 4-parameter ΛCDM
space `(Omega_m, h, n_s, S_8)`, each run as **five boxes** (initial-condition
seeds). The *f(R)* (*n* = 1) twin campaign re-runs the same 64 cosmologies with a
fifth parameter `logf_R0 ∈ [−7, −4]`, reusing the matched ΛCDM seeds. Snapshots
are at *z* = 0.25 and *z* = 0.00.

Two **100-box fiducial** suites at the GR fiducial background — F5n1
(`logf_R0 = −5`) and F6n1 (`−6`) — provide independent-seed out-of-sample tests
that are not limited by the 5-box sampling noise floor.

## The plugin abstraction

Each property is a plugin. Two ABCs, treated uniformly by the registry:

- **`TrainedProperty`** — `assemble()` builds a training bundle from `halocat`
  loaders, `build()` fits the emulator, `validate()` produces the accuracy block.
  Its `train_depends` are upstream data products.
- **`DerivedProperty`** — no weights; `derive(deps, theta)` combines upstream
  registered emulators (`depends_on`, `optional_depends`) at predict time.

The CLI `train`/`predict`/`validate` verbs dispatch through these. A derived
property cannot be trained; `haloemu train b_diff` tells you so.

## Core engine

`haloemu/core/` holds the property-agnostic machinery, written once:

- `gp.py` — the tinygp Gaussian-process wrapper (kernel, mean, restarts).
- `emulator.py` — `PCAGPEmulator` (weighted PCA + per-component GPs) and
  `PerBinGPEmulator`, including the per-target log/arcsinh transforms.
- `loo.py` — leave-one-out machinery and metrics, including the
  **corner-excluded interior LOO** (radius mode) that is the headline acceptance test.
- `boost.py` (under `properties/`) — the seed-paired `MGBoostEmulator`.
- `reduce.py`, `grids.py`, `bundle.py`, `util.py` — reductions, grids, the
  training-bundle container, and shared helpers.

## Conventions

- **Kernel/mean**: `expsquared` / `constant` is optimal across the suite — a
  full kernel × mean × n_components × n_restarts ablation
  (`ablation_sweep.py`) confirmed `matern` is worse-to-catastrophic and a linear
  mean helps no released emulator. Note of 2026-12-06: the Matern kernels of those comparisons were built on the sum-of-absolute-differences distance, which is not a valid covariance in several dimensions; on the ordinary distance (the form since 2026-12-06) a Matern-5/2 kernel is about as good as `expsquared` and no better: `analysis/gp_kernel_distance_check_20261206_v1`.
- **n_restarts = 10** suite-wide. This is not mere hygiene: the *f(R)* `hmf`
  boost was acutely under-converged at the old `n_restarts = 3` (the so-called
  "screened-tail weakness"); raising restarts fixed it with zero new
  simulations.
- **Acceptance is judged on the independent-seed fiducials**, not just interior
  LOO, so the 5-box sampling floor does not flatter the numbers.
- One trained emulator per key; the manifest records accuracy, dependency checksums, and code
  version per emulator.

## Phases

The suite was built in shippable phases, each passing its acceptance tests before the next:

| Phase | Properties |
|---|---|
| 0 | `b_cum`, `b_diff` (evolved from the legacy `emulator_b_eff` / `b_diff`) |
| 1 | `hmf` |
| 2 | `pk_mm`, `xi_mm` |
| 3 | `r_ab` (and the mass-threshold `xi_hh` emulators, removed 2026-11-12) |
| 4 | the pairwise-velocity emulators `vel_m10 … vel_c22` (removed 2026-11-12) |
| 5 | the *f(R)* (`fRn1`) suite across the above |

Later additions: `env_bias_ratio` (2026-10) and the density-threshold PT
emulators `b_nbar_pt`, `xi_hh_nbar_pt` trained in ptbackbone (2026-11), which
serve the halo correlation function since the old xi_hh emulators and the
velocity emulators were removed on 2026-11-12 (git tag `v0.2.0` has them; see
[Halo clustering](../properties/halo-clustering.md)), and the density-threshold
PT velocity emulators `vel_nbar_pt_m10`, `vel_nbar_pt_c20`, `vel_nbar_pt_c02`
(ptbackbone, 2026-11-17; m10 replaced on 2026-11-23 by the emulator on 59
radial shells, c20 and c02 on 2026-11-27 by the second moments on the same 59
shells, whose trained files `vel_nbar_pt_msum_mdif` holds; the v5 emulators on
37 shells are the `_mixed37` labels, not the current ones;
[the velocity page](../properties/pt-velocity.md)).

For the full design rationale see `SUITE_DESIGN.md` and `DOCUMENTATION.md` in the
repository; every acceptance-test number is in `DOCUMENTATION.md` and the
manifest accuracy blocks, and the f(R) paper draft
the f(R) paper draft in its own repository (`<data>/haloemu-fR-paper/`) gives the published-form account.
