# haloemu

Gaussian-process emulators of halo and matter statistics for ΛCDM and
Hu-Sawicki *f(R)* gravity (*n* = 1), trained on the DEGRACE-pilot suite of
MG-GLAM simulations (box 1024 Mpc/*h*, 2048³ particles, five realisations per
cosmology), at *z* = 0.25 (and *z* = 0 for the mass function and matter
clustering). The mass function, the bias and correlation function of
density-selected halo samples, the correlation function in mass bins and the
pairwise velocity moments are also served at any redshift from 0.25 to 1.00.
Every statistic is addressed by one key `(property, gravity, redshift)`
through a single registry.

```python
import os; os.environ.setdefault("JAX_PLATFORMS", "cpu")
from haloemu import get_registry

reg = get_registry()
n  = reg.predict("hmf",   "LCDM", 0.25, [0.31, 0.677, 0.967, 0.83])        # n(>M)
pk = reg.predict("pk_mm", "LCDM", 0.25, [0.31, 0.677, 0.967, 0.83])        # P(k)
xi = reg.predict("xi_mm", "fRn1", 0.25, [0.31, 0.677, 0.967, 0.83, -5.0])  # xi(r)
```

`theta` is `[Omega_m, h, n_s, S_8]` for ΛCDM and `[Omega_m, h, n_s, S_8,
logf_R0]` for *f(R)*, with *S*₈ = σ₈ (Ω_m / 0.3)^½ and `logf_R0` =
log₁₀|*f*_R0| ([parameter conventions](concepts/registry.md#theta)).

## What it emulates

| Family | Keys | Page |
|---|---|---|
| Halo mass function | `hmf` | [HMF](properties/hmf.md) |
| Matter clustering | `pk_mm`, `xi_mm` | [Matter clustering](properties/matter-clustering.md) |
| Halo bias | `b_cum`, `b_diff` | [Bias](properties/bias.md) |
| Stochasticity of mass-threshold pairs | `r_ab` | [Halo clustering](properties/halo-clustering.md) |
| Bias in environment quartiles | `env_bias_ratio` | [Environment bias](properties/environment-bias.md) |
| Bias and halo correlation function of density-selected samples; the correlation function in mass bins | `b_nbar_pt` (`b_nbar`), `xi_hh_nbar_pt` (`xi_hh_nbar`), `xi_hh_massbin` | [Density-threshold emulators](properties/pt-backbone.md) |
| Pairwise velocity moments of density-selected samples and in mass bins | `vel_nbar_pt_<moment>`, `vel_massbin_<moment>` | [Pairwise velocities](properties/pt-velocity.md) |

The *f(R)* emulators of the mass function and of matter clustering predict the
ratio to ΛCDM and multiply it by the ΛCDM emulator
([representations](concepts/representations.md)).

## Where to go next

- [Getting started](getting-started.md): install, download the trained
  emulator files, first prediction.
- [Predicting](guides/predicting.md): calls, output shapes and units.
- [Accuracy](guides/accuracy.md) and [Caveats](guides/caveats.md): measured
  errors and the limits of use of each emulator.
- [The registry](concepts/registry.md) and [Suite design](concepts/design.md).
- [Emulator files](reference/artifacts.md): what each released emulator holds.

Some pages cite development records (`analysis/...`, `haloemu/campaigns/...`)
that are not part of this repository; they are kept as references to where
each number was measured.
