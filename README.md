<p align="center">
  <img src="docs/haloemu_logo.png" alt="haloemu logo" width="260">
</p>

# haloemu

Gaussian-process emulators of halo and matter statistics for ΛCDM and
Hu-Sawicki *f(R)* gravity (*n* = 1), trained on the DEGRACE-pilot suite of
MG-GLAM simulations (box 1024 Mpc/*h*, 2048³ particles, five realisations per
cosmology). Each statistic is addressed by one key `(property, gravity,
redshift)` through a single registry. Once an emulator is loaded, most
predictions take well under a second.

## What is emulated

| Key | Quantity | Gravity | *z* |
|---|---|---|---|
| `hmf` | cumulative halo mass function *n*(>*M*) | `LCDM`, `fRn1` | 0, and any from 0.25 to 1.00 |
| `pk_mm`, `xi_mm` | matter power spectrum *P*(*k*), matter correlation function ξ(*r*) | `LCDM`, `fRn1` | 0, 0.25 |
| `xi_mm_smallr` | matter ξ(*r*) at 0.35–3.2 Mpc/*h* (used by the halo emulators) | `LCDM`, `fRn1` | 0.25 |
| `b_cum`, `b_diff` | halo bias above a mass threshold, *b*(>*M*), and in mass bins, *b*(*M*) | `LCDM`, `fRn1` | 0.25 |
| `r_ab` | cross-correlation coefficient of pairs of mass-threshold samples | `LCDM`, `fRn1` | 0.25 |
| `env_bias_ratio` | bias of haloes in each environment quartile relative to all haloes of the same mass | `LCDM`, `fRn1` | 0.25 |
| `halo_dispersion` | internal velocity dispersion of haloes: its median and halo-to-halo scatter against halo mass | `LCDM`, `fRn1` | 0.25 |
| `b_nbar_pt` (also `b_nbar`) | linear bias of 28 halo samples selected by number density | `LCDM`, `fRn1` | any from 0.25 to 1.00 (`b_nbar`: 0.25) |
| `xi_hh_nbar_pt` (also `xi_hh_nbar`) | halo correlation function of the pairs of those samples | `LCDM`, `fRn1` | any from 0.25 to 1.00 (`xi_hh_nbar`: 0.25) |
| `xi_hh_massbin` | halo correlation function in mass bins (converted from the above) | `LCDM`, `fRn1` | any from 0.25 to 1.00 |
| `vel_nbar_pt_<moment>` | pairwise velocity moments of the density-selected samples: `m10`, `c20`, `c02`, `m30`, `m12`, `c30`, `c12`, `m40`, `m22`, `m04`, `c40`, `c22`, `c04` | `LCDM`, `fRn1` | any from 0.25 to 1.00 |
| `vel_massbin_<moment>` | the same velocity moments in mass bins | `LCDM`, `fRn1` | any from 0.25 to 1.00 |
| `vel_massbin_onesided` (also `vel_nbar_pt_onesided`, `vel_nbar_pt_onesided_second`) | one-sided velocities of halo pairs, in mass bins and for the density-selected samples: the mean velocity of each member of a pair towards its partner and its mean square velocity along and across the pair | `LCDM`, `fRn1` | 0.25 |

`haloemu list` prints every released key. Where a key is served at "any"
redshift from 0.25 to 1.00, pass the redshift itself (for example 0.6): the
emulators were trained at *z* = 0.254, 0.505, 0.748 and 0.999 and are
interpolated in between. The *f(R)* emulators of the mass
function and of matter clustering predict the ratio to ΛCDM and multiply it by
the ΛCDM emulator. The emulators of the density-selected halo samples
(`*_pt`) emulate a small-scale correction to a one-loop perturbation-theory
prediction; their perturbation-theory inputs come from a further emulator
(`tabemu_pt`) by default.

## Parameters

`theta` is a list of raw parameter values in this order:

| Gravity | `theta` |
|---|---|
| `LCDM` | `[Omega_m, h, n_s, S_8]` |
| `fRn1` | `[Omega_m, h, n_s, S_8, logf_R0]` |

Pass *S*₈ = σ₈ (Ω_m / 0.3)^½, not σ₈, and `logf_R0` = log₁₀|*f*_R0|.
The training cosmologies span:

| Parameter | Minimum | Maximum |
|---|---|---|
| Ω_m | 0.15 | 0.445 |
| *h* | 0.596 | 0.795 |
| *n*_s | 0.94 | 0.989 |
| *S*₈ | 0.65 | 0.945 |
| log₁₀\|*f*_R0\| | −7.0 | −4.05 |

Predictions outside this range are extrapolations.

## Install

```bash
git clone https://github.com/chzruan/haloemu.git
cd haloemu
pip install -e .
haloemu download        # the trained emulator files: one archive of 936 MB
```

The trained emulator files are not kept in the git repository. `haloemu
download` fetches them from the GitHub release of the installed version,
checks every file against its recorded checksum and puts them in
`haloemu/artifacts/`. To keep them elsewhere, use `haloemu download --dest
<folder>` and set `HALOEMU_ARTIFACTS=<folder>` before importing `haloemu`.
`haloemu check` repeats the checks at any time.

Requirements: Python ≥ 3.10 and the packages in `pyproject.toml`, all on PyPI.
The release was run and checked with Python 3.14 only, with numpy 2.3,
scipy 1.16, jax 0.7.2, tinygp 0.3.0,
scikit-learn 1.8, colossus 1.3.10, velocileptors 3.1, camb 1.6.5 and
mcfit 0.0.22. The emulators are stored as Python pickles: they need numpy ≥ 2,
and very different library versions may fail to load them.

## Quick start

```python
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")   # no GPU probe
from haloemu import get_registry

reg = get_registry()
theta = [0.31, 0.677, 0.967, 0.83]                          # Omega_m, h, n_s, S_8

n  = reg.predict("hmf",   "LCDM", 0.25, theta)               # n(>M)
pk = reg.predict("pk_mm", "LCDM", 0.25, theta)               # P(k)
xi = reg.predict("xi_mm", "fRn1", 0.25, theta + [-5.0])      # xi(r), log10|f_R0| = -5
b  = reg.predict_mass("b_cum", "LCDM", 0.25, theta, [13.0, 13.5, 14.0])   # b(>M) at log10 M
```

From the shell:

```bash
haloemu predict xi_mm --gravity fRn1 --redshift 0.25 --theta 0.31,0.677,0.967,0.83,-5
```

The output grids, shapes and units of each key are described in
[`docs/guides/predicting.md`](docs/guides/predicting.md) and in the pages under
[`docs/properties/`](docs/properties/).

## Accuracy and limits

The accuracy of each emulator, measured on simulations left out of its
training and on the 100-realisation fiducial runs, is given in
[`docs/guides/accuracy.md`](docs/guides/accuracy.md) and on its page under
`docs/properties/`; the limits of use are collected in
[`docs/guides/caveats.md`](docs/guides/caveats.md). The metadata of every
emulator (`reg.load(...).meta`, and `haloemu/manifest.json`) records its
measured accuracy, its range of validity and its training inputs. In short:

- the accuracy quoted at the fiducial cosmologies is the best case; far from
  the centre of the design expect larger errors;
- each emulator covers a bounded range of halo mass, density and separation
  set by the resolution and volume of the simulations; read its range of
  validity (its metadata and its page in `docs/properties/`) before going
  beyond it;
- below 2.03 Mpc/*h* the halo correlation function of the density-selected
  samples is one value per measurement bin.

Training an emulator needs the simulation catalogues and the measurement
package used to build the training sets, which are not public; the training
code is included for reference.

## Paper figures

The scripts that drew the figures of the paper presenting the *f(R)*
emulators are in `paper_figs/` and `haloemu/campaigns/`; [`paper_figs/README.md`](paper_figs/README.md)
lists which script draws which figure. They read simulation measurements and
MCMC chains that are not public, so they are a record of how the figures were
made rather than something to rerun.

## Citation

If you use these emulators, please cite the paper describing them
(reference to be added).

## License

MIT; see [`LICENSE`](LICENSE).
