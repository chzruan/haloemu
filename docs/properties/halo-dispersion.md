# Halo velocity dispersion — `halo_dispersion`

Released 2026-12-06 for ΛCDM and *f(R)* (`LCDM`, `fRn1`) at *z* = 0.25. It gives, against halo mass and
cosmology, the **median** one-dimensional velocity dispersion of a halo's bound particles and its **scatter**
from halo to halo.

Read first:

- **The dispersions are those of these simulations** (MG-GLAM, BDM haloes). Compared with AbacusSummit they
  are low, by about a third at 10^12.6 and a sixth at 10^14.6 *M*☉/*h*. Nothing here corrects that.
- **Below 10^12.4 the continued values describe the simulations' own fall of the dispersion towards low
  mass, not real haloes.**
- **The fiducial suites are a validation set, not a blind test**: they are not fitted, but the version and
  the continuation rules were chosen with them in view.

## What is emulated

For every halo of the BDM catalogues,

    x = (Vrms / sqrt 3) / V_ref(Mtot),     V_ref^2 = G Mtot / R_200m,

with `Vrms` the 3-D rms velocity of the halo's bound particles, `Mtot` the project's mass column and
`R_200m` the physical radius enclosing 200 times the mean matter density (from the mass and Ω_m). `V_ref`
is only a yardstick that removes the plain *M*^(1/3) trend. In 26 bins of log₁₀ *M*tot (12.4 to 15.0,
0.1 dex):

| quantity | definition |
|---|---|
| median | the median of *x* in the bin |
| scatter | half of ln(84th / 16th percentile) of *x* in the bin |

The scatter is that **within a 0.1-dex bin**, not at one mass: it is 3.9 per cent wider than at one mass
in the lowest bin and 0.1 per cent at 10^13.95.

## Use

```python
import os; os.environ.setdefault("JAX_PLATFORMS", "cpu")
from haloemu import get_registry
reg = get_registry()

theta = [0.3089, 0.6774, 0.9667, 0.8279, -5.0]            # Omega_m, h, n_s, S_8, logf_R0
out = reg.predict("halo_dispersion", "fRn1", 0.25, theta, log10m=[13.0, 14.0])
out["sigma_1d"]     # median 1-D dispersion [km/s], shape (cosmologies, masses)
out["scatter"]      # scatter of ln(sigma) within a 0.1-dex mass bin
out["x_err"], out["scatter_err"]                           # fractional errors

sigma = reg.predict_mass("halo_dispersion", "LCDM", 0.25, theta[:4], [13.0, 14.0])   # sigma_1d only
```

| argument | meaning |
|---|---|
| `theta` | (Ω_m, *h*, *n*_s, *S*_8) for `LCDM`, with log *f*_R0 appended for `fRn1`; one cosmology, a stack, or a mapping with those names |
| `log10m` | log₁₀ of *M*tot [*M*☉/*h*], 12.4 to 15.0; default the 26 bin centres |
| `extrapolate` | `"high"` allows masses up to 15.45, `"low"` down to 11.95, `"both"` (or `True`) both; default `False` |
| `allow_outside` | accept cosmologies outside the trained ranges (default: an error) |
| `seed_debias` | accepted and changes nothing: no seed correction is applied or needed |

The returned dictionary:

| key | content |
|---|---|
| `sigma_1d`, `sigma_3d` | median dispersion [km/s]: *x* times `v_ref`, and √3 times that |
| `x` | median of σ_1D / *V*_ref |
| `scatter` | scatter of ln σ within a 0.1-dex mass bin |
| `x_err`, `scatter_err` | fractional standard deviations: the processes' own, and outside the bin centres the rms error of the continuation rule at that distance, added in quadrature |
| `v_ref`, `log10m` | the yardstick [km/s] and the masses |
| `continued` | True outside the bin centres 12.45 to 14.95 (a continuation rule is used) |
| `extrapolated` | True outside the trained range 12.4 to 15.0 |

`predict_mass(theta, log10M, extrapolate=False, quantity="sigma_1d")` returns one quantity (`"sigma_1d"`,
`"sigma_3d"`, `"x"` or `"scatter"`) as an array. From the command line,
`haloemu predict halo_dispersion --theta ... --log10M 13,14` prints σ_1D on the trained masses.

## Method

- **Training set:** models 1-64 and 68-72 (69 cosmologies), boxes 1-5 pooled, for both gravities. The
  per-bin percentiles are stored beside the emulators (`source/design_<gravity>.npz`).
- **Gaussian processes:** in each mass bin one process over the cosmology for ln(median) and one for
  ln(scatter): Matérn-5/2 on the Euclidean distance, one length scale per parameter **shared by the 26 bins
  of a quantity**, and per bin an amplitude, an extra scatter and a constant mean.
- ***f(R)*:** the processes give the logarithm of the ratio to the ΛCDM model of the same (Ω_m, *h*, *n*_s,
  *S*_8), measured from the paired simulations. The `fRn1` entry multiplies the released `LCDM` entry, which
  it reads through the registry; the inventory of released emulators records the checksum of that file.
- **Between bin centres** the logarithms are interpolated linearly in log₁₀ *M*.
- **Outside the bin centres** the curves are continued by fixed rules, chosen by three tests of the record:

| curve | below 12.45 | above 14.95 |
|---|---|---|
| ΛCDM median | slope changing geometrically, 3 end bins | power law, 5 end bins |
| ΛCDM scatter | slope changing geometrically, 3 end bins | power law, 8 end bins |
| *f(R)* / ΛCDM, median | power law, 3 end bins, capped at 1.177 | tending to one, 3 end bins |
| *f(R)* / ΛCDM, scatter | tending to one, 3 end bins | tending to one, 3 end bins |

- **No seed correction:** the difference between boxes 1-5 and boxes 6-100 of the fiducials is consistent
  with zero, and applying it does not help.

## Accuracy

Leave-one-cosmology-out with the hyperparameters of the full fit, interior cosmologies (60 of 69 for ΛCDM,
57 for *f(R)*), rms in per cent:

| log₁₀ *M* | 12.4–13.0 | 13.0–14.0 | 14.0–14.6 | 14.6–15.0 |
|---|---|---|---|---|
| median, ΛCDM | 0.03 | 0.02 | 0.07 | 0.29 |
| median, *f(R)* | 0.08 | 0.10 | 0.17 | 0.37 |
| scatter, ΛCDM | 0.23 | 0.43 | 1.3 | 5.4 |
| scatter, *f(R)* | 0.82 | 0.89 | 1.8 | 5.0 |

Against boxes 6-25 of the fiducial suites (largest difference over the mass bins, per cent):

| suite | median, all bins | median, below 14.6 | scatter, all bins | scatter, below 14.6 |
|---|---|---|---|---|
| ΛCDM | 0.25 | 0.09 | 3.9 | 0.8 |
| F5 | 0.35 | 0.19 | 4.7 | 2.4 |
| F6 | 0.31 | 0.11 | 5.0 | 1.0 |

Continuation on request, rms error of the rule at the far ends (the record's cut test), per cent:

| | median at 11.95 | median at 15.45 | scatter at 11.95 | scatter at 15.45 |
|---|---|---|---|---|
| ΛCDM | 5.3 | 1.5 | 6.4 | 12 |
| *f(R)* | 5.2 | 2.9 | 11 | 12 |

For orientation, the ΛCDM fiducial has a median σ_1D of 83, 173, 282, 445, 689 and 965 km/s at
log₁₀ *M* = 12.45, 13.05, 13.55, 14.05, 14.55 and 14.95. F5 over ΛCDM is 1.16–1.17 up to 10^13.5, 1.10 at
10^14 and 1.01 at 10^15.

## Limits

- The three points under "Read first".
- *f(R)* below 10^12.2: one cap on the continued ratio for all field strengths puts F6 above F5 by up to
  1.7 per cent.
- At log *f*_R0 = −7 the ratio to ΛCDM is 1.010 in the lowest bin, not one; the cause is not known.
- The spread between boxes below 10^13.1 is 1.2 to 2.8 times the counting noise; the cause is not known.
- The lowest bin is 10 to 15 per cent incomplete for the largest Ω_m of the design.
- Up to about 2 per cent of the haloes below 10^13.5 lie far above the median of their bin (about three
  times the virial kinetic energy). The median and the percentile scatter do not feel them; moments of the
  distribution do.
- The dependence of the median on Ω_m steepens towards low mass; how much of that is the simulations'
  resolution is not known.
- *z* = 0.25, BDM haloes and `Mtot` only. `Vrms` is taken as written by the finder (its factor *a*/*a*_v,
  1.007 in a newer run at this redshift, is not applied).
- The cosmology check is parameter by parameter: corners of the parameter ranges are far from any training
  cosmology (the corner model 1 is 0.4 to 0.6 per cent off when left out).

## Records

| what | where |
|---|---|
| method, tests, limits, versions | `analysis/halo_dispersion_emulator_20261206_v1/README.md` |
| the release and its checks | `analysis/halo_dispersion_release_20261206_v1/README.md` |
| code | `haloemu/properties/halo_dispersion/` |
| release script | `haloemu/campaigns/halo_dispersion_release_20261206.py` |
| tests | `haloemu/tests/test_halo_dispersion.py` |

`haloemu train halo_dispersion` does not replace the released entries (they carry a release record). The
plugin's `assemble` and `build` repeat the fit from the stored tables in about three minutes and give the
released numbers exactly.
