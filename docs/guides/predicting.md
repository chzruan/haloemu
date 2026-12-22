# Predicting

`hmf` now loads the strict default through ordinary `get_registry()`.
For metadata checks, bounded mass predictions and explicit historical raw
replay, use the [HMF guide](../hmf-clean-retrain.md). The recipe `b_diff`
uses the stored historical raw HMF it was validated with, fixed by its
recorded checksum; the result's `hmf_dependency` names it.

!!! note "Removed on 2026-11-12"
    The old xi_hh emulators (`xi_hh`, `xi_hh_nbar` and their parts), `b_nbar_k0` and the pairwise-velocity
    emulators (`vel_<moment>`, `vel_nbar_<moment>`, `vel_binned`) are no longer served. The git tag `v0.2.0` is the
    last state with them. The halo correlation function is served by the
    [PT-backbone threshold emulators](../properties/pt-backbone.md), since 2026-11-12 under the plain labels
    `b_nbar` and `xi_hh_nbar` too ([not the emulators those labels named before](../properties/pt-backbone.md#the-plain-labels)).

One call does everything: `reg.predict(property, gravity, redshift, theta, **kw)`.

```python
import os; os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np
from haloemu import get_registry
reg = get_registry()

th  = [0.31, 0.677, 0.967, 0.83]          # LCDM
th5 = [0.31, 0.677, 0.967, 0.83, -5.0]    # fRn1
```

## One-liner per property

```python
n   = reg.predict("hmf",   "LCDM", 0.25, th)    # (1, 23)  n(>M), (Mpc/h)^-3
n6  = reg.predict("hmf",   "LCDM", 0.6, th)     # (1, 18)  hmf at any true redshift from 0.25 to 1.00
b   = reg.predict("b_cum", "LCDM", 0.25, th)    # (1, 30)  b(>M)   (fRn1: 31)
pk  = reg.predict("pk_mm", "LCDM", 0.25, th)    # (1, 147) P(k), (Mpc/h)^3
xi  = reg.predict("xi_mm", "LCDM", 0.25, th)    # (1, 113) xi(r), SIGNED
rab = reg.predict("r_ab",  "LCDM", 0.25, th)    # (1, 30, 30) threshold-pair matrix
bd  = reg.predict("b_diff", "LCDM", 0.25, th)   # dict: x_grid, b_diff, b_err, cov, checks
bn  = reg.predict("b_nbar", "LCDM", 0.25, th)       # dict: b1E (28,) of the density-threshold samples, alpha0, ...
xn  = reg.predict("xi_hh_nbar", "LCDM", 0.25, th)   # dict: xi (406, 40) of the threshold pairs; about 0.4 s per new cosmology
                                                # (the theory inputs from the table emulator tabemu_pt since 2026-11-19;
                                                #  tables="runtime" for CAMB and velocileptors, 30-55 s)
                                                # (the same emulators and numbers as "b_nbar_pt" / "xi_hh_nbar_pt")
```

For `b_diff` with `"fRn1"`, also pass `logM_hi=14.0` for its cumulative-bias
support. The other calls accept `"fRn1"` and a 5-parameter θ. The two
density-threshold calls take one cosmology per call and return dictionaries:
[their page](../properties/pt-backbone.md) has the keys, the cost and the limits. In short: the fiducials are the best case of its accuracy; below 2.03 Mpc/*h* it is one value per measurement bin; samples sparser than the trained edge come from a mass extrapolation validated at *r* ≥ 5 Mpc/*h* only; the 28 levels are ordered densest first under `lg_nbar`; `r=` returns point values.

## Coordinates, variance, and surfaces

```python
art = reg.load(prop, gravity, z)
art.coord                                   # 1-D grid (log10M edges / k / r)
reg.predict(prop, gravity, z, th, return_var=True)   # (mean, variance) for trained emulators

# surface emulators carry extra axes:
reg.load("r_ab",   gravity, z).thresholds   # both matrix axes
```

For strict HMFs, the returned variance is conditional model uncertainty;
fRn1 excludes LCDM-base uncertainty. It is not a calibrated full prediction
error: grouped-holdout residual/model-sigma RMS is 1.97/1.74 for LCDM and
2.00/1.58 for fRn1 at z=0/0.25, with maxima up to 17.1. See the
[HMF accuracy discussion](../properties/hmf.md) for populations and limits.

## `b_cum` at arbitrary masses

```python
art = reg.load("b_cum", "LCDM", 0.25)
b = art.predict_mass(th, np.array([13.2, 14.3]))   # empirical LCDM tail above 14
```

For modified gravity, `predict_mass` stops at the artifact's trained edge;
there is no public high-mass continuation without independent screening data.

## CLI equivalent

```bash
python -m haloemu.cli predict xi_mm \
    --gravity fRn1 --redshift 0.25 --theta 0.31,0.677,0.967,0.83,-5
python -m haloemu.cli predict b_diff \
    --theta 0.31,0.677,0.967,0.83 --out b_diff.hdf5
```

## Checklist before you trust a number

1. θ in the right order, with **S_8 not σ_8** ([conventions](../concepts/registry.md#theta)).
2. θ inside the [design ranges](../concepts/registry.md#design-validity-ranges).
3. Redshift registered (z = 0.25 everywhere; z = 0 for the matter sector only).
4. For ξ/ξ_hh: respect the masks and validity windows; mind the
   [shared-seed treatment](caveats.md) (which boxes are the truth).
