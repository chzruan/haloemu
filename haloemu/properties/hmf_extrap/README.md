# hmf_extrap — high-mass HMF extrapolation products

Per-(gravity, node, snapshot) posterior-predictive halo mass functions
extending the DEGRACE measurements to log10M = 16, built by the
campaign documented in `doc/hmf_extrapolation_spec.md`. **Everything is
fixed-redshift** (2026-09-03 decision): a product is served at its
stored snapshot label only — there is no interpolation in z.

## The call annyun's HOD integrals consume

```python
from haloemu.properties.hmf_extrap.products import load_model

model = load_model()                 # reads degrace_pilot/hmf/extrap/hmf_extrap.h5
dndlnm = model.hod_adapter("design_m59", 0.25, gravity="LCDM")

import numpy as np
lnm = np.log(10.0) * np.linspace(11.5, 15.8, 200)   # ln(M / [Msun/h])
values = dndlnm(lnm)                 # dn/dlnM in (Mpc/h)^-3
```

Unit conventions: masses in `ln(M / [Msun/h])` (natural log — log10M
appears only in files and figures), output `dn/dlnM` in `(Mpc/h)^-3`
per unit lnM, comoving volume. Valid for log10M in [11, 16]; requests
outside raise rather than extrapolate. `z` must be one of the node's
stored snapshot labels (`model.redshifts(gravity, node)`), else the
call raises — by design.

Other entry points:

```python
model.dndlnM(lnm, "design_m59", 0.25, gravity="fRn1", variant="p84")
model.n_gt(np.array([10**14.5]), "fid_gr", 0.25)     # trapezoid of the curve
model.n_gt_table("fid_gr", 0.25, variant="median")   # stored draw-coherent n(>M)
model.nodes("fRn1"); model.redshifts("LCDM", "design_m01")
```

Bands: `p16/median/p84` are quantiles of the same 300 posterior draws
for `dndlnM` and `n_gt` (coherent). ΛCDM curves are the GP anchored
ratio over the per-node Tinker08 reference; fRn1 curves multiply the
paired ΛCDM product by a screening-form-mean GP ratio (spec §4 notes).
