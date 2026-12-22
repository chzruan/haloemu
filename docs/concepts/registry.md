# The registry

The registry is the single front door. Everything is addressed by a key
`(property, gravity, redshift)`; there is exactly one trained emulator per key.

```python
from haloemu import get_registry
reg = get_registry()
reg.predict(prop, gravity, z, theta, **kw)   # the only call you usually need
```

For HMF, these default calls serve strict at z = 0 and at any redshift from
0.25 to 1.00, for both gravities. Check loaded metadata `default_cleaning` and `default_route`
are `strict`; restart cached processes after installing the updated models.
Explicit roots select separate registries and may retain old artifacts.
See [the HMF guide](../hmf-clean-retrain.md) for support and consumer limits.

Existing HMF-dependent recipes have an explicit exception to default
ingredient selection: `component="historical_raw"`, `cleaning="raw"`,
`route="legacy"` retains each recipe's original checksum. Use
`reg.load_dependency(consumer, "hmf", gravity, z)` for manual composition.
It verifies that pin against the preserved component in the hashed strict
router; it never selects raw because a strict call failed. Derived results
and trained consumer metadata expose `hmf_dependency`. Direct HMF loads
and predictions remain strict.

Strict HMF sidecars also carry a manifest `meta_sha256`. Both `load` and
`check` verify it, and the router cross-checks scientific metadata against
its fitted component and recorded pickle contract. Sidecar edits cannot
relabel its estimator, units, release status, components or route support.

## Keys

The canonical key string is `"<property>/<gravity>/z<z:.2f>"`, e.g.
`"hmf/LCDM/z0.25"`. On disk:

```
haloemu/artifacts/<property>/<gravity>/z<z:.2f>/{emulator.pkl, meta.json}
```

indexed by `haloemu/manifest.json`. List everything:

```python
for e in reg.list():
    print(e["key"], e["kind"], e.get("accuracy"))
```

### Redshift snapping

Float redshifts are snapped to the nearest registered key within `Z_TOL = 0.005`
— there is no exact-float matching. Currently registered redshifts:

- **z = 0.25** — all properties, both gravities.
- **z = 0.00** — the matter sector only (`hmf`, `pk_mm`, `xi_mm` × `{LCDM, fRn1}`).
  `r_ab`, the bias emulators and the PT threshold emulators are not
  registered at z = 0.

- **z = 0.50, 0.75, 1.00** — `hmf_node` only: the mass function emulators trained
  at z = 0.5054, 0.7482 and 0.9990, ingredients of `hmf` (do not call them for
  predictions).

A redshift with no registered emulator within tolerance raises `FileNotFoundError`,
with one exception: `hmf` from z = 0.25 to 1.00 is interpolated between its trained
redshifts (since 2026-12-17). There z is the true redshift and is not snapped; see
[the HMF page](../properties/hmf.md#any-redshift-from-025-to-100).

## Two kinds of entry

The registry treats two plugin kinds uniformly through `predict()`:

- **`trained`** — a pickled emulator carrying weights. Its `depends` are
  *train-time* data dependencies: if the upstream `halocat` product changes, you
  retrain. `predict()` calls the emulator's `predict(theta, **kw)`.
- **`derived`** — a recipe with no weights (`b_diff`, `hmf_extrap`, and the plain labels `b_nbar`, `xi_hh_nbar`, which forward to the PT threshold emulators). Its `depends_on`
  emulators are resolved through the registry at predict time and combined by
  `plugin.derive()`. Predict-time recipe deps are pinned to the upstream
  emulator's content hash, so an upstream change forces re-recording the checksum + re-validating.

`MGBoostEmulator` (the *f(R)* boosts) is a trained emulator that *embeds and checksum-fixes*
its ΛCDM base emulator — see [Representations](representations.md).

External dependencies (e.g. **colossus** for the EH98 baseline of
`pk_mm`/`xi_mm`) are recorded in the manifest but never resolved by the registry;
you supply them in the env. `b_diff` no longer has any — its *n̄* comes from the
in-suite `hmf` emulator (the freyja→hmf swap, accepted after testing).

## θ — parameter vectors {#theta}

The `theta` argument is a raw parameter vector in a fixed order:

| Gravity | `theta` |
|---|---|
| `LCDM` | `[Omega_m, h, n_s, S_8]` |
| `fRn1` | `[Omega_m, h, n_s, S_8, logf_R0]` |

!!! danger "Pass S_8, not σ_8"
    `S_8 = sigma_8 * sqrt(Omega_m / 0.3)`. The GR fiducial σ₈ = 0.8159 gives
    S_8 = 0.827914. Passing σ_8 silently produces a wrong (but plausible)
    prediction.

`logf_R0` is `log10(|f_R0|)` for the *f(R)* *n* = 1 model.

### Design (validity) ranges

Validation scope depends on the property and its recorded evidence. Outside
the design bounds, strict HMF rejects requests; other GPs may extrapolate
with their documented limitations.

| Parameter | Range |
|---|---|
| `Omega_m` | [0.15, 0.445] |
| `h` | [0.596, 0.795] |
| `n_s` | [0.94, 0.989] |
| `S_8` | [0.65, 0.945] |
| `logf_R0` | [−7, −4.05] |

### Known θ vectors

```python
from halocat.cosmology import get_cosmology, theta_keys

keys = theta_keys("fRn1")                              # ordered parameter names
th_f5 = [get_cosmology("fRn1",  0)[k] for k in keys]   # F5n1 fiducial (logf_R0=-5)
th_f6 = [get_cosmology("fRn1", -1)[k] for k in keys]   # F6n1 fiducial (logf_R0=-6)
# LCDM fiducial: get_cosmology("LCDM", 0); design models: imodel 1..64.
```

The two *f(R)* fiducials (`imodel 0` = F5n1, `-1` = F6n1) each have 100 measured
boxes and serve as the sharp out-of-sample references.

## Artifact introspection

```python
art = reg.load(prop, gravity, z)        # the unpickled trained emulator
art.coord                               # 1-D coordinate grid (log10M / k / r)
art.theta_keys                          # the parameter names this emulator expects
reg.entry(prop, gravity, z)["accuracy"] # the manifest accuracy block
reg.predict(prop, gravity, z, theta, return_var=True)  # (mean, variance)
```

Surface emulators carry extra axes: `r_ab` has `art.thresholds` (both matrix
axes).
