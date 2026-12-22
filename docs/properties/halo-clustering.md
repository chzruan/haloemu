# Halo clustering — `r_ab`, and where ξ_hh is served

!!! note "The old xi_hh emulators were removed on 2026-11-12"
    USER DECISION 2026-11-12: "the current haloemu is too messy. I decide to
    firstly release the current version as a savepoint, then remove all old
    xi_hh and velocity moment emulation parts." The git tag `v0.2.0` is the
    savepoint: the last state that serves them, with this page as it stood.

## Where ξ_hh is served now

The halo correlation function is served by
[`xi_hh_nbar`](pt-backbone.md) (with the bias `b_nbar`): since 2026-11-12 these
plain labels are the PT-backbone threshold emulators `xi_hh_nbar_pt` and
`b_nbar_pt`, which stay available under their own labels. They give ξ_hh of every
pair of 28 cumulative density-threshold samples from 0.50 to 120.5 Mpc/*h*,
ΛCDM and fRn1, *z* = 0.25. Its limits are on that page: the fiducials are the
best case; one value per bin below 2.03 Mpc/*h*; the mass extrapolation for
sparser samples, validated at *r* ≥ 5 Mpc/*h* only; the 28 levels ordered
densest first under `lg_nbar`. ξ_hh in mass bins is
[`xi_hh_massbin`](pt-backbone.md#mass-bins-xi_hh_massbin), the threshold-to-bin
conversion of this emulator (since 2026-11-13). Since 2026-12-19 `xi_hh_nbar_pt`,
`b_nbar_pt` and `xi_hh_massbin` also answer at any true redshift from 0.25 to 1.00.

## Removed on 2026-11-12

| label | what it was |
|---|---|
| the emulators behind `xi_hh_nbar` (recipe) and `b_nbar` until that day, with `xi_hh_nbar_dn`, `xi_hh_nbar_excl`, `xi_hh_nbar_physexcl` | the density-threshold chain: ξ_hh of 33 cumulative density levels on 40 shells (a bias, a trained departure below 30 Mpc/*h*, a halo exclusion model below about 2 Mpc/*h*), on halocat's seed-correction release v2 |
| `xi_hh` (recipe) | the chain converted to mass bins by the mixed difference of pair counts |
| `xi_hh_smallr`, `xi_hh_bin_smallr`, `xi_hh_excl` | the mass-threshold emulators of 2026-07 (small-*r* departure, bin-level route, exclusion reconstruction) |
| `b_nbar_k0` | the *k* → 0 bias at the 33 density levels |

The two labels `xi_hh_nbar` and `b_nbar` are in use again, for different
emulators with a different dictionary ([what differs](pt-backbone.md#the-plain-labels)).
The dated study folders under `analysis/` and the figure scripts under
`paper_figs/` and `slides/` that call these labels are records; they run on
a checkout of `v0.2.0` only.

## `r_ab` — halo–matter cross-correlation coefficient (trained)

```python
rab = reg.predict("r_ab", "LCDM", 0.25, [0.31, 0.677, 0.967, 0.83])   # (1, 30, 30)
art = reg.load("r_ab", "LCDM", 0.25)
art.thresholds   # both matrix axes (log10M thresholds)
```

- **Output**: `(1, 30, 30)` threshold-pair matrix on the `b_cum` grid.
- Used as a stochasticity / validity guard for `b_diff`.

## Redshift

Registered at **z = 0.25** only.
