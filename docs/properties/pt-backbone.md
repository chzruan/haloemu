# PT-backbone threshold emulators — `b_nbar_pt`, `xi_hh_nbar_pt` (the plain labels `b_nbar`, `xi_hh_nbar`)

!!! note "The plain labels `b_nbar` and `xi_hh_nbar` (2026-11-12)"
    USER DECISION 2026-11-12: these two emulators are haloemu's default bias and halo correlation function of
    density-threshold samples. `reg.predict("b_nbar", ...)` and `reg.predict("xi_hh_nbar", ...)` return the
    dictionaries of `b_nbar_pt` and `xi_hh_nbar_pt` (the same numbers, keywords, refusals and cost) with one
    more entry, `validity["plain_label"]`. The `_pt` labels stay; the emulator objects are loaded under them
    (`reg.load("xi_hh_nbar_pt", ...)`; a plain label has no file of its own).
    **They are not the emulators these labels named until that day** (the removed density-threshold chain,
    git tag `v0.2.0`): [what differs](#the-plain-labels).

!!! note "Since 2026-12-19: any redshift from 0.25 to 1.00"
    User's decisions of 2026-12-19. `b_nbar_pt` and `xi_hh_nbar_pt` answer at any **true** redshift from 0.25 to
    1.00: `reg.predict("xi_hh_nbar_pt", "fRn1", 0.6, theta)`. Within 0.005 of 0.25 the emulators described on
    this page answer, unchanged in every number. Emulators trained at *z* = 0.5054, 0.7482 and 0.9990 answer at
    those redshifts, and in between ξ, *b*₁ and α₀ are interpolated in the scale factor through the four. The
    plain labels `b_nbar` and `xi_hh_nbar` stay at *z* = 0.25; the velocity moments of the threshold samples answer
    at any redshift from 0.25 to 1.00 too since 2026-12-21 (emulators trained at the same three redshifts, and in
    between every moment about zero interpolated with the same curve:
    [velocity page](pt-velocity.md#between-the-trained-redshifts-interpolation-released-2026-12-21)); the mass-bin
    velocity labels follow since later that day
    ([velocity page](pt-velocity.md#mass-bins-at-other-redshifts-z-025-to-100-released-2026-12-21)). The mass-bin label
    `xi_hh_massbin` is served at the same redshifts since later that day:
    [mass bins at other redshifts](#mass-bins-at-other-redshifts-z-025-to-100-since-2026-12-19).
    [What is served, the accuracy and the known limits](#other-redshifts-z-025-to-100-released-2026-12-19).
    Record: `analysis/pt_backbone_redshift_release_20261219_v1/`.

!!! note "Since 2026-11-19 the theory inputs come from the table emulator `tabemu_pt` by default"
    USER 2026-11-19: "transplant the table emulator into haloemu". Both emulators need theory inputs at the
    cosmology: the linear *P*(*k*) of the bias anchor and, for ξ_hh, the one-loop LPT tables. Until
    2026-11-19 they were built at run time (CAMB, velocileptors: about 5 s and 30-55 s per new cosmology).
    They now come from `tabemu_pt`, ptbackbone's emulator of exactly these inputs: a prediction at a new
    cosmology takes about 0.05 s (`b_nbar_pt`) and 0.4 s (`xi_hh_nbar_pt`). This is the default
    (`tables="emulated"`), as in ptbackbone. `tables="runtime"` keeps the run-time path with its numbers.
    The default numbers differ from the run-time ones by the table emulator's error: at most 0.007 per cent
    in *b*₁, 0.02-0.03 per cent rms in ξ over held-out cosmologies (largest 0.8 per cent). The trained files
    and weights are unchanged. [The table emulator](#the-table-emulator-tabemu_pt);
    [what changed](#what-changed-on-2026-11-19-the-table-emulator). Record:
    `analysis/pt_backbone_tabemu_release_20261119_v1/`.

!!! note "The fRn1 entries updated on 2026-11-15: thr-v2.3 + smallscale-v8"
    Since 2026-11-15 the fRn1 entries of both labels serve ptbackbone's bias
    emulator thr-v2.3 and small-scale emulator smallscale-v8 (copied at
    commit 8af1891; no git tags). The f(R) *b*₁ of thr-v2.1 was rough across
    the 28 nested levels (second differences of ln *b*₁ 4-30 times the ΛCDM
    emulator's: the four principal components of the f(R) ratio emulator
    carried the fits' level-to-level noise); thr-v2.3 makes each component a
    cubic in lg *n*, and smallscale-v8 reruns the f(R) small-scale fits and
    emulator with it. At F5 the rms second difference of ln *b*₁ along the
    levels fell from 15 × 10⁻³ to 0.8 × 10⁻³ (F6: 3.0 to 0.75; the ΛCDM
    emulator 0.5); *b*₁ itself moved by up to 2.5 per cent at F5 / F6. The ΛCDM entries
    serve the same two trained files and the same numbers as on 2026-11-12
    (smallscale-v8's ΛCDM emulator is v6's file, byte for byte); they were
    released again only because the copied code they record changed. Record:
    `analysis/pt_backbone_threshold_release_20261115_v1/`;
    [what changed](#what-changed-on-2026-11-15-frn1).

!!! note "Trained outside haloemu (ptbackbone); ΛCDM and fRn1, *z* = 0.25; replaced on 2026-11-12"
    The two emulators were trained in the ptbackbone repository
    (`ptbackbone`; on 2026-11-12 commit
    60c4046, git tags `thr-v2.1` and `smallscale-v6`; the fRn1 entries since
    2026-11-15 thr-v2.3 and smallscale-v8) and released into the suite with their
    trained files, checksums and the copied evaluation code
    (`haloemu/properties/pt_backbone/`). USER REQUEST 2026-11-12: "Transplant
    the current xi_hh emulators (large scale PT + small scale spline + mass
    extrapolation) to haloemu". They replace the versions of 2026-11-08
    (thr-v1.2 / thr-v1.4, large scales only) under the same labels. The `pt`
    in the label told them apart from haloemu's own `b_nbar` and
    `xi_hh_nbar`; those were removed the same day (USER DECISION; the git
    tag `v0.2.0` has them), so these two are now the only xi_hh emulators
    of the suite, and since that evening the plain labels serve them.
    Record:
    `analysis/pt_backbone_threshold_release_20261112_v1/`. The mass-bin PT
    emulators and the two combined recipes were removed the same day:
    [what was removed](#removed-on-2026-11-12).

The halo samples are cumulative density thresholds: the *n* densest haloes
per volume, halocat's rank levels 32 ... 5, 28 levels at
lg *n* = −2.905 ... −5.542 in steps of 0.0977 dex (mass cuts from
log₁₀*M* ≈ 12.53 to 14.40 at the fiducial). `b_nbar_pt` serves the Eulerian
bias *b*₁ of each sample and the counterterm amplitude α₀ of the
perturbation-theory fit. `xi_hh_nbar_pt` serves ξ_hh of every pair of
samples (406 pairs, all *i* ≤ *j*) from 0.50 to 120.5 Mpc/*h*:

    ξ = T A ξ_ref + (1 − T) ξ_PT,   T = 1 below 40, 0 above 50 Mpc/h,   floored at −1

with ξ_PT the one-loop LPT backbone at the emulated *b*₁ and α₀
(ξ_PT = β_i T β_j + α₀ C − 1, β = (1, *b*₁ − 1, *b*₂^L(*b*₁ − 1), 0, 0)),
ξ_ref = *w* ξ_PT + (1 − *w*) *b*_i *b*_j ξ_lin (*w* from 0 at 3 to 1 at
10 Mpc/*h*) and A the emulated small-scale factor. Samples sparser than the
trained edge are served by the mass extrapolation.

```python
import os; os.environ.setdefault("JAX_PLATFORMS", "cpu")
from haloemu import get_registry
reg = get_registry()
th = [0.3089, 0.6774, 0.9667, 0.827914]            # LCDM: Omega_m, h, n_s, S_8
th5 = [0.3089, 0.6774, 0.9667, 0.827914, -5.0]     # fRn1: + log10 |f_R0|

b = reg.predict("b_nbar_pt", "LCDM", 0.25, th)      # ONE cosmology; about 0.05 s (the anchor's P(k) from tabemu_pt)
b["lg_nbar"], b["levels"]        # the 28 levels (densest first) and halocat's rank levels 32 ... 5
b["b1E"], b["b1E_err_frac"]      # the Eulerian threshold bias and its held-out fractional error (an upper bound)
b["alpha0"], b["alpha0_err"]     # the counterterm amplitude
b["validity"]                    # versions, training set, seed correction, windows, accuracy sentences

sub = reg.predict("b_nbar_pt", "fRn1", 0.25, th5, lg_nbar=[-3.0, -4.5, -5.5])   # inside the range: interpolated in lg n
ext = reg.predict("b_nbar_pt", "fRn1", 0.25, th5, lg_nbar=[-5.8, -6.2], extrapolate=True)   # opt-in, see below

x = reg.predict("xi_hh_nbar_pt", "fRn1", 0.25, th5)  # ONE cosmology; about 0.4 s (the backbone tables from tabemu_pt)
x["xi"]                          # (406, 40): the pairs x["pair_i"], x["pair_j"] into x["lg_nbar"], j the sparser
x["xi_hh"]                       # (28, 28, 40) the symmetric cube
x["r"], x["r_edges"]             # 40 shell centres 0.566-118 Mpc/h, 41 edges 0.50-120.5; bin averages
x["ok"]                          # (406,) False where a pair has no small-scale curve at this cosmology (xi NaN below 50.5)
x["b1E"], x["alpha0"], x["growth"], x["validity"]

p = reg.predict("xi_hh_nbar_pt", "LCDM", 0.25, th, r=[1.0, 5.0, 20.0, 80.0])      # point values, (406, 4)
s = reg.predict("xi_hh_nbar_pt", "LCDM", 0.25, th, lg_nbar=[-3.1, -5.5424, -6.0])  # chosen samples; -6.0 is extrapolated
s["xi"], s["pair_i"], s["pair_j"], s["extrapolated"], s["lg_mass_cut"], s["validity"]["extrapolation"]

x["validity"]["theory_inputs"]   # where the tables and the anchor's P(k) came from (the table emulator and its sha256)
xr = reg.predict("xi_hh_nbar_pt", "fRn1", 0.25, th5, tables="runtime")   # the run-time path: CAMB, velocileptors; 30-55 s
```

## The plain labels

Since 2026-11-12 (USER DECISION) the labels `b_nbar` and `xi_hh_nbar` are served by these emulators:

```python
b = reg.predict("b_nbar", "LCDM", 0.25, th)          # the dictionary of b_nbar_pt
x = reg.predict("xi_hh_nbar", "fRn1", 0.25, th5)     # the dictionary of xi_hh_nbar_pt
x["validity"]["plain_label"]                         # label, served_by, since, what differs from the removed emulator
```

They are recipes without numbers of their own (`haloemu/properties/threshold_default.py`): each forwards the call with
every keyword and adds `validity["plain_label"]`. Their inventory entries record the checksum of the emulator file they
serve. Record: `analysis/xi_hh_nbar_default_20261112_v1/`.

The labels carried other emulators until 2026-11-12, the density-threshold chain removed that day (git tag `v0.2.0`).
Code written for it must be adapted:

| | the removed chain (`v0.2.0`) | now |
|---|---|---|
| levels | 33, ordered sparsest first, under `log10_nbar` | 28 trained levels, ordered **densest first**, under `lg_nbar`; sparser samples by the mass extrapolation on request (`lg_nbar=`) |
| ξ in the dictionary | the cube `xi_hh[i, j, r]` | `xi` per pair (`pair_i`, `pair_j`) and the cube `xi_hh` |
| radii | the 40 shell centres only; `r=` selected shells and returned their bin values | the 40 shells by default; `r=` now returns **point values** at any radius. At the shell centres these differ from the shell values by up to 1.5 per cent at 2-10 Mpc/*h*, 0.6 at 10-50 and 2-3 beyond 50 Mpc/*h* (none below 2.03), so an old call with `r=` runs and returns another quantity |
| below about 2 Mpc/*h* | a halo exclusion model | one value per measurement bin below 2.03 Mpc/*h* |
| `b_nbar` | a trained emulator of the 30-60 Mpc/*h* correlation bias, returned as an array | a dictionary with the Eulerian bias `b1E` of the PT fit |
| seed correction of the training data | halocat release v2 | release v3.1 |
| cost at a new cosmology | seconds | since 2026-11-19 about 0.05 s (`b_nbar`) and 0.4 s (`xi_hh_nbar`) with the table emulator (the default); with `tables="runtime"` about 5 s and 30-55 s, then cached |

## Keys, output and grids

| key | output | radii | density grid |
|---|---|---|---|
| `b_nbar_pt` | dict: `lg_nbar`, `levels`, `n_halo_per_box`, `b1E`, `b1L`, `b1E_err_frac`, `alpha0`, `alpha0_err`, `extrapolated`, `lg_mass_cut`, `validity`, `theta`, `route` | — | 28 levels lg *n* = −2.905 ... −5.542 (0.0977 dex; rank levels 32 ... 5); `lg_nbar=` any densities inside the range (a point within 0.003 dex of a level is that level); sparser, down to −7.5, only with `extrapolate=True` |
| `xi_hh_nbar_pt` | dict: `xi` `(n_pair, n_r)`, `xi_hh` `(n_sample, n_sample, n_r)`, `ok`, `pair_i`, `pair_j`, `pair_keys`, `r`, `r_edges`, `kind`, `lg_nbar`, `levels`, `b1E`, `b1E_err_frac`, `alpha0`, `alpha0_err`, `extrapolated`, `clipped_level_lg_nbar`, `lg_mass_cut`, `growth`, `validity` | default: the 40 shells of halocat's density product, edges 0.50 ... 120.5 Mpc/*h* (14 logarithmic to 13.14, 10 of 2.736 to 40.5, 16 of 5), *r*²-weighted bin averages, centres the arithmetic means; `r=`: point values at any 0.50 ≤ *r* ≤ 300 Mpc/*h* | default the 28 levels (406 pairs); `lg_nbar=[...]`: each a trained level (within 0.003 dex) or sparser than −5.542, down to −7.5; `pairs=(i, j)` picks pairs of the requested samples |

- θ = (Omega_m, *h*, *n*_s, *S*_8) for ΛCDM and (Omega_m, *h*, *n*_s, *S*_8, log₁₀|*f*_R0|)
  for fRn1, *S*_8 = σ_8 √(Omega_m/0.3). One cosmology per call. Outside the
  training design the emulators raise, as ptbackbone does (no extrapolation
  in θ): Omega_m 0.15-0.4453, *h* 0.5964-0.7953, *n*_s 0.94-0.9892,
  *S*_8 0.65-0.9453, log₁₀|*f*_R0| −7 ... −4.047.
- `tables=` chooses the source of the theory inputs: `"emulated"` (the default since 2026-11-19: the table
  emulator `tabemu_pt`) or `"runtime"` (CAMB and velocileptors; `"exact"`, ptbackbone's word, means the same).
  For `b_nbar_pt` it chooses the linear *P*(*k*) of the bias anchor, for `xi_hh_nbar_pt` also the backbone
  tables. The plain labels and `xi_hh_massbin` pass it on. See
  [Theory inputs and cost](#theory-inputs-and-cost).
- `b_nbar_pt` always returns its errors (`return_var` is inert);
  `xi_hh_nbar_pt` serves no variance of ξ (`return_var=True` raises).
  `b1E_err_frac` is the held-out rms per level over the interior training
  cosmologies against their own fits: an upper bound at the centre of the
  design, not a calibrated error, and it does not include an error common to
  all training cosmologies.
- Below 2.03 Mpc/*h* the product is one value per measurement bin (six bins
  from 0.50). Point values there are interpolated in ln *r* between the bin
  values (an approximation: their bin average is not exactly the bin value);
  above 50.5 Mpc/*h* point values are ξ_PT.
- `seed_debias` is accepted and inert (see [Seed treatment](#seed-treatment)).
- The CLI prints the keys of these dicts and, with `--out`, saves their arrays and numbers (not the `validity` record); use Python calls for the rest.
- The arrays of a result are copies (since 2026-11-13): changing them in place does not touch the emulator.

## What changed on 2026-11-19 (the table emulator)

USER 2026-11-19 ("transplant the table emulator into haloemu"). The trained files and weights of both labels are
unchanged; their entries were released again because the copied code they record changed and the default path changed.

| | until 2026-11-19 | since 2026-11-19 |
|---|---|---|
| the linear *P*(*k*) of the bias anchor | CAMB at every new cosmology (about 5 s) | the table emulator `tabemu_pt` (milliseconds); CAMB with `tables="runtime"` |
| the backbone tables of `xi_hh_nbar_pt` | CAMB, velocileptors, the lattice correction, at every new cosmology (30-55 s) | `tabemu_pt` (about 20 ms); the run-time path with `tables="runtime"` |
| a prediction at a new cosmology | about 5 s (`b_nbar_pt`), 30-55 s (`xi_hh_nbar_pt`) | about 0.05 s and 0.4 s |
| the numbers | | the default differs from the run-time path by the table emulator's error ([its accuracy](#the-table-emulator-tabemu_pt)); `tables="runtime"` and `predict_from_tables` give the numbers of the earlier releases |
| `predict_from_tables(theta, tables)` | the given tables, the CAMB anchor | the same |
| predict-time dependencies | none on other released emulators | `tabemu_pt` (pinned in each entry; `Registry.check()` reports a later change of it) |
| new in the dictionaries | | `validity["theory_inputs"]` (the source of the tables and of the anchor's *P*(*k*), the table emulator's sha256); `validity["route_selection"]["tables"]` is `"emulated"` on the default path |
| the recipes `b_nbar`, `xi_hh_nbar`, `xi_hh_massbin` | the run-time path | the default with their ingredients; they pass `tables=` on; their pins were moved to the files released again |
| copied code | ptbackbone 8af1891 | `thrbias.py`, `smallscale_predict.py`, `smallscale_model.py` copied again at ptbackbone 2472e67 (the anchor's source, `Tables.from_inputs`, `XiHH`'s default source), and the four `tabemu_*.py` modules |

Record: `analysis/pt_backbone_tabemu_release_20261119_v1/` (README, `reproduction.json`).

## What changed on 2026-11-15 (fRn1)

USER 2026-11-15 ("go ahead with v5 and item 4"; item 4 = ptbackbone's physics review of velthr v4, P-2). Only the fRn1
entries changed; the ΛCDM entries serve the same files and numbers (their `validity` names the new versions and commit).

| | 2026-11-12 | 2026-11-15 |
|---|---|---|
| `b_nbar_pt` fRn1 | thr-v2.1: the anchored ΛCDM emulator × a ratio emulator of four principal components that carried the fits' level-to-level noise | thr-v2.3: the same, each component a cubic in lg *n* (`smooth_deg = 3`; ptbackbone `reports/EMU_thr_v23/DECISION_RULE.md`); the ΛCDM part and α₀ unchanged |
| `xi_hh_nbar_pt` fRn1 | smallscale-v6 | smallscale-v8: the f(R) small-scale fits and the f(R) emulator rerun with thr-v2.3 (v6's recipe) |
| `b_nbar_pt`, `xi_hh_nbar_pt` ΛCDM | thr-v2.1 + smallscale-v6 | the same two files and numbers, labelled thr-v2.1 + smallscale-v8 (smallscale-v8's ΛCDM emulator is v6's file) |
| rms second difference of ln *b*₁ along the 28 levels (× 10⁻³), F5 / F6 / training models 12, 60 | 14.8 / 3.0 / 4.7 / 10.8 | 0.82 / 0.75 / 1.10 / 1.20 (the ΛCDM emulator: 0.50 at its fiducial) |
| *b*₁ at F5 / F6, rms change over the levels (largest), per cent | | 0.73 (2.48) / 0.52 (1.77); the sparse levels move most |
| ξ at F5 / F6 (stored tables), median pair change, per cent, at 2-10 / 10-30 / 30-50 / 50-120 Mpc/*h* | | 0.24 / 0.19 / 0.30 / 0.56 and 0.58 / 0.31 / 0.40 / 0.28 |
| ξ at F5 / F6 below 2.03 Mpc/*h* | | 9 and 21 per cent (median pair), almost all in the first two shells (0.50-0.80 Mpc/*h*), where the small-scale emulator is least constrained (the sparsest auto at 0.566 Mpc/*h* at F5: 189 → 79) |

Record: `analysis/pt_backbone_threshold_release_20261115_v1/` (README, `reproduction.json`: (iv) and (v)). The recipes
`b_nbar`, `xi_hh_nbar` and `xi_hh_massbin` forward to these entries, so they serve the new fRn1 numbers too; their
pins were moved to the new files.

## What changed against the release of 2026-11-08

| | 2026-11-08 (thr-v1.2 / thr-v1.4) | 2026-11-12 (thr-v2.1 + smallscale-v6) |
|---|---|---|
| training data | halocat seed-correction release v2 | release v3.1 |
| `b_nbar_pt`, form | a polynomial in lg *n* and θ plus Gaussian processes | the anchored form: a smooth ratio (30 coefficients) to the cumulative Tinker et al. (2010) bias above the abundance-matched cut; needs the linear *P*(*k*) at θ (CAMB, about 5 s per new cosmology, cached) |
| `b_nbar_pt`, cost | milliseconds | about 5 s at a new cosmology, then milliseconds |
| `b_nbar_pt`, `extrapolate=True` | *R* averaged over lg *n* = −4.3 ... −4.0, not joined to the emulator at the edge; mass cuts from haloemu's strict `hmf` (ceiling log₁₀*M* = 15.3) | joined at the edge; mass cuts by abundance matching to Tinker et al. (2008): no `hmf` is read, no ceiling; served to lg *n* = −7.5 |
| `xi_hh_nbar_pt`, radii | 20 shells from 29.556 to 120.5 Mpc/*h* (the PT backbone only) | 40 shells from 0.50 to 120.5 Mpc/*h*; `r=` for point values |
| `xi_hh_nbar_pt`, `lg_nbar=` | any densities inside the range (the bias interpolated); sparser with `extrapolate=True` | trained levels only inside the range (a density between two levels raises: the small-scale factor exists at the levels only); sparser samples are served without a switch (`extrapolate=False` refuses them) |
| `xi_hh_nbar_pt.predict_from_tables` | `(theta, T, C)`: bin-averaged tables on the product's shells | `(theta, tables)`: the unbinned lattice tables and the linear ξ (`rl`, `T`, `C`, `rlin`, `xlin`) |
| predict-time dependencies | the released `hmf` (the extrapolation's cuts) | none on other released emulators |
| removed from the dicts | | `validity["extrapolation"]["hmf_sha256"]`, `R_window`; the attributes `fit_mask`, `r_edges_product`, `runtime_tables()["T"]` |

## Two worked examples

Run on 2026-11-19 from a fresh process (`JAX_PLATFORMS=cpu`, two threads), on the default path (the theory inputs
from the table emulator). The first call of a process loads the table emulator (about 2 s for ΛCDM, 1 s more for fRn1):

```python
b = reg.predict("b_nbar_pt", "LCDM", 0.25, th, lg_nbar=[-2.9046, -4.5, -5.5424, -6.031], extrapolate=True)
# b["b1E"]          -> [1.2830, 2.9189, 4.6921, 5.6904]
# b["b1E_err_frac"] -> [0.0097, 0.0085, 0.0418, 0.0463]
# b["extrapolated"] -> [False, False, False, True];  b["lg_mass_cut"][3] -> 14.601;  b["alpha0"] -> 11.860

x = reg.predict("xi_hh_nbar_pt", "fRn1", 0.25, th5)        # F5n1; 0.8 s the first time in a process, then 0.35 s (thr-v2.3 + smallscale-v8)
# x["xi"].shape -> (406, 40);  x["r"][[0, 13, 23, 39]] -> [0.566, 11.772, 39.132, 118.000]   (the first is a bin below 2.03 Mpc/h: one value per bin)
# densest auto pair  x["xi"][0, [0, 13, 23, 39]]   -> [4.9018, 0.30806, 0.020723, 0.0003289]
# sparsest auto pair x["xi"][405, [0, 13, 23, 39]] -> [78.61, 3.9072, 0.23768, 0.001427]
```

With `tables="runtime"` (34 s the first time; the numbers of 2026-11-15) the bias example is the same to the digits
shown, and the two pairs are [4.9019, 0.3081, 0.020736, 0.00032966] and [78.61, 3.9073, 0.23772, 0.0014394]: the
table emulator moves ξ by a few 10⁻⁵ to 10⁻⁴ of its value at small and intermediate *r*, and by more in relative
terms where ξ is small (0.2 and 0.9 per cent at 118 Mpc/*h* for these two pairs).

## Representation and training data

Bias (thr-v2.1 for ΛCDM, thr-v2.3 for fRn1; the anchored form): *b*₁(*n*; θ) = *R*(ν, θ) ×
*b*_T10(> *M*_AM(*n*, θ)), the number-weighted cumulative Tinker et al.
(2010) bias above the mass cut that the Tinker et al. (2008) mass function
abundance-matches to *n* (Δ = 263.4 times the mean density, δ_c = 1.686, the
ΛCDM linear *P*(*k*) at *z* = 0.25384), times a ratio *R* that is a
polynomial in the cut's peak height ν and θ (30 coefficients, no Gaussian
process); α₀ = a constant plus a Gaussian process. fRn1: the ΛCDM emulator
at θ[:4] times a ratio emulator trained on the seed-paired twin ratios
(four principal components; in thr-v2.3 the residuals are projected onto
cubics in lg *n* before the principal components are taken, so every
component is a cubic in lg *n*), α₀ from the direct fRn1 model; the trained
file carries the ΛCDM state, identical to the served ΛCDM file (thr-v2.3's
copy adds one training record, `smooth_deg = None`, that no prediction reads).

Small scales (smallscale-v8; for ΛCDM the emulator of smallscale-v6, the same file; for fRn1 refitted with the bias of thr-v2.3): A at the 26 bin centres below 50 Mpc/*h* of
all 406 pairs (10,556 numbers per cosmology) is compressed to 30
noise-weighted principal components, each a linear mean plus a Gaussian
process in θ; A at the centres fixes the 20 spline coefficients per pair
(one value per bin below 2.03 Mpc/*h*, cubic B-splines in ln *r* above).
fRn1: the ΛCDM emulator at θ[:4] plus an emulator of the matched difference
A_fR − A_ΛCDM (the same model number shares the initial conditions).

Training set: the 68 cosmologies 1-64 and 69-72, five boxes each (model 1 on
26 levels), nothing held out of the served files; the fRn1 small-scale
emulator also on F5 (boxes 2-5). The 100-box fiducials never train the bias
emulators.

## Theory inputs and cost

Both emulators need theory inputs at the cosmology. There are three ways to supply them:

| `predict(...)` | the backbone tables | the linear *P*(*k*) of the bias anchor | cost at a new cosmology | `validity["route_selection"]["tables"]` |
|---|---|---|---|---|
| `tables="emulated"` (the default since 2026-11-19) | the table emulator `tabemu_pt` | `tabemu_pt` | about 0.05 s (`b_nbar_pt`), 0.4 s (`xi_hh_nbar_pt`) | `"emulated"` |
| `tables="runtime"` (or `"exact"`) | CAMB, velocileptors, the lattice correction (below) | CAMB | about 5 s and 30-55 s, then cached | `"runtime"` |
| `predict_from_tables(theta, tables)` | given | CAMB | about 5 s for the anchor | `"given"` |

- The default is ptbackbone's default (`XiHH(gravity)` there). The run-time path is the path of the releases up to
  2026-11-15, unchanged: the same calls give the same numbers (checked at one held-out cosmology per gravity against the code
  as it was before: the bias identical; ξ within 2 × 10⁻¹³; no array further than 2 × 10⁻¹¹, which is how much two runs of
  the earlier code differ, through velocileptors).
- The two paths differ by the table emulator's error, which is at most a tenth of these emulators' own held-out error
  ([its accuracy](#the-table-emulator-tabemu_pt)). At the three 100-box fiducials (the interior of the design; the
  record's `default_vs_runtime.json`) *b*₁ moved by at most 0.0003 per cent and α₀ not at all; ξ of the median pair
  by 0.001-0.003 per cent below 2 Mpc/*h*, 0.002-0.006 at 2-10, 0.006-0.012 at 10-30, 0.010-0.022 at 30-50 and
  0.06-0.09 at 50-120 Mpc/*h*, with single cells up to 0.9 per cent beyond 50 Mpc/*h*, where ξ is close to zero.
  Near the faces of the design box expect 2 to 5.5 times the interior error.
- The table emulator is valid inside its design box, which is the training design of these emulators, and its tables
  cover *r* = 0.5-300 Mpc/*h* (`r=` goes to 300 Mpc/*h* on both paths). A θ outside the design raises `RangeError`
  before anything is read, as before.
- `validity["theory_inputs"]` records the source of the tables and of the anchor's *P*(*k*) and, on the default path,
  the table emulator's sha256 and design box.
- Where `tabemu_pt` is not released, the default raises `FileNotFoundError` and names `tables="runtime"`.

The run-time path builds its inputs in the process with the copied code of
`haloemu/properties/pt_backbone/runtime.py`:

| input | used by | pipeline | cost per new cosmology |
|---|---|---|---|
| the *z* = 0 linear *P*(*k*) | the bias anchor (`b_nbar_pt`, and `xi_hh_nbar_pt` through it) | python camb with the DEGRACE initial-condition settings, GLAM's σ_8 normalisation; the ΛCDM growth to *z* = 0.25384 | about 5 s; the 256 most recent anchors are kept |
| the backbone tables | `xi_hh_nbar_pt` | CAMB, the growth (for fRn1 the Hu-Sawicki *n* = 1 scale-dependent linear growth of log₁₀|*f*_R0|), the velocileptors one-loop LPT tables, the lattice correction of a 1024 Mpc/*h* box, the linear ξ; unbinned, bin-averaged by the predictor | 30-55 s; the 8 most recent are kept |

`reg.load("xi_hh_nbar_pt", g, 0.25).predict_from_tables(theta, tables)` takes
ready-made tables (a mapping with `rl`, `T` `(5, 5, n)`, `C`, `rlin`,
`xlin`). `threads=` sets the velocileptors threads of the run-time path (default 1); CAMB follows
`OMP_NUM_THREADS`.

## The table emulator: `tabemu_pt`

Released 2026-11-19 (ΛCDM and fRn1, *z* = 0.25): ptbackbone's table emulator (tabemu, commit 2472e67), with the bytes
of its two trained files inside haloemu's emulator files. It emulates the theory inputs of `b_nbar_pt`,
`xi_hh_nbar_pt` and the [velocity emulators](pt-velocity.md) at any cosmology of the design box:

| input | grid | used by |
|---|---|---|
| `lin_pk`: the *z* = 0 ΛCDM linear *P*(*k*) of θ[:4] | `lin_k`, 691 points, 10⁻⁴ to 99 *h*/Mpc | the bias anchor (both gravities) |
| `T_Xi00`, `T_Xi10`, `T_Xi20`, `T_Xi02` `(5, 5, n)` and the counterterm tables `CT_*`: the one-loop LPT tables with the lattice correction | `r_lat`, 1392 points, 0.5-300 Mpc/*h* | ξ_hh (`Xi00`), the velocity moments (all) |
| `lin_xi`, `lin_xibar`, `lin_psi_r`, `lin_psi_perp`, `sigma_u2`: the linear pieces | `r_lin`, 561 points, 0.5-300 Mpc/*h* | ξ_hh (`lin_xi`), the velocity moments |
| fRn1 only: `fk_*_v` (the *f*(*k*) linear pieces), `dTza_*` (the Gaussian increments), `twin_*` (the ΛCDM twin's linear pieces) | `r_lin`, `r_lat` | the f(R) velocity moments |
| `D_ratio`, `f`, `aH`, `u`: the growth scalars | — | computed, not emulated |

```python
tab = reg.load("tabemu_pt", "fRn1", 0.25)
inp = tab.inputs(th5)            # the dict above at ONE cosmology (ptbackbone's theory inputs); about 20 ms
flat = reg.predict("tabemu_pt", "fRn1", 0.25, th5)   # (1, n_columns): every emulated curve; tab.columns names the slices
tab.theta_lo, tab.theta_hi, tab.r_range              # the design box; (0.5, 300.0)
```

- Model: each curve (one table entry, a counterterm, a linear piece, the *P*(*k*), a scalar) is transformed (the
  logarithm where it keeps one sign, else divided by a per-point scale and by its own amplitude), reduced to
  principal components, and each weight is a linear mean plus a Gaussian process in θ: 1217 Gaussian processes for
  ΛCDM, 1569 more for fRn1, which is the ΛCDM emulator at θ[:4] plus an emulator of the difference.
- Training: the exact run-time inputs at 528 (ΛCDM) and 800 (fRn1) cosmologies of the design box. No simulation
  enters, so there is no seed treatment (`seed_debias` is inert).
- The design box: Omega_m 0.15-0.4453, *h* 0.5964-0.7953, *n*_s 0.94-0.9892, *S*_8 0.65-0.9453, log₁₀|*f*_R0|
  −7 ... −4.047 (the training design of the bias emulators). Outside it the table emulator raises `ValueError`.
- The fRn1 file carries a copy of the ΛCDM emulator. The fRn1 entry declares it as an embedded base:
  `Registry.check()` compares the copy with the released ΛCDM entry, and the fRn1 emulator checks the recorded
  sha256 when it is put in use.
- No variance is served (`return_var=True` raises).

Accuracy (ptbackbone's acceptance, `reports/TABEMU_20261118.md` part B; not measured again here): the error the
table emulator adds to the final quantities, against the exact run-time inputs, on held-out cosmologies of the
design box (128 for ΛCDM, 192 for fRn1), each scored once. Entries are rms / 99th percentile / largest, per cent
(for ξ and the moments the difference over the larger of the value and 2 per cent of the pair's largest value):

| quantity | ΛCDM | fRn1 |
|---|---|---|
| *b*₁, 28 levels | 0.0008 / 0.004 / 0.007 | 0.0006 / 0.002 / 0.005 |
| *b*₁ extrapolated (lg *n* = −5.64, −6.031, −7.0) | 0.0006 / 0.003 / 0.003 | 0.0004 / 0.001 / 0.004 |
| ξ_hh | 0.019 / 0.075 / 0.75 | 0.026 / 0.116 / 0.84 |
| m10 | 0.016 / 0.069 / 0.16 | 0.024 / 0.112 / 0.39 |
| c20 | 0.022 / 0.052 / 0.73 | 0.020 / 0.068 / 0.65 |
| c02 | 0.007 / 0.025 / 0.09 | 0.008 / 0.032 / 0.21 |

The limits were 0.1 / 0.5 / 2 per cent and a tenth of each emulator's own held-out error; both gravities meet
them. Cosmologies within 5 per cent of a face of the design box are 2 to 5.5 times worse than interior ones (the
worst lie at the low-Omega_m face); ξ_hh is worst at 2-30 Mpc/*h*, c20 below 2.12 Mpc/*h*.

What the release adds is that haloemu returns ptbackbone's numbers: from a fresh `Registry()`, the default calls
of the five labels and the table emulator's own outputs equal ptbackbone's served defaults in every array, to the
last bit, at the three 100-box fiducials and three held-out cosmologies per gravity
(`analysis/pt_backbone_tabemu_release_20261119_v1/reproduction.json`).

## Accuracy and its caveat

From ptbackbone (`reviews/2026-11-11/RESPONSE.md` sections 5 and 7,
`reports/EMU_thr.md` section 18, `reports/EMU_thr_v23/DECISION_RULE.md`, the smallscale-v8 `FINAL_MANIFEST.json`);
`reg.entry(label, gravity, 0.25)["accuracy"]` and `validity["accuracy"]`
carry the same statements.

| quantity | ΛCDM | F5 | F6 |
|---|---|---|---|
| bias emulator at the 100-box fiducial, rms over the levels, per cent | 0.41 | 0.82 (thr-v2.1: 0.99) | 0.37 (thr-v2.1: 0.53) |
| the same at its sparsest level (ΛCDM fiducial) | +1.6 | | |
| ξ_hh at the 100-box fiducial, median pair, per cent, at 2-10 / 10-30 / 30-50 Mpc/*h* | 0.34 / 0.29 / 0.65 | 1.01 / 0.40 / 0.76 (F5 is in the *f*(*R*) training set; v6: 1.00 / 0.46 / 0.76) | 0.72 / 0.54 / 0.76 (v6: 0.78 / 0.40 / 0.67) |

| quantity | ΛCDM | fRn1 |
|---|---|---|
| held-out cosmologies at 2-10 Mpc/*h*, in units of the data error | 0.90 | 1.48 (dense pairs 2.83; v6: 1.43, 2.78) |
| the bias emulator held out over the interior training cosmologies, rms per cent | | 2.04 (thr-v2.1: 1.96; against fits that share the five boxes' seeds) |

**The fiducials are the best case**, because the seed correction works best
next to the fiducial. Far from it expect about 1-1.2 per cent (pairs with one
dense level) and 2-4.5 per cent (both sparse) at 2-10 Mpc/*h*, and no truth
exists to test it. The held-out cosmologies share the five seeds, so the
held-out score cannot see a seed pattern common to the training set.

What the release adds to these statements is only that haloemu returns
ptbackbone's numbers (`analysis/pt_backbone_threshold_release_20261115_v1/reproduction.json`; the
release of 2026-11-12: `analysis/pt_backbone_threshold_release_20261112_v1/reproduction.json`).
The table is of 2026-11-15:

| check (from a fresh `Registry()`) | result |
|---|---|
| the same inputs as ptbackbone (its linear *P*(*k*) for the anchor, its backbone tables): *b*₁, α₀, their errors, the continuation to 38 densities, ξ on the 40 shells, at 36 radii and for the pairs of 8 samples (4 extrapolated); three fiducials (stored and runtime tables) and four training cosmologies | largest relative difference 0 (criterion 10⁻¹⁰); the flags, `ok` and the `validity` text identical: yes |
| everything computed inside haloemu at the three fiducials (CAMB, velocileptors) against ptbackbone's own runtime predictions | *b*₁: 0; the tables 2.4 × 10⁻⁸ (T) and 1.1 × 10⁻⁹ (C) at most, ξ 2 × 10⁻¹¹: two runs of velocileptors differ by that much (ptbackbone's own runs of 2026-11-12 and 2026-11-15 differ by 6.9 × 10⁻⁹ in T); 0 on 2026-11-12 |
| the ΛCDM entries on the inputs of 2026-11-12 (its *P*(*k*), stored and runtime tables) against its outputs; the ΛCDM part inside the fRn1 product against the ΛCDM emulator | 0; 0 |
| ξ with runtime tables against ξ with the stored tables of the training, ΛCDM fiducial: median pair, per cent, at 0.5-2 / 2-10 / 10-30 / 30-50 / 50-120 Mpc/*h* (largest cell) | 0.274 / 0.090 / 0.248 / 0.403 / 0.780 (0.80 / 0.23 / 0.36 / 0.53 / 6.31) |
| ξ with runtime tables against ξ with the stored tables of the training, F5: median pair, per cent, at 0.5-2 / 2-10 / 10-30 / 30-50 / 50-120 Mpc/*h* (largest cell) | 0.428 / 0.094 / 0.250 / 0.408 / 0.785 (1.23 / 0.23 / 0.37 / 0.54 / 8.25) |
| ξ with runtime tables against ξ with the stored tables of the training, F6: median pair, per cent, at 0.5-2 / 2-10 / 10-30 / 30-50 / 50-120 Mpc/*h* (largest cell) | 0.431 / 0.096 / 0.247 / 0.403 / 0.780 (1.25 / 0.23 / 0.36 / 0.53 / 6.18) |
| ptbackbone's pinned `emu_thr_expected.json` (*b*₁, α₀ at the three fiducials; CAMB inside haloemu; its own tolerance 10⁻⁶; re-made for thr-v2.3) | 0, 0 |
| ptbackbone's pinned `emu_thr_extrap_expected.json`: `b1E` (measured cuts, not joined; 10⁻⁹) and `b1E_joined_am` (the form in use; 10⁻⁶), with the stored *P*(*k*) table | 0, 0 |
| the served `extrapolate=True` (CAMB anchor) against `b1E_joined_am` (the stored *P*(*k*) table), five sparser levels, per cent | LCDM: +0.037, +0.037, +0.037, +0.036, +0.037; F5n1: +0.037, +0.037, +0.037, +0.036, +0.037; F6n1: +0.037, +0.037, +0.037, +0.036, +0.037 |
| cost at a new cosmology (2 threads): `b_nbar_pt`; `xi_hh_nbar_pt` first call; a further call at the same θ | ΛCDM fiducial 3.4 s, 35 s, 0.4 s; F5 3.4 s, 34 s, 0.4 s; F6 3.3 s, 34 s, 0.4 s |
| `Registry().check()` | 24 trained entries, 0 problems (34 entries; 2026-11-12: 64 trained entries at the transplant, 24 since the removal of the old emulators the same day) |

## The mass extrapolation and its validated range

A sample sparser than the trained edge (lg *n* < −5.542, down to −7.5):

1. its bias from the Tinker-anchored rule joined at the edge:
   *b*₁(*n*) = [*b*₁,emu(*n*_edge) / *b*_T10(> *M*(*n*_edge))] × *b*_T10(> *M*(*n*)),
   the mass cut *M*(*n*) by abundance matching to Tinker et al. (2008), so the
   ratio of a new level to the edge level is the anchor's own; α₀ held at the
   emulator's value; for fRn1 the ΛCDM continuation at θ[:4] times the ratio
   emulator at its sparsest trained level;
2. ξ(*r* | *i*, *j*) = the emulator's curve with each new sample replaced by
   the edge level, times *b*_i *b*_j / (*b*_edge,i *b*_edge,j) at every *r*,
   floored at −1.

| | |
|---|---|
| validated | to lg *n* = −6.03 (mass cut 10^14.6 at the fiducial) at *r* ≥ 5 Mpc/*h*, at the three 100-box fiducials: 2-5 per cent in ξ, the bias about 2 per cent high |
| not validated | below 5 Mpc/*h* for an extrapolated sample (the exclusion feature moves with mass), and beyond 10^14.6 (lg *n* < −6.03) |
| served to | lg *n* = −7.5; sparser raises |
| error returned | `b1E_err_frac` of an extrapolated level: the edge level's held-out error in quadrature with 1.5 per cent + 1.0 per cent per dex below the edge |

`b_nbar_pt` needs `extrapolate=True` for such a sample (without it the call
raises); `xi_hh_nbar_pt` serves it when it is asked for by `lg_nbar=` and
says so in `extrapolated`, `clipped_level_lg_nbar`, `lg_mass_cut` (the
abundance-matched cut) and `validity["extrapolation"]` (ptbackbone's own
record: the scheme, what was validated, what was not, and
`beyond_validated_density` per sample). This rule replaces the one of the
release of 2026-11-08 (not joined at the edge, the cuts from haloemu's
`hmf`): at the fiducials' five sparser measured levels the joined rule with
thr-v2.1 is 2.36 / 2.32 / 2.21 per cent rms from the 100-box fits (ΛCDM / F5 /
F6), of which +1.6 per cent is the emulator's own offset at its sparsest
level (measured with thr-v2.1; not measured again for thr-v2.3's f(R) emulator,
whose *b*₁ at the sparsest level moved by −0.1 per cent at F5 and −1.8 per cent at F6).

## Seed treatment

Data side. Both emulators are trained on halocat's seed-correction
**release v3.1**: pairs of two levels with lg *n* ≥ −4.2 as release v2; every
other pair, at *r* ≥ 2.03 Mpc/*h*, the box's Zel'dovich term and the
fiducial's level-smoothed ratio to the power of each cosmology's own
transfer coefficient. No correction is applied at prediction time and
`seed_debias` changes nothing. Compare with realisations 6-100 of the
fiducial suites, never with boxes 1-5 or raw design boxes
(`FROZEN_SEED_CORRECTION.md`).

## What raises

| call | result |
|---|---|
| θ outside the training design, a wrong number of entries, two cosmologies | `RangeError` (a `ValueError`) / `ValueError`, before the table emulator is read or CAMB or the tables are computed |
| `tables=` other than `"emulated"`, `"runtime"` or `"exact"` | `ValueError` |
| the default path where `tabemu_pt` is not released | `FileNotFoundError` (it names `tables="runtime"`) |
| `b_nbar_pt`: a density denser than −2.905; sparser than −5.542 without `extrapolate=True`; sparser than −7.5 | `RangeError` |
| `xi_hh_nbar_pt`: a density between two trained levels, denser than −2.905, or sparser than −7.5 | `ValueError` |
| `xi_hh_nbar_pt`: `extrapolate=False` with a sample sparser than −5.542 | `RangeError` |
| `xi_hh_nbar_pt`: `r` below 0.50 Mpc/*h* or beyond the tables (300 Mpc/*h*) | `ValueError` |
| `xi_hh_nbar_pt`: `return_var=True` | `NotImplementedError` |
| either label at a redshift below 0.245 or above 1.001 | `RedshiftNotServed` (a `FileNotFoundError` and a `ValueError`) |
| `b_nbar`, `xi_hh_nbar` at a redshift other than 0.25 | `FileNotFoundError` (they name the label to call) |
| a threshold velocity label at a redshift below 0.245 or above 1.001 (since 2026-12-21 they answer from 0.25 to 1.00); a `vel_massbin_*` label below 0.245 or above 1.00 (they answer from 0.25 to 1.00 since later that day) | `RedshiftNotServed` (a `FileNotFoundError` and a `ValueError`) |
| a `_mixed37` label away from 0.25 | `FileNotFoundError` |
| `xi_hh_massbin` at a redshift below 0.245 or above 1.00 | `RedshiftNotServed` (a `FileNotFoundError` and a `ValueError`) |
| `continuation=` other than `"measured"`, `"rule"` or none, at any redshift | `ValueError` |
| away from 0.25, default path: a cosmology whose rescaled amplitude is below the ΛCDM table emulators (*z* = 1 corner) | `RangeError` (it names `tables="runtime"`) |

## Limits

- This page describes *z* = 0.25 except in its last section: since 2026-12-19 the two labels also answer at
  [any redshift from 0.25 to 1.00](#other-redshifts-z-025-to-100-released-2026-12-19), with the limits listed there.
  The 28 trained densities for ξ (plus sparser samples by
  the mass extrapolation); no variance of ξ.
- A pair whose reference ξ_ref is not positive inside a fit bin at the
  requested cosmology has no small-scale curve: `ok` is False and its ξ is
  NaN below 50.5 Mpc/*h* (none at the fiducials).
- Far from the fiducial a cosmology keeps its own seed pattern (see the
  caveat above); the pairs of two dense levels carry release v2's correction
  and a step of about 2 per cent in ξ remains at the level cut lg *n* = −4.2
  at 30-50 Mpc/*h* in the mean over the design.
- The emulator is +1.6 per cent at its sparsest level at the fiducial and the
  joined extrapolation carries that to every sparser sample.
- *S*_8, not σ_8: the fiducial's σ_8 = 0.8159 passed as *S*_8 is inside the
  design and is not caught.
- On the default path the theory inputs are emulated: the numbers carry the table emulator's error (largest near
  the faces of the design box) and are not those of the run-time path, which `tables="runtime"` still gives.

## Mass bins: `xi_hh_massbin`

Since 2026-11-13. ξ_hh(*r* | *M*_i, *M*_j) in mass bins is the threshold-to-bin conversion of `xi_hh_nbar_pt`; it has
no trained numbers of its own.

```python
out = reg.predict("xi_hh_massbin", "LCDM", 0.25, theta)            # 13 bins of 0.1 dex over [12.8, 14.1]
out = reg.predict("xi_hh_massbin", "fRn1", 0.25, theta, edges=[13.0, 13.5, 14.0])
out["xi_hh"]      # [n_bin, n_bin, n_r], bins in ascending mass; out["r"], out["bin_edges"], out["n_bin"], out["b_bin"]
```

1. Each mass edge becomes a number density, lg *n*(≥ *M*; θ), by `hmf`.
2. 1 + ξ of the threshold pairs at those densities: ln(1 + ξ) interpolated linearly between the 28 levels; an edge
   sparser than the trained levels is asked from the emulator itself (its mass extrapolation).
3. With *F* = *n*_x *n*_y (1 + ξ): 1 + ξ_bin = [*F*(a1, a2) − *F*(b1, a2) − *F*(a1, b2) + *F*(b1, b2)] / [(*n*_a1 − *n*_b1)(*n*_a2 − *n*_b2)],
   a = lower edge, b = upper edge of a bin. Exact for shell averages, because pair counts add.

`status` marks each cell: 0 trained corners at *r* ≥ 2.03 Mpc/*h*; 1 an extrapolated corner inside its validated range
(lg *n* ≥ −6.031, *r* ≥ 5 Mpc/*h*); 2 an extrapolated corner outside it; 3 *r* < 2.03 Mpc/*h*. Cells of status 2 and 3
are NaN unless `allow_unvalidated=True`. `r=` gives point values, as for `xi_hh_nbar`. The lowest edge must not be
denser than the densest trained level at the cosmology (raises).

Accuracy. Measured at the three fiducials only, against boxes 6-100, for 0.1-dex bins at 2.03-50 Mpc/*h*. The entries
are medians over the bin pairs of a class with the noise of the simulations taken out; single pairs are 2-5 times
worse. The F5 and F6 columns were measured on 2026-11-13 with the f(R) emulators of 2026-11-12 (thr-v2.1 +
smallscale-v6) and were not measured again after the update of 2026-11-15.

| pairs of bins | LCDM fiducial | F5 | F6 |
|---|---|---|---|
| both below the level cut lg *n* = −4.2 (about 10^13.6-13.7 *M*⊙/*h*) | 0.5-1.1 % | 1.4-3.6 % | 0.9-1.9 % |
| one below, one above | 0.8-1.3 % | 1.6-3.0 % | 1.4-2.8 % |
| both above, *r* < 10 Mpc/*h* | 2.2-3.4 % | 4.5-7.1 % | 2.3-5.6 % |
| both above, 10-30 Mpc/*h* | 0.9-1.8 % | 2.2-3.4 % | 1.9-2.5 % |
| both above, 30-50 Mpc/*h* (the simulations' own error is 2-3.5 %) | 0.6-2.6 % | 6.0-6.3 % | 2.1-5.4 % |
| crosses with the bin that contains lg *n* = −4.2 | 1.5-2.3 % | 2.3-3.2 % | 1.5-3.5 % |
| the auto of that bin | 2-8 % | 7-16 % | 3-10 % |
| cross pairs with an extrapolated edge, 5-50 Mpc/*h* (the prediction is low by 1-5 %) | 1.3-3.9 % | 2.3-3.7 % | 2.1-4.7 % |
| autos with an extrapolated edge, 5-50 Mpc/*h* | up to 3.0 % | up to 6.6 % | up to 6.4 % |

Beyond 50 Mpc/*h* the simulations decide little (their own error is 2-9 per cent); autos with an extrapolated edge
come out 8-16 per cent low there.

Not measured: other bin widths, and cosmologies away from the fiducials (the training cosmologies share their seeds,
so no truth exists there). The numbers above are the errors of the threshold emulator, which the differencing enlarges
by about *n*(≥ lower edge) / *n*_bin; the result returns this factor as `enlargement` (3-4.6 for the default bins at
the LCDM fiducial). Wider bins are expected to do better. Bins narrower than 0.1 dex above 10^14 *M*⊙/*h*, and
cosmologies far from the fiducial, can be much worse: bin autos that do not rise smoothly with mass are the sign. A bin
across lg *n* = −4.2 takes the emulator's step there (see Limits). With the default edges the call raises in a corner
of the fRn1 design (Ω_m near 0.44 with *S*_8 ≥ 0.9), where the densest level starts above 10^12.8.

The conversion alone, applied to the measured threshold surface, agrees with the measured bins within their noise: no
class is offset by more than 0.15 per cent, except the auto of the bin at lg *n* = −4.2 (+0.3 per cent; +1 to +1.6
per cent at 30-50 Mpc/*h*). Record: `analysis/xi_hh_massbin_plan_20261113_v1/REPORT.md`.

### Mass bins at other redshifts: z = 0.25 to 1.00 (since 2026-12-19)

Everything above describes *z* = 0.25 and is unchanged there, in every number and every text. Since 2026-12-19 the label
also answers at any **true** redshift from 0.25 to 1.00, ΛCDM and fRn1:

```python
out = reg.predict("xi_hh_massbin", "LCDM", 0.6, theta)                                   # the default bins at z = 0.6
out = reg.predict("xi_hh_massbin", "fRn1", 0.75, theta_fr, edges=[12.6, 12.9, 13.2, 13.5, 13.8, 14.1])
out["redshift"], out["from_redshifts"], out["method"]       # the z asked for, the trained redshifts used, how it was made
```

It is the same recipe with the same code, on `hmf`, `xi_hh_nbar_pt` and `b_nbar_pt` at the redshift asked for; each of
the three is served there ([`hmf`](hmf.md); [the threshold labels](#other-redshifts-z-025-to-100-released-2026-12-19)).
Nothing new was trained and no entry was added to the inventory.

| redshift asked for | what answers |
|---|---|
| 0.245 to 0.255 (the registry's rule for every label) | the recipe released at 0.25, unchanged |
| within 0.002 of 0.5054, 0.7482 or 0.9990 (so also *z* = 1.00) | the threshold emulators trained at that redshift, with the mass function at the redshift asked for |
| anywhere else between 0.255 and 1.00 | ξ and *b*₁ of the threshold samples interpolated in the scale factor between the four trained redshifts, with the mass function at the redshift asked for |
| below 0.245 or above 1.00 | `RedshiftNotServed` (a `FileNotFoundError` and a `ValueError`) |

What differs from *z* = 0.25:

- **The mass function** is trained from 10^12.5 to 10^14.2 *M*⊙/*h* at these redshifts (to 10^14.7 at *z* = 0.25). An
  edge above 10^14.2 uses its continuation (to 10^15.3; `validity["mass_function_continuation_used"]`); an edge below
  10^12.5 raises. The recipe reads the limit from the mass function in use.
- **A given mass is a sparser sample at higher redshift.** The default edges are the same at every redshift, but the
  trained samples end near 10^14.27, 14.14 and 14.00 *M*⊙/*h* at *z* = 0.505, 0.748 and 0.999 (fiducial cosmology;
  10^14.40 at *z* = 0.25), so the highest default bins meet the extrapolation sooner: at *z* = 1 the last default edge,
  10^14.1, is already beyond the trained samples and its bin has status 1 (at *r* ≥ 5 Mpc/*h*) and 2 (below).
- **Edges sparser than the trained samples** follow the default of `xi_hh_nbar_pt`, as at *z* = 0.25: since 2026-12-20
  the edge sample's curve times the ratio measured in the fiducial ΛCDM boxes at each trained redshift (the section
  "Samples sparser than the trained edge at these redshifts" below). Until then these redshifts used ptbackbone's rule
  (the ratio of the linear biases), and such a bin changed its rule across *z* = 0.255. The accuracy numbers below for
  bins with an extrapolated edge were measured with that rule; these bins were not compared with measured mass bins
  again. For bins of 0.1 dex between 10^13.8 and 10^14.6 *M*⊙/*h* at *z* = 0.75 (fiducial ΛCDM cosmology) the change of ξ,
  averaged over bands of separation from 3 to 80 Mpc/*h*, is between −3.4 and +5.9 per cent; pairs of bins whose edges all
  lie inside the trained samples do not change.
- **The status codes and their limits are the same** (*r* ≥ 5 Mpc/*h*, lg *n* ≥ −6.031 for an extrapolated edge): the
  earlier rule was tested to that density at each trained redshift, and the codes were kept when the measured ratio
  became the default.
- **The result** has `redshift` (the redshift asked for), `from_redshifts` and `method`. `validity` has the same entries
  plus `mass_function`, and its `accuracy` is the text of these redshifts (below), not the *z* = 0.25 one. `b_bin` is the
  mean bias of each bin from `b_nbar_pt` at that redshift.

Accuracy away from *z* = 0.25. Quoted only at cosmologies the main observations allow (Ω_m 0.22-0.37, *h* 0.65-0.75,
*n*_s 0.95-0.985, *S*_8 0.70-0.90, log₁₀|*f*_R0| below −4.8); the edges of the trained range are a buffer by design.
Measured on 2026-12-19 against mass bins counted in boxes 6-55 of the ΛCDM fiducial run at *z* = 0.529 (between two
trained redshifts), 0.748 and 0.999, and of F5 at *z* = 0.748. This is in effect one test, because the runs share their
initial conditions. The entries are the rms of prediction / measurement − 1 in per cent over the bin pairs of a class,
**including the noise of the 50 boxes** (the emulators' own error is about as large as that noise: the differences are
1.2-2.2 times the measurement error), for bins with all edges inside the trained samples. "Low" and "high" bins lie below
and above the mass where lg *n* = −4.2 (10^13.54, 13.45 and 13.35 *M*⊙/*h* at the three redshifts).

| pairs of bins | 2-10 Mpc/*h* | 10-30 Mpc/*h* | 30-50 Mpc/*h* |
|---|---|---|---|
| ΛCDM, 0.1 dex, two low bins (mean offsets −0.2 to −0.5 % at 2-30 Mpc/*h*) | 0.7-0.8 % | 0.9-1.0 % | 1.6-1.8 % |
| ΛCDM, 0.1 dex, one low and one high | 1.3-1.5 % | 1.2-1.4 % | 2.3-2.6 % |
| ΛCDM, 0.1 dex, two high | 3.5-3.8 % | 2.8-3.0 % | 4.1-4.4 % |
| ΛCDM, 0.3 dex, two low | 0.4 % | 0.3-0.5 % | 0.8-0.9 % |
| ΛCDM, 0.3 dex, one low and one high | 0.5-0.6 % | 0.4-0.5 % | 1.1-1.4 % |
| ΛCDM, 0.3 dex, two high | 1.3-1.6 % | 0.6-0.9 % | 1.3-1.6 % |
| F5 at *z* = 0.748, 0.1 dex, two low (1.1-1.3 % low at all *r*) | 1.8 % | 1.7 % | 2.4 % |
| F5 at *z* = 0.748, 0.3 dex, two low (1.1-1.3 % low at all *r*) | 1.5 % | 1.4 % | 1.9 % |
| F5 at *z* = 0.748, 0.1 dex, one low and one high | 1.9 % | 1.8 % | 3.3 % |
| F5 at *z* = 0.748, 0.1 dex, two high | 4.6 % | 3.7 % | 7.0 % |

Bins with an edge from the extrapolation to sparser samples (edges above about 10^14.2-14.3 at *z* = 0.53 and 0.75, above
10^14.0 at *z* = 1): paired with a low bin, the mean offset is −2.4 per cent at *z* = 0.53, −1.0 at 0.75 and +1.4 at 1.00
(2-10 Mpc/*h*) and the rms 2-5 per cent; two high bins have an rms of 4-10 per cent.

Not measured: other cosmologies (the mass function at the fiducial cosmology is built from this same run, so the
mass-to-density step is not tested independently); f(R) other than F5 at one redshift; separations beyond 50 Mpc/*h* and
below 2 Mpc/*h*. The conversion alone, applied to the measured threshold samples of the same boxes, reproduces the
measured bins with mean offsets of 0.2 per cent or less (one class +0.4 per cent: two high bins at 30-50 Mpc/*h* in F5),
as at *z* = 0.25.

What was checked when the label was opened: at *z* = 0.25 every array and every text of 42 calls is identical to before;
at *z* = 0.529, 0.748 and 0.999 the registry's result equals, to the last bit, the conversion as ptbackbone's test of the
same day ran it. Record: `analysis/xi_hh_massbin_redshift_20261219_v1/README.md`; the measurements and the test are
ptbackbone's (`scripts/z_massbin_measure.py`, `scripts/z_massbin_test.py`); tests
`haloemu/tests/test_xi_hh_massbin_redshift.py`. The velocity moments in mass bins stayed at *z* = 0.25 until
2026-12-21. Since that day they answer at any redshift from 0.25 to 1.00 too, in the same way (the recipe on the
threshold velocity labels, `xi_hh_nbar_pt` and `hmf` at the redshift asked for), with a test of their own:
[velocity page](pt-velocity.md#mass-bins-at-other-redshifts-z-025-to-100-released-2026-12-21).

## Removed on 2026-11-12

USER DECISION 2026-11-12. No longer served, and their code, tests, release
scripts and trained files are no longer in the working tree:

| label | what it was | where to find it |
|---|---|---|
| `xi_hh_pt`, `vel_pt_m10`, `vel_pt_c20`, `vel_pt_c02`, `allhalo_pt` | the mass-bin PT emulators (ΛCDM; transplanted 2026-11-05) | git commit `faf9bb7` (code `fe27938`, inventory `9ec55d3`, documents `f015ce2`); record `analysis/pt_backbone_release_20261105_v1/` |
| `xi_hh_pt_combined` | the recipe: haloemu's `xi_hh` below 20 Mpc/*h*, `xi_hh_pt` above (ΛCDM; 2026-11-06) | git commit `faf9bb7` (code `385e45d`, inventory `c7c80d0`, documents `3617f6e`); record `analysis/pt_backbone_combined_release_20261106_v1/` |
| `xi_hh_nbar_pt_combined` | the recipe: `xi_hh` below 45.5 Mpc/*h*, `xi_hh_nbar_pt` above (fRn1; 2026-11-08, never committed) | the copy under `<data>/scratch/haloemu-transplant-20261112/removed/` |
| `b_nbar_pt`, `xi_hh_nbar_pt` in their versions thr-v1.2 / thr-v1.4 | the release of 2026-11-08 (large scales only) | git commit `faf9bb7` (code `17e65e4`, inventory `4522c7e`); record `analysis/pt_backbone_threshold_release_20261108_v1/` |

The halo streaming model's served configuration of 2026-11-07 took its halo
pair densities from the two combined recipes (and its velocity moments from
`vel_binned`, removed the same day with the old xi_hh emulators) and does
not run on the current inventory.

## Record of the training inputs

Each entry's `depends` names the copied trained bias file
(`artifacts/b_nbar_pt/<gravity>/z0.25/source/final_emulator_<gravity>.pkl`
with its json record and sha256; copied once per gravity, `xi_hh_nbar_pt`
points at it), for `xi_hh_nbar_pt` the small-scale emulator file
(`artifacts/xi_hh_nbar_pt/<gravity>/z0.25/source/emulator_LCDM.npz` /
`emulator_fRn1_diff_plusF5.npz` with `FINAL_MANIFEST.json`) and the grid of
the density product (`grid.npz`, seven arrays of the training archive), the
training set, the ptbackbone code copied at commit 60c4046 (three files re-copied
at 8af1891 on 2026-11-15) with the sha256 of each source file, ptbackbone's own predictions at the fiducials
(`reference_<gravity>.npz`, the acceptance reference), and camb and
velocileptors as the runtime packages. The sha256 of the copied trained files
equal ptbackbone's. Since 2026-11-19 each entry also declares the table emulator as a predict-time dependency
(`tabemu_pt`, pinned to its file; the fRn1 entries also the ΛCDM one) and records the four copied `tabemu_*.py`
modules and the three modules copied again at ptbackbone 2472e67; no other released emulator is read at prediction
time. `meta.json` holds the trained record. Release scripts:
`haloemu/campaigns/pt_backbone_threshold_release_20261112.py` (2026-11-12),
`haloemu/campaigns/pt_backbone_threshold_release_20261115.py` (the fRn1 update; it released all four entries) and
`haloemu/campaigns/pt_backbone_tabemu_release_20261119.py` (the table emulator; it released the entries again from
the released objects, with the same weights); tests:
`haloemu/tests/test_pt_backbone_threshold.py` (the path of the earlier releases, with `tables="runtime"`; the two
runtime predictions run with `HALOEMU_PT_RUNTIME_TEST=1`) and `haloemu/tests/test_pt_tabemu.py` (the table emulator
and the default path).

The `tabemu_pt` entries record ptbackbone's file (its sha256 equals that of the bytes inside the emulator file; no
second copy is kept under `source/`), ptbackbone's json record of it and its acceptance summary, the design, the
copied code, and ptbackbone's served default predictions at one fiducial and one held-out cosmology per gravity
(`source/reference_<gravity>.npz`, the reference of the tests).

## Beyond the trained edge: the measured continuation (released 2026-12-08)

USER DECISIONS 2026-12-07: a continuation measured in the simulations, in a simple form, for ξ and c20 only, released as
the default. Record: `analysis/threshold_continuation_measured_20261207_v1/` (README, the note in `note_continuation/`).

Samples sparser than the sparsest trained one (lg n < -5.542, haloes above about 10^14.4) were continued by a rule: ξ
by the ratio of linear biases, the velocity moments in the logarithm of that bias. Pairs of haloes counted in 95 boxes
of each fiducial model showed that rule's ξ 18-30 per cent too high at 3-20 Mpc/h for haloes above 10^15 and its
c20 = m20 - m10² wrong by tens to hundreds of per cent. Since 2026-12-08, for X = ξ and X = c20:

    X(sample, partner; r) = X_emulator(trained edge, partner; r) × ρ_X,
    ln ρ_X = [c1(r) + e(r)(x - x0)] Δ + c2(r) Δ²,

with Δ = lg n_edge - lg n_sample, x = lg n of the partner (held at the edge for a partner that is itself continued), and
c1, c2, e per separation shell from the 95 fiducial ΛCDM boxes (three numbers per shell, no term in the cosmology;
`haloemu/properties/pt_backbone/continuation_measured.py`, `continuation_table_v1.py`). m20 = c20 + m10² with the m10
served as before; c30 and c40 are rebuilt with that m20. m10, c02 and the other moments about zero keep the earlier
continuation. `b1E` is unchanged.

| keyword | what is served |
|---|---|
| none, or `continuation="measured"` | the measured continuation (the default since 2026-12-08) |
| `continuation="rule"` | the continuation served until then, bit for bit |

The keyword is taken by `xi_hh_nbar_pt` (and the plain label `xi_hh_nbar`), `vel_nbar_pt_msum_mdif`, `vel_nbar_pt_c20`,
`vel_nbar_pt_c02`, `vel_nbar_pt_m30_m12`, `vel_nbar_pt_m40_m22_m04`. The mass-bin conversions take no keyword and
follow the default; their default bins end below the trained edge and do not change. Nothing changes for the trained
samples. Everything in this section is *z* = 0.25; since 2026-12-20 `xi_hh_nbar_pt` has the same default at every
redshift from 0.25 to 1.00, with a table of its own at each trained redshift (the section "Other redshifts" below).

Accuracy, rms error of the ratio to the trained edge over the 44 training cosmologies with 0.25 ≤ Ω_m ≤ 0.35, densest
partner, 5-10 Mpc/h, per cent:

| | haloes above 10^14.6: measured, earlier rule | haloes above 10^15.0: measured, earlier rule | noise of five boxes (10^15.0) |
|---|---|---|---|
| ξ | 1.2, 5.6 | 5.0, 19.7 | 2.5 |
| c20 | 1.6, 13.6 | 7.8, 102 | 7.7 |

Limits to state with any use:

- no term in the cosmology: the ratio falls with rising Ω_m, and outside 0.25-0.35 the error grows;
- below 3 Mpc/h it is not tested; inside 2.37 Mpc/h the ratio of that shell is held;
- a pair of two continued samples (both haloes above 10^14.4): ξ 10-17 per cent low at 5-20 Mpc/h, where the earlier
  rule is within 10; c20 within 9 per cent from 10 Mpc/h and 4-29 per cent low at 5-10 Mpc/h;
- the fourth moments about zero m40, m22, m04 keep the earlier continuation (the measured form was tried for them and
  is worse over other cosmologies): against pairs of haloes counted in the fiducial boxes, m40 of haloes above 10^14.85 is
  3-18 per cent low at 5-60 Mpc/h, and the mean infall around these haloes 2-9 per cent too weak in ΛCDM and F5; a galaxy
  model built on these tables has fourth moments about zero 2-5 per cent low at 5-20 Mpc/h (second moments 0.4-1.4);
- c30 and c40 of continued pairs: no accuracy is stated;
- the fit and its fiducial tests share the same initial conditions (ΛCDM, F5, F6 boxes 6-100).

## Other redshifts: z = 0.25 to 1.00 (released 2026-12-19)

User's decisions of 2026-12-19: the new redshifts go into haloemu for the threshold labels only, with the fast theory
tables. `b_nbar_pt` and `xi_hh_nbar_pt` (ΛCDM and fRn1) answer at any redshift from 0.25 to 1.00:

```python
from haloemu import get_registry
reg = get_registry(); th = [0.30, 0.70, 0.965, 0.80]; th5 = th + [-5.5]
x = reg.predict("xi_hh_nbar_pt", "fRn1", 0.6, th5)                       # the 406 pairs on the 40 shells at z = 0.6; about 1 s
p = reg.predict("xi_hh_nbar_pt", "LCDM", 0.6, th, r=[1.0, 5.0, 20.0, 80.0], lg_nbar=[-3.1, -5.5424, -6.0])   # radii; chosen samples
b = reg.predict("b_nbar_pt", "LCDM", 0.6, th)                            # b1E at the 28 samples, alpha0
x["redshift"], x["from_redshifts"], x["method"]                          # 0.6, the four trained redshifts, how it was made
```

**The redshift is the true redshift** (0.6 means *z* = 0.6), as for [`hmf`](hmf.md). The plain labels `b_nbar` and
`xi_hh_nbar` stay at *z* = 0.25: asked at another redshift they raise and name the label to call. The velocity moments
of the threshold samples and of mass bins answer at any redshift from 0.25 to 1.00 too since 2026-12-21: emulators
trained at 0.5054, 0.7482 and 0.9990, interpolated in between ([velocity page](pt-velocity.md#other-redshifts-z-05054-07482-09990-released-2026-12-21)). The mass-bin label `xi_hh_massbin` follows the two threshold labels to these redshifts:
[mass bins at other redshifts](#mass-bins-at-other-redshifts-z-025-to-100-since-2026-12-19).

### What answers at a redshift

| redshift asked for | what answers |
|---|---|
| within 0.005 of 0.25 (the registry's rule for every label) | the emulators released at 0.25 (their data are of *z* = 0.2538): the same numbers as before, in every key |
| within 0.002 of 0.5054, 0.7482 or 0.9990 (so also *z* = 1.00) | the emulator trained at that redshift |
| anywhere else between 0.255 and 1.00 | all four emulators evaluated at the cosmology for the same samples (fixed number density) and the same *r*; ξ itself, *b*₁ and α₀ interpolated in the scale factor with a monotone piecewise cubic through the four values |
| below 0.245 or above 1.001 | `RedshiftNotServed` (a `FileNotFoundError` and a `ValueError`) |

The interpolation is ptbackbone's (`ptbb/smallscale/zinterp.py`, scipy's `PchipInterpolator`), unchanged: between two
trained redshifts the result never leaves the range of their two values, nothing is fitted and no fiducial run enters. A
plain cubic through ln(1 + ξ) was tried first there and overshot below 2 Mpc/*h*, where close pairs are excluded and ξ
falls to −1 at a radius that moves with redshift.

The emulators of the three new redshifts are the *z* = 0.25 method with its settings, trained on the same 68
cosmologies (models 1-64 and 69-72; the f(R) small-scale emulators also on F5, boxes 2-5) at the same 28 number densities
and 40 shells. The Tinker anchor of the bias takes the mean overdensity of the halo definition at each redshift (263.4,
230.9, 213.5, 202.6 times the mean density at *z* = 0.2538, 0.5054, 0.7482, 0.9990). The redshift labels, the exact redshifts
and these overdensities are held in one place, `haloemu/properties/pt_backbone/redshifts.py`. At the label 0.50 ptbackbone
has two sets of trained products; the one served is its set b (the seed-noise factor of the training data taken at the
exact redshift).

### What the dictionaries carry

At a trained redshift: every key of the *z* = 0.25 dictionaries, plus `redshift_exact`. Between trained redshifts: the same
keys without `b1E_err_frac`, `alpha0_err` and `lg_mass_cut`, which are statements about one trained emulator (ptbackbone's
interpolation drops them too). Every result away from 0.25 adds `redshift` (the redshift asked for), `from_redshifts` (the
exact trained redshifts used) and `method`. `validity` names the versions and the theory inputs per trained redshift, the
accuracy below and the known limits.

Samples sparser than the trained edge (`lg_nbar=[...]` below −5.542; for `b_nbar_pt` with `extrapolate=True`): at each
trained redshift the bias is continued with the Tinker relation of that redshift joined to the emulator at the edge, as
in ptbackbone's `predict_levels`. For ξ there are two rules, as at *z* = 0.25, and the next section describes them.

### Samples sparser than the trained edge at these redshifts (since 2026-12-20)

The ratio measured in the fiducial boxes, the default at *z* = 0.25 since 2026-12-08, has been measured at the other
trained redshifts too, and it is the default of `xi_hh_nbar_pt` at every redshift from 0.25 to 1.00. A sparse sample no
longer changes its rule at *z* = 0.255.

| keyword | what is served |
|---|---|
| none, or `continuation="measured"` | at each trained redshift, the edge sample's curve times the ratio measured in the fiducial ΛCDM boxes at that redshift; between trained redshifts these values are interpolated in the scale factor like every other sample |
| `continuation="rule"` | ptbackbone's rule (the edge sample's curve times the ratio of the linear biases), the only one served there until 2026-12-20, bit for bit |

The form is the one of *z* = 0.25 (ln ρ = [c1(*r*) + e(*r*)(x − x0)] Δ + c2(*r*) Δ², three numbers per separation
shell, no term in the cosmology), with the same samples, partner samples, shells and fit code. The tables
(`haloemu/properties/pt_backbone/continuation_table_z_v1.py`) were fitted on the 95 fiducial ΛCDM boxes not used in the
training at *z* = 0.7482 and 0.9990; there is no fiducial snapshot at 0.5054, so its table is the mean (a straight line in
the scale factor) of the fits at *z* = 0.4825 and 0.5290. The samples of the fit are the 45 to 2459 most massive haloes of
a box (lg *n* = −7.378 to −5.640: haloes above 10^14.70 to 10^14.17 *M*⊙/*h* at *z* = 0.75 and above 10^14.55 to 10^14.02 at
*z* = 1.00). Inside 2.11 Mpc/*h* (*z* = 0.505) and 1.88 Mpc/*h* (0.748, 0.999) the ratio of that shell is held (2.37 at
0.25). This table is of ξ only; since 2026-12-21 the velocity emulators of the three trained redshifts have their own
measured ratios for m10 and c20 ([velocity page](pt-velocity.md#samples-sparser-than-the-trained-edge)). `b1E` is the continued bias under both rules, and a
request without a sample beyond the trained edge gives the same numbers under both.

Tested at the fiducial cosmologies only, not over other cosmologies. One continued sample with a trained partner,
against the pair counts of the ΛCDM, F5 and F6 fiducial boxes at *z* = 0.75 and 1.00; rms over the 80 pairs of
(model / simulation − 1) of the band-averaged ξ, per cent. The numbers include the emulator's own error at the edge
sample and the noise of the boxes:

| separation | measured ratio | earlier rule |
|---|---|---|
| 3-5 Mpc/*h* | 2.2-3.6 | 6.5-7.6 |
| 5-10 Mpc/*h* | 1.4-3.5 | 6.5-7.8 |
| 10-20 Mpc/*h* | 0.9-1.5 | 4.5-5.3 |
| 20-40 Mpc/*h* | 1.5-2.1 | 2.9-4.8 |

For the 45 most massive haloes with the densest sample the earlier rule's ξ is 18-21 per cent too high at 3-10 Mpc/*h*;
the measured ratio is within 2.5 per cent there. Between trained redshifts, the ratio interpolated through the trained
redshifts agrees with direct measurements in the ΛCDM fiducial boxes at *z* = 0.604 and 0.883 within the noise (scatter
1.06 and 1.09 in units of the error, against 0.95 and 0.94 for a direct fit there); for the sparsest sample (the 45 most
massive haloes) with the densest partner it is 0 to 3 per cent low at 3-20 Mpc/*h*.

Limits to state with any use:

- below 3 Mpc/*h* it is not tested;
- pairs of two continued samples are not good, as at *z* = 0.25: the 165 with the 638 most massive haloes of a box are
  9-14 per cent low at 5-20 Mpc/*h* (the earlier rule 11-26 per cent low), the 45 with the 165 most massive 14-31 per cent
  low (within about three times the noise of the boxes);
- F5 at *z* = 0.75 is 2-2.5 per cent low at 3-20 Mpc/*h* for the sparsest samples with the densest partner (F6, and
  both models at *z* = 1.00, are within about 1.5 per cent);
- cosmologies other than the fiducial ones are not tested at these redshifts, and the ratio has no term in the
  cosmology (at *z* = 0.25 it was seen to fall with rising Ω_m);
- samples sparser than lg *n* = −7.38 follow the same form, not tested.

Where one emulator hands over to the interpolation, ξ steps by its own growth and no more. The *z* = 0.25 emulators
answer up to *z* = 0.2558 (so nothing changes at 0.255); at 0.2558 the step is up to 0.12 per cent for trained samples,
0.34 for one continued sample and 0.64 for two (at 4-90 Mpc/*h*, one cosmology per gravity model); across the windows of
0.002 around the other trained redshifts it is up to 0.13, 0.18 and 0.24 per cent. Until 2026-12-20 a continued sample
jumped at *z* = 0.255 by 9 to 30 per cent at 4-9 Mpc/*h*.

Source: ptbackbone `scripts/z_sparse_measure.py` (pair counts), `scripts/z_sparse_fit.py` (fit and checks),
`scripts/z_sparse_rule_test.py` (against the earlier rule).

### Theory inputs at the new redshifts

The default (`tables="emulated"`) needs no CAMB and no one-loop calculation at any redshift:

- ΛCDM: no new table emulator per redshift. The linear growth does not depend on scale, so the theory inputs at redshift
  *z* are those of *z* = 0.2538 at the amplitude *S*_8 *D*(*z*) / *D*(0.2538). That amplitude falls below the range of
  `tabemu_pt` (0.65-0.945) for part of the training range, so a second ΛCDM table emulator covers 0.45-0.65:
  `tabemu_pt_low_s8` (*z* = 0.25; 400 design points).
- fRn1: the growth depends on scale and redshift, so there is one table emulator per redshift, `tabemu_pt_node` (labels
  0.50, 0.75, 1.00; 412, 412 and 396 design points). Its ΛCDM part is the pair above; each file records one sha256 of the
  two ΛCDM files it was fitted against, checked whenever it is built or used.

`tables="runtime"` works at the new redshifts too: CAMB and velocileptors at each trained redshift used (40-70 s each at a
new cosmology, four of them between redshifts, then kept). Against the default at (0.30, 0.70, 0.965, 0.80[, −5.5]): ΛCDM at
*z* = 0.7482, ξ at 2-80 Mpc/*h* 0.012 per cent rms (largest 0.06); fRn1 at *z* = 0.5054, 0.027 per cent (largest 0.10); *b*₁
within 0.0002 per cent. The four new labels (`b_nbar_pt_node`, `xi_hh_nbar_pt_node`, `tabemu_pt_node`,
`tabemu_pt_low_s8`) are ingredients: call `b_nbar_pt` and `xi_hh_nbar_pt`.

### Accuracy

All numbers are ptbackbone's own tests, read from its files; none was measured again here and no leave-one-out test was
run. They are quoted only inside the limits set from observations: Ω_m 0.22-0.37, *h* 0.65-0.75, *n*_s 0.95-0.985, *S*_8
0.70-0.90, log₁₀|*f*_R0| below −4.8. The edges of the trained range are a buffer by design. The ΛCDM, F5 and F6 100-box
runs share their initial conditions and count as one test, not three.

At the trained redshifts, against the 100-box runs (the *z* = 0.25 values of [the section above](#accuracy-and-its-caveat)
are 0.41 / 0.82 / 0.37 per cent in *b*₁ and 0.34 / 0.29 / 0.65 per cent in ξ for ΛCDM):

| *z* | run | *b*₁, rms per cent over the 28 samples (dense / sparse samples) | ξ, median error of all pairs, per cent, 2-10 / 10-30 / 30-50 Mpc/*h* | below 2 Mpc/*h*, in data errors |
|---|---|---|---|---|
| 0.5054 | ΛCDM | 0.58 (0.30 / 0.83) | 0.64 / 0.31 / 0.55 | 0.55 |
| 0.5054 | F5 (boxes 2-5 are in the f(R) training set) | 1.29 (0.76 / 1.81) | 0.72 / 0.36 / 0.75 | 0.81 |
| 0.5054 | F6 | 0.72 (0.44 / 0.95) | 1.16 / 0.47 / 0.72 | 0.82 |
| 0.7482 | ΛCDM | 1.03 (0.38 / 1.79) | 0.56 / 0.27 / 0.57 | 0.59 |
| 0.7482 | F5 | 1.91 (1.25 / 2.59) | 0.98 / 0.50 / 0.97 | 1.09 |
| 0.7482 | F6 | 1.23 (0.32 / 2.04) | 0.76 / 0.55 / 0.59 | 0.60 |
| 0.9990 | ΛCDM | 0.62 (0.24 / 1.20) | 0.46 / 0.27 / 0.76 | 0.57 |
| 0.9990 | F5 | 1.14 (1.01 / 1.69) | 0.58 / 0.40 / 0.97 | 0.75 |
| 0.9990 | F6 | 0.48 (0.19 / 0.92) | 0.58 / 0.46 / 0.95 | 0.53 |

The noise of the 100-box fits of *b*₁ themselves is 0.2 per cent for the densest samples and up to 0.7-0.9 per cent for the sparsest. The training cosmologies inside the limits (8 ΛCDM:
models 2, 4, 20, 36, 39, 50, 53, 70; 6 f(R): 2, 4, 20, 36, 39, 53; all in the training set), against their own fits and
data: *b*₁ 1.1-1.4 per cent rms at every redshift; ξ 0.44-0.59 data errors at 2-10 Mpc/*h*, 0.67-0.76 at 10-30 and
0.79-0.93 at 30-50.

Between the trained redshifts (the 100-box runs at their seven snapshots between them, *z* = 0.40 to 0.88, boxes
6-100): the rms error of ξ of the dense pairs (both samples lg *n* ≥ −4.2) at 2-50 Mpc/*h* is 0.11-0.53 per cent (ΛCDM),
0.19-0.99 (F5) and 0.32-0.61 (F6), the same as at the trained redshifts in that test (0.16-0.72, 0.29-1.01, 0.17-0.63).
Below 2 Mpc/*h* the difference is 0.7-0.9 (ΛCDM), 1.3-2.5 (F5) and 0.8-1.3 (F6) errors of a five-box mean between the
trained redshifts against 0.8-0.9, 1.9-2.6 and 1.1-1.3 at them: the interpolation adds nothing visible to the emulators'
own error. Across cosmologies: *z* = 0.505 predicted from the three other trained redshifts (a gap twice as wide as any
real one, so an upper bound), for the training cosmologies inside the limits, is 0.8-1.8 per cent (ΛCDM) and 0.9-2.3 per
cent (f(R)) from the 0.505 emulator at 2-50 Mpc/*h*, and 0.99-1.11 and 1.23-1.58 data errors from their data (the 0.505
emulator itself: 0.54-0.88 and 0.70-0.92).

Samples sparser than the trained edge with the earlier rule (`continuation="rule"`, the default until 2026-12-20),
tested on the five measured samples lg *n* = −5.64 to −6.031 at the 100-box runs at *r* ≥ 5 Mpc/*h*: ξ of a new and a
trained sample is within 2-6 per cent rms at 5-10 Mpc/*h* and 1.3-2.7 at 10-50; the continued *b*₁ is −0.6 to +5.7 per
cent from the fits. Pairs of two new samples are worse: 3-10 per cent at 5-10 Mpc/*h* and 3-8 at 30-50. The default
since then, the measured ratio, has its own test (the section "Samples sparser than the trained edge at these
redshifts" above).

The table emulators inside the limits add far less: `tabemu_pt_low_s8` at its 15 held-out points inside the limits, the
PT ξ 0.05 per cent rms (99th percentile 0.25, largest 0.84); the f(R) table emulators at their 7 held-out points inside
the limits, the final ξ_hh 0.008-0.012 per cent rms (largest 0.05-0.09).

### Known limits

- *z* = 0.75: the emulated *b*₁ of the samples sparser than lg *n* = −5 is about 2 per cent low at the ΛCDM, F5 and F6
  100-box runs alike (means of the sparse samples −1.7, −1.5, −1.8 per cent; one test). The cause was looked for in
  ptbackbone and no error found; the user accepted these emulators on 2026-12-19.
- *z* = 1.00, default path: the corner Ω_m above about 0.31 with *S*_8 within 0.02 of the lower edge 0.65 is refused
  (`RangeError`: the rescaled amplitude is below both ΛCDM table emulators). `tables="runtime"` works there. Because the
  interpolation uses all four trained redshifts, the refusal applies at every redshift above 0.255 that is not within
  0.002 of 0.5054 or 0.7482.
- Below 2 Mpc/*h* the interpolation between redshifts is as good as the emulators themselves, but that is known only in
  units of the error of a five-box mean, not in per cent.
- The fiducial runs' own initial spectrum differs from CAMB's: ξ from the fast or the run-time tables is 0.35 per cent
  (rms, 2-80 Mpc/*h*) from ξ with the stored tables of the fiducial runs. This is a property of those runs' initial
  conditions, not an emulator error.
- Samples sparser than the trained edge: the default (the measured ratio, since 2026-12-20) is tested at the fiducial
  cosmologies only, from 3 Mpc/*h*, for one continued sample with a trained partner; pairs of two continued samples come
  out 9-31 per cent low at 5-20 Mpc/*h*. The earlier rule is tested to lg *n* = −6.031 at *r* ≥ 5 Mpc/*h* only.
- Near *z* = 0.255 the *z* = 0.25 emulators (data of *z* = 0.2538, answering for every *z* up to 0.2558) hand over to
  the true redshift; ξ steps there by up to 0.12 per cent for trained samples and up to 0.64 per cent for samples beyond
  the trained edge.
- No variance of ξ at any redshift; no error bar of *b*₁ between the trained redshifts.

### What was released

Sixteen new entries and no change of an existing one (every emulator file that existed before has the sha256 it had):
`b_nbar_pt_node` and `xi_hh_nbar_pt_node` (ΛCDM and fRn1, labels 0.50, 0.75, 1.00), `tabemu_pt_node` (fRn1, the same
labels) and `tabemu_pt_low_s8` (ΛCDM, 0.25); 147 MB of emulator files, of which 105 MB are the table emulators. Source:
ptbackbone, branch `xi-z0505-20261217`, commit 2f4448a. From a fresh `Registry()`, `b_nbar_pt` and `xi_hh_nbar_pt` at the
three trained redshifts and at *z* = 0.40, 0.62, 0.88, on the shells, at 27 radii and for five samples (two sparser than
the trained edge), at seven cosmologies, are identical to ptbackbone's own predictions in all 2100 arrays compared.
Record: `analysis/pt_backbone_redshift_release_20261219_v1/` (`README.md`, `release.json`, `reproduction.json`); release
script `haloemu/campaigns/pt_backbone_redshift_release_20261219.py`; code
`haloemu/properties/pt_backbone/threshold_redshift.py` and `tabemu_redshift.py`; tests
`haloemu/tests/test_pt_backbone_redshift.py`.
