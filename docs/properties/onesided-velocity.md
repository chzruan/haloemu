# One-sided velocities of halo pairs — `vel_massbin_onesided`, `vel_nbar_pt_onesided`, `vel_nbar_pt_onesided_second`, `vel_nbar_pt_onesided_share`

Added 2026-12-22 for ΛCDM and *f(R)* (`LCDM`, `fRn1`) at *z* = 0.25 **only**. They give, for **each** member of a halo
pair, its mean velocity towards its partner and its mean square velocity along and across the pair. The kSZ halo model
needs these apart, because each halo's velocity is weighted by its own optical depth; the pairwise moments are only
their combinations.

| label | what | kind |
|---|---|---|
| `vel_massbin_onesided` | `w`, `par`, `perp` of the member in **mass bin** *a* with a partner in bin *b*: what the kSZ model asks for | recipe |
| `vel_nbar_pt_onesided` | `w` of density-threshold samples: the released `m10` times the share | recipe |
| `vel_nbar_pt_onesided_second` | `par` and `perp` of density-threshold samples | trained |
| `vel_nbar_pt_onesided_share` | the part of a pair's infall carried by each member | trained |

Read first:

- **z = 0.25 only.** No one-sided velocities are measured at another redshift; a call at another redshift raises.
- **The mean is the released `m10` times an emulated share**: `w[i, j] + w[j, i] = -m10[i, j]` exactly.
- **Single cells are worse than the medians.** The tables below give the median and the 95th percentile; for the
  more massive member at small separations the 95th percentile is 5-10 per cent.
- **Pairs of two rare samples at small separations are built by a rule**, not emulated (`filled`); in mass bins
  such cells are for sums over bins, not for single bin pairs.
- **Above about 10^14.6 *M*⊙/*h*** (lg *n* < −6.031, to −7.38) the labels follow a continuation measured in the ΛCDM
  fiducial boxes and tested in F5 and F6 too, at no other cosmology; *w* there is 3–6 per cent low (`m10`'s own continuation).
- **Reviewed** by three independent reviewers on 2026-12-22; their findings are fixed in this version (2).

## Definitions

For two samples (or mass bins) *i* and *j* and a pair at separation *r*, with **r̂** pointing from the member of
sample *i* to its partner in sample *j* (the definitions of `halocat.onesided_velocity`):

| quantity | definition | units |
|---|---|---|
| `w[i, j, r]` | ⟨**v**_i · **r̂**⟩, the mean velocity of the member of *i* towards its partner | km/s, positive for infall |
| `par[i, j, r]` | ⟨(**v**_i · **r̂**)²⟩, its mean square velocity along the pair, about zero | (km/s)² |
| `perp[i, j, r]` | ⟨\|**v**_i,⊥\|²⟩ / 2, one component across the pair | (km/s)² |
| `share[i, j, r]` | `w[i, j] / (w[i, j] + w[j, i])` | `share[i, j] + share[j, i] = 1` |

None is symmetric in (*i*, *j*): the first index is always the member whose velocity is taken. In linear theory the
share tends to *b_j* / (*b_i* + *b_j*): the member of the more massive sample is the slower one. Far from the partner
`par` and `perp` are the one-dimensional velocity dispersion of the haloes of the member's sample (about 300 km/s at
the fiducial cosmology).

## Mass bins: `vel_massbin_onesided`

```python
import numpy as np
from haloemu.registry import get_registry
reg = get_registry()
theta = [0.3089, 0.6774, 0.9667, 0.827914]                    # Omega_m, h, n_s, S_8; fRn1: + logf_R0

o = reg.predict("vel_massbin_onesided", "LCDM", 0.25, theta, edges=[13.0, 13.5, 14.0, 14.4, np.inf])
# o["w"], o["par"], o["perp"]   (n_bin, n_bin, 59): the member in bin a, its partner in bin b
# o["var_par"] = par - w^2;  o["m10"] = -(w[a, b] + w[b, a])
# o["N_bin"]  the pair weight n_a n_b <1 + xi> (symmetric);  o["n_bin"];  o["xi_shell"]
# marks: inside_r_min, zero_pair_corner, filled_corner, no_value, weight_nonpositive, small_r,
#        par_not_positive, perp_not_positive, var_par_negative, continued_small_r
# allow_unvalidated=True: also the cells of bins above about 10^14.6 inside 3.5 Mpc/h (NaN by default; for sums over bins)
```

- **Edges**: ascending log₁₀ *M* in *M*⊙/*h* (default 0.1 dex over [12.8, 14.1]); the last may be `inf` (every halo
  above the last finite edge). Every finite edge must lie between lg *n* = −2.905 and −7.38 at the requested cosmology
  (about 10^12.55 to 10^15.0 at the fiducial), else the call raises. An edge sparser than lg *n* = −6.031 (10^14.6 at the
  fiducial, 10^14.36 to 10^14.77 inside the limits set from observations) rests on the
  [measured continuation](#above-the-sparsest-trained-sample-the-measured-continuation), fitted in ΛCDM and tested at the three fiducial runs (ΛCDM, F5, F6), at no other cosmology.
- **Method**: the threshold-to-bin conversion of `vel_massbin` and `xi_hh_massbin`, for ordered pairs: mass edges to
  densities by `hmf`; the pair density from `xi_hh_nbar_pt`; the three quantities on halocat's 33 samples, linear in
  (lg *n*₁, lg *n*₂) between them; the four-corner difference of the pair-weighted sums (first index the member's
  edge). A threshold pair inside its minimum separation counts as zero pairs.
- Its `m10` equals `vel_massbin_m10` to 5 parts in 100,000 for the default bins.
- About 7 s for the first call at a cosmology.

Accuracy, measured at the three fiducial runs against mass-rank bins of boxes 6–100 (edges given as densities).
Each entry: **median ; 95th percentile** of |emulated / measured − 1| in per cent, the range over ΛCDM, F5, F6, for
**bins of about 0.2 dex**. "light" = below about 10^13.6 *M*⊙/*h*, "middle" = 10^13.6 to 10^14.4, "heavy" = above
10^14.4.

| w | 2.1-5 Mpc/*h* | 5-20 Mpc/*h* | 20-60 Mpc/*h* | 60-154 Mpc/*h* |
|---|---|---|---|---|
| light member, light partner | 0.7-0.8 ; 2.9-3.8 | 0.3-0.5 ; 1.2-1.7 | 0.2-0.4 ; 0.6-1.5 | 0.4-0.9 ; 1.4-1.8 |
| light member, middle partner | 0.8-1.1 ; 2.8-3.3 | 0.4-0.8 ; 1.9-2.1 | 0.4-0.8 ; 1.2-1.9 | 0.5-1.5 ; 1.3-3.1 |
| light member, heavy partner | 1.1-2.0 ; 4.2-4.9 | 0.8-1.6 ; 2.3-3.5 | 1.0-1.7 ; 2.5-3.4 | 0.6-1.5 ; 2.3-2.9 |
| middle member, light partner | 2.8-3.2 ; 14-17 | 1.1-1.2 ; 5.1-5.8 | 0.5-1.1 ; 1.8-2.7 | 0.8-1.6 ; 2.6-4.9 |
| middle member, middle partner | 2.3-3.4 ; 7.8-9.5 | 1.6-2.2 ; 5.9-6.5 | 0.7-1.5 ; 2.8-3.7 | 1.1-2.0 ; 3.5-5.5 |
| middle member, heavy partner | 2.4-3.1 ; 9.2-12 | 2.5-2.9 ; 8.7-10 | 1.4-1.7 ; 5.0-5.4 | 1.3-1.7 ; 4.1-4.9 |
| heavy member, light partner | 8.8-10 ; 43-52 | 2.7-4.2 ; 12 | 1.3-1.8 ; 4.2-5.4 | 1.1-1.6 ; 3.5-4.6 |
| heavy member, middle partner | 6.5-9.7 ; 22-27 | 3.7-4.3 ; 15-17 | 2.5-2.8 ; 6.8-7.9 | 2.0-2.4 ; 6.5-7.8 |
| heavy member, heavy partner | 4.2-6.6 ; 9.8-15 | 2.2-3.2 ; 7.1-15 | 1.9-3.8 ; 4.9-6.6 | 2.3-2.9 ; 10-11 |
| one sample or bin with itself | 1.0-1.2 ; 6.8-7.3 | 0.6-1.1 ; 6.1-9.5 | 0.4-1.2 ; 3.3-4.1 | 0.9-1.6 ; 2.3-4.4 |
| cells with a corner built by the rule | 4.1-5.7 ; 14-20 | 3.8-4.1 ; 14-16 | - ; - | - ; - |

| par | 2.1-5 Mpc/*h* | 5-20 Mpc/*h* | 20-60 Mpc/*h* | 60-154 Mpc/*h* |
|---|---|---|---|---|
| light member, light partner | 0.2-0.9 ; 0.8-1.6 | 0.2-0.5 ; 0.5-1.3 | 0.2-0.4 ; 0.3-0.6 | 0.2-0.3 ; 0.4-0.5 |
| light member, middle partner | 0.6-0.8 ; 1.8-3.3 | 0.3-0.6 ; 1.3-1.8 | 0.2-0.4 ; 0.5-0.9 | 0.2-0.3 ; 0.4-0.6 |
| light member, heavy partner | 0.8-1.3 ; 2.7-3.5 | 0.7-0.9 ; 2.2-2.6 | 0.3-0.7 ; 1.1-1.5 | 0.2-0.4 ; 0.6-0.8 |
| middle member, light partner | 0.8-1.0 ; 2.6-3.7 | 0.3-0.7 ; 1.5-1.8 | 0.3-0.5 ; 0.9-1.0 | 0.3-0.5 ; 0.6-1.1 |
| middle member, middle partner | 2.0-2.5 ; 15-25 | 1.0-1.3 ; 4.5-5.4 | 0.5-0.7 ; 2.5-2.9 | 0.3-0.5 ; 1.0-1.2 |
| middle member, heavy partner | 4.5-6.7 ; 32-39 | 2.5-2.8 ; 9.9-12 | 1.0-1.3 ; 4.3-5.0 | 0.5-0.7 ; 1.5-1.7 |
| heavy member, light partner | 1.2-1.6 ; 3.3-5.3 | 0.9-1.2 ; 3.0-3.5 | 0.3-0.6 ; 1.0-1.3 | 0.3-0.6 ; 0.8-1.3 |
| heavy member, middle partner | 4.6-6.0 ; 30-41 | 3.0-3.2 ; 9.8-12 | 1.0-1.5 ; 5.0-5.3 | 0.6-0.9 ; 1.8-1.9 |
| heavy member, heavy partner | 4.8-7.7 ; 12-24 | 4.9-5.2 ; 11-13 | 2.5-3.2 ; 8.7-9.5 | 1.0-1.3 ; 2.8-3.9 |
| one sample or bin with itself | 1.4-1.6 ; 18-22 | 0.7-1.2 ; 10-12 | 0.3-0.6 ; 4.3-4.7 | 0.3-0.4 ; 1.1-1.5 |
| cells with a corner built by the rule | 7.8-11 ; 42-56 | 6.2-8.4 ; 16-25 | - ; - | - ; - |

| perp | 2.1-5 Mpc/*h* | 5-20 Mpc/*h* | 20-60 Mpc/*h* | 60-154 Mpc/*h* |
|---|---|---|---|---|
| light member, light partner | 0.2-0.5 ; 0.5-1.2 | 0.1-0.3 ; 0.3-0.8 | 0.2 ; 0.3-0.5 | 0.2-0.4 ; 0.3-0.6 |
| light member, middle partner | 0.5-0.8 ; 2.4-3.3 | 0.3-0.4 ; 1.4-2.0 | 0.2-0.3 ; 0.4-0.7 | 0.2-0.3 ; 0.4-0.7 |
| light member, heavy partner | 1.3-1.9 ; 3.6-5.4 | 1.2-1.6 ; 2.6-3.5 | 0.3-0.4 ; 0.8-0.9 | 0.3 ; 0.6-0.8 |
| middle member, light partner | 0.4-0.8 ; 2.1-2.6 | 0.3-0.5 ; 1.1-1.6 | 0.3-0.4 ; 0.6-0.9 | 0.3-0.5 ; 0.5-0.9 |
| middle member, middle partner | 1.5-2.1 ; 11-12 | 0.8-1.1 ; 3.3-4.3 | 0.4-0.5 ; 1.5-1.7 | 0.3-0.5 ; 0.8-1.1 |
| middle member, heavy partner | 5.2-6.6 ; 23-32 | 2.3-2.9 ; 7.6-11 | 0.7-0.9 ; 3.9-4.1 | 0.4-0.6 ; 1.3-1.4 |
| heavy member, light partner | 0.9-2.0 ; 3.3-4.8 | 0.7-0.9 ; 2.0-2.6 | 0.4-0.8 ; 0.9-1.6 | 0.3-0.6 ; 0.6-1.2 |
| heavy member, middle partner | 3.7-4.8 ; 13-25 | 2.2-2.3 ; 6.2-7.5 | 1.0-1.1 ; 2.9-3.9 | 0.4-0.8 ; 1.2-1.7 |
| heavy member, heavy partner | 4.2-7.2 ; 11-20 | 3.7-4.5 ; 10-13 | 1.1-1.9 ; 3.9-4.2 | 0.6-1.0 ; 2.7-3.1 |
| one sample or bin with itself | 0.8-1.5 ; 11-15 | 0.4-1.0 ; 9.4-10 | 0.3-0.5 ; 3.0-4.1 | 0.3-0.4 ; 1.3 |
| cells with a corner built by the rule | 6.2-7.8 ; 21-30 | 5.2-6.1 ; 14-18 | - ; - | - ; - |

- The measurement's own noise is a third to two thirds of the medians in most classes.
- **Bins of about 0.07 dex are two to four times worse** (tables in the record).
- **Cells with a corner built by the rule** (`filled_corner`: pairs of two bins above about 10^14 inside about
  12 Mpc/*h*; 303 of 6062 cells for these bins) are for sums over bins, not for single bin pairs.
- **Impossible values** (a negative mean square) can come out of the differencing; they are returned and marked. At
  the ΛCDM fiducial with 0.2-dex bins: 3, 0 and 14 cells (`par`, `perp`, `var_par`), all in pairs of two bins above about 10^14.3;
  with 0.07-dex bins 146, 106 and 235 of 54653.
- **Sums over bins** are much better than single bin pairs, because adding bins undoes the differencing.
- **Pair weights** `N_bin` against the measured pair counts: 1.0 ; 9.5 per cent at 2.1–5 Mpc/*h*, 0.3 ; 3.3 at 5–20,
  0.06 ; 0.7 at 20–60 (ΛCDM, 0.2-dex bins; F5 up to twice that).
- **Below 2.12 Mpc/*h*** (`small_r`): light bins 0.5–0.9 per cent; with a middle or heavy bin not reliable, and some
  cells have no value (`no_value`). `vel_massbin_m10` returns NaN there by default; this label returns what it has.
- **`var_par`** is not reliable where *w*² is close to `par`: a light or middle member with a heavy partner below
  about 5 Mpc/*h*.
- **The map from mass to density** was tested at the three fiducial cosmologies (it changes the three quantities by
  0.00–0.16 per cent); away from them it is not tested against measured bins.

## Above the sparsest trained sample: the measured continuation

Samples and mass-bin edges sparser than the sparsest trained sample (lg *n* < −6.031: haloes above about 10^14.6 *M*⊙/*h*
at the fiducial cosmology) are served down to lg *n* = −7.38 (10^15.0 at the fiducial, 10^14.74 to 10^15.22 inside the
limits set from observations), the limit of `vel_nbar_pt_m10`'s own continuation. Above that only the open top bin.

```python
o = reg.predict("vel_massbin_onesided", "LCDM", 0.25, theta, edges=[13.0, 14.0, 14.4, 14.7, np.inf])
# a finite edge near 10^15.0 is refused at more than half of the cosmologies inside the limits: end with inf
# o["edge_continued"], o["continued_corner"]: which edges and cells rest on the continuation
o = reg.predict("vel_nbar_pt_onesided", "LCDM", 0.25, theta, lg_nbar=[-3.100, -6.031, -6.6, -7.2])   # o["continued"]
```

- **Form** (that of the halo correlation function's continuation, 7 December 2026): for each of five quantities of
  one sample with a dense partner — the odds of its share; the variance along the pair and `perp` of its member; the
  same two of a dense member with a partner in it — *X*(sample; *r*) = *X*(edge; *r*) exp[*c*₁(*r*) *D* + *c*₂(*r*) *D*²],
  *D* = lg *n*_edge − lg *n*_sample. *c*₁ and *c*₂ per shell are fitted on the 95 ΛCDM fiducial boxes (the samples of the
  31 to 500 most massive haloes of a box, from the kSZ project's split of the 1000 most massive): 590 numbers, no term
  in the cosmology; median residual of the fit 0.1–0.9 per cent. Every pair then follows from the rule for cells
  without a trained value. *w* is this share times `vel_nbar_pt_m10`'s own continuation.
- `extrapolate=False` refuses such samples in the threshold labels. Inside the trained range only halocat's 33
  samples are served; beyond it any density down to −7.38.

As served, against the measured pairs of the ΛCDM fiducial run (boxes 6–100, the boxes of the fit; "continued" = the
samples of the 62 to 500 most massive haloes). Each entry: median ; 95th percentile of |emulated / measured − 1| in
per cent (median signed offset).

| w | 2.5–5 | 5–20 | 20–60 | 60–154 Mpc/*h* |
|---|---|---|---|---|
| continued member, dense partner | 6.6 ; 37.6 (+2.0) | 2.6 ; 8.1 (-2.5) | 2.3 ; 7.4 (-2.3) | 2.7 ; 7.0 (+1.6) |
| continued member, sparse partner | 7.2 ; 44.2 (+0.4) | 4.3 ; 14.8 (-4.2) | 3.3 ; 9.7 (-2.1) | 2.4 ; 7.9 (+0.0) |
| continued member, rarest trained partner | 12.7 ; 21.9 (-12.7) | 7.4 ; 15.3 (-5.5) | 5.2 ; 10.4 (-4.4) | 3.8 ; 13.8 (+0.5) |
| continued member, continued partner | - | 11.1 ; 16.4 (-9.6) | 6.7 ; 15.6 (-6.2) | 7.1 ; 35.4 (-0.4) |
| dense member, continued partner | 4.5 ; 34.0 (+4.5) | 2.8 ; 5.8 (-2.8) | 3.8 ; 6.6 (-3.8) | 2.6 ; 5.2 (+2.5) |
| sparse member, continued partner | 4.4 ; 23.4 (+0.0) | 5.0 ; 11.3 (-5.0) | 4.1 ; 9.6 (-4.1) | 2.0 ; 5.5 (+1.5) |
| rarest trained member, continued partner | 9.3 ; 14.1 (-9.2) | 6.6 ; 15.7 (-5.6) | 5.6 ; 12.0 (-5.6) | 3.1 ; 11.2 (+1.5) |

| par | 2.5–5 | 5–20 | 20–60 | 60–154 Mpc/*h* |
|---|---|---|---|---|
| continued member, dense partner | 2.5 ; 6.8 (-0.7) | 0.9 ; 2.9 (+0.6) | 0.5 ; 1.5 (+0.4) | 0.3 ; 1.3 (+0.2) |
| continued member, sparse partner | 5.8 ; 22.1 (+3.1) | 1.8 ; 7.1 (-1.0) | 1.1 ; 4.3 (-0.4) | 0.4 ; 1.4 (+0.1) |
| continued member, rarest trained partner | 13.4 ; 23.7 (-13.3) | 5.5 ; 20.6 (-1.4) | 3.0 ; 7.3 (-1.2) | 0.8 ; 2.7 (-0.1) |
| continued member, continued partner | - | 8.1 ; 20.0 (-6.4) | 6.1 ; 15.9 (-4.1) | 2.6 ; 10.3 (-0.7) |
| dense member, continued partner | 7.4 ; 40.4 (+7.4) | 2.5 ; 7.1 (-2.5) | 1.8 ; 4.3 (-1.8) | 0.3 ; 0.6 (-0.2) |
| sparse member, continued partner | 7.2 ; 43.6 (+3.9) | 5.0 ; 14.1 (-4.7) | 2.2 ; 5.5 (-2.2) | 0.5 ; 1.6 (-0.4) |
| rarest trained member, continued partner | 11.4 ; 23.6 (-9.5) | 6.2 ; 23.0 (-4.1) | 3.6 ; 10.0 (-3.0) | 0.9 ; 3.9 (-0.1) |

Mass bins above 10^14.6 (between those samples; open top bin = the 62 most massive haloes):

| w | 2.5–5 | 5–20 | 20–60 | 60–154 Mpc/*h* |
|---|---|---|---|---|
| above 10^14.6 (continued) member, light partner | 25.7 ; 239.2 (-0.4) | 5.0 ; 25.8 (-2.7) | 3.4 ; 8.2 (-2.3) | 3.1 ; 8.7 (+0.9) |
| above 10^14.6 (continued) member, middle partner | 9.4 ; 38.4 (-4.1) | 7.4 ; 24.1 (-0.9) | 3.3 ; 11.9 (-0.9) | 3.6 ; 14.2 (-0.2) |
| above 10^14.6 (continued) member, heavy (trained samples) partner | - | 5.2 ; 17.2 (+2.7) | 7.8 ; 25.4 (-3.1) | 7.6 ; 30.8 (-0.8) |
| above 10^14.6 (continued) member, above 10^14.6 (continued) partner | - | 3.4 ; 6.4 (+2.2) | 5.4 ; 17.7 (-3.1) | 9.3 ; 52.2 (+0.4) |
| light member, above 10^14.6 (continued) partner | 2.2 ; 30.4 (+0.9) | 1.6 ; 5.5 (-1.4) | 2.9 ; 7.0 (-2.9) | 2.0 ; 5.7 (+1.5) |
| middle member, above 10^14.6 (continued) partner | 2.6 ; 7.6 (-1.5) | 4.3 ; 14.4 (-3.5) | 2.7 ; 8.0 (-2.0) | 2.5 ; 7.9 (+1.4) |
| heavy (trained samples) member, above 10^14.6 (continued) partner | - | 4.4 ; 14.3 (+0.3) | 5.4 ; 19.5 (-3.8) | 6.9 ; 26.9 (+3.1) |

| par | 2.5–5 | 5–20 | 20–60 | 60–154 Mpc/*h* |
|---|---|---|---|---|
| above 10^14.6 (continued) member, light partner | 4.6 ; 11.7 (-2.7) | 1.8 ; 6.5 (+0.3) | 0.6 ; 1.8 (+0.3) | 0.6 ; 1.3 (+0.2) |
| above 10^14.6 (continued) member, middle partner | 7.1 ; 20.3 (-2.3) | 3.7 ; 16.5 (+0.7) | 1.3 ; 6.5 (+0.1) | 0.8 ; 2.4 (+0.1) |
| above 10^14.6 (continued) member, heavy (trained samples) partner | - | 5.2 ; 21.4 (+1.9) | 5.1 ; 22.4 (-1.5) | 1.5 ; 7.1 (-0.4) |
| above 10^14.6 (continued) member, above 10^14.6 (continued) partner | - | 5.6 ; 15.6 (+5.4) | 4.5 ; 15.6 (+0.3) | 2.7 ; 12.0 (-0.2) |
| light member, above 10^14.6 (continued) partner | 4.2 ; 27.5 (+0.6) | 2.2 ; 9.2 (-0.2) | 1.2 ; 4.0 (-0.6) | 0.4 ; 0.9 (-0.3) |
| middle member, above 10^14.6 (continued) partner | 4.6 ; 17.5 (-2.2) | 5.4 ; 21.0 (-1.2) | 1.7 ; 7.1 (-0.8) | 0.6 ; 2.2 (-0.4) |
| heavy (trained samples) member, above 10^14.6 (continued) partner | - | 8.4 ; 46.4 (+3.7) | 4.0 ; 16.2 (-1.0) | 1.5 ; 6.6 (-0.6) |

### In F5 and F6

The same split of the most massive haloes was measured in the F5 and F6 fiducial runs on 22 December 2026 (boxes 6–100,
the same realisations as the ΛCDM boxes of the fit). The table stays the ΛCDM one: this is a test, not a second fit.

**The measured ratio, without any emulator.** Median |table / measured − 1| in per cent over the served samples, and
in brackets the signed difference of the measured ratio from ΛCDM's:

| quantity | F5 5–20 | F5 20–60 | F5 60–154 | F6 5–20 | F6 20–60 | F6 60–154 Mpc/*h* |
|---|---|---|---|---|---|---|
| odds of the share | 1.3 (-0.5) | 0.6 (-0.3) | 1.2 (-0.4) | 0.8 (+0.1) | 0.4 (-0.1) | 1.2 (-0.2) |
| variance along the pair, member | 0.7 (-0.5) | 0.6 (-0.5) | 0.6 (-0.5) | 0.3 (+0.0) | 0.2 (+0.0) | 0.2 (+0.0) |
| variance along the pair, dense member with a partner in it | 0.4 (-0.2) | 0.2 (+0.1) | 0.1 (+0.1) | 0.3 (+0.0) | 0.1 (+0.0) | 0.1 (-0.0) |
| `perp`, member | 0.7 (-0.3) | 0.5 (-0.4) | 0.5 (-0.5) | 0.3 (-0.0) | 0.2 (+0.0) | 0.2 (+0.0) |
| `perp`, dense member with a partner in it | 0.3 (-0.1) | 0.1 (-0.0) | 0.1 (-0.0) | 0.2 (+0.0) | 0.1 (+0.1) | 0.1 (+0.0) |

In F6 the ratio is ΛCDM's. In F5 the median over the tested samples differs by 0.5 per cent (a cluster's own dispersion
grows slightly less with rarity: 0.5–1.1 per cent less for the 62 most massive); for that rarest tested sample alone the
table is 1–3 per cent off. At 2.5–5 Mpc/*h* the odds differ by 4.4 per cent (their noise 5.3).

**As served.** Median |emulated / measured − 1| in per cent (median signed offset):

| threshold samples | ΛCDM 5–20 | F5 5–20 | F6 5–20 | ΛCDM 20–60 | F5 20–60 | F6 20–60 Mpc/*h* |
|---|---|---|---|---|---|---|
| *w*, continued member, dense partner | 2.6 (-2.5) | 5.6 (-5.6) | 1.6 (+0.3) | 2.3 (-2.3) | 4.4 (-4.4) | 2.4 (-2.2) |
| *w*, dense member, continued partner | 2.8 (-2.8) | 6.2 (-6.2) | 1.0 (+0.2) | 3.8 (-3.8) | 5.8 (-5.8) | 3.9 (-3.9) |
|   of which `m10`'s own continuation | 2.8 (-2.8) | 6.1 (-6.1) | 0.9 (+0.2) | 3.5 (-3.5) | 5.5 (-5.5) | 3.5 (-3.5) |
|   of which the share, continued member | 1.4 (+0.3) | 1.9 (+0.4) | 1.5 (+0.4) | 1.3 (+1.1) | 1.2 (+0.9) | 1.4 (+1.2) |
|   of which the share, dense member | 0.2 (-0.0) | 0.2 (-0.0) | 0.2 (-0.1) | 0.3 (-0.2) | 0.2 (-0.2) | 0.3 (-0.3) |
| `par`, continued member, dense partner | 0.9 (+0.6) | 0.8 (+0.2) | 1.0 (+0.8) | 0.5 (+0.4) | 0.7 (+0.7) | 0.5 (+0.4) |
| `par`, dense member, continued partner | 2.5 (-2.5) | 6.1 (-6.1) | 1.8 (+1.0) | 1.8 (-1.8) | 2.7 (-2.7) | 1.5 (-1.5) |
| `perp`, continued member, dense partner | 1.0 (+0.6) | 1.4 (+1.0) | 1.0 (+0.5) | 0.3 (+0.2) | 0.6 (+0.6) | 0.3 (+0.3) |
| `perp`, dense member, continued partner | 1.3 (+1.1) | 1.8 (+1.5) | 1.5 (+1.4) | 0.2 (-0.0) | 0.3 (+0.1) | 0.3 (+0.0) |
| `perp`, sparse member, continued partner | 7.5 (+7.5) | 9.1 (+9.1) | 7.8 (+7.8) | 0.6 (-0.5) | 0.6 (+0.2) | 0.7 (-0.5) |

| mass bins | ΛCDM 5–20 | F5 5–20 | F6 5–20 | ΛCDM 20–60 | F5 20–60 | F6 20–60 Mpc/*h* |
|---|---|---|---|---|---|---|
| *w*, light member, bin above 10^14.6 as partner | 1.6 (-1.4) | 3.4 (-3.4) | 1.4 (+0.6) | 2.9 (-2.9) | 3.9 (-3.9) | 3.1 (-3.1) |
| *w*, member above 10^14.6, light partner | 5.0 (-2.7) | 7.6 (-6.0) | 5.7 (+1.0) | 3.4 (-2.3) | 4.6 (-4.5) | 3.5 (-2.8) |
| `par`, light member, bin above 10^14.6 as partner | 2.2 (-0.2) | 3.5 (-0.9) | 2.5 (+1.2) | 1.2 (-0.6) | 1.9 (-0.4) | 1.0 (-0.2) |
| `par`, member above 10^14.6, light partner | 1.8 (+0.3) | 1.6 (-0.1) | 1.6 (+0.4) | 0.6 (+0.3) | 0.5 (+0.2) | 0.6 (+0.3) |
| `perp`, light member, bin above 10^14.6 as partner | 1.4 (+0.0) | 2.0 (-0.3) | 1.3 (+0.6) | 0.4 (+0.1) | 0.4 (+0.1) | 0.4 (+0.2) |
| `perp`, member above 10^14.6, light partner | 1.2 (+0.5) | 1.4 (+0.7) | 1.2 (+0.6) | 0.6 (+0.1) | 0.5 (+0.2) | 0.4 (+0.2) |

- **The share and the second moments hold in *f(R)*** as in ΛCDM (same realisations: this shows the dependence on
  gravity, not the noise of the fit).
- ***w* is limited by `m10`, not by the share.** *w* = −`m10` × share, and beyond its own trained edge
  `vel_nbar_pt_m10` is 3–4 per cent low in ΛCDM, 5–6 per cent low in F5 and 0–4 per cent low in F6 at 5–60 Mpc/*h* with
  a dense partner (3–5, 5–7, 2–4 with a sparse one), and 1–2 per cent high beyond 60 Mpc/*h*.
  `par` of a light halo near such a sample carries the same error through *w*².
- **Not tested at any other cosmology.** For the halo correlation function the same kind of ratio fell with rising Ω_m.
- `perp` of a sparse or rarest member with a continued partner is 8–19 per cent **high** below 20 Mpc/*h*, in all three runs.
- Below 5 Mpc/*h* the other classes are 1–13 per cent (median), with 95th percentiles up to 50; see the next section
  for the shells inside 3.5 Mpc/*h*.

### After the review of 23 December 2026: what the tests above do not show

An independent reviewer read this part (report: `analysis/onesided_velocity_review_20261222_v1/high_mass/REPORT.md`). It
found no wrong number and nothing to change in the code; the statements below were missing or too favourable.

**Small separations.** Inside 3.5 Mpc/*h* the *w* and `par` of a lighter halo next to a continued sample are too high, in
all three runs (these cells are NaN by default since later on 23 December; the numbers below are what
`allow_unvalidated=True` returns). Nearly all of it is `vel_nbar_pt_m10` beyond its own trained edge. Below 2.23 Mpc/*h* no such cell has a
value; in the shell 2.23–2.51 the coefficients are those of the next shell.

| signed median, per cent (ΛCDM / F5 / F6) | 2.23–2.51 | 2.51–2.81 | 2.81–3.15 | 3.15–3.54 Mpc/*h* |
|---|---|---|---|---|
| *w*, light halo next to a continued sample | +44 / +42 / +44 | +23 / +22 / +30 | +14 / +10 / +18 | +8 / +4 / +10 |
|   of which `m10`'s own continuation | +43 / +41 / +43 | +24 / +22 / +29 | +13 / +9 / +17 | +7 / +3 / +10 |
| `par`, the same light halo | +39 / +41 / +39 | +24 / +20 / +30 | +18 / +14 / +20 | +13 / +7 / +16 |
| `par`, sparse member, continued partner | +49 / +66 / +45 | +30 / +34 / +26 | +18 / +16 / +11 | +11 / +8 / +6 |
| `perp`, sparse member, continued partner | +36 / +34 / +32 | +20 / +23 / +19 | +17 / +17 / +14 | +23 / +18 / +21 |
| *w*, continued member, dense partner | +20 / +40 / +36 | +21 / +22 / +16 | +8 / -3 / +7 | -4 / -9 / -5 |

**The noise of the fit.** The 590 numbers were fitted on the 95 boxes they are tested on, and the F5 and F6 boxes are the
same realisations. Repeating the fit without one group of five boxes in turn gives the error below; it is the same at
every cosmology and in every bin above the edge, and it is not contained in the "as served" numbers.

| error from the noise of the fit, per cent | *D* | 2.5–5 | 5–20 | 20–60 | 60–154 Mpc/*h* |
|---|---|---|---|---|---|
| odds of the share | 0.30 | 2.3 | 0.9 | 0.6 | 0.9 |
| odds of the share | 1.21 | 8.3 | 2.8 | 1.9 | 3.6 |
| odds of the share | 1.35 | 10.4 | 3.4 | 2.3 | 4.4 |
| variance along the pair, member | 1.35 | 4.4 | 2.2 | 1.6 | 1.6 |
| `perp`, member | 1.35 | 2.9 | 1.7 | 1.6 | 1.5 |
| variance along the pair, dense member with a partner in it | 1.35 | 4.4 | 1.9 | 0.8 | 0.3 |
| `perp`, dense member with a partner in it | 1.35 | 2.0 | 1.2 | 0.7 | 0.3 |

Fitted on half of the boxes and compared with the other half, the odds are 2.6 per cent off at 5–20 Mpc/*h* (0.8 on
the boxes of that fit).

**The worst classes, and the rarest sample alone.**

| median ; 95th percentile (signed), per cent | ΛCDM 5–20 | F5 5–20 | F6 5–20 | ΛCDM 20–60 | F5 20–60 | F6 20–60 Mpc/*h* |
|---|---|---|---|---|---|---|
| *w*, two continued samples | 11.1 ; 16 (-9.6) | 12.6 ; 26 (-11.6) | 13.4 ; 21 (-9.3) | 6.7 ; 16 (-6.2) | 8.4 ; 20 (-8.4) | 9.8 ; 27 (-9.8) |
| *w*, a continued sample with itself | 8.9 ; 21 (-8.8) | 12.1 ; 26 (-11.3) | 12.5 ; 24 (-8.1) | 7.2 ; 15 (-7.2) | 8.2 ; 21 (-8.2) | 9.0 ; 32 (-9.0) |
| `par`, two continued samples | 8.1 ; 20 (-6.4) | 10.4 ; 31 (-5.0) | 11.5 ; 27 (-4.2) | 6.1 ; 16 (-4.1) | 5.9 ; 15 (-4.2) | 5.6 ; 18 (-4.6) |
| `par`, a continued sample with itself | 11.1 ; 31 (-6.4) | 10.7 ; 29 (-4.3) | 12.5 ; 32 (-4.6) | 4.9 ; 12 (-4.5) | 5.7 ; 13 (-4.4) | 5.7 ; 17 (-5.7) |
| `perp`, two continued samples | 6.9 ; 16 (+6.9) | 7.8 ; 12 (+7.8) | 8.3 ; 16 (+8.3) | 3.0 ; 11 (+2.0) | 3.2 ; 9 (+2.1) | 3.1 ; 11 (+2.1) |
| `perp`, a continued sample with itself | 5.3 ; 10 (+5.3) | 6.6 ; 13 (+6.0) | 5.7 ; 12 (+4.6) | 1.9 ; 10 (+1.8) | 2.9 ; 9 (+1.4) | 2.0 ; 8 (+1.9) |
| *w*, light halo towards the 62 most massive | 3.7 ; 7 (-3.7) | 7.8 ; 11 (-7.8) | 1.3 ; 5 (+0.3) | 4.4 ; 7 (-4.4) | 6.8 ; 11 (-6.8) | 4.6 ; 8 (-4.6) |
| `par` of that light halo | 4.3 ; 9 (-4.3) | 9.6 ; 13 (-9.6) | 2.3 ; 7 (+1.2) | 2.7 ; 5 (-2.7) | 3.9 ; 7 (-3.9) | 2.4 ; 4 (-2.4) |

**The step at the trained edge.** A sample just beyond the edge is built by the rule; the edge sample itself is emulated.

| step at the trained edge, 5–20 Mpc/*h* (ΛCDM): median ; 95th percentile ; largest, per cent | *w* | `par` | `perp` |
|---|---|---|---|
| edge sample as member, dense partner | 0.7 ; 3.4 ; 8.2 | 0.4 ; 1.3 ; 2.5 | 0.3 ; 0.9 ; 1.7 |
| edge sample as member, sparse partner | 2.6 ; 6.2 ; 7.4 | 1.5 ; 9.7 ; 14.2 | 0.8 ; 4.6 ; 8.0 |
| edge sample as partner, dense member | 0.2 ; 0.7 ; 1.3 | 0.5 ; 1.6 ; 2.4 | 0.7 ; 2.3 ; 3.1 |
| edge sample as partner, sparse member | 1.1 ; 4.0 ; 5.9 | 2.0 ; 9.9 ; 13.0 | 2.6 ; 9.1 ; 10.6 |

**Mass of the limits.** The limits are densities, so in mass they move with the cosmology (300 cosmologies inside the
limits set from observations per gravity). When the cosmology varies, end the edges with `inf` and put no finite edge
above 10^14.7.

| | ΛCDM | *f(R)* |
|---|---|---|
| log₁₀ *M* at lg n = −6.031: lowest – highest (median) | 14.38 – 14.75 (14.57) | 14.38 – 14.75 (14.57) |
| log₁₀ *M* at lg n = −7.38: lowest – highest (median) | 14.74 – 15.22 (14.98) | 14.76 – 15.21 (14.97) |
| a finite edge at 10^14.7 is refused at | 0 per cent | 0 per cent |
| a finite edge at 10^14.8 is refused at | 4 per cent | 5 per cent |
| a finite edge at 10^14.9 is refused at | 25 per cent | 23 per cent |
| a finite edge at 10^15.0 is refused at | 57 per cent | 60 per cent |
| a finite edge at 10^15.1 is refused at | 84 per cent | 89 per cent |

- Tested as served to lg *n* = −7.24 (the 62 most massive of a box); between that and −7.38 the table is inside the range
  of its fit, but nothing is tested as served.

### Inside 3.5 Mpc/*h*: not served by default (23 December 2026)

The user's decision of 23 December 2026 ("blank inside 3.5 Mpc/h"): in the shells centred inside 3.5 Mpc/*h* (the last
one is 3.15–3.54 Mpc/*h*) the *w*, `par` and `perp` of every pair with a sample sparser than lg *n* = −6.031 are NaN, and so
is every mass-bin cell built with such a sample (with `var_par` and `m10`). The cells are marked `continued_small_r`;
`allow_unvalidated=True` returns the numbers. The share, `vel_nbar_pt_m10` and the pair weights `N_bin` are returned as
before.

```python
o = reg.predict("vel_massbin_onesided", "LCDM", 0.25, theta, edges=[13.0, 14.0, 14.4, 14.7, np.inf])
# o["continued_small_r"]  (n_bin, n_bin, 59): True where w, par, perp, var_par, m10 are NaN for this reason
o = reg.predict("vel_massbin_onesided", "LCDM", 0.25, theta, edges=[13.0, 14.0, 14.4, 14.7, np.inf], allow_unvalidated=True)
# the numbers; use this form for a sum over mass bins (below)
```

- In mass bins the blank is made after the four-corner difference. It takes in the bin just below the first edge
  beyond the trained samples (its upper corner is such a sample) and every partner of the blanked bins.
- The cells are NaN and not zero: a zero is a velocity, and in a sum over bins it keeps the pairs in the pair weights
  while giving them no velocity.
- The next shell, 3.54–3.97 Mpc/*h*, is served. For threshold samples *w* is −2 to +6 and `par` −8 to +10 per cent off
  there, and `perp` of a sparse member with a continued partner +16 to +21 per cent.

**For a sum over mass bins, ask for the numbers.** The 4–66 per cent above are errors of single threshold samples. In the
sum the kSZ halo model forms in one shell, *S* = Σ τ_a g_b *N*_ab *X*_ab / Σ g_b *N*_ab, they largely cancel. Measured on
16 mass bins (four above the trained samples, the top one open) of the ΛCDM, F5 and F6 fiducial runs, boxes 6–100, in the
four shells from 2.23 to 3.54 Mpc/*h*, against the same sum of the measured pairs (`blank_sum_test.py` of
`analysis/onesided_highmass_20261222_v1`; emulated / measured − 1 in per cent, range over the shells and the three runs):

| quantity | weight of the member | weight of the partner | marked part of the weighted pairs, per cent | with the numbers | marked cells left out | marked cells set to zero | noise |
|---|---|---|---|---|---|---|---|
| *w* | *M*^0 | once | 0.4–0.4 | +0.0 to +0.4 | −1.1 to −0.6 | −1.5 to −1.0 | 0.0–0.0 |
| *w* | *M*^1 | once | 6.0–6.5 | −0.9 to −0.0 | −4.8 to −3.8 | −5.1 to −4.2 | 0.1–0.2 |
| *w* | *M*^1.5 | once | 17.3–19.2 | −1.8 to −0.3 | −13.5 to −10.2 | −13.8 to −10.6 | 0.3–0.7 |
| *w* | *M*^0 | *M*^1 | 6.0–6.5 | +0.3 to +1.8 | −14.6 to −6.5 | −20.1 to −12.1 | 0.1–0.1 |
| *w* | *M*^1 | *M*^1 | 12.4–16.1 | +0.2 to +2.3 | −22.0 to −15.5 | −26.9 to −20.6 | 0.3–0.6 |
| `par` | *M*^0 | once | 0.4–0.4 | −0.1 to +0.8 | −1.2 to −0.3 | −1.5 to −0.7 | 0.2–0.3 |
| `par` | *M*^1 | once | 6.0–6.5 | −0.4 to +0.4 | −6.2 to −5.4 | −6.5 to −5.8 | 0.3–0.4 |
| `par` | *M*^1.5 | once | 17.3–19.2 | −1.1 to +0.2 | −17.3 to −14.9 | −17.6 to −15.2 | 0.4–0.5 |
| `par` | *M*^0 | *M*^1 | 6.0–6.5 | −0.1 to +1.8 | −20.1 to −11.9 | −25.3 to −17.3 | 0.2–0.3 |
| `par` | *M*^1 | *M*^1 | 12.4–16.1 | +1.1 to +3.2 | −26.4 to −20.8 | −31.1 to −25.6 | 0.4–0.6 |

"Left out": the marked cells are dropped from the velocities and from the pair weights alike. Leaving the cells out, or
setting them to zero, puts the sum low by the part of the signal those pairs carry, which grows with the weight of the
massive haloes. In the next two shells (3.54–4.46 Mpc/*h*), where nothing is blanked, the sums are within 1.1 per cent
(*w*) and 1.6 per cent (`par`). Not tested: any cosmology other than the three fiducials, and other bin widths.


## Density-threshold samples

```python
o  = reg.predict("vel_nbar_pt_onesided", "LCDM", 0.25, theta)          # o["w"] (28, 28, 59), o["m10"], o["share"]
s2 = reg.predict("vel_nbar_pt_onesided_second", "LCDM", 0.25, theta)   # s2["par"], s2["perp"] (28, 28, 59)
s  = reg.predict("vel_nbar_pt_onesided_share", "LCDM", 0.25, theta)    # the share alone
o  = reg.predict("vel_nbar_pt_onesided", "fRn1", 0.25, theta + [-5.0], lg_nbar=[-3.100, -4.760, -6.031], fill=False)
```

- **Samples.** By default the 28 samples of `vel_nbar_pt_m10`, DENSEST first (halocat's stored data are ordered the
  other way). `lg_nbar=[...]` selects any of the 33 trained samples (the 28 and lg *n* = −5.640, −5.737, −5.835,
  −5.933, −6.031), in the order given, and any density sparser than −6.031 down to −7.38 (the measured
  continuation); a density between two trained samples raises.
- **`fill=True`** (the default): cells without a trained value are built by the rule below and marked
  (`filled_share` in the recipe, `filled` in the trained labels). `fill=False` leaves them NaN.
- `tables`, `far_line`, `threads`, `extrapolate`, `linear_pk`, `twin_linear_pk` go to `vel_nbar_pt_m10` unchanged.
  `return_var=True` raises; `seed_debias` is inert. About 0.1 s per new cosmology.

### How they are emulated

| | |
|---|---|
| data | halocat's one-sided product at *z* = 0.25: models 1–64 and 69–72, both gravities, five boxes added first; the 33 nested samples; the 59 shells of `grid59` |
| share | principal components of share / error over the cosmologies, each coefficient a linear mean in the parameters plus a Gaussian process (4 components; *f(R)*: the ΛCDM emulator plus the difference of the matched runs divided by \|f_R0\|^0.5, 3 components) |
| `par`, `perp` | the same for ln(moment / *S*), *S* = (*aHf*)² σ_u² the linear-theory velocity variance of the ΛCDM cosmology with the same four parameters (from `tabemu_pt`), 4 + 4 components |
| cells used | a cell of a run with at least 100 pairs; a cell is emulated if every training run with both samples has it |
| shared seeds, share | from 10 Mpc/*h*: the offset of the ΛCDM fiducial run (boxes 6–100 minus boxes 1–5) added; nothing below |
| shared seeds, `par` and `perp` | from 10 Mpc/*h*: multiplied by the fiducial ratio of the same cell; below: the fiducial large-scale difference of the same pair added as a variance (the bulk flows of the five shared boxes, +1.5 per cent at every separation) |

### Cells without a trained value

A cell of two rare samples holds too few pairs in a five-box run (the innermost shells: up to 4.5 Mpc/*h* for two
neighbouring sparse samples, 17.7 Mpc/*h* for the two rarest). The same cells with a dense partner *K* are emulated,
and the cell is built from them at the same shell (no fitted number; *K*: the mean over lg *n* = −3.88 to −3.10):

| quantity | rule | on measured pairs (ΛCDM fiducial) |
|---|---|---|
| share | odds[*i*, *j*] = odds[*i*, *K*] / odds[*j*, *K*], odds = share / (1 − share) (exact in linear theory) | within 0.003–0.007, the size of the noise |
| `par` | var[*i*, *j*] = var[*i*, *K*] + var[*K*, *j*] − var[*K*, *K*] for var = `par` − *w*², then `par` = var + *w*[*i*, *j*]² | 1.2–2.4 per cent |
| `perp` | `perp`[*i*, *j*] = `perp`[*i*, *K*] + (share[*i*, *j*] / share[*K*, *j*])² (`perp`[*K*, *j*] − `perp`[*K*, *K*]) | 3.7–3.9 per cent |

As served (with emulated ingredients) these cells are less accurate than that: see the last rows of the tables.
Inside about 1–2 Mpc/*h* the ingredients are missing too and the cell stays NaN.

### Accuracy

Against the fiducial runs (boxes 6–100), all 33 samples; **median ; 95th percentile** of |emulated / measured − 1| in
per cent, the range over ΛCDM, F5, F6. "dense" = lg *n* ≥ −4.1, "sparse" = −5.54 to −4.2, "rarest" = the five
samples below −5.54.

| w | 2.1-5 Mpc/*h* | 5-20 Mpc/*h* | 20-60 Mpc/*h* | 60-154 Mpc/*h* |
|---|---|---|---|---|
| dense member, dense partner | 0.1-0.3 ; 0.6-0.9 | 0.1-0.2 ; 0.3-0.6 | 0.1-0.3 ; 0.3-1.0 | 0.6-1.0 ; 1.0-1.8 |
| dense member, sparse partner | 0.3-0.4 ; 1.0-1.3 | 0.2-0.3 ; 0.8 | 0.1-0.3 ; 0.5-1.0 | 0.3-0.5 ; 0.9-1.4 |
| dense member, rarest partner | 0.9-1.7 ; 4.5-5.5 | 0.4-1.7 ; 1.3-3.4 | 1.1-1.9 ; 2.5-3.5 | 0.4-1.7 ; 2.0-2.8 |
| sparse member, dense partner | 1.0-1.3 ; 5.6-6.3 | 0.4 ; 1.9-2.2 | 0.2-1.0 ; 0.8-1.8 | 0.4-1.3 ; 1.4-2.3 |
| sparse member, sparse partner | 0.8-1.1 ; 3.2-4.3 | 0.7-0.8 ; 3.0-3.2 | 0.4-0.9 ; 1.5-2.1 | 0.5-0.8 ; 1.9-2.2 |
| sparse member, rarest partner | 1.9-2.9 ; 5.7-7.8 | 1.3-2.4 ; 4.6-6.5 | 1.6-2.1 ; 4.2-5.4 | 0.8-1.3 ; 3.1-3.9 |
| rarest member, dense partner | 4.1-4.8 ; 10-15 | 1.1-2.0 ; 4.0-6.3 | 0.9-1.6 ; 3.1-4.9 | 0.9-1.0 ; 2.9-3.8 |
| rarest member, sparse partner | 2.4-4.2 ; 9.2-12 | 1.7-1.9 ; 5.6-7.2 | 1.4-1.9 ; 4.1-5.2 | 1.3-1.4 ; 4.3-4.6 |
| rarest member, rarest partner | 4.2-6.1 ; 9.0-16 | 2.8-3.7 ; 6.8-10 | 3.1-4.7 ; 7.0-9.5 | 1.9-2.6 ; 5.8-6.5 |
| cells built by the rule, 28 default samples | 1.0-2.8 ; 2.4-5.6 | - ; - | - ; - | - ; - |
| cells built by the rule, with a rarest sample | 2.9-4.9 ; 9.1-13 | 2.6-3.5 ; 7.3-9.9 | - ; - | - ; - |

| par | 2.1-5 Mpc/*h* | 5-20 Mpc/*h* | 20-60 Mpc/*h* | 60-154 Mpc/*h* |
|---|---|---|---|---|
| dense member, dense partner | 0.1-0.3 ; 0.4-0.8 | 0.1-0.2 ; 0.3-0.7 | 0.2-0.3 ; 0.2-0.5 | 0.2-0.3 ; 0.3-0.5 |
| dense member, sparse partner | 0.4-0.7 ; 1.3-1.9 | 0.2-0.4 ; 0.9-1.1 | 0.1-0.3 ; 0.4-0.7 | 0.2-0.3 ; 0.4-0.6 |
| dense member, rarest partner | 0.9-1.4 ; 2.8-3.4 | 0.7-1.0 ; 1.9-2.3 | 0.4-0.8 ; 1.3-1.5 | 0.3 ; 0.5-0.8 |
| sparse member, dense partner | 0.4-0.5 ; 1.5-2.1 | 0.3-0.4 ; 1.0-1.1 | 0.2-0.3 ; 0.5-0.6 | 0.2-0.4 ; 0.4-0.6 |
| sparse member, sparse partner | 0.7-0.9 ; 3.1-4.8 | 0.7-0.8 ; 2.7-3.0 | 0.3-0.4 ; 1.4-1.6 | 0.2-0.4 ; 0.6-0.7 |
| sparse member, rarest partner | 2.2-4.1 ; 8.9-18 | 1.7-2.2 ; 6.6-7.2 | 0.7-0.9 ; 3.6-4.0 | 0.4-0.5 ; 1.4-1.6 |
| rarest member, dense partner | 1.0-1.6 ; 3.5-4.8 | 0.7-0.8 ; 2.1-2.2 | 0.4 ; 1.1-1.2 | 0.2-0.4 ; 0.6-0.9 |
| rarest member, sparse partner | 2.4-4.7 ; 7.9-13 | 1.7-1.9 ; 6.9-7.4 | 0.9-1.0 ; 3.3-3.7 | 0.4-0.5 ; 1.3-1.5 |
| rarest member, rarest partner | 5.3-9.2 ; 14-35 | 3.9-4.1 ; 12-14 | 2.0 ; 8.0-9.0 | 0.8 ; 4.1-4.6 |
| cells built by the rule, 28 default samples | 2.9-4.9 ; 6.4-12 | - ; - | - ; - | - ; - |
| cells built by the rule, with a rarest sample | 3.3-6.3 ; 12-24 | 3.3-3.9 ; 9.9-13 | - ; - | - ; - |

`perp` is like `par` or better. The variance `par` − *w*²:

| var | 2.1-5 Mpc/*h* | 5-20 Mpc/*h* | 20-60 Mpc/*h* | 60-154 Mpc/*h* |
|---|---|---|---|---|
| dense member, dense partner | 0.1-0.4 ; 0.5-1.1 | 0.1-0.3 ; 0.3-0.7 | 0.2-0.3 ; 0.2-0.5 | 0.2-0.3 ; 0.3-0.5 |
| dense member, sparse partner | 0.9-1.6 ; 4.3-5.8 | 0.4-0.6 ; 2.5-3.0 | 0.1-0.4 ; 0.5-1.0 | 0.2-0.3 ; 0.4-0.6 |
| dense member, rarest partner | 5.9-8.8 ; 19-28 | 2.4-7.3 ; 8.6-21 | 1.0-1.7 ; 2.7-3.8 | 0.3-0.4 ; 0.6-1.0 |
| sparse member, dense partner | 0.5-0.6 ; 1.6-2.9 | 0.3-0.4 ; 1.1-1.2 | 0.2-0.3 ; 0.5-0.6 | 0.2-0.4 ; 0.3-0.6 |
| sparse member, sparse partner | 2.0-2.8 ; 9.8-15 | 1.0 ; 4.2-4.9 | 0.3-0.5 ; 1.7-2.1 | 0.2-0.4 ; 0.6-0.7 |
| sparse member, rarest partner | 8.7-14 ; 23-37 | 4.1-7.2 ; 14-23 | 1.1-1.7 ; 5.4-6.3 | 0.4-0.6 ; 1.4-1.7 |
| rarest member, dense partner | 1.1-1.9 ; 3.5-5.3 | 0.9 ; 2.4-2.8 | 0.5 ; 1.1-1.4 | 0.2-0.4 ; 0.6-0.9 |
| rarest member, sparse partner | 3.2-3.8 ; 12-16 | 2.5-3.1 ; 11-12 | 1.0-1.3 ; 4.8-5.7 | 0.4-0.5 ; 1.4-1.6 |
| rarest member, rarest partner | 7.7-12 ; 20-43 | 8.2-14 ; 21-31 | 3.6-3.8 ; 12-14 | 0.8 ; 4.3-5.2 |

- **Not independent tests.** The ΛCDM fiducial boxes 6–100 make the seed correction, and boxes 6–100 of F5 and F6 are
  the same realisations: the noise of that correction cancels in all three comparisons. For `par` and `perp` this hides
  a common uncertainty of 0.35–0.5 per cent (the bulk flows of the 95 boxes); quoted errors below that are not real.
- **The most massive trained samples** with a dense partner at 2.2–3.2 Mpc/*h*: *w* of the massive member is 9–12 per
  cent low in all three runs (its share is 0.05–0.1 there).
- **One-signed**: below 10 Mpc/*h* `par` and `perp` of a light halo near a massive one are 0.5–1.6 per cent high.
- **Across cosmologies**: each training model number inside the limits set from observations (Ω_m 0.22–0.37,
  *h* 0.65–0.75, *n_s* 0.95–0.985, *S_8* 0.70–0.90, log₁₀\|f_R0\| < −4.8; 8 ΛCDM runs, 6 *f(R)* runs) left out in turn
  and the emulator refitted: the share of the left-out run is predicted to 0.76 (worst 0.84) and 0.95 (worst 1.21) of
  that run's five-box noise, `par` and `perp` to 1.1–1.2 per cent rms (worst 1.4). This tests the interpolation in
  cosmology only: the left-out run shares its seeds with the others.
- Every result carries the tables in `validity["accuracy"]["tables"]`.

## Limits

- *z* = 0.25 only.
- Below 0.95 Mpc/*h* and inside the minimum pair separation nothing was tested; inside about 1–2 Mpc/*h* many cells of
  rare samples have no value.
- The five rarest samples: the share and the second moments are trained there, but the `m10` behind *w* is the
  released continuation beyond its trained edge, tested to lg *n* = −6.031 only.
- Samples beyond lg *n* = −6.031: see the section on the measured continuation; nothing sparser than −7.38 is served, and
  inside 3.5 Mpc/*h* their pairs are NaN unless `allow_unvalidated=True` (pass it for a sum over mass bins).
- The emulated share is not smooth in *r* for sparse pairs: it carries the noise of the fiducial boxes (from
  10 Mpc/*h*) or of the five shared training boxes (below). Nothing was smoothed.
- *f(R)*: at fixed number density the change of the share is not monotonic in the field strength (negative for weak
  fields, positive near log₁₀\|f_R0\| = −5.9 to −5.3, negative for strong fields; up to ±0.01). F5 lies on the turn.
- Outside the limits set from observations nothing was judged.
- The covariance between the two members is not served.

## What raises

| call | error |
|---|---|
| a redshift other than 0.25 | `FileNotFoundError` |
| `lg_nbar` with a density inside the trained range that is not one of the 33 samples, sparser than −7.38, or not a number | `ValueError` |
| a cosmology outside the training range, or two cosmologies in one call | `ValueError` |
| a mass edge outside the density range of the samples at the requested cosmology | `ValueError` |
| `return_var=True` | `NotImplementedError` |
| `pairs=...`, `hold=...` or another unknown keyword | `TypeError` |

## Record

`analysis/onesided_velocity_emulator_20261222_v1/README.md` (training, tests, figures, the accuracy tables in
`data/served_accuracy_tables.md`); the review: `analysis/onesided_velocity_review_20261222_v1/`; the continuation:
`analysis/onesided_highmass_20261222_v1/`. The trained files
(version 2) are stored inside `artifacts/vel_nbar_pt_onesided_share/<gravity>/z0.25/emulator.pkl` and
`artifacts/vel_nbar_pt_onesided_second/<gravity>/z0.25/emulator.pkl`, byte for byte, with their checksums in
`haloemu/properties/pt_backbone/onesided.py`. Recorded in the inventory by
`haloemu/campaigns/pt_velocity_onesided_release_20261222.py`; tests `haloemu/tests/test_pt_velocity_onesided.py`.
