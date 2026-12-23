# PT-backbone threshold velocity emulators — `vel_nbar_pt_m10`, `vel_nbar_pt_c20`, `vel_nbar_pt_c02`

!!! note "Since 2026-12-21: the threshold labels answer at any redshift from 0.25 to 1.00"
    User's decisions of 2026-12-21. The sixteen density-threshold labels of this page (`vel_nbar_pt_m10`, the second,
    third and fourth moments and their central forms) answer at any **true** redshift from 0.25 to 1.00:
    `reg.predict("vel_nbar_pt_c20", "fRn1", 0.62, theta)`. Within 0.002 of 0.5054, 0.7482 or 0.9990 the emulators
    trained at those redshifts answer; **at any other redshift in the range the four trained redshifts (0.2538 and
    these three) are interpolated at fixed number density**, every moment about zero with the monotone curve that
    `xi_hh_nbar_pt` uses, and m_sum, m_dif, c20 and the other central moments are formed from the interpolated moments.
    Outside 0.25-1.00 the labels raise. The `_mixed37` labels stay at *z* = 0.25. **Since later that day the thirteen
    mass-bin labels `vel_massbin_*` answer at any redshift from 0.25 to 1.00 too**, as the recipe of *z* = 0.25 on the
    labels at the redshift asked for:
    [mass bins at other redshifts](#mass-bins-at-other-redshifts-z-025-to-100-released-2026-12-21). Everything else on
    this page describes *z* = 0.25, which is unchanged in every number. Away from
    *z* = 0.25 samples sparser than the trained edge are served to lg *n* = −7.378, with **both m10 and c20** from a
    ratio measured in the fiducial boxes by default (at *z* = 0.25 the measured ratio replaces c20 only); only
    `tables="emulated"`.
    [The trained redshifts: what is served, the accuracy and the known limits](#other-redshifts-z-05054-07482-09990-released-2026-12-21);
    [between them: the method, what was tested and what was not](#between-the-trained-redshifts-interpolation-released-2026-12-21).
    Records: `analysis/pt_velocity_redshift_release_20261221_v1/`, `analysis/pt_velocity_redshift_interp_20261221_v1/`.

!!! warning "Since 2026-11-28: the third and fourth moments are served on the same 59 shells"
    `vel_nbar_pt_m30`, `_m12`, `_c30`, `_c12`, `vel_nbar_pt_m40`, `_m22`, `_m04`, `_c40`, `_c22`, `_c04` and
    `vel_massbin_<the same ten>`: ptbackbone's emulators of the moments about zero, the central moments rebuilt from
    them. They were reviewed independently on 2026-11-28; the mass-bin labels now mark every value with an impossible
    sign, and the limits found by the review are written down. All of these emulators are to be trained again.
    [The third and fourth moments](#the-third-and-fourth-moments).

!!! warning "Since 2026-11-27: c20 and c02 are the second moments on the 59 shells"
    `vel_nbar_pt_c20` and `vel_nbar_pt_c02` are now ptbackbone's emulators of ln[(m20 ± m02) / b̄²] (v3-grid59,
    ΛCDM and fRn1) on the same 59 grid59 shells as `vel_nbar_pt_m10`: c20 = m20 − m10² with the m10 of
    `vel_nbar_pt_m10`, c02 = m02. The trained files are held once by the new label `vel_nbar_pt_msum_mdif`. Samples
    sparser than the trained edge are served down to lg *n* = −7.38, **tested to lg *n* = −6.031 only, not validated
    beyond**. Only `tables="emulated"`. The v5 emulators on 37 shells stay available, byte for byte, as
    `vel_nbar_pt_c20_mixed37` and `vel_nbar_pt_c02_mixed37`. `vel_massbin_c20` and `vel_massbin_c02` moved to the 59
    shells, with zero pairs inside the minimum separation. Nothing was trained or fitted in haloemu; the numbers equal
    ptbackbone's `MsumMdif` bit for bit. [What changed on 2026-11-27](#what-changed-on-2026-11-27);
    [the second moments](#the-second-moments-on-the-59-shells-vel_nbar_pt_c20-vel_nbar_pt_c02-vel_nbar_pt_msum_mdif).
    Record: `analysis/pt_velocity_second_grid59_release_20261127_v1/`.

!!! warning "Since 2026-11-25: three changes of m10 after its independent review"
    The m10 emulator on the 59 shells was reviewed independently on 2026-11-25 (ptbackbone
    `reports/REVIEW_M10_GRID59_20261125.md`). Three things changed after it, all decided by the user:

    - **No value inside the minimum pair separation.** A cell whose lower edge lies below 0.95 *r*_c of the pair's
      heavier sample at the cosmology asked for is NaN. New keys `inside_r_min` and `r_c`.
    - **Samples beyond the trained edge** carry the large-scale correction of their edge pair (before: up to −5 per
      cent at 150 Mpc/*h* for two samples at lg *n* = −7.38).
    - **One large-scale correction for both gravities.** The fRn1 emulator carries the ΛCDM emulator's coefficients;
      fRn1 changed by up to 0.8 per cent beyond 60 Mpc/*h*. The correction stays on by default.

    The accuracy numbers of this page were corrected as well: the fiducial table was not "as served".
    [What changed on 2026-11-25](#what-changed-on-2026-11-25). Record:
    `analysis/pt_velocity_m10_review_20261125_v1/`.

!!! warning "Since 2026-11-23: m10 is on 59 radial shells, c20 and c02 are on 37. The three moments no longer share `r`"
    USER 2026-11-23: "transplant the new version of m10 emulators to haloemu; don't forget the mass-extrapolation
    part". `vel_nbar_pt_m10` is now ptbackbone's velthr-m10-v6-grid59 on halocat's 59 grid59 shells.
    `vel_nbar_pt_c20` and `vel_nbar_pt_c02` are unchanged: velthr v5 on the 37 mixed37 shells. A caller who wants
    m10 and c20 on the same shells must rebin or interpolate himself.

    - m10 is served for samples down to lg *n* = −7.38. It is **validated to lg *n* = −6.031 only**. Between −6.031
      and −7.38 it was checked at the three fiducials and accepted by the user 2026-11-23, **not validated**.
      c20 and c02 stop at −6.031 as before.
    - velthr-m10-v6-grid59 was reviewed independently on 2026-11-25 (the note above).
    - `vel_nbar_pt_m10_mixed37` (new label) is the v5 m10 emulator on the 37 shells, kept as an input of
      `vel_massbin_c20`; it is not the current m10.

    [What changed on 2026-11-23](#what-changed-on-2026-11-23). Record:
    `analysis/pt_velocity_m10_grid59_release_20261123_v1/`.

!!! note "Released 2026-11-17: ptbackbone's velthr v5; ΛCDM and fRn1, *z* = 0.25"
    USER 2026-11-17: "transplant velthr v5 m10 c20 c02 into haloemu". The three emulators were trained in
    the ptbackbone repository (`ptbackbone`, velthr v5; the code copied at
    commit 93997be, whose velthr files are those of its last velthr commit ec88536) and are released here
    with their trained files byte for byte. They serve the pairwise velocity moments of the same 28
    density-threshold samples as [`b_nbar_pt` and `xi_hh_nbar_pt`](pt-backbone.md), on the bias files of
    `b_nbar_pt` (thr-v2.1 ΛCDM, thr-v2.3 fRn1; the files the velocity emulators were trained against).
    **They are not the pairwise-velocity emulators removed on 2026-11-12** (`vel_<moment>`,
    `vel_nbar_<moment>`, `vel_binned`; git tag `v0.2.0`): other training data, another model, other grids.
    Record: `analysis/pt_velocity_threshold_release_20261117_v1/`.
    Since 2026-11-23 this note describes `vel_nbar_pt_c20`, `vel_nbar_pt_c02` and the kept
    `vel_nbar_pt_m10_mixed37`; `vel_nbar_pt_m10` is another emulator (the note above).

!!! note "Since 2026-11-19 the backbone tables come from the table emulator `tabemu_pt` by default"
    USER 2026-11-19: "transplant the table emulator into haloemu". Until 2026-11-19 the backbone tables were
    built at run time at every new cosmology (CAMB, velocileptors, for fRn1 the *f*(*k*) increments: 40–70 s).
    They now come from [`tabemu_pt`](pt-backbone.md#the-table-emulator-tabemu_pt), ptbackbone's emulator of
    these tables, and so does the linear *P*(*k*) of the bias anchor: a prediction at a new cosmology takes
    about 0.03–0.05 s (m10 on the 59 shells, since 2026-11-23: 0.09 s for ΛCDM, 0.13 s for fRn1). This is the
    default (`tables="emulated"`), as in ptbackbone's `VelThr`;
    `tables="runtime"` keeps the run-time path with its numbers. The default differs from it by the table
    emulator's error (0.01–0.02 per cent rms over held-out cosmologies, largest 0.7 per cent; measured with the
    v5 emulators on the 37 shells). The trained
    files and weights are unchanged. Record: `analysis/pt_backbone_tabemu_release_20261119_v1/`.

!!! note "Since 2026-11-19 also samples sparser than the trained edge: `lg_nbar=[...]`"
    USER 2026-11-19: "transplant the velocity mass extrapolation part to haloemu". `predict(theta,
    lg_nbar=[...])`, the keyword of `xi_hh_nbar_pt`, serves the pairs of chosen samples, each a trained level
    or sparser than the trained edge (lg *n* < −5.542): ptbackbone's mass extrapolation of
    2026-11-18 in its guarded form of 2026-11-20. Validated to lg *n* = −6.031 at *r* ≥ 2.12 Mpc/*h* at the
    fiducials. c20 and c02 are served no further. m10 is served, since 2026-11-23, down to lg *n* = −7.38:
    between −6.031 and −7.38 it was checked at the three fiducials and accepted by the user 2026-11-23, not
    validated. The result has two masks: `held` (cells that carry the edge pair's
    value) and `clipped` (cells that hold a bound, not a prediction).
    [The scheme, the accuracy and its caveats](#mass-extrapolation-samples-sparser-than-the-trained-edge).
    Record of 2026-11-19: `analysis/pt_velocity_massextrap_release_20261119_v1/`.

## What changed on 2026-11-27

USER 2026-11-27: carry ptbackbone's second-moment emulators into haloemu (plan
`analysis/pt_velocity_second_grid59_plan_20261127_v1/PLAN.md`). Source: ptbackbone master, commit 6a0f446. Nothing was
trained or fitted.

| label | before | now |
|---|---|---|
| `vel_nbar_pt_c20` | velthr-c20-v5; 37 mixed37 shells; release `v2-velslope`; to lg *n* = −6.031; `tables="runtime"` served | the second moments v3-grid59 on the **59 grid59 shells**: `c20` [406, 59] = m20 − m10², with `msum`, `mdif`, `m20`, `m02`, `c02`, `m10` and the masks of ptbackbone's call path; release `vel59-ratio-v1`; to lg *n* = −7.38 (tested to −6.031 only); **only `tables="emulated"`** |
| `vel_nbar_pt_c02` | velthr-c02-v5; 37 shells | the same dictionary, `c02` = m02 and its `cube` |
| `vel_nbar_pt_msum_mdif` (new label) | – | the trained files (`emulator.npz`, 45 MB; `emulator_fRn1.npz`, 47 MB), held once; its `predict` is ptbackbone's `MsumMdif` dictionary |
| `vel_nbar_pt_c20_mixed37`, `vel_nbar_pt_c02_mixed37` (new labels) | – | the v5 emulators that `vel_nbar_pt_c20` / `_c02` served from 2026-11-17 to 2026-11-27, byte for byte, every array as before |
| `vel_nbar_pt_m10_mixed37` | an input of `vel_massbin_c20` | unchanged; no longer an input of anything |
| `vel_massbin_c20`, `vel_massbin_c02` | 37 shells; c20 from v5 c20 + the v5 m10; a cell with a corner without a value is NaN | **59 shells**; the sums N m20 and N m02 with m20, m02 interpolated themselves between levels; **zero pairs** inside the minimum separation; cells below 2.12 Mpc/*h* (status 3) served; edges to lg *n* = −7.38 (status 4 beyond −6.031); new keys `zero_pair_corner`, `c20_caution` (c20) |
| `vel_nbar_pt_m10`, `vel_massbin_m10` | – | every array as before, bit for bit (texts only: the metadata note on the grids, the limit sentence on c20 and c02). Later the same day `vel_massbin_m10` took the zero-pair rule (below) |

Acceptance: at the three fiducials, three held-out design points per gravity, ΛCDM training models 2, 37, 7 (the
parameters of the HOD record), and the design points where the masks of the call path are set (Ω_m = 0.15), for the 406
trained pairs and for sample lists down to −7.38 (among them the three lists of the HOD record
`analysis/hod_velocity_c20_c02_grid59_20261127_v1/`: the 28 levels, those continued to −6.031 and to −7.38), every
array that `vel_nbar_pt_msum_mdif`, `vel_nbar_pt_c20` and `vel_nbar_pt_c02` return equals ptbackbone's `MsumMdif` at
6a0f446 bit for bit; m10 and the minimum-separation mask inside equal `vel_nbar_pt_m10`'s.

**`vel_massbin_m10` follows the zero-pair rule since 2026-11-27** (USER: "yes, make vel_massbin_m10 follow the zero-pair
rule and also update this in haloemu"; record `analysis/vel_massbin_m10_zero_pair_20261127_v1/`). A threshold cell inside its
minimum pair separation counts as zero pairs, as for c20 and c02: a cell has no value only where all four corners are inside
(`inside_r_min`), and the cells where some are inside (`zero_pair_corner`) take the m10 of the pairs outside the mask. **No m10
value served before changed** (bit for bit, at the 11 cosmologies and 6 edge sets of the release captures and 8 low-Ω_m design
cosmologies with edges to lg *n* = −7.0 and −7.38). The rule fills cells only where they are shown: m10 keeps its own status
rules (status 3, *r* < 2.12 Mpc/*h*, NaN by default), so with the default bins at the fiducials it fills none by default and
94-158 per call with `allow_unvalidated=True`; at low Ω_m with edges near 10^15 *M*⊙/*h* 0-23 cells of status 4 by default.
**The pair weights served with m10 change in the rule's cells**: `N_bin` and `xi_shell` are now those of the pairs outside the
mask (`N_bin` = 0 where all four corners are inside, `weight_nonpositive` True there); at the ΛCDM fiducial with the default
bins `N_bin` changed in 735 cells (all without an m10 value before), and `status` changed in 1-12 cells of some low-Ω_m calls.
A caller who sums bins with `N_bin` as weights should know that the weights changed there. The bin m10 now equals the m10 inside
`vel_massbin_c20` for the same edges wherever both have a value (difference 0). The newly filled cells all lie at 0.5-2 Mpc/*h*;
against the fiducials' mass-bin data they are 13-20 per cent off (median) in bins of about 0.1 dex and 2.2-4.0 per cent in bins
of 0.3-0.6 dex, against 1.8-2.6 and 0.5-0.8 per cent for the cells served before in the same shells (the data hold pairs inside
the mask; away from the fiducials there are no data).

## What changed on 2026-11-25

`vel_nbar_pt_m10` (ΛCDM and fRn1) after the independent review of velthr-m10-v6-grid59. USER 2026-11-25: yes to the
two fixes, yes to one correction for both gravities, the correction stays on, mass bins beyond the validated range
stay served as ordinary numbers. Nothing was trained or fitted. Source: ptbackbone master, commit 49ffc07.

| | before (release of 2026-11-23) | now |
|---|---|---|
| cells inside the minimum pair separation of the cosmology asked for | numbers returned wherever the emulator's own fixed set of empty cells did not cover them: 593 / 680 / 557 cells inside the ΛCDM / F5 / F6 fiducials' own masks, in shells starting at 0.50-1.26 Mpc/*h* | NaN, flagged in the new key `inside_r_min`; `r_c` [n_sample] returned; 0 / 111 / 0 cells left inside the fiducials' own masks |
| empty cells of a default call at the fiducials | 1571 (ΛCDM), 1607 (F5, F6) | 2176 at each (605 / 569 / 569 more); at other cosmologies 1956 to 2499 in the cases of the record |
| trained pairs, ΛCDM, where a number is returned | – | the same numbers, bit for bit |
| trained pairs, fRn1, below 60 Mpc/*h* | – | the same numbers, bit for bit |
| trained pairs, fRn1, beyond 60 Mpc/*h* | the correction fitted to the fRn1 training set | the ΛCDM emulator's correction. Change of m10 by quarter of the pairs (densest first), the same at every cosmology: −0.31 / −0.14 / −0.03 / +0.02 per cent in the shell at 102 Mpc/*h* and −0.56 / −0.26 / −0.06 / +0.04 per cent at 151 Mpc/*h* (single pairs −0.79 to +0.05): the infall of dense samples is weaker |
| `far_line=False` | – | the same numbers, bit for bit (outside the minimum separation) |
| a pair with a sample beyond the trained edge, beyond 60 Mpc/*h* | the correction's step from level to level was continued: at 151 Mpc/*h* −4.98 per cent for two samples at lg *n* = −7.38 (F6 −5.67), +0.46 per cent for one such sample with the densest partner, against −0.45 per cent at the trained edge | the edge pair's correction, −0.45 per cent at 151 Mpc/*h* and −0.25 at 102 Mpc/*h*, whatever the partner and the density. At the ΛCDM fiducial m10 of these pairs changed by −0.9 to 0.0 per cent (one new sample) and 0.0 to +4.8 per cent (two new samples); F5 −0.8 to 0.0 and 0.0 to +3.9; F6 −0.9 to 0.0 and 0.0 to +5.5; nothing changed below 60 Mpc/*h* |
| a sample beyond the trained edge, small *r* | – | it takes its own mass cut for the minimum separation: for lg *n* = −7.38 at the fiducials *r*_c = 2.12 Mpc/*h*, the first shell returned starts at 2.23 Mpc/*h* |
| `lg_nbar=[]` | an `IndexError` | a `ValueError` that says so |
| `vel_nbar_pt_c20`, `vel_nbar_pt_c02`, `vel_nbar_pt_m10_mixed37`, `vel_massbin_c20`, `vel_massbin_c02` | – | every array as before, bit for bit; no new key |
| `vel_massbin_m10` | – | new key `inside_r_min`; [what changed for the mass bins](#mass-bins-vel_massbin) |

Acceptance: haloemu returns the numbers of ptbackbone's own `VelThr` at commit 49ffc07 with no difference in any
returned array (the moment, the masks, `inside_r_min`, `r_c`) at the same cosmologies as the release of 2026-11-23:
the three fiducials and three held-out design points per gravity on the default path, the fiducials on their own
stored tables, two design points where the clip acts, with and without the correction, for the trained pairs and
for `lg_nbar` down to −7.38. The table above is the difference of ptbackbone's reference predictions of the two dates
(`before_after/compare_references.txt` in the record); the release script is
`haloemu/campaigns/pt_velocity_m10_review_20261125.py`.

## What changed on 2026-11-23

All labels: ΛCDM and fRn1, *z* = 0.25.

| label | before | now |
|---|---|---|
| `vel_nbar_pt_m10` | velthr-m10-v5; 37 mixed37 shells; `m10` [406, 37]; trained on halocat's seed-correction release `v2-velslope`; samples down to lg *n* = −6.031 | velthr-m10-v6-grid59; **59 grid59 shells**; `m10` [406, 59], `cube` [28, 28, 59]; trained on halocat's seed-correction release `vel59-ratio-v1`; the straight-line correction of the large scales on by default (new keyword `far_line`); samples down to **lg *n* = −7.38**, validated to −6.031 only; with `lg_nbar` two new keys, `beyond_validated` and `density_status` |
| `vel_nbar_pt_c20`, `vel_nbar_pt_c02` | velthr v5; 37 shells; samples down to −6.031 | the same emulator files and the same numbers, bit for bit; the keyword `far_line` raises `ValueError` |
| `vel_nbar_pt_m10_mixed37` (new label) | – | the v5 m10 emulator that `vel_nbar_pt_m10` served from 2026-11-17 to 2026-11-23, the same trained file byte for byte, on the 37 shells, to −6.031; kept as an input of `vel_massbin_c20`; not the current m10 and not recommended for new work |
| `vel_massbin_m10` | 37 shells; mass edges to lg *n* = −6.031 | **59 shells**; mass edges to lg *n* = −7.38; cells with a corner beyond −6.031 have the new **status 4** (checked, not validated) and are served by default; new key `edge_beyond_validated` |
| `vel_massbin_c20`, `vel_massbin_c02` | 37 shells | the same numbers, bit for bit; c20 reads m10 from `vel_nbar_pt_m10_mixed37`; new key `edge_beyond_validated` (all False) |

`vel_nbar_pt_m10_mixed37` exists because the sum of *v*_r² of a mass bin is *N* (c20 + m10²), so `vel_massbin_c20`
needs m10 on c20's own shells.

Acceptance of the release: on the default path haloemu returns the numbers of ptbackbone's own `VelThr` (branch
`velthr-m10-grid59-20261121`, commit 0f0c682, where `VelThr("m10", gravity)` loads this emulator by default; merged into ptbackbone's master at 78d5b29 on 2026-11-24) with no difference in any returned array and the same NaN cells, at
the ΛCDM fiducial, F5, F6 and three held-out design points per gravity, with and without the straight-line
correction, for the trained pairs and for `lg_nbar` down to −7.38. c20, c02, `vel_massbin_c20` and
`vel_massbin_c02` return every array as before the release. The numbers of every comparison are in the record,
`analysis/pt_velocity_m10_grid59_release_20261123_v1/README.md` (section "Release run"); the release script is
`haloemu/campaigns/pt_velocity_m10_grid59_release_20261123.py`.

## What they serve

The moments of the 406 pairs (*i* ≤ *j*) of the 28 cumulative density-threshold samples (lg *n* = −2.905 …
−5.542, densest first; the levels of `b_nbar_pt`), as *r*²-weighted averages over the shells of the moment's own
radial grid:

| label | moment | units | emulator | radial grid |
|---|---|---|---|---|
| `vel_nbar_pt_m10` | the mean radial pairwise velocity ⟨*v*_r⟩ (negative: infall) | km/s | velthr-m10-v6-grid59 (since 2026-11-23) | 59 shells (grid59) |
| `vel_nbar_pt_c20` | the radial dispersion ⟨*v*_r²⟩ − ⟨*v*_r⟩² = m20 − m10² | (km/s)² | second moments v3-grid59 (since 2026-11-27) | 59 shells (grid59) |
| `vel_nbar_pt_c02` | the second moment of one transverse component ⟨*v*_t²⟩ = m02 (its mean is zero) | (km/s)² | second moments v3-grid59 (since 2026-11-27) | 59 shells (grid59) |
| `vel_nbar_pt_msum_mdif` | m20 + m02 and m20 − m02 (emulated), with m20, m02, c20, c02, m10 | (km/s)² | second moments v3-grid59 (the trained files) | 59 shells (grid59) |
| `vel_nbar_pt_c20_mixed37`, `vel_nbar_pt_c02_mixed37` | c20, c02 from the v5 emulators (until 2026-11-27 `vel_nbar_pt_c20` / `_c02`); not the current ones | (km/s)² | velthr v5 | 37 shells (mixed37) |
| `vel_nbar_pt_m10_mixed37` | ⟨*v*_r⟩ from the v5 m10 emulator; not the current m10 | km/s | velthr v5 | 37 shells (mixed37) |

The two grids of halocat:

| grid | used by | shells | layout | shells with centre below 2.12 Mpc/*h* |
|---|---|---|---|---|
| grid59 | `vel_nbar_pt_m10`, `vel_nbar_pt_c20`, `vel_nbar_pt_c02` | 59 | 40 shells of 0.05 dex from 0.5 to 50 Mpc/*h*, then 19 shells 5.4375 Mpc/*h* wide to 153.31 Mpc/*h*; centres 0.53 … 150.6 Mpc/*h* | 13 (they end at the edge 2.2334 Mpc/*h*) |
| mixed37 | the `_mixed37` labels | 37 | 0.5 … 152.7 Mpc/*h*: logarithmic to 21.35, then 5.47 Mpc/*h* wide | 5 |

Velocities are physical peculiar velocities at *z* = 0.25 (snapshot *z* = 0.25384); at the other trained redshifts
([below](#other-redshifts-z-05054-07482-09990-released-2026-12-21)) at the snapshot's redshift.

```python
from haloemu.registry import Registry
reg = Registry()
theta = {"Omega_m": 0.3089, "h": 0.6774, "n_s": 0.9667, "S_8": 0.827914}          # fRn1: add "logf_R0"
m10 = reg.predict("vel_nbar_pt_m10", "LCDM", 0.25, theta)          # about 0.09 s (fRn1 0.13 s; the tables from tabemu_pt)
# m10["m10"].shape -> (406, 59);  m10["cube"].shape -> (28, 28, 59);  m10["r"] -> the 59 shell centres;  m10["r_edges"] -> 60 edges
# m10["M_PT"], m10["M_ref"], m10["not_emulated"] -> (406, 59)
# m10["not_emulated"]: the emulator's own empty cells (1571 for LCDM, 1607 for fRn1; the same cells at every cosmology)
# m10["inside_r_min"] -> (406, 59) bool: the cells inside the minimum pair separation at THIS cosmology (since 2026-11-25)
# m10["r_c"] -> (28,): 0.96 R_vir of each sample's mass cut [Mpc/h];  m10["m10"] is NaN where not_emulated or inside_r_min
#   (2176 cells at the fiducials)
# reg.predict("vel_nbar_pt_m10", "LCDM", 0.25, theta, far_line=False)     m10 without the straight-line correction of the large scales
c20 = reg.predict("vel_nbar_pt_c20", "LCDM", 0.25, theta)      # about 0.08 s (fRn1 0.13 s); c02 at the same theta: 0.003 s
# c20["c20"], c20["m20"], c20["m02"], c20["msum"], c20["mdif"], c20["m10"] -> (406, 59) on the shells of m10; c20["cube"] -> (28, 28, 59)
# c20["c20_caution"]: m10^2 > 2 c20 (a small difference of large numbers: use m20 and m10 there); c20["inside_r_min"]: m10's mask
c20x = reg.predict("vel_nbar_pt_c20", "LCDM", 0.25, theta, lg_nbar=[-4.0, -5.8, -6.5])      # to -7.38, tested to -6.031 only
# reg.predict("vel_nbar_pt_c20_mixed37", "LCDM", 0.25, theta)            the v5 emulator on the 37 shells, as served until 2026-11-27
# reg.predict("vel_nbar_pt_m10", "LCDM", 0.25, theta, tables="runtime")  the run-time path of m10: CAMB, velocileptors; 40-70 s
```

## The second moments on the 59 shells: `vel_nbar_pt_c20`, `vel_nbar_pt_c02`, `vel_nbar_pt_msum_mdif`

Since 2026-11-27. ptbackbone's emulators v3-grid59 (`scripts/vel_msum_mdif_emulate.py`, `_emulate_fR.py`; call path
`scripts/vel_msum_mdif_predict.py`, class `MsumMdif`, copied into `haloemu/properties/pt_backbone/velthr_msum_mdif.py`).
The texts below are copied from ptbackbone's PROGRESS (master 6a0f446, the entries "SECOND MOMENTS ON grid59",
2026-11-26/27) and its review `reports/REVIEW_MSUM_MDIF_FR_20261127.md`; `validity` returns them in full.

**What is emulated.** The two targets ln[m_± / b̄²], m_± = m20 ± m02 ("msum", "mdif"), m20 = c20 + m10² the radial
second moment about zero, m02 = c02 the transverse one, b̄ the mean linear bias of the two samples. Inside about
10 Mpc/*h* on *x* = *r* / *r*_infall (nodes 0.05 dex apart), *r*_infall the most negative m10 of the m10 emulator inside
6 Mpc/*h* (in training and at a call); outside on the fixed shells; a hand-over at 10–43 Mpc/*h*. fRn1: the ΛCDM
emulators at θ[:4] plus an emulated difference of the matched f(R) and ΛCDM runs, both divided by the ΛCDM twin's b̄²
(so `b2_pair` is the twin's, not `b1`'s). Fitted in ptbackbone: the ΛCDM blocks and the difference blocks. Imported:
the m10 emulator (m10, *r*_infall, the minimum-separation mask) and the bias emulator. Training data: halocat's
seed-correction release `vel59-ratio-v1` (correction from the 2.37 Mpc/*h* shell on), models 1-64 and 69-72; compare
with boxes 6-100 of the fiducials, never boxes 1-5.

**What a call returns.** Every key of `MsumMdif` (`msum`, `mdif`, `m20`, `m02`, `c20`, `c02`, `m10` [n_pair, 59],
`ln_msum_b2`, `ln_mdif_b2`, `b1`, `b2_pair`, `r_infall`, and the masks below), with `cube` of the label's moment,
`r_edges`, `pair_keys`, `levels`, `b1E` (= `b1`), `units`, `validity`. `m02` is returned as it comes; `c02` and `c20`
are NaN where the rebuilt value is not positive.

| mask | meaning |
|---|---|
| `inside_r_min` | the minimum-separation mask of the requested cosmology, from the m10 emulator (fRn1: the ΛCDM mass cut at θ[:4]); NaN there |
| `edge_shell` | the first shell outside the minimum separation: error several times that of the next shells |
| `continued_inward` | outside the minimum separation but inside the pair's first emulated shell (1-3 shells at 0.5-0.75 Mpc/*h*): a straight line in ln *r*; median error 12 % (m_sum), 19 % (m_dif) |
| `m10_no_value` | the m10 emulator has no value there: second moments given, c20 not |
| `not_covered` | no value: a pair without an infall minimum below 10 Mpc/*h* |
| `no_infall_minimum` | [pair] no minimum of m10 inside 6 Mpc/*h* (dense pairs at Ω_m up to 0.177 ΛCDM, 0.198 fRn1): a jump of up to 2.6 % in m_sum at 10-43 Mpc/*h* when it is lost |
| `c20_caution` | m10² > 2 c20 or c20 not positive: c20 is a small difference of large numbers; with `lg_nbar` also below 10 Mpc/*h* for every pair with a new sample |
| `c20_not_positive`, `c02_not_positive` | the rebuilt value is not positive (NaN in c20 / c02) |
| `held`, `clipped` | with `lg_nbar`: two new samples below 2.12 Mpc/*h* carry the edge pair's m_±; cells the guard moved to a factor 4.4 of the edge pair's (a bound) |
| `m10_held`, `m10_clipped` | the m10 continuation's own held / clipped cells (c20 there uses that m10) |
| `extrapolated`, `beyond_validated` | [sample] beyond the trained edge; sparser than lg *n* = −6.031 (not validated) |

**Accuracy (ΛCDM).** Leave-one-out over 63 interior cosmologies (rms over cosmologies, median cell), four classes of
pairs by the sparser sample, dense to sparse, per cent:

| quantity | 0.5-2 | 2-5 | 5-10 | 10-43 | 43-130 Mpc/*h* |
|---|---|---|---|---|---|
| m_sum | 1.0/2.8/3.8/6.6 | 0.56/0.91/1.2/2.3 | 0.42/0.74/0.90/1.7 | 0.37/0.46/0.47/0.82 | 0.41/0.43/0.43/0.55 |
| m_dif | 1.6/4.0/4.9/9.0 | 0.89/1.3/1.9/3.0 | 0.59/0.93/1.3/2.3 | 0.37/0.67/0.91/1.6 | 0.74/0.81/0.85/1.2 |
| c02 | 2.0/5.0/7.7/15 | 0.74/1.4/2.4/6.0 | 0.48/0.99/1.4/3.2 | 0.46/0.57/0.58/1.1 | 0.39/0.40/0.40/0.54 |
| c20 | 3.1/9.7/15/23 | 1.0/2.3/5.5/14 | 0.60/1.2/2.1/5.5 | 0.37/0.61/0.81/1.7 | 0.44/0.48/0.49/0.68 |

The first shell of a pair is 3-12 % off (median), the second 1.5-3.9 %. c20 against m10²/c20: 0.2 % below 0.5, 3.1 % at
2-4, 15 % beyond 8. At the ΛCDM fiducial (boxes 6-100, which are also the reference of the seed correction) m_sum is
within 0.06-1.7 % and c20 within 0.09-6.6 % (median cell by class and band); `validity["accuracy"]["fiducial"]` has the
table.

**Accuracy (fRn1, after the retrain of 2026-11-27).** Leave-one-out over 62 cosmologies interior in five parameters:

| quantity | 0.5-2 | 2-5 | 5-10 | 10-43 | 43-130 Mpc/*h* |
|---|---|---|---|---|---|
| m_sum | 1.5/3.6/5.3/8.3 | 0.84/1.2/1.7/3.2 | 0.55/0.91/1.0/2.0 | 0.41/0.58/0.61/1.0 | 0.49/0.49/0.52/0.65 |
| m_dif | 2.7/5.8/6.9/11 | 1.3/1.8/2.4/4.0 | 0.78/1.3/1.5/2.5 | 0.56/1.0/1.2/2.0 | 0.87/0.80/0.87/1.3 |
| c02 | 2.8/5.8/9.8/17 | 1.1/1.9/3.2/7.2 | 0.61/1.3/1.7/3.8 | 0.48/0.72/0.80/1.4 | 0.49/0.49/0.52/0.65 |
| c20 | 5.4/13/20/29 | 1.6/3.1/8.4/21 | 0.76/1.7/2.7/7.7 | 0.52/0.78/1.1/2.3 | 0.51/0.52/0.57/0.80 |

The F5 / F6 test (boxes 6-100) tests only the emulated difference: its 0.04-0.19 % beyond 43 Mpc/*h* is not the
accuracy at a new cosmology (the leave-one-out's 0.49-0.65 % is). Beyond 43 Mpc/*h* m_dif is low by up to 1.4 % at
130-153 Mpc/*h*, partly not understood. **At the weak end of the design (lg |*f*_R0| = −7) f(R) does not go over to
ΛCDM**: m_sum differs by a median 3.5 / 2.3 / 1.8 % on the first three shells outside the minimum separation (99th
percentile 23 / 15 / 12 %) and by −0.2 to −0.75 % per band; a fit near the ΛCDM limit sees a spurious f(R) signal of
this size. Not fixed.

**Samples sparser than the trained edge** (`lg_nbar=[...]`, down to lg *n* = −7.38). **Tested to lg *n* = −6.031 only,
not validated beyond** (no halo-pair second moments are measured there). The form: the emulator's curve continued in
ln *b*1 of the new sample, the slope over the 8 sparsest trained samples drawn from the edge sample's own curve; two new
samples: the sum of the two one-sample changes, and below 2.12 Mpc/*h* the edge pair's m_± (`held`); a guard at a factor
4.4 of the edge pair's m_± (`clipped`). At the fiducials, the five measured samples beyond the edge (to −6.031), median
|continued / data − 1|, per cent (ΛCDM / F5 / F6):

| | 0.5-2 | 2-5 | 5-10 | 10-43 | 43-153 Mpc/*h* |
|---|---|---|---|---|---|
| one new sample, m_sum | 6.7/8.7/9.3 | 1.7/2.9/2.1 | 1.0/1.9/1.2 | 0.77/0.96/0.64 | 0.39/0.30/0.13 |
| one new sample, c20 | 12/6.7/9.2 | 17/16/26 | 6.9/8.5/8.0 | 1.1/1.3/1.4 | 0.49/0.36/0.18 |
| two new samples, m_sum | 5.9/27/4.7 | 8.3/7.0/6.6 | 2.6/3.6/4.4 | 2.7/1.4/2.8 | 0.82/0.88/0.84 |
| two new samples, c02 | 48/57/64 | 17/40/30 | 17/21/19 | 5.9/8.1/5.5 | 0.73/0.88/0.79 |
| two new samples, c20 | 50/33/66 | 61/101/165 | 38/37/18 | 7.9/11/9.8 | 1.0/0.94/0.85 |

The rebuilt c20 of a pair with a new sample is not usable inside 10 Mpc/*h*; c02 of two new samples is 17-40 % off
inside 10 Mpc/*h*. `validity["continuation"]` has the other gravity's and the pretended-edge numbers and the screens.

**Limits.** Slopes in the parameters change suddenly where a shell crosses a node of the *x* grid or the infall minimum
moves by a shell (fine for sampling, not for numerical derivatives); errors shared by all training cosmologies (the same
five seeds) are seen by no test; pairs inside the minimum-separation mask exist in the data, but no value is served
there. The emulators as served in haloemu have had no review of their own (ptbackbone's review of 2026-11-27 covered
the f(R) training, the continuation and the call path).

**Cost.** A call at a new cosmology: ΛCDM 0.08 s (ptbackbone 0.16 s), fRn1 0.13 s (0.33 s); with `lg_nbar` 0.52 s
(0.52 s) and 0.65 s (1.13 s); c02 after c20 at the same cosmology 0.003 s (the result is shared). The fRn1 call takes
the ΛCDM twin's *b*1 from the bias emulator directly instead of two full ΛCDM m10 evaluations (the same numbers bit for
bit, checked in the record).

**What raises.** `tables="runtime"`, `linear_pk`, `far_line`, `return_var`; a θ outside the design; a density between
two trained levels or sparser than −7.38; `extrapolate=False` with a new sample; an empty or non-finite `lg_nbar`.

## The model

Each moment *M* (ptbackbone `ptbb/velthr/`) is

*M* = *T* (*M*_ref + *S D*) + (1 − *T*) *M*_PT,

- *M*_PT: the one-loop Lagrangian perturbation theory backbone (velocileptors, with the finite-box lattice
  correction of the linear pieces) at the emulated bias *b*₁ and α₀ of `b_nbar_pt`'s files and an emulated
  vector of nuisance parameters (m10: a velocity-bias factor and a counterterm, quadratic in lg *n*;
  c20, c02: also the dispersion counterterms and zero-lag plateaus, polynomials in lg *n*);
- *M*_ref: the reference (m10: *M*_PT blended into linear theory below 16–40 Mpc/*h*; c20, c02: linear theory);
- *S*: the moment's linear scale (*u* σ_u for m10, 2*u*² σ_u² for c20 and c02, *u* = *aHf*);
- *D*: the small-scale factor, emulated across cosmologies (a noise-weighted principal-component
  decomposition with 20 components, one Gaussian process each, plus a Gaussian process of its own for each
  cell that few cosmologies measure);
- *T*: the hand-over to the backbone (m10: 60–80 Mpc/*h*; c20, c02: 50–65 Mpc/*h*).

fRn1 is the ΛCDM emulator at θ[:4] plus emulators of the matched f(R) − ΛCDM differences (the same model
number: the same four parameters and initial conditions). The f(R) velocity tables carry the
scale-dependent growth rate *f*(*k*): m10 the infrared-damped linear increments (route F1ir), c20 and c02 the
Gaussian Zel'dovich-level increments (route F1za). The f(R) dispersions also need the ΛCDM twin's linear
dispersions at 300 Mpc/*h*, which the runtime computes from the same linear *P*(*k*).

Cells measured by fewer than 3 training cosmologies are not emulated: their moment is NaN and `not_emulated` is
True there. This set is fixed: the same cells at every cosmology.

| emulator | cells not emulated (ΛCDM / fRn1) | which cells |
|---|---|---|
| c20, c02, `vel_nbar_pt_m10_mixed37` (37 shells) | 28 / 83 | the first shells of the sparsest pairs |
| m10 (59 shells) | 1571 / 1607 | the first shells of the pairs with a sparse sample: the training data on the 59 shells are masked inside each training cosmology's minimum pair separation, and these are the cells left to fewer than 3 of them |

### No value inside the minimum pair separation (m10 only, since 2026-11-25)

Two haloes of mass *M* cannot sit closer than about their virial radii. halocat's rule (2026-11-21) for the velocity
data: *r*_c = 0.96 *R*_vir (Bryan & Norman 1998) of a sample's mass cut, and a shell is dropped for a pair when its
lower edge lies below *r*_min = 0.95 *r*_c of the pair's heavier (sparser) sample. The emulator's own empty cells are
a fixed set that is smaller than any one cosmology's excluded zone, so until 2026-11-25 numbers came back inside it
(the review's example: −578 km/s where the dropped raw measurement is −37 ± 51 km/s).

Since 2026-11-25 every such cell at the cosmology asked for is NaN:

| key | shape | meaning |
|---|---|---|
| `inside_r_min` | [n_pair, 59] bool | True where the lower edge of the shell lies below 0.95 *r*_c of the pair's heavier sample |
| `r_c` | [n_sample] | 0.96 *R*_vir of each sample's mass cut, Mpc/*h* (0.32 to 1.34 Mpc/*h* for the 28 trained levels at the fiducials) |
| `not_emulated` | [n_pair, 59] bool | unchanged: the emulator's own fixed set |
| `validity["minimum_separation"]` | | the rule, its limits and the number of cells |

The moment is NaN where `not_emulated` or `inside_r_min` is True. So the empty cells are of two kinds: the emulator's
own fixed set, and the cells inside the minimum separation of the cosmology asked for. They are not "halocat's
*r*_min mask" of the training data, as this page said until 2026-11-25. For the 28 trained
levels every such cell lies below 1.8 Mpc/*h* at every cosmology of the design: the largest *r*_min of the sparsest
trained level is 1.70 Mpc/*h*, at Ω_m = 0.15 (`minimum_separation_design.txt` in the record).

Limits, stated plainly:

- halocat takes the mass cut from the catalogues. Those do not exist at a new cosmology, so the emulator takes the
  abundance-matched cut of the bias anchor (the Tinker et al. 2008 mass function at θ[:4]).
- Over the 68 training cosmologies that *r*_c is +1.4 per cent (−1 to +13) against halocat's for ΛCDM and −0.6 per
  cent (−7 to +20) for fRn1. A pair's first returned shell moves by at most one shell.
- ΛCDM never returns a cell halocat masks; it gives up a median of 30 cells per cosmology that halocat keeps (12 at
  the fiducial, none at or above 2.12 Mpc/*h*).
- fRn1 still returns a median of 15 cells per cosmology that halocat masks, 111 at F5 (at most a pair's first shell):
  the f(R) mass function is not in the cut. An f(R) mass cut was not built.
- A sample beyond the trained edge takes its own cut (lg *n* = −7.38 at the fiducials: *r*_c = 2.12 Mpc/*h*,
  *r*_min = 2.01 Mpc/*h*, first returned shell from 2.23 Mpc/*h*).

### The straight-line correction of the large scales: `far_line` (m10 only)

Since 2026-11-23 the trained file of `vel_nbar_pt_m10` carries a straight-line correction of the large scales
(ptbackbone `Settings.far_line`). It stays on by default (user decisions 2026-11-24 and 2026-11-25). Above
*r*₀ = 43 Mpc/*h* the *M*_PT of the hand-over is divided by

1 − *s* (*r* − *r*₀) / 100, with *s* = *c*₀ + *c*₁ *l* + *c*₂ *l*², *l* = lg *n* + 4 of the pair's sparser sample.

| | |
|---|---|
| the coefficients | (*c*₀, *c*₁, *c*₂) = (−0.01230958, −0.00455482, +0.00044415), **the same for both gravities since 2026-11-25**: fitted to the ΛCDM training cosmologies' mean residual of the backbone, and carried by the fRn1 emulator too; stored in the trained file and returned in `validity["far_line"]` |
| what it changes | *M*_PT only; *M*_ref, *D* and the nuisance parameters are untouched. The hand-over lets *M*_PT in above 60 Mpc/*h*, so the moment changes above 60 Mpc/*h* only (the first shell that changes is at 63.6 Mpc/*h*) |
| its size | it weakens the infall, from the densest to the sparsest quarter of the pairs, by 0.67 / 0.56 / 0.42 / 0.26 per cent at 60-120 Mpc/*h* and 1.42 / 1.18 / 0.88 / 0.54 per cent at 120-153 Mpc/*h* (at the fiducials) |
| default | on: `predict(theta)` and `predict(theta, far_line=True)` |
| `far_line=False` | composes the moment without the correction; equal to ptbackbone's emulator file without the correction (the two trained files differ in that setting only) |
| samples beyond the trained edge | since 2026-11-25 a pair with such a sample carries the correction of its edge pair, whatever the partner and the density (−0.45 per cent at 151 Mpc/*h*) |
| other labels | `far_line` raises `ValueError` on `vel_nbar_pt_c20`, `vel_nbar_pt_c02` and `vel_nbar_pt_m10_mixed37`; the mass-bin labels do not take it (`vel_massbin_m10` uses the default) |

Why one correction for both gravities. Until 2026-11-25 the three coefficients were fitted per gravity. An f(R) model
with a very weak field is ΛCDM at these separations, yet it got another correction, and the ratio m10(F) / m10(ΛCDM)
of dense samples at F5 and F6 was wrong by +0.4 to +0.5 per cent beyond 80 Mpc/*h*. With the ΛCDM coefficients in
both, that error is below 0.1 per cent.

What the correction is worth is in [Accuracy](#beyond-52-mpch-what-the-numbers-do-and-do-not-show); in short: it is
a 1 to 1.5 sigma effect, uncertain by about 0.6 / 0.9 / 1.0-1.5 per cent at 100 / 130 / 150 Mpc/*h*.

Its effect on the accuracy is in the tables of [Accuracy](#accuracy) and of the
[mass extrapolation](#mass-extrapolation-samples-sparser-than-the-trained-edge).

## Training data

The five-box means (boxes 1–5) of the 68 training cosmologies (models 1–64 and 69–72), carrying halocat's
velocity seed correction. The seed correction is halocat's; haloemu applies none.

| emulator | halocat product | halocat seed-correction release | what was corrected |
|---|---|---|---|
| `vel_nbar_pt_m10` | the velocity density product on the grid59 shells | `vel59-ratio-v1` | m10 by the fixed ratio of the ΛCDM fiducial (boxes 6–100 over boxes 1–5, pooled sums) in the shells whose lower edge is at or above 2 Mpc/*h* (the first corrected shell is 2.23–2.51 Mpc/*h*); uncorrected below; the training data are masked inside each training cosmology's own minimum pair separation |
| `vel_nbar_pt_c20`, `vel_nbar_pt_c02`, `vel_nbar_pt_m10_mixed37` | the velocity density product on the mixed37 shells | `v2-velslope` | m10: the fixed ratio of the fiducial's boxes 6–100 to its boxes 1–5, from 2.12 Mpc/*h*; c20 and c02: the ratio or, for pairs whose sparser level has lg *n* ≥ −4.5, the scaled offset; nothing below 2.12 Mpc/*h* |

No correction is applied at prediction time and `seed_debias` is inert: compare with realisations 6–100 of the
fiducial suites, never with boxes 1–5 (`FROZEN_SEED_CORRECTION.md`). halocat's records of the release
`vel59-ratio-v1`: `outputs/seed_correction_vel59-ratio-v1/vel_nbar_g59.hdf5` and the training bundle
`outputs/velocity_density_grid59_training_seedcorr_vel59-ratio-v1`.

## Theory inputs and cost

The emulators need the backbone tables at θ, for an f(R) dispersion the ΛCDM twin's linear asymptotes, and the
linear *P*(*k*) of the bias anchor. There are four ways to supply them:

| call | the backbone tables | the bias anchor's *P*(*k*) | cost at a new cosmology | `validity["route_selection"]["tables"]` |
|---|---|---|---|---|
| `predict(theta)` (`tables="emulated"`, the default since 2026-11-19) | the table emulator [`tabemu_pt`](pt-backbone.md#the-table-emulator-tabemu_pt) | `tabemu_pt` | about 0.03–0.05 s (m10 on the 59 shells: 0.09 s ΛCDM, 0.13 s fRn1) | `"emulated"` |
| `predict(theta, tables="runtime")` (or `"exact"`) | computed at run time (below) | CAMB | 40–70 s, then cached | `"runtime"` |
| `predict(theta, linear_pk=(k, P))` | computed at run time from the given spectrum | CAMB | 40–70 s | `"given linear P(k)"` |
| `predict_from_tables(theta, tables, twin_linear=...)` | given; they must be averaged on the emulator's own shells (59 for m10, 37 for c20 and c02) | CAMB | about 5 s for the anchor | `"given"` |

- The default is ptbackbone's default (`VelThr(moment, gravity).predict(theta)` there): haloemu's default
  predictions equal ptbackbone's in every array, to the last bit, at the three fiducials and three held-out
  cosmologies per gravity (for m10 on the 59 shells: the release of 2026-11-23 and again that of 2026-11-25, against
  ptbackbone's `VelThr` at commit 49ffc07). The run-time path is the path of the release of 2026-11-17.
- The two paths differ by the table emulator's error. The numbers of this and the next paragraph were measured
  on 2026-11-19 with the v5 emulators on the 37 shells and were not measured again for m10 on the 59 shells:
  over held-out cosmologies 0.016 / 0.022 / 0.007 per cent rms for
  m10 / c20 / c02 (ΛCDM; fRn1 0.024 / 0.020 / 0.008), largest 0.16 / 0.73 / 0.09 (0.39 / 0.65 / 0.21), at most a
  tenth of these emulators' own held-out error
  ([the table](pt-backbone.md#the-table-emulator-tabemu_pt)). It is largest near the faces of the design box and,
  for c20, below 2.12 Mpc/*h*. That measure is the difference over the larger of the value and 2 per cent of the
  pair's largest value. At the three 100-box fiducials (the record's `default_vs_runtime.json`) the median pair
  moved by less than 0.01 per cent in every range of *r* and no cell by more than 0.035 per cent in that measure;
  in the plain relative difference 9 first-shell cells of sparse f(R) pairs, where a moment is close to zero, moved
  by more than 1 per cent (up to 21 per cent for one c20 cell at F5), none for ΛCDM.
- The table emulator is valid inside its design box, which is the training design; a θ outside it raises
  `RangeError` before anything is read. `validity["theory_inputs"]` records the sources and the table emulator's
  sha256.
- The old relative check of the f(R) Gaussian increments (2 per cent at 300 Mpc/*h*), which refused weak fields
  (log₁₀|*f*_R0| ≤ −6.3) on the run-time path, is in its absolute form since 2026-11-19 (0.5 per cent of σ_u²,
  as in ptbackbone); the default path runs no such check.

The run-time path computes the tables at the first call for a cosmology: CAMB with the DEGRACE IC settings and
GLAM's σ₈ normalisation, the ΛCDM growth (for fRn1 the Hu–Sawicki linear growth), velocileptors one-loop LPT
tables, the lattice correction, and for fRn1 the *f*(*k*) increments. About 40–70 s per new cosmology (one
CPU), cached in the process and shared by the three moments of one gravity; the bias anchor adds about 5 s
of CAMB. For m10 on the 59 shells the run-time path gives the moment of ptbackbone's exact source to
9.5 × 10⁻¹¹ (ΛCDM) and 8.4 × 10⁻⁹ (fRn1) at one held-out cosmology per gravity (2026-11-25; haloemu builds its run-time
tables at θ rounded to 10 decimals, the key of its cache); the bias, the flags, `inside_r_min` and `r_c` are identical.

ptbackbone built its training tables from each simulation's own initial power spectrum, not from CAMB (it has
no run-time path of its own for them from a simulation's spectrum). haloemu builds the same tables: from the same spectrum they agree to
2 × 10⁻¹¹ and the moments to 4 × 10⁻¹⁵ of *S*. From CAMB (`tables="runtime"`, the served path until 2026-11-19, and what the table emulator was trained on) the moments at the fiducials differ
from ptbackbone's by at most 3.1 × 10⁻³ of *S* (the median cell 0.02–0.36 per cent); the tables differ by about
10⁻³ of their largest values, up to 2 per cent in the first shell (0.58 Mpc/*h*) of the f(R) tables, which depends on
the power at high *k*. These numbers are those of the release of 2026-11-17 (the v5 emulators on the 37 shells);
its record has every number.
`predict(theta, linear_pk=(k, P))` takes a given *z* = 0 linear spectrum instead of CAMB's
(`twin_linear_pk=` the ΛCDM twin's for the f(R) dispersions); `predict_from_tables(theta, tables,
twin_linear=...)` takes ready-made tables.

## Accuracy

The hold-out numbers are from ptbackbone's test records (K = 20; not re-measured here). The fiducial numbers of m10
were measured again on 2026-11-25 with the emulator as it is served
(`analysis/pt_velocity_m10_review_20261125_v1/served_scores.json`). The m10 emulator velthr-m10-v6-grid59 was reviewed
independently on 2026-11-25; the three changes made after the review have had no review of their own.

### m10 on the 59 shells (`vel_nbar_pt_m10`, velthr-m10-v6-grid59)

The 100-box fiducials (realisations 6–100): the median over the pairs of the rms of *M*_emu / *M*_data − 1 against
the 95-box mean, in per cent, with the large-scale correction. Two rows per fiducial, because the result depends on
the theory tables:

- **as served**: the default call (the tables of the table emulator, in the convention of the training design);
- **the fiducial's own tables**: built from the simulation's own starting spectrum, which differs slightly from that
  convention ([Caveats](../guides/caveats.md#m10-beyond-about-50-mpch-the-large-scale-correction-a-trend-with-omega_m-and-the-fiducials));
  reached through `predict_from_tables` or `linear_pk=`, never by a default call.

| fiducial | theory tables | 2.12–10 | 10–30 | 30–52 | 52–130 | 130–153 Mpc/*h* |
|---|---|---|---|---|---|---|
| ΛCDM | as served | 0.21 | 0.19 | 0.17 | 0.40 | 0.55 |
| ΛCDM | the fiducial's own | 0.25 | 0.20 | 0.20 | 0.33 | 0.37 |
| F5 | as served | 0.29 | 0.41 | 0.67 | 0.82 | 0.92 |
| F5 | the fiducial's own | 0.32 | 0.34 | 0.44 | 0.55 | 0.61 |
| F6 | as served | 0.26 | 0.22 | 0.30 | 0.46 | 0.52 |
| F6 | the fiducial's own | 0.29 | 0.22 | 0.25 | 0.30 | 0.33 |

Until 2026-11-25 this page gave the "own" rows (F5 0.52 / 0.56 and F6 0.29 / 0.28 beyond 52 Mpc/*h*, with the
correction then fitted to the fRn1 set) and the text returned with every result called them "as served by default":
that was wrong. As served, F5 at 30–52 Mpc/*h* has a mean offset of −0.64 per cent and an rms of 2.9 times the 95-box
error. Without the correction (`far_line=False`), as served, the two outer ranges are 0.47 / 0.69 (ΛCDM), 0.55 / 0.40
(F5) and 0.38 / 0.49 (F6): better than with it for F5 and F6, worse for ΛCDM.

Below 2.12 Mpc/*h*, over the cells that are returned, the median pair differs as served by 1.5 per cent (ΛCDM),
2.4 (F5) and 2.2 (F6), which is 2.7 to 3.7 times the 95-box error.

Held out (the interior training cosmologies one at a time): the rms in units of the empirical error of a five-box
mean, as the mean over the four classes of pairs (1 = as good as the data):

| emulator | straight-line correction | 0.5–2.12 | 2.12–10 | 10–30 | 30–52 | 52–130 | 130–153 Mpc/*h* |
|---|---|---|---|---|---|---|---|
| m10 ΛCDM | on (served) | 1.33 | 0.96 | 0.98 | 0.96 | 1.29 | 0.76 |
| m10 ΛCDM | off (`far_line=False`) | 1.33 | 0.96 | 0.98 | 0.96 | 1.23 | 0.97 |
| m10 fRn1 | on, the common correction (served since 2026-11-25) | 1.64 | 1.39 | 1.78 | 2.01 | 1.45 | 0.78 |
| m10 fRn1 | on, the correction fitted to fRn1 (served until 2026-11-25) | 1.64 | 1.39 | 1.78 | 2.01 | 1.41 | 0.82 |
| m10 fRn1 | off (`far_line=False`) | 1.64 | 1.39 | 1.78 | 2.01 | 1.33 | 0.93 |

- With the correction the hold-out is slightly worse at 52–130 Mpc/*h* and better at 130–153 Mpc/*h* than without it.
  Below 60 Mpc/*h* it changes nothing.
- The fRn1 class means at 10–30 and 30–52 Mpc/*h* (1.78 and 2.01) hide the densest class of pairs, which is at 2.9 and
  2.6 times the five-box error (ΛCDM: 1.3 and 1.1).
- The hold-out with the common correction was not run again: ptbackbone composed it from the stored leave-one-out
  predictions and the ΛCDM coefficients fitted without the held-out cosmology (`emulate_fRn1_line_lcdm.json`).

#### Beyond 52 Mpc/h: what the numbers do and do not show

Three points from the independent review of 2026-11-25 and the checks of 2026-11-24; the details are in
[Caveats](../guides/caveats.md#m10-beyond-about-50-mpch-the-large-scale-correction-a-trend-with-omega_m-and-the-fiducials).

1. **The fiducial scores depend on the theory tables** (the table above). The fiducial simulations were started from
   a spectrum that differs slightly from the design convention, so the emulator as served is 0.2–0.45 per cent weaker
   at the fiducials beyond 20 Mpc/*h* than on their own tables.
2. **The large-scale correction is a 1 to 1.5 sigma effect.** Its coefficients were fitted to training data that all
   share the factor from fiducial boxes 6–100. The fitted slope is 1.2–1.6 times the combined noise for dense samples
   and below 1 for sparse ones. Its uncertainty is about 0.6 / 0.9 / 1.0–1.5 per cent at 100 / 130 / 150 Mpc/*h*. The
   fiducial scores beyond 52 Mpc/*h* with it are agreement inside the reference's own error (0.3–1.1 per cent per
   shell at 52–130 Mpc/*h*, 1.1–1.7 at 130–153), not a measured accuracy. AbacusSummit shows the same sign but is one
   sigma from zero. Only fiducial volume outside the ratio can decide. It stays on (user decision).
3. **At 80–130 Mpc/*h* the error follows Ω_m.** Against the training data of all 68 training cosmologies, as served:
   all pairs −2.7 to +2.6 per cent, the sparsest quarter of the pairs −4.0 to +4.3, the densest quarter −0.6 to +0.8
   (ΛCDM; fRn1 −2.9 to +2.4, −4.4 to +4.2, −1.4 to +0.9); correlation with Ω_m +0.93. It is zero near Ω_m = 0.30,
   where the fiducials sit, so the fiducial score there is the best case of the design. In fRn1 the densest quarter
   also runs with *f*_R0, by about 1 per cent from weak to strong fields (strong fields 0.8 per cent too weak).

### c20, c02 and the kept v5 m10, on the 37 shells (the `_mixed37` labels since 2026-11-27)

The 100-box fiducials (realisations 6–100) against their 95-box means: the median over pairs of the rms of
*M*_emu/*M*_data − 1, in per cent:

| emulator | fiducial | 0.5–2.12 | 2.12–10 | 10–30 | 30–52 | 52–130 Mpc/*h* |
|---|---|---|---|---|---|---|
| m10 v5 ΛCDM (`vel_nbar_pt_m10_mixed37`) | ΛCDM | 17.8 | 0.39 | 0.16 | 0.17 | 0.73 |
| m10 v5 fRn1 (`vel_nbar_pt_m10_mixed37`) | F5 | 24.4 | 0.48 | 0.33 | 0.30 | 0.56 |
| m10 v5 fRn1 (`vel_nbar_pt_m10_mixed37`) | F6 | 19.8 | 0.39 | 0.16 | 0.23 | 0.65 |
| c20 ΛCDM | ΛCDM | 21.4 | 0.88 | 0.20 | 0.10 | 0.13 |
| c20 fRn1 | F5 | 30.8 | 1.42 | 0.43 | 0.15 | 0.18 |
| c20 fRn1 | F6 | 26.9 | 1.08 | 0.31 | 0.15 | 0.13 |
| c02 ΛCDM | ΛCDM | 26.0 | 0.54 | 0.18 | 0.09 | 0.25 |
| c02 fRn1 | F5 | 36.6 | 0.82 | 0.44 | 0.28 | 0.23 |
| c02 fRn1 | F6 | 40.3 | 0.71 | 0.27 | 0.17 | 0.27 |

Held out one at a time (the 63 ΛCDM / 62 fRn1 interior training cosmologies, against their five-box means):
the pooled rms in units of the empirical error of a five-box mean (1 = as good as the data):

| emulator | 0.5–2.12 | 2.12–10 | 10–30 | 30–52 | 52–130 Mpc/*h* |
|---|---|---|---|---|---|
| m10 v5 ΛCDM (`vel_nbar_pt_m10_mixed37`) | 1.46 | 0.86 | 0.78 | 0.84 | 1.20 |
| m10 v5 fRn1 (`vel_nbar_pt_m10_mixed37`) | 1.73 | 1.13 | 1.10 | 1.18 | 1.26 |
| c20 ΛCDM | 1.27 | 1.27 | 0.81 | 0.54 | 0.85 |
| c20 fRn1 | 1.69 | 1.71 | 0.86 | 0.79 | 1.02 |
| c02 ΛCDM | 1.09 | 1.01 | 0.98 | 0.89 | 0.99 |
| c02 fRn1 | 1.50 | 1.18 | 1.07 | 0.94 | 1.14 |

The tables of the two m10 emulators are not like for like: the shells, the cells measured below 2.12 Mpc/*h*, the
seed-correction release of the training data and the hold-out statistic differ.

Caveats:

- Below 2.12 Mpc/*h* the measured means of the sparse pairs are noisy and not seed-corrected; the v5 emulators
  on the 37 shells are 2–6 times the 95-box error away from them at the fiducials (m10 on the 59 shells: 2.7–3.7
  times, above).
- Below 1.4 Mpc/*h* the emulated dispersions (c20, c02) of some pairs with a sparse member are zero or negative,
  which a dispersion cannot be: at ptbackbone's reference cosmologies up to 387 of the 2030 cells below
  2.12 Mpc/*h* (c02 at training model 32; F5 107, F6 22, the ΛCDM fiducial none for c20). They are served as
  emulated, not filtered; `validity["nonpositive_dispersion"]` counts them in every prediction.
- The fiducial scores and the hold-out are not independent of the training data: the seed correction's
  numerator is the ΛCDM fiducial's mean over boxes 6–100, and the F5 / F6 boxes share the ΛCDM boxes' initial
  conditions. Far from the fiducials no truth exists to test them. This holds for m10 on the 59 shells too.
- ptbackbone's HOD test (`reports/VEL_thr_HOD_TEST_20261116.md`; made with the v5 m10, not repeated for m10 on
  the 59 shells): the galaxy moments of one HOD built on these
  emulators, `xi_hh_nbar_pt` and `hmf` match the HOD catalogues of the three fiducials at *r* ≥ 5 Mpc/*h* to a
  median 0.14–0.27 per cent (m10), 0.09–0.12 (c20), 0.05–0.07 (c02).

## Mass extrapolation: samples sparser than the trained edge

Since 2026-11-19 (USER: "transplant the velocity mass extrapolation part to haloemu"). `lg_nbar=[...]`, the keyword
of [`xi_hh_nbar_pt`](pt-backbone.md#the-mass-extrapolation-and-its-validated-range), gives the pairs of a chosen set
of samples. Each sample is a trained level (within 0.003 dex) or sparser than the trained edge (lg *n* < −5.542).
The density limit is per moment: c20 and c02 down to −6.031, the sparsest density the scheme was tested at; m10,
since 2026-11-23, down to −7.38, of which only the part down to −6.031 is validated
([the three standards of m10](#the-three-standards-of-m10)).

```python
lg = [-3.1, -5.5424, -5.8, -6.031]                                    # two trained levels, two new samples
v = reg.predict("vel_nbar_pt_m10", "LCDM", 0.25, theta, lg_nbar=lg)   # the same call as for xi_hh_nbar_pt
v["m10"], v["pair_i"], v["pair_j"]       # (10, 59): all pairs i <= j of the four samples (c20, c02: (10, 37))
v["extrapolated"], v["levels"]           # [False, False, True, True]; halocat's rank, -1 for a new sample
v["b1E"], v["b1E_err_frac"], v["lg_mass_cut"]     # the bias of each sample (the same numbers as xi_hh_nbar_pt gives)
v["held"], v["clipped"]                  # (10, 59) bool: the edge pair's value; a bound, not a prediction
v["beyond_validated"]                    # m10 only, [n_sample] bool: True for a sample sparser than lg n = -6.031
v["density_status"]                      # m10 only, per sample: "trained", "validated" or
                                         #   "checked, accepted by the user 2026-11-23 (NOT validated)"
v["validity"]["extrapolation"]           # ptbackbone's record: the scheme, what is validated, what is checked, what is not
v["validity"]["extrapolation_guard"]     # the hold radii, B, the cell counts, the limits
v["validity"]["lg_nbar_extrapolation_floor"], v["validity"]["lg_nbar_validated_floor"]   # m10: -7.38, -6.031
```

It is ptbackbone's `VelThr.predict_levels` of 2026-11-18 with the guard of 2026-11-20 (commit 3bbb57f; no emulator
was retrained for it), copied again on 2026-11-23 from the branch `velthr-m10-grid59-20261121` at commit 0f0c682 (in ptbackbone's master since the merge 78d5b29 of 2026-11-24; the branch was then deleted), and on 2026-11-25 from master at commit 49ffc07 (the two fixes after the review).
The scheme has two steps and a guard:

1. **The bias of a new sample** is the rule of the ξ_hh extrapolation: the Tinker-anchored rule with the
   abundance-matched cut, joined to the bias emulator at its sparsest trained level. ξ_hh and the velocities
   therefore see the same *b*₁ (checked: identical). α₀ is held.
2. **The moment of a pair with a new member** is the emulator's own moment, continued in ln *b*₁ of the new member.
   The exponent is measured over the *k* sparsest trained levels up to the edge, with the partner fixed (ln|*M*|
   linear in ln *b*₁ where *M* keeps its sign over the *k* levels, *M* itself linear in ln *b*₁ elsewhere):
   *k* = 4 for m10 and c20, *k* = 8 for c02. A pair of two new members is continued along one member, then along
   the other.
3. **The guard** (2026-11-20). *Hold*: in the shells below the hold radius the pair carries the edge pair's value,
   that is the value of the pair with the sparsest trained level in place of each new member. *Clip*: in the other
   shells the ratio of the continued moment to the edge pair's value is kept inside [1/*B*, *B*]; a change of sign
   goes to *M*_edge/*B*. *B* is twice the largest ratio the measured data show over 0.49 dex.

| moment | held below, one new member | held below, two new members | *B*, one new member | *B*, two new members |
|---|---|---|---|---|
| m10 | 2.12 Mpc/*h* | 2.12 Mpc/*h* | 2.771 | 3.540 |
| c20 | 2.12 Mpc/*h* | 5.04 Mpc/*h* | 3.871 | 4.832 |
| c02 | 2.12 Mpc/*h* | 5.04 Mpc/*h* | 2.796 | 4.245 |

The shells held below 2.12 Mpc/*h* are those whose centre is below it: the first 5 of the 37 shells, the first 13
of the 59 shells of m10. The scheme for m10 (the exponent over 4 levels, the hold below 2.12 Mpc/*h*, *B* = 2.771 /
3.540) was chosen with the v5 emulator on the 37 shells; it was not chosen again or retuned for the grid59
emulator.

Since 2026-11-25, for m10: the continuation of step 2 is made on the curves without the large-scale correction, and
the edge pair's correction is applied afterwards, so a pair with a new sample carries the correction of its edge pair
(−0.25 per cent at 102 Mpc/*h*, −0.45 at 151 Mpc/*h*) whatever the partner and the density. Before, the correction's
step from level to level was continued too (−5.0 per cent at 151 Mpc/*h* for two samples at lg *n* = −7.38, +0.5 per
cent for one such sample with a dense partner). And a new sample takes its own mass cut for the
[minimum pair separation](#no-value-inside-the-minimum-pair-separation-m10-only-since-2026-11-25): `inside_r_min`
[n_pair, 59] and `r_c` [n_sample] are returned with `lg_nbar` too.

`held` and `clipped` [n_pair, n_shell] mark the cells the guard set. **A clipped cell holds the end of the interval:
it is a bound, not a prediction.** No cell is clipped at the three fiducials for samples down to lg *n* = −6.031.
Beyond −6.031 (m10 only) that no longer holds.

Why the guard exists. The form of 2026-11-18 held the edge value below 2.12 Mpc/*h* only, had no bound and was
served to lg *n* = −7.5. It was validated at the three fiducials. The first record of this transplant (2026-11-19)
found that away from them the continuation runs away at 2.12–5 Mpc/*h*: at held-out design point 71 of fRn1, c20 of
the pair (−6.031, −6.031) was 83 times the edge pair's value (1.2–2.1 at the fiducials). ptbackbone then screened
the 1648 cosmologies of the table emulator's design: the old form left the interval at 847 of them for c20 (up to
227 times the edge pair's value with one new member, 6.6 × 10⁴ times with two), at 11 for m10 and at 14 for c02,
always in the shells at 2.47, 3.30 and 4.41 Mpc/*h*. The guarded form stays inside the interval at all 1648.

The linear-bias scaling that ξ_hh uses does not carry over to the velocities: |m10| grows with the bias faster than
linear or one-loop theory predicts at 2-30 Mpc/*h*, so every theory-carried scheme is 8-10 per cent low after 0.5 dex.

| | m10 | c20, c02 |
|---|---|---|
| served to | lg *n* = −7.38 (within 0.003 dex; a mass cut of 10^15 *M*⊙/*h* at the fiducials); sparser raises `ValueError` | lg *n* = −6.031 (within 0.003 dex); sparser raises `ValueError` |
| validated | to lg *n* = −6.031 (mass cut 10^14.6 at the fiducial) at *r* ≥ 2.12 Mpc/*h*, at the three 100-box fiducials | to lg *n* = −6.031 (mass cut 10^14.6 at the fiducial) at *r* ≥ 2.12 Mpc/*h*, at the three 100-box fiducials |
| checked, not validated | −6.031 > lg *n* ≥ −7.38: checked at the three fiducials and accepted by the user 2026-11-23, not validated | nothing |
| not validated | below 2.12 Mpc/*h* for a pair with a new member (the held edge value is 10–23 per cent rms off the 95-box data over the cells that are returned); the cells marked in `clipped` (bounded only); everything beyond −6.031 | below 2.12 Mpc/*h* for a pair with a new member (the held edge value is 40-640 per cent off the 95-box data there; the range is over the three v5 moments on the 37 shells); the cells flagged in `clipped` (bounded only) |
| bounded | every pair with a new member at *r* ≥ 2.12 Mpc/*h* is within [1/*B*, *B*] of the edge pair's value | every pair with a new member at *r* ≥ 2.12 Mpc/*h* is within [1/*B*, *B*] of the edge pair's value at every cosmology of the design |
| not returned | `M_PT`, `M_ref`, `nuisance` (an extrapolated moment is not a composition) | the same |
| tables | as for the trained levels: the table emulator by default, `tables="runtime"`, or given tables | the same |

`xi_hh_nbar_pt` keeps its own limit −7.5, so ξ_hh can be asked for samples the velocities refuse.

### The three standards of m10

| standard | densities | where | what stands behind it |
|---|---|---|---|
| trained | the 28 levels, lg *n* = −2.905 … −5.542 | the cells the training data measure | the emulator ([Accuracy](#accuracy)) |
| validated | −5.542 > lg *n* ≥ −6.031 (mass cuts up to 10^14.6 at the fiducial) | *r* ≥ 2.12 Mpc/*h* | the fiducial test of the mass extrapolation at the three 100-box fiducials, boxes 6–100, repeated for the grid59 emulator (the table of the next section); no fiducial cell is clipped |
| checked at the three fiducials and accepted by the user 2026-11-23, **not validated** | −6.031 > lg *n* ≥ −7.38 (mass cuts 10^14.6 to 10^15 at the fiducials) | *r* ≥ 2.12 Mpc/*h* | a check at the ΛCDM fiducial, F5 and F6, which share their phases and so are not three independent tests; no other cosmology was looked at |

Every result with `lg_nbar` says which standard each sample has: `density_status` (per sample) and
`beyond_validated` (True for a sample sparser than −6.031); `validity["extrapolation"]` is ptbackbone's record with
the keys `validated`, `checked`, `density_standard`, `density_status`, `served_to`, `beyond_validated_density`,
`not_validated`, `bounded`, `n_clipped_cells`.

What the check of the range −6.031 > lg *n* ≥ −7.38 found. It scored m10 of mass bins. Its folder,
`<data>/scratch/m10-massextrap-check-20261123/`, no longer exists: it was deleted in the clean-up
of 2026-11-24, and its numbers survive only in the text of `validity["extrapolation"]["checked"]`. The same comparison
with haloemu's mass bins is kept in `analysis/pt_velocity_m10_grid59_release_20261123_v1/massbin_m10/` and was made
again on 2026-11-25 with an independent catalogue measurement
(`analysis/pt_velocity_m10_review_20261125_v1/massbin_m10/`; the numbers are in [Mass bins](#mass-bins-vel_massbin)):

| mass bin (lg of *M* in *M*⊙/*h*) | finding |
|---|---|
| [14.6, 14.8) | good to a few per cent on average; single shells off by up to about 10 per cent |
| [14.8, 15.0) | not usable shell by shell below about 20 Mpc/*h* (22–27 per cent rms per shell at 5–10 Mpc/*h*, 9–11 at 10–20); above, its infall is too weak by several per cent |
| above 15.0 | the simulations are too noisy to judge below about 40 Mpc/*h* |

Where it fails away from the fiducials: the guard's clip acts at most design points near a mass cut of 10^15. The
continuation without the clip left the clip's interval at this many of the 1648 design points:

| lg *n* | −6.5 | −7.0 | −7.5 |
|---|---|---|---|
| design points (of 1648) | 156 | 1302 | 1639 |

A caller of m10 beyond −6.031 must read `clipped`: a clipped cell is a bound, not a prediction.

### Accuracy in the validated range

Quoted from ptbackbone (`reports/VEL_thr_MASSEXTRAP_20261118.md` and
`reports/VEL_thr_MASSEXTRAP_GUARD_20261120.md`; c20, c02 and the v5 m10 not measured again here). The test: the
five measured levels lg *n* = −5.640 … −6.031 beyond the trained edge (mass cuts 10^14.44–14.62), which no emulator
uses, at the three 100-box fiducials against boxes 6–100: 140 pairs with one new member, 15 with two. Entries are
the rms of prediction / data − 1 in per cent, the range over the three fiducials, at
2.12–5 / 5–10 / 10–30 / 30–60 / 60–150 Mpc/*h*. The last column is the same for the edge pair's curve left unchanged
("hold"). The guard changes two entries: c20 and c02 with two new members at 2.12–5 Mpc/*h*, which are now the hold's
(35–70 and 30–34 before).

For m10 on the 59 shells the test is given twice, as the fiducial table of [Accuracy](#accuracy): **as served** (the
default call, through haloemu) and on **the fiducials' own theory tables** (ptbackbone's script
`scripts/vel_massextrap_test.py --grid grid59`, which the documents quoted as "served" until 2026-11-25). Both were
measured again on 2026-11-25 with the present emulator (`analysis/pt_velocity_m10_review_20261125_v1/extrap_test/`).

| moment | pairs | served | hold |
|---|---|---|---|
| m10 (59 shells), as served | one new member | 2.3–3.1 / 1.2–2.4 / 1.0–1.9 / 1.8–2.7 / 0.8–1.3 | 7–9 |
| m10 (59 shells), as served, `far_line=False` | one new member | 2.3–3.1 / 1.2–2.4 / 1.0–1.9 / 1.8–2.7 / 0.9–1.5 | 7–9 |
| m10 (59 shells), the fiducials' own tables | one new member | 2.4–3.1 / 1.2–2.4 / 1.0–1.9 / 1.6–2.5 / 0.8–1.6 | 7–9 |
| m10 (59 shells), the fiducials' own tables, `far_line=False` | one new member | 2.4–3.1 / 1.2–2.4 / 1.0–1.9 / 1.6–2.5 / 1.0–1.8 | 7–9 |
| m10 (59 shells), as served | two new members | 4.7–7.8 / 3.9–5.7 / 2.7–4.0 / 3.6–6.1 / 1.6–2.3 | 9–13 |
| m10 (59 shells), as served, `far_line=False` | two new members | 4.7–7.8 / 3.9–5.7 / 2.7–4.0 / 3.6–6.1 / 1.6–2.5 | 9–13 |
| m10 (59 shells), the fiducials' own tables | two new members | 4.7–7.8 / 3.9–5.6 / 2.7–4.0 / 3.4–5.9 / 1.6–2.5 | 9–13 |
| m10 (59 shells), the fiducials' own tables, `far_line=False` | two new members | 4.7–7.8 / 3.9–5.6 / 2.7–4.0 / 3.4–5.9 / 1.7–2.8 | 9–13 |
| m10 v5 (37 shells, `vel_nbar_pt_m10_mixed37`) | one new member | 2.2–2.5 / 1.3–2.4 / 0.9–1.4 / 1.5–1.8 / 1.0–2.2 | 7.3–9.3 throughout |
| m10 v5 (37 shells, `vel_nbar_pt_m10_mixed37`) | two new members | 5–8 / 6–10 / 2.7–2.9 / 6–8 / 2–4 | 9–12 throughout |
| c20 | one new member | 14–17 / 4.3–5.4 / 1.9–2.9 / 0.6–0.7 / 0.3–1.0 | 20–23 / 2.6–3.9 / 1.7–2.4 / 0.9–1.1 / 0.8–1.4 |
| c20 | two new members | 26–35 / 12–23 / 5–11 / 1.5–4.5 / 0.7–1.8 | 26–35 / 5–12 / 2.2–3.6 / 2.2–3.0 / 1.6–2.7 |
| c02 | one new member | 9–13 / 3.4–4.7 / 1.7–2.9 / 0.6–1.5 / 0.3–0.4 | 13–16 / 7.3–7.7 / 2.3–2.6 / 0.5–0.8 / 1.0–1.3 |
| c02 | two new members | 20–24 / 11.5–13.4 / 1.8–3.3 / 1.0–2.1 / 0.8–1.0 | 20–24 / 7.7–8.5 / 1.7–2.1 / 1.8–2.2 / 2.1–2.7 |

For m10 on the 59 shells: no fiducial cell is clipped in any of these rows. The own-table rows equal ptbackbone's own
run of its test with the present files, to the last digit. The changes of 2026-11-25 moved the last range only, by less
than 0.1 per cent per fiducial (as served, ΛCDM / F5 / F6, one new member 1.31 / 1.36 / 0.82 → 1.23 / 1.32 / 0.82; two
new members 2.05 / 2.24 / 1.61 → 2.11 / 2.30 / 1.59). Below 2.12 Mpc/*h* the held value is 10–11 per cent rms off the
data with one new member and 13–23 with two, over the cells that are returned; none of the cells that statement was
measured on became empty.

The limits of the guarded form:

- **A clipped cell is a bound, not a prediction.** It sits at the edge pair's value times or divided by *B*. Check
  `clipped` before using a pair with a new member below about 5 Mpc/*h* away from the fiducials, and for m10 beyond
  lg *n* = −6.031 at every radius. Over the design, for samples down to −6.031,
  the clip acts for c20 with one new member in the shell at 2.47 Mpc/*h* at 86 of the 1648 cosmologies, for m10 at
  2 (one new member) and 11 (two new members), and for c02 at one (the m10 counts are those of the v5 emulator on
  the 37 shells; they were not counted again for m10 on the 59 shells).
- **Nothing is validated below 2.12 Mpc/*h*.** A pair with a new member carries the edge pair's value there, which
  is 40–640 per cent off the 95-box data at the fiducials for the v5 emulators on the 37 shells. For m10 on the
  59 shells it is 10–23 per cent rms off the 95-box data over the cells that are returned; the cells where the
  v5 m10 was furthest off are inside the minimum pair separation and are NaN on the 59 shells. For c20 and c02 with
  two new members the hold reaches 5.04 Mpc/*h*.
- **c20 and c02: nothing is served beyond lg *n* = −6.031.** The continuation has no data and no bound from data
  beyond it.
- **m10 beyond lg *n* = −6.031 (to −7.38) is checked, not validated**
  ([the three standards](#the-three-standards-of-m10)): checked at the three fiducials and accepted by the user
  2026-11-23. The bin [14.8, 15.0) is not usable shell by shell below about 20 Mpc/*h*, and away from the fiducials
  the guard's clip acts at most design points near a mass cut of 10^15.
- **The cause of the unstable slope is not repaired.** Why the exponent of the continuation is unstable at
  2.5–4.4 Mpc/*h* at some cosmologies was not investigated. The guard bounds the effect; it does not make the
  continuation right there.
- **Away from the fiducials the accuracy is not measured against data.** There is no data beyond the trained edge
  at any other cosmology. ptbackbone scored the guarded form at pretended edges of the 136 training cosmologies
  (its report, Parts D and E); the numbers in the table above are for the three fiducials only.
- **Pairs of two new members.** For the dispersions the served form is still WORSE than holding the edge pair's
  curve above the hold radius: c20 at 5–30 Mpc/*h*, c02 at 5–10 Mpc/*h* (the two-step continuation compounds the
  slope errors). For c20 with one new member it is also slightly worse than hold at 5–10 Mpc/*h*.
- **Farther from the edge the error grows.** With pretended edges, m10 (the v5 emulator on the 37 shells) with one
  new member is 0.3–2.4 per cent off
  at 0.5 dex beyond the edge, 0.7–7.4 at 1.0 dex and 2.6–14.5 at 1.5 dex. The validated range reaches 0.49 dex;
  m10 is served to 1.84 dex beyond the edge.
- The rule's bias is 0.4–3 per cent above the 33-level fit at the new levels; the continuation of the moment
  dominates the error.

Every result with a new sample carries the limits under `validity["extrapolation_guard"]["limits"]`.

What the transplant of 2026-11-19 added is that haloemu returns ptbackbone's numbers
(`analysis/pt_velocity_massextrap_release_20261119_v1/`): from a fresh `Registry()`, `predict(theta, lg_nbar=[...])`
equals `VelThr.predict_levels` of ptbackbone 3bbb57f in every returned array to the last bit, the masks `held` and
`clipped` cell by cell and the validity record as data. That holds on the default path at the three fiducials and
two held-out cosmologies per gravity, at the five design points of ptbackbone's runaway regression with its 33
levels (fRn1 held-out point 71 among them), on ptbackbone's own run-time tables at one held-out cosmology per
gravity, and on the stored tables of the fiducials with the 33 levels of ptbackbone's test (whose stored
predictions `test_pred_guard_e.npz`, float32, are met to 6 × 10⁻⁸). The emulator files did not change.
With `tables="runtime"` the bias, the cuts, the flags and the masks are ptbackbone's, and the moments agree with
its exact source to 9.8 × 10⁻¹¹ (ΛCDM) and 6.8 × 10⁻⁹ (fRn1) at the two held-out cosmologies: haloemu's run-time path
builds its tables at θ rounded to 10 decimals (the key of its cache, since 2026-11-17), ptbackbone at θ itself. At
the unrounded θ haloemu's run-time functions give ptbackbone's tables to 8.3 × 10⁻¹⁵ and its moments to 2 × 10⁻¹⁴.

The release of 2026-11-23 repeated that comparison for m10 on the 59 shells, against ptbackbone's `VelThr` at
commit 0f0c682 (`analysis/pt_velocity_m10_grid59_release_20261123_v1/README.md`, "Release run"):
`predict(theta, lg_nbar=[four trained levels, 0.004 dex beyond the edge, −5.84, −6.031, −6.64, −7.0, −7.38])`
shows no difference in any returned array, with and without the straight-line correction, at the three fiducials
and three held-out design points per gravity; the same at two design points where the clip acts (ΛCDM held-out
point 87: 44 cells clipped; fRn1 training point 771: 431 cells clipped), and with ptbackbone's own tables given to
`predict_from_tables`. ptbackbone's validity record is returned unchanged. At the fiducials with samples down to
−7.38 no cell is clipped at the ΛCDM fiducial and at F5, one at F6 (5.95 Mpc/*h*; with this list of densities: the
review found two at F6 with another list).

The release of 2026-11-25 repeated it once more against ptbackbone's `VelThr` at commit 49ffc07, with the masks
`inside_r_min` and `r_c` among the compared arrays (`analysis/pt_velocity_m10_review_20261125_v1/README.md`,
"Release run"): no difference in any returned array; the same cells clipped (44 and 431 at the two design points).

## What raises

- a θ outside the training design (`RangeError`, a `ValueError`), or with the wrong number of entries;
- `tables=` other than `"emulated"`, `"runtime"` or `"exact"` (`ValueError`); the default path where `tabemu_pt` is
  not released (`FileNotFoundError`, which names `tables="runtime"`);
- `return_var=True` (no predictive variance is served);
- `far_line=` on `vel_nbar_pt_c20`, `vel_nbar_pt_c02` or `vel_nbar_pt_m10_mixed37`, and a `far_line` that is not
  True or False on `vel_nbar_pt_m10` (`ValueError`);
- `predict_from_tables` of an fRn1 dispersion without `twin_linear`;
- `lg_nbar=`: a density between two trained levels or denser than the densest one (`ValueError`: the emulators
  have curves at the 28 levels only); a density more than 0.003 dex below the moment's limit (`ValueError`: −7.38
  for m10, so lg *n* = −7.39 raises; −6.031 for c20, c02 and `vel_nbar_pt_m10_mixed37`, so −6.04 raises); a new
  sample with `extrapolate=False` (`RangeError`); a non-finite density; an empty list (`ValueError`, "lg_nbar is
  empty", since 2026-11-25; an `IndexError` before); `pairs=` outside the requested samples (`ValueError`);
- a redshift outside 0.25-1.00, that is below 0.245 or above 1.001 (`RedshiftNotServed`, a `FileNotFoundError` and a
  `ValueError`, which names the range); a `_mixed37` label at any redshift other than 0.25 (`FileNotFoundError`); a
  `vel_massbin_*` label below 0.245 or above 1.00 (`RedshiftNotServed`; since 2026-12-21 these labels answer from
  0.25 to 1.00); at the three trained redshifts and between the trained redshifts also `tables="runtime"`,
  `linear_pk=`, `far_line=False` (`ValueError`), `return_var=True`, `predict_from_tables` (`NotImplementedError`) and
  a sample sparser than lg *n* = −7.378 (`ValueError`).

## Mass bins: `vel_massbin`

!!! note "Since 2026-12-21 also at any redshift from 0.25 to 1.00"
    This section describes *z* = 0.25. The same labels answer at any true redshift from 0.25 to 1.00, with an accuracy
    statement and limits of their own there:
    [mass bins at other redshifts](#mass-bins-at-other-redshifts-z-025-to-100-released-2026-12-21).

Since 2026-11-20 (USER: "write the plan for transplant the velocity mass-bin conversion"). `vel_massbin_m10`,
`vel_massbin_c20` and `vel_massbin_c02` serve the pairwise velocity moments of haloes in mass bins,
*M*(*r* | *M*_i, *M*_j). They are the threshold-to-bin conversion of the emulators of this page, the
velocity counterpart of [`xi_hh_massbin`](pt-backbone.md#mass-bins-xi_hh_massbin); they have no trained numbers of
their own. Each is on the shells of the threshold emulator it converts: **`vel_massbin_m10` on the 59 shells since
2026-11-23, `vel_massbin_c20` and `vel_massbin_c02` on the 37 shells.**

```python
out = reg.predict("vel_massbin_m10", "LCDM", 0.25, theta)            # 13 bins of 0.1 dex over [12.8, 14.1]
out["m10"]        # [n_bin, n_bin, 59], bins in ascending mass [km/s]; the key is the moment's name
out["r"], out["r_edges"], out["bin_edges"], out["n_bin"], out["N_bin"], out["status"], out["enlargement"]   # r: 59, r_edges: 60
out["edge_beyond_validated"]     # [n_edge] bool: an edge sparser than lg n = -6.031 (always False for c20 and c02)
out["inside_r_min"]              # [n_bin, n_bin, 59] bool: all four corners inside the minimum pair separation (no pairs: NaN)
out["zero_pair_corner"]          # [n_bin, n_bin, 59] bool: some corners inside, counted as zero pairs (since 2026-11-27 for m10)
theta_fr = {**theta, "logf_R0": -5.0}                                # fRn1 takes five parameters
c20 = reg.predict("vel_massbin_c20", "fRn1", 0.25, theta_fr, edges=[13.0, 13.5, 14.0])
c20["c20"], c20["m10"]           # [n_bin, n_bin, 59]: c20, and the bin m10 (equal to vel_massbin_m10's for the same edges)
```

Pair-weighted sums add, as pair counts do. For two threshold samples x, y and a shell: *N* = *n*_x *n*_y ⟨1 + ξ⟩,
*S*₁ = *N* m10, *S*₂ᵣ = *N* (c20 + m10²), *S*₂ₜ = *N* c02.

1. Each mass edge becomes a number density, lg *n*(≥ *M*; θ), by `hmf`, as for `xi_hh_massbin`.
2. The moments of the threshold pairs at those densities come from `vel_nbar_pt_<moment>`; ⟨1 + ξ⟩ on each velocity
   shell from point values of `xi_hh_nbar_pt`, averaged with *r*² weights between the shell's edges. Between two
   trained levels the moments and ln⟨1 + ξ⟩ are interpolated linearly in lg *n*; an edge sparser than the trained
   levels is asked from the emulators themselves (their mass extrapolations).
3. Each sum *T* of a bin pair is *T*(a1, a2) − *T*(b1, a2) − *T*(a1, b2) + *T*(b1, b2), a = lower edge, b = upper
   edge of a bin; then m10 = *S*₁ / *N*, c20 = *S*₂ᵣ / *N* − m10², c02 = *S*₂ₜ / *N*. Exact for shell sums.

`vel_massbin_c20` needs m10 as well as c20 (the sum of *v*_r² needs both), on c20's own 37 shells. Since 2026-11-23
it reads that m10 from `vel_nbar_pt_m10_mixed37`, the kept v5 m10 emulator (until then from `vel_nbar_pt_m10`, which
was that emulator), and returns the `m10` it used. Its numbers did not change. `vel_massbin_m10` reads
`vel_nbar_pt_m10` with the straight-line correction on; the mass-bin labels have no `far_line` keyword.

`status` marks each cell:

| status | meaning | served by default |
|---|---|---|
| 0 | trained corners at *r* ≥ 2.12 Mpc/*h* | yes |
| 1 | a corner from the velocity mass extrapolation (lg *n* ≥ −6.031), *r* ≥ 2.12 Mpc/*h*, not marked by its guard | yes |
| 2 | a corner from the mass extrapolation in a cell the extrapolation's guard marks `held` or `clipped` (a bound, not a prediction; every extrapolated cell below 2.12 Mpc/*h*, and for c20 and c02 the pairs of two extrapolated samples below 5.04 Mpc/*h*) | no: NaN unless `allow_unvalidated=True` |
| 3 | *r* < 2.12 Mpc/*h* (the shells whose centre is below it: 13 of the 59 shells, 5 of the 37) | no: NaN unless `allow_unvalidated=True` |
| 4 (new 2026-11-23, m10 only) | a corner sparser than the validated density (−7.38 ≤ lg *n* < −6.031: mass edges between about 10^14.6 and 10^15 *M*⊙/*h* at the fiducials), *r* ≥ 2.12 Mpc/*h*, not marked by the guard: checked at the three fiducials and accepted by the user 2026-11-23, not validated | yes, with its status |

Since 2026-11-25 `vel_nbar_pt_m10` returns NaN inside the minimum pair separation of the cosmology asked for. From
2026-11-25 to 2026-11-27 a mass-bin cell with such a corner was NaN whatever its status. **Since 2026-11-27 `vel_massbin_m10`
follows the zero-pair rule** (the note at the top of the page): such a corner counts as zero pairs, `inside_r_min` marks
the cells with all four corners inside and `zero_pair_corner` those where the rule acts (`validity["n_cells_zero_pair_corner"]`,
`["n_cells_zero_pair_corner_not_hidden"]`); `N_bin` and `xi_shell` there are those of the pairs outside the mask. The status
codes did not change. Where the minimum separation reaches the cells that `vel_massbin_m10` returns by default (status 0, 1,
4), over the 1648 cosmologies of the table emulator's design (`minimum_separation_design.txt` in the record of 2026-11-25; the
statements below were written for the rule of 2026-11-25, "NaN" there now means "the rule acts"):

- Mass edges on or between the trained levels, and edges down to lg *n* = −6.031 (status 0 and 1): nothing. *r*_min
  stays below 2.2334 Mpc/*h*, the lower edge of the first shell returned by default (at most 1.70 Mpc/*h* for the
  sparsest trained level and 2.19 Mpc/*h* at lg *n* = −6.031), so every affected cell was hidden already (status 3 or
  2). With the default edges at the 68 training cosmologies of each gravity: 543 to 972 flagged cells per cosmology,
  none of them among the cells returned by default.
- An edge beyond the validated density (status 4): at the three fiducials nothing (edges up to 10^15 *M*⊙/*h*: 269 to
  278 flagged cells, all of status 2 or 3). At low Ω_m cells of status 4 at *r* ≥ 2.12 Mpc/*h* are now NaN: *r*_min of
  a sample at lg *n* = −7.0 / −7.38 exceeds 2.2334 Mpc/*h* at 125 / 206 of the 656 ΛCDM design cosmologies (190 / 300
  of the 992 of fRn1), and reaches the shell 3.54–3.97 Mpc/*h* at Ω_m = 0.15. Read `inside_r_min`.
- With `allow_unvalidated=True` the cells of status 2 and 3 inside the minimum separation are NaN too (they held
  numbers until 2026-11-25).

`N_bin` is the pair weight of the bin pair, `enlargement` = *n*(≥ lower edge) / *n*_bin. `tables=` is passed on to
the emulators. `edge_beyond_validated` [n_edge] is True for a mass edge sparser than lg *n* = −6.031 (all False for
c20 and c02); `validity` has `lg_nbar_validated_floor`, `n_edges_beyond_validated_density` and
`n_cells_checked_not_validated`. Refused (`ValueError`): a lowest edge denser than the densest trained level at
the cosmology, and an edge sparser than the floor of the moment's extrapolation:

| label | sparsest mass edge | at the fiducials |
|---|---|---|
| `vel_massbin_m10` | lg *n* = −7.38 | 10^15 *M*⊙/*h* is served: `hmf` maps it to lg *n* = −7.36 at the ΛCDM fiducial and F6 and −7.33 at F5 |
| `vel_massbin_c20`, `vel_massbin_c02` | lg *n* = −6.031 | the edge 10^14.6 *M*⊙/*h* is beyond that floor at the ΛCDM fiducial and at F6 (lg *n* = −6.045 and −6.043) and inside it at F5 |

### Summing mass bins in a halo model: no shell is lost

Each pair of mass bins has its own smallest separation. Light bins have a value from 0.5 Mpc/*h*; massive bins only from
1.5-2.5 Mpc/*h*, because haloes cannot be closer than about their radii, and below it the cell is empty (NaN, flagged in
`inside_r_min`; since 2026-11-27 the mass-bin labels count such pairs as zero themselves). A sum over bin pairs, such as the galaxy *m*10 of a halo model, must reach the smallest of these
separations: it must not stop where the most massive pair stops, and it must not become NaN because one pair is empty
(user rule, 2026-11-24 and 2026-11-25). The rule:

- in every shell, sum over the bin pairs that have a value; a bin pair whose cell is flagged `inside_r_min` holds no
  pairs there, so its weight is zero in the pair count and in the pair-weighted velocity alike;
- any other empty cell (a hidden status, a cell of the emulator's own fixed set outside the minimum separation) is left
  out in the same way, and should be counted: in the emulator's lines of the test below there was none;
- a shell is without a value only if every bin pair is.

```python
out = reg.predict("vel_massbin_m10", "LCDM", 0.25, theta, edges=edges)
m10, n_pairs = out["m10"], w[:, None, None] * w[None, :, None] * (1.0 + xi_bins)   # w: galaxies per bin; xi_bins: xi_hh of the bins
has = np.isfinite(m10) & ~out["inside_r_min"]
n_pairs = np.where(has, n_pairs, 0.0)                                              # no pairs inside the minimum separation
m10_gal = np.where(has, n_pairs * m10, 0.0).sum((0, 1)) / n_pairs.sum((0, 1))      # given on every shell with a value
```

With Annyun's binned halo model, declare the cells inside the minimum separation `EXCLUDED` (1 + ξ_hh = 0) and run with
`unsupported_cells="drop-with-budget"` for whatever else is empty; `analysis/hod_velocity_m10_binsum_20261125_v1/binsum.py`
is the worked example (its `annyun_inputs`). The default of Annyun until 2026-11-25, `"mask-r"`, blanks the whole shell.

What the rule costs, measured in that record for a Zheng occupation model at four ΛCDM training cosmologies (the pair
density of the emptied cells taken from `xi_hh_nbar_pt`): it removes up to 3.3-4.7 per cent of the galaxy pairs of a
shell for hosts below 10^14 *M*⊙/*h*, all below 1.0-1.1 Mpc/*h*, and up to 4.3-7.6 per cent for all hosts, below
2.0-2.5 Mpc/*h*; of the central-central pairs it removes 65-97 per cent in the innermost shells. Below those
separations the sum is not a prediction. Above them the choice matters little: keeping those pairs, with the velocity of
the pair's first shell that has a value, changes the central-satellite *m*10 at 1.1-2 Mpc/*h* by 0.3-0.4 per cent
(residual against the catalogues 0.5-0.8 instead of 0.8-1.1 per cent).

### Accuracy of `vel_massbin_m10` (59 shells; measured again 2026-11-25)

Measured at the ΛCDM fiducial, F5 and F6 only (they share their phases), against boxes 6-100 of halocat's grid59
products, over 2.12-150 Mpc/*h*, with haloemu's own conversion and the emulator as served since 2026-11-25, for the
276 pairs of 23 bins between density levels (about 0.1 dex in mass; the edges are given as densities, so the map from
mass to density by `hmf` is not part of these numbers). The threshold emulator behind it, velthr-m10-v6-grid59 with
the large-scale correction, was reviewed independently on 2026-11-25; beyond 52 Mpc/*h* what is said in
[Accuracy](#beyond-52-mpch-what-the-numbers-do-and-do-not-show) about the correction and the trend with Ω_m applies
here too. The entries are medians over the bin pairs of a class, in per cent, with the noise of the simulations taken
out; the range is over the three fiducials; 0.0 means not distinguishable from the noise; single pairs are 2-5 times
worse.

| class of bin pairs | 2.12-5 | 5-10 | 10-30 | 30-60 | 60-150 Mpc/*h* |
|---|---|---|---|---|---|
| two bins below the level cut lg *n* = −4.2 (about 10^13.6-13.7 *M*⊙/*h*) | 1.9-2.4 | 1.0-1.2 | 0.5-0.8 | 0.4-0.7 | 0.0-0.2 |
| a bin below with a bin above | 2.3-2.9 | 1.5-1.7 | 0.8-1.1 | 0.7-1.3 | 0.0-0.7 |
| two bins above | 4.0-4.3 | 3.4-3.5 | 1.8-2.3 | 1.3-2.0 | 0.0-1.1 |
| crosses with the bin that contains lg *n* = −4.2 | 3.0-3.5 | 1.7-2.5 | 1.0-1.4 | 0.7-1.1 | 0.0-1.8 |
| the auto of that bin | 10.7-16.3 | 6.1-7.1 | 1.5-2.4 | 1.0-2.6 | 0.0-4.0 |
| an extrapolated edge inside the validated range (lg *n* ≥ −6.031): crosses | 3.4-4.0 | 1.6-1.8 | 1.2-1.6 | 1.0-1.2 | 0.0-1.1 |
| extrapolated edges inside the validated range: autos and pairs of two such bins | 2.7-4.0 | 1.8-4.1 | 1.9-2.6 | 0.0-1.4 | 0.0-2.2 |

- Against the measurement of 2026-11-23 only the last column moved, and only at F5 and F6 (the common large-scale
  correction): by at most 0.2, except the auto of the bin that contains lg *n* = −4.2 (one pair: F5 3.3 → 4.0, F6
  0.0 → 1.0). Below 60 Mpc/*h* every entry is the same.
- In the auto of the bin that contains lg *n* = −4.2 the infall is 1-5 per cent too strong below 10 Mpc/*h*.
- Cells that are NaN by default (the 13 shells below 2.12 Mpc/*h*): class medians 3-21 per cent over the cells
  outside the minimum pair separation (5-24 on 2026-11-23, when the cells inside it still held numbers), single
  pairs up to several times the value.
- These numbers are not like for like with the statement made for the v5 emulator on the 37 shells until
  2026-11-23 (0.1-dex mass bins, to 59.65 Mpc/*h*; two bins below the level cut: 0.8-1.7 / 0.3-0.9 / 0.3-0.8 /
  0.2-0.8 per cent): the bins and the shells differ. They do not say whether m10 changed in accuracy.
- The large-scale correction changes the mass-bin m10 at 60-150 Mpc/*h* by 0.6 per cent (median; at most 2.9),
  about as much as the threshold moments (0.5; at most 1.8): it does not cancel in the conversion. With it the
  mean offset of the bins below lg *n* = −4.2 at 60-150 Mpc/*h* is +0.7 to +0.8 per cent (+0.3 to +0.7 until
  2026-11-25, when F5 and F6 carried another correction), without it −0.2 to −0.3 per cent.

Beyond the validated density (status 4: a corner at −7.38 ≤ lg *n* < −6.031; checked at the three fiducials and
accepted by the user 2026-11-23, **not validated**; no other cosmology was looked at). These cells stay served as
ordinary numbers (user decision 2026-11-25): read `status`. Mass bins between 10^14 and 10^15 *M*⊙/*h* against
catalogue measurements of boxes 6-100: the mean of (emulator − data) / |data| in per cent, the range over the three
fiducials, end to end through `reg.predict("vel_massbin_m10", ..., edges=[...])`:

| bin pair | 5-20 | 20-50 | 50-100 | 100-150 Mpc/*h* | shell by shell |
|---|---|---|---|---|---|
| [14.6, 14.8) auto | −1.8 to +0.7 | +2.4 to +3.8 | −0.5 to +0.6 | −2.0 to −0.5 | single shells off by up to 10 per cent (the data's own error per shell is 2.4-4.8 per cent); +0.9 to +6.3 per cent at 2.12-5 Mpc/*h* |
| [14.8, 15.0) auto | +2.5 to +6.2 | +6.8 to +9.3 | −0.4 to +2.0 | +0.2 to +3.5 | the infall too weak below 50 Mpc/*h*; the scatter from shell to shell is 16-18 per cent at 5-20 Mpc/*h* (22-25 at 5-10, 9-11 at 10-20), with single shells off by 30-33 per cent (the data's error per shell 5-13 per cent): **not usable shell by shell below about 20 Mpc/*h***; no cell with enough pairs below 5 Mpc/*h* |
| [14.6, 14.8) × [14.8, 15.0) | −0.3 to +3.6 | +3.6 to +5.1 | +1.5 to +2.0 | −1.8 to +1.0 | single shells off by up to 14 per cent |
| [14.0, 14.2) × [14.8, 15.0) | +3.5 to +6.3 | +3.3 to +4.7 | +0.5 to +0.6 | −0.9 to +0.6 | rms 6.8-8.7 per cent at 5-20 Mpc/*h* and 13-20 at 2.12-5; single shells +12 to +17 per cent (at 10.6 Mpc/*h*), where the data's error is 1.2 per cent |
| [14.2, 14.4) × [14.8, 15.0) | +3.4 to +7.6 | +0.7 to +2.8 | +2.3 to +4.0 | −0.2 to +1.1 | rms 6.6-8.2 per cent at 5-20 Mpc/*h* and 6.9-9.0 at 2.12-5; single shells +12 to +15 per cent, where the data's error is 1.3-1.5 per cent |

- The last two rows are from the independent review of 2026-11-25: the crosses of the bin [14.8, 15.0) with lighter
  bins are measured to 1-1.5 per cent per shell, so their offsets of several per cent at 5-20 Mpc/*h* are real and
  much better established than those of the two autos.
- The catalogue measurement is the reviewer's of 2026-11-25 (kept in the record). The measurement of 2026-11-23 was
  deleted with its folder on 2026-11-24; where both were scored (the first three rows) they agree to the printed
  digits, and below 50 Mpc/*h* nothing changed. Beyond 50 Mpc/*h* the entries moved because a bin with an edge beyond
  the trained edge now carries the edge pair's large-scale correction: the auto of [14.8, 15.0) was −0.1 to +2.2 and
  +1.0 to +4.7 per cent at 50-100 and 100-150 Mpc/*h*.
- One cell is marked by the guard at the fiducials (5.95 Mpc/*h*, the auto of [14.8, 15.0) at F6): NaN by default.
- `hmf` maps the edge 10^15 *M*⊙/*h* to lg *n* = −7.36 (ΛCDM, F6) and −7.33 (F5), 0.01 dex denser than the
  catalogues (−7.37, −7.33): it is served at the three fiducials. Where a mass edge falls below lg *n* = −7.38 the
  call raises.
- Away from the fiducials the guard clips at most design points near 10^15: those cells are status 2 (NaN by
  default). At low Ω_m cells of status 4 can also be empty because of the minimum pair separation (above).

Record: `analysis/pt_velocity_m10_review_20261125_v1/massbin_m10/` (`rescore_massbin_m10.py`, `tables.md`,
`before_now.md`: every entry of 2026-11-23 beside the present one) and
`analysis/pt_velocity_m10_grid59_release_20261123_v1/massbin_m10/` (the measurement of 2026-11-23).

### `vel_massbin_c20` and `vel_massbin_c02` on the 59 shells (since 2026-11-27)

From the second moments: c20 of a bin pair from the sums N m10 and N m20 of one call of `vel_nbar_pt_c20`, c02 from
N m02 of `vel_nbar_pt_c02`; between two trained levels m20 and m02 are interpolated themselves. **Zero pairs inside the
minimum separation**: a threshold pair inside its minimum separation counts as zero pairs in the four-corner difference,
and a corner between levels counts as zero pairs wherever a level pair that carries weight in it is inside. So a bin's
curve runs down to the minimum separation of its two lower mass cuts. `inside_r_min` marks the cells with all four
corners inside (no pairs: NaN), `zero_pair_corner` those where the rule acts. The cells below 2.12 Mpc/*h* (status 3) are
served by default and marked by their status (`vel_massbin_m10` keeps them NaN by default); status 2 is a corner the
continuation holds or clips (for c20 also through its m10). Mass edges to lg *n* = −7.38, status 4 beyond −6.031.
`vel_massbin_c20` also returns the bins' `m10` and `c20_caution`.

Accuracy (ptbackbone, bins between trained levels, LCDM / F5 / F6, median |model / data − 1| at 2-5 | 5-10 |
10-43 Mpc/*h*): bins of 0.3-0.6 dex c20 4.0/6.8/4.5 | 0.9/1.2/1.2 | 0.24/0.38/0.32 %, c02 1.4/2.9/2.1 | 0.67/1.4/1.2 |
0.24/0.51/0.45 %; bins of about 0.1 dex c20 14/20/20 | 3.8/4.6/4.5 | 0.61/0.87/0.84 %, c02 4.8/7.6/7.1 | 2.2/3.5/3.4 |
0.66/1.1/0.96 % (a 0.1-dex bin holds 4-13 % of its thresholds' pairs and magnifies the shell-to-shell noise about
tenfold inside 10 Mpc/*h*). No mass-bin accuracy below 2 Mpc/*h* is quoted. haloemu's own re-score of the conversion as
served: `analysis/pt_velocity_second_grid59_release_20261127_v1/massbin/README.md`. `validity["accuracy"]` has the full
text (`vel_massbin.ACCURACY_SECOND_GRID59`).

Since later on 2026-11-27 `vel_massbin_m10` follows the same rule (the note at the top of the page); its bin m10 equals the
bin m10 `vel_massbin_c20` returns for the same edges.

### Accuracy of `vel_massbin_c20` and `vel_massbin_c02` on the 37 shells (served until 2026-11-27)

Measured at the three fiducials only, against boxes 6-100, for 0.1-dex bins over [12.8, 14.6] at
2.12-59.65 Mpc/*h*. **60-150 Mpc/*h* is not tested end to end**: there the validation of the threshold emulators
of this page applies, and the conversion is the same arithmetic. The entries are medians over the bin pairs of a
class, in per cent, with the noise of the simulations taken out, in the ranges 2.12-5 / 5-10 / 10-30 / 30-59.65
Mpc/*h*, over the three fiducials; single pairs are 2-5 times worse (c20 of two bins above the level cut below
5 Mpc/*h*: off by more than the value).

| pairs of bins | c20 | c02 |
|---|---|---|
| both below the level cut lg *n* = −4.2 (about 10^13.6-13.7 *M*⊙/*h*) | 2.1-3.6 / 0.5-1.8 / 0.2-0.7 / 0.0-0.4 | 1.2-3.5 / 0.4-1.6 / 0.2-0.9 / 0.0-0.4 |
| one below, one above | 5.2-8.8 / 1.7-2.4 / 0.7-1.0 / 0.2-0.4 | 3.7-4.0 / 1.4-2.3 / 0.7-1.1 / 0.2-0.5 |
| both above | 20-75 / 3-10 / 1.9-2.6 / 0.5-1.3 | 5.3-15 / 4.0-7.4 / 1.2-4.4 / 0.4-1.9 |
| crosses with the bin that contains lg *n* = −4.2 | 6.1-7.5 / 1.2-2.8 / 0.9-1.0 / 0.1-0.3 | 3.5-4.4 / 0.7-1.8 / 0.6-1.2 / 0.3-0.8 |
| the auto of that bin | 7-15 / 0-2.5 / 2.2-5.0 / 0.5-1.3 | 4.4-6.9 / 2.5-5.8 / 1.5-4.4 / 0.6-1.7 |
| cross pairs with an extrapolated edge | 22-26 / 4.1-5.7 / 0.9-1.3 / 0.0-0.3 | 4.0-4.2 / 1.5-2.5 / 0.8-1.3 / 0.2-0.5 |
| autos with an extrapolated edge | NaN by default / 23-39 / 0.5-7.5 / 1.0-1.4 | NaN by default / 8-12 / 0-3 / 0.8-1.4 |

- F5 is 0.5-1.5 per cent high in c20 and c02 below 10 Mpc/*h*.
- Cells that are NaN by default: below 2.12 Mpc/*h* the class medians are 3-27 per cent and single pairs far
  worse; the cells the guard holds or clips are off by 12-290 per cent.

### For the three moments

- The conversion alone, applied to the measured threshold surface (measured on the 37 shells, for 0.1-dex mass
  bins), agrees with the measured bins to 0.01-0.06
  per cent (class medians). It makes |m10| too large by 0.06 per cent (dense bins, F5 and F6) to 0.24 per cent (the
  auto of the bin at lg *n* = −4.2): the bias of the linear interpolation between levels. c20 and c02 show none.
- The numbers above are the errors of the threshold emulators, which the differencing enlarges by about
  *n*(≥ lower edge) / *n*_bin (`enlargement`: 3-4.6 for the default bins at the ΛCDM fiducial). Wider bins are
  expected to do better; bins narrower than 0.1 dex and cosmologies far from the fiducial can be much worse.
- Beyond 120.5 Mpc/*h* the pair weights use the PT backbone of `xi_hh_nbar_pt` outside its measured range.
- Not measured: other bin widths, and cosmologies away from the fiducials.

Record: `analysis/vel_massbin_plan_20261120_v1/` (`PLAN.md`, `REPORT.md`) and, for m10 on the 59 shells,
`analysis/pt_velocity_m10_grid59_release_20261123_v1/massbin_m10/`; module
`haloemu/properties/vel_massbin.py`; the statements above are `validity["accuracy"]` of every result.

## The third and fourth moments

Since 2026-11-28 haloemu serves ptbackbone's emulators of the third and fourth moments of the pairwise velocity of halo
pairs, on the 59 shells of `vel_nbar_pt_m10` (the same `r`, `r_edges`, the same 406 pairs of the 28 density-threshold
samples, ΛCDM and fRn1, *z* = 0.25). The emulators are of the moments **about zero**; the central moments are rebuilt
afterwards from the served lower moments. Nothing is trained or fitted in haloemu, and the numbers equal ptbackbone's own
calls bit for bit.

!!! warning "Reviewed independently on 2026-11-28: read the limits below before using small separations"
    The carry-over is exact and the formulas are right. The review found values served without a mark (now marked), a
    known error of the fourth-moment continuation just beyond the trained edge, first shells that are less reliable than
    the accuracy tables suggest, and a seed correction that removes a share of the seed offset that depends on Ω_m. The
    emulators are kept as they are (decision of 2026-11-29: no retraining); these limits stand.
    [Limits](#limits-of-the-third-and-fourth-moments).

### Labels and definitions

*v*_t is ONE transverse component of the pairwise velocity.

| moment | definition | units | sign |
|---|---|---|---|
| `m30`, `m12` | ⟨*v*_r³⟩, ⟨*v*_r *v*_t²⟩ | (km/s)³ | negative in every cell of the threshold labels |
| `c30` | m30 − 3 m10 c20 − m10³ (central, radial) | (km/s)³ | either |
| `c12` | m12 − m10 c02 | (km/s)³ | either |
| `m40`, `m22`, `m04` | ⟨*v*_r⁴⟩, ⟨*v*_r² *v*_t²⟩, ⟨*v*_t⁴⟩ | (km/s)⁴ | positive in every cell of the threshold labels |
| `c40` | m40 − 4 m10 m30 + 6 m10² m20 − 3 m10⁴ (central, radial) | (km/s)⁴ | should be positive; as served it is not always |
| `c22` | m22 − 2 m10 m12 + m10² m02 | (km/s)⁴ | should be positive; as served it is not always |
| `c04` | = m04 (the transverse mean is zero) | (km/s)⁴ | as m04 |

| label | what it is |
|---|---|
| `vel_nbar_pt_m30_m12`, `vel_nbar_pt_m40_m22_m04` | hold the trained files (once each; the fRn1 entry also reads the ΛCDM one) and return the whole dictionary |
| `vel_nbar_pt_m30`, `_m12`, `_c30`, `_c12` | the third moments of the density-threshold pairs: the same dictionary with that moment as `moment`, its `cube` [28, 28, 59], `units`, `definition`, `validity` |
| `vel_nbar_pt_m40`, `_m22`, `_m04`, `_c40`, `_c22`, `_c04` | the fourth moments, likewise |
| `vel_massbin_m30`, … `_c04` (the same ten) | the moments of the pairs of two MASS BINS, by the conversion of [`vel_massbin`](#mass-bins-vel_massbin) |

```python
from haloemu.registry import Registry
reg = Registry()
th = [0.3089, 0.6774, 0.9667, 0.827914]                    # (Omega_m, h, n_s, S_8); fRn1: a fifth entry, log10 |f_R0|
m3 = reg.predict("vel_nbar_pt_m30", "LCDM", 0.25, th)      # m3["m30"] (406, 59), m3["cube"] (28, 28, 59)
c4 = reg.predict("vel_nbar_pt_c40", "LCDM", 0.25, th)      # c4["c40"], and m40, m22, m04, m10, m20, m02, m30, m12
s = reg.predict("vel_nbar_pt_m40", "LCDM", 0.25, th, lg_nbar=[-5.542, -6.0])   # every pair of the listed samples
mb = reg.predict("vel_massbin_c40", "LCDM", 0.25, th, edges=[13.0, 13.5, 14.0])
# mb["c40"], mb["m40"], mb["m30"], mb["m10"], mb["c20"] -> (2, 2, 59); mb["status"]; mb["c40_not_positive"], ...
```

### What a call returns

- **Threshold labels.** Every call of a third-moment label returns `m30`, `m12`, `c30`, `c12`, `m10`, `m20`, `m02`,
  `ln_m30_b3`, `ln_m12_b3`; every call of a fourth-moment label returns `m40`, `m22`, `m04`, `c40`, `c22`, `c04`, the
  five lower moments and `ln_m40_b4`, `ln_m22_b4`, `ln_m04_b4` (fRn1 also `ln_<m>_fR_over_LCDM`). Both return `r`,
  `r_edges`, `pair_i`, `pair_j`, `lg_nbar`, `b1`, `bbar` and the marks below. One cosmology per call.
- **What is fitted and what is imported.** Fitted in ptbackbone: for ΛCDM ln(−m30 / b̄³), ln(−m12 / b̄³), ln(m40 / b̄⁴),
  ln(m22 / b̄⁴), ln(m04 / b̄⁴), with b̄ the mean linear bias of the two samples; for fRn1 the f(R) − ΛCDM difference of the
  same logarithms, added to the ΛCDM emulator. The third moments are emulated at fixed *r* / *r*_infall inside 10 Mpc/*h*
  and on the fixed shells beyond 43 Mpc/*h*, with a hand-over between; the fourth moments on the fixed shells at every
  separation. Imported at prediction time: the minimum-separation mask, *r*_infall and the bias from `vel_nbar_pt_m10`;
  m10, m20, m02 (and for the fourth order m30, m12) as served, for the central moments; the theory tables from
  `tabemu_pt`.
- **Refused**: `tables="runtime"`, `far_line`, `return_var=True` (no predictive variance, no covariance).

### Empty cells and marks of the threshold labels

The moments are NaN inside the minimum pair separation of the cosmology asked for (`inside_r_min`, the mask of
`vel_nbar_pt_m10`). Outside it every cell has a value. Marks, all [pair, 59]:

| mark | meaning |
|---|---|
| `edge_shell` | the first shell of a pair outside its minimum separation (the least accurate cell) |
| `continued_inward`, `<m>_continued_inward`, `<m>_bridged` | cells that no table covers, served by a straight line in ln *r* from the next shells: rough (13–77 per cent in the leave-one-out) |
| `on_fixed_shells`, `no_infall_minimum` | third moments only: a pair without an infall minimum, served on the fixed shells |
| `second_no_value`, `lower_no_value` | a lower moment has no value there: the CENTRAL moments are NaN, the moments about zero are given |
| `c40_not_positive`, `c22_not_positive` | the rebuilt central moment is not positive; the value is returned as it comes |
| `extrapolated`, `beyond_validated` [sample]; `pair_extrapolated`, `held`, `clipped` | the continuation to sparser samples (below) |
| `m10_*`, `second_*`, `third_*` | the lower orders' own marks |

### The central moments are small differences

Inside about 10 Mpc/*h* the central moments are small differences of large numbers: **read the moments about zero
there.** The served c40 of the threshold labels is not positive in 382 of 21,778 cells at the ΛCDM fiducial (1.8 per
cent) and in 1.2–3.6 per cent at six other cosmologies, although the simulations' c40 is positive everywhere. The
cause is as much m30 and m20 as m40: at 2–5 Mpc/*h* the true c40 is 7.6 per cent of m40 (median), so input errors
below 1 per cent become tens of per cent. c30 and c12 are poor inside about 5 Mpc/*h* in the same way, and they shift
by a median 18.6 and 15.5 per cent at 2–5 Mpc/*h* (5.2 and 4.2 at 5–10) merely because m10, c20 and c02 were trained
on another seed correction than m30 and m12.

The marked cells are not clipped and not blanked: do not filter them silently. The halo-model library used for the
galaxy tests refuses a negative central fourth moment and takes central moments only. Give it the central moments as
they come, loosen its sign check as the galaxy scripts do (this changes no number), and check that it did not warn of
a pair density set to zero; or sum the bins yourself on the moments about zero with `N_bin` as weights.

### Sparser samples

`lg_nbar=[...]`, the keyword of `vel_nbar_pt_m10`: each entry is a trained level (within 0.003 dex; a density between
two levels raises) or sparser than the trained edge −5.542, down to lg *n* = −7.38 (sparser raises). **Tested to
lg *n* = −6.031 only, not validated beyond.** Median error against the five measured samples beyond the edge at the
ΛCDM fiducial, one new sample: m30 7.0 | 1.7 | 1.4 | 1.0 | 1.2 per cent at 0.5–2 | 2–5 | 5–10 | 10–43 | 43–153 Mpc/*h*,
m40 6.7 | 2.1 | 2.7 | 1.6 | 0.73, m04 7.2 | 7.3 | 4.0 | 1.9 | 0.64. A pair of two new samples is not reliable inside
10 Mpc/*h* (m40 12–16 per cent, m04 29–61).

### Mass bins and their sign marks

`vel_massbin_<moment>` for the ten moments is the conversion of [`vel_massbin_c20`](#mass-bins-vel_massbin):
four-corner differences of the pair sums *N* m of the threshold pairs at the densities of the mass edges, a threshold
pair inside its minimum separation counting as zero pairs; cells below 2.12 Mpc/*h* (status 3) are served. The central
labels build the central moment from the BIN's own sums and also return the bin's lower moments.

A bin value is a difference of four threshold sums, each with its own error, and can come out with a sign that no set
of pairs can have. Since 2026-11-28 every label returns a mark [bin, bin, 59] for each such quantity in its result,
True where the value is finite and has that sign; the values stay as they come (not clipped, not blanked), and the
counts are in `validity["n_cells_<mark>"]`:

| mark | returned by |
|---|---|
| `c40_not_positive` | `vel_massbin_c40` |
| `c22_not_positive` | `vel_massbin_c22` |
| `m40_not_positive` | `vel_massbin_m40`, `_c40` |
| `m22_not_positive` | `vel_massbin_m22`, `_c22` |
| `m04_not_positive` | `vel_massbin_m04`, `_c04` (c04 equals m04) |
| `m30_not_negative` | `vel_massbin_m30`, `_c30`, `_c40` |
| `m12_not_negative` | `vel_massbin_m12`, `_c12`, `_c22` |

With the default 0.1-dex bins (three cosmologies of the review) c40 is marked in 509–582 of about 9,300 cells with a
value (5–6 per cent; 12–27 of them beyond 5 Mpc/*h*, the farthest at 18.8 Mpc/*h*), c22 in 197–257, and the moments
about zero in up to 20 cells per call, all below 2.12 Mpc/*h*. With two wide bins ([13.0, 13.5, 14.0] at ΛCDM
(0.27, 0.72, 0.955, 0.79)): c40 in 6 of 227 cells, at 1.5–2.4 Mpc/*h*, the others in none.

**The status of a cell depends on the label.** A cell is status 2 (NaN by default) where the guard of ANY threshold
moment the label is built from holds or clips a corner. `vel_massbin_m40` looks at the guard of m40 alone,
`vel_massbin_c40` at those of m10, m20, m30 and m40. With an edge beyond the trained range `vel_massbin_c40["m40"]`
therefore has more empty cells than `vel_massbin_m40["m40"]` (36 against 12 cells of status 2 in one case); where both
have a value it is the same number, and with `allow_unvalidated=True` they are equal everywhere.

Median error against the fiducials' own mass-bin data (ΛCDM, bins between trained levels, 0.5–2 | 2–5 | 5–10 | 10–43 |
43–153 Mpc/*h*, per cent):

| bins | m30 | m40 | m04 |
|---|---|---|---|
| 0.3–0.6 dex | 2.7 \| 1.5 \| 0.97 \| 0.43 \| 0.75 | 2.6 \| 1.5 \| 1.4 \| 0.55 \| 0.29 | 5.8 \| 2.6 \| 2.0 \| 0.57 \| 0.28 |
| about 0.1 dex | 12 \| 5.2 \| 2.6 \| 1.3 \| 0.92 | 8.8 \| 5.0 \| 2.8 \| 1.3 \| 0.46 | 17 \| 8.0 \| 3.5 \| 1.2 \| 0.40 |

A narrow bin magnifies the errors (`enlargement`). The central moments of bins are poor inside 5 Mpc/*h* (c40 15 per
cent for wide and 34 for narrow bins at 2–5 Mpc/*h*). These numbers were measured with edges ON the density levels;
the interpolation between levels that the default bins use was not tested for these moments.

### Accuracy of the threshold labels

Leave-one-out (rms over the interior cosmologies, median cell; quarters of the pairs by their sparser sample, densest
/ … / sparsest; per cent):

| ΛCDM (63 cosmologies) | 0.5–2 | 2–5 | 5–10 | 10–43 | 43–130 Mpc/*h* |
|---|---|---|---|---|---|
| m30 | 2.9/5.6/6.1/10 | 1.1/1.7/2.2/3.7 | 0.88/1.5/1.8/3.4 | 0.62/0.98/1.0/1.9 | 1.6/1.2/1.2/1.5 |
| m12 | 4.0/6.7/8.4/16 | 1.4/1.8/2.7/5.2 | 0.87/1.3/1.7/3.3 | 0.59/0.77/0.85/1.6 | 1.2/1.1/1.0/1.4 |
| m40 | 4.8/5.1/5.6/10 | 2.0/2.2/3.0/4.8 | 2.2/2.0/3.1/5.8 | 1.8/1.4/1.5/3.0 | 1.7/1.3/1.2/1.6 |
| m22 | 5.9/7.1/8.1/16 | 2.0/2.6/3.6/6.5 | 1.8/1.9/3.0/5.6 | 1.5/1.1/1.3/2.5 | 1.2/1.1/1.1/1.3 |
| m04 | 9.1/14/17/31 | 3.2/4.5/7.0/13 | 1.4/1.9/3.7/7.8 | 0.94/0.78/1.3/2.9 | 1.1/0.81/1.0/1.4 |

The fRn1 tables (62 cosmologies) are up to about 1.5 times higher inside 10 Mpc/*h*; they are in the records and in
`validity["accuracy"]`. The first shell of a pair outside its minimum separation is much worse: 10–25 per cent for m30
and m12, 12–20 (m40), 17–29 (m22), 27–40 (m04).

### Limits of the third and fourth moments

- **Fourth moments just beyond the trained edge: corrected on 2026-11-29.** Before that date the continuation jumped
  at a pair's first shells (near 1.5 Mpc/*h*) for a sample just beyond the trained edge, in single cells by 30–134 per
  cent. With the edge rule now served, a sample 0.005 dex beyond the edge differs from the edge sample by at most 0.6
  per cent at the ΛCDM fiducial and 2.3 per cent at a second ΛCDM cosmology (0.5–1.4 per cent at F5 and F6). The cells
  the rule fills are marked `held_edge` (counted in `held`). Not cured: a pair of two new samples just beyond the edge
  still differs from the edge pair by up to 4–9 per cent at 2.4–12 Mpc/*h*. Wide ΛCDM mass bins of m40 with a corner
  beyond the edge are worse inside 2 Mpc/*h* than before (11.6 → 18.8 per cent, 15 bin pairs); narrow bins are equal or
  better. Values of the 28 trained samples did not change. The second and third moments never showed the jump.
- **The fit of the fourth moments across cosmologies is not reproducible from run to run.** A wider search of the same
  fit changes 532 / 3,613 / 3,532 of 21,790 fiducial cells (m40 / m22 / m04) by more than 1 per cent (largest 4.6 / 26 /
  39) and entries of the accuracy tables by up to 0.6 points (about 1 point for the fRn1 m04).
- **The medians hide the cells near the minimum separation.** Fourth moments, leave-one-out error by kind of cell:
  0.6–1.5 per cent in the main table, 7–17 (m40), 11–23 (m22), 21–33 (m04) in the table of the first shells, 13–33,
  21–48, 39–65 in the cells served by the straight line.
- **Third moments: the first two shells of the sparser pairs are unreliable.** The training values inside a pair's
  first measured point are filled in from a neighbouring pair and are too large by a median 7 per cent one point
  inside and 19–53 per cent two to four points inside. From the third shell on the effect is below about 1 per cent.
- **The galaxy tests inside 3 Mpc/*h* are set by a rule of the galaxy scripts, not by the emulators** (a cell of two
  host-mass bins gets no pairs as soon as one threshold corner is inside its minimum separation). With the corner rule
  of `vel_massbin` the ΛCDM misfit at 0.5–1 Mpc/*h* goes from 17.1 to 7.2 per cent (m30) and from 19.8 to 8.7 (m12);
  the tests of all four orders were run again with it (`analysis/hod_velocity_corner_rule_20261128_v1/`).
- **f(R).** The fRn1 emulators do not go over to ΛCDM at the weak-field end (0.2–1.5 per cent beyond 2 Mpc/*h* at
  lg |f_R0| = −7, 5–18 on the first shell); at F6 beyond 43 Mpc/*h* the emulated effect in m40 has the wrong sign.
- **The seed correction depends on Ω_m.** The training data are corrected by one ratio measured at the ΛCDM fiducial:
  uncorrected inside 5 Mpc/*h*, in full beyond 20, faded in between (halocat release vel59-raw-ratio-v3). A
  cosmology's seed offset at 20–43 Mpc/*h*, in units of the fiducial's (1 = removed exactly), is for m10 / m30 / m40:

    | Ω_m | m10 | m30 | m40 |
    |---|---|---|---|
    | 0.150 (model 1) | 2.1 | 3.9 | 5.3 |
    | 0.155–0.164 | 1.3–1.5 | 2.3–2.8 | 3.3–4.1 |
    | 0.20–0.23 | 1.1–1.3 | 1.6–2.1 | 2.0–2.8 |
    | 0.25–0.36 | 1.0–1.2 | 0.9–1.6 | 0.8–2.0 |
    | above 0.4 | 0.7–0.8 | 0.5–0.6 | 0.3–0.4 |

    So at the low end most of the offset stays in the training data, at the high end the ratio removes too much, and
    the emulators learn the rest as signal; no test here sees it. The user accepted this (the extremes of the matter
    density are not needed). m10 and the second moments are to be trained again on the faded-in correction, and the
    third and fourth moments after them.
- Errors shared by all training cosmologies (five seeds, one correction) are seen by no test. c30 and c12 have no
  leave-one-out test. *z* = 0.25 only.

### Records of the third and fourth moments

- `analysis/pt_velocity_third_grid59_release_20261128_v1/` (the first files, no longer served) and
  `analysis/pt_velocity_third_grid59_release_v3_20261128_v1/` (the retrained files, served);
  `analysis/pt_velocity_fourth_grid59_release_20261128_v1/`. Each has a section "Independent review, 2026-11-28".
- The review's reports, scripts and outputs: `<data>/scratch/vel-m3m4-review-20261128/`.
- Code: `haloemu/properties/pt_backbone/velocity_third.py`, `velocity_fourth.py`, `haloemu/properties/vel_massbin.py`.
  Tests: `haloemu/tests/test_pt_velocity_third_grid59.py`, `test_pt_velocity_fourth_grid59.py`,
  `test_vel_massbin.py`.

## Limits

- The third and fourth moments have their own list:
  [Limits of the third and fourth moments](#limits-of-the-third-and-fourth-moments). The points below are those of m10,
  c20 and c02.
- The 28 trained levels, and sparser samples by the mass extrapolation (above); no interpolation in lg *n*
  between the levels. Mass bins are served by the recipes `vel_massbin_<moment>`
  ([above](#mass-bins-vel_massbin)), which interpolate between the levels.
- The three moments do not share their radial shells: m10 on 59, c20 and c02 on 37. Nothing here puts them on a
  common grid.
- An extrapolated sample is not validated below 2.12 Mpc/*h*. c20 and c02 are not served beyond lg *n* = −6.031.
  m10 is served to −7.38 and validated to −6.031 only; between the two it is checked at the three fiducials and
  accepted by the user 2026-11-23, not validated. A cell flagged
  in `clipped` is a bound; the dispersions of pairs of two new members are worse than the edge pair's curve at
  5–30 (c20) / 5–10 (c02) Mpc/*h*.
- Bin averages on the training shells only (59 for m10, 37 for c20 and c02; no point values).
- m10 returns no value inside the minimum pair separation of the cosmology asked for (since 2026-11-25); the mass cut
  behind it is abundance-matched with a ΛCDM mass function, so for fRn1 a few cells that the simulations' own masks
  exclude are still returned (111 at F5).
- m10 beyond 52 Mpc/*h*: the large-scale correction is a 1 to 1.5 sigma effect, the fiducial scores there are not a
  measured accuracy, and the error follows Ω_m over the design ([Accuracy](#beyond-52-mpch-what-the-numbers-do-and-do-not-show)).
- The m10 emulator velthr-m10-v6-grid59 was reviewed independently on 2026-11-25; the three changes made after the
  review have had no review of their own. Not done, for a later decision: the two blind-spot tests of the v5 plan on
  the 59 shells, the f(R) bias of the sparser samples (m10(F5) / m10(ΛCDM) is 0.5–0.7 per cent low in the three sparser
  quarters of the pairs from 30 to 153 Mpc/*h*), an f(R) mass cut for the minimum separation.
- *z* = 0.25 only.

## Record of the training inputs

Each entry of c20, c02 and `vel_nbar_pt_m10_mixed37` records the trained file
(`<data_root>/velthr/<moment>/v5/emulator/emulator_<gravity>.npz`, its
sha256 and the commit it was trained at), the bias file of `b_nbar_pt` it was trained against, the velocity
grid, a summary of ptbackbone's test record (`source/emulate_<gravity>_summary.json`; the full record's
sha256), ptbackbone's own predictions at the fiducials (`source/reference_<gravity>.npz`, the acceptance
reference) and the sha256 of every copied source file. The release script is
`haloemu/campaigns/pt_velocity_threshold_release_20261117.py`. Since 2026-11-19 each entry also declares the table
emulator as a predict-time dependency (`tabemu_pt`, pinned to its file; the fRn1 entries also the ΛCDM one) and
records the copied `tabemu_*.py` modules and `velthr_model.py` copied again at ptbackbone 2472e67
(`Tables.from_inputs`); `haloemu/campaigns/pt_backbone_tabemu_release_20261119.py` released the six entries again
from the released objects, with the same weights. Tests: `haloemu/tests/test_pt_velocity_threshold.py` and, for the
default path, `haloemu/tests/test_pt_tabemu.py`.

The mass extrapolation (2026-11-19, guarded 2026-11-20) is code on the same emulator files: `velthr_extrap.py` and
`velthr_predict.py`, copies of ptbackbone's `ptbb/velthr/extrap.py` and `predict.py` at commit 3bbb57f. Each entry was recorded again
with its emulator file unchanged byte for byte: `meta.json` gained the block `mass_extrapolation`, the entry the two
copied modules and `source/reference_massextrap_<gravity>.npz` (ptbackbone's own `predict_levels`, the reference of
`haloemu/tests/test_pt_velocity_massextrap.py`). Script: `haloemu/campaigns/pt_velocity_massextrap_release_20261119.py`.

The release of 2026-11-23 (m10 on the 59 shells):

| | |
|---|---|
| source | ptbackbone, commit 0f0c682, made on the branch `velthr-m10-grid59-20261121`; merged into its master at 78d5b29 on 2026-11-24, the branch then deleted |
| trained files of `vel_nbar_pt_m10` | `<data>/ptbackbone_explore/velthr/m10/v6-grid59/emulator/emulator_{LCDM,fRn1}_line.npz` (the files with the straight-line correction; one stored file serves `far_line=True` and `far_line=False`) |
| `vel_nbar_pt_m10_mixed37` | the v5 m10 files that `vel_nbar_pt_m10` served until 2026-11-23, byte for byte |
| recorded again with the same emulator file | the entries of `vel_nbar_pt_c20` and `vel_nbar_pt_c02`, and the recipes `vel_massbin_m10`, `vel_massbin_c20`, `vel_massbin_c02` (both gravities) |
| copied code | the five source files copied again into `haloemu/properties/pt_backbone/` (`make_copies_record.json` in the record) |
| release script | `haloemu/campaigns/pt_velocity_m10_grid59_release_20261123.py` |
| record | `analysis/pt_velocity_m10_grid59_release_20261123_v1/`: `README.md` (the account and every comparison), `release.json` and `reproduction.json` (the entries, their checksums and the comparisons), `reference/` (ptbackbone's own predictions), `before_after/` (what haloemu served before and after), `extrap_test/` (the fiducial test of the mass extrapolation on the 59 shells), `massbin_m10/` (`vel_massbin_m10` against the simulations) |
| tests | `haloemu/tests/test_pt_velocity_m10_grid59.py` |
| review | none at that date; reviewed independently on 2026-11-25 (below) |

The release of 2026-11-25 (m10 after its independent review):

| | |
|---|---|
| source | ptbackbone master, commit 49ffc07 (the merge of the branch `velthr-m10-grid59-review-20261125`) |
| the review | ptbackbone `reports/REVIEW_M10_GRID59_20261125.md` and `reports/review_m10_grid59_20261125/{method,code,served}.md` |
| trained files of `vel_nbar_pt_m10` | ΛCDM: `emulator_LCDM_line.npz`, unchanged. fRn1: `emulator_fRn1_line_lcdm.npz` (sha256 a03ee377…), the fRn1 emulator with the ΛCDM emulator's coefficients of the large-scale correction, made by ptbackbone `scripts/vel_m10_common_line.py`; nothing retrained. `emulator_fRn1_line.npz`, served from 2026-11-23 to 2026-11-25, is kept in ptbackbone as the record and is no longer stored here |
| recorded again with the same emulator file | the entries of `vel_nbar_pt_c20`, `vel_nbar_pt_c02`, `vel_nbar_pt_m10_mixed37` and the three recipes `vel_massbin_<moment>` (both gravities) |
| copied code | `velthr_predict.py`, `velthr_extrap.py`, `velthr_settings.py` copied again (`make_copies.py`, `make_copies_record.json` in the record); `velthr_model.py`, `velthr_emulator.py`, `velthr_pipeline.py` did not change in ptbackbone |
| new at prediction time | `halocat.velocity_grids` (the Bryan & Norman virial radius and the two factors of the minimum separation) |
| release script | `haloemu/campaigns/pt_velocity_m10_review_20261125.py` |
| record | `analysis/pt_velocity_m10_review_20261125_v1/`: `README.md`, `release.json`, `reproduction.json`, `served_scores.json` (the emulator as served against the fiducials and the training cosmologies), `reference/` (ptbackbone's own predictions), `before_after/` (what changed against the release of 2026-11-23), `extrap_test/`, `massbin_m10/`, `minimum_separation_design.*` |
| tests | `haloemu/tests/test_pt_velocity_m10_grid59.py` |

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
samples.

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

## Other redshifts: z = 0.5054, 0.7482, 0.9990 (released 2026-12-21)

User's decisions of 2026-12-21: the pairwise-velocity emulators that ptbackbone trained at the redshifts of the new
ξ emulators go into haloemu, for the threshold labels only, with their files in the repository. This section
describes the three trained redshifts. Later on the same day the interpolation between the trained redshifts was
released too: [next section](#between-the-trained-redshifts-interpolation-released-2026-12-21).

```python
from haloemu import get_registry
reg = get_registry(); th = [0.30, 0.70, 0.965, 0.80]; th5 = th + [-5.5]
m = reg.predict("vel_nbar_pt_m10", "LCDM", 0.7482, th)                    # the 406 pairs on the 59 shells at z = 0.7482
c = reg.predict("vel_nbar_pt_c20", "fRn1", 0.5054, th5, lg_nbar=[-3.1, -5.5424, -6.4])   # chosen samples, one sparser than the edge
f = reg.predict("vel_nbar_pt_m40", "LCDM", 0.9990, th, lg_nbar=[-3.1, -7.378], continuation="rule")
m["redshift"], m["from_redshifts"], m["method"]                           # 0.7482, [0.7481906...], "the emulator of this redshift"
```

**The redshift is the true redshift.**

| redshift asked for | what answers |
|---|---|
| within 0.005 of 0.25 (above 0.245; 0.245 itself is refused, see below) | the emulators of this page, unchanged in every number |
| within 0.002 of 0.5054, 0.7482 or 0.9990 | the emulators trained at that redshift |
| any other redshift from 0.2558 to 0.9970 (0.30, 0.40, 0.50, 0.62, 0.88, ...) | the four trained redshifts interpolated at fixed number density ([next section](#between-the-trained-redshifts-interpolation-released-2026-12-21)); between 0.255 and 0.2558 the emulators of *z* = 0.25 still answer |
| 0.245 and below, above 1.001 | refused |

*z* = 0.245 exactly is refused although it is 0.005 from 0.25: in floating point 0.25 − 0.245 comes out just above 0.005.
*z* = 0.2451 is answered.

**The keyword `continuation=` and the redshift.** `vel_nbar_pt_m10` does not accept `continuation=` for *z* up to 0.2558
(`TypeError`): there the emulator of *z* = 0.25 answers, and it has no such keyword (its m10 of a sparser sample is always
on the rule). From 0.2559 on the keyword is accepted. `vel_nbar_pt_c20` and the other labels of the second, third and
fourth moments accept it at every redshift. A script that loops over redshifts should leave the keyword out for
`vel_nbar_pt_m10` below 0.2559, or ask for the default everywhere.

Served at the three redshifts: `vel_nbar_pt_m10`; `vel_nbar_pt_msum_mdif`, `_c20`, `_c02`; `vel_nbar_pt_m30_m12`,
`_m30`, `_m12`, `_c30`, `_c12`; `vel_nbar_pt_m40_m22_m04`, `_m40`, `_m22`, `_m04`, `_c40`, `_c22`, `_c04`, for ΛCDM and
fRn1. Not served there: the `_mixed37` labels. The mass-bin labels `vel_massbin_*` were not served there when these
emulators were released (they needed their own accuracy test at these redshifts); the test was made later that day and
they are served since:
[mass bins at other redshifts](#mass-bins-at-other-redshifts-z-025-to-100-released-2026-12-21).

### What differs from z = 0.25

The same 28 samples, 406 pairs and 59 shells, the same 68 training cosmologies, the same method and settings. What
differs, as in ptbackbone (`ptbb/velthr/zpredict.py`):

| | *z* = 0.25 | *z* = 0.5054, 0.7482, 0.9990 |
|---|---|---|
| bias emulator | the files of `b_nbar_pt` | the bias emulator of the redshift (the file `b_nbar_pt_node` holds); a velocity file trained against another bias file is refused |
| theory tables | `tabemu_pt`; `tables="runtime"` for m10 | only `tables="emulated"`: ΛCDM from the *z* = 0.25 table emulators at the amplitude S_8 D(z) / D(0.254), fRn1 from the table emulator of the redshift (`tabemu_pt_node`) |
| minimum pair separation | virial radius at *z* = 0.25 | virial radius at the snapshot's own redshift (larger in comoving units at a fixed mass) |
| training data | halocat's releases vel59-ratio-v1 / vel59-raw-ratio-v3 | halocat's rule of December 2026: every moment about zero times its fiducial ratio to the power *w*(*r*), *w* from 0 at 5 Mpc/*h* to 1 at 20 Mpc/*h*; at 0.5054 the ratio at the exact redshift |
| sparsest sample served | lg *n* = −7.38 | lg *n* = −7.378 (the 45 most massive haloes of a box, the sparsest sample measured there) |
| default for samples sparser than the trained edge | measured ratio for c20 only; m10 on the rule | measured ratio for **both m10 and c20** |
| `far_line=False`, `linear_pk=`, `predict_from_tables` | served for m10 | not served: `far_line=False` and `linear_pk=` raise `ValueError`; `Registry().load(label, gravity, z).predict_from_tables(...)` raises `NotImplementedError` with a sentence, at the trained redshifts and between them |
| leave-one-out accuracy | measured | **not measured** (ptbackbone trained with `--loo none`) |

### Samples sparser than the trained edge

For a pair with a sample sparser than lg *n* = −5.542, by default (`continuation=None` or `"measured"`):

    m10 = m10_emulator(edge pair) × ρ_m10,     c20 = c20_emulator(edge pair) × ρ_c20,     m20 = c20 + m10²,

with the edge pair the same pair with every sparser sample replaced by the sparsest trained one, and ln ρ = [c1(*r*) +
e(*r*)(x − x0)] Δ + c2(*r*) Δ² fitted per shell on the 95 fiducial ΛCDM boxes of each redshift (the form of *z* = 0.25;
`zvelthr_zmeasured.py`, `zvelthr_zcontinuation_table.py`). Two sparser samples: the product of the two ratios, each
with the edge as partner. Inside the innermost fitted shell (2.11 Mpc/*h* at *z* = 0.505, 1.88 at 0.748 and 0.999) the
ratio of that shell is held. The transverse moment m02 (= c02) and the third and fourth moments about zero keep the
continuation of *z* = 0.25 ("the rule"). `continuation="rule"` gives the rule for every moment.

| key of the result | meaning |
|---|---|
| `continuation` | the name asked for (`"measured"` or `"rule"`) |
| `m10_rule`, `rule_held`, `rule_clipped` (m10); `rule` (second moments) | the rule's values and marks beside the measured ones |
| `held`, `clipped` | the rule's marks; empty for the pairs that follow the measured ratio |
| `ratio_held` (m10), `measured_ratio_held` (second moments) | cells inside the innermost fitted shell |
| `no_edge_value` | the edge pair has no emulated value: no value |
| `c20_edge_not_positive` (second moments; `second_c20_edge_not_positive` with the third and fourth) | cells where the edge pair's emulated c20 is not positive, so that the ratio has nothing to scale: m20 there is the rule's (m10 stays the measured one) |
| `mdif_not_positive` | m20 − m02 at or below zero (c20 from the measured ratio, m02 from the rule) |
| `c20_caution` | as at *z* = 0.25, and below 10 Mpc/*h* for every pair with a sparser sample |
| `beyond_validated` | samples sparser than lg *n* = −6.031, the reach of the first tests |

The central moments c30, c12, c40, c22, c04 are built in haloemu with the formulas of *z* = 0.25 from the served m10,
m20 and m02 of the same call, so by default from the measured m10 and c20. ptbackbone's third- and fourth-moment
calls return the rule's m10: with the measured continuation it is returned as `m10_rule`, and `m10` is the served
one. What was tested is in `validity["continuation"]` (`tested`, `tested_measured`, `tested_beyond`,
`other_cosmologies`, `not_tested`), ptbackbone's own texts: `tested` is the rule down to lg *n* = −6.031,
`tested_measured` the default continuation for lg *n* = −5.640 to −6.031 (the 1000-2459 most massive haloes of a box;
added 2026-12-22), `tested_beyond` what is served from −6.031 to −7.378.

**Corrected on 2026-12-22 (independent review).** Until that day the measured ratio was also applied where the edge
pair's emulated c20 is not positive (the trained emulators' c20 is negative in some cells near the minimum pair
separation). A ratio of 2.5 to 28 on a negative number gave m20 and m_sum **below zero** in 0 to 34 cells of a call, at
1.88-2.11 Mpc/*h*, almost all for pairs of two sparser samples. Now such a cell takes the rule's m20 and is marked
`c20_edge_not_positive`; m20 and m_sum are positive wherever they have a value. The marked cells are more than those
that had come out negative: in the requests looked at (8 trained and 10 sparser samples; the three fiducial cosmologies
and one away from them) 0 to 265 cells of a call, at 1.06 to 3.76 Mpc/*h*, most of them at 1.88 and 2.11. In those cells
m20, m_sum, m_dif and c20 (and the central moments built from them) changed; nothing else did.

**The shells at 1.88 and 2.11 Mpc/*h* are served and not scored by any test** under the default continuation: the tests
of the measured ratio at the trained redshifts start at 2.12 Mpc/*h* (the shell centre is 2.112), and the test at
other cosmologies starts at 5 Mpc/*h*.

### Accuracy

Measured in ptbackbone at the 100-box runs of each redshift (boxes 6-100; ΛCDM, F5, F6 share their initial conditions,
so they are one test; beyond 5 Mpc/*h*, fully from 20 Mpc/*h*, these boxes are also the reference of the seed
correction). **No leave-one-out was run at these redshifts**: the numbers below are not the accuracy at a new
cosmology, and the leave-one-out numbers of *z* = 0.25 are not carried over. Accuracy is judged and quoted only inside
Ω_m 0.22-0.37, *h* 0.65-0.75, *n*_s 0.95-0.985, S_8 0.70-0.90, log₁₀|f_R0| below −4.8.

m10 as served (fast theory tables): median over the 406 pairs of the rms of prediction / data − 1, per cent, by
range in Mpc/*h* (`predict_check.json` of each trained folder):

| redshift | run | 0.5-2.12 | 2.12-10 | 10-30 | 30-52 | 52-130 | 130-152.7 |
|---|---|---|---|---|---|---|---|
| 0.5054 | ΛCDM | 1.26 | 0.35 | 0.21 | 0.31 | 0.40 | 0.54 |
| 0.5054 | F5 | 2.30 | 0.39 | 0.27 | 0.44 | 0.66 | 0.65 |
| 0.5054 | F6 | 1.63 | 0.39 | 0.24 | 0.34 | 0.47 | 0.57 |
| 0.7482 | ΛCDM | 1.25 | 0.25 | 0.16 | 0.29 | 0.51 | 0.87 |
| 0.7482 | F5 | 2.03 | 0.30 | 0.48 | 0.85 | 0.84 | 0.77 |
| 0.7482 | F6 | 1.69 | 0.25 | 0.25 | 0.31 | 0.42 | 0.70 |
| 0.9990 | ΛCDM | 1.18 | 0.31 | 0.16 | 0.18 | 0.41 | 0.89 |
| 0.9990 | F5 | 1.97 | 0.43 | 0.34 | 0.35 | 0.63 | 1.09 |
| 0.9990 | F6 | 1.68 | 0.36 | 0.21 | 0.22 | 0.45 | 0.94 |

The higher moments at the ΛCDM run: median |emulator / data − 1|, per cent, the lowest and the highest value over the
three redshifts and the four classes of pairs (by the sparser sample), by band in Mpc/*h* (`summary.json` of each
trained folder; the values per redshift, class and run, F5 and F6 included, are in `validity["accuracy"]`):

| quantity | 0.5-2 | 2-5 | 5-10 | 10-43 | 43-130 | 130-153 |
|---|---|---|---|---|---|---|
| m_sum | 0.29-2.2 | 0.24-1.0 | 0.11-1.0 | 0.05-0.3 | 0.03-0.1 | 0.03-0.2 |
| m_dif | 0.28-1.9 | 0.12-0.8 | 0.11-1.2 | 0.13-0.7 | 0.15-0.4 | 0.27-0.7 |
| c20 | 0.78-16.7 | 0.32-6.9 | 0.15-3.6 | 0.05-0.7 | 0.04-0.2 | 0.07-0.2 |
| c02 | 0.90-6.3 | 0.50-3.0 | 0.27-2.9 | 0.05-0.4 | 0.03-0.1 | 0.01-0.1 |
| m30 | 0.41-3.4 | 0.25-1.5 | 0.21-1.7 | 0.17-0.6 | 0.28-1.3 | 0.23-1.7 |
| m12 | 0.73-4.6 | 0.44-2.4 | 0.35-2.3 | 0.09-0.5 | 0.35-0.7 | 0.23-1.9 |
| m40 | 0.77-2.6 | 0.48-2.1 | 0.32-1.9 | 0.09-1.1 | 0.06-0.4 | 0.07-0.4 |
| m22 | 1.20-3.9 | 0.70-2.7 | 0.54-3.3 | 0.09-1.1 | 0.06-0.4 | 0.05-0.4 |
| m04 | 2.59-11.4 | 1.51-7.5 | 0.51-4.7 | 0.06-1.1 | 0.05-0.3 | 0.07-0.3 |

Samples sparser than the trained edge, at *z* = 0.7482 (median |served / data − 1|, per cent, at 2.12-5 / 5-10 /
10-30 / 30-60 Mpc/*h*, lowest-highest of the ΛCDM, F5 and F6 runs; the ratio was fitted on these ΛCDM boxes):

| | the 407-638 most massive haloes | the 45-105 most massive haloes |
|---|---|---|
| m10, one sparser sample | 1.1-1.6 / 0.6-0.8 / 0.3-0.5 / 0.3-0.6 | 1.6-1.8 / 1.1-1.2 / 0.6-0.8 / 0.8-1.2 |
| m10, two sparser samples | 8.5-8.9 / 5.3-5.6 / 1.9-2.4 / 1.4-1.9 | 8.8-11.2 / 7.6-8.1 / 5.2-6.4 / 3.8-4.5 |
| c20, one sparser sample | 6.9-26.1 / 2.2-9.2 / 1.0-2.8 / 0.4-0.6 | 9.5-30.8 / 3.6-7.7 / 1.7-3.9 / 0.9-1.0 |
| c20, two sparser samples | 15.2-46.5 / 7.8-14.3 / 4.7-5.1 / 1.6-2.0 | 21.0-45.1 / 15.2-19.5 / 9.5-12.8 / 5.7-6.5 |

(The numbers of the other redshifts and moments, and of the 14 training cosmologies inside the limits, are in
`validity["continuation"]`.)

### Known limits

- the measured ratios were fitted at the fiducial ΛCDM cosmology and fall with rising Ω_m: m10 by 0.5-0.85 per cent per
  0.01 in Ω_m for the 45 most massive haloes of a box (0.3 for the 1000 most massive); 3-6 per cent rms over the judged
  cosmologies for the rarest sample;
- a pair of two sparser samples: m_sum and m_dif 6-19 per cent off inside 10 Mpc/*h*; c20 15-28 per cent at 5-10 Mpc/*h*;
- m02 and the third and fourth moments of sparser samples are on the rule, not on a measured ratio;
- the error bars given to m10 in training at 2.2-5 Mpc/*h* are about 10 per cent too small (a noise factor measured
  below 2.23 Mpc/*h* was used out to 5 Mpc/*h*);
- a common offset of 0.2 per cent (dense samples) to 0.8 per cent (sparse samples) at 5-10 Mpc/*h* left by the five
  training seeds;
- F5, dense pairs, *z* = 0.748: m10 is 1.2-1.9 per cent low beyond 30 Mpc/*h* (the bias emulator there is about 1 per cent
  off);
- in f(R) the mass cut of a sparser sample is ΛCDM's, so at F5 29-71 cells inside the run's own minimum pair separation
  are returned (61, 71 and 29 at the three redshifts);
- these numbers and limits are those of the three trained redshifts; between them the labels are interpolated (next
  section, with its own tests and limits); the mass bins at these redshifts have their own test and limits
  ([last section](#mass-bins-at-other-redshifts-z-025-to-100-released-2026-12-21));
- only the fast theory tables: at *z* = 1 the corner Ω_m above about 0.31 with S_8 within 0.02 of the lower edge 0.65
  is refused (`RangeError`), and there is no run-time path to fall back on;
- no leave-one-out at these redshifts.

### What was released

Twenty-four new entries and no change of an existing one (every emulator file that existed before has the sha256 it
had): `vel_nbar_pt_m10_node`, `vel_nbar_pt_msum_mdif_node`, `vel_nbar_pt_m30_m12_node` and
`vel_nbar_pt_m40_m22_m04_node` for ΛCDM and fRn1 at the labels 0.50, 0.75, 1.00. They are ingredients: the sixteen
labels above read them (`Registry.load("vel_nbar_pt_c20", gravity, 0.7482)` returns an object that answers under the
label's name). Source: ptbackbone master, commit 5664a08; ten source files copied as
`haloemu/properties/pt_backbone/zvelthr_*.py`. Six of them are the present state of files of which haloemu holds an
older copy; the older copies were left as they are, because the *z* = 0.25 entries were released with them and run on
them. From a fresh `Registry()`, every moment about zero and every mark at the three redshifts, for the 406 trained
pairs and for chosen samples with one and with several samples sparser than the trained edge (down to lg *n* =
−7.378), with both continuations, at three ΛCDM and four f(R) cosmologies, is identical to ptbackbone's own
predictions bit for bit (16,596 arrays). On 2026-12-22, after a defect in ptbackbone's default continuation was fixed
(above, "Corrected on 2026-12-22") and three of the ten files were copied again, the comparison was made again on a
reference from the fixed ptbackbone: 16,638 arrays, all identical bit for bit (the 42 more are the new mark). The 24
entries were not released again: their stored records still list the checksums of the first copies. Record:
`analysis/pt_velocity_redshift_release_20261221_v1/` (`README.md`, with a section "After the review of 2026-12-22",
`release.json`, `reproduction.json`, `acceptance_20261222.json`, `commands.md`); release script
`haloemu/campaigns/pt_velocity_redshift_release_20261221.py`; code
`haloemu/properties/pt_backbone/velocity_redshift.py`; tests `haloemu/tests/test_pt_velocity_redshift.py`.

## Between the trained redshifts: interpolation (released 2026-12-21)

User, 2026-12-21: "go on with the redshift interpolation of the velocity moments". The sixteen threshold labels of the
section above answer at any true redshift from 0.25 to 1.00. No emulator was added: the answer between two trained
redshifts is made from the four emulators that exist (0.2538, 0.5054, 0.7482, 0.9990), as `xi_hh_nbar_pt` and
`b_nbar_pt` do.

```python
from haloemu import get_registry
reg = get_registry(); th = [0.30, 0.70, 0.965, 0.80]; th5 = th + [-5.5]
m = reg.predict("vel_nbar_pt_m10", "LCDM", 0.62, th)                       # the 406 pairs on the 59 shells at z = 0.62
c = reg.predict("vel_nbar_pt_c20", "fRn1", 0.40, th5, lg_nbar=[-3.1, -5.5424, -6.4])    # chosen samples, one sparser than the edge
f = reg.predict("vel_nbar_pt_m40", "LCDM", 0.88, th, lg_nbar=[-3.1, -7.378], continuation="rule")
m["redshift"], m["from_redshifts"], m["method"]      # 0.62, [0.25384, 0.50539, 0.74819, 0.99896], "each moment about zero interpolated ..."
m["validity"]["tested"], m["validity"]["not_tested"], m["validity"]["known_limits"]
```

### The method

It is ptbackbone's (`ptbb/velthr/zinterp.py`, class `VelAtRedshift`; copied as
`haloemu/properties/pt_backbone/zvelthr_zinterp.py`), and haloemu's answers equal ptbackbone's on the same inputs.

- The emulators of the four redshifts are evaluated at the cosmology for the same samples (fixed number density) on the
  same 59 shells. At the *z* = 0.25 end these are the emulators released at *z* = 0.25.
- Every moment **about zero** (m10, m20, m02, m30, m12, m40, m22, m04) is interpolated in the scale factor with the
  monotone piecewise cubic through the four values (scipy's `PchipInterpolator`, the function `xi_hh_nbar_pt` uses).
  Between two trained redshifts the result never leaves the range of their two values. Nothing is fitted and no
  fiducial run is used.
- m_sum = m20 + m02, m_dif = m20 − m02, c20 = m20 − m10², c02, c30, c12, c40, c22 and c04 are formed **from the
  interpolated moments**, with the formulas of the trained redshifts (c20 and c02 are left empty where they are not
  positive, as there). *b*₁ (and α₀ of m10) are interpolated the same way.
- **A cell (pair, shell) is filled if it is filled at both trained redshifts next to *z*.** The minimum pair
  separation of a sample moves with redshift (at a fixed number density the haloes are heavier at low redshift), so
  the redshifts differ in which cells are empty; no value is made up for a redshift that has none. The curve runs
  through the trained redshifts that have the cell (two of them: a straight line in the scale factor).
- **Samples sparser than the trained edge** (lg *n* < −5.542, served to −7.378) are continued at each trained redshift
  first and then interpolated. At 0.5054, 0.7482 and 0.9990 the continuation is the keyword `continuation`
  (`"measured"`, the default: m10 and c20 from the ratio measured there; or `"rule"`). **The *z* = 0.25 end is always
  the rule**, for every moment: ptbackbone's *z* = 0.25 emulators have the rule alone. So between 0.2538 and 0.5054
  the default mixes the rule at the lower end with the measured ratio at the upper end (`validity["continuation"]`
  says so: `mixed`, `at_each_trained_redshift`).

| redshift asked for | what answers |
|---|---|
| above 0.245, up to 0.2558 | the emulators of *z* = 0.25, unchanged (the registry's 0.005 around 0.25, and 0.002 around their data's *z* = 0.2538; 0.245 itself is refused, 0.2451 is answered) |
| within 0.002 of 0.5054, 0.7482 or 0.9990 | the emulators trained at that redshift, unchanged |
| anything else from 0.2558 to 0.9970 | the interpolation |
| 0.245 and below, above 1.001 | refused (`RedshiftNotServed`) |

These are haloemu's tolerances (those of `xi_hh_nbar_pt`). ptbackbone's `VelAtRedshift` uses 0.002 around each of the
four trained redshifts and raises below 0.2518; around 0.5054, 0.7482 and 0.9990 the two agree.

### What a call returns

The moments about zero that the label's entry holds and the forms built from them ([pair, 59 shells]), the label's
moment as `cube`, `b1E`, the samples and pairs, `redshift` (the redshift asked for), `from_redshifts` (the four),
`method`, `continuation`, the marks and `validity`.

| part of the result | how it is made between the redshifts |
|---|---|
| moments about zero, `b1E`, `alpha0` (m10) | interpolated |
| `msum`, `mdif`, `c20`, `c02`, `c30`, `c12`, `c40`, `c22`, `c04` | formed from the interpolated moments |
| marks [pair, shell] or [pair] (`held`, `clipped`, `inside_r_min`, `m10_held`, `ratio_held`, `c20_edge_not_positive`, `continued_inward`, ...) | set where the mark is set at **either** of the two trained redshifts next to *z*; a mark that only the redshifts 0.5054, 0.7482, 0.9990 return is taken from the neighbours that have it |
| `c20_not_positive`, `c02_not_positive`, `mdif_not_positive`, `c40_not_positive`, `c22_not_positive` | made again from the returned numbers; `c20_caution` is set at either neighbour or where the returned m10² exceeds 2 c20 |
| `edge_shell` | the first shell outside the returned `inside_r_min` |
| `extrapolated`, `beyond_validated`, `clipped_level`, `pair_extrapolated` | as at every trained redshift (they depend on the number densities only) |
| **not returned** | `b1E_err_frac`, `alpha0_err`, `lg_mass_cut`, `r_c`, `M_PT`, `M_ref`, `nuisance`, `m10_rule`, `rule`, the logarithmic targets (`ln_msum_b2`, ...), `r_infall`, `bbar`, `b2_pair`, `redshift_exact`: statements about one trained emulator, or quantities that are not interpolated |

`validity` has `redshift`, `from_redshifts`, `neighbours`, `method`, `interpolation`, `tolerances`, `continuation`,
`marks`, `tested`, `not_tested`, `known_limits`, `known_limits_of_the_trained_redshifts`, `per_trained_redshift` (the
records of the four emulators used), `cells` (how many are filled; how many are filled at one neighbour only),
`n_cells` (per mark) and `not_carried`.

What a trained redshift refuses is refused in between, with the same sentences: `tables="runtime"`, `linear_pk=`,
`far_line=False`, `return_var=True`, a sample sparser than lg *n* = −7.378, a density between two trained samples;
`predict_from_tables` raises `NotImplementedError`.

Every array and record of an interpolated answer is the caller's own copy (since 2026-12-22; before, the pairs, the
list of samples when none was asked for, and the trained redshifts' records were the ones kept for the next request,
and changing one in place could break or change later answers).

A first call at a new cosmology evaluates the four emulators (1-8 s for ΛCDM, up to 14 s for fRn1, measured on a login node with two threads); further
redshifts at the same cosmology, samples and continuation reuse them (about 0.01 s each).

### What was tested (in ptbackbone, 2026-12-21)

Every number is the median of |prediction / measured − 1| in per cent over a class of pairs and a band of separation;
measured = boxes 6-100 of the three 100-box runs (ΛCDM, F5, F6); dense pairs = both samples lg *n* ≥ −4.2. Accuracy is
judged and quoted only inside Ω_m 0.22-0.37, *h* 0.65-0.75, *n*_s 0.95-0.985, S_8 0.70-0.90, log₁₀|f_R0| below −4.8.

1. **The interpolation alone, without any emulator.** The measured moments at the four trained redshifts through the
   same curve, against the measured moments at *z* = 0.40, 0.60, 0.66, 0.85, 0.88. Dense pairs:

    | | m10 | second moments | third | fourth |
    |---|---|---|---|---|
    | the monotone curve through the four redshifts | 0.01-0.23 | 0.01-0.39 | 0.02-0.39 | 0.01-0.70 |
    | a straight line between the two neighbours, up to | 0.5 | 0.8 | 1.1 | 1.3 |

    The error of the data is **not** the yardstick for these numbers: the trained redshifts and the snapshots in between
    are the same boxes, so most of their noise cancels. At *z* = 0.40, 5-20 Mpc/*h*, the curve alone misses m10 of dense
    pairs by 0.12-0.15 per cent in the three runs, with one sign (signed median −0.05 to −0.15; the error of the 95-box
    mean there is 0.07). That is as large as the emulators' own error in m10. At the other four snapshots it is 0.02-0.08.

2. **The emulators through the interpolation, at the cosmologies of the three runs.** Dense pairs, 5-20 Mpc/*h*: the
   worst of the 7 snapshots in between against the worst of the 3 trained redshifts (0.25, 0.75, 1.00).

    | run | | m10 | m20 | m02 | c20 | m30 | m12 | m40 | m22 | m04 |
    |---|---|---|---|---|---|---|---|---|---|---|
    | ΛCDM | worst snapshot in between | 0.21 | 0.16 | 0.23 | 0.21 | 0.35 | 0.34 | 0.40 | 0.59 | 0.84 |
    | ΛCDM | worst trained redshift | 0.10 | 0.12 | 0.30 | 0.16 | 0.39 | 0.34 | 0.69 | 0.93 | 1.04 |
    | F5 | worst snapshot in between | 0.26 | 0.39 | 0.64 | 0.63 | 0.73 | 0.48 | 0.93 | 0.97 | 1.39 |
    | F5 | worst trained redshift | 0.25 | 0.31 | 0.76 | 0.56 | 1.04 | 0.45 | 0.72 | 1.02 | 1.24 |
    | F6 | worst snapshot in between | 0.19 | 0.30 | 0.29 | 0.36 | 0.40 | 0.34 | 0.60 | 0.62 | 0.77 |
    | F6 | worst trained redshift | 0.12 | 0.17 | 0.43 | 0.23 | 0.43 | 0.33 | 1.03 | 0.96 | 0.92 |

    In all three runs m10, m20 and c20 are worse between the trained redshifts than at them (m10 at *z* = 0.40: twice in
    ΛCDM; in F6 m10, m20 and c20 by 1.6 to 1.8 times), in F5 also m40 and m04; m12 is worse by 0.03 or less. So the
    interpolation adds an error that is visible in the first and second moments. It is small: between the trained
    redshifts every number of this table stays below one per cent, except m04 in F5. (An earlier version of this page
    said "the interpolation adds nothing visible to the emulators' own error", from the ΛCDM row alone; corrected after
    the review of 2026-12-22.)

3. **Samples sparser than the trained edge** at *z* = 0.604 and 0.883 (ΛCDM run). **This is not an independent test of
   the default continuation**: the two snapshots entered no fit, but they are scored on boxes 6-100 of the ΛCDM run, the
   boxes the measured ratio was fitted on at the neighbouring snapshots (0.4825 and 0.5290, 0.7482, 0.9990), so the
   box-to-box noise is shared. One sparser sample with a trained partner, default continuation (the rule in brackets):
   m10 0.2-2.2 at 2-60 Mpc/*h* (0.35-5.6); c20 at 5-20 Mpc/*h* 1.9-4.4 (6-45). From the same record (`test_sparse.json`,
   made again on 2026-12-22), at 5-20 Mpc/*h*: the moments that stay on the rule, one sparser sample: m02 2.4-10.4,
   m30 1.4-7.5, m40 2.6-8.5, which is 1.7-2.9, 1.0-3.1 and 1.0-1.8 times the error of the data; a pair of two sparser
   samples, default (rule): m10 1.5-5.5 (1.9-10.9), c20 4-15 (15-163). A cell where the predicted c20 is not positive
   has no value and is left out of the c20 scores (until 2026-12-22 it counted as an error above 100 per cent, which
   is why the last number was 167).

4. **Across cosmologies, an upper bound.** There are no data at other cosmologies between the trained redshifts, so
   this is emulator against emulator: *z* = 0.505 from the emulators of 0.25, 0.75 and 1.00 alone (a gap twice as wide
   as any real one) against the emulator of 0.505, at the training cosmologies inside the judged limits (8 ΛCDM,
   6 f(R)). Dense pairs, median over the cosmologies (the worst one in brackets): m10 0.29-0.52 (0.86), m20 and m02
   0.4-0.6 (1.2), c20 0.5-1.4 (2.3), third moments 0.6-1.0 (1.3), fourth 0.8-2.0 (2.8).

Records: ptbackbone `<data_root>/velthr/zinterp/test_data.json`, `test_fiducials.json`, `test_sparse.json`,
`test_leave505.json`, figure `velthr/zinterp/figures/velocity_redshift_interpolation.pdf`, script
`scripts/z_vel_interp_test.py`.

**Not tested:** other cosmologies than those of the three runs at redshifts in between (no data); below 2 Mpc/*h*;
samples sparser than the trained edge at the shells 1.88 and 2.11 Mpc/*h* under the default continuation (served; no
test of the trained redshifts scores them, and between the redshifts the band 2-5 Mpc/*h* of test 3 takes in the shell at
2.11 only, on the boxes of the ratio's fit); samples sparser than the trained edge between *z* = 0.25 and 0.505; the
central moments c30, c12, c40, c22 formed from the interpolated moments (the tests scored the moments about zero and
c20). As served by haloemu the interpolation was compared with ptbackbone's own answers, not with data.

### Known limits

- The interpolation cannot be better than the emulators it runs through: the limits of the trained redshifts
  ([above](#known-limits)) and of *z* = 0.25 hold here too.
- A cell inside the minimum pair separation of either neighbouring trained redshift is empty.
- Samples sparser than the trained edge, between 0.2558 and 0.5054, default continuation: the rule at the lower end is
  mixed with the measured ratio at the upper end; not tested there.
- **A step at *z* = 0.2558**, where the interpolation takes over from the *z* = 0.25 emulators (they answer for every
  *z* up to 0.2558 as at their data's *z* = 0.2538). At 5-60 Mpc/*h*, one cosmology per gravity model
  (`step_at_z0256.json` of the record):

    | pairs | what steps | median step, per cent |
    |---|---|---|
    | trained samples | the moments about zero | 0.005-0.1 (single cells up to 0.8; c20 up to 2) |
    | one sparser sample, default continuation | c20; m20 | 4.6 (ΛCDM) and 6.4 (fRn1); 1.5-2 |
    | two sparser samples, default continuation | c20; m20 | 18-20; 9-11 |
    | sparser samples, default continuation | m10, m02, m30, m40 | 0.01-0.5 |
    | sparser samples, against the rule asked for at *z* = 0.2557 (`continuation="rule"` there; the answer at 0.2559 is still the default, which that close to 0.2538 is the rule with one per cent of the measured ratio of 0.5054 mixed in) | c20, m20 | 0.02-0.35 |

    The cause of the large step: at *z* = 0.25 the labels' own default takes c20 of a sparser sample from the ratio
    measured at *z* = 0.25, and the interpolation starts from the rule (as ptbackbone's does). Where c20 is close to
    zero single cells step by far more.
- **A small step at the edge of the window of every trained redshift** (0.002 around 0.5054, 0.7482, 0.9990). Inside
  the window the answer is the trained redshift's own emulator, held over the window; 0.0021 away it is the curve
  through all four. At 5-60 Mpc/*h*, one cosmology per gravity model (`step_at_window_edges.json` of the record):

    | pairs | what steps | median step, per cent | largest single cell, per cent |
    |---|---|---|---|
    | trained samples | m10 | 0.02-0.04 | 0.13 |
    | trained samples | m20, m02, c20 | 0.035-0.08 | 1.6 (c20) |
    | trained samples | m30; m40 | 0.07-0.13; 0.10-0.17 | 0.45; 1.2 |
    | pairs with a sparser sample, default continuation | m10, m20, m02, c20, m30, m40 | 0.001-0.4 | 13 (c20), 39 (m02), where the moment is close to zero |

- All four trained redshifts enter every interpolated answer, so a cosmology that one of them refuses is refused at
  every redshift in between (*z* = 1.00: the corner Ω_m above about 0.31 with S_8 within 0.02 of the lower edge 0.65).
- Only the fast theory tables, as at the trained redshifts. The mass bins between the redshifts read these
  interpolated labels and have their own test and limits
  ([next section](#mass-bins-at-other-redshifts-z-025-to-100-released-2026-12-21)).

### What was released

Code only: no emulator file was added and the inventory still has 148 entries, each with the sha256 it had. One file
copied from ptbackbone (`ptbb/velthr/zinterp.py`, identified by its sha256: `ead07bb6…` on 2026-12-21, the file of
ptbackbone's commit 38e754a; `ae11cb12…` since the copy of 2026-12-22, that commit with the fixes after the review on
top; it imports the interpolation function haloemu already had for ξ); the layer
around it is `VelocityAtRedshift` in `haloemu/properties/pt_backbone/velocity_redshift.py`. From a fresh `Registry()`:
both gravity models, two cosmologies each, *z* = 0.30, 0.40, 0.529, 0.62, 0.88, 0.95, three trained samples and
lg *n* = −5.9, −6.7, −7.378, both continuations, and the 28 trained samples: every moment about zero, m_sum, m_dif and
c20 is identical to ptbackbone's `VelAtRedshift.predict_levels` bit for bit (792 arrays; 1440 comparisons through the
four labels that hold them), and the released *z* = 0.25 emulators equal ptbackbone's *z* = 0.25 emulators on the same
inputs (192 arrays). Every answer at *z* = 0.25 and at the trained redshifts is what it was before. On 2026-12-22,
after the fixes that followed an independent review (the copy made again; copies handed back; the corrected texts
above), the comparison was made again on a reference from the fixed ptbackbone: again 1440 of 1440 comparisons
identical bit for bit, and every answer at *z* = 0.25 unchanged (356 results). Record:
`analysis/pt_velocity_redshift_interp_20261221_v1/` (`README.md`, with a section "After the review of 2026-12-22",
`commands.md`, `acceptance.json`, `acceptance_20261222.json`); tests
`haloemu/tests/test_pt_velocity_zinterp.py`.

## Mass bins at other redshifts: z = 0.25 to 1.00 (released 2026-12-21)

User, 2026-12-21: "the mass-bin labels if you need them at the new redshifts". The thirteen mass-bin labels
(`vel_massbin_m10`, `_c20`, `_c02`, `_m30`, `_m12`, `_c30`, `_c12`, `_m40`, `_m22`, `_m04`, `_c40`, `_c22`, `_c04`;
ΛCDM and fRn1) answer at any **true** redshift from 0.25 to 1.00:

```python
out = reg.predict("vel_massbin_c20", "LCDM", 0.62, theta, edges=[13.0, 13.3, 13.6, 13.9, 14.2])
out["c20"], out["m10"]            # [n_bin, n_bin, 59], as at z = 0.25
out["redshift"]                   # 0.62: the redshift asked for
out["from_redshifts"]             # the trained redshifts used: one (z within 0.002 of it) or all four
out["method"]                     # one sentence
out["validity"]["accuracy"]       # the test at these redshifts (below), not the z = 0.25 text
out["validity"]["limits"]         # densities and status codes, the step at z = 0.2558, what is refused, what was not tested
```

Nothing was trained and no file was added. It is the recipe of *z* = 0.25 (the function `convert` of
`haloemu/properties/vel_massbin.py`, not changed) on the three kinds of labels **at the redshift asked for**: the
threshold velocity labels of this page, `xi_hh_nbar_pt` and `hmf`. All three answer at any redshift from 0.25 to 1.00
on their own. This is what [`xi_hh_massbin`](pt-backbone.md#mass-bins-at-other-redshifts-z-025-to-100-since-2026-12-19)
does since 2026-12-19. The inventory still has 148 entries; the mass-bin labels have no entry at another redshift.

| redshift asked for (true redshift) | what answers |
|---|---|
| above 0.245, to 0.255 (0.245 itself is refused) | the labels as released at *z* = 0.25: every number and every text as before |
| 0.255 to 1.00 | the recipe on the three labels at that redshift. Within 0.002 of 0.5054, 0.7482, 0.9990 these are the emulators trained there; elsewhere the interpolated ones; up to 0.2558 the velocity and ξ emulators of *z* = 0.25, with the mass function of the redshift asked for |
| 0.245 and below, above 1.00 | refused (`RedshiftNotServed`, a `FileNotFoundError` and a `ValueError`) |

The numbers a label returns are exactly those of `convert` called directly with the labels loaded at that redshift
(checked on 17,908 arrays: [what was released and checked](#what-was-released-and-checked)).

### What differs from z = 0.25 for the mass bins

- **The mass function** is trained from 10^12.5 to 10^14.2 *M*⊙/*h* between the redshifts (to 10^14.7 at *z* = 0.25).
  Its continuation is switched on for a higher edge (`validity["mass_function_continuation_used"]`); a lower edge is
  refused by the mass function.
- **A given mass is a sparser sample at higher redshift.** The trained samples end near 10^14.27, 14.14 and 14.00
  *M*⊙/*h* at *z* = 0.505, 0.748 and 0.999 at the fiducial cosmology, so the highest default bins meet the continuation
  sooner. The default edges are the same at every redshift.
- **Edges beyond the trained samples** (lg *n* < −5.542) take the threshold labels' default continuation at that
  redshift: m10 and c20 from the ratio measured in the fiducial ΛCDM boxes of each trained redshift, m02 and the third
  and fourth moments from the rule of *z* = 0.25 ([above](#samples-sparser-than-the-trained-edge)). Between two trained
  redshifts each trained redshift is continued first and then interpolated, and the *z* = 0.25 end is always the rule.
  The mass-bin labels take no `continuation` keyword.
- **Only the fast theory tables.** `tables="runtime"` is refused (`ValueError`), as by the threshold labels there.
- The result has `redshift`, `from_redshifts` and `method`, and its `validity` has the record of that redshift:
  `accuracy`, `limits`, `mass_function`, `status_labels`, `redshift`, `from_redshifts`, `redshift_method`, `record`.

### Edges beyond the trained samples, and the status codes

The status codes and their limits are the same at every redshift: the rules of *z* = 0.25
([above](#mass-bins-vel_massbin)), not changed. The *z* = 0.25 checks behind them were not repeated at these
redshifts, so `validity["status_labels"]` has sentences of its own there, and this is what the codes mean:

| status | away from *z* = 0.25 |
|---|---|
| 0 | all four corners on trained samples or between them, *r* ≥ 2.12 Mpc/*h* |
| 1 | a corner from a sample sparser than the trained edge with lg *n* ≥ −6.031 (m10: *r* ≥ 2.12 Mpc/*h*), not marked `held` or `clipped` |
| 2 | a corner from a sparser sample in a cell where the threshold label marks its continued value `held` or `clipped`; for m10 also every cell below 2.12 Mpc/*h* with such a corner. NaN unless `allow_unvalidated=True` |
| 3 | *r* < 2.12 Mpc/*h*, all corners trained (m10: NaN by default; the other moments: served). Not compared with measured mass bins below 2 Mpc/*h* |
| 4 | a corner sparser than lg *n* = −6.031 (down to −7.38), not marked `held` or `clipped`: served and marked |

- **The limit −6.031 between status 1 and 4 is not the limit of a test at these redshifts.** It is the density the
  continuation was tested to at *z* = 0.25. As mass bins, bins with a continued edge were compared with measurements
  for mass edges up to 10^14.4 *M*⊙/*h*, which is lg *n* = −5.92, −6.29 and −6.76 at *z* = 0.529, 0.748 and 0.999 at
  the fiducial cosmology. So cells of status 4 were inside the test at *z* = 0.748 and 0.999, and a sparser edge was
  not tested at any redshift. Read `density_edge_coordinates`, not the status alone.
- **Status 2 hides fewer cells than at *z* = 0.25.** With the default continuation m10 and c20 follow the measured
  ratio, which sets no `held` or `clipped` mark: the cells where that ratio is held at its innermost fitted shell
  (the threshold labels' marks `ratio_held` and `measured_ratio_held`; inside 2.11 Mpc/*h* at *z* = 0.505, 1.88
  Mpc/*h* at 0.748 and 0.999) are **not** status 2. For m10 every cell below 2.12 Mpc/*h* with a continued corner is
  status 2 all the same. For c20 from *z* = 0.5054 upwards such cells are served, with status 1 or 4. The third and
  fourth moments follow the rule and keep its marks (4-72 cells per call in the calls looked at, with one to three
  continued edges). Between *z* = 0.2558 and 0.5054 the marks of the rule at the *z* = 0.25 end count too (33-44
  cells for c20 and the central forms that read m10, 3-4 for the other moments).
- The threshold labels serve sparser samples to lg *n* = −7.378; the mass-bin labels refuse an edge sparser than −7.38,
  as at *z* = 0.25. What was tested of such samples as threshold samples is in
  `validity["threshold_emulators"]`.

### Accuracy (ptbackbone's test of 2026-12-21)

Accuracy is judged and quoted only inside Ω_m 0.22-0.37, *h* 0.65-0.75, *n*_s 0.95-0.985, S_8 0.70-0.90,
log₁₀|f_R0| below −4.8. ptbackbone measured the velocity sums of mass bins in its fiducial runs
(`scripts/z_massbin_velocity_measure.py`; 18 bins of 0.1 dex over 10^12.6-14.4 *M*⊙/*h*, shells from 0.5 to 60.9
Mpc/*h*) and compared this recipe with them, from the cosmology alone, with `allow_unvalidated=True`
(`scripts/z_massbin_velocity_test.py`, record `<data_root>/massbin_z/test_velocity.json`):

| run | redshift | emulators | boxes |
|---|---|---|---|
| ΛCDM fiducial | 0.529 | interpolated between the trained redshifts | 6-55 (50) |
| ΛCDM fiducial | 0.748 | trained there | 6-55 (50) |
| ΛCDM fiducial | 0.999 | trained there | 6-53 (48) |
| F5 | 0.748 | trained there | 6-40 (35) |

In effect this is one test, because the runs share their initial conditions. Every number below is the median of
|prediction / measured − 1| in per cent over the cells of a class of bin pairs, **including the noise of the boxes**,
at 2-5 | 5-20 | 20-60 Mpc/*h*. Classes, by the density of the bins' edges at the cosmology: **low** bins are denser
than lg *n* = −4.2 at their upper edge (lg *n* = −4.2 lies at 10^13.54, 13.45 and 13.35 *M*⊙/*h* at the three
redshifts); **high** bins are sparser, with every edge inside the trained samples; **continued** pairs have a bin
with an edge beyond the trained samples.

Bins of 0.3 dex, ΛCDM:

| moment | pairs of bins | *z* = 0.529 | *z* = 0.748 | *z* = 0.999 |
|---|---|---|---|---|
| m10 | two low | 0.21 \| 0.13 \| 0.21 | 0.13 \| 0.06 \| 0.37 | 0.22 \| 0.12 \| 0.20 |
| m10 | two high | 0.58 \| 0.51 \| 0.50 | 0.34 \| 0.26 \| 0.33 | 0.49 \| 0.47 \| 0.35 |
| m10 | continued | 0.53 \| 0.40 \| 0.25 | 0.61 \| 0.47 \| 0.34 | 0.53 \| 0.44 \| 0.33 |
| c20 | two low | 1.6 \| 0.42 \| 0.06 | 0.6 \| 0.24 \| 0.14 | 1.2 \| 0.38 \| 0.13 |
| c20 | two high | 9.2 \| 1.3 \| 0.17 | 8.1 \| 0.8 \| 0.22 | 3.7 \| 0.8 \| 0.15 |
| c20 | continued | 10.5 \| 2.0 \| 0.31 | 10.0 \| 2.4 \| 0.27 | 12.6 \| 2.6 \| 0.40 |
| c02 | two low | 1.1 \| 0.56 \| 0.09 | 0.8 \| 0.35 \| 0.15 | 1.1 \| 0.20 \| 0.15 |
| c02 | two high | 5.5 \| 1.4 \| 0.27 | 2.0 \| 0.5 \| 0.23 | 1.5 \| 0.4 \| 0.11 |
| c02 | continued | 6.3 \| 1.0 \| 0.36 | 3.5 \| 1.1 \| 0.27 | 5.6 \| 1.7 \| 0.40 |

The third and fourth moments about zero (m30, m12, m40, m22, m04; the range over the five moments and the three
redshifts): two low bins 0.8-3.0 | 0.3-1.1 | 0.07-0.53; two high bins 1.5-5.5 | 0.9-3.5 | 0.3-0.8; continued
2.1-12.4 | 1.2-7.0 | 0.5-1.2. The central forms
c30, c12 and c40 of high-mass bins below 5 Mpc/*h* are off by tens of per cent, as at *z* = 0.25: they are small
differences of the moments about zero. Read m30, m12, m40, m22 and m04.

Bins of 0.1 dex, ΛCDM (the range over the three redshifts):

| moment | two low bins | two high bins | continued |
|---|---|---|---|
| m10 | 0.4-0.5 \| 0.2-0.3 \| 0.3-0.4 | 1.0-1.3 \| 1.0-1.1 \| 0.7-0.8 | 1.0-1.3 \| 0.8-1.1 \| 0.7-0.8 |
| c20 | 3.0-3.4 \| 0.6-0.7 \| 0.1-0.2 | 29-49 \| 4.6-6.8 \| 0.6 | 20-23 \| 3.5-5.4 \| 0.7-0.9 |
| c02 | 1.8-1.9 \| 0.6-1.0 \| 0.1-0.2 | 8.7-12.5 \| 2.3-3.7 \| 0.5-0.6 | 6.8-10.2 \| 2.4-4.3 \| 0.6-1.0 |

A bin of 0.1 dex holds a small part of its thresholds' pairs, so the differencing enlarges the emulators' errors
(`enlargement`); c20 of two narrow high-mass bins inside 5 Mpc/*h* is not usable cell by cell.

F5 at *z* = 0.748, bins of 0.3 dex:

| moment | two low bins | two high bins | continued |
|---|---|---|---|
| m10 | 0.38 \| 0.41 \| 1.20 | 0.45 \| 0.51 \| 0.49 | 0.43 \| 0.62 \| 0.47 |
| c20 | 2.6 \| 0.56 \| 0.33 | 52 \| 7.2 \| 0.44 | 23 \| 5.4 \| 0.8 |
| c02 | 2.1 \| 1.1 \| 0.5 | 7.9 \| 0.9 \| 0.4 | 6.3 \| 1.8 \| 0.5 |

**Reading.** For ΛCDM the mass bins at these redshifts, the interpolated one included, are about as good as the
*z* = 0.25 statement of these labels. F5 at *z* = 0.748 is worse in two places: c20 of high-mass bins inside
20 Mpc/*h* (the F5 c20 emulator of sparse samples at that redshift) and m10 of low-mass bins at 20-60 Mpc/*h* (the F5
m10 emulator is 1.2 per cent small in size there). Both are weak points of the threshold emulators, not of the
conversion.

**Not tested:** F6; F5 at any other redshift; separations beyond 60.9 Mpc/*h* and below 2 Mpc/*h*; mass edges above
10^14.4 *M*⊙/*h*; other cosmologies (the mass function at the fiducial cosmology is built from the same run, so the
mass-to-density step is not tested independently); the conversion alone on measured threshold samples at these
redshifts (it is tested through galaxy samples in `analysis/hod_velocity_ptemu_redshift_20261221_v1/`).

The numbers are those of ptbackbone's record; `analysis/vel_massbin_redshift_20261221_v1/quoted_numbers.txt` prints
them again from it, class by class.

### Limits of the mass bins at these redshifts

- **A step at *z* = 0.2558 for bins with an edge beyond the trained samples.** The threshold velocity labels step
  there, where their interpolation takes over from the emulators of *z* = 0.25
  ([above](#known-limits_1)): up to 0.2558 c20 of a sparser sample follows the ratio measured at *z* = 0.25, from
  there on the *z* = 0.25 end of the interpolation is the rule. A mass bin with such an edge carries this step.
  Measured for bins of 0.3 dex from 10^12.7 to 10^14.5 *M*⊙/*h* at one cosmology per gravity model, at 5-60 Mpc/*h*
  (the labels asked at *z* = 0.2557 and 0.2559; `step_massbin_<gravity>.json` of the record): c20 of the bin pairs
  with such an edge steps by 0.3-0.5 per cent in the median and by up to 36-40 per cent in single cells; the other
  moments by 0.01-0.11 per cent (single cells up to 1.2). Bins inside the trained samples step by 0.007-0.15 per cent
  (median over the cells, by moment; single cells up to 0.7). The step of a threshold pair with a sparser sample is
  larger (4.6 and 6.4 per cent in c20 for ΛCDM and fRn1). A likely reason for the smaller median here, not checked: the sums of the continued
  sample are a small part of the sums of such a bin (in this test the continued edge is the upper edge of the top
  bin only).
- **A second, smaller step at *z* = 0.255**, where the registry stops answering with the labels released at
  *z* = 0.25. From there on the mass function is that of the redshift asked for (trained to 10^14.2 *M*⊙/*h* and
  continued above; the one released at *z* = 0.25 is trained to 10^14.7), so the densities of the mass edges change
  slightly. Measured in the same way (*z* = 0.2549 and 0.2551): 0.002-0.07 per cent in the median for every moment,
  at most 0.4 per cent in a cell.
- Between two trained redshifts a threshold cell is empty where it is inside the minimum pair separation at either
  neighbouring trained redshift; such a corner counts as zero pairs, as at *z* = 0.25.
- All four trained redshifts enter every interpolated answer of the threshold labels, so the corner that their
  *z* = 1.00 emulators refuse (Ω_m above about 0.31 with S_8 within 0.02 of the lower edge 0.65, outside the limits
  accuracy is quoted in) is refused at every interpolated redshift too. This is the threshold labels' limit; it was
  not tried for the mass bins.
- Samples sparser than the trained edge between *z* = 0.25 and 0.505: the default mixes the rule (the *z* = 0.25 end)
  with the measured ratio (the 0.5054 end); not tested, neither for threshold samples nor for mass bins.
- The limits of the threshold labels at these redshifts hold here too
  ([trained redshifts](#known-limits), [between them](#known-limits_1)); `validity["threshold_emulators"]` carries
  their records.
- What the list "Not tested" above names.

### Refusals

| request | error |
|---|---|
| a redshift below 0.245 or above 1.00 | `RedshiftNotServed` (a `FileNotFoundError` and a `ValueError`): "vel_massbin_m10 is served from z = 0.25 to 1.0 (true redshift)" |
| `tables="runtime"` away from 0.25 | `ValueError` (only the fast theory tables there) |
| `return_var=True` | `NotImplementedError` |
| `continuation=` or any other keyword of the threshold labels | `TypeError` (the default continuation is used) |
| a lowest edge below 10^12.5 *M*⊙/*h* away from 0.25 | `ValueError` from the mass function |
| a lowest edge denser than the densest trained sample; an edge sparser than lg *n* = −7.38 | `ValueError` |
| a cosmology outside the training design, or one the fast tables of a trained redshift in use do not cover | `RangeError` (a `ValueError`) |
| a registry without the emulators of the other redshifts | `FileNotFoundError` that names the missing emulator of `vel_nbar_pt_…`, as before |

The `_mixed37` labels stay at *z* = 0.25.

### What was released and checked

Code only: no emulator file and no entry was added; the inventory has 148 entries, each with the sha256 it had.
`haloemu/registry.py` lets the thirteen labels read the three kinds of labels at another redshift
(`VEL_RECIPES_AT_REDSHIFT`); `haloemu/properties/vel_massbin.py` adds the record of that redshift to the result
(`for_redshift`, `ACCURACY_REDSHIFT`, `LIMITS_REDSHIFT`, `STATUS_LABELS_REDSHIFT`). The recipe `convert` is not
changed. Checked from a fresh `Registry()`:

- away from *z* = 0.25 the labels return the arrays of `convert` called directly with the labels loaded at that
  redshift, made before any edit. Both gravity models, two cosmologies each inside the limits above, *z* = 0.2557,
  0.30, 0.45, 0.5054, 0.62, 0.7482, 0.88 and 0.9990, three sets of mass edges (the default; 0.3 dex up to 10^14.5;
  uneven up to 10^14.45: the last two with edges beyond the trained samples), the 13 labels, `allow_unvalidated`
  False and True: 962 calls, 17,908 arrays, all identical. 26 more calls, with an edge sparser than lg *n* = −7.38,
  are refused with the same sentence on both sides;
- at *z* = 0.25 every array (8,712) and every text of 468 calls is identical to before: both gravity models, two
  cosmologies, the same three sets of edges, the 13 labels, `allow_unvalidated` False and True, *z* = 0.25 and
  0.246, 0.2538, 0.2549 inside the registry's tolerance;
- `Registry().check()` finds no problem (112 trained entries); the existing tests of the mass-bin labels pass with
  the counts they had. One older test fails because of this change and was left as it is
  (`test_hmf_redshift.py::test_products_of_z025_still_refuse_other_redshifts` asserts that `vel_massbin_m10` is
  refused at *z* = 0.5); the record has a prepared edit.

Record: `analysis/vel_massbin_redshift_20261221_v1/` (`README.md`, `commands.md`, `acceptance.json`); tests
`haloemu/tests/test_vel_massbin_redshift.py`.

## One-sided velocities (added 2026-12-22)

The velocity of each member of a pair towards its partner, `w[i, j] = -m10[i, j] × share[i, j]` with the `m10` of this
page and an emulated share, is the label `vel_nbar_pt_onesided` (ΛCDM and *f(R)*, *z* = 0.25 only): see
[One-sided velocities of halo pairs](onesided-velocity.md). `vel_nbar_pt_m10` itself is unchanged.
