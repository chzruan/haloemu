"""One-sided velocities of halo pairs at z = 0.25: the velocity of EACH member of a pair towards its partner
(``vel_nbar_pt_onesided``), as the released mean pairwise velocity times an emulated share (``vel_nbar_pt_onesided_share``).

USER 2026-12-22 ("product form is fine; put it into haloemu on a branch"). Record: ``analysis/onesided_velocity_emulator_20261222_v1/``.

For two density-threshold samples i and j and a pair at separation r, with rhat pointing from the member of sample i to its
partner in sample j (the definitions of ``halocat.onesided_velocity``):

    w[i, j, r] = < v_i . rhat >                    km/s, positive when the member of sample i moves towards its partner
    w[i, j] + w[j, i] = -m10[i, j]                 m10 the mean pairwise velocity of ``vel_nbar_pt_m10`` (negative for infall)
    share[i, j] = w[i, j] / (w[i, j] + w[j, i])    the part of the pair's infall carried by the member of sample i
    w[i, j] = -m10[i, j] * share[i, j],   share[i, j] + share[j, i] = 1,   share[i, i] = 1/2

The kSZ halo model weights each member's velocity by its own optical depth, so it needs the two terms apart. Only the share is
emulated; the two one-sided velocities add up to minus the released m10 exactly. In linear theory share[i, j] tends to
b_j / (b_i + b_j): each member falls towards its partner in proportion to the partner's bias.

The share emulator (``OnesidedShareEmulator``): trained in the record's folder (``onesided_share.py``) on halocat's one-sided
product of the 68 training cosmologies (models 1-64 and 69-72, five boxes added first; LCDM and fRn1) for the 528 pairs of
halocat's 33 nested samples (the N most massive haloes of a box; lg n = -6.031 to -2.905) on the 59 shells of grid59, with the
fitting tool of the PT emulators (:mod:`.smallscale_emulator`, unchanged): principal components of share / error over the
cosmologies, each coefficient a linear mean in the parameters plus a Gaussian process (LCDM: 4 components; fRn1: the LCDM
emulator plus an emulator of the difference between the f(R) and the LCDM run of the same model number, divided by
|f_R0|^0.5, 3 components). The trained file is stored inside the emulator object, byte for byte.

Conventions here are haloemu's: samples ordered DENSEST first under ``lg_nbar`` (halocat's order is the reverse), by default
the 28 samples of ``vel_nbar_pt_m10``; ``lg_nbar=[...]`` selects any of the 33 trained samples (the five sparser ones:
lg n = -5.640, -5.737, -5.835, -5.933, -6.031). A density that is not one of the 33 raises: the share is not interpolated in
density.

Cells without a trained value (since the review of 2026-12-22; ``fill=True``, the default)
------------------------------------------------------------------------------------------
A cell (two samples, one shell) of two RARE samples holds too few pairs in a five-box training run and is not emulated
(the innermost shells: up to 4.5 Mpc/h for two neighbouring sparse samples, 17.7 Mpc/h for the two rarest). The same cells
with a DENSE partner are emulated. Such a cell is built from cells with a dense partner K at the SAME shell (the mean over
halocat's levels 22-30, lg n = -3.88 to -3.10; no fitted number; :func:`fill_by_rules`):

    share   odds[i, j] = odds[i, K] / odds[j, K],   odds = share / (1 - share)          (exact in linear theory: b_j / b_i)
    par     var[i, j] = var[i, K] + var[K, j] - var[K, K] for the variance var = par - w^2, then par = var + w[i, j]^2
            (the member's own dispersion plus the rise caused by the partner; w of the pair itself)
    perp    perp[i, j] = perp[i, K] + (share[i, j] / share[K, j])^2 (perp[K, j] - perp[K, K])
            (the rise caused by the partner, taken by the member in proportion to the square of its share)

Tested on the measured pairs of the LCDM fiducial run (boxes 6-100; record analysis/onesided_highmass_20261222_v1/
rule_tests.py): in the cells not emulated the rules are within 0.003-0.007 (share), 1.2-2.4 per cent (par) and 3.7-3.9 per
cent (perp) of the measurement, the size of its own noise. Until the review these cells were filled, on request, with the
value of the pair's nearest emulated shell (``hold=True``), which was 9-22 per cent off in par and gave impossible values in
mass bins. ``filled`` marks the cells; ``fill=False`` leaves them NaN. A cell stays NaN where the rule's own ingredients are
missing (inside about 1-2 Mpc/h).
"""
from __future__ import annotations

import hashlib
import io
import json
import warnings

import numpy as np

from haloemu.core.artifact import ArtifactIO
from haloemu.core.theta import as_vector

from . import onesided_continuation_table_v1 as CT
from .smallscale_emulator import load_emulator
from .thrbias import THETA_KEYS as _THETA_KEYS
from .thrbias import RangeError

REDSHIFT = 0.25
REDSHIFT_TRUE = 0.2538
GRAVITIES = ("LCDM", "fRn1")
THETA_KEYS = {g: tuple(k) for g, k in _THETA_KEYS.items()}
VERSION = "onesided-share-v2"
SHARE_LABEL = "vel_nbar_pt_onesided_share"
LABEL = "vel_nbar_pt_onesided"
M10_LABEL = "vel_nbar_pt_m10"
RECORD = "analysis/onesided_velocity_emulator_20261222_v1"
#: a requested density within this many dex of a trained sample is that sample (the tolerance of the velocity labels)
LEVEL_SNAP_DEX = 3e-3
#: the samples served by default: halocat's levels 32 ... 5, the 28 of vel_nbar_pt_m10 (densest first)
N_LEVELS, DEFAULT_LEVELS = 33, tuple(range(32, 4, -1))
#: sha256 of the trained files (the record's data/onesided_share_<gravity>_v2.npz; v2: the seed offset from 10 Mpc/h, after
#: the review of 2026-12-22; v1, from 5 Mpc/h: ef61724c... and 611e0f2a..., kept in the record)
TRAINED_SHA256 = {"LCDM": "7884299fbf052f5bb71bdbcd026ed4a27347c68dd0f36b13fc1a4ef21822e54e",
                  "fRn1": "553c81298e4e4c1b0f4223f785380cad39aa518b7e4b683e0f8fcfcde66297a2"}
TRAINED_FILE = {g: f"{RECORD}/data/onesided_share_{g}_v2.npz" for g in GRAVITIES}
#: halocat's levels of the dense partners through which cells without a trained value are built (lg n = -3.88 ... -3.10)
REFERENCE_LEVELS = tuple(range(22, 31))
#: samples sparser than the sparsest trained one (lg n = -6.031) are served by the measured continuation down to this density,
#: the limit of vel_nbar_pt_m10's own continuation
LGN_EDGE = float(CT.LG_NBAR_EDGE)
LGN_CONTINUED_MIN = -7.38
CONTINUATION = (
    "samples sparser than the sparsest trained one (lg n < -6.031, haloes above about 10^14.6 Msun/h at the fiducial cosmology) down "
    "to lg n = -7.38 (about 10^15.0): a continuation measured in the 95 LCDM fiducial boxes (the form of the halo correlation "
    "function's continuation, USER DECISION 2026-12-07; USER 2026-12-22: 'work on the high-mass extrapolation'). For each of the "
    "five quantities of ONE sample with a dense partner (the odds of its share; the variance along the pair and perp of its member; "
    "the same two of a dense member with a partner in it): X(sample; r) = X(edge; r) exp[c1(r) D + c2(r) D^2], D = lg n_edge - lg "
    "n_sample, c1 and c2 per shell fitted on the samples of the 31 to 500 most massive haloes of a box (590 numbers; no term in the "
    "cosmology; in the shells inside 2.51 Mpc/h the coefficients of the shell 2.51-2.81 Mpc/h). Every pair then follows from the rule for cells "
    "without a trained value. w is this share times vel_nbar_pt_m10's own continuation. Record: "
    "analysis/onesided_highmass_20261222_v1")
CONTINUATION_LIMITS = (
    "fitted in the LCDM fiducial run; tested at the three fiducial cosmologies (LCDM, F5, F6: the same split of the most massive "
    "haloes measured in F5 and F6 by Slurm job 12634204, boxes 6-100) and at NO other cosmology (for the halo correlation function "
    "the same kind of ratio fell with rising Omega_m). The F5 and F6 boxes are the same realisations as the LCDM boxes of the fit, "
    "and the LCDM test is on the boxes of the fit: these tests see the dependence on gravity, NOT the noise of the fit",
    "the noise of the 590 fitted numbers (the fit repeated without one group of five boxes in turn), the same at every cosmology "
    "and in every bin above the trained edge, NOT contained in the numbers below: for the rarest samples served (lg n = -7.24 to "
    "-7.38) the odds of the share 3 per cent at 5-20 Mpc/h, 2 at 20-60, 4 beyond 60, 8-10 below 5; the variance along the pair and "
    "perp of the sample's own member 1.3-2.2 per cent from 5 Mpc/h (2.4-4.4 below); those of a dense member with a partner in it "
    "0.3-1.9; about a third of these for a sample just beyond the edge (lg n = -6.33)",
    "the measured ratio itself, without any emulator: in F6 equal to LCDM's to 0.1-0.5 per cent from 5 Mpc/h; in F5 within 0.1-1.3 "
    "per cent of the table (median over the tested samples), and up to 3 per cent for the rarest tested sample (its own dispersion "
    "grows 0.5-1.1 per cent less with rarity in F5 than in LCDM)",
    "w = -m10 x share, and the larger part of its error beyond the edge is vel_nbar_pt_m10's own continuation, not the share: the "
    "pair's m10 of a continued sample with a dense partner is 3-4 per cent LOW in LCDM, 5-6 in F5 and 0-4 in F6 at 5-60 Mpc/h (with "
    "a sparse partner 3-5, 5-7, 2-4), and 1-2 per cent HIGH beyond 60 Mpc/h; the share's part is the same in the three runs (1-2 "
    "per cent for a continued member with a dense partner, 0.2-0.4 for a dense member with a continued partner)",
    "INSIDE 3.5 Mpc/h (NaN by default since 2026-12-23, marked continued_small_r; these are the numbers allow_unvalidated=True "
    "returns) w and par of a lighter halo next to a continued sample are too HIGH, in all three runs (signed medians): w +42 "
    "to +44 and par +39 to +66 per cent in the shell 2.23-2.51 Mpc/h, the innermost with values (there the coefficients are those "
    "of the next shell); w +22 to +30, par +20 to +34 at 2.51-2.81; w +10 to +18, par +11 to +20 at 2.81-3.15; w +4 to +10, par +6 "
    "to +17 at 3.15-3.54. Nearly all of it is vel_nbar_pt_m10's own continuation (its part: +41 to +44, +22 to +30, +9 to +17, +3 "
    "to +10). perp of a sparse member with a continued partner is +14 to +36 there. The next shell, 3.54-3.97 Mpc/h, is served: w "
    "-2 to +6 and par -8 to +10 per cent there, perp of a sparse member with a continued partner +16 to +21",
    "as served, against the measured pairs (median from 5 to 60 Mpc/h; LCDM / F5 / F6), pooled over the samples of the 62 to 500 "
    "most massive haloes: w of a continued sample's member with a dense partner 2-3 / 4-6 / 2 per cent; w of a light halo towards a "
    "continued sample 3-4 / 6 / 1-4 per cent, LOW; par of a continued member 0.5-1 per cent in all three; par of a dense member "
    "with a continued partner 2-2.5 / 3-6 / 1.5-2 (it holds w squared); perp 0.2-1.8 per cent with a dense sample in all three, "
    "but 8-19 per cent HIGH below 20 Mpc/h for a sparse or rarest member with a continued partner; with a sparse or rarer trained "
    "partner w is 3-9 per cent; below 5 Mpc/h the other classes are 1-13 per cent (median) with 95th percentiles up to 50. The "
    "errors grow with rarity: for the 62 most massive alone, w of a light halo towards it is 4 / 7-8 / 0-5 per cent low and the par "
    "of that light halo 3-4 / 4-10 / 1-2 per cent off",
    "TWO continued samples, or a continued sample with itself, are the worst class: w 7-13 per cent (median; 6-12 LOW; 95th "
    "percentiles 15-32) at 5-60 Mpc/h in all three runs, par 5-12, perp 2-8 (HIGH at 5-20 Mpc/h)",
    "tested as served to lg n = -7.24 (the 62 most massive of a box); between that and -7.38 the table is inside the range of its "
    "fit, but nothing is tested as served",
    "at the trained edge the continued values do not join the trained ones exactly (they are built by the rule, the trained ones "
    "are not): the step at 5-20 Mpc/h is 0.2-1.3 per cent (median) with a dense partner and 1-3 with a sparse one; with a sparse "
    "partner one cell in twenty steps by 4-7 per cent in w, 9-11 in par and 4-12 in perp, single cells by up to 17",
    "nothing sparser than lg n = -7.38 is served; that density is 10^15.0 Msun/h at the fiducial cosmology but 10^14.74 to 10^15.22 "
    "inside the limits set from observations (lg n = -6.031: 10^14.38 to 10^14.75)",
)

#: a pair with a continued sample is not served by default in the shells centred inside this separation [Mpc/h]
R_CONTINUED_MIN = 3.5
CONTINUED_SMALL_R = (
    "USER 2026-12-23 ('blank inside 3.5 Mpc/h'): in the shells centred inside 3.5 Mpc/h (the last one is 3.15-3.54 Mpc/h) w, par "
    "and perp of every pair with a sample sparser than lg n = -6.031, and of every mass-bin cell built with such a sample, are NaN "
    "by default and marked continued_small_r; allow_unvalidated=True returns the numbers, which are 4-66 per cent too HIGH there "
    "(the continuation's limits; threshold samples). They are NaN and not zero: a zero is a velocity, and in a sum over mass bins "
    "it would keep these pairs in the pair weights while giving them no velocity. FOR A SUM OVER MASS BINS (the kSZ halo model) ASK "
    "FOR THE NUMBERS: measured on 16 mass bins of the LCDM, F5 and F6 fiducial runs at 2.23-3.54 Mpc/h (blank_sum_test.py of "
    "analysis/onesided_highmass_20261222_v1), the sum over all bin pairs with the numbers is within 2.3 per cent (w) and 3.2 per cent "
    "(par) of the sum of the measured pairs for member weights M^0 to M^1.5 and partner weights M^0 or M^1, because the errors "
    "of the threshold samples largely cancel in it; with the marked cells left out of velocities and pair weights it is 1-22 (w) and "
    "0-26 (par) per cent LOW, with zeros 1-27 and 1-31 per cent LOW (the more, the more weight the massive haloes carry). The "
    "share is returned as before")


def continued_small_r(continued, r) -> np.ndarray:
    """[n, n, n_r] bool: the pairs with a continued sample (member or partner) in the shells centred inside ``R_CONTINUED_MIN``."""
    c = np.asarray(continued, bool)
    return (c[:, None] | c[None, :])[:, :, None] & (np.asarray(r, float) < R_CONTINUED_MIN)[None, None, :]


DEFINITION = ("w[i, j, r] = < v_i . rhat >, rhat from the member of sample i to its partner in sample j: the mean velocity of the "
              "member of sample i towards its partner [km/s, positive for infall]; w[i, j] + w[j, i] = -m10[i, j]")
SHARE_DEFINITION = ("share[i, j, r] = w[i, j] / (w[i, j] + w[j, i]): the part of the pair's infall carried by the member of sample "
                    "i; share[i, j] + share[j, i] = 1, share[i, i] = 1/2")
METHOD = ("the share of the 528 pairs of halocat's 33 nested samples on the 59 grid59 shells: principal components of share / error "
          "over the training cosmologies, each coefficient a linear mean in the parameters plus a Gaussian process (LCDM 4 "
          "components; fRn1 = the LCDM emulator at theta[:4] + an emulator of the difference between the f(R) and the LCDM run of the "
          "same model number divided by |f_R0|^0.5, 3 components); the fitting tool of the PT emulators, unchanged")
TRAINING = ("halocat's one-sided product at z = 0.25 (halocat.onesided_velocity, halocat commit b15942f): models 1-64 and 69-72 "
            "(68 cosmologies per gravity, never 65-68), the five boxes added first; a cell of a run is used with >= 100 pairs; a "
            "sample counts for a run only if all five boxes have it (model 1 lacks the two densest)")
SEED_TREATMENT = ("data side: the offset of the LCDM fiducial run, share(boxes 6-100) - share(boxes 1-5), added to every training "
                  "run of both gravities in the shells starting at 10 Mpc/h or beyond; nothing below 10 Mpc/h (USER 2026-12-22, after "
                  "the review: from 5 Mpc/h it made every pair with a sparse sample 1.25-2.6 times worse at 5-10 Mpc/h). No correction "
                  "at prediction time; seed_debias is inert. Compare with fiducial boxes 6-100, never 1-5")
CELLS = ("a cell (pair, shell) is emulated where every training run of both gravities that has the two samples holds >= 100 pairs "
         "in its five boxes: 25,924 of the 31,152 cells of the 33 samples (19,467 of 22,302 for the 28 default samples). The others "
         "are the innermost shells of two rare samples (up to 4.5 Mpc/h for two neighbouring sparse samples, 17.7 Mpc/h for the two "
         "rarest), every shell inside about 1-2 Mpc/h, and two single shells at 3.2 and 5.6 Mpc/h")
FILL = ("fill=True (the default): a cell without a trained value is built from the cells of each of its two samples with a dense "
        "partner at the same shell (module text: the odds of the share divide; the variance along the pair adds; the transverse "
        "rise scales with the square of the share); no fitted number; 'filled' marks the cells; where the ingredients are missing "
        "(inside about 1-2 Mpc/h) the cell stays NaN. fill=False leaves every cell without a trained value NaN")
#: how to read the measured accuracy. The numbers themselves are the tables the release stores with each emulator
#: (``meta["accuracy_tables"]``, from the record's data/served_accuracy.json) and returns under validity["accuracy"]["tables"]
ACCURACY = {
    "how_to_read": (
        "tables[run][quantity][class][range in Mpc/h] = {median, p95, noise, signed, cells}: the median and the 95th percentile of "
        "|emulated / measured - 1| in per cent over the cells of the class, the median noise of the measurement, the median signed "
        "offset; measured = the LCDM, F5 and F6 fiducial runs, boxes 6-100, as served (with the rule for cells without a trained "
        "value). Classes by the member's and the partner's sample: dense = lg n >= -4.1, sparse = -5.54 to -4.2, rarest = the five "
        "samples below -5.54; 'cells built by the rule' are counted apart too. Single cells are worse than the median: read p95"),
    "summary": (
        "w (LCDM; F5 and F6 within a factor 1.5), median / 95th percentile in per cent at 2.1-5, 5-20, 20-60 Mpc/h: dense member "
        "with dense partner 0.1 / 0.6, 0.1 / 0.3, 0.1 / 0.3; sparse member with dense partner 1.0 / 5.6, 0.4 / 1.9, 0.2 / 0.8; "
        "rarest member with dense partner 4.1 / 10.4, 1.3 / 4.5, 0.9 / 3.1; two sparse samples 0.8 / 3.4, 0.7 / 3.1, 0.4 / 1.5. "
        "For the sparsest trained samples with a dense partner at 2.2-3.2 Mpc/h w of the massive member is 9-12 per cent low in "
        "all three runs (its share is small there, 0.05-0.1). Cells built by the rule (28 default samples): w 1.5 / 3.7 at 2.1-5 "
        "Mpc/h, 3.8 / 14.4 below 2.1"),
    "not_independent": (
        "the LCDM fiducial boxes 6-100 make the seed correction, and boxes 6-100 of F5 and F6 are the same realisations as the LCDM "
        "ones: the noise of that correction cancels in all three comparisons. F5 and F6 test the f(R) part and the emulation, not "
        "the seed correction. For the share the hidden part is small (errors grow by 7-30 per cent against other boxes in a split "
        "test of the review)"),
    "left_out_cosmologies": (
        "each training model number inside the limits set from observations left out in turn and the emulator refitted (8 LCDM "
        "runs: models 2, 4, 20, 36, 39, 50, 53, 70; 6 f(R) runs: 2, 4, 20, 36, 39, 53): a test of the interpolation in cosmology "
        "only, because the left-out run shares its seeds with the runs that stay. Numbers: tables['left_out']. Few runs: uncertain"),
    "judged_inside": "Omega_m 0.22-0.37, h 0.65-0.75, n_s 0.95-0.985, S_8 0.70-0.90, log10|f_R0| < -4.8 (USER 2026-12-17)",
    "review": "three independent reviewers on 2026-12-22 (analysis/onesided_velocity_review_20261222_v1): sound after fixes; the fixes "
              "are in this version (seed corrections from 10 Mpc/h, the rule for cells without a trained value, the percentiles)",
    "record": f"{RECORD}/README.md",
}
LIMITS = (
    "z = 0.25 only (true redshift 0.2538): no one-sided velocities are measured at another redshift",
    CELLS,
    "cells built by the rule (marked 'filled'): tested on the measured pairs of the LCDM fiducial run only; as served they are within "
    "1.5-4 per cent (median) in w from 2.1 Mpc/h and worse below; below about 1-2 Mpc/h most cells have no value at all",
    "w of the more massive member is small at small separations (its share is 0.05-0.15): its relative error is large there (95th "
    "percentile 5-10 per cent at 2.1-5 Mpc/h for a sparse or rarest member), its absolute error a few km/s",
    "the five rarest samples (lg n < -5.542): the share is trained there, but the m10 it multiplies is the released continuation "
    "beyond the trained edge, tested to lg n = -6.031 only; errors 1-6 per cent (median), up to 13 at the 95th percentile",
    "the emulated share is not smooth in r for sparse pairs: from 10 Mpc/h it carries the noise of the LCDM fiducial boxes 1-5 and "
    "6-100 (through the seed offset), below 10 Mpc/h the noise of the five shared boxes of the training runs (about one five-box "
    "noise, the same at every cosmology); nothing was smoothed",
    "f(R): at fixed number density the change of the share is not monotonic in the field strength (negative for weak fields, "
    "positive near log10|f_R0| = -5.9 to -5.3, negative for strong fields, up to +-0.01); F5 lies on the turn",
    "accuracy across cosmologies rests on 8 (LCDM) and 6 (f(R)) left-out runs inside the limits set from observations; outside "
    "them nothing was judged",
    "below 0.95 Mpc/h and inside the minimum pair separation nothing was tested",
    "w is NaN wherever vel_nbar_pt_m10 is (its own empty cells and the cells inside the minimum pair separation of the requested "
    "cosmology)",
)


def _plain(meta: dict) -> dict:
    """The metadata as plain JSON values with no shared objects, so that the stored file depends on the content alone (a pickle
    records which strings are one object, and that changes when this module's text does)."""
    return json.loads(json.dumps(meta))


def _levels_of(lg_all: np.ndarray, lg_nbar, *, extrapolate=None) -> np.ndarray:
    """halocat's level (0 = the sparsest of the 33) of each requested lg n, or -1 for a density sparser than the sparsest
    trained sample, which is served by the measured continuation down to LGN_CONTINUED_MIN (``extrapolate=False`` refuses it).
    A density inside the trained range that is not a trained sample raises: nothing is interpolated in density there."""
    want = np.atleast_1d(np.asarray(lg_nbar, dtype=float))
    if want.ndim != 1 or want.size == 0:
        raise ValueError("lg_nbar must be a non-empty list of densities")
    if not np.all(np.isfinite(want)):
        raise ValueError(f"lg_nbar must be finite numbers, got {want.tolist()}")
    d = np.abs(want[:, None] - lg_all[None, :])
    lev = np.argmin(d, axis=1)
    off = d[np.arange(want.size), lev] >= LEVEL_SNAP_DEX
    beyond = off & (want < lg_all.min())
    if (off & ~beyond).any():
        raise ValueError(f"lg n = {want[off & ~beyond].tolist()}: the one-sided labels are trained on halocat's 33 samples only (lg n = "
                         f"{np.round(lg_all[::-1], 3).tolist()}) and are not interpolated in density; sparser samples are served "
                         f"down to lg n = {LGN_CONTINUED_MIN}")
    if beyond.any():
        if extrapolate is False:
            raise ValueError(f"lg n = {want[beyond].tolist()} is sparser than the sparsest trained sample ({lg_all.min():.3f}) and "
                             "extrapolate=False")
        if np.any(want[beyond] < LGN_CONTINUED_MIN - LEVEL_SNAP_DEX):
            raise ValueError(f"lg n = {want[beyond & (want < LGN_CONTINUED_MIN - LEVEL_SNAP_DEX)].tolist()} is sparser than the sparsest "
                             f"density the one-sided labels serve ({LGN_CONTINUED_MIN})")
    return np.where(beyond, -1, lev)


# ---------------------------------------------------------------------------------------------- cells without a trained value
def _mean(x, axis):
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(x, axis=axis)


def fill_share(share: np.ndarray, ref=REFERENCE_LEVELS):
    """The share [n, n, r] ([member, partner], any sample order) with its NaN cells built through the dense partners ``ref``
    (indices along both axes): odds[i, j] = odds[i, K] / odds[j, K], odds = share / (1 - share), the geometric mean over K.
    Returns ``(share, filled)``; a cell stays NaN where a sample has no usable cell with any dense partner at that shell."""
    share = np.asarray(share, float)
    ref = np.asarray(ref, int)
    with np.errstate(invalid="ignore", divide="ignore"):
        odds = share / (1.0 - share)
        log_odds = np.where(np.isfinite(odds) & (odds > 0), np.log(np.where(odds > 0, odds, 1.0)), np.nan)
        to_ref = _mean(log_odds[:, ref, :], axis=1)                         # ln odds[i, K]: [i, r]
        rule = 1.0 / (1.0 + np.exp(to_ref[None, :, :] - to_ref[:, None, :]))   # odds / (1 + odds), odds = exp(to_ref[i] - to_ref[j])
    empty = ~np.isfinite(share)
    out = np.where(empty, rule, share)
    return out, empty & np.isfinite(out)


def fill_second(par: np.ndarray, perp: np.ndarray, share: np.ndarray, w: np.ndarray, ref=REFERENCE_LEVELS):
    """par and perp [n, n, r] ([member, partner]) with their NaN cells built through the dense partners ``ref``:
    var[i, j] = var[i, K] + var[K, j] - var[K, K] for var = par - w^2, par = var + w[i, j]^2;
    perp[i, j] = perp[i, K] + (share[i, j] / share[K, j])^2 (perp[K, j] - perp[K, K]). ``share`` and ``w`` are those of the
    same cells (the share already filled). Returns ``(par, perp, filled)``."""
    par, perp, share, w = (np.asarray(a, float) for a in (par, perp, share, w))
    ref = np.asarray(ref, int)
    kk = np.ix_(ref, ref)
    var = par - w ** 2
    var_rule = _mean(var[:, ref, :], axis=1)[:, None, :] + _mean(var[ref, :, :], axis=0)[None, :, :] - _mean(var[kk], axis=(0, 1))[None, None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = (share / _mean(share[ref, :, :], axis=0)[None, :, :]) ** 2
    perp_rule = _mean(perp[:, ref, :], axis=1)[:, None, :] + scale * (_mean(perp[ref, :, :], axis=0) - _mean(perp[kk], axis=(0, 1))[None, :])[None, :, :]
    empty = ~np.isfinite(par)
    par_out = np.where(empty, var_rule + w ** 2, par)
    perp_out = np.where(empty, perp_rule, perp)
    return par_out, perp_out, empty & np.isfinite(par_out) & np.isfinite(perp_out)


# ---------------------------------------------------------------------------------------------- samples beyond the trained edge
def _ratio(name: str, delta: np.ndarray) -> np.ndarray:
    """exp[c1(r) D + c2(r) D^2] of one quantity: [len(delta), n_r]."""
    c = getattr(CT, "C_" + name.upper())
    d = np.asarray(delta, float)[:, None]
    return np.exp(c[0][None, :] * d + c[1][None, :] * d * d)


def log_odds_to_reference(share: np.ndarray, ref=REFERENCE_LEVELS) -> np.ndarray:
    """ln odds of each sample's share with the dense partners ``ref`` (the mean over them): [n, r]."""
    with np.errstate(invalid="ignore", divide="ignore"):
        odds = share / (1.0 - share)
        log_odds = np.where(np.isfinite(odds) & (odds > 0), np.log(np.where(odds > 0, odds, 1.0)), np.nan)
    return _mean(log_odds[:, np.asarray(ref, int), :], axis=1)


def extend_share(share33: np.ndarray, delta) -> np.ndarray:
    """The share [m + 33, m + 33, r] with ``m`` samples sparser than the edge put in FRONT (halocat's order: sparsest first;
    ``delta`` = lg n_edge - lg n of each, > 0, in that order). The 33 x 33 block is ``share33``; a pair with a continued sample
    follows from the continued odds with the dense partners: odds[a, b] = odds[a, K] / odds[b, K]."""
    delta = np.asarray(delta, float)
    m, n = delta.size, share33.shape[0]
    L33 = log_odds_to_reference(share33)
    L = np.concatenate([L33[0][None, :] + np.log(_ratio("odds", delta)), L33], axis=0)        # sample 0 of the 33 is the edge
    out = np.full((m + n, m + n, share33.shape[2]), np.nan)
    with np.errstate(over="ignore", invalid="ignore"):
        rule = 1.0 / (1.0 + np.exp(L[None, :, :] - L[:, None, :]))
    out[:m, :, :], out[:, :m, :] = rule[:m, :, :], rule[:, :m, :]
    out[m:, m:] = share33
    d = np.arange(m)
    out[d, d] = 0.5
    return out


def extend_second(par33, perp33, share, w, delta):
    """par and perp [m + 33, m + 33, r] with ``m`` continued samples in front, from the 33 x 33 cubes (already filled), the
    extended ``share`` and ``w`` (:func:`extend_share`; w = -m10 * share on the same samples): a pair with a continued sample by
    the rule of the cells without a trained value, with the continued quantities of that sample with a dense partner."""
    delta = np.asarray(delta, float)
    m, n = delta.size, par33.shape[0]
    ref = np.asarray(REFERENCE_LEVELS, int)
    kk = np.ix_(ref, ref)
    var33 = par33 - w[m:, m:] ** 2

    def with_edge(vec, name):                     # [33, r] -> [m + 33, r]: the continued samples from the edge (sample 0)
        return np.concatenate([vec[0][None, :] * _ratio(name, delta), vec], axis=0)

    vm, vp = with_edge(_mean(var33[:, ref, :], axis=1), "var_m"), with_edge(_mean(var33[ref, :, :], axis=0), "var_p")
    pm, pp = with_edge(_mean(perp33[:, ref, :], axis=1), "perp_m"), with_edge(_mean(perp33[ref, :, :], axis=0), "perp_p")
    vk, pk = _mean(var33[kk], axis=(0, 1)), _mean(perp33[kk], axis=(0, 1))
    share_K = _mean(share[m + ref, :, :], axis=0)                                # share of a dense member with partner j: [j, r]
    par = vm[:, None, :] + vp[None, :, :] - vk[None, None, :] + w ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        perp = pm[:, None, :] + (share / share_K[None, :, :]) ** 2 * (pp - pk[None, :])[None, :, :]
    par[m:, m:], perp[m:, m:] = par33, perp33
    return par, perp


class OnesidedShareEmulator(ArtifactIO):
    """``vel_nbar_pt_onesided_share`` of one gravity: the trained share file (bytes) and its metadata."""

    redshift = REDSHIFT
    coord_name = "r"

    def __init__(self, *, gravity: str, meta: dict, share_npz: bytes):
        if gravity not in GRAVITIES:
            raise ValueError(f"gravity must be one of {GRAVITIES}, got {gravity!r}")
        self.gravity = str(gravity)
        self.meta = _plain(meta)
        self.theta_keys = THETA_KEYS[self.gravity]
        self.share_npz = bytes(share_npz)
        self.share_sha256 = hashlib.sha256(self.share_npz).hexdigest()
        self._parsed = None
        g = self._arrays()
        if str(g["version"]) != VERSION or str(g["gravity"]) != self.gravity:
            raise ValueError(f"{SHARE_LABEL}/{self.gravity}: the trained file is {g['version']!r} of {g['gravity']!r}, not {VERSION}")
        if (g["target"] == "diff") != (self.gravity == "fRn1"):
            raise ValueError(f"{SHARE_LABEL}/{self.gravity}: the trained file's kind is {g['target']!r}")
        if g["keep"].shape != (N_LEVELS * (N_LEVELS - 1) // 2, g["r"].size) or g["lg_nbar"].size != N_LEVELS:
            raise ValueError("the trained file is not on the 528 pairs of the 33 samples")

    # ---- persistence: the fitted object is rebuilt from the stored bytes
    def __getstate__(self):
        st = dict(self.__dict__)
        st["_parsed"] = None
        return st

    def __setstate__(self, st):
        st.setdefault("_parsed", None)
        self.__dict__.update(st)

    def _arrays(self) -> dict:
        if self._parsed is None:
            with np.load(io.BytesIO(self.share_npz)) as d:
                g = {k: d[k] for k in ("keep", "r", "r_edges", "lg_nbar", "counts", "pair_i", "pair_j", "theta_lo", "theta_hi",
                                       "models", "models_diff", "error_five_boxes")}
                g.update(version=str(d["version"]), gravity=str(d["gravity"]), target=str(d["target"]),
                         seed_r_min=float(d["seed_r_min"]), n_min=int(d["n_min"]))
            g["em"] = load_emulator(io.BytesIO(self.share_npz))
            self._parsed = g
        return self._parsed

    # ---- the grid
    @property
    def r(self) -> np.ndarray:
        return self._arrays()["r"].copy()

    @property
    def r_edges(self) -> np.ndarray:
        return self._arrays()["r_edges"].copy()

    coord = r

    @property
    def lg_nbar_trained(self) -> np.ndarray:
        """lg n of the 33 trained samples, densest first."""
        return self._arrays()["lg_nbar"][::-1].copy()

    @property
    def lg_nbar(self) -> np.ndarray:
        """lg n of the 28 samples served by default (those of vel_nbar_pt_m10), densest first."""
        return self._arrays()["lg_nbar"][list(DEFAULT_LEVELS)].copy()

    @property
    def theta_lo(self) -> np.ndarray:
        return self._arrays()["theta_lo"].copy()

    @property
    def theta_hi(self) -> np.ndarray:
        return self._arrays()["theta_hi"].copy()

    @property
    def version(self) -> str:
        return VERSION

    @property
    def training_models(self) -> np.ndarray:
        return self._arrays()["models"].copy()

    def _theta(self, theta) -> np.ndarray:
        th = as_vector(theta, self.theta_keys)
        g = self._arrays()
        if np.any(th < g["theta_lo"] - 1e-9) or np.any(th > g["theta_hi"] + 1e-9):
            raise RangeError(f"theta {th.tolist()} outside the training range of the one-sided share, lo {g['theta_lo'].tolist()} "
                             f"hi {g['theta_hi'].tolist()} ({', '.join(self.theta_keys)})")
        return th

    # ---- prediction
    def cube33(self, theta, *, fill: bool = True):
        """share [33, 33, 59] in halocat's sample order (0 = the sparsest; share[I, J] the part carried by the member of sample
        I) and the marks ``not_emulated`` (NaN cells), ``filled`` of the same shape."""
        g = self._arrays()
        th = self._theta(theta)
        keep = g["keep"]
        pairs = np.full(keep.shape, np.nan)
        pairs[keep] = g["em"].predict(th[None, :])[0, :, 0]
        pi, pj = g["pair_i"], g["pair_j"]
        cube = np.full((N_LEVELS, N_LEVELS, keep.shape[1]), 0.5)
        cube[pi, pj], cube[pj, pi] = pairs, 1.0 - pairs
        filled = np.zeros(cube.shape, bool)
        if fill:
            cube, filled = fill_share(cube)
        return cube, ~np.isfinite(cube), filled

    def select(self, lg_nbar, extrapolate=None):
        """The samples asked for: ``(levels, lg, order)``. ``levels``: halocat's level of each (default: the 28 of
        vel_nbar_pt_m10), -1 for a continued one; ``lg``: their lg n; ``order``: for each, its position in the set
        [continued samples, sparsest first] + [the 33 samples, sparsest first] that the cubes are built on, and
        ``delta`` = lg n_edge - lg n of the continued ones in that set's order."""
        lg_all = self._arrays()["lg_nbar"]
        if lg_nbar is None:
            lev = np.asarray(DEFAULT_LEVELS)
            return lev, lg_all[lev].copy(), lev.copy(), np.zeros(0)
        want = np.atleast_1d(np.asarray(lg_nbar, dtype=float))
        lev = _levels_of(lg_all, want, extrapolate=extrapolate)
        extra = np.unique(want[lev < 0])                                     # ascending: sparsest first
        pos = np.where(lev < 0, np.searchsorted(extra, want), extra.size + lev)
        return lev, np.where(lev < 0, want, lg_all[np.maximum(lev, 0)]), pos, LGN_EDGE - extra

    def cube_set(self, theta, delta=(), *, fill: bool = True):
        """share [m + 33, m + 33, 59] on the continued samples (``delta``, sparsest first) followed by the 33 samples, halocat's
        order, with the marks ``not_emulated`` and ``filled`` (a pair with a continued sample is neither)."""
        cube, empty, filled = self.cube33(theta, fill=fill)
        delta = np.asarray(delta, float)
        if delta.size:
            m = delta.size
            cube = extend_share(cube, delta)
            pad = lambda a: np.pad(a, ((m, 0), (m, 0), (0, 0)), constant_values=False)      # noqa: E731
            empty, filled = ~np.isfinite(cube), pad(filled)
        return cube, empty, filled

    def _validity(self, fill: bool, n_empty: int, n_filled: int, n_continued: int = 0) -> dict:
        return {"definition": SHARE_DEFINITION, "method": METHOD, "training": TRAINING, "seed_treatment": SEED_TREATMENT,
                "accuracy": {**ACCURACY, "tables": self.meta.get("accuracy_tables")}, "limits": list(LIMITS), "cells": CELLS,
                "fill": {"used": bool(fill), "cells_filled": int(n_filled), "statement": FILL},
                "continuation": {"samples_continued": int(n_continued), "statement": CONTINUATION, "limits": list(CONTINUATION_LIMITS),
                                 "accuracy": self.meta.get("continuation_accuracy")},
                "cells_without_a_value": int(n_empty), "redshift_true": REDSHIFT_TRUE,
                "theta_window": {"lo": self.theta_lo.tolist(), "hi": self.theta_hi.tolist(), "keys": list(self.theta_keys)},
                "version": VERSION, "trained_file_sha256": self.share_sha256}

    def predict(self, theta, *, lg_nbar=None, fill: bool = True, extrapolate=None, return_var: bool = False, seed_debias=None) -> dict:
        """The share at ONE cosmology (theta: Omega_m, h, n_s, S_8 and, for fRn1, logf_R0). ``lg_nbar`` may also hold densities
        sparser than the sparsest trained sample, down to lg n = -7.38: served by the measured continuation (module text;
        ``continued`` [n_sample] marks them, ``levels`` is -1; ``extrapolate=False`` refuses them).

        ``lg_nbar=None``: the 28 samples of ``vel_nbar_pt_m10``, densest first; ``lg_nbar=[...]``: any of the 33 trained samples
        (within 0.003 dex), in the order given; another density raises. Returns ``share`` [n_pair, 59] of the pairs
        ``pair_i <= pair_j`` (indices into ``lg_nbar``; the part carried by the member of sample ``pair_i``), ``cube``
        [n, n, 59] (cube[i, j] the part carried by the member of sample i; cube[i, j] + cube[j, i] = 1), ``not_emulated``
        [n_pair, 59] (True where the share is NaN), ``filled`` [n_pair, 59] (True where the value comes from the rule for cells
        without a trained value: module text), ``r``, ``r_edges``, ``lg_nbar``, ``levels`` (halocat's level of each sample, 0 =
        the sparsest of the 33) and ``validity``. ``fill=False`` leaves the cells without a trained value NaN. ``seed_debias``
        is inert; ``return_var`` is not served."""
        if return_var:
            raise NotImplementedError(f"{SHARE_LABEL} serves no variance (validity['accuracy'] has the measured errors)")
        g = self._arrays()
        lev, lg, pos, delta = self.select(lg_nbar, extrapolate)
        cube_all, empty_all, filled_all = self.cube_set(theta, delta, fill=fill)
        if lg_nbar is None:
            pos = delta.size + lev
        sel = np.ix_(pos, pos)
        cube, empty, filled = cube_all[sel], empty_all[sel], filled_all[sel]
        pi, pj = np.triu_indices(lev.size)
        return {"share": cube[pi, pj], "cube": cube, "not_emulated": empty[pi, pj], "filled": filled[pi, pj], "pair_i": pi, "pair_j": pj,
                "r": g["r"].copy(), "r_edges": g["r_edges"].copy(), "lg_nbar": lg, "levels": lev.astype(np.int64), "continued": lev < 0,
                "theta": self._theta(theta), "theta_keys": tuple(self.theta_keys), "gravity": self.gravity, "redshift": float(self.redshift),
                "definition": SHARE_DEFINITION, "units": "dimensionless", "kind": "pt_threshold_onesided_share",
                "validity": self._validity(fill, int(empty[pi, pj].sum()), int(filled[pi, pj].sum()), int((lev < 0).sum()))}

    def predict_cov(self, theta, *, seed_debias=None):
        raise NotImplementedError("the one-sided share serves no covariance")


# ---------------------------------------------------------------------------------------------- the second moments
SECOND_LABEL = "vel_nbar_pt_onesided_second"
SECOND_VERSION = "onesided-second-v2"
SECOND_MOMENTS = ("par", "perp")
TABLES_LABEL = "tabemu_pt"
#: sha256 of the trained files (the record's data/onesided_<moment>_<gravity>_v2.npz; v2: the seed correction's boundary at
#: 10 Mpc/h, after the review of 2026-12-22; the v1 files, boundary at 5 Mpc/h, are kept in the record)
SECOND_TRAINED_SHA256 = {("par", "LCDM"): "d9a76f4b29eb1ce5ec23a1586a53b472885423de6023d480e6873ee07c31b644",
                         ("par", "fRn1"): "0a4ff9f752b9a092740a8e2b1720115f64d68dfb4a552c96b91674020c0efe15",
                         ("perp", "LCDM"): "d8c5f68aa70c19af0e6b0524e348c9041f00b21ec54ced30937f4f94d330efea",
                         ("perp", "fRn1"): "9cb11e5866e664d07e0f924e097c475086bb628e91eb103dca240a695ae6b055"}
SECOND_TRAINED_FILE = {(m, g): f"{RECORD}/data/onesided_{m}_{g}_v2.npz" for m in SECOND_MOMENTS for g in GRAVITIES}
SECOND_DEFINITION = {
    "par": "par[i, j, r] = < (v_i . rhat)^2 >: the mean square velocity along the pair of the member of sample i of a pair with a "
           "partner in sample j [(km/s)^2, about zero]; the variance along the pair is par[i, j] - w[i, j]^2",
    "perp": "perp[i, j, r] = < |v_i,perp|^2 > / 2: the mean square of ONE velocity component across the pair of the member of sample "
            "i of a pair with a partner in sample j [(km/s)^2]"}
SECOND_METHOD = ("ln(moment / S) of the 1089 ordered pairs (member, partner) of halocat's 33 nested samples on the 59 grid59 shells, "
                 "S = (a H f)^2 sigma_u^2 the linear-theory velocity variance of the LCDM cosmology with the same four parameters "
                 "(from the table emulator tabemu_pt): principal components over the training cosmologies, each coefficient a "
                 "linear mean in the parameters plus a Gaussian process (LCDM 4 components; fRn1 = the LCDM emulator at theta[:4] + "
                 "an emulator of the difference between the matched f(R) and LCDM runs divided by |f_R0|^0.5, 4 components); the "
                 "fitting tool of the PT emulators, unchanged")
SECOND_SEED_TREATMENT = (
    "data side: the five shared seeds of the training boxes carry their own bulk flows (+1.5 per cent in both moments at every "
    "separation). From the LCDM fiducial run (boxes 6-100 against boxes 1-5), for every training run of both gravities: in the shells "
    "starting at 10 Mpc/h or beyond the moment is multiplied by the fiducial ratio of the same cell; below 10 Mpc/h the fiducial "
    "difference of the same pair of samples averaged over the shells from 20 Mpc/h (a variance) is added, scaled by S / S_fiducial "
    "(USER 2026-12-22, after the review: the boundary moved from 5 to 10 Mpc/h). No correction at prediction time; seed_debias is "
    "inert. Compare with fiducial boxes 6-100, never 1-5")
SECOND_CELLS = ("a cell (member, partner, shell) is emulated where every training run of both gravities that has the two samples holds "
                ">= 100 pairs in its five boxes: 53,475 of the 64,251 cells of the 33 samples (the cells of the share, and one sample "
                "paired with itself); the others are filled by the rule (fill=True) or NaN")
SECOND_ACCURACY = {
    "how_to_read": ACCURACY["how_to_read"] + ". Quantities here: par, perp and var = par - w^2 (w of vel_nbar_pt_onesided)",
    "summary": (
        "par and perp (LCDM; F5, F6 alike), median / 95th percentile in per cent at 2.1-5, 5-20, 20-60 Mpc/h: dense member with "
        "dense partner 0.1 / 0.4, 0.1 / 0.3, 0.2 / 0.2; a sparse sample with a dense one (either as member) 0.4-0.5 / 1.5-1.7, "
        "0.2-0.3 / 0.9-1.0, 0.1-0.2 / 0.4-0.6; two sparse samples 0.7 / 3.9, 0.8 / 2.7, 0.3 / 1.4; with one of the five rarest "
        "samples 1.0-3.1 / 2.8-13.6, 0.7-1.8 / 2.0-6.9, 0.4-0.9 / 1.2-3.6. Cells built by the rule: par 4.9 / 9.2 at 2.1-5 Mpc/h "
        "(28 default samples), 22 / 44 below 2.1 Mpc/h; with a rarest sample 6.0 / 16.5 and 3.3 / 11.3 at 2.1-5 and 5-20"),
    "common_uncertainty": (
        "both moments carry a common uncertainty of 0.35-0.5 per cent from the bulk flows of the 95 fiducial boxes behind the seed "
        "correction (up to 0.95 for two sparse samples at 2.1-5 Mpc/h), the same in every cell and at every cosmology, which no "
        "comparison here sees (reviewer A, split test); quoted errors below that size are not real"),
    "one_signed": "below 10 Mpc/h the moments of a light halo near a massive one are 0.5-1.6 per cent HIGH in all three runs (what "
                  "the added variance leaves of the seed offset there)",
    "variance": (
        "var = par - w^2 is NOT reliable where w^2 is close to par: for a dense or sparse member with one of the five rarest "
        "partners it is 6-9 per cent off (median) and 19-25 at the 95th percentile at 2.1-5 Mpc/h in the fiducial runs, and over "
        "the training runs inside the limits up to a factor 2.5 low in single cells; w rests there on the continuation of m10. "
        "With trained partners 0.1-2.3 per cent (median)"),
    "not_independent": ACCURACY["not_independent"],
    "left_out_cosmologies": ACCURACY["left_out_cosmologies"],
    "judged_inside": ACCURACY["judged_inside"],
    "review": ACCURACY["review"],
    "record": f"{RECORD}/README.md",
}
SECOND_LIMITS = (
    "z = 0.25 only (true redshift 0.2538)",
    SECOND_CELLS,
    "about zero, not central: subtract w^2 (vel_nbar_pt_onesided) from par for the variance along the pair; perp is ONE component",
    "the variance par - w^2 is not reliable below about 5 Mpc/h with a partner among the five rarest samples (lg n < -5.542)",
    "a common uncertainty of 0.35-0.5 per cent from the bulk flows of the 95 fiducial boxes, not seen by any comparison here",
    "far from the partner both moments tend to the one-dimensional velocity dispersion of the haloes of the member's sample in "
    "these simulations (about 300 km/s); the two are emulated apart and can differ by up to 5 per cent at 150 Mpc/h for the rarest "
    "sample with itself (measured: equal to 0.5 per cent); nothing here corrects the simulations' own velocities",
    "cells built by the rule (marked 'filled'): par 5-6 per cent off (median), up to 17 at the 95th percentile, from 2.1 Mpc/h; "
    "not reliable below 2.1 Mpc/h",
    "the covariance between the two members of a pair is not served: it follows from the pairwise second moments "
    "(m20 = par[i, j] + par[j, i] - 2 <v_i,par v_j,par> with both velocities along the same rhat; vel_nbar_pt_c20, vel_nbar_pt_c02)",
    "accuracy across cosmologies rests on 8 (LCDM) and 6 (f(R)) left-out runs inside the limits set from observations",
)


class OnesidedSecondEmulator(ArtifactIO):
    """``vel_nbar_pt_onesided_second`` of one gravity: the two trained files (par, perp; bytes) and their metadata. The linear
    velocity variance S comes from the released table emulator of LCDM through the registry (``bind_registry``); with
    ``fill=True`` the rule for cells without a trained value also reads ``vel_nbar_pt_m10`` and the share from it."""

    redshift = REDSHIFT
    coord_name = "r"

    def __init__(self, *, gravity: str, meta: dict, npz: dict):
        if gravity not in GRAVITIES:
            raise ValueError(f"gravity must be one of {GRAVITIES}, got {gravity!r}")
        if set(npz) != set(SECOND_MOMENTS):
            raise ValueError(f"the trained files of {SECOND_MOMENTS} are needed, got {sorted(npz)}")
        self.gravity = str(gravity)
        self.meta = _plain(meta)
        self.theta_keys = THETA_KEYS[self.gravity]
        self.npz = {m: bytes(npz[m]) for m in SECOND_MOMENTS}
        self.npz_sha256 = {m: hashlib.sha256(self.npz[m]).hexdigest() for m in SECOND_MOMENTS}
        self._parsed = None
        self._registry = None
        g = self._arrays()
        for m in SECOND_MOMENTS:
            if g[m]["version"] != SECOND_VERSION or g[m]["gravity"] != self.gravity or g[m]["moment"] != m:
                raise ValueError(f"{SECOND_LABEL}/{self.gravity}: the trained file of {m} is {g[m]['version']!r} / {g[m]['gravity']!r} / {g[m]['moment']!r}")
        if not np.array_equal(g["par"]["keep"], g["perp"]["keep"]) or g["par"]["keep"].shape != (N_LEVELS * N_LEVELS, g["par"]["r"].size):
            raise ValueError("the two trained files are not on the same cells of the 1089 ordered pairs")

    def __getstate__(self):
        st = dict(self.__dict__)
        st["_parsed"] = None
        st["_registry"] = None
        return st

    def __setstate__(self, st):
        st.setdefault("_parsed", None)
        st.setdefault("_registry", None)
        self.__dict__.update(st)

    def bind_registry(self, registry):
        """Called by ``Registry.load``: the registry the table emulator of LCDM, m10 and the share are read from."""
        self._registry = registry

    def _arrays(self) -> dict:
        if self._parsed is None:
            out = {}
            for m in SECOND_MOMENTS:
                with np.load(io.BytesIO(self.npz[m])) as d:
                    g = {k: d[k] for k in ("keep", "r", "r_edges", "lg_nbar", "theta_lo", "theta_hi", "models", "models_diff")}
                    g.update(version=str(d["version"]), gravity=str(d["gravity"]), moment=str(d["moment"]))
                g["em"] = load_emulator(io.BytesIO(self.npz[m]))
                out[m] = g
            self._parsed = out
        return self._parsed

    @property
    def r(self) -> np.ndarray:
        return self._arrays()["par"]["r"].copy()

    @property
    def r_edges(self) -> np.ndarray:
        return self._arrays()["par"]["r_edges"].copy()

    coord = r

    @property
    def lg_nbar_trained(self) -> np.ndarray:
        """lg n of the 33 trained samples, densest first."""
        return self._arrays()["par"]["lg_nbar"][::-1].copy()

    @property
    def lg_nbar(self) -> np.ndarray:
        """lg n of the 28 samples served by default (those of vel_nbar_pt_m10), densest first."""
        return self._arrays()["par"]["lg_nbar"][list(DEFAULT_LEVELS)].copy()

    @property
    def theta_lo(self) -> np.ndarray:
        return self._arrays()["par"]["theta_lo"].copy()

    @property
    def theta_hi(self) -> np.ndarray:
        return self._arrays()["par"]["theta_hi"].copy()

    @property
    def version(self) -> str:
        return SECOND_VERSION

    def _theta(self, theta) -> np.ndarray:
        th = as_vector(theta, self.theta_keys)
        lo, hi = self.theta_lo, self.theta_hi
        if np.any(th < lo - 1e-9) or np.any(th > hi + 1e-9):
            raise RangeError(f"theta {th.tolist()} outside the training range of the one-sided second moments, lo {lo.tolist()} "
                             f"hi {hi.tolist()} ({', '.join(self.theta_keys)})")
        return th

    def _need_registry(self, what: str):
        if self._registry is None:
            raise RuntimeError(f"{SECOND_LABEL} reads {what} through the registry: load it with Registry.load or Registry.predict, "
                               "or call bind_registry(registry)")
        return self._registry

    def linear_variance(self, theta) -> float:
        """S = (a H f)^2 sigma_u^2 [(km/s)^2] of the LCDM cosmology theta[:4], from the released table emulator of LCDM."""
        reg = self._need_registry(f"the linear velocity variance from {TABLES_LABEL}/LCDM")
        inp = reg.load(TABLES_LABEL, "LCDM", self.redshift).inputs(np.asarray(theta, float)[:4])
        return float(inp["u"]) ** 2 * float(inp["sigma_u2"])

    def cubes_set(self, theta, delta=(), *, fill: bool = True, share=None, w=None, m10_kw=None):
        """par, perp [m + 33, m + 33, 59] on the continued samples (``delta`` = lg n_edge - lg n, sparsest first) followed by the
        33 samples, halocat's order, with ``not_emulated``, ``filled`` and S. ``share`` (:meth:`OnesidedShareEmulator.cube_set`)
        and ``w`` = -m10 * share on the same samples, or read through the registry."""
        delta = np.asarray(delta, float)
        m = delta.size
        if share is None or w is None:
            reg = self._need_registry("vel_nbar_pt_m10 and the share")
            th = self._theta(theta)
            share = reg.load(SHARE_LABEL, self.gravity, self.redshift).cube_set(th, delta, fill=True)[0]
            lg = np.r_[LGN_EDGE - delta, self._arrays()["par"]["lg_nbar"]]                # halocat's order: sparsest first
            m10 = reg.load(M10_LABEL, self.gravity, self.redshift).predict(th, lg_nbar=lg[::-1].tolist(), **(m10_kw or {}))
            w = -np.asarray(m10["cube"], float)[::-1, ::-1] * share
        par, perp, empty, filled, S = self.cubes33(theta, fill=fill, share33=share[m:, m:], w33=w[m:, m:])
        if m:
            par, perp = extend_second(par, perp, share, w, delta)
            empty = ~np.isfinite(par)
            filled = np.pad(filled, ((m, 0), (m, 0), (0, 0)), constant_values=False)
        return par, perp, empty, filled, S

    def cubes33(self, theta, *, fill: bool = True, share33=None, w33=None, m10_kw=None):
        """par, perp [33, 33, 59] in halocat's sample order (0 = the sparsest; [member, partner]) in (km/s)^2, the marks
        ``not_emulated`` (NaN cells) and ``filled`` of the same shape, and S. With ``fill``: ``share33`` (already filled) and
        ``w33`` = -m10 * share of the same cosmology in the same order, or, if not given, read through the registry
        (``m10_kw``: keywords for ``vel_nbar_pt_m10``)."""
        g = self._arrays()
        th = self._theta(theta)
        S = self.linear_variance(th)
        keep = g["par"]["keep"]
        out = {}
        for m in SECOND_MOMENTS:
            x = np.full(keep.shape, np.nan)
            x[keep] = g[m]["em"].predict(th[None, :])[0, :, 0]
            out[m] = (np.exp(x) * S).reshape(N_LEVELS, N_LEVELS, -1)
        filled = np.zeros(out["par"].shape, bool)
        if fill:
            if share33 is None or w33 is None:
                reg = self._need_registry("vel_nbar_pt_m10 and the share for the rule of the cells without a trained value")
                share33 = reg.load(SHARE_LABEL, self.gravity, self.redshift).cube33(th, fill=True)[0]
                m = reg.load(M10_LABEL, self.gravity, self.redshift).predict(th, lg_nbar=g["par"]["lg_nbar"][::-1].tolist(), **(m10_kw or {}))
                w33 = -np.asarray(m["cube"], float)[::-1, ::-1] * share33
            out["par"], out["perp"], filled = fill_second(out["par"], out["perp"], share33, w33)
        return out["par"], out["perp"], ~np.isfinite(out["par"]), filled, S

    def predict(self, theta, *, lg_nbar=None, fill: bool = True, extrapolate=None, return_var: bool = False, seed_debias=None,
                allow_unvalidated: bool = False) -> dict:
        """The two one-sided second moments at ONE cosmology. ``lg_nbar`` may also hold densities sparser than the sparsest
        trained sample, down to lg n = -7.38: served by the measured continuation (``continued`` [n_sample] marks them;
        ``extrapolate=False`` refuses them).

        ``lg_nbar=None``: the 28 samples of ``vel_nbar_pt_m10``, densest first; ``lg_nbar=[...]``: any of the 33 trained samples
        (within 0.003 dex), in the order given. Returns ``par`` and ``perp`` [n, n, 59] in (km/s)^2 (``par[i, j]``: the member of
        sample i of a pair with a partner in sample j; NOT symmetric), ``not_emulated`` (True where NaN) and ``filled`` (True
        where the value comes from the rule for cells without a trained value) [n, n, 59], ``S_linear`` (the linear-theory
        velocity variance they were divided by in training), ``r``, ``r_edges``, ``lg_nbar``, ``levels`` and ``validity``.
        ``fill=False`` leaves the cells without a trained value NaN. ``seed_debias`` is inert; ``return_var`` is not served.
        A pair with a continued sample is NaN in the shells centred inside 3.5 Mpc/h (``continued_small_r`` [n, n, 59] marks
        them; ``allow_unvalidated=True`` returns the numbers: ``CONTINUED_SMALL_R``)."""
        if return_var:
            raise NotImplementedError(f"{SECOND_LABEL} serves no variance (validity['accuracy'] has the measured errors)")
        g = self._arrays()["par"]
        if lg_nbar is None:
            lev, lg, delta = np.asarray(DEFAULT_LEVELS), g["lg_nbar"][list(DEFAULT_LEVELS)].copy(), np.zeros(0)
            pos = lev
        else:
            want = np.atleast_1d(np.asarray(lg_nbar, dtype=float))
            lev = _levels_of(g["lg_nbar"], want, extrapolate=extrapolate)
            extra = np.unique(want[lev < 0])
            pos = np.where(lev < 0, np.searchsorted(extra, want), extra.size + lev)
            lg, delta = np.where(lev < 0, want, g["lg_nbar"][np.maximum(lev, 0)]), LGN_EDGE - extra
        par, perp, empty, filled, S = self.cubes_set(theta, delta, fill=fill) if delta.size else self.cubes33(theta, fill=fill)
        sel = np.ix_(pos, pos)
        small = continued_small_r(lev < 0, g["r"])
        blank = small & (not allow_unvalidated)
        validity = {"definition": dict(SECOND_DEFINITION), "method": SECOND_METHOD, "training": TRAINING,
                    "seed_treatment": SECOND_SEED_TREATMENT, "accuracy": {**SECOND_ACCURACY, "tables": self.meta.get("accuracy_tables")},
                    "limits": list(SECOND_LIMITS),
                    "fill": {"used": bool(fill), "cells_filled": int(filled[sel].sum()), "statement": FILL},
                    "continuation": {"samples_continued": int((lev < 0).sum()), "statement": CONTINUATION,
                                     "limits": list(CONTINUATION_LIMITS), "accuracy": self.meta.get("continuation_accuracy"),
                                     "small_separations": {"cells_marked": int(small.sum()), "returned": bool(allow_unvalidated),
                                                           "statement": CONTINUED_SMALL_R}},
                    "cells_without_a_value": int(empty[sel].sum()), "redshift_true": REDSHIFT_TRUE,
                    "theta_window": {"lo": self.theta_lo.tolist(), "hi": self.theta_hi.tolist(), "keys": list(self.theta_keys)},
                    "version": SECOND_VERSION, "trained_file_sha256": dict(self.npz_sha256),
                    "linear_variance_from": f"{TABLES_LABEL}/LCDM at theta[:4]"}
        return {"par": np.where(blank, np.nan, par[sel]), "perp": np.where(blank, np.nan, perp[sel]), "not_emulated": empty[sel],
                "filled": filled[sel], "continued_small_r": small, "S_linear": S,
                "r": g["r"].copy(), "r_edges": g["r_edges"].copy(), "lg_nbar": lg, "levels": lev.astype(np.int64), "continued": lev < 0,
                "theta": self._theta(theta), "theta_keys": tuple(self.theta_keys), "gravity": self.gravity, "redshift": float(self.redshift),
                "definition": dict(SECOND_DEFINITION), "units": "(km/s)^2", "kind": "pt_threshold_onesided_second_moments",
                "validity": validity}

    def predict_cov(self, theta, *, seed_debias=None):
        raise NotImplementedError("the one-sided second moments serve no covariance")


#: keywords of the recipe that go to vel_nbar_pt_m10 unchanged
M10_KEYWORDS = ("extrapolate", "tables", "far_line", "threads", "linear_pk", "twin_linear_pk")


def onesided(m10: dict, share: dict, *, allow_unvalidated: bool = False) -> dict:
    """The one-sided velocities from the dictionaries of ``vel_nbar_pt_m10`` and ``vel_nbar_pt_onesided_share`` at one cosmology
    and the same samples: ``w`` [n, n, 59], w[i, j] = -m10[i, j] * share[i, j]. A pair with a continued sample is NaN in the
    shells centred inside 3.5 Mpc/h (``continued_small_r``) unless ``allow_unvalidated`` (``CONTINUED_SMALL_R``); ``m10`` and
    ``share`` are returned as they came."""
    if not (np.allclose(m10["lg_nbar"], share["lg_nbar"], rtol=0, atol=LEVEL_SNAP_DEX) and np.allclose(m10["r_edges"], share["r_edges"])
            and np.array_equal(m10["pair_i"], share["pair_i"]) and np.array_equal(m10["pair_j"], share["pair_j"])):
        raise ValueError("m10 and the share are not on the same samples and shells")
    w = -np.asarray(m10["cube"]) * share["cube"]
    small = continued_small_r(share["continued"], share["r"])
    if not allow_unvalidated:
        w = np.where(small, np.nan, w)
    pi, pj = share["pair_i"], share["pair_j"]
    out = {"w": w, "w_first": w[pi, pj], "w_second": w[pj, pi], "m10": np.asarray(m10["m10"]), "share": share["cube"],
           "pair_i": pi, "pair_j": pj, "r": share["r"], "r_edges": share["r_edges"], "lg_nbar": np.asarray(m10["lg_nbar"], float),
           "levels": share["levels"], "continued": share["continued"], "no_share": share["not_emulated"], "filled_share": share["filled"],
           "continued_small_r": small, "not_emulated": np.asarray(m10["not_emulated"], bool), "theta": share["theta"], "theta_keys": share["theta_keys"],
           "gravity": share["gravity"], "redshift": share["redshift"], "units": "km/s", "definition": DEFINITION,
           "kind": "pt_threshold_onesided_velocity"}
    for k in ("inside_r_min", "r_c", "b1E", "held", "clipped", "beyond_validated", "extrapolated", "lg_mass_cut"):
        if k in m10:
            out[{"held": "held_m10", "clipped": "clipped_m10"}.get(k, k)] = m10[k]
    out["validity"] = {"definition": DEFINITION, "form": "w[i, j] = -m10[i, j] * share[i, j]; w[i, j] + w[j, i] = -m10[i, j] exactly",
                       "accuracy": share["validity"]["accuracy"], "limits": list(LIMITS), "fill": share["validity"]["fill"],
                       "continuation": {**share["validity"]["continuation"],
                                        "small_separations": {"cells_marked": int(small.sum()), "returned": bool(allow_unvalidated),
                                                              "statement": CONTINUED_SMALL_R}},
                       "seed_treatment": {"share": SEED_TREATMENT, "m10": "as vel_nbar_pt_m10 (validity['m10'])"},
                       "cells": {"with_a_value": int(np.isfinite(w[pi, pj]).sum()), "m10_alone": int(np.isfinite(out["m10"]).sum()),
                                 "without_a_share": int(share["not_emulated"].sum()), "share_filled": int(share["filled"].sum())},
                       "m10": m10.get("validity"), "share": share["validity"], "redshift_true": REDSHIFT_TRUE}
    return out


__all__ = ["OnesidedShareEmulator", "OnesidedSecondEmulator", "onesided", "fill_share", "fill_second", "REFERENCE_LEVELS",
           "SECOND_LABEL", "SECOND_ACCURACY", "SECOND_LIMITS", "SECOND_DEFINITION", "SECOND_TRAINED_SHA256", "SECOND_TRAINED_FILE",
           "ACCURACY", "LIMITS", "DEFINITION", "SHARE_DEFINITION", "SHARE_LABEL", "LABEL", "M10_LABEL", "VERSION", "TRAINED_SHA256",
           "TRAINED_FILE", "RECORD", "DEFAULT_LEVELS", "M10_KEYWORDS", "FILL", "extend_share", "extend_second", "LGN_EDGE",
           "LGN_CONTINUED_MIN", "CONTINUATION", "CONTINUATION_LIMITS", "R_CONTINUED_MIN", "CONTINUED_SMALL_R", "continued_small_r"]
