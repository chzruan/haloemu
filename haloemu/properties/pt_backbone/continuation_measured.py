"""The measured continuation of ``xi_hh_nbar_pt`` and of c20 beyond the sparsest trained sample. RELEASED 2026-12-08 as the
default of ``xi_hh_nbar_pt`` and of the velocity labels that carry m20 or c20 (USER DECISION 2026-12-07); a candidate behind
``continuation="measured"`` on 2026-12-07. ``continuation="rule"`` gives the continuation served until then, bit for bit.

The emulators are trained on density-threshold halo samples down to lg n = -5.542 (the 3080 most massive haloes of a
1024 Mpc/h box, haloes above about 10^14.4 Msun/h: the "trained edge") and serve sparser samples by a rule. Pairs of haloes
counted in the fiducial boxes (halobias analysis/threshold_continuation_measured_20261207_v1; note in its
note_continuation/) show that rule's xi 18-30 per cent too high at 3-20 Mpc/h for haloes above 10^15 Msun/h and its
c20 = m20 - m10^2 wrong by tens to hundreds of per cent. Here, for X = xi and X = c20,

    X(sample, partner; r) = X_emulator(trained edge, partner; r) * rho_X,
    ln rho_X = [c1(r) + e(r) (x - x0)] Delta + c2(r) Delta^2,

with Delta = lg n_edge - lg n_sample > 0, x = lg n of the partner (held at the trained edge for a partner that is itself
continued, and at the densest sample of the fit for a denser one), and c1, c2, e per separation shell fitted on the 95
fiducial LCDM boxes (``continuation_table_v1``; 177 numbers per quantity; no term in the cosmology). For a pair of two
continued samples the two ratios are multiplied, each with the trained edge as its partner, on the emulator's value for
the edge with itself.

Inside 2.37 Mpc/h (``R_HELD_BELOW``) the ratio is the one of that shell: further in, the fit lacks most of its cells (the
samples' xi changes sign at the edge of these haloes) and its numbers mean nothing. Samples sparser than the fit
(lg n < -7.38) follow the same form, not tested.

Tested (same folder): against boxes not used in the fit, the F5 and F6 fiducial boxes (which share the initial conditions
of the LCDM boxes: a test of the gravity model, not of the noise), and 124 training cosmologies. Over the 44 of those with
0.25 <= Omega_m <= 0.35, at 5-10 Mpc/h with the densest partner, rms error of the ratio in per cent (this rule, the earlier
rule "rule"): xi 1.2, 5.6 (haloes above 10^14.6) and 5.0, 19.7 (above 10^15.0); c20 1.6, 13.6 and 7.8, 102.

NOT tested or not good:
- below 3 Mpc/h (inside or at the edge of these haloes): not tested, the ratio held inside 2.37 Mpc/h;
- 3-5 Mpc/h: one continued sample with a trained partner sparser than about lg n = -4.9, c20 up to 22 per cent low; pairs of
  two continued samples, xi 28-30 per cent low and c20 wrong by tens of per cent (up to +120);
- Omega_m outside 0.25-0.35 (the ratio falls with rising Omega_m; nothing here follows it);
- samples sparser than lg n = -7.38;
- pairs of two continued samples at 5-20 Mpc/h (fiducial models): xi comes out low, by up to 8 per cent for haloes above
  10^14.5 with haloes above 10^14.66 and by 10 to 17 per cent for haloes above 10^14.66 with haloes above 10^14.85, where the
  earlier rule is within 10 per cent; c20 is within 9 per cent from 10 Mpc/h and 4 to 29 per cent low at 5-10
  Mpc/h (earlier rule: within a few per cent for the pairs nearest the edge, tens to hundreds of per cent off for the
  sparser ones). The two rules cannot be mixed, because the samples must join without a step at the trained edge;
- the fourth moments about zero m40, m22, m04 keep the earlier continuation (USER DECISION 2026-12-08: the form above was
  tried for them and is worse than the earlier continuation over other cosmologies, so it is not used). Against pairs of
  haloes counted in the fiducial boxes, m40 of haloes above 10^14.85 with all partners is 3 to 18 per cent low at 5-60
  Mpc/h (15 to 18 above 10^15 at 5-10 Mpc/h), and the mean infall around these haloes, earlier continuation too, is 2 to 9
  per cent too weak in LCDM and F5. A galaxy model built on these tables has fourth moments about zero 2 to 5 per cent low
  and second moments about zero 0.4 to 1.4 per cent low at 5-20 Mpc/h;
- c30 and c40, rebuilt with the new m20 and the unchanged m30, m40: against the fiducial boxes neither rule is good for
  continued pairs at 3-10 Mpc/h, and no accuracy is stated for them.

USER DECISION 2026-12-07: xi and c20 only; m10, c02 and the higher moments about zero keep the continuation in use.

Other redshifts (2026-12-20)
----------------------------
Everything above is z = 0.25 (``continuation_table_v1``). Since 2026-12-20 xi has the same continuation at the other trained
redshifts of ``xi_hh_nbar_pt``, 0.5054, 0.7482 and 0.9990 (labels 0.50, 0.75, 1.00; ``continuation_table_z_v1``): the same
form, the same samples and partner samples, the same shells and the same fit code, with c1, c2, e fitted at each redshift.
The fits are on the 95 fiducial LCDM boxes not used in the training at z = 0.7482 and 0.9990; there is no fiducial snapshot
at 0.5054, so its table is the mean (a straight line in the scale factor) of the fits at z = 0.4825 and 0.5290. Only xi:
there are no velocity emulators at these redshifts, and asking for c20 there raises. The separation inside which the ratio is
held is the table's own: 2.11 Mpc/h at 0.50 and 1.88 Mpc/h at 0.75 and 1.00 (2.37 at 0.25).

    ln_ratio("xi", lg_nbar, lg_nbar_partner, r, redshift=0.75)        # the table of the label 0.75; redshift=None: z = 0.25

``redshift`` is a label (0.25, 0.50, 0.75 or 1.00), not a true redshift: between trained redshifts ``xi_hh_nbar_pt`` evaluates
each trained redshift with its own table and interpolates xi in the scale factor (:mod:`.threshold_redshift`).

Tested at these redshifts (``VALIDITY_Z``; at the fiducial cosmologies only, not over other cosmologies): one continued
sample with a trained partner against the pair counts of the LCDM, F5 and F6 fiducial boxes at z = 0.75 and 1.00, rms over
the 80 pairs of (model / simulation - 1) of the band-averaged xi, this rule (the earlier rule): 3-5 Mpc/h 2.2-3.6 per cent
(6.5-7.6); 5-10 Mpc/h 1.4-3.5 (6.5-7.8); 10-20 Mpc/h 0.9-1.5 (4.5-5.3); 20-40 Mpc/h 1.5-2.1 (2.9-4.8). These numbers include
the emulator's own error at the edge sample and the noise of the boxes. NOT tested or not good: below 3 Mpc/h; pairs of two
continued samples (9-14 per cent low at 5-20 Mpc/h for the 165 with the 638 most massive haloes of a box, 14-31 per cent low
for the 45 with the 165 most massive); F5 at z = 0.75 (2-2.5 per cent low at 3-20 Mpc/h for the sparsest samples with the
densest partner); cosmologies other than the fiducial ones; samples sparser than lg n = -7.38. Source: ptbackbone
scripts/z_sparse_measure.py, z_sparse_fit.py, z_sparse_rule_test.py.
"""
from __future__ import annotations

import numpy as np

from . import continuation_table_v1 as _T
from . import continuation_table_z_v1 as _TZ

__all__ = ["RULES", "DEFAULT", "check", "ln_ratio", "pair_ln_ratio", "VALIDITY", "R_HELD_BELOW", "R_TESTED_FROM",
           "REDSHIFT_LABELS", "redshift_label", "quantities", "r_held_below", "validity", "validity_between", "VALIDITY_Z"]

RULES = ("rule", "measured")
#: the rule served when ``continuation`` is not given (until 2026-12-08: "rule")
DEFAULT = "measured"
QUANTITIES = tuple(_T.COEFFICIENTS)
_LN_R = np.log(np.asarray(_T.R, float))
_C = {q: {k: np.asarray(v, float) for k, v in c.items()} for q, c in _T.COEFFICIENTS.items()}
LGN_EDGE, LGN_DENSEST, LGN_SPARSEST_FITTED, X0 = _T.LGN_EDGE, _T.LGN_DENSEST, _T.LGN_SPARSEST_FITTED, _T.X0
#: a requested sample within this many dex of the trained edge counts as the edge (the emulators' own tolerance)
SNAP_DEX = 3e-3
#: inside this separation [Mpc/h] the ratio of this shell is held (the innermost shell in which the fit has all its cells)
R_HELD_BELOW = float(_T.R_FIRST_FULL)
#: the tests of the ratio start here [Mpc/h]
R_TESTED_FROM = 3.0
#: the other trained redshifts of xi_hh_nbar_pt (``continuation_table_z_v1``: xi only, on the shells of the z = 0.25 table):
#: label -> the exact redshift, the separation inside which the ratio is held, and c1, c2, e of each quantity
if [float(x) for x in _TZ.R] != [float(x) for x in _T.R]:
    raise ImportError("continuation_table_z_v1 is on other shells than continuation_table_v1")
_Z = {round(float(k), 2): {"z": float(t["z"]), "r_held_below": float(t["r_first_full"]),
                           "C": {"xi": {q: np.asarray(t[q], float) for q in ("c1", "c2", "e")}}} for k, t in _TZ.TABLES.items()}
#: the redshift labels that have a table: 0.25 (xi and c20) and the trained redshifts 0.5054, 0.7482, 0.9990 (xi only)
REDSHIFT_LABELS = (0.25,) + tuple(sorted(_Z))
#: label -> (c1, c2, e of each quantity, the separation inside which the ratio is held [Mpc/h])
_TABLE = {0.25: (_C, R_HELD_BELOW), **{k: (t["C"], t["r_held_below"]) for k, t in _Z.items()}}

VALIDITY = {
    "rule": "value = the emulator's value with the continued sample replaced by the sparsest trained one, times a ratio measured "
            "in the 95 fiducial LCDM boxes: ln ratio = [c1(r) + e(r)(x - x0)] Delta + c2(r) Delta^2 (Delta: how much sparser than "
            "the trained edge in lg n; x: lg n of the partner); two continued samples: the product of the two ratios",
    "applies_to": "xi (xi_hh_nbar_pt) and c20 (hence m20 = c20 + m10^2 with the served m10); m10, m02 and the higher moments about "
                  "zero keep their continuation (USER 2026-12-07)",
    "tested": "boxes not used in the fit; the F5 and F6 fiducial boxes; 124 training cosmologies. For 0.25 <= Omega_m <= 0.35, "
              "5-10 Mpc/h, the densest partner, rms error of the ratio: xi 1.2 % (haloes above 10^14.6) to 5.0 % (above 10^15.0); "
              "c20 1.6 % to 7.8 %",
    "not_tested_or_not_good": "r < 3 Mpc/h (not tested; inside 2.37 Mpc/h the ratio of that shell is held); 3-5 Mpc/h for a continued "
                              "sample with a trained partner sparser than about lg n = -4.9 (c20 up to 22 % low) and for two continued "
                              "samples (xi 28-30 % low, c20 wrong by tens of per cent); Omega_m outside 0.25-0.35 (the ratio falls with "
                              "rising Omega_m and no term follows it); lg n < -7.38 (the same form, not tested); xi of a pair of two "
                              "continued samples (up to 17 % low at 5-20 Mpc/h at the fiducial models, where the earlier rule "
                              "is within 10 %); c30 and c40 rebuilt with the new m20 (no accuracy stated); the fourth moments about zero "
                              "m40, m22, m04 keep the earlier continuation: m40 of haloes above 10^14.85 is 3-18 % low at 5-60 Mpc/h "
                              "against pairs of haloes in the fiducial boxes (a galaxy model's fourth moments 2-5 % low at 5-20 Mpc/h)",
    "ratio_held_inside_Mpc_h": R_HELD_BELOW, "tested_from_Mpc_h": R_TESTED_FROM,
    "record": "halobias analysis/threshold_continuation_measured_20261207_v1 (README, simple_fit.md, note_continuation/)",
}

#: the same record for the trained redshifts 0.5054, 0.7482, 0.9990 (labels 0.50, 0.75, 1.00); ``validity(label)`` adds the
#: redshift and the separation inside which that redshift's ratio is held. Numbers: ptbackbone's checks of 2026-12-19
VALIDITY_Z = {
    "rule": "value = the emulator's value of this redshift with the continued sample replaced by the sparsest trained one, times a "
            "ratio measured in the fiducial LCDM boxes at this redshift: ln ratio = [c1(r) + e(r)(x - x0)] Delta + c2(r) Delta^2 "
            "(Delta: how much sparser than the trained edge in lg n; x: lg n of the partner); two continued samples: the product of "
            "the two ratios. The form, the samples and the shells of z = 0.25, with c1, c2, e fitted at each trained redshift",
    "applies_to": "xi (xi_hh_nbar_pt) only: there are no velocity emulators at these redshifts",
    "fitted_on": "the 95 fiducial LCDM boxes not used in the training, at z = 0.7482 and 0.9990; the table of z = 0.5054 is the mean "
                 "(a straight line in the scale factor) of the fits at z = 0.4825 and 0.5290, because there is no fiducial snapshot at "
                 "0.5054. Samples of the fit: the 45 to 2459 most massive haloes of a 1024 Mpc/h box (lg n = -7.378 to -5.640; haloes "
                 "above 10^14.70 to 10^14.17 Msun/h at z = 0.75 and above 10^14.55 to 10^14.02 at z = 1.00), each with eight trained "
                 "partner samples",
    "tested": "at the fiducial cosmologies only, not over other cosmologies. One continued sample with a trained partner, against the "
              "pair counts of the LCDM, F5 and F6 fiducial boxes at z = 0.75 and 1.00: rms over the 80 pairs of (model / simulation "
              "- 1) of the band-averaged xi, this rule (the earlier rule 'rule'): 3-5 Mpc/h 2.2-3.6 % (6.5-7.6); 5-10 Mpc/h 1.4-3.5 % "
              "(6.5-7.8); 10-20 Mpc/h 0.9-1.5 % (4.5-5.3); 20-40 Mpc/h 1.5-2.1 % (2.9-4.8). These numbers include the emulator's own "
              "error at the edge sample and the noise of the boxes. For the 45 most massive haloes with the densest sample the earlier "
              "rule's xi is 18-21 % too high at 3-10 Mpc/h; this rule is within 2.5 % there",
    "not_tested_or_not_good": "r < 3 Mpc/h (not tested; inside ratio_held_inside_Mpc_h the ratio of that shell is held); pairs of two "
                              "continued samples (as at z = 0.25: the 165 with the 638 most massive haloes of a box 9-14 % low at 5-20 "
                              "Mpc/h, where the earlier rule is 11-26 % low; the 45 with the 165 most massive 14-31 % low, within about "
                              "three times the noise of the boxes); F5 at z = 0.75: 2-2.5 % low at 3-20 Mpc/h for the sparsest samples "
                              "with the densest partner (F6, and both models at z = 1.00, within about 1.5 %); cosmologies other than "
                              "the fiducial ones (no term in the cosmology; not tested at these redshifts; at z = 0.25 the ratio was "
                              "seen to fall with rising Omega_m); lg n < -7.38 (the same form, not tested)",
    "between_redshifts": "between trained redshifts xi is that of each trained redshift with its own measured ratio (at z = 0.25 the "
                         "table of z = 0.25), interpolated in the scale factor like every other sample. Tested for the ratio alone: "
                         "the ratio interpolated through the trained redshifts against direct measurements in the LCDM fiducial boxes "
                         "at z = 0.604 and 0.883 (not trained redshifts) agrees within the noise (scatter 1.06 and 1.09 in units of "
                         "the error, against 0.95 and 0.94 for a direct fit there); for the sparsest sample (the 45 most massive "
                         "haloes) with the densest partner it is 0 to 3 % low at 3-20 Mpc/h",
    "tested_from_Mpc_h": R_TESTED_FROM,
    "record": "ptbackbone scripts/z_sparse_measure.py (pair counts; Slurm job 12602878), scripts/z_sparse_fit.py (fit and checks), "
              "scripts/z_sparse_rule_test.py (against the earlier rule); results in <data_root>/sparse_z/continuation_fit.json and "
              "rule_test.json",
}


def check(continuation):
    """The name of the rule: None means ``DEFAULT``."""
    name = DEFAULT if continuation is None else continuation
    if name not in RULES:
        raise ValueError(f"continuation must be one of {RULES} (or None), not {continuation!r}")
    return name


def redshift_label(redshift=None):
    """The label of the table used for ``redshift``: None means 0.25 (the z = 0.25 table); otherwise one of the labels
    ``REDSHIFT_LABELS`` (0.25, 0.50, 0.75, 1.00: the trained redshifts 0.2538, 0.5054, 0.7482, 0.9990). A true redshift between
    them has no table and raises: there ``xi_hh_nbar_pt`` interpolates xi between the trained redshifts."""
    if redshift is None:
        return 0.25
    try:
        label = round(float(redshift), 2)
    except (TypeError, ValueError):
        label = None
    if label not in _TABLE:
        raise ValueError(f"the measured continuation has tables at the redshift labels {REDSHIFT_LABELS} only (the trained "
                         f"redshifts), not at {redshift!r}")
    return label


def quantities(redshift=None):
    """The quantities with a measured continuation at a redshift label: xi and c20 at 0.25, xi alone at 0.50, 0.75, 1.00."""
    return tuple(_TABLE[redshift_label(redshift)][0])


def r_held_below(redshift=None):
    """The separation [Mpc/h] inside which the ratio of a redshift label is held: 2.37 at 0.25 (``R_HELD_BELOW``), 2.11 at
    0.50, 1.88 at 0.75 and 1.00."""
    return _TABLE[redshift_label(redshift)][1]


def validity(redshift=None):
    """The record of the measured continuation at a redshift label (``validity["continuation"]`` of a result): ``VALIDITY`` at
    0.25; at 0.50, 0.75, 1.00 ``VALIDITY_Z`` with the redshift and the separation inside which its ratio is held."""
    label = redshift_label(redshift)
    if label == 0.25:
        return VALIDITY
    return dict(VALIDITY_Z, redshift_label=label, redshift=_Z[label]["z"], ratio_held_inside_Mpc_h=_Z[label]["r_held_below"])


def validity_between(labels):
    """The record of a result interpolated between the trained redshifts ``labels``: ``VALIDITY_Z`` with the separation inside
    which each trained redshift's ratio is held, and the z = 0.25 record for that end of the interpolation."""
    labels = [redshift_label(k) for k in labels]
    out = dict(VALIDITY_Z, ratio_held_inside_Mpc_h={str(k): r_held_below(k) for k in labels})
    if 0.25 in labels:
        out["at_z_0.25"] = dict(VALIDITY)
    return out


def _coefficients(quantity, r, redshift=None):
    """c1, c2, e at the separations r [R]: straight lines in ln r between the shells of the fit; inside the first full shell
    of the table (``R_HELD_BELOW`` at z = 0.25, ``r_held_below(redshift)`` in general) the values at that separation, beyond
    the outermost shell that shell's. ``redshift``: the label of the table (None: z = 0.25)."""
    label = redshift_label(redshift)
    table, held = _TABLE[label]
    if quantity not in table:
        if quantity in _C:
            raise KeyError(f"no measured continuation of {quantity!r} at the redshift label {label:.2f}: there it exists for "
                           f"{tuple(table)} only (no velocity emulators at that redshift); {quantity!r} is measured at z = 0.25")
        raise KeyError(f"no measured continuation for {quantity!r} (only {QUANTITIES})")
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.maximum(np.log(np.asarray(r, float)), np.log(held))
    return tuple(np.interp(lr, _LN_R, table[quantity][k]) for k in ("c1", "c2", "e"))


def ln_ratio(quantity, lg_nbar, lg_nbar_partner, r, redshift=None):
    """ln rho [n, R] of ``quantity`` ("xi" or "c20") for samples of lg n = ``lg_nbar`` [n] with partners of lg n =
    ``lg_nbar_partner`` [n] at the separations ``r`` [R]; zero for a sample that is not sparser than the trained edge.
    ``redshift``: the label of the table, None or 0.25 (z = 0.25, as always) or 0.50, 0.75, 1.00 (xi only)."""
    lgn = np.atleast_1d(np.asarray(lg_nbar, float))
    x = np.clip(np.atleast_1d(np.asarray(lg_nbar_partner, float)), LGN_EDGE, LGN_DENSEST)
    delta = np.where(lgn < LGN_EDGE - SNAP_DEX, LGN_EDGE - lgn, 0.0)
    c1, c2, e = _coefficients(quantity, r, redshift)
    return (c1[None, :] + e[None, :] * (x - X0)[:, None]) * delta[:, None] + c2[None, :] * (delta**2)[:, None]


def pair_ln_ratio(quantity, lg_nbar_i, lg_nbar_j, r, redshift=None):
    """ln of the factor [n_pair, R] on the emulator's value for the pair with every continued sample replaced by the trained
    edge: one ratio for each continued member, with the other member (the edge, if that one is continued too) as partner.
    ``redshift``: the label of the table (None: z = 0.25)."""
    return ln_ratio(quantity, lg_nbar_i, lg_nbar_j, r, redshift) + ln_ratio(quantity, lg_nbar_j, lg_nbar_i, r, redshift)
