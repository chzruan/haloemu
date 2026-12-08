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
"""
from __future__ import annotations

import numpy as np

from . import continuation_table_v1 as _T

__all__ = ["RULES", "DEFAULT", "check", "ln_ratio", "pair_ln_ratio", "VALIDITY", "R_HELD_BELOW", "R_TESTED_FROM"]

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


def check(continuation):
    """The name of the rule: None means ``DEFAULT``."""
    name = DEFAULT if continuation is None else continuation
    if name not in RULES:
        raise ValueError(f"continuation must be one of {RULES} (or None), not {continuation!r}")
    return name


def _coefficients(quantity, r):
    """c1, c2, e at the separations r [R]: straight lines in ln r between the shells of the fit; inside ``R_HELD_BELOW`` the
    values at that separation, beyond the outermost shell that shell's."""
    if quantity not in _C:
        raise KeyError(f"no measured continuation for {quantity!r} (only {QUANTITIES})")
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = np.maximum(np.log(np.asarray(r, float)), np.log(R_HELD_BELOW))
    return tuple(np.interp(lr, _LN_R, _C[quantity][k]) for k in ("c1", "c2", "e"))


def ln_ratio(quantity, lg_nbar, lg_nbar_partner, r):
    """ln rho [n, R] of ``quantity`` ("xi" or "c20") for samples of lg n = ``lg_nbar`` [n] with partners of lg n =
    ``lg_nbar_partner`` [n] at the separations ``r`` [R]; zero for a sample that is not sparser than the trained edge."""
    lgn = np.atleast_1d(np.asarray(lg_nbar, float))
    x = np.clip(np.atleast_1d(np.asarray(lg_nbar_partner, float)), LGN_EDGE, LGN_DENSEST)
    delta = np.where(lgn < LGN_EDGE - SNAP_DEX, LGN_EDGE - lgn, 0.0)
    c1, c2, e = _coefficients(quantity, r)
    return (c1[None, :] + e[None, :] * (x - X0)[:, None]) * delta[:, None] + c2[None, :] * (delta**2)[:, None]


def pair_ln_ratio(quantity, lg_nbar_i, lg_nbar_j, r):
    """ln of the factor [n_pair, R] on the emulator's value for the pair with every continued sample replaced by the trained
    edge: one ratio for each continued member, with the other member (the edge, if that one is continued too) as partner."""
    return ln_ratio(quantity, lg_nbar_i, lg_nbar_j, r) + ln_ratio(quantity, lg_nbar_j, lg_nbar_i, r)
