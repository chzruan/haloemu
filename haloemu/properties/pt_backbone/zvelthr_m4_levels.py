# Copied from ptbackbone scripts/vel_m4_levels.py (commit 5664a08, sha256 9a4f462b1f175a1f439171b952cfbc95c97c7e5256bc9effbcc40cb050d6b355) for haloemu's pairwise-velocity emulators at the
# redshifts 0.50, 0.75, 1.00 (haloemu/properties/pt_backbone/zvelthr_m4_levels.py; 2026-12-21). Only the import lines marked below were changed (relative imports inside this subpackage) and the 3 lines that put ptbackbone's folders on sys.path are commented out (marked '# haloemu: not run'); nothing else was edited.
# Origin: <data>/ptbackbone (branch master).
# haloemu also holds an OLDER copy of this file, velthr_m4_levels.py (commit 44238db, sha256 9a9156f43e0d392cc31831a5908d5f06e2dd0b91a0f72534fabc65dbd23ee6ba): the z = 0.25 entries
# were released with it and run on it, and it is left as it is, so that no z = 0.25 answer can change. This copy serves the
# redshifts 0.50, 0.75 and 1.00 only.
# M4Levels.__init__ builds M4 / M4fR from ptbackbone's data root: haloemu never calls it.
# ---- end of the header written for haloemu; below it the file is ptbackbone's but for the marked lines ----
"""The fourth-moment emulators (scripts/vel_m4_predict.py: M4, LCDM; scripts/vel_m4_predict_fR.py: M4fR, fRn1; the saved v2-grid59
files trained on all 68 cosmologies) for any list of density-threshold samples: the 28 trained levels and samples sparser than the
trained edge, down to lg n = -7.38 as for the lower moments (USER 2026-11-28: "do the continuation and mass-bin conversion for the
fourth moments"). The counterpart of scripts/vel_m3_levels.py, from which the rule is taken. A NEW file: the two call paths are
imported and not changed. NOTHING IS FITTED and no constant was re-tuned.

    P = M4Levels()                        # or M4Levels("fRn1")
    out = P.predict_levels(theta, lg_nbar)          # theta 4 (LCDM) or 5 (fRn1) parameters; lg_nbar a list of lg number densities

Rule for a pair with a sample beyond the trained edge, SERVED since the user's decision of 2026-11-28 ("yes, use r/r_inf inside
10 Mpc/h for the continuation"; scheme="x", the default): the rule of the lower moments (scripts/vel_m3_levels.py). The emulators
themselves stay on fixed shells; only the continuation uses r / r_infall.
  inside   ln(m / bbar^4) carried at fixed x = r / r_infall: the trained curves are read at the new pair's x (r_infall of the new
           pair from the m10 emulator's continuation, of the trained pairs from the m10 emulator);
  outside  ln m carried at fixed r (bbar^4 multiplied back, so the bias enters only as the abscissa);
  hand-over between 10 and 43 Mpc/h (the taper of the lower moments); a pair without an infall minimum inside 6 Mpc/h takes the
  outside form everywhere.
In both forms, per shell: the line against ln b1 of the new sample through the pairs of the K = 8 sparsest trained samples with
the same partner (least-squares slope, drawn from the edge sample's own curve: `_cont` of the second moments), read at the new
sample's b1. Two new samples: the sum of the two one-sample changes about the edge pair,
    y(new_a, new_b) = y(edge, new_b) + y(new_a, edge) - y(edge, edge).
For fRn1 the abscissa is the LCDM partner's b1 (the bias that divides the f(R) curves), as for the lower moments.
scheme="r" (the FIRST version, kept as an option and as the comparison row of the test): the outside form at every separation
(USER, earlier, on the emulators: "no need for mix r rules, just use one"). It was clearly poorer at 2-10 Mpc/h: a sample one
step beyond a pretended edge at level 17 was off by 9-10 % in m40 against 3-4 % with scheme "x" (first records of the test,
the files without the suffix _rinf).
Imported, not fitted here: the trained curves (fourth-moment emulators), b1 of the trained and of the new samples and the
minimum-separation mask of every requested pair (the m10 emulator's continuation, VelThr.predict_levels).

The constants, taken over from the second and third moments (scripts/vel_msum_mdif_predict.py), and whether they still make sense
on fixed shells:
    EXTRAP_K = 8          the samples that give the slope. No reason to differ: it is a choice about the lever arm in ln b1.
    anchor                the line starts on the edge sample's curve: kept, so a sample just beyond the edge does not jump
                          AWAY FROM THE FIRST SHELLS. At a pair's first shells it DOES jump (independent review of 2026-11-28,
                          fourth-moment report A1, confirmed by the main session): the new sample's r_infall is a little larger
                          (factor 1.0006 at 0.005 dex beyond the edge), the edge curve read at the new x loses its first
                          tabulated shell, and the line is then drawn from denser samples with a long lever arm; the guard and
                          the hold do not act there (they need the edge pair's own value). A sample 0.005 dex beyond the edge
                          against the edge sample: 7 / 8 / 10 fiducial cells off by more than 5 %, all at r = 1.50 Mpc/h,
                          largest 129 / 67 / 77 % (m40 / m22 / m04); at 17 training cosmologies about 1 % of the cells at
                          1.33-1.68 Mpc/h, single cells by factors. Also: where the fixed-x form had no value the fixed-r
                          form was used without a mark (3 and 15 fiducial cells at 1.5-1.7 Mpc/h), a step of up to
                          13 / 80 / 124 % to the next shell. FIXED 2026-11-28 by the edge rule below (USER: "yes to the
                          continuation rule"); edge_rule=False gives the form before it.
    edge rule             (EDGE_RULE; fourth moments only: the second- and third-moment continuations show no jump and are not
                          touched) 1. A trained curve read at the new pair's x may be read up to half a shell inside its first
                          tabulated shell: the first shell's value stands for the whole shell (a shell is a bin average), so a
                          sample just beyond the edge keeps the edge curve as its anchor (`_at_x_first`). 2. No line is drawn
                          from denser samples alone: in either form a shell where the edge sample's own curve has no value gets
                          no continued value (`_cont_edge`); inside the hand-over (r below 43 Mpc/h) a shell where the fixed-x
                          form has no value does not fall back on the fixed-r form. Such a cell takes the edge pair's SERVED
                          value at that shell (tabulated, or its straight line) times the ratio continued / edge pair of the
                          nearest shell outward where the anchored continuation exists (after the guard and the hold, so
                          below the hold radius the ratio is 1), and is marked `held` and `held_edge`. The only fixed-r
                          values left inside the hand-over are those of a pair whose fixed-x form has no value at any shell
                          (a source pair without an infall minimum): marked `fixed_r_fallback`. A cell the rule cannot serve
                          (the edge pair has no served value there, or no anchored shell lies outward) is left to the
                          straight-line rule of the call paths, as before.
    CLIP_B = 4.4          the guard: m within a factor 4.4 of the edge pair's moment AT THE SAME r (`clipped`). The test counts the
                          cells it moves and scores the continuation without it: 3 / 11 / 5 of about 7700 measured cells at the
                          trained edge (LCDM / F5 / F6), 151 of 452,289 and 536 of 829,640 at the training cosmologies' pretended
                          edges; the scores with and without it agree to the digits printed. Kept. Between lg n = -6.5 and -7.38
                          (not testable) it moves about 1 % of the cells: a bound there, not a prediction.
    R_HOLD = 2.12 Mpc/h   a pair of TWO new samples carries the edge pair's moment AT THE SAME r below this separation (`held`). It
                          was set for curves on r / r_infall, where the sum form runs away below about 2 Mpc/h, which is the
                          served form here too. The test scores the continuation without it (row "no hold"): KEPT. Without it
                          two new samples inside 2 Mpc/h are off by 23 / 80 / 81 % (m40 / m22 / m04, LCDM, trained edge)
                          against 16 / 52 / 61 % with it, and by 82 / 85 / 48 % against 12 / 21 / 38 % at a pretended edge at
                          level 17 (F5 at the trained edge is the one case slightly better without: 13 / 29 / 48 against
                          15 / 42 / 45 %).
    LGN_EXTRAP_MIN = -7.38, LGN_EXTRAP_VALIDATED = -6.031 (the sparsest measured level: the reach of the tests).

Coverage: every cell outside the requested pair's minimum separation has a value. Cells the continued curve does not reach (the
trained curves start at their own first tabulated shell) are served by the straight-line rule of the call paths
(vel_m3_levels.fill) and marked.
Returned ([pair, 59] unless noted): m40, m22, m04, ln_<moment>_b4, <moment>_continued_inward, <moment>_bridged, not_covered,
inside_r_min, clipped, held, m10, r_infall [pair], b1, b1_norm, lg_nbar, extrapolated, beyond_validated, clipped_level [sample],
bbar, pair_extrapolated [pair], pair_i, pair_j, r, m10_held, held_edge and fixed_r_fallback (the edge rule's marks; `held` includes
held_edge).
"""
from __future__ import annotations

import os
import sys

import numpy as np

# REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # haloemu: not run
# sys.path.insert(0, REPO)  # haloemu: not run
# sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # haloemu: not run
from .smallscale_model import taper  # noqa: E402  # haloemu: relative import
from . import velthr_extrap as extrap  # noqa: E402  # haloemu: relative import
from .zvelthr_m3_levels import fill  # noqa: E402  # haloemu: relative import
from .zvelthr_m4 import POWER, TARGETS, M4  # noqa: E402  # haloemu: relative import
from .zvelthr_msum_mdif import (CLIP_B, EXTRAP_K, LGN_EXTRAP_MIN, LGN_EXTRAP_VALIDATED, R_HOLD, _at_x, _cont,  # noqa: E402  # haloemu: relative import
                                   r_infall_all)

VERSION = "v2-grid59"          # the files with an f(R) partner
R_INFALL_MAX = 6.0             # Mpc/h: where the infall minimum of m10 is looked for, as for the lower moments
HAND = (10.0, 43.0)            # Mpc/h: the hand-over of the lower moments
SCHEME = "x"                   # the served rule (USER 2026-11-28); "r": the first version, fixed r at every separation
EDGE_RULE = True               # the edge rule of the module description (USER 2026-11-28, after the independent review, finding A1)


def _at_x_first(y, rin_src, rin_tgt, lr):
    """`_at_x` of the second moments (a source pair's curve y(r) read at the target pair's x = r / r_infall), except that the curve
    may be read up to half a shell inside its first tabulated shell, where it returns that shell's value (edge rule, part 1)."""
    g = np.isfinite(y)
    if not (np.isfinite(rin_src) and np.isfinite(rin_tgt)) or g.sum() < 4:
        return np.full(y.size, np.nan)
    xs, xt = lr[g] - np.log(rin_src), lr - np.log(rin_tgt)
    out = np.interp(xt, xs, y[g], left=np.nan, right=np.nan)
    i0 = int(np.flatnonzero(g)[0])
    half = 0.5 * (lr[i0 + 1] - lr[i0]) if i0 + 1 < lr.size else 0.0
    out[(xt < xs[0]) & (xt >= xs[0] - half)] = y[i0]
    return out


def _cont_edge(Ys, lb, lbn, anchor: bool = True):
    """`_cont` of the second moments, with no value at a shell where the edge sample's own row (the last) has none: no line from
    denser samples alone (edge rule, part 2)."""
    return np.where(np.isfinite(Ys[-1]), _cont(Ys, lb, lbn, anchor), np.nan)


class M4Levels:
    def __init__(self, gravity: str = "LCDM", version: str = VERSION, key: float = None):
        if gravity not in ("LCDM", "fRn1"):
            raise ValueError(f"gravity is 'LCDM' or 'fRn1', got {gravity!r}")
        self.gravity, self.version = gravity, version
        self.key = 0.25 if key is None else round(float(key), 2)            # a redshift of December 2026 (M4, M4fR); None: z = 0.25
        if gravity == "LCDM":
            self.P = M4(version=version, key=key)
            self.m10_norm = None
        else:
            self.P = M4("fRn1", version=version, key=key)
            self.m10_norm = self.P.lcdm.m10                                 # the LCDM partner's bias divides the f(R) curves
        self.m10, self.r, self.pi, self.pj = self.P.m10, self.P.r, self.P.pi, self.P.pj
        assert self.pi.size == 406 and np.array_equal(self.P.rows, np.arange(406)), "the continuation needs a file trained on all 28 samples"

    def predict(self, theta) -> dict:
        return self.P.predict(theta)

    def _base(self, theta):
        """The trained 406 pairs at theta: the m10 emulator's output, the bias that divides the curves, r_infall, and the tabulated
        y = ln(m / bbar^4) of the three moments BEFORE the minimum-separation mask and without the straight-line fills."""
        theta = np.asarray(theta, float)
        n = 4 if self.gravity == "LCDM" else 5
        if theta.shape != (n,):
            raise ValueError(f"{self.gravity}: theta has {n} entries, got shape {theta.shape}")
        o = self.m10.predict(theta)
        m10, b1 = np.asarray(o["m10"], float), np.asarray(o["b1"], float)
        bn = b1 if self.m10_norm is None else np.asarray(self.m10_norm.predict(theta[:4])["b1"], float)
        ln = {k: np.asarray(self.P._eval(k, theta), float) for k in TARGETS}
        self._inside_t = np.asarray(o["inside_r_min"], bool)               # the trained pairs' minimum-separation mask (edge rule)
        return theta, m10, bn, r_infall_all(m10, self.r, R_INFALL_MAX), ln

    def predict_levels(self, theta, lg_nbar, k: int = EXTRAP_K, edge: int = None, clip: float = CLIP_B, anchor: bool = True,
                       hold: tuple = R_HOLD, scheme: str = SCHEME, edge_rule: bool = None) -> dict:
        if scheme not in ("r", "x"):
            raise ValueError("scheme is 'x' (served: fixed r / r_infall inside, fixed r outside) or 'r' (the first version: fixed r everywhere)")
        if self.key != 0.25:              # a redshift of December 2026: served down to the tested density (user 2026-12-21, after
            from .zvelthr_zpredict import refuse_untested       # scripts/z_vel_massextrap_test_higher.py); the record is attached below  # haloemu: relative import
            refuse_untested(self.key, lg_nbar, "the fourth moments")
        lg = np.atleast_1d(np.asarray(lg_nbar, float))
        if lg.ndim != 1:
            raise ValueError(f"lg_nbar is a list of number densities (one dimension), got shape {lg.shape}")
        edge_rule = EDGE_RULE if edge_rule is None else bool(edge_rule)
        theta, m10_t, b1_t, rin_t, ln_t = self._base(theta)
        at_x, cont = (_at_x_first, _cont_edge) if edge_rule else (_at_x, _cont)
        # the trained pairs as they are SERVED: tabulated, or the straight line of the call path (edge rule, part 2)
        served_t = {t: fill(ln_t[t], ~self._inside_t, self.r)[0] for t in TARGETS} if edge_rule else None
        lg_tr = np.asarray(self.m10.lg_nbar, float)
        c, new = extrap.clip_levels(lg, lg_tr, LGN_EXTRAP_MIN)
        e = int(np.argmin(lg_tr)) if edge is None else int(edge)
        new = new | (c > e)
        kw = {} if self.key == 0.25 else {"continuation": "rule"}        # the continuation of z = 0.25 inside this class (ptbb.velthr.zmeasured)
        ol = self.m10.predict_levels(theta, lg, **kw)
        m10, b1_own, qi, qj = np.asarray(ol["m10"], float), np.asarray(ol["b1"], float), np.asarray(ol["pair_i"]), np.asarray(ol["pair_j"])
        b1 = b1_own if self.m10_norm is None else np.asarray(self.m10_norm.predict_levels(theta[:4], lg, **kw)["b1"], float)
        K = np.arange(e - k + 1, e + 1)
        lb4_t = POWER * np.log(0.5 * (b1_t[self.pi] + b1_t[self.pj]))      # ln bbar^4 of the trained pairs
        lb, lbn = np.log(b1_t[K]), np.log(b1)
        pid = np.full((lg_tr.size, lg_tr.size), -1, int)
        pid[self.pi, self.pj] = pid[self.pj, self.pi] = np.arange(self.pi.size)
        lr, w = np.log(self.r), taper(self.r, HAND)
        rin = r_infall_all(m10, self.r, R_INFALL_MAX)
        ln = {t: np.full(m10.shape, np.nan) for t in TARGETS}
        pnew = new[qi] | new[qj]
        clipped, held = np.zeros(m10.shape, bool), np.zeros(m10.shape, bool)
        held_edge, fixed_r_fallback = np.zeros(m10.shape, bool), np.zeros(m10.shape, bool)
        ce = np.minimum(c, e)                                              # the edge sample of each requested one
        r_hold = (0.0, 0.0) if hold is None else tuple(float(x) for x in hold)
        for q in range(qi.size):
            a, b = int(qi[q]), int(qj[q])
            if not pnew[q]:
                p = pid[c[a], c[b]]
                rin[q] = rin_t[p]
                for t in TARGETS:
                    ln[t][q] = ln_t[t][p]
                continue
            if new[a] and not new[b]:
                a, b = b, a                                                # b is the new sample (or both are)
            pe = pid[ce[qi[q]], ce[qj[q]]]                                 # the edge pair: every new sample replaced by the edge sample
            hq = self.r < r_hold[1 if new[a] else 0]                       # shells that carry the edge pair's moment
            lb4_q = POWER * np.log(0.5 * (b1[qi[q]] + b1[qj[q]]))          # ln bbar^4 of the requested pair
            for t in TARGETS:

                def carry(fixed_x, m_itself):
                    """the continued y of the pair; m_itself: the line is drawn through ln m, not y"""
                    def src(l, m):
                        p = pid[l, m]
                        return (at_x(ln_t[t][p], rin_t[p], rin[q], lr) if fixed_x else ln_t[t][p]) + (lb4_t[p] if m_itself else 0.0)
                    if not new[a]:
                        y_ = cont(np.array([src(c[a], m) for m in K]), lb, lbn[b], anchor)
                    else:
                        y_ = (cont(np.array([src(e, m) for m in K]), lb, lbn[b], anchor)
                              + cont(np.array([src(m, e) for m in K]), lb, lbn[a], anchor) - src(e, e))
                    return y_ - (lb4_q if m_itself else 0.0)

                y = carry(False, True)                                     # the outside form: fixed r
                if scheme == "x" and np.isfinite(rin[q]):                  # served: fixed x inside, handed over to fixed r at 10-43 Mpc/h
                    yx = carry(True, False)
                    both = np.isfinite(yx) & np.isfinite(y)
                    if not edge_rule:                                      # the form before the edge rule
                        y = np.where(both, w * yx + (1 - w) * y, np.where(np.isfinite(y), y, yx))
                    elif np.isfinite(yx).any():                            # inside the hand-over a missing fixed-x value is not
                        y = np.where(both, w * yx + (1 - w) * y,           # replaced by the fixed-r one: left open for part 2
                                     np.where(w <= 0.0, y, np.where((w >= 1.0) & np.isfinite(yx), yx, np.nan)))
                    else:                                                  # no fixed-x value at any shell: fixed r, marked
                        fixed_r_fallback[q] |= (w > 0.0) & np.isfinite(y)
                ye = ln_t[t][pe] + lb4_t[pe] - lb4_q                       # the edge pair's ln m at the same r (as y of this pair)
                if clip is not None:                                       # m within a factor clip of the edge pair's
                    yc = np.where(np.isfinite(ye), np.clip(y, ye - np.log(clip), ye + np.log(clip)), y)
                    clipped[q] |= np.isfinite(y) & (yc != y) & ~hq
                    y = yc
                hh = hq & np.isfinite(ye)
                y = np.where(hh, ye, y)
                held[q] |= hh
                if edge_rule:                                              # part 2: the edge pair's served value times the ratio
                    yef = served_t[t][pe] + lb4_t[pe] - lb4_q              # continued / edge pair of the nearest anchored shell outward
                    ok = np.flatnonzero(np.isfinite(y) & np.isfinite(yef))
                    y = np.array(y, float)
                    for kk in np.flatnonzero(~np.isfinite(y) & np.isfinite(yef)):
                        j = ok[ok > kk]
                        if j.size:
                            y[kk] = yef[kk] + (y[j[0]] - yef[j[0]])
                            held_edge[q, kk] = True
                ln[t][q] = y
        inside = np.asarray(ol["inside_r_min"], bool)
        has = ~inside
        bbar = 0.5 * (b1[qi] + b1[qj])
        out = {"r": self.r, "pair_i": qi, "pair_j": qj, "lg_nbar": lg, "b1": b1_own, "b1_norm": b1, "bbar": bbar, "r_infall": rin, "m10": m10,
               "inside_r_min": inside, "scheme": scheme}
        miss = np.zeros(has.shape, bool)
        for t in TARGETS:
            y, inw, mid = fill(ln[t], has, self.r)
            out[f"ln_{t}_b4"], out[t] = y, np.exp(y) * bbar[:, None] ** POWER
            out[f"{t}_continued_inward"], out[f"{t}_bridged"] = inw, mid
            miss |= has & ~np.isfinite(y)
        fin = np.isfinite(out[TARGETS[0]])
        out.update({"not_covered": miss, "extrapolated": new, "pair_extrapolated": pnew, "clipped_level": c,
                    "beyond_validated": lg < LGN_EXTRAP_VALIDATED - extrap.LGN_TOL, "clipped": clipped & fin, "held": (held | held_edge) & fin,
                    "held_edge": held_edge & fin, "fixed_r_fallback": fixed_r_fallback & fin, "edge_rule": edge_rule,
                    "m10_held": np.asarray(ol["held"], bool) if "held" in ol else np.zeros(m10.shape, bool)})
        if self.key != 0.25:
            from .zvelthr_zpredict import continuation_record  # haloemu: relative import
            out["validity"] = continuation_record(self.key, "fourth")
        return out
