# Copied from ptbackbone scripts/vel_m3_levels.py (commit 5664a08, sha256 dcff6e65049b298ca75bce3c12f8a1fad32b33338b025d3bfdd88abbb4028e31) for haloemu's pairwise-velocity emulators at the
# redshifts 0.50, 0.75, 1.00 (haloemu/properties/pt_backbone/zvelthr_m3_levels.py; 2026-12-21). Only the import lines marked below were changed (relative imports inside this subpackage) and the 3 lines that put ptbackbone's folders on sys.path are commented out (marked '# haloemu: not run'); nothing else was edited.
# Origin: <data>/ptbackbone (branch master).
# haloemu also holds an OLDER copy of this file, velthr_m3_levels.py (commit 9430c94, sha256 3ea8843f1bc54e931f1a0e2d11eb68b4131a80f6745f233c8fe278be667aedf6): the z = 0.25 entries
# were released with it and run on it, and it is left as it is, so that no z = 0.25 answer can change. This copy serves the
# redshifts 0.50, 0.75 and 1.00 only.
# ---- end of the header written for haloemu; below it the file is ptbackbone's but for the marked lines ----
"""The third-moment emulators (scripts/vel_m3_predict.py: M3, the saved file of the default version trained on all 68 cosmologies:
v2-grid59 since 2026-11-28, commit 5a84870; v1-grid59 by name) for any list
of samples, with the continuation to samples sparser than the trained edge (lg n = -5.542) down to lg n = -7.38 (USER 2026-11-28:
"mass or threshold extrapolation (continuation) ... needed" for the galaxy comparison of c12 and c30). Nothing is fitted.
fRn1 (2026-11-28): M3Levels("fRn1"), theta5; the trained curves are the f(R) ones (LCDM + emulated difference), m10, r_infall and
the minimum separation come from the fRn1 m10 emulator's continuation, and the bias that divides the curves and measures the line
is the LCDM twin's, also for a new sample (as MsumMdif does with --norm lcdm). The LCDM call is unchanged.

    P = M3Levels()
    out = P.predict_levels(theta, lg_nbar)        # theta = (Omega_m, h, n_s, S_8); every pair i <= j of the samples lg_nbar

The rule is that of the second-moment emulators (scripts/vel_msum_mdif_predict.py: MsumMdif.predict_levels), carried over to
y30 = ln(-m30 / bbar^3) and y12 = ln(-m12 / bbar^3), bbar = (b1_i + b1_j) / 2:
  CARRIED OVER UNCHANGED (imported: _cont, _at_x, EXTRAP_K = 8, CLIP_B = 4.4, R_HOLD = (0, 2.12), LGN_EXTRAP_MIN = -7.38,
  LGN_EXTRAP_VALIDATED = -6.031, ptbb.velthr.extrap.clip_levels; the loop over the pairs is a copy of the served branch):
    m10, b1, the minimum separation and r_infall of every requested pair from the m10 emulator's own predict_levels;
    a pair with one new sample: a straight line in ln b1 of the new sample at a fixed partner, least-squares slope over the 8
      sparsest trained samples, drawn from the edge sample's own curve; inside, y at fixed x = r / r_infall; outside, ln(-m)
      itself at fixed r; the emulators' hand-over (10-43 Mpc/h) between; without an r_infall the outside form everywhere;
    a pair of two new samples: the sum of the two one-sample changes from the edge pair;
    hold: a pair of two new samples carries the edge pair's moment at the same r below 2.12 Mpc/h (R_HOLD; `held`);
    guard: elsewhere the continued moment stays within a factor 4.4 of the edge pair's at the same r (`clipped`);
    edge (tests): pretend the trained edge is this level.
  CHANGED:
    the power of the bias, 3 for 2 (y is the moment over bbar^3; ln(-m) = y + 3 ln bbar);
    the sign (the moments are negative: the logarithms are of -m; the guard and the hold act on -m);
    the trained curves are those of M3 (compose3: an x-grid pair without an infall minimum is served on fixed shells, so it has a
      curve below 10 Mpc/h where the second-moment call has none);
    the shells of a requested pair outside its minimum separation and inside its first value: the straight line in ln r through
      its first two values, for EVERY pair (marked `<moment>_continued_inward`; M3's rule, copied from compose3), so that no cell
      outside the minimum separation is left without a value;
    only the served form is kept (no 'blend' / 'x' / 'r' variants, no 'line' form for two new samples);
    no central moments are rebuilt here (c30 and c12 need m10, c20 and c02 of the same pairs: the caller's business).
  NOT VALIDATED, as for the second moments: lg n below -6.031 (no halo pairs are measured there; `beyond_validated`), and the
  constants (8 samples, 2.12 Mpc/h, 4.4) were chosen on the second moments and are not re-tuned here; the test is
  scripts/vel_m3_massextrap_test.py.

Returned ([pair, 59] unless noted; NaN = no value): m30, m12, ln_m30_b3, ln_m12_b3, m10, r_infall [pair], b1 [sample], bbar [pair],
pair_i, pair_j, lg_nbar, r, inside_r_min, not_covered, no_infall_minimum [pair], <moment>_continued_inward, <moment>_bridged,
<moment>_on_fixed_shells (trained pairs), extrapolated [sample], pair_extrapolated [pair], clipped_level [sample], beyond_validated
[sample], clipped, held, m10_held.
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
from .zvelthr_m3 import M3, TARGETS, compose3  # noqa: E402  # haloemu: relative import
from .zvelthr_msum_mdif import (CLIP_B, EXTRAP_K, LGN_EXTRAP_MIN, LGN_EXTRAP_VALIDATED, R_HOLD, _at_x, _cont,  # noqa: E402  # haloemu: relative import
                                   r_infall_all)

POWER = 3


def fill(y, has, r):
    """y [pair, shell] blanked outside `has`; the cells of `has` without a value inside a pair's first value take the straight line
    in ln r through its first two values, those between two values the straight line between them (copied from compose3).
    Returns (y, continued_inward, bridged)."""
    lr, ar = np.log(r), np.arange(r.size)
    y = np.where(has, y, np.nan)
    inward, bridged = np.zeros(y.shape, bool), np.zeros(y.shape, bool)
    for p in np.flatnonzero((has & ~np.isfinite(y)).any(1)):
        f = np.flatnonzero(np.isfinite(y[p]))
        if f.size < 2:
            continue
        gap = has[p] & ~np.isfinite(y[p])
        inw, mid = gap & (ar < f[0]), gap & (ar > f[0]) & (ar < f[-1])
        y[p, mid] = np.interp(lr[mid], lr[f], y[p, f])
        y[p, inw] = y[p, f[0]] + (y[p, f[1]] - y[p, f[0]]) / (lr[f[1]] - lr[f[0]]) * (lr[inw] - lr[f[0]])
        inward[p], bridged[p] = inw, mid
    return y, inward, bridged


class M3Levels(M3):
    def __init__(self, gravity: str = "LCDM", path: str = None, path_fr: str = None, version: str = "v2-grid59", key: float = None):
        super().__init__(gravity, path, path_fr, version, key=key)          # key: a redshift of December 2026 (M3); None: z = 0.25
        assert self.pi.size == 406 and np.array_equal(self.rows, np.arange(406)), "the continuation needs a file trained on all 28 samples"

    def _base(self, theta):
        """The trained 406 pairs at theta: the m10 emulator's output, r_infall, y of both moments BEFORE the minimum-separation mask
        and without the straight-line fills (the emulated curves, as far as the blocks reach), the cells served on fixed shells."""
        theta = np.asarray(theta, float)
        if theta.shape != ((4,) if self.diff is None else (5,)):
            raise ValueError(f"{self.gravity}: theta has {4 if self.diff is None else 5} entries, got shape {theta.shape}")
        o = self.m10.predict(theta)
        m10, b1 = np.asarray(o["m10"], float), np.asarray(o["b1"], float)
        rin = r_infall_all(m10, self.r, self.r_infall_max)
        every = np.ones(m10.shape, bool)
        ln, onfix = {}, {}
        for k in TARGETS:
            y, fl = compose3(lambda b, k=k: self._eval(k, b, theta), self.L, rin, every, self.inward)
            ln[k] = np.where(fl["continued_inward"] | fl["bridged"] | fl["inward_fixed_shells"], np.nan, y)
            onfix[k] = fl["on_fixed_shells"]
        return theta, o, m10, self.norm_bias(theta, b1), rin, ln, onfix

    def predict_levels(self, theta, lg_nbar, k: int = EXTRAP_K, edge: int = None, clip: float = CLIP_B, anchor: bool = True,
                       hold: tuple = R_HOLD) -> dict:
        if self.key != 0.25:              # a redshift of December 2026: served down to the tested density (user 2026-12-21, after
            from .zvelthr_zpredict import refuse_untested       # scripts/z_vel_massextrap_test_higher.py); the record is attached below  # haloemu: relative import
            refuse_untested(self.key, lg_nbar, "the third moments")
        lg = np.atleast_1d(np.asarray(lg_nbar, float))
        if lg.ndim != 1:
            raise ValueError(f"lg_nbar is a list of number densities (one dimension), got shape {lg.shape}")
        theta, o, m10_t, b1_t, rin_t, ln_t, onfix_t = self._base(theta)
        lg_tr = np.asarray(self.m10.lg_nbar, float)
        c, new = extrap.clip_levels(lg, lg_tr, LGN_EXTRAP_MIN)
        e = int(np.argmin(lg_tr)) if edge is None else int(edge)
        new = new | (c > e)
        kw = {} if self.key == 0.25 else {"continuation": "rule"}        # the continuation of z = 0.25 inside this class (ptbb.velthr.zmeasured)
        ol = self.m10.predict_levels(theta, lg, **kw)
        m10, b1_own, qi, qj = np.asarray(ol["m10"], float), np.asarray(ol["b1"], float), np.asarray(ol["pair_i"]), np.asarray(ol["pair_j"])
        # the bias of the requested samples that divides the curves and measures the line: the gravity's own for LCDM, the LCDM
        # twin's for fRn1 (as MsumMdif: its `bn`)
        b1 = b1_own if self.diff is None else np.asarray(self.m10_lcdm.predict_levels(theta[:4], lg, **kw)["b1"], float)
        K = np.arange(e - k + 1, e + 1)
        lb3_t = POWER * np.log(0.5 * (b1_t[self.pi] + b1_t[self.pj]))      # ln bbar^3 of the trained pairs
        lb, lbn = np.log(b1_t[K]), np.log(b1)
        pid = np.full((lg_tr.size, lg_tr.size), -1, int)
        pid[self.pi, self.pj] = pid[self.pj, self.pi] = np.arange(self.pi.size)
        lr, w = np.log(self.r), taper(self.r, tuple(self.L["hand"]))
        rin = r_infall_all(m10, self.r, self.r_infall_max)
        P_IN = set(int(p) for p in self.L["P_IN"])
        ln = {t: np.full(m10.shape, np.nan) for t in TARGETS}
        onfix = {t: np.zeros(m10.shape, bool) for t in TARGETS}
        pnew = new[qi] | new[qj]
        no_min = np.zeros(qi.size, bool)
        clipped, held = np.zeros(m10.shape, bool), np.zeros(m10.shape, bool)
        ce = np.minimum(c, e)                                              # the edge sample of each requested one
        r_hold = (0.0, 0.0) if hold is None else tuple(float(x) for x in hold)
        for q in range(qi.size):
            a, b = int(qi[q]), int(qj[q])
            if not pnew[q]:
                p = pid[c[a], c[b]]
                rin[q] = rin_t[p]
                no_min[q] = (p in P_IN) and not np.isfinite(rin_t[p])
                for t in TARGETS:
                    ln[t][q], onfix[t][q] = ln_t[t][p], onfix_t[t][p]
                continue
            if new[a] and not new[b]:
                a, b = b, a                                                # b is the new sample (or both are)
            pe = pid[ce[qi[q]], ce[qj[q]]]                                 # the edge pair: every new sample replaced by the edge sample
            no_min[q] = (int(pe) in P_IN) and not np.isfinite(rin[q])      # (the outside form at every separation then)
            hq = self.r < r_hold[1 if new[a] else 0]                       # shells that carry the edge pair's moment
            lb3_q = POWER * np.log(0.5 * (b1[qi[q]] + b1[qj[q]]))          # ln bbar^3 of the requested pair
            for t in TARGETS:

                def carry(fixed_x, m_itself):
                    """the continued y of the pair; m_itself: the line is drawn through ln(-m), not y"""
                    def src(l, m):
                        p = pid[l, m]
                        return (_at_x(ln_t[t][p], rin_t[p], rin[q], lr) if fixed_x else ln_t[t][p]) + (lb3_t[p] if m_itself else 0.0)
                    if not new[a]:
                        y_ = _cont(np.array([src(c[a], m) for m in K]), lb, lbn[b], anchor)
                    else:
                        y_ = (_cont(np.array([src(e, m) for m in K]), lb, lbn[b], anchor)
                              + _cont(np.array([src(m, e) for m in K]), lb, lbn[a], anchor) - src(e, e))
                    return y_ - (lb3_q if m_itself else 0.0)

                yr = carry(False, True)
                if not np.isfinite(rin[q]):
                    y = yr
                else:
                    yx = carry(True, False)
                    both = np.isfinite(yx) & np.isfinite(yr)
                    y = np.where(both, w * yx + (1 - w) * yr, np.where(np.isfinite(yr), yr, yx))
                ye = ln_t[t][pe] + lb3_t[pe] - lb3_q                       # the edge pair's ln(-m) at the same r (as y of this pair)
                if clip is not None:                                       # -m within a factor clip of the edge pair's
                    yc = np.where(np.isfinite(ye), np.clip(y, ye - np.log(clip), ye + np.log(clip)), y)
                    clipped[q] |= np.isfinite(y) & (yc != y) & ~hq
                    y = yc
                hh = hq & np.isfinite(ye)
                y = np.where(hh, ye, y)
                held[q] |= hh
                ln[t][q] = y
        inside = np.asarray(ol["inside_r_min"], bool)
        has = ~inside
        bbar = 0.5 * (b1[qi] + b1[qj])
        out = {"r": self.r, "pair_i": qi, "pair_j": qj, "lg_nbar": lg, "b1": b1_own, "b1_norm": b1, "bbar": bbar, "r_infall": rin, "m10": m10, "inside_r_min": inside}
        miss = np.zeros(has.shape, bool)
        for t in TARGETS:
            y, inw, mid = fill(ln[t], has, self.r)
            out[f"ln_{t}_b3"], out[t] = y, -np.exp(y) * bbar[:, None] ** POWER
            out[f"{t}_continued_inward"], out[f"{t}_bridged"], out[f"{t}_on_fixed_shells"] = inw, mid, onfix[t] & has
            miss |= has & ~np.isfinite(y)
        fin = np.isfinite(out[TARGETS[0]])
        out.update({"not_covered": miss, "no_infall_minimum": no_min, "extrapolated": new, "pair_extrapolated": pnew, "clipped_level": c,
                    "beyond_validated": lg < LGN_EXTRAP_VALIDATED - extrap.LGN_TOL, "clipped": clipped & fin, "held": held & fin,
                    "m10_held": np.asarray(ol["held"], bool) if "held" in ol else np.zeros(m10.shape, bool)})
        if self.key != 0.25:
            from .zvelthr_zpredict import continuation_record  # haloemu: relative import
            out["validity"] = continuation_record(self.key, "third")
        return out
