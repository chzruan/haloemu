# Copied from ptbackbone ptbb/velthr/extrap.py (branch master, commit 49ffc07, sha256 443293c4e42e700f7d3a18823e3fb2dbd61614a26c2b5f3c1c6d29c2552de159) for haloemu's pt threshold velocity emulators
# (haloemu/properties/pt_backbone/velthr_extrap.py; the changes that followed the independent review of the m10 emulator velthr-m10-v6-grid59, 2026-11-25). Only the import lines marked below were changed (relative
# imports inside this subpackage); nothing else was edited. Origin: ptbackbone.
# The copy it replaces was of commit 0f0c682 (the transplant of 2026-11-23).
# The served form is extrapolate() with SERVED: it calls carry(), whose slope branch (compose_pairs on the 406 trained pairs, then
# slope_carry; for an emulator with the large-scale correction: on the curves without it, the edge pair's ratio applied afterwards) is
# what is served. The other schemes of carry() and SCHEMES are ptbackbone's test candidates; haloemu does not call them.
"""Mass extrapolation of the threshold velocity emulators (velthr v5: m10, c20, c02) to samples sparser than the trained edge
(lg n < -5.542), after the scheme of the threshold xi_hh emulator (ptbb.smallscale.predict.XiHH.predict_levels; reports/EMU_thr_extrap.md
sections 6-8):

  step 1  b1 of a new level: the Tinker-anchored rule of ptbb.emu.thrext with the abundance-matched mass cut, joined to the bias emulator
          at the edge (ptbb.smallscale.predict.EXTRAP_RULE; the same b1 the xi_hh extrapolation uses); alpha0 held;
  step 2  the moment of a pair (i, j) with a member beyond the edge: the emulator's curve of the CLIPPED pair (c(i), c(j)), c = the level
          clipped to the edge, carried to the new biases by one of SCHEMES (all at every r; the nuisance's per-level values and D of
          the clipped pair held):
            hold       M_c (no bias dependence; the baseline)
            recompose  the velthr composition T (M_ref + S D_c) + (1 - T) M_PT at the new biases (M_ref and M_PT re-evaluated,
                       the D of the clipped pair and the per-level nuisance values of the clipped levels held): the analogue of
                       xi_hh's "hold-A"
            pt-shift   M_c + M_PT(b) - M_PT(b_c)          (the one-loop backbone's change, the nuisance held)
            lin-shift  M_c + M_G(b) - M_G(b_c)            (the Gaussian linear-theory moment's change)
            lin-scale  M_c x M_G(b) / M_G(b_c)            (the analogue of xi_hh's "scale": xi_c x b_i b_j / (b_c(i) b_c(j)))
            pw-scale   m10 only: m10_c x (b_i + b_j) / (b_c(i) + b_c(j)) x (1 + xi_c) / (1 + xi)   (pair conservation: the
                       pair-weighted mean velocity m10 (1 + xi) is linear in the biases; xi of both pairs from the xi_hh emulator and
                       its mass extrapolation)
          M_G, the Gaussian (linear) pair-weighted moments, u = aHf, v_m = -(2/3) u <r xibar_lin>, X = b_i b_j <xi_lin>:
            m10_G = (b_i + b_j) / 2 v_m / (1 + X)
            c20_G = 2u^2 <sigma_u^2 - psi_r> + (b_i b_j v_m^2 / 2) / (1 + X) - m10_G^2
            c02_G = 2u^2 <sigma_u^2 - psi_perp>    (no bias dependence at this order: lin-shift and lin-scale are hold for c02)
          (<Dv_r (1 + b_i d_1)(1 + b_j d_2)> = (b_i + b_j) v_m / 2 and <Dv_r^2 (1 + b_i d_1)(1 + b_j d_2)> = sigma_12^2 (1 + X) +
          2 b_i b_j (v_m / 2)^2 for Gaussian fields; the tables' bin averages multiplied as they are.)
            slope-k    (amendment 1 of the test) the emulator's own moment continued in ln b1 of the new member, the exponent measured
                       over the k sparsest trained levels up to the edge at a fixed partner (two new members: along one, then the
                       other): ln|M| linear in ln b1 where M keeps its sign over the k levels, M linear in ln b1 elsewhere (slope_carry;
                       the "slope-k" candidate of scripts/smallscale_pilot_massextrap.py)
  SERVED (extrapolate(), ptbb.velthr.predict.VelThr.predict_levels): slope-4 for m10 and c20, slope-8 for c02, chosen by the rule of
  scripts/vel_massextrap_test.py. Since the guard of 2026-11-20 (reports/VEL_thr_MASSEXTRAP_GUARD_20261120.md, Part C; the form of
  2026-11-18 ran away below 5 h^-1 Mpc away from the fiducials):
    hold   the edge pair's value in the bins below the pair's hold radius: R_HOLD[moment] (2.12 h^-1 Mpc) with one new member,
           R_HOLD_TWO[moment] with two (5.04 h^-1 Mpc for c20 and c02, 2.12 for m10);
    clip   in the other bins the continuation's ratio to the edge pair is kept inside [1 / B, B], B = CLIP_B[moment] per class (twice
           the measured data's extreme of that ratio over 0.49 dex); a sign change is clipped to M_edge / B.
  The sparsest density served is per moment (ptbb.velthr.predict.LGN_EXTRAP_MIN_BY_MOMENT, passed to clip_levels): -6.031 for c20 and
  c02 (validated there), -7.38 for m10 since 2026-11-23 (a mass cut of 10^15 at the fiducials; validated to -6.031 only, beyond it
  checked at the three fiducials and accepted by the user, not validated: the docstring of ptbb.velthr.predict).
  Every scheme built on linear or one-loop
  theory misses the growth of m10 with the bias at 2-30 h^-1 Mpc by 8-10 % per 0.5 dex (reports/VEL_thr_MASSEXTRAP_20261118.md).

Pairs are given on any list of levels: b [n_level] the biases, (pi, pj) the pairs, (ci, cj) the clipped trained levels (0 ... 27) of
their members. With b = b1E at the trained levels and ci = pi, cj = pj, compose_pairs() is Saved.predict() (tests/test_velthr_extrap.py).
"""
from __future__ import annotations

import numpy as np

from .thrbias import beta_of  # haloemu: relative import
from . import velthr_model as model  # haloemu: relative import
from . import velthr_pipeline as pipeline  # haloemu: relative import
from .velthr_emulator import Saved, coefficients, expand  # haloemu: relative import

SCHEMES = ("hold", "recompose", "pt-shift", "lin-shift", "lin-scale", "pw-scale", "slope-4", "slope-8")
LGN_TOL = 3e-3                       # a requested density within this of a trained level IS that level (XiHH.predict_levels)


def clip_levels(lgn, lgn_train, lgn_min=None):
    """(c [n] the trained level index of each requested density, new [n] beyond the trained edge). A density inside the trained range
    must be one of the trained levels (the emulators have curves at the 28 levels only). A density more than LGN_TOL below lgn_min
    (the sparsest density served) is refused."""
    lgn = np.atleast_1d(np.asarray(lgn, float))
    lt = np.asarray(lgn_train, float)
    if not np.all(np.isfinite(lgn)):
        raise ValueError(f"lg n must be finite, got {lgn}")
    edge = float(lt.min())
    new = lgn < edge - LGN_TOL
    c = np.empty(lgn.size, int)
    for k, x in enumerate(lgn):
        if new[k]:
            if lgn_min is not None and x < lgn_min - LGN_TOL:
                raise ValueError(f"lg n = {x} is below the sparsest density served ({lgn_min})")
            c[k] = int(np.argmin(lt))
        else:
            j = int(np.argmin(np.abs(lt - x)))
            if abs(lt[j] - x) > LGN_TOL:
                raise ValueError(f"lg n = {x} is inside the trained range but not one of the 28 trained levels (nearest {lt[j]:.3f})")
            c[k] = j
    return c, new


def _layout(sv: Saved) -> model.Layout:
    return model.Layout.of(sv.settings)


def pt_pairs(moment, tb, b, alpha0, nuis, L: model.Layout, pi, pj, ci, cj):
    """M_PT [pair, nb] of pairs (pi, pj) of levels with biases b, the per-level nuisance values of the clipped levels (ci, cj)."""
    nuis = np.asarray(nuis, float)
    X00, B10, C10 = model.parts10(tb, b, alpha0, pi, pj)
    al = L.alpha10_levels(nuis)
    m10 = ((1.0 + float(nuis[0])) * B10 + (0.5 * (al[ci] + al[cj]))[:, None] * C10[None]) / X00
    if moment == "m10":
        return m10
    if L.s0 == "structured":
        raise NotImplementedError("the structured a_s0 (a v4 candidate) is not served")
    X00, B, Z, C0, C2 = model.parts2(tb, b, alpha0, pi, pj, moment)
    _, s0, a2, p = model.split2(nuis, L)
    out = (B + (0.5 * (s0[ci] + s0[cj]))[:, None] * C0[None] + a2 * C2[None] - Z[:, None] + (p[ci] + p[cj])[:, None]) / X00
    return out - m10 ** 2 if moment == "c20" else out


def lin_pairs(moment, tb, b, nuis, L: model.Layout, pi, pj, ci, cj, plateau: bool):
    """M_lin [pair, nb] of model.lin on any pairs (the plateaus of the clipped levels where the settings add them)."""
    if moment == "m10":
        return model.m10_lin(tb, b, pi, pj)
    base = np.broadcast_to(tb.lin[moment][None], (np.size(pi), tb.lin[moment].size)).copy()
    if not plateau:
        return base
    p = model.split2(nuis, L)[3]
    bi, bj = np.asarray(b)[pi][:, None], np.asarray(b)[pj][:, None]
    return base + (p[ci] + p[cj])[:, None] / (1.0 + bi * bj * tb.lin["xi"][None])


def gaussian(moment, tb, b, pi, pj):
    """M_G [pair, nb], the Gaussian linear-theory pair-weighted moment (module docstring)."""
    b = np.asarray(b, float)
    bi, bj = b[pi][:, None], b[pj][:, None]
    vm = -(2.0 / 3.0) * tb.u * tb.lin["rxibar"][None]
    X = bi * bj * tb.lin["xi"][None]
    m10 = 0.5 * (bi + bj) * vm / (1.0 + X)
    if moment == "m10":
        return m10
    if moment == "c20":
        return tb.lin["c20"][None] + 0.5 * bi * bj * vm ** 2 / (1.0 + X) - m10 ** 2
    return np.broadcast_to(tb.lin["c02"][None], m10.shape).copy()


def d_centres(sv: Saved, th, K=None):
    """(D at the fit-bin centres [406, NF] with NaN where not emulated set to 0, the not-emulated mask [406, NF]) of the saved emulator."""
    if sv.hybrid:
        D = sv.em.predict(th, K or sv.K)[0]
        nan = ~np.isfinite(D)
        return np.where(nan, 0.0, D), nan
    return expand(sv.em.predict(th, K or sv.K)[0], sv.keep, sv.k0), ~sv.keep


def compose_pairs(sv: Saved, th, tb, b, alpha0, G: dict, pi, pj, ci, cj, tb_twin=None, K=None) -> dict:
    """The velthr composition T (M_ref + S D) + (1 - T) M_PT [pair, nb] on pairs of any levels: biases b at (pi, pj), the per-level
    nuisance values and D of the clipped trained pair (ci, cj). Returns M, pt, ref and below_floor (the clipped pair's cells the
    emulator does not emulate: NaN in M for a hybrid emulator, as Saved.predict)."""
    th = np.asarray(th, float)
    ST = sv.settings
    L = _layout(sv)
    basis, Bop, BC, FIT, NF = pipeline.basis_and_operator(G, ST)
    lk = model.LIN_KEY.get(ST.moment, "lin20")
    nu = sv.nuisance(th, None if tb_twin is None else (tb.inf[lk], tb_twin.inf[lk]))
    D, nan = d_centres(sv, th, K)
    coef = coefficients(D, BC)                                                  # [406, p]
    rows = pair_rows(G, ci, cj)
    pi, pj, ci, cj = (np.asarray(x, int) for x in (pi, pj, ci, cj))
    pt = pt_pairs(ST.moment, tb, b, alpha0, nu, L, pi, pj, ci, cj)
    if getattr(ST, "ref_nuisance", "fitted") == "zero":
        ptr = pt_pairs(ST.moment, tb, b, alpha0, np.zeros(nu.size), L, pi, pj, ci, cj)
    else:
        ptr = pt
    lin = lin_pairs(ST.moment, tb, b, nu, L, pi, pj, ci, cj, ST.lin_plateau)
    r = G["r"]
    ref = model.reference(ptr, lin, r, ST.window)
    Db = np.zeros_like(pt)
    Db[:, FIT] = coef[rows] @ Bop.T
    T = model.taper(r, ST.taper)[None]
    # Settings.far_line: the factor of the clipped trained pair's sparser level. For a pair with a new member this is the stated rule
    # ("a new level takes the trained edge's slope") only in this composition; the served continuation in ln b1 is given that rule
    # in extrapolate() (review of 2026-11-25, finding M-1)
    far = pt * model.far_factor(ST, r, model.levels_lgn()[np.maximum(ci, cj)]) if getattr(ST, "far_line", ()) else pt
    M = T * (ref + tb.scale(ST.moment) * Db) + (1.0 - T) * far
    below = np.zeros(M.shape, bool)
    below[:, FIT] = nan[rows]
    if sv.hybrid:
        M[below] = np.nan
    return {"M": M, "pt": pt, "ref": ref, "nuis": nu, "below_floor": below}


def pair_rows(G: dict, ci, cj) -> np.ndarray:
    """The row of each clipped pair (min, max) among G's 406 trained pairs."""
    index = {(int(a), int(c)): p for p, (a, c) in enumerate(zip(G["pi"], G["pj"]))}
    return np.array([index[(min(int(a), int(c)), max(int(a), int(c)))] for a, c in zip(ci, cj)], int)


def carry(scheme, sv: Saved, th, tb, b, b_c, alpha0, G, pi, pj, ci, cj, tb_twin=None, xi=None, xi_c=None, K=None, b_train=None,
          new=None) -> np.ndarray:
    """The moment [pair, nb] of the pairs (pi, pj) with biases b, by `scheme` from the emulator's curve of the clipped pairs (whose
    members have biases b_c: b_c[l] = the trained bias of level c(l)). xi, xi_c [pair, nb]: xi_hh of the pairs and of their clipped
    pairs (pw-scale only). b_train [28] (the emulator's b1E) and new [n_level] (the levels beyond the edge): slope-k only."""
    moment = sv.settings.moment
    if scheme.startswith("slope-"):
        assert b_train is not None and new is not None, "slope-k needs b_train and new"
        M406 = compose_pairs(sv, th, tb, b_train, alpha0, G, G["pi"], G["pj"], G["pi"], G["pj"], tb_twin, K)["M"]
        if not getattr(sv.settings, "far_line", ()):
            return slope_carry(M406, G, b_train, b, pi, pj, ci, cj, new, int(scheme.split("-")[1]))
        # Settings.far_line: the straight-line correction of a pair with a new member is the factor of its clipped (edge) pair, whatever
        # the partner. The continuation in ln b1 is made on the curves WITHOUT the correction and the clipped pair's ratio (with /
        # without) is applied afterwards. Continuing the corrected curves instead (until 2026-11-25) also continued the factor's step
        # from level to level: -5 % at 150 h^-1 Mpc for two samples at lg n = -7.38, +0.5 % for one with a dense partner, against
        # -0.45 % at the edge (independent review of 2026-11-25: M-1 of the code review, 4 of the method review). Pairs of trained
        # levels: the emulator's own curve, unchanged
        P406 = compose_pairs(without_far_line(sv), th, tb, b_train, alpha0, G, G["pi"], G["pj"], G["pi"], G["pj"], tb_twin, K)["M"]
        out = slope_carry(P406, G, b_train, b, pi, pj, ci, cj, new, int(scheme.split("-")[1]))
        rows = pair_rows(G, ci, cj)
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.where(np.isfinite(M406[rows]) & np.isfinite(P406[rows]) & (P406[rows] != 0.0), M406[rows] / P406[rows], 1.0)
        nn = np.asarray(new, bool)[np.asarray(pi, int)] | np.asarray(new, bool)[np.asarray(pj, int)]
        return np.where(nn[:, None], out * f, M406[rows])
    base = compose_pairs(sv, th, tb, b_c, alpha0, G, pi, pj, ci, cj, tb_twin, K)
    Mc = base["M"]
    if scheme == "hold":
        return Mc
    if scheme == "recompose":
        return compose_pairs(sv, th, tb, b, alpha0, G, pi, pj, ci, cj, tb_twin, K)["M"]
    if scheme == "pt-shift":
        L = _layout(sv)
        nu = base["nuis"]
        return Mc + pt_pairs(moment, tb, b, alpha0, nu, L, pi, pj, ci, cj) - pt_pairs(moment, tb, b_c, alpha0, nu, L, pi, pj, ci, cj)
    if scheme in ("lin-shift", "lin-scale"):
        g1, g0 = gaussian(moment, tb, b, pi, pj), gaussian(moment, tb, b_c, pi, pj)
        return Mc + g1 - g0 if scheme == "lin-shift" else Mc * g1 / g0
    if scheme == "pw-scale":
        if moment != "m10":
            raise ValueError("pw-scale is defined for m10 only")
        assert xi is not None and xi_c is not None, "pw-scale needs xi_hh of the pairs and of the clipped pairs"
        bb = np.asarray(b, float)
        bc = np.asarray(b_c, float)
        f = (bb[pi] + bb[pj]) / (bc[pi] + bc[pj])
        return Mc * f[:, None] * (1.0 + xi_c) / (1.0 + xi)
    raise ValueError(f"unknown scheme {scheme}; one of {SCHEMES}")


def continue_levels(Y: np.ndarray, lb_k: np.ndarray, lb_new: float) -> np.ndarray:
    """Y [k, nb] on k levels with ln b1 = lb_k (the last one the edge) -> the value at ln b1 = lb_new, per bin: ln|Y| continued linearly
    in ln b1 (least-squares slope over the k levels, anchored at the edge value) where Y keeps one sign over the k levels; elsewhere Y
    itself linear in ln b1. A bin with fewer than two finite values holds the edge value (NaN if the edge value is NaN)."""
    Y = np.asarray(Y, float)
    lb_k = np.asarray(lb_k, float)
    out = Y[-1].copy()
    fin = np.isfinite(Y)
    for kb in np.flatnonzero(np.isfinite(Y[-1]) & (fin.sum(0) >= 2)):
        f = fin[:, kb]
        x = lb_k[f] - lb_k[f].mean()
        y = Y[f, kb]
        if np.all(y > 0) or np.all(y < 0):
            L = np.log(np.abs(y))
            sl = float((x * (L - L.mean())).sum() / (x ** 2).sum())
            out[kb] = np.sign(y[-1]) * np.exp(np.log(abs(Y[-1, kb])) + sl * (lb_new - lb_k[-1]))
        else:
            sl = float((x * (y - y.mean())).sum() / (x ** 2).sum())
            out[kb] = Y[-1, kb] + sl * (lb_new - lb_k[-1])
    return out


def slope_carry(M406: np.ndarray, G: dict, b_train, b, pi, pj, ci, cj, new, k: int) -> np.ndarray:
    """The 'slope-k' scheme (the measured exponent of xi_hh's pilot, scripts/smallscale_pilot_massextrap.py): per bin, the emulator's
    moment M406 [406, nb] (at the trained biases b_train [28]) continued in ln b1 of the new member over the k trained levels up to the
    edge c at a fixed partner (continue_levels); a pair of two new members: along one member at each of the k partners, then along the
    other. b [n_level] the biases of the requested levels, new [n_level] beyond the edge, (ci, cj) the clipped trained levels."""
    lbt, lb = np.log(np.asarray(b_train, float)), np.log(np.asarray(b, float))
    new = np.asarray(new, bool)
    idx = {(int(a), int(c)): p for p, (a, c) in enumerate(zip(G["pi"], G["pj"]))}
    M = lambda a, c: M406[idx[(min(a, c), max(a, c))]]  # noqa: E731
    out = np.empty((np.size(pi), M406.shape[1]))
    for p, (i, j, a, c) in enumerate(zip(pi, pj, ci, cj)):
        i, j, a, c = int(i), int(j), int(a), int(c)
        if not new[i] and not new[j]:
            out[p] = M(a, c)
            continue
        if new[i] and not new[j]:                                   # the new member second
            i, j, a, c = j, i, c, a
        lev = np.arange(c - k + 1, c + 1)                           # the k trained levels up to the edge (c: the new member's clip)
        assert lev[0] >= 0, "slope-k needs k trained levels up to the edge"
        row = lambda m: continue_levels(np.array([M(m, l) for l in lev]), lbt[lev], lb[j])  # noqa: E731
        out[p] = row(a) if not new[i] else continue_levels(np.array([row(int(m)) for m in np.arange(a - k + 1, a + 1)]),
                                                            lbt[np.arange(a - k + 1, a + 1)], lb[i])
    return out


# the served form (scripts/vel_massextrap_test.py, its rule with amendment 1; reports/VEL_thr_MASSEXTRAP_20261118.md): the measured exponent
# per moment, the edge pair's value held below the moment's hold radius R_HOLD[moment] (the bins whose centre lies below it). 2.12 h^-1
# Mpc: the node bins, outside the scored range, where the continuation in ln b1 is unstable (m10 and the dispersions near zero in the
# exclusion zone). The guard of 2026-11-20 (reports/VEL_thr_MASSEXTRAP_GUARD_20261120.md) made the radius per moment and chose it by
# its pre-registered rule from R_HOLD_CANDIDATES (the mixed37 bin edges from 2.12 to about 10 h^-1 Mpc).
SERVED = {"m10": "slope-4", "c20": "slope-4", "c02": "slope-8"}
R_HOLD_BASE = 2.12                                                   # the hold radius of 2026-11-18, every moment
R_HOLD_CANDIDATES = (2.1186, 2.8278, 3.7746, 5.0383, 6.7250, 8.9765)  # mixed37 edges (rounded; none is a bin centre)
R_HOLD = {"m10": 2.12, "c20": 2.12, "c02": 2.12}                     # pairs with ONE new member
# pairs with TWO new members (Part C of the guard report, C.3: the smallest candidate at which the unclipped two-step continuation
# stays inside the bound at all 1648 design points, the class's fiducial score does not worsen and the pooled one stays within 5 %;
# chosen by that rule from the run test_guard_c_select.json, commit ad3f6ed): the bins at 2.47, 3.30 and 4.41 h^-1 Mpc held for c20
# and c02. m10: the rule chose 3.7746; the USER dropped it after scoring (2026-11-20, "Drop it for m10"; Part E of the report: that
# hold was clearly worse at the pretended edges of the training cosmologies), so m10's pairs of two new members hold below 2.12
# like the others and rely on the clip (it acts for them at 11 of the 1648 design points)
R_HOLD_TWO = {"m10": R_HOLD["m10"], "c20": 5.0383, "c02": 5.0383}
# the clip of the continuation's ratio to the edge pair, [1 / B, B]: B (one new member, two new members) = twice the measured data's
# extreme of that ratio over 1-5 levels (the fiducials at the trained edge, the 136 training models at the pretended edges 22 and 17,
# cells at S/N >= 10; scripts/vel_massextrap_guard_bound.py, the guard report A.4 / C.2)
CLIP_B = {"m10": (2.771, 3.540), "c20": (3.871, 4.832), "c02": (2.796, 4.245)}


def bias_of_levels(S, gravity: str, theta, lgn_new, source: str = "camb"):
    """(b1 [n], sigma_frac [n], lg M_cut [n]) of densities beyond the trained edge: the xi_hh extrapolation's rule (thrext.extrapolate_bias
    with ptbb.smallscale.predict.EXTRAP_RULE, the abundance-matched cut, joined at the edge; XiHH.predict_levels). source: the
    anchor's linear P(k) (thrbias.anchor_at: 'camb', or 'tabemu' the table emulator's)."""
    from . import thrbias, thrext  # haloemu: relative import
    from .smallscale_predict import EXTRAP_RULE  # haloemu: relative import
    lgn_new = np.atleast_1d(np.asarray(lgn_new, float))
    A = (S["lcdm"] if S.get("kind") == "product" else S)["anchor"]
    anchor = thrbias.anchor_at(np.asarray(theta, float), A["z"], A["delta_mean"], source=source)
    cut = anchor.mcut_of_lgn
    ext = thrext.extrapolate_bias(S, np.asarray(theta, float), lgn_new, anchor, cut, mcut_lcdm_of_lgn=cut if gravity == "fRn1" else None,
                                  **EXTRAP_RULE)
    return np.asarray(ext["b1E"], float), np.asarray(ext["sigma_frac"], float), np.asarray(cut(lgn_new), float)


def clip_to_edge(M: np.ndarray, M_edge: np.ndarray, B) -> np.ndarray:
    """M clipped into the interval between M_edge / B and M_edge B, per cell (B a scalar or broadcastable): the ratio M / M_edge kept
    in [1 / B, B]. A sign change against the edge value goes to M_edge / B (the end nearest zero); M_edge = 0 gives 0; NaN stays NaN."""
    a, c = M_edge / B, M_edge * B
    with np.errstate(invalid="ignore"):
        return np.clip(M, np.minimum(a, c), np.maximum(a, c))


def without_far_line(sv: Saved) -> Saved:
    """The same saved emulator with Settings.far_line switched off (a shallow copy: the trained arrays are shared)."""
    import copy
    import dataclasses
    out = copy.copy(sv)
    out.settings = dataclasses.replace(sv.settings, far_line=())
    return out


def extrapolate(sv: Saved, th, tb, b, c, new, b_train, alpha0, G: dict, tb_twin=None, scheme: str = None, r_hold: float = None, K=None,
                r_hold_two: float = None, clip=True, full: bool = False):
    """The served extrapolation on the pairs i <= j of n levels: b [n] their biases, c [n] the trained level each is clipped to, new [n]
    beyond the edge, b_train [28] the emulator's b1E. Pairs of trained levels are the emulator's own curves. A pair with a new member:
      hold   the clipped (edge) pair's curve in the bins whose centre lies below the pair's hold radius: r_hold with one new member
             (default R_HOLD[moment]), r_hold_two with two (default R_HOLD_TWO[moment]; if only r_hold is given, r_hold for both
             classes: the uniform hold of 2026-11-18);
      else   `scheme` (default SERVED[moment]), clipped into [M_edge / B, M_edge B] (clip_to_edge): clip True takes B = CLIP_B[moment]
             (one new member, two new members), a pair (B_one, B_two) is used as given, False / None leaves the scheme unclipped.
    Returns (M [pair, nb], pi, pj, below_floor); with full, a dict that also has clipped [pair, nb] (the cells the clip moved) and
    held [pair, nb] (the cells that carry the edge pair's value)."""
    c = np.asarray(c, int)
    new = np.asarray(new, bool)
    moment = sv.settings.moment
    if r_hold_two is None:
        r_hold_two = R_HOLD_TWO[moment] if r_hold is None else float(r_hold)
    r_hold = R_HOLD[moment] if r_hold is None else float(r_hold)
    pi, pj = np.array([i for i in range(c.size) for j in range(i, c.size)]), np.array([j for i in range(c.size) for j in range(i, c.size)])
    ci, cj = c[pi], c[pj]
    scheme = scheme or SERVED[moment]
    base = compose_pairs(sv, th, tb, np.asarray(b_train, float)[c], alpha0, G, pi, pj, ci, cj, tb_twin, K)
    r = np.asarray(G["r"], float)
    nnew = new[pi].astype(int) + new[pj].astype(int)
    M = carry(scheme, sv, th, tb, b, np.asarray(b_train, float)[c], alpha0, G, pi, pj, ci, cj, tb_twin=tb_twin, K=K, b_train=b_train, new=new)
    held = ((nnew == 1)[:, None] & (r < r_hold)[None]) | ((nnew == 2)[:, None] & (r < float(r_hold_two))[None])
    M = np.where(held, base["M"], M)
    clipped = np.zeros(M.shape, bool)
    if clip is not None and clip is not False:
        B1, B2 = CLIP_B[moment] if clip is True else clip
        B = np.where(nnew == 2, float(B2), float(B1))[:, None]
        Mc = clip_to_edge(M, base["M"], B)
        free = (nnew > 0)[:, None] & ~held & np.isfinite(M) & np.isfinite(base["M"])
        clipped = free & (Mc != M)
        M = np.where(clipped, Mc, M)
    M[base["below_floor"]] = np.nan if sv.hybrid else M[base["below_floor"]]
    if full:
        return {"M": M, "pi": pi, "pj": pj, "below_floor": base["below_floor"], "clipped": clipped & np.isfinite(M), "held": held}
    return M, pi, pj, base["below_floor"]
