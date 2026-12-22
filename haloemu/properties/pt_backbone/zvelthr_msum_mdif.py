# Copied from ptbackbone scripts/vel_msum_mdif_predict.py (the state after the review of 2026-12-22: base commit 38e754a with that day's fixes on top; sha256 f3b8b894c953a2434467c64f06b64a2d9a768122eb19f53864c9c38b44ddd6d9)
# for haloemu's pairwise-velocity emulators at the redshifts 0.50, 0.75, 1.00 (haloemu/properties/pt_backbone/zvelthr_msum_mdif.py). Copied
# again on 2026-12-22; the copy of 2026-12-21 was of commit 5664a08, sha256 ba2873b63c7f1fe9857b7d5faf9b3e761b84ea69e55b4fb153ed4d98f2e427d1.
# Only the import lines marked below were changed (relative imports inside this subpackage) and the 2 lines that put ptbackbone's folders on sys.path are commented out (marked '# haloemu: not run'); nothing else was edited. Origin: <data>/ptbackbone (branch master).
# haloemu also holds an OLDER copy of this file, velthr_msum_mdif.py (commit 6a0f446, sha256 6794cda34bf3e2514f811ad8a620eb70eb4b891fe06a3173ed38c4ebd1a016dc): the z = 0.25 entries
# were released with it and run on it, and it is left as it is, so that no z = 0.25 answer can change. This copy serves the
# redshifts 0.50, 0.75 and 1.00 only.
# MsumMdif.__init__ reads ptbackbone's data root: haloemu never calls it; its subclass in velocity_redshift.py builds the object from
# the stored files and the released m10 emulator of the redshift. compose, r_infall, r_infall_all, _at_x, _cont and
# MsumMdif._load/_eval/_block/_base/_finish/predict/predict_levels/_measured are used as they are.
# ---- end of the header written for haloemu; below it the file is ptbackbone's but for the marked lines ----
"""The call path of the two second-moment emulators saved by scripts/vel_msum_mdif_emulate.py (LCDM, grid59, v3).

    P = MsumMdif()                       # <data_root>/velthr/msum_mdif/v3-grid59/emulator.npz and the served m10 emulator
    out = P.predict(theta)               # theta = (Omega_m, h, n_s, S_8)
    P = MsumMdif("fRn1")                 # f(R): the LCDM file plus emulator_fRn1.npz (the emulated difference), the fRn1 m10 emulator
    out = P.predict(theta5)              # theta5 = (Omega_m, h, n_s, S_8, lg |fR0|)
f(R) (scripts/vel_msum_mdif_emulate_fR.py): ln mt_fR(theta5) = ln mt_LCDM(theta5[:4]) + d(theta5), block by block.

At a cosmology the served m10 emulator (ptbb.velthr.predict.VelThr, m10 v6-grid59) gives m10 and the bias b1 of the 28 samples; r_infall
of each pair is read off that m10 (the most negative m10 inside 6 Mpc/h, three-shell parabola in ln r; the training cosmologies'
r_infall was read off the same emulator); the two saved targets
ln mt_pm = ln[(m20 +- m02) / b^2] are evaluated on x = r / r_infall inside and on the fixed shells outside (hand-over 10-43 Mpc/h), and

    msum = m20 + m02,  mdif = m20 - m02,  m20 = (msum + mdif) / 2,  m02 = c02 = (msum - mdif) / 2,  c20 = m20 - m10^2.

What is returned ([406 pairs, 59 shells] unless noted; "no value" is NaN, never zero). A cell has a value wherever the pair is outside
its minimum separation at the requested cosmology, except those marked not_covered:
    msum, mdif             the emulated moments, m20 + m02 and m20 - m02 (the well-determined quantities);
    m20, m02               (msum +- mdif) / 2 as they come: m02 is NOT blanked where it is not positive (read c02_not_positive);
    c02, c20               rebuilt; a cell where the rebuilt value is not positive is returned as no value and marked in
                           c02_not_positive / c20_not_positive; c20 also has no value where m10 has none (m10_no_value);
    c20_caution            True where m10^2 > C20_CAUTION * c20 or c20 is not positive: c20 is there a small difference of two large
                           numbers and the errors of m20 and m10 are magnified by (1 + m10^2 / c20); use m20 and m10 instead (the
                           leave-one-out table by m10^2 / c20 in tables.txt gives the error to expect). Also True in continued_inward
                           cells and, from predict_levels, below C20_NEW_PAIR_R = 10 Mpc/h for every pair with a new sample;
    edge_shell             True at the first shell of a pair outside its minimum separation: the moments drop steeply there and the
                           error is several times that of the next shells (tables.txt, "by shell order");
    inside_r_min           the minimum-separation mask of the requested cosmology (from the m10 emulator; for fRn1 from the LCDM mass
                           cut at theta5[:4], so it does not move with fR0);
    continued_inward       True at a shell outside the minimum separation but inside the pair's first emulated shell (x below the
                           first node of the x grid; 1-3 shells at 0.5-0.75 Mpc/h, at about a third of the design points): the value
                           is the straight line in ln r through the pair's first two emulated shells. Rough (median error 12 % in
                           m_sum, 19 % in m_dif against five-box data); given so that a sum over pairs loses no shell;
    m10_no_value           True where the pair is outside its minimum separation but the m10 emulator has no value (its own
                           never-emulated cells: the first shell outside r_min at Omega_m above about 0.32): the second moments are
                           given, c20 is not;
    not_covered            True where the pair is outside its minimum separation and the two targets still have no value: a pair
                           without an infall minimum below 10 Mpc/h;
    no_infall_minimum      [406] True for a pair of the x-grid set whose emulated m10 has no minimum inside 6 Mpc/h at this cosmology
                           (dense pairs at low Omega_m: seen up to Omega_m = 0.177 for LCDM and 0.198 for fRn1 over the design
                           points): it has no value below 10 Mpc/h and the outer zone alone between 10 and 43 Mpc/h. The switch is a
                           jump: when the minimum is lost, the shells below 10 Mpc/h vanish and m_sum at 10-43 Mpc/h moves by up to
                           2.6 % in one small step of Omega_m (review of 2026-11-27, finding C-4);
    b1, b2_pair            b1 [28] the bias of the samples in the requested gravity; b2_pair [406] the b^2 that divides the targets
                           (ln_msum_b2, ln_mdif_b2). For fRn1 that is the LCDM twin's (norm 'lcdm'), NOT b1's: rebuild m_pm with
                           b2_pair only.

For parameter fits (review of 2026-11-27, findings C-3, C-6): the curves are continuous in every parameter apart from the r_min mask
moving by a shell and the loss of the infall minimum above, but the slopes change suddenly where a shell crosses a node of the x grid
(straight-line interpolation in ln x, 0.05 dex) and where the infall minimum moves by a shell; fine for sampling, not for numerical
derivatives. The f(R) curves do not go over to the LCDM ones at the weak end of the design (lg |fR0| = -7): tables_fRn1.txt and
PROGRESS give the size.
"""
from __future__ import annotations

import os
import sys

import numpy as np

# REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # haloemu: not run
# sys.path.insert(0, REPO)  # haloemu: not run
from .smallscale_emulator import WeightEmulator  # noqa: E402  # haloemu: relative import
from .smallscale_model import taper  # noqa: E402  # haloemu: relative import
from . import velthr_extrap as extrap  # noqa: E402  # haloemu: relative import
from .velthr_model import DATA_ROOT  # noqa: E402  # haloemu: relative import

DEFAULT = os.path.join(DATA_ROOT, "velthr", "msum_mdif", "v3-grid59", "emulator.npz")
DEFAULT_FR = os.path.join(DATA_ROOT, "velthr", "msum_mdif", "v3-grid59", "emulator_fRn1.npz")
BLOCKS = ("inner", "core", "outer", "fixed")
# samples of the slope in ln b1 that continues to sparser samples. 8 since 2026-11-27 (4 until then, m10's number): the emulators'
# curves of the sparsest samples are noisy and a slope over 4 of them carries that noise. Scored after the review of 2026-11-27 with
# the slope drawn from the edge curve (massextrap_test_<G>.txt, massextrap_train_<G>_k4 / _k8.txt): at the trained edge (the three
# fiducials) 8 is better for pairs of two new samples in every band (m_sum 2.7 / 1.3 / 2.8 against 3.5 / 2.4 / 3.6 % at 10-43
# Mpc/h; m_dif 3.2 / 4.2 / 1.8 against 6.9 / 7.9 / 3.7 %) and for one new sample at 2-43 Mpc/h; at the pretended edge 22 of the 68
# training cosmologies 8 is equal or better (two new samples, m_sum against the emulator: 2.6 | 2.2 | 1.5 | 0.60 against 2.8 | 2.9 |
# 1.7 | 0.79 % at 2-5 | 5-10 | 10-43 | 43-153 Mpc/h); at the pretended edge 17, where the curves are smooth, 4 is better by 0.1-0.6 %
EXTRAP_K = 8
LGN_EXTRAP_VALIDATED = -6.031  # the sparsest measured level of the fiducials (mass cut 10^14.6): the reach of the tests
# the sparsest sample served: lg n = -7.38, a mass cut of 10^15 at the fiducials, the limit of the m10 continuation (USER 2026-11-27:
# "extend the second-moment continuation to 10^15 as done for m10"; -6.031 until then). Between -6.031 and -7.38 the form is the same
# (slope in ln b1 from the edge curve, hold, guard) and is NOT VALIDATED: no halo-pair second moments are measured there (the
# catalogue measurement of the m10 check of 2026-11-23 was deleted and held m10 only), -7.38 is 1.84 dex beyond the trained edge
# against the 0.49 dex of the tests, and the guard's bound was measured over those 0.49 dex. What was looked at: the screen of
# scratch/msum-mdif-fR-review-20261127/fix/screen_to_1e15.py and the galaxy c20 / c02 of the HOD catalogues with this range
# (halobias analysis/hod_velocity_c20_c02_grid59_20261127_v1). Samples there are marked `beyond_validated`
LGN_EXTRAP_MIN = -7.38
# guard of the continuation (scripts/vel_msum_mdif_massextrap_train.py, 2026-11-26): the continued m_pm of a pair is kept within a factor
# CLIP_B of its edge pair's (every new sample replaced by the edge sample). In measured data that ratio stays within 0.45 ... 2.0
# over the same 0.49 dex (fiducials at the trained edge, training cosmologies at pretended edges, both gravities, cells with error
# below 10 %); CLIP_B is twice the extreme (1 / 0.454), the rule of the m10 guard
CLIP_B = 4.4
C20_CAUTION = 2.0             # m10^2 / c20 above which c20 is marked (leave-one-out: tables.txt, "c20 by m10^2 / c20")
C20_NEW_PAIR_R = 10.0         # below this the rebuilt c20 of a pair with a new sample is marked c20_caution (fiducials: 20-160 % off)
# (one new sample, two new samples): below this separation [Mpc/h] the pair carries the edge pair's m_pm at the same r. Two new
# samples below 2.12 Mpc/h (the shells m10's continuation holds): the plain hold beats the continuation there at every fiducial and
# edge (median error of m_sum 5.9 / 31 / 8.0 against 18 / 39 / 20 % at LCDM / F5 / F6, trained edge; against the emulator at the
# pretended edges of the training cosmologies 5.0-6.7 against 7.9-10 %), though its 99th percentile there is larger (42-147 against
# 45-89 %): these shells stay unreliable. One new sample: no hold (it is worse than the continuation at the pretended edges, 4.5-7.6
# against 3.1 % in m_sum); from 2.12 Mpc/h on the hold is 3-10 times worse than the continuation for both classes
R_HOLD = (0.0, 2.12)


def r_infall(m10: np.ndarray, r: np.ndarray, r_max: float = 6.0) -> float:
    """The most negative m10 inside r_max (parabola in ln r through three shells); NaN if that point is the first filled shell or the
    last shell inside r_max (no such feature)."""
    lr = np.log(r)
    idx = np.flatnonzero(np.isfinite(m10) & (r <= r_max))
    if idx.size < 4:
        return np.nan
    k = idx[np.nanargmin(m10[idx])]
    if k == idx[0] or k == idx[-1] or not np.all(np.isfinite(m10[k - 1:k + 2])):
        return np.nan
    a, b, _ = np.polyfit(lr[k - 1:k + 2], m10[k - 1:k + 2], 2)
    return float(np.exp(min(max(-b / (2 * a), lr[k - 1]), lr[k + 1]))) if a > 0 else float(r[k])


def r_infall_all(M10: np.ndarray, r: np.ndarray, r_max: float = 6.0) -> np.ndarray:
    return np.array([r_infall(M10[p], r, r_max) for p in range(M10.shape[0])])


def _at_x(y, rin_src, rin_tgt, lr):
    """a source pair's curve y(r), read at the target pair's x = r / r_infall"""
    g = np.isfinite(y)
    if not (np.isfinite(rin_src) and np.isfinite(rin_tgt)) or g.sum() < 4:
        return np.full(y.size, np.nan)
    return np.interp(lr - np.log(rin_tgt), lr[g] - np.log(rin_src), y[g], left=np.nan, right=np.nan)


def _cont(Ys, lb, lbn, anchor: bool = True):
    """rows Ys [k, shell] at ln b1 = lb (the last row the edge sample's) -> per shell the value at ln b1 = lbn: the least-squares slope
    in ln b1 over the finite rows, drawn FROM the sparsest finite row (the edge sample's own curve wherever it has a value), so the
    continuation starts on the edge curve (the rule of m10's continuation, ptbb.velthr.extrap.continue_levels). One finite row: that
    row held. anchor False (tests): the least-squares line itself, the form until 2026-11-27; it does not pass through the edge
    curve, so a sample just beyond the edge jumped by a median 0.2-0.7 % (one new sample) and 0.7-2.9 % (two) in m_sum (review of
    2026-11-27, findings B-3 and C-1)."""
    g = np.isfinite(Ys)
    n = g.sum(0)
    x = np.asarray(lb, float)[:, None] * np.ones_like(Ys)
    y0, x0 = np.where(g, Ys, 0.0), np.where(g, x, 0.0)
    sx, sy, sxx, sxy = x0.sum(0), y0.sum(0), (x0 * x0).sum(0), (x0 * y0).sum(0)
    with np.errstate(all="ignore"):
        den = n * sxx - sx ** 2
        ok = (n >= 2) & (den > 0)
        a = np.where(ok, (n * sxy - sx * sy) / den, 0.0)
        line = a * lbn + (sy - a * sx) / n
    last, xl = np.full(Ys.shape[1], np.nan), np.full(Ys.shape[1], np.nan)
    for row, xb in zip(Ys, np.asarray(lb, float)):                         # the sparsest finite row and its ln b1
        f = np.isfinite(row)
        last, xl = np.where(f, row, last), np.where(f, xb, xl)
    if anchor:
        return last + a * (lbn - xl)
    return np.where(ok, line, last)


def compose(block, L: dict, rin: np.ndarray) -> np.ndarray:
    """ln mt on the 59 shells for all pairs [406, 59] from the blocks of one target. block(name) returns the block's array (NaN where a
    cell is not emulated); L the layout (r, xn, keep_in, P_IN, P_FIX, j_lo, j_core, hand); rin [406] the r_infall to use.
    Inner zone: nodes in x from j_lo on (block "inner"); the nodes j_core ... j_lo - 1 come from block "core", shifted so that it agrees
    with the inner block at node j_lo."""
    r, xn, keep_in, P_IN, P_FIX = L["r"], L["xn"], L["keep_in"], L["P_IN"], L["P_FIX"]
    jl, jc, hand = int(L["j_lo"]), int(L["j_core"]), tuple(L["hand"])
    lr, S_OUT = np.log(r), np.flatnonzero(r >= hand[0])
    NP, NR = rin.size, r.size
    yin = np.full(keep_in.shape, np.nan)
    yin[keep_in] = block("inner")[:, 0]
    if jc < jl:
        core = block("core")                                              # [P_IN, nodes j_core ... j_lo + overlap - 1]
        yin[:, jc:jl] = core[:, :jl - jc] + (yin[:, jl] - core[:, jl - jc])[:, None]
    inner = np.full((NP, NR), np.nan)
    for q, p in enumerate(P_IN):
        g = np.isfinite(yin[q])
        if np.isfinite(rin[p]) and g.sum() > 3:
            inner[p] = np.interp(lr - np.log(rin[p]), np.log(xn[g]), yin[q][g], left=np.nan, right=np.nan)
    outer = np.full((NP, NR), np.nan)
    outer[:, S_OUT] = block("outer")
    w = taper(r, hand)[None, :]                                            # 1 inside, 0 outside
    both = np.isfinite(inner) & np.isfinite(outer)
    out = np.where(both, w * inner + (1 - w) * outer, np.where(w >= 1.0, inner, np.where(w <= 0.0, outer, np.where(np.isfinite(outer), outer, inner))))
    if P_FIX.size:
        out[P_FIX] = block("fixed")
    return out


class MsumMdif:
    def __init__(self, gravity: str = "LCDM", path: str = None, path_fr: str = None, key: float = None):
        """key: a redshift of December 2026 (0.50, 0.75, 1.00; 2026-12-20): the emulators of <data_root>/velthr/msum_mdif/v3-grid59_z<key>/
        with the m10 and bias emulators of that redshift (ptbb.velthr.zpredict.VelThrz). None or 0.25: z = 0.25 as before. At the new
        redshifts samples sparser than the trained ones are served down to lg n = -7.378 (predict_levels, `continuation`)."""
        if gravity not in ("LCDM", "fRn1"):
            raise ValueError(f"MsumMdif(gravity, path=None, path_fr=None): gravity is 'LCDM' or 'fRn1', got {gravity!r}")
        self.key = 0.25 if key is None else round(float(key), 2)
        if self.key == 0.25:
            from .zvelthr_predict import VelThr  # haloemu: relative import
        else:
            from .redshifts import ztag  # haloemu: relative import
            from .zvelthr_zpredict import VelThrz  # haloemu: relative import
            folder = os.path.join(DATA_ROOT, "velthr", "msum_mdif", "v3-grid59" + ztag(self.key))
            path, path_fr = path or os.path.join(folder, "emulator.npz"), path_fr or os.path.join(folder, "emulator_fRn1.npz")

            def VelThr(moment, g):
                return VelThrz(moment, g, self.key)
        from .zvelthr_zpredict import check_file_redshift  # haloemu: relative import
        self.gravity = gravity
        z = np.load(path or DEFAULT)
        check_file_redshift(z, self.key, path or DEFAULT)
        self.L = {k: z[k] for k in ("r", "xn", "keep_in", "P_IN", "P_FIX", "j_lo", "j_core", "hand")}
        self.r, self.pi, self.pj = z["r"], z["pi"], z["pj"]
        self.r_infall_max = float(z["r_infall_max"])
        self.blocks = self._load(z)
        self.diff = None
        if gravity == "fRn1":                                              # the difference blocks, on the LCDM layout
            zf = np.load(path_fr or DEFAULT_FR)
            check_file_redshift(zf, self.key, path_fr or DEFAULT_FR)
            for k in ("xn", "keep_in", "P_IN", "P_FIX", "j_lo", "j_core", "hand"):
                assert np.array_equal(zf[k], z[k]), f"the f(R) file was built on another layout ({k})"
            self.diff = self._load(zf)
            self.norm = str(zf["norm"]) if "norm" in zf.files else "own"   # which b^2 divides the f(R) curves
            if self.norm == "lcdm":
                self.m10_lcdm = VelThr("m10", "LCDM")                      # for the LCDM bias at theta5[:4]
        self.m10 = VelThr("m10", gravity)
        assert np.allclose(self.m10.G["r"], self.r)

    @staticmethod
    def _load(z):
        blocks = {}
        for k in ("sum", "dif"):
            blocks[k] = {}
            for b in BLOCKS:
                em, cells = WeightEmulator.from_arrays(z, pre=f"{k}_{b}_"), z[f"{k}_{b}_cells"]
                # the saved "<k>_<b>_shape" is the BLOCK's shape (pairs x nodes or shells); the emulator inside works on the kept cells
                em.shape = (int(cells.sum()), 1)
                blocks[k][b] = (em, cells, tuple(int(x) for x in z[f"{k}_{b}_shape"]))
        return blocks

    @staticmethod
    def _eval(blocks, k, b, theta):
        em, cells, shape = blocks[k][b]
        out = np.full(int(np.prod(shape)), np.nan)
        out[cells] = em.predict(np.atleast_2d(theta))[0, :, 0]
        return out.reshape(shape)

    def _block(self, k, b, theta):
        if self.diff is None:
            return self._eval(self.blocks, k, b, theta)
        return self._eval(self.blocks, k, b, theta[:4]) + self._eval(self.diff, k, b, theta)

    def _base(self, theta):
        """The trained 406 pairs at theta: the m10 emulator's output, r_infall, the bias that divides the targets, ln mt of both targets
        (before the minimum-separation mask)."""
        theta = np.asarray(theta, float)
        if theta.shape != ((4,) if self.diff is None else (5,)):
            raise ValueError(f"{self.gravity}: theta must have {4 if self.diff is None else 5} entries, got shape {theta.shape}")
        o = self.m10.predict(theta)
        m10, b1 = np.asarray(o["m10"], float), np.asarray(o["b1"], float)
        rin = r_infall_all(m10, self.r, self.r_infall_max)
        bn = b1                                                            # the bias the targets were divided by
        if self.diff is not None and self.norm == "lcdm":
            bn = np.asarray(self.m10_lcdm.predict(theta[:4])["b1"], float)
        ln = {k: compose(lambda b, k=k: self._block(k, b, theta), self.L, rin) for k in ("sum", "dif")}
        return theta, o, m10, b1, bn, rin, ln

    def _finish(self, m10, b1, bb2, rin, ln, lg_nbar, pi, pj, inside, no_min) -> dict:
        # a value wherever the pair is outside its minimum separation at this cosmology, also in the few cells where the m10 emulator
        # has none (its own never-emulated cells, at the first shell outside r_min for Omega_m above about 0.32): until 2026-11-27 those
        # were blanked without a flag (review, finding C-2)
        has = np.isfinite(m10) if inside is None else ~np.asarray(inside, bool)
        ln = {k: np.where(has, ln[k], np.nan) for k in ln}
        # shells outside the minimum separation but inside the pair's first emulated shell (x below the first node; 1-3 shells at
        # 0.5-0.75 Mpc/h): the straight line in ln r through the pair's first two emulated shells, marked continued_inward, so that a
        # sum over pairs loses no shell. Rough: against the five-box data of such cells at the 68 training cosmologies the median
        # error is 12 % (m_sum) and 19 % (m_dif), 90th percentile 47 and 96 %; holding the first value instead is 42 % high
        # (check of 2026-11-27 after the review's finding C-2). Not for a pair without an infall minimum (nothing below 10 Mpc/h).
        inward, lr, ar = np.zeros(has.shape, bool), np.log(self.r), np.arange(self.r.size)
        for k in ln:
            for p in np.flatnonzero((has & ~np.isfinite(ln[k])).any(1) & ~np.asarray(no_min, bool)):
                f = np.flatnonzero(np.isfinite(ln[k][p]))
                if f.size < 2 or f[1] != f[0] + 1:
                    continue
                gap = has[p] & (ar < f[0])
                ln[k][p, gap] = ln[k][p, f[0]] + (ln[k][p, f[1]] - ln[k][p, f[0]]) / (lr[f[1]] - lr[f[0]]) * (lr[gap] - lr[f[0]])
                inward[p] |= gap
        msum, mdif = np.exp(ln["sum"]) * bb2[:, None], np.exp(ln["dif"]) * bb2[:, None]
        m20, m02 = 0.5 * (msum + mdif), 0.5 * (msum - mdif)
        c20 = m20 - m10 ** 2
        with np.errstate(all="ignore"):
            bad20, bad02 = np.isfinite(c20) & (c20 <= 0), np.isfinite(m02) & (m02 <= 0)
            caution = np.isfinite(c20) & ((c20 <= 0) | (m10 ** 2 > C20_CAUTION * c20) | inward)
        edge = np.zeros(has.shape, bool)                                   # the first shell outside the minimum separation
        k0 = np.argmax(has, axis=1)                                        # (a pair that starts at the grid's first shell has none)
        sel = has.any(1) & (k0 > 0)
        edge[np.flatnonzero(sel), k0[sel]] = True
        return {"r": self.r, "pair_i": pi, "pair_j": pj, "lg_nbar": lg_nbar, "b1": b1, "b2_pair": bb2, "r_infall": rin, "m10": m10,
                "ln_msum_b2": ln["sum"], "ln_mdif_b2": ln["dif"], "msum": msum, "mdif": mdif, "m20": m20, "m02": m02,
                "c02": np.where(bad02, np.nan, m02), "c20": np.where(bad20, np.nan, c20), "c02_not_positive": bad02, "c20_not_positive": bad20,
                "c20_caution": caution, "edge_shell": edge, "inside_r_min": inside, "not_covered": has & ~np.isfinite(msum),
                "m10_no_value": has & ~np.isfinite(m10), "continued_inward": inward, "no_infall_minimum": no_min}

    def predict(self, theta) -> dict:
        theta, o, m10, b1, bn, rin, ln = self._base(theta)
        bb2 = (0.5 * (bn[self.pi] + bn[self.pj])) ** 2
        no_min = np.zeros(self.pi.size, bool)
        no_min[self.L["P_IN"]] = ~np.isfinite(rin[self.L["P_IN"]])
        return self._finish(m10, b1, bb2, rin, ln, o["lg_nbar"], self.pi, self.pj, o.get("inside_r_min"), no_min)

    def predict_levels(self, theta, lg_nbar, k: int = EXTRAP_K, edge: int = None, mode: str = "hybrid", two: str = "sum",
                       clip: float = CLIP_B, anchor: bool = True, hold: tuple = R_HOLD, continuation: str = None) -> dict:
        """continuation (the redshifts of December 2026 only; user 2026-12-21): 'measured' (default there) replaces, for a pair with a sample
        sparser than the trained edge, c20 and m10 by the emulated values of the edge pair times the ratios measured in the fiducial LCDM
        boxes (ptbb.velthr.zmeasured); m20 = c20 + m10^2, and m_sum, m_dif follow with the m02 of the rule below, which is not changed.
        The rule's own values and marks are returned in `rule`; for these pairs `held`, `clipped` and `m10_held` are then empty (they
        describe the rule), `measured_ratio_held` marks the cells inside the innermost fitted shell, `c20_edge_not_positive` the cells where
        the edge pair's emulated c20 is not positive, so that the ratio has nothing to scale and m20 is the rule's (since 2026-12-22;
        until then m20 and m_sum came out negative there: 0-34 cells per call at 1.88-2.11 Mpc/h), `mdif_not_positive` the cells
        where m_dif comes out at or below zero, and c20_caution keeps its mark below 10 Mpc/h. Not with the test option `edge`.
        'rule': everything below, as at z = 0.25.

        As predict(), for every pair i <= j of the samples at the number densities lg_nbar: each a trained level (within 3e-3 dex of
        one of the 28) or sparser than the trained edge (lg n < -5.542), down to LGN_EXTRAP_MIN = -7.38 (tested to
        LGN_EXTRAP_VALIDATED = -6.031 only; sparser samples are marked `beyond_validated` [sample]). The scheme of the m10 and xi_hh
        emulators (ptbb.velthr.extrap, VelThr.predict_levels):
          m10, the bias and the minimum-separation mask of every requested pair come from the m10 emulator's own predict_levels (b1 of
          a new sample: the xi_hh extrapolation's rule), r_infall of a pair with a new sample is read off that m10;
          the pair's curve is the emulator's continued in ln b1 of the new sample at a fixed partner, a straight line through the k
          sparsest trained samples: inside, ln mt = ln(m_pm / b^2) at fixed x = r / r_infall; outside, ln m_pm itself at fixed r (on
          large scales the moments hardly depend on the bias); the emulators' hand-over between; without an r_infall for the pair,
          the outside form everywhere ('hybrid', served; chosen 2026-11-26 from scripts/vel_msum_mdif_massextrap_test.py at the LCDM
          fiducial after seeing its first results, so F5 and F6 are its check);
          the slope is drawn from the edge sample's own curve (_cont), so a sample just beyond the edge joins the edge curve;
          a pair of two new samples (a, b): the sum of the two one-sample changes from the edge pair, y(a, b) = y(edge, b) +
          y(a, edge) - y(edge, edge) (two = 'sum', served). The first form, a line along one sample through the continued curves of
          the other (two = 'line'), ran away inside 5 Mpc/h away from the fiducials (ratio to the edge pair up to 400 or down to
          0.001 at 29 % of the f(R) design points: scripts/vel_msum_mdif_massextrap_train.py, the run of 2026-11-26 kept as
          massextrap_train_<G>_first_form.txt);
          hold: below hold[0] Mpc/h (one new sample) and hold[1] (two) the pair carries the edge pair's m_pm at the same r (R_HOLD;
          cells returned in `held`);
          guard: elsewhere the continued m_pm is kept within a factor `clip` (CLIP_B) of the edge pair's m_pm at the same r (None:
          no guard); the cells it moved are returned in `clipped`. The bound is one factor for all separations, set by the data
          inside 2 Mpc/h: it stops a runaway there and does NOT mean that a value beyond 5 Mpc/h lies within what data show.
        edge (tests): pretend that the trained edge is this level (0 ... 27); the samples beyond it are continued as if new, with the
        emulators' own b1 and m10. mode (tests): 'hybrid' (served); 'blend' (ln mt in both zones), 'x' or 'r' (one zone's axis
        everywhere), each with '-m' appended for ln m_pm in place of ln mt. anchor False (tests): the form until 2026-11-27 (_cont).
        Keys as predict(), plus `extrapolated` [sample], `pair_extrapolated` [pair], `clipped_level` [sample] (the trained level a
        sample is counted as: its own, or the edge for a new one), `clipped` and `held` [pair, shell], `m10_held` [pair, shell]
        (cells where the m10 continuation carries the edge pair's m10: below 2.12 Mpc/h for every pair with a new sample, so c20
        there mixes that m10 with the m20 given here). no_infall_minimum of a pair with a new sample: no r_infall could be read off
        its m10; it then takes the outside form (ln m_pm at fixed r) at every separation."""
        if two not in ("sum", "line"):
            raise ValueError(f"two is 'sum' or 'line', got {two!r}")
        if self.key != 0.25:              # a redshift of December 2026: served down to the tested density (user 2026-12-21, after
            from .zvelthr_zpredict import refuse_untested       # scripts/z_vel_massextrap_test_higher.py); the record is attached below  # haloemu: relative import
            refuse_untested(self.key, lg_nbar, "the second moments")
        if continuation is None:
            continuation = "rule" if self.key == 0.25 else "measured"
        if continuation not in ("measured", "rule") or (continuation == "measured" and self.key == 0.25):
            raise ValueError(f"continuation {continuation!r}: 'rule', or 'measured' at the redshift keys 0.50, 0.75, 1.00")
        if continuation == "measured" and edge is not None:
            raise ValueError("a pretended edge (`edge`) goes with continuation='rule' only: the measured ratio is fitted at the trained edge")
        kw = {} if self.key == 0.25 else {"continuation": "rule"}        # the continuation of z = 0.25 inside this class
        lg = np.atleast_1d(np.asarray(lg_nbar, float))
        if lg.ndim != 1:
            raise ValueError(f"lg_nbar is a list of number densities (one dimension), got shape {lg.shape}")
        theta_in = theta
        theta, o, m10_t, b1_t, bn_t, rin_t, ln_t = self._base(theta)
        lg_tr = np.asarray(self.m10.lg_nbar, float)
        c, new = extrap.clip_levels(lg, lg_tr, LGN_EXTRAP_MIN)
        e = int(np.argmin(lg_tr)) if edge is None else int(edge)
        new = new | (c > e)
        ol = self.m10.predict_levels(theta, lg, **kw)
        m10, b1, qi, qj = np.asarray(ol["m10"], float), np.asarray(ol["b1"], float), np.asarray(ol["pair_i"]), np.asarray(ol["pair_j"])
        bn = b1
        if self.diff is not None and self.norm == "lcdm":
            bn = np.asarray(self.m10_lcdm.predict_levels(theta[:4], lg, **kw)["b1"], float)
        K = np.arange(e - k + 1, e + 1)
        raw, mode = mode.endswith("-m"), mode.replace("-m", "")
        hybrid = mode == "hybrid"                                          # ln mt at fixed x inside, ln m_pm at fixed r outside
        lb2_t = 2 * np.log(0.5 * (bn_t[self.pi] + bn_t[self.pj]))          # ln b^2 of the trained pairs
        lb, lbn = np.log(bn_t[K]), np.log(bn)
        pid = np.full((lg_tr.size, lg_tr.size), -1, int)
        pid[self.pi, self.pj] = pid[self.pj, self.pi] = np.arange(self.pi.size)
        lr, w = np.log(self.r), taper(self.r, tuple(self.L["hand"]))
        rin = r_infall_all(m10, self.r, self.r_infall_max)
        P_IN = set(int(p) for p in self.L["P_IN"])
        ln = {t: np.full(m10.shape, np.nan) for t in ("sum", "dif")}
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
                for t in ln:
                    ln[t][q] = ln_t[t][p]
                continue
            if new[a] and not new[b]:
                a, b = b, a                                                # b is the new sample (or both are)
            pe = pid[ce[qi[q]], ce[qj[q]]]                                 # the edge pair: every new sample replaced by the edge sample
            no_min[q] = (int(pe) in P_IN) and not np.isfinite(rin[q])      # (the outside form at every separation then)
            hq = self.r < r_hold[1 if new[a] else 0]                       # shells that carry the edge pair's m_pm
            for t in ln:
                lb2_q = 2 * np.log(0.5 * (bn[qi[q]] + bn[qj[q]]))             # ln b^2 of the requested pair

                def carry(fixed_x, m_itself):
                    """the continued ln mt of the pair; m_itself: the line is drawn through ln m_pm, not ln mt"""
                    def src(l, m):
                        p = pid[l, m]
                        return (_at_x(ln_t[t][p], rin_t[p], rin[q], lr) if fixed_x else ln_t[t][p]) + (lb2_t[p] if m_itself else 0.0)
                    if not new[a]:
                        y_ = _cont(np.array([src(c[a], m) for m in K]), lb, lbn[b], anchor)
                    elif two == "line":
                        y_ = _cont(np.array([_cont(np.array([src(l, m) for m in K]), lb, lbn[b], anchor) for l in K]), lb, lbn[a], anchor)
                    else:
                        y_ = (_cont(np.array([src(e, m) for m in K]), lb, lbn[b], anchor)
                              + _cont(np.array([src(m, e) for m in K]), lb, lbn[a], anchor) - src(e, e))
                    return y_ - (lb2_q if m_itself else 0.0)

                yr = carry(False, raw or hybrid)
                if mode == "r" or not np.isfinite(rin[q]):
                    y = yr
                else:
                    yx = carry(True, raw)
                    both = np.isfinite(yx) & np.isfinite(yr)
                    y = yx if mode == "x" else np.where(both, w * yx + (1 - w) * yr, np.where(np.isfinite(yr), yr, yx))
                ye = ln_t[t][pe] + lb2_t[pe] - lb2_q                       # the edge pair's ln m_pm at the same r (as ln mt of this pair)
                if clip is not None:                                       # ln m_pm within ln(clip) of the edge pair's
                    yc = np.where(np.isfinite(ye), np.clip(y, ye - np.log(clip), ye + np.log(clip)), y)
                    clipped[q] |= np.isfinite(y) & (yc != y) & ~hq
                    y = yc
                hh = hq & np.isfinite(ye)
                y = np.where(hh, ye, y)
                held[q] |= hh
                ln[t][q] = y
        bb2 = (0.5 * (bn[qi] + bn[qj])) ** 2
        out = self._finish(m10, b1, bb2, rin, ln, lg, qi, qj, ol.get("inside_r_min"), no_min)
        near = pnew[:, None] & (self.r < C20_NEW_PAIR_R)[None] & np.isfinite(out["m20"])
        out.update({"extrapolated": new, "pair_extrapolated": pnew, "clipped_level": c, "clipped": clipped & np.isfinite(out["msum"]),
                    "beyond_validated": lg < LGN_EXTRAP_VALIDATED - extrap.LGN_TOL,
                    "held": held & np.isfinite(out["msum"]), "c20_caution": out["c20_caution"] | near,
                    "m10_held": np.asarray(ol["held"], bool) if "held" in ol else np.zeros(m10.shape, bool)})
        if self.key != 0.25:
            from .zvelthr_zpredict import continuation_record  # haloemu: relative import
            out["validity"] = continuation_record(self.key, "second")
            out["continuation"] = "rule"
            if continuation == "measured" and pnew.any():
                self._measured(out, theta_in, theta, lg, qi, qj, pnew, pid[ce[qi], ce[qj]])
        return out

    def _measured(self, out, theta_in, theta, lg, qi, qj, pnew, edge_pair) -> None:
        """The pairs with a sparser sample, in place (ptbb.velthr.zmeasured): c20 = the emulated c20 of the edge pair x the measured ratio,
        m10 = the m10 emulator's corrected value, m02 unchanged; m20, m_sum, m_dif and the flags of c20 follow."""
        from . import zvelthr_zmeasured as zmeasured  # haloemu: relative import
        m10c = np.asarray(self.m10.predict_levels(theta, lg, continuation="measured")["m10"], float)
        tr = self.predict(theta_in)                                         # the trained pairs at this cosmology
        c20_t = tr["m20"] - tr["m10"] ** 2
        rows = np.flatnonzero(pnew)
        rule = {k: np.array(out[k], float) for k in ("m10", "msum", "mdif", "m20", "c20")}
        rule.update({k: np.array(out[k], bool) for k in ("held", "clipped", "m10_held", "c20_caution", "c20_not_positive")})
        m10, m20, m02 = np.array(out["m10"], float), np.array(out["m20"], float), np.asarray(out["m02"], float)
        no_edge = np.zeros(m20.shape, bool)
        for q in rows:
            edge = c20_t[edge_pair[q]]
            c20 = edge * np.exp(zmeasured.ln_rho_pair("c20", self.key, lg[qi[q]], lg[qj[q]]))
            # Where the edge pair's emulated c20 is not positive (some cells near the minimum separation) the ratio has nothing to
            # scale: a ratio of 2.5-28 on a negative number gave m20 and m_sum below zero there (review of 2026-12-22, finding A1).
            # Those cells take the rule's m20 and are marked `c20_edge_not_positive`.
            fall = np.isfinite(rule["m20"][q]) & np.isfinite(edge) & (edge <= 0)
            m10[q] = m10c[q]
            m20[q] = np.where(np.isfinite(rule["m20"][q]), np.where(fall, rule["m20"][q], c20 + m10[q] ** 2), np.nan)
            no_edge[q] = fall
        msum, mdif, c20 = m20 + m02, m20 - m02, m20 - m10 ** 2
        held = pnew[:, None] & (self.r < float(zmeasured.T.TABLES["c20"][f"{self.key:.2f}"]["r_first_full"]) * (1 - 1e-9))[None]
        with np.errstate(all="ignore"):
            bad = np.isfinite(c20) & (c20 <= 0)
            caution = np.isfinite(c20) & ((c20 <= 0) | (m10 ** 2 > C20_CAUTION * c20) | out["continued_inward"] | held
                                          | (self.r < C20_NEW_PAIR_R)[None])
            lsum, ldif = np.log(msum / out["b2_pair"][:, None]), np.log(mdif / out["b2_pair"][:, None])
        new = pnew[:, None]                                                 # the trained pairs keep their values to the last digit
        out.update({"m10": m10, "m20": m20, "msum": np.where(new, msum, out["msum"]), "mdif": np.where(new, mdif, out["mdif"]),
                    "c20": np.where(new, np.where(bad, np.nan, c20), out["c20"]),
                    "c20_not_positive": np.where(new, bad, out["c20_not_positive"]), "c20_caution": np.where(new, caution, out["c20_caution"]),
                    "ln_msum_b2": np.where(new, lsum, out["ln_msum_b2"]), "ln_mdif_b2": np.where(new, ldif, out["ln_mdif_b2"]),
                    "not_covered": np.where(new, ~np.asarray(out["inside_r_min"], bool) & ~np.isfinite(msum), out["not_covered"])
                    if out.get("inside_r_min") is not None else out["not_covered"],
                    "held": np.asarray(out["held"], bool) & ~new, "clipped": np.asarray(out["clipped"], bool) & ~new,
                    "m10_held": np.asarray(out["m10_held"], bool) & ~new,
                    "mdif_not_positive": np.isfinite(np.where(new, mdif, out["mdif"])) & (np.where(new, mdif, out["mdif"]) <= 0),
                    "rule": rule, "continuation": "measured", "measured_ratio_held": held & np.isfinite(msum) & ~no_edge,
                    "c20_edge_not_positive": no_edge})
