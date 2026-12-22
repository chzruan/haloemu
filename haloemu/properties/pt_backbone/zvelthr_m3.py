# Copied from ptbackbone scripts/vel_m3_predict.py (commit 5664a08, sha256 408339f7ca4abd6e8465c820b8eacdab6d32663529ae1a900cbaf58a45c4de1f) for haloemu's pairwise-velocity emulators at the
# redshifts 0.50, 0.75, 1.00 (haloemu/properties/pt_backbone/zvelthr_m3.py; 2026-12-21). Only the import lines marked below were changed (relative imports inside this subpackage) and the 3 lines that put ptbackbone's folders on sys.path are commented out (marked '# haloemu: not run'); nothing else was edited.
# Origin: <data>/ptbackbone (branch master).
# haloemu also holds an OLDER copy of this file, velthr_m3.py (commit 9430c94, sha256 fcfd27ac59dae0ee55df89e3d7804794b3ce31fa29216682281eee79b77146fc): the z = 0.25 entries
# were released with it and run on it, and it is left as it is, so that no z = 0.25 answer can change. This copy serves the
# redshifts 0.50, 0.75 and 1.00 only.
# M3.__init__ reads ptbackbone's data root: haloemu never calls it (velocity_redshift.py builds the object from the stored files).
# ---- end of the header written for haloemu; below it the file is ptbackbone's but for the marked lines ----
"""The call path of the two third-moment emulators saved by scripts/vel_m3_emulate.py (LCDM, grid59, v1; USER 2026-11-28).

    P = M3()                             # <data_root>/velthr/m3/v2-grid59/emulator.npz and the served m10 emulator
    out = P.predict(theta)               # theta = (Omega_m, h, n_s, S_8)
    P = M3("fRn1")                       # f(R): the LCDM file plus emulator_fRn1.npz (the emulated difference), the fRn1 m10 emulator
    out = P.predict(theta5)              # theta5 = (Omega_m, h, n_s, S_8, lg |fR0|)
f(R) (scripts/vel_m3_emulate_fR.py, 2026-11-28): y_fR(theta5) = y_LCDM(theta5[:4]) + d(theta5), block by block; BOTH gravities are
divided by the LCDM twin's bbar^3 (the LCDM bias at theta5[:4]: `b1_norm`, `bbar`; no f(R) bias enters), r_infall and the minimum
separation come from the fRn1 m10 emulator. The LCDM call is unchanged by this (M3(), M3("LCDM"), and the first version's M3(path)).

Quantities: m30 = <v_r^3>, m12 = <v_r v_t^2> of halo pairs (moments about zero, both negative). The two saved emulators give
    y30 = ln(-m30 / bbar^3),  y12 = ln(-m12 / bbar^3),  bbar = (b1_i + b1_j) / 2,
on x = r / r_infall inside and on the fixed shells outside (hand-over 10-43 Mpc/h): the layout of the second-moment emulators, whose
composition (scripts/vel_msum_mdif_predict.py: compose) is used here unchanged. At a cosmology the served m10 emulator
(ptbb.velthr.predict.VelThr, m10 v6-grid59) gives m10, the bias b1 of the 28 samples and the minimum-separation mask; r_infall of each
pair is read off that m10 (r_infall_all of the second-moment call path). Fitted here: nothing. Imported: b1, m10, r_infall, the mask.

Coverage (USER 2026-11-28: "the emulators need to cover the full-scale of data (especially min r)"): compose3 returns a value in
EVERY cell outside the pair's minimum separation. The second-moment composition leaves two kinds of cells empty; here they are
served and marked:
    on_fixed_shells     a pair of the x-grid set whose emulated m10 has no infall minimum inside 6 Mpc/h at the cosmology asked for
                        (dense pairs at low Omega_m) has no x. It is then served as the pairs that never have a minimum are: from an
                        emulator of the same quantity on the fixed shells (block "inner_r": the x-grid pairs, shells below 43 Mpc/h),
                        with the same hand-over to the outer zone at 10-43 Mpc/h. The switch is a jump of the size of the difference
                        between the two emulators;
    continued_inward    a shell outside the minimum separation but inside the pair's first emulated shell (x below the first node of
                        the x grid: cosmologies with a large r_infall, Omega_m below about 0.23; or a shell that fewer than half of
                        the training cosmologies measure): the straight line in ln r through the pair's first two emulated shells
                        (the rule of the second-moment call path). ROUGH: at the training cosmologies these cells (1343 of 1.48
                        million, the first one to four shells of pairs at ten cosmologies) are off by a median 37 % in m30 and
                        55 % in m12, a tenth of them by a factor of 3 or more (tables of vel_m3_emulate.py);
    inward_fixed_shells only in a file trained with --inward shells: such a shell takes the curve of the fixed-shell emulator (block
                        "inner_r") shifted in y to meet the pair's x-zone curve at its first shell there, and the straight line
                        only where that has no value. Tried 2026-11-28 and no better (m30: median 42 % in the same cells; three
                        leave-one-out folds 33-49 % for m30, 61-88 % for m12), so the straight line is served;
    bridged             a shell without a value between two emulated shells of the pair: straight line in ln r between them.
What is returned by M3.predict ([pair, 59 shells] unless noted; "no value" is NaN, never zero):
    m30, m12, ln_m30_b3, ln_m12_b3    the emulated moments (always negative) and the emulated quantities;
    m30_<flag>, m12_<flag>            the four marks above, per moment;
    not_covered                       True where a pair is outside its minimum separation and a moment still has no value (expected
                                      nowhere; read it);
    no_infall_minimum [pair]          the pairs served on the fixed shells below 10 Mpc/h (first mark above);
    edge_shell                        the first shell of a pair outside its minimum separation (the largest errors: tables);
    inside_r_min, m10, r_infall [pair], b1 [28], bbar [pair], pair_i, pair_j, lg_nbar, r.
A file trained with --max-level N holds the pairs among the samples 0..N only (their rows in the 406: `pair_rows`).
"""
from __future__ import annotations

import os
import sys

import numpy as np

# REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # haloemu: not run
# sys.path.insert(0, REPO)  # haloemu: not run
# sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # haloemu: not run
from .smallscale_emulator import WeightEmulator  # noqa: E402  # haloemu: relative import
from .smallscale_model import taper  # noqa: E402  # haloemu: relative import
from .velthr_model import DATA_ROOT  # noqa: E402  # haloemu: relative import
from .zvelthr_msum_mdif import compose, r_infall_all  # noqa: E402   (the second-moment composition and r_infall, unchanged)  # haloemu: relative import

# the generations of the saved files: folder under <data_root>/velthr/m3 -> the halocat release of corrected raw moments it is
# trained on. v1-grid59: every separation corrected by the fixed ratio of the LCDM fiducial (served; haloemu and the paper cite it).
# v2-grid59 (2026-11-28, USER "good, adopt this version of correction"): release vel59-raw-ratio-v3, the same ratio to the power
# w(r), w = 0 below 5 Mpc/h (uncorrected) and 1 above 20 Mpc/h. The call M3() without `version` reads v2-grid59 since 2026-11-28.
VERSIONS = {"v1-grid59": "vel59-raw-ratio-v1", "v2-grid59": "vel59-raw-ratio-v3"}


def folder(version: str = "v2-grid59") -> str:
    if version not in VERSIONS:
        raise ValueError(f"version is one of {sorted(VERSIONS)}, got {version!r}")
    return os.path.join(DATA_ROOT, "velthr", "m3", version)


DEFAULT_VERSION = "v2-grid59"         # since 2026-11-28 (haloemu and the paper use the retrained files); v1-grid59 by name
DEFAULT = os.path.join(folder(DEFAULT_VERSION), "emulator.npz")
DEFAULT_FR = os.path.join(folder(DEFAULT_VERSION), "emulator_fRn1.npz")
LAYOUT_KEYS = ("r", "xn", "keep_in", "P_IN", "P_FIX", "j_lo", "j_core", "hand")
TARGETS = ("m30", "m12")
BLOCKS = ("inner", "core", "outer", "fixed", "inner_r")       # the second-moment blocks and the x-grid pairs on the fixed shells
FLAGS = ("on_fixed_shells", "inward_fixed_shells", "continued_inward", "bridged")


def compose3(block, L: dict, rin: np.ndarray, has: np.ndarray, inward: str = "line"):
    """ln[-m / bbar^3] on the 59 shells [pair, 59] from the blocks of one target, with a value in every cell of `has` [pair, 59]
    (the cells outside the minimum separation), and the marks FLAGS [pair, 59] of the cells the second-moment composition leaves
    empty (module description). block(name) returns the block's array (NaN where a cell is not emulated); L the layout (r, xn,
    keep_in, P_IN, P_FIX, j_lo, j_core, hand); rin [pair] the r_infall to use; inward, for the shells inside the x grid: "line" (the
    straight line, served) or "shells" (the fixed-shell emulator joined to the x zone, then the straight line; tried, no better)."""
    assert inward in ("shells", "line"), inward
    r, P_IN, hand = L["r"], L["P_IN"], tuple(L["hand"])
    lr, ar = np.log(r), np.arange(r.size)
    got = {}

    def blk(name):
        if name not in got:
            got[name] = block(name)
        return got[name]

    y = compose(blk, L, rin)                                               # the second-moment composition
    fl = {k: np.zeros(y.shape, bool) for k in FLAGS}
    no_min = np.flatnonzero(~np.isfinite(rin[P_IN]))                       # x-grid pairs without an r_infall here
    if no_min.size:
        s_in, s_out, w = np.flatnonzero(r < hand[1]), np.flatnonzero(r >= hand[0]), taper(r, hand)
        for q in no_min:
            a, b = np.full(r.size, np.nan), np.full(r.size, np.nan)
            a[s_in], b[s_out] = blk("inner_r")[q], blk("outer")[P_IN[q]]
            both = np.isfinite(a) & np.isfinite(b)                         # (the hand-over of compose, with a in place of the x zone)
            y[P_IN[q]] = np.where(both, w * a + (1 - w) * b, np.where(w >= 1.0, a, np.where(w <= 0.0, b, np.where(np.isfinite(b), b, a))))
            fl["on_fixed_shells"][P_IN[q]] = np.isfinite(a) & (w > 0.0)
    y = np.where(has, y, np.nan)
    row = np.full(rin.size, -1)
    row[P_IN] = np.arange(P_IN.size)
    for p in np.flatnonzero((has & ~np.isfinite(y)).any(1)):
        f = np.flatnonzero(np.isfinite(y[p]))
        if f.size < 2:
            continue
        if inward == "shells" and row[p] >= 0 and np.isfinite(rin[p]):     # an x-grid pair with an x: shells inside its first node
            a = np.full(r.size, np.nan)
            a[r < hand[1]] = blk("inner_r")[row[p]]
            take = has[p] & ~np.isfinite(y[p]) & (ar < f[0]) & np.isfinite(a)
            if take.any() and np.isfinite(a[f[0]]):
                y[p, take] = a[take] + (y[p, f[0]] - a[f[0]])
                fl["inward_fixed_shells"][p] = take
                f = np.flatnonzero(np.isfinite(y[p]))
        gap = has[p] & ~np.isfinite(y[p])
        inw, mid = gap & (ar < f[0]), gap & (ar > f[0]) & (ar < f[-1])
        y[p, mid] = np.interp(lr[mid], lr[f], y[p, f])
        y[p, inw] = y[p, f[0]] + (y[p, f[1]] - y[p, f[0]]) / (lr[f[1]] - lr[f[0]]) * (lr[inw] - lr[f[0]])
        fl["continued_inward"][p], fl["bridged"][p] = inw, mid
    return y, fl


class M3:
    def __init__(self, gravity: str = "LCDM", path: str = None, path_fr: str = None, version: str = DEFAULT_VERSION, key: float = None):
        """key: a redshift of December 2026 (0.50, 0.75, 1.00; 2026-12-20): the emulators of <data_root>/velthr/m3/<version>_z<key>/ with
        the m10 and bias emulators of that redshift (ptbb.velthr.zpredict.VelThrz). None or 0.25: z = 0.25 as before."""
        if gravity not in ("LCDM", "fRn1"):                                 # the first version's call M3(path)
            gravity, path = "LCDM", gravity
        self.key = 0.25 if key is None else round(float(key), 2)
        tag = ""
        if self.key == 0.25:
            from .zvelthr_predict import VelThr  # haloemu: relative import
        else:
            from .redshifts import ztag  # haloemu: relative import
            from .zvelthr_zpredict import VelThrz  # haloemu: relative import
            tag = ztag(self.key)

            def VelThr(moment, g):
                return VelThrz(moment, g, self.key)
        self.gravity, self.version = gravity, version
        from .zvelthr_zpredict import check_file_redshift  # haloemu: relative import
        path = path or os.path.join(folder(version) + tag, "emulator.npz")        # (a `path` wins over `version`; so does `path_fr`)
        z = np.load(path)
        check_file_redshift(z, self.key, path)
        self.L = {k: z[k] for k in LAYOUT_KEYS}
        self.r, self.pi, self.pj, self.rows = z["r"], z["pi"], z["pj"], z["pair_rows"]
        self.r_infall_max = float(z["r_infall_max"])
        self.inward = str(z["inward"])
        self.blocks, self.diff, self.m10_lcdm = self._load(z), None, None
        if gravity == "fRn1":                                              # the difference blocks, on the LCDM layout
            path_fr = path_fr or os.path.join(folder(version) + tag, "emulator_fRn1.npz")
            zf = np.load(path_fr)
            check_file_redshift(zf, self.key, path_fr)
            for k in LAYOUT_KEYS[1:]:
                assert np.array_equal(zf[k], z[k]), f"the f(R) file was built on another layout ({k})"
            assert str(zf["norm"]) == "lcdm" and str(zf["inward"]) == self.inward and np.array_equal(zf["pair_rows"], self.rows)
            self.diff, self.m10_lcdm = self._load(zf), VelThr("m10", "LCDM")    # (the second: the LCDM bias at theta5[:4])
        self.m10 = VelThr("m10", gravity)
        assert np.allclose(self.m10.G["r"], self.r)

    @staticmethod
    def _load(z):
        blocks = {}
        for k in TARGETS:
            blocks[k] = {}
            for b in BLOCKS:
                em, cells = WeightEmulator.from_arrays(z, pre=f"{k}_{b}_"), z[f"{k}_{b}_cells"]
                # the saved "<k>_<b>_shape" is the BLOCK's shape (pairs x nodes or shells); the emulator inside works on the kept cells
                em.shape = (int(cells.sum()), 1)
                blocks[k][b] = (em, cells, tuple(int(x) for x in z[f"{k}_{b}_shape"]))
        return blocks

    @staticmethod
    def _eval1(blocks, k, b, theta):
        em, cells, shape = blocks[k][b]
        out = np.full(int(np.prod(shape)), np.nan)
        out[cells] = em.predict(np.atleast_2d(theta))[0, :, 0]
        return out.reshape(shape)

    def _eval(self, k, b, theta):
        if self.diff is None:
            return self._eval1(self.blocks, k, b, theta)
        return self._eval1(self.blocks, k, b, theta[:4]) + self._eval1(self.diff, k, b, theta)

    def norm_bias(self, theta, b1):
        """b1 [28] of the samples that divides the curves: the gravity's own for LCDM, the LCDM twin's for fRn1"""
        return b1 if self.diff is None else np.asarray(self.m10_lcdm.predict(theta[:4])["b1"], float)

    def ln_y(self, theta, rin, has) -> dict:
        """{moment: (ln[-m / bbar^3], marks)} at theta for a given r_infall [pair] and the cells that need a value [pair, 59]"""
        return {k: compose3(lambda b, k=k: self._eval(k, b, theta), self.L, rin, has, self.inward) for k in TARGETS}

    def predict(self, theta) -> dict:
        theta = np.asarray(theta, float)
        if theta.shape != ((4,) if self.diff is None else (5,)):
            raise ValueError(f"{self.gravity}: theta = (Omega_m, h, n_s, S_8" + (")" if self.diff is None else ", lg |fR0|)") + f", got shape {theta.shape}")
        o = self.m10.predict(theta)
        m10, b1 = np.asarray(o["m10"], float)[self.rows], np.asarray(o["b1"], float)
        inside = np.asarray(o["inside_r_min"], bool)[self.rows]
        rin = r_infall_all(m10, self.r, self.r_infall_max)
        bn = self.norm_bias(theta, b1)
        bbar = 0.5 * (bn[self.pi] + bn[self.pj])
        has = ~inside
        res = self.ln_y(theta, rin, has)
        out = {"r": self.r, "pair_i": self.pi, "pair_j": self.pj, "pair_rows": self.rows, "lg_nbar": o["lg_nbar"], "b1": b1, "b1_norm": bn, "bbar": bbar,
               "r_infall": rin, "m10": m10, "inside_r_min": inside}
        miss = np.zeros(has.shape, bool)
        for k in TARGETS:
            y, fl = res[k]
            out[f"ln_{k}_b3"], out[k] = y, -np.exp(y) * bbar[:, None] ** 3
            out.update({f"{k}_{name}": v for name, v in fl.items()})
            miss |= has & ~np.isfinite(y)
        no_min = np.zeros(self.pi.size, bool)
        no_min[self.L["P_IN"]] = ~np.isfinite(rin[self.L["P_IN"]])
        edge = np.zeros(has.shape, bool)                                   # the first shell outside the minimum separation
        k0 = np.argmax(has, axis=1)                                        # (a pair that starts at the grid's first shell has none)
        sel = has.any(1) & (k0 > 0)
        edge[np.flatnonzero(sel), k0[sel]] = True
        out.update({"not_covered": miss, "no_infall_minimum": no_min, "edge_shell": edge})
        return out
