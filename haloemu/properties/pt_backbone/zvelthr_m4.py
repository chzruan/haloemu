# Copied from ptbackbone scripts/vel_m4_predict.py (commit 5664a08, sha256 25463eabd6dc89d855778cf3c85cb435fb8b2e2cb0c33925edc7c63758332be7) for haloemu's pairwise-velocity emulators at the
# redshifts 0.50, 0.75, 1.00 (haloemu/properties/pt_backbone/zvelthr_m4.py; 2026-12-21). Only the import lines marked below were changed (relative imports inside this subpackage) and the 3 lines that put ptbackbone's folders on sys.path are commented out (marked '# haloemu: not run'); nothing else was edited.
# Origin: <data>/ptbackbone (branch master).
# haloemu also holds an OLDER copy of this file, velthr_m4.py (commit 44238db, sha256 05cf81f115b384f74c8c370f420e52497039edc95d2ec4490e52d79f9f77d9bf): the z = 0.25 entries
# were released with it and run on it, and it is left as it is, so that no z = 0.25 answer can change. This copy serves the
# redshifts 0.50, 0.75 and 1.00 only.
# M4.__init__ and M4fR.__init__ read ptbackbone's data root: haloemu never calls them (velocity_redshift.py builds the objects from
# the stored files, with M4fR's check of the LCDM file's sha256 made on the stored bytes). velthr_source has no file_sha256: that
# import sits inside M4fR.__init__ and is never reached. central() builds ptbackbone's own lower-moment objects: not used.
# ---- end of the header written for haloemu; below it the file is ptbackbone's but for the marked lines ----
"""The call path of the three fourth-moment emulators saved by scripts/vel_m4_emulate.py (LCDM, grid59, v1; USER 2026-11-28).

    P = M4()                             # <data_root>/velthr/m4/v2-grid59/emulator.npz and the served m10 emulator
    P = M4(version="v1-grid59")          # the first files, trained on halocat release vel59-raw-ratio-v2 (VERSIONS below)
    P = M4("fRn1")                       # f(R): class M4fR below (the LCDM file plus emulator_fRn1.npz, the emulated difference;
                                         # theta5 = (Omega_m, h, n_s, S_8, lg |fR0|); only v2-grid59 has an f(R) file)
Default version since 2026-11-28: v2-grid59 (haloemu and the paper use the retrained files); v1-grid59 stays reachable by name.
The first call form M4(path) is still accepted.
    out = P.predict(theta)               # theta = (Omega_m, h, n_s, S_8)
    cen = P.central(theta)               # c40, c22, c04 built from the emulated moments of all orders

Quantities: m40 = <v_r^4>, m22 = <v_r^2 v_t^2>, m04 = <v_t^4> of halo pairs (moments about zero, v_t one transverse component; all
positive). The three saved emulators give y = ln(m / bbar^4), bbar = (b1_i + b1_j) / 2, on ONE tabulation: the 59 fixed shells in r
for all 406 pairs (USER: "r / r_inf is not needed in this case", "use fixed shells", "no need for mix r rules, just use one"). No
x = r / r_infall axis, no zones, no hand-over. Per moment the tabulated cells are held by two blocks (2026-11-28): A, the cells
measured by every training cosmology THAT HAS THE PAIR AT ALL (model 1 lacks the two densest samples and enters with the cells it
has; corrected 2026-11-28, review B4: this said "every training cosmology"), and B, the other tabulated cells (the shells near the
minimum separation); the two are fitted separately and nothing joins them: the step from the last B shell to the first A shell of
a pair is wrong by a median 8-15 % at the fiducial (review A4; PROGRESS, 'Independent review, 2026-11-28'). A cell takes its
value from the block that holds it (a file made with --blocks one has the single block "all"). Fitted here: nothing. Imported: b1 and the minimum-separation mask (the served m10
emulator); for central(): m10 (m10 emulator), m20 and m02 (second-moment emulators), m30 and m12 (third-moment emulators).

Coverage: every cell outside the pair's minimum separation has a value. A cell the tabulation does not hold (fewer than the kept
share of the training cosmologies measure it: the first shells of a pair at cosmologies with a small minimum separation) is served
by the straight-line rule of the third moments (scripts/vel_m3_levels.py: fill, imported unchanged) and marked:
    <moment>_continued_inward   inside the pair's first tabulated shell: the straight line in ln r through its first two values. ROUGH;
    <moment>_bridged            between two tabulated shells: the straight line in ln r between them.
Returned by predict ([pair, 59] unless noted; "no value" is NaN): m40, m22, m04, ln_<moment>_b4, the two marks per moment,
not_covered (outside the minimum separation and still no value: expected nowhere), edge_shell (the first shell of a pair outside
its minimum separation), inside_r_min, b1 [28], bbar [pair], pair_i, pair_j, pair_rows, lg_nbar, r.
central(theta): c40 = m40 - 4 m10 m30 + 6 m10^2 m20 - 3 m10^4, c22 = m22 - 2 m10 m12 + m10^2 m02, c04 = m04 (never emulated: USER
"I still suggest using the raw moments ... instead of the central moments"), with the raw moments they were built from.
"""
from __future__ import annotations

import os
import sys

import numpy as np

# REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # haloemu: not run
# sys.path.insert(0, REPO)  # haloemu: not run
# sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # haloemu: not run
from .smallscale_emulator import WeightEmulator  # noqa: E402  # haloemu: relative import
from .velthr_model import DATA_ROOT  # noqa: E402  # haloemu: relative import
from .zvelthr_m3_levels import fill  # noqa: E402     (the straight-line rule of the third moments, unchanged)  # haloemu: relative import

# the generations of the saved file: folder under <data_root>/velthr/m4 -> the halocat release of corrected raw moments it is
# trained on (v2: the fiducial ratio at every separation; v3, adopted 2026-11-28: the ratio to the power w(r), 0 below 5 Mpc/h and
# 1 above 20), and the folder of the third-moment files of the same correction, which central() reads with it
VERSIONS = {"v1-grid59": "vel59-raw-ratio-v2", "v2-grid59": "vel59-raw-ratio-v3"}
M3_VERSION = {"vel59-raw-ratio-v2": "v1-grid59", "vel59-raw-ratio-v3": "v2-grid59"}


def folder(version: str = "v2-grid59") -> str:
    if version not in VERSIONS:
        raise ValueError(f"version is one of {sorted(VERSIONS)}, got {version!r}")
    return os.path.join(DATA_ROOT, "velthr", "m4", version)


DEFAULT_VERSION = "v2-grid59"
VERSION_FR = "v2-grid59"                 # the folder with an f(R) file
DEFAULT = os.path.join(folder(DEFAULT_VERSION), "emulator.npz")
TARGETS = ("m40", "m22", "m04")
FLAGS = ("continued_inward", "bridged")
POWER = 4


def compose4(table, r, has):
    """ln[m / bbar^4] on the 59 shells [pair, 59] from the one tabulation `table` (NaN where a cell is not tabulated), with a value in
    every cell of `has` [pair, 59] (the cells outside the minimum separation), and the marks {continued_inward, bridged}."""
    y, inward, bridged = fill(np.array(table, float), has, r)
    return y, {"continued_inward": inward, "bridged": bridged}


def _m10_class(key: float):
    """(the m10 predictor's constructor, the folders' redshift tag): VelThr and '' at z = 0.25; at a redshift of December 2026 the
    predictor of that redshift (ptbb.velthr.zpredict.VelThrz) and '_z<key>'."""
    if key == 0.25:
        from .zvelthr_predict import VelThr  # haloemu: relative import
        return VelThr, ""
    from .redshifts import ztag  # haloemu: relative import
    from .zvelthr_zpredict import VelThrz  # haloemu: relative import
    return (lambda moment, g: VelThrz(moment, g, key)), ztag(key)


class M4:
    gravity = "LCDM"

    def __new__(cls, gravity: str = "LCDM", *args, **kwargs):
        if cls is M4 and gravity == "fRn1":                                 # M4("fRn1", ...) is the f(R) call path (class M4fR)
            return M4fR(*args, **kwargs)
        return super().__new__(cls)

    def __init__(self, gravity: str = "LCDM", path: str = None, allow_dry_run: bool = False, version: str = DEFAULT_VERSION, key: float = None):
        """key: a redshift of December 2026 (0.50, 0.75, 1.00; 2026-12-20): the files of <data_root>/velthr/m4/<version>_z<key>/ with the
        m10 emulator of that redshift (ptbb.velthr.zpredict.VelThrz: the minimum separation). None or 0.25: z = 0.25 as before."""
        if gravity != "LCDM":                                               # the first call form M4(path)
            gravity, path = "LCDM", gravity
        self.key = 0.25 if key is None else round(float(key), 2)
        VelThr, tag = _m10_class(self.key)
        from .zvelthr_zpredict import check_file_redshift  # haloemu: relative import
        path = path or os.path.join(folder(version) + tag, "emulator.npz")    # (a `path` wins over `version`)
        z = np.load(path)
        check_file_redshift(z, self.key, path)
        self.path = path
        self.dry_run = bool(z["dry_run"])
        if self.dry_run and not allow_dry_run:
            raise ValueError(f"{path} is a DRY RUN on uncorrected data, not an emulator to use")
        self.release = str(z["release"])
        self.r, self.pi, self.pj, self.rows = z["r"], z["pi"], z["pj"], z["pair_rows"]
        self.block_names = [str(b) for b in z["blocks"]]
        self.blocks = {}
        for k in TARGETS:
            self.blocks[k] = {}
            for b in self.block_names:
                em, cells = WeightEmulator.from_arrays(z, pre=f"{k}_{b}_"), z[f"{k}_{b}_cells"]
                em.shape = (int(cells.sum()), 1)                            # (the saved "<k>_<b>_shape" is the table's shape, pairs x shells)
                self.blocks[k][b] = (em, cells, tuple(int(x) for x in z[f"{k}_{b}_shape"]))
        self.m10 = VelThr("m10", "LCDM")
        assert np.allclose(self.m10.G["r"], self.r)
        self._lower = None

    def _eval(self, k, theta):
        """the tabulation of moment k at theta [pair, 59]: every cell from the block that holds it; NaN where no block does"""
        out = None
        for em, cells, shape in self.blocks[k].values():
            if out is None:
                out = np.full(int(np.prod(shape)), np.nan)
            out[cells] = em.predict(np.atleast_2d(theta))[0, :, 0]
        return out.reshape(shape)

    def ln_y(self, theta, has) -> dict:
        """{moment: (ln[m / bbar^4], marks)} at theta for the cells that need a value [pair, 59]"""
        return {k: compose4(self._eval(k, theta), self.r, has) for k in TARGETS}

    def predict(self, theta) -> dict:
        theta = np.asarray(theta, float)
        if theta.shape != (4,):
            raise ValueError(f"theta = (Omega_m, h, n_s, S_8), got shape {theta.shape}")
        o = self.m10.predict(theta)
        b1, inside = np.asarray(o["b1"], float), np.asarray(o["inside_r_min"], bool)[self.rows]
        bbar, has = 0.5 * (b1[self.pi] + b1[self.pj]), ~inside
        out = {"r": self.r, "pair_i": self.pi, "pair_j": self.pj, "pair_rows": self.rows, "lg_nbar": o["lg_nbar"], "b1": b1, "bbar": bbar,
               "inside_r_min": inside}
        miss = np.zeros(has.shape, bool)
        for k, (y, fl) in self.ln_y(theta, has).items():
            out[f"ln_{k}_b4"], out[k] = y, np.exp(y) * bbar[:, None] ** POWER
            out.update({f"{k}_{name}": v for name, v in fl.items()})
            miss |= has & ~np.isfinite(y)
        edge = np.zeros(has.shape, bool)                                   # the first shell outside the minimum separation
        k0 = np.argmax(has, axis=1)
        sel = has.any(1) & (k0 > 0)
        edge[np.flatnonzero(sel), k0[sel]] = True
        out.update({"not_covered": miss, "edge_shell": edge})
        return out

    def central(self, theta) -> dict:
        """c40, c22, c04 [pair, 59] from the emulated moments about zero of all orders (m10; m20, m02; m30, m12; m40, m22, m04) at
        theta; NaN where any of them has no value. Nothing here is emulated as a central moment."""
        if self._lower is None:
            from .zvelthr_m3 import M3  # haloemu: relative import
            from .zvelthr_msum_mdif import MsumMdif  # haloemu: relative import
            # the third moments trained on the same correction as this file (a test file's release is in neither table: v1-grid59).
            # NB the second moments and m10 have ONE generation, corrected at every separation (their own releases)
            self._lower = (MsumMdif("LCDM", key=self.key), M3("LCDM", version=M3_VERSION.get(self.release, "v1-grid59"), key=self.key))
        o, s, t = self.predict(theta), self._lower[0].predict(theta), self._lower[1].predict(theta)
        assert self.rows.size == 406, "central() needs a file trained on all 28 samples"
        m10, m20, m02, m30, m12 = (np.asarray(v, float) for v in (s["m10"], s["m20"], s["m02"], t["m30"], t["m12"]))
        with np.errstate(invalid="ignore"):
            c40 = o["m40"] - 4.0 * m10 * m30 + 6.0 * m10 ** 2 * m20 - 3.0 * m10 ** 4
            c22 = o["m22"] - 2.0 * m10 * m12 + m10 ** 2 * m02
        return {"c40": c40, "c22": c22, "c04": o["m04"].copy(), "m10": m10, "m20": m20, "m02": m02, "m30": m30, "m12": m12,
                "m40": o["m40"], "m22": o["m22"], "m04": o["m04"], "inside_r_min": o["inside_r_min"], "r": self.r,
                "pair_i": self.pi, "pair_j": self.pj}


# ---------------------------------------------------------------- f(R): the LCDM file plus the emulated difference (folded in from
# scripts/vel_m4_predict_fR.py, 2026-11-28; that file keeps the name M4fR for the scripts and records that import it)
class M4fR:
    gravity = "fRn1"

    def __init__(self, path: str = None, path_fr: str = None, version: str = VERSION_FR, key: float = None):
        self.version = version
        self.key = 0.25 if key is None else round(float(key), 2)            # a redshift of December 2026, as M4
        VelThr, tag = _m10_class(self.key)
        self.lcdm = M4("LCDM", path, version=version, key=self.key)         # the LCDM part: the saved LCDM file (a `path` wins over `version`)
        from .velthr_source import file_sha256  # haloemu: relative import
        from .zvelthr_zpredict import check_file_redshift  # haloemu: relative import
        path_fr = path_fr or os.path.join(folder(version) + tag, "emulator_fRn1.npz")
        zf = np.load(path_fr)
        check_file_redshift(zf, self.key, path_fr)
        if "lcdm_file_sha256" in zf.files and str(zf["lcdm_file_sha256"]) != file_sha256(self.lcdm.path):       # review of 2026-12-21
            raise ValueError(f"{path_fr} was built on another LCDM file than {self.lcdm.path} (sha256 {str(zf['lcdm_file_sha256'])[:12]}...)")
        self.r, self.pi, self.pj, self.rows, self.release = self.lcdm.r, self.lcdm.pi, self.lcdm.pj, self.lcdm.rows, self.lcdm.release
        assert np.allclose(zf["r"], self.r) and np.array_equal(zf["pair_rows"], self.rows), "the f(R) file was built on another grid"
        assert str(zf["norm"]) == "lcdm" and str(zf["gravity"]) == "fRn1"
        assert str(zf["release"]) == self.release, f"the f(R) file is of release {zf['release']}, the LCDM file of {self.release}"
        self.block_names = [str(b) for b in zf["blocks"]]
        self.diff = {}
        for k in TARGETS:
            self.diff[k] = {}
            held = np.zeros(self.rows.size * self.r.size, bool)             # the cells the LCDM tables hold
            for _, cells, _ in self.lcdm.blocks[k].values():
                held |= cells
            for b in self.block_names:
                em, cells = WeightEmulator.from_arrays(zf, pre=f"{k}_{b}_"), zf[f"{k}_{b}_cells"]
                em.shape = (int(cells.sum()), 1)                            # (the saved "<k>_<b>_shape" is the table's shape, pairs x shells)
                assert not (cells & ~held).any(), f"{k}, table {b}: the f(R) file holds cells the LCDM file does not (built on another LCDM file)"
                self.diff[k][b] = (em, cells, tuple(int(x) for x in zf[f"{k}_{b}_shape"]))
        self.m10 = VelThr("m10", "fRn1")                                    # the minimum separation in f(R)
        assert np.allclose(self.m10.G["r"], self.r)
        self._lower = None

    def _diff(self, k, theta5):
        """the tabulated difference d of moment k at theta5 [pair, 59]: every cell from the table that holds it; NaN where none does"""
        out = None
        for em, cells, shape in self.diff[k].values():
            if out is None:
                out = np.full(int(np.prod(shape)), np.nan)
            out[cells] = em.predict(np.atleast_2d(theta5))[0, :, 0]
        return out.reshape(shape)

    def _eval(self, k, theta5):
        """the tabulation of y_fR = y_LCDM(theta5[:4]) + d(theta5) [pair, 59]; NaN where either part has no value"""
        return self.lcdm._eval(k, theta5[:4]) + self._diff(k, theta5)

    def ln_y(self, theta5, has) -> dict:
        """{moment: (ln[m_fR / bbar_LCDM^4], marks)} at theta5 for the cells that need a value [pair, 59]"""
        return {k: compose4(self._eval(k, theta5), self.r, has) for k in TARGETS}

    def predict(self, theta) -> dict:
        theta = np.asarray(theta, float)
        if theta.shape != (5,):
            raise ValueError(f"fRn1: theta = (Omega_m, h, n_s, S_8, lg |fR0|), got shape {theta.shape}")
        o = self.m10.predict(theta)
        b1, inside = np.asarray(o["b1"], float), np.asarray(o["inside_r_min"], bool)[self.rows]
        bn = np.asarray(self.lcdm.m10.predict(theta[:4])["b1"], float)     # the LCDM partner's bias divides both gravities
        bbar, has = 0.5 * (bn[self.pi] + bn[self.pj]), ~inside
        out = {"r": self.r, "pair_i": self.pi, "pair_j": self.pj, "pair_rows": self.rows, "lg_nbar": o["lg_nbar"], "b1": b1, "b1_norm": bn,
               "bbar": bbar, "inside_r_min": inside}
        miss = np.zeros(has.shape, bool)
        for k in TARGETS:
            d = self._diff(k, theta)
            y, fl = compose4(self.lcdm._eval(k, theta[:4]) + d, self.r, has)
            out[f"ln_{k}_b4"], out[k], out[f"ln_{k}_fR_over_LCDM"] = y, np.exp(y) * bbar[:, None] ** POWER, np.where(has, d, np.nan)
            out.update({f"{k}_{name}": v for name, v in fl.items()})
            miss |= has & ~np.isfinite(y)
        edge = np.zeros(has.shape, bool)                                   # the first shell outside the minimum separation
        k0 = np.argmax(has, axis=1)
        sel = has.any(1) & (k0 > 0)
        edge[np.flatnonzero(sel), k0[sel]] = True
        out.update({"not_covered": miss, "edge_shell": edge})
        return out

    def central(self, theta) -> dict:
        """c40, c22, c04 [pair, 59] in f(R) from the emulated moments about zero of all orders (m10; m20, m02; m30, m12; m40, m22, m04)
        at theta5, each from its own f(R) emulator; NaN where any of them has no value. Nothing here is emulated as a central moment
        (the formulas of M4.central)."""
        if self._lower is None:
            from .zvelthr_m3 import M3  # haloemu: relative import
            from .zvelthr_msum_mdif import MsumMdif  # haloemu: relative import
            # the third moments trained on the same correction as this file; the second moments and m10 have ONE generation
            self._lower = (MsumMdif("fRn1", key=self.key), M3("fRn1", version=M3_VERSION.get(self.release, "v1-grid59"), key=self.key))
        theta = np.asarray(theta, float)
        o, s, t = self.predict(theta), self._lower[0].predict(theta), self._lower[1].predict(theta)
        assert self.rows.size == 406, "central() needs a file trained on all 28 samples"
        m10, m20, m02, m30, m12 = (np.asarray(v, float) for v in (s["m10"], s["m20"], s["m02"], t["m30"], t["m12"]))
        with np.errstate(invalid="ignore"):
            c40 = o["m40"] - 4.0 * m10 * m30 + 6.0 * m10 ** 2 * m20 - 3.0 * m10 ** 4
            c22 = o["m22"] - 2.0 * m10 * m12 + m10 ** 2 * m02
        return {"c40": c40, "c22": c22, "c04": o["m04"].copy(), "m10": m10, "m20": m20, "m02": m02, "m30": m30, "m12": m12,
                "m40": o["m40"], "m22": o["m22"], "m04": o["m04"], "inside_r_min": o["inside_r_min"], "r": self.r,
                "pair_i": self.pi, "pair_j": self.pj}
