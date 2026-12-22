"""``b_nbar_pt`` and ``xi_hh_nbar_pt`` at any redshift from 0.25 to 1.00 (LCDM and fRn1; user's decisions of 2026-12-19).

    reg.predict("xi_hh_nbar_pt", "fRn1", 0.6, theta)                       # the 40 shells, the 406 pairs
    reg.predict("xi_hh_nbar_pt", "LCDM", 0.6, theta, r=[1, 5, 20, 80], lg_nbar=[-3.1, -6.0])
    reg.predict("b_nbar_pt", "LCDM", 0.6, theta)                            # b1E at the 28 samples, alpha0

``z`` is the true redshift: 0.6 means z = 0.6. Redshifts within 0.005 of 0.25 are answered by the emulators released there,
unchanged in every number (the registry's rule for every label); the plain labels ``b_nbar`` / ``xi_hh_nbar`` stay at z = 0.25
(the velocity moments stayed there until 2026-12-21: since then the threshold velocity labels and the mass-bin velocity labels
answer at these redshifts too, :mod:`.velocity_redshift` and :mod:`haloemu.properties.vel_massbin`). The mass-bin label ``xi_hh_massbin`` is served at the same redshifts since later on 2026-12-19: it
reads the two labels and ``hmf`` at the redshift asked for (:mod:`haloemu.properties.xi_hh_massbin`), and for the mean bias of
its bins the call ``BNbarPTAtRedshift.bias`` (the bias at chosen number densities).

Written for haloemu: the thin layer between the suite of released emulators and the copied ptbackbone code
(:mod:`.smallscale_zpredict` = ``ptbb/smallscale/zpredict.py``, the predictor of one new redshift; :mod:`.smallscale_zinterp` =
``ptbb/smallscale/zinterp.py``, any redshift between the trained ones; :mod:`.redshifts`, the redshift table). It holds no
algorithm of its own: it stores the trained files in haloemu's emulator objects, builds ptbackbone's predictors from them, gives
them the released table emulators (:mod:`.tabemu_redshift`) and shapes the returned dictionaries.

What exists
-----------
Emulators at four redshifts: 0.2538 (the released ``b_nbar_pt`` / ``xi_hh_nbar_pt`` at the label 0.25) and 0.5054, 0.7482,
0.9990 (the new entries ``b_nbar_pt_node`` / ``xi_hh_nbar_pt_node`` at the labels 0.50, 0.75, 1.00; exact values in
``REDSHIFTS``). The new ones are the z = 0.25 method with its settings, trained on the same 68 cosmologies (models 1-64 and
69-72, five boxes each; the f(R) small-scale emulators also on F5, boxes 2-5, as at 0.25) at the same 28 number densities and
the same 40 shells. The Tinker anchor of the bias takes the mean overdensity of the halo definition at each redshift
(``REDSHIFTS[label]["delta_mean"]``: 230.9, 213.5, 202.6 against 263.4 at 0.25). At the label 0.50 ptbackbone has two sets of
products; the one served is set "b" (the seed-noise factor taken at the exact redshift).

How a redshift is answered (ptbackbone's ``XiHHAtRedshift.predict``, unchanged)
-------------------------------------------------------------------------------
Within 0.002 of a trained redshift: that redshift's emulator itself. Elsewhere all four emulators are evaluated at the
cosmology for the same samples (fixed number density) and the same r, and xi itself is interpolated in the scale factor with a
monotone piecewise cubic through the four values (scipy's ``PchipInterpolator``: between two trained redshifts the result never
leaves the range of their two values); b1E and alpha0 likewise. Nothing is fitted and no fiducial run enters. Outside
0.25-1.00 the labels raise.

Theory inputs: by default (``tables="emulated"``) from the released table emulators, at every trained redshift used
(:mod:`.tabemu_redshift`: LCDM from the z = 0.25 table emulators at a rescaled amplitude, f(R) from the table emulator of each
redshift); ``tables="runtime"`` computes them (CAMB and the one-loop code at each trained redshift used: 40-70 s each for a new
cosmology, then kept).

Samples sparser than the trained edge (``lg_nbar=[...]`` below -5.542): the bias is continued at each trained redshift with
the Tinker relation of that redshift joined to the emulator at the edge (ptbackbone's ``predict_levels``). xi, by default
since 2026-12-20 (``continuation=None`` or ``"measured"``, as at z = 0.25 since 2026-12-08): at each trained redshift the edge
sample's curve times the ratio measured in the fiducial LCDM boxes at that redshift (:mod:`.continuation_measured`; the tables
``continuation_table_z_v1`` at 0.5054, 0.7482, 0.9990 and ``continuation_table_v1`` at the z = 0.25 end), then interpolated
in redshift like the rest. ``continuation="rule"``: ptbackbone's rule (the edge sample's curve times the ratio of the linear
biases), the only one served away from z = 0.25 until 2026-12-20, bit for bit. A request without a sample beyond the trained
edge gives the same numbers under both. What was tested: ``validity["continuation"]`` of a result with a continued sample.

Units and conventions: as :mod:`.threshold` (r in Mpc/h; lg n = log10 of the number density in (h/Mpc)^3; theta =
(Omega_m, h, n_s, S_8[, logf_R0]); one cosmology per call).
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import io
import threading
import types

import numpy as np

from haloemu.core.theta import as_vector

from . import continuation_measured as CM
from . import redshifts as RZ
from . import smallscale_emulator as SE
from . import smallscale_model as M
from . import smallscale_predict as P
from . import smallscale_zinterp as ZI
from . import smallscale_zpredict as ZP
from . import source as SRC
from . import tabemu as TE
from . import tabemu_redshift as TR
from . import thrbias as TB
from . import threshold as TH
from .smallscale_settings import Settings

#: the one redshift table (copied from ptbackbone's ``ptbb/config.py``): label -> the exact redshift of the training snapshot
#: and the mean overdensity of the halo definition there
REDSHIFTS = RZ.REDSHIFTS
#: the labels of the trained redshifts besides 0.25, and the set of products served at each (0.50: set "b")
LABELS = tuple(k for k in REDSHIFTS if k != 0.25)
ALL_LABELS = (0.25,) + LABELS
SERVED_SET = dict(RZ.SERVED_SET)
GRAVITIES = TH.GRAVITIES
THETA_KEYS = TH.THETA_KEYS
#: served label -> the label of its entries at the new redshifts (the convention of ``hmf`` / ``hmf_node``)
NODE_LABEL = {"b_nbar_pt": "b_nbar_pt_node", "xi_hh_nbar_pt": "xi_hh_nbar_pt_node"}
SERVED = tuple(NODE_LABEL)
#: the range of true redshift served, and the distance within which a trained redshift's own emulator answers (ptbackbone's)
Z_RANGE = (0.25, 1.00)
Z_MATCH = 2e-3
#: the small-scale emulator file of each gravity at the new redshifts (ptbackbone ``ptbb.smallscale.zpredict.FILES``)
SMALLSCALE_FILE = dict(ZP.FILES)
#: ptbackbone's state the code and the trained files were taken from (branch xi-z0505-20261217). The files are the same at
#: c56b58f, the next commit of that branch, which only adds two unrelated scripts
PTBACKBONE_COMMIT = "2f4448a"
PTBACKBONE_BRANCH = "xi-z0505-20261217"
PTBACKBONE_COMMIT_NOTE = "2f4448a (the files are the same at c56b58f, which only adds two unrelated scripts)"
RECORD = "analysis/pt_backbone_redshift_release_20261219_v1"
#: keys of the z = 0.25 dictionaries that an interpolated result does not carry (as ptbackbone's zinterp drops them: they are
#: statements about one trained emulator)
DROPPED_BETWEEN = ("b1E_err_frac", "alpha0_err", "lg_mass_cut")
SEED_CORRECTION = ("halocat's plain ratio at each redshift on the per-box xi of the training cosmologies: the fiducial run's boxes "
                   "6-100 over the boxes that share the training seeds, faded in from 5 to 20 Mpc/h (nothing corrected below 5 Mpc/h); "
                   "at the label 0.50 the factor is taken at the exact redshift 0.5054, from the fiducial boxes interpolated between "
                   "the snapshots z = 0.4825 and 0.5290 (ptbackbone's set b)")
#: the limits known when the redshifts were released (ptbackbone PROGRESS.md, the sections of 2026-12-17 to 2026-12-19)
KNOWN_LIMITS = (
    "z = 0.75: the emulated b1E of the samples sparser than lg n = -5 is about 2 per cent low at the LCDM, F5 and F6 100-box runs "
    "(one test: the three share their initial conditions); looked into, no error found, accepted by the user on 2026-12-19",
    "z = 1.00, fast path: the corner Omega_m above about 0.31 with S_8 within 0.02 of the lower edge 0.65 is refused (the rescaled "
    "amplitude is below the LCDM table emulators); tables='runtime' works there",
    "below 2 Mpc/h the interpolation between redshifts is as good as the emulators themselves, but that is known only in units of "
    "the error of a five-box mean, not in per cent",
    "the fiducial runs' own initial spectrum differs from CAMB's: xi from the fast or run-time tables is 0.35 per cent (rms, 2-80 "
    "Mpc/h) from xi with the stored tables of the fiducial runs; a property of those runs' initial conditions, not an emulator error",
    "samples sparser than the trained edge: xi by default (since 2026-12-20) the edge sample's curve times the ratio measured in "
    "the fiducial LCDM boxes at each trained redshift (continuation='measured'): tested at the fiducial cosmologies only, for one "
    "continued sample with a trained partner at r >= 3 Mpc/h (rms 1-4 per cent at 3-40 Mpc/h, the noise of the boxes included); "
    "pairs of two continued samples come out 9-31 per cent low at 5-20 Mpc/h. The earlier rule (continuation='rule', the ratio of "
    "the linear biases) was tested at the five measured samples down to lg n = -6.031 at r >= 5 Mpc/h only. The continued bias "
    "b1E is the same under both",
    "near z = 0.255: the z = 0.25 emulators answer for every z up to 0.2558 (within 0.002 of their data's z = 0.2538); from there "
    "on the true redshift counts. xi steps at 0.2558 by up to 0.12 per cent for trained samples, up to 0.34 per cent for one "
    "sample beyond the trained edge and up to 0.64 per cent for a pair of two such samples (at 4-90 Mpc/h; one cosmology per "
    "gravity model). Samples beyond the trained edge follow the measured ratio on both sides; until 2026-12-20 they changed at "
    "z = 0.255 from the measured ratio to the rule, a step of 9 to 30 per cent in xi at 4-9 Mpc/h",
)
_THETA_DECIMALS = 10
_CACHE_SIZE = 12
_LOCK = threading.Lock()
_TABLE_CACHE: collections.OrderedDict = collections.OrderedDict()     # (gravity, label, theta key) -> smallscale_model.Tables

RangeError = TH.RangeError


class RedshiftNotServed(FileNotFoundError, ValueError):
    """The redshift is outside the range in which a density-threshold label is served."""


def served_redshift(z) -> bool:
    """Whether ``z`` (true redshift) lies in the range served between and at the trained redshifts: up to 0.002 beyond the last
    trained one (0.9990), as in ptbackbone. (Redshifts within 0.005 of 0.25 never reach this: the registry gives them the
    emulators released at 0.25.)"""
    z = float(z)
    return bool(np.isfinite(z) and REDSHIFTS[0.25]["z"] - Z_MATCH <= z <= REDSHIFTS[LABELS[-1]]["z"] + Z_MATCH)


def trained_labels_for(z) -> tuple:
    """The labels of the trained redshifts that answer at ``z``: one (within 0.002 of a trained redshift) or all four."""
    zs = np.array([REDSHIFTS[k]["z"] for k in ALL_LABELS])
    near = np.flatnonzero(np.abs(zs - float(z)) <= Z_MATCH)
    return (ALL_LABELS[int(near[0])],) if near.size else ALL_LABELS


class ServedSettingsZ(Settings):
    """ptbackbone's ``Settings`` with a record that does not ask git (as :class:`.threshold.ServedSettings`), naming the state
    of ptbackbone the new redshifts were taken from."""

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["git_hash"], d["git_dirty"] = PTBACKBONE_COMMIT, None
        d["served_by"] = "haloemu.properties.pt_backbone.threshold_redshift"
        return d


class _TheoryInputs:
    """The part of ptbackbone's ``XiHHz`` that makes the emulated theory inputs of a cosmology at one redshift and the bias
    anchor from them: its methods ``inputs_at`` and ``_seed_anchor``, unchanged, on the attributes they read. The bias emulator
    of a new redshift needs no more (the xi emulator has the whole predictor)."""

    inputs_at = ZP.XiHHz.inputs_at
    _seed_anchor = ZP.XiHHz._seed_anchor
    _anchor_source = P.XiHH._anchor_source

    def __init__(self, gravity: str, z: float, bias_state: dict):
        self.gravity, self.z, self.bias, self._thrbias = gravity, float(z), bias_state, TB
        self.tables, self._tabem, self._last = "emulated", None, None


class _PredictorZ(ZP.XiHHz):
    """ptbackbone's ``XiHHz`` built from the files stored with haloemu's released emulator instead of ptbackbone's repository,
    data root and halocat. ``predict``, ``predict_levels``, ``backbone``, ``inputs_at``, ``_seed_anchor`` and ``tables_at`` are
    ptbackbone's, unchanged; only the constructor differs: its second half (from ``R, E = ...``) is the copy of
    ``XiHHz.__init__``'s. The f(R) table emulator (``_tabem``) is given by :meth:`_NodeMixin._fast` before every use."""

    def __init__(self, gravity: str, key: float, *, grid: dict, emulator, bias_state: dict, settings: Settings, label: str):
        assert gravity in ZP.FILES, gravity
        self.key, self.z, self.gravity = key, REDSHIFTS[key]["z"], gravity
        self.ST = settings
        self.data_root = None
        self.table_emulator = (f"haloemu {TR.NODE_LABEL}/fRn1/z{key:.2f}" if gravity == "fRn1" else
                               f"haloemu tabemu_zlcdm ({', '.join(TR.LCDM_PAIR.values())})")
        self.tables = "emulated"
        self._tabem, self._last = None, None
        self.path = label
        self.em = emulator
        self.bias, self._thrbias = bias_state, TB
        self.G = grid
        pi, pj = self.G["pi"], self.G["pj"]
        R, E = self.G["r"], self.G["edges"]
        self.fit = R < self.ST.r_max
        self.rc, self.nf = R[self.fit], int(self.fit.sum())
        self.basis = P.Basis(self.rc, float(E[self.nf]), self.ST.r_nodes, self.ST.dlnr_cubic, edges=E)
        self.BC = self.basis.design(np.log(self.rc))
        self.nb = self.basis.xn.size
        self.r_join, self.r_hi = float(np.exp(self.basis.ln_edges[-1])), float(E[self.nf])
        self.pi, self.pj, self.lg_nbar = pi, pj, self.G["lgn"]


class _Interpolator(ZI.XiHHAtRedshift):
    """ptbackbone's ``XiHHAtRedshift`` on the predictors of the released emulators. ``predict`` is ptbackbone's, unchanged; the
    constructor takes the four predictors ready-made (its check of their samples and bins is ptbackbone's)."""

    def __init__(self, gravity: str, nodes: dict):
        self.gravity, self.keys = gravity, tuple(nodes)
        self.z = np.array([REDSHIFTS[k]["z"] for k in self.keys])
        self.nodes = dict(nodes)
        first = self.nodes[self.keys[0]]
        if not all(np.allclose(n.lg_nbar, first.lg_nbar, atol=1e-6) and np.allclose(n.G["edges"], first.G["edges"]) for n in self.nodes.values()):
            raise RuntimeError("the emulators of the trained redshifts differ in samples or bins")
        self.lg_nbar, self.G = first.lg_nbar, first.G


def _theta_key(theta):
    return tuple(float(x) for x in np.round(np.asarray(theta, dtype=np.float64), _THETA_DECIMALS))


def clear_redshift_cache():
    """Forget the run-time tables of the new redshifts kept by this module."""
    with _LOCK:
        _TABLE_CACHE.clear()


def runtime_threshold_tables_z(theta, gravity, label, *, threads=1) -> M.Tables:
    """The backbone tables at theta at the trained redshift ``label`` (0.50, 0.75 or 1.00) computed at run time: ptbackbone's
    ``XiHHz.tables_at`` with ``tables="exact"`` (CAMB with the DEGRACE IC settings, velocileptors at that redshift, the lattice
    correction, the linear xi; the Hu-Sawicki growth of theta[4] for fRn1). Kept per (gravity, label, theta); 40-70 s at a new
    cosmology. For the label 0.25 use :func:`.threshold.runtime_threshold_tables`."""
    label = round(float(label), 2)
    if label not in LABELS:
        raise ValueError(f"redshift label {label}: one of {LABELS} (0.25: threshold.runtime_threshold_tables)")
    th = np.asarray(theta, dtype=np.float64).reshape(-1)
    if gravity not in GRAVITIES or th.size != len(THETA_KEYS[gravity]):
        raise ValueError(f"theta must have 4 (LCDM) or 5 (fRn1) entries, got {th.size} for gravity {gravity!r}")
    key = (gravity, label) + _theta_key(th)
    with _LOCK:
        hit = _TABLE_CACHE.get(key)
        if hit is not None:
            _TABLE_CACHE.move_to_end(key)
            return hit
    shim = types.SimpleNamespace(tables="exact", gravity=gravity, z=REDSHIFTS[label]["z"])
    tab = ZP.XiHHz.tables_at(shim, np.asarray(key[2:], dtype=np.float64), threads)
    with _LOCK:
        _TABLE_CACHE[key] = tab
        while len(_TABLE_CACHE) > _CACHE_SIZE:
            _TABLE_CACHE.popitem(last=False)
    return tab


# ================================================================ the entries of one trained redshift
class _NodeMixin:
    """What a trained redshift other than 0.25 changes in the classes of :mod:`.threshold`: the redshift, the table emulators
    read on the default path, the texts of the validity record. Every number comes from ptbackbone's code on the stored files."""

    def _init_node(self, label, levels):
        label = round(float(label), 2)
        if label not in LABELS:
            raise ValueError(f"redshift label {label}: one of {LABELS}")
        S = self.state
        A = (S["lcdm"] if S.get("kind") == "product" else S)["anchor"]
        z, dm = float(REDSHIFTS[label]["z"]), float(REDSHIFTS[label]["delta_mean"])
        if abs(float(A["z"]) - z) > 1e-9 or abs(float(A["delta_mean"]) - dm) > 1e-9 or abs(float(S["record"]["redshift"]) - z) > 1e-9:
            raise ValueError(f"the trained bias file is of z = {A['z']} with overdensity {A['delta_mean']}, the label {label} wants "
                             f"z = {z} and {dm}")
        self.label = label
        self.redshift = label                       # the label, as the registry addresses the entry
        self.z_exact = z
        self.delta_mean = dm
        self.rank_levels = np.asarray(levels, dtype=np.int64).copy()
        if self.rank_levels.shape != self.lg_nbar.shape:
            raise ValueError("one rank level per trained sample is needed")

    # ---- what the trained files of the new redshifts do not carry
    @property
    def levels(self):
        """halocat's rank levels of the trained samples (32 ... 5), densest first."""
        return np.asarray(self.rank_levels, dtype=np.int64)

    @property
    def n_halo_per_box(self):
        """The number of haloes per 1024 Mpc/h box at each trained sample (10^lg n x 1024^3)."""
        return 10.0 ** self.lg_nbar * 1024.0 ** 3

    def stored_fiducials(self):
        """The predictions at the 100-box runs recorded when the bias emulators were trained (ptbackbone's ``results.json``),
        ``{run: {'theta', 'b1E', 'b1E_fit100', 'alpha0'}}``; empty where the metadata carry none."""
        return {k: dict(v) for k, v in (self.meta.get("fiducial_runs") or {}).items()}

    # ---- the default path: the table emulators of this redshift
    def table_emulator(self):
        """The released table emulators this redshift reads, put in use: LCDM the tuple of the two LCDM entries, fRn1 the f(R)
        table emulator of this redshift (:func:`.tabemu_redshift.in_use`)."""
        return TR.in_use(self, self.gravity, self.label)

    def _fast(self, th):
        """The default path at theta: put the released table emulators in use, give ptbackbone's code the f(R) one, and store
        the bias anchor made from the emulated inputs of this redshift (ptbackbone's ``XiHHz._seed_anchor``; it is stored where
        ``thrbias.anchor_at(source="tabemu")`` looks, so that the z = 0.25 table emulator is not asked). A cosmology the table
        emulators do not cover raises ``RangeError``."""
        tab = TR.in_use(self, self.gravity, self.label)
        X = self._inputs()
        tabem = tab.emulator() if self.gravity == "fRn1" else None
        if X._tabem is not tabem:
            X._tabem, X._last = tabem, None
        try:
            X._seed_anchor(th)
        except TH.RangeError:
            raise
        except ValueError as exc:
            raise TH.RangeError(f"{exc}; the fast theory tables do not cover this cosmology at z = {self.z_exact:.4f}: pass "
                                "tables='runtime' (CAMB and the one-loop code, 40-70 s per trained redshift at a new cosmology)") from exc
        return tab

    def _anchor_source(self, th, tables) -> str:
        src = TE.table_source(tables)
        self._refuse_outside(th)
        if src == "emulated":
            self._fast(th)
            return "tabemu"
        return "camb"

    def _bias_with_errors(self, th, source):
        if source == "tabemu":
            self._fast(th)                             # the anchor of THIS redshift's inputs, whatever was stored since
        return super()._bias_with_errors(th, source)

    def anchor(self, theta, source="camb"):
        if source == "tabemu":
            self._fast(np.asarray(theta, float))
        return super().anchor(theta, source)

    # ---- the records
    def _rule_text(self):
        return ("b1E(n) = [b1E_emu(n_edge) / b_T10(> M(n_edge))] x b_T10(> M(n)): the number-weighted cumulative Tinker et al. (2010) "
                "bias above the mass cut M(n) that Tinker et al. (2008) abundance-matches to n (Delta = "
                f"{self.delta_mean:g} x mean, delta_c 1.686, the LCDM linear P(k) at z = {self.z_exact:.5f}), JOINED to the emulator at its "
                "sparsest trained sample lg n = -5.542; alpha0 held at the emulator's value; fRn1 = the LCDM continuation at theta[:4] "
                "times the ratio emulator at its sparsest trained sample (the scheme of z = 0.25, unchanged)")

    def _extrapolation_texts(self):
        ex = (self.meta.get("accuracy_statement") or {}).get("extrapolation")
        return {"validated": ex or "the five measured samples lg n = -5.64 ... -6.031 at the three 100-box runs, r >= 5 Mpc/h "
                                   "(ptbackbone <data_root>/smallscale/z<label>/extrapolation_test.json)",
                "not_validated": "below 5 Mpc/h for a continued sample (the exclusion feature moves with mass) and samples sparser than "
                                 "lg n = -6.031"}

    def bias(self, theta, *, lg_nbar=None, extrapolate=False, tables="emulated"):
        out = super().bias(theta, lg_nbar=lg_nbar, extrapolate=extrapolate, tables=tables)
        if out["extrapolation"] is not None:
            out["extrapolation"].update({"rule": self._rule_text(), "redshift": self.z_exact, **self._extrapolation_texts(),
                                         "reference": "ptbackbone ptbb/smallscale/zpredict.py (XiHHz.predict_levels), scripts/z_extrapolation_test.py"})
        return out

    def _theory_inputs(self, *, tables, anchor):
        emu = None
        if anchor == "tabemu":
            tab = TR.in_use(self, self.gravity, self.label)
            pair = TR.lcdm_pair(self)
            emu = {"lcdm_pair": [a.record() for a in pair], "lcdm_pair_sha256": TR.pair_sha256(a.emulator() for a in pair)}
            if self.gravity == "fRn1":
                emu["fRn1"] = tab.record()
        return {"tables": tables, "anchor_linear_pk": {"tabemu": "the table emulators of this redshift", "camb": "CAMB"}[anchor],
                "table_emulator": emu, "redshift": self.z_exact,
                "note": ("the default: LCDM inputs from the z = 0.25 LCDM table emulators at S_8 D(z) / D(0.254)"
                         + ("; the f(R) part from the table emulator of this redshift" if self.gravity == "fRn1" else "")
                         + "; r = 0.5-300 Mpc/h; pass tables='runtime' for the run-time path (CAMB, velocileptors at this redshift)"
                         if anchor == "tabemu" else
                         "the run-time path at this redshift (CAMB for the anchor; CAMB and velocileptors for run-time tables); the "
                         "default is tables='emulated'")}

    def _validity(self, *, extrapolation=None, **kw):
        v = super()._validity(extrapolation=extrapolation, **kw)
        v.update({"versions": dict(self.meta.get("versions") or {}),
                  "redshift": {"label": self.label, "z_exact": self.z_exact, "delta_mean": self.delta_mean,
                               "served_set": SERVED_SET.get(self.label, "")},
                  "seed_correction": SEED_CORRECTION,
                  "seed_treatment": "data side (halocat's plain ratio at this redshift on the training data); no correction at prediction "
                                    "time; seed_debias inert; compare with realisations 6-100 of the fiducial runs, never boxes 1-5",
                  "accuracy": dict(self.meta.get("accuracy_statement") or {}),
                  "errors": "b1E_err_frac is the leave-one-out error per sample stored with the bias emulator: the error bar of a "
                            "prediction, not a quoted accuracy",
                  "known_limits": list(KNOWN_LIMITS), "ptbackbone_commit": PTBACKBONE_COMMIT})
        if extrapolation is None:
            v["extrapolation"] = {"extrapolation": False, **self._extrapolation_texts()}
        return v


class BNbarPTNodeEmulator(_NodeMixin, TH.BNbarPTEmulator):
    """``b_nbar_pt_node``: the bias emulator of one of the redshifts 0.5054, 0.7482, 0.9990 (labels 0.50, 0.75, 1.00): b1E at the
    28 samples and alpha0, the anchored kind of z = 0.25 with the Tinker anchor at this redshift and its mean overdensity. An
    ingredient of ``b_nbar_pt`` between 0.25 and 1.00; use ``b_nbar_pt`` (true redshift) for predictions.

    ``predict(theta, lg_nbar=None, extrapolate=False, tables="emulated")``: the dictionary of ``b_nbar_pt`` at z = 0.25
    (:class:`.threshold.BNbarPTEmulator`), at this trained redshift; ``redshift`` is the label, ``redshift_exact`` the redshift
    of the training snapshot. ``tables="emulated"`` (default): the linear P(k) of the anchor from the table emulators of this
    redshift; ``tables="runtime"``: CAMB."""

    LABEL = NODE_LABEL["b_nbar_pt"]

    def __init__(self, state: dict, *, gravity: str, meta: dict, label: float, levels):
        super().__init__(state, gravity=gravity, meta=meta)
        self._init_node(label, levels)
        self._inputs_obj = None

    def __getstate__(self):
        st = super().__getstate__()
        st["_inputs_obj"] = None
        return st

    def __setstate__(self, st):
        st.setdefault("_inputs_obj", None)
        super().__setstate__(st)

    def _inputs(self):
        if getattr(self, "_inputs_obj", None) is None:
            self._inputs_obj = _TheoryInputs(self.gravity, self.z_exact, self.state)
        return self._inputs_obj

    def predict(self, theta, *, lg_nbar=None, extrapolate=False, return_var=False, seed_debias=None, tables="emulated"):
        out = super().predict(theta, lg_nbar=lg_nbar, extrapolate=extrapolate, return_var=return_var, seed_debias=seed_debias, tables=tables)
        out["redshift_exact"] = self.z_exact
        return out


class XiHHNbarPTNodeEmulator(_NodeMixin, TH.XiHHNbarPTEmulator):
    """``xi_hh_nbar_pt_node``: xi_hh(r | n_i, n_j) of the density-threshold pairs at one of the redshifts 0.5054, 0.7482, 0.9990
    (labels 0.50, 0.75, 1.00): the small-scale emulator of that redshift composed with the PT backbone at the emulated b1E and
    alpha0 (ptbackbone's ``XiHHz``). An ingredient of ``xi_hh_nbar_pt`` between 0.25 and 1.00; use ``xi_hh_nbar_pt`` (true
    redshift) for predictions.

    ``predict(theta, r=None, lg_nbar=None, pairs=None, extrapolate=None, tables="emulated")``: the dictionary of
    ``xi_hh_nbar_pt`` at z = 0.25 (:class:`.threshold.XiHHNbarPTEmulator`), at this trained redshift; ``redshift`` is the label,
    ``redshift_exact`` the redshift of the training snapshot. Samples sparser than the trained edge: ``continuation`` None or
    "measured" (the default since 2026-12-20): the edge sample's curve times the ratio measured in the fiducial LCDM boxes at
    this redshift (:mod:`.continuation_measured`, the table of this label; what was tested is in ``validity["continuation"]``);
    "rule": ptbackbone's rule (the edge sample's curve times the ratio of the linear biases), as served until then, bit for
    bit. ``tables="runtime"``: CAMB and velocileptors at this redshift (40-70 s at a new cosmology, then kept)."""

    LABEL = NODE_LABEL["xi_hh_nbar_pt"]

    def __init__(self, state: dict, *, gravity: str, meta: dict, grid: dict, smallscale_npz: bytes, label: float):
        super().__init__(state, gravity=gravity, meta=meta, grid=grid, smallscale_npz=smallscale_npz)
        self._init_node(label, self.grid["levels"])

    def predictor(self) -> _PredictorZ:
        """ptbackbone's ``XiHHz`` on the stored files (built once per loaded emulator)."""
        if getattr(self, "_predictor_obj", None) is None:
            if hashlib.sha256(self.smallscale_npz).hexdigest() != self.smallscale_sha256:
                raise RuntimeError("the stored small-scale emulator file does not match its recorded sha256")
            with np.load(io.BytesIO(self.smallscale_npz), allow_pickle=False) as a:
                z_file = float(a["redshift"])
            if abs(z_file - self.z_exact) > 1e-9:
                raise RuntimeError(f"the stored small-scale emulator is of z = {z_file}, the entry of z = {self.z_exact}")
            em = SE.load_emulator(io.BytesIO(self.smallscale_npz))
            self._predictor_obj = _PredictorZ(self.gravity, self.label, grid=SRC.grid_from_arrays(self.grid), emulator=em, bias_state=self.state,
                                              settings=ServedSettingsZ(), label=f"haloemu {self.LABEL}/{self.gravity}/z{self.label:.2f} "
                                              f"({SMALLSCALE_FILE[self.gravity]}, sha256 {self.smallscale_sha256})")
        return self._predictor_obj

    def _inputs(self):
        return self.predictor()

    def runtime_tables(self, theta, *, threads=1) -> M.Tables:
        """The backbone tables at theta at this redshift from the run-time pipeline (kept): :func:`runtime_threshold_tables_z`."""
        return runtime_threshold_tables_z(self._theta(theta), self.gravity, self.label, threads=threads)

    def _continuation_table(self):
        """The table of the measured continuation of this trained redshift (its label in :mod:`.continuation_measured`)."""
        return self.label

    def _compose(self, th, tab, *, r, lg_nbar, pairs, extrapolate, tables_source, continuation=None):
        CM.check(continuation)                                       # an unknown name is refused before anything is read
        if tab is None:
            self._fast(th)
        out = super()._compose(th, tab, r=r, lg_nbar=lg_nbar, pairs=pairs, extrapolate=extrapolate, tables_source=tables_source,
                               continuation=continuation)
        out["redshift_exact"] = self.z_exact
        return out


class _MeasuredNode:
    """The predictor of one trained redshift as ptbackbone's ``XiHHAtRedshift.predict`` uses it, with the measured
    continuation: ``predict_levels`` is the predictor's own result with xi of the pairs that have a sample beyond the trained
    edge replaced by that redshift's measured continuation (:meth:`.threshold.XiHHNbarPTEmulator._measured_xi`: the curve of
    the pair with the continued samples replaced by the edge sample, times the ratio measured at that redshift). Every other
    entry (b1, alpha0, the flags, the pairs) and ``predict`` (the trained samples) are the predictor's, unchanged, so the
    interpolation in redshift runs on these values exactly as it does on ptbackbone's."""

    def __init__(self, art):
        self._art, self._X = art, art.predictor()
        self.lg_nbar, self.G = self._X.lg_nbar, self._X.G

    def predict(self, theta, r=None, tables=None, threads=1):
        return self._X.predict(theta, r=r, tables=tables, threads=threads)

    def predict_levels(self, theta, lg_nbar, r=None, tables=None, threads=1):
        o = dict(self._X.predict_levels(theta, lg_nbar, r=r, tables=tables, threads=threads))
        o["xi"] = self._art._measured_xi(np.asarray(theta, float), tables, o, r=r, threads=threads)
        return o


# ================================================================ any redshift between 0.25 and 1.00
class _AtRedshift:
    """Shared part of what ``Registry.load("b_nbar_pt" | "xi_hh_nbar_pt", gravity, z)`` returns for a redshift without an
    emulator released under that label: the emulators of the trained redshifts that answer at ``z`` and the record."""

    coord_name = "lg_nbar"
    LABEL = ""

    def __init__(self, registry, gravity: str, z: float):
        if gravity not in GRAVITIES:
            raise ValueError(f"{self.LABEL} between the trained redshifts is for {GRAVITIES}, not {gravity!r}")
        if not served_redshift(z):
            raise RedshiftNotServed(f"{self.LABEL} is served from z = {Z_RANGE[0]} to {Z_RANGE[1]} (true redshift), got z = {z}")
        self._registry, self.gravity, self.redshift = registry, gravity, float(z)
        self.theta_keys = THETA_KEYS[gravity]
        self.use = trained_labels_for(z)
        self.from_redshifts = [float(REDSHIFTS[k]["z"]) for k in self.use]
        self.method = ("the emulator of this redshift" if len(self.use) == 1 else
                       "xi, b1E and alpha0 interpolated in the scale factor (monotone piecewise cubic) through the emulators of from_redshifts")
        first = self.node(self.use[0])
        self.theta_lo = np.max([self.node(k).theta_lo for k in self.use], axis=0)
        self.theta_hi = np.min([self.node(k).theta_hi for k in self.use], axis=0)
        self.x_mean = 0.5 * (self.theta_lo + self.theta_hi)
        self.lg_nbar, self.levels = first.lg_nbar.copy(), first.levels.copy()
        self.meta = {"property": self.LABEL, "gravity": gravity, "redshift": self.redshift, "from_redshifts": list(self.from_redshifts),
                     "from_labels": list(self.use), "method": self.method, "theta_keys": list(self.theta_keys),
                     "theta_bounds": [self.theta_lo.tolist(), self.theta_hi.tolist()],
                     "representation": "the emulators at z = " + ", ".join(f"{REDSHIFTS[k]['z']:.4f}" for k in ALL_LABELS)
                                       + "; between them interpolated in the scale factor at fixed number density and r",
                     "record": f"{RECORD}/README.md"}

    def node(self, label):
        """The released emulator of one trained redshift: the label itself at 0.25, its ``_node`` entry at 0.50, 0.75, 1.00."""
        return self._registry.load(self.LABEL if label == 0.25 else NODE_LABEL[self.LABEL], self.gravity, label)

    @property
    def coord(self):
        return self.lg_nbar

    def _theta(self, theta):
        return as_vector(theta, self.theta_keys)

    def _record(self, nodes_validity, *, tables, extrapolation=None):
        """The validity record of a result between the trained redshifts."""
        mid = self.node(LABELS[0]).meta
        return {"gravity": self.gravity, "redshift": self.redshift, "from_redshifts": list(self.from_redshifts), "from_labels": list(self.use),
                "method": self.method,
                "interpolation": "xi itself, b1E and alpha0 at fixed number density and r, monotone piecewise cubic (scipy "
                                 "PchipInterpolator) in the scale factor through the four trained redshifts; between two trained "
                                 "redshifts the result stays within their two values; nothing fitted, no fiducial run used",
                "versions": {str(k): v.get("versions") for k, v in nodes_validity.items()},
                "accuracy": dict(mid.get("between_redshifts") or {}),
                "accuracy_at_the_trained_redshifts": {str(k): (v.get("accuracy") or {}).get("xi") for k, v in nodes_validity.items() if k != 0.25},
                "known_limits": list(KNOWN_LIMITS),
                "seed_treatment": "data side at every trained redshift; no correction at prediction time; seed_debias inert",
                "theory_inputs": {"tables": tables, "per_trained_redshift": {str(k): v.get("theory_inputs") for k, v in nodes_validity.items()}},
                "extrapolation": extrapolation if extrapolation is not None else {"extrapolation": False},
                "not_carried": list(DROPPED_BETWEEN),
                "route_selection": {"served": "pt_threshold", "tables": tables},
                "theta_window": {"lo": self.theta_lo.tolist(), "hi": self.theta_hi.tolist(), "keys": list(self.theta_keys)},
                "ptbackbone_commit": PTBACKBONE_COMMIT, "record": f"{RECORD}/README.md"}

    def _stamp(self, out):
        """A trained redshift's own dictionary, with the redshift asked for and where the answer came from."""
        out = dict(out)
        out.update({"redshift": self.redshift, "from_redshifts": list(self.from_redshifts), "method": self.method})
        return out


class BNbarPTAtRedshift(_AtRedshift):
    """``b_nbar_pt`` at a true redshift between 0.25 and 1.00: within 0.002 of a trained redshift that redshift's bias emulator
    itself; elsewhere b1E and alpha0 of the four trained redshifts at the same number densities, interpolated in the scale
    factor with the monotone piecewise cubic of ``xi_hh_nbar_pt`` (so that ``b1E`` here is the ``b1E`` in its dictionary).

    ``predict(theta, lg_nbar=None, extrapolate=False, tables="emulated")`` returns the dictionary of ``b_nbar_pt`` at z = 0.25
    with ``redshift`` (the redshift asked for), ``from_redshifts`` and ``method`` added. An interpolated result carries no
    ``b1E_err_frac``, ``alpha0_err`` or ``lg_mass_cut`` (statements about one trained emulator). ``bias(theta, lg_nbar=None,
    extrapolate=False, tables="emulated")`` is the same call without the validity record, as the emulators of the trained
    redshifts have it (used by ``xi_hh_massbin`` for the mean bias of a mass bin)."""

    LABEL = "b_nbar_pt"
    coord_name = "lg_nbar"

    def bias(self, theta, *, lg_nbar=None, extrapolate=False, tables="emulated"):
        """b1E and alpha0 at ONE theta at the trained samples (``lg_nbar=None``) or at chosen lg n, by the rule of every
        result between the redshifts: within 0.002 of a trained redshift that emulator's own ``bias`` call
        (:meth:`.threshold._ThresholdPTEmulator.bias`: between two trained samples interpolated in lg n; sparser than -5.542
        only with ``extrapolate=True``, the Tinker relation of that redshift joined at the edge; denser than -2.905 raises);
        elsewhere the ``bias`` results of the four trained redshifts at the same densities, interpolated in the scale factor
        with the monotone piecewise cubic of ``xi_hh_nbar_pt`` (:func:`.smallscale_zinterp.interpolate`). The numbers are
        those of ``predict`` for the same arguments.

        Returns the dictionary of that call: ``lg_nbar``, ``levels``, ``b1E``, ``alpha0``, ``extrapolated``, ``extrapolation``
        (None, or the record of the continued samples), ``anchor_source``, ``theta``, with ``redshift`` (the redshift asked
        for), ``from_redshifts`` and ``method`` added; at a trained redshift also ``b1E_err_frac``, ``alpha0_err`` and
        ``lg_mass_cut``, which an interpolated result does not carry."""
        th = self._theta(theta)
        outs = {k: self.node(k).bias(th, lg_nbar=lg_nbar, extrapolate=extrapolate, tables=tables) for k in self.use}
        first = outs[self.use[0]]
        if len(self.use) == 1:
            return self._stamp(first)
        b1 = np.asarray(ZI.interpolate(self.from_redshifts, [outs[k]["b1E"] for k in self.use], self.redshift), float)
        a0 = float(ZI.interpolate(self.from_redshifts, [outs[k]["alpha0"] for k in self.use], self.redshift))
        ext = None
        if np.any(first["extrapolated"]):
            ext = {"scheme": "the continued bias of each trained redshift (its Tinker relation joined at the edge), then interpolated "
                             "in redshift",
                   "n_extrapolated": int(np.sum(first["extrapolated"])),
                   "beyond_validated_density": (np.asarray(first["lg_nbar"]) < TH.LGN_EXTRAP_VALIDATED - 1e-9).tolist(),
                   "per_trained_redshift": {str(k): o["extrapolation"] for k, o in outs.items()}}
        return {"lg_nbar": np.array(first["lg_nbar"], float), "levels": np.array(first["levels"]), "b1E": b1, "alpha0": a0,
                "extrapolated": np.array(first["extrapolated"], bool), "extrapolation": ext, "anchor_source": first["anchor_source"],
                "theta": th, "redshift": self.redshift, "from_redshifts": list(self.from_redshifts), "method": self.method}

    def predict(self, theta, *, lg_nbar=None, extrapolate=False, return_var=False, seed_debias=None, tables="emulated"):
        th = self._theta(theta)
        outs = {k: self.node(k).predict(th, lg_nbar=lg_nbar, extrapolate=extrapolate, tables=tables) for k in self.use}
        first = outs[self.use[0]]
        if len(self.use) == 1:
            return self._stamp(first)
        b1 = np.asarray(ZI.interpolate(self.from_redshifts, [outs[k]["b1E"] for k in self.use], self.redshift), float)
        a0 = float(ZI.interpolate(self.from_redshifts, [outs[k]["alpha0"] for k in self.use], self.redshift))
        ext = None
        if np.any(first["extrapolated"]):
            ext = {"extrapolation": True, "scheme": "the continued bias of each trained redshift (its Tinker relation joined at the edge), "
                                                    "then interpolated in redshift",
                   "beyond_validated_density": (np.asarray(first["lg_nbar"]) < TH.LGN_EXTRAP_VALIDATED - 1e-9).tolist()}
        validity = self._record({k: o["validity"] for k, o in outs.items()}, tables=TE.table_source(tables), extrapolation=ext)
        return {"lg_nbar": np.array(first["lg_nbar"], float), "levels": np.array(first["levels"]), "n_halo_per_box": np.array(first["n_halo_per_box"], float),
                "b1E": b1, "b1L": b1 - 1.0, "alpha0": a0, "extrapolated": np.array(first["extrapolated"], bool), "validity": validity,
                "theta": th, "theta_keys": tuple(self.theta_keys), "gravity": self.gravity, "redshift": self.redshift,
                "from_redshifts": list(self.from_redshifts), "method": self.method, "route": "pt_threshold"}


class XiHHNbarPTAtRedshift(_AtRedshift):
    """``xi_hh_nbar_pt`` at a true redshift between 0.25 and 1.00: ptbackbone's ``XiHHAtRedshift.predict`` on the released
    emulators. Within 0.002 of a trained redshift that redshift's emulator itself; elsewhere xi of the four trained redshifts at
    the same samples and r, interpolated in the scale factor (monotone piecewise cubic), b1E and alpha0 likewise.

    ``predict(theta, r=None, lg_nbar=None, pairs=None, extrapolate=None, tables="emulated", threads=1)`` returns the dictionary
    of ``xi_hh_nbar_pt`` at z = 0.25 with ``redshift`` (the redshift asked for), ``from_redshifts`` and ``method`` added. An
    interpolated result carries no ``b1E_err_frac``, ``alpha0_err`` or ``lg_mass_cut``. Samples sparser than the trained edge:
    ``continuation`` None or "measured" (the default since 2026-12-20): at each trained redshift used, xi is that redshift's
    own measured continuation (the edge sample's curve times the ratio measured in the fiducial LCDM boxes there; the z = 0.25
    end with the z = 0.25 table), and these are interpolated in the scale factor like every other sample; "rule": ptbackbone's
    rule at each trained redshift (the ratio of the linear biases), as served until then, bit for bit. Without a sample beyond
    the trained edge the two give the same numbers. ``tables="runtime"``: the theory tables
    computed at every trained redshift used (four between redshifts: several minutes at a new cosmology, then kept).
    ``predict_from_tables(theta, {label: tables}, ...)`` takes them ready-made, one per trained redshift used."""

    LABEL = "xi_hh_nbar_pt"
    coord_name = "r"

    def __init__(self, registry, gravity: str, z: float):
        super().__init__(registry, gravity, z)
        first = self.node(self.use[0])
        self.r, self.r_edges = first.r.copy(), first.r_edges.copy()
        self.pair_i, self.pair_j = first.pair_i.copy(), first.pair_j.copy()
        self.pair_keys = list(first.pair_keys)

    @property
    def coord(self):
        return self.r

    def runtime_tables(self, theta, *, threads=1) -> dict:
        """{label: backbone tables} at theta for the trained redshifts used at this redshift, computed at run time (kept)."""
        th = self._theta(theta)
        return {k: self.node(k).runtime_tables(th, threads=threads) for k in self.use}

    def predict(self, theta, *, r=None, lg_nbar=None, pairs=None, extrapolate=None, return_var=False, seed_debias=None, threads=1,
                tables="emulated", continuation=None):
        TH.XiHHNbarPTEmulator._no_var(return_var)
        th = self._theta(theta)
        src = TE.table_source(tables)
        for k in self.use:
            self.node(k)._refuse_outside(th)                         # before any theory input is read or built
        tabs = None if src == "emulated" else self.runtime_tables(th, threads=threads)
        return self._predict(th, tabs, r=r, lg_nbar=lg_nbar, pairs=pairs, extrapolate=extrapolate, threads=threads,
                             continuation=continuation, tables_source=src)

    def predict_from_tables(self, theta, tables, *, r=None, lg_nbar=None, pairs=None, extrapolate=None, continuation=None, threads=1):
        """The dictionary of ``predict`` from ready-made backbone tables: a mapping {redshift label: tables} with one entry for
        every trained redshift used here (``from_labels`` of the object's ``meta``), each a :class:`.smallscale_model.Tables`
        or a mapping with rl, T, C, rlin, xlin. The bias anchors then come from CAMB."""
        th = self._theta(theta)
        try:
            tabs = {k: TH.as_tables(tables[k]) for k in self.use}
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"tables must map each of the redshift labels {list(self.use)} to its backbone tables") from exc
        for k in self.use:
            self.node(k)._refuse_outside(th)
        return self._predict(th, tabs, r=r, lg_nbar=lg_nbar, pairs=pairs, extrapolate=extrapolate, threads=threads,
                             continuation=continuation, tables_source="given")

    def _predict(self, th, tabs, *, r, lg_nbar, pairs, extrapolate, threads, continuation, tables_source):
        rule = CM.check(continuation)                                # None: the measured ratio, as at z = 0.25
        if len(self.use) == 1:                                       # a trained redshift: its own emulator, its own dictionary
            k, art = self.use[0], self.node(self.use[0])
            kw = dict(r=r, lg_nbar=lg_nbar, pairs=pairs, extrapolate=extrapolate, continuation=rule)
            if tabs is None:
                return self._stamp(art.predict(th, tables="emulated", threads=threads, **kw))
            return self._stamp(art.predict_from_tables(th, tabs[k], tables_source=tables_source, **kw))
        nodes = {k: self.node(k) for k in self.use}
        lgn = None
        if lg_nbar is not None:
            lgn = np.atleast_1d(np.asarray(lg_nbar, dtype=np.float64)).reshape(-1)
            if not np.all(np.isfinite(lgn)):
                raise ValueError("lg_nbar must be finite (log10 of the number density in (h/Mpc)^3)")
            new = lgn < float(self.lg_nbar.min()) - TH.LEVEL_SNAP_DEX
            if new.any() and extrapolate is not None and not extrapolate:
                raise RangeError(f"lg n {lgn[new].tolist()} sparser than the sparsest trained level {self.lg_nbar.min():.3f} and "
                                 "extrapolate=False: leave extrapolate unset (or True) for the mass extrapolation")
        if tabs is None:
            for art in nodes.values():                               # the table emulators of every trained redshift in use
                art._anchor_source(th, "emulated")
        # "measured": every trained redshift gives its own measured continuation for the pairs with a sample beyond the edge
        # (_MeasuredNode); ptbackbone's interpolation then runs on those values as it does on the rule's
        measured = rule == "measured"
        interp = _Interpolator(self.gravity, {k: (_MeasuredNode(art) if measured else art.predictor()) for k, art in nodes.items()})
        try:
            o = interp.predict(th, self.redshift, r=r, lg_nbar=lgn, tables=tabs, threads=threads)
        except TH.RangeError:
            raise
        except ValueError as exc:
            if "outside the table emulators" in str(exc):
                raise RangeError(f"{exc}; pass tables='runtime' (CAMB and the one-loop code at each trained redshift)") from exc
            raise
        xi, ok = np.asarray(o["xi"], float), np.asarray(o["ok"], bool)
        pi, pj = np.array(o["pair_i"]), np.array(o["pair_j"])
        lg = np.array(o["lg_nbar"], float)
        n = lg.size
        extrapolated = np.array(o["extrapolated"], bool) if "extrapolated" in o else np.zeros(n, bool)
        clipped = np.array(o["clipped_level_lg_nbar"], float) if "clipped_level_lg_nbar" in o else lg.copy()
        if pairs is not None:
            qi, qj = np.asarray(pairs[0], int).reshape(-1), np.asarray(pairs[1], int).reshape(-1)
            if qi.shape != qj.shape or qi.size == 0 or np.any(qi < 0) or np.any(qj < 0) or np.any(qi >= n) or np.any(qj >= n):
                raise ValueError(f"pairs must index the {n} requested samples (two equal-length integer arrays)")
            row = {(int(a), int(b_)): p for p, (a, b_) in enumerate(zip(pi, pj))}
            sel = np.array([row[(min(int(a), int(b_)), max(int(a), int(b_)))] for a, b_ in zip(qi, qj)])
            xi, ok, pi, pj = xi[sel], ok[sel], qi, qj
        cube = np.full((n, n, xi.shape[1]), np.nan)
        cube[pi, pj] = xi
        cube[pj, pi] = xi
        bins = "edges" in o
        anchor = "tabemu" if tabs is None else "camb"
        per_node = {k: art._validity(tables=tables_source, r_kind="bin averages" if bins else "point values", anchor=anchor)
                    for k, art in nodes.items()}
        ext = None
        if extrapolated.any():
            ext = {"extrapolation": True,
                   "scheme": "at each trained redshift: b1 of a new sample from the Tinker-anchored rule of that redshift joined at the "
                             "trained edge, xi = the edge sample's curve times the linear bias ratio, floored at -1; then interpolated "
                             "in redshift",
                   "beyond_validated_density": (lg < TH.LGN_EXTRAP_VALIDATED - 1e-9).tolist(),
                   **nodes[LABELS[0]]._extrapolation_texts()}
            if measured:
                ext["replaced_for_xi"] = ("continuation=\"measured\": at each trained redshift the ratio of the linear biases described "
                                          "here is replaced by the ratio measured at that redshift (validity[\"continuation\"]), before "
                                          "the interpolation in redshift; b1E is still the continued bias")
        validity = self._record(per_node, tables=tables_source, extrapolation=ext)
        validity["continuation"] = {"name": rule, **(CM.validity_between(self.use) if measured and extrapolated.any() else {})}
        validity["pairs"] = {"n_pairs": int(pi.size), "n_not_ok": int((~ok).sum()),
                             "convention": "pair_i, pair_j index lg_nbar; all i <= j by default, j the sparser member"}
        validity["route_selection"].update({"r": "bin averages" if bins else "point values", "growth": "fR" if self.gravity == "fRn1" else "lcdm"})
        first = nodes[self.use[0]]
        return {"r": np.array(o["r"], float), "r_edges": np.array(o["edges"], float) if bins else None, "kind": o["kind"],
                "xi": xi, "xi_hh": cube, "ok": ok, "pair_i": pi, "pair_j": pj, "pair_keys": [(int(i), int(j)) for i, j in zip(pi, pj)],
                "lg_nbar": lg, "levels": first._match_levels(lg), "b1E": np.asarray(o["b1"], float), "alpha0": float(o["alpha0"]),
                "continuation": rule, "extrapolated": extrapolated, "clipped_level_lg_nbar": clipped,
                "validity": validity, "theta": th, "theta_keys": tuple(self.theta_keys), "gravity": self.gravity,
                "redshift": self.redshift, "from_redshifts": list(self.from_redshifts), "method": self.method,
                "route": "pt_threshold", "growth": validity["route_selection"]["growth"],
                "r_convention": ("bin (r^2-weighted bin averages on the density product's 40 shells; r = the arithmetic mean of the edges)"
                                 if bins else "point (below 2.03 Mpc/h interpolated in ln r between the bin values; above 50.5 Mpc/h the PT backbone)")}


AT_REDSHIFT = {"b_nbar_pt": BNbarPTAtRedshift, "xi_hh_nbar_pt": XiHHNbarPTAtRedshift}


def at_redshift(registry, label: str, gravity: str, z: float):
    """What ``Registry.load(label, gravity, z)`` returns for ``b_nbar_pt`` / ``xi_hh_nbar_pt`` at a redshift without an entry of
    that label: the object that answers at the true redshift ``z``, or None where the entries of the new redshifts are not
    released in this registry (the registry then reports the missing emulator as it always did). A redshift outside
    0.25-1.00 raises :class:`RedshiftNotServed`."""
    if not released(registry, label, gravity):
        return None
    return AT_REDSHIFT[label](registry, gravity, z)


def released(registry, label: str, gravity: str) -> bool:
    """Whether ``label`` (``b_nbar_pt`` or ``xi_hh_nbar_pt``) can answer between the redshifts in this registry: its entry at
    0.25 and the entries of the three other trained redshifts are there."""
    if label not in AT_REDSHIFT or gravity not in GRAVITIES:
        return False
    return registry.entry(label, gravity, 0.25) is not None and all(registry.entry(NODE_LABEL[label], gravity, k) is not None for k in LABELS)


__all__ = ["BNbarPTNodeEmulator", "XiHHNbarPTNodeEmulator", "BNbarPTAtRedshift", "XiHHNbarPTAtRedshift", "at_redshift",
           "released", "served_redshift", "trained_labels_for", "runtime_threshold_tables_z", "clear_redshift_cache", "RedshiftNotServed",
           "ServedSettingsZ", "REDSHIFTS", "LABELS", "ALL_LABELS", "SERVED_SET", "NODE_LABEL", "SERVED", "Z_RANGE", "Z_MATCH",
           "SMALLSCALE_FILE", "PTBACKBONE_COMMIT", "PTBACKBONE_BRANCH", "PTBACKBONE_COMMIT_NOTE", "KNOWN_LIMITS", "SEED_CORRECTION",
           "DROPPED_BETWEEN", "RECORD", "GRAVITIES", "THETA_KEYS", "RangeError"]
