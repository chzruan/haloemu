"""The released density-threshold emulators ``b_nbar_pt`` and ``xi_hh_nbar_pt`` (LCDM and fRn1, z = 0.25): ptbackbone's
bias emulators thr-v2.1 (LCDM) and thr-v2.3 (fRn1) and small-scale emulators smallscale-v8. Transplanted on 2026-11-12
(thr-v2.1 + smallscale-v6 for both gravities; they replaced the thr-v1.2 / thr-v1.4 transplant of 2026-11-08, which served
the large scales only); the f(R) entries updated on 2026-11-15 to thr-v2.3 (the f(R) ratio's components smooth in lg n,
cubics; ptbackbone reports/EMU_thr_v23/DECISION_RULE.md) and smallscale-v8 (the f(R) small-scale fits and emulator rerun
with thr-v2.3). The LCDM entries serve the numbers of 2026-11-12: the same bias file and the same small-scale file
(smallscale-v8's LCDM emulator is v6's, copied byte for byte).

Other redshifts (since 2026-12-19): the two labels also answer at any true redshift from 0.25 to 1.00, through
:mod:`.threshold_redshift` (emulators trained at z = 0.5054, 0.7482, 0.9990 and an interpolation between the four). Nothing
in this module changed for that: within 0.005 of z = 0.25 the classes below answer as before.

Written for haloemu: this module is the thin layer between haloemu's suite of released emulators and the copied
ptbackbone code (:mod:`.thrbias`, :mod:`.thrext`, :mod:`.smallscale_predict` and what they import). It holds no algorithm
of its own: it stores the trained files inside haloemu's emulator objects, builds ptbackbone's predictor from them
(:class:`_Predictor`), caches the backbone tables per cosmology and shapes the returned dictionaries.

What they serve
---------------
``b_nbar_pt``: the Eulerian bias b1E of the cumulative density-threshold samples (the haloes above the mass cut set by the
number density n; halocat's rank levels 32 ... 5) at the 28 trained levels lg n = -2.905 ... -5.542 and the counterterm
amplitude alpha0. thr-v2.x is the "anchored" kind: b1E(n; theta) = R(nu, theta) x the number-weighted cumulative Tinker et
al. (2010) bias above the mass cut that Tinker et al. (2008) abundance-matches to n, with R a 30-coefficient polynomial in
the cut's peak height and theta. It needs the linear P(k) at theta: since 2026-11-19 from the table emulator ``tabemu_pt``
(milliseconds; ``tables="emulated"``, the default), or from CAMB (``tables="runtime"``: about 5 s for a new cosmology, cached). fRn1 is a
product: the anchored LCDM emulator at theta[:4] (thr-v2.1's) times a ratio emulator in the five parameters (thr-v2.3: its
four components are cubics in lg n, so that b1E is smooth across the nested levels). ``b1E_err_frac`` is the
held-out rms per level over the interior training cosmologies against their own fits: an upper bound at the centre of the
design, not a calibrated error. ``lg_nbar=`` inside the trained range is interpolated in lg n; ``extrapolate=True``
(opt-in) continues to samples sparser than the trained edge, down to lg n = -7.5, with the rule of ``EXTRAP_RULE``.

``xi_hh_nbar_pt``: xi_hh(r | n_i, n_j) of the 406 threshold pairs at any r from 0.50 to 120.5 Mpc/h,

    xi = T A xi_ref + (1 - T) xi_PT,   T = 1 below 40, 0 above 50 Mpc/h,   floored at -1,

with xi_PT the one-loop LPT backbone at the emulated b1E and alpha0, xi_ref = w xi_PT + (1 - w) b_i b_j xi_lin (w from 0 at 3
to 1 at 10 Mpc/h) and A the small-scale factor of smallscale-v8 (20 spline coefficients per pair from A at the 26 bin
centres below 50 Mpc/h). By default the 40 measurement shells (r^2-weighted bin averages); ``r=`` gives point values
(below 2.03 Mpc/h, where the product is one value per measurement bin, interpolated in ln r between the bin values);
``lg_nbar=[...]`` gives the pairs of a chosen set of samples, each a trained level or sparser than the trained edge (the
mass extrapolation: the edge level's curve times the linear bias ratio at every r). The backbone tables at theta and the
linear P(k) of the bias anchor come, since 2026-11-19, from the released table emulator ``tabemu_pt`` (:mod:`.tabemu`,
ptbackbone's tabemu: milliseconds; ``tables="emulated"``, the default, as in ptbackbone), or with ``tables="runtime"`` from
:mod:`.runtime` (CAMB, velocileptors, the lattice correction; the Hu-Sawicki growth for fRn1; 30-55 s for a new theta,
cached here: the only path until 2026-11-19, unchanged), or the tables are given to ``predict_from_tables`` (the CAMB anchor).

Units and conventions: r in Mpc/h; lg n = log10 of the number density in (h/Mpc)^3; theta = (Omega_m, h, n_s, S_8) for
LCDM and (Omega_m, h, n_s, S_8, logf_R0) for fRn1, S_8 = sigma_8 sqrt(Omega_m / 0.3); one cosmology per call; a theta
outside the training design raises (``RangeError``, a ``ValueError``). Training data: halocat's seed-correction release
v3.1 on the per-box xi of the 68 training cosmologies (models 1-64 and 69-72, boxes 1-5); no correction at prediction time,
``seed_debias`` is accepted and inert; compare with realisations 6-100 of the fiducial suites, never with boxes 1-5 or raw
design boxes (``FROZEN_SEED_CORRECTION.md``).
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import io
import threading

import numpy as np

from haloemu.core.artifact import ArtifactIO
from haloemu.core.theta import as_vector

from . import continuation_measured as CM
from . import smallscale_emulator as SE
from . import smallscale_model as M
from . import smallscale_predict as P
from . import source as SRC
from . import tabemu as TE
from . import thrbias as TB
from . import thrext as TX
from .smallscale_settings import Settings
from .theory_linear import growth

REDSHIFT = 0.25
GRAVITIES = ("LCDM", "fRn1")
#: theta keys per gravity (the order of every call)
THETA_KEYS = {g: tuple(k) for g, k in TB.THETA_KEYS.items()}
#: the versions served per gravity (since 2026-11-15; until then thr-v2.1 + smallscale-v6 for both) and the state of
#: ptbackbone the code was copied from. smallscale-v8's LCDM emulator is smallscale-v6's file (the same bytes)
VERSIONS = {"LCDM": {"bias": "thr-v2.1", "smallscale": "smallscale-v8"},
            "fRn1": {"bias": "thr-v2.3", "smallscale": "smallscale-v8"}}
PTBACKBONE_COMMIT = "8af1891a046cbc5931a631f6f2beb6b7076464fc"
#: a requested lg n within this distance of a trained level is that level (as thrext and XiHH.predict_levels do)
LEVEL_SNAP_DEX = 3e-3
#: the rule of the bias below the trained edge (ptbackbone ``ptbb.smallscale.predict.EXTRAP_RULE``), the sparsest density
#: served and the validated range of the mass extrapolation
EXTRAP_RULE = dict(P.EXTRAP_RULE)
LGN_EXTRAP_MIN = float(P.LGN_EXTRAP_MIN)
LGN_EXTRAP_VALIDATED = float(P.LGN_EXTRAP_VALIDATED)
R_EXTRAP_VALIDATED = float(P.R_EXTRAP_VALIDATED)
EXTRAPOLATION = {
    "rule": "b1E(n) = [b1E_emu(n_edge) / b_T10(> M(n_edge))] x b_T10(> M(n)): the number-weighted cumulative Tinker et al. (2010) bias "
            "above the mass cut M(n) that Tinker et al. (2008) abundance-matches to n (Delta = 263.4 x mean, delta_c 1.686, the LCDM "
            "linear P(k) at z = 0.25384), JOINED to the emulator at its sparsest trained level lg n = -5.542, so that the ratio of a new "
            "level to the edge level is the anchor's own; alpha0 held at the emulator's value; fRn1 = the LCDM continuation at theta[:4] "
            "times the ratio emulator at its sparsest trained level",
    "settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in EXTRAP_RULE.items()},
    "mass_cuts": "abundance matching to the Tinker et al. (2008) mass function of the cosmology (TinkerAnchor.mcut_of_lgn): the linear "
                 "P(k) only, no measured cut and no haloemu hmf",
    "xi": "xi(r | i, j) = the emulator's curve with each new level replaced by the edge level, times b_i b_j / (b_edge,i b_edge,j) at "
          "every r, floored at -1",
    "served_to_lg_nbar": LGN_EXTRAP_MIN,
    "validated": "lg n >= -6.031 (mass cut 10^14.6 at the fiducial) at r >= 5 Mpc/h, at the three 100-box fiducials: 2-5 per cent in xi "
                 "at 5-50 Mpc/h, the bias about 2 per cent high",
    "not_validated": "below 5 Mpc/h for an extrapolated sample (the exclusion feature moves with mass), and samples sparser than "
                     "lg n = -6.031 (mass cuts beyond 10^14.6)",
    "errors": "b1E_err_frac of an extrapolated level: the edge level's held-out error in quadrature with the rule's own error model, "
              "1.5 per cent + 1.0 per cent per dex below the edge",
    "replaces": "the rule of the transplant of 2026-11-08 (R averaged over the levels lg n -4.3 ... -4.0 and NOT joined at the edge, "
                "the mass cuts from haloemu's strict hmf with its ceiling at lg M 15.3)",
    "reference": "ptbackbone reports/EMU_thr_extrap.md sections 6-8; ptbb/smallscale/predict.py (XiHH.predict_levels)"}
#: the accuracy statements of ptbackbone (reviews/2026-11-11/RESPONSE.md sections 5 and 7; reports/EMU_thr_v23/DECISION_RULE.md for
#: the f(R) bias of thr-v2.3; the smallscale-v8 FINAL_MANIFEST.json)
ACCURACY = {
    "b1E": "at the 100-box fiducials the bias emulator is within 0.41 / 0.82 / 0.37 per cent rms of the fits (LCDM / F5 / F6; the f(R) "
           "numbers are thr-v2.3's, 0.99 / 0.53 with thr-v2.1), and +1.6 per cent at its sparsest level (LCDM); held out over the 62 interior "
           "f(R) cosmologies 2.04 per cent rms (thr-v2.1 1.96)",
    "xi": "at the 100-box fiducials, median pair at 2-10 / 10-30 / 30-50 Mpc/h: LCDM 0.34 / 0.29 / 0.65 per cent, F5 (in the f(R) "
          "training set) 1.01 / 0.40 / 0.76 per cent, F6 0.72 / 0.54 / 0.76 per cent; held-out cosmologies at 2-10 Mpc/h in units of the "
          "data error: LCDM 0.90, fRn1 1.48 (dense pairs 2.83)",
    "caveat": "the fiducials are the best case, because the seed correction works best next to the fiducial; far from it expect about "
              "1-1.2 per cent (pairs with one dense level) and 2-4.5 per cent (both sparse) at 2-10 Mpc/h, and no truth exists to test it",
    "below_2.03": "below 2.03 Mpc/h the product is one value per measurement bin (six bins from 0.50); point values there are "
                  "interpolated in ln r between the bin values",
    "extrapolation": "validated to lg n = -6.03 (mass cut 10^14.6) at r >= 5 Mpc/h (2-5 per cent in xi, the bias about 2 per cent "
                     "high); not validated below 5 Mpc/h nor beyond 10^14.6",
    "errors": "b1E_err_frac is the held-out rms per level over the interior training cosmologies against their own fits: an upper "
              "bound at the centre of the design, not a calibrated error; the error common to all training cosmologies (one set of "
              "seeds) is not in it",
    "source": "ptbackbone reviews/2026-11-11/RESPONSE.md (sections 5, 7), reports/EMU_thr.md section 18, reports/EMU_thr_v23/DECISION_RULE.md, "
              "reports/EMU_thr_extrap.md section 8, <data_root>/smallscale/v8/emulator/FINAL_MANIFEST.json"}
SEED_CORRECTION = ("halocat seed-correction release v3.1 on the per-box xi of the training cosmologies: pairs of two levels with "
                   "lg n >= -4.2 as release v2; every other pair, at r >= 2.03 Mpc/h, the box's Zel'dovich term and the fiducial's "
                   "level-smoothed ratio to the power of each cosmology's own transfer coefficient")
_THETA_DECIMALS = 10
_CACHE_SIZE = 8
_LOCK = threading.Lock()
_TABLE_CACHE: collections.OrderedDict = collections.OrderedDict()     # (gravity, theta key) -> smallscale_model.Tables

RangeError = TB.RangeError


class ServedSettings(Settings):
    """ptbackbone's ``Settings`` (the frozen choices of smallscale-v8, v6's but for the version) with a record that does not ask git: the copied
    ``Settings.to_dict`` runs ``git`` in ptbackbone's repository, which haloemu does not have at prediction time."""

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["git_hash"], d["git_dirty"] = PTBACKBONE_COMMIT, None
        d["served_by"] = "haloemu.properties.pt_backbone.threshold"
        return d


class _Predictor(P.XiHH):
    """ptbackbone's ``XiHH`` built from the files stored with haloemu's released emulator instead of ptbackbone's
    repository and data root. ``predict``, ``predict_levels``, ``backbone`` and ``join_values`` are ptbackbone's, unchanged;
    only the constructor differs: its second half (from ``R, E = ...``) is the copy of ``XiHH.__init__``'s."""

    def __init__(self, gravity: str, *, grid: dict, emulator, bias_state: dict, settings: Settings, label: str):
        assert gravity in P.FILES, gravity
        self.gravity = gravity
        self.ST = settings
        self.data_root = None
        self.G = grid
        self.path = label
        self.em = emulator
        self.bias = bias_state
        self._thrbias = TB
        self.tables = "emulated"                      # XiHH's default source when predict() is given no tables (ptbackbone 69bd89a)
        R, E = self.G["r"], self.G["edges"]
        self.fit = R < self.ST.r_max
        self.rc = R[self.fit]
        self.nf = int(self.fit.sum())
        self.basis = P.Basis(self.rc, float(E[self.nf]), self.ST.r_nodes, self.ST.dlnr_cubic, edges=E)
        self.BC = self.basis.design(np.log(self.rc))
        self.nb = self.basis.xn.size                                         # the bins below r_nodes (6)
        self.r_join = float(np.exp(self.basis.ln_edges[-1]))                 # 2.03
        self.r_hi = float(E[self.nf])                                        # 50.5, the curve's upper end
        self.pi, self.pj, self.lg_nbar = self.G["pi"], self.G["pj"], self.G["lgn"]


def _theta_key(theta):
    return tuple(float(x) for x in np.round(np.asarray(theta, dtype=np.float64), _THETA_DECIMALS))


def clear_threshold_cache():
    """Forget the cached backbone tables of this module, the Tinker anchors of :mod:`.thrbias` (both sources) and the table
    emulator's cached inputs."""
    with _LOCK:
        _TABLE_CACHE.clear()
    TB.clear_anchors()
    TE.clear_tabemu_cache()


def as_tables(tables) -> M.Tables:
    """A :class:`.smallscale_model.Tables` from one, or from a mapping with ``rl``, ``T`` [5, 5, n], ``C`` [n] (the lattice
    tables, unbinned), ``rlin``, ``xlin`` (the linear xi)."""
    if isinstance(tables, M.Tables):
        return tables
    try:
        tab = M.Tables(*(np.asarray(tables[k], float) for k in ("rl", "T", "C", "rlin", "xlin")))
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("tables must be a smallscale_model.Tables or a mapping with rl, T, C, rlin, xlin") from exc
    if tab.T.shape != (5, 5, tab.rl.size) or tab.C.shape != tab.rl.shape or tab.xlin.shape != tab.rlin.shape:
        raise ValueError(f"tables on inconsistent grids: T {tab.T.shape}, C {tab.C.shape}, rl {tab.rl.shape}, xlin {tab.xlin.shape}, "
                         f"rlin {tab.rlin.shape}")
    return tab


def runtime_threshold_tables(theta, gravity=None, *, threads=1) -> M.Tables:
    """The backbone tables at theta from ptbackbone's ``runtime_tables`` (CAMB with the DEGRACE IC settings, velocileptors,
    the lattice correction, the linear xi; the Hu-Sawicki growth of theta[4] for fRn1), unbinned, as a
    :class:`.smallscale_model.Tables`. Cached per (gravity, theta); 30-55 s at a new cosmology. ``gravity`` defaults to
    LCDM for a 4-entry theta and fRn1 for a 5-entry one."""
    th = np.asarray(theta, dtype=np.float64).reshape(-1)
    if gravity is None:
        gravity = {4: "LCDM", 5: "fRn1"}.get(th.size)
    if gravity not in GRAVITIES or th.size != len(THETA_KEYS[gravity]):
        raise ValueError(f"theta must have 4 (LCDM) or 5 (fRn1) entries, got {th.size} for gravity {gravity!r}")
    key = (gravity,) + _theta_key(th)
    with _LOCK:
        hit = _TABLE_CACHE.get(key)
        if hit is not None:
            _TABLE_CACHE.move_to_end(key)
            return hit
    tab = P.runtime_tables(np.asarray(key[1:], dtype=np.float64), gravity, threads)
    with _LOCK:
        _TABLE_CACHE[key] = tab
        while len(_TABLE_CACHE) > _CACHE_SIZE:
            _TABLE_CACHE.popitem(last=False)
    return tab


def set_anchor_from_linear_pk(state, theta, k, pk):
    """Give :mod:`.thrbias` the Tinker anchor of theta[:4] from a z = 0 linear P(k) computed elsewhere (k in h/Mpc, P in
    (Mpc/h)^3; e.g. the one ptbackbone used), built exactly as ``thrbias.anchor_at`` builds it from CAMB and stored in the
    same cache under the same key. For comparisons that must not depend on a second CAMB run; returns the anchor."""
    A = (state["lcdm"] if state.get("kind") == "product" else state)["anchor"]
    z, delta_mean = A["z"], A["delta_mean"]
    th = np.asarray(theta, float)[:4]
    key = tuple(np.round(th, 12).tolist()) + (float(z), float(delta_mean))
    om = float(th[0])
    D = growth(1.0 / (1.0 + z), om, 1.0 - om) / growth(1.0, om, 1.0 - om)
    return TB._cache_anchor(key, TX.TinkerAnchor(np.asarray(k, float), np.asarray(pk, float) * D ** 2, om, z, delta_mean))


class _ThresholdPTEmulator(ArtifactIO):
    """Shared machinery of the two labels: the plain-numpy state of one trained bias file, the levels, the bias at any
    density and the validity record."""

    redshift = REDSHIFT
    coord_name = "lg_nbar"
    #: the inventory label (set by the subclasses)
    LABEL = ""

    def __init__(self, state: dict, *, gravity: str, meta: dict):
        if gravity not in GRAVITIES:
            raise ValueError(f"gravity must be one of {GRAVITIES}, got {gravity!r}")
        self.state = state
        self.gravity = str(gravity)
        self.meta = dict(meta)
        self.theta_keys = THETA_KEYS[self.gravity]
        lo, hi = np.asarray(state["theta_lo"], float), np.asarray(state["theta_hi"], float)
        if lo.size != len(self.theta_keys):
            raise ValueError(f"the state has {lo.size} theta components, {self.gravity} needs {len(self.theta_keys)}")
        want = "product" if self.gravity == "fRn1" else "anchored"
        if state.get("kind") != want or (state["lcdm"] if want == "product" else state).get("kind") != "anchored":
            raise ValueError(f"{self.gravity}: the trained file must be the {want} kind of thr-v2.x (anchored LCDM part), got {state.get('kind')!r}")
        self.x_mean = 0.5 * (lo + hi)                 # the centre of the design box (informational)
        self._registry = None

    # ---- persistence and the registry (the table emulator tabemu_pt is read through it at prediction time)
    def __getstate__(self):
        st = dict(self.__dict__)
        st["_registry"] = None
        return st

    def __setstate__(self, st):
        st.setdefault("_registry", None)
        self.__dict__.update(st)

    def bind_registry(self, registry):
        """Called by ``Registry.load``: the registry this emulator reads ``tabemu_pt`` from."""
        self._registry = registry

    def table_emulator(self):
        """The released table emulator of this gravity (``tabemu_pt``), put in use (:func:`.tabemu.released`)."""
        return TE.released(self, self.gravity, self.redshift)

    # ---- grids
    @property
    def lg_nbar(self):
        """The 28 trained levels, densest first (lg n = -2.905 ... -5.542)."""
        return np.asarray(self.state["lgn"], dtype=np.float64)

    @property
    def levels(self):
        """halocat's rank levels of the trained thresholds (32 ... 5), densest first."""
        return np.asarray(self.state["record"]["levels"], dtype=np.int64)

    @property
    def n_halo_per_box(self):
        """The number of haloes per 1024 Mpc/h box at each trained level (the product's counts)."""
        return np.asarray(self.state["record"]["N_halo_per_box"], dtype=np.float64)

    @property
    def coord(self):
        return self.lg_nbar

    @property
    def theta_lo(self):
        return np.asarray(self.state["theta_lo"], dtype=np.float64)

    @property
    def theta_hi(self):
        return np.asarray(self.state["theta_hi"], dtype=np.float64)

    @property
    def version(self):
        return str(self.meta.get("version") or self.state["record"].get("version"))

    @property
    def training_models(self):
        return [int(m) for m in self.state["record"]["training_models"]]

    def stored_fiducials(self):
        """The fiducial predictions of the bias emulator stored in the trained file: ``{label: {'theta', 'b1E', 'alpha0',
        ...}}`` (``fid100`` = the LCDM fiducial or F5n1; ``fid100_m-1`` = F6n1)."""
        return {k: dict(v) for k, v in self.state["fiducial"].items()}

    # ---- inputs
    def _theta(self, theta):
        return as_vector(theta, self.theta_keys)

    def _match_levels(self, lgn):
        """halocat's rank level of each requested lg n within LEVEL_SNAP_DEX of a trained level, else -1."""
        tr = self.lg_nbar
        d = np.abs(np.asarray(lgn, float)[:, None] - tr[None])
        j = np.argmin(d, 1)
        snap = d[np.arange(j.size), j] < LEVEL_SNAP_DEX
        return np.where(snap, self.levels[j], -1).astype(np.int64)

    def anchor(self, theta, source="camb"):
        """The Tinker anchor of theta[:4] (``thrbias.anchor_at``) from the linear P(k) of ``source``: ``"camb"`` (about 5 s
        for a new cosmology, cached) or ``"tabemu"`` (the table emulator's, which must be in use: :meth:`table_emulator`)."""
        S = self.state
        A = (S["lcdm"] if S.get("kind") == "product" else S)["anchor"]
        return TB.anchor_at(np.asarray(theta, float), A["z"], A["delta_mean"], source=source)

    def _refuse_outside(self, th):
        """Raise ``RangeError`` for a theta outside the training design: the checks ``thrbias.predict_bias`` makes before it
        computes the anchor, in its order, made here before any theory input is read or built."""
        S = self.state
        if S.get("kind") == "product":
            TB._check(S["ratio"], TB._inputs(S["ratio"], th), "raise")
            TB._check(S["alpha0_state"], th, "raise")
            TB._check(S["lcdm"]["inner"], th[:4], "raise")
        else:
            TB._check(S["inner"], th, "raise")

    def _anchor_source(self, th, tables) -> str:
        """``"tabemu"`` or ``"camb"`` for a ``tables=`` keyword, after the range check; for ``"tabemu"`` the released table
        emulator is put in use."""
        src = TE.table_source(tables)
        self._refuse_outside(th)
        if src == "emulated":
            self.table_emulator()
            return "tabemu"
        return "camb"

    def _bias_with_errors(self, th, source):
        """``thrbias.predict_bias(var=True)`` with the anchor of ``source``: for ``"camb"`` the call as it always was."""
        if source == "camb":
            return TB.predict_bias(self.state, th, var=True)
        return TB.predict_bias(self.state, th, var=True, anchor=TB.anchor_of(self.state, th, source))

    def bias(self, theta, *, lg_nbar=None, extrapolate=False, tables="emulated"):
        """b1E, its held-out fractional error and alpha0 at ONE theta, at the trained levels (``lg_nbar=None``) or at the
        requested lg n: inside the trained range interpolated in lg n (a point within 0.003 dex of a trained level is that
        level); sparser than -5.542 only with ``extrapolate=True`` (the rule of ``EXTRAP_RULE``, down to lg n = -7.5);
        denser than -2.905 raises. ``tables``: the source of the anchor's linear P(k), ``"emulated"`` (the table emulator
        ``tabemu_pt``, the default) or ``"runtime"`` (CAMB). Returns a dict: ``lg_nbar``, ``levels`` (halocat's rank, -1 where
        not a trained level), ``b1E``, ``b1E_err_frac``, ``alpha0``, ``alpha0_err``, ``extrapolated`` (bool per level),
        ``lg_mass_cut`` (the abundance-matched cut of each extrapolated level; NaN elsewhere), ``extrapolation`` (the rule's
        record or None), ``anchor_source``, ``theta``."""
        th = self._theta(theta)
        S = self.state
        source = self._anchor_source(th, tables)
        b_tr, a0, sig_tr, sig_a = self._bias_with_errors(th, source)
        b_tr, sig_tr = np.asarray(b_tr, float), np.asarray(sig_tr, float)
        lgn_tr = self.lg_nbar
        if lg_nbar is None:
            return {"lg_nbar": lgn_tr.copy(), "levels": self.levels.copy(), "b1E": b_tr, "b1E_err_frac": sig_tr,
                    "alpha0": float(a0), "alpha0_err": float(sig_a), "extrapolated": np.zeros(lgn_tr.size, bool),
                    "lg_mass_cut": np.full(lgn_tr.size, np.nan), "extrapolation": None, "anchor_source": source, "theta": th}
        lgn = np.atleast_1d(np.asarray(lg_nbar, dtype=np.float64)).reshape(-1)
        if not np.all(np.isfinite(lgn)):
            raise ValueError("lg_nbar must be finite (log10 of the number density in (h/Mpc)^3)")
        if np.any(lgn > lgn_tr.max() + LEVEL_SNAP_DEX):
            raise RangeError(f"lg n {lgn[lgn > lgn_tr.max() + LEVEL_SNAP_DEX].tolist()} denser than the densest trained level "
                             f"{lgn_tr.max():.3f} (rank level {int(self.levels[0])}): not served")
        edge = float(lgn_tr.min())
        below = lgn < edge - LEVEL_SNAP_DEX
        if below.any() and not extrapolate:
            raise RangeError(f"lg n {lgn[below].tolist()} sparser than the sparsest trained level {edge:.3f} (rank level "
                             f"{int(self.levels[-1])}): pass extrapolate=True for the Tinker-anchored continuation joined at the edge "
                             f"(validated to lg n = {LGN_EXTRAP_VALIDATED}, the bias about 2 per cent high; served to {LGN_EXTRAP_MIN})")
        if np.any(lgn < LGN_EXTRAP_MIN - 1e-9):
            raise RangeError(f"lg n {lgn[lgn < LGN_EXTRAP_MIN - 1e-9].tolist()} is below the sparsest density served ({LGN_EXTRAP_MIN})")
        levels = self._match_levels(lgn)
        b, s, cuts = np.empty(lgn.size), np.empty(lgn.size), np.full(lgn.size, np.nan)
        ins = ~below
        if ins.any():                                  # the emulator itself, interpolated in lg n (as thrext does inside the range)
            x = np.clip(lgn[ins], edge, float(lgn_tr.max()))     # within the snap distance of an end level: that level
            order = np.argsort(lgn_tr)
            bi = np.exp(np.interp(x, lgn_tr[order], np.log(b_tr[order])))
            si = np.interp(x, lgn_tr[order], sig_tr[order])
            snap = levels[ins] >= 0
            if snap.any():
                j = np.array([int(np.flatnonzero(self.levels == lv)[0]) for lv in levels[ins][snap]])
                bi[snap], si[snap] = b_tr[j], sig_tr[j]
            b[ins], s[ins] = bi, si
        rec = None
        if below.any():
            anchor = self.anchor(th, source)
            cut = anchor.mcut_of_lgn
            out = TX.extrapolate_bias(S, th, lgn[below], anchor, cut, mcut_lcdm_of_lgn=cut if self.gravity == "fRn1" else None, **EXTRAP_RULE)
            b[below], s[below] = np.asarray(out["b1E"], float), np.asarray(out["sigma_frac"], float)
            cuts[below] = np.asarray(cut(lgn[below]), float)
            rec = {"rule": EXTRAPOLATION["rule"], "settings": EXTRAPOLATION["settings"], "mass_cuts": EXTRAPOLATION["mass_cuts"],
                   "lnR_edge": float(out["lnR_edge"]), "levels_used_lg_nbar": lgn_tr[np.asarray(out["levels_used"], int)].tolist(),
                   "join_mismatch": float(out["join_mismatch"]), "rho_edge": float(out["rho_edge"]), "n_extrapolated": int(below.sum()),
                   "lg_mass_cut_max": float(np.nanmax(cuts)), "beyond_validated_density": (lgn < LGN_EXTRAP_VALIDATED - 1e-9).tolist(),
                   "validated": EXTRAPOLATION["validated"], "not_validated": EXTRAPOLATION["not_validated"],
                   "errors": EXTRAPOLATION["errors"], "reference": EXTRAPOLATION["reference"]}
        return {"lg_nbar": lgn, "levels": levels, "b1E": b, "b1E_err_frac": s, "alpha0": float(a0), "alpha0_err": float(sig_a),
                "extrapolated": below, "lg_mass_cut": cuts, "extrapolation": rec, "anchor_source": source, "theta": th}

    def _theory_inputs(self, *, tables, anchor):
        """The record of where the theory inputs of a prediction came from (``validity["theory_inputs"]``): ``tables`` is
        ``"emulated"``, ``"runtime"``, ``"given"`` or None (the bias alone reads no tables); ``anchor`` is the source of the
        bias anchor's linear P(k), ``"tabemu"`` or ``"camb"``."""
        emu = TE.released(self, self.gravity, self.redshift).record() if anchor == "tabemu" else None
        return {"tables": tables, "anchor_linear_pk": {"tabemu": "the table emulator tabemu_pt", "camb": "CAMB"}[anchor],
                "table_emulator": emu,
                "note": ("the default since 2026-11-19: the theory inputs from the table emulator (ptbackbone tabemu), inside its "
                         "design box, r = 0.5-300 Mpc/h; pass tables='runtime' for the run-time path (CAMB, velocileptors)"
                         if anchor == "tabemu" else
                         "the run-time path (CAMB for the anchor; CAMB and velocileptors for run-time tables); the default is "
                         "tables='emulated'")}

    def _validity(self, *, extrapolation=None, tables=None, r_kind=None, anchor="camb", theory_tables=None):
        rec = self.state.get("record", {})
        return {"version": self.version, "versions": dict(VERSIONS[self.gravity]), "gravity": self.gravity, "kind": str(self.state.get("kind")),
                "what": self.meta.get("what"), "training_set": self.meta.get("training_set") or rec.get("training_set"),
                "training_models": self.training_models, "n_train": len(self.training_models), "held_out": "none",
                "seed_correction": SEED_CORRECTION,
                "seed_corrections_applied": {"halo_block": False, "matter_kernel": False},
                "seed_treatment": "data side (trained on halocat's seed-correction release v3.1); no correction at prediction time; "
                                  "seed_debias inert; compare with realisations 6-100 of the fiducial suites, never boxes 1-5",
                "lg_nbar_window": [float(self.lg_nbar.min()), float(self.lg_nbar.max())],
                "levels_window": [int(self.levels.min()), int(self.levels.max())],
                "lg_nbar_extrapolation_floor": LGN_EXTRAP_MIN,
                "r_window_Mpc_h": [0.5, 120.5], "r_shells": 40,
                "accuracy": dict(ACCURACY), "errors": ACCURACY["errors"],
                "extrapolation": extrapolation if extrapolation is not None else {"extrapolation": False, "validated": EXTRAPOLATION["validated"],
                                                                                   "not_validated": EXTRAPOLATION["not_validated"]},
                "route_selection": {"served": "pt_threshold", "tables": tables, "r": r_kind,
                                    "growth": None if tables is None else ("fR" if self.gravity == "fRn1" else "lcdm")},
                "theory_inputs": self._theory_inputs(tables=tables if theory_tables is None else theory_tables, anchor=anchor),
                "ptbackbone_commit": PTBACKBONE_COMMIT,
                "theta_window": {"lo": self.theta_lo.tolist(), "hi": self.theta_hi.tolist(), "keys": list(self.theta_keys)}}


class BNbarPTEmulator(_ThresholdPTEmulator):
    """``b_nbar_pt``: the Eulerian threshold bias b1E at the 28 cumulative density levels and alpha0 (ptbackbone thr-v2.1
    for LCDM, the anchored kind; fRn1 thr-v2.3 = the anchored LCDM emulator times a ratio emulator smooth in lg n), with the
    held-out error per level.

    ``predict(theta, lg_nbar=None, extrapolate=False, tables="emulated")`` (ONE cosmology; milliseconds with the anchor's
    linear P(k) from the table emulator ``tabemu_pt``, the default; ``tables="runtime"``: CAMB, about 5 s at a new theta)
    returns a dict: ``lg_nbar`` (the levels served, densest first), ``levels`` (halocat's rank levels
    32 ... 5, -1 where a requested density is not a trained level), ``n_halo_per_box`` (10^lg n x 1024^3), ``b1E``,
    ``b1L`` = b1E - 1, ``b1E_err_frac`` (the held-out fractional error per level: an upper bound at the centre of the
    design, not a calibrated error), ``alpha0``, ``alpha0_err``, ``extrapolated``, ``lg_mass_cut`` (the abundance-matched
    Tinker et al. 2008 cut of each extrapolated level), ``validity``, ``theta``, ``theta_keys``, ``gravity``,
    ``redshift``, ``route`` = "pt_threshold". ``return_var`` is accepted and inert (the errors are always returned);
    ``seed_debias`` is accepted and inert.
    """

    LABEL = "b_nbar_pt"
    coord_name = "lg_nbar"

    def predict(self, theta, *, lg_nbar=None, extrapolate=False, return_var=False, seed_debias=None, tables="emulated"):
        b = self.bias(theta, lg_nbar=lg_nbar, extrapolate=extrapolate, tables=tables)
        validity = self._validity(extrapolation=None if b["extrapolation"] is None else {"extrapolation": True, **b["extrapolation"]},
                                  anchor=b["anchor_source"])
        return {"lg_nbar": b["lg_nbar"], "levels": b["levels"], "n_halo_per_box": 10.0 ** b["lg_nbar"] * 1024.0**3,
                "b1E": b["b1E"], "b1L": b["b1E"] - 1.0, "b1E_err_frac": b["b1E_err_frac"], "alpha0": b["alpha0"], "alpha0_err": b["alpha0_err"],
                "extrapolated": b["extrapolated"], "lg_mass_cut": b["lg_mass_cut"], "validity": validity, "theta": b["theta"],
                "theta_keys": tuple(self.theta_keys), "gravity": self.gravity, "redshift": float(self.redshift), "route": "pt_threshold"}


class XiHHNbarPTEmulator(_ThresholdPTEmulator):
    """``xi_hh_nbar_pt``: xi_hh(r | n_i, n_j) of the cumulative density-threshold pairs from 0.50 to 120.5 Mpc/h: the
    small-scale emulator smallscale-v8 composed with the PT backbone at the emulated b1E and alpha0 (thr-v2.1 for LCDM,
    thr-v2.3 for fRn1).

    ``predict(theta, r=None, lg_nbar=None, pairs=None, extrapolate=None, tables="emulated")`` (ONE cosmology; about 0.4 s
    with the backbone tables and the anchor's linear P(k) from the table emulator ``tabemu_pt``, the default;
    ``tables="runtime"``: 30-55 s at a new theta for the tables plus about 5 s for the anchor, then cached) returns a dict: ``r`` (the 40 shell centres,
    or the requested radii), ``r_edges`` (41; None for point values), ``kind`` ("bin averages" or "point values ..."),
    ``xi`` [n_pair, n_r] (the pairs ``pair_i``, ``pair_j`` into ``lg_nbar``, all i <= j, j the sparser member; 406 for the
    28 levels), ``xi_hh`` the symmetric cube [n_level, n_level, n_r], ``ok`` (False for a pair whose reference is not
    positive inside a fit bin: its xi is NaN below 50.5 Mpc/h), ``pair_keys``, ``lg_nbar``, ``levels``, ``b1E``,
    ``b1E_err_frac``, ``alpha0``, ``alpha0_err``, ``extrapolated``, ``clipped_level_lg_nbar``, ``lg_mass_cut``,
    ``validity``, ``theta``, ``theta_keys``, ``gravity``, ``redshift``, ``route`` = "pt_threshold", ``growth``,
    ``r_convention``.

    ``lg_nbar``: a list of samples, each a trained level (within 0.003 dex) or sparser than the trained edge, down to
    lg n = -7.5 (the mass extrapolation; ``extrapolate=False`` refuses it instead); a density between two trained levels
    raises, the emulator has curves at the trained levels only. ``pairs=(i, j)`` selects pairs of the requested samples.
    ``predict_from_tables(theta, tables, ...)`` takes the backbone tables ready-made (a :class:`.smallscale_model.Tables`
    or a mapping with rl, T, C, rlin, xlin; the bias anchor then comes from CAMB, as before the table emulator).
    ``return_var=True`` raises (no variance of xi); ``seed_debias`` is inert.
    """

    LABEL = "xi_hh_nbar_pt"
    coord_name = "r"

    def __init__(self, state: dict, *, gravity: str, meta: dict, grid: dict, smallscale_npz: bytes):
        super().__init__(state, gravity=gravity, meta=meta)
        self.grid = {k: np.asarray(grid[k]) for k in SRC.GRID_ARRAYS}
        self.smallscale_npz = bytes(smallscale_npz)
        self.smallscale_sha256 = hashlib.sha256(self.smallscale_npz).hexdigest()
        if not np.allclose(self.grid["lg_nbar"], self.lg_nbar, rtol=0, atol=1e-12):
            raise ValueError("the grid's levels differ from the bias emulator's")
        self._predictor_obj = None

    # ---- persistence: the predictor is rebuilt from the stored files
    def __getstate__(self):
        st = super().__getstate__()
        st["_predictor_obj"] = None
        return st

    def __setstate__(self, st):
        st.setdefault("_predictor_obj", None)
        super().__setstate__(st)

    def predictor(self) -> _Predictor:
        """ptbackbone's ``XiHH`` on the stored files (built once per loaded emulator)."""
        if getattr(self, "_predictor_obj", None) is None:
            if hashlib.sha256(self.smallscale_npz).hexdigest() != self.smallscale_sha256:
                raise RuntimeError("the stored small-scale emulator file does not match its recorded sha256")
            em = SE.load_emulator(io.BytesIO(self.smallscale_npz))
            self._predictor_obj = _Predictor(self.gravity, grid=SRC.grid_from_arrays(self.grid), emulator=em, bias_state=self.state,
                                             settings=ServedSettings(), label=f"haloemu {self.LABEL}/{self.gravity} "
                                             f"({P.FILES[self.gravity]}, sha256 {self.smallscale_sha256})")
        return self._predictor_obj

    # ---- grids
    @property
    def r(self):
        """The 40 shell centres 0.566 ... 118 Mpc/h (the arithmetic mean of the edges)."""
        return np.asarray(self.grid["r_mid"], dtype=np.float64)

    @property
    def r_edges(self):
        """The 41 edges of the density product's shells, 0.50 ... 120.5 Mpc/h."""
        return np.asarray(self.grid["edges"], dtype=np.float64)

    @property
    def coord(self):
        return self.r

    @property
    def pair_i(self):
        return np.asarray(self.grid["pair_i"], dtype=np.int64)

    @property
    def pair_j(self):
        return np.asarray(self.grid["pair_j"], dtype=np.int64)

    @property
    def pair_keys(self):
        return [(int(i), int(j)) for i, j in zip(self.pair_i, self.pair_j)]

    @staticmethod
    def _no_var(return_var):
        if return_var:
            raise NotImplementedError("xi_hh_nbar_pt serves no predictive variance of xi (return_var=True); the held-out error of b1E "
                                      "per level is in the dict (b1E_err_frac), the xi accuracy in validity['accuracy']")

    def runtime_tables(self, theta, *, threads=1) -> M.Tables:
        """The backbone tables at theta from the runtime pipeline (cached): ``runtime_threshold_tables`` with this gravity."""
        return runtime_threshold_tables(self._theta(theta), self.gravity, threads=threads)

    def predict_from_tables(self, theta, tables, *, r=None, lg_nbar=None, pairs=None, extrapolate=None, tables_source="given",
                            continuation=None):
        """The dict of ``predict`` from ready-made backbone tables (unbinned lattice T [5, 5, n], C [n] on rl, and the linear
        xi on rlin: a :class:`.smallscale_model.Tables` or a mapping with those names). The bias anchor's linear P(k) comes
        from CAMB (given tables keep the anchor they always had, as in ptbackbone)."""
        th = self._theta(theta)
        return self._compose(th, as_tables(tables), r=r, lg_nbar=lg_nbar, pairs=pairs, extrapolate=extrapolate, tables_source=tables_source,
                             continuation=continuation)

    def _continuation_table(self):
        """The redshift label of the table of the measured continuation this emulator uses (:mod:`.continuation_measured`):
        None, the z = 0.25 table. The emulators of the other trained redshifts give their own label."""
        return None

    def _measured_xi(self, th, tab, o, *, r, threads=1):
        """xi [n_pair, R] of ``o``, the predictor's ``predict_levels`` result at ``th`` for the same ``r`` and tables ``tab``,
        with the measured continuation in the rows of the pairs that have a sample beyond the trained edge. ptbackbone's xi of
        such a pair is the curve of the pair with that sample replaced by the trained edge, times the ratio of the linear
        biases (floored at -1): here the same curve times the measured ratio of this emulator's redshift
        (:func:`.continuation_measured.pair_ln_ratio`). The other rows are returned as they are."""
        xi, extrapolated = np.asarray(o["xi"], float), np.asarray(o["extrapolated"], bool)
        if not extrapolated.any():
            return xi
        lgn, clipped = np.asarray(o["lg_nbar"], float), np.asarray(o["clipped_level_lg_nbar"], float)
        pi, pj = np.asarray(o["pair_i"]), np.asarray(o["pair_j"])
        lgn_tr = self.lg_nbar
        base = self.predictor().predict(th, r=r, tables=tab, threads=threads)
        base_xi = np.asarray(base["xi"], float)
        if base_xi.shape[1] != xi.shape[1]:
            raise RuntimeError("the trained pairs came back on other separations than the requested samples")
        row = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(base["pair_i"], base["pair_j"]))}
        edge = np.array([int(np.argmin(np.abs(lgn_tr - x))) for x in clipped])
        rows = np.flatnonzero(extrapolated[pi] | extrapolated[pj])
        base_rows = np.array([row[(min(edge[pi[k]], edge[pj[k]]), max(edge[pi[k]], edge[pj[k]]))] for k in rows])
        ln_rho = CM.pair_ln_ratio("xi", lgn[pi[rows]], lgn[pj[rows]], np.asarray(o["r"], float), self._continuation_table())
        xi = xi.copy()
        with np.errstate(invalid="ignore", over="ignore"):
            xi[rows] = np.maximum(-1.0, base_xi[base_rows] * np.exp(ln_rho))
        return xi

    def _compose(self, th, tab, *, r, lg_nbar, pairs, extrapolate, tables_source, continuation=None):
        """The dict of ``predict``. ``tab``: the backbone tables, with the CAMB anchor; None: the tables and the anchor's
        linear P(k) from the table emulator in use (ptbackbone's ``XiHH`` with its default source builds both).
        ``continuation``: the rule for samples beyond the trained edge. None or "measured" (the default since 2026-12-08): the
        edge's curve times the ratio measured in the fiducial boxes, :mod:`.continuation_measured`. "rule": ptbackbone's rule,
        served until then (the edge's curve times the ratio of the linear biases)."""
        rule = CM.check(continuation)
        source = "tabemu" if tab is None else "camb"
        b_tr, a0, sig_tr, sig_a = self._bias_with_errors(th, source)                 # refuses a theta outside the design
        X = self.predictor()
        lgn_tr = self.lg_nbar
        if lg_nbar is None:
            o = X.predict(th, r=r, tables=tab)
            lgn, pi, pj = lgn_tr.copy(), np.array(o["pair_i"]), np.array(o["pair_j"])      # copies: see the return
            b1, sig = np.asarray(o["b1"], float), np.asarray(sig_tr, float)
            extrapolated, clipped, cuts, ext = np.zeros(lgn.size, bool), lgn.copy(), np.full(lgn.size, np.nan), None
        else:
            lgn = np.atleast_1d(np.asarray(lg_nbar, dtype=np.float64)).reshape(-1)
            if not np.all(np.isfinite(lgn)):
                raise ValueError("lg_nbar must be finite (log10 of the number density in (h/Mpc)^3)")
            new = lgn < float(lgn_tr.min()) - LEVEL_SNAP_DEX
            if new.any() and extrapolate is not None and not extrapolate:
                raise RangeError(f"lg n {lgn[new].tolist()} sparser than the sparsest trained level {lgn_tr.min():.3f} and "
                                 "extrapolate=False: leave extrapolate unset (or True) for the mass extrapolation")
            o = X.predict_levels(th, lgn, r=r, tables=tab)
            pi, pj = np.array(o["pair_i"]), np.array(o["pair_j"])
            b1, extrapolated, clipped = np.asarray(o["b1"], float), np.asarray(o["extrapolated"], bool), np.asarray(o["clipped_level_lg_nbar"], float)
            cuts = np.asarray(o["lgM_cut_abundance_matched"], float)
            c = np.array([int(np.argmin(np.abs(lgn_tr - x))) for x in clipped])
            sig = np.where(extrapolated, np.asarray(o["b1_sigma_frac"], float), np.asarray(sig_tr, float)[c])
            ext = dict(o["validity"])
        xi, ok = np.asarray(o["xi"], float), np.asarray(o["ok"], bool)
        n = lgn.size
        if rule == "measured" and np.any(extrapolated):
            xi = self._measured_xi(th, tab, o, r=r)
            ext = dict(ext, replaced_for_xi="continuation=\"measured\": the ratio of the linear biases described here is replaced by the "
                                            "measured ratio of validity[\"continuation\"]; b1E is still the continued bias")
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
        validity = self._validity(extrapolation=ext, tables=tables_source, r_kind="bin averages" if bins else "point values", anchor=source)
        validity["continuation"] = {"name": rule, **(CM.validity(self._continuation_table()) if rule == "measured" and np.any(extrapolated) else {})}
        validity["pairs"] = {"n_pairs": int(pi.size), "n_not_ok": int((~ok).sum()),
                             "convention": "pair_i, pair_j index lg_nbar; all i <= j by default, j the sparser member"}
        # r, r_edges, pair_i and pair_j are COPIES: ptbackbone's predictor returns its own grid arrays, and a caller who
        # changed them in place (res["r"] /= h) would change every later prediction of the process (review of
        # 2026-11-12, finding M1)
        return {"r": np.array(o["r"], float), "r_edges": np.array(o["edges"], float) if bins else None, "kind": o["kind"],
                "xi": xi, "xi_hh": cube, "ok": ok, "pair_i": pi, "pair_j": pj, "pair_keys": [(int(i), int(j)) for i, j in zip(pi, pj)],
                "lg_nbar": lgn, "levels": self._match_levels(lgn), "b1E": b1, "b1E_err_frac": sig, "alpha0": float(o["alpha0"]),
                "continuation": rule,
                "alpha0_err": float(sig_a), "extrapolated": extrapolated, "clipped_level_lg_nbar": clipped, "lg_mass_cut": cuts,
                "validity": validity, "theta": th, "theta_keys": tuple(self.theta_keys), "gravity": self.gravity,
                "redshift": float(self.redshift), "route": "pt_threshold", "growth": validity["route_selection"]["growth"],
                "r_convention": ("bin (r^2-weighted bin averages on the density product's 40 shells; r = the arithmetic mean of the edges)"
                                 if bins else "point (below 2.03 Mpc/h interpolated in ln r between the bin values; above 50.5 Mpc/h the PT backbone)")}

    def predict(self, theta, *, r=None, lg_nbar=None, pairs=None, extrapolate=None, return_var=False, seed_debias=None, threads=1,
                tables="emulated", continuation=None):
        """The xi_hh dict at ONE cosmology. ``tables="emulated"`` (the default since 2026-11-19, as in ptbackbone): the
        backbone tables and the linear P(k) of the bias anchor from the released table emulator ``tabemu_pt`` (about 0.4 s at
        a new theta; inside its design box, which is the training design). ``tables="runtime"`` (``"exact"`` is the same): the
        run-time path, the only one until 2026-11-19 and unchanged (CAMB, velocileptors, the lattice correction; the f(R)
        growth for fRn1; 30-55 s at a new theta, then cached; ``threads`` for velocileptors). ``seed_debias`` is inert;
        ``return_var`` is not served. ``continuation``: the rule for samples beyond the trained edge. None or "measured"
        (the default since 2026-12-08): the edge's curve times the ratio measured in the fiducial boxes
        (:mod:`.continuation_measured`: its tested range and its limits, among them xi of a pair of TWO continued samples 10-17
        per cent low). "rule": the continuation served until then, bit for bit (the edge's curve times the ratio of the linear
        biases; 18-30 per cent high at 3-20 Mpc/h for haloes above 10^15)."""
        self._no_var(return_var)
        th = self._theta(theta)
        if TE.table_source(tables) == "emulated":
            self._anchor_source(th, tables)                                  # the range check, then the table emulator in use
            return self._compose(th, None, r=r, lg_nbar=lg_nbar, pairs=pairs, extrapolate=extrapolate, tables_source="emulated",
                                 continuation=continuation)
        TB.predict_bias(self.state, th, check_range="raise")                 # refuse a theta outside the design before the tables
        tab = self.runtime_tables(th, threads=threads)
        return self.predict_from_tables(th, tab, r=r, lg_nbar=lg_nbar, pairs=pairs, extrapolate=extrapolate, tables_source="runtime",
                                        continuation=continuation)


__all__ = ["BNbarPTEmulator", "XiHHNbarPTEmulator", "ServedSettings", "runtime_threshold_tables", "set_anchor_from_linear_pk",
           "as_tables", "clear_threshold_cache", "EXTRAP_RULE", "EXTRAPOLATION", "ACCURACY", "SEED_CORRECTION", "VERSIONS",
           "LGN_EXTRAP_MIN", "LGN_EXTRAP_VALIDATED", "R_EXTRAP_VALIDATED", "THETA_KEYS", "GRAVITIES", "REDSHIFT", "LEVEL_SNAP_DEX",
           "PTBACKBONE_COMMIT", "RangeError"]
