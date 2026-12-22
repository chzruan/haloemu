"""The released table emulator ``tabemu_pt`` (LCDM and fRn1, z = 0.25): ptbackbone's emulator of the theory inputs of the
density-threshold PT emulators (USER 2026-11-19: "transplant the table emulator into haloemu").

The table emulators of the other redshifts (since 2026-12-19: ``tabemu_pt_low_s8``, ``tabemu_pt_node``) are in
:mod:`.tabemu_redshift`; they build on the class below and do not use the z = 0.25 interface this module puts in use.

Written for haloemu: the thin layer between haloemu's suite of released emulators and the copied ptbackbone code
(:mod:`.tabemu_emulator`, :mod:`.tabemu_blocks`, :mod:`.tabemu_api`, :mod:`.tabemu_exact`). The algorithm is ptbackbone's; this
module stores the bytes of ptbackbone's trained file inside haloemu's emulator object, builds ptbackbone's ``Emulator`` from
them, puts it in use for the copied api (:func:`PTTableEmulator.activate`) and gives the other pt emulators one call to reach
it (:func:`released`).

What it serves
--------------
The inputs that ``b_nbar_pt``, ``xi_hh_nbar_pt`` and ``vel_nbar_pt_<moment>`` take from linear theory and one-loop Lagrangian
perturbation theory at a cosmology, in milliseconds instead of the 40-70 s of the run-time path (CAMB, velocileptors, the
lattice correction, the Hu-Sawicki growth and the f(k) pieces):

- ``lin_pk`` on ``lin_k``: the z = 0 LCDM linear P(k) of theta[:4] (the spectrum of the bias anchor);
- ``T_Xi00``, ``T_Xi10``, ``T_Xi20``, ``T_Xi02`` [5, 5, n] and the counterterm tables ``CT_*`` on ``r_lat``: the lattice LPT tables;
- ``lin_xi``, ``lin_xibar``, ``lin_psi_r``, ``lin_psi_perp`` on ``r_lin`` and ``sigma_u2``: the linear pieces;
- fRn1 only: the f(k) linear pieces ``fk_*_v`` (route F1ir), the Gaussian increments ``dTza_*`` (route F1za) and the LCDM twin's
  linear pieces ``twin_*``;
- the growth scalars ``D_ratio``, ``f``, ``aH``, ``u`` (computed, not emulated).

Each emulated curve is a principal-component expansion of a transformed variable with one Gaussian process per weight (1217
for LCDM, 1569 more for fRn1, which is the LCDM emulator at theta[:4] plus an emulator of the difference). The tables cover
r = 0.5-300 Mpc/h, the range the pt emulators read. Valid inside the design box, which is the training range of the bias
emulators: Omega_m 0.15-0.4453, h 0.5964-0.7953, n_s 0.94-0.9892, S_8 0.65-0.9453 and, for fRn1, logf_R0 -7 to -4.0469; a
theta outside it raises ``ValueError``. The fRn1 file carries its own copy of the LCDM emulator (``base_artifact``); it must
be the released LCDM entry (checked when the fRn1 emulator is put in use, and by ``Registry.check()``).

``predict(theta)`` returns the emulated curves as one flat vector per cosmology (``columns`` names the slices); ``inputs(theta)``
returns ptbackbone's theory-inputs dict, which is what the pt emulators read. Accuracy in the final quantities (ptbackbone
reports/TABEMU_20261118.md part B, held-out design points): the entry's ``accuracy`` block.
"""
from __future__ import annotations

import hashlib
import io
import threading

import numpy as np

from haloemu.core.artifact import ArtifactIO
from haloemu.core.theta import as_matrix, as_vector

from . import tabemu_api as API
from . import tabemu_emulator as E
from . import thrbias as TB

LABEL = "tabemu_pt"
REDSHIFT = 0.25
GRAVITIES = ("LCDM", "fRn1")
THETA_KEYS = {g: tuple(k) for g, k in TB.THETA_KEYS.items()}
#: ptbackbone's state the table emulator's code was copied from, and its file format
PTBACKBONE_COMMIT = "2472e67"
FORMAT = E.FORMAT
#: the sources of the theory inputs a pt emulator's ``predict`` takes with ``tables=``: the table emulator (default) or the
#: run-time path (CAMB, velocileptors, the f(k) pieces); ptbackbone's word for the second, "exact", is accepted
TABLE_SOURCES = ("emulated", "runtime")
_ALIASES = {"exact": "runtime"}
#: the range of r the emulated tables cover [Mpc/h]
R_RANGE = (float(E.R_MIN), float(E.R_MAX))
_BUILD_LOCK = threading.RLock()          # building ptbackbone's Emulator from the bytes (never taken while holding the api's lock)
_REGISTRY_LOCK = threading.Lock()
_DEFAULT_REGISTRY = None


def table_source(tables) -> str:
    """``"emulated"`` or ``"runtime"`` from the value of a ``tables=`` keyword (``"exact"`` is read as ``"runtime"``)."""
    src = _ALIASES.get(tables, tables)
    if not isinstance(src, str) or src not in TABLE_SOURCES:
        raise ValueError(f"tables must be 'emulated' (the table emulator tabemu_pt, the default) or 'runtime' (CAMB, velocileptors; "
                         f"'exact' is the same), got {tables!r}; ready-made tables go to predict_from_tables")
    return src


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _EmbeddedCopy:
    """The LCDM emulator inside an fRn1 file, with the ``predict`` of the released LCDM entry: what ``Registry.check()``
    compares with that entry (``haloemu.registry.embedded_base_problems``)."""

    gravity = "LCDM"
    theta_keys = THETA_KEYS["LCDM"]

    def __init__(self, emulator):
        self.em = emulator
        self.x_mean = 0.5 * (np.asarray(emulator.lo, float) + np.asarray(emulator.hi, float))

    def predict(self, theta, *, return_var=False, seed_debias=None):
        return _flat(self.em, theta, self.theta_keys, return_var)


def _flat(em, theta, theta_keys, return_var):
    if return_var:
        raise NotImplementedError("the table emulator serves no predictive variance (return_var=True); its accuracy in the final "
                                  "quantities is in the entry's accuracy block")
    X = as_matrix(theta, theta_keys)
    out = []
    for th in X:
        cv = em.curves(th)
        out.append(np.concatenate([np.atleast_1d(np.asarray(cv[b["name"]], dtype=np.float64)) for b in em.blocks]))
    return np.array(out)


class PTTableEmulator(ArtifactIO):
    """``tabemu_pt``: ptbackbone's table emulator of one gravity (module text). The object holds the bytes of ptbackbone's
    file ``tabemu_<gravity>.npz`` and their sha256; ptbackbone's ``Emulator`` is built from them at first use.

    ``predict(theta)`` -> [m, n_columns], the emulated curves of m cosmologies in block order (``columns``: block -> slice;
    a table entry ``T_Xi00:01`` is one curve on ``r_lat``, ``T_Xi00:00`` is stored as T - 1); ``inputs(theta)`` -> ptbackbone's
    theory-inputs dict at ONE cosmology (the keys of the module text; arrays are copies); ``curves(theta)`` -> {block: curve}.
    ``return_var=True`` raises; ``seed_debias`` is accepted and inert (nothing here is measured from simulations)."""

    LABEL = LABEL
    redshift = REDSHIFT
    coord_name = "column"

    def __init__(self, npz: bytes, *, gravity: str, meta: dict):
        if gravity not in GRAVITIES:
            raise ValueError(f"gravity must be one of {GRAVITIES}, got {gravity!r}")
        self.gravity = str(gravity)
        self.meta = dict(meta)
        self.theta_keys = THETA_KEYS[self.gravity]
        self.npz = bytes(npz)
        self.npz_sha256 = _sha256(self.npz)
        self._em = None
        self._registry = None
        em = self.emulator()
        if em.gravity != self.gravity or np.size(em.lo) != len(self.theta_keys):
            raise ValueError(f"the file is the table emulator of {em.gravity} with {np.size(em.lo)} parameters, not of {self.gravity}")
        if (em.lcdm is not None) != (self.gravity == "fRn1"):
            raise ValueError(f"{self.gravity}: the file {'has no' if em.lcdm is None else 'has an unexpected'} LCDM emulator inside")
        self.x_mean = 0.5 * (np.asarray(em.lo, float) + np.asarray(em.hi, float))      # the centre of the design box

    # ---- persistence: ptbackbone's Emulator is rebuilt from the stored bytes; the registry handle is not stored
    def __getstate__(self):
        st = dict(self.__dict__)
        st["_em"] = None
        st["_registry"] = None
        return st

    def __setstate__(self, st):
        st.setdefault("_em", None)
        st.setdefault("_registry", None)
        self.__dict__.update(st)

    def bind_registry(self, registry):
        """Called by ``Registry.load``: the registry the fRn1 emulator reads the released LCDM entry from."""
        self._registry = registry

    def emulator(self):
        """ptbackbone's ``Emulator`` of the stored file (built once; the object already in use for the same file is taken
        instead, so that several registries share one)."""
        em = getattr(self, "_em", None)
        if em is not None:
            return em
        with _BUILD_LOCK:
            if getattr(self, "_em", None) is None:
                if _sha256(self.npz) != self.npz_sha256:
                    raise RuntimeError("the stored table emulator file does not match its recorded sha256")
                cur = API._EMULATORS.get(self.gravity)
                if cur is not None and getattr(cur, "haloemu_sha256", None) == self.npz_sha256:
                    em = cur
                else:
                    em = E.load(io.BytesIO(self.npz))
                    em.path = f"haloemu {self.LABEL}/{self.gravity} (sha256 {self.npz_sha256})"
                    em.haloemu_sha256 = self.npz_sha256
                self._em = em
        return self._em

    # ---- the LCDM emulator inside an fRn1 file
    @property
    def base_artifact(self):
        """fRn1: the LCDM emulator the file carries, as an object with the released LCDM entry's ``predict`` (``Registry.check()``
        compares the two); None for LCDM."""
        em = self.emulator()
        return None if em.lcdm is None else _EmbeddedCopy(em.lcdm)

    @property
    def lcdm_sha256(self):
        """fRn1: the sha256 of the LCDM file the copy inside was made from (recorded by ptbackbone in the file); None for LCDM."""
        return self.emulator().meta.get("lcdm_sha256") if self.gravity == "fRn1" else None

    def _lcdm_entry(self):
        return _registry_of(self).load(self.LABEL, "LCDM", self.redshift)

    def check_lcdm_copy(self, lcdm=None):
        """fRn1: raise ValueError unless the LCDM emulator inside this file is the released LCDM entry (``lcdm``, default the
        registry's): the fRn1 tables take the copy, the bias anchor of an fRn1 cosmology may take the LCDM entry (ptbackbone's
        check, ``ptbb.tabemu.api._check_lcdm_copy``, on the released entries)."""
        if self.gravity != "fRn1":
            return
        lcdm = self._lcdm_entry() if lcdm is None else lcdm
        want, have = self.lcdm_sha256, getattr(lcdm, "npz_sha256", None)
        if want is None or have != want:
            raise ValueError(f"the fRn1 table emulator (sha256 {self.npz_sha256[:12]}) carries the LCDM emulator {want}, but the released "
                             f"{self.LABEL}/LCDM is {have}: the fRn1 tables and the fRn1 bias anchor would come from different emulators")

    def lcdm_copy_differences(self, lcdm=None) -> list:
        """fRn1: the arrays of the LCDM emulator inside this file that are not byte for byte those of the released LCDM entry's
        file (an empty list: the copy is the file; the release script and the tests check it)."""
        if self.gravity != "fRn1":
            return []
        lcdm = self._lcdm_entry() if lcdm is None else lcdm
        bad = []
        with np.load(io.BytesIO(self.npz), allow_pickle=False) as mine, np.load(io.BytesIO(lcdm.npz), allow_pickle=False) as base:
            inside = {k[2:] for k in mine.files if k.startswith("L:")}
            if inside != set(base.files):
                bad.append(f"array names differ: {sorted(inside ^ set(base.files))}")
            for k in sorted(inside & set(base.files)):
                a, b = mine["L:" + k], base[k]
                if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                    bad.append(k)
        return bad

    # ---- in use
    def activate(self):
        """Make this file the table emulator of its gravity for the copied api (``tabemu_api``: the theory inputs, the tables,
        the bias anchor's linear P(k)), and return ptbackbone's ``Emulator``. Nothing happens when the same file is in use
        already. Another file replaces the one in use and clears the api's caches and the bias anchors made from the old one (as
        ptbackbone's ``set_emulator``); a new LCDM file also takes the fRn1 emulator out of use, so that its LCDM copy is checked
        again. For fRn1 the released LCDM entry is put in use first and the copy inside this file is checked against it."""
        em = self.emulator()
        lcdm = None
        if self.gravity == "fRn1":                    # loaded and built before the api's lock is taken
            lcdm = self._lcdm_entry()
            lcdm.emulator()
        with API._LOCK:
            if lcdm is not None:
                lcdm.activate()
                self.check_lcdm_copy(lcdm)
            cur = API._EMULATORS.get(self.gravity)
            if cur is None or getattr(cur, "haloemu_sha256", None) != self.npz_sha256:
                API._EMULATORS[self.gravity] = em
                if self.gravity == "LCDM":
                    API._EMULATORS.pop("fRn1", None)
                API.clear_cache()
            return API._EMULATORS[self.gravity]

    # ---- grids and layout
    @property
    def theta_lo(self):
        return np.array(self.emulator().lo, dtype=np.float64)

    @property
    def theta_hi(self):
        return np.array(self.emulator().hi, dtype=np.float64)

    @property
    def r_range(self):
        """The range of r the emulated tables cover [Mpc/h]."""
        return R_RANGE

    @property
    def blocks(self):
        """The names of the emulated blocks, in the order of ``predict``'s columns."""
        return [b["name"] for b in self.emulator().blocks]

    @property
    def columns(self):
        """{block: slice} into ``predict``'s columns."""
        out, a = {}, 0
        for b in self.emulator().blocks:
            n = int(np.asarray(b["V"]).shape[1])
            out[b["name"]] = slice(a, a + n)
            a += n
        return out

    @property
    def coord(self):
        return np.arange(sum(int(np.asarray(b["V"]).shape[1]) for b in self.emulator().blocks))

    @property
    def n_gps(self):
        """The number of Gaussian processes of this file's own emulator (the LCDM emulator inside an fRn1 file not counted)."""
        return int(np.asarray(self.emulator().ils2).shape[0])

    @property
    def version(self):
        return str(self.meta.get("version") or FORMAT)

    def record(self) -> dict:
        """What a pt emulator writes into ``validity`` about the table emulator it read."""
        return {"label": self.LABEL, "gravity": self.gravity, "sha256": self.npz_sha256, "format": FORMAT,
                "r_range_Mpc_h": list(R_RANGE), "design_box": {"lo": self.theta_lo.tolist(), "hi": self.theta_hi.tolist(),
                                                               "keys": list(self.theta_keys)}}

    # ---- predictions
    def predict(self, theta, *, return_var=False, seed_debias=None):
        """The emulated curves [m, n_columns] of m cosmologies (one row for one cosmology), in block order."""
        return _flat(self.emulator(), theta, self.theta_keys, return_var)

    def curves(self, theta) -> dict:
        """{block: curve} at ONE cosmology (ptbackbone's ``Emulator.curves``; offsets subtracted: ``T_Xi00:00`` is T - 1)."""
        return self.emulator().curves(as_vector(theta, self.theta_keys))

    def inputs(self, theta) -> dict:
        """ptbackbone's theory-inputs dict at ONE cosmology (``ptbb.tabemu.api.inputs(theta, gravity)``; the module text lists
        the keys). The arrays are copies: the pt emulators share the original through the api's cache."""
        th = as_vector(theta, self.theta_keys)
        self.activate()
        inp = API.inputs(th, self.gravity, "emulated")
        return {k: (np.array(v) if isinstance(v, np.ndarray) else v) for k, v in inp.items()}

    def predict_cov(self, theta, *, seed_debias=None):
        raise NotImplementedError("the table emulator serves no covariance")


def _registry_of(obj):
    """The registry an emulator was loaded through, or haloemu's default registry for one unpickled by hand."""
    reg = getattr(obj, "_registry", None)
    if reg is not None:
        return reg
    global _DEFAULT_REGISTRY
    with _REGISTRY_LOCK:
        if _DEFAULT_REGISTRY is None:
            from haloemu.registry import Registry
            _DEFAULT_REGISTRY = Registry()
        return _DEFAULT_REGISTRY


def released(consumer, gravity: str, redshift: float = REDSHIFT) -> PTTableEmulator:
    """The released table emulator of ``gravity``, put in use (:meth:`PTTableEmulator.activate`), for a pt emulator
    ``consumer``: read from the registry the consumer was loaded through (the default registry for an emulator unpickled by
    hand). Raises FileNotFoundError where ``tabemu_pt`` is not released; ``tables="runtime"`` needs no table emulator."""
    reg = _registry_of(consumer)
    try:
        art = reg.load(LABEL, gravity, redshift)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{exc}; the table emulator {LABEL}/{gravity} is the default source of the theory inputs: pass "
                                "tables='runtime' for the run-time path (CAMB, velocileptors)") from exc
    art.activate()
    return art


def clear_tabemu_cache():
    """Forget the api's cached theory inputs and tables and the bias anchors made from the table emulator's P(k)."""
    API.clear_cache()


__all__ = ["PTTableEmulator", "released", "table_source", "clear_tabemu_cache", "LABEL", "REDSHIFT", "GRAVITIES", "THETA_KEYS",
           "TABLE_SOURCES", "R_RANGE", "FORMAT", "PTBACKBONE_COMMIT"]
