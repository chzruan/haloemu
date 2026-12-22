"""The table emulators behind the density-threshold emulators at the redshifts 0.50, 0.75 and 1.00 (released 2026-12-19): the
second LCDM table emulator ``tabemu_pt_low_s8`` (z = 0.25, low amplitude) and the f(R) table emulators ``tabemu_pt_node`` (one per
redshift label).

Written for haloemu: the thin layer between the suite of released emulators and the copied ptbackbone code
(:mod:`.tabemu_zlcdm`, :mod:`.tabemu_emulator`). The algorithm is ptbackbone's; this module stores the bytes of ptbackbone's files
in haloemu's emulator objects (the classes of :mod:`.tabemu`, with what differs), puts the released files in use for the copied
code and gives the threshold emulators one call to reach them (:func:`in_use`).

How the theory inputs of another redshift are made (ptbackbone ``ptbb/tabemu/zlcdm.py`` and its PROGRESS.md, 2026-12-18/19)
-------------------------------------------------------------------------------------------------------------------------
LCDM: no new emulator per redshift. In LCDM the linear growth does not depend on scale, so the linear spectrum at redshift z of a
cosmology (Omega_m, h, n_s, S_8) is the spectrum at z0 = 0.25384 of the cosmology with S_8' = S_8 D(z) / D(z0) and the same other
parameters. Everything built from the linear P(k, z) alone is then the same function (the xi tables and their counterterm, the
linear xi); the velocity tables are rescaled by aH f. So the z = 0.25 table emulator answers at the rescaled amplitude. Two cover
S_8': ``tabemu_pt/LCDM`` (S_8' 0.65-0.945, released 2026-11-19) and ``tabemu_pt_low_s8/LCDM`` (S_8' 0.45-0.65, new: 400 design
points); the first whose range holds S_8' is used. At z = 1 the corner Omega_m above about 0.31 with S_8 within 0.02 of the lower
edge 0.65 has S_8' below 0.45 and is refused (``tables="runtime"`` works there).

f(R): the growth depends on scale and redshift, so there is one table emulator per redshift (``tabemu_pt_node/fRn1`` at the
labels 0.50, 0.75, 1.00; 412, 412 and 396 design points). Each is an emulator of the difference from the LCDM part, and the LCDM
part is the rescaled LCDM pair above, not a copy inside the file: the file records one sha256 of the two LCDM files it was fitted
against, checked here against the two released entries whenever the emulator is built or used.

Design points left out of the f(R) fits (4, 4 and 20 training points; ptbackbone's ``design/left_out_fRn1.json``, copied under
``source/``): points that ptbackbone's exact calculation refused, or whose S_8' fell below the low emulator's range; all lie outside
the limits within which accuracy is quoted (Omega_m 0.22-0.37, h 0.65-0.75, n_s 0.95-0.985, S_8 0.70-0.90, log10|f_R0| < -4.8).
"""
from __future__ import annotations

import hashlib
import io

import numpy as np

from haloemu.core.theta import as_vector

from . import redshifts as RZ
from . import tabemu as TE
from . import tabemu_emulator as E
from . import tabemu_zlcdm as ZL
from .tabemu import PTTableEmulator, _registry_of, _sha256

#: the labels of the new entries
LOW_S8_LABEL = "tabemu_pt_low_s8"
NODE_LABEL = "tabemu_pt_node"
#: the redshift labels with emulators of their own, besides 0.25 (from the one redshift table, :mod:`.redshifts`)
LABELS = tuple(k for k in RZ.REDSHIFTS if k != 0.25)
#: ptbackbone's folder name of each LCDM table emulator (the keys and the order of ``tabemu_zlcdm.FOLDERS``) -> the released label
LCDM_PAIR = {"tabemu": TE.LABEL, "tabemu_lowS8": LOW_S8_LABEL}
assert tuple(LCDM_PAIR) == tuple(ZL.FOLDERS), "the LCDM table emulators are not in ptbackbone's order"
#: ptbackbone's state the code was copied from
PTBACKBONE_COMMIT = "2f4448a"


class LCDMAtRedshift(ZL.LCDMAtRedshift):
    """ptbackbone's ``LCDMAtRedshift`` (the LCDM part of an f(R) table emulator of another redshift) with one method replaced:
    ``sha256`` is ptbackbone's expression, the sha256 of the two LCDM files' sha256 joined in the order of ``FOLDERS``, taken from
    the released entries in use instead of the files in ptbackbone's data root (the same bytes, so the same value)."""

    def sha256(self) -> str:
        return pair_sha256(ZL._emulators().values())


def pair_sha256(emulators) -> str:
    """One identity of the LCDM table emulators in use: ptbackbone's ``LCDMAtRedshift.sha256`` on the released files."""
    return hashlib.sha256("".join(e.haloemu_sha256 for e in emulators).encode()).hexdigest()


def lcdm_pair(consumer) -> tuple:
    """The two released LCDM table emulators (``tabemu_pt/LCDM``, ``tabemu_pt_low_s8/LCDM``, both z = 0.25), put in use for the
    copied :mod:`.tabemu_zlcdm` (its ``_EM``, in ptbackbone's order): read from the registry ``consumer`` was loaded through. The
    files already in use are kept when they are the same files; other files replace them. Raises FileNotFoundError where one of the
    two is not released."""
    reg = _registry_of(consumer)
    arts = []
    for label in LCDM_PAIR.values():
        try:
            arts.append(reg.load(label, "LCDM", 0.25))
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"{exc}; the fast theory tables of the redshifts {LABELS} need the two LCDM table emulators "
                                    f"{tuple(LCDM_PAIR.values())}: pass tables='runtime' for the run-time path (CAMB, velocileptors)") from exc
    ems = [a.emulator() for a in arts]                    # built before the lock of the copied module is taken
    with ZL._LOCK:
        cur = [getattr(ZL._EM.get(f), "haloemu_sha256", None) for f in LCDM_PAIR]
        if cur != [e.haloemu_sha256 for e in ems] or list(ZL._EM) != list(LCDM_PAIR):
            ZL._EM.clear()
            for f, e in zip(LCDM_PAIR, ems):
                ZL._EM[f] = e
    return tuple(arts)


def in_use(consumer, gravity: str, label: float):
    """The released table emulators that a threshold emulator of ``gravity`` at the redshift ``label`` reads, put in use. LCDM:
    the tuple of the two LCDM entries (:func:`lcdm_pair`). fRn1: the f(R) table emulator of that redshift
    (:class:`PTTableEmulatorNode`), built on the LCDM pair in use and checked against it."""
    pair = lcdm_pair(consumer)
    if gravity == "LCDM":
        return pair
    reg = _registry_of(consumer)
    try:
        art = reg.load(NODE_LABEL, gravity, float(label))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{exc}; the f(R) table emulator of the redshift label {label} is the default source of the theory "
                                "inputs there: pass tables='runtime' for the run-time path (CAMB, velocileptors)") from exc
    art.activate()
    return art


class PTTableEmulatorLowS8(PTTableEmulator):
    """``tabemu_pt_low_s8``: ptbackbone's second LCDM table emulator of z = 0.25384, for the amplitudes S_8 = 0.45-0.65 below the
    range of ``tabemu_pt`` (ptbackbone ``<data_root>/tabemu_lowS8/emulator/tabemu_LCDM.npz``; 400 design points, 1223 Gaussian
    processes). It exists for the other redshifts: the LCDM theory inputs at redshift z are those of z = 0.25 at
    S_8 D(z) / D(0.254) (module text), which falls below 0.65 for part of the training range. Not read by any z = 0.25 emulator.

    ``predict(theta)``, ``curves(theta)``, ``inputs(theta)``: as ``tabemu_pt`` (theta = Omega_m, h, n_s, S_8 inside this file's
    design box, S_8 0.45-0.65; the result is at z = 0.25384). ``lcdm_inputs(theta, z)``: ptbackbone's
    ``ptbb.tabemu.zlcdm.lcdm_inputs``, the LCDM theory inputs of a cosmology of the usual range at redshift ``z``, from whichever of
    the two LCDM table emulators holds the rescaled amplitude."""

    LABEL = LOW_S8_LABEL
    redshift = 0.25

    def __init__(self, npz: bytes, *, gravity: str = "LCDM", meta: dict):
        if gravity != "LCDM":
            raise ValueError(f"{LOW_S8_LABEL} is an LCDM table emulator, got gravity {gravity!r}")
        super().__init__(npz, gravity=gravity, meta=meta)

    def activate(self):
        """Put the two released LCDM table emulators in use for the copied :mod:`.tabemu_zlcdm`; returns ptbackbone's
        ``Emulator`` of this file. (The z = 0.25 interface of ``tabemu_pt`` is not touched.)"""
        lcdm_pair(self)
        return self.emulator()

    def inputs(self, theta) -> dict:
        th = as_vector(theta, self.theta_keys)
        inp = self.emulator().inputs(th)
        return {k: (np.array(v) if isinstance(v, np.ndarray) else v) for k, v in inp.items()}

    def lcdm_inputs(self, theta, z: float) -> dict:
        """ptbackbone's ``lcdm_inputs(theta, z)`` on the released LCDM pair (arrays copied): the LCDM theory inputs at redshift z.
        Raises ValueError when S_8 D(z) / D(0.254) is outside both table emulators."""
        lcdm_pair(self)
        inp = ZL.lcdm_inputs(as_vector(theta, self.theta_keys), float(z))
        return {k: (np.array(v) if isinstance(v, np.ndarray) else v) for k, v in inp.items()}


class PTTableEmulatorNode(PTTableEmulator):
    """``tabemu_pt_node``: ptbackbone's f(R) table emulator of one of the redshifts 0.5054, 0.7482, 0.9990 (labels 0.50, 0.75,
    1.00; ``<data_root>/tabemu_z<label>/emulator/tabemu_fRn1.npz``). An ingredient of ``b_nbar_pt`` and ``xi_hh_nbar_pt`` at
    those redshifts; use those labels for predictions.

    It differs from ``tabemu_pt/fRn1`` in one thing: the file holds no copy of an LCDM emulator. Its LCDM part is the rescaled
    LCDM pair (``tabemu_pt/LCDM`` and ``tabemu_pt_low_s8/LCDM``; module text), which must be the two files it was fitted against:
    the file records one sha256 of both (``lcdm_sha256``), compared with the released entries when the emulator is built and at
    every call of :meth:`emulator`. ``base_artifact`` is None (nothing is embedded); the entry pins both LCDM entries instead.

    ``predict(theta)``, ``curves(theta)``, ``inputs(theta)``: as ``tabemu_pt`` (theta = Omega_m, h, n_s, S_8, logf_R0); the inputs
    are at the exact redshift ``z_exact``. A cosmology whose rescaled amplitude is outside the LCDM pair raises ValueError."""

    LABEL = NODE_LABEL

    def __init__(self, npz: bytes, *, gravity: str = "fRn1", meta: dict, label: float, registry=None):
        if gravity != "fRn1":
            raise ValueError(f"{NODE_LABEL} holds f(R) table emulators (LCDM needs none per redshift), got gravity {gravity!r}")
        label = round(float(label), 2)
        if label not in LABELS:
            raise ValueError(f"redshift label {label}: one of {LABELS}")
        self.label = label
        self.redshift = label                       # the label, as the registry addresses the entry
        self.z_exact = float(RZ.REDSHIFTS[label]["z"])
        self.gravity = str(gravity)
        self.meta = dict(meta)
        self.theta_keys = TE.THETA_KEYS[self.gravity]
        self.npz = bytes(npz)
        self.npz_sha256 = _sha256(self.npz)
        self._em = None
        self._registry = registry                   # the registry that holds the LCDM pair (None: haloemu's default registry)
        em = self.emulator()
        if em.gravity != self.gravity or np.size(em.lo) != len(self.theta_keys):
            raise ValueError(f"the file is the table emulator of {em.gravity} with {np.size(em.lo)} parameters, not of {self.gravity}")
        if em.meta.get("z") is None or abs(float(em.meta["z"]) - self.z_exact) > 1e-9:
            raise ValueError(f"the file is the table emulator of z = {em.meta.get('z')}, not of the label {label} (z = {self.z_exact})")
        self.x_mean = 0.5 * (np.asarray(em.lo, float) + np.asarray(em.hi, float))

    def emulator(self):
        """ptbackbone's ``Emulator`` of the stored file, with the released LCDM pair in use and checked: ptbackbone's ``load``
        attaches the LCDM part and compares the pair's sha256 with the one the file records; the comparison is repeated at every
        call, so that another LCDM file in use is noticed."""
        lcdm_pair(self)
        em = getattr(self, "_em", None)
        if em is None:
            with TE._BUILD_LOCK:
                if getattr(self, "_em", None) is None:
                    if _sha256(self.npz) != self.npz_sha256:
                        raise RuntimeError("the stored table emulator file does not match its recorded sha256")
                    try:
                        em = E.load(io.BytesIO(self.npz))
                    except AssertionError as exc:
                        raise ValueError(f"{self.LABEL}/{self.gravity} at {self.label}: {exc} (the released LCDM pair has "
                                         f"{pair_sha256(ZL._emulators().values())})") from exc
                    em.path = f"haloemu {self.LABEL}/{self.gravity}/z{self.label:.2f} (sha256 {self.npz_sha256})"
                    em.haloemu_sha256 = self.npz_sha256
                    self._em = em
            em = self._em
        self.check_lcdm_pair(em)
        return em

    def check_lcdm_pair(self, em=None):
        """Raise ValueError unless the two LCDM table emulators in use are those this f(R) emulator was fitted against."""
        em = self._em if em is None else em
        want, have = em.meta.get("lcdm_sha256"), pair_sha256(ZL._emulators().values())
        if want is None or have != want:
            raise ValueError(f"{self.LABEL}/{self.gravity} at {self.label} was fitted against the LCDM table emulators {want}, the "
                             f"released pair {tuple(LCDM_PAIR.values())} is {have}: its LCDM part would come from other emulators")

    # ---- nothing is embedded: the LCDM part is the released pair
    @property
    def base_artifact(self):
        return None

    @property
    def lcdm_sha256(self):
        """The one sha256 of the two LCDM files this emulator was fitted against (ptbackbone's record in the file)."""
        return self.emulator().meta.get("lcdm_sha256")

    def check_lcdm_copy(self, lcdm=None):
        self.emulator()

    def lcdm_copy_differences(self, lcdm=None) -> list:
        return []

    def activate(self):
        """Put the LCDM pair in use and return ptbackbone's ``Emulator`` of this file (it is given to the threshold emulators'
        predictor directly; the z = 0.25 interface of ``tabemu_pt`` is not touched)."""
        return self.emulator()

    def record(self) -> dict:
        rec = super().record()
        rec.update({"redshift_label": self.label, "z_exact": self.z_exact, "lcdm_pair_sha256": self.lcdm_sha256,
                    "lcdm_part": f"the released LCDM table emulators {tuple(LCDM_PAIR.values())} at S_8 D(z) / D(0.254)"})
        return rec

    def inputs(self, theta) -> dict:
        th = as_vector(theta, self.theta_keys)
        inp = self.emulator().inputs(th)
        return {k: (np.array(v) if isinstance(v, np.ndarray) else v) for k, v in inp.items()}


def lcdm_record(pair, theta, z: float) -> dict:
    """What a threshold emulator writes into ``validity`` about the LCDM table emulators it read at redshift z."""
    t2 = ZL.rescaled_theta(theta, z)
    return {"labels": list(LCDM_PAIR.values()), "sha256": [a.npz_sha256 for a in pair], "pair_sha256": pair_sha256(ZL._emulators().values()),
            "z_of_the_emulators": float(ZL.Z0), "S_8_rescaled": float(t2[3]),
            "S_8_ranges": {a.LABEL: [float(a.theta_lo[3]), float(a.theta_hi[3])] for a in pair},
            "note": "the LCDM theory inputs at redshift z are those of z = 0.25384 at S_8 D(z) / D(0.25384); the first emulator whose "
                    "range holds that amplitude is used"}


__all__ = ["PTTableEmulatorLowS8", "PTTableEmulatorNode", "LCDMAtRedshift", "lcdm_pair", "in_use", "pair_sha256", "lcdm_record",
           "LOW_S8_LABEL", "NODE_LABEL", "LABELS", "LCDM_PAIR", "PTBACKBONE_COMMIT"]
