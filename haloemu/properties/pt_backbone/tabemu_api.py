# Copied from ptbackbone ptbb/tabemu/api.py (commit 2f4448a, sha256 d59ff0ae8a0f6f929c478a954a019a4310a7f9fdf9e4be757b5e99b96d926dec) for haloemu's pt emulators
# (haloemu/properties/pt_backbone/tabemu_api.py; copied again on 2026-12-19 for the new redshifts: it replaces the copy of commit 2472e67, sha256 a7aa591c9f2f614ce8bd1feb4338d1b09708cb3c7b0937a012718a14bfee98fb). Only the import lines marked below were changed (relative
# imports inside this subpackage); nothing else was edited. Origin: <data>/ptbackbone (branch xi-z0505-20261217).
# emulator_path reads ptbackbone's config (here haloemu's stand-in, which raises): haloemu never reaches it, because
# haloemu.properties.pt_backbone.tabemu puts the released emulators of tabemu_pt into _EMULATORS (under _LOCK) before any call.
# set_emulator(gravity, path) and _check_lcdm_copy work on ptbackbone's files; haloemu's check of the LCDM copy is in tabemu.py.
# inputs(source='exact') needs exact.theory_inputs, which is not copied: haloemu's run-time path is its own (threshold.py, velocity.py).
# This interface is the z = 0.25 one; the other redshifts are served by smallscale_zpredict.py with tabemu_zlcdm.py and tabemu_redshift.py.
"""The theory inputs of the PT-backbone emulators at a cosmology, emulated (milliseconds) or exact (the run-time path, 1-3 minutes), and
the consumers' objects built from them (plan reports/TABEMU_PLAN_20261118.md section 7):

    inputs(theta, gravity, source="emulated" | "exact")           the theory-inputs dict (ptbb.tabemu.exact's keys)
    xi_tables(theta, gravity, source)                             ptbb.smallscale.model.Tables (XiHH)
    velthr_tables(theta, gravity, edges, npts, route, source, twin)   (tb, tb_twin): ptbb.velthr.model.Tables (VelThr) and, with twin,
                                                                  the LCDM twin's linear asymptotes an f(R) dispersion needs
    anchor(theta, z, delta_mean, source)                          the bias anchor (ptbb.emu.thrext.TinkerAnchor) of theta[:4]
    linear_pk(theta, source)                                      (k, P) the z = 0 LCDM linear P(k) of theta[:4]

theta: LCDM (Omega_m, h, n_s, S_8); fRn1 the same plus logf_R0. The emulated source is valid inside the design box of the campaign
(<data_root>/tabemu/design); outside it raises ValueError. The emulated tables cover r = 0.5-300 h^-1 Mpc (the range every consumer
reads). The exact source is ptbb.tabemu.exact.theory_inputs: its ZA large-r check is the absolute form (plan amendment 2).

The emulator files: <data_root>/tabemu/emulator/tabemu_<gravity>.npz (ptbb.tabemu.emulator; not in the repository), loaded once per
process; set_emulator() points at another file (and, like clear_cache(), drops the bias anchors made from the emulator's P(k)). The
fRn1 file carries its own copy of the LCDM emulator; loading it checks that the copy is the LCDM file in use (the sha256 in its meta),
because the bias anchor of an fRn1 cosmology is read from the LCDM file. The caches are guarded by a lock (thread-safe). Their accuracy in the final quantities: reports/TABEMU_20261118.md part B. The last few dicts and tables are cached, so the consumers of one cosmology (XiHH, the three VelThr, the bias) share one
evaluation.
"""
from __future__ import annotations

import os
import threading
from collections import OrderedDict

import numpy as np

SOURCES = ("emulated", "exact")
CACHE_MAX = 8
_EMULATORS, _PATHS = {}, {}
_INPUTS, _VTABLES = OrderedDict(), OrderedDict()
_LOCK = threading.RLock()                                         # the caches and the loading (review 2026-11-19, finding 1)


def emulator_path(gravity: str) -> str:
    if gravity in _PATHS:
        return _PATHS[gravity]
    from .source import load_config  # haloemu: relative import (haloemu's stand-in: it raises)
    return os.path.join(load_config()["paths"]["data_root"], "tabemu", "emulator", f"tabemu_{gravity}.npz")


def set_emulator(gravity: str, path: str = None) -> None:
    """Use another emulator file for a gravity (None: back to the default); the caches are cleared (clear_cache). An LCDM change also
    unloads the fRn1 emulator, whose LCDM copy is checked against the LCDM file when it is loaded again."""
    with _LOCK:
        if path is None:
            _PATHS.pop(gravity, None)
        else:
            _PATHS[gravity] = path
        _EMULATORS.pop(gravity, None)
        if gravity == "LCDM":
            _EMULATORS.pop("fRn1", None)
        clear_cache()


def clear_cache() -> None:
    """Drop the cached inputs and tables and the bias anchors made from the emulator's P(k) (thrbias's 'tabemu' anchors: after a new
    emulator file they would be stale; review 2026-11-19, finding 2). The CAMB anchors are kept."""
    from . import thrbias  # haloemu: relative import
    with _LOCK:
        _INPUTS.clear()
        _VTABLES.clear()
        thrbias.clear_anchors("tabemu")


def emulator(gravity: str):
    """The loaded table emulator of a gravity (ptbb.tabemu.emulator.Emulator)."""
    with _LOCK:
        if gravity not in _EMULATORS:
            from . import tabemu_emulator as E  # haloemu: relative import
            assert gravity in ("LCDM", "fRn1"), gravity
            p = emulator_path(gravity)
            if not os.path.exists(p):
                raise FileNotFoundError(f"the table emulator of {gravity} is not at {p} (scripts/tabemu_fit.py builds it)")
            em = E.load(p)
            if gravity == "fRn1":
                _check_lcdm_copy(em)
            _EMULATORS[gravity] = em
        return _EMULATORS[gravity]


def _check_lcdm_copy(em) -> None:
    """The fRn1 emulator's LCDM copy must be the LCDM file in use: the fRn1 tables take the copy, the bias anchor of an fRn1 cosmology
    the LCDM file (linear_pk). Raises ValueError when the sha256 in the fRn1 meta is not the LCDM file's."""
    from . import tabemu_emulator as E  # haloemu: relative import
    want = em.meta.get("lcdm_sha256")
    pl = emulator_path("LCDM")
    have = E.file_sha256(pl) if os.path.exists(pl) else None
    if want is None or have != want:
        raise ValueError(f"the fRn1 table emulator {getattr(em, 'path', '?')} carries the LCDM emulator {want}, but the LCDM file in use "
                         f"{pl} is {have}: the fRn1 tables and the fRn1 bias anchor would come from different emulators")


def _key(theta, gravity, source):
    return (gravity, source) + tuple(np.round(np.asarray(theta, float).reshape(-1), 12).tolist())


def _remember(cache, key, value):
    with _LOCK:
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > CACHE_MAX:
            cache.popitem(last=False)
    return value


def _recall(cache, key):
    """The cached value of key, or None."""
    with _LOCK:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
    return None


def inputs(theta, gravity: str, source: str = "emulated") -> dict:
    """The theory inputs at theta: the emulator's (the keys the consumers read) or the exact run-time path's."""
    assert source in SOURCES, source
    key = _key(theta, gravity, source)
    hit = _recall(_INPUTS, key)
    if hit is not None:
        return hit
    if source == "emulated":
        out = emulator(gravity).inputs(theta)
    else:
        from . import runtime  # haloemu: relative import
        from . import tabemu_exact as exact  # haloemu: relative import
        out = exact.theory_inputs(theta, gravity, z=runtime.Z_EXACT)      # this interface is the z = 0.25 one whatever PTBB_REDSHIFT says (review 2026-12-19)
    return _remember(_INPUTS, key, out)


def xi_tables(theta, gravity: str, source: str = "emulated"):
    """The xi_hh emulator's tables at theta (ptbb.smallscale.model.Tables.from_inputs)."""
    from . import smallscale_model as model  # haloemu: relative import
    return model.Tables.from_inputs(inputs(theta, gravity, source))


def velthr_tables(theta, gravity: str, edges, npts: int = 41, route: str = "F1ir", source: str = "emulated", twin: bool = False):
    """(tb, tb_twin) at theta: the velocity emulator's tables on the bins `edges` (ptbb.velthr.model.Tables.from_inputs; route: the
    f(R) route of the moment, ignored for LCDM) and, with twin (an fRn1 dispersion), the LCDM twin's linear asymptotes
    (ptbb.tabemu.exact.twin), else None."""
    from . import tabemu_exact as exact  # haloemu: relative import
    from . import velthr_model as model  # haloemu: relative import
    inp = inputs(theta, gravity, source)
    edges = np.asarray(edges, float)
    key = _key(theta, gravity, source) + (int(npts), route if gravity != "LCDM" else "F0", edges.tobytes())
    tb = _recall(_VTABLES, key)
    if tb is None:
        tb = _remember(_VTABLES, key, model.Tables.from_inputs(inp, edges, npts, route=route))
    return tb, (exact.twin(inp) if (twin and gravity == "fRn1") else None)


def linear_pk(theta, source: str = "emulated"):
    """(k, P): the z = 0 LCDM linear P(k) of theta[:4], the bias anchor's spectrum (exact: ptbb.emu.runtime.linear_pk, CAMB)."""
    assert source in SOURCES, source
    th = np.asarray(theta, float).reshape(-1)[:4]
    if source == "exact":
        from . import runtime  # haloemu: relative import
        return runtime.linear_pk(th)
    for g in ("LCDM", "fRn1"):                                    # a dict already made at this cosmology has it
        with _LOCK:
            items = list(_INPUTS.items())
        for key, inp in items:
            if key[:2] == (g, "emulated") and key[2:6] == tuple(np.round(th, 12).tolist()):
                return inp["lin_k"], inp["lin_pk"]
    inp = inputs(th, "LCDM", "emulated")
    return inp["lin_k"], inp["lin_pk"]


def anchor(theta, z: float = None, delta_mean: float = 263.4, source: str = "emulated"):
    """The bias anchor of theta[:4] at redshift z (default the emulators' z = 0.25384): ptbb.emu.thrbias.anchor_at's expression with
    the spectrum of `source`."""
    from . import runtime, thrext  # haloemu: relative import
    from .theory_linear import growth  # haloemu: relative import
    th = np.asarray(theta, float).reshape(-1)[:4]
    z = float(runtime.Z_EXACT if z is None else z)
    k, pk = linear_pk(th, source)
    om = float(th[0])
    D = growth(1.0 / (1.0 + z), om, 1.0 - om) / growth(1.0, om, 1.0 - om)
    return thrext.TinkerAnchor(np.asarray(k, float), np.asarray(pk, float) * D ** 2, om, z, delta_mean)
