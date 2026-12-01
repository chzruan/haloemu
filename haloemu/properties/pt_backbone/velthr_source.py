"""haloemu's stand-in for ptbackbone's ``ptbb.velthr.data`` (written for haloemu; the copied :mod:`.velthr_model` imports it
lazily in ``levels_lgn``).

ptbackbone's ``data.grid(source)`` reads halocat's velocity training bundle for a velocity grid: the shells, the 28 density
levels, the 406 pairs. haloemu stores the grid with each released velocity emulator (``source/grid.npz``) and registers it here
under its name before a prediction (:func:`set_grid`); ``grid(name)`` returns it. Two grids are in use since 2026-11-23:

    ``mixed37``  the 37 shells of ``vel_nbar_pt_c20``, ``vel_nbar_pt_c02`` and of the kept v5 m10 (``vel_nbar_pt_m10_mixed37``),
    ``grid59``   the 59 shells of ``vel_nbar_pt_m10`` (velthr-m10-v6-grid59).

They share the 28 density levels and the 406 pairs (checked when a grid is registered); only the shells differ. Registering a
different grid under a name already taken raises. The copied model asks for a grid without a name only to build a polynomial
basis over the 28 levels (``Layout.of`` without ``lgn``), which every registered grid gives alike.
"""
from __future__ import annotations

import threading

import numpy as np

#: the arrays of a velocity grid
GRID_ARRAYS = ("edges", "r", "lgn", "pi", "pj")
#: the arrays every velocity grid shares (the density levels and the pairs)
SHARED_ARRAYS = ("lgn", "pi", "pj")
_LOCK = threading.Lock()
_GRIDS: dict = {}


def set_grid(grid: dict, name: str = "mixed37") -> dict:
    """Register a velocity grid under its name (``edges`` [n_r + 1], ``r`` [n_r], ``lgn`` [28], ``pi``, ``pj`` [406]) and return
    the registered one. A second, different grid of the same name raises, and so does a grid whose density levels or pairs are
    not those of the grids already registered."""
    g = {k: np.array(grid[k], copy=True) for k in GRID_ARRAYS}
    for v in g.values():
        v.setflags(write=False)
    with _LOCK:
        have = _GRIDS.get(name)
        if have is not None:
            if not all(np.array_equal(have[k], g[k]) for k in GRID_ARRAYS):
                raise ValueError(f"a velocity emulator with another {name} grid than the one registered: the released velocity "
                                 "emulators of one grid share it")
            return have
        for other_name, other in _GRIDS.items():
            if not all(np.array_equal(other[k], g[k]) for k in SHARED_ARRAYS):
                raise ValueError(f"the velocity grid {name} does not have the density levels and pairs of the registered grid {other_name}")
        g["source"] = str(name)
        _GRIDS[name] = g
        return g


def grid(source: str = None, *args, **kwargs) -> dict:
    """A registered velocity grid (ptbackbone's ``data.grid(source)`` keys used by the copied code). Without a name: any
    registered grid (asked for the density levels only, which all share)."""
    if not _GRIDS:
        raise RuntimeError("no velocity grid registered: haloemu.properties.pt_backbone.velocity registers the stored grid before "
                           "predicting (ptbackbone's data.grid() reads halocat's bundle, which haloemu does not)")
    if source is None:
        return next(iter(_GRIDS.values()))
    if source not in _GRIDS:
        raise RuntimeError(f"the velocity grid {source!r} is not registered (registered: {sorted(_GRIDS)})")
    return _GRIDS[source]


__all__ = ["GRID_ARRAYS", "SHARED_ARRAYS", "set_grid", "grid"]
