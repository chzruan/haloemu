"""haloemu's stand-in for what the copied ptbackbone code reads from ptbackbone's repository and data root.

Written for haloemu (2026-11-12); nothing here is copied code. The copied predictor (:mod:`.smallscale_predict`,
``ptbb/smallscale/predict.py``) imports ``ptbb.smallscale.data`` for one thing, the grid of the density-threshold product
(``data.grid(REPO)`` reads ``reports/G_thr_nbar28hc31_LCDM/arrays_all.npz`` of ptbackbone), and ``ptbb.config.load_config``
for the location of ptbackbone's data root. haloemu reads neither at prediction time: the few grid arrays are stored with
the released emulator (``haloemu/artifacts/xi_hh_nbar_pt/<gravity>/z0.25/source/grid.npz`` and inside ``emulator.pkl``),
and :mod:`.threshold` builds the predictor from them.
"""
from __future__ import annotations

import numpy as np

#: the arrays of the training archive that make the grid (``ptbb.smallscale.data.grid`` reads the same names)
GRID_ARRAYS = ("r_mid", "edges", "sel", "lg_nbar", "levels", "pair_i", "pair_j")


def _all_pairs(nl):
    pi = np.array([i for i in range(nl) for j in range(i, nl)])
    pj = np.array([j for i in range(nl) for j in range(i, nl)])
    return pi, pj


def grid_from_arrays(a) -> dict:
    """The dictionary ``ptbb.smallscale.data.grid`` returns, from a mapping with the arrays GRID_ARRAYS: the rank levels
    (densest first), lg n, the 40 bin centres and 41 edges [Mpc/h], the fit bins of the PT backbone, the 406 pairs i <= j
    (j the sparser member) and the positions of the autos."""
    lv = np.asarray(a["levels"])
    pi, pj = _all_pairs(lv.size)
    if not (np.array_equal(pi, a["pair_i"]) and np.array_equal(pj, a["pair_j"])):
        raise ValueError("the stored pairs are not all i <= j in the order of the threshold product")
    return {"levels": lv, "lgn": np.asarray(a["lg_nbar"], float), "r": np.asarray(a["r_mid"]), "edges": np.asarray(a["edges"]),
            "sel": np.asarray(a["sel"], bool), "pi": pi, "pj": pj, "autos": np.flatnonzero(pi == pj)}


def grid(path: str) -> dict:
    """The grid from a stored file (``source/grid.npz`` of the released emulator)."""
    with np.load(path) as a:
        return grid_from_arrays({k: a[k] for k in GRID_ARRAYS})


def load_config(*args, **kwargs):
    """ptbackbone's configuration is not read in haloemu."""
    raise RuntimeError("haloemu does not read ptbackbone's config.yaml or data root: the threshold emulators are built from the files "
                       "stored under haloemu/artifacts by haloemu.properties.pt_backbone.threshold (Registry.load)")


class _NotRead:
    """Stands where a copied file imports a ptbackbone module that reads data haloemu does not read: any use raises."""

    def __init__(self, name: str, what: str):
        self._name, self._what = name, what

    def __getattr__(self, attr):
        raise RuntimeError(f"haloemu does not read {self._what} ({self._name}.{attr}): the emulators of the new redshifts are built from "
                           "the files stored under haloemu/artifacts by haloemu.properties.pt_backbone.threshold_redshift (Registry.load)")


#: haloemu's stand-in for ``ptbb.zdata`` (halocat's density products at the redshifts 0.50, 0.75, 1.00), which the copied
#: ``XiHHz.__init__`` reads for the grid (since 2026-12-19; haloemu never calls that constructor: the grid is stored with the
#: released emulators)
zdata = _NotRead("ptbb.zdata", "halocat's density products through ptbackbone")
#: haloemu's stand-in for ``ptbb.velthr.zsource`` (halocat's velocity products at the redshifts 0.50, 0.75, 1.00), which the copied
#: ``VelThrz.__init__`` reads for the velocity grid (since 2026-12-21; haloemu never calls that constructor: the grid is stored
#: with the released velocity emulators, :mod:`.velocity_redshift`)
zsource = _NotRead("ptbb.velthr.zsource", "halocat's velocity products through ptbackbone")


__all__ = ["GRID_ARRAYS", "grid", "grid_from_arrays", "load_config", "zdata", "zsource"]
