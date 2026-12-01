"""ξ_AB on-disk grid discovery + scoped halocat-config alignment.

The ξ_AB caches are gravity-split and their (thresholds, r_edges) grids are
heterogeneous across campaigns; building a BEffLoader on the wrong r-grid
silently re-runs pycorr. halocat reads the r-grid from the module global
``halocat.config.R_EDGES``, so alignment requires touching that global.

Cross-cutting standard: this module is the ONLY place in haloemu allowed to
touch halocat config, and only through the restore-on-exit context manager
below — no plugin mutates halocat state permanently. (Plugins pass
``thresholds``/``r_edges`` explicitly wherever halocat accepts them.)
"""

from __future__ import annotations

import os
from contextlib import contextmanager

import h5py
import numpy as np


def discover_xi_AB_grid(gravity: str, redshift: float, imodel: int, ibox: int):
    """Read the on-disk ξ_AB (thresholds, r_edges) grid for one realisation.

    Returns ``(thresholds, r_edges)`` or ``None`` if the cache is absent.
    """
    from halocat import config as C
    p = f"{C.get_output_dir(gravity, redshift, imodel, ibox)}/xi_AB_thresh.hdf5"
    if not os.path.exists(p):
        return None
    with h5py.File(p, "r") as f:
        return f["thresholds"][...], f["r_edges"][...]


@contextmanager
def aligned_r_edges(r_edges):
    """Temporarily set ``halocat.config.R_EDGES`` (restored on exit).

    Wrap any halocat loader/assembler call that must cache-hit a ξ_AB product
    written on a non-default r-grid::

        with aligned_r_edges(r_edges):
            d = assemble_b_eff_emulator_training_set(...)
    """
    from halocat import config as C
    old = C.R_EDGES
    C.R_EDGES = np.asarray(r_edges, dtype=np.float64)
    try:
        yield
    finally:
        C.R_EDGES = old
