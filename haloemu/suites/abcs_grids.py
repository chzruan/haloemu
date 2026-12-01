"""Frozen measurement grids for the ABCS z=0.50 campaign (decided 2026-08-04).

Single authority for the mass and separation binning used by every ABCS
measurement driver and emulator loader.  Emulator grids must nest exactly in
these measurement grids (every emulator bin edge is a measurement bin edge)
so all rebinning is an exact pair partition — the same contract the DEGRACE
velocity suite enforces.

Mass floors (user decision): hmf and xi_hh from log10 M = 11.5 (>= 100
particles in the worst-resolution box c159); velocity moments from 12.0.
"""

from __future__ import annotations

import numpy as np

# ------------------------------------------------------------------- hmf
#: differential-count bin edges, 0.05 dex; the emulator floor is 11.5 and
#: the sparse high-mass tail is dropped at training time (mean count < 10)
HMF_LOG10M_MIN = 11.40
HMF_LOG10M_MAX = 15.60
HMF_NBINS = 84            # 0.05 dex


def hmf_edges() -> np.ndarray:
    return np.linspace(HMF_LOG10M_MIN, HMF_LOG10M_MAX, HMF_NBINS + 1)


# ------------------------------------------------------------------ xi_hh
#: 10 mass bins (55 auto+cross pairs), log10 Msun/h
XIHH_MASS_EDGES = (11.5, 11.75, 12.0, 12.25, 12.5, 12.75,
                   13.0, 13.25, 13.5, 14.0, 14.5)


def xihh_mass_bins() -> list[tuple[float, float]]:
    return [(XIHH_MASS_EDGES[i], XIHH_MASS_EDGES[i + 1])
            for i in range(len(XIHH_MASS_EDGES) - 1)]


def xihh_r_edges() -> np.ndarray:
    """36 log bins (0.05 dex, ~0.475 -> 30 Mpc/h) + 68 linear 2.5-Mpc/h bins
    (30 -> 200; BAO in range, r_max = 200 < L/8 = 250)."""
    log_part = 30.0 * 10.0 ** (-0.05 * np.arange(36, -1, -1))
    linear_part = np.arange(32.5, 200.0 + 1e-9, 2.5)
    edges = np.concatenate([np.round(log_part, 6), linear_part])
    if not (np.diff(edges) > 0).all():
        raise AssertionError("xi_hh r edges are not strictly increasing")
    if len(edges) != 105:
        raise AssertionError(f"xi_hh r edges: {len(edges)} != 105")
    return edges


# --------------------------------------------------------------- velocity
#: 18 mass bins (171 ordered pairs), log10 Msun/h
VEL_MASS_EDGES = tuple(np.round(np.arange(12.0, 13.5 + 1e-9, 0.1), 3)) + \
    (13.75, 14.0, 14.3)


def vel_mass_bins() -> list[tuple[float, float]]:
    return [(VEL_MASS_EDGES[i], VEL_MASS_EDGES[i + 1])
            for i in range(len(VEL_MASS_EDGES) - 1)]


def vel_pair_indices() -> list[tuple[int, int]]:
    """All (i <= j) mass-bin pairs in the M{i}_M{j} storage order."""
    nbins = len(VEL_MASS_EDGES) - 1
    return [(i, j) for i in range(nbins) for j in range(i, nbins)]


def vel_r_edges() -> np.ndarray:
    """26 log bins (0.05 dex, ~0.352 -> 7 Mpc/h) + 0.5-Mpc/h bins to 15 +
    2.5-Mpc/h bins to 150 = 96 bins."""
    log_part = 7.0 * 10.0 ** (-0.05 * np.arange(26, -1, -1))
    mid_part = np.arange(7.5, 15.0 + 1e-9, 0.5)
    wide_part = np.arange(17.5, 150.0 + 1e-9, 2.5)
    edges = np.concatenate([np.round(log_part, 6), mid_part, wide_part])
    if not (np.diff(edges) > 0).all():
        raise AssertionError("velocity r edges are not strictly increasing")
    if len(edges) != 97:
        raise AssertionError(f"velocity r edges: {len(edges)} != 97")
    return edges


# ------------------------------------------------------------- exact nesting
def assert_nested(child_edges, parent_edges, atol: float = 1e-6) -> None:
    """Every child edge must coincide with a parent edge (exact rebinning)."""
    child = np.asarray(child_edges, dtype=float)
    parent = np.asarray(parent_edges, dtype=float)
    matched = np.isclose(child[:, None], parent[None, :], rtol=0.0,
                         atol=atol).any(axis=1)
    if not matched.all():
        missing = child[~matched]
        raise AssertionError(
            f"edges not on the measurement grid: {missing.tolist()}")


def _self_check() -> None:
    # velocity mass edges lie on the hmf 0.05-dex grid -> shard planning
    # can take its counts from hmf.hdf5 without re-reading the catalogue
    assert_nested(VEL_MASS_EDGES, hmf_edges())
    assert_nested(XIHH_MASS_EDGES, hmf_edges())


_self_check()
