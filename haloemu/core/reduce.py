"""Reductions for N-D outputs: symmetric-matrix ↔ flat-vector packing.

The engine emulates flat ``(N, Nc)`` matrices; symmetric pair-matrix
properties (r_ab over threshold pairs; later ξ_hh over mass-bin pairs)
flatten their strictly-upper triangle here — emulating the redundant lower
triangle (and a fixed diagonal) would only dilute the PCA.
"""

from __future__ import annotations

import numpy as np


def triu_pairs(n: int):
    """Index arrays (i, j) of the strictly-upper triangle of an n×n matrix."""
    return np.triu_indices(n, k=1)


def flatten_sym(M: np.ndarray) -> np.ndarray:
    """Pack symmetric matrices ``(..., n, n)`` → ``(..., n(n-1)/2)``
    (strictly-upper triangle, row-major)."""
    M = np.asarray(M)
    n = M.shape[-1]
    iu, ju = triu_pairs(n)
    return M[..., iu, ju]


def unflatten_sym(v: np.ndarray, n: int, *, diag: float = 1.0) -> np.ndarray:
    """Unpack ``(..., n(n-1)/2)`` → symmetric ``(..., n, n)`` with a fixed
    diagonal (r_aa ≡ 1 for a correlation-like matrix)."""
    v = np.asarray(v)
    iu, ju = triu_pairs(n)
    out = np.full(v.shape[:-1] + (n, n), float(diag), dtype=np.float64)
    out[..., iu, ju] = v
    out[..., ju, iu] = v
    return out
