"""Shared across-realisation statistics for emulator training data.

Every property loader uses the same convention: finite realisations are
averaged independently in each output column and the observational error is
the sample standard deviation divided by ``sqrt(n)``. Keeping this in one
place matters because a requested box count is not necessarily the number
that actually contributed to a particular column.
"""

from __future__ import annotations

import warnings

import numpy as np


def mean_sem_n(values, *, axis: int = 1, require_valid: bool = False,
               name: str = "training data"):
    """Return ``(mean, sem, n_contributing)`` along a realisation axis.

    NaNs mark missing measurements. The SEM uses ``ddof=1`` and is therefore
    NaN where fewer than two finite realisations contribute. Set
    ``require_valid=True`` at the post-trim loader boundary to reject both
    underdetermined and exactly-zero noise claims.
    """
    data = np.asarray(values, dtype=np.float64)
    if data.ndim < 2:
        raise ValueError("across-box values need at least two dimensions")
    axis = int(axis)
    if axis < 0:
        axis += data.ndim
    if axis < 0 or axis >= data.ndim:
        raise np.exceptions.AxisError(axis, data.ndim)

    finite = np.isfinite(data)
    clean = np.where(finite, data, np.nan)
    n = finite.sum(axis=axis).astype(np.int64)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        warnings.filterwarnings("ignore",
                                message="Degrees of freedom <= 0")
        mean = np.nanmean(clean, axis=axis)
        std = np.nanstd(clean, axis=axis, ddof=1)
    sem = np.where(n >= 2, std / np.sqrt(np.maximum(n, 1)), np.nan)
    if require_valid:
        require_positive_sem(sem, n, name=name)
    return mean, sem, n


def require_positive_sem(sem, n_contributing=None, *, where=None,
                         name: str = "training data") -> None:
    """Reject selected cells that do not carry a finite, positive SEM.

    A zero SEM is not silently promoted to noiseless data: with only a few
    boxes it is an unsupported claim of exact knowledge and can make the GP
    interpolate a column or PCA coefficient spuriously.
    """
    err = np.asarray(sem, dtype=np.float64)
    selected = np.ones(err.shape, dtype=bool) if where is None else np.asarray(
        where, dtype=bool)
    selected = np.broadcast_to(selected, err.shape)
    bad = selected & (~np.isfinite(err) | (err <= 0.0))
    if not bad.any():
        return
    first = tuple(int(i[0]) for i in np.nonzero(bad))
    count = None
    if n_contributing is not None:
        n = np.broadcast_to(np.asarray(n_contributing), err.shape)
        count = int(n[first])
    detail = "" if count is None else f"; n_contributing={count}"
    raise ValueError(
        f"{name}: SEM must be finite and strictly positive after trimming; "
        f"first invalid cell {first} has SEM={float(err[first]):.6g}{detail}"
    )
