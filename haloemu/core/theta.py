"""Cosmology-vector coercion: the one place θ is checked against its keys.

Every artifact records ``theta_keys``, but the historical contract accepted
any float array of the right length in that order — so a permuted vector
(``n_s`` and ``S_8`` are both order-unity) returned a plausible wrong curve
with no diagnostic at all. This module is the single validation point:

- an array-like in ``theta_keys`` order — the historical contract, rank
  preserved, now checked for width and finiteness;
- a mapping ``{"Omega_m": 0.31, ...}`` or a sequence of mappings, reordered
  here, with missing or unknown keys rejected **by name**.

:func:`as_matrix` is what artifacts call (``(m, d)``); :func:`as_vector` is
for the routes that genuinely evaluate one cosmology and must say so rather
than silently using row 0.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def _rows_of_mappings(theta):
    """``theta`` as a list of mappings, or None if it is not named."""
    if isinstance(theta, Mapping):
        return [theta]
    if (isinstance(theta, Sequence) and not isinstance(theta, (str, bytes))
            and len(theta) > 0
            and all(isinstance(t, Mapping) for t in theta)):
        return list(theta)
    return None


def normalize(theta, theta_keys):
    """Map a named θ to a plain array in ``theta_keys`` order.

    A single mapping becomes a ``(d,)`` vector and a sequence of mappings an
    ``(m, d)`` matrix; anything array-like is returned as float64 with its
    rank unchanged, so positional callers are untouched.
    """
    keys = tuple(theta_keys)
    rows = _rows_of_mappings(theta)
    if rows is None:
        return np.asarray(theta, dtype=np.float64)
    out = np.empty((len(rows), len(keys)), dtype=np.float64)
    for i, row in enumerate(rows):
        missing = [k for k in keys if k not in row]
        unknown = [k for k in row if k not in keys]
        if missing or unknown:
            raise ValueError(
                f"theta keys do not match the artifact: expected {keys}"
                + (f"; missing {missing}" if missing else "")
                + (f"; unknown {unknown}" if unknown else ""))
        out[i] = [float(row[k]) for k in keys]
    return out[0] if isinstance(theta, Mapping) else out


def as_matrix(theta, theta_keys, *, what: str = "theta") -> np.ndarray:
    """θ as a validated ``(m, d)`` float64 matrix in ``theta_keys`` order."""
    keys = tuple(theta_keys)
    X = np.atleast_2d(normalize(theta, keys))
    if X.ndim != 2 or X.shape[1] != len(keys):
        raise ValueError(
            f"{what} must have {len(keys)} parameters in {keys} order "
            f"(or be a mapping with those keys); got shape {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{what} contains non-finite values")
    return X


def as_vector(theta, theta_keys, *, what: str = "theta") -> np.ndarray:
    """θ as a validated ``(d,)`` vector — for genuinely single-θ routes.

    A one-row matrix stays valid (the historical shape); two or more rows
    are rejected by name instead of being silently reduced to row 0.
    """
    X = as_matrix(theta, theta_keys, what=what)
    if X.shape[0] != 1:
        raise ValueError(
            f"{what} must be ONE cosmology here: pass shape "
            f"({len(tuple(theta_keys))},) or (1, {len(tuple(theta_keys))}), "
            f"got {X.shape[0]} rows. This route is not batched — see the "
            f"artifact's predict() for the batched interface.")
    return X[0]


def standardize(theta, theta_keys):
    """Fit per-coordinate scaling on the supplied training cosmologies only.

    Return ``(Xn, x_mean, x_std)`` using population standard deviations,
    as in the suite's training bundles. Constant coordinates get unit scale.
    Call this separately on each training fold; held-out rows must not be
    passed here. Named coordinates use the same validation as predictions.
    """
    X = as_matrix(theta, theta_keys, what="training theta")
    if X.shape[0] == 0:
        raise ValueError("training theta must contain at least one cosmology")
    x_mean = X.mean(axis=0)
    x_std = X.std(axis=0)
    x_std = np.where(x_std > 0.0, x_std, 1.0)
    return (X - x_mean) / x_std, x_mean, x_std
