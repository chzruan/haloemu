"""Generic training bundle: the contract between assemble() and build().

``bias_cumulative`` predates this and keeps its own ``TrainingData`` (field
named ``thresholds``) for backward compatibility; new plugins use
:class:`TrainingBundle` with the generic ``coord``. The two are
duck-compatible for everything the engine and CLI touch
(``X/Xn/x_mean/x_std/Y/Yerr/theta_keys/imodels/meta``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TrainingBundle:
    """Cleaned, complete training set for one (property, gravity, z).

    Attributes
    ----------
    X : (N, n_params) float64
        Raw cosmology parameters θ.
    Xn : (N, n_params) float64
        Standardized θ (``(X - x_mean) / x_std``), what the GPs see.
    x_mean, x_std : (n_params,) float64
        θ-normalization statistics.
    Y : (N, Nc) float64
        Target curves (linear space; transforms are the emulator's business).
    Yerr : (N, Nc) float64
        Across-box SEM; GP observational noise.
    coord : (Nc,) float64
        Output coordinate grid (log10M thresholds, r, k, …).
    theta_keys : tuple[str, ...]
        Names of the θ columns, in order.
    imodels : (N,) int
        Design-model indices kept.
    meta : dict
        Provenance: gravity, redshift, iboxes, cleaning policy + drop
        counts, upstream cache_key, etc.
    Ybox : (N, B, Nc) float64, optional
        Per-realisation targets on the final column grid. PCA training uses
        these to project empirical cross-column covariance without forming
        an ``(N, Nc, Nc)`` tensor. NaN marks a missing value.
    Ycov : (N, Nc, Nc) float64, optional
        Joint measurement covariance of each design mean, in target units.
        Rows/columns of unavailable targets may be NaN. Property adapters
        must select their valid submatrix before fitting. Alternative to
        Ybox for covariance-aware PCA training.
    noise_factors : (N, B, Nc) float64, optional
        Centered/scaled target influences aligned across verified simulation
        seeds. Per-target cross-design noise is the factor Gram matrix.
    auxiliary_samples : ndarray, optional
        Row-aligned auxiliary measurements for property-specific noise
        estimation. These are not the GP targets and must be sliced before
        any held-out fold is fitted.
    """

    X: np.ndarray
    Xn: np.ndarray
    x_mean: np.ndarray
    x_std: np.ndarray
    Y: np.ndarray
    Yerr: np.ndarray
    coord: np.ndarray
    theta_keys: tuple
    imodels: np.ndarray
    meta: dict
    Ybox: np.ndarray | None = None
    Ycov: np.ndarray | None = None
    noise_factors: np.ndarray | None = None
    auxiliary_samples: np.ndarray | None = None

    def normalize(self, X: np.ndarray) -> np.ndarray:
        """Apply the stored θ-standardization to a raw parameter matrix."""
        return (np.atleast_2d(np.asarray(X, dtype=np.float64))
                - self.x_mean) / self.x_std
