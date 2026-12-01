"""Shared-phase term of the error budget of the environment bias ratios.

Every design cosmology was run with the same five initial phases, so an
emulator trained on the design reproduces the mean over those five phases,
not the mean over many phases. Leave-one-cosmology-out cannot see the
difference; a comparison with independent realisations can (LCDM 0 boxes
6-100, 2026-10-06: rms residual 0.015 against a quoted error of 0.0045).

The size of the offset is estimated from the design rows alone. With
``f_ibj`` the influence of box ``b`` on target ``j`` of design ``i`` (centred
per design, ``sum_b f_ibj^2 = SEM_ij^2``), the part of box ``b``'s influence
common to all designs is ``m_bj = mean_i f_ibj`` and the offset of the
five-phase mean has covariance

    S = sum_b m_b m_b^T .

Its diagonal equals ``C_j * mean_i SEM_ij^2`` with ``C_j`` the common-mode
fraction of :func:`acceptance.common_mode_fraction`. No anchor enters.
"""

from __future__ import annotations

import numpy as np

MIN_DESIGNS = 3


def shared_phase_covariance(noise_factors):
    """``(Nc, Nc)`` covariance of the five-phase offset from the design rows' influences."""
    factors = np.asarray(noise_factors, dtype=float)
    if factors.ndim != 3:
        raise ValueError("noise factors must have shape (N, B, Nc)")
    finite = np.isfinite(factors).all(axis=1)                 # (N, Nc)
    counts = finite.sum(axis=0)                               # designs per target
    summed = np.where(finite[:, None, :], factors, 0.0).sum(axis=0)   # (B, Nc)
    with np.errstate(invalid="ignore", divide="ignore"):
        common = summed / counts[None, :]
    common = np.where(counts[None, :] >= MIN_DESIGNS, common, 0.0)
    covariance = common.T @ common
    return (covariance + covariance.T) / 2


def shared_phase_sigma(noise_factors):
    """Per-target standard deviation of the five-phase offset."""
    return np.sqrt(np.diag(shared_phase_covariance(noise_factors)))


def attach_shared_phase(artifact, bundle):
    """Give an emulator the shared-phase term of the designs it was trained on.

    ``bundle`` holds the design rows of the gravity the emulator predicts
    (for the composed fRn1 emulator: the fRn1 rows, because the composition
    reproduces their five-phase means). The emulator's ``predict`` then adds
    the term to the variance unless ``shared_phase=False`` is passed.
    """
    if getattr(bundle, "noise_factors", None) is None:
        raise ValueError("the bundle carries no per-box noise factors")
    if np.any(np.asarray(bundle.imodels) <= 0):
        raise ValueError("the shared-phase term is estimated from design rows only")
    covariance = shared_phase_covariance(bundle.noise_factors)
    artifact.shared_phase_covariance = covariance
    sigma = np.sqrt(np.diag(covariance))
    artifact.meta["shared_phase"] = {
        "definition": "S = sum_b m_b m_b^T, m_bj = mean over designs of the per-box influence f_ibj; diagonal = common-mode fraction x mean SEM^2",
        "source": "per-box influences of the design rows; no anchor enters",
        "gravity": bundle.meta.get("gravity"),
        "n_designs": int(len(bundle.X)), "n_boxes": int(np.asarray(bundle.noise_factors).shape[1]),
        "sigma": sigma, "sigma_rms": float(np.sqrt(np.mean(sigma ** 2))),
        "use": "added to the predicted variance and covariance; pass shared_phase=False to compare with boxes that share the design phases",
        "limitation": "one realisation of five phases: the term gives the size of the offset, not its sign; the split between quartiles is rough",
    }
    return artifact
