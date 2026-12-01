"""Optional mean and truncation uncertainty for signed suite PCA predictions.

No held-out response, calibration multiplier or second observation-noise
term is used. The GP covariance hyperparameters remain those fitted by the
suite engine. Constant-mean marginalization uses GPML (2006), eq. 2.42:
https://gaussianprocess.org/gpml/chapters/RW2.pdf
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def constant_mean_state(gp):
    """GLS constant mean and its precision, conditional on fitted GP scales."""
    if gp.kernel != "expsquared" or gp.mean != "constant":
        raise ValueError("environment mean uncertainty requires expsquared/constant")
    ell = np.exp(gp.params_["log_ell"])
    amp2 = float(np.exp(2 * gp.params_["log_amp"]))
    X = gp._X / ell
    covariance = amp2 * np.exp(-.5 * np.sum((X[:, None] - X[None, :]) ** 2, axis=2))
    measured = getattr(gp, "observation_cov_", None)
    if measured is not None:
        covariance += measured
    diagonal = ((gp._yerr ** 2 if measured is None else 0)
                + gp.jitter_floor ** 2 + np.exp(2 * gp.params_["log_jitter"]))
    covariance[np.diag_indices(len(X))] += diagonal
    inverse_one = cho_solve(cho_factor(covariance, lower=True), np.ones(len(X)))
    precision = float(inverse_one.sum())
    return {"inverse_one": inverse_one, "precision": precision,
            "mean": float(inverse_one @ gp._y / precision)}


def constant_mean_correction(gp, state, Xn):
    """Mean adjustment and extra variance when integrating a flat mean prior.

    The adjustment replaces the optimizer's mean by its exact GLS value at
    the same covariance hyperparameters. Usually it is tiny, but a fitted
    mean must not be treated as known exactly even for noise-only modes.
    """
    ell = np.exp(gp.params_["log_ell"])
    amp2 = float(np.exp(2 * gp.params_["log_amp"]))
    distances = np.sum(((np.atleast_2d(Xn)[:, None] - gp._X[None, :]) / ell) ** 2, axis=2)
    cross = amp2 * np.exp(-.5 * distances)
    remainder = 1.0 - cross @ state["inverse_one"]
    return (remainder * (state["mean"] - float(gp.params_["mean0"])),
            remainder ** 2 / state["precision"])


def truncation_uncertainty(engine, Y, Yerr, *, Ycov=None, noise_factors=None):
    """Noise-subtracted discarded signal and uncertainty of its sample mean.

    This is an empirical allowance, conditional on the fitted PCA basis,
    using supplied joint (or legacy diagonal) measurement covariance.
    Aligned noise_factors also retain covariance between design rows in the
    expected scatter and sample mean; otherwise rows are independent and the
    sample-mean term scales as 1/N. Negative eigenvalues after noise subtraction
    are clipped to zero. Neither branch adds query observation noise.
    """
    weights = engine.weights_
    projection = ((engine.components_.T @ engine.components_)
                  * weights[None, :] / weights[:, None])
    discarded = np.eye(Y.shape[1]) - projection
    residual = (Y - Y.mean(axis=0)) @ discarded.T
    residual_covariance = residual.T @ residual / (len(Y) - 1)
    if noise_factors is not None:
        # With shared realizations, the sample mean does not gain N
        # independent realizations merely by adding more cosmologies.
        n = len(Y)
        average = np.mean(noise_factors, axis=0)
        mean_covariance = average.T @ average
        sum_marginal = np.einsum("nbj,nbk->jk", noise_factors, noise_factors)
        scatter_noise = (sum_marginal - n*mean_covariance)/(n-1)
        noise_covariance = discarded @ scatter_noise @ discarded.T
        mean = discarded @ mean_covariance @ discarded.T
    elif Ycov is None:
        noise_covariance = (discarded * np.mean(Yerr ** 2, axis=0)) @ discarded.T
        mean = noise_covariance / len(Y)
    else:
        noise_covariance = discarded @ np.mean(Ycov, axis=0) @ discarded.T
        mean = noise_covariance / len(Y)
    difference = residual_covariance - noise_covariance
    eigenvalues, eigenvectors = np.linalg.eigh((difference + difference.T) / 2)
    signal = (eigenvectors * np.maximum(eigenvalues, 0)) @ eigenvectors.T
    return signal + mean, {"discarded_signal_covariance": signal,
                           "discarded_mean_covariance": mean,
                           "design_noise": "shared realizations" if noise_factors is not None else "independent designs",
                           "noise_subtracted_eigenvalues": eigenvalues}
