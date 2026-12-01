"""A smooth model of the measurement error on the environment-quartile ratios.

Each design cosmology is measured on only five simulation boxes, so its error
bar on rho_q = b_q/b_allenv is a four-degree-of-freedom estimate: forty per
cent scatter in the logarithm, strongly right-skewed, and low enough at the
median that the usual summary sits about eight per cent under the typical
true error. The realised error nevertheless varies smoothly with cosmology --
a factor 1.6 spread in sigma across the design, of which a linear function of
theta already accounts for most -- because the ratio carries a
1/b_allenv-squared term and the low-bias cosmologies are intrinsically noisier.

Pooling the design's own three hundred and twenty box measurements into a
smooth function of cosmology therefore removes the estimation noise while
keeping the real cosmology dependence, which a single pooled number would
throw away.

The model is fitted to measurement errors alone and never sees a response
value, so it cannot carry a target between cosmologies. It is refitted on the
training rows of every leave-one-cosmology-out fold; the held cosmology's own
five-box error is not used for its own prediction.
"""

from __future__ import annotations

import numpy as np
from scipy import special

from haloemu.core import theta
from haloemu.core.artifact import ArtifactIO
from haloemu.core.emulator import PerBinGPEmulator

from .data import N_TARGETS, THETA_KEYS

# Five boxes per design cosmology leave four degrees of freedom in each
# variance estimate. For a chi-squared estimate on k degrees of freedom,
# E[log s^2] = log sigma^2 + psi(k/2) - log(k/2) and Var[log s^2] = psi'(k/2);
# both are exact and known in advance, so the fit needs no noise parameter.
N_BOX = 5
K_DOF = N_BOX - 1
LOG_BIAS = float(special.digamma(K_DOF / 2) - np.log(K_DOF / 2))
LOG_VAR = float(special.polygamma(1, K_DOF / 2))
FORMS = ("gp", "linear", "quadratic")


def log_variance_targets(Yerr):
    """Return an unbiased estimate of log(sigma^2) and its known error.

    ``Yerr`` holds the five-box standard errors, so the returned values are on
    the same scale: they estimate the log of the squared standard error of the
    ensemble mean, not of a single box.
    """
    Yerr = np.asarray(Yerr, dtype=float)
    if Yerr.ndim != 2 or Yerr.shape[1] != N_TARGETS:
        raise ValueError(f"measurement errors must have shape (n, {N_TARGETS})")
    finite = np.isfinite(Yerr)
    if np.any(Yerr[finite] <= 0):
        raise ValueError("measurement errors must be positive where present")
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.where(finite, np.log(np.where(finite, Yerr, 1.0) ** 2) - LOG_BIAS, np.nan)
    return y, np.sqrt(LOG_VAR)


def _design(Xn, form):
    """Polynomial design matrix in standardized theta."""
    columns = [np.ones(len(Xn))] + [Xn[:, a] for a in range(Xn.shape[1])]
    if form == "quadratic":
        columns += [Xn[:, a] * Xn[:, b]
                    for a in range(Xn.shape[1]) for b in range(a, Xn.shape[1])]
    return np.column_stack(columns)


class SmoothNoiseModel(ArtifactIO):
    """log sigma^2 as a smooth function of cosmology, one fit per target.

    ``form="gp"`` uses the suite engine with the same squared-exponential
    kernel and constant mean as the response emulators, with the known
    four-degree-of-freedom sampling variance as its fixed observation noise,
    so it shrinks towards a per-target constant exactly as far as the data
    support. ``"linear"`` and ``"quadratic"`` are generalized least squares
    with that same known noise, kept for comparison.
    """

    def __init__(self, *, form="gp", n_restarts=10, kernel="expsquared",
                 theta_keys=THETA_KEYS):
        if form not in FORMS:
            raise ValueError(f"form must be one of {FORMS}")
        self.form = form
        self.n_restarts = int(n_restarts)
        self.kernel = kernel
        self.theta_keys = tuple(theta_keys)
        self.groups_ = []

    def fit(self, X, Yerr):
        keys = getattr(self, "theta_keys", THETA_KEYS)
        X = theta.as_matrix(X, keys)
        y, noise = log_variance_targets(Yerr)
        if len(y) != len(X):
            raise ValueError("theta rows and measurement-error rows must agree")
        finite = np.isfinite(y)
        self.groups_ = []
        # Columns sharing a validity pattern train on identical rows, so they
        # can share one fit; a masked cell never borrows another cell's rows.
        for pattern in np.unique(finite, axis=1).T:
            cols = np.flatnonzero((finite == pattern[:, None]).all(axis=0))
            rows = np.flatnonzero(pattern)
            if len(rows) < len(keys) + 2:
                raise ValueError("too few cosmologies to fit a smooth noise model")
            Xn, mu, std = theta.standardize(X[rows], keys)
            values = y[np.ix_(rows, cols)]
            group = {"columns": cols, "rows": rows, "x_mean": mu, "x_std": std}
            if self.form == "gp":
                engine = PerBinGPEmulator(kernel=self.kernel, mean="constant",
                                          transform="none", n_restarts=self.n_restarts)
                engine.fit(Xn, values, np.full_like(values, noise))
                if not all(gp.converged_ for gp in engine.gps_):
                    raise RuntimeError("smooth noise GP fell back after all restarts diverged")
                group["engine"] = engine
            else:
                design = _design(Xn, self.form)
                if len(rows) <= design.shape[1]:
                    raise ValueError("too few cosmologies for the requested noise form")
                coefficients, *_ = np.linalg.lstsq(design, values, rcond=None)
                gram = np.linalg.pinv(design.T @ design) * LOG_VAR
                group.update(coefficients=coefficients, parameter_covariance=gram)
            self.groups_.append(group)
        return self

    def _predict_log(self, X):
        """Posterior mean and variance of log(sigma^2) at each cosmology."""
        X = theta.as_matrix(X, getattr(self, "theta_keys", THETA_KEYS))
        if not self.groups_:
            raise RuntimeError("smooth noise model has not been fitted")
        mean = np.full((len(X), N_TARGETS), np.nan)
        var = np.full_like(mean, np.nan)
        for group in self.groups_:
            Xn = (X - group["x_mean"]) / group["x_std"]
            cols = group["columns"]
            if self.form == "gp":
                m, v = group["engine"].predict(Xn, return_var=True)
            else:
                design = _design(Xn, self.form)
                m = design @ group["coefficients"]
                v = np.einsum("ij,jk,ik->i", design,
                              group["parameter_covariance"], design)[:, None]
                v = np.broadcast_to(v, m.shape)
            mean[:, cols], var[:, cols] = m, v
        return mean, var

    def predict(self, X):
        """Return the modelled standard error, shape ``(n, N_TARGETS)``.

        The posterior mean of sigma^2 is ``exp(mean + var/2)``, so the returned
        standard error keeps the (small) widening implied by the model's own
        uncertainty rather than using the plug-in value.
        """
        mean, var = self._predict_log(X)
        return np.exp((mean + var / 2) / 2)

    def held_out_log_likelihood(self, X, Yerr):
        """Mean predictive log-likelihood of the supplied log-variance data.

        Used to choose the functional form before any response is fitted, so
        the choice cannot be steered by the emulator's acceptance results.
        """
        y, noise = log_variance_targets(Yerr)
        mean, var = self._predict_log(X)
        total = var + noise ** 2
        valid = np.isfinite(y) & np.isfinite(total)
        residual = y[valid] - mean[valid]
        return float(np.mean(-0.5 * (np.log(2 * np.pi * total[valid])
                                     + residual ** 2 / total[valid])))


def rescale(sigma, Yerr, Ycov=None, noise_factors=None):
    """Replace the error amplitude by ``sigma``, keeping the correlations.

    Every measurement quantity is scaled by the same per-target factor, so the
    covariance diagonal still equals the squared error and the box influences
    still reproduce the covariance as their Gram matrix. Only the amplitude
    changes; the estimated correlation structure is untouched.
    """
    sigma = np.asarray(sigma, dtype=float)
    Yerr = np.asarray(Yerr, dtype=float)
    if sigma.shape != Yerr.shape:
        raise ValueError("modelled and measured errors must have the same shape")
    finite = np.isfinite(Yerr)
    if not np.all(np.isfinite(sigma[finite])) or np.any(sigma[finite] <= 0):
        raise ValueError("modelled errors must be positive and finite where measured")
    ratio = np.where(finite, sigma / np.where(finite, Yerr, 1.0), np.nan)
    scaled_cov = scaled_factors = None
    if Ycov is not None:
        Ycov = np.asarray(Ycov, dtype=float)
        scaled_cov = Ycov * ratio[:, :, None] * ratio[:, None, :]
    if noise_factors is not None:
        noise_factors = np.asarray(noise_factors, dtype=float)
        scaled_factors = noise_factors * ratio[:, None, :]
    return np.where(finite, sigma, np.nan), scaled_cov, scaled_factors
