"""Training-noise propagation and shared-seed residual diagnostics.

The training-only decomposition restores measurement-noise covariance
across modes and mass groups in the fixed predictor's error covariance.
Held-out box influences enter only the subsequent comparison diagnostic;
they never change a fit or prediction. Original acceptance and the extra
diagnostic subtracting the common-noise cross term remain separate.
Results are conditional on estimated PCA bases, GP hyperparameters and
noise covariance. No negative comparison variance is clipped here.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from haloemu.core import theta

from .data import N_MASS, N_TARGETS, THETA_KEYS


def gls_prediction_weights(gp, Xn):
    """Weights of the constant-mean-marginalized GP prediction at fixed scales.

    The result has shape (n_query, n_training). Measurement covariance is
    included once, followed by the same numerical and fitted jitter as the
    scalar suite GP. Only training data and query coordinates enter here.
    """
    if gp.kernel != "expsquared" or gp.mean != "constant":
        raise ValueError("shared residual diagnostics require expsquared/constant GPs")
    observation_covariance = getattr(gp, "observation_cov_", None)
    if observation_covariance is None:
        raise ValueError("shared residual diagnostics require fitted dense observation covariance")
    Xn = np.atleast_2d(np.asarray(Xn, dtype=float))
    training = np.asarray(gp._X, dtype=float)
    if Xn.shape[1:] != training.shape[1:] or not np.isfinite(Xn).all():
        raise ValueError("query coordinates do not match the fitted GP")
    length = np.exp(gp.params_["log_ell"])
    amplitude = np.exp(2 * gp.params_["log_amp"])
    distances = np.sum(((training[:, None] - training[None, :]) / length) ** 2, axis=2)
    covariance = amplitude * np.exp(-.5 * distances) + observation_covariance
    covariance[np.diag_indices(len(training))] += (
        gp.jitter_floor ** 2 + np.exp(2 * gp.params_["log_jitter"]))
    factorization = cho_factor(covariance, lower=True)
    inverse_one = cho_solve(factorization, np.ones(len(training)))
    precision = float(inverse_one.sum())
    distances = np.sum(((Xn[:, None] - training[None, :]) / length) ** 2, axis=2)
    cross = amplitude * np.exp(-.5 * distances)
    weights = cho_solve(factorization, cross.T).T
    remainder = 1. - cross @ inverse_one
    return weights + remainder[:, None] * (inverse_one / precision)[None, :]


def normalization_jacobian(raw_mean):
    """The derivative of each predicted quartet divided by its own mean."""
    raw_mean = np.asarray(raw_mean, dtype=float)
    if raw_mean.ndim != 2 or raw_mean.shape[1] != N_TARGETS or not np.isfinite(raw_mean).all():
        raise ValueError(f"raw ratio means must have shape (n_query, {N_TARGETS}) and be finite")
    quartets = raw_mean.reshape(-1, N_MASS, 4)
    scales = quartets.mean(axis=2)
    if np.any(scales <= 1e-8):
        raise ValueError("quartile mean must be positive and away from zero")
    jacobian = np.zeros((len(raw_mean), N_TARGETS, N_TARGETS))
    for mass in range(N_MASS):
        columns = slice(4 * mass, 4 * mass + 4)
        jacobian[:, columns, columns] = (
            np.eye(4)[None] / scales[:, mass, None, None]
            - quartets[:, mass, :, None] / (4 * scales[:, mass, None, None] ** 2))
    return jacobian


def prediction_noise_terms(model, X):
    """Pure training-only noise decomposition of the fixed raw predictor.

    Returns ``raw_noise_factors`` (n_query,B,N_TARGETS) and
    ``independent_noise_covariance`` (n_query,N_TARGETS,N_TARGETS), the measurement-noise
    contribution already present in the independent scalar-mode posterior
    covariance plus the discarded sample-mean term. No prediction method
    or held-out response is called. Replacing the latter covariance by the
    raw factors' Gram restores physical cross-mode and cross-group noise
    for this fixed estimator; it does not estimate basis uncertainty.
    """
    if not getattr(model, "shared_noise", False):
        raise ValueError("shared residual diagnostics require shared_noise=True")
    if not getattr(model, "mean_truncation_uncertainty", False):
        raise ValueError("shared residual diagnostics require marginalized mean/truncation uncertainty")
    if not model.groups_:
        raise ValueError("shared residual diagnostics require a fitted model")
    X = theta.as_matrix(X, getattr(model, "theta_keys", THETA_KEYS))
    raw_factors = None
    independent_noise = np.zeros((len(X), N_TARGETS, N_TARGETS))
    covered = np.zeros(N_TARGETS, dtype=bool)
    for group in model.groups_:
        columns, engine = np.asarray(group["columns"]), group["engine"]
        if covered[columns].any():
            raise ValueError("model target groups overlap")
        covered[columns] = True
        if getattr(engine, "transform_", "none") != "none":
            raise ValueError("environment residual diagnostics require untransformed signed targets")
        Xn = (X - group["x_mean"]) / group["x_std"]
        if model.variant == "per_target":
            coefficient_factors = np.asarray(engine.noise_factors_, dtype=float)
            basis = np.eye(len(columns))
            discarded = None
        else:
            coefficient_factors = np.asarray(engine.coeff_noise_factors_, dtype=float)
            basis = engine.components_ / engine.weights_[None, :]
            projection = ((engine.components_.T @ engine.components_)
                          * engine.weights_[None, :] / engine.weights_[:, None])
            discarded = np.eye(len(columns)) - projection
        if (coefficient_factors.ndim != 3
                or coefficient_factors.shape[2] != len(engine.gps_)
                or not np.isfinite(coefficient_factors).all()):
            raise ValueError("model is missing finite fitted shared-noise factors")
        n_boxes = coefficient_factors.shape[1]
        if raw_factors is None:
            raw_factors = np.zeros((len(X), n_boxes, N_TARGETS))
        if raw_factors.shape[1] != n_boxes:
            raise ValueError("model groups use different shared-box axes")
        coefficient_influence = []
        for mode, gp in enumerate(engine.gps_):
            factors = coefficient_factors[:, :, mode]
            if len(factors) != len(gp._X):
                raise ValueError("coefficient factors do not match fitted training rows")
            weights = gls_prediction_weights(gp, Xn)
            coefficient_influence.append(weights @ factors)
        coefficient_influence = np.stack(coefficient_influence, axis=2)
        group_factors = coefficient_influence @ basis
        # This is the measurement-noise contribution already represented
        # by independent scalar posterior variances, conditional on scales.
        group_independent_noise = np.einsum(
            "ki,mk,kj->mij", basis, np.sum(coefficient_influence ** 2, axis=1), basis)
        if discarded is not None:
            if "noise_factors" not in group:
                raise ValueError("PCA diagnostics need group['noise_factors'] for the discarded sample mean")
            target_factors = np.asarray(group["noise_factors"], dtype=float)
            if target_factors.shape != (coefficient_factors.shape[0], n_boxes, len(columns)) or not np.isfinite(target_factors).all():
                raise ValueError("group target factors do not match the fitted rows and columns")
            discarded_influence = target_factors.mean(axis=0) @ discarded.T
            group_factors += discarded_influence[None]
            stored_discarded_mean = group.get("uncertainty_diagnostics", {}).get("discarded_mean_covariance")
            if stored_discarded_mean is None:
                raise ValueError("PCA diagnostics need the included discarded-mean covariance")
            group_independent_noise += np.asarray(stored_discarded_mean)[None]
        raw_factors[:, :, columns] = group_factors
        independent_noise[:, columns[:, None], columns[None, :]] = group_independent_noise
    if not covered.all():
        raise ValueError(f"fitted model groups do not cover all {N_TARGETS} targets")
    return {"raw_noise_factors": raw_factors,
            "independent_noise_covariance": independent_noise}


def shared_measurement_cross_covariance(model, X, held_noise_factors):
    """Cross covariance between a fixed latent prediction and held measurement.

    A single query accepts held factors (B,N_TARGETS); multiple queries require
    (n_query,B,N_TARGETS). Factor columns must follow the same verified IC-seed
    order as training. Entire missing held targets may be NaN across B.
    They affect only their measurement columns, never the fitted predictor.

    ``cross_diagonal`` enters the additional comparison diagnostic as
    V_latent + V_measured - 2*cross_diagonal. Its validity is conditional on
    the latent covariance approximation; negative results must be flagged,
    never clipped or used to rescale original acceptance statistics.
    """
    X = theta.as_matrix(X, getattr(model, "theta_keys", THETA_KEYS))
    held = np.asarray(held_noise_factors, dtype=float)
    if held.ndim == 2 and len(X) == 1:
        held = held[None]
    if held.ndim != 3 or held.shape[0] != len(X) or held.shape[2] != N_TARGETS:
        raise ValueError(f"held noise factors require (n_query, B, {N_TARGETS}), or (B, {N_TARGETS}) for one query")
    finite = np.isfinite(held)
    if np.isinf(held).any() or np.any(finite.any(axis=1) != finite.all(axis=1)):
        raise ValueError("missing held target factors must be NaN across every box")
    terms = prediction_noise_terms(model, X)
    raw_factors, independent_noise = terms["raw_noise_factors"], terms["independent_noise_covariance"]
    shrinkage = getattr(model, "noise_shrinkage_", 0.)
    if shrinkage > 0:
        from .noise_regularization import align_held_factors
        raw_factors, held = align_held_factors(
            raw_factors, held, shrinkage, n_train=model.n_noise_designs_)
    if held.shape != raw_factors.shape:
        raise ValueError("held and fitted noise factors use different shared-box axes")
    raw_mean, _ = model.predict_raw(X)
    jacobian = normalization_jacobian(raw_mean)
    prediction_factors = np.einsum("mbj,mij->mbi", raw_factors, jacobian)
    cross = np.einsum("mbi,mbj->mij", prediction_factors, held)
    prediction_noise = np.einsum("mbi,mbj->mij", prediction_factors, prediction_factors)
    independent_noise = jacobian @ independent_noise @ np.swapaxes(jacobian, 1, 2)
    difference = prediction_factors - held
    comparison_noise = np.einsum("mbi,mbj->mij", difference, difference)
    return {
        "cross_covariance": cross,
        "cross_diagonal": np.diagonal(cross, axis1=1, axis2=2),
        "normalized_prediction_noise_factors": prediction_factors,
        "raw_prediction_noise_factors": raw_factors,
        "prediction_noise_covariance": prediction_noise,
        "independent_mode_prediction_noise_covariance": independent_noise,
        "cross_mode_prediction_noise_covariance_correction": prediction_noise - independent_noise,
        "shared_noise_comparison_covariance": comparison_noise,
        "held_measurement_variance": np.sum(held ** 2, axis=1),
        "limitations": (
            "Post-fit, fixed-basis and fixed-hyperparameter mean-noise propagation; "
            "the signal prior remains independent across PCA modes and groups, "
            "and basis/hyperparameter/noise-covariance estimation uncertainty is omitted. "
            "No anchor correction, prediction change, or acceptance change is applied."
        ),
    }
