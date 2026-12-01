"""Suite GPs for signed ratios, with a constraint applied at prediction.

Raw measured ratios enter the fit unchanged. Each GP/PCA group discards only
rows missing one of its own targets and learns theta scaling from those rows.
PCA uses the supplied joint measurement covariance (schema-v3 exports), and
diagonal measurement errors when a bundle carries none. Targets follow the
44-target contract of 2026-10-03; artifacts fitted to the superseded
36-target data raise StaleArtifactError instead of predicting.
No covariance matrix of the constrained four-vector is ever inverted.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from haloemu.core import theta
from haloemu.core.artifact import ArtifactIO
from haloemu.core.emulator import PCAGPEmulator, PerBinGPEmulator

from .data import (
    DATA_CONTRACT, GRAVITIES, N_MASS, N_QUARTILES, N_REQUIRED_MASS,
    N_REQUIRED_TARGETS, N_TARGETS, STALE_ARTIFACT_NOTE, THETA_KEYS, theta_keys_for,
)

VARIANTS = ("per_target", "global_pca", "mass_pca")
MODEL_VARIANTS = VARIANTS + ("regional_pca",)
SEED_CV_POLICIES = ("seed_cv", "seed_cv_quadratic")
# The public training default, documented by the suite's restart audit.
N_RESTARTS = 10


class StaleArtifactError(ValueError):
    """An environment-bias artifact was built under a superseded data contract."""


def check_artifact_contract(meta, *, what="environment-bias artifact"):
    """Refuse artifacts whose targets do not follow the current data contract.

    Pre-2026-10-03 artifacts were fitted to 36 targets (nine raw 0.25-dex
    bins) and carry no ``data_contract``; evaluating them with the 44-target
    code would silently mix contracts, so they fail here instead.
    """
    contract = (meta or {}).get("data_contract") or {}
    if (contract.get("id") != DATA_CONTRACT["id"]
            or (meta or {}).get("mass_bin_count") != N_MASS):
        raise StaleArtifactError(
            f"{what} was built under data contract {contract.get('id', '<none: pre-2026-10-03>')!r} "
            f"with mass_bin_count={(meta or {}).get('mass_bin_count')}; the current contract is "
            f"{DATA_CONTRACT['id']!r} ({N_MASS} bins, {N_TARGETS} targets). {STALE_ARTIFACT_NOTE} "
            "Load with allow_stale=True only to inspect its metadata.")


def renormalize(mean, covariance):
    """Map rho to rho/mean_q(rho), propagating the *raw* covariance.

    The Jacobian includes the random denominator and all cross-quartile
    terms. Its common direction is null, so every output quartet has rank
    at most three. Negative and zero individual ratios remain permissible.
    """
    values = np.asarray(mean, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    if values.ndim != 2 or values.shape[1] != N_TARGETS:
        raise ValueError(f"ratio mean must have shape (n, {N_TARGETS})")
    if cov.shape != (len(values), N_TARGETS, N_TARGETS):
        raise ValueError(f"ratio covariance must have shape (n, {N_TARGETS}, {N_TARGETS})")
    if not np.isfinite(values).all() or not np.isfinite(cov).all():
        raise ValueError("non-finite ratio prediction or covariance")
    groups = values.reshape(-1, N_MASS, N_QUARTILES)
    scale = groups.mean(axis=2)
    if np.any(scale <= 1e-8):
        raise ValueError("quartile mean must be positive and away from zero")
    result = (groups / scale[:, :, None]).reshape(values.shape)
    jac = np.zeros_like(cov)
    for m in range(N_MASS):
        sl = slice(4 * m, 4 * m + 4)
        jac[:, sl, sl] = (np.eye(4)[None] / scale[:, m, None, None]
                         - groups[:, m, :, None]
                         / (4 * scale[:, m, None, None] ** 2))
    mapped = jac @ cov @ np.swapaxes(jac, 1, 2)
    mapped = (mapped + np.swapaxes(mapped, 1, 2)) / 2
    return result, mapped


def choose_components(Y, Yerr, *, max_components, reconstruction_noise=0.5,
                      weighted=True):
    """Smallest PCA meeting the specified per-column rms/SEM threshold.

    The criterion uses each row's own SEM and is recomputed inside every
    fold, without its held-out responses. The fixed-fraction rank bounds
    are caps, not assertions that the *raw* measured covariance has that rank.
    """
    weights = 1.0 / np.median(Yerr, axis=0) if weighted else np.ones(Y.shape[1])
    residual = Y - Y.mean(axis=0)
    weighted = residual * weights
    _, _, vt = np.linalg.svd(weighted, full_matrices=False)
    cap = min(max_components, len(vt))
    for k in range(1, cap + 1):
        reconstructed = (weighted @ vt[:k].T) @ vt[:k] / weights
        rms = np.sqrt(np.mean(((residual - reconstructed) / Yerr) ** 2, axis=0))
        if np.all(rms <= reconstruction_noise):
            break
    return k, {"n_components": k, "max_components": max_components,
               "reconstruction_rms_over_sem": rms,
               "reconstruction_noise_threshold": reconstruction_noise,
               "reconstruction_pass": bool(np.all(rms <= reconstruction_noise))}


class EnvironmentBiasModel(ArtifactIO):
    """Suite-engine variants accepting raw theta for fold safety."""

    def __init__(self, *, variant="mass_pca", n_restarts=N_RESTARTS,
                 reconstruction_noise=0.5, pca_weighted=True,
                 mean_truncation_uncertainty=False, shared_noise=False,
                 noise_shrinkage=0.0, smooth_noise=None, theta_keys=THETA_KEYS):
        if variant not in MODEL_VARIANTS:
            raise ValueError(f"variant must be one of {MODEL_VARIANTS}")
        if not 0 < reconstruction_noise <= 1:
            raise ValueError("reconstruction_noise must be in (0, 1]")
        self.variant = variant
        self.n_restarts = int(n_restarts)
        self.reconstruction_noise = float(reconstruction_noise)
        self.pca_weighted = bool(pca_weighted)
        self.mean_truncation_uncertainty = bool(mean_truncation_uncertainty)
        self.shared_noise = bool(shared_noise)
        if self.shared_noise and not self.mean_truncation_uncertainty:
            raise ValueError("shared-noise environment fits require mean_truncation_uncertainty=True")
        if noise_shrinkage not in SEED_CV_POLICIES:
            if isinstance(noise_shrinkage, (bool, np.bool_)):
                raise ValueError("noise_shrinkage must be in [0,1] or a supported seed CV policy")
            noise_shrinkage = float(noise_shrinkage)
            if not np.isfinite(noise_shrinkage) or not 0 <= noise_shrinkage <= 1:
                raise ValueError("noise_shrinkage must be in [0,1] or a supported seed CV policy")
        if noise_shrinkage != 0 and not self.shared_noise:
            raise ValueError("noise regularization requires shared_noise=True")
        self.noise_shrinkage = noise_shrinkage
        if smooth_noise is not None:
            from .smooth_noise import FORMS
            if smooth_noise not in FORMS:
                raise ValueError(f"smooth_noise must be None or one of {FORMS}")
        self.smooth_noise = smooth_noise
        if tuple(theta_keys) not in {theta_keys_for(g) for g in GRAVITIES}:
            raise ValueError(f"theta_keys must be one of {[theta_keys_for(g) for g in GRAVITIES]}")
        self.theta_keys = tuple(theta_keys)
        self.groups_ = []

    def fit(self, X, Y, Yerr, *, Ycov=None, noise_factors=None,
            auxiliary_samples=None):
        keys = getattr(self, "theta_keys", THETA_KEYS)
        X = theta.as_matrix(X, keys)
        Y, Yerr = np.asarray(Y, dtype=float), np.asarray(Yerr, dtype=float)
        if Y.shape != (len(X), N_TARGETS) or Yerr.shape != Y.shape:
            raise ValueError(f"environment bias training requires (n, {N_TARGETS}) targets/errors")
        if (np.isinf(Y).any() or np.isinf(Yerr).any()
                or not np.array_equal(np.isnan(Y), np.isnan(Yerr))
                or np.any(Yerr[np.isfinite(Yerr)] <= 0)):
            raise ValueError("targets/errors must have matching NaN masks and positive finite SEMs")
        if Ycov is not None:
            Ycov = np.asarray(Ycov, dtype=float)
            if Ycov.shape != (len(X), N_TARGETS, N_TARGETS):
                raise ValueError(f"measurement covariance must have shape (n, {N_TARGETS}, {N_TARGETS})")
            diagonal = np.diagonal(Ycov, axis1=1, axis2=2)
            if not np.allclose(diagonal, Yerr**2, rtol=1e-9, atol=1e-15, equal_nan=True):
                raise ValueError("measurement covariance diagonal must equal Yerr squared")
        if self.shared_noise:
            if noise_factors is None:
                raise ValueError("shared-noise fitting requires verified aligned box influences")
            noise_factors = np.asarray(noise_factors, dtype=float)
            if noise_factors.ndim != 3 or noise_factors.shape[::2] != (len(X), N_TARGETS):
                raise ValueError(f"noise factors must have shape (n, n_box, {N_TARGETS})")
        elif noise_factors is not None:
            raise ValueError("noise factors require shared_noise=True")
        self.noise_shrinkage_ = 0.0
        self.shrinkage_diagnostics_ = {"method": "fixed", "alpha": 0.0}
        if self.shared_noise:
            self.n_noise_seeds_ = noise_factors.shape[1]
            self.n_noise_designs_ = len(X)
            self.noise_shrinkage_ = self.noise_shrinkage
            if self.noise_shrinkage in SEED_CV_POLICIES:
                from .noise_regularization import choose_quadratic_shrinkage, choose_shrinkage
                samples = np.asarray(auxiliary_samples, dtype=float)
                if samples.shape != (len(X), self.n_noise_seeds_, N_MASS, 5):
                    raise ValueError(f"seed CV requires auxiliary_samples with shape (n, n_box, {N_MASS}, 5)")
                means = samples.mean(axis=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    ratios = means[:, :, :4] / means[:, :, 4:]
                    expected_factors = ((samples[:, :, :, :4]
                        - ratios[:, None] * samples[:, :, :, 4:])
                        / means[:, None, :, 4:])
                expected_factors -= expected_factors.mean(axis=1, keepdims=True)
                expected_factors = expected_factors.reshape(noise_factors.shape) / np.sqrt(
                    self.n_noise_seeds_ * (self.n_noise_seeds_-1))
                mask = np.isfinite(Y)
                if (not np.allclose(ratios.reshape(Y.shape)[mask], Y[mask], rtol=1e-10, atol=1e-12)
                        or not np.allclose(expected_factors.transpose(0,2,1)[mask],
                                           noise_factors.transpose(0,2,1)[mask], rtol=1e-9, atol=1e-12)):
                    raise ValueError("auxiliary bias samples disagree with training ratios/noise factors")
                selector = (choose_quadratic_shrinkage
                            if self.noise_shrinkage == "seed_cv_quadratic" else choose_shrinkage)
                self.noise_shrinkage_, self.shrinkage_diagnostics_ = selector(samples, mask)
            else:
                self.shrinkage_diagnostics_ = {"method": "fixed", "alpha": self.noise_shrinkage_}
        # The smooth noise model replaces the amplitude of the five-box error
        # by a pooled estimate; it is fitted on these training rows only, sees
        # no response value, and preserves every measured correlation.
        self.noise_model_ = None
        if self.smooth_noise is not None:
            from .smooth_noise import SmoothNoiseModel, rescale
            self.noise_model_ = SmoothNoiseModel(
                form=self.smooth_noise, n_restarts=self.n_restarts,
                theta_keys=keys).fit(X, Yerr)
            Yerr, Ycov, noise_factors = rescale(
                self.noise_model_.predict(X), Yerr, Ycov, noise_factors)
        if self.shared_noise and self.noise_shrinkage_ > 0:
            from .noise_regularization import expand_noise_factors
            noise_factors = expand_noise_factors(noise_factors, self.noise_shrinkage_)
        if self.variant == "per_target":
            columns = [np.array([j]) for j in range(N_TARGETS)]
        elif self.variant == "global_pca":
            columns = [np.arange(N_TARGETS)]
        elif self.variant == "regional_pca":
            # One PCA over the required bins (log10M < 14), per-bin above.
            columns = [np.arange(N_REQUIRED_TARGETS)] + [
                np.arange(4*m, 4*m+4) for m in range(N_REQUIRED_MASS, N_MASS)]
        else:
            columns = [np.arange(4 * m, 4 * m + 4) for m in range(N_MASS)]
        self.groups_ = []
        for cols in columns:
            rows = np.flatnonzero(np.isfinite(Y[:, cols]).all(axis=1))
            if len(rows) < 3:
                raise ValueError(f"fewer than three complete training rows for targets {cols.tolist()}")
            Xn, mu, std = theta.standardize(X[rows], keys)
            values, errors = Y[np.ix_(rows, cols)], Yerr[np.ix_(rows, cols)]
            covariance = None if Ycov is None else Ycov[np.ix_(rows, cols, cols)]
            factors = (None if noise_factors is None else
                       noise_factors[np.ix_(rows, np.arange(noise_factors.shape[1]), cols)])
            if covariance is not None:
                if (not np.isfinite(covariance).all()
                        or not np.allclose(covariance, covariance.swapaxes(1, 2), atol=1e-14)
                        or np.linalg.eigvalsh(covariance).min() < -1e-12):
                    raise ValueError("valid targets require finite symmetric positive-semidefinite covariance")
            hyper = dict(kernel="expsquared", mean="constant", transform="none",
                         n_restarts=self.n_restarts)
            if self.variant == "per_target":
                engine = PerBinGPEmulator(**hyper)
                details = {"n_components": None}
            else:
                k, details = choose_components(
                    values, errors, max_components=3 * len(cols) // 4,
                    reconstruction_noise=self.reconstruction_noise,
                    weighted=self.pca_weighted)
                engine = PCAGPEmulator(n_components=k, weighted=self.pca_weighted, **hyper)
            fit_kw = {"Ycov": covariance} if covariance is not None and self.variant != "per_target" else {}
            if factors is not None:
                if not np.isfinite(factors).all() or not np.allclose(factors.sum(axis=1), 0, atol=1e-10):
                    raise ValueError("shared noise factors must be finite and centered in each fitted group")
                gram = np.einsum("nbj,nbk->njk", factors, factors)
                if covariance is not None and not np.allclose(gram, covariance, rtol=1e-9, atol=1e-14):
                    raise ValueError("shared noise factors disagree with joint measurement covariance")
                fit_kw = {"noise_factors": factors}
            engine.fit(Xn, values, errors, **fit_kw)
            if not all(gp.converged_ for gp in engine.gps_):
                raise RuntimeError("environment GP fit fell back after all restarts diverged")
            group = {"columns": cols, "rows": rows, "x_mean": mu, "x_std": std,
                     "engine": engine, "measurement_covariance":
                     "joint" if covariance is not None else "diagonal",
                     "shared_noise": self.shared_noise, **details}
            if factors is not None:
                group["noise_factors"] = factors
            if self.mean_truncation_uncertainty:
                from .uncertainty import constant_mean_state, truncation_uncertainty
                group["mean_states"] = [constant_mean_state(gp) for gp in engine.gps_]
                if self.variant != "per_target":
                    group["truncation_covariance"], group["uncertainty_diagnostics"] = truncation_uncertainty(engine, values, errors, Ycov=covariance, noise_factors=factors)
            self.groups_.append(group)
        return self

    def predict_raw(self, X):
        """Unconstrained means and latent covariance in absolute ratio units."""
        X = theta.as_matrix(X, getattr(self, "theta_keys", THETA_KEYS))
        if not self.groups_:
            raise RuntimeError("environment model has not been fitted")
        covered = np.sort(np.concatenate([g["columns"] for g in self.groups_]))
        if not np.array_equal(covered, np.arange(N_TARGETS)):
            raise StaleArtifactError(
                f"environment model was fitted to {len(covered)} targets; the current "
                f"contract has {N_TARGETS}. {STALE_ARTIFACT_NOTE}")
        mean = np.empty((len(X), N_TARGETS))
        covariance = np.zeros((len(X), N_TARGETS, N_TARGETS))
        for group in self.groups_:
            cols, engine = group["columns"], group["engine"]
            Xn = (X - group["x_mean"]) / group["x_std"]
            mean[:, cols] = engine.predict(Xn)
            covariance[:, cols[:, None], cols[None, :]] = engine.predict_cov(Xn)
            if getattr(self, "mean_truncation_uncertainty", False):
                from .uncertainty import constant_mean_correction
                corrections = [constant_mean_correction(gp, state, Xn)
                               for gp, state in zip(engine.gps_, group["mean_states"])]
                delta, extra = (np.stack(items, axis=1) for items in zip(*corrections))
                basis = (np.eye(len(cols)) if self.variant == "per_target"
                         else engine.components_ / engine.weights_[None, :])
                mean[:, cols] += delta @ basis
                addition = np.einsum("ki,nk,kj->nij", basis, extra, basis)
                addition += group.get("truncation_covariance", 0)
                covariance[:, cols[:, None], cols[None, :]] += addition
        if getattr(self, "shared_noise", False):
            from .residual_covariance import prediction_noise_terms
            terms = prediction_noise_terms(self, X)
            factors = terms["raw_noise_factors"]
            covariance += (np.einsum("nbi,nbj->nij", factors, factors)
                           - terms["independent_noise_covariance"])
            covariance = (covariance + covariance.swapaxes(1, 2))/2
        return mean, covariance

    def predict(self, X, *, return_var=False):
        raw, cov = self.predict_raw(X)
        mean, covariance = renormalize(raw, cov)
        self.last_prediction_ = {"raw": raw, "shift": mean - raw}
        var = np.maximum(np.diagonal(covariance, axis1=1, axis2=2), 0)
        return (mean, var) if return_var else mean

    def predict_cov(self, X):
        raw, cov = self.predict_raw(X)
        return renormalize(raw, cov)[1]

    def fit_diagnostics(self):
        return [{**{k: v for k, v in g.items() if k not in ("engine", "mean_states", "noise_factors")},
                 "fitted_jitter": [float(np.exp(gp.params_["log_jitter"]))
                                   for gp in g["engine"].gps_],
                 "jitter_floor": [gp.jitter_floor for gp in g["engine"].gps_]}
                for g in self.groups_]


class EnvironmentBiasArtifact(ArtifactIO):
    """Scratch artifact; raw theta -> flattened mass-major ratios and variance."""

    def __init__(self, model, bundle):
        self.model = model
        self.theta_keys = tuple(bundle.theta_keys)
        self.coord, self.coord_name = bundle.coord.copy(), "mass_bin_quartile_index"
        _, self.x_mean, self.x_std = theta.standardize(bundle.X, self.theta_keys)
        self.theta_min, self.theta_max = bundle.X.min(axis=0), bundle.X.max(axis=0)
        self.meta = deepcopy(bundle.meta)
        self.meta["support_notes"] = [s for s in self.meta["support_notes"]
                                      if not s.startswith("Session 1")]
        self.meta.update({
            "variant": model.variant, "n_restarts": model.n_restarts,
            "kernel": "expsquared", "mean": "constant", "transform": "none",
            "reconstruction_noise": model.reconstruction_noise,
            "pca_weighted": model.pca_weighted,
            "mean_truncation_uncertainty": model.mean_truncation_uncertainty,
            "shared_noise": model.shared_noise,
            "noise_regularization": {
                "policy": getattr(model, "noise_shrinkage", 0.),
                "alpha": getattr(model, "noise_shrinkage_", 0.),
                "selection": getattr(model, "shrinkage_diagnostics_", {}),
                "formula": "(1-alpha)*shared_Gram + alpha*blockdiag(per-cosmology joint covariance)",
                "scope": "marginal target covariance unchanged; seed-CV selection uses training cosmologies only",
            },
            "fit_diagnostics": model.fit_diagnostics(),
            "theta_bounds": {"min": self.theta_min, "max": self.theta_max},
            "noise_model": {
                "measurement": "heteroscedastic Yerr squared, entered once",
                "joint_measurement_covariance": "unavailable; diagonal approximation",
                "engine_jitter": "suite fitted model-discrepancy jitter plus numerical floor 1e-6",
                "predictive_variance": "latent retained GP modes; excludes observation noise",
                "pca_limitations": "conditional on fitted basis; omitted modes bounded by training reconstruction test",
            },
            "constraint": {"formula": "rho_q / mean_q(rho)",
                           "stage": "after fitting and raw covariance propagation",
                           "error_map": "full normalization Jacobian J C J^T",
                           "rank_per_quartet_max": 3},
        })
        if model.mean_truncation_uncertainty:
            self.meta["noise_model"].update({
                "predictive_variance": "latent GP plus marginalized constant mean, noise-subtracted discarded signal and discarded sample-mean uncertainty; no query observation noise",
                "pca_limitations": "conditional on fitted basis and GP covariance hyperparameters; diagonal and independent design-noise approximation; shared-seed covariance unavailable",
                "mean_reference": "https://gaussianprocess.org/gpml/chapters/RW2.pdf equation 2.42",
            })
        if getattr(bundle, "Ycov", None) is not None:
            self.meta["noise_model"]["joint_measurement_covariance"] = (
                "full cross-target ratio covariance propagated from verified per-box bias influences; "
                "PCA modes and cosmology rows still modeled independently")
            self.meta["noise_model"]["pca_limitations"] = (
                "conditional on fitted basis and GP covariance hyperparameters; joint target "
                "measurement covariance retained in projected mode errors; between-mode and "
                "cross-cosmology noise correlations not fitted")
        if model.shared_noise:
            self.meta["noise_model"].update({
                "measurement": "design-only joint noise Gram from aligned verified IC seeds; marginal SEM entered exactly once",
                "joint_measurement_covariance": "verified full cross-target ratio covariance; cross-cosmology noise retained within scalar mode likelihoods and full cross-mode/group measurement noise propagated into prediction errors",
                "cross_cosmology_noise": "retained within each scalar GP; empirical covariance rank at most Nbox-1",
                "pca_limitations": "conditional on fitted PCA and GP scales; between-mode noise correlations and finite-box covariance-estimation uncertainty not marginalized",
                "predictive_variance": "latent population-response uncertainty with correlated training noise and marginalized constant mean; shared-box discarded-mean uncertainty",
                "cross_mode_noise": "fixed-estimator error covariance replaces independent-mode prediction-noise terms by the full shared-box influence Gram, including cross-mass and retained/discarded correlations",
            })
            self.meta["noise_model"]["pca_limitations"] = (
                "conditional on fitted basis, covariance hyperparameters and empirical noise covariance; "
                "scalar mode likelihoods remain separate, while prediction errors retain shared measurement "
                "noise across modes; finite-box covariance-estimation uncertainty not marginalized")

    @staticmethod
    def load(path, *, allow_stale=False):
        """Unpickle, refusing artifacts built under a superseded data contract.

        ``allow_stale=True`` returns a stale artifact for metadata inspection
        only; its ``predict`` still refuses to run.
        """
        artifact = ArtifactIO.load(path)
        if not allow_stale:
            check_artifact_contract(getattr(artifact, "meta", None), what=str(path))
        return artifact

    def _theta(self, values):
        check_artifact_contract(self.meta)
        X = theta.as_matrix(values, self.theta_keys)
        if np.any(X < self.theta_min - 1e-12) or np.any(X > self.theta_max + 1e-12):
            raise ValueError("theta outside the environment emulator's training design box")
        return X

    def predict(self, theta, *, return_var=False, seed_debias=None, shared_phase=True):
        """Ratios (and variance). An emulator that carries the shared-phase
        term (``shared_phase.attach_shared_phase``) adds it to the variance;
        ``shared_phase=False`` returns the variance without it, for
        comparisons with boxes that share the five design phases."""
        result = self.model.predict(self._theta(theta), return_var=return_var)
        if not return_var:
            return result
        mean, var = result
        extra = getattr(self, "shared_phase_covariance", None)
        if shared_phase and extra is not None:
            var = var + np.diag(extra)[None, :]
        return mean, var

    def predict_cov(self, theta, *, seed_debias=None, shared_phase=True):
        covariance = self.model.predict_cov(self._theta(theta))
        extra = getattr(self, "shared_phase_covariance", None)
        if shared_phase and extra is not None:
            covariance = covariance + extra[None]
        return covariance


def build_emulator(bundle, **hyper):
    if np.any(np.asarray(bundle.imodels) <= 0):
        raise ValueError("held-out anchors cannot enter environment model training")
    gravity = bundle.meta.get("gravity", "LCDM")
    if gravity not in GRAVITIES or tuple(bundle.theta_keys) != theta_keys_for(gravity):
        raise ValueError(f"environment theta order must be {theta_keys_for('LCDM')} for LCDM "
                         f"or {theta_keys_for('fRn1')} for fRn1")
    contract = bundle.meta.get("data_contract") or {}
    if contract.get("id") != DATA_CONTRACT["id"] or bundle.meta.get("mass_bin_count") != N_MASS:
        raise StaleArtifactError(
            f"training bundle follows data contract {contract.get('id')!r}; build requires "
            f"{DATA_CONTRACT['id']!r} ({N_MASS} bins, {N_TARGETS} targets)")
    hyper.setdefault("theta_keys", tuple(bundle.theta_keys))
    fit_kw = {"Ycov": bundle.Ycov} if getattr(bundle, "Ycov", None) is not None else {}
    if hyper.get("shared_noise", False):
        if not bundle.meta.get("simulation_seed_pairing", {}).get("verified", False):
            raise ValueError("shared-noise training requires verified IC seed pairing across designs")
        fit_kw["noise_factors"] = bundle.noise_factors
    if hyper.get("noise_shrinkage") in SEED_CV_POLICIES:
        fit_kw["auxiliary_samples"] = getattr(bundle, "auxiliary_samples", None)
    model = EnvironmentBiasModel(**hyper).fit(bundle.X, bundle.Y, bundle.Yerr, **fit_kw)
    return EnvironmentBiasArtifact(model, bundle)
