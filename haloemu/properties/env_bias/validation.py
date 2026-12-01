"""Per-cell LOO and untouched-anchor gates, always in absolute ratio units."""

from __future__ import annotations

import numpy as np

from haloemu.core.loo import loo_predict

from .composition import composition_comparison, mass_bin_bias
from .data import (
    N_MASS, N_REQUIRED_MASS, N_REQUIRED_TARGETS, N_TARGETS, THETA_KEYS, target_statistics,
)
from .model import EnvironmentBiasModel, SEED_CV_POLICIES


def run_loo(artifact, bundle, *, test_idx=None, logger=print):
    """Refit every requested cosmology, with no all-data warm start or scaling."""
    shifts = np.full_like(bundle.Y, np.nan)
    raw = np.full_like(bundle.Y, np.nan)
    folds = []
    cross_diagonal = np.full_like(bundle.Y, np.nan)
    smoothed = np.full_like(bundle.Y, np.nan)

    def audit(held, model):
        keep = np.arange(len(bundle.X)) != held
        groups = model.fit_diagnostics()
        for group in groups:
            group["training_imodels"] = bundle.imodels[keep][group.pop("rows")]
        folds.append({"held_imodel": int(bundle.imodels[held]), "groups": groups,
                      "noise_shrinkage": getattr(model, "noise_shrinkage_", 0.),
                      "shrinkage_diagnostics": getattr(model, "shrinkage_diagnostics_", {})})
        shifts[held] = model.last_prediction_["shift"][0]
        raw[held] = model.last_prediction_["raw"][0]
        if getattr(model, "noise_model_", None) is not None:
            # The held cosmology's error comes from a model fitted without it.
            smoothed[held] = np.where(np.isfinite(bundle.Yerr[held]),
                                      model.noise_model_.predict(bundle.X[held:held+1])[0],
                                      np.nan)
        if getattr(model, "shared_noise", False):
            from .residual_covariance import shared_measurement_cross_covariance
            diagnostic = shared_measurement_cross_covariance(
                model, bundle.X[held:held+1], bundle.noise_factors[held])
            cross_diagonal[held] = diagnostic["cross_diagonal"][0]

    def factory():
        return EnvironmentBiasModel(
            variant=artifact.model.variant, n_restarts=artifact.model.n_restarts,
            reconstruction_noise=artifact.model.reconstruction_noise,
            pca_weighted=getattr(artifact.model, "pca_weighted", True),
            mean_truncation_uncertainty=getattr(artifact.model, "mean_truncation_uncertainty", False),
            shared_noise=getattr(artifact.model, "shared_noise", False),
            noise_shrinkage=getattr(artifact.model, "noise_shrinkage", 0.),
            smooth_noise=getattr(artifact.model, "smooth_noise", None),
            theta_keys=getattr(artifact.model, "theta_keys", THETA_KEYS))

    prediction, variance = loo_predict(
        factory, bundle.X, bundle.Y, bundle.Yerr, test_idx=test_idx,
        Ycov=getattr(bundle, "Ycov", None),
        noise_factors=(bundle.noise_factors if getattr(artifact.model, "shared_noise", False) else None),
        extra_fit_data=({"auxiliary_samples": bundle.auxiliary_samples}
                        if getattr(artifact.model, "noise_shrinkage", 0.) in SEED_CV_POLICIES else None),
        warm_start=False, response_blind=True, return_var=True,
        fold_callback=audit, label=artifact.model.variant, logger=logger)
    result = {"prediction": prediction, "variance": variance, "raw_prediction": raw,
            "renormalization_shift": shifts, "folds": folds,
            "policy": f"all {len(bundle.X)} designs including corners; each fold learns scaling, PCA, means and hyperparameters from its own valid training rows; no imputation or response warm start"}
    if getattr(artifact.model, "smooth_noise", None) is not None:
        result["smoothed_measurement_error"] = smoothed
    errors = smoothed if getattr(artifact.model, "smooth_noise", None) is not None else bundle.Yerr
    if getattr(artifact.model, "shared_noise", False):
        comparison_variance = variance + errors**2 - 2*cross_diagonal
        result["shared_noise_diagnostic"] = {
            "prediction_measurement_covariance_diagonal": cross_diagonal,
            "comparison_variance": comparison_variance,
            "z": np.divide(prediction-bundle.Y, np.sqrt(np.where(comparison_variance > 0, comparison_variance, np.nan))),
            "nonpositive_variance_cells": int(np.sum(np.isfinite(bundle.Y) & (comparison_variance <= 0))),
            "formula": "V_prediction + V_measurement - 2 Cov(prediction, measurement)",
            "scope": "post-fit conditional diagnostic with held influences used only after fitting; original handoff acceptance remains separate",
        }
    return result


def constant_loo(Y):
    """Per-target unweighted mean of the other valid design responses."""
    result = np.full_like(Y, np.nan)
    for i in range(len(Y)):
        result[i] = np.nanmean(Y[np.arange(len(Y)) != i], axis=0)
    return result


def per_target_metrics(prediction, variance, Y, Yerr):
    stats = target_statistics(Y, Yerr)
    baseline = constant_loo(Y)
    z = (prediction - Y) / np.sqrt(variance + Yerr ** 2)
    rows = []
    for j in range(N_TARGETS):
        valid = np.isfinite(Y[:, j]) & np.isfinite(z[:, j])
        residual = prediction[valid, j] - Y[valid, j]
        zj = z[valid, j]
        rmse = float(np.sqrt(np.mean(residual ** 2))) if valid.any() else np.nan
        rmsz = float(np.sqrt(np.mean(zj ** 2))) if valid.any() else np.nan
        tail = float(np.mean(abs(zj) > 2)) if valid.any() else np.nan
        rows.append({
            "mass_bin": j // 4, "quartile": j % 4 + 1,
            "required": j < N_REQUIRED_TARGETS, "n_valid": int(stats["count"][j]),
            "n_scored": int(valid.sum()), "loo_rmse": rmse,
            "median_measurement_error": float(stats["noise"][j]),
            "design_spread": float(stats["spread"][j]),
            "constant_baseline_rmse": float(np.sqrt(np.mean(
                (baseline[valid, j] - Y[valid, j]) ** 2))) if valid.any() else np.nan,
            "rms_z": rmsz, "fraction_abs_z_gt_2": tail,
            "max_abs_z": float(np.max(abs(zj))) if valid.any() else np.nan,
            "rmse_over_median_error": rmse / stats["noise"][j],
            "pass_rmse": bool(rmse <= 1.5 * stats["noise"][j]),
            "pass_z": bool(0.7 <= rmsz <= 1.4 and tail < 0.1),
            "beats_design_spread": bool(rmse < stats["spread"][j]),
        })
    return rows, z


def summarize_validation(artifact, bundle, loo, mass_bias):
    """Pure metric reduction, reusable without refitting the stored folds."""
    errors = loo.get("smoothed_measurement_error")
    errors = bundle.Yerr if errors is None else errors
    rows, z = per_target_metrics(loo["prediction"], loo["variance"], bundle.Y, errors)
    anchor = bundle.meta["anchor"]
    predicted, variance = artifact.predict(anchor["X"], return_var=True)
    measured, error = np.asarray(anchor["Y"]), np.asarray(anchor["Yerr"])
    anchor_z = (predicted - measured) / np.sqrt(variance + error ** 2)
    anchor_result = {"prediction": predicted, "variance": variance,
                     "measurement": measured, "measurement_error": error,
                     "residual": predicted - measured, "z": anchor_z,
                     "pass_3sigma": abs(anchor_z) <= 3}
    composed = composition_comparison(predicted, variance, anchor, mass_bias)
    for j, row in enumerate(rows):
        row.update({"anchor_prediction": float(predicted[0, j]),
                    "anchor_measurement": float(measured[0, j]),
                    "anchor_measurement_error": float(error[0, j]),
                    "anchor_emu_std": float(np.sqrt(variance[0, j])),
                    "anchor_z": float(anchor_z[0, j]),
                    "pass_anchor": bool(abs(anchor_z[0, j]) <= 3),
                    "composition_z": float(composed["z"].ravel()[j]),
                    "composition_fractional_residual": float(composed["fractional_residual"].ravel()[j]),
                    "pass_composition_1sigma": bool(composed["pass_1sigma"].ravel()[j]),
                    "pass_composition_3sigma": bool(composed["pass_3sigma"].ravel()[j])})
    all_predictions = np.vstack([loo["prediction"], predicted])
    closure = all_predictions.reshape(-1, N_MASS, 4).mean(axis=2) - 1
    shifts = np.vstack([loo["renormalization_shift"], artifact.model.last_prediction_["shift"]])
    full_scoring = all(row["n_scored"] == row["n_valid"] for row in rows)
    required = rows[:N_REQUIRED_TARGETS]
    gates = {
        "all_designs_scored": full_scoring,
        "rmse": all(row["pass_rmse"] for row in required),
        "z_calibration": all(row["pass_z"] for row in required),
        "beats_constant_E1_E4": all(row["beats_design_spread"] for row in required if row["quartile"] in (1, 4)),
        "anchor": all(row["pass_anchor"] for row in required),
        "sum_rule": bool(np.nanmax(abs(closure)) <= 0.01),
        "composition": all(row["pass_composition_1sigma"] for row in required),
    }
    return {
        "variant": artifact.model.variant, "units": "absolute b_q / b_allenv",
        "per_target": rows, "loo": {**loo, "z": z}, "anchor": anchor_result,
        "composition": composed, "gates": gates, "accepted": all(gates.values()),
        "renormalization": {
            "max_abs_shift_per_target": np.nanmax(abs(shifts), axis=0),
            "rms_shift_per_target": np.sqrt(np.nanmean(shifts ** 2, axis=0)),
            "max_abs_closure_per_bin": np.nanmax(abs(closure), axis=0)},
        "acceptance_scope": f"every quartile in bins 0--{N_REQUIRED_MASS - 1} (log10M<14); bins {N_REQUIRED_MASS}--{N_MASS - 1} reported separately",
        "composition_threshold_note": "within combined error interpreted literally as one combined standard deviation; three-sigma result also reported, never silently substituted",
        "selection_note": "compare variants using design LOO; the anchor is an untouched final check, never a hyperparameter target",
    }


def validate(artifact, bundle, *, registry=None, loo=None, mass_bias=None, logger=print):
    from .model import check_artifact_contract

    check_artifact_contract(getattr(artifact, "meta", None))
    if loo is None:
        loo = run_loo(artifact, bundle, logger=logger)
    if mass_bias is None:
        if registry is None:
            from haloemu.registry import Registry
            registry = Registry()
        mass_bias = mass_bin_bias(registry, bundle.meta["anchor"]["X"][0],
                                  gravity=bundle.meta.get("gravity", "LCDM"),
                                  redshift=bundle.meta.get("redshift", 0.25))
    result = summarize_validation(artifact, bundle, loo, mass_bias)
    artifact.meta["validation"] = result
    return result
