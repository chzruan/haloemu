"""Seed-paired difference emulator of the f(R) environment-quartile bias ratios.

The fRn1 prediction is composed as

    rho_q^fR(theta5) = rho_q^LCDM(theta4) + Delta_q(theta5),

where the LCDM part is the accepted LCDM emulator and Delta_q is a Gaussian
process over (Omega_m, h, n_s, S_8, log10|f_R0|) trained on the per-design
difference of the two gravities' ratios. Every design of one gravity shares
its five initial phases, box by box, with the same design of the other
gravity (halocat review 2, R7), so the difference is formed box by box: its
error is the paired per-box influence ``f_fR - f_LCDM``, about 0.3-0.7 of the
unpaired error. A difference rather than a quotient because rho_E1 crosses
zero in mass bin 4, where a quotient is ill-conditioned.

The exact sum rule of the ratios (mean over quartiles = 1 in every bin)
becomes ``mean_q Delta_q = 0``; the emulator projects every prediction onto
that constraint (additive projection) and maps its covariance accordingly.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
from pathlib import Path

import numpy as np

from haloemu.core import theta
from haloemu.core.artifact import ArtifactIO
from haloemu.core.loo import loo_predict

from .data import (
    DATA_CONTRACT, FRN1_THETA_KEYS, N_MASS, N_QUARTILES, N_TARGETS, THETA_KEYS,
)
from .model import (
    EnvironmentBiasArtifact, EnvironmentBiasModel, StaleArtifactError, check_artifact_contract,
)

#: Fixed before any outcome was seen (2026-10-05): the candidate's recipe on
#: the paired difference; no shared-seed noise term, joint paired covariance.
DIFFERENCE_HYPER = {"variant": "mass_pca", "n_restarts": 10, "reconstruction_noise": 1.0,
                    "pca_weighted": True, "mean_truncation_uncertainty": True,
                    "shared_noise": False}

_BLOCK = np.eye(N_QUARTILES) - np.full((N_QUARTILES, N_QUARTILES), 1.0 / N_QUARTILES)
PROJECTION = np.kron(np.eye(N_MASS), _BLOCK)      # (N_TARGETS, N_TARGETS), symmetric, idempotent


def project_additive(mean, covariance):
    """Remove the quartile mean of every bin; map the covariance by the same projection."""
    mean = np.asarray(mean, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    projected_mean = mean @ PROJECTION.T
    projected_cov = np.einsum("ij,njk,lk->nil", PROJECTION, covariance, PROJECTION)
    projected_cov = (projected_cov + projected_cov.swapaxes(1, 2)) / 2
    return projected_mean, projected_cov


class EnvironmentDifferenceModel(EnvironmentBiasModel):
    """The suite GP/PCA model of ``model.py`` with the additive sum rule."""

    def predict(self, X, *, return_var=False):
        raw, cov = self.predict_raw(X)
        mean, covariance = project_additive(raw, cov)
        self.last_prediction_ = {"raw": raw, "shift": mean - raw}
        var = np.maximum(np.diagonal(covariance, axis1=1, axis2=2), 0)
        return (mean, var) if return_var else mean

    def predict_cov(self, X):
        raw, cov = self.predict_raw(X)
        return project_additive(raw, cov)[1]


def difference_bundle(lcdm_bundle, frn1_bundle):
    """Per-design ``rho^fR - rho^LCDM`` with the paired per-box error.

    Both bundles must hold the same designs in the same order with the same
    four cosmological parameters, and both must follow the current contract.
    """
    for bundle, keys in ((lcdm_bundle, THETA_KEYS), (frn1_bundle, FRN1_THETA_KEYS)):
        contract = bundle.meta.get("data_contract") or {}
        if contract.get("id") != DATA_CONTRACT["id"]:
            raise StaleArtifactError("difference bundles require both inputs on the current data contract")
        if tuple(bundle.theta_keys) != keys:
            raise ValueError(f"unexpected theta keys {bundle.theta_keys}")
    if list(lcdm_bundle.imodels) != list(frn1_bundle.imodels):
        raise ValueError("LCDM and fRn1 bundles must hold the same designs in the same order")
    if not np.allclose(lcdm_bundle.X, frn1_bundle.X[:, :len(THETA_KEYS)], atol=0, rtol=0):
        raise ValueError("LCDM and fRn1 designs must share Omega_m, h, n_s and S_8 exactly")
    for name in ("noise_factors",):
        if getattr(lcdm_bundle, name, None) is None or getattr(frn1_bundle, name, None) is None:
            raise ValueError("both bundles must carry per-box noise factors aligned by box index")
    fl, ff = lcdm_bundle.noise_factors, frn1_bundle.noise_factors
    if fl.shape != ff.shape:
        raise ValueError("the two gravities must have the same number of boxes per design")
    pairing_l = lcdm_bundle.meta.get("measurement_covariance", {}).get("iboxes")
    pairing_f = frn1_bundle.meta.get("measurement_covariance", {}).get("iboxes")
    if pairing_l is not None and pairing_f is not None and list(pairing_l) != list(pairing_f):
        raise ValueError("box indices of the two gravities differ; pairing by box index is impossible")
    valid = np.isfinite(lcdm_bundle.Y) & np.isfinite(frn1_bundle.Y)
    valid &= np.isfinite(fl).all(axis=1) & np.isfinite(ff).all(axis=1)
    Y = np.where(valid, frn1_bundle.Y - lcdm_bundle.Y, np.nan)
    g = np.where(valid[:, None, :], ff - fl, np.nan)
    Yerr = np.where(valid, np.sqrt(np.nansum(g ** 2, axis=1)), np.nan)
    Ycov = np.einsum("nbi,nbj->nij", np.nan_to_num(g), np.nan_to_num(g))
    both = valid[:, :, None] & valid[:, None, :]
    Ycov = np.where(both, Ycov, np.nan)
    meta = deepcopy(frn1_bundle.meta)
    meta.update({
        "target": "Delta_q = rho_q^fR - rho_q^LCDM per design, paired by box index",
        "difference": {
            "formula": "rho^fR(theta5) = rho^LCDM(theta4) + Delta(theta5)",
            "pairing": "per-box influences subtracted box by box (same initial phases per box index in both gravities, halocat review 2 R7; measured pairing, not an audited ic_seed)",
            "error": "sqrt(sum_b (f_fR,b - f_LCDM,b)^2); joint covariance from the same paired influences",
            "sum_rule": "mean_q Delta_q = 0, enforced by an additive projection at prediction time",
            "lcdm_source": deepcopy(lcdm_bundle.meta.get("source")),
            "frn1_source": deepcopy(frn1_bundle.meta.get("source")),
            "unpaired_error_median": float(np.nanmedian(np.sqrt(np.nansum(ff ** 2, axis=1) + np.nansum(fl ** 2, axis=1)))),
            "paired_error_median": float(np.nanmedian(Yerr)),
        },
    })
    meta["support_notes"] = [note for note in meta.get("support_notes", [])] + [
        "Difference emulator: predictions are only meaningful added to the LCDM emulator at the same Omega_m, h, n_s, S_8"]
    return replace(frn1_bundle, Y=Y, Yerr=Yerr, Ycov=Ycov, noise_factors=g, meta=meta)


def build_difference_emulator(bundle, **hyper):
    if "difference" not in bundle.meta:
        raise ValueError("build_difference_emulator needs the bundle of difference_bundle()")
    if np.any(np.asarray(bundle.imodels) <= 0):
        raise ValueError("held-out anchors cannot enter environment model training")
    settings = {**DIFFERENCE_HYPER, **hyper}
    if settings.get("shared_noise"):
        raise ValueError("the difference emulator does not model shared-seed noise")
    settings.setdefault("theta_keys", tuple(bundle.theta_keys))
    model = EnvironmentDifferenceModel(**settings).fit(bundle.X, bundle.Y, bundle.Yerr, Ycov=bundle.Ycov)
    artifact = EnvironmentBiasArtifact(model, bundle)
    artifact.meta["difference"] = deepcopy(bundle.meta["difference"])
    artifact.meta["constraint"] = {"formula": "Delta_q - mean_q(Delta)", "stage": "after fitting and raw covariance propagation",
                                   "error_map": "P C P^T with the block projection I - 11^T/4", "rank_per_quartet_max": 3}
    return artifact


def run_difference_loo(artifact, bundle, *, test_idx=None, logger=print):
    """Leave-one-cosmology-out of the difference emulator alone (paired targets)."""
    model = artifact.model

    def factory():
        return EnvironmentDifferenceModel(
            variant=model.variant, n_restarts=model.n_restarts,
            reconstruction_noise=model.reconstruction_noise, pca_weighted=model.pca_weighted,
            mean_truncation_uncertainty=model.mean_truncation_uncertainty, shared_noise=False,
            theta_keys=getattr(model, "theta_keys", FRN1_THETA_KEYS))

    prediction, variance = loo_predict(
        factory, bundle.X, bundle.Y, bundle.Yerr, test_idx=test_idx, Ycov=bundle.Ycov,
        warm_start=False, response_blind=True, return_var=True, label="difference", logger=logger)
    return {"prediction": prediction, "variance": variance,
            "policy": "all designs including corners; each fold learns scaling, PCA, means and hyperparameters from its own rows; no warm start"}


def compose_loo(difference_loo, lcdm_loo, *, imodels, lcdm_imodels):
    """Composed held-out prediction: LCDM fold (without design i) + difference fold (without design i)."""
    if list(imodels) != list(lcdm_imodels):
        raise ValueError("the LCDM leave-one-out record must cover the same designs in the same order")
    prediction = np.asarray(lcdm_loo["prediction"], float) + np.asarray(difference_loo["prediction"], float)
    variance = np.asarray(lcdm_loo["variance"], float) + np.asarray(difference_loo["variance"], float)
    return {"prediction": prediction, "variance": variance,
            "policy": "composed: LCDM fold prediction (design i held out of the LCDM fit) plus difference fold prediction (design i held out of the difference fit); variances added"}


class EnvironmentCompositionArtifact(ArtifactIO):
    """``rho^fR = LCDM emulator(theta4) + difference emulator(theta5)``, one object."""

    def __init__(self, lcdm, difference, *, lcdm_path=None):
        check_artifact_contract(lcdm.meta, what="LCDM environment emulator")
        check_artifact_contract(difference.meta, what="difference emulator")
        if tuple(lcdm.theta_keys) != THETA_KEYS or tuple(difference.theta_keys) != FRN1_THETA_KEYS:
            raise ValueError("composition needs an LCDM emulator over theta4 and a difference emulator over theta5")
        self.lcdm = lcdm
        self.difference = difference
        self.theta_keys = tuple(difference.theta_keys)
        self.coord, self.coord_name = difference.coord.copy(), difference.coord_name
        self.theta_min, self.theta_max = difference.theta_min, difference.theta_max
        self.meta = deepcopy(difference.meta)
        self.meta["composition"] = {
            "formula": "rho_q^fR(theta5) = rho_q^LCDM(theta4) + Delta_q(theta5); variances added",
            "lcdm_emulator": {"path": None if lcdm_path is None else str(lcdm_path),
                              "sha256": None if lcdm_path is None else hashlib.sha256(Path(lcdm_path).read_bytes()).hexdigest(),
                              "acceptance": deepcopy(lcdm.meta.get("acceptance")),
                              "source": deepcopy(lcdm.meta.get("source"))},
        }

    @property
    def difference_inflation(self):
        """Per-target variance added for the difference part's own leave-one-out
        excess (None when not attached); see :func:`attach_difference_inflation`."""
        return getattr(self, "difference_variance_inflation", None)

    @property
    def base_artifact(self):
        """The embedded LCDM emulator, under the name the registry's integrity
        check uses to compare it with the released LCDM emulator."""
        return self.lcdm

    def _theta(self, values):
        check_artifact_contract(self.meta)
        X = theta.as_matrix(values, self.theta_keys)
        if np.any(X < self.theta_min - 1e-12) or np.any(X > self.theta_max + 1e-12):
            raise ValueError("theta outside the fRn1 environment emulator's training design box")
        return X

    def predict(self, values, *, return_var=False, seed_debias=None, shared_phase=True):
        """Composed ratios. The shared-phase term is the composition's own
        (from the fRn1 design rows, whose five-phase means it reproduces);
        the embedded emulators are always evaluated without theirs, so the
        term is never counted twice."""
        X = self._theta(values)
        mean_l, var_l = self.lcdm.predict(X[:, :len(THETA_KEYS)], return_var=True, shared_phase=False)
        mean_d, var_d = self.difference.predict(X, return_var=True, shared_phase=False)
        mean, var = mean_l + mean_d, var_l + var_d
        inflation = getattr(self, "difference_variance_inflation", None)
        if inflation is not None:
            var = var + np.asarray(inflation, dtype=float)[None, :]
        extra = getattr(self, "shared_phase_covariance", None)
        if shared_phase and extra is not None:
            var = var + np.diag(extra)[None, :]
        return (mean, var) if return_var else mean

    def predict_cov(self, values, *, seed_debias=None, shared_phase=True):
        X = self._theta(values)
        covariance = (self.lcdm.predict_cov(X[:, :len(THETA_KEYS)], shared_phase=False)
                      + self.difference.predict_cov(X, shared_phase=False))
        inflation = getattr(self, "difference_variance_inflation", None)
        if inflation is not None:
            covariance = covariance + np.diag(np.asarray(inflation, dtype=float))[None]
        extra = getattr(self, "shared_phase_covariance", None)
        if shared_phase and extra is not None:
            covariance = covariance + extra[None]
        return covariance


def difference_inflation_from_loo(difference_prediction, difference_Y, difference_Yerr, *,
                                  required_targets):
    """Per-quartile excess of the difference emulator over its paired noise.

    From its own leave-one-cosmology-out record on the design rows (no anchor):
    sigma_q^2 = mean over the required cells of quartile q and the designs of
    (r^2 - SEM_paired^2), floored at zero. The value of quartile q is applied
    to every mass bin of that quartile, served bins included.
    """
    residual = np.asarray(difference_prediction, dtype=float) - np.asarray(difference_Y, dtype=float)
    sem = np.asarray(difference_Yerr, dtype=float)
    per_quartile = {}
    for q in range(N_QUARTILES):
        cols = [j for j in range(int(required_targets)) if j % N_QUARTILES == q]
        r, s = residual[:, cols].ravel(), sem[:, cols].ravel()
        ok = np.isfinite(r) & np.isfinite(s)
        per_quartile[q] = float(np.sqrt(max(float(np.mean(r[ok] ** 2 - s[ok] ** 2)), 0.0))) if ok.any() else 0.0
    inflation = np.array([per_quartile[j % N_QUARTILES] ** 2 for j in range(N_TARGETS)])
    return inflation, {f"E{q + 1}": per_quartile[q] for q in range(N_QUARTILES)}


def attach_difference_inflation(composed, inflation, sigma_per_quartile, *, source):
    """Give the composed emulator the difference part's variance inflation."""
    inflation = np.asarray(inflation, dtype=float)
    if inflation.shape != (N_TARGETS,) or np.any(inflation < 0) or not np.isfinite(inflation).all():
        raise ValueError("the inflation must be one non-negative variance per target")
    composed.difference_variance_inflation = inflation
    composed.meta["difference_inflation"] = {
        "definition": "variance added to the composed prediction for the difference part's own leave-one-out excess over its paired noise, per quartile over the validated bins, applied to every bin of that quartile",
        "sigma_per_quartile": dict(sigma_per_quartile), "source": source,
        "why": "the difference part's quoted error was low by a factor 2.8 at F5 and 1.6 at F6 against the phase-paired measurement (review of 2026-10-07, finding 1); its own leave-one-out had shown rms z 1.20 with a 9.5 per cent tail",
        "evidence": "design rows only; no anchor box enters",
    }
    return composed
