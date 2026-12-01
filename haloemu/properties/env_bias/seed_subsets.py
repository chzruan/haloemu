"""Design-only reconstruction from a subset of verified simulation boxes.

Targets remain ratios of ensemble means. Box-wise ratios are never training
targets. The original supported-cell mask is fixed before selecting boxes;
an originally unsupported quartet cannot become supported in a lucky subset.
No anchor response, theta coordinate or covariance is retained in the bundle.
Scope: LCDM design models 1--64, the only models with audited IC seeds in the
strict 2026-10-03 export (fRn1 designs and 69--72 have null ``ic_seed``).
"""

from __future__ import annotations

from copy import deepcopy
from numbers import Integral

import numpy as np

from haloemu.core import theta
from haloemu.core.bundle import TrainingBundle

from .data import (
    CLEANING, DATA_CONTRACT, GUIDE, JOINT_MEASUREMENTS, MASS_EDGES, N_MASS,
    N_REQUIRED_MASS, N_TARGETS, THETA_KEYS, _check_contract_metadata,
    _model_rows, _resolve_path, _validate_export,
)

_MODELS = tuple(range(1, 65))
_BIAS_COLUMNS = [f"b_q{q}" for q in range(4)] + ["b_allenv"]
_COUNT_COLUMNS = [f"n_halo_q{q}" for q in range(4)] + ["n_halo_allenv"]


def _selected_boxes(iboxes):
    try:
        boxes = list(iboxes)
    except TypeError as exc:
        raise ValueError("iboxes must select at least three of the audited boxes 1..5") from exc
    if (len(boxes) < 3 or len(boxes) > 5
            or any(isinstance(box, (bool, np.bool_))
                   or not isinstance(box, Integral) or not 1 <= box <= 5
                   for box in boxes)
            or len(set(boxes)) != len(boxes)):
        raise ValueError("iboxes must contain three to five distinct integers from 1..5")
    return sorted(int(box) for box in boxes)


def load_design_seed_subset(iboxes, *, measurements=JOINT_MEASUREMENTS):
    """Return all 64 LCDM designs reconstructed from three to five boxes.

    ``iboxes`` selects audited simulation-box indices, not ranking RNG seeds.
    Order is canonicalized to ascending ibox. Measurements are read exclusively
    through the verified public halocat loader; its public metadata reader
    supplies source pins. No upstream products are opened directly.

    ``Ycov`` includes cross-mass covariance and ``noise_factors`` has shape
    (64, B, N_TARGETS), where each factor is ``J (b_box-b_mean)/sqrt(B*(B-1))``.
    Their Gram is the covariance of the subset mean, without a second SEM
    factor. Missing contributors mask the whole quartet instead of selecting
    different samples for its numerator and denominator. The bundle has no
    anchor and is intended for design-only robustness checks, not registration.
    """
    import halocat
    import pandas as pd

    selected = _selected_boxes(iboxes)
    path = _resolve_path(measurements, "LCDM")
    _check_contract_metadata(halocat.read_environment_property_metadata(path), path)
    frame, per_box = halocat.load_environment_property_measurements(
        path, verify=True, include_bias_per_box=True, cleaning=CLEANING)
    # Drop the anchor immediately, before any selection, means or theta work.
    frame = frame.loc[frame.imodel > 0].copy()
    per_box = per_box.loc[per_box.imodel > 0].copy()
    metadata = halocat.read_environment_property_metadata(path)
    _validate_export(frame, metadata, "LCDM", 0.25)
    rows = _model_rows(frame, list(_MODELS))
    per_box = per_box.loc[per_box.imodel.isin(_MODELS)].copy()
    if (not (per_box.gravity == "LCDM").all()
            or not np.allclose(per_box.redshift, 0.25, rtol=0, atol=1e-12)):
        raise ValueError("design box coordinates disagree with LCDM z=0.25")
    index_columns = ["imodel", "ibox", "mass_bin_index"]
    expected_index = pd.MultiIndex.from_product(
        [_MODELS, range(1, 6), range(N_MASS)], names=index_columns)
    indexed = per_box.set_index(index_columns).sort_index()
    if not indexed.index.equals(expected_index):
        raise ValueError(f"every design must contain all {N_MASS} bins of audited boxes 1..5")
    if "ic_seed" not in indexed or indexed.ic_seed.isna().any():
        raise ValueError("design seed subsets require audited non-null IC seed identities")
    seeds = indexed.ic_seed.to_numpy(dtype=np.int64).reshape(64, 5, N_MASS)
    if (not np.all(seeds == seeds[:1, :, :1])
            or len(set(seeds[0, :, 0])) != 5):
        raise ValueError("IC seed identities must agree across designs and mass bins")
    selected_index = pd.MultiIndex.from_product(
        [_MODELS, selected, range(N_MASS)], names=index_columns)
    boxes = indexed.loc[selected_index]
    count = len(selected)
    values = boxes[_BIAS_COLUMNS].to_numpy(dtype=float).reshape(64, count, N_MASS, 5)
    counts = boxes[_COUNT_COLUMNS].to_numpy(dtype=np.int64).reshape(64, count, N_MASS, 5)
    if not np.array_equal(counts[..., :4].sum(axis=-1), counts[..., 4]):
        raise ValueError("selected halo counts do not form a quartet partition")

    original = rows[[f"valid_b_q{q}" for q in range(4)]].to_numpy(dtype=bool)
    original &= rows.valid_bias_response.to_numpy(dtype=bool)[:, None]
    original &= rows.valid_bias_covariance.to_numpy(dtype=bool)[:, None]
    original = original.reshape(64, N_MASS, 4)
    if not np.all(original == original[..., :1]):
        raise ValueError("original supported-cell mask must select complete quartets")
    complete = np.isfinite(values).all(axis=(1, 3))
    supported_mass = original[..., 0] & complete
    valid = np.repeat(supported_mass, 4, axis=1)
    Y = np.full((64, N_TARGETS), np.nan)
    error = np.full_like(Y, np.nan)
    covariance = np.full((64, N_TARGETS, N_TARGETS), np.nan)
    factors = np.full((64, count, N_TARGETS), np.nan)
    for i, model in enumerate(_MODELS):
        masses = np.flatnonzero(supported_mass[i])
        if not len(masses):
            continue
        sample = values[i][:, masses, :]
        means = sample.mean(axis=0)
        denominator = means[:, 4]
        if np.any(denominator == 0) or not np.isfinite(means).all():
            raise ValueError(f"invalid subset mean bias denominator for imodel {model}")
        ratio = means[:, :4] / denominator[:, None]
        centered = sample - means[None]
        influence = (centered[..., :4] / denominator[None, :, None]
                     - centered[..., 4, None] * means[None, :, :4]
                     / denominator[None, :, None] ** 2)
        influence = influence.reshape(count, -1) / np.sqrt(count * (count - 1))
        joint = influence.T @ influence
        sem = np.sqrt(np.diag(joint))
        if not np.isfinite(sem).all() or np.any(sem <= 0):
            raise ValueError(f"subset ratio SEM must be positive for imodel {model}; no error floor is invented")
        columns = np.concatenate([np.arange(4*m, 4*m+4) for m in masses])
        Y[i, columns], error[i, columns] = ratio.ravel(), sem
        covariance[i][np.ix_(columns, columns)] = joint
        factors[i][:, columns] = influence

    X = theta.as_matrix(rows.iloc[::N_MASS][list(THETA_KEYS)].to_dict("records"), THETA_KEYS)
    Xn, x_mean, x_std = theta.standardize(X, THETA_KEYS)
    files = deepcopy(metadata["files"])
    selected_seeds = seeds[0, np.asarray(selected) - 1, 0].tolist()
    pooled_counts = counts.sum(axis=1)
    meta = {
        "property": "env_bias_ratio", "quantity": "b_q / b_allenv",
        "gravity": "LCDM", "redshift": 0.25, "data_contract": deepcopy(DATA_CONTRACT),
        "source": {"path": str(path), "loader": "halocat.load_environment_property_measurements",
                   "verify": True, "schema_version": "3", "files": files,
                   "cleaning": deepcopy(metadata.get("cleaning")),
                   "provenance": deepcopy(metadata["provenance"]),
                   "parquet_sha256": files["parquet"]["sha256"]},
        "cache_key": {"property": "env_bias_ratio", "purpose": "design_seed_subset",
                      "files": files, "imodels": list(_MODELS), "iboxes": selected,
                      "ic_seeds": selected_seeds, "target": "ratio of subset ensemble means",
                      "error": "J Cov(subset mean bias) J^T"},
        "seed_subset": {"iboxes": selected, "n_boxes": count,
                        "excluded_iboxes": sorted(set(range(1, 6)) - set(selected)),
                        "anchor_used": False,
                        "mask_policy": "original supported quartets, additionally requiring every selected box; no complete-case replacement"},
        "auxiliary_samples_contract": {
            "shape": f"(64, selected_boxes, {N_MASS}, 5)",
            "coordinate_order": list(_BIAS_COLUMNS),
            "purpose": "auxiliary design-only covariance selection; never GP targets",
            "mask": "all five bias coordinates are NaN for an unsupported quartet",
            "anchor_used": False,
        },
        "simulation_seed_pairing": {"verified": True, "iboxes": selected,
                                    "ic_seeds": selected_seeds, "anchor_used": False,
                                    "source": "IC identities validated by the public halocat loader"},
        "valid_mask": valid, "original_valid_mask": original.reshape(64, N_TARGETS),
        "n_masked_targets": int((~valid).sum()),
        "additional_subset_masked_targets": int((original.reshape(64, N_TARGETS) & ~valid).sum()),
        "measurement_covariance": {"iboxes": selected,
                                   "factor_definition": "J (b_box-b_mean) / sqrt(B*(B-1))",
                                   "cross_mass_covariance": "full aligned-box Gram retained"},
        "theta_standardisation": {"method": "haloemu.core.theta.standardize",
                                  "imodels": list(_MODELS), "ddof": 0, "anchor_included": False},
        "mass_bin_edges": list(MASS_EDGES), "mass_bin_count": N_MASS,
        "target_shape": [N_MASS, 4], "coord_encoding": "4 * mass_bin_index + quartile_index",
        "quartile_fractions_measured": pooled_counts[..., :4] / pooled_counts[..., 4, None],
        "environment": {"n_tr_hmpc3": 8e-4, "R_env_mpch": 10., "rank_cell_dex": .1,
                        "catalogue_cleaning": CLEANING,
                        "definition_source": GUIDE + ", 'Strict campaign products (2026-10-02)'"},
        "estimator": {"name": "signed one-leg cross", "r_window_mpch": [30., 60.],
                      "window_estimator": metadata["provenance"]["bias_window_estimator"]},
        "support_notes": ["Design-only seed-subset diagnostic; no anchor and no registration",
                          "Original LCDM z=0.25 measurement operator and supported-cell mask retained",
                          f"Bins {N_REQUIRED_MASS}-{N_MASS - 1} remain noise-limited; finite-box covariance estimation uncertainty is not marginalized"],
    }
    return TrainingBundle(X=X, Xn=Xn, x_mean=x_mean, x_std=x_std,
                          Y=Y, Yerr=error, Ycov=covariance, noise_factors=factors,
                          auxiliary_samples=np.where(supported_mass[:, None, :, None], values, np.nan),
                          coord=np.arange(N_TARGETS, dtype=float), theta_keys=THETA_KEYS,
                          imodels=np.asarray(_MODELS), meta=meta)
