"""Ratio-of-means covariance from verified schema-v3 summary and box tables.

This module never opens measurement products. Its inputs come from the
verified public halocat loader. Box influences retain cross-mass covariance;
their mean is zero, and they are not per-box ratio training targets.
"""

from __future__ import annotations

import numpy as np

from .data import N_MASS, N_TARGETS

BIAS_COLUMNS = [f"b_q{q}" for q in range(4)] + ["b_allenv"]


def assemble_ratio_covariance(rows, per_box, models):
    """Return marginal SEM, full target covariance, box influences and audit.

    A quartet with unequal numerator/denominator contributor sets has no
    supported joint covariance. It stays missing, rather than assigning a
    complete-case covariance to the original marginal means. All supported
    quartets within one model must use the same boxes for the full joint
    covariance. Anchor and design arrays are assembled in separate calls.
    """
    ids = sorted(per_box.loc[per_box.imodel.isin(models), "ibox"].unique())
    factors = np.full((len(models), len(ids), N_TARGETS), np.nan)
    cov = np.full((len(models), N_TARGETS, N_TARGETS), np.nan)
    error = np.full((len(models), N_TARGETS), np.nan)
    covariance_mask = np.zeros((len(models), N_TARGETS), dtype=bool)
    unsupported = []
    for index, model in enumerate(models):
        model_rows = rows[rows.imodel == model].sort_values("mass_bin_index")
        model_boxes = per_box[per_box.imodel == model]
        if len(model_rows) != N_MASS:
            raise ValueError(f"joint covariance requires the complete {N_MASS}-bin mass grid")
        active_ids = None
        for row in model_rows.to_dict("records"):
            mass = int(row["mass_bin_index"])
            sl = slice(4*mass, 4*mass+4)
            if not row["valid_bias_covariance"]:
                unsupported.append({"imodel": int(model), "mass_bin": mass,
                                    "reason": "upstream joint bias covariance unavailable"})
                continue
            boxes = model_boxes[model_boxes.mass_bin_index == mass].set_index("ibox").reindex(ids)
            values = boxes[BIAS_COLUMNS].to_numpy(dtype=float)
            finite = np.isfinite(values)
            if not np.all(finite == finite[:, :1]):
                raise ValueError("verified covariance flag has unequal contributor sets")
            good = finite.all(axis=1)
            n = int(good.sum())
            if n < 2:
                raise ValueError("joint ratio covariance needs at least two boxes")
            if active_ids is None:
                active_ids = good
            elif not np.array_equal(active_ids, good):
                raise ValueError("joint cross-mass covariance needs matching box contributors")
            means = np.array([row[key] for key in BIAS_COLUMNS], dtype=float)
            if not np.allclose(values[good].mean(axis=0), means, rtol=1e-10, atol=1e-12):
                raise ValueError("per-box sample does not reproduce bias means")
            denominator = means[4]
            if not np.isfinite(denominator) or denominator == 0:
                raise ValueError("invalid all-environment bias for ratio covariance")
            jac = np.column_stack((np.eye(4)/denominator, -means[:4]/denominator**2))
            centered = values[good] - means
            influence = centered @ jac.T / np.sqrt(n*(n-1))
            bias_cov = np.empty((5, 5))
            for i in range(5):
                for j in range(i, 5):
                    bias_cov[i, j] = bias_cov[j, i] = row[f"bias_cov_mean_{i}_{j}"]
            expected = jac @ bias_cov @ jac.T
            actual = influence.T @ influence
            if not np.allclose(actual, expected, rtol=1e-8, atol=1e-14):
                raise ValueError("ratio influences disagree with exported joint covariance")
            factors[index, good, sl] = influence
            # Absent boxes carry zero influence, not an imputed measurement.
            factors[index, ~good, sl] = 0
            covariance_mask[index, sl] = True
        supported = covariance_mask[index]
        if supported.any():
            matrix = factors[index][:, supported]
            joint = matrix.T @ matrix
            cov[index][np.ix_(supported, supported)] = joint
            error[index, supported] = np.sqrt(np.maximum(np.diag(joint), 0))
    return error, cov, factors, {"iboxes": [int(i) for i in ids],
        "covariance_valid_mask": covariance_mask, "unsupported_rows": unsupported,
        "target": "ratio of ensemble means b_q/b_allenv",
        "factor_definition": "J (b_box-b_mean) / sqrt(Nbox*(Nbox-1)); covariance = factors.T @ factors",
        "cross_mass_covariance": "retained using aligned boxes within each cosmology"}


def ratio_from_box_subset(model_boxes, iboxes, *, response_valid=None, min_boxes=3):
    """Ratio of means and its covariance from a chosen set of one model's boxes.

    Used for the independent anchor test (review 2, R7): the anchors' boxes
    that share no phase with the design. Each mass bin uses the selected boxes
    with all five biases finite (at least ``min_boxes``), the sample covariance
    divided by the box count, and the ratio Jacobian J. Cross-mass covariance
    is not formed: different bins may use different contributors. Cells that
    are invalid in the full-sample ``response_valid`` mask stay NaN.
    """
    selected = model_boxes[model_boxes.ibox.isin(list(iboxes))]
    Y = np.full(N_TARGETS, np.nan)
    Yerr = np.full(N_TARGETS, np.nan)
    blocks = np.full((N_MASS, 4, 4), np.nan)
    counts = np.zeros(N_MASS, dtype=int)
    for mass in range(N_MASS):
        values = selected.loc[selected.mass_bin_index == mass, BIAS_COLUMNS].to_numpy(dtype=float)
        values = values[np.isfinite(values).all(axis=1)]
        counts[mass] = len(values)
        if len(values) < min_boxes:
            continue
        means = values.mean(axis=0)
        if not np.isfinite(means[4]) or means[4] == 0:
            continue
        jac = np.column_stack((np.eye(4)/means[4], -means[:4]/means[4]**2))
        cov = jac @ (np.cov(values, rowvar=False, ddof=1) / len(values)) @ jac.T
        sl = slice(4*mass, 4*mass+4)
        Y[sl], Yerr[sl], blocks[mass] = means[:4]/means[4], np.sqrt(np.diag(cov)), cov
    valid = np.isfinite(Y)
    if response_valid is not None:
        valid &= np.asarray(response_valid, dtype=bool).reshape(N_TARGETS)
    return {"iboxes": [int(i) for i in iboxes], "n_boxes": counts,
            "Y": np.where(valid, Y, np.nan)[None], "Yerr": np.where(valid, Yerr, np.nan)[None],
            "block_covariance": np.where(valid.reshape(N_MASS, 4)[:, :, None]
                                         & valid.reshape(N_MASS, 4)[:, None, :], blocks, np.nan),
            "valid_mask": valid[None],
            "target": "b_q/b_allenv, ratio of the subset ensemble means",
            "covariance": "per-mass-bin J Cov(mean) J^T; cross-mass covariance not formed"}
