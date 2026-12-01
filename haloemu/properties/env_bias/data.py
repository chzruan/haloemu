"""Signed environment-quartile bias ratios at z=0.25, log10M=12.5--15.5.

Data contract (migration of 2026-10-03). The only accepted input is the
halocat schema-v3 export measured on **strict**-cleaned catalogues, with the
large-scale bias fitted as a ratio of sums over r=30--60 Mpc/h
(``env_property_measurements_v3_ros60``). It has eleven mass bins (ten
0.2-dex bins from 12.5 to 14.5, then [14.5, 15.5)), so there are
11 x 4 = 44 targets rho_q = b_q / b_allenv per cosmology, formed from the
marginal ensemble means with the delta-method covariance J C J^T of the
stored five-bias covariance (review 2, decision D2). The stored ``rho_q*``
columns divide by the response-fit intercept ``b`` and are never read.

The superseded inputs (raw catalogues, nine 0.25-dex bins, mean-of-ratios
bias, ``outputs/n8p0e-4_rank01_m025/env_property_measurements{,_v3}/LCDM``)
were deleted on 2026-10-03; schema v2 is refused. Every artifact and record
built from them is stale (see ``STALE_ARTIFACT_NOTE``).

Missing measurements remain NaN in Y, Yerr and Ycov. The held-out anchors
(LCDM imodel 0; fRn1 imodel 0 = F5 and -1 = F6, 100 boxes each) are kept
separately and never set theta scaling. Only the verified halocat table and
its public metadata reader are used; source-product paths in provenance are
records, never inputs to open here. Equal-quarter prediction normalization
remains an explicit approximation. No sum-rule projection or imputation is
applied to the training targets.
"""

from __future__ import annotations

from copy import deepcopy
from numbers import Integral
from pathlib import Path

import numpy as np

from haloemu.core.bundle import TrainingBundle
from haloemu.core import theta


HALOCAT_OUTPUTS = Path("<data>/halocat/outputs")
#: Root of the current product: strict catalogues, ratio-of-sums bias window.
MEASUREMENT_ROOT = (HALOCAT_OUTPUTS / "n8p0e-4_rank01_m020_adaptive"
                    / "env_property_measurements_v3_ros60")
CLEANING = "strict"
CLEANING_RULE_SHA256 = "0011330774793567c9696bca2b2c04859e94ce5caaf56a1e34ff6fdbad8a83dc"
BIAS_WINDOW_ESTIMATOR = "ratio_of_sums"
GRAVITIES = ("LCDM", "fRn1")


def measurement_path(gravity="LCDM"):
    """Directory of the current verified export for ``gravity``."""
    if gravity not in GRAVITIES:
        raise ValueError(f"env_bias_ratio supports gravities {GRAVITIES}, not {gravity!r}")
    return MEASUREMENT_ROOT / gravity / "cleaning" / CLEANING_RULE_SHA256 / CLEANING


MEASUREMENTS = {gravity: measurement_path(gravity) for gravity in GRAVITIES}
DEFAULT_MEASUREMENTS = MEASUREMENTS["LCDM"]
#: Kept as an alias: every accepted export now carries the joint covariance.
JOINT_MEASUREMENTS = DEFAULT_MEASUREMENTS
#: Deleted 2026-10-03; listed only to give a helpful error.
SUPERSEDED_MEASUREMENTS = (
    HALOCAT_OUTPUTS / "n8p0e-4_rank01_m025" / "env_property_measurements" / "LCDM",
    HALOCAT_OUTPUTS / "n8p0e-4_rank01_m025" / "env_property_measurements_v3" / "LCDM",
)
HANDOFF = (
    "<data>/halocat/assembly-bias-environment/"
    "handoff-env-emulator-prompts.md"
)
GUIDE = "<data>/halocat/docs/guide/environment-assembly-bias.md"

DATA_CONTRACT = {
    "id": "halocat-env-v3-strict-ros60-11bin",
    "date": "2026-10-03",
    "export": "env_property_measurements_v3_ros60",
    "schema_version": "3",
    "cleaning": CLEANING,
    "cleaning_rule_sha256": CLEANING_RULE_SHA256,
    "bias_window_estimator": BIAS_WINDOW_ESTIMATOR,
    "bias_window_mpch": [30.0, 60.0],
    "target": "b_q / b_allenv (ratio of marginal ensemble means)",
    "mass_bin_count": 11,
    "n_targets": 44,
}
STALE_ARTIFACT_NOTE = (
    "Every env_bias_ratio fit, candidate pickle and evidence record made before "
    "2026-10-03 (analysis/env_bias_response/*) was built from the superseded raw "
    "nine-bin m025 export (mean-of-ratios bias), deleted on 2026-10-03. They are "
    "historical records only; a retrain on the 2026-10-03 strict exports is needed."
)

#: Pre-migration evidence directories under analysis/env_bias_response/ (stale).
REPO_ROOT = Path(__file__).resolve().parents[3]
STALE_RECORD_ROOT = REPO_ROOT / "analysis" / "env_bias_response"
STALE_RECORDS = ("covariance_export", "final_round", "joint_noise", "noise_regularization",
                 "pca_repair", "session1", "session2", "smooth_noise")


def refuse_stale_output(path):
    """Campaign outputs must never overwrite the superseded evidence records."""
    path = Path(path).expanduser().resolve()
    for name in STALE_RECORDS:
        record = STALE_RECORD_ROOT / name
        if path == record or record in path.parents:
            raise ValueError(
                f"{path} holds pre-2026-10-03 evidence built on superseded data; it is kept "
                "unchanged. Write new results to a fresh directory, e.g. "
                "analysis/env_bias_response/strict_ros60/<campaign>")
    return path


THETA_KEYS = ("Omega_m", "h", "n_s", "S_8")
FRN1_THETA_KEYS = THETA_KEYS + ("logf_R0",)
#: Mass edges of the current export, validated against every loaded table.
MASS_EDGES = (12.5, 12.7, 12.9, 13.1, 13.3, 13.5, 13.7, 13.9,
              14.1, 14.3, 14.5, 15.5)
N_MASS = len(MASS_EDGES) - 1
N_QUARTILES = 4
N_TARGETS = N_MASS * N_QUARTILES
#: No cosmology-information claim above log10M=14: bins entirely below it
#: form the acceptance ("required") region, bins 0--6 ([12.5, 13.9)).
REQUIRED_LOG10M_MAX = 14.0
N_REQUIRED_MASS = int(np.sum(np.asarray(MASS_EDGES[1:]) <= REQUIRED_LOG10M_MAX + 1e-9))
N_REQUIRED_TARGETS = N_REQUIRED_MASS * N_QUARTILES
#: The E1 quartile bias crosses zero here; its fractional residual is undefined.
E1_ZERO_CROSSING_LOG10M = 13.4
E1_ZERO_CROSSING_BIN = int(np.searchsorted(MASS_EDGES, E1_ZERO_CROSSING_LOG10M) - 1)

ANCHOR_IMODELS = {"LCDM": (0,), "fRn1": (0, -1)}
ANCHOR_LABELS = {("LCDM", 0): "LCDM fiducial", ("fRn1", 0): "F5", ("fRn1", -1): "F6"}
DESIGN_IMODELS = tuple(range(1, 65)) + (69, 70, 71, 72)
#: Review 2 (R7): anchor boxes independent of the five shared design phases.
INDEPENDENT_ANCHOR_IBOXES = {
    ("LCDM", 0): tuple(range(6, 101)),
    ("fRn1", 0): (1,) + tuple(range(6, 101)),
    ("fRn1", -1): (1,) + tuple(range(6, 101)),
}
#: Anchor boxes that share the five design phases (review 2, R7): the
#: like-for-like development check of a design-trained emulator. LCDM 0 boxes
#: 1-5 and F5/F6 boxes 2-5; F5/F6 box 1 is an independent re-run.
SHARED_ANCHOR_IBOXES = {
    ("LCDM", 0): (1, 2, 3, 4, 5),
    ("fRn1", 0): (2, 3, 4, 5),
    ("fRn1", -1): (2, 3, 4, 5),
}


def theta_keys_for(gravity):
    if gravity not in GRAVITIES:
        raise ValueError(f"env_bias_ratio supports gravities {GRAVITIES}, not {gravity!r}")
    return THETA_KEYS if gravity == "LCDM" else FRN1_THETA_KEYS


def _requested_models(imodels):
    models = list(imodels)
    if not models or any(
        isinstance(model, (bool, np.bool_))
        or not isinstance(model, Integral) or model <= 0
        for model in models
    ):
        raise ValueError(
            "imodels must be positive design integers; imodels <= 0 are the "
            "held-out anchors and cannot enter training"
        )
    if len(set(models)) != len(models):
        raise ValueError("imodels contains duplicate design cosmologies")
    return [int(model) for model in models]


def _resolve_path(measurements, gravity):
    path = Path(measurement_path(gravity) if measurements is None else measurements)
    path = path.expanduser().resolve()
    if any(path == old or old in path.parents for old in SUPERSEDED_MEASUREMENTS):
        raise FileNotFoundError(
            f"{path} is a superseded nine-bin raw export (deleted 2026-10-03); "
            f"use haloemu.properties.env_bias.data.measurement_path({gravity!r}) = "
            f"{measurement_path(gravity)}")
    if not path.exists():
        raise FileNotFoundError(
            f"environment-property export not found: {path}; the current product is "
            f"measurement_path({gravity!r}) = {measurement_path(gravity)}")
    if path.is_file() and path.suffix.lower() != ".parquet":
        raise ValueError("use the canonical Parquet export, so its sha256 is verified")
    return path


def _check_contract_metadata(metadata, path):
    """Refuse anything but the strict, ratio-of-sums schema-v3 product."""
    import halocat

    if str(metadata["schema_version"]) != "3":
        raise ValueError(
            f"{path}: env_bias_ratio requires the schema-v3 export with bias_per_box "
            f"(found schema_version={metadata['schema_version']!r}). Schema v2 was the "
            "superseded raw nine-bin product, deleted 2026-10-03; load "
            "measurement_path(gravity) instead.")
    selection = halocat.environment_property_cleaning(metadata)
    if selection != CLEANING:
        raise ValueError(
            f"{path}: export records cleaning={selection!r}; env_bias_ratio requires "
            f"cleaning={CLEANING!r} (strict-cleaned catalogues, 2026-10-02 campaign)")
    estimator = (metadata.get("provenance") or {}).get("bias_window_estimator")
    if estimator != BIAS_WINDOW_ESTIMATOR:
        raise ValueError(
            f"{path}: provenance.bias_window_estimator={estimator!r}; env_bias_ratio "
            f"requires {BIAS_WINDOW_ESTIMATOR!r} (decision D1, 2026-10-03; the "
            "mean-of-ratios exports are kept upstream only for provenance)")


def mass_edges_from_export(frame):
    """Mass edges recorded in a loaded table, checked for one edge per bin."""
    grouped = frame.groupby("mass_bin_index")[["log10M_lo", "log10M_hi"]]
    if (grouped.nunique() > 1).any().any():
        raise ValueError("mass-bin edges vary across cosmologies within one mass bin")
    edges = grouped.first().sort_index()
    if not np.array_equal(edges.index.to_numpy(), np.arange(len(edges))):
        raise ValueError("mass_bin_index must run contiguously from 0")
    lo, hi = edges["log10M_lo"].to_numpy(float), edges["log10M_hi"].to_numpy(float)
    if not np.allclose(lo[1:], hi[:-1], rtol=0, atol=1e-12):
        raise ValueError("mass bins are not contiguous")
    return tuple(float(v) for v in np.append(lo, hi[-1]))


def _validate_export(frame, metadata, gravity, redshift):
    if (metadata["gravity"] != gravity
            or not (frame["gravity"] == gravity).all()):
        raise ValueError("measurement gravity does not match requested gravity")
    if (not np.isclose(metadata["redshift"], redshift, rtol=0, atol=1e-12)
            or not np.allclose(frame["redshift"], redshift,
                               rtol=0, atol=1e-12)):
        raise ValueError("measurement redshift does not match requested redshift")
    if (metadata["mass_bin_count"] != N_MASS
            or set(frame["mass_bin_index"]) != set(range(N_MASS))):
        raise ValueError(
            f"env_bias_ratio requires mass_bin_count == {N_MASS} (the 0.2-dex bins of "
            f"the 2026-10-03 strict export); found {metadata['mass_bin_count']}. The "
            "nine-bin and 0.5-dex legacy exports must not be used")
    bins = frame["mass_bin_index"].to_numpy(dtype=int)
    edges = np.asarray(MASS_EDGES)
    if (not np.allclose(frame["log10M_lo"], edges[bins], rtol=0, atol=1e-12)
            or not np.allclose(frame["log10M_hi"], edges[bins + 1],
                               rtol=0, atol=1e-12)):
        raise ValueError(f"mass-bin edges do not match the contract edges {MASS_EDGES}")
    anchors = ANCHOR_IMODELS[gravity]
    expected_roles = np.where(frame["imodel"].isin(anchors), "fiducial", "design")
    if not np.array_equal(frame["sample_role"], expected_roles):
        raise ValueError(f"sample_role must reserve imodels {list(anchors)} for the anchors")


def _model_rows(frame, models):
    """Return complete mass grids in the requested cosmology order."""
    import pandas as pd

    selected = frame[frame["imodel"].isin(models)]
    missing = sorted(set(models) - set(selected["imodel"]))
    if missing:
        raise ValueError(f"requested imodels are absent from measurements: {missing}")
    counts = selected.groupby("imodel")["mass_bin_index"].nunique()
    if (counts != N_MASS).any():
        raise ValueError(f"every requested model must have all {N_MASS} mass-bin rows")
    bad = selected.loc[~selected["valid_tracer_contract"], "imodel"].unique()
    if len(bad):
        raise ValueError(f"valid_tracer_contract is false for imodels {bad.tolist()}")
    if (not (selected["tracer_selection"] == "number_density").all()
            or not np.allclose(selected["tracer_target_ndens_hmpc3"],
                               8.0e-4, rtol=0, atol=1e-12)):
        raise ValueError("env_bias_ratio requires number-density tracers at n_tr=8e-4")
    varying = selected.groupby("imodel")[list(THETA_KEYS)].nunique()
    if (varying > 1).any().any():
        raise ValueError("theta coordinates vary across one model's mass bins")
    index = pd.MultiIndex.from_product(
        [models, range(N_MASS)], names=["imodel", "mass_bin_index"]
    )
    return selected.set_index(["imodel", "mass_bin_index"]).loc[index].reset_index()


def _theta_rows(rows, gravity, models):
    """Theta per model; fRn1 adds logf_R0 from halocat's design table."""
    keys = theta_keys_for(gravity)
    records = rows.iloc[::N_MASS][list(THETA_KEYS)].to_dict("records")
    if gravity == "fRn1":
        from halocat.cosmology import get_cosmology

        for record, model in zip(records, models):
            reference = get_cosmology(gravity, int(model))
            if not all(np.isclose(record[k], reference[k], rtol=0, atol=1e-9)
                       for k in THETA_KEYS):
                raise ValueError(f"fRn1 imodel {model}: export theta disagrees with "
                                 "the halocat.cosmology design table")
            record["logf_R0"] = reference["logf_R0"]
    return theta.as_matrix(records, keys)


def _ratios(rows, *, require_response=True):
    """b_q / b_allenv from the marginal means; the stored rho_q* are not read."""
    denominator = rows["b_allenv"].to_numpy(dtype=float)[:, None]
    if not np.all(np.isfinite(denominator) & (denominator != 0)):
        raise ValueError("b_allenv must be finite and nonzero in every selected row")
    mask = rows[[f"valid_b_q{q}" for q in range(N_QUARTILES)]].to_numpy(dtype=bool)
    if require_response:
        mask &= rows["valid_bias_response"].to_numpy(dtype=bool)[:, None]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        values = rows[[f"b_q{q}" for q in range(N_QUARTILES)]].to_numpy() / denominator
        errors = rows[[f"b_q{q}_err" for q in range(N_QUARTILES)]].to_numpy() / abs(denominator)
    if np.any(mask & (~np.isfinite(values) | ~np.isfinite(errors) | (errors <= 0))):
        raise ValueError("valid bias cells produced non-finite ratios or invalid errors")
    shape = (-1, N_TARGETS)
    return (np.where(mask, values, np.nan).reshape(shape),
            np.where(mask, errors, np.nan).reshape(shape), mask.reshape(shape))


def target_statistics(values, errors):
    """Per-target means, sample spreads and median errors, without imputation."""
    count = np.isfinite(values).sum(axis=0)
    mean = np.full(values.shape[1], np.nan)
    spread = np.full_like(mean, np.nan)
    noise = np.full_like(mean, np.nan)
    for column in range(values.shape[1]):
        good = np.isfinite(values[:, column])
        if count[column]:
            mean[column] = values[good, column].mean()
            noise[column] = np.median(errors[good, column])
        if count[column] > 1:
            spread[column] = values[good, column].std(ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = noise / spread
    return {"count": count, "mean": mean, "spread": spread,
            "noise": noise, "noise_over_spread": ratio, "spread_ddof": 1}


def _seed_pairing(per_box, models):
    """Verified only if every requested design carries one audited IC-seed table."""
    if "ic_seed" not in per_box:
        return {"verified": False, "reason": "IC seed columns unavailable"}
    boxes = per_box[per_box.imodel.isin(models)]
    unaudited = sorted(int(m) for m in boxes.loc[boxes.ic_seed.isna(), "imodel"].unique())
    if unaudited:
        return {"verified": False, "unaudited_imodels": unaudited,
                "reason": ("ic_seed is null for these requested designs: only LCDM 1-64 "
                           "carry the audited seed table (decision D3). Review 2 found the "
                           "same five phases empirically for all designs, but that is not "
                           "an audited IC identity"),
                "anchor_used": False}
    seed_grid = boxes.groupby(["imodel", "ibox"])["ic_seed"]
    if not (seed_grid.nunique(dropna=False) == 1).all():
        return {"verified": False, "reason": "IC seed varies across mass bins of one box"}
    seed_table = seed_grid.first().unstack("ibox").reindex(models)
    if (seed_table.isna().any().any()
            or not (seed_table.to_numpy() == seed_table.to_numpy()[:1]).all()
            or len(set(seed_table.iloc[0])) != len(seed_table.columns)):
        return {"verified": False, "reason": "design IC seed tables disagree or repeat"}
    return {"verified": True,
            "iboxes": [int(v) for v in seed_table.columns],
            "ic_seeds": [int(v) for v in seed_table.iloc[0]],
            "source": "IC seed columns validated by public halocat loader and pinned provenance",
            "anchor_used": False}


def _anchor_entry(frame, per_box, gravity, model, keys):
    from .covariance import assemble_ratio_covariance, ratio_from_box_subset

    rows = _model_rows(frame[frame["sample_role"] == "fiducial"], [model])
    Y, _, valid = _ratios(rows)
    error, cov, factors, details = assemble_ratio_covariance(rows, per_box, [model])
    valid &= details["covariance_valid_mask"]
    entry = {
        "imodel": model, "label": ANCHOR_LABELS[(gravity, model)],
        "sample_role": "fiducial", "X": _theta_rows(rows, gravity, [model]),
        "theta_keys": list(keys),
        "Y": np.where(valid, Y, np.nan), "Yerr": np.where(valid, error, np.nan),
        "Ycov": np.where(valid[:, :, None] & valid[:, None, :], cov, np.nan),
        "noise_factors": np.where(valid[:, None, :], factors, np.nan),
        "valid_mask": valid, "measurement_covariance": details,
        "b_allenv": rows["b_allenv"].to_numpy(dtype=float),
        "b_q": rows[[f"b_q{q}" for q in range(N_QUARTILES)]].to_numpy(),
        "b_q_err": rows[[f"b_q{q}_err" for q in range(N_QUARTILES)]].to_numpy(),
        "n_boxes": rows["tracer_box_count"].to_numpy(dtype=int),
        "quartile_fractions_measured": rows[[f"f_q{q}" for q in range(N_QUARTILES)]].to_numpy(),
    }
    iboxes = INDEPENDENT_ANCHOR_IBOXES.get((gravity, model))
    available = set(per_box.loc[per_box.imodel == model, "ibox"].astype(int))
    if iboxes is not None and set(iboxes) <= available:
        entry["independent"] = ratio_from_box_subset(
            per_box[per_box.imodel == model], iboxes, response_valid=valid)
        entry["independent"]["purpose"] = (
            "review 2 (R7): boxes independent of the five shared design phases; the "
            "independent test of a design-trained emulator. The 100-box mean above "
            "includes the shared boxes")
    shared = SHARED_ANCHOR_IBOXES.get((gravity, model))
    if shared is not None and set(shared) <= available:
        entry["shared"] = ratio_from_box_subset(
            per_box[per_box.imodel == model], shared, response_valid=valid)
        entry["shared"]["purpose"] = (
            "review 2 (R7): boxes that share the five design phases; the development "
            "anchor check of acceptance v2 (like-for-like with the design rows)")
    return entry


def load_training_data(gravity="LCDM", redshift=0.25, imodels=range(1, 65),
                       *, measurements=None, logger=print):
    """Assemble the design and the separate held-out anchors.

    ``measurements`` defaults to :func:`measurement_path` for ``gravity``; a
    custom path must be a verified strict, ratio-of-sums schema-v3 export
    directory or its Parquet file. ``imodels`` may include the supplement
    designs 69--72. For fRn1 theta gains ``logf_R0`` from halocat's design
    table, and the anchors are F5 (imodel 0) and F6 (imodel -1).

    Targets are mass-major: column/coord ``4*mass_bin_index + quartile``.
    Thus ``Y.reshape(n_models, N_MASS, 4)`` restores the physical grid while
    the one-dimensional coord remains compatible with the suite engine.
    """
    import halocat

    from .covariance import assemble_ratio_covariance

    if gravity not in GRAVITIES:
        raise ValueError(f"env_bias_ratio supports gravities {GRAVITIES}, not {gravity!r}")
    if not np.isclose(redshift, 0.25, rtol=0, atol=1e-12):
        raise ValueError("env_bias_ratio supports redshift 0.25 only")
    models = _requested_models(imodels)
    keys = theta_keys_for(gravity)
    path = _resolve_path(measurements, gravity)
    metadata = halocat.read_environment_property_metadata(path)
    _check_contract_metadata(metadata, path)
    frame, per_box = halocat.load_environment_property_measurements(
        path, verify=True, include_bias_per_box=True, cleaning=CLEANING)
    _validate_export(frame, metadata, gravity, redshift)
    design = _model_rows(frame[frame["sample_role"] == "design"], models)
    X = _theta_rows(design, gravity, models)
    Xn, x_mean, x_std = theta.standardize(X, keys)
    Y, _, valid = _ratios(design)
    response_valid = valid.copy()
    error, joint_covariance, noise_factors, covariance_details = assemble_ratio_covariance(
        design, per_box, models)
    valid &= covariance_details["covariance_valid_mask"]
    Y, Yerr = np.where(valid, Y, np.nan), np.where(valid, error, np.nan)
    joint_covariance = np.where(valid[:, :, None] & valid[:, None, :], joint_covariance, np.nan)
    noise_factors = np.where(valid[:, None, :], noise_factors, np.nan)
    if np.any(valid & (~np.isfinite(Yerr) | (Yerr <= 0))):
        raise ValueError("valid joint bias covariance produced invalid ratio SEM")
    anchors = {str(model): _anchor_entry(frame, per_box, gravity, model, keys)
               for model in ANCHOR_IMODELS[gravity]}
    # Individually valid b_q cells, for comparison with upstream tables only.
    reference_Y, reference_err, _ = _ratios(design, require_response=False)
    source = {
        "path": str(path), "loader": "halocat.load_environment_property_measurements",
        "verify": True, "cleaning": deepcopy(metadata.get("cleaning")),
        "schema": metadata["schema"], "schema_version": metadata["schema_version"],
        "files": deepcopy(metadata["files"]),
        "parquet": deepcopy(metadata["files"]["parquet"]),
        "parquet_sha256": metadata["files"]["parquet"]["sha256"],
        "provenance": deepcopy(metadata["provenance"]),
        "bias_box_pairing": deepcopy(metadata.get("bias_box_pairing")),
    }
    approximations = {
        "ratio_delta_method": {
            "formula": "J Cov(mean bias) J^T",
            "scope": "first-order ratio of ensemble means; joint numerator-denominator covariance retained"},
        "quartile_fractions": {
            "values": [0.25] * N_QUARTILES,
            "reason": "prediction retains the handoff's equal-quarter normalization; exact measured fractions are separately recorded",
            "exact_count_weighted_sum_rule_available": True,
        },
    }
    meta = {
        "property": "env_bias_ratio", "quantity": "b_q / b_allenv",
        "gravity": gravity, "redshift": float(redshift),
        "data_contract": deepcopy(DATA_CONTRACT),
        "source": source,
        "cache_key": {
            "property": "env_bias_ratio", "data_version": 3,
            "data_contract": DATA_CONTRACT["id"],
            "parquet_sha256": source["parquet_sha256"], "files": deepcopy(metadata["files"]),
            "provenance": deepcopy(source["provenance"]),
            "gravity": gravity, "redshift": float(redshift), "imodels": models,
            "target": "b_q / b_allenv", "error": "J Cov(mean[b_q0..b_q3,b_allenv]) J^T",
            "mask": "valid_b_q & valid_bias_response & valid_bias_covariance",
            "coord_order": "mass-major", "quartile_fractions": [0.25] * N_QUARTILES,
        },
        "mass_bin_edges": list(MASS_EDGES), "mass_bin_count": N_MASS,
        "mass_bin_edges_source": "validated against log10M_lo/log10M_hi and metadata mass_bin_count",
        "mass_units": "log10(M / (Msun/h))", "target_shape": [N_MASS, N_QUARTILES],
        "n_targets": N_TARGETS,
        "required_mass_bins": list(range(N_REQUIRED_MASS)),
        "required_targets": N_REQUIRED_TARGETS,
        "required_definition": f"bins entirely below log10M={REQUIRED_LOG10M_MAX:g}",
        "coord_encoding": "4 * mass_bin_index + quartile_index",
        "target_grid": [[m, q] for m in range(N_MASS) for q in range(N_QUARTILES)],
        "quartile_labels": ["E1 (emptiest)", "E2", "E3", "E4 (densest)"],
        "environment": {
            "tracer_selection": "N most massive host haloes at fixed number density",
            "n_tr_hmpc3": 8.0e-4, "R_env_mpch": 10.0,
            "operator": "self-excluded aperture overdensity delta_10",
            "rank_cell_dex": 0.1, "ranking": "global mass cells; sparse top cells merged downward",
            "rng_seed_per_box": 42, "boxsize_mpch": 1024.0,
            "catalogue_cleaning": CLEANING,
            "definition_source": GUIDE + ", 'Strict campaign products (2026-10-02)'",
            "verified_in_table": ["tracer_selection", "tracer_target_ndens_hmpc3"],
        },
        "estimator": {"name": "sign-preserving one-leg cross with full-mass reference",
                      "r_window_mpch": [30.0, 60.0],
                      "window_estimator": metadata["provenance"]["bias_window_estimator"],
                      "definition_source": GUIDE + ", 'Review 2: notes for emulator use', Bias window"},
        "tracer_contract": deepcopy(metadata["tracer_contract"]),
        "upstream_validity_masks": deepcopy(metadata["validity_masks"]),
        "approximations": approximations,
        "valid_mask": valid, "response_valid_mask": response_valid,
        "n_masked_targets": int((~valid).sum()),
        "additional_covariance_masked_cells": int((response_valid & ~valid).sum()),
        "mask_policy": "valid_b_q & valid_bias_response & valid_bias_covariance; NaN in Y, Yerr and Ycov; no imputation",
        "theta_standardisation": {"method": "haloemu.core.theta.standardize",
                                  "imodels": models, "ddof": 0, "anchor_included": False},
        "reference_table_statistics": target_statistics(reference_Y, reference_err),
        "reference_table_mask": "valid_b_q only, for comparison with upstream tables; never training",
        "measurement_covariance": covariance_details,
        "quartile_fractions_measured": design[[f"f_q{q}" for q in range(N_QUARTILES)]].to_numpy().reshape(
            len(models), N_MASS, N_QUARTILES),
        "anchors": anchors,
        "anchor": anchors["0"],
        "simulation_seed_pairing": _seed_pairing(per_box, models),
        "support_notes": [
            f"{gravity} z=0.25, log10M 12.5--15.5 in {N_MASS} bins, with a wide final [14.5,15.5) bin",
            f"bins {N_REQUIRED_MASS}--{N_MASS - 1} reach log10M>=13.9 and are noise-limited; "
            "no cosmology-information claim above log10M=14",
            "large-scale bias measured over r=30--60 Mpc/h (ratio of sums) with this specific environment operator",
            "LCDM 6, 14, 22, 27, 30, 38, 46, 54: xi_mm nearly vanishes in the window; biases noisier (review 2, R4c)",
            "model 1: fixed-density tracer threshold reaches incomplete haloes (review 2, R1)",
            "the five design phases are common-mode noise and LOO understates the error; "
            "anchors[...]['independent'] holds the independent anchor boxes (review 2, R7)",
            STALE_ARTIFACT_NOTE,
        ],
    }
    bundle = TrainingBundle(
        X=X, Xn=Xn, x_mean=x_mean, x_std=x_std, Y=Y, Yerr=Yerr,
        coord=np.arange(N_TARGETS, dtype=float), theta_keys=keys,
        imodels=np.asarray(models, dtype=int), meta=meta,
        Ycov=joint_covariance, noise_factors=noise_factors,
    )
    logger(f"[env_bias_ratio] {gravity} z={redshift:g}: {len(models)} design models, "
           f"{N_TARGETS} targets, {meta['n_masked_targets']} masked cells; anchors "
           f"{list(ANCHOR_IMODELS[gravity])} held out")
    return bundle


def data_diagnostics(bundle):
    """Report measured closure and covariance rank, without altering targets.

    Covariance uses only cosmologies with all targets present. Rank of the
    measured covariance need not equal the ideal fixed-fraction bound
    (three independent ratios per bin): counts vary and equal-weight closure
    is approximate. The rank after removing each bin's common direction is a
    separate diagnostic, never a projection applied to Y.
    """
    values = bundle.Y.reshape(-1, N_MASS, N_QUARTILES)
    closure = values.mean(axis=2) - 1.0  # NaN if any quartile is absent
    per_bin = []
    for mass_bin in range(N_MASS):
        good = np.isfinite(closure[:, mass_bin])
        deviations = closure[good, mass_bin]
        per_bin.append({
            "mass_bin_index": mass_bin, "count": int(good.sum()),
            "max_abs_deviation": float(np.max(abs(deviations))) if good.any() else None,
            "mean_deviation": float(deviations.mean()) if good.any() else None,
            "imodels_above_0p01": bundle.imodels[good][abs(deviations) > 0.01].tolist(),
        })
    complete = np.isfinite(bundle.Y).all(axis=1)
    raw_rank = contrast_rank = None
    eigenvalues = np.array([])
    if complete.sum() >= 2:
        cov = np.cov(bundle.Y[complete], rowvar=False, ddof=1)
        raw_rank = int(np.linalg.matrix_rank(cov))
        eigenvalues = np.linalg.eigvalsh(cov)
        contrasts = values[complete] - values[complete].mean(axis=2, keepdims=True)
        contrast_rank = int(np.linalg.matrix_rank(
            np.cov(contrasts.reshape(-1, N_TARGETS), rowvar=False, ddof=1)))
    return {
        "training_statistics": target_statistics(bundle.Y, bundle.Yerr),
        "reference_table_statistics": bundle.meta["reference_table_statistics"],
        "sum_rule": {"fractions": [0.25] * N_QUARTILES, "exact_counts_available": True,
                     "exact_counts_used": False,
                     "deviations": closure, "per_bin": per_bin},
        "covariance": {"complete_imodels": bundle.imodels[complete],
                       "raw_rank": raw_rank, "eigenvalues": eigenvalues,
                       "rank_method": "numpy.linalg.matrix_rank, default floating-point tolerance",
                       "ideal_fixed_fraction_rank_bound": (N_QUARTILES - 1) * N_MASS,
                       "contrast_projection_rank": contrast_rank,
                       "projection_applied_to_training": False},
    }
