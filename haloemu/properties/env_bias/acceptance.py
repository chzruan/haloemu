"""Acceptance specification v2 of the environment-quartile bias ratios.

The frozen specification is ``haloemu/properties/env_bias_acceptance_v2.json``
(2026-10-05); its sha256 is recorded in the campaign README before any
evidence is computed. Two stages, kept apart on purpose:

* :func:`development_checks` uses the leave-one-cosmology-out predictions on
  the design and the anchors' *shared* boxes (the boxes that share the five
  design phases). Nothing derived from the independent boxes is touched.
* :func:`independent_evidence` uses the anchors' independent boxes, once,
  and only for an emulator whose development record passed and whose stored
  specification hash matches.

All statistics are in absolute ratio units; no fractional residual is used.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .data import N_MASS, N_QUARTILES, N_REQUIRED_TARGETS, N_TARGETS
from .validation import per_target_metrics

_SPEC_DIR = Path(__file__).resolve().parents[1]
#: Frozen specifications. v2 (2026-10-05) is kept as the record its
#: development verdicts were written under; v3 and v4 (2026-10-06) followed;
#: the release of 2026-10-07 was judged under v4.
SPEC_PATHS = {"v2": _SPEC_DIR / "env_bias_acceptance_v2.json",
              "v3": _SPEC_DIR / "env_bias_acceptance_v3.json",
              "v4": _SPEC_DIR / "env_bias_acceptance_v4.json"}
SPEC_PATH = SPEC_PATHS["v2"]
SPEC_NAME = SPEC_PATH.name


def load_spec(path=SPEC_PATH):
    """Return the specification and the sha256 of the file as committed.

    ``path`` is a file or one of the keys of :data:`SPEC_PATHS`. The file
    name is added under ``"_file"`` for the records.
    """
    if isinstance(path, str) and path in SPEC_PATHS:
        path = SPEC_PATHS[path]
    raw = Path(path).read_bytes()
    spec = json.loads(raw)
    if spec.get("version") not in (2, 3, 4):
        raise ValueError(f"{path}: expected acceptance specification version 2, 3 or 4")
    spec["_file"] = Path(path).name
    required = spec["required_mass_bins"]
    if (list(required) != list(range(len(required))) or 4 * len(required) > N_REQUIRED_TARGETS
            or int(spec["required_targets"]) != 4 * len(required)):
        raise ValueError("required_mass_bins must be leading bins inside the data layer's required region, "
                         "with required_targets = 4 x their number")
    return spec, hashlib.sha256(raw).hexdigest()


def excess_error(residual, sem):
    """sqrt(max(mean(r^2 - sem^2), 0)) over finite pairs; NaN when none."""
    r = np.asarray(residual, dtype=float).ravel()
    s = np.asarray(sem, dtype=float).ravel()
    ok = np.isfinite(r) & np.isfinite(s)
    if not ok.any():
        return float("nan")
    return float(np.sqrt(max(float(np.mean(r[ok] ** 2 - s[ok] ** 2)), 0.0)))


def common_mode_fraction(noise_factors, *, clip=0.95):
    """Share of each cell's error variance that is a pattern common to all designs.

    ``noise_factors`` are the per-box influences ``(N, B, Nc)`` of the design
    rows, centred per design, with ``sum_b f^2 = SEM^2``. With shared initial
    phases the influence of box ``b`` has the same sign pattern in every
    design; ``C_j = sum_b (mean_i f_ibj)^2 / mean_i sum_b f_ibj^2``. Independent
    phases give about ``1/N``. No anchor enters.
    """
    factors = np.asarray(noise_factors, dtype=float)
    if factors.ndim != 3:
        raise ValueError("noise factors must have shape (N, B, Nc)")
    fraction = np.full(factors.shape[2], np.nan)
    finite = np.isfinite(factors).all(axis=1)
    for j in range(factors.shape[2]):
        rows = finite[:, j]
        if rows.sum() < 3:
            continue
        f = factors[rows, :, j]
        total = float(np.mean(np.sum(f ** 2, axis=1)))
        if total > 0:
            fraction[j] = float(np.sum(f.mean(axis=0) ** 2)) / total
    return np.clip(fraction, 0.0, clip)


def tolerance(block, quartile):
    """Per-quartile tolerance from a ``{"E1_E3": x, "E4": y}`` block (quartile 1-4)."""
    return float(block["E4"] if int(quartile) == 4 else block["E1_E3"])


def _finite(values):
    values = np.asarray(values, dtype=float)
    return values[np.isfinite(values)]


def _as_bool(value):
    """True when ``value`` is a finite number (zero included); never its truthiness."""
    try:
        return bool(np.isfinite(value))
    except TypeError:
        return False


def _closure(predictions):
    """Largest |mean_q rho_q - 1| over the bins of every prediction row."""
    rows = np.asarray(predictions, dtype=float).reshape(-1, N_MASS, N_QUARTILES)
    return float(np.nanmax(abs(rows.mean(axis=2) - 1)))


def anchor_comparison(artifact, anchor, sample, *, shared_phase=None):
    """Prediction at an anchor against one of its box samples (shared or independent).

    ``shared_phase`` (specification v4): False for boxes that share the design
    phases (the emulator's variance without the shared-phase term), True for
    independent boxes (with it). None leaves the emulator's default, as in v2/v3.
    """
    options = {} if shared_phase is None else {"shared_phase": bool(shared_phase)}
    prediction, variance = artifact.predict(anchor["X"], return_var=True, **options)
    prediction = np.asarray(prediction, dtype=float)
    variance = np.asarray(variance, dtype=float)
    measurement = np.asarray(sample["Y"], dtype=float)
    error = np.asarray(sample["Yerr"], dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (prediction - measurement) / np.sqrt(variance + error ** 2)
    return {"label": anchor["label"], "imodel": int(anchor["imodel"]),
            "shared_phase_term_in_variance": shared_phase,
            "iboxes": list(sample["iboxes"]), "n_boxes": np.asarray(sample["n_boxes"]).tolist(),
            "prediction": prediction, "variance": variance, "measurement": measurement,
            "measurement_error": error, "residual": prediction - measurement, "z": z}


def development_checks(loo, bundle, artifact, spec):
    """Evaluate the development checks D1-D6 of the specification.

    ``loo`` is the record returned by :func:`validation.run_loo` on every
    design. ``artifact`` is the emulator fitted to all designs (used for the
    anchors' shared boxes and the sum rule of its own predictions).
    """
    dev = spec["development"]
    required = int(spec["required_targets"])
    if required % N_QUARTILES or not 0 < required <= N_REQUIRED_TARGETS:
        raise ValueError("specification and data layer disagree on the required targets")
    prediction = np.asarray(loo["prediction"], dtype=float)
    variance = np.asarray(loo["variance"], dtype=float)
    rows, z = per_target_metrics(prediction, variance, bundle.Y, bundle.Yerr)
    residual = prediction - bundle.Y
    version = int(spec.get("version", 2))
    if version >= 3:
        if getattr(bundle, "noise_factors", None) is None:
            raise ValueError("specification v3 needs the design rows' per-box noise factors")
        common = common_mode_fraction(bundle.noise_factors)
        with np.errstate(invalid="ignore", divide="ignore"):
            z_independent = residual / np.sqrt(variance + (1 - common)[None, :] * bundle.Yerr ** 2)
    else:
        lo, hi = dev["D2_rms_z_range"]
    information = {int(k[1]): set(v) for k, v in dev["D4_information_cells"].items()}
    for j, row in enumerate(rows):
        q, m = row["quartile"], row["mass_bin"]
        row["required"] = j < required
        row["excess_error"] = excess_error(residual[:, j], bundle.Yerr[:, j])
        row["D3a_tolerance"] = tolerance(dev["D3a_cell_excess_error_max"], q)
        tail_ok = (_as_bool(row["fraction_abs_z_gt_2"])
                   and row["fraction_abs_z_gt_2"] < dev["D2_tail_fraction_max"])
        if version >= 3:
            zj = z_independent[:, j]
            good = np.isfinite(zj)
            row["common_mode_fraction"] = float(common[j])
            row["rms_z_independent"] = float(np.sqrt(np.mean(zj[good] ** 2))) if good.any() else float("nan")
            row["pass_D2"] = (_as_bool(row["rms_z"]) and row["rms_z"] <= dev["D2_rms_z_max"] and tail_ok
                              and _as_bool(row["rms_z_independent"])
                              and row["rms_z_independent"] >= dev["D2_rms_z_independent_min"])
        else:
            row["pass_D2"] = _as_bool(row["rms_z"]) and lo <= row["rms_z"] <= hi and tail_ok
        row["pass_D3a"] = _as_bool(row["excess_error"]) and row["excess_error"] <= row["D3a_tolerance"]
        row["D4_applies"] = m in information.get(q, set())
        row["pass_D4"] = (not row["D4_applies"]) or (
            _as_bool(row["loo_rmse"]) and row["loo_rmse"] < row["design_spread"])
    req_rows = rows[:required]
    z_req = _finite(z[:, :required])
    pooled = {
        "rms_z": float(np.sqrt(np.mean(z_req ** 2))) if z_req.size else float("nan"),
        "fraction_abs_z_gt_2": float(np.mean(abs(z_req) > 2)) if z_req.size else float("nan"),
        "n_z": int(z_req.size),
    }
    plo, phi = dev["D2b_pooled_rms_z_range"]
    pooled["pass_rms_z"] = _as_bool(pooled["rms_z"]) and plo <= pooled["rms_z"] <= phi
    pooled["pass_tail"] = (_as_bool(pooled["fraction_abs_z_gt_2"])
                           and pooled["fraction_abs_z_gt_2"] < dev["D2b_pooled_tail_fraction_max"])
    quartile = {}
    for q in range(1, N_QUARTILES + 1):
        cols = [j for j in range(required) if j % N_QUARTILES == q - 1]
        value = excess_error(residual[:, cols], bundle.Yerr[:, cols])
        tol = tolerance(dev["D3b_quartile_excess_error_max"], q)
        quartile[f"E{q}"] = {"excess_error": value, "tolerance": tol,
                             "pass": _as_bool(value) and value <= tol,
                             "n_pairs": int(np.isfinite(residual[:, cols]).sum())}
    scored = all(row["n_scored"] == row["n_valid"] and row["n_valid"] > 0 for row in req_rows)

    anchors = {}
    anchor_predictions = []
    for key, anchor in bundle.meta["anchors"].items():
        if "shared" not in anchor:
            raise ValueError(f"anchor {key} has no shared-box sample; the data layer must provide it")
        # v4: the shared boxes carry the same five-phase offset as the design,
        # so the shared-phase term stays out of this comparison.
        comparison = anchor_comparison(artifact, anchor, anchor["shared"],
                                       shared_phase=False if version >= 4 else None)
        zz = comparison["z"][0, :required]
        comparison["max_abs_z_required"] = float(np.nanmax(abs(zz))) if np.isfinite(zz).any() else float("nan")
        comparison["n_required_scored"] = int(np.isfinite(zz).sum())
        if version >= 3:
            cells_scored = np.isfinite(zz)
            comparison["n_cells_abs_z_above_3"] = int(np.sum(abs(zz[cells_scored]) > dev["D6_abs_z_max"]))
            comparison["pass_D6"] = (bool(cells_scored.all())
                                     and comparison["n_cells_abs_z_above_3"] <= dev["D6_cells_allowed_above"]
                                     and comparison["max_abs_z_required"] <= dev["D6_abs_z_hard_max"])
        else:
            comparison["pass_D6"] = (_as_bool(comparison["max_abs_z_required"])
                                     and comparison["max_abs_z_required"] <= dev["D6_shared_anchor_abs_z_max"])
        anchors[str(key)] = comparison
        anchor_predictions.append(comparison["prediction"])
    closure = _closure(np.vstack([prediction[np.isfinite(prediction).all(axis=1)]] + anchor_predictions))

    imodels = list(np.asarray(bundle.imodels).tolist())
    model_1 = None
    if 1 in imodels:
        i = imodels.index(1)
        model_1 = {"imodel": 1, "residual": residual[i, :required], "z": z[i, :required],
                   "rms_z_required": float(np.sqrt(np.nanmean(z[i, :required] ** 2))),
                   "max_abs_z_required": float(np.nanmax(abs(z[i, :required]))),
                   "note": "lowest-Omega_m corner with an incomplete catalogue just below its tracer threshold (review 2, R1); scored like every design"}

    gates = {
        "D1_all_designs_scored": bool(scored),
        "D2_calibration_cells": all(row["pass_D2"] for row in req_rows),
        "D2b_calibration_pooled": bool(pooled["pass_rms_z"] and pooled["pass_tail"]),
        "D3a_cell_excess_error": all(row["pass_D3a"] for row in req_rows),
        "D3b_quartile_excess_error": all(v["pass"] for v in quartile.values()),
        "D4_information": all(row["pass_D4"] for row in req_rows),
        "D5_sum_rule": bool(np.isfinite(closure) and closure <= dev["D5_sum_rule_max"]),
        "D6_shared_anchor": bool(anchors) and all(a["pass_D6"] for a in anchors.values()),
    }
    failed_cells = {name: [j for j, row in enumerate(req_rows) if not row[flag]]
                    for name, flag in (("D2", "pass_D2"), ("D3a", "pass_D3a"), ("D4", "pass_D4"))}
    return {
        "stage": "development", "spec_name": spec.get("_file", SPEC_NAME), "spec_version": version,
        "required_targets": required, "per_target": rows, "z": z,
        "pooled": pooled, "quartile_excess_error": quartile, "sum_rule_max_deviation": closure,
        "anchors_shared": anchors, "model_1": model_1,
        "failed_required_cells": failed_cells, "gates": gates,
        "passed": all(gates.values()),
        "independent_boxes_touched": False,
    }


def independent_evidence(artifact, bundle, spec, *, spec_sha256, development):
    """Evaluate I1-I3 on the anchors' independent boxes. Call exactly once."""
    if not development.get("passed"):
        raise RuntimeError("independent evidence is read only for an emulator that passed every development check")
    if development.get("spec_sha256") not in (None, spec_sha256):
        raise RuntimeError("the development record was judged under another specification")
    stored = (getattr(artifact, "meta", {}) or {}).get("acceptance", {})
    if stored.get("spec_sha256") != spec_sha256:
        raise RuntimeError("the emulator does not carry the hash of this frozen specification")
    ind = spec["independent"]
    required = int(spec["required_targets"])
    version = int(spec.get("version", 2))
    if version >= 4 and getattr(artifact, "shared_phase_covariance", None) is None:
        raise RuntimeError("specification v4 judges the emulator's full variance; attach the shared-phase term first")
    pooled_rule = "I3_quartile_rms_residual_max" in ind
    cell_block = ind["I3_quartile_rms_residual_max"] if pooled_rule else ind["I3_abs_residual_max"]
    anchors = {}
    for key, anchor in bundle.meta["anchors"].items():
        if "independent" not in anchor:
            raise ValueError(f"anchor {key} has no independent-box sample")
        comparison = anchor_comparison(artifact, anchor, anchor["independent"],
                                       shared_phase=True if version >= 4 else None)
        zz = comparison["z"][0, :required]
        rr = comparison["residual"][0, :required]
        finite = np.isfinite(zz)
        above = int(np.sum(abs(zz[finite]) > ind["I1_abs_z_max"]))
        tolerances = np.array([tolerance(cell_block, j % N_QUARTILES + 1) for j in range(required)])
        quartile_rms = {}
        for q in range(1, N_QUARTILES + 1):
            values = rr[(np.arange(required) % N_QUARTILES) == q - 1]
            values = values[np.isfinite(values)]
            rms = float(np.sqrt(np.mean(values ** 2))) if values.size else float("nan")
            quartile_rms[f"E{q}"] = {"rms_residual": rms, "tolerance": tolerance(cell_block, q),
                                     "pass": bool(np.isfinite(rms) and rms <= tolerance(cell_block, q))}
        comparison.update({
            "n_required_scored": int(finite.sum()),
            "n_cells_abs_z_above_3": above,
            "max_abs_z_required": float(np.max(abs(zz[finite]))) if finite.any() else float("nan"),
            "rms_z_required": float(np.sqrt(np.mean(zz[finite] ** 2))) if finite.any() else float("nan"),
            "mean_z_required": float(np.mean(zz[finite])) if finite.any() else float("nan"),
            "max_abs_residual_over_tolerance": float(np.nanmax(abs(rr) / tolerances)),
            "I3_tolerances": tolerances,
            "I3_rule": "rms residual per quartile over the required bins" if pooled_rule else "abs residual per cell",
            "quartile_rms_residual": quartile_rms,
        })
        comparison["pass_I1"] = (finite.all() and above <= ind["I1_cells_allowed_above"]
                                 and comparison["max_abs_z_required"] <= ind["I1_abs_z_hard_max"])
        comparison["pass_I2"] = (_as_bool(comparison["rms_z_required"])
                                 and comparison["rms_z_required"] <= ind["I2_rms_z_max"]
                                 and abs(comparison["mean_z_required"]) <= ind["I2_abs_mean_z_max"])
        if pooled_rule:
            comparison["pass_I3"] = bool(finite.all()) and all(v["pass"] for v in quartile_rms.values())
        else:
            comparison["pass_I3"] = (_as_bool(comparison["max_abs_residual_over_tolerance"])
                                     and comparison["max_abs_residual_over_tolerance"] <= 1.0)
        anchors[str(key)] = comparison
    gates = {name: bool(anchors) and all(a[flag] for a in anchors.values())
             for name, flag in (("I1_cells", "pass_I1"), ("I2_pooled", "pass_I2"), ("I3_absolute", "pass_I3"))}
    return {"stage": "independent", "spec_name": spec.get("_file", SPEC_NAME),
            "spec_version": int(spec.get("version", 2)), "spec_sha256": spec_sha256,
            "required_targets": required, "anchors_independent": anchors, "gates": gates,
            "passed": all(gates.values()), "read_once": True}


def per_target_table(record):
    """Flat rows for CSV output: the per-target metrics with the v2 flags."""
    return [dict(row) for row in record["per_target"]]


def summary_lines(record):
    """Plain-language summary of a development or independent record."""
    lines = [f"Stage: {record['stage']}; spec {record['spec_name']}; "
             f"result: **{'PASS' if record['passed'] else 'FAIL'}**", "",
             "| Check | Pass |", "|---|---|"]
    lines += [f"| {name} | {'yes' if ok else 'no'} |" for name, ok in record["gates"].items()]
    if record["stage"] == "development":
        pooled = record["pooled"]
        lines += ["", "| Pooled over the required cells | Value |", "|---|---:|",
                  f"| rms z | {pooled['rms_z']:.3f} |",
                  f"| fraction with abs z above 2 | {pooled['fraction_abs_z_gt_2']:.3f} |",
                  f"| z values | {pooled['n_z']} |",
                  f"| largest sum-rule deviation | {record['sum_rule_max_deviation']:.2e} |"]
        req_rows = record["per_target"][:record["required_targets"]]
        if req_rows and "rms_z_independent" in req_rows[0]:
            lines += [f"| smallest per-cell rms z | {min(r['rms_z'] for r in req_rows):.3f} |",
                      f"| smallest per-cell rms z with the independent part of the error | {min(r['rms_z_independent'] for r in req_rows):.3f} |",
                      f"| largest per-cell rms z | {max(r['rms_z'] for r in req_rows):.3f} |",
                      f"| largest common-mode fraction | {max(r['common_mode_fraction'] for r in req_rows):.3f} |"]
        lines += ["",
                  "| Quartile | Excess error | Tolerance | Pass |", "|---|---:|---:|---|"]
        for q, v in record["quartile_excess_error"].items():
            lines.append(f"| {q} | {v['excess_error']:.4f} | {v['tolerance']:.3f} | {'yes' if v['pass'] else 'no'} |")
        lines += ["", "| Anchor (shared boxes) | Boxes | Largest abs z, required cells | Cells above 3 | Pass |", "|---|---|---:|---:|---|"]
        for a in record["anchors_shared"].values():
            above = a.get("n_cells_abs_z_above_3", "n/a")
            lines.append(f"| {a['label']} | {a['iboxes'][0]}-{a['iboxes'][-1]} | {a['max_abs_z_required']:.2f} | {above} | {'yes' if a['pass_D6'] else 'no'} |")
        if record["model_1"] is not None:
            m1 = record["model_1"]
            lines += ["", f"Model 1 (reported separately): rms z {m1['rms_z_required']:.2f}, "
                          f"largest abs z {m1['max_abs_z_required']:.2f} over the required cells."]
        failed = {k: v for k, v in record["failed_required_cells"].items() if v}
        if failed:
            lines += ["", "Failed required cells (index = 4 x bin + quartile - 1): " +
                      "; ".join(f"{k}: {v}" for k, v in failed.items())]
    else:
        lines += ["", "| Anchor (independent boxes) | Cells abs z above 3 | Largest abs z | rms z | mean z | Largest abs residual over tolerance | I1 | I2 | I3 |",
                  "|---|---:|---:|---:|---:|---:|---|---|---|"]
        if any("quartile_rms_residual" in a for a in record["anchors_independent"].values()):
            head = ["", "| Anchor | rms residual E1 | E2 | E3 | E4 | Shared-phase term in the variance |", "|---|---:|---:|---:|---:|---|"]
            for a in record["anchors_independent"].values():
                q = a["quartile_rms_residual"]
                head.append(f"| {a['label']} | " + " | ".join(f"{q[k]['rms_residual']:.4f}" for k in ("E1", "E2", "E3", "E4"))
                            + f" | {'yes' if a.get('shared_phase_term_in_variance') else 'no'} |")
            trailer = head
        else:
            trailer = []
        for a in record["anchors_independent"].values():
            lines.append(f"| {a['label']} | {a['n_cells_abs_z_above_3']} | {a['max_abs_z_required']:.2f} | "
                         f"{a['rms_z_required']:.2f} | {a['mean_z_required']:+.2f} | "
                         f"{a['max_abs_residual_over_tolerance']:.2f} | "
                         f"{'yes' if a['pass_I1'] else 'no'} | {'yes' if a['pass_I2'] else 'no'} | {'yes' if a['pass_I3'] else 'no'} |")
        lines += trailer
    return lines
