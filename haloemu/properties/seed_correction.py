"""The data-side seed correction of the z = 0.25 matter training sets (halocat releases v1 and v2).

The 68 training cosmologies were run with the five white-noise seeds of the
LCDM fiducial's boxes 1-5, so every five-box mean carries one realisation of
the cosmic variance. halocat's ``seed_correction`` package removes it from
the data: ``assemble_pk_mm_emulator_training_set(..., seed_correction="v1")``
corrects every box's P(k) (the box's own Zel'dovich term subtracted and the
fixed ratio C applied on k <= 1 h/Mpc, the fixed ratio alone on 1 < k <= 6,
nothing beyond) and ``assemble_xi_mm_emulator_training_set`` transforms the
corrected spectrum. The matter loaders of haloemu forward the keyword
(``pk_mm.load_pk_training_data``, ``xi_mm.load_xi_training_data``,
``boost.load_boost_training_data``) and record what was applied in
``bundle.meta["seed_correction"]`` through :func:`bundle_block`.

An emulator trained on corrected data carries no predict-time block
(``FROZEN_SEED_CORRECTION.md``: one treatment per emulator, never both), and
its training error gains the correction's paired term in quadrature on the
diagonal: the record's ``sigma_paired / q_ref`` (a fraction of the LCDM
fiducial's value; for xi_mm the fiducial's |xi| is floored at the record's
``xi_floor``) times each cosmology's own value (:func:`paired_error`). The
five-box covariance of the mean plus that diagonal term is passed to the
Gaussian-process fit as ``Ycov`` (:func:`training_noise`); without a paired
term the ``Ycov`` route equals the released ``Ybox`` route (the same projected
covariance), which the released recipes keep when no correction is applied.
``sigma_common`` is coherent across cosmologies and is a systematic, not a
training error; ``sigma_fixed`` (the fixed vector's design miss) is recorded.

The release is an argument of every function here (``"v1"`` or ``"v2"``);
:data:`RELEASE` is only the default of the session-2 build, which serves
nothing. Release v2 (halocat 20fe184, 2026-10-25) re-centres the hybrid on
the raw mean of boxes 6-100 at 0.3 < k <= 1 and builds every Zel'dovich term
with the amplitude-corrected ZeNBu tables; its record names the reference as
applied (``extras/q_ref_cv`` for P(k), ``extras/xi_ref_cv`` for xi, a
transform of the mean spectrum). The LCDM fiducial row of the matter
emulators on v2 is that reference (decision D2.10 of the retrain plan), with
the per-box values of the reference as its noise model
(:func:`applied_reference_boxes`, :func:`reference_row`).

Nothing here reads a catalogue; halocat is imported lazily.
"""

from __future__ import annotations

import numpy as np

#: the release of the session-2 build (2026-10-25; nothing it built is served); every other caller names its release
RELEASE = "v1"
#: the boxes of the LCDM fiducial the reference of every release is built from
REFERENCE_BOXES = tuple(range(6, 101))
#: the relative tolerance of a training grid against the record's grid: halocat's own ``apply.check_k_grid`` (1e-3).
#: The supplement models 69-72 are measured on a k grid 4e-6 (relative) off model 1's and the record's, which the
#: earlier 1e-6 refused for a supplement model assembled alone (review finding 9 of session 2b). The record's grids
#: are spaced by at least 3.1 per cent (k) and 3.7 per cent (r), so the nearest-bin match below cannot pick a wrong
#: bin at this tolerance.
GRID_RTOL = 1e-3

PAIRED_ERROR_NOTE = (
    "sigma_paired / q_ref of the record (xi_mm: the fiducial's |xi| floored at the record's xi_floor) times each "
    "cosmology's own value (floored likewise), added in quadrature on the diagonal of the five-box covariance of the "
    "mean (Ycov); the PCA weights use the five-box error with the same term in quadrature")
SIGMA_COMMON_NOTE = ("coherent across cosmologies; reported as a systematic in meta['seed_correction']; neither a "
                     "training error nor part of the served variance")


def assembler_kwargs(seed_correction):
    """The keyword the halocat assemblers take (nothing when no correction is asked for)."""
    return {} if seed_correction is None else {"seed_correction": str(seed_correction)}


def record_on_grid(statistic: str, seed_correction, coord):
    """The release's record of ``statistic`` (``pk_mm`` or ``xi_mm``) with its vectors on ``coord``.

    ``coord`` must be a subset of the record's grid (k for P(k), r for xi; relative tolerance :data:`GRID_RTOL`, as
    halocat's own check): the P(k) grid is GLAM's 147 bins and the xi grid the 117 radii of the suite's transform,
    from which the loaders keep a window.
    """
    from halocat.seed_correction.apply import correction_identity, load_release

    rec = load_release(seed_correction, [statistic])[statistic]
    grid_key = "k" if statistic == "pk_mm" else "r"
    grid = np.asarray(rec.bins[grid_key], dtype=np.float64)
    coord = np.asarray(coord, dtype=np.float64)
    idx = np.array([int(np.argmin(np.abs(grid - c))) for c in coord], dtype=int)
    if coord.size == 0 or not np.allclose(grid[idx], coord, rtol=GRID_RTOL, atol=0.0):
        raise ValueError(f"the {statistic} grid is not a subset of the correction record's {grid_key} grid")
    fields = {}
    for name in ("C", "D", "q_ref", "sigma_common", "sigma_paired", "sigma_unpaired", "sigma_fixed"):
        value = getattr(rec, name)
        fields[name] = None if value is None else np.asarray(value, dtype=np.float64)[idx]
    fields["construction"] = np.asarray(rec.construction)[idx].astype(int)
    floor = float(rec.attrs.get("xi_floor", 0.0)) if statistic == "xi_mm" else 0.0
    amplitude = np.abs(fields["q_ref"])
    if floor > 0:
        amplitude = np.maximum(amplitude, floor)
    identity = correction_identity(rec)
    return {"record": rec, "identity": identity, "fields": fields, "index": idx, "amplitude_floor": floor,
            "sigma_paired_frac": fields["sigma_paired"] / amplitude,
            "sigma_common_frac": fields["sigma_common"] / amplitude,
            "sigma_unpaired_frac": fields["sigma_unpaired"] / amplitude}


def record_build_attrs(rec) -> dict:
    """What a record says about how it was built: halocat's commit, the recipe (release v2 and later) and the
    estimand note (empty entries are left out)."""
    out = {}
    for key, name in (("halocat_git_sha", "halocat_git_sha"), ("recipe_json", "recipe_json"),
                      ("estimand_note", "estimand_note"), ("k_recentre_min", "k_recentre_min")):
        value = rec.attrs.get(key)
        if value is not None and value != "":
            out[name] = value.item() if hasattr(value, "item") else value
    return out


def _construction_matches(statistic: str, assembled: dict, coord, codes):
    """Whether the assembler's construction codes equal the record's at the training coordinates (``None`` when the
    assembler's result carries no codes). The codes sit on the assembler's own full grid (xi_mm: the transform's 200
    radii, the record's nearest bin in log r); they are compared at the training coordinates."""
    grid = assembled.get("k" if statistic == "pk_mm" else "r")
    if assembled.get("seed_correction_construction") is None or grid is None:
        return None
    grid = np.asarray(grid, dtype=np.float64)
    coord = np.asarray(coord, dtype=np.float64)
    assembled_codes = np.asarray(assembled["seed_correction_construction"]).astype(int)
    where = np.array([int(np.argmin(np.abs(grid - c))) for c in coord], dtype=int)
    return bool(assembled_codes.size == grid.size and np.allclose(grid[where], coord, rtol=1e-6, atol=0.0)
                and np.array_equal(assembled_codes[where], np.asarray(codes).astype(int)))


def bundle_block(statistic: str, seed_correction, coord, *, assembled=None, legs=None, extra=None) -> dict:
    """The ``meta["seed_correction"]`` block of a training bundle built on corrected data.

    ``assembled`` is the assembler's result dict (one leg; its cache key and ``seed_correction_json`` are
    recorded); ``legs`` maps a gravity to that dict for the paired boosts. ``assembler_construction_matches_record``
    is evaluated for ``assembled`` and, with ``legs``, for every leg (``..._by_leg``); it is true only when every
    evaluated leg matches.
    """
    info = record_on_grid(statistic, seed_correction, coord)
    f = info["fields"]
    keep = ("statistic", "path", "cache_key", "construction_name", "sha256", "size_bytes", "mtime_ns")
    record = {k: info["identity"][k] for k in keep if k in info["identity"]}
    record.update(record_build_attrs(info["record"]))
    block = {
        "treatment": "data-side", "release": str(seed_correction), "statistic": statistic,
        "record": record,
        "applied_through": "pk_mm" if statistic == "xi_mm" else "pk_mm",
        "construction": f["construction"],
        "construction_codes": {"0": "none", "1": "ratio", "2": "hybrid (the box's Zel'dovich term, then the ratio)"},
        "sigma_paired_frac": info["sigma_paired_frac"],
        "sigma_common_frac": info["sigma_common_frac"],
        "sigma_unpaired_frac": info["sigma_unpaired_frac"],
        "sigma_fixed": f["sigma_fixed"],
        "amplitude_floor": info["amplitude_floor"],
        "paired_error": PAIRED_ERROR_NOTE,
        "sigma_common_note": SIGMA_COMMON_NOTE,
        "predict_time_block": "none",
        "seed_debias_keyword": "inert",
    }
    if assembled is not None:
        block["assembler_cache_key"] = str(assembled.get("cache_key", ""))
        if assembled.get("seed_correction_json") is not None:
            block["seed_correction_json"] = str(assembled["seed_correction_json"])
        match = _construction_matches(statistic, assembled, coord, f["construction"])
        if match is not None:
            block["assembler_construction_matches_record"] = match
    if legs is not None:
        block["assembler_cache_keys"] = {g: str(d.get("cache_key", "")) for g, d in legs.items()}
        block["seed_correction_json"] = {g: str(d.get("seed_correction_json", "")) for g, d in legs.items()}
        by_leg = {g: _construction_matches(statistic, d, coord, f["construction"]) for g, d in legs.items()}
        block["assembler_construction_matches_record_by_leg"] = by_leg
        if by_leg and all(v is not None for v in by_leg.values()):
            block["assembler_construction_matches_record"] = bool(
                all(by_leg.values()) and block.get("assembler_construction_matches_record", True))
    if extra:
        block.update(extra)
    return block


def paired_error(block: dict | None, scale) -> np.ndarray | None:
    """The paired term of every training row: ``sigma_paired_frac`` times ``|scale|`` (floored), zero on rows the
    block's ``row_mask`` excludes (a fiducial row is not corrected). ``None`` without a block."""
    if block is None:
        return None
    scale = np.atleast_2d(np.asarray(scale, dtype=np.float64))
    frac = np.asarray(block["sigma_paired_frac"], dtype=np.float64)
    if frac.shape != (scale.shape[1],):
        raise ValueError("the paired fraction does not match the training grid")
    # a bin the record does not correct (construction "none": the xi_mm radii beyond the last corrected bin)
    # has no paired term; the record stores NaN there
    construction = block.get("construction")
    none = (np.asarray(construction).astype(int) == 0) if construction is not None else np.zeros(frac.shape, bool)
    if not np.isfinite(frac[~none]).all():
        raise ValueError("the paired fraction must be finite on every corrected bin")
    frac = np.where(none, 0.0, frac)
    floor = float(block.get("amplitude_floor", 0.0))
    amp = np.abs(scale)
    if floor > 0:
        amp = np.maximum(amp, floor)
    err = frac[None, :] * amp
    mask = block.get("row_mask")
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (scale.shape[0],):
            raise ValueError("row_mask does not match the number of training rows")
        err = np.where(mask[:, None], err, 0.0)
    if not np.isfinite(err).all():
        raise ValueError("the paired error must be finite")
    return err


def cov_of_mean(Ybox) -> np.ndarray:
    """The covariance of the mean of each row's realisations, (N, Nc, Nc), as the ``Ybox`` route of
    :class:`haloemu.core.emulator.PCAGPEmulator` projects it (NaN marks a missing realisation)."""
    boxes = np.asarray(Ybox, dtype=np.float64)
    if boxes.ndim != 3:
        raise ValueError("Ybox must have shape (N, B, Nc)")
    finite = np.isfinite(boxes)
    n_col = finite.sum(axis=1)
    if np.any(n_col < 2):
        raise ValueError("every column needs at least two finite realisations")
    safe = np.where(finite, boxes, 0.0)
    mean = safe.sum(axis=1) / n_col
    influence = np.where(finite, (boxes - mean[:, None, :]) / n_col[:, None, :], 0.0)
    n_active = np.any(finite, axis=2).sum(axis=1)
    correction = n_active / (n_active - 1.0)
    return correction[:, None, None] * np.einsum("nbi,nbj->nij", influence, influence, optimize=True)


def training_noise(Ybox, Yerr, paired):
    """``(Yerr_eff, Ycov)`` for the fit: the five-box covariance of the mean with the paired term in quadrature on
    the diagonal, and the per-column error with the same term (the PCA weights). ``paired`` may be ``None``."""
    Yerr = np.asarray(Yerr, dtype=np.float64)
    if paired is None:
        return Yerr, None
    paired = np.asarray(paired, dtype=np.float64)
    cov = cov_of_mean(Ybox)
    n, nt = Yerr.shape
    cov[:, np.arange(nt), np.arange(nt)] += paired ** 2
    return np.sqrt(Yerr ** 2 + paired ** 2), cov


def treatment_entry(block: dict, *, applied_to: str, truth: str, extra=None) -> dict:
    """The ``accuracy["seed_treatment"]`` block of the inventory entry (plan of 2026-10-24, section 5)."""
    frac_p = 100.0 * np.asarray(block["sigma_paired_frac"], dtype=np.float64)
    frac_c = 100.0 * np.asarray(block["sigma_common_frac"], dtype=np.float64)
    codes = np.asarray(block["construction"]).astype(int)
    n_none = int((codes == 0).sum())
    out = {"treatment": "data-side", "release": block["release"], "statistic": block["statistic"],
           "record_cache_key": block["record"].get("cache_key"), "record_sha256": block["record"].get("sha256"),
           "record_path": block["record"].get("path"),
           "applied_to": applied_to,
           "construction": "hybrid on k <= 1 h/Mpc (the box's own Zel'dovich term subtracted, then the fixed ratio), "
                           "the fixed ratio on 1 < k <= 6, none beyond; xi_mm is the transform of the corrected P(k)"
                           + ("; the hybrid re-centred on the raw mean of boxes 6-100 at "
                              f"{block['record']['k_recentre_min']:g} < k <= 1 (the record's estimand note: "
                              f"{block['record'].get('estimand_note', '')})"
                              if block["record"].get("k_recentre_min") is not None else ""),
           "record_halocat_git_sha": block["record"].get("halocat_git_sha"),
           "record_recipe": block["record"].get("recipe_json"),
           "construction_counts_on_training_grid": {"none": n_none, "ratio": int((codes == 1).sum()),
                                                    "hybrid": int((codes == 2).sum())},
           "sigma_common_note": f"coherent across cosmologies ({np.nanmin(frac_c):.3f} to {np.nanmax(frac_c):.3f} per "
                                "cent of the value on the corrected bins of the training grid); a systematic, neither a "
                                "training error nor part of the served variance",
           "sigma_paired_note": f"as a fraction of the record's reference ({np.nanmin(frac_p):.3f} to {np.nanmax(frac_p):.3f} "
                                "per cent on the corrected bins of the training grid) times each cosmology's own value, "
                                "in the training error in quadrature on the diagonal; zero on the bins the record does "
                                f"not correct ({n_none} on this grid)",
           "predict_time_block": "none", "seed_debias_keyword": "inert",
           "validation_truth": truth}
    if extra:
        out.update(extra)
    return out


def served_variance_scope(prop: str, gravity: str, *, anchor: bool = False) -> dict:
    """What ``return_var`` gives and leaves out (session 1's decision D1.6 carried over). ``anchor``: the LCDM
    ``pk_mm`` emulator serves linear theory below its low-k anchor (decision D2.1 removed it from the retrain)."""
    if gravity == "LCDM":
        given = ("the Gaussian-process variance of the principal-component coefficients, propagated to the curve "
                 + (("through the linear-theory baseline and the low-k anchor" if anchor
                     else "through the linear-theory baseline (no low-k anchor: the emulated boost is served at "
                          "every k)") if prop == "pk_mm"
                    else "(the linear-theory baseline is deterministic)"))
        missing = ("sigma_common of the correction (coherent across cosmologies); the transfer error of the fixed "
                   "vector from the LCDM fiducial to other cosmologies; the five-box noise every training cosmology "
                   "shares through the one set of seeds")
    else:
        given = "the Gaussian-process variance of the boost, propagated through the composition with the LCDM emulator"
        missing = ("the error of the LCDM emulator (the LCDM leg), and with it sigma_common and the transfer error of "
                   "the fixed vector; the five-box noise shared through the one set of seeds")
    return {"return_var_gives": given, "return_var_leaves_out": missing,
            "status": "the definition of the served variance is unchanged by this retrain; its values moved with the "
                      "refit; adding the left-out terms is open for the user",
            "note": "it does not establish a calibrated full prediction uncertainty"}


# ------------------------------------------------------------------- the applied reference (release v2, decision D2.10)

def applied_reference_boxes(seed_correction="v2", *, verify="size", logger=print) -> dict:
    """The per-box values of the record's applied reference for the LCDM fiducial's boxes 1-100, rebuilt with
    halocat's own build functions (read only) and checked against the record.

    The reference of release v2 (``extras/q_ref_cv``) is the mean over boxes 6-100 of each box's spectrum after its
    own Zel'dovich term on the hybrid rows below the re-centring wavenumber, and raw on every other row. halocat:
    ``recipes.get_recipe(<release>).active()`` (the release's ZeNBu tables), ``build.matter_inputs`` (the box records of
    the 100 boxes), ``build.recentre_rows`` and ``build._applied`` (the rule the record was built with). Also returned:
    the same values with the coefficient fitted on the first half of the boxes (``beta_half``, the record's split),
    for the split-half test of the fiducial row. Refused unless the mean over boxes 6-100 equals the record's
    reference and their standard error the record's ``sigma_common`` (relative tolerance 1e-12).
    """
    from halocat.seed_correction import BoxSets, build, verdict, zcv_matter
    from halocat.seed_correction.apply import load_release
    from halocat.seed_correction.recipes import get_recipe

    rec = load_release(seed_correction, ["pk_mm"])["pk_mm"]
    if "q_ref_cv" not in rec.extras:
        raise ValueError(f"release {seed_correction}: the pk_mm record names no applied reference")
    rcp = get_recipe(seed_correction)
    sets = BoxSets()
    with rcp.active():
        inputs = build.matter_inputs(sets, with_f5=False, with_f6=False, verify=verify)
    L, k = inputs["L"], np.asarray(inputs["k"], dtype=np.float64)
    boxes = np.asarray(L.boxes, dtype=int)
    rc = build.recentre_rows(k, verdict.default_construction("pk_mm", L.bins, has_control=inputs["ctrl"].has),
                             rcp.k_recentre_min)
    raw = np.asarray(L.values, dtype=np.float64)
    applied = np.asarray(build._applied(L.values, inputs["Lcv"], rc), dtype=np.float64)
    applied_half = np.asarray(build._applied(L.values, inputs["Lcv_half"], rc), dtype=np.float64)
    first, late_groups = zcv_matter.cross_validation_boxes(sets)          # the second half as five-box groups
    second = sorted(int(b) for group in late_groups for b in group)
    ref = np.isin(boxes, np.asarray(REFERENCE_BOXES))
    q = applied[ref].mean(axis=0)
    se = applied[ref].std(axis=0, ddof=1) / np.sqrt(ref.sum())
    checks = {
        "mean_6_100_vs_q_ref_cv_max_rel": float(np.max(np.abs(q / rec.extras["q_ref_cv"] - 1.0))),
        "se_6_100_vs_sigma_common_max_rel": float(np.max(np.abs(se / rec.sigma_common - 1.0))),
        "raw_mean_6_100_vs_q_ref_max_rel": float(np.max(np.abs(raw[ref].mean(axis=0) / rec.q_ref - 1.0))),
        "recentred_rows_equal_record": bool(rc is None and "recentred" not in rec.extras
                                            or np.array_equal(np.asarray(rc, bool),
                                                              np.asarray(rec.extras.get("recentred"), bool))),
        "beta_half_equal_record": bool(np.array_equal(np.asarray(inputs["beta_half"], np.float64),
                                                      np.asarray(rec.extras["beta_half"], np.float64))),
        "k_equal_record": bool(np.allclose(k, rec.bins["k"], rtol=1e-12, atol=0.0))}
    bad = [name for name, v in checks.items()
           if (isinstance(v, bool) and not v) or (not isinstance(v, bool) and not v <= 1e-12)]
    if bad:
        raise RuntimeError(f"the rebuilt per-box reference differs from the record: {bad} ({checks})")
    logger(f"[reference-boxes] release {seed_correction}: {boxes.size} boxes of the LCDM fiducial; mean of boxes "
           f"6-100 equals the record's applied reference (largest relative difference "
           f"{checks['mean_6_100_vs_q_ref_cv_max_rel']:.1e})")
    return {"release": str(seed_correction), "k": k, "boxes": boxes, "raw": raw, "applied": applied,
            "applied_half": applied_half, "recentred": np.asarray(rc, bool), "beta": np.asarray(inputs["ctrl"].beta),
            "beta_half": np.asarray(inputs["beta_half"]), "first_half_boxes": np.asarray(first, int),
            "second_half_boxes": np.asarray(second, int), "record_cache_key": rec.cache_key, "checks": checks,
            "recipe": rcp.to_json()}


def write_reference_boxes(ref: dict, path) -> str:
    """Write :func:`applied_reference_boxes` to ``path`` (npz; refused when the file exists); its sha256."""
    import hashlib
    from pathlib import Path
    import json

    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {k: ref[k] for k in ("release", "record_cache_key", "checks", "recipe")}
    with open(path, "wb") as f:
        np.savez(f, k=ref["k"], boxes=ref["boxes"], raw=ref["raw"], applied=ref["applied"],
                 applied_half=ref["applied_half"], recentred=ref["recentred"], beta=ref["beta"],
                 beta_half=ref["beta_half"], first_half_boxes=ref["first_half_boxes"],
                 second_half_boxes=ref["second_half_boxes"], meta=np.array(json.dumps(meta, sort_keys=True, default=str)))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_reference_boxes(path, *, expected_sha256=None) -> dict:
    """Read a file of :func:`write_reference_boxes` (refused unless it carries ``expected_sha256`` when given)."""
    import hashlib
    import io
    import json
    from pathlib import Path

    payload = Path(path).read_bytes()
    sha = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and sha != expected_sha256:
        raise RuntimeError(f"{path} carries {sha[:12]}, not the recorded {expected_sha256[:12]}")
    with np.load(io.BytesIO(payload), allow_pickle=False) as d:
        out = {k: d[k] for k in d.files if k != "meta"}
        out.update(json.loads(str(d["meta"])))
    out["sha256"] = sha
    return out


def reference_row(statistic: str, seed_correction, coord, theta, boxes_ref: dict, *, boxes=REFERENCE_BOXES,
                  half: bool = False, fftlog=None) -> dict:
    """The LCDM fiducial training row of decision D2.10: the record's applied reference on ``coord`` with the per-box
    values of the reference (``boxes_ref`` from :func:`applied_reference_boxes`) as its realisations.

    P(k): ``Y`` = the mean of the per-box values over ``boxes`` (for boxes 6-100 the record's ``extras/q_ref_cv``,
    checked). xi: ``Y`` = the transform of that mean spectrum (for boxes 6-100 the record's ``extras/xi_ref_cv``,
    checked) and the realisations the per-box transforms, shifted by one common vector so that their mean is ``Y``
    (the covariance of the mean is unchanged; the shift is recorded: for boxes 6-100 the mean of the per-box
    transforms and the transform of the mean differ by at most 0.005 raw standard errors, 0.02 of the row's own). ``half``: the values with
    the coefficient fitted on the first half of the boxes (the split-half test). ``sem`` is the standard error of the
    realisations (on the record's corrected bins the record's ``sigma_common``).
    """
    from halocat.seed_correction.apply import corrected_xi_from_pk, load_release

    rec = load_release(seed_correction, [statistic])[statistic]
    if str(boxes_ref["release"]) != str(seed_correction) or boxes_ref["record_cache_key"] != (
            load_release(seed_correction, ["pk_mm"])["pk_mm"].cache_key):
        raise ValueError("the per-box reference belongs to another release")
    coord = np.asarray(coord, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    boxes = [int(b) for b in boxes]
    where = np.array([int(np.flatnonzero(boxes_ref["boxes"] == b)[0]) for b in boxes])
    values = np.asarray(boxes_ref["applied_half" if half else "applied"], dtype=np.float64)[where]
    k = np.asarray(boxes_ref["k"], dtype=np.float64)
    mean_pk = values.mean(axis=0)
    full = (tuple(boxes) == tuple(REFERENCE_BOXES)) and not half
    info = {"statistic": statistic, "release": str(seed_correction), "boxes": [boxes[0], boxes[-1], len(boxes)],
            "half": bool(half), "record_cache_key": rec.cache_key, "reference_boxes_sha256": boxes_ref.get("sha256")}
    if statistic == "pk_mm":
        idx = np.array([int(np.argmin(np.abs(k - c))) for c in coord])
        if not np.allclose(k[idx], coord, rtol=1e-6, atol=0.0):
            raise ValueError("the P(k) grid is not a subset of the reference's")
        Ybox = values[:, idx]
        Y = Ybox.mean(axis=0)
        if full:
            d = float(np.max(np.abs(Y / np.asarray(rec.extras["q_ref_cv"])[idx] - 1.0)))
            if d > 1e-12:
                raise RuntimeError(f"the reference row differs from the record's q_ref_cv by {d:.2e}")
            info["equals_record"] = "extras/q_ref_cv (largest relative difference %.1e)" % d
        shift = np.zeros_like(Y)
    elif statistic == "xi_mm":
        from haloemu.properties import xi_mm as xi_mod
        fs = dict(xi_mod.FFTLOG_SETTINGS if fftlog is None else fftlog)
        Y = corrected_xi_from_pk(k, mean_pk, coord, **fs)
        T = np.array([corrected_xi_from_pk(k, v, coord, **fs) for v in values])
        shift = Y - T.mean(axis=0)
        Ybox = T + shift[None, :]
        if full:
            r_rec = np.asarray(rec.bins["r"], dtype=np.float64)
            idx = np.array([int(np.argmin(np.abs(r_rec - c))) for c in coord])
            if not np.allclose(r_rec[idx], coord, rtol=1e-6, atol=0.0):
                raise ValueError("the xi grid is not a subset of the record's")
            ref = np.asarray(rec.extras["xi_ref_cv"], dtype=np.float64)[idx]
            scale = np.asarray(rec.extras["sigma_common_raw"], dtype=np.float64)[idx]
            d = float(np.max(np.abs(Y - ref) / scale))
            if d > 1e-9:
                raise RuntimeError(f"the reference row differs from the record's xi_ref_cv by {d:.2e} raw errors")
            info["equals_record"] = "extras/xi_ref_cv (largest difference %.1e raw standard errors)" % d
        sem_raw = T.std(axis=0, ddof=1) / np.sqrt(T.shape[0])
        info["per_box_transform_shift_over_sem_max"] = float(np.max(np.abs(shift) / sem_raw))
    else:
        raise ValueError(f"no reference row for {statistic!r}")
    sem = Ybox.std(axis=0, ddof=1) / np.sqrt(Ybox.shape[0])
    return {"theta": theta, "Y": Y, "sem": sem, "Ybox": Ybox, "imodel": 0, "boxes": boxes, "shift": shift,
            "seed_convention": "applied", "info": info}

