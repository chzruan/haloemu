"""Seed-paired MG-boost representation for non-LCDM gravities.

The DEGRACE-pilot fRn1 and LCDM design runs share IC seeds per
``(imodel, ibox)`` (verified: per-box P(k) boost scatter ~1e-5 at k<0.1 vs
~14% cosmic variance in P itself), so the per-realisation MG response

    ratio    :  B(θ) = X_fRn1 / X_LCDM        (hmf n(>M), P(k))
    additive :  δ(θ) = ξ_fRn1 − ξ_LCDM        (ξ crosses zero near the BAO)

is nearly cosmic-variance-free and far smoother in θ than the absolute
signal. A direct 5-dim θ GP must re-learn the full 4-dim background
dependence from the same 64 designs and plateaus well above the LCDM
gates (first fRn1 gate run: hmf LOO median 2.2% vs 0.165% LCDM); the
boost GP only carries the MG response and composes with the already
gated LCDM artifact at predict time:

    X_fRn1(θ5) = B(θ5) · X_LCDM(θ5[base keys])     (or + δ for ξ).

Evidence gate: ``fRn1_boost_evidence.py`` (interior LOO of the composed
prediction, against both measured GR and the registered LCDM artifact).
"""

from __future__ import annotations

import numpy as np

from haloemu.core import memo
from haloemu.core.artifact import ComposedArtifactMixin
from haloemu.core.bundle import TrainingBundle
from haloemu.core.emulator import SavedEmulator
from haloemu.core.statistics import mean_sem_n, require_positive_sem


def paired_grids(prop, redshift, imodels, iboxes, *, target_gravity="fRn1",
                 base_gravity="LCDM", seed_correction=None, legs=None):
    """Per-box (M, B, K) tensors for both gravities + grid + target θ.

    Ordering contract: the halocat assemblers' ``avg_iboxes=False`` output
    is imodel-major, ibox-minor — reshape (M*B, K) -> (M, B, K).

    ``seed_correction`` (``pk_mm`` and ``xi_mm`` only) forwards halocat's
    data-side seed correction release to both legs' assemblers; the
    cosmology table is read from the raw suite (it does not depend on the
    correction). When ``legs`` is a dict, each leg's assembler result is
    stored in it under its gravity (cache keys for the record).
    """
    from haloemu.properties import xi_mm as xi_mod
    from haloemu.properties.seed_correction import assembler_kwargs

    imodels, iboxes = list(imodels), list(iboxes)
    M, B = len(imodels), len(iboxes)
    sc = assembler_kwargs(seed_correction)
    if seed_correction is not None and prop not in ("pk_mm", "xi_mm"):
        raise ValueError(f"no seed-corrected product exists for {prop!r}")
    if prop == "hmf":
        from halocat.hmf_manager import assemble_hmf_emulator_training_set
        out, cnt, coord = {}, {}, None
        for g in (target_gravity, base_gravity):
            d = assemble_hmf_emulator_training_set(g, redshift, imodels,
                                                   iboxes, avg_iboxes=False)
            out[g] = d["n_gt_M"].reshape(M, B, -1)
            cnt[g] = d["counts_mean"].reshape(M, B, -1)
            coord = d["log10M_bin_left"]
        theta = assemble_hmf_emulator_training_set(
            target_gravity, redshift, imodels, iboxes,
            avg_iboxes=True)["theta"]
        # Same cleaning as the hmf plugin, required in BOTH gravities: the
        # boost is a per-box RATIO, so a column is only usable where both
        # legs clear the count floor and are positive everywhere. (This
        # used to read whichever ``counts_mean`` the loop above happened to
        # leave bound — the base gravity — while claiming the target's.)
        dense = np.ones(coord.size, dtype=bool)
        for g in (target_gravity, base_gravity):
            dense &= (np.nan_to_num(cnt[g].mean(axis=1), nan=0.0)
                      >= 10.0).all(axis=0)
        ok = (dense
              & (out[target_gravity] > 0).all(axis=(0, 1))
              & (out[base_gravity] > 0).all(axis=(0, 1)))
        return (out[target_gravity][:, :, ok], out[base_gravity][:, :, ok],
                coord[ok], theta)
    if prop == "pk_mm":
        # tolerant of the supplement runs' k grid (pk_mm.assemble_pk)
        from haloemu.properties.pk_mm import assemble_pk
        out = {}
        for g in (target_gravity, base_gravity):
            d = assemble_pk(g, redshift, imodels, iboxes, kind="nonlinear",
                            avg_iboxes=False, **sc)
            out[g] = d["pk_mm"].reshape(M, B, -1)
            coord = d["k"]
            if legs is not None:
                legs[g] = d
        theta = assemble_pk(target_gravity, redshift, imodels, iboxes,
                            kind="nonlinear", avg_iboxes=True)["theta"]
        return out[target_gravity], out[base_gravity], coord, theta
    if prop == "b_cum":
        # CRITICAL: grid-scoped assembly only — a bare assembler call
        # cache-misses and silently re-measures the xi_AB cubes with
        # pycorr on the wrong grid (the 2026-06-12 incident; see
        # fRn1_xiab_repair.slurm).
        from halocat.b_eff_manager import assemble_b_eff_emulator_training_set

        from haloemu.core.grids import aligned_r_edges, discover_xi_AB_grid
        out, thr = {}, {}
        for g in (target_gravity, base_gravity):
            disk_thr, r_edges = discover_xi_AB_grid(g, redshift, imodels[0],
                                                    iboxes[0])
            with aligned_r_edges(r_edges):
                d = assemble_b_eff_emulator_training_set(
                    g, redshift, imodels, iboxes, thresholds=disk_thr,
                    avg_iboxes=False)
            out[g] = np.asarray(d["b"]).reshape(M, B, -1)
            thr[g] = np.asarray(d["thresholds"], dtype=np.float64)
        disk_thr, r_edges = discover_xi_AB_grid(target_gravity, redshift,
                                                imodels[0], iboxes[0])
        with aligned_r_edges(r_edges):
            theta = assemble_b_eff_emulator_training_set(
                target_gravity, redshift, imodels, iboxes,
                thresholds=disk_thr, avg_iboxes=True)["theta"]
        iF = [i for i, t in enumerate(thr[target_gravity])
              if np.any(np.isclose(thr[base_gravity], t, atol=1e-6))]
        iL = [int(np.argmin(np.abs(thr[base_gravity]
                                   - thr[target_gravity][i]))) for i in iF]
        return (out[target_gravity][:, :, iF], out[base_gravity][:, :, iL],
                thr[target_gravity][iF], theta)
    if prop in ("xi_mm", "xi_mm_smallr"):
        from halocat.xi_mm_manager import assemble_xi_mm_emulator_training_set
        out = {}
        for g in (target_gravity, base_gravity):
            d = assemble_xi_mm_emulator_training_set(
                g, redshift, imodels, iboxes, kind="nonlinear",
                avg_iboxes=False, **xi_mod.FFTLOG_SETTINGS, **sc)
            out[g] = d["xi_mm"].reshape(M, B, -1)
            coord = d["r"]
            if legs is not None:
                legs[g] = d
        theta = assemble_xi_mm_emulator_training_set(
            target_gravity, redshift, imodels, iboxes, kind="nonlinear",
            avg_iboxes=True, **xi_mod.FFTLOG_SETTINGS)["theta"]
        # the small-r companion window vs the main artifact window; the
        # base-artifact coord overlap in the caller trims exactly
        ok = ((coord >= 0.3) & (coord <= 3.5) if prop == "xi_mm_smallr"
              else (coord >= 2.0) & (coord <= 125.0))
        return (out[target_gravity][:, :, ok], out[base_gravity][:, :, ok],
                coord[ok], theta)
    raise ValueError(f"no paired-grid assembler for property {prop!r}")


#: per-property boost mode (ratio for strictly-positive targets; additive
#: where the signal crosses zero)
BOOST_MODE = {"hmf": "ratio", "pk_mm": "ratio", "xi_mm": "additive",
              "b_cum": "ratio",
              # the small-r window never approaches the xi_mm zero
              # crossing (the reason xi_mm is additive) — the strictly
              # positive ratio is the better-conditioned MG boost there
              "xi_mm_smallr": "ratio"}


class MGBoostEmulator(ComposedArtifactMixin, SavedEmulator):
    """Target-gravity prediction = emulated seed-paired boost ∘ base artifact.

    The (gated) base-gravity artifact is embedded in the pickle and pinned
    in the manifest (cross-gravity predict-time dep). ``base_cols_`` maps
    this emulator's coord grid into the base artifact's grid. Predictive
    variance is the boost GP's, propagated through the composition (the
    base artifact is treated as deterministic — its own gate-level error
    is recorded in the registry, not in the returned variance).

    Frozen-seed convention: the base is evaluated through
    :func:`~haloemu.core.debias.call_frozen_seed`, so it contributes its
    frozen-seed value (what the seed-paired boost GP was trained against)
    and THIS artifact's block corrects the composed statistic exactly once.
    """

    def __init__(self, model, *, base_artifact, base_theta_keys, base_cols,
                 mode, **kw):
        super().__init__(model, **kw)
        if mode not in ("ratio", "additive"):
            raise ValueError(f"mode must be ratio|additive, got {mode!r}")
        self.base_artifact = base_artifact
        self.base_theta_keys = tuple(base_theta_keys)
        self.base_cols = np.asarray(base_cols, dtype=int)
        self.mode = str(mode)

    def _base(self, theta):
        return self._frozen_base(theta)[:, self.base_cols]

    @memo.memoized
    def predict(self, theta, *, return_var: bool = False,
                seed_debias: bool | None = None):
        from haloemu.core import debias
        block = debias.get_block(self)
        base = self._base(theta)
        kw = dict(enabled=seed_debias, theta=theta,
                  theta_keys=self.theta_keys)
        if return_var:
            b, v = super().predict(theta, return_var=True,
                                   seed_debias=False)
            mean = b * base if self.mode == "ratio" else base + b
            if self.mode == "ratio":
                v = v * base ** 2
            mean, v = debias.apply(block, mean, v, **kw)
            return mean, v
        b = super().predict(theta, seed_debias=False)
        mean = b * base if self.mode == "ratio" else base + b
        mean, _ = debias.apply(block, mean, **kw)
        return mean

    def predict_cov(self, theta, *, seed_debias: bool | None = None):
        """Composed cross-column covariance: the boost GP's covariance,
        scaled by the (deterministic) base — outer(base, base) per row in
        ratio mode, unchanged in additive mode."""
        from haloemu.core import debias
        cov = super().predict_cov(theta, seed_debias=False)
        if self.mode != "additive":
            base = self._base(theta)
            cov = cov * base[:, :, None] * base[:, None, :]
        block = debias.get_block(self)
        if debias.is_enabled(block, seed_debias):
            mean = self.predict(theta, seed_debias=False)
            cov = debias.apply_cov(block, mean, cov, enabled=True,
                                   theta=theta, theta_keys=self.theta_keys)
        return cov


class MGBoostBCumEmulator(MGBoostEmulator):
    """b_cum ratio boost with the downstream b(>M) interface.

    ``predict_mass`` composes onto the base artifact inside the shared
    trained range. It refuses targets above the modified-gravity training
    edge because no screened high-mass continuation has been validated."""

    @memo.memoized
    def predict_mass(self, theta, log10M, *, extrapolate=True):
        th = np.asarray(theta, dtype=np.float64)
        if th.ndim == 2:
            if th.shape[0] == 0:
                raise ValueError(
                    "theta batch must contain at least one cosmology"
                )
            if th.shape[0] == 1:
                return self.predict_mass(
                    th[0], log10M, extrapolate=extrapolate)
            return np.stack([
                self.predict_mass(row, log10M, extrapolate=extrapolate)
                for row in th
            ])
        if th.ndim != 1:
            raise ValueError(
                "theta must have shape (n_parameters,) or "
                "(n_cosmology, n_parameters)")
        if th.size != len(self.theta_keys) or not np.all(np.isfinite(th)):
            raise ValueError(
                f"theta must contain {len(self.theta_keys)} finite parameters"
            )
        target = np.atleast_1d(np.asarray(log10M, dtype=np.float64))
        if target.ndim != 1 or not np.all(np.isfinite(target)):
            raise ValueError(
                "target log10M values must be one-dimensional and finite"
            )
        trained_max = float(self.coord[-1])
        if np.any(target > trained_max + 1.0e-12):
            raise ValueError(
                "modified-gravity b_cum has no validated high-mass "
                f"continuation above its trained edge log10M={trained_max:g}"
            )
        from haloemu.core import debias
        cols = [self.theta_keys.index(k) for k in self.base_theta_keys]
        base = np.asarray(debias.call_frozen_seed(
            self.base_artifact, "predict_mass", th[cols], target,
            extrapolate=extrapolate))
        boost_curve = SavedEmulator.predict(
            self, th, seed_debias=False)[0]                 # raw boost(thr)
        boost = np.interp(target, self.coord, boost_curve)
        return base * boost


def load_boost_training_data(
    prop: str,
    gravity: str,
    redshift: float,
    imodels=range(1, 65),
    iboxes=range(1, 6),
    *,
    base_gravity: str = "LCDM",
    sem_floor: str | None = None,
    seed_correction=None,
    logger=print,
) -> TrainingBundle:
    """Assemble the seed-paired boost training set for one property.

    The bundle's ``Y``/``Yerr`` are the boost target (ratio or difference,
    mean ± across-box SEM) on the part of the grid shared with the
    registered base-gravity artifact; the measured target-gravity mean
    rides in ``meta["Y_data"]`` for composed validation, and
    ``meta["register_depends"]`` carries the cross-gravity predict-time
    dep for the manifest.

    ``sem_floor="column-min"`` replaces a zero or non-finite across-box
    error by the smallest positive error of its column before the
    positivity check, and records the cells in ``meta["sem_floored_cells"]``.
    One cell of the P(k) ratio needs it: design model 20 at the lowest
    wavenumber, where the five paired ratios are identical to the last
    digit (the modified-gravity response is exactly nil there), so the
    across-box scatter is zero. The default (``None``) keeps the strict
    check.

    ``seed_correction`` (``pk_mm`` and ``xi_mm``) forms the boost from both
    legs corrected by halocat's data-side seed correction release; the
    bundle then carries ``meta["seed_correction"]``
    (:func:`haloemu.properties.seed_correction.bundle_block`) and the
    builder adds the correction's paired term to the boost's error.
    """
    from haloemu.registry import Registry

    mode = BOOST_MODE[prop]
    legs = {} if seed_correction is not None else None
    F, G, coord, theta = paired_grids(prop, redshift, imodels, iboxes,
                                      target_gravity=gravity,
                                      base_gravity=base_gravity,
                                      seed_correction=seed_correction,
                                      legs=legs)
    base_art = Registry().load(prop, base_gravity, redshift)
    base_coord = np.asarray(getattr(base_art, "coord", None)
                            if getattr(base_art, "coord", None) is not None
                            else base_art.thresholds, dtype=np.float64)

    # restrict to the columns shared with the base artifact's grid (the
    # supplement runs' P(k) grid differs from the design's by up to 4e-6
    # relative: pk_mm.K_GRID_RTOL, not an exact match)
    from haloemu.properties.pk_mm import K_GRID_RTOL
    base_cols, keep = [], []
    for j, c in enumerate(coord):
        i = int(np.argmin(np.abs(base_coord - c)))
        if np.isclose(base_coord[i], c, rtol=K_GRID_RTOL, atol=1e-9):
            base_cols.append(i)
            keep.append(j)
    if not keep:
        raise ValueError(f"{prop}: no overlap between the paired grid and "
                         f"the {base_gravity} artifact grid")
    keep = np.asarray(keep, dtype=int)
    F, G, coord = F[:, :, keep], G[:, :, keep], coord[keep]

    with np.errstate(divide="ignore", invalid="ignore"):
        T = F / G if mode == "ratio" else F - G
    Tm, Tsem, Tn = mean_sem_n(T, axis=1)
    floored = []
    if sem_floor is not None:
        if sem_floor != "column-min":
            raise ValueError(f"unknown sem_floor {sem_floor!r}")
        Tsem = np.array(Tsem, dtype=np.float64, copy=True)
        bad = ~(np.isfinite(Tsem) & (Tsem > 0.0))
        for i, j in zip(*np.nonzero(bad)):
            col = Tsem[:, j]
            good = col[np.isfinite(col) & (col > 0.0)]
            if good.size == 0:
                break                       # the strict check reports it
            Tsem[i, j] = float(np.min(good))
            floored.append({"imodel": int(list(imodels)[i]),
                            "coord": float(coord[j]),
                            "sem": float(Tsem[i, j])})
        if floored:
            logger(f"[boost-data] {prop}: {len(floored)} zero-scatter "
                   f"cell(s) floored to the smallest positive error of "
                   f"their column: "
                   + ", ".join(f"model {c['imodel']} at {c['coord']:.4g}"
                               for c in floored))
    require_positive_sem(Tsem, Tn, name=f"{prop} {mode} boost")
    Fm, Fsem, _ = mean_sem_n(F, axis=1)

    logger(f"[boost-data] {prop} {gravity}/{base_gravity} z={redshift}: "
           f"{mode} boost on {coord.size} shared cols; boost median "
           f"rel-SEM {np.median(Tsem / np.maximum(np.abs(Tm), 1e-12)):.4%} "
           f"(direct: {np.median(Fsem / np.abs(Fm)):.4%})")

    x_mean = theta.mean(axis=0)
    x_std = np.where(theta.std(axis=0) > 0, theta.std(axis=0), 1.0)
    from halocat.cosmology import theta_keys as theta_keys_of
    meta = {
        "gravity": gravity,
        "redshift": float(redshift),
        "iboxes": np.asarray(list(iboxes)),
        "quantity": prop,
        "representation": f"mg-boost-{mode}",
        "boost_base": {"property": prop, "gravity": base_gravity,
                       "redshift": float(redshift)},
        "seed_paired": True,
        "Y_data": Fm,
        "Y_data_err": Fsem,
        "base_cols": np.asarray(base_cols, dtype=int),
        "n_contributing": Tn,
        **({"sem_floor": sem_floor, "sem_floored_cells": floored}
           if floored else {}),
        "register_depends": [{"property": prop, "gravity": base_gravity,
                              "redshift": float(redshift),
                              "dep_kind": "predict-time"}],
    }
    if seed_correction is not None:
        from haloemu.properties.seed_correction import bundle_block
        meta["seed_correction"] = bundle_block(
            prop, seed_correction, coord, assembled=legs[gravity], legs=legs,
            extra={"paired_error_scale": (
                "the boost itself (ratio)" if mode == "ratio"
                else "the target gravity's own curve (additive)")})
        logger(f"[boost-data] {prop}: both legs from seed correction "
               f"{seed_correction} (record "
               f"{meta['seed_correction']['record'].get('cache_key', '')[:12]})")
    return TrainingBundle(
        X=np.asarray(theta, dtype=np.float64),
        Xn=(theta - x_mean) / x_std,
        x_mean=np.asarray(x_mean, dtype=np.float64),
        x_std=np.asarray(x_std, dtype=np.float64),
        Y=np.asarray(Tm, dtype=np.float64),
        Yerr=np.asarray(Tsem, dtype=np.float64),
        coord=np.asarray(coord, dtype=np.float64),
        theta_keys=tuple(theta_keys_of(gravity)),
        imodels=np.asarray(list(imodels)),
        meta=meta,
        Ybox=np.asarray(T, dtype=np.float64),
    )


def build_boost_emulator(bundle, *, coord_name: str, base_gravity=None,
                         kernel="expsquared", mean="constant",
                         n_components=8, weighted=True, n_restarts=10,
                         logger=print):
    # n_restarts default 3->10 (restarts audit 2026-06-16). The hmf boost
    # ratio is acutely restart-sensitive (the screened-tail fix); the
    # pk_mm/xi_mm boosts are only mildly so (fRn1 xi_mm design-interior
    # window 0.52%->0.39% at r3->r10, plateau at r10; pk_mm 0.44%->0.39%),
    # invisible at the offset-limited fiducial but a real interpolation gain.
    # 10 is the converged plateau across all boosts; monotone-safe.
    """Fit the boost GP and wrap it with the base artifact."""
    from haloemu.core.emulator import PCAGPEmulator
    from haloemu.registry import Registry

    binfo = bundle.meta["boost_base"]
    base_art = Registry().load(binfo["property"], binfo["gravity"],
                               binfo["redshift"])
    block = bundle.meta.get("seed_correction")
    mode = BOOST_MODE[binfo["property"]]
    if block is not None and bundle.Ybox is not None:
        # corrected legs: the five-box covariance of the mean of the boost
        # with the correction's paired term in quadrature on the diagonal
        # (as a fraction of the boost for a ratio, of the target gravity's
        # own curve for an additive boost)
        from haloemu.properties.seed_correction import (
            paired_error, training_noise)
        scale = bundle.Y if mode == "ratio" else bundle.meta["Y_data"]
        paired = paired_error(block, scale)
        Yerr_fit, Ycov = training_noise(bundle.Ybox, bundle.Yerr, paired)
        model = PCAGPEmulator(kernel=kernel, mean=mean, log_transform=False,
                              n_components=n_components, weighted=weighted,
                              n_restarts=n_restarts).fit(
            bundle.Xn, bundle.Y, Yerr_fit, Ycov=Ycov)
        noise = "five-box covariance of the mean plus the paired term"
    else:
        model = PCAGPEmulator(kernel=kernel, mean=mean, log_transform=False,
                              n_components=n_components, weighted=weighted,
                              n_restarts=n_restarts).fit(
            bundle.Xn, bundle.Y, bundle.Yerr, Ybox=bundle.Ybox)
        noise = "five-box realisations (Ybox)"
    logger(f"[boost-build] {binfo['property']}: "
           f"{bundle.meta['representation']} PCA kept {len(model.gps_)} "
           f"components on {bundle.coord.size} cols "
           f"(base: {binfo['gravity']}; noise: {noise})")
    meta = {k: v for k, v in bundle.meta.items()
            if k not in ("Y_data", "Y_data_err", "register_depends")}
    meta["training_noise"] = noise
    cls = (MGBoostBCumEmulator if binfo["property"] == "b_cum"
           else MGBoostEmulator)
    return cls(
        model, base_artifact=base_art,
        base_theta_keys=base_art.theta_keys,
        base_cols=bundle.meta["base_cols"],
        mode=BOOST_MODE[binfo["property"]],
        x_mean=bundle.x_mean, x_std=bundle.x_std,
        coord=bundle.coord, coord_name=coord_name,
        theta_keys=bundle.theta_keys,
        meta={**meta, "kernel": kernel, "mean": mean,
              "n_components": len(model.gps_), "weighted": weighted},
    )
