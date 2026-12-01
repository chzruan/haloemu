"""r_ab — inter-threshold stochasticity of the cumulative bias (trained).

``r_ab = ξ_AB,ab / √(ξ_AB,aa ξ_AB,bb)`` window-averaged over the b_eff fit
range; ``r_ab = 1`` for deterministic rank-1 bias. Two consumers:

1. the **b_diff validity guard** (`driver.convert_one` reports whether the
   deterministic-ladder assumption holds at the requested θ), and
2. a stochasticity reference for ξ_hh-style modelling (NOTE: r_ab lives on
   cumulative *threshold* pairs — it is not directly the differential-bin
   ξ_hh correction; the Phase-3 gate decides that separately).

Measured magnitudes at LCDM z=0.25: median |r_ab − 1| ≈ 1.2 %, comparable
to its own across-box SEM (~1 %) over the well-measured pairs — the GP
mostly captures the small systematic component and otherwise reports ≈1
with honest noise.

Representation: plain PCA (linear — the mean curve absorbs the ≈1 offset)
over the strictly-upper triangle of the threshold-pair matrix
(:mod:`haloemu.core.reduce`), with the across-box SEM as GP noise.
"""

from __future__ import annotations

import pickle

import numpy as np

from haloemu.core.bundle import TrainingBundle
from haloemu.core.emulator import PCAGPEmulator
from haloemu.core.reduce import flatten_sym, triu_pairs, unflatten_sym
from haloemu.core.statistics import mean_sem_n, require_positive_sem
from haloemu.properties.base import TrainedProperty

#: build() defaults — winner of the 2026-07 cleanup sweep
#: (plots/bcum_rab_cleanup/rab_cleanup_*.json: mad_clip_k=5 + sem_clip=0.01
#: + k=6; restarts flat 3→10 but 10 is the suite default post restarts-audit)
DEFAULT_HYPER = dict(kernel="expsquared", mean="constant", n_components=6,
                     weighted=True, n_restarts=10)

#: guard tolerance the b_diff consumer uses (driver.convert_one default)
GUARD_TOL = 0.05
#: "well-measured" entry cut for the noise-aware LOO metric (audit af3777d)
WELL_SEM = 0.02


def load_r_ab_training_data(
    gravity: str = "LCDM",
    redshift: float = 0.25,
    imodels=range(1, 65),
    iboxes=range(1, 6),
    *,
    logM_max: float = 14.0,
    r_lo: float = 30.0,
    r_hi: float = 60.0,
    min_halos: int = 100,
    mad_clip_k: float | None = 5.0,
    sem_clip: float | None = 0.01,
    logger=print,
) -> TrainingBundle:
    """Assemble + clean the r_ab training set.

    Threshold grid capped at ``logM_max`` (the b_cum convention), then pairs
    kept only where r_ab is finite for **every** cosmology. ``bundle.Y`` is
    the flattened strictly-upper triangle; pair indices live in ``meta``.

    Cleaning (policy in :mod:`haloemu.properties.cleaning`; the defaults are
    the 2026-07 cleanup-sweep winner — pass ``None`` for the legacy uncleaned
    assembly):

    - ``mad_clip_k`` — across-box MAD clip per (model, pair) before the
      mean/SEM (drops garbage single-box ALS solutions).
    - ``sem_clip`` — entries with across-box SEM > ``sem_clip`` are imputed
      to the per-pair cross-model median, *keeping* the large SEM in
      ``Yerr`` (the per-pair-median column weights are blind to entry
      outliers, so uncleaned garbage entries contaminate the weighted SVD).
    """
    from halocat.b_eff_manager import assemble_b_eff_emulator_training_set

    from haloemu.core.grids import aligned_r_edges, discover_xi_AB_grid

    imodels = list(imodels)
    iboxes = list(iboxes)
    grid = discover_xi_AB_grid(gravity, redshift, imodels[0], iboxes[0])
    if grid is None:
        raise FileNotFoundError(
            f"no xi_AB cache for {gravity} z={redshift}")
    disk_thresholds, r_edges = grid
    with aligned_r_edges(r_edges):
        d = assemble_b_eff_emulator_training_set(
            gravity, redshift, imodels, iboxes,
            thresholds=disk_thresholds, r_lo=r_lo, r_hi=r_hi,
            min_halos=min_halos, avg_iboxes=False, include_r_ab=True)

    thr = np.asarray(d["thresholds"], dtype=np.float64)
    cap = thr <= logM_max
    thr_c = thr[cap]
    n_model, n_real = len(imodels), len(iboxes)
    R_box = np.asarray(d["r_ab"], dtype=np.float64).reshape(
        n_model, n_real, thr.size, thr.size)
    R_box = R_box[:, :, cap][:, :, :, cap]
    Rbox_flat = flatten_sym(R_box)
    Rf, Sf, n_r = mean_sem_n(Rbox_flat, axis=1)

    n_mad_clipped = 0
    if mad_clip_k is not None:
        from haloemu.properties.cleaning import mad_clip_across_boxes
        clip = mad_clip_across_boxes(Rbox_flat, mad_clip_k)
        Rbox_flat = np.where(clip.clip_mask, np.nan, Rbox_flat)
        Rf, Sf, n_r = mean_sem_n(Rbox_flat, axis=1)
        n_mad_clipped = int(clip.clip_mask.sum())
        logger(f"[r_ab-data] MAD clip k={mad_clip_k:g}: dropped "
               f"{n_mad_clipped} (model,box,pair) values")

    ok = np.isfinite(Rf).all(axis=0)
    n_drop = int((~ok).sum())
    Y = Rf[:, ok]
    Yerr = Sf[:, ok]
    require_positive_sem(Yerr, n_r[:, ok], name="r_ab across-box SEM")
    iu, ju = triu_pairs(thr_c.size)
    pair_i, pair_j = iu[ok], ju[ok]

    n_sem_imputed = 0
    if sem_clip is not None:
        from haloemu.properties.cleaning import impute_high_sem
        Y, imputed = impute_high_sem(Y, Yerr, sem_clip)
        n_sem_imputed = int(imputed.sum())
        logger(f"[r_ab-data] SEM imputation clip={sem_clip:g}: imputed "
               f"{n_sem_imputed}/{Y.size} entries "
               f"({n_sem_imputed / Y.size:.2%}) to the per-pair median "
               f"(large SEM kept in Yerr)")

    theta = np.asarray(d["theta"], dtype=np.float64).reshape(
        n_model, n_real, -1)[:, 0]
    logger(f"[r_ab-data] {gravity} z={redshift}: thresholds capped at "
           f"{logM_max:g} -> {thr_c.size}; pairs {Rf.shape[1]} -> finite "
           f"trim drops {n_drop} -> {Y.shape[1]} kept; "
           f"median |r_ab-1|={np.median(np.abs(Y - 1)):.4f}, "
           f"median SEM={np.median(Yerr):.4f}")

    x_mean = theta.mean(axis=0)
    x_std = np.where(theta.std(axis=0) > 0, theta.std(axis=0), 1.0)
    meta = {
        "gravity": gravity,
        "redshift": float(redshift),
        "iboxes": np.asarray(iboxes),
        "quantity": "r_ab",
        "logM_max": float(logM_max),
        "r_lo": float(r_lo), "r_hi": float(r_hi),
        "min_halos": int(min_halos),
        "thresholds": thr_c,
        "pair_i": pair_i, "pair_j": pair_j,
        "n_pair_drop": n_drop,
        "n_contributing": n_r[:, ok],
        "mad_clip_k": None if mad_clip_k is None else float(mad_clip_k),
        "n_mad_clipped": n_mad_clipped,
        "sem_clip": None if sem_clip is None else float(sem_clip),
        "n_sem_imputed": n_sem_imputed,
        "cache_key": d["cache_key"],
    }
    return TrainingBundle(
        X=np.asarray(theta, dtype=np.float64),
        Xn=(theta - x_mean) / x_std,
        x_mean=x_mean, x_std=x_std,
        Y=np.asarray(Y, dtype=np.float64),
        Yerr=np.asarray(Yerr, dtype=np.float64),
        coord=np.arange(Y.shape[1], dtype=np.float64),   # pair index
        theta_keys=tuple(d["theta_keys"]),
        imodels=np.asarray(d["imodels"]),
        Ybox=np.asarray(Rbox_flat[:, :, ok], dtype=np.float64),
        meta=meta,
    )


class RAbEmulator:
    """Deployable r_ab artifact: raw θ → symmetric (Nt, Nt) matrix.

    Wraps a flat-pair :class:`~haloemu.core.emulator.PCAGPEmulator`;
    ``predict`` unpacks to matrices with diag ≡ 1. Pairs dropped in the
    finite trim predict NaN (they were never measured for every model).
    """

    def __init__(self, model, *, x_mean, x_std, thresholds, pair_i, pair_j,
                 theta_keys, meta):
        self.model = model
        self.x_mean = np.asarray(x_mean, dtype=np.float64)
        self.x_std = np.asarray(x_std, dtype=np.float64)
        self.thresholds = np.asarray(thresholds, dtype=np.float64)
        self.pair_i = np.asarray(pair_i, dtype=int)
        self.pair_j = np.asarray(pair_j, dtype=int)
        self.theta_keys = tuple(theta_keys)
        self.meta = dict(meta)

    def predict_flat(self, theta, *, return_var: bool = False,
                     seed_debias: bool | None = None):
        X = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        Xn = (X - self.x_mean) / self.x_std
        return self.model.predict(Xn, return_var=return_var)

    def predict(self, theta, *, return_var: bool = False,
                seed_debias: bool | None = None):
        """Symmetric ``(m, Nt, Nt)`` r_ab matrices (diag=1; untrained pairs NaN)."""
        out = self.predict_flat(theta, return_var=return_var)
        flat, var = out if return_var else (out, None)
        n = self.thresholds.size
        m = flat.shape[0]
        mat = np.full((m, n, n), np.nan)
        mat[:, np.arange(n), np.arange(n)] = 1.0
        mat[:, self.pair_i, self.pair_j] = flat
        mat[:, self.pair_j, self.pair_i] = flat
        if not return_var:
            return mat
        vmat = np.full((m, n, n), np.nan)
        vmat[:, np.arange(n), np.arange(n)] = 0.0
        vmat[:, self.pair_i, self.pair_j] = var
        vmat[:, self.pair_j, self.pair_i] = var
        return mat, vmat

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)


class RAbProperty(TrainedProperty):
    """Inter-threshold stochasticity r_ab: PCA over flattened pairs."""

    name = "r_ab"
    coord_name = "threshold-pair"
    representation = "pca"
    train_depends = ("xi_AB", "xi_mm")

    def assemble(self, imodels=range(1, 65), iboxes=range(1, 6), **kw):
        return load_r_ab_training_data(self.gravity, self.redshift,
                                       imodels, iboxes, **kw)

    def build(self, bundle, *, logger=print, **hyper):
        cfg = {**DEFAULT_HYPER, **hyper}
        model = PCAGPEmulator(log_transform=False, **cfg).fit(
            bundle.Xn, bundle.Y, bundle.Yerr, Ybox=bundle.Ybox)
        logger(f"[r_ab-build] PCA kept {len(model.gps_)} components over "
               f"{bundle.Y.shape[1]} pairs")
        return RAbEmulator(
            model, x_mean=bundle.x_mean, x_std=bundle.x_std,
            thresholds=bundle.meta["thresholds"],
            pair_i=bundle.meta["pair_i"], pair_j=bundle.meta["pair_j"],
            theta_keys=bundle.theta_keys,
            meta={**bundle.meta, "representation": self.representation,
                  **cfg, "n_components": len(model.gps_)},
        )

    def validate(self, artifact, bundle, *, run_loo: bool = True,
                 corner_radius: float = 2.5, logger=print) -> dict:
        """Noise-aware accuracy block (audit af3777d proposal 3).

        The plain all-entry ``rms_abs`` provably just measures the heavy
        SEM tail, so the block also registers the metrics that reflect the
        artifact's actual job: the b_diff guard-trip count over the design
        (raw v1 + variance-aware v2), the in-sample z-rms whose statistical
        floor is the 5-box t_4 value sqrt(2)≈1.414, and the interior LOO
        restricted to well-measured (SEM<=``WELL_SEM``) entries next to its
        SEM floor and the predict-r_ab==1 baseline.
        """
        from haloemu.properties.bias_differential.driver import (
            r_ab_guard_stats)

        pred = artifact.predict_flat(bundle.X)
        resid = pred - bundle.Y                       # absolute, not ratio
        zok = bundle.Yerr > 0
        well = bundle.Yerr <= WELL_SEM
        out = {
            "in_sample_rms_abs": float(np.sqrt(np.mean(resid ** 2))),
            "in_sample_z_rms": float(np.sqrt(np.mean(
                (resid[zok] / bundle.Yerr[zok]) ** 2))),
            "z_rms_floor_t4": round(float(np.sqrt(2.0)), 4),
            "median_abs_sem": float(np.median(bundle.Yerr)),
            "median_abs_signal": float(np.median(np.abs(bundle.Y - 1.0))),
            "n_train": int(bundle.X.shape[0]),
            "n_pairs": int(bundle.Y.shape[1]),
        }

        # guard-trip count over the training design — the artifact's only
        # numeric consumer is the b_diff deterministic-ladder guard
        mat, vmat = artifact.predict(bundle.X, return_var=True)
        trips_raw = trips_v2 = 0
        max_dev = max_exc = 0.0
        for i in range(mat.shape[0]):
            g = r_ab_guard_stats(mat[i], vmat[i], tol=GUARD_TOL)
            trips_raw += int(not g["ok_raw"])
            trips_v2 += int(not g["ok"])
            max_dev = max(max_dev, g["max_dev"])
            max_exc = max(max_exc, g["max_excess"])
        out.update({
            "guard_tol": float(GUARD_TOL),
            "guard_trips_raw": int(trips_raw),
            "guard_trips_v2": int(trips_v2),
            "guard_n_theta": int(mat.shape[0]),
            "guard_max_dev": round(float(max_dev), 6),
            "guard_max_excess": round(float(max_exc), 6),
        })

        if run_loo:
            from haloemu.core.loo import corner_indices, loo_predict
            m = dict(artifact.meta)
            factory = (lambda: PCAGPEmulator(
                log_transform=False,
                kernel=m.get("kernel", DEFAULT_HYPER["kernel"]),
                mean=m.get("mean", DEFAULT_HYPER["mean"]),
                n_components=int(m.get("n_components",
                                       DEFAULT_HYPER["n_components"])),
                weighted=bool(m.get("weighted", DEFAULT_HYPER["weighted"])),
                n_restarts=int(m.get("n_restarts",
                                     DEFAULT_HYPER["n_restarts"]))))
            corner = set(corner_indices(bundle.Xn, mode="radius",
                                        radius=corner_radius).tolist())
            test_idx = [i for i in range(bundle.Xn.shape[0])
                        if i not in corner]
            lp = loo_predict(factory, bundle.Xn, bundle.Y, bundle.Yerr,
                             Ybox=bundle.Ybox,
                             test_idx=test_idx, label="r_ab-validate",
                             logger=logger)
            lres = lp - bundle.Y
            scored = np.isfinite(lres)
            sw = scored & well
            out.update({
                "interior_loo_rms_abs": float(np.sqrt(np.mean(
                    lres[scored] ** 2))),
                "interior_loo_rms_abs_well": float(np.sqrt(np.mean(
                    lres[sw] ** 2))),
                "sem_floor_well": float(np.sqrt(np.mean(
                    bundle.Yerr[sw] ** 2))),
                "predict1_rms_well": float(np.sqrt(np.mean(
                    (bundle.Y - 1.0)[sw] ** 2))),
                "well_sem_cut": float(WELL_SEM),
                "n_loo_models": len(test_idx),
            })
        return out
