"""Load and clean the b(>M) training set for the cumulative-bias emulator.

Wraps :func:`halocat.assemble_b_eff_emulator_training_set` and adds the two
data-prep steps the GP emulator needs:

1. **Grid alignment** — the ξ_AB caches are gravity-split; building the
   BEffLoader on the wrong r-grid silently re-runs pycorr. We discover the
   on-disk threshold/``r_edges`` grid and align ``halocat.config.R_EDGES``
   *scoped* via :func:`haloemu.core.grids.aligned_r_edges` (restored on exit
   — the suite standard forbids permanent halocat-config mutation), passing
   the discovered thresholds so BEffLoader cache-hits.

2. **Mass-range cap + all-finite trim** — high-mass thresholds are NaN where
   ``N(>M) < min_halos`` and noisy where the cumulative sample is sparse. We
   hard-cap at ``logM_max`` (default 14.0, conservative) and then keep only the
   thresholds finite across *every* cosmology, yielding a complete ``(N, Nt')``
   matrix (PCA needs no NaNs).

3. **Optional across-box MAD clip** (``mad_clip_k``; default off = deployed
   behaviour) — the shared suite outlier policy
   (:mod:`haloemu.properties.cleaning`): drop a box's b(>M) where it deviates
   more than ``k`` × MAD from the across-box median before the mean/SEM. This
   catches rank-1 ALS failures on noise-dominated low-amplitude cubes (fRn1
   imodel 54 box 2: b = 0.44 at thr 12.5 vs siblings 1.19–1.41), which
   otherwise bias the mean target ~-13 % and the unweighted b(ν) baseline.

The cosmology design matrix θ (``halocat.cosmology.theta_keys`` order) is
standardized per-dimension; the transform is returned so a trained emulator
can normalize unseen inputs the same way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from haloemu.core.grids import aligned_r_edges, discover_xi_AB_grid  # noqa: F401
from haloemu.core.loo import corner_indices  # noqa: F401  (compat re-export)
from haloemu.core.statistics import mean_sem_n, require_positive_sem


@dataclass
class TrainingData:
    """Cleaned, complete b(>M) training set.

    Attributes
    ----------
    X : (N, n_params) float64
        Raw cosmology parameters θ.
    Xn : (N, n_params) float64
        Standardized θ (``(X - x_mean) / x_std``), what the GPs see.
    x_mean, x_std : (n_params,) float64
        θ-normalization statistics.
    Y : (N, Nt) float64
        b(>M) mean over iboxes (linear space).
    Yerr : (N, Nt) float64
        Across-box SEM of b(>M); GP observational noise.
    thresholds : (Nt,) float64
        log10(M/[Msun/h]) thresholds (after cap + finite trim).
    theta_keys : tuple[str, ...]
        Names of the θ columns, in order.
    imodels : (N,) int
        Cosmology indices kept.
    meta : dict
        Provenance: gravity, redshift, iboxes, logM_max, drop counts,
        upstream cache_key, etc.
    Ybox : (N, B, Nt) float64, optional
        Per-box targets after cleaning, retained for empirical PCA
        coefficient covariance propagation.
    """

    X: np.ndarray
    Xn: np.ndarray
    x_mean: np.ndarray
    x_std: np.ndarray
    Y: np.ndarray
    Yerr: np.ndarray
    thresholds: np.ndarray
    theta_keys: tuple
    imodels: np.ndarray
    meta: dict

    Ybox: np.ndarray | None = None

    def normalize(self, X: np.ndarray) -> np.ndarray:
        """Apply the stored θ-standardization to a raw parameter matrix."""
        return (np.atleast_2d(np.asarray(X, dtype=np.float64))
                - self.x_mean) / self.x_std

    # the generic engine works with `coord`; b(>M) calls it `thresholds`
    @property
    def coord(self) -> np.ndarray:
        return self.thresholds


def load_training_data(
    gravity: str = "LCDM",
    redshift: float = 0.25,
    imodels=range(1, 65),
    iboxes=range(1, 6),
    *,
    logM_max: float = 14.0,
    r_lo: float = 30.0,
    r_hi: float = 60.0,
    min_halos: int = 100,
    mad_clip_k: float | None = None,
    logger=print,
) -> TrainingData:
    """Assemble and clean the b(>M) emulator training set.

    See module docstring for the cleaning steps. ``mad_clip_k`` (opt-in)
    enables the shared across-box MAD clip of
    :func:`haloemu.properties.cleaning.mad_clip_across_boxes`; ``None``
    (default) keeps the deployed assembly bit-identical. ``logger`` receives
    one-line progress strings (pass ``lambda *_: None`` to silence).
    """
    from halocat.b_eff_manager import assemble_b_eff_emulator_training_set

    imodels = list(imodels)
    iboxes = list(iboxes)

    grid = discover_xi_AB_grid(gravity, redshift, imodels[0], iboxes[0])
    if grid is None:
        raise FileNotFoundError(
            f"no xi_AB cache for {gravity} z={redshift} "
            f"imodel={imodels[0]} box={iboxes[0]}")
    disk_thresholds, r_edges = grid

    with aligned_r_edges(r_edges):
        d = assemble_b_eff_emulator_training_set(
            gravity, redshift, imodels, iboxes,
            thresholds=disk_thresholds, r_lo=r_lo, r_hi=r_hi,
            min_halos=min_halos, avg_iboxes=False,
        )

    thr = np.asarray(d["thresholds"], dtype=np.float64)
    theta_keys = d["theta_keys"]
    n_total = thr.size
    n_model, n_real = len(imodels), len(iboxes)
    b_box = np.asarray(d["b"], dtype=np.float64).reshape(
        n_model, n_real, n_total)
    theta = np.asarray(d["theta"], dtype=np.float64).reshape(
        n_model, n_real, -1)[:, 0]

    cap = thr <= logM_max
    n_cap_drop = int((~cap).sum())
    thr_c = thr[cap]
    b_box_c = b_box[:, :, cap]
    b_c, sem_c, n_c = mean_sem_n(b_box_c, axis=1)

    n_mad_clipped = 0
    mad_clipped_boxes: list[tuple[int, int, int]] = []
    if mad_clip_k is not None:
        # clip on the CAPPED grid (the kept columns; consistent with r_ab —
        # the dropped thr > logM_max columns are ultra-noisy and would only
        # dilute the whole-box escalation fraction)
        from haloemu.properties.cleaning import mad_clip_across_boxes
        clip = mad_clip_across_boxes(b_box_c, mad_clip_k)
        b_box_c = np.where(clip.clip_mask, np.nan, b_box_c)
        b_c, sem_c, n_c = mean_sem_n(b_box_c, axis=1)
        n_mad_clipped = int(clip.clip_mask.sum())
        for im, ib in zip(*np.nonzero(clip.clip_mask.any(axis=2))):
            mad_clipped_boxes.append(
                (int(imodels[im]), int(iboxes[ib]),
                 int(clip.clip_mask[im, ib].sum())))
        shown = mad_clipped_boxes[:15]
        more = "" if len(mad_clipped_boxes) <= 15 else \
            f" ... +{len(mad_clipped_boxes) - 15} more"
        logger(f"[data] MAD clip k={mad_clip_k:g}: dropped {n_mad_clipped} "
               f"(model,box,threshold) values across "
               f"{len(mad_clipped_boxes)} boxes: {shown}{more}")

    finite_all = np.isfinite(b_c).all(axis=0)
    n_finite_drop = int((~finite_all).sum())
    thr_f = thr_c[finite_all]
    b_f = b_c[:, finite_all]
    sem_f = sem_c[:, finite_all]

    if thr_f.size == 0:
        raise ValueError(
            f"no thresholds survive logM_max={logM_max} + all-finite trim")
    require_positive_sem(sem_f, n_c[:, finite_all], name="b_cum across-box SEM")

    logger(f"[data] {gravity} z={redshift}: {n_total} thresholds -> "
           f"cap@{logM_max} drops {n_cap_drop} -> all-finite trim drops "
           f"{n_finite_drop} -> {thr_f.size} kept "
           f"[{thr_f[0]:.2f}..{thr_f[-1]:.2f}]")
    logger(f"[data] design matrix theta {theta.shape} "
           f"keys={theta_keys}; b {b_f.shape}")

    x_mean = theta.mean(axis=0)
    x_std = theta.std(axis=0)
    x_std = np.where(x_std > 0, x_std, 1.0)
    Xn = (theta - x_mean) / x_std
    from .extrapolate import max_extrapolated_log10m
    public_max = max_extrapolated_log10m(theta_keys, thr_f[-1])

    meta = {
        "gravity": gravity,
        "redshift": float(redshift),
        "iboxes": np.asarray(iboxes),
        "logM_max": float(logM_max),
        "emulated_log10M_range": [float(thr_f[0]), float(thr_f[-1])],
        "high_mass_extrapolation": {
            "model": (
                "guarded empirical cumulative-bias continuation in the "
                "Tinker et al. (2010) differential-bias basis"),
            "statistic": "b_eff(>M), not differential Tinker b(M)",
            "coordinate": "nu=delta_c/sigma(M)",
            "delta_c": 1.686,
            "fixed_shape_parameters": {"a": 0.132, "b": 1.5, "c": 2.4},
            "fitted_parameters": ["A", "B", "C"],
            "coefficient_constraints": "A>=0, B>=0, C>=0",
            "acceptance_checks": [
                "finite", "positive", "monotone",
                "dln(b)/dln(nu) <= 8 growth envelope",
            ],
            "fallback": "positive edge-anchored power law in nu",
            "continuity_anchor_log10M": float(thr_f[-1]),
            "starts_above_log10M": float(thr_f[-1]),
            "below_support_policy": (
                "positive edge-anchored local power law in nu down to "
                "log10M=12.5"
            ),
            "hard_lower_log10M": 12.5,
            "hard_upper_log10M": public_max,
            "accuracy_scope": (
                "empirical continuation; no trained-emulator accuracy claim "
                "above the continuity anchor"),
        },
        "r_lo": float(r_lo),
        "r_hi": float(r_hi),
        "min_halos": int(min_halos),
        "n_thresholds_total": n_total,
        "n_cap_drop": n_cap_drop,
        "n_finite_drop": n_finite_drop,
        "n_contributing": n_c[:, finite_all],
        "mad_clip_k": None if mad_clip_k is None else float(mad_clip_k),
        "n_mad_clipped": n_mad_clipped,
        "mad_clipped_boxes": mad_clipped_boxes,
        "cache_key": d["cache_key"],
    }
    if "logf_R0" in tuple(theta_keys):
        meta["high_mass_extrapolation"] = {
            "model": "disabled for modified gravity",
            "reason": (
                "no independently validated screening information above "
                "the trained cap"),
            "trained_edge_log10M": float(thr_f[-1]),
            "below_support_policy": meta["high_mass_extrapolation"][
                "below_support_policy"],
            "hard_lower_log10M": 12.5,
            "hard_upper_log10M": public_max,
            "accuracy_scope": "trained support only; above-cap requests raise",
        }

    return TrainingData(
        X=np.asarray(theta, dtype=np.float64),
        Xn=np.asarray(Xn, dtype=np.float64),
        x_mean=np.asarray(x_mean, dtype=np.float64),
        x_std=np.asarray(x_std, dtype=np.float64),
        Y=np.asarray(b_f, dtype=np.float64),
        Yerr=np.asarray(sem_f, dtype=np.float64),
        thresholds=np.asarray(thr_f, dtype=np.float64),
        theta_keys=tuple(theta_keys),
        imodels=np.asarray(d["imodels"]),
        meta=meta,
        Ybox=np.asarray(b_box_c[:, :, finite_all], dtype=np.float64),
    )
