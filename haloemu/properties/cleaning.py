"""Shared upstream outlier policy for ξ_AB-derived training targets.

ONE cleaning convention for the b_cum and r_ab assemblies (audits 2026-07,
b_cum ``a4f3d70``, r_ab ``af3777d``; the two audits proposed one clip each —
this module is the merged policy so both families clean identically).

Evidence
--------
The rank-1 ALS ``solve_b_eff`` returns garbage on noise-dominated
low-clustering-amplitude cubes: fRn1 imodel 54 box 2 has b_eff = 0.44 at
thr 12.5 vs 1.19–1.41 in its four siblings (per-bin ratio matrix has a
negative auto element), which (i) biases the 5-box mean target ~-13 %,
(ii) enters the *unweighted* b(ν) baseline polyfit at full weight, and
(iii) pollutes the sibling r_ab rows so the b_diff guard false-trips.
Independently, r_ab per-ENTRY SEM is heavy-tailed (1–4 % of entries with
SEM > 0.05 at near-empty logM > 13.8 thresholds) and the per-pair-median
column weights are blind to entry outliers, so garbage entries contaminate
the weighted SVD and coefficient GPs (spurious max|r_ab−1| = 0.203 at a
training θ where the measurement is 1.008 ± 0.032).

Policy (two stages)
-------------------
1. **Across-box MAD clip** (both families) — per (model, column): drop a
   box's value when it deviates more than ``k_mad`` × the robust scatter
   scale from the across-box median; recompute mean/SEM from the
   survivors; record what was clipped. The scale is the σ-consistent MAD
   (1.4826 × MAD) **floored at the cross-model median scale of the same
   column**: with only B=5 boxes the per-cell MAD is so noisy that a bare
   ``k × MAD`` rule false-positives on 6-8 % of *Gaussian* cells at
   k=4-5 (measured by simulation AND on the real fRn1 b(>M) grid: 791
   benign values clipped), while real ALS failures deviate by 10-15× the
   column-typical scatter and still trip the floored rule. ``max(local,
   floor)`` only ever *raises* the threshold, so legitimately noisy cells
   keep their own large scale and are never over-clipped.

   **Whole-box escalation**: the failure mode is a whole-*cube* event —
   the rank-1 ALS solves the entire threshold ladder from one box, so a
   failed solve corrupts every column of that (model, box) row (verified:
   im54 box2 is garbage across the whole ladder, 0.44→0.23 at low thr,
   8.4 at high thr, while per-cell clipping only catches its ~9-17
   wildest columns and leaves e.g. b=0.97 vs siblings ~1.5 in the mean).
   A box clipped at more than ``box_frac_escalate`` of its finite columns
   is therefore dropped entirely for that model. Cells where clipping
   would leave fewer than ``min_keep`` survivors are left untouched.

   **Clip mode** (``clip_mode``): ``'cells'`` (default) applies both the
   per-cell drops and the whole-box escalation. ``'boxes-only'`` computes
   the per-cell outlier mask ONLY to *identify* failed whole cubes via the
   escalation rule and drops those (model, box) rows entirely, applying no
   per-cell drops — motivated by the b_diff finding that the 122 clipped
   mean cells (not the SEM policy) carry the inversion roughening
   (significant monotonicity violations 6/65 → 15/65, worst |db|
   0.101 → 0.267), while the original defect is a whole-cube ALS failure
   (im54 box2's entire 31-column ladder).

   **SEM policy** (``sem_policy``): recomputing the SEM from the survivors
   (``'survivors'``, the default) shrinks ``Yerr`` wherever an outlier is
   dropped (fRn1 b(>M): mean 0.0266 → 0.0228), which lets a residual GP
   track 0.05-dex target roughness more tightly — harmless for b(>M)
   itself but amplified ~7× by the dB/dn̄ derivative in the b_diff
   inversion (significant monotonicity violations 6/65 → 15/65).
   ``'conservative'`` keeps the mean cleanup but floors the SEM at the
   pre-clip value per cell: ``max(pre-clip SEM, survivor SEM)``, so the
   clip can only ever *fix amplitudes*, never tighten the noise model.
2. **Entry imputation** (r_ab only) — entries whose across-box SEM exceeds
   ``sem_clip`` are imputed to the per-pair cross-model median of the
   well-measured entries, *keeping* the large SEM in ``Yerr`` (the GP still
   down-weights them; the SVD no longer sees the garbage amplitude).

Both stages are opt-in: the loaders' defaults (``mad_clip_k=None``,
``sem_clip=None``) leave the deployed assemblies bit-identical. Sweep /
gates: ``haloemu/campaigns/bcum_rab_cleanup_sweep.py``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from haloemu.core.statistics import mean_sem_n


@dataclass
class MadClipResult:
    """Across-box MAD-clip output (shapes follow the input minus the box axis).

    Attributes
    ----------
    mean : (M, ...) float64
        Across-box mean of the surviving values.
    sem : (M, ...) float64
        Across-box SEM (std ddof=1 / sqrt(n_used)) of the survivors; NaN
        where fewer than 2 survive. Under ``sem_policy='conservative'``
        it is floored at the pre-clip SEM per cell.
    n_used : (M, ...) int
        Surviving finite boxes per cell.
    n_clipped : (M, ...) int
        Boxes dropped per cell.
    clip_mask : (M, B, ...) bool
        True where a (previously finite) value was dropped.
    """

    mean: np.ndarray
    sem: np.ndarray
    n_used: np.ndarray
    n_clipped: np.ndarray
    clip_mask: np.ndarray


#: σ-consistent MAD scale factor (Gaussian)
MAD_TO_SIGMA = 1.4826


def mad_clip_across_boxes(values, k_mad, *, min_keep: int = 2,
                          box_frac_escalate: float = 0.25,
                          sem_policy: str = "survivors",
                          clip_mode: str = "cells") -> MadClipResult:
    """Across-box MAD clip, per (model, column) cell + whole-box escalation.

    Drop a box's value where ``|v - median_boxes(v)| > k_mad * scale`` with
    ``scale = max(1.4826 * MAD_cell, median_models(1.4826 * MAD_cell))`` —
    the σ-consistent per-cell MAD floored at the cross-model median scale
    of the same column (axis 0). The floor stabilizes the tiny-B MAD
    estimate (see module docstring); ``max`` only raises thresholds, never
    lowers them, so noisy-but-honest cells are not over-clipped. A (model,
    box) row clipped at more than ``box_frac_escalate`` of its finite
    columns is a failed whole-cube solve and is dropped entirely.

    Parameters
    ----------
    values : (M, B, ...) array
        Per-box measurements (box axis = 1, model axis = 0); NaN marks a
        missing box.
    k_mad : float
        Clip threshold in robust-σ units (audit sweep range 4-5).
    min_keep : int
        Never clip a cell down to fewer than this many survivors (the SEM
        needs ≥ 2); if the clip would, the whole cell is left unclipped.
    box_frac_escalate : float
        Whole-box drop threshold (fraction of a row's finite columns
        clipped); ``1.0`` disables escalation.
    sem_policy : {'survivors', 'conservative'}
        ``'survivors'`` (default, the original behaviour) recomputes the
        SEM from the surviving boxes only. ``'conservative'`` still takes
        the *mean* from the survivors but floors the SEM at the pre-clip
        (all finite boxes) SEM per cell — the clip then only ever fixes
        amplitudes, never tightens ``Yerr`` (see module docstring: the
        survivor SEM shrink roughens the b_diff inversion).
    clip_mode : {'cells', 'boxes-only'}
        ``'cells'`` (default, the original behaviour) drops flagged cells
        AND escalated whole rows. ``'boxes-only'`` uses the per-cell mask
        only to *detect* failed whole cubes (rows over
        ``box_frac_escalate``) and drops those rows entirely — no per-cell
        drops. With no column axis (``values.ndim == 2``) or
        ``box_frac_escalate >= 1`` the escalation cannot trigger, so
        ``'boxes-only'`` clips nothing.

    Returns
    -------
    :class:`MadClipResult`
    """
    V = np.asarray(values, dtype=np.float64)
    if V.ndim < 2:
        raise ValueError("values must be (M, B, ...) with a box axis")
    k = float(k_mad)
    if not np.isfinite(k) or k <= 0:
        raise ValueError(f"k_mad must be a positive finite float, got {k_mad!r}")
    if sem_policy not in ("survivors", "conservative"):
        raise ValueError(f"sem_policy must be 'survivors' or 'conservative', "
                         f"got {sem_policy!r}")
    if clip_mode not in ("cells", "boxes-only"):
        raise ValueError(f"clip_mode must be 'cells' or 'boxes-only', "
                         f"got {clip_mode!r}")

    finite = np.isfinite(V)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice")
        med = np.nanmedian(V, axis=1, keepdims=True)          # (M, 1, ...)
        dev = np.abs(V - med)
        sigma = MAD_TO_SIGMA * np.nanmedian(dev, axis=1, keepdims=True)
        floor = np.nanmedian(sigma, axis=0, keepdims=True)    # (1, 1, ...)
    scale = np.maximum(sigma, np.where(np.isfinite(floor), floor, 0.0))

    cand = finite & (scale > 0) & (dev > k * scale)   # per-cell outlier mask
    clip = cand if clip_mode == "cells" else np.zeros_like(cand)
    # whole-box escalation: a row FLAGGED over > box_frac_escalate of its
    # finite columns is a failed cube -> drop the whole (model, box) row
    # ('boxes-only' applies ONLY these whole-row drops)
    if V.ndim > 2 and box_frac_escalate < 1.0:
        tail = tuple(range(2, V.ndim))
        row_frac = (cand.sum(axis=tail)
                    / np.maximum(finite.sum(axis=tail), 1))   # (M, B)
        bad_row = row_frac > float(box_frac_escalate)
        clip = clip | (bad_row[(...,) + (None,) * len(tail)] & finite)
    # cells where clipping would leave < min_keep survivors: no clip at all
    n_finite = finite.sum(axis=1, keepdims=True)
    n_clip = clip.sum(axis=1, keepdims=True)
    too_few = (n_finite - n_clip) < int(min_keep)
    clip = clip & ~too_few

    Vc = np.where(clip, np.nan, V)
    mean, sem, n_used = mean_sem_n(Vc, axis=1)

    if sem_policy == "conservative":
        # floor at the pre-clip SEM: the clip may fix the mean, but must
        # never *shrink* the noise the downstream GP is allowed to assume
        _, pre_sem, _ = mean_sem_n(V, axis=1)
        sem = np.where(np.isfinite(sem) & np.isfinite(pre_sem),
                       np.maximum(sem, pre_sem), sem)

    return MadClipResult(mean=mean, sem=sem,
                         n_used=n_used.astype(int),
                         n_clipped=clip.sum(axis=1).astype(int),
                         clip_mask=clip)


def impute_high_sem(Y, Yerr, sem_clip):
    """Impute entries with SEM > ``sem_clip`` to the per-column cross-model
    median of the well-measured entries (r_ab stage 2).

    ``Yerr`` is *not* modified — the caller keeps the honest large SEM so
    the GP still down-weights the imputed entry; only the amplitude the
    (per-pair-median-weighted) SVD sees is replaced.

    Parameters
    ----------
    Y, Yerr : (N, C) arrays
        Targets and their across-box SEM.
    sem_clip : float
        Entries with ``Yerr > sem_clip`` are imputed.

    Returns
    -------
    (Y_imputed, imputed_mask) : ((N, C) float64, (N, C) bool)
    """
    Y = np.asarray(Y, dtype=np.float64)
    E = np.asarray(Yerr, dtype=np.float64)
    if Y.shape != E.shape:
        raise ValueError(f"shape mismatch: Y {Y.shape} vs Yerr {E.shape}")
    c = float(sem_clip)
    if not np.isfinite(c) or c <= 0:
        raise ValueError(f"sem_clip must be a positive finite float, got {sem_clip!r}")

    flag = np.isfinite(E) & (E > c) & np.isfinite(Y)
    good = np.isfinite(Y) & ~flag
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice")
        col_med = np.nanmedian(np.where(good, Y, np.nan), axis=0)
        # columns with every entry flagged: fall back to the all-model median
        allbad = ~np.isfinite(col_med)
        if allbad.any():
            col_med = np.where(
                allbad, np.nanmedian(np.where(np.isfinite(Y), Y, np.nan),
                                     axis=0), col_med)

    Yi = np.where(flag, col_med[None, :], Y)
    return Yi, flag
