"""hmf — halo mass function (trained property).

**Emulated quantity: the cumulative number density n(>log10M)** on the HMF
bin *left edges*, in log space (log-PCA + one GP per mode). Rationale,
recorded per the Phase-1 design decision:

- n(>M) is what ``b_diff`` consumes (n̄) and what freyja's
  ``cumulative_hmf`` predicts — i.e. both the downstream customer and the
  swap-gate comparison target;
- it is smoother and strictly decreasing, an easier GP target than the
  differential HMF;
- the assembler (:func:`halocat.hmf_manager.assemble_hmf_emulator_training_set`)
  also exposes the measured ``dndlog10M`` (+ SEM), so a differential-HMF
  emulator is a later drop-in with the same machinery if ever needed.

Cleaning policy (mirrors the b_cum precedent): trim the sparse high-mass
tail by requiring a minimum mean per-bin halo count across *every*
cosmology, then keep only thresholds where n(>M) is finite and positive for
every cosmology (log-PCA needs a complete positive matrix).

Unlike the peak-height b(ν) baseline, log-PCA is purely data-driven — no
GR-flavored physics. For non-LCDM gravities the plugin dispatches to the
seed-paired MG-boost representation (:mod:`haloemu.properties.boost`):
the direct 5-dim GP plateaus at interior-LOO median ~2.2% for any PCA k
(k_sweep.py, fRn1 z=0.25) while the boost composed with the LCDM artifact
reaches ~0.9% (fRn1_boost_evidence.py).
"""

from __future__ import annotations

import numpy as np

from haloemu.core.bundle import TrainingBundle
from haloemu.core.emulator import PCAGPEmulator, SavedEmulator
from haloemu.core.statistics import mean_sem_n, require_positive_sem
from haloemu.properties.base import TrainedProperty


def load_hmf_training_data(
    gravity: str = "LCDM",
    redshift: float = 0.25,
    imodels=range(1, 65),
    iboxes=range(1, 6),
    *,
    min_mean_count: float = 10.0,
    logger=print,
) -> TrainingBundle:
    """Assemble and clean the n(>M) training set.

    ``min_mean_count`` drops high-mass threshold bins whose *differential*
    mean count falls below the floor in any cosmology — beyond that the
    across-box SEM is Poisson-dominated and the 5-box SEM estimate itself is
    unreliable.
    """
    from halocat.hmf_manager import assemble_hmf_emulator_training_set

    imodels = list(imodels)
    iboxes = list(iboxes)

    d = assemble_hmf_emulator_training_set(gravity, redshift, imodels, iboxes,
                                           avg_iboxes=False)

    left = d["log10M_bin_left"]
    n_model, n_real = len(imodels), len(iboxes)
    Ybox = np.asarray(d["n_gt_M"], dtype=np.float64).reshape(
        n_model, n_real, left.size)
    Y, Yerr, n_box = mean_sem_n(Ybox, axis=1)
    cnt_box = np.asarray(d["counts_mean"], dtype=np.float64).reshape(
        n_model, n_real, left.size)
    cnt, _, _ = mean_sem_n(cnt_box, axis=1)
    theta = np.asarray(d["theta"], dtype=np.float64).reshape(
        n_model, n_real, -1)[:, 0]
    n_total = left.size

    # sparse-tail trim: every cosmology must clear the mean-count floor
    dense = (np.nan_to_num(cnt, nan=0.0) >= min_mean_count).all(axis=0)
    n_sparse_drop = int((~dense).sum())

    # log-PCA needs finite, strictly positive Y everywhere
    ok = dense & (np.isfinite(Y) & (Y > 0)).all(axis=0)
    n_pos_drop = int((dense & ~(np.isfinite(Y) & (Y > 0)).all(axis=0)).sum())

    left_f = left[ok]
    Y_f = Y[:, ok]
    sem_f = Yerr[:, ok]
    if left_f.size == 0:
        raise ValueError(
            f"no thresholds survive min_mean_count={min_mean_count} "
            f"+ positivity trim")
    require_positive_sem(sem_f, n_box[:, ok], name="hmf across-box SEM")

    logger(f"[hmf-data] {gravity} z={redshift}: {n_total} thresholds -> "
           f"count>={min_mean_count:g} drops {n_sparse_drop} -> positivity "
           f"drops {n_pos_drop} -> {left_f.size} kept "
           f"[{left_f[0]:.2f}..{left_f[-1]:.2f}]")
    logger(f"[hmf-data] theta {theta.shape} keys={d['theta_keys']}; "
           f"n(>M) {Y_f.shape}; median rel-SEM "
           f"{np.median(sem_f / Y_f):.3%}")

    x_mean = theta.mean(axis=0)
    x_std = theta.std(axis=0)
    x_std = np.where(x_std > 0, x_std, 1.0)

    meta = {
        "gravity": gravity,
        "redshift": float(redshift),
        "iboxes": np.asarray(iboxes),
        "quantity": "n_gt_M",
        "coord_meaning": "log10M bin LEFT edge (cumulative threshold)",
        "min_mean_count": float(min_mean_count),
        "n_thresholds_total": n_total,
        "n_sparse_drop": n_sparse_drop,
        "n_pos_drop": n_pos_drop,
        "n_contributing": n_box[:, ok],
        "volume": d["volume"],
        "cache_key": d["cache_key"],
    }

    return TrainingBundle(
        X=np.asarray(theta, dtype=np.float64),
        Xn=(theta - x_mean) / x_std,
        x_mean=np.asarray(x_mean, dtype=np.float64),
        x_std=np.asarray(x_std, dtype=np.float64),
        Y=np.asarray(Y_f, dtype=np.float64),
        Yerr=np.asarray(sem_f, dtype=np.float64),
        coord=np.asarray(left_f, dtype=np.float64),
        theta_keys=tuple(d["theta_keys"]),
        imodels=np.asarray(d["imodels"]),
        meta=meta,
        Ybox=Ybox[:, :, ok],
    )


class HMFProperty(TrainedProperty):
    """Cumulative HMF n(>log10M): log-PCA + one ExpSquared GP per mode."""

    name = "hmf"
    coord_name = "log10M"
    representation = "log-pca"
    train_depends = ("hmf-measurement",)

    def assemble(self, imodels=range(1, 65), iboxes=range(1, 6), **kw):
        if self.gravity != "LCDM":
            # seed-paired MG boost composed with the LCDM artifact: the
            # direct 5-dim GP plateaus at LOO median ~2.2% (k-sweep,
            # fRn1 z=0.25) vs the 0.16% SEM floor; the per-box ratio is
            # cosmic-variance-free. Evidence: fRn1_boost_evidence.py.
            from haloemu.properties.boost import load_boost_training_data
            return load_boost_training_data("hmf", self.gravity,
                                            self.redshift, imodels, iboxes,
                                            **kw)
        return load_hmf_training_data(self.gravity, self.redshift,
                                      imodels, iboxes, **kw)

    def build(self, bundle, *, kernel: str = "expsquared",
              mean: str = "constant", var_target: float = 0.9999,
              n_components: int | None = 4, weighted: bool = True,
              n_restarts: int = 10, logger=print):
        # LCDM n_components: FIXED k=4 (audit 2026-06-16). The old
        # var_target=0.9999 auto-k kept only k=3 (var_explained
        # [0.911,0.99978,0.99999]); the 4th mode is real cosmology
        # structure, not noise. Gated by improve_hmf_gate.py: interior LOO
        # 0.653%->0.493% RMS, 5-box fiducial OOS 0.463%->0.252%; k>=6
        # plateaus (~0.489%), matern52 is catastrophic (9.8%) on this
        # smooth log target. (2026-12-06: that matern52 was on the L1
        # distance, not a valid covariance; see haloemu/core/gp.py.)
        #
        # n_restarts 3->10 (audit 2026-06-16, restarts_sweep.py): the fRn1
        # hmf BOOST branch (below, via build_boost_emulator) is acutely
        # under-converged at the old default of 3 -- the bad marginal-
        # likelihood optimum is the "screened-tail weakness" (Goal B). On
        # the F6n1 100-box fiducial, restarts 3->6->10 takes chi 95->7.7->6.6
        # and tail max 26%->2.8%->0.67%, F5n1 rms 1.6%->1.3%->0.49%, both
        # MONOTONE (no regime trade); r=16==r=10 (converged plateau). LCDM
        # hmf is flat in restarts (the k=3->4 fix is its win) -- 10 is just
        # a safe robust floor for it. The boost inherits this n_restarts.
        if str(bundle.meta.get("representation", "")).startswith("mg-boost"):
            from haloemu.properties.boost import build_boost_emulator
            return build_boost_emulator(
                bundle, coord_name=self.coord_name, kernel=kernel, mean=mean,
                weighted=weighted, n_restarts=n_restarts, logger=logger)
        model = PCAGPEmulator(
            kernel=kernel, mean=mean, log_transform=True,
            var_target=var_target, n_components=n_components,
            weighted=weighted, n_restarts=n_restarts,
        ).fit(bundle.Xn, bundle.Y, bundle.Yerr, Ybox=bundle.Ybox)
        logger(f"[hmf-build] log-PCA kept {len(model.gps_)} components "
               f"(kernel={kernel}, weighted={weighted})")
        return SavedEmulator(
            model, x_mean=bundle.x_mean, x_std=bundle.x_std,
            coord=bundle.coord, coord_name=self.coord_name,
            theta_keys=bundle.theta_keys,
            meta={**bundle.meta, "representation": self.representation,
                  "kernel": kernel, "mean": mean, "log_transform": True,
                  "weighted": weighted,
                  "n_components": len(model.gps_)},
        )

    def validate(self, artifact, bundle) -> dict:
        Y, Yerr = bundle.Y, bundle.Yerr
        if str(bundle.meta.get("representation", "")).startswith("mg-boost"):
            # boost bundles fit the ratio; validate the composed data-space
            # prediction against the measured target-gravity mean
            Y, Yerr = bundle.meta["Y_data"], bundle.meta["Y_data_err"]
        pred = artifact.predict(bundle.X)
        e = pred / Y - 1.0
        return {
            "in_sample_rms_frac": float(np.sqrt(np.mean(e ** 2))),
            "in_sample_max_frac": float(np.max(np.abs(e))),
            "median_rel_sem": float(np.median(Yerr / Y)),
            "n_train": int(bundle.X.shape[0]),
            "n_thresholds": int(Y.shape[1]),
        }
