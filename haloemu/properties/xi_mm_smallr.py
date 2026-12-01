"""xi_mm_smallr — small-scale ξ_mm companion (trained, internal use).

The bin-level small-r ξ_hh route (``xi_hh_bin_smallr``) normalizes its
departure surface by the same-realisation measured ξ_mm down to 0.5 Mpc/h;
at predict time the amplitude must be restored from an emulated ξ_mm on the
same radii — below the deployed ``xi_mm`` artifact's 2.04 Mpc/h support.
This companion emulates ξ_mm on **r ∈ [0.35, 3.2] Mpc/h** from the same
FFTLog-of-measured-P(k) product as ``xi_mm`` (identical settings), with an
overlap window [2.04, 3.2] against the main artifact for the stitch check.

**Caveat for anyone reading this artifact as matter physics**: below
~2 Mpc/h the FFTLog curve is formally non-converged with respect to the
``pk_k_max=6`` truncation. That does NOT affect ξ_hh — the training-time
normalization and this predict-time amplitude use the *same* product, so
any truncation bias cancels exactly in the composed bin ξ_hh — but do not
quote this artifact as a sub-per-cent absolute matter-clustering prediction
below 2 Mpc/h without revisiting that truncation.

Representation: log-PCA on ξ directly (no linear-theory baseline — at
these radii ξ_mm is 1–70, strictly positive in every design cosmology,
and the nonlinear part dwarfs any analytic baseline; the v2 signed-Δξ
lesson concerned the 60–100 Mpc/h zero crossing, which this window never
approaches).
"""

from __future__ import annotations

import numpy as np

from haloemu.core.emulator import PCAGPEmulator
from haloemu.properties.base import TrainedProperty
from haloemu.properties.xi_mm import XiMMEmulator, load_xi_training_data

R_MIN = 0.35
R_MAX = 3.2

DEFAULT_HYPER = dict(kernel="expsquared", mean="constant", n_components=8,
                     weighted=True, n_restarts=10)


class XiMMSmallRProperty(TrainedProperty):
    """Small-r matter 2pcf companion: log-PCA + GP per mode."""

    name = "xi_mm_smallr"
    coord_name = "r"
    representation = "log-pca"
    train_depends = ("xi_mm-measurement",)
    external_deps = ()

    def assemble(self, imodels=range(1, 65), iboxes=range(1, 6), **kw):
        if self.gravity != "LCDM":
            from haloemu.properties.boost import load_boost_training_data
            return load_boost_training_data("xi_mm_smallr", self.gravity,
                                            self.redshift, imodels, iboxes,
                                            **kw)
        kw.setdefault("r_min", R_MIN)
        kw.setdefault("r_max", R_MAX)
        bundle = load_xi_training_data(self.gravity, self.redshift,
                                       imodels, iboxes, **kw)
        bundle.meta["quantity"] = "xi_mm (small-r companion)"
        bundle.meta["baseline"] = "none"
        return bundle

    def build(self, bundle, *, logger=print, **hyper):
        if str(bundle.meta.get("representation", "")).startswith("mg-boost"):
            from haloemu.properties.boost import build_boost_emulator
            return build_boost_emulator(bundle, coord_name=self.coord_name,
                                        logger=logger, **hyper)
        cfg = {**DEFAULT_HYPER, **hyper}
        if not (bundle.Y > 0).all():
            raise ValueError("non-positive xi_mm in the small-r window — "
                             "the log representation needs r_max well below "
                             "the zero crossing")
        model = PCAGPEmulator(log_transform=True, **cfg).fit(
            bundle.Xn, bundle.Y, bundle.Yerr, Ybox=bundle.Ybox)
        logger(f"[xi-smallr-build] log-PCA kept {len(model.gps_)} components")
        return XiMMEmulator(
            model, redshift=self.redshift, baseline="none",
            x_mean=bundle.x_mean, x_std=bundle.x_std,
            coord=bundle.coord, coord_name=self.coord_name,
            theta_keys=bundle.theta_keys,
            meta={**bundle.meta, "representation": self.representation,
                  "log_transform": True, "baseline": "none", **cfg,
                  "n_components": len(model.gps_)},
        )

    def validate(self, artifact, bundle) -> dict:
        Y, Yerr = bundle.Y, bundle.Yerr
        if str(bundle.meta.get("representation", "")).startswith("mg-boost"):
            # boost bundles fit the ratio; validate the composed
            # data-space prediction against the measured target mean
            Y = bundle.meta["Y_data"]
            Yerr = np.where(bundle.meta["Y_data_err"] > 0,
                            bundle.meta["Y_data_err"], np.inf)
        pred = artifact.predict(bundle.X)
        frac = pred / Y - 1.0
        chi = (pred - Y) / np.where(Yerr > 0, Yerr, np.inf)
        return {
            "in_sample_median_abs_frac": float(np.median(np.abs(frac))),
            "in_sample_max_abs_frac": float(np.max(np.abs(frac))),
            "in_sample_chi_rms": float(np.sqrt(np.mean(chi ** 2))),
            "n_train": int(bundle.X.shape[0]),
            "n_columns": int(bundle.Y.shape[1]),
        }
