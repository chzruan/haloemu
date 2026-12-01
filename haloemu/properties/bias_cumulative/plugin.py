"""BCumProperty — the b_cum plugin (TrainedProperty)."""

from __future__ import annotations

import numpy as np

from haloemu.properties.base import TrainedProperty

from .data import load_training_data
from .peak_emulator import train_peak_emulator


class BCumProperty(TrainedProperty):
    """Cumulative effective bias b(>log10M): peak-height baseline + residual GP.

    Training data: per-box b(>M) from halocat's rank-1 cross-correlation
    solver (``solve_b_eff`` over the ξ_AB threshold cube), averaged over
    iboxes with the across-box SEM as GP noise.
    """

    name = "b_cum"
    coord_name = "log10M"
    representation = "peak-height"
    train_depends = ("xi_AB", "xi_mm")

    def assemble(self, imodels=range(1, 65), iboxes=range(1, 6), **kw):
        return load_training_data(self.gravity, self.redshift,
                                  imodels, iboxes, **kw)

    def build(self, bundle, **hyper):
        # Representation decision trail (all gravities use peak-height):
        # - LCDM: ν (colossus EH98) baseline + residual GP (Phase 0/1).
        # - fRn1: ν from the 4 GR background params is a *coordinate* fit
        #   on fRn1 data; the 5-dim residual GP carries the MG signal.
        #   Gated by baseline_compare.py (peak 1.04% LOO vs no-baseline
        #   PCA 1.24-1.52%). The seed-paired boost route
        #   (fRn1_bD_boost_evidence.py + boost.MGBoostBCumEmulator) was
        #   TESTED AND REJECTED 2026-06-12: better design-interior LOO
        #   (0.36% vs 0.54% median) but worse at the F5n1 fiducial
        #   (+0.64% vs +0.31% mean) and end-to-end (xi_hh fiducial bands
        #   4.9-5.7% vs 2.8-3.1%) — b_eff is per-realisation normalized,
        #   so seed pairing cancels little (x2) and doesn't transfer OOS.
        if str(bundle.meta.get("representation", "")).startswith("mg-boost"):
            from haloemu.properties.boost import build_boost_emulator
            return build_boost_emulator(bundle, coord_name=self.coord_name,
                                        n_components=4, **hyper)
        return train_peak_emulator(bundle, **hyper)

    def validate(self, artifact, bundle) -> dict:
        """In-sample agreement metrics (the LOO gate lives in run_compare /
        ablation / fRn1_bD_boost_evidence — too expensive for a default
        train run)."""
        Y = bundle.Y
        if str(bundle.meta.get("representation", "")).startswith("mg-boost"):
            # boost bundles fit the ratio; validate the composed data-space
            # prediction against the measured target-gravity mean
            Y = bundle.meta["Y_data"]
        pred = artifact.predict(bundle.X)
        e = pred / Y - 1.0
        return {
            "in_sample_rms_frac": float(np.sqrt(np.mean(e ** 2))),
            "in_sample_max_frac": float(np.max(np.abs(e))),
            "n_train": int(bundle.X.shape[0]),
            "n_thresholds": int(Y.shape[1]),
        }
