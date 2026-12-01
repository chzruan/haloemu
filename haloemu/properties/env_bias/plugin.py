"""Signed environment-quartile bias ratios and their held-out validation."""

from haloemu.properties.base import TrainedProperty

from .data import load_training_data


class EnvBiasRatioProperty(TrainedProperty):
    name = "env_bias_ratio"
    coord_name = "mass_bin_quartile_index"
    representation = "signed-ratio"
    train_depends = ("halocat.environment-property-measurements",)

    def assemble(self, imodels=range(1, 65), iboxes=None, **kw):
        """Design bundle from the strict 2026-10-03 export (LCDM or fRn1).

        ``imodels`` may add the supplement designs 69--72. No env_bias_ratio
        artifact is registered: every earlier fit is stale (built on the
        superseded nine-bin raw data) and needs a retrain.
        """
        if iboxes is not None and tuple(iboxes) != (1, 2, 3, 4, 5):
            raise ValueError("the exported design already averages boxes 1--5; cannot reselect iboxes")
        return load_training_data(self.gravity, self.redshift, imodels, **kw)

    def build(self, bundle, **hyper):
        from .model import build_emulator
        return build_emulator(bundle, **hyper)

    def validate(self, artifact, bundle, **kw):
        from .validation import validate
        return validate(artifact, bundle, **kw)
