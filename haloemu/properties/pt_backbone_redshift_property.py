"""Property plugins of the entries released on 2026-12-19 for the density-threshold emulators at other redshifts (user's
decisions of that day: "put the new redshifts into haloemu", threshold samples only, the fast theory tables included).

``b_nbar_pt`` and ``xi_hh_nbar_pt`` answer at any true redshift from 0.25 to 1.00
(:mod:`haloemu.properties.pt_backbone.threshold_redshift`): near 0.25 the emulators released there, unchanged; at 0.5054, 0.7482
and 0.9990 the emulators trained there; in between an interpolation in the scale factor through the four. The four labels of
this module hold what that needs and are ingredients, not products of their own:

- ``b_nbar_pt_node`` and ``xi_hh_nbar_pt_node`` (LCDM and fRn1, labels 0.50, 0.75, 1.00): ptbackbone's bias emulators
  (``reports/EMU_thr_z0.50b``, ``_z0.75``, ``_z1.00``) and small-scale emulators (``<data_root>/smallscale/z0.50b``, ``z0.75``,
  ``z1.00``; the f(R) ones trained with F5), the z = 0.25 method on the same 68 training cosmologies;
- ``tabemu_pt_low_s8`` (LCDM, z = 0.25): the second LCDM table emulator, for S_8 = 0.45-0.65; the LCDM theory inputs of another
  redshift are those of z = 0.25 at the amplitude S_8 D(z) / D(0.254), which falls below the range of ``tabemu_pt``;
- ``tabemu_pt_node`` (fRn1, labels 0.50, 0.75, 1.00): the f(R) table emulator of each redshift.

All were trained in ptbackbone (branch xi-z0505-20261217, commit 2f4448a) and are released here by
``haloemu/campaigns/pt_backbone_redshift_release_20261219.py``, which stores the trained files with their checksums and records
the comparison with ptbackbone's own predictions. The generic ``haloemu train`` has no recipe for them: ``build`` raises and names
the ptbackbone recipe.
"""

from __future__ import annotations

from haloemu.properties.base import TrainedProperty
from haloemu.properties.pt_backbone.tabemu_redshift import PTTableEmulatorLowS8, PTTableEmulatorNode
from haloemu.properties.pt_backbone.threshold_redshift import BNbarPTNodeEmulator, XiHHNbarPTNodeEmulator

PTBACKBONE = "<data>/ptbackbone"
RECORD = "analysis/pt_backbone_redshift_release_20261219_v1/README.md"
RELEASE_SCRIPT = "haloemu/campaigns/pt_backbone_redshift_release_20261219.py"


class _RedshiftProperty(TrainedProperty):
    """Shared plugin behaviour: no training here."""

    recipe_script = ""

    def assemble(self, imodels=None, iboxes=None, **kw):
        raise NotImplementedError(f"{self.name}: the training data live in ptbackbone ({PTBACKBONE}); haloemu holds only the trained emulators")

    def build(self, bundle, **hyper):
        raise NotImplementedError(f"{self.name}: trained by ptbackbone's {self.recipe_script} ({PTBACKBONE}); released into haloemu by "
                                  f"{RELEASE_SCRIPT}, never rebuilt here")

    def validate(self, artifact, bundle) -> dict:
        return {"record": RECORD, "truth": self.truth, "reports": f"{PTBACKBONE}/PROGRESS.md (the sections of 2026-12-17 to 2026-12-19)"}


class _ThresholdNodeProperty(_RedshiftProperty):
    representation = ("the recipe of b_nbar_pt / xi_hh_nbar_pt at z = 0.25 (the anchored bias emulator with the Tinker anchor at the "
                      "redshift's mean overdensity; xi = T A xi_ref + (1 - T) xi_PT with an emulated small-scale factor A), trained at "
                      "z = 0.5054, 0.7482, 0.9990")
    train_depends = ("ptbackbone PT fits of the 28 density samples at each redshift (reports/G_thr_nbar28_z<label>_<gravity>: models 1-64 "
                     "and 69-72, boxes 1-5, halocat's seed-noise ratio on the per-box xi; at 0.50 set b, the ratio at the exact redshift)",
                     "ptbackbone small-scale fits of the same cosmologies (<data_root>/smallscale/z<label>/fits; fRn1 also F5, boxes 2-5)")
    recipe_script = "scripts/z_bias_fits.py, scripts/z_train_bias.py (the bias emulators) and scripts/z_smallscale.py (the small-scale emulators)"
    truth = ("the 100-box runs (LCDM, F5, F6; one test, they share their initial conditions) at each redshift and the training "
             "cosmologies inside the limits set from observations")


class BNbarPtNodeProperty(_ThresholdNodeProperty):
    """``b_nbar_pt_node``: the bias emulators trained at z = 0.5054, 0.7482 and 0.9990 (labels 0.50, 0.75, 1.00).

    Ingredients of ``b_nbar_pt`` between the redshifts; use ``b_nbar_pt`` (true redshift) for predictions."""

    name = "b_nbar_pt_node"
    artifact_class = BNbarPTNodeEmulator
    coord_name = "lg_nbar"


class XiHHNbarPtNodeProperty(_ThresholdNodeProperty):
    """``xi_hh_nbar_pt_node``: the xi_hh emulators of the density-threshold pairs trained at z = 0.5054, 0.7482 and 0.9990.

    Ingredients of ``xi_hh_nbar_pt`` between the redshifts; use ``xi_hh_nbar_pt`` (true redshift) for predictions."""

    name = "xi_hh_nbar_pt_node"
    artifact_class = XiHHNbarPTNodeEmulator
    coord_name = "r"


class _TableProperty(_RedshiftProperty):
    coord_name = "column"
    representation = "as tabemu_pt: per block a transform, principal components and one Gaussian process per weight"
    recipe_script = "scripts/tabemu_design.py, scripts/tabemu_generate.py, scripts/tabemu_fit.py (with PTBB_TABEMU naming the campaign folder)"
    truth = "the exact theory inputs at held-out design points inside the limits set from observations; no simulation data"


class TabemuPtLowS8Property(_TableProperty):
    """``tabemu_pt_low_s8``: the LCDM table emulator of z = 0.25384 for S_8 = 0.45-0.65 (the LCDM theory inputs of the other
    redshifts, read at the rescaled amplitude)."""

    name = "tabemu_pt_low_s8"
    artifact_class = PTTableEmulatorLowS8
    train_depends = ("ptbackbone exact LCDM theory inputs at the 400 training points of <data_root>/tabemu_lowS8/design (S_8 0.45-0.65); "
                     "no simulation data",)


class TabemuPtNodeProperty(_TableProperty):
    """``tabemu_pt_node``: the f(R) table emulators of z = 0.5054, 0.7482 and 0.9990 (labels 0.50, 0.75, 1.00); their LCDM part
    is the pair ``tabemu_pt`` / ``tabemu_pt_low_s8`` at the rescaled amplitude."""

    name = "tabemu_pt_node"
    artifact_class = PTTableEmulatorNode
    train_depends = ("ptbackbone exact f(R) theory inputs at the training points of <data_root>/tabemu_z<label>/design (412, 412 and 396 "
                     "points; the left-out points in design/left_out_fRn1.json); no simulation data",)


__all__ = ["BNbarPtNodeProperty", "XiHHNbarPtNodeProperty", "TabemuPtLowS8Property", "TabemuPtNodeProperty"]
