"""Property plugins of the entries released on 2026-12-21 for the pairwise-velocity emulators of the density-threshold samples at
the redshifts 0.5054, 0.7482 and 0.9990 (user's decisions of that day: the three trained redshifts only, the threshold labels only,
the files in the repository).

The sixteen threshold velocity labels (``vel_nbar_pt_m10``, ``_msum_mdif``, ``_c20``, ``_c02``, ``_m30_m12``, ``_m30``, ``_m12``,
``_c30``, ``_c12``, ``_m40_m22_m04``, ``_m40``, ``_m22``, ``_m04``, ``_c40``, ``_c22``, ``_c04``) answer at a true redshift within
0.002 of a trained one (:mod:`haloemu.properties.pt_backbone.velocity_redshift`); since later on 2026-12-21 they are interpolated
between the trained redshifts at any other redshift from 0.25 to 1.00 (the same module; no entry was added for it). The
four labels of this module hold the trained files of those redshifts (labels 0.50, 0.75, 1.00; LCDM and fRn1) and are ingredients,
not products of their own:

- ``vel_nbar_pt_m10_node``: the m10 emulator (velthr-m10-v6-grid59 trained at the redshift, with the straight-line correction);
- ``vel_nbar_pt_msum_mdif_node``: the emulators of ln[(m20 +- m02) / b^2] (v3-grid59);
- ``vel_nbar_pt_m30_m12_node``: the emulators of ln(-m30 / bbar^3) and ln(-m12 / bbar^3) (v2-grid59);
- ``vel_nbar_pt_m40_m22_m04_node``: the emulators of ln(m40 / bbar^4), ln(m22 / bbar^4), ln(m04 / bbar^4) (v2-grid59).

All were trained in ptbackbone (master, commit 5664a08) on the 68 training cosmologies and are released here by
``haloemu/campaigns/pt_velocity_redshift_release_20261221.py``, which stores the trained files with their checksums and records the
comparison with ptbackbone's own predictions. The generic ``haloemu train`` has no recipe for them: ``build`` raises and names the
ptbackbone recipe.
"""

from __future__ import annotations

from haloemu.properties.base import TrainedProperty
from haloemu.properties.pt_backbone.velocity_redshift import (VelNbarPTM10NodeEmulator, VelNbarPTM30M12NodeEmulator,
                                                              VelNbarPTM40M22M04NodeEmulator, VelNbarPTMsumMdifNodeEmulator)

PTBACKBONE = "<data>/ptbackbone"
RECORD = "analysis/pt_velocity_redshift_release_20261221_v1/README.md"
RELEASE_SCRIPT = "haloemu/campaigns/pt_velocity_redshift_release_20261221.py"


class _VelocityNodeProperty(TrainedProperty):
    """Shared plugin behaviour: no training here."""

    coord_name = "r"
    recipe_script = ""
    train_depends = ("ptbackbone's fits of the 68 training cosmologies (models 1-64 and 69-72, boxes 1-5) at each redshift on halocat's "
                     "velocity products of that redshift, with halocat's seed-noise rule of December 2026 (the fiducial ratio to the power "
                     "w(r), w rising from 0 at 5 Mpc/h to 1 at 20 Mpc/h; at 0.50 the ratio at the exact redshift, set b)",)

    def assemble(self, imodels=None, iboxes=None, **kw):
        raise NotImplementedError(f"{self.name}: the training data live in ptbackbone ({PTBACKBONE}); haloemu holds only the trained emulators")

    def build(self, bundle, **hyper):
        raise NotImplementedError(f"{self.name}: trained by ptbackbone's {self.recipe_script} ({PTBACKBONE}, with PTBB_REDSHIFT naming the "
                                  f"redshift); released into haloemu by {RELEASE_SCRIPT}, never rebuilt here")

    def validate(self, artifact, bundle) -> dict:
        return {"record": RECORD,
                "truth": "the 100-box runs (LCDM, F5, F6; boxes 6-100; one test, they share their initial conditions) at each redshift, "
                         "the samples sparser than the trained edge measured there on 2026-12-21, and the training cosmologies inside the "
                         "limits set from observations; never boxes 1-5",
                "reports": f"{PTBACKBONE}/PROGRESS.md (the sections of 2026-12-20 and 2026-12-21)"}


class VelNbarPtM10NodeProperty(_VelocityNodeProperty):
    """``vel_nbar_pt_m10_node``: the m10 emulators trained at z = 0.5054, 0.7482 and 0.9990 (labels 0.50, 0.75, 1.00).

    Ingredients of ``vel_nbar_pt_m10`` at those redshifts; use ``vel_nbar_pt_m10`` (true redshift) for predictions."""

    name = "vel_nbar_pt_m10_node"
    artifact_class = VelNbarPTM10NodeEmulator
    representation = "as vel_nbar_pt_m10 at z = 0.25 (velthr-m10-v6-grid59 with the straight-line correction), trained at the redshift"
    recipe_script = "scripts/vel_fit.py (the fits) and scripts/vel_emulate.py --far-line auto (the emulators)"


class VelNbarPtMsumMdifNodeProperty(_VelocityNodeProperty):
    """``vel_nbar_pt_msum_mdif_node``: the second-moment emulators trained at z = 0.5054, 0.7482 and 0.9990.

    Ingredients of ``vel_nbar_pt_msum_mdif``, ``vel_nbar_pt_c20`` and ``vel_nbar_pt_c02`` at those redshifts."""

    name = "vel_nbar_pt_msum_mdif_node"
    artifact_class = VelNbarPTMsumMdifNodeEmulator
    representation = "as vel_nbar_pt_msum_mdif at z = 0.25 (v3-grid59), trained at the redshift"
    recipe_script = "scripts/vel_msum_mdif_emulate.py (LCDM) and scripts/vel_msum_mdif_emulate_fR.py (fRn1)"


class VelNbarPtM30M12NodeProperty(_VelocityNodeProperty):
    """``vel_nbar_pt_m30_m12_node``: the third-moment emulators trained at z = 0.5054, 0.7482 and 0.9990.

    Ingredients of ``vel_nbar_pt_m30_m12``, ``_m30``, ``_m12``, ``_c30`` and ``_c12`` at those redshifts."""

    name = "vel_nbar_pt_m30_m12_node"
    artifact_class = VelNbarPTM30M12NodeEmulator
    representation = "as vel_nbar_pt_m30_m12 at z = 0.25 (v2-grid59), trained at the redshift"
    recipe_script = "scripts/vel_m3_emulate.py (LCDM) and scripts/vel_m3_emulate_fR.py (fRn1)"


class VelNbarPtM40M22M04NodeProperty(_VelocityNodeProperty):
    """``vel_nbar_pt_m40_m22_m04_node``: the fourth-moment emulators trained at z = 0.5054, 0.7482 and 0.9990.

    Ingredients of ``vel_nbar_pt_m40_m22_m04``, ``_m40``, ``_m22``, ``_m04``, ``_c40``, ``_c22`` and ``_c04`` at those redshifts."""

    name = "vel_nbar_pt_m40_m22_m04_node"
    artifact_class = VelNbarPTM40M22M04NodeEmulator
    representation = "as vel_nbar_pt_m40_m22_m04 at z = 0.25 (v2-grid59), trained at the redshift"
    recipe_script = "scripts/vel_m4_emulate.py (LCDM) and scripts/vel_m4_emulate_fR.py (fRn1)"


__all__ = ["VelNbarPtM10NodeProperty", "VelNbarPtMsumMdifNodeProperty", "VelNbarPtM30M12NodeProperty", "VelNbarPtM40M22M04NodeProperty"]
