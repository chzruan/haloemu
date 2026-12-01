"""Property plugin of the released table emulator ``tabemu_pt`` (LCDM and fRn1, z = 0.25; ptbackbone's tabemu, transplanted
on 2026-11-19: USER REQUEST "transplant the table emulator into haloemu").

``tabemu_pt`` emulates the theory inputs of the density-threshold PT emulators ``b_nbar_pt``, ``xi_hh_nbar_pt`` and
``vel_nbar_pt_<moment>``: the z = 0 linear P(k) of the bias anchor, the one-loop LPT tables with the lattice correction, the
linear pieces and, for fRn1, the f(k) pieces and the LCDM twin's linear pieces. Those five labels read it at prediction time
by default (``tables="emulated"``; ``tables="runtime"`` keeps CAMB and velocileptors), which takes a prediction at a new
cosmology from 40-70 s to about a second. Each entry wraps one trained file of ptbackbone
(``<data_root>/tabemu/emulator/tabemu_<gravity>.npz``), trained there on the exact run-time inputs at 528 (LCDM) and 800
(fRn1) cosmologies of the design box and accepted on 128 and 192 held-out ones, and is released here by
``haloemu/campaigns/pt_backbone_tabemu_release_20261119.py``, which wraps the files in the class of
:mod:`haloemu.properties.pt_backbone.tabemu` and records the comparison with ptbackbone's own predictions. The fRn1 file
carries a copy of the LCDM emulator: the fRn1 entry declares it as an embedded base, and ``Registry.check()`` compares the
copy with the released LCDM entry. The generic ``haloemu train`` has no recipe: ``build`` raises and names the ptbackbone
recipe. No simulation enters the table emulator (its targets are theory), so there is no seed treatment.
"""

from __future__ import annotations

from haloemu.properties.base import TrainedProperty
from haloemu.properties.pt_backbone.tabemu import PTTableEmulator

PTBACKBONE = "ptbackbone"
RECORD = "analysis/pt_backbone_tabemu_release_20261119_v1/README.md"


class TabemuPtProperty(TrainedProperty):
    """``tabemu_pt``: the theory inputs of the PT threshold emulators at any cosmology of the design box (the flat vector of
    the emulated curves from ``predict``; the theory-inputs dict from the emulator's ``inputs(theta)``)."""

    name = "tabemu_pt"
    artifact_class = PTTableEmulator
    coord_name = "column"
    representation = ("per block (one table entry, counterterm, linear piece, the linear P(k), a scalar): a transform (ln where the "
                      "block keeps one sign, else the curve divided by a per-point scale and by its own amplitude, the amplitude "
                      "emulated too), principal components by a fixed truncation rule, and for each weight a linear mean plus a "
                      "Gaussian process (squared-exponential, ARD, fitted nugget) in theta scaled to the design box; fRn1 = the LCDM "
                      "emulator at theta[:4] plus a five-parameter emulator of the difference in the transformed variable")
    train_depends = ("ptbackbone exact theory inputs (ptbb.tabemu.exact.theory_inputs: CAMB with the DEGRACE IC settings, velocileptors, "
                     "the lattice correction, the Hu-Sawicki growth and f(k) pieces) at the 528 LCDM and 800 fRn1 training points of the "
                     "design <data_root>/tabemu/design; no simulation data",)
    recipe_script = "scripts/tabemu_fit.py (the emulators) and scripts/tabemu_accept.py (the acceptance on the held-out design points)"

    def assemble(self, imodels=None, iboxes=None, **kw):
        raise NotImplementedError(
            f"{self.name}: the training points live in ptbackbone's data root (<data_root>/tabemu/<gravity>/train, made by "
            f"{PTBACKBONE}/scripts/tabemu_campaign.py); haloemu holds only the trained emulators")

    def build(self, bundle, **hyper):
        raise NotImplementedError(
            f"{self.name}: trained by ptbackbone's {self.recipe_script} ({PTBACKBONE}); released into haloemu by "
            "haloemu/campaigns/pt_backbone_tabemu_release_20261119.py, never rebuilt here")

    def validate(self, artifact, bundle) -> dict:
        return {"record": RECORD,
                "truth": "the exact run-time theory inputs at the held-out design points (128 LCDM, 192 fRn1), scored in the final "
                         "quantities (b1, xi_hh, m10, c20, c02); no simulation data",
                "reports": f"{PTBACKBONE}/reports/TABEMU_PLAN_20261118.md, {PTBACKBONE}/reports/TABEMU_20261118.md (part B: B.7 the "
                           "acceptance, B.15 the review), <data_root>/tabemu/emulator/score"}


__all__ = ["TabemuPtProperty"]
