"""Property plugins of the released density-threshold PT emulators ``b_nbar_pt`` and ``xi_hh_nbar_pt`` (LCDM and
fRn1, z = 0.25; ptbackbone's thr-v2.1 and smallscale-v6, transplanted on 2026-11-12: USER REQUEST "Transplant the current
xi_hh emulators (large scale PT + small scale spline + mass extrapolation) to haloemu"; they replace the thr-v1.2 /
thr-v1.4 transplant of 2026-11-08, which served the large scales only). Since 2026-11-15 the fRn1 entries serve thr-v2.3
(the f(R) bias ratio smooth in lg n) and smallscale-v8 (the f(R) small-scale emulator refitted with it); the LCDM entries
serve the same numbers, labelled smallscale-v8 (whose LCDM emulator is v6's file).

``b_nbar_pt`` wraps one trained bias file per gravity (ptbackbone ``reports/EMU_thr/final_emulator_<gravity>.pkl``,
thr-v2.1: the anchored kind for LCDM; thr-v2.3: the anchored LCDM emulator times a ratio emulator for fRn1); ``xi_hh_nbar_pt``
wraps the same file together with the small-scale emulator of the gravity
(``<data_root>/smallscale/v8/emulator/emulator_LCDM.npz`` / ``emulator_fRn1_diff_plusF5.npz``) and the grid of the
density-threshold product. Both were trained in ptbackbone on the 68 training cosmologies 1-64 and 69-72 (boxes 1-5)
carrying halocat's seed-correction release v3.1 and are released here by
``haloemu/campaigns/pt_backbone_threshold_release_20261115.py`` (the release of 2026-11-12 updated for fRn1), which copies the trained files with their checksums, wraps
them in the classes of :mod:`haloemu.properties.pt_backbone.threshold` and records the comparison with ptbackbone's own
predictions. The generic ``haloemu train`` has no recipe for them: ``build`` raises and names the ptbackbone recipe.
``Registry.predict`` dispatches to ``artifact.predict(theta, **kw)``. Since 2026-11-19 (released again by
``haloemu/campaigns/pt_backbone_tabemu_release_20261119.py`` with the same trained files) the linear P(k) of the bias anchor
and the backbone tables of ``xi_hh_nbar_pt`` come by default from the released table emulator ``tabemu_pt``
(``tables="emulated"``: about 0.05 s and 0.4 s per new cosmology), the one other released emulator read at prediction time.
With ``tables="runtime"`` they come, as before, from CAMB (about 5 s per new cosmology) and from CAMB and velocileptors
(30-55 s per new cosmology; the f(R) growth for fRn1), both cached in the process. The mass cuts of the extrapolation come
from abundance matching to Tinker et al. 2008, not from the released ``hmf``.
"""

from __future__ import annotations

from haloemu.properties.base import TrainedProperty
from haloemu.properties.pt_backbone.threshold import BNbarPTEmulator, XiHHNbarPTEmulator

PTBACKBONE = "ptbackbone"
RECORD = "analysis/pt_backbone_threshold_release_20261115_v1/README.md"


class _ThresholdPtProperty(TrainedProperty):
    """Shared plugin behaviour of the two threshold labels: no training here."""

    representation = ("density-threshold bias emulator, the anchored kind: b1E(n; theta) = R(nu, theta) x the number-weighted cumulative "
                      "Tinker et al. (2010) bias above the abundance-matched Tinker et al. (2008) mass cut, R a 30-coefficient polynomial "
                      "in the cut's peak height and theta, alpha0 a constant + a Gaussian process; fRn1 = the LCDM emulator x a ratio "
                      "emulator (thr-v2.3: four components, cubics in lg n, each with a Gaussian process); xi = T A xi_ref + (1 - T) xi_PT with the one-loop LPT backbone xi_PT, the reference xi_ref and the "
                      "small-scale factor A (a noise-weighted PCA of A at 26 bin centres x 406 pairs, 30 components, one Gaussian process "
                      "each; fRn1 = LCDM + the matched difference)")
    train_depends = ("ptbackbone const-law PT fits of the 28 cumulative density thresholds (G_thr_nbar28hc31_<gravity>, run _all: models "
                     "1-64 and 69-72, boxes 1-5, halocat seed-correction release v3.1 on the per-box xi, r = 29.556-120.5 Mpc/h)",
                     "ptbackbone small-scale fits of the same cosmologies (<data_root>/smallscale/v8/train, the LCDM fits copied from v6; "
                     "fRn1 also F5, boxes 2-5)")
    recipe_script = ("scripts/emu_thr_anchored.py (the bias emulators); scripts/smallscale_fit.py and scripts/smallscale_emulate.py "
                     "(the small-scale emulators)")

    def assemble(self, imodels=None, iboxes=None, **kw):
        raise NotImplementedError(
            f"{self.name}: the training data live in ptbackbone ({PTBACKBONE}; the threshold fits of scripts/g_thr_nbar.py "
            "--data-correction halocat-v3.1 and the small-scale fits of scripts/smallscale_fit.py on halocat's density product); "
            "haloemu holds only the trained emulators")

    def build(self, bundle, **hyper):
        raise NotImplementedError(
            f"{self.name}: trained by ptbackbone's {self.recipe_script} ({PTBACKBONE}); released into haloemu by "
            "haloemu/campaigns/pt_backbone_threshold_release_20261115.py (again, with the same trained files, by "
            "pt_backbone_tabemu_release_20261119.py), never rebuilt here")

    def validate(self, artifact, bundle) -> dict:
        return {"record": RECORD,
                "truth": "the 100-box fiducials (LCDM 0, F5n1, F6n1) and the seed-corrected five-box means of the training "
                         "cosmologies; realisations 6-100, never boxes 1-5",
                "reports": f"{PTBACKBONE}/reviews/2026-11-11/RESPONSE.md, {PTBACKBONE}/reports/EMU_thr.md (section 18), "
                           f"{PTBACKBONE}/reports/EMU_thr_v23/DECISION_RULE.md, {PTBACKBONE}/reports/EMU_thr_extrap.md (sections 6-8), "
                           "<data_root>/smallscale/v8/emulator/FINAL_MANIFEST.json"}


class BNbarPtProperty(_ThresholdPtProperty):
    """``b_nbar_pt``: the Eulerian threshold bias b1E at the 28 density levels and alpha0, with the held-out error per
    level (ptbackbone thr-v2.1 for LCDM, thr-v2.3 for fRn1); ``extrapolate=True`` continues to sparser thresholds (opt-in)."""

    name = "b_nbar_pt"
    artifact_class = BNbarPTEmulator
    coord_name = "lg_nbar"


class XiHHNbarPtProperty(_ThresholdPtProperty):
    """``xi_hh_nbar_pt``: xi_hh(r | n_i, n_j) of the cumulative threshold pairs on the 40 shells 0.50-120.5 Mpc/h, or
    at given r: the small-scale emulator smallscale-v8 composed with the PT backbone; samples sparser than the trained
    edge by the mass extrapolation."""

    name = "xi_hh_nbar_pt"
    artifact_class = XiHHNbarPTEmulator
    coord_name = "r"


__all__ = ["BNbarPtProperty", "XiHHNbarPtProperty"]
