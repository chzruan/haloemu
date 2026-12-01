"""Property plugins of the released density-threshold PT velocity emulators ``vel_nbar_pt_m10``, ``vel_nbar_pt_c20`` and
``vel_nbar_pt_c02`` (LCDM and fRn1, z = 0.25; ptbackbone's velthr v5, transplanted on 2026-11-17: USER REQUEST "transplant
velthr v5 m10 c20 c02 into haloemu").

Each wraps one trained velocity file of ptbackbone (``<data_root>/velthr/<moment>/v5/emulator/emulator_<gravity>.npz``), the
bias file of ``b_nbar_pt`` it was trained against (thr-v2.1 LCDM, thr-v2.3 fRn1; the same bytes) and the velocity grid (the 37
mixed37 shells, the 28 density levels, the 406 pairs). They were trained in ptbackbone on the 68 training cosmologies 1-64 and
69-72 (boxes 1-5) carrying halocat's velocity seed-correction release v2-velslope and are released here by
``haloemu/campaigns/pt_velocity_threshold_release_20261117.py``, which copies the trained files with their checksums, wraps them
in the classes of :mod:`haloemu.properties.pt_backbone.velocity` and records the comparison with ptbackbone's own predictions.
The generic ``haloemu train`` has no recipe for them: ``build`` raises and names the ptbackbone recipe. ``Registry.predict``
dispatches to ``artifact.predict(theta, **kw)``. Since 2026-11-19 (released again by
``haloemu/campaigns/pt_backbone_tabemu_release_20261119.py`` with the same trained files) the backbone tables and the linear P(k)
of the bias anchor come by default from the released table emulator ``tabemu_pt`` (``tables="emulated"``: a few hundredths of a
second per new cosmology), the one other released emulator read at prediction time. With ``tables="runtime"`` the tables come, as
before, from CAMB and velocileptors (plus the f(k) increments for fRn1; about 40-70 s per new cosmology, cached in the process
and shared by the three moments). The bias is computed from the stored copy of ``b_nbar_pt``'s trained file.

Since 2026-11-19 ``predict(theta, lg_nbar=[...])`` (the keyword of ``xi_hh_nbar_pt``) also serves samples sparser than the trained
edge, down to lg n = -6.031: ptbackbone's mass extrapolation of 2026-11-18 in its guarded form of 2026-11-20 (the bias of a new
sample by the rule of the xi_hh extrapolation; the moment continued in ln b1 of the new member; the edge pair's value held below
2.12 Mpc/h, and below 5.04 Mpc/h for c20 and c02 with two new members; above, the ratio to the edge pair clipped into [1/B, B];
the masks ``held`` and ``clipped`` say where, and a clipped cell is a bound, not a prediction; validated to lg n = -6.031 at
r >= 2.12 Mpc/h at the fiducials, nothing sparser served). It is code on the same emulator files (``haloemu/campaigns/pt_velocity_massextrap_release_20261119.py``
recorded the entries again without changing them; record ``analysis/pt_velocity_massextrap_release_20261119_v1/``).

Since 2026-11-23 (USER REQUEST "transplant the new version of m10 emulators to haloemu; don't forget the mass-extrapolation
part"; ``haloemu/campaigns/pt_velocity_m10_grid59_release_20261123.py``, record
``analysis/pt_velocity_m10_grid59_release_20261123_v1/``) the three labels no longer share their radial grid:

- ``vel_nbar_pt_m10`` is ptbackbone's velthr-m10-v6-grid59 (``<data_root>/velthr/m10/v6-grid59/emulator/emulator_<gravity>_line.npz``):
  59 shells of halocat's grid59 (0.05-dex shells from 0.5 to 50 Mpc/h, then 5.4375 Mpc/h wide to 153.31), trained on halocat's
  seed-correction release vel59-ratio-v1, with the straight-line correction of the large scales ON by default
  (``far_line=False`` composes without it) and the mass extrapolation down to lg n = -7.38 (validated to -6.031; between
  -6.031 and -7.38 checked at the three fiducials and accepted by the user, not validated). It was reviewed independently on
  2026-11-25 (ptbackbone reports/REVIEW_M10_GRID59_20261125.md) and released again that day
  (``haloemu/campaigns/pt_velocity_m10_review_20261125.py``, record ``analysis/pt_velocity_m10_review_20261125_v1/``): no value
  inside the minimum pair separation of the requested cosmology (NaN; the keys ``inside_r_min`` and ``r_c``), the edge pair's
  large-scale correction for a pair with a sample beyond the trained edge, and one large-scale correction for both gravities
  (the fRn1 file is ``emulator_fRn1_line_lcdm.npz``, the fRn1 emulator with the LCDM emulator's coefficients).
- ``vel_nbar_pt_c20`` and ``vel_nbar_pt_c02`` are unchanged: v5, 37 mixed37 shells, release v2-velslope, down to -6.031.
- ``vel_nbar_pt_m10_mixed37`` keeps the v5 m10 emulator on the 37 mixed37 shells (the files ``vel_nbar_pt_m10`` served until
  2026-11-23, byte for byte) because ``vel_massbin_c20`` needs m10 on c20's shells. It is not the current m10.

Since 2026-11-27 (USER REQUEST: carry ptbackbone's second-moment emulators v3-grid59 into haloemu;
``haloemu/campaigns/pt_velocity_second_grid59_release_20261127.py``, record ``analysis/pt_velocity_second_grid59_release_20261127_v1/``):

- ``vel_nbar_pt_msum_mdif`` (new) holds ptbackbone's trained files of the emulators of ln[(m20 +- m02) / b^2] on the 59 grid59
  shells (``<data_root>/velthr/msum_mdif/v3-grid59/emulator.npz``, ``emulator_fRn1.npz``), once;
- ``vel_nbar_pt_c20`` and ``vel_nbar_pt_c02`` are the second moments on the 59 shells, read from it (c20 = m20 - m10^2 with
  ``vel_nbar_pt_m10``; c02 = m02), down to lg n = -7.38 (tested to -6.031 only); only ``tables="emulated"``;
- ``vel_nbar_pt_c20_mixed37`` and ``vel_nbar_pt_c02_mixed37`` keep the v5 emulators on the 37 mixed37 shells, byte for byte;
  ``vel_nbar_pt_m10_mixed37`` stays with them (no longer an input of ``vel_massbin_c20``).
"""

from __future__ import annotations

from haloemu.properties.base import TrainedProperty
from haloemu.properties.pt_backbone.velocity import (VelNbarPTC02Mixed37Emulator, VelNbarPTC20Mixed37Emulator, VelNbarPTM10Emulator,
                                                     VelNbarPTM10Mixed37Emulator)
from haloemu.properties.pt_backbone.velocity_second import (VelNbarPTC02Grid59Emulator, VelNbarPTC20Grid59Emulator,
                                                            VelNbarPTMsumMdifEmulator)
from haloemu.properties.pt_backbone.velocity_third import (VelNbarPTC12Emulator, VelNbarPTC30Emulator, VelNbarPTM12Emulator,
                                                           VelNbarPTM30Emulator, VelNbarPTM30M12Emulator)

PTBACKBONE = "ptbackbone"
RECORD = "analysis/pt_velocity_threshold_release_20261117_v1/README.md"
RECORD_M10_GRID59 = "analysis/pt_velocity_m10_grid59_release_20261123_v1/README.md"
RECORD_SECOND_GRID59 = "analysis/pt_velocity_second_grid59_release_20261127_v1/README.md"
from haloemu.properties.pt_backbone.velocity_fourth import DEFINITION as FOURTH_DEFINITION  # noqa: E402
from haloemu.properties.pt_backbone.velocity_fourth import EMULATOR_CLASSES as FOURTH_EMULATOR_CLASSES  # noqa: E402
from haloemu.properties.pt_backbone.velocity_fourth import VelNbarPTM40M22M04Emulator  # noqa: E402

RECORD_FOURTH_GRID59 = "analysis/pt_velocity_fourth_grid59_release_20261128_v1/README.md"
RECORD_THIRD_GRID59 = "analysis/pt_velocity_third_grid59_release_v3_20261128_v1/README.md"   # (first release: ..._release_20261128_v1)


class _VelocityPtProperty(TrainedProperty):
    """Shared plugin behaviour of the three velocity labels: no training here."""

    coord_name = "r"
    representation = ("M = T (M_ref + S D) + (1 - T) M_PT on the 37 mixed37 shells for the 406 pairs of the 28 density thresholds: M_PT "
                      "the one-loop LPT backbone (velocileptors, lattice correction) at the emulated bias of b_nbar_pt's files and an "
                      "emulated nuisance vector (a linear mean plus a Gaussian process per component), M_ref the reference (m10: blended "
                      "into linear theory; c20, c02: linear theory), S the moment's linear scale, D the small-scale factor (a noise-weighted "
                      "PCA with K = 20, one Gaussian process per component, plus a Gaussian process per cell for the sparsely measured cells), "
                      "T the hand-over; fRn1 = LCDM at theta[:4] + the matched f(R) - LCDM difference, with the f(k) velocity increments")
    train_depends = ("ptbackbone velthr v5 fits of the 68 training cosmologies (models 1-64 and 69-72, boxes 1-5) on halocat's velocity "
                     "seed-correction release v2-velslope (<data_root>/velthr/<moment>/v5/train)",)
    recipe_script = "scripts/vel_fit.py (the fits) and scripts/vel_emulate.py (the emulators)"

    def assemble(self, imodels=None, iboxes=None, **kw):
        raise NotImplementedError(
            f"{self.name}: the training data live in ptbackbone ({PTBACKBONE}; scripts/vel_fit.py on halocat's velocity density "
            "product); haloemu holds only the trained emulators")

    def build(self, bundle, **hyper):
        raise NotImplementedError(
            f"{self.name}: trained by ptbackbone's {self.recipe_script} ({PTBACKBONE}); released into haloemu by "
            "haloemu/campaigns/pt_velocity_threshold_release_20261117.py (again, with the same trained files, by "
            "pt_backbone_tabemu_release_20261119.py), never rebuilt here")

    def validate(self, artifact, bundle) -> dict:
        return {"record": RECORD,
                "truth": "the 100-box fiducials (LCDM 0, F5n1, F6n1; realisations 6-100) and the seed-corrected five-box means of the "
                         "training cosmologies (held out one at a time in ptbackbone); never boxes 1-5",
                "reports": f"{PTBACKBONE}/reports/VEL_thr_V5_PLAN.md, {PTBACKBONE}/reports/VEL_thr_C02_PLAN.md, "
                           f"{PTBACKBONE}/reports/VEL_thr_HOD_TEST_20261116.md, <data_root>/velthr/<moment>/v5/emulator/emulate_<gravity>.json"}


class VelNbarPtM10Property(_VelocityPtProperty):
    """``vel_nbar_pt_m10``: the mean radial pairwise velocity [km/s] of the 406 density-threshold pairs on the 59 grid59 shells
    (velthr-m10-v6-grid59 since 2026-11-23; c20 and c02 are on the 37 mixed37 shells)."""

    name = "vel_nbar_pt_m10"
    artifact_class = VelNbarPTM10Emulator
    representation = ("M = T (M_ref + S D) + (1 - T) M_PT F on the 59 grid59 shells for the 406 pairs of the 28 density thresholds: as "
                      "the v5 emulators (M_PT the one-loop LPT backbone at the emulated bias of b_nbar_pt's files and an emulated nuisance "
                      "vector, M_ref = M_PT blended into linear theory, S = u sigma_u, D the small-scale factor: a noise-weighted PCA with "
                      "K = 20 plus a Gaussian process per sparsely measured cell, T the hand-over at 60-80 Mpc/h), with F the straight-line "
                      "correction of the large scales, 1 / (1 - s (r - 43) / 100) above 43 Mpc/h, s a quadratic in lg n of the pair's "
                      "sparser sample; fRn1 = LCDM at theta[:4] + the matched f(R) - LCDM difference, with the f(k) velocity increments")
    train_depends = ("ptbackbone velthr-m10-v6-grid59 fits of the 68 training cosmologies (models 1-64 and 69-72, boxes 1-5) on halocat's "
                     "grid59 velocity product with the seed-correction release vel59-ratio-v1 (<data_root>/velthr/m10/v6-grid59/train)",)
    recipe_script = "scripts/vel_fit.py (the fits) and scripts/vel_emulate.py --far-line auto (the emulators)"

    def build(self, bundle, **hyper):
        raise NotImplementedError(
            f"{self.name}: trained by ptbackbone's {self.recipe_script} on its branch velthr-m10-grid59-20261121; released into "
            "haloemu by haloemu/campaigns/pt_velocity_m10_grid59_release_20261123.py, never rebuilt here")

    def validate(self, artifact, bundle) -> dict:
        return {"record": RECORD_M10_GRID59,
                "truth": "the 100-box fiducials (LCDM 0, F5n1, F6n1; realisations 6-100, halocat's grid59 fiducial products) and the "
                         "seed-corrected five-box means of the training cosmologies (held out one at a time in ptbackbone); never boxes 1-5",
                "reports": "<data_root>/velthr/m10/v6-grid59/emulator/emulate_<gravity>_line.json, emulate_<gravity>.json and "
                           "compare_v5_v6-grid59.json; for fRn1 since 2026-11-25 emulate_fRn1_line_lcdm.json; reviewed independently on 2026-11-25 "
                           "(ptbackbone reports/REVIEW_M10_GRID59_20261125.md); the emulator as served against the fiducials and the "
                           "training cosmologies: analysis/pt_velocity_m10_review_20261125_v1/served_scores.json"}


class VelNbarPtM10Mixed37Property(_VelocityPtProperty):
    """``vel_nbar_pt_m10_mixed37``: the v5 m10 emulator on the 37 mixed37 shells, kept because ``vel_massbin_c20`` needs m10 on
    c20's shells. Not the current m10 (``vel_nbar_pt_m10``, 59 shells)."""

    name = "vel_nbar_pt_m10_mixed37"
    artifact_class = VelNbarPTM10Mixed37Emulator


class VelNbarPtC20Mixed37Property(_VelocityPtProperty):
    """``vel_nbar_pt_c20_mixed37``: the v5 c20 emulator on the 37 mixed37 shells (what ``vel_nbar_pt_c20`` served from 2026-11-17 to
    2026-11-27, byte for byte). Not the current c20."""

    name = "vel_nbar_pt_c20_mixed37"
    artifact_class = VelNbarPTC20Mixed37Emulator


class VelNbarPtC02Mixed37Property(_VelocityPtProperty):
    """``vel_nbar_pt_c02_mixed37``: the v5 c02 emulator on the 37 mixed37 shells (what ``vel_nbar_pt_c02`` served from 2026-11-17 to
    2026-11-27, byte for byte). Not the current c02."""

    name = "vel_nbar_pt_c02_mixed37"
    artifact_class = VelNbarPTC02Mixed37Emulator


class _SecondMomentProperty(_VelocityPtProperty):
    """Shared plugin behaviour of the second-moment labels on the 59 shells (2026-11-27): no training here."""

    representation = ("ln[(m20 +- m02) / b^2] of the 406 pairs of the 28 density thresholds on the 59 grid59 shells: inside about 10 Mpc/h on "
                      "x = r / r_infall (nodes 0.05 dex apart; r_infall the most negative m10 of vel_nbar_pt_m10 inside 6 Mpc/h), outside on the "
                      "fixed shells, hand-over 10-43 Mpc/h; per target four blocks (inner, core, outer, fixed), each a noise-weighted PCA with "
                      "K = 20 and one Gaussian process per component; fRn1 = the LCDM emulators at theta[:4] + an emulated difference of the "
                      "matched runs, both divided by the LCDM twin's b^2; c20 = m20 - m10^2, c02 = m02")
    train_depends = ("ptbackbone v3-grid59 second-moment emulators of the 68 training cosmologies (models 1-64 and 69-72, boxes 1-5) on "
                     "halocat's grid59 velocity product with the seed-correction release vel59-ratio-v1 "
                     "(<data_root>/velthr/msum_mdif/v3-grid59)",)
    recipe_script = "scripts/vel_msum_mdif_emulate.py (LCDM) and scripts/vel_msum_mdif_emulate_fR.py (fRn1)"

    def build(self, bundle, **hyper):
        raise NotImplementedError(
            f"{self.name}: trained by ptbackbone's {self.recipe_script} ({PTBACKBONE}); released into haloemu by "
            "haloemu/campaigns/pt_velocity_second_grid59_release_20261127.py, never rebuilt here")

    def validate(self, artifact, bundle) -> dict:
        return {"record": RECORD_SECOND_GRID59,
                "truth": "the 100-box fiducials (LCDM 0, F5n1, F6n1; realisations 6-100, halocat's grid59 fiducial products) and the "
                         "seed-corrected five-box means of the training cosmologies (held out one at a time in ptbackbone); never boxes 1-5",
                "reports": f"{PTBACKBONE}/PROGRESS.md (the entries 'SECOND MOMENTS ON grid59', 2026-11-26/27), "
                           f"{PTBACKBONE}/reports/REVIEW_MSUM_MDIF_FR_20261127.md, <data_root>/velthr/msum_mdif/v3-grid59/tables*.txt"}


class VelNbarPtMsumMdifProperty(_SecondMomentProperty):
    """``vel_nbar_pt_msum_mdif``: ptbackbone's second-moment emulators v3-grid59 (the trained files, held once): msum, mdif, m20, m02,
    c20, c02, m10 [406, 59] and the masks of ``MsumMdif``."""

    name = "vel_nbar_pt_msum_mdif"
    artifact_class = VelNbarPTMsumMdifEmulator


class VelNbarPtC20Property(_SecondMomentProperty):
    """``vel_nbar_pt_c20``: the radial pairwise velocity dispersion [(km/s)^2] of the 406 density-threshold pairs on the 59 grid59
    shells (since 2026-11-27; read from ``vel_nbar_pt_msum_mdif``)."""

    name = "vel_nbar_pt_c20"
    artifact_class = VelNbarPTC20Grid59Emulator


class VelNbarPtC02Property(_SecondMomentProperty):
    """``vel_nbar_pt_c02``: the second moment of one transverse pairwise velocity component [(km/s)^2] of the 406 pairs on the 59
    grid59 shells (since 2026-11-27; read from ``vel_nbar_pt_msum_mdif``)."""

    name = "vel_nbar_pt_c02"
    artifact_class = VelNbarPTC02Grid59Emulator


class _ThirdMomentProperty(_VelocityPtProperty):
    """Shared plugin behaviour of the third-moment labels on the 59 shells (2026-11-28): no training here."""

    representation = ("ln(-m30 / bbar^3) and ln(-m12 / bbar^3) of the 406 pairs of the 28 density thresholds on the 59 grid59 shells, on the "
                      "layout of the second moments (x = r / r_infall inside, fixed shells outside, hand-over 10-43 Mpc/h), per target five "
                      "blocks (inner, core, outer, fixed, inner_r), the training tables completed inwards by the joined-neighbour rule, no "
                      "smoothing; fRn1 = the LCDM emulators at theta[:4] + an emulated difference, both divided by the LCDM twin's bbar^3; "
                      "c30 = m30 - 3 m10 c20 - m10^3 and c12 = m12 - m10 c02 rebuilt in haloemu from the served m10 and second moments")
    train_depends = ("ptbackbone v2-grid59 third-moment emulators of the 68 training cosmologies (models 1-64 and 69-72, boxes 1-5) on "
                     "halocat's grid59 velocity product with the seed-correction release vel59-raw-ratio-v3 (uncorrected inside 5 Mpc/h, "
                     "the full fiducial ratio beyond 20, faded in between; <data_root>/velthr/m3/v2-grid59). Until the update of "
                     "2026-11-28: v1-grid59 on vel59-raw-ratio-v1 (the full ratio at every separation)",)
    recipe_script = "scripts/vel_m3_emulate.py (LCDM) and scripts/vel_m3_emulate_fR.py (fRn1)"

    def build(self, bundle, **hyper):
        raise NotImplementedError(
            f"{self.name}: trained by ptbackbone's {self.recipe_script} ({PTBACKBONE}); released into haloemu by "
            "haloemu/campaigns/pt_velocity_third_grid59_release_v3_20261128.py (first release: "
            "pt_velocity_third_grid59_release_20261128.py), never rebuilt here")

    def validate(self, artifact, bundle) -> dict:
        return {"record": RECORD_THIRD_GRID59,
                "truth": "the 100-box fiducials (LCDM 0, F5n1, F6n1; realisations 6-100, halocat's grid59 fiducial products) and the "
                         "seed-corrected five-box means of the training cosmologies (held out one at a time in ptbackbone); never boxes 1-5",
                "reports": f"{PTBACKBONE}/PROGRESS.md (branch velthr-m3-20261128), <data_root>/velthr/m3/v2-grid59/tables*.txt"}


class VelNbarPtM30M12Property(_ThirdMomentProperty):
    """vel_nbar_pt_m30_m12: ptbackbone's third-moment emulators v2-grid59 (the trained files, held once): m30, m12, the rebuilt
    c30 and c12, m10, m20, m02 [406, 59] and the marks."""

    name = "vel_nbar_pt_m30_m12"
    artifact_class = VelNbarPTM30M12Emulator


class VelNbarPtM30Property(_ThirdMomentProperty):
    """vel_nbar_pt_m30: <v_r^3> [(km/s)^3] of the 406 density-threshold pairs on the 59 grid59 shells (read from vel_nbar_pt_m30_m12)."""

    name = "vel_nbar_pt_m30"
    artifact_class = VelNbarPTM30Emulator


class VelNbarPtM12Property(_ThirdMomentProperty):
    """vel_nbar_pt_m12: <v_r v_t^2> [(km/s)^3] of the 406 pairs on the 59 grid59 shells (read from vel_nbar_pt_m30_m12)."""

    name = "vel_nbar_pt_m12"
    artifact_class = VelNbarPTM12Emulator


class VelNbarPtC30Property(_ThirdMomentProperty):
    """vel_nbar_pt_c30: the central third moment of the radial pairwise velocity [(km/s)^3], rebuilt (read from vel_nbar_pt_m30_m12)."""

    name = "vel_nbar_pt_c30"
    artifact_class = VelNbarPTC30Emulator


class VelNbarPtC12Property(_ThirdMomentProperty):
    """vel_nbar_pt_c12: <(v_r - <v_r>) v_t^2> [(km/s)^3], rebuilt (read from vel_nbar_pt_m30_m12)."""

    name = "vel_nbar_pt_c12"
    artifact_class = VelNbarPTC12Emulator


class _FourthMomentProperty(_VelocityPtProperty):
    """Shared plugin behaviour of the fourth-moment labels on the 59 shells (2026-11-28): no training here."""

    representation = ("ln(m40 / bbar^4), ln(m22 / bbar^4), ln(m04 / bbar^4) of the 406 pairs of the 28 density thresholds on ONE tabulation, the "
                      "59 fixed grid59 shells (no r / r_infall axis, no fill, no smoothing), per target two tables (A: the cells every "
                      "cosmology with the pair measures; B: the other cells at least half measure); fRn1 = the LCDM emulators at theta[:4] + "
                      "an emulated difference, both divided by the LCDM twin's bbar^4; samples beyond the trained edge by the continuation "
                      "of the lower moments (fixed r / r_infall inside 10 Mpc/h); c40 = m40 - 4 m10 m30 + 6 m10^2 m20 - 3 m10^4, "
                      "c22 = m22 - 2 m10 m12 + m10^2 m02, c04 = m04 rebuilt in haloemu from the served lower moments")
    train_depends = ("ptbackbone v2-grid59 fourth-moment emulators of the 68 training cosmologies (models 1-64 and 69-72, boxes 1-5) on "
                     "halocat's grid59 velocity product with the seed-correction release vel59-raw-ratio-v3 (uncorrected inside 5 Mpc/h, "
                     "the full fiducial ratio beyond 20, faded in between; <data_root>/velthr/m4/v2-grid59)",)
    recipe_script = "scripts/vel_m4_emulate.py (LCDM) and scripts/vel_m4_emulate_fR.py (fRn1)"

    def build(self, bundle, **hyper):
        raise NotImplementedError(
            f"{self.name}: trained by ptbackbone's {self.recipe_script} ({PTBACKBONE}); released into haloemu by "
            "haloemu/campaigns/pt_velocity_fourth_grid59_release_20261128.py, never rebuilt here")

    def validate(self, artifact, bundle) -> dict:
        return {"record": RECORD_FOURTH_GRID59,
                "truth": "the 100-box fiducials (LCDM 0, F5n1, F6n1; realisations 6-100, halocat's grid59 fiducial products) and the "
                         "seed-corrected five-box means of the training cosmologies (held out one at a time in ptbackbone); never boxes 1-5",
                "reports": f"{PTBACKBONE}/PROGRESS.md, <data_root>/velthr/m4/v2-grid59/tables*.txt"}


class VelNbarPtM40M22M04Property(_FourthMomentProperty):
    """vel_nbar_pt_m40_m22_m04: ptbackbone's fourth-moment emulators v2-grid59 (the trained files, held once): m40, m22, m04, the
    rebuilt c40, c22, c04, the lower moments [406, 59] and the marks."""

    name = "vel_nbar_pt_m40_m22_m04"
    artifact_class = VelNbarPTM40M22M04Emulator


def _fourth_property(m):
    return type(f"VelNbarPt{m.upper()}Property", (_FourthMomentProperty,),
                {"name": f"vel_nbar_pt_{m}", "artifact_class": FOURTH_EMULATOR_CLASSES[m], "__module__": __name__,
                 "__doc__": f"vel_nbar_pt_{m}: {FOURTH_DEFINITION[m]} [(km/s)^4] of the 406 density-threshold pairs on the 59 grid59 shells "
                            "(read from vel_nbar_pt_m40_m22_m04)."})


VelNbarPtM40Property, VelNbarPtM22Property, VelNbarPtM04Property = (_fourth_property(m) for m in ("m40", "m22", "m04"))
VelNbarPtC40Property, VelNbarPtC22Property, VelNbarPtC04Property = (_fourth_property(m) for m in ("c40", "c22", "c04"))


__all__ = ["VelNbarPtM10Property", "VelNbarPtC20Property", "VelNbarPtC02Property", "VelNbarPtM10Mixed37Property", "VelNbarPtC20Mixed37Property",
           "VelNbarPtC02Mixed37Property", "VelNbarPtMsumMdifProperty", "VelNbarPtM30M12Property", "VelNbarPtM30Property",
           "VelNbarPtM12Property", "VelNbarPtC30Property", "VelNbarPtC12Property", "VelNbarPtM40M22M04Property", "VelNbarPtM40Property",
           "VelNbarPtM22Property", "VelNbarPtM04Property", "VelNbarPtC40Property", "VelNbarPtC22Property", "VelNbarPtC04Property"]
