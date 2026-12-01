"""The density-threshold PT emulators transplanted from ptbackbone (``ptbackbone``):
``b_nbar_pt`` and ``xi_hh_nbar_pt`` (LCDM and fRn1, z = 0.25). Since 2026-11-15 the bias emulators thr-v2.1 (LCDM) and
thr-v2.3 (fRn1: the f(R) ratio smooth in lg n) with the small-scale emulators smallscale-v8 (the f(R) emulator refitted
with thr-v2.3; the LCDM emulator is smallscale-v6's file, unchanged), copied from ptbackbone at commit 8af1891. The LCDM
entries serve the same numbers as the release of 2026-11-12 (thr-v2.1 + smallscale-v6, commit 60c4046), which first
served 0.50-120.5 Mpc/h and the mass extrapolation.

Since 2026-11-17 also the density-threshold velocity emulators ``vel_nbar_pt_m10``, ``vel_nbar_pt_c20`` and
``vel_nbar_pt_c02`` (ptbackbone's velthr v5, copied at commit 93997be): the pairwise velocity moments of the 406 pairs of
the same 28 density levels on halocat's 37 mixed37 shells, on the bias files of ``b_nbar_pt``.

Since 2026-11-19 also the table emulator ``tabemu_pt`` (ptbackbone's tabemu, copied at commit 2472e67): the theory inputs of
the five labels above (the bias anchor's linear P(k), the LPT and lattice tables, the linear pieces, the f(k) pieces) at any
cosmology of the design box in milliseconds. It is their default source (``tables="emulated"``); ``tables="runtime"`` keeps
the run-time path (CAMB, velocileptors).

Since 2026-11-19 the velocity emulators also serve samples sparser than the trained edge, down to lg n = -6.031, by ptbackbone's
mass extrapolation of 2026-11-18 in its guarded form of 2026-11-20 (``predict(theta, lg_nbar=[...])``, the keyword of
``xi_hh_nbar_pt``; copied at commit 3bbb57f).

Since 2026-11-23 ``vel_nbar_pt_m10`` is ptbackbone's velthr-m10-v6-grid59 (copied from the branch velthr-m10-grid59-20261121
at commit 0f0c682): the mean radial pairwise velocity on halocat's 59 grid59 shells, trained on halocat's seed-correction
release vel59-ratio-v1, with the straight-line correction of the large scales (``far_line``) and the mass extrapolation down
to lg n = -7.38 (validated to -6.031; beyond it checked at the three fiducials and accepted by the user, not validated).
``vel_nbar_pt_c20`` and ``vel_nbar_pt_c02`` are unchanged (v5, 37 mixed37 shells, to -6.031). The v5 m10 emulator on the 37
mixed37 shells is kept as ``vel_nbar_pt_m10_mixed37``, an input of ``vel_massbin_c20`` only.

Since 2026-11-25 ``vel_nbar_pt_m10`` carries the three changes that followed the independent review of velthr-m10-v6-grid59
(ptbackbone reports/REVIEW_M10_GRID59_20261125.md; copied from ptbackbone master at commit 49ffc07; all decided by the user):
no value inside the minimum pair separation of the requested cosmology (NaN, with the new keys ``inside_r_min`` and ``r_c``);
a pair with a sample beyond the trained edge carries the large-scale correction of its edge pair; one large-scale correction
for both gravities (the served fRn1 file is ``emulator_fRn1_line_lcdm.npz``, the fRn1 emulator with the LCDM emulator's
coefficients). The correction stays on by default. c20, c02 and the kept v5 m10 return the numbers they returned before.

Since 2026-11-27 ``vel_nbar_pt_c20`` and ``vel_nbar_pt_c02`` are the second moments on the 59 grid59 shells: ptbackbone's emulators
of ln[(m20 +- m02) / b^2] (v3-grid59, LCDM and fRn1, with their continuation to lg n = -7.38, tested to -6.031 only; copied from
master 6a0f446), whose trained files are held once by the new label ``vel_nbar_pt_msum_mdif``; c20 = m20 - m10^2 with the m10 of
``vel_nbar_pt_m10``, c02 = m02. The v5 emulators on the 37 shells are kept, byte for byte, as ``vel_nbar_pt_c20_mixed37`` and
``vel_nbar_pt_c02_mixed37``.

Removed on 2026-11-12 (user decision): the mass-bin PT emulators ``xi_hh_pt``, ``vel_pt_m10``, ``vel_pt_c20``,
``vel_pt_c02``, ``allhalo_pt`` and the recipe ``xi_hh_pt_combined`` (the transplants of 2026-11-05/06: the modules
``evaluate.py``, ``emulators.py``, ``combined.py``), the thr-v1.2 / thr-v1.4 versions of the two threshold labels (the
transplant of 2026-11-08) and the recipe ``xi_hh_nbar_pt_combined``. They are in git up to commit faf9bb7.

Modules (each copied file names its origin, commit and sha256 in its header):

- :mod:`.thrbias`, :mod:`.thrext`: the bias emulator (the anchored kind: a smooth ratio to the cumulative Tinker et al.
  2010 bias above the abundance-matched cut) and the Tinker anchor with the continuation to sparser samples
  (``ptbb/emu/thrbias.py``, ``ptbb/emu/thrext.py``, verbatim).
- :mod:`.smallscale_predict`, :mod:`.smallscale_emulator`, :mod:`.smallscale_model`, :mod:`.smallscale_spline`,
  :mod:`.smallscale_pipeline`, :mod:`.smallscale_settings`, :mod:`.thrfit`: the small-scale emulator and its composition
  with the backbone (``ptbb/smallscale/{predict,emulator,model,spline,pipeline,settings}.py``, ``ptbb/thrfit.py``;
  verbatim, with one training-only function left out of ``model`` and of ``pipeline``).
- :mod:`.pieces`: whole functions of ``ptbb/emu/core.py``, ``ptbb/fit/core.py``, ``ptbb/emu/final.py``, ``ptbb/config.py``.
- :mod:`.runtime`, :mod:`.theory_linear`, :mod:`.theory_lpt`, :mod:`.theory_lattice`, :mod:`.theory_mg_growth`: the
  runtime inputs at an arbitrary cosmology (CAMB with the DEGRACE IC settings, GLAM's sigma_8 normalisation, growth, the
  velocileptors and lattice tables, the Hu-Sawicki f(R) growth); the copies of 2026-11-05/08, except ``theory_lpt``,
  re-copied on 2026-11-15 (ptbackbone added an alternative constructor for its velocity emulators; the tables used here
  are unchanged).
- :mod:`.source`, :mod:`.threshold`: written for haloemu (the stored grid in place of ptbackbone's repository; the two
  emulator classes, the cache of the backbone tables, the returned dictionaries).
- :mod:`.velthr_model`, :mod:`.velthr_emulator`, :mod:`.velthr_settings`, :mod:`.velthr_pipeline`,
  :mod:`.theory_fk_velocity`, :mod:`.theory_fk_za`: the velocity emulators and the f(k) velocity increments of the f(R)
  tables (``ptbb/velthr/{model,emulator,settings,pipeline}.py``, ``ptbb/theory/{fk_velocity,fk_za}.py``; verbatim, with
  one training-only function left out of ``pipeline``).
- :mod:`.velthr_source`, :mod:`.velocity`: written for haloemu (the stored velocity grid; the three velocity emulator
  classes, the backbone tables at any cosmology (ptbackbone stores them per simulation), their cache, the dictionaries).
- :mod:`.tabemu_emulator`, :mod:`.tabemu_blocks`, :mod:`.tabemu_api`, :mod:`.tabemu_exact`: the table emulator
  (``ptbb/tabemu/{emulator,blocks,api,exact}.py``; verbatim, with the exact path's ``theory_inputs`` left out of ``exact``).
  For it :mod:`.thrbias`, :mod:`.smallscale_model`, :mod:`.smallscale_predict` and :mod:`.velthr_model` were copied again
  at commit 2472e67 (the anchor's source, ``Tables.from_inputs``, ``XiHH``'s default source).
- :mod:`.tabemu`: written for haloemu (the class of ``tabemu_pt``; it puts the released file in use for the copied api).
- :mod:`.velthr_extrap`, :mod:`.velthr_predict`: the mass extrapolation of the velocity emulators and ptbackbone's predictor
  ``VelThr`` with ``predict_levels`` (``ptbb/velthr/{extrap,predict}.py``; verbatim). :mod:`.velocity` builds ``VelThr`` from
  the stored objects. Copied again on 2026-11-23 with :mod:`.velthr_model`, :mod:`.velthr_emulator` and
  :mod:`.velthr_settings` from the branch velthr-m10-grid59-20261121 (the straight-line correction, the grid of a saved
  emulator's own settings, the density limit per moment). :mod:`.velthr_predict`, :mod:`.velthr_extrap` and
  :mod:`.velthr_settings` copied again on 2026-11-25 from ptbackbone master 49ffc07 (the changes after the independent review).
- :mod:`.velthr_msum_mdif`: the call path of the second-moment emulators (ptbackbone ``scripts/vel_msum_mdif_predict.py``, class
  ``MsumMdif``; verbatim but for the import lines and two lines that put ptbackbone on ``sys.path``, which are not run).
  :mod:`.velocity_second`: written for haloemu (the released objects of ``vel_nbar_pt_msum_mdif``, ``vel_nbar_pt_c20``,
  ``vel_nbar_pt_c02``; ``MsumMdif`` built from the stored files and the released m10 emulator).

External packages at prediction time: numpy, scipy, h5py, camb (1.6.5 in cosemu) and velocileptors 3.1 (with pyfftw).
"""
from __future__ import annotations

from .tabemu import PTTableEmulator, clear_tabemu_cache
from .threshold import (ACCURACY, EXTRAP_RULE, EXTRAPOLATION, LGN_EXTRAP_MIN, LGN_EXTRAP_VALIDATED, R_EXTRAP_VALIDATED, VERSIONS,
                        BNbarPTEmulator, XiHHNbarPTEmulator, clear_threshold_cache, runtime_threshold_tables)

PTBACKBONE_ROOT = "ptbackbone"
#: the ptbackbone data root (read by the release script only, never at prediction time)
PTBACKBONE_DATA_ROOT = "<data>/ptbackbone_explore"
#: the state of ptbackbone the threshold emulators were copied from (2026-11-15; branch velthr-m10-20261113). thr-v2.3 and
#: smallscale-v8 have no git tags: thr-v2.3 was served at 4edcc53, smallscale-v8 at 99a1adb (VERSION_COMMITS)
PTBACKBONE_COMMIT = "8af1891"
PTBACKBONE_TAGS = ()
#: the ptbackbone commit that served each version in use (thr-v2.1 is git tag thr-v2.1 = 60c4046)
VERSION_COMMITS = {"thr-v2.1": "60c4046", "thr-v2.3": "4edcc53", "smallscale-v8": "99a1adb"}
#: the release of 2026-11-12 this one updates (thr-v2.1 + smallscale-v6 for both gravities, commit 60c4046)
PREVIOUS_RELEASE = {"date": "2026-11-12", "commit": "60c4046", "versions": {"bias": "thr-v2.1", "smallscale": "smallscale-v6"}}
#: sha256 of each ptbackbone source file as copied here: three files re-copied on 2026-11-19 at commit 2472e67 for the table
#: emulator (SOURCE_RECOPIED_20261119: thrbias, smallscale/predict, smallscale/model); two are the copies of 2026-11-15 at commit
#: 8af1891 (settings, lpt; SOURCE_RECOPIED_20261115 lists them with thrbias); the others are the copies of 2026-11-12 (commit
#: 60c4046) or earlier, unchanged in ptbackbone since
SOURCE_SHA256 = {
    "ptbb/emu/thrbias.py": "2e0aa6da6bc127a3697e1e66c128e683d460d5c768e426192df649242efb80fd",
    "ptbb/emu/thrext.py": "024b5edcb76e6bbdcdbe0d92b92c4ae4f619bed790c4a3a8ed710547060b2ccb",
    "ptbb/thrfit.py": "4993a49d43abe29beee8b6b09ad5b558f032cd39aba784d2b423c6eb16d7ab1f",
    "ptbb/smallscale/predict.py": "15e7c80adbe5302dee24e6ccb9d0bd2eea91bb6e35f6ccd768a2925070383e68",
    "ptbb/smallscale/emulator.py": "7461308e05a874b64d281d8f0899d9a31f2f78e06aac2a046d6c37afb5d7a5d8",
    "ptbb/smallscale/model.py": "43e5df943c48f407300e1e00887218edda65d62fd247102e6ba6a47a5c011773",
    "ptbb/smallscale/spline.py": "32b6f520c0030e9fe62cf6c8feb53790d91858b565c6151ca4b3a8b271313fba",
    "ptbb/smallscale/pipeline.py": "d7cb3083e5a5c93eb59542035ffb7899efad4f32c09212a5e47b6b031700b826",
    "ptbb/smallscale/settings.py": "b40c84635890e20ab7cf4a79eb11941491b29ba005c8ed15672cd9b48d3b82f0",
    "ptbb/emu/core.py": "4fc6cc8c01a966cf7b81c409dbc0ee47bd905a4eb5a00cb3a3e5db80ac55a037",
    "ptbb/fit/core.py": "a4e2c9a8593384bcc92549f05312bcba091c4046ac52491efde18a80fe1e3492",
    "ptbb/emu/final.py": "04cf433e891384543cfc616685378dfb1e7c5cac331db161a94c466a70c92625",
    "ptbb/config.py": "e211bb5ca97ec8118db984db0334c29b470b9fed4392020036746f8d9ddbafbd",
    "ptbb/emu/runtime.py": "0e782fa76e41d4e6425ba0a8fc3c1ebb03b06633c76841e8b3a315ad547d76f8",
    "ptbb/theory/linear.py": "e9f67023d0db2c01154eeaffcadc5c4bde416001dfba480267a2233e7954b31d",
    "ptbb/theory/lpt.py": "e811b70cf2e3f897835532de99b574709cb1344bd6ac9545461b6adf7bc86ebf",
    "ptbb/theory/lattice.py": "7f9fa878a77b550032d4c213e81bbeb5e9a2e1f1e42332f7b5e91b74a0594a30",
    "ptbb/theory/mg_growth.py": "e510516c905497bdcf8c418ecd5d318493772a88ea3ae7914e4a3237dbdfa010",
}
#: the files of SOURCE_SHA256 that were not the committed version at the copy (none since 2026-11-19: ptbb/smallscale/predict.py,
#: uncommitted at the copy of 2026-11-12, was copied again from commit 2472e67)
SOURCE_UNCOMMITTED = ()
#: the files re-copied on 2026-11-15 -> their sha256 in the copy of 2026-11-12 (or earlier) they replace: thrbias (the
#: training option smooth_deg of thr-v2.3; the prediction code unchanged), settings (the version "smallscale-v8"), lpt (an
#: alternative constructor for ptbackbone's velocity emulators; the constructor's tables unchanged)
SOURCE_RECOPIED_20261115 = {
    "ptbb/emu/thrbias.py": "dd720397953518e527f3dd5c0e1a98479c8069410e5edb7a9f1d9a70e0504fda",
    "ptbb/smallscale/settings.py": "c76f2efc936a53d3b866b29e13bdb15adbe71e68b4b812b31858ea953386a546",
    "ptbb/theory/lpt.py": "56f179088964c711850376d04cbadaec0032ad30334f51832654bd4f2db0cf77",
}
#: the files re-copied on 2026-11-19 at commit 2472e67 for the table emulator -> their sha256 in the copy they replace: thrbias
#: (anchor_at(source=), anchor_of, clear_anchors, the lock on the anchor cache; predict_bias unchanged), smallscale/predict
#: (XiHH(tables=) with the default "emulated", _anchor_source, backbone(source), tables_at; with given tables the numbers are
#: unchanged), smallscale/model (Tables.from_inputs) and, among the velocity files, velthr/model (Tables.from_inputs and
#: Tables.assemble, the shared assembly of load and from_inputs)
SOURCE_RECOPIED_20261119 = {
    "ptbb/emu/thrbias.py": "d06ce5ee6a844cb51325884123a19ece6bc84cc02da1756c58ca36d3f6799987",
    "ptbb/smallscale/predict.py": "ae4c05b60aae006bb5b733ad16b6189bb9f48d20b57e3c1160bf04c02b7f9b88",
    "ptbb/smallscale/model.py": "221db1d8c9aa0e7f93f000a411cc73064c69e43d2ebcdfff695e03ea5aff6217",
    "ptbb/velthr/model.py": "5b9442a604cd4ddfd6b38e09f220f70f5b437ba1daac8e897f8ab7078d0dd651",
}
#: the haloemu module each source file went into
SOURCE_MODULE = {
    "ptbb/emu/thrbias.py": "thrbias.py", "ptbb/emu/thrext.py": "thrext.py", "ptbb/thrfit.py": "thrfit.py",
    "ptbb/smallscale/predict.py": "smallscale_predict.py", "ptbb/smallscale/emulator.py": "smallscale_emulator.py",
    "ptbb/smallscale/model.py": "smallscale_model.py", "ptbb/smallscale/spline.py": "smallscale_spline.py",
    "ptbb/smallscale/pipeline.py": "smallscale_pipeline.py", "ptbb/smallscale/settings.py": "smallscale_settings.py",
    "ptbb/emu/core.py": "pieces.py", "ptbb/fit/core.py": "pieces.py", "ptbb/emu/final.py": "pieces.py", "ptbb/config.py": "pieces.py",
    "ptbb/emu/runtime.py": "runtime.py", "ptbb/theory/linear.py": "theory_linear.py", "ptbb/theory/lpt.py": "theory_lpt.py",
    "ptbb/theory/lattice.py": "theory_lattice.py", "ptbb/theory/mg_growth.py": "theory_mg_growth.py",
}
#: the trained files served (sha256 of the ptbackbone files; the copies are under haloemu/artifacts/<label>/<gravity>/z0.25/source/).
#: The LCDM bias file (thr-v2.1) and the LCDM small-scale file (smallscale-v8's emulator_LCDM.npz, a byte copy of v6's) are the
#: files of 2026-11-12; the fRn1 files are thr-v2.3 and smallscale-v8
TRAINED_SHA256 = {
    "reports/EMU_thr/final_emulator_LCDM.pkl": "d8a180eddeaac41f829179650b0f4229771e01cd2ce173715bed65a7def938ba",
    "reports/EMU_thr/final_emulator_fRn1.pkl": "e34de335e051c9b3dcd9626e166fba69a8552291090ce53d53b88a75e7b2b9a4",
    "<data_root>/smallscale/v8/emulator/emulator_LCDM.npz": "442ab4f259c7851f63e7ed038ad7b8c36d8b252be8be28e4eb4729aa8b77c57a",
    "<data_root>/smallscale/v8/emulator/emulator_fRn1_diff_plusF5.npz": "9ace7df2afb10a022e164815f235c6d73ac8c11ff64788fbb958e92b7650e464",
}
#: the fRn1 trained files of 2026-11-12 this release replaced (thr-v2.1, smallscale-v6)
TRAINED_SHA256_REPLACED_20261115 = {
    "reports/EMU_thr/final_emulator_fRn1.pkl": "8a181b15db084d20cd3d0f4ecaf93ab869765f0281c8e73e6d73a635438ed2d1",
    "<data_root>/smallscale/v6/emulator/emulator_fRn1_diff_plusF5.npz": "96cabfe237dcd71efd6555e105a38e11a4db6634f6e593f5ee1674e18a28a289",
}

#: the density-threshold velocity emulators (velthr v5; transplanted 2026-11-17 from ptbackbone 93997be, whose velthr files are
#: those of its last velthr commit ec88536): the six copied source files -> their sha256 (the modules :mod:`.velocity` builds on;
#: they import the copies above, whose sources are the modules the velocity emulators recorded, thrbias's training-only check of
#: 8af1891..93997be aside) and the haloemu module each went into. ptbb/velthr/model.py was copied again on 2026-11-19 at commit
#: 2472e67 (SOURCE_RECOPIED_20261119). ptbb/theory/fk_za.py is the copy of 93997be: ptbackbone has since added large_r_check to
#: it (sha256 866760a4...), which haloemu does not use (velocity.py has its own copy of that expression)
VELOCITY_PTBACKBONE_COMMIT = "93997be"
VELOCITY_SOURCE_SHA256 = {
    "ptbb/velthr/model.py": "999014c7e3dc63122e037f7672271bf539f001f73c3446f947fa6c6060043083",
    "ptbb/velthr/emulator.py": "df08155a7b8c1fbe5ed93d3933d0bc9a322faa0e0ef42fc6c0ca3788f6165a61",
    "ptbb/velthr/settings.py": "3759484150a53c401d78afc2ed4df2b4bc18507663cf676e123976280e18f28a",
    "ptbb/velthr/pipeline.py": "5c728e6877d019f7695c81f15c2105d474c326729785701de2b020299b14676e",
    "ptbb/theory/fk_velocity.py": "94ddb01e5dcd400c2707a74b886c9f259adbf96067572b827c754355f6a30672",
    "ptbb/theory/fk_za.py": "c98a94220c1ea5e994eecdc778ba09fd639488a50233716574a7b985219663c5",
    "ptbb/velthr/extrap.py": "443293c4e42e700f7d3a18823e3fb2dbd61614a26c2b5f3c1c6d29c2552de159",
    "ptbb/velthr/predict.py": "4a5b282e1f716f9a76b4d672834ea4245c183e6c867cf5571a307bf626c0679a",
}
#: the five files copied again on 2026-11-23 for the m10 emulator velthr-m10-v6-grid59 (USER 2026-11-23: "transplant the new
#: version of m10 emulators to haloemu; don't forget the mass-extrapolation part") -> their sha256 in the copy they replace.
#: From ptbackbone's branch velthr-m10-grid59-20261121 (not merged into master), commit VELOCITY_GRID59_PTBACKBONE_COMMIT, in the
#: worktree VELOCITY_GRID59_PTBACKBONE_WORKTREE: model (far_factor, fit_far_line), emulator (compose with the straight-line
#: correction), settings (far_line, velocity_grid, MOMENT_DEFAULTS_GRID59), extrap (compose_pairs with the correction), predict
#: (the density limit per moment, CHECKED, VALIDATED_GRID59, VelThr on the grid of the saved emulator's own settings). For the
#: emulators without the correction (c20, c02, the kept v5 m10) the composition is the same arithmetic as before
VELOCITY_GRID59_PTBACKBONE_COMMIT = "0f0c682"
#: the five files were first copied at 8d8b924 (the release of 2026-11-23); ptbb/velthr/predict.py changed once more the same day
#: (USER 2026-11-23: "set this new m10 emulator as the default one to predict m10": ptbackbone's VelThr("m10", gravity) loads
#: v6-grid59 with the straight-line correction by default, v5 by version="v5"; haloemu never calls VelThr.__init__, so no number
#: changed: the docstrings and the wording of CHECKED["m10"] did), and the five copies were written again at 0f0c682 (the four
#: other source files are unchanged; their headers name the commit)
VELOCITY_GRID59_FIRST_COPY = {"commit": "8d8b924", "ptbb/velthr/predict.py": "5fc844a8ca8cac4bdcace8fbf81129c85181a81c2176666d2ef2d5de8c5dc7e7"}
VELOCITY_GRID59_PTBACKBONE_BRANCH = "velthr-m10-grid59-20261121"
VELOCITY_GRID59_PTBACKBONE_WORKTREE = "<data>/scratch/ptbackbone-m10grid59-20261121"
#: the branch was merged into ptbackbone's master on 2026-11-24 (merge commit below; its tree equals the branch tip, which holds
#: 0f0c682), and the branch and its worktree were then deleted: the two names above are the record of where the copies came from
VELOCITY_GRID59_PTBACKBONE_MERGED = {"master": "78d5b29", "date": "2026-11-24"}
VELOCITY_SOURCE_RECOPIED_20261123 = {
    "ptbb/velthr/model.py": "c7f32e8618d7817dcead6b5f34af294ee56842201e6be130cd0dbf60609254ec",
    "ptbb/velthr/emulator.py": "580072edb8b0b2093399c3c19c199f953ac6d5d061d7cac0948b89baaf4c5497",
    "ptbb/velthr/settings.py": "f09646e0be09bd1486d128fde8073c62d8fa084276b32e15382de58fe9e3d459",
    "ptbb/velthr/extrap.py": "1b37ab1dc557c819acae44d93eeaa112fc915520ec856e4302943d45b218fa35",
    "ptbb/velthr/predict.py": "91d9bf94374c62b2285d79fde1f601b98702f94a1c9de9f31fa96de5de053e9a",
}
#: the three files copied again on 2026-11-25 from ptbackbone master, commit VELOCITY_REVIEW_PTBACKBONE_COMMIT, after the independent
#: review of velthr-m10-v6-grid59 of that day (ptbackbone reports/REVIEW_M10_GRID59_20261125.md; USER 2026-11-25: yes to the fixes,
#: yes to one correction for both gravities, the correction stays on) -> their sha256 in the copy of 2026-11-23 they replace:
#: predict (VelThr.exclusion: NaN inside the minimum pair separation of the requested cosmology, the keys inside_r_min and r_c;
#: EMULATOR_FILE per gravity; the record of the deleted check folder), extrap (carry: a pair with a sample beyond the trained edge
#: carries the large-scale correction of its edge pair; a non-finite density is refused), settings (a comment only). model,
#: emulator and pipeline did not change in ptbackbone: their copies are those of 2026-11-23 (commit 0f0c682, which master holds).
#: For the emulators without the correction on the 37 shells (c20, c02, the kept v5 m10) the arithmetic is unchanged
VELOCITY_REVIEW_PTBACKBONE_COMMIT = "49ffc07"
VELOCITY_REVIEW_PTBACKBONE_BRANCH = "master"
VELOCITY_SOURCE_RECOPIED_20261125 = {
    "ptbb/velthr/predict.py": "5def12105ad5dfdc25587ee619ec3a1a893b6a819b5f11f240ed933b622e182e",
    "ptbb/velthr/extrap.py": "3c2eeaf8044920cfc640b25606cd6a4d3e706a9bd324a031f17757fa6851a577",
    "ptbb/velthr/settings.py": "c70840bf65ab47cb9dfea31bcd5ac20464b76223d8dfeeee9cfd07a3e5f6a024",
}
#: the two files added on 2026-11-19 at commit 2472e67 for the mass extrapolation of the velocity moments (ptbackbone
#: reports/VEL_thr_MASSEXTRAP_20261118.md): extrap (compose_pairs, slope_carry, continue_levels, bias_of_levels, extrapolate, SERVED,
#: R_HOLD) and predict (VelThr.predict_levels with its validity record). The eight velocity files are then: six of 93997be (model
#: copied again at 2472e67) and these two. The two were first copied at 2472e67 (the form of 2026-11-18, never committed here) and
#: copied again on 2026-11-20 at 3bbb57f, the guarded form (reports/VEL_thr_MASSEXTRAP_GUARD_20261120.md: CLIP_B, R_HOLD per moment,
#: R_HOLD_TWO, clip_to_edge, the masks clipped / held, the limit -6.031): VELOCITY_SOURCE_FIRST_COPY_20261119 has the first copies' sha256
#: Copied again on 2026-11-23 at VELOCITY_GRID59_PTBACKBONE_COMMIT (the limit per moment: m10 to -7.38) and on 2026-11-25 at
#: VELOCITY_REVIEW_PTBACKBONE_COMMIT (the changes after the independent review); the guarded form of 2026-11-20 is
#: VELOCITY_EXTRAP_PTBACKBONE_COMMIT_20261120
VELOCITY_EXTRAP_PTBACKBONE_COMMIT = VELOCITY_REVIEW_PTBACKBONE_COMMIT
VELOCITY_EXTRAP_PTBACKBONE_COMMIT_20261120 = "3bbb57f"
VELOCITY_SOURCE_ADDED_20261119 = ("ptbb/velthr/extrap.py", "ptbb/velthr/predict.py")
VELOCITY_SOURCE_FIRST_COPY_20261119 = {
    "ptbb/velthr/extrap.py": "230dda426f6a9f9305c3f898391352b698b35327f6188009341ce0be8a246a4c",
    "ptbb/velthr/predict.py": "87df1197b1d2a9f569d66769ef50136700a975c739e58a30a1ef8c08a590ec25",
}
VELOCITY_SOURCE_MODULE = {
    "ptbb/velthr/model.py": "velthr_model.py", "ptbb/velthr/emulator.py": "velthr_emulator.py", "ptbb/velthr/settings.py": "velthr_settings.py",
    "ptbb/velthr/pipeline.py": "velthr_pipeline.py", "ptbb/theory/fk_velocity.py": "theory_fk_velocity.py", "ptbb/theory/fk_za.py": "theory_fk_za.py",
    "ptbb/velthr/extrap.py": "velthr_extrap.py", "ptbb/velthr/predict.py": "velthr_predict.py",
}
#: the trained velocity files served (sha256 of the ptbackbone files; the copies are under haloemu/artifacts/vel_nbar_pt_<moment>/
#: <gravity>/z0.25/source/); each records the bias file it was trained against (TRAINED_SHA256's thr-v2.1 LCDM / thr-v2.3 fRn1)
#: Since 2026-11-23 vel_nbar_pt_m10 serves the v6-grid59 files with the straight-line correction (emulator_<gravity>_line.npz);
#: the v5 m10 files are those of vel_nbar_pt_m10_mixed37 (kept for vel_massbin_c20). The v6-grid59 files WITHOUT the correction
#: (VELOCITY_TRAINED_M10_PLAIN_SHA256) are not stored: every trained array equals the stored file's, the settings differ in
#: far_line only (checked at the release; predict(far_line=False) reproduces them).
#: Since 2026-11-25 the fRn1 file served is emulator_fRn1_line_lcdm.npz: the same fRn1 emulator with the LCDM emulator's
#: coefficients of the large-scale correction (ptbackbone scripts/vel_m10_common_line.py; nothing retrained; USER 2026-11-25: one
#: correction for both gravities). The file served from 2026-11-23 to 2026-11-25, emulator_fRn1_line.npz with the coefficients
#: fitted to the fRn1 training set, is VELOCITY_TRAINED_M10_FRN1_OWN_LINE_SHA256 (kept in ptbackbone as the record, not stored here)
VELOCITY_TRAINED_SHA256 = {
    "<data_root>/velthr/m10/v6-grid59/emulator/emulator_LCDM_line.npz": "36d94c4a68c18e04a26db5a215aeaf9f8c2ff3efbf4770e0dcb5a49150c33ddb",
    "<data_root>/velthr/m10/v6-grid59/emulator/emulator_fRn1_line_lcdm.npz": "ca1625af51ede78fd106d089024de68f12ac39493c3f5a37036a0f74eceb741c",
    "<data_root>/velthr/m10/v5/emulator/emulator_LCDM.npz": "d5a2f11ac878405365219bdf52c1ee7af8ce516a62d2b121012e6257fc7626ce",
    "<data_root>/velthr/m10/v5/emulator/emulator_fRn1.npz": "300773506da1edc609ef3f659c11d7d6041cad219dc2dca9cd3bd7d15f75b7c5",
    "<data_root>/velthr/c20/v5/emulator/emulator_LCDM.npz": "f3581579f0a436e47ed567ed859e73b24c224b74fcd72c839c06f8017a7c8c67",
    "<data_root>/velthr/c20/v5/emulator/emulator_fRn1.npz": "db16f524876662a175b2a8548d656f6a41ce77035818a24e03c05802ad5a7f86",
    "<data_root>/velthr/c02/v5/emulator/emulator_LCDM.npz": "7150e10ea3febede3f4bafd62f882e56821062e9a1d7552e6000de2df8d618b7",
    "<data_root>/velthr/c02/v5/emulator/emulator_fRn1.npz": "deb883acb97b60fc0b66df405ae4deb47d74f45304f1debe6a951e16294bb081",
}
#: the file name of the served m10 emulator of each gravity inside <data_root>/velthr/m10/v6-grid59/emulator (ptbackbone's
#: ptbb.velthr.predict.EMULATOR_FILE)
VELOCITY_M10_SERVED_FILE = {"LCDM": "emulator_LCDM_line.npz", "fRn1": "emulator_fRn1_line_lcdm.npz"}
VELOCITY_TRAINED_M10_FRN1_OWN_LINE_SHA256 = {
    "<data_root>/velthr/m10/v6-grid59/emulator/emulator_fRn1_line.npz": "6b19c68eb23ae0872aaa1e73a5d216cc95298d854a77bc6d60bf3d67d8505b82",
}
VELOCITY_TRAINED_M10_PLAIN_SHA256 = {
    "<data_root>/velthr/m10/v6-grid59/emulator/emulator_LCDM.npz": "c07341784f49681e64317e76f3f679388d2a4c1d39573f67eb5bfe324a4bedda",
    "<data_root>/velthr/m10/v6-grid59/emulator/emulator_fRn1.npz": "ee9446d9d2043c90af4230da3af163cf4f417c657f41e26322eaf57f4baecea3",
}

#: the table emulator (tabemu; transplanted 2026-11-19 from ptbackbone master 2472e67): the four copied source files -> their
#: sha256 and the haloemu module each went into (exact without theory_inputs, _plain and save)
TABEMU_PTBACKBONE_COMMIT = "2472e67"
TABEMU_SOURCE_SHA256 = {
    "ptbb/tabemu/emulator.py": "8e85205ecc69d58ff53f8ae7e76ce41df4b498ae50615235e1d3413b2ce4e38a",
    "ptbb/tabemu/blocks.py": "969c20e4b5dfc9a2308c5520f74031e5c5e96cdcf5edbaa8b76c8b7a3ca18140",
    "ptbb/tabemu/api.py": "a7aa591c9f2f614ce8bd1feb4338d1b09708cb3c7b0937a012718a14bfee98fb",
    "ptbb/tabemu/exact.py": "646dbcadf67d4791556fc05bf9f19c30fd7625a0e0d055d2293b02203d8bb1de",
}
TABEMU_SOURCE_MODULE = {
    "ptbb/tabemu/emulator.py": "tabemu_emulator.py", "ptbb/tabemu/blocks.py": "tabemu_blocks.py", "ptbb/tabemu/api.py": "tabemu_api.py",
    "ptbb/tabemu/exact.py": "tabemu_exact.py",
}
#: the two table emulator files served (sha256 of the ptbackbone files; their bytes are inside haloemu/artifacts/tabemu_pt/
#: <gravity>/z0.25/emulator.pkl). The fRn1 file carries a copy of the LCDM emulator and records the LCDM file's sha256
TABEMU_TRAINED_SHA256 = {
    "<data_root>/tabemu/emulator/tabemu_LCDM.npz": "711506ae65d868643783ed9a6fa77f6cc26d15f57f7ceb1ad606b31e9186a83a",
    "<data_root>/tabemu/emulator/tabemu_fRn1.npz": "160dbc819df809dd786173e255c59171c09e8a6bca14561067bd83f4809d09d4",
}


#: the second-moment emulators on the 59 grid59 shells (2026-11-27; ptbackbone master 6a0f446): the emulators of
#: ln[(m20 +- m02) / b^2] ("msum", "mdif", v3-grid59), served by vel_nbar_pt_msum_mdif (the trained files, held once) and read by
#: vel_nbar_pt_c20 and vel_nbar_pt_c02. The one copied source file (the call path, class MsumMdif) and the haloemu module it went
#: into; the trained files and their records (the .npz stored inside the emulator.pkl of vel_nbar_pt_msum_mdif/<gravity>, no
#: second copy; the summaries and tables in its source/ folder). The fRn1 file needs the LCDM file (the LCDM part of the f(R)
#: prediction): the fRn1 entry reads it from the LCDM entry
MSUM_MDIF_PTBACKBONE_COMMIT = "6a0f446"
MSUM_MDIF_SOURCE_SHA256 = {
    "scripts/vel_msum_mdif_predict.py": "6794cda34bf3e2514f811ad8a620eb70eb4b891fe06a3173ed38c4ebd1a016dc",
}
MSUM_MDIF_SOURCE_MODULE = {"scripts/vel_msum_mdif_predict.py": "velthr_msum_mdif.py"}
MSUM_MDIF_TRAINED_SHA256 = {
    "<data_root>/velthr/msum_mdif/v3-grid59/emulator.npz": "a4001142c64dea6bceb7ba480a5a3c09b3755e14788c33e2f6b443e094e341ea",
    "<data_root>/velthr/msum_mdif/v3-grid59/emulator_fRn1.npz": "cb27728a245ef18acae3f9b314a4c6c28b4a9fb26e46464d2e8f64e0a23bed14",
    "<data_root>/velthr/msum_mdif/v3-grid59/summary.json": "56d1f7ce1388b7017739f72e6132a2ecef4e76df6c3e13ff370ace8a5ff8755a",
    "<data_root>/velthr/msum_mdif/v3-grid59/summary_fRn1.json": "0e9c7ce1158a6cc0fa15d4093a3cee122d82e8a26b22c4d1eee9946ad036cac8",
    "<data_root>/velthr/msum_mdif/v3-grid59/tables.txt": "85e34cd715699d86f59e716254302c8b3392f9ffbf8467ac9f1ec420a9ebdaf6",
    "<data_root>/velthr/msum_mdif/v3-grid59/tables_fRn1.txt": "d2b63864ea2370b19b3c5b1a4c9f4a3f0b60909fe5d9c06c36f58962f49c90b9",
}
MSUM_MDIF_TRAINED_FILE = {"LCDM": "emulator.npz", "fRn1": "emulator_fRn1.npz"}

#: the third-moment emulators on the 59 grid59 shells: the emulators of ln(-m30 / bbar^3) and ln(-m12 / bbar^3), served by
#: vel_nbar_pt_m30_m12 (the trained files, held once) and read by vel_nbar_pt_m30, _m12, _c30, _c12. The two copied source files (class
#: M3; class M3Levels, the continuation) and the haloemu modules they went into (they import compose, _cont, _at_x and the constants
#: of the second-moment copy velthr_msum_mdif.py); the trained files and their records, stored as for the second moments (the .npz
#: inside the emulator.pkl, no second copy).
#: SERVED since 2026-11-28 (USER: "also update the third-moment files served by haloemu"): the files v2-grid59, retrained on
#: halocat's release vel59-raw-ratio-v3 (the fiducial ratio to the power w(r): uncorrected inside 5 Mpc/h, full ratio beyond 20,
#: faded in between; USER on that correction: "good, adopt this version of correction"), ptbackbone branch velthr-m4-20261128 at
#: M3_PTBACKBONE_COMMIT; the two source files copied again at that commit (they gained the table of file generations and the
#: argument `version` of the constructors; compose3, M3.predict and M3Levels.predict_levels are unchanged).
#: The first release of the same day (files v1-grid59, trained on vel59-raw-ratio-v1: the full ratio at every separation; ptbackbone
#: branch velthr-m3-20261128 at 750e4a3) is kept in M3_FIRST_RELEASE as the record; its files are in git history only (halobias
#: commits ce4e6acc and 58c24152) and in ptbackbone's data folder.
M3_TRAINED_VERSION = "v2-grid59"
M3_TRAINING_RELEASE = "vel59-raw-ratio-v3"
M3_PTBACKBONE_COMMIT = "9430c94"
M3_PTBACKBONE_BRANCH = "velthr-m4-20261128"
M3_SOURCE_SHA256 = {
    "scripts/vel_m3_predict.py": "fcfd27ac59dae0ee55df89e3d7804794b3ce31fa29216682281eee79b77146fc",
    "scripts/vel_m3_levels.py": "3ea8843f1bc54e931f1a0e2d11eb68b4131a80f6745f233c8fe278be667aedf6",
}
M3_SOURCE_MODULE = {"scripts/vel_m3_predict.py": "velthr_m3.py", "scripts/vel_m3_levels.py": "velthr_m3_levels.py"}
M3_TRAINED_SHA256 = {
    "<data_root>/velthr/m3/v2-grid59/emulator.npz": "8f9d1ae777d2df9c667aed9f87138d21a1135651af20715335a2ca3d21c0cddc",
    "<data_root>/velthr/m3/v2-grid59/emulator_fRn1.npz": "ca58ea168226885489deec224da7429d12d9550239e8c9924816517d803738d0",
    "<data_root>/velthr/m3/v2-grid59/summary.json": "c80c3c0e35256db95d1ff7030b518c814b780ad8e1938ed713005fd32c1ab47a",
    "<data_root>/velthr/m3/v2-grid59/summary_fRn1.json": "6fe045da4fcce42cf78c6273a96bc04a7d0cbdd1dc33207b67ab2573878bd056",
    "<data_root>/velthr/m3/v2-grid59/tables.txt": "b9d5931959af2553dd2109546c161e891945196e8bbf1953e0dfcb8e0b1608fd",
    "<data_root>/velthr/m3/v2-grid59/tables_fRn1.txt": "75ed26aff516d5e7daedd7e6e9321a02863d10c54999e66810201f17f8b99390",
    "<data_root>/velthr/m3/v2-grid59/tables_loo.txt": "6b58616faf97998b451a4571eca6021f9b0e27b37ea1dbcf4197b06be07fefed",
    "<data_root>/velthr/m3/v2-grid59/tables_to21.txt": "4d6b87a280475ab350d8fa122426ed60e92a1f9631c4f70d4de7a42372c6c2d6",
    "<data_root>/velthr/m3/v2-grid59/tables_fRn1_loo.txt": "506d423716510a6e9de6809cc566f3317106fe7541b5a91f7ec38f8873c8c680",
    "<data_root>/velthr/m3/v2-grid59/massextrap_test_LCDM.txt": "b8a92d1901798eea893bd4980c6a24e783d8501e56f63349638bb6e9cca01ae8",
    "<data_root>/velthr/m3/v2-grid59/massextrap_test_fRn1.txt": "498be3c198eb74e1da116bb308a81571ba557681027b131780020827afb470ce",
}
M3_FIRST_RELEASE = {
    "trained_version": "v1-grid59", "training_release": "vel59-raw-ratio-v1", "ptbackbone_commit": "750e4a3", "ptbackbone_branch": "velthr-m3-20261128",
    "source_sha256": {"scripts/vel_m3_predict.py": "c1ff1fbe55f3abe308f2f121ab86f7e45f44110e43ed5bea9ac2ccee2894febf",
                      "scripts/vel_m3_levels.py": "38bc24193942096704e3464bf7e02d0211a276e07dc82fe7311a8da2c0a3e760"},
    "trained_sha256": {"<data_root>/velthr/m3/v1-grid59/emulator.npz": "d97f0f287d0041a1b26527f8b4dcab42e24cdf35e930645692e6186dd1bc722a",
                       "<data_root>/velthr/m3/v1-grid59/emulator_fRn1.npz": "dda18c8891dfcfb148beedbfd22aa1f4ad85d4de63d3f6c4140dfd5b7a9bb78b"},
    "record": "analysis/pt_velocity_third_grid59_release_20261128_v1", "halobias_commits": ["ce4e6acc", "58c24152"]}
M3_TRAINED_FILE = {"LCDM": "emulator.npz", "fRn1": "emulator_fRn1.npz"}

#: the fourth-moment emulators on the 59 grid59 shells (2026-11-28; USER "haloemu first, then the paper"): ptbackbone's emulators of
#: ln(m40 / bbar^4), ln(m22 / bbar^4), ln(m04 / bbar^4) on fixed shells (files v2-grid59, trained on halocat's vel59-raw-ratio-v3),
#: served by vel_nbar_pt_m40_m22_m04 (the trained files, held once) and read by vel_nbar_pt_m40, _m22, _m04, _c40, _c22, _c04. The
#: two copied source files (classes M4, M4fR; class M4Levels, the continuation) and the haloemu modules they went into (they import
#: fill from the third-moment copy velthr_m3_levels.py and _cont, _at_x, r_infall_all and the constants from velthr_msum_mdif.py);
#: the trained files and their records, stored as for the lower moments (the .npz inside the emulator.pkl, no second copy)
M4_TRAINED_VERSION = "v2-grid59"
M4_TRAINING_RELEASE = "vel59-raw-ratio-v3"
M4_PTBACKBONE_COMMIT = "44238db"   # 2026-11-29: the edge rule of the continuation (8eead20 before)
M4_PTBACKBONE_BRANCH = "master"
M4_SOURCE_SHA256 = {
    "scripts/vel_m4_predict.py": "05cf81f115b384f74c8c370f420e52497039edc95d2ec4490e52d79f9f77d9bf",
    "scripts/vel_m4_levels.py": "9a9156f43e0d392cc31831a5908d5f06e2dd0b91a0f72534fabc65dbd23ee6ba",
}
M4_SOURCE_MODULE = {"scripts/vel_m4_predict.py": "velthr_m4.py", "scripts/vel_m4_levels.py": "velthr_m4_levels.py"}
#: the copies import the function fill from the third-moment copy velthr_m3_levels.py (made at ptbackbone 9430c94). ptbackbone's
#: file changed since in its description and in the default files of M3Levels only: the file at 44238db and the text of fill, the
#: same in both
M4_FILL_SOURCE_SHA256 = {"scripts/vel_m3_levels.py": "68f70351606b2c2cb8f64ae2a45c154152549ca83339ab4d68244f95d2ba3973"}
M4_FILL_FUNCTION_SHA256 = "970c1d9b17860fde4181a57650cde40e8633ea1c8d4941f3ca80d7628ae75c99"
M4_TRAINED_SHA256 = {
    "<data_root>/velthr/m4/v2-grid59/emulator.npz": "070990551564745101259dcb80a301e44a83bad46365b9e4e103be8b14e702fd",
    "<data_root>/velthr/m4/v2-grid59/emulator_fRn1.npz": "9dfa84b10f19302a78683525e141826fc890663537cfc1309726ebd9c292046c",
    "<data_root>/velthr/m4/v2-grid59/summary.json": "01a48ee8bfabd66f84590e391af89e61664023b5849894f5a339f0e66022a988",
    "<data_root>/velthr/m4/v2-grid59/summary_fRn1.json": "e45fc0c55f58e534ef94a6a3ac24da87e4b8ea18c4f98ff4e1c02b09dd4ebee4",
    "<data_root>/velthr/m4/v2-grid59/tables.txt": "9d422ba9ca44cb5c0f1f093e4bf4be59388bd1d3439bd0d85f5869630a12e4a4",
    "<data_root>/velthr/m4/v2-grid59/tables_loo.txt": "2a62aa0557575984c3b12bbf20979cbc0c551a8587d22c558ff09903439b7520",
    "<data_root>/velthr/m4/v2-grid59/tables_fRn1.txt": "042263ac704c1608c0de7927118026753a6a3524dca2de1bab2c95e52be471a3",
    "<data_root>/velthr/m4/v2-grid59/tables_fRn1_loo.txt": "77f991055daa7b1f78f7bee17a442da69890d9bd92721e99af645bbbbc7effe2",
    "<data_root>/velthr/m4/v2-grid59/massextrap_test_LCDM_rinf.txt": "dab2b707e999f7258d1c5f68add1ad8b80ff8f4fd2a461ba4061a604d3d2664e",
    "<data_root>/velthr/m4/v2-grid59/massextrap_test_fRn1_rinf.txt": "44cd1202c53172378e034c9cef3c6d34b11eb50bf129e7476d3cc808d7038d80",
}
M4_TRAINED_FILE = {"LCDM": "emulator.npz", "fRn1": "emulator_fRn1.npz"}

__all__ = ["BNbarPTEmulator", "XiHHNbarPTEmulator", "runtime_threshold_tables", "clear_threshold_cache", "EXTRAP_RULE", "EXTRAPOLATION",
           "ACCURACY", "VERSIONS", "LGN_EXTRAP_MIN", "LGN_EXTRAP_VALIDATED", "R_EXTRAP_VALIDATED", "PTBACKBONE_ROOT",
           "PTBACKBONE_DATA_ROOT", "PTBACKBONE_COMMIT", "PTBACKBONE_TAGS", "VERSION_COMMITS", "PREVIOUS_RELEASE", "SOURCE_SHA256",
           "SOURCE_UNCOMMITTED", "SOURCE_RECOPIED_20261115", "SOURCE_MODULE", "TRAINED_SHA256", "TRAINED_SHA256_REPLACED_20261115",
           "VELOCITY_PTBACKBONE_COMMIT", "VELOCITY_SOURCE_SHA256", "VELOCITY_SOURCE_MODULE", "VELOCITY_TRAINED_SHA256",
           "PTTableEmulator", "clear_tabemu_cache", "SOURCE_RECOPIED_20261119", "TABEMU_PTBACKBONE_COMMIT", "TABEMU_SOURCE_SHA256",
           "TABEMU_SOURCE_MODULE", "TABEMU_TRAINED_SHA256", "VELOCITY_EXTRAP_PTBACKBONE_COMMIT", "VELOCITY_SOURCE_ADDED_20261119",
           "VELOCITY_SOURCE_FIRST_COPY_20261119", "VELOCITY_GRID59_PTBACKBONE_COMMIT", "VELOCITY_GRID59_PTBACKBONE_BRANCH",
           "VELOCITY_GRID59_PTBACKBONE_WORKTREE", "VELOCITY_GRID59_PTBACKBONE_MERGED", "VELOCITY_SOURCE_RECOPIED_20261123", "VELOCITY_EXTRAP_PTBACKBONE_COMMIT_20261120",
           "VELOCITY_TRAINED_M10_PLAIN_SHA256", "VELOCITY_GRID59_FIRST_COPY", "VELOCITY_REVIEW_PTBACKBONE_COMMIT",
           "VELOCITY_REVIEW_PTBACKBONE_BRANCH", "VELOCITY_SOURCE_RECOPIED_20261125", "VELOCITY_M10_SERVED_FILE",
           "VELOCITY_TRAINED_M10_FRN1_OWN_LINE_SHA256", "MSUM_MDIF_PTBACKBONE_COMMIT", "MSUM_MDIF_SOURCE_SHA256",
           "MSUM_MDIF_SOURCE_MODULE", "MSUM_MDIF_TRAINED_SHA256", "MSUM_MDIF_TRAINED_FILE", "M3_PTBACKBONE_COMMIT", "M3_PTBACKBONE_BRANCH",
           "M3_SOURCE_SHA256", "M3_SOURCE_MODULE", "M3_TRAINED_SHA256", "M3_TRAINED_FILE", "M3_TRAINED_VERSION", "M3_TRAINING_RELEASE",
           "M3_FIRST_RELEASE", "M4_TRAINED_VERSION", "M4_TRAINING_RELEASE", "M4_PTBACKBONE_COMMIT", "M4_PTBACKBONE_BRANCH",
           "M4_SOURCE_SHA256", "M4_SOURCE_MODULE", "M4_FILL_SOURCE_SHA256", "M4_FILL_FUNCTION_SHA256", "M4_TRAINED_SHA256", "M4_TRAINED_FILE"]
