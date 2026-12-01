# Copied from ptbackbone ptbb/velthr/settings.py (branch master, commit 49ffc07, sha256 3759484150a53c401d78afc2ed4df2b4bc18507663cf676e123976280e18f28a) for haloemu's pt threshold velocity emulators
# (haloemu/properties/pt_backbone/velthr_settings.py; the changes that followed the independent review of the m10 emulator velthr-m10-v6-grid59, 2026-11-25). Nothing was edited (the file has no ptbb import). Origin: ptbackbone.
# The copy it replaces was of commit 0f0c682 (the transplant of 2026-11-23).
# Settings.to_dict asks git for the state of ptbackbone's repository; haloemu never calls it (the settings recorded in each trained
# file are read with Settings.from_dict).
"""Every choice of the velocity fits in one frozen record, written into each output (the analogue of ptbb.smallscale.settings)."""
from __future__ import annotations

import dataclasses
import hashlib
import os
import subprocess
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    moment: str = "m10"
    fit_backbone: tuple = (43.0, 130.0)       # the nuisance fit: bins inside this range (15 bins of mixed37, 43.2-125.3; grid59 15 bins,
                                              # 44.6-126.1), where the backbone
                                              # is the product (from the hand-over outwards). v1 (2026-11-13): v0 fitted 30-130, which the
                                              # precise 30-52 bins dominate; 43-130 takes the fiducial's 52-130 residual from 1.26 to 0.47 %
                                              # (median over pairs; models 2 / 17 / 32 / 54: 0.58 / 1.80 / 2.03 / 2.30 -> 0.52 / 1.59 / 1.96 /
                                              # 2.57 %); a bias-linear third nuisance (eps1 (b - 1)) gained nothing consistent
    window: tuple = (15.99, 40.0)             # blend lin -> PT (w 0 -> 1). r_a by the rule of the plan on the 68 training cosmologies'
                                              # cells (scripts/vel_backbone_fit.py: the 12-16 bin passes 98.4 %, 18.7 and above 100 %);
                                              # r_b = min(r_a 10/3, taper[0]) = 40 (10/3 gives 53, past the hand-over: changed
                                              # 2026-11-13 before any D fit; the LCDM-fiducial preview was 11.98-39.94)
    window_rule: tuple = (0.3, 0.99)          # PT within this fraction of the data and of the data's sign in at least this share of cells
    r_max: float = 52.0                       # fit bins: centres below r_max (19 bins; the curve is valid on [0.5, 54.18]); m10 v5 85 (25
                                              # mixed37 bins to 87.0; grid59 46 bins to 82.6)
    r_nodes: float = 2.1186                   # one value per bin below this edge (5 bins), cubic B-splines in ln r above; a bin edge (the
                                              # uncorrected bins of mixed37); grid59 2.2334 (13 bins: halocat corrects from 2 h^-1 Mpc, the
                                              # first corrected cell is 2.23-2.51, so the node bins are again exactly the uncorrected ones)
    dlnr_cubic: float = 0.35                  # spacing of the cubic's intervals (10 intervals, 17 parameters for 19 centres; m10 v5 0.25:
                                              # 15 intervals, 22 parameters for 25 centres; grid59 15 intervals, 30 for 46)
    taper: tuple = (40.0, 50.0)               # hand-over: the small-scale curve below taper[0], M_PT above taper[1], C^2 step in r
    reml_a: tuple = (-4.0, 6.0, 0.25)         # log10 lambda = a + b t (t = 0 ... 1 along the parameters); grids (lo, hi, step)
    reml_b: tuple = (0.0, 12.0, 0.25)         # b >= 0: the smoothing never decreases with r
    paired_scale: bool = True                 # the scale phi of the paired error, solved per cosmology from the fits' chi2
    phi_classes: tuple = (7, 14, 21)          # v2 (statistics review 2026-11-14, finding 1): one phi per class of pairs by the SPARSER
                                              # level (levels 0-6 / 7-13 / 14-20 / 21-27); one phi per cosmology (v1, ()) left the dense
                                              # pairs under-covered (pooled chi2/(n - edf) 1.37) and the sparse over-covered (0.40)
    chi2_target: str = "median"               # v2: the median over a class of chi2 / median(chi2_nu), nu = n - edf (v1 "mean": chi2 / nu
                                              # with median 1, which at nu ~ 3.6 inflates the variance by ~20 %)
    template_shrink: str = "ledoit-wolf"      # v2: the correlation templates rho_p, rho_raw shrunk to the identity per pair with the
                                              # Ledoit-Wolf intensity of their 95-box samples on the bins used (fit bins: rho_p median 0.33,
                                              # rho_raw 0.08); v1 "none" (rho_raw condition numbers up to 6e4)
    own_pair_noise: bool = True               # the diagonal pair-noise term D_s of ptbb.velthr.noise (2026-11-13: phi 18 without it, model 2)
    quad_points: int = 41                     # points per bin of the r^2-weighted bin average
    seed_release: str = "v2-velslope"         # halocat's velocity seed correction (m10: the fixed ratio from 2 h^-1 Mpc)
    bias: str = "thr-v2.1"                    # b1E, alpha0 of the backbone: the released threshold bias emulator at theta
    fr_route: str = "F1ir"                    # fRn1 velocity tables: the linear-order f(k) correction (user 2026-11-13: "F1"); v2 "F1ir":
                                              # its r xibar increment IR-damped (physics review 2026-11-14); "F0" without it
    plateau: str = "level"                    # c20 / c02: the plateau basis over the 28 levels (ptbb.velthr.backbone.plateau_basis)
    counterterm: str = "shared"               # c20 / c02: one a_s0 ("shared", c20 v1), one per level ("level_s0", c20 v2-v3) or "structured"
                                              # (v4 candidate, review 2026-11-14 B3): a_s0,ij = a0 + a1 (b1L_i + b1L_j) / 2 - c Z_ij / u^2, the
                                              # loop zero-lag's K (1 + xi_ZA) made explicit; a_s2 shared
    lin_plateau: bool = True                  # c20: the plateaus inside M_lin (v1-v3); False (v4, review B2): M_lin without them, so the
                                              # emulated plateaus' error does not reach 10-40 h^-1 Mpc
    c20_bessel: bool = False                  # c20: per-box Bessel factor n^2 / (n^2 - n - n_BB) on halocat's per-box ML variance, training and
                                              # fiducials alike (v4, review B7: the box mean was 14-25 % low in the first bins)
    noise_model: str = "calibrated"           # "calibrated" (v1-v3: D_p from F5's paired scatter scaled by phi from the fits' chi2) or
                                              # "empirical" (v4, review A1 / B5: the non-shared error pooled over the training models' own paired
                                              # residuals, transferred by g, its correlation from the same residuals; plus the scaled offset's
                                              # slope error s_jk |D| as a rank-1 term; no phi)
    min_boxes: int = 5                        # training cells: halocat's strict five-box mean (5) or also four-box means where it is NaN
                                              # (4; only the uncorrected r < 2.12 cells; ptbb.velthr.data.training)
    emu_basis: str = "complete"               # D emulator basis: "complete" (cosmologies measuring every kept cell; the floor emu_floor),
                                              # "imputed" (v3, ImputedWeightEmulator; cells measured by >= emu_min_models) or "hybrid" (v4,
                                              # review A2 / B6: the complete basis on the cells above the emu_floor share's floor, each cell
                                              # below it a GP of its own on the cosmologies measuring it if >= emu_min_models do, NaN and
                                              # flagged otherwise; ptbb.velthr.emulator.HybridEmulator)
    emu_floor: float = 0.95                   # "complete": the per-pair support floor's share of the cosmologies (scripts/vel_emulate.py --floor)
    emu_min_models: int = 3                   # "imputed" / "hybrid": a cell below the floor is emulated if at least this many training
                                              # cosmologies (fRn1: twin pairs) measure it (v4: 3, fixed before any v4 result)
    emu_k_impute: int = 10                    # "imputed": the rank of the weighted completion
    m10_stage1: tuple = ("v2", "v2/variants/F1za")   # c20 / c02: m10's stage-1 runs (under velthr/m10/) whose (eps, alpha10) enter
                                              # the m10_PT^2 of c20, per gravity (LCDM, fRn1); the fRn1 one must share fr_route
    alpha10_basis: str = "shared"             # m10's counterterm over the 28 levels (ptbb.velthr.model.level_basis): "shared" one alpha10
                                              # (v1-v4), "level" one per level, "polyD" Legendre polynomials of degree D in lg n; a pair takes
                                              # (alpha10_i + alpha10_j) / 2 (v5, physics review of v4 P-1: one alpha10 left the sparsest autos'
                                              # m10 1-5 % low at 46-73; per level the fiducial's own fit chi2/n 2.05 -> 0.54)
    ref_nuisance: str = "fitted"              # the M_PT inside the reference window: with the backbone nuisance ("fitted", v1-v4) or with
                                              # the nuisance set to zero ("zero", v5 m10, physics review of v4 P-10: the emulated nuisance
                                              # then cannot reach 16-40 h^-1 Mpc; the reference is a fixed function of theta and the bias)
    c20_estimator: str = "box"                # c20 target on the uncorrected cells (r < 2.12): halocat's box mean ("box", v1-v4) or the boxes'
                                              # pairs pooled ("pooled", v5, physics review of v4 P-9: ptbb.velthr.data.pooled_c20);
                                              # c02 the same (amendment C-A1 of reports/VEL_thr_C02_PLAN.md: ptbb.velthr.data.pooled_c02)
    box_split: str = ""                       # the split-phase test (v5, statistics review of v4 S-1): "0,1,2|3,4" trains on boxes 1-3, each
                                              # corrected with the fiducial's boxes 1-3 (ptbb.velthr.data.training_split; m10 only), and leaves
                                              # boxes 4-5 for scripts/vel_split_phase_score.py; "" = the five boxes (production)
    fr_plateau_total: bool = False            # c20 fRn1 (v5, physics review of v4 P-3): the difference emulator of the plateaus emulates the
                                              # total asymptote's difference, p + lin20(r_inf) / 2 of each twin, instead of the plateaus'
                                              # (the f(R) linear zero-lag overstates the dispersion and the plateaus cancel 3-8 % of S; their
                                              # difference was emulated to 0.2-0.35 % of S, the F5 / F6 c20 offsets at 62-150)
    c02_nuisance: str = "own"                 # c02 (2026-11-16, reports/VEL_thr_C02_PLAN.md rule C1): "own" (a_s0, a_s2 and the plateaus
                                              # fitted to c02), "ct_c20" (a_s0, a_s2 from c20's stage 1, the plateaus fitted) or "all_c20"
                                              # (the whole nuisance from c20's stage 1, nothing fitted)
    c20_stage1: tuple = ("v5", "v5")          # c02: c20's stage-1 runs (under velthr/c20/) per gravity (LCDM, fRn1), the source of the
                                              # shared blocks and of the leading m10 entries of c02's nuisance vector
    far_line: tuple = ()                      # m10 (2026-11-23, USER "add the straight-line correction to the m10 emulator"): () none, or
                                              # (r0, c0, c1, c2): above r0 the M_PT of the hand-over is divided by 1 - s (r - r0) / 100,
                                              # s = c0 + c1 (lg n + 4) + c2 (lg n + 4)^2 of the pair's sparser level (ptbb.velthr.model.
                                              # far_factor); the coefficients are fitted at stage 3 to the training cosmologies' mean residual
                                              # of the own-fit backbone (model.fit_far_line; scripts/vel_emulate.py --far-line auto).
                                              # Since 2026-11-25 the served fRn1 emulator carries the LCDM coefficients (one correction
                                              # for both gravities; scripts/vel_m10_common_line.py, predict.EMULATOR_FILE). The
                                              # reference M_ref, the D fits and the nuisance are untouched: a composition-only setting
    velocity_grid: str = "mixed37"            # halocat's velocity data (ptbb.velthr.data.grid): "mixed37" (v1-v5, release v2-velslope) or
                                              # "grid59" (2026-11-21, release vel59-ratio-v1; m10 only: MOMENT_DEFAULTS_GRID59)
    version: str = "velthr-m10-v2"

    def __post_init__(self):
        # c02 is a raw moment about zero: no Bessel factor; data.py applies c20_bessel to c20 only, so it would be a silent no-op on c02
        # while the record claims it (review of c02 M-2, 2026-11-16)
        if self.moment == "c02" and self.c20_bessel:
            raise ValueError("c20_bessel has no meaning for c02 (a raw moment about zero)")

    @classmethod
    def for_moment(cls, moment: str, grid: str = "mixed37") -> "Settings":
        """The current settings of a moment's emulator (MOMENT_DEFAULTS; Settings() itself is m10 v2, the defaults of old records);
        grid "grid59": MOMENT_DEFAULTS_GRID59 (m10 v5's method on halocat's grid59 data)."""
        if grid == "grid59":
            return cls(**MOMENT_DEFAULTS_GRID59[moment])
        assert grid == "mixed37", grid
        return cls(**MOMENT_DEFAULTS[moment])

    @classmethod
    def from_dict(cls, d: dict) -> "Settings":
        """The settings recorded by to_dict (lists back to tuples; provenance keys and fields of later versions ignored, fields a record
        lacks take their v1 values: the per-cosmology phi, the mean target, no shrinkage, route F1)."""
        v1 = {"phi_classes": (), "chi2_target": "mean", "template_shrink": "none", "fr_route": "F1"}
        kw = {}
        for f in dataclasses.fields(cls):
            if f.name in d:
                kw[f.name] = tuple(d[f.name]) if isinstance(d[f.name], list) else d[f.name]
            elif f.name in v1:
                kw[f.name] = v1[f.name]
        return cls(**kw)

    def to_dict(self) -> dict:
        """The settings, the git state and the sha256 of every LOADED module of the ptbb package and of the running script (code
        review 2026-11-14 B12: v1-v3 hashed ptbb/velthr and a few theory modules only, and filtered the dirty list). git_dirty: every
        modified tracked file under ptbb/ and scripts/ and every untracked file under ptbb/ (unfiltered); the running script if
        untracked."""
        d = dataclasses.asdict(self)
        d.update(git_state())
        repo = REPO
        files = sorted({os.path.abspath(m.__file__) for m in list(sys.modules.values())
                        if getattr(m, "__file__", None) and os.path.abspath(m.__file__).startswith(os.path.join(repo, "ptbb") + os.sep)})
        files += [os.path.join(repo, "ptbb", "velthr", q) for q in ("settings.py",) if os.path.join(repo, "ptbb", "velthr", q) not in files]
        main = getattr(sys.modules.get("__main__"), "__file__", None)
        if main and os.path.exists(main):
            files.append(os.path.abspath(main))
        d["module_sha256"] = {os.path.relpath(f, repo): hashlib.sha256(open(f, "rb").read()).hexdigest()[:16] for f in files}
        return d


REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def git_state() -> dict:
    """{git_hash, git_dirty}: see Settings.to_dict."""
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=REPO).stdout.strip()
        tracked = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "ptbb", "scripts"], capture_output=True,
                                 text=True, cwd=REPO).stdout
        untracked = subprocess.run(["git", "status", "--porcelain", "--", "ptbb"], capture_output=True, text=True, cwd=REPO).stdout
        dirty = [x for x in tracked.split("\n") if x.strip()] + [x for x in untracked.split("\n") if x.startswith("??")]
        main = getattr(sys.modules.get("__main__"), "__file__", None)
        if main and os.path.exists(main):
            rel = os.path.relpath(os.path.abspath(main), REPO)
            if not rel.startswith(".."):
                st = subprocess.run(["git", "status", "--porcelain", "--", rel], capture_output=True, text=True, cwd=REPO).stdout
                dirty += [x for x in st.split("\n") if x.startswith("??")]
        return {"git_hash": h, "git_dirty": sorted(set(dirty))}
    except OSError:
        return {"git_hash": None, "git_dirty": None}


def _git_ok(g: dict) -> bool:
    """A usable git state: a 40-character hash and a list of dirty files (review of v4, 2026-11-15, MI-5: None or "" passed as clean)."""
    return isinstance(g.get("git_hash"), str) and len(g["git_hash"]) == 40 and isinstance(g.get("git_dirty"), list)


def require_clean(allow_dirty: bool = False, what: str = "a production run") -> dict:
    """The git state; raises if the tree is dirty (code review 2026-11-14 B12: every v3 output ran on uncommitted code) unless
    allow_dirty (pilots, checks)."""
    g = git_state()
    if not _git_ok(g) and not allow_dirty:
        raise SystemExit(f"{what}: the git state could not be read ({g}); fix git, or --allow-dirty for a pilot")
    if g["git_dirty"] and not allow_dirty:
        raise SystemExit(f"{what} on a dirty tree ({len(g['git_dirty'])} files: {g['git_dirty'][:5]} ...): commit first, or --allow-dirty "
                         f"for a pilot")
    return g


V3 = {"min_boxes": 4, "emu_basis": "imputed"}   # v3 (2026-11-14, USER: the 4-box means; the emulator covering the data's full r range,
                                                # r_min = 0.5 h^-1 Mpc included): the cells v2's support floor left unemulated (643 of 7714
                                                # fit cells; their D continued flat, 0.34 S off the LCDM fiducial in c20) emulated through
                                                # the imputed basis (feasibility on c20 v2: 3.4 sigma_95 there, as the emulated cells
                                                # beside them; 57 cells measured by < 3 models stay continued)
V4 = {"min_boxes": 4, "emu_basis": "hybrid", "emu_min_models": 3, "noise_model": "empirical", "paired_scale": False}
# v4 (2026-11-14, USER "then do the fixes" after the review of c20 and v3, reports/VEL_thr_REVIEW_C20V3_20261114.md): the hybrid D
# basis with the 3-model rule fixed in advance (A2, B6), the empirical non-shared error with the slope term (A1, B5); c20 also the
# per-box Bessel factor (B7), the hand-over at 50-65 with D fitted to 68 (B1, B4) and M_lin without plateaus (B2). Every v4 choice
# is made on training data or held-out models, never on the fiducials (A2). The v3 entries below are kept for the record.
MOMENT_DEFAULTS_V3 = {
    # m10: a cell is emulated from ONE measuring model on (2026-11-14: the 28 first-bin cells of the sparsest pairs, each measured by one
    # LCDM model, miss the LCDM fiducial by 3.75 sigma_95 continued and 0.83 emulated; c20 keeps 3: 6.6 -> 12.1, a variance from a few
    # pairs is biased and noisy). The v3 fit records carry 3 (a stage-4 setting): scripts/vel_emulate.py --min-models 1 applied it.
    "m10": {"version": "velthr-m10-v3", **V3, "emu_min_models": 1},
    # c20 (2026-11-14; USER "go ahead with c20, add the F1 Gaussian increments first"): fR route F1za (ptbb.theory.fk_za, the Gaussian
    # increments; F1 / F1ir are incomplete for the dispersions). Window: NONE, M_ref = M_lin (c20_lin with the zero-lag plateaus) below
    # the hand-over, the one-loop c20 only through the taper (40-50). The plan's rule on the 68 LCDM training models gives (32.29, 40)
    # (the 27-32 bin passes 98.2 %, with or without model 1); with it the pilot's first-pass chi2/(n - edf) in the dense class was 30-370
    # (m32, m49, m54; LCDM fiducial 28): M_ref switches within 0.21 in ln r, the 0.35-spaced cubic cannot follow and the reference
    # error D_c (the scaled offset's s up to 5) correlated over r makes every sharp residual expensive (phi to 7e3). A wide window
    # (16, 40) fails the fiducial's sparse pairs (chi2 4-10: the one-loop c20 of sparse pairs is steep and wrong at 16-30); no window:
    # 0.1-1.6 everywhere (scripts: PROGRESS.md 2026-11-14). Decided on the pilot, before the production fits.
    # v2 (2026-11-14, after v1's tests): a_s0 per level. v1's one a_s0 left the densest pairs' backbone drifting from the data over
    # 50-130 (LCDM fiducial densest class +0.76 %, densest auto +0.99 % at 120; held out 2.7 sigma_emp); per level, in sample: +0.04 /
    # +0.08 % (chi2/cell 3.75 -> 2.01); a_s0 smooth and monotonic in lg n (fiducial -30 ... -227), as vel-v1's per-bin counterterms
    # c20: 3 for LCDM (its 28 single-model first-bin cells: continued 6.6, emulated 12.1 sigma_95 off the LCDM fiducial); fRn1 runs
    # with --min-models 1 (its floor needs both twins; with 3 its 83 continued cells miss F5 / F6 by 33 / 56 sigma_95, with 1 by 13
    # / 13, the first bin overall 16 -> 8.3 / 25 -> 5.8, the other cells <= 0.4 sigma_95 worse; recorded in its saved settings)
    "c20": {"moment": "c20", "version": "velthr-c20-v3", "fr_route": "F1za", "window": (), "counterterm": "level_s0", **V3},
}
MOMENT_DEFAULTS_V4 = {
    "m10": {"version": "velthr-m10-v4", **V4},
    # c20 v4 counterterm: per level (a_s0 per level). The structured form (review B3) fitted the training models as well (chi2/cell median
    # 0.844 vs 0.834 LCDM, 0.785 vs 0.766 fRn1, within the 10 % rule set in advance) but its design is near-degenerate (condition
    # 7e5-9e5 vs 1.3e3) and its emulated nuisance fails held out: 52-130 h^-1 Mpc sigma_emp per class 1011 / 1128 / 521 / 422 vs
    # 1.26 / 1.36 / 0.93 / 0.91 per level (63 interior LCDM models, a leave-one-out of the nuisance on training data). r_nodes 2.8284
    # (review B9): one more free node bin; the sparse classes' own-fit misfit at 1.6-4.5 h^-1 Mpc drops (m2 1.48 / 1.17 / 0.97 ->
    # 0.49 / 0.50 / 0.85, m54 1.79 / 0.83 / 0.61 -> 0.89 / 0.57 / 0.42 err_emp; m32 unchanged), judged on training fits.
    "c20": {"moment": "c20", "version": "velthr-c20-v4", "fr_route": "F1za", "window": (), "counterterm": "level_s0", "taper": (50.0, 65.0),
            "r_nodes": 2.8284,
            "r_max": 68.0, "lin_plateau": False, "c20_bessel": True, "m10_stage1": ("v4", "v4/variants/F1za"), **V4},
}
# v5 (2026-11-15, USER "go ahead with v5 and item 4" after the review of v4, reports/REVIEW_V4_20261115.md): the backbone fixes of the
# physics review; every choice on training data or held-out models (the plan and its rules: reports/VEL_thr_V5_PLAN.md).
#   both: the bias emulators thr-v2.3 (the f(R) ratio smooth in lg n, P-2), route F1za (P-4: the resummed Gaussian f(k) for m10 too);
#   m10: alpha10 on a basis in lg n (P-1; the degree by the plan's rule: A10_BASIS), the hand-over at 60-80 with D fitted to 85
#        (P-1), the cubic spacing 0.25 (rule 3); P-10 (a zero nuisance in the reference window's M_PT) and P-4 for m10 (route F1za)
#        reverted by rule 4 (the plan's amendment 2, ablations ab_ref / ab_route): m10 keeps v4's "fitted" reference and route F1ir;
#   c20: m10 v5's stage 1 (fRn1: its F1za run, velthr/m10/v5/variants/F1za, c20 keeps F1za), a_s0 and the plateaus on a basis in
#        lg n (P-8; S0_BASIS), the pooled estimator below 2.12 (P-9), the f(R) plateau difference as the total asymptote's (P-3).
A10_BASIS = "poly2"           # rule 1 re-scored on route F1ir (R1', amendment 3; variants/basis_select_m10.json, 2026-11-16): poly1 2.35 % above poly2, out of the tie
S0_BASIS = "poly6"           # rule 2 re-scored on the poly2 m10 stage 1 (R2', amendment 4; variants/basis_select_c20.json, 2026-11-16): poly6 alone
DLNR_M10 = 0.25               # rule 3 (the plan's amendment; variants/dl025, 2026-11-15): the D zone's held-out class mean 1.23 -> 1.03 (LCDM), 2.63 -> 2.37 (f(R))
# rule 4 (the plan's amendment 2, 2026-11-15; score vs v5 + dl025, the 4-zone held-out class mean): ab_ref +1.4 % LCDM / -11.6 % f(R),
# ab_route -5.7 % f(R) (an f(R)-only change) qualify and are reverted together; ab_hand (+8.4 % LCDM) and ab_bias (+1.1 % f(R)) do not
V5_COMMON = {**V4, "bias": "thr-v2.3", "fr_route": "F1za"}
MOMENT_DEFAULTS = {
    "m10": {"version": "velthr-m10-v5", **V5_COMMON, "alpha10_basis": A10_BASIS, "taper": (60.0, 80.0), "r_max": 85.0,
            "dlnr_cubic": DLNR_M10, "ref_nuisance": "fitted", "fr_route": "F1ir"},
    "c20": {**MOMENT_DEFAULTS_V4["c20"], **V5_COMMON, "version": "velthr-c20-v5", "alpha10_basis": A10_BASIS, "counterterm": S0_BASIS
            if S0_BASIS != "level" else "level_s0", "plateau": S0_BASIS, "m10_stage1": ("v5", "v5/variants/F1za"),
            "c20_estimator": "pooled", "fr_plateau_total": True},
}
# c02 (2026-11-16, USER "go ahead with c02"; reports/VEL_thr_C02_PLAN.md): c20 v5's construction (M_ref = c02_lin, the hand-over 50-65
# with D to 68, r_nodes 2.83, spacing 0.35, route F1za, the plateau total asymptote with lin02). c02 is the raw second moment about
# zero: no Bessel factor; pooled below 2.12 since amendment C-A1 (the plan had halocat's box mean). C02_NUISANCE: rule C1 (what c02 shares with c20); its free blocks'
# basis in lg n (counterterm / plateau, rule C2).
C02_NUISANCE = "own"          # rule C1 (variants/basis_select_c02_c1.json, 2026-11-16): own 1.915, alone (all_c20 3.152, ct_c20 7.311)
C02_BASIS = "poly3"           # rule C2 (variants/basis_select_c02_c2.json, 2026-11-16): poly3 1.891; poly4 1.914, poly6 1.915 tied, fewer coefficients
# amendment C-A1 (after the review, reports/REVIEW_C02_20261116.md M-1): c02 pooled below 2.12, as c20 (the mean the error model describes)
MOMENT_DEFAULTS["c02"] = {**MOMENT_DEFAULTS["c20"], "moment": "c02", "version": "velthr-c02-v5", "c20_estimator": "pooled",
                          "c20_bessel": False, "c02_nuisance": C02_NUISANCE, "c20_stage1": ("v5", "v5"),
                          "counterterm": C02_BASIS if C02_BASIS != "level" else "level_s0", "plateau": C02_BASIS}


# grid59 (2026-11-21, USER "rerun the m10 PT-based emulation pipeline using the new binning m10 data"): m10 v5 unchanged on halocat's
# grid59 data (release vel59-ratio-v1, the same ratio-from-2 construction as v2-velslope's m10). Settings in h^-1 Mpc keep their values;
# r_nodes moves to the grid59 edge 2.2334 (the node bins must end on an edge: the first lower edge >= 2 h^-1 Mpc, the start of
# halocat's correction, as 2.1186 was on mixed37); min_boxes 5 (halocat's grid59 mean is the pooled five-box mean, finite wherever
# >= 3 boxes have pairs: v4's four-box fill has nothing to fill). Outputs velthr/m10/v6-grid59.
MOMENT_DEFAULTS_GRID59 = {"m10": {**MOMENT_DEFAULTS["m10"], "velocity_grid": "grid59", "seed_release": "vel59-ratio-v1", "r_nodes": 2.2334,
                                  "min_boxes": 5, "version": "velthr-m10-v6-grid59"}}


# fields that do not change stage 1 (the backbone fit and the noise templates): a run may reuse another run's stage 1 if all other fields
# agree (code review 2026-11-14 B13: the check had covered five fields). Review of v4 (2026-11-15, MI-6): r_nodes (kappa's bins),
# r_max (the fit-bin Ledoit-Wolf intensities) and quad_points (the tables of the nuisance fit) DO change stage 1 and are no longer here.
STAGE2_FIELDS = ("window", "dlnr_cubic", "taper", "reml_a", "reml_b", "paired_scale", "phi_classes", "chi2_target",
                 "lin_plateau", "emu_basis", "emu_floor", "emu_min_models", "emu_k_impute", "ref_nuisance", "fr_plateau_total", "far_line")


def stage1_mismatch(rec_settings: dict, st: "Settings") -> list:
    """The fields affecting stage 1 in which a recorded stage-1 run differs from st."""
    s1 = Settings.from_dict(rec_settings)
    return [f.name for f in dataclasses.fields(Settings) if f.name not in STAGE2_FIELDS + ("version",)
            and getattr(s1, f.name) != getattr(st, f.name)]


def with_overrides(st: Settings, kvs) -> Settings:
    """Settings with key=value overrides (a variant): bools from true/false/1/0, tuples from comma lists (empty: ()), the rest by
    the field's type (code review 2026-11-14: bool('False') was True)."""
    kw = {}
    for kv in kvs:
        k, v = kv.split("=", 1)
        cur = getattr(st, k)
        if isinstance(cur, bool):
            assert v.lower() in ("true", "false", "1", "0"), kv
            kw[k] = v.lower() in ("true", "1")
        elif isinstance(cur, tuple):
            kw[k] = tuple(type(cur[0])(x) if cur else float(x) for x in v.split(",") if x.strip())
        else:
            kw[k] = type(cur)(v)
    return dataclasses.replace(st, **kw)


def output_dir(data_root: str, settings: "Settings" = None) -> str:
    """<data_root>/velthr/<moment>/<version tail> (velthr-m10-v0 -> velthr/m10/v0; velthr-m10-v6-grid59 -> velthr/m10/v6-grid59)."""
    s = settings or Settings()
    return os.path.join(data_root, "velthr", s.moment, s.version.split("-", 2)[-1])
