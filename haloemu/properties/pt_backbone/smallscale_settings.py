# Copied from ptbackbone ptbb/smallscale/settings.py (commit 8af1891, sha256 b40c84635890e20ab7cf4a79eb11941491b29ba005c8ed15672cd9b48d3b82f0) for haloemu's pt threshold emulators
# (haloemu/properties/pt_backbone/smallscale_settings.py). Nothing was edited (the file has no ptbb import). Origin: ptbackbone.
# Settings.to_dict asks git for the state of ptbackbone's repository; haloemu passes a subclass that records the copied commit
# instead (haloemu.properties.pt_backbone.threshold.ServedSettings).
"""Every choice of the small-scale fit in one frozen record, written into each output."""
from __future__ import annotations

import dataclasses
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    r_max: float = 50.0                       # fit bins: centres below r_max (26 bins); the curve is valid on [0.566, 50.5]
    r_nodes: float = 2.03                     # one node per bin centre below r_nodes, linear in ln r between them
    dlnr_cubic: float = 0.288                 # target spacing of the cubic B-spline intervals above the last node (16 per decade-ish)
    blend: tuple = (3.0, 10.0)                # reference: b_i b_j xi_lin below blend[0], xi_PT above blend[1], C^2 step in ln r
    taper: tuple = (40.0, 50.0)               # hand-over: A xi_ref below taper[0], xi_PT above taper[1], C^2 step in r (v4: 40-50, user 2026-11-10)
    reml_a: tuple = (-4.0, 6.0, 0.25)         # log10 lambda = a + b t, t = 0 ... 1 linear in ln r; grids (lo, hi, step)
    reml_b: tuple = (0.0, 12.0, 0.25)         # b >= 0: the smoothing never decreases with r (a prior)
    backbone: str = "emulator"                # b1, alpha0 of xi_PT and xi_ref: the released emulator at theta ("refit": the cosmology's own fit)
    paired_scale: bool = True                 # one scale phi of the paired error per cosmology: median chi2/(n-edf) = 1, solved by bisection at the first pass's smoothing (floor 0)
    covariance: str = "two-component"         # paired residual (rho_p) + the 95-box reference's error (rho_raw); no sigma_unpaired
    quad_points: int = 41                     # points per bin of the r^2-weighted bin average (as scripts/g_thr_nbar.py)
    clip_first_bins: bool = True              # node bin values with A <xi_ref> < -1 clipped to -1 / <xi_ref> after the fit (re-check N1)
    fiducial_sigma_fixed: bool = False        # the 100-box fiducials' D_c without sigma_fixed (second re-check, question 1); training keeps it
    cross_block: bool = False                 # D_c correlation between corrected and uncorrected cells (False: zero; re-check N5)
    version: str = "smallscale-v8"            # v2: the released emulator's b1, alpha0; v3: A constant in the node bins, clip, phi solved, no cross block;
                                              # v4: taper 40-50, fiducials without sigma_fixed, per-cell flag of cells with no pair in the data boxes;
                                              # v5 (2026-11-11): halocat's seed correction release v3 (the control alone on the sparse pairs, none below
                                              # 10 h^-1 Mpc) and the anchored bias emulators thr-v2.0
                                              # v6 (2026-11-11, late; after the reviews of v5): release v3.1 (the shrunk form on the sparse pairs: the
                                              # fiducial's smoothed vector to each set's own transfer coefficient, the term tapered in from 5 h^-1 Mpc)
                                              # and the bias emulators thr-v2.1 (30 coefficients)
                                              # v7 (2026-11-12; after the rechecks of v6; BUILT, NOT SERVED: set this to "smallscale-v7" together with the
                                              # pointers in data.py to use it): release v3.2 (the q form bounded, lambda unclipped at zero, one lambda per
                                              # twin pair) and the bias emulators thr-v2.2
                                              # v8 (2026-11-15, SERVED; physics review of velthr v4, P-2): v6 with the bias emulators thr-v2.3
                                              # (the f(R) ratio smooth in lg n; LCDM unchanged): the f(R) fits and the f(R) emulator rerun, the
                                              # LCDM fits, templates and emulator are v6's (the same inputs), copied

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        try:
            d["git_hash"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                           cwd=__file__.rsplit("/ptbb/", 1)[0]).stdout.strip()
            d["git_dirty"] = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True,
                                            cwd=__file__.rsplit("/ptbb/", 1)[0]).stdout.split("\n")
            d["git_dirty"] = [x for x in d["git_dirty"] if x.strip()]
        except OSError:
            d["git_hash"], d["git_dirty"] = None, None
        return d


def output_dir(data_root: str, settings: "Settings" = None) -> str:
    """<data_root>/smallscale/<v> for the settings' version (smallscale-v3 -> v3)."""
    import os
    return os.path.join(data_root, "smallscale", (settings or Settings()).version.rsplit("-", 1)[-1])
