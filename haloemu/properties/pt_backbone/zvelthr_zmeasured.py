# Copied from ptbackbone ptbb/velthr/zmeasured.py (commit 5664a08, sha256 97c0d23b1f0f873020e074bbb19e693d6e97007cac0e412fd104d3ba3ad34603) for haloemu's pairwise-velocity emulators at the
# redshifts 0.50, 0.75, 1.00 (haloemu/properties/pt_backbone/zvelthr_zmeasured.py; 2026-12-21). Only the import lines marked below were changed (relative imports inside this subpackage); nothing else was edited.
# Origin: <data>/ptbackbone (branch master).
# ---- end of the header written for haloemu; below it the file is ptbackbone's but for the marked lines ----
"""Samples sparser than the trained edge at the redshifts of December 2026 (keys 0.50, 0.75, 1.00): the measured ratio that replaces the
continuation of z = 0.25 ("the rule") for the mean infall m10 and the radial dispersion c20 (USER DECISIONS 2026-12-21; PROGRESS.md of
that day: scripts/z_vel_sparse_fit.py, z_vel_sparse_test.py, z_vel_sparse_cosmo_test.py, and the review).

The table (ptbb/velthr/zcontinuation_table.py, fitted on the 95 fiducial LCDM boxes of each redshift):

    ln rho(r) = [c1(r) + e(r) (x - X0)] Delta + c2(r) Delta^2,   Delta = LGN_EDGE - lg n of the sparser sample > 0, x = lg n of the partner,

rho being the ratio of a quantity for (sample, partner) to its value for (edge sample, partner); the edge is the sparsest trained
sample (the 3080 most massive haloes of a box, lg n = -5.542). Served: value = emulated value of the edge pair x rho, for m10 and c20.
Inside the innermost fully fitted shell (2.11 Mpc/h at z = 0.505, 1.88 at 0.748 and 0.999) the numbers of that shell are held. A pair
of TWO sparser samples: the product of the two ratios, each with the edge as its partner (as haloemu does at z = 0.25).

WHAT IS KNOWN ABOUT IT (the records: ptbb/velthr/zcontinuation_record.py):
  - at the three fiducial runs the served m10 and c20 are close to the noise of the measurement for one sparser sample (LCDM is the
    calibration; F5 and F6 are not fitted but share its initial conditions);
  - the ratio is NOT the same at all cosmologies: it falls with rising Omega_m (m10: 0.5-0.85 % per 0.01 in Omega_m for the 45 most
    massive haloes, 0.3 for the 1000 most massive), which a table fitted at one cosmology cannot follow; over the cosmologies inside the
    judged limits this is 3-6 % rms in m10 for the rarest sample. The same was found at z = 0.25 (halobias
    analysis/threshold_continuation_measured_20261207_v1), where a term in Omega_m was tried and left out;
  - TRIED AND DROPPED on 2026-12-21, after a review: "the rule times its own error at the LCDM fiducial run" for m10. It follows the
    cosmology better for one sparser sample at most separations, but it carries the rule's shell-to-shell jumps for pairs of two
    sparser samples (15-50 % away from the fiducial cosmology), its error grows with the strength of f(R) (3-6 % for log10|f_R0| of
    -5.45 to -5.83, 5-7 % at F5), and it is 5 % off, one sign, for the rarest sample at 5-10 Mpc/h at z = 0.505;
  - the transverse dispersion and the third and fourth moments stay on the rule.
"""
import numpy as np

from . import zvelthr_zcontinuation_table as T  # haloemu: relative import

R = np.asarray(T.R, float)
LGN_EDGE, LGN_DENSEST, X0 = float(T.LGN_EDGE), float(T.LGN_DENSEST), float(T.X0)
THETA_FID = np.asarray(T.THETA_FID, float)
LGN_SERVED = float(T.LGN_SPARSEST_FITTED)     # -7.378: the 45 most massive haloes of a box, the sparsest sample measured and fitted
NEW_TOL = 3e-3                                # a density within this of the edge is the edge (ptbb.velthr.extrap.LGN_TOL)
CONTINUATIONS = ("measured", "rule")


def _coefficients(what: str, key: float):
    t = T.TABLES[what][f"{float(key):.2f}"]
    c = np.array([t["c1"], t["c2"], t["e"]], float)
    inner = R < float(t["r_first_full"]) * (1 - 1e-9)
    if inner.any():
        c[:, inner] = c[:, int(np.flatnonzero(~inner)[0])][:, None]
    return c


def ln_rho(what: str, key: float, lg_sample: float, lg_partner: float) -> np.ndarray:
    """ln rho [59] of `what` ('m10' or 'c20') for a sample sparser than the edge with a trained partner (its lg n; clipped to the trained
    range). Zero for a sample that is not sparser than the edge."""
    delta = LGN_EDGE - float(lg_sample)
    if delta <= NEW_TOL:
        return np.zeros(R.size)
    if float(lg_sample) < LGN_SERVED - NEW_TOL:
        raise ValueError(f"lg n = {lg_sample}: sparser than the sparsest fitted sample ({LGN_SERVED:.3f})")
    c1, c2, e = _coefficients(what, key)
    x = float(np.clip(lg_partner, LGN_EDGE, LGN_DENSEST))
    return (c1 + e * (x - X0)) * delta + c2 * delta**2


def ln_rho_pair(what: str, key: float, lg_a: float, lg_b: float) -> np.ndarray:
    """ln rho [59] of a pair of samples against its edge pair (every sparser sample replaced by the edge): one sparser sample, the fitted
    form with the other as partner; two, the sum of the two with the edge as partner; none, zero."""
    new_a, new_b = LGN_EDGE - float(lg_a) > NEW_TOL, LGN_EDGE - float(lg_b) > NEW_TOL
    if new_a and new_b:
        return ln_rho(what, key, lg_a, LGN_EDGE) + ln_rho(what, key, lg_b, LGN_EDGE)
    if new_a:
        return ln_rho(what, key, lg_a, lg_b)
    if new_b:
        return ln_rho(what, key, lg_b, lg_a)
    return np.zeros(R.size)
