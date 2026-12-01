# Copied from ptbackbone ptbb/velthr/pipeline.py (commit 93997be, sha256 5c728e6877d019f7695c81f15c2105d474c326729785701de2b020299b14676e) for haloemu's pt threshold velocity emulators
# (haloemu/properties/pt_backbone/velthr_pipeline.py). Only the import lines marked below were changed (relative
# imports inside this subpackage) and ONE function was left out; nothing else was edited. Origin: ptbackbone.
# Left out: fit_cosmology (the training fit of one cosmology; it needs ptbb.velthr.noise, which reads halocat's seed-correction
# record). basis_and_operator, the only function the predictor uses, is verbatim.
"""The small-scale fit of one cosmology for one moment (m10): the target D = (M - M_ref) / S on the fit bins (centres below
Settings.r_max), per pair one value per bin below r_nodes and cubic B-splines in ln r above (ptbb.smallscale.spline.Basis with the
bin edges: constant inside the node bins), fitted through the r^2-weighted bin averages of the curve by penalised GLS with REML
(ptbb.smallscale.spline.reml_fit), the covariance of ptbb.velthr.noise (with the pair-noise term if Settings.own_pair_noise)
divided by S^2; two passes, the second with the paired scale phi that makes the median over the pairs of chi2 / median(chi2_nu),
nu = n - edf, one (Settings.chi2_target "median"; v1 "mean": chi2 / nu), per class of pairs by the sparser level
(Settings.phi_classes; v1 one phi per cosmology), the templates shrunk per pair by their Ledoit-Wolf intensity on the fit bins
(Settings.template_shrink). Cells outside halocat's training support (or empty) leave the fit; their D comes from the curve. No
clipping (m10 has no bound like xi >= -1; c20 > 0 is far from its bound).
c20 (2026-11-14): the same fit of D_c20 = (c20 - c20_ref) / (2u^2 sigma_u^2) with c20's noise (ptbb.velthr.noise: the scaled-offset
cells' transfer, the own variance (c40 - c20^2) / N).
v4 (Settings.noise_model "empirical", review 2026-11-14 A1 / B5): D_p is the pooled empirical non-shared error with its own correlation
rho_ns and no phi (paired_scale False), and the scaled offset's slope error adds the rank-1 term Dk Dk^T.
D at the bin centres fixes the coefficients exactly (17 parameters, 19 centres): the emulator's target."""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2 as chi2_dist

from . import smallscale_model as ssm  # haloemu: relative import
from .smallscale_spline import Basis, bin_operator  # haloemu: relative import (fixed_fit, reml_fit: used by fit_cosmology only)
from . import velthr_model as model  # haloemu: relative import (noise, used by fit_cosmology only, is not copied)


def basis_and_operator(G, ST):
    R, E = G["r"], G["edges"]
    FIT = R < ST.r_max
    NF = int(FIT.sum())
    basis = Basis(R[FIT], float(E[NF]), ST.r_nodes, ST.dlnr_cubic, edges=E)
    rq, wq = ssm.quadrature(E[:NF + 1], ST.quad_points)
    Bop, den = bin_operator(basis, rq, wq, np.ones_like(rq), R[FIT])
    assert np.allclose(den, 1.0)
    BC = basis.design(np.log(R[FIT]))
    return basis, Bop, BC, FIT, NF
