# Copied from ptbackbone ptbb/smallscale/pipeline.py (commit 2f4448a, sha256 907df9ae8bedfef3d05760a8eaab5417df236ab150afe726b2d813579c0d95e3) for haloemu's pt emulators
# (haloemu/properties/pt_backbone/smallscale_pipeline.py; copied again on 2026-12-19 for the new redshifts: it replaces the copy of commit 60c4046, sha256 d7cb3083e5a5c93eb59542035ffb7899efad4f32c09212a5e47b6b031700b826). Only the import lines marked below were changed (relative
# imports inside this subpackage) and ONE function was left out; nothing else was edited. Origin: <data>/ptbackbone (branch xi-z0505-20261217).
# Left out: fit_cosmology (the training fit of one cosmology; it needs ptbb.smallscale.noise and ptbb.smallscale.data, which read
# halocat's seed-correction record). bin_operators, the only function the predictor uses, is verbatim (and unchanged since the copy this
# one replaces: ptbackbone changed fit_cosmology only).
"""The fit of one cosmology: the reference, the bin operators, two passes of the penalised fit (the second with the paired scale
phi from the first), the curve on the bins, at the bin centres and on a fine grid, and the composition with the backbone."""
from __future__ import annotations

import numpy as np

from . import thrfit  # haloemu: relative import
from . import smallscale_model as model  # haloemu: relative import (noise, used by fit_cosmology only, is not copied)
from .smallscale_spline import Basis, bin_operator  # haloemu: relative import (fixed_fit, reml_fit: used by fit_cosmology only)


def bin_operators(tab, b1E, a0, ST, G, present) -> dict:
    """One cosmology's basis, bin operators (B~, <xi_ref>) of the pairs in `present` (None where the reference is not positive in a
    fit bin) and xi_PT on all bins; shared by the fit and by the emulator's tests, which need A on the bins from coefficients."""
    R, EDGES, PI, PJ = G["r"], G["edges"], G["pi"], G["pj"]
    FIT = R < ST.r_max
    NF = int(FIT.sum())
    basis = Basis(R[FIT], float(EDGES[NF]), ST.r_nodes, ST.dlnr_cubic, edges=EDGES)
    rq, wq = model.quadrature(EDGES[:NF + 1], ST.quad_points)
    Tb, Cb, xlb = tab.bins(EDGES, ST.quad_points)
    beta = thrfit.beta_of(b1E - 1.0)
    pt_bins = thrfit.predict(beta, a0, Tb, Cb, PI, PJ)
    Tq, Cq, xlq = tab.at(rq)
    ops, nonpos = [None] * PI.size, []
    for p in np.flatnonzero(present):
        i, j = PI[p], PJ[p]
        refq = model.xi_ref(rq, model.xi_pt(beta[i], beta[j], a0, Tq, Cq), xlq, b1E[i], b1E[j], ST.blend)
        if np.any(refq <= 0):
            nonpos.append(int(p))
            continue
        ops[p] = bin_operator(basis, rq, wq, refq, R[FIT])
    return {"basis": basis, "ops": ops, "nonpos": nonpos, "pt_bins": pt_bins, "beta": beta, "lin_bin": xlb, "FIT": FIT, "NF": NF}
