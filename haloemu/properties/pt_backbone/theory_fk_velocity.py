# Copied from ptbackbone ptbb/theory/fk_velocity.py (commit 93997be, sha256 94ddb01e5dcd400c2707a74b886c9f259adbf96067572b827c754355f6a30672) for haloemu's pt threshold velocity emulators
# (haloemu/properties/pt_backbone/theory_fk_velocity.py). Only the import lines marked below were changed (relative
# imports inside this subpackage); nothing else was edited. Origin: ptbackbone.
"""Route F1 of the threshold velocity emulator (user decision 2026-11-13, "go with F1"): the linear-order f(k) correction of the LPT
velocity tables of a Hu-Sawicki f(R) cosmology.

The f(R) tables (scripts/m4_model_tables.py --growth fR; ptbb.emu.runtime.lpt_tables with logfR0) take the f(R) linear P_L(k, z) but
velocileptors' scalar growth rate f (the LCDM value): their density pieces are right at linear order, their velocity pieces are not.
In linear theory the velocity is theta(k) = -aH f(k) delta(k), so
    the density-velocity cross term (Xi10's r xibar):         P(k) f(k) / f
    the velocity-velocity terms (sigma_u^2, psi_r, psi_perp): P(k) [f(k) / f]^2
with f(k) of ptbb.theory.mg_growth (the same quasi-static Hu-Sawicki n = 1 growth as the input P_L). The correction is the difference
of those linear pieces from the scalar-f ones, put into the tables exactly as the lattice correction is (ptbb.theory.lattice.table_delta:
Xi10 gets -2/3 u d(r xibar) on the (1, b1) entries, Xi20 / Xi02 get 2 u^2 d(sigma_u^2 - psi) on the (1, 1) entry), u = aH f.

Limits (physics review of 2026-11-14):
- The one-loop terms keep the scalar f. Each has one velocity leg, so the error is FIRST order in f(k)/f - 1 (about (w - 1) times the
  one-loop share of Xi10: a median 0.1-0.3 % of m10 at 43-130 h^-1 Mpc for F5, 0.7 % for the strongest field of the design). A bracket
  (the non-linear part of Xi10 scaled by w(k_eff), k_eff 0.1-0.3, the nuisance refitted) moved the median |PT / data - 1| at 52-130 by
  -0.2 ... +0.25 % with no consistent gain (PROGRESS.md 2026-11-14); not corrected.
- ir=True (route "F1ir", velthr v2): the r xibar increment (the cross term, all m10 uses) is IR-damped like the tables' own
  Zel'dovich-resummed linear term, P -> P_nw + (P - P_nw) exp(-k^2 sigma^2) with sigma^2 = int P / (6 pi^2) of the density P (the
  convention of ptbb.theory.linear's bao_damping) before the weight w; without it the BAO part of the increment is undamped (up to 0.8 %
  of r xibar at 100-130 for the strongest fields; F5: 0.36 -> 0.26 % at 110). The crude no-wiggle split (a smoothing of ln P) also
  damps some broadband: the increment at r <~ 15 h^-1 Mpc moves by <~ 0.4 % of xibar (F5 at 10: +9.36 -> +8.95 %), inside the blend
  window where M_lin enters M_ref and D absorbs it. The velocity-velocity increments (sigma_u^2, psi: S and
  c20 / c02) stay undamped: the smoothing of ln P does not conserve int P (F5: the sigma_u^2 increment would move by 2.6 %); revisit with
  the c20 Gaussian increments.
- table_delta adds the velocity-velocity increment to the (1, 1) entry of Xi20 / Xi02 only; the bias-dependent Gaussian entries (b1,
  b1^2: xi_L x 2 u^2 dA and the density-velocity products) keep the scalar f. Fine for m10 (which uses Xi00 and Xi10 only); c20 / c02
  need the full Gaussian increment first (ptbb.velthr.model.Tables.scale refuses them under F1 / F1ir). DONE 2026-11-14:
  ptbb.theory.fk_za (route F1za), the Gaussian (Zel'dovich-level, resummed) increments of every entry of Xi10 / Xi20 / Xi02. It also
  shows that this module's linear Xi10 increment, not resummed, is 10-30 % larger than the resummed one at 20-80 h^-1 Mpc (F5, m32);
  the m10 backbone fits the fRn1 training data better with it (velthr m10 v2 variant F1za, PROGRESS.md 2026-11-14).
- Continuum integrals: the lattice deficit sits at k ~ k_f = 2 pi / L, where f(k) / f - 1 <= 1 % for every field of the design; the
  re-weighted lattice deltas change r xibar by <= 0.004 % (review 2026-11-14).
"""
from __future__ import annotations

import numpy as np

from .theory_lattice import table_delta  # haloemu: relative import
from .theory_linear import LinearTheory  # haloemu: relative import
from .theory_mg_growth import fr_growth_table  # haloemu: relative import


def ir_damped(k, plz):
    """P_nw + (P - P_nw) exp(-k^2 sigma^2) on the table's k: P_nw a Gaussian smoothing of ln P in ln k (0.25 dex, on a uniform ln k grid),
    sigma^2 = int P dk / (6 pi^2) of this P (ptbb.theory.linear.LinearTheory's bao_damping convention)."""
    from scipy.ndimage import gaussian_filter1d
    lk = np.log(k)
    u = np.linspace(lk[0], lk[-1], 4096)
    lp = np.interp(u, lk, np.log(plz))
    nw = np.exp(np.interp(lk, u, gaussian_filter1d(lp, 0.25 * np.log(10.0) / (u[1] - u[0]), mode="nearest")))
    s2 = np.trapezoid(plz, k) / (6.0 * np.pi ** 2)
    return nw + (plz - nw) * np.exp(-k ** 2 * s2)


def pieces(k, plz, om, z, logfR0, ir: bool = False) -> dict:
    """The linear pieces with the scalar f ('0') and with f(k) ('v') from the f(R) P_L(k, z) table (k, plz): r [700], xibar, psi_r,
    psi_perp, sigma_u2 of both, and f_lcdm, the weight f(k)/f on the table's k. ir: xibar_v is xibar_0 plus the IR-damped increment
    (see the module docstring); the '0' pieces and the velocity-velocity ones are undamped."""
    k, plz = np.asarray(k, float), np.asarray(plz, float)
    gt = fr_growth_table(om, logfR0, z)
    f0 = float(gt["f_lcdm"])
    w = np.interp(np.log(k), np.log(gt["k"]), gt["f_k"]) / f0
    ol = 1.0 - om
    lt = lambda p: LinearTheory(None, om, ol, z, pk_table=(k, p), pk_at_z=True)  # noqa: E731
    lt0 = lt(plz)
    out = {"r": lt0.r, "xibar_0": lt0.xibar, "psi_r_0": lt0.psi_r, "psi_perp_0": lt0.psi_perp, "sigma_u2_0": lt0.sigma_u2,
           "f_lcdm": f0, "k": k, "w": w, "logf_R0": float(logfR0), "ir": int(bool(ir))}
    lt2 = lt(plz * w ** 2)
    if ir:
        base = ir_damped(k, plz)
        xb = out["xibar_0"] + (lt(base * w).xibar - lt(base).xibar)
    else:
        xb = lt(plz * w).xibar
    out.update({"xibar_v": xb, "psi_r_v": lt2.psi_r, "psi_perp_v": lt2.psi_perp, "sigma_u2_v": lt2.sigma_u2})
    return out


def deltas(pc: dict, r: np.ndarray) -> dict:
    """The differences of the linear pieces (f(k) minus scalar f) on r, in ptbb.theory.lattice.table_delta's keys. Beyond the pieces'
    grid (300 h^-1 Mpc) the xibar increment is zero and the psi increments hold their last value (before 2026-11-14 r d(xibar) held
    d(xibar) and so grew with r; nothing used r > 300)."""
    r = np.asarray(r, float)
    at = lambda name: np.interp(r, pc["r"], pc[name])  # noqa: E731
    dxb = np.where(r <= pc["r"][-1], at("xibar_v") - at("xibar_0"), 0.0)
    return {"xi": np.zeros(np.size(r)), "rxibar": r * dxb,
            "A_par": (pc["sigma_u2_v"] - at("psi_r_v")) - (pc["sigma_u2_0"] - at("psi_r_0")),
            "A_perp": (pc["sigma_u2_v"] - at("psi_perp_v")) - (pc["sigma_u2_0"] - at("psi_perp_0"))}


def table_correction(pc: dict, r: np.ndarray, u: float) -> dict:
    """{Xi00, Xi10, Xi20, Xi02}: [5, 5, nr] to ADD to the scalar-f tables on r (Xi00 zero)."""
    return table_delta(deltas(pc, np.asarray(r, float)), u)
