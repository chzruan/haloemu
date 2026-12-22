# Copied from ptbackbone ptbb/tabemu/exact.py (commit 2f4448a, sha256 b5449dc0e012ad644768c47ec524cee94c6f50b43cb846597d5ed47e6911b14d) for haloemu's pt emulators
# (haloemu/properties/pt_backbone/tabemu_exact.py; copied again on 2026-12-19 for the new redshifts: it replaces the copy of commit 2472e67, sha256 646dbcadf67d4791556fc05bf9f19c30fd7625a0e0d055d2293b02203d8bb1de). Only the import lines marked below were changed (relative
# imports inside this subpackage) and THREE functions were left out; nothing else was edited. Origin: <data>/ptbackbone (branch xi-z0505-20261217).
# Left out: theory_inputs (the exact path: CAMB, velocileptors, the f(k) pieces; haloemu's run-time path is its own, in threshold.py,
# threshold_redshift.py and velocity.py), and _plain and save, which only it and the training campaign use. The constants, load, check,
# anchor and twin are verbatim.
"""The exact theory inputs of one cosmology: everything the PT-backbone emulators (the threshold bias thr-v2.x, the xi_hh emulator
ptbb.smallscale.predict.XiHH, the velocity emulators ptbb.velthr.predict.VelThr v5) need from linear theory and LPT at theta, from
the existing run-time functions only (plan reports/TABEMU_PLAN_20261118.md, section 3). It is the truth the table emulator is
trained on and tested against.

    theory_inputs(theta, gravity) -> a FLAT dict of numpy arrays and scalars (the per-point file of the campaign is this dict in an npz)

gravity "LCDM": theta = (Omega_m, h, n_s, S_8); "fRn1": the same plus logf_R0. z = Z_EXACT = 0.25384 (snapshot 137).

Steps (each one the function the consumers' run-time path calls):
  1. ptbb.emu.runtime.linear_pk(theta[:4]): CAMB with the DEGRACE IC settings, GLAM-normalised; the z = 0 LCDM linear P(k) on
     k_i = 1e-4 exp(0.02 i), i < 691. It is the bias anchor's spectrum for both gravities (ptbb.emu.thrbias.anchor_at) and the
     input of step 2.
  2. ptbb.emu.runtime.lpt_tables(theta[:4], k, pk, logfR0 = theta[4] for fRn1): the velocileptors one-loop LPT tables with the
     lattice correction and the linear pieces (for fRn1 the Hu-Sawicki n = 1 linear growth in P_L, the scalar LCDM f).
  3. fRn1 only, as scripts/vel_fk_tables.py made the stored files and as haloemu's runtime_velocity_tables does at run time
     (halobias/haloemu/properties/pt_backbone/velocity.py, _fk_inputs), with their asserts (the ZA large-r one in its absolute
     form, plan amendment 2; haloemu still has the 2 % relative form):
       - ptbb.theory.fk_velocity.pieces(k, P_L(z), ..., ir=True): the f(k) linear pieces of route F1ir (the content of
         fk_velocity_ir.h5), P_L(k, z) = pk D^2 [D_fR(k) / D_LCDM]^2, lpt_tables' own expression;
       - ptbb.theory.fk_za.za_tables(k, P_L(z), f, aH, w): the Gaussian increments of route F1za (the content of fk_za.h5);
       - the LCDM twin's linear pieces (ptbb.theory.linear.LinearTheory of the z = 0 P(k) of step 1 at theta[:4]): the f(R)
         dispersion emulators need the twin's linear asymptotes (Tables.inf lin20 / lin02; haloemu's lcdm_twin_linear).

Keys of the dict (nr = the lattice tables' r grid, 700 = the linear pieces' r grid; all float64 unless noted):
  format (str), gravity (str), theta [4 | 5], z, Omega_m, logf_R0 (fRn1)
  lin_k [691], lin_pk [691]                 the z = 0 LCDM linear P(k) of theta[:4] (h/Mpc, (Mpc/h)^3); emulate ln lin_pk
  D_ratio, f, aH, u (= aH f), sigma_u2, sigma_u2_lattice_deficit        scalars of lpt_tables (LCDM growth; km/s per Mpc/h)
  r_lat [nr]                                the r of the lattice tables (Mpc/h)
  T_Xi00, T_Xi10, T_Xi20, T_Xi02 [5, 5, nr] the lattice tables (symmetric in the two bias indices; beta = (1, b1, b2, bs, b3))
  CT_Xi00, CT_Xi10, CT_Xi20_s0, CT_Xi20_s2, CT_Xi02_s0, CT_Xi02_s2 [nr]  the counterterm tables
  r_lin [700], lin_xi, lin_xibar, lin_psi_r, lin_psi_perp [700]          the linear pieces (for fRn1: of the f(R) P_L, scalar f)
  fRn1 only:
    fk_w [691], fk_f_lcdm                   the weight f(k) / f on lin_k and the LCDM f
    fk_xibar_v, fk_psi_r_v, fk_psi_perp_v [700], fk_sigma_u2_v           the f(k) linear pieces of route F1ir on r_lin (their
                                            scalar-f partners '_0' are lin_xibar, lin_psi_r, lin_psi_perp, sigma_u2: asserted equal)
    dTir_Xi10_00, dTir_Xi20_00, dTir_Xi02_00 [nr]   the non-zero entries of route F1ir's table increments on r_lat
                                            (ptbb.theory.fk_velocity.table_correction: Xi10 (0, 0), with (0, 1) = (1, 0) = half of
                                            it; Xi20 (0, 0); Xi02 (0, 0)). Derived from the pieces above; stored for the record.
    dTza_Xi10, dTza_Xi20, dTza_Xi02 [5, 5, nr]      route F1za's Gaussian increments on r_lat
    za_check_rel, za_check_su2              the large-r check of the F1za increments at r = 300 (ptbb.theory.fk_za.large_r_check):
                                            za_lim / dlin - 1 and (za_lim - dlin) / sigma_u2; asserted |za_check_su2| <= 0.005
    twin_xi, twin_xibar, twin_psi_r, twin_psi_perp [700], twin_sigma_u2  the LCDM twin's linear pieces on r_lin (theta[:4], u)
  provenance (json str): versions, settings (kmax, nk, nmax, box, threads, k_rows_dropped, zeroed_tails), the CAMB record, timing.

Consumers: ptbb.velthr.model.Tables.from_inputs(inp, edges, npts, route), ptbb.smallscale.model.Tables.from_inputs(inp),
anchor(inp, z, delta_mean), twin(inp). A given z = 0 spectrum (linear_pk=(k, P)) replaces CAMB's in step 1: with a simulation's
own IC table the stored tables are reproduced to round-off (scripts/tabemu_step0.py).
"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import numpy as np

FORMAT = "tabemu-inputs-v1"
GRAVITIES = ("LCDM", "fRn1")
T_NAMES = ("Xi00", "Xi10", "Xi20", "Xi02")
CT_NAMES = ("Xi00", "Xi10", "Xi20_s0", "Xi20_s2", "Xi02_s0", "Xi02_s2")
LIN_NAMES = ("xi", "xibar", "psi_r", "psi_perp")
R_Z = 300.0


# ---------------------------------------------------------------- the per-point file


def load(path: str) -> dict:
    """The dict of a per-point file: arrays as arrays, scalars as python floats / ints, strings as str."""
    out = {}
    with np.load(path, allow_pickle=False) as d:
        for key in d.files:
            v = d[key]
            if v.dtype.kind in "US":
                out[key] = str(v)
            elif v.ndim == 0:
                out[key] = v.item()
            else:
                out[key] = v
    return out


def check(inp: dict) -> list:
    """Problems of a theory-inputs dict (empty list: complete and finite): the format, every expected key, shapes, finite values."""
    bad = []
    if str(inp.get("format")) != FORMAT:
        return [f"format {inp.get('format')!r}"]
    g = str(inp["gravity"])
    nr, nl, nk = np.size(inp["r_lat"]), np.size(inp["r_lin"]), np.size(inp["lin_k"])
    want = {"theta": (4 if g == "LCDM" else 5,), "lin_k": (nk,), "lin_pk": (nk,), "r_lat": (nr,), "r_lin": (nl,),
            **{f"T_{n}": (5, 5, nr) for n in T_NAMES}, **{f"CT_{c}": (nr,) for c in CT_NAMES}, **{f"lin_{q}": (nl,) for q in LIN_NAMES},
            **{q: () for q in ("z", "Omega_m", "D_ratio", "f", "aH", "u", "sigma_u2", "sigma_u2_lattice_deficit")}}
    if g == "fRn1":
        want.update({"logf_R0": (), "fk_w": (nk,), "fk_f_lcdm": (), "fk_sigma_u2_v": (), "twin_sigma_u2": (), "za_check_rel": (), "za_check_su2": (),
                     **{f"fk_{q}_v": (nl,) for q in ("xibar", "psi_r", "psi_perp")},
                     **{f"dTir_{n}_00": (nr,) for n in ("Xi10", "Xi20", "Xi02")}, **{f"dTza_{n}": (5, 5, nr) for n in ("Xi10", "Xi20", "Xi02")},
                     **{f"twin_{q}": (nl,) for q in LIN_NAMES}})
    for key, shape in want.items():
        if key not in inp:
            bad.append(f"{key} missing")
            continue
        v = np.asarray(inp[key], float)
        if v.shape != shape:
            bad.append(f"{key} shape {v.shape} != {shape}")
        elif not np.all(np.isfinite(v)):
            bad.append(f"{key} not finite")
    if not bad and np.any(np.asarray(inp["lin_pk"]) <= 0):
        bad.append("lin_pk not positive")
    return bad


# ---------------------------------------------------------------- what the consumers build from the dict
def anchor(inp: dict, z: float = None, delta_mean: float = 263.4):
    """The bias anchor (ptbb.emu.thrext.TinkerAnchor) of the dict's z = 0 LCDM linear P(k): ptbb.emu.thrbias.anchor_at's
    expression with the spectrum given (pass it as predict_bias(..., anchor=...))."""
    from . import thrext  # haloemu: relative import
    from .theory_linear import growth  # haloemu: relative import
    z = float(inp["z"]) if z is None else float(z)
    om = float(inp["Omega_m"])
    D = growth(1.0 / (1.0 + z), om, 1.0 - om) / growth(1.0, om, 1.0 - om)
    return thrext.TinkerAnchor(np.asarray(inp["lin_k"], float), np.asarray(inp["lin_pk"], float) * D ** 2, om, z, delta_mean)


def twin(inp: dict):
    """The LCDM twin of an fRn1 cosmology as the f(R) dispersion emulators use it (Saved.predict's tb_twin: only inf['lin20'],
    inf['lin02'], the twin's linear dispersions at r = 300): from the dict's twin_* pieces; from an LCDM dict (the twin's own
    theory inputs) from its linear pieces. ptbb.velthr.model.Tables' expressions."""
    g = str(inp["gravity"])
    pre = "twin_" if g == "fRn1" else "lin_"
    u, su2 = float(inp["u"]), float(inp["twin_sigma_u2"] if g == "fRn1" else inp["sigma_u2"])
    r = np.asarray(inp["r_lin"], float)
    return SimpleNamespace(inf={"lin20": 2 * u ** 2 * (su2 - np.interp(R_Z, r, np.asarray(inp[pre + "psi_r"], float))),
                                "lin02": 2 * u ** 2 * (su2 - np.interp(R_Z, r, np.asarray(inp[pre + "psi_perp"], float))), "r": R_Z})
