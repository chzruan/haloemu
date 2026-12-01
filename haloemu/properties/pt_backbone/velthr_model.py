# Copied from ptbackbone ptbb/velthr/model.py (branch velthr-m10-grid59-20261121, commit 0f0c682, sha256 999014c7e3dc63122e037f7672271bf539f001f73c3446f947fa6c6060043083) for haloemu's pt threshold velocity emulators
# (haloemu/properties/pt_backbone/velthr_model.py; the transplant of the m10 emulator velthr-m10-v6-grid59, 2026-11-23). Only the import lines marked below were changed (relative
# imports inside this subpackage); nothing else was edited. Origin: <data>/scratch/ptbackbone-m10grid59-20261121
# (a worktree of ptbackbone).
# Tables.load reads ptbackbone's stored tables of one simulation (its data root): haloemu never calls it. haloemu builds the tables
# at any theta in haloemu.properties.pt_backbone.velocity: from the table emulator's inputs with Tables.from_inputs (the default),
# or at run time with tables_from_arrays (which mirrors the Tables.load of commit 93997be). fit_far_line is the training side of
# the straight-line correction; haloemu uses far_factor only (through compose and compose_pairs).
"""The perturbative pieces of the velocity emulator on the mixed37 bins: the lattice LPT tables of a cosmology (bin averages,
r^2-weighted), the one-loop backbone of ptbb.emu.velpt, the linear-theory moments, the reference and the scale S.

    m10_PT  = [(1 + eps) beta T10 beta + alpha10 C10] / Xi00_PT,  Xi00_PT = beta T00 beta + alpha0 C00     (alpha_AB = alpha0)
    c20_PT  = [beta T20 beta + a_s0 C20_s0 + a_s2 C20_s2 - Z20_ij + (p_i + p_j)] / Xi00_PT - m10_PT^2        (ptbb.emu.velpt, 'wtd')
              Z20_ij = beta T20(r_inf) beta / Xi00_PT(r_inf) - 2u^2 (sigma_u^2 - psi_r(r_inf)), r_inf = 300 (the UV zero-lag
              constant of the one-loop prediction beyond linear theory, removed analytically); p_i a plateau per level; the m10
              nuisance (eps, alpha10) from m10's own stage 1. nuis = (eps, alpha10, a_s0, a_s2, p[28]) (velthr-c20-v1), or with a_s0
              per level, a_s0 -> (a_s0,i + a_s0,j) / 2 (v2, Settings.counterterm "level_s0"): (eps, alpha10, a_s0[28], a_s2, p[28]).
    c20_lin = 2u^2 <sigma_u^2 - psi_r>   (v4, Settings.lin_plateau False: no plateaus; review of v4, physics nit). v1-v3:
    c20_lin = 2u^2 <sigma_u^2 - psi_r> + (p_i + p_j) / (1 + b_i b_j <xi_lin>)   (2026-11-14, before any D fit: the plan's linear term
              plus the fitted zero-lag plateaus, pair-weighted like m10_lin. Without them M_ref stepped by the plateau, 2-15 % of c20,
              inside the window 32-40; with them the reference is within 0.2-2.5 % of the training data at 35-57 h^-1 Mpc in every
              class, while the one-loop c20 of sparse pairs is negative at 8-10 h^-1 Mpc through m10_PT^2)
    m10_lin = -(2/3) u <r xibar_lin> (b_i + b_j)/2 / (1 + b_i b_j <xi_lin>)   (pair-weighted like the data; negative and bounded
                                                                               wherever xi_lin > 0, i.e. inside the blend window)
    c20_lin = 2 u^2 <sigma_u^2 - psi_r>,  c02_lin = 2 u^2 <sigma_u^2 - psi_perp>
    M_ref   = w M_PT + (1 - w) M_lin;     S_m10 = u sigma_u,  S_c20 = S_c02 = 2 u^2 sigma_u^2
For fRn1 the tables carry the f(R) linear growth D(k) in P_L but the LCDM scalar f in the velocity terms; with route="F1" (the user's
choice, 2026-11-13) the velocity tables get the linear-order f(k) correction of ptbb.theory.fk_velocity (fk_velocity.h5 beside the
tables, scripts/vel_fk_tables.py) and the linear pieces (the zero-lag constants, M_lin, sigma_u^2 and so S) are the f(k) ones; route
"F1ir" (velthr v2, review 2026-11-14) the same with the increments IR-damped like the tables' own linear term (fk_velocity_ir.h5).
The one-loop terms keep the scalar f (a first-order error, see ptbb.theory.fk_velocity); under F1 / F1ir only m10 is complete (the
c20 / c02 Gaussian entries with b1 still carry the scalar f: Tables.scale refuses them). Route "F1za" (2026-11-14, for c20 / c02):
the Xi10 / Xi20 / Xi02 tables get the Gaussian (Zel'dovich-level, resummed) f(k) increments of ptbb.theory.fk_za (fk_za.h5) in place
of the linear ones (every term built from linear fields carries f(k) / f on its velocity legs; the one-loop terms keep the scalar f);
M_lin, S and the zero-lag constants use F1ir's f(k) linear pieces (fk_velocity_ir.h5).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import h5py
import numpy as np

from .pieces import theory_table_dir  # haloemu: relative import (the same function as ptbb/config.py)
from .thrbias import beta_of  # haloemu: relative import
from .smallscale_model import binavg, taper, w_blend  # noqa: F401  (re-exported for the scripts)  # haloemu: relative import

R_Z = 300.0
DATA_ROOT = "<data>/ptbackbone_explore"


@dataclass
class Tables:
    """Bin-averaged lattice tables on `edges`: T [name] [5, 5, nb], CT [name] [nb]; linear pieces; u = aHf, su2 = sigma_u^2."""
    path: str
    u: float
    su2: float
    T: dict
    CT: dict
    inf: dict
    lin: dict
    route: str = "F0"

    @classmethod
    def load(cls, gravity: str, imodel: int, edges: np.ndarray, npts: int = 41, data_root: str = DATA_ROOT, route: str = "F1") -> "Tables":
        p = os.path.join(data_root, "theory", theory_table_dir(gravity, imodel, "lcdm" if gravity == "LCDM" else "fR"), "z0.25",
                         "lpt_tables.h5")
        with h5py.File(p, "r") as f:
            cos = json.loads(f.attrs["cosmology"])
            rt = f["lattice/r"][...]
            Tf = {n: f[f"lattice/T/{n}"][...] for n in ("Xi00", "Xi10", "Xi20", "Xi02")}
            CTf = {c: f[f"lattice/CT/{c}"][...] for c in ("Xi00", "Xi10", "Xi20_s0", "Xi20_s2", "Xi02_s0", "Xi02_s2")}
            L = {k: f[f"linear/{k}"][...] for k in ("r", "xi", "xibar", "psi_r", "psi_perp")}
            su2 = float(f["linear"].attrs["sigma_u2"])
        u = float(cos["aHf"]) if "aHf" in cos else float(cos["aH"]) * float(cos["f"])
        assert route in ("F0", "F1", "F1ir", "F1za"), route
        pc = dT_za = None
        if gravity != "LCDM" and route != "F0":
            fk = os.path.join(os.path.dirname(p), {"F1": "fk_velocity.h5", "F1ir": "fk_velocity_ir.h5", "F1za": "fk_velocity_ir.h5"}[route])
            with h5py.File(fk, "r") as f:
                pc = {k: (f[k][...] if f[k].shape else float(f[k][()])) for k in f.keys()}
                assert bool(pc.get("ir", 0)) == (route in ("F1ir", "F1za")), (fk, pc.get("ir"))
            if route == "F1za":
                fz = os.path.join(os.path.dirname(p), "fk_za.h5")
                with h5py.File(fz, "r") as f:
                    assert np.array_equal(f["r"][...], rt) and abs(float(f["u"][()]) / u - 1) < 1e-12, fz
                    assert json.loads(f.attrs["cosmology"]) == cos, f"{fz}: its cosmology is not the LPT tables' (code review 2026-11-14 C6)"
                    dT_za = {n: f[n][...] for n in ("Xi10", "Xi20", "Xi02")}
            p = p + f" + {os.path.basename(fk) if route != 'F1za' else 'fk_velocity_ir.h5 + fk_za.h5'} ({route})"
        return cls.assemble(p, gravity, route, edges, npts, u, rt, Tf, CTf, L, su2, pc, dT_za)

    @classmethod
    def from_inputs(cls, inp: dict, edges: np.ndarray, npts: int = 41, route: str = "F1ir") -> "Tables":
        """The tables of one cosmology from its theory inputs (ptbb.tabemu.exact.theory_inputs, or their emulation: the same keys)
        instead of the stored files; the same assembly as load() (the f(k) increments, the bin averages, the r = 300 constants, the
        linear dispersions). route: the f(R) route of the moment (m10: F1ir; c20, c02: F1za; ignored for LCDM, as in load()); route
        "F1" (the linear increments without IR damping) has no theory inputs."""
        gravity = str(inp["gravity"])
        rt = np.asarray(inp["r_lat"], float)
        Tf = {n: np.asarray(inp[f"T_{n}"], float) for n in ("Xi00", "Xi10", "Xi20", "Xi02")}
        CTf = {c: np.asarray(inp[f"CT_{c}"], float) for c in ("Xi00", "Xi10", "Xi20_s0", "Xi20_s2", "Xi02_s0", "Xi02_s2")}
        L = {"r": np.asarray(inp["r_lin"], float), **{k: np.asarray(inp[f"lin_{k}"], float) for k in ("xi", "xibar", "psi_r", "psi_perp")}}
        su2, u = float(inp["sigma_u2"]), float(inp["u"])
        assert route in ("F0", "F1", "F1ir", "F1za"), route
        pc = dT_za = None
        label = f"theory inputs ({gravity}, theta {np.asarray(inp['theta'], float).tolist()})"
        if gravity != "LCDM" and route != "F0":
            if route == "F1":
                raise ValueError("route F1 (the linear increments without IR damping) is not in the theory inputs: F1ir or F1za")
            # the content of fk_velocity_ir.h5 that load() uses: the scalar-f pieces are the tables' own linear pieces (the same P_L)
            pc = {"r": L["r"], "xibar_0": L["xibar"], "psi_r_0": L["psi_r"], "psi_perp_0": L["psi_perp"], "sigma_u2_0": su2, "ir": 1,
                  **{f"{k}_v": np.asarray(inp[f"fk_{k}_v"], float) for k in ("xibar", "psi_r", "psi_perp")},
                  "sigma_u2_v": float(inp["fk_sigma_u2_v"])}
            if route == "F1za":
                dT_za = {n: np.asarray(inp[f"dTza_{n}"], float) for n in ("Xi10", "Xi20", "Xi02")}
                assert all(v.shape == Tf[n].shape for n, v in dT_za.items()), "the F1za increments are not on the tables' r"
            label += f" + {'fk_ir' if route != 'F1za' else 'fk_ir + fk_za'} ({route})"
        return cls.assemble(label, gravity, route, edges, npts, u, rt, Tf, CTf, L, su2, pc, dT_za)

    @classmethod
    def assemble(cls, p: str, gravity: str, route: str, edges: np.ndarray, npts: int, u: float, rt: np.ndarray, Tf: dict, CTf: dict, L: dict,
                 su2: float, pc: dict = None, dT_za: dict = None) -> "Tables":
        """The shared assembly of load() and from_inputs(): unbinned lattice tables Tf [name] [5, 5, nr], CTf [name] [nr] on rt, the
        linear pieces L (r, xi, xibar, psi_r, psi_perp) and sigma_u^2 -> the f(k) correction of an f(R) cosmology (pc: the linear
        pieces of ptbb.theory.fk_velocity, '_0' scalar f and '_v' f(k); dT_za: the Gaussian increments of route F1za), the bin averages
        on `edges`, the constants at R_Z and the linear moments. Tf and L are not modified."""
        Tf, L = dict(Tf), dict(L)
        assert rt[-1] >= R_Z and L["r"][-1] >= R_Z
        assert route in ("F0", "F1", "F1ir", "F1za"), route
        self_route = route if gravity != "LCDM" else "F0"
        if self_route != "F0":
            from .theory_fk_velocity import table_correction  # haloemu: relative import
            assert abs(pc["sigma_u2_0"] / su2 - 1) < 1e-6 and np.allclose(pc["r"], L["r"])
            dT = dT_za if route == "F1za" else table_correction(pc, rt, u)
            for n in ("Xi10", "Xi20", "Xi02"):
                Tf[n] = Tf[n] + dT[n]
            L.update({"xibar": pc["xibar_v"], "psi_r": pc["psi_r_v"], "psi_perp": pc["psi_perp_v"]})
            su2 = float(pc["sigma_u2_v"])
        T = {n: binavg(rt, v, edges, npts) for n, v in Tf.items()}
        CT = {c: binavg(rt, v, edges, npts) for c, v in CTf.items()}
        at = lambda t: np.array([[np.interp(R_Z, rt, t[i, j]) for j in range(5)] for i in range(5)])  # noqa: E731
        inf = {"T00": at(Tf["Xi00"]), "T20": at(Tf["Xi20"]), "T02": at(Tf["Xi02"]), "C00": float(np.interp(R_Z, rt, CTf["Xi00"])),
               "r": R_Z, "lin20": 2 * u ** 2 * (su2 - np.interp(R_Z, L["r"], L["psi_r"])),
               "lin02": 2 * u ** 2 * (su2 - np.interp(R_Z, L["r"], L["psi_perp"]))}
        lin = {"rxibar": binavg(L["r"], L["r"] * L["xibar"], edges, npts), "xi": binavg(L["r"], L["xi"], edges, npts),
               "c20": binavg(L["r"], 2 * u ** 2 * (su2 - L["psi_r"]), edges, npts),
               "c02": binavg(L["r"], 2 * u ** 2 * (su2 - L["psi_perp"]), edges, npts)}
        return cls(p, u, su2, T, CT, inf, lin, self_route)

    def scale(self, moment: str) -> float:
        if moment != "m10" and self.route in ("F1", "F1ir"):
            raise NotImplementedError("route F1 / F1ir corrects only the (1, 1) entry of Xi20 / Xi02; c20 / c02 need the Gaussian "
                                      "increments: route F1za (physics review 2026-11-14, finding 3)")
        return self.u * np.sqrt(self.su2) if moment == "m10" else 2.0 * self.u ** 2 * self.su2


def parts10(tb: Tables, b1E, alpha0, pi, pj):
    """Xi00_PT, beta T10 beta [pair, nb] and C10 [nb] (the pieces the m10 nuisance multiplies)."""
    beta = beta_of(b1E)
    X00 = np.einsum("pi,ijr,pj->pr", beta[pi], tb.T["Xi00"], beta[pj]) + float(alpha0) * tb.CT["Xi00"][None]
    B10 = np.einsum("pi,ijr,pj->pr", beta[pi], tb.T["Xi10"], beta[pj])
    return X00, B10, tb.CT["Xi10"]


NL = 28
N_M10 = 2                    # (eps, alpha10) lead the nuisance vector of every moment (v1-v4; v5: eps and alpha10's coefficients)


def level_basis(kind: str, lgn=None) -> np.ndarray:
    """[level, q]: a per-level nuisance x_l = sum_q B_lq c_q. 'shared' one value for all levels; 'level' one per level (the identity);
    'polyD' (v5, review of v4 P-1 / P-8) Legendre polynomials of degree 0 ... D in lg n scaled to [-1, 1] over the 28 levels (nested
    samples share most of their haloes, so a counterterm or plateau cannot jump from one level to the next)."""
    if kind == "shared":
        return np.ones((NL, 1))
    if kind == "level":
        return np.eye(NL)
    assert kind.startswith("poly"), kind
    lgn = np.asarray(lgn, float)
    assert lgn.size == NL, "a polynomial basis needs the 28 levels' lg n"
    x = 2 * (lgn - lgn.min()) / (lgn.max() - lgn.min()) - 1
    return np.polynomial.legendre.legvander(x, int(kind[4:]))


@dataclass(frozen=True)
class Layout:
    """The nuisance vector of a moment. m10: (eps, alpha10's coefficients [q_a]); c20 / c02: (eps, alpha10's coefficients, a_s0's
    parameters [q_s], a_s2, the plateaus' coefficients [q_p]). Each per-level quantity is x_l = sum_q B_lq c_q (level_basis); a pair
    takes (x_i + x_j) / 2 for alpha10 and a_s0, x_i + x_j for the plateau. s0 'structured' (the v4 candidate): (a0, a1, c), see
    a_s0_pairs. The v1-v4 vectors are this layout with a10 'shared' and plat 'level' (s0 from Settings.counterterm), so they decode
    exactly as before."""
    moment: str
    a10: str = "shared"
    s0: str = "shared"
    plat: str = "level"
    lgn: tuple = ()

    @classmethod
    def of(cls, st, lgn=None) -> "Layout":
        """The layout of a Settings record (lgn: the 28 levels' lg n, needed by a polynomial basis; default from the bundle's grid)."""
        s0 = {"shared": "shared", "level_s0": "level", "structured": "structured"}.get(st.counterterm, st.counterterm)
        a10 = getattr(st, "alpha10_basis", "shared")
        if lgn is None and any(k.startswith("poly") for k in (a10, s0, st.plateau)):
            lgn = levels_lgn()
        return cls(st.moment, a10, s0, st.plateau, tuple(float(x) for x in np.asarray(lgn if lgn is not None else (), float)))

    @classmethod
    def legacy(cls, moment: str, nuis) -> "Layout":
        """The v1-v4 layout from a vector's length (callers that pass no layout)."""
        n = np.size(nuis)
        if moment == "m10" or n == N_M10:
            return cls("m10")
        s0 = {N_M10 + 2 + NL: "shared", N_M10 + 4 + NL: "structured", N_M10 + 2 * NL + 1: "level"}[n]
        return cls(moment, "shared", s0, "level")

    def B(self, kind) -> np.ndarray:
        return level_basis(kind, self.lgn if self.lgn else None)

    def nq(self, kind) -> int:
        return 3 if kind == "structured" else self.B(kind).shape[1]

    def slices(self) -> dict:
        na = self.nq(self.a10)
        out = {"eps": slice(0, 1), "a10": slice(1, 1 + na)}
        if self.moment == "m10":
            out["size"] = 1 + na
            return out
        ns, npl = self.nq(self.s0), self.nq(self.plat)
        o = 1 + na
        out.update({"s0": slice(o, o + ns), "as2": slice(o + ns, o + ns + 1), "plat": slice(o + ns + 1, o + ns + 1 + npl),
                    "m10": slice(0, 1 + na), "size": o + ns + 1 + npl})
        return out

    def expand(self, kind, c) -> np.ndarray:
        """Per-level values of a block's coefficients. 'level' returns them as they are, so that one NaN level stays one NaN level
        (review of v5, B-2: the identity product spread it to all 28)."""
        c = np.asarray(c, float)
        return c.copy() if kind == "level" else self.B(kind) @ c

    def alpha10_levels(self, nuis) -> np.ndarray:
        return self.expand(self.a10, np.asarray(nuis, float)[self.slices()["a10"]])

    def plateau_levels(self, nuis) -> np.ndarray:
        return self.expand(self.plat, np.asarray(nuis, float)[self.slices()["plat"]])

    def plateau_constant(self) -> np.ndarray:
        """The plateau coefficients of p_l = 1 at every level (the constant of the large-r asymptote; review of v4 P-3)."""
        Bp = self.B(self.plat)
        c = np.linalg.lstsq(Bp, np.ones(NL), rcond=None)[0]
        assert np.allclose(Bp @ c, 1.0)
        return c


_LGN = None


def levels_lgn() -> np.ndarray:
    """The 28 trained levels' lg n (ptbb.velthr.data.grid, read once)."""
    global _LGN
    if _LGN is None:
        from . import velthr_source as data  # haloemu: relative import (haloemu's stand-in for ptbb.velthr.data: the grid only)
        _LGN = np.asarray(data.grid()["lgn"], float)
    return _LGN


def _layout(moment, nuis, layout):
    return layout if layout is not None else Layout.legacy(moment, nuis)


def m10_pt(tb: Tables, b1E, alpha0, nuis, pi, pj, layout: Layout = None):
    """m10_PT [pair, nb]; alpha10 per pair (a_i + a_j) / 2 of the layout's basis (v1-v4: one alpha10). Without a layout only a v1-v4
    vector is accepted (an m10 one, or a c20 / c02 one whose first N_M10 entries are m10's); a v5 vector (a polynomial alpha10) needs its
    layout (review of v5, B-1: it was silently read as one shared alpha10)."""
    nuis = np.asarray(nuis, float)
    if layout is None and nuis.size not in (N_M10, N_M10 + 2 + NL, N_M10 + 4 + NL, N_M10 + 2 * NL + 1):
        raise ValueError(f"an m10 nuisance vector of length {nuis.size} is not a v1-v4 layout: pass its Layout (Layout.of(settings))")
    L = _layout("m10", nuis[:N_M10] if layout is None else nuis, layout)
    eps = float(nuis[0])
    al = L.alpha10_levels(nuis)
    X00, B10, C10 = parts10(tb, b1E, alpha0, pi, pj)
    return ((1.0 + eps) * B10 + (0.5 * (al[pi] + al[pj]))[:, None] * C10[None]) / X00


def m10_lin(tb: Tables, b1E, pi, pj):
    bi, bj = np.asarray(b1E)[pi][:, None], np.asarray(b1E)[pj][:, None]
    return -(2.0 / 3.0) * tb.u * tb.lin["rxibar"][None] * 0.5 * (bi + bj) / (1.0 + bi * bj * tb.lin["xi"][None])


def parts2(tb: Tables, b1E, alpha0, pi, pj, moment="c20"):
    """Xi00_PT [pair, nb], beta T beta [pair, nb] of Xi20 (c20) / Xi02 (c02), Z [pair], the counterterm shapes C_s0, C_s2 [nb]."""
    n = {"c20": "Xi20", "c02": "Xi02"}[moment]
    beta = beta_of(b1E)
    X00 = np.einsum("pi,ijr,pj->pr", beta[pi], tb.T["Xi00"], beta[pj]) + float(alpha0) * tb.CT["Xi00"][None]
    B = np.einsum("pi,ijr,pj->pr", beta[pi], tb.T[n], beta[pj])
    X00i = np.einsum("pi,ij,pj->p", beta[pi], tb.inf["T00"], beta[pj]) + float(alpha0) * tb.inf["C00"]
    Z = np.einsum("pi,ij,pj->p", beta[pi], tb.inf["T" + n[2:]], beta[pj]) / X00i - float(tb.inf["lin" + n[2:]])
    return X00, B, Z, tb.CT[f"{n}_s0"], tb.CT[f"{n}_s2"]


def split2(nuis, layout: Layout = None):
    """(m10 nuisance, a_s0 parameters, a_s2, plateaus [28]) of a c20 / c02 nuisance vector. a_s0 parameters: [28] per level (one a_s0:
    all equal), or (a0, a1, c) structured; the m10 part as stored (its layout's coefficients). Without a layout the v1-v4 lengths:
    4 + 28 one a_s0, 3 + 56 one per level, 6 + 28 structured."""
    nuis = np.asarray(nuis, float)
    L = _layout("c20", nuis, layout)
    sl = L.slices()
    s0 = nuis[sl["s0"]] if L.s0 == "structured" else L.expand(L.s0, nuis[sl["s0"]])
    return nuis[sl["m10"]], s0, float(nuis[sl["as2"]][0]), L.plateau_levels(nuis)


def a_s0_pairs(nuis, b1E, Z, u, pi, pj, layout: Layout = None) -> np.ndarray:
    """a_s0 per pair [pair]: (a0_i + a0_j) / 2 of the per-level values (one shared value, one per level, or a polynomial in lg n);
    structured a0 + a1 (b1L_i + b1L_j) / 2 - c Z_ij / u^2 (the loop zero-lag K (1 + xi_ZA) of the tables, of which the constant Z
    removes only K: review 2026-11-14 B3; C_s0 ~ u^2 xi_zel)."""
    nuis = np.asarray(nuis, float)
    L = _layout("c20", nuis, layout)
    _, a0, _, _ = split2(nuis, L)
    if L.s0 == "structured":
        b1L = np.asarray(b1E, float) - 1.0
        return a0[0] + a0[1] * 0.5 * (b1L[pi] + b1L[pj]) - a0[2] * np.asarray(Z, float) / u ** 2
    return 0.5 * (a0[pi] + a0[pj])


def c20_pt(tb: Tables, b1E, alpha0, nuis, pi, pj, layout: Layout = None):
    L = _layout("c20", nuis, layout)
    n10, _, a2, p = split2(nuis, L)
    X00, B, Z, C0, C2 = parts2(tb, b1E, alpha0, pi, pj, "c20")
    m10 = m10_pt(tb, b1E, alpha0, n10, pi, pj, Layout("m10", L.a10, lgn=L.lgn))
    a0p = a_s0_pairs(nuis, b1E, Z, tb.u, pi, pj, L)
    return (B + a0p[:, None] * C0[None] + a2 * C2[None] - Z[:, None] + (p[pi] + p[pj])[:, None]) / X00 - m10 ** 2


def c20_lin(tb: Tables, b1E, pi, pj, nuis, plateau: bool = True, layout: Layout = None):
    """2u^2 <sigma_u^2 - psi_r>, plus the plateaus pair-weighted (v1-v3; v4 plateau=False, review 2026-11-14 B2)."""
    base = np.broadcast_to(tb.lin["c20"][None], (np.size(pi), tb.lin["c20"].size))
    if not plateau:
        return base.copy()
    p = split2(nuis, layout)[3]
    bi, bj = np.asarray(b1E)[pi][:, None], np.asarray(b1E)[pj][:, None]
    return base + (p[pi] + p[pj])[:, None] / (1.0 + bi * bj * tb.lin["xi"][None])


def c02_pt(tb: Tables, b1E, alpha0, nuis, pi, pj, layout: Layout = None):
    """c02_PT [pair, nb] (2026-11-16): [beta T02 beta + a_s0,ij C02_s0 + a_s2 C02_s2 - Z02_ij + p_i + p_j] / Xi00_PT; no m10^2 term, the
    transverse mean being zero. The nuisance vector has c20's layout (its leading m10 entries unused)."""
    L = _layout("c20", nuis, layout)
    _, _, a2, p = split2(nuis, L)
    X00, B, Z, C0, C2 = parts2(tb, b1E, alpha0, pi, pj, "c02")
    a0p = a_s0_pairs(nuis, b1E, Z, tb.u, pi, pj, L)
    return (B + a0p[:, None] * C0[None] + a2 * C2[None] - Z[:, None] + (p[pi] + p[pj])[:, None]) / X00


def c02_lin(tb: Tables, b1E, pi, pj, nuis, plateau: bool = True, layout: Layout = None):
    """2u^2 <sigma_u^2 - psi_perp>, plus the plateaus pair-weighted if plateau (c20_lin's form; c02 uses plateau=False)."""
    base = np.broadcast_to(tb.lin["c02"][None], (np.size(pi), tb.lin["c02"].size))
    if not plateau:
        return base.copy()
    p = split2(nuis, layout)[3]
    bi, bj = np.asarray(b1E)[pi][:, None], np.asarray(b1E)[pj][:, None]
    return base + (p[pi] + p[pj])[:, None] / (1.0 + bi * bj * tb.lin["xi"][None])


LIN_KEY = {"c20": "lin20", "c02": "lin02"}       # Tables.inf's linear dispersion at r_inf of each dispersion (the f(R) plateau shift)


def pt(moment: str, tb: Tables, b1E, alpha0, nuis, pi, pj, layout: Layout = None):
    return {"m10": m10_pt, "c20": c20_pt, "c02": c02_pt}[moment](tb, b1E, alpha0, nuis, pi, pj, layout)


def lin(moment: str, tb: Tables, b1E, pi, pj, nuis=None, plateau: bool = True, layout: Layout = None):
    """M_lin [pair, nb]; nuis: the backbone nuisance (c20 / c02: its plateaus enter unless plateau=False; m10: unused)."""
    if moment == "m10":
        return m10_lin(tb, b1E, pi, pj)
    return {"c20": c20_lin, "c02": c02_lin}[moment](tb, b1E, pi, pj, nuis, plateau, layout)


def ref_pt(moment: str, tb: Tables, b1E, alpha0, nuis, pi, pj, st, layout: Layout = None, pt_fitted=None):
    """The M_PT inside the reference's window: with the backbone nuisance (Settings.ref_nuisance 'fitted', v1-v4) or with it set to
    zero (v5 m10 'zero', review of v4 P-10: the emulated nuisance then cannot reach the window, 16-40 h^-1 Mpc)."""
    if getattr(st, "ref_nuisance", "fitted") == "fitted":
        return pt_fitted if pt_fitted is not None else pt(moment, tb, b1E, alpha0, nuis, pi, pj, layout)
    assert st.ref_nuisance == "zero", st.ref_nuisance
    return pt(moment, tb, b1E, alpha0, np.zeros(np.size(nuis)), pi, pj, layout)


FAR_R0 = 43.0     # the lower end of the backbone fit (Settings.fit_backbone[0]): the far correction's line starts here


def far_factor(st, r: np.ndarray, lgn_sparser: np.ndarray) -> np.ndarray:
    """[pair, nb] the factor on M_PT of the hand-over (Settings.far_line = (r0, c0, c1, c2); () -> 1): 1 / (1 - s (r - r0) / 100) above
    r0, s = c0 + c1 l + c2 l^2 with l = lg n + 4 of the pair's sparser level (lgn_sparser [pair]). Found 2026-11-22/23: the own-fit
    backbone's residual (PT - data) / |data| is, on average over the training cosmologies, a straight line in r from r0 whose slope
    depends on the density (scripts/vel_m10_backbone_residual_pattern.py, vel_m10_backbone_linear_correction.py)."""
    fl = tuple(getattr(st, "far_line", ()) or ())
    lg = np.asarray(lgn_sparser, float) + 4.0
    if not fl:
        return np.ones((lg.size, np.size(r)))
    r0, c0, c1, c2 = fl
    s = c0 + c1 * lg + c2 * lg ** 2
    return 1.0 / (1.0 - s[:, None] * np.clip(np.asarray(r, float) - r0, 0.0, None)[None] / 100.0)


def fit_far_line(pts, datas, supports, r: np.ndarray, lgn_sparser: np.ndarray, r0: float = FAR_R0) -> tuple:
    """Settings.far_line = (r0, c0, c1, c2) from the own-fit backbones pts and the data [cosmology][pair, nb] of the training
    cosmologies: x = (PT - data) / |data| on the supported cells, its mean over the cosmologies per pair, each pair's slope of a line
    through zero at r0 (per 100 h^-1 Mpc, bins above r0), and the least-squares quadratic of the slopes in lg n + 4 of the sparser
    level (pairs no cosmology measures above r0 are left out)."""
    big = np.asarray(r, float) > r0
    t = (np.asarray(r, float)[big] - r0) / 100.0
    with np.errstate(invalid="ignore", divide="ignore"):
        X = np.array([np.where(s & np.isfinite(d), (p - d) / np.abs(d), np.nan)[:, big] for p, d, s in zip(pts, datas, supports)])
        n = np.isfinite(X).sum(0)
        mu = np.where(n > 0, np.nansum(X, 0) / np.maximum(n, 1), np.nan)
    ok = np.isfinite(mu)
    den = (ok * t[None] ** 2).sum(1)
    use = den > 0
    slope = np.where(ok, mu, 0.0)[use] @ t / den[use]
    lg = np.asarray(lgn_sparser, float)[use] + 4.0
    c = np.linalg.lstsq(np.c_[np.ones(lg.size), lg, lg ** 2], slope, rcond=None)[0]
    return (float(r0), float(c[0]), float(c[1]), float(c[2]))


def reference(pt: np.ndarray, lin: np.ndarray, r: np.ndarray, window) -> np.ndarray:
    """M_ref = w M_PT + (1 - w) M_lin, w at the bin centres r (0 below window[0], 1 above window[1]); an empty window: M_lin (c20,
    2026-11-14: the one-loop c20 then enters only through the hand-over taper)."""
    if window is None or len(window) == 0:
        return np.array(lin, dtype=float, copy=True)
    w = w_blend(r, window)
    return w[None] * pt + (1.0 - w[None]) * lin
