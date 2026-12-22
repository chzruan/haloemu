# Copied from ptbackbone ptbb/tabemu/blocks.py (commit 2f4448a, sha256 52e1d448887c0d7b4db26467ea1ec5d8ab69484ae49c5fa0e93b1b2a18e89f6b) for haloemu's pt emulators
# (haloemu/properties/pt_backbone/tabemu_blocks.py; copied again on 2026-12-19 for the new redshifts: it replaces the copy of commit 2472e67, sha256 969c20e4b5dfc9a2308c5520f74031e5c5e96cdcf5edbaa8b76c8b7a3ca18140). Only the import lines marked below were changed (relative
# imports inside this subpackage); nothing else was edited. Origin: <data>/ptbackbone (branch xi-z0505-20261217).
# point_path, left_out, collect, cache_path and stacked read the files of ptbackbone's training campaigns (its data root): haloemu never calls them.
"""The blocks of the theory inputs that the table emulator emulates (plan reports/TABEMU_PLAN_20261118.md sections 3 and 5), and the
stacked arrays of the campaign's per-point files.

A block is one curve (or scalar) of the theory-inputs dict of ptbb.tabemu.exact:

    T_<n>:<i><j>      one upper-triangle entry of a lattice table T_<n> [5, 5, nr] on r_lat (n = Xi00, Xi10, Xi20, Xi02); the tables are
                      exactly symmetric and the entries of ZERO_T are identically zero (collection_check.json: one pattern at all 1648
                      points), so 12 + 8 + 5 + 5 = 30 entries are emulated. T_Xi00:00 is emulated as T - 1 (= xi of the matter-like
                      term: the constant would hide xi at large r in any relative measure).
    CT_<c>            the four independent counterterm tables on r_lat: Xi00, Xi10, Xi20_s0, Xi20_s2. The other two are exact copies:
                      CT_Xi02_s0 = CT_Xi20_s0, CT_Xi02_s2 = -CT_Xi20_s2 / 2 (ptbb.theory.lpt; checked at every point by collect()).
    lin_<q>           the linear pieces on r_lin: xi, xibar, psi_r, psi_perp
    lin_pk            the z = 0 LCDM linear P(k) on lin_k (the bias anchor's spectrum)
    sigma_u2, sigma_u2_lattice_deficit     scalars
  fRn1 only:
    fk_<q>_v          the f(k) linear pieces of route F1ir on r_lin: xibar, psi_r, psi_perp; fk_sigma_u2_v (scalar); fk_w on lin_k
    dTza_<n>:<i><j>   the non-zero upper-triangle entries of route F1za's Gaussian increments (n = Xi10, Xi20, Xi02): 5 + 4 + 4

Not emulated: the growth scalars D_ratio, f, aH, u (ptbb.emu.runtime.growth_factors(Omega_m): exact, 1 ms); the grids (the same
arrays at every point); dTir_* (a function of the fk pieces: ptbb.theory.fk_velocity.table_correction, as Tables.from_inputs
computes it); the LCDM twin's pieces twin_* of an fRn1 point (the LCDM emulator's lin_* and sigma_u2 at theta[:4], plan section 3);
za_check_* (diagnostics of the exact path).

USED: the blocks a consumer reads with the served bias vector beta = (1, b1, b2(b1), 0, 0) (ptbb.emu.thrbias.beta_of): the T and dTza
entries with both indices <= 2. The entries with a bs or b3 index never reach a final quantity; they are emulated all the same (the
dict has the consumers' full [5, 5, nr] arrays) and scored at the table level only.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .redshifts import tabemu_dir  # haloemu: relative import (the same function as ptbb/config.py)
from .source import load_config  # haloemu: relative import (haloemu's stand-in: it raises)
from . import tabemu_exact as exact  # haloemu: relative import

T_NAMES = exact.T_NAMES
ZA_NAMES = ("Xi10", "Xi20", "Xi02")
CT_EMULATED = ("Xi00", "Xi10", "Xi20_s0", "Xi20_s2")
ZERO_T = {"Xi00": ((2, 4), (3, 4), (4, 4)),
          "Xi10": ((1, 4), (2, 2), (2, 3), (2, 4), (3, 3), (3, 4), (4, 4)),
          "Xi20": ((0, 4), (1, 2), (1, 3), (1, 4), (2, 2), (2, 3), (2, 4), (3, 3), (3, 4), (4, 4)),
          "Xi02": ((0, 4), (1, 2), (1, 3), (1, 4), (2, 2), (2, 3), (2, 4), (3, 3), (3, 4), (4, 4))}
NONZERO_ZA = {"Xi10": ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2)),
              "Xi20": ((0, 0), (0, 1), (0, 2), (1, 1)),
              "Xi02": ((0, 0), (0, 1), (0, 2), (1, 1))}
UPPER = tuple((i, j) for i in range(5) for j in range(i, 5))
GRID_OF = {"lat": "r_lat", "lin": "r_lin", "k": "lin_k"}


def specs(gravity: str) -> list:
    """The blocks of a gravity, in a fixed order: dicts with name, key (of the theory-inputs dict), ij (the table entry or None), grid
    ('lat' | 'lin' | 'k' | 'scalar'), offset (subtracted before the transform) and used (a consumer reads it)."""
    out = []
    for n in T_NAMES:
        for ij in UPPER:
            if ij in ZERO_T[n]:
                continue
            out.append({"name": f"T_{n}:{ij[0]}{ij[1]}", "key": f"T_{n}", "ij": ij, "grid": "lat",
                        "offset": 1.0 if (n == "Xi00" and ij == (0, 0)) else 0.0, "used": max(ij) <= 2})
    for c in CT_EMULATED:
        out.append({"name": f"CT_{c}", "key": f"CT_{c}", "ij": None, "grid": "lat", "offset": 0.0, "used": True})
    for q in exact.LIN_NAMES:
        out.append({"name": f"lin_{q}", "key": f"lin_{q}", "ij": None, "grid": "lin", "offset": 0.0, "used": True})
    out.append({"name": "lin_pk", "key": "lin_pk", "ij": None, "grid": "k", "offset": 0.0, "used": True})
    out.append({"name": "sigma_u2", "key": "sigma_u2", "ij": None, "grid": "scalar", "offset": 0.0, "used": True})
    out.append({"name": "sigma_u2_lattice_deficit", "key": "sigma_u2_lattice_deficit", "ij": None, "grid": "scalar", "offset": 0.0, "used": False})
    if gravity == "fRn1":
        for q in ("xibar", "psi_r", "psi_perp"):
            out.append({"name": f"fk_{q}_v", "key": f"fk_{q}_v", "ij": None, "grid": "lin", "offset": 0.0, "used": True})
        out.append({"name": "fk_sigma_u2_v", "key": "fk_sigma_u2_v", "ij": None, "grid": "scalar", "offset": 0.0, "used": True})
        out.append({"name": "fk_w", "key": "fk_w", "ij": None, "grid": "k", "offset": 0.0, "used": False})
        for n in ZA_NAMES:
            for ij in NONZERO_ZA[n]:
                out.append({"name": f"dTza_{n}:{ij[0]}{ij[1]}", "key": f"dTza_{n}", "ij": ij, "grid": "lat", "offset": 0.0, "used": True})
    else:
        assert gravity == "LCDM", gravity
    return out


def names(gravity: str) -> list:
    return [s["name"] for s in specs(gravity)]


def value(inp: dict, s: dict) -> np.ndarray:
    """The block's curve [npts] (a scalar: [1]) of a theory-inputs dict, the offset subtracted."""
    v = inp[s["key"]]
    if s["ij"] is not None:
        v = v[s["ij"][0], s["ij"][1]]
    return np.atleast_1d(np.asarray(v, float)) - s["offset"]


def growth_scalars(omega_m: float, z: float = None) -> dict:
    """D_ratio, f, aH, u = aH f of the LCDM cosmology (ptbb.emu.runtime.growth_factors: what runtime.lpt_tables stores)."""
    from . import runtime as RT  # haloemu: relative import
    D, f, aH, _ = RT.growth_factors(float(omega_m), float(RT.Z_EXACT if z is None else z))
    return {"D_ratio": float(D), "f": float(f), "aH": float(aH), "u": float(aH * f)}


def assemble(gravity: str, theta, curves: dict, grids: dict, z: float = None) -> dict:
    """A theory-inputs dict (the keys the consumers read; ptbb.tabemu.exact's layout) from the blocks' curves {name: [npts]} (offsets
    still subtracted, as value() returns them) and the grids {r_lat, r_lin, lin_k}. The symmetric tables are filled on both
    triangles, the zero entries are zeros, the two dependent counterterm tables are the exact copies."""
    from . import runtime as RT  # haloemu: relative import
    th = np.asarray(theta, float).reshape(-1)
    z = float(RT.Z_EXACT if z is None else z)
    out = {"format": exact.FORMAT, "gravity": gravity, "theta": th.copy(), "z": z, "Omega_m": float(th[0]),
           "lin_k": grids["lin_k"], "r_lat": grids["r_lat"], "r_lin": grids["r_lin"], **growth_scalars(th[0], z)}
    nr = grids["r_lat"].size
    tabs = {f"T_{n}": np.zeros((5, 5, nr)) for n in T_NAMES}
    if gravity == "fRn1":
        out["logf_R0"] = float(th[4])
        out["fk_f_lcdm"] = out["f"]
        tabs.update({f"dTza_{n}": np.zeros((5, 5, nr)) for n in ZA_NAMES})
    for s in specs(gravity):
        if s["name"] not in curves:
            continue
        v = np.asarray(curves[s["name"]], float) + s["offset"]
        if s["ij"] is not None:
            i, j = s["ij"]
            tabs[s["key"]][i, j] = v
            tabs[s["key"]][j, i] = v
        elif s["grid"] == "scalar":
            out[s["key"]] = float(v[0])
        else:
            out[s["key"]] = v
    out.update(tabs)
    if "CT_Xi20_s0" in out:
        out["CT_Xi02_s0"] = out["CT_Xi20_s0"].copy()
    if "CT_Xi20_s2" in out:
        out["CT_Xi02_s2"] = -0.5 * out["CT_Xi20_s2"]
    return out


# ---------------------------------------------------------------- the campaign's files, stacked
def point_path(root: str, gravity: str, which: str, row: int) -> str:
    return os.path.join(root, tabemu_dir(), gravity, which, f"p{int(row):04d}.npz")


def left_out(root: str, gravity: str, which: str) -> np.ndarray:
    """Rows of a set that are left out of the stacked arrays: <root>/<folder>/design/left_out_<gravity>.json, {"<set>": [rows], "reason": ...}. No file: none.
    (2026-12-19: three f(R) training points at z = 0.505 that the exact code refuses, all outside the judged limits of the cosmology.)"""
    p = os.path.join(root, tabemu_dir(), "design", f"left_out_{gravity}.json")
    if not os.path.exists(p):
        return np.zeros(0, int)
    with open(p) as f:
        return np.asarray(json.load(f).get(which, []), int)


def collect(root: str, gravity: str, which: str, rows=None, verbose: bool = True) -> dict:
    """The points of one set ('train' | 'holdout') stacked: theta [n, d], Y:<block> [n, npts] for every block (offsets subtracted),
    the grids, the growth scalars [n, 4] (checked against growth_scalars), the switches of each point (k_rows_dropped, the zeroed
    tails as a json string; for fRn1 also the ZA build's) and, for fRn1, the LCDM twin's pieces. Every identity the emulated dict
    relies on is asserted at every point: the grids, the symmetry, the zero entries, the two dependent counterterm tables."""
    with np.load(os.path.join(root, tabemu_dir(), "design", f"design_{gravity}.npz")) as d:
        TH = np.asarray(d[which], float)
    rows = np.setdiff1d(np.arange(len(TH)), left_out(root, gravity, which)) if rows is None else np.asarray(rows, int)
    S = specs(gravity)
    z_folder = float(load_config()["simulation"]["redshift_exact"])
    Y = {s["name"]: [] for s in S}
    grids, gs, drop, tails, tw = None, [], [], [], {q: [] for q in ("xi", "xibar", "psi_r", "psi_perp", "sigma_u2")}
    za_drop, za_tails, extra = [], [], {"za_check_rel": [], "za_check_su2": []}
    for n, row in enumerate(rows):
        inp = exact.load(point_path(root, gravity, which, row))
        assert inp["gravity"] == gravity and np.array_equal(inp["theta"], TH[row]), (gravity, which, row)
        assert abs(float(inp["z"]) - z_folder) < 1e-9, f"{which}:{row}: z = {inp['z']}, the redshift in force is {z_folder}"
        g = {k: inp[k] for k in ("r_lat", "r_lin", "lin_k")}
        if grids is None:
            grids = g
        assert all(np.array_equal(g[k], grids[k]) for k in g), f"{which}:{row}: another grid"
        for name in T_NAMES:
            T = inp[f"T_{name}"]
            assert np.array_equal(T, np.swapaxes(T, 0, 1)), f"{which}:{row}: T_{name} is not symmetric"
            assert all((not np.any(T[i, j])) == ((i, j) in ZERO_T[name]) for i, j in UPPER), f"{which}:{row}: T_{name} zero pattern"
        assert np.array_equal(inp["CT_Xi02_s0"], inp["CT_Xi20_s0"]) and np.array_equal(inp["CT_Xi02_s2"], -0.5 * inp["CT_Xi20_s2"])
        if gravity == "fRn1":
            for name in ZA_NAMES:
                T = inp[f"dTza_{name}"]
                assert np.array_equal(T, np.swapaxes(T, 0, 1)), f"{which}:{row}: dTza_{name} is not symmetric"
                assert all(bool(np.any(T[i, j])) == ((i, j) in NONZERO_ZA[name]) for i, j in UPPER), f"{which}:{row}: dTza_{name} zero pattern"
            assert inp["fk_f_lcdm"] == inp["f"] or abs(inp["fk_f_lcdm"] / inp["f"] - 1) < 1e-10
            for q in ("xi", "xibar", "psi_r", "psi_perp", "sigma_u2"):
                tw[q].append(np.atleast_1d(inp[f"twin_{q}"]))
            for q in extra:
                extra[q].append(inp[q])
        for s in S:
            Y[s["name"]].append(value(inp, s))
        gr = growth_scalars(inp["Omega_m"], inp["z"])
        have = np.array([inp[k] for k in ("D_ratio", "f", "aH", "u")])
        assert np.allclose(have, [gr[k] for k in ("D_ratio", "f", "aH", "u")], rtol=1e-13, atol=0), f"{which}:{row}: growth scalars"
        gs.append(have)
        st = json.loads(inp["provenance"])["settings"]
        drop.append(int(st["k_rows_dropped"]))
        tails.append(json.dumps(st["zeroed_tails"]))
        if gravity == "fRn1":
            za_drop.append(int(st["za"]["k_rows_dropped"]))
            za_tails.append(json.dumps(st["za"]["zeroed_tails"]))
        if verbose and (n + 1) % 100 == 0:
            print(f"  {gravity} {which}: {n + 1} of {len(rows)}", flush=True)
    out = {"gravity": gravity, "set": which, "rows": rows, "theta": TH[rows], **grids, "growth": np.array(gs),
           "k_rows_dropped": np.array(drop), "zeroed_tails": np.array(tails),
           **{f"Y:{k}": np.array(v) for k, v in Y.items()}}
    if gravity == "fRn1":
        out.update({"za_k_rows_dropped": np.array(za_drop), "za_zeroed_tails": np.array(za_tails),
                    **{f"twin_{q}": np.array(v) for q, v in tw.items()}, **{q: np.array(v) for q, v in extra.items()}})
    return out


def cache_path(root: str, gravity: str, which: str) -> str:
    return os.path.join(root, tabemu_dir(), "emulator", "cache", f"{gravity}_{which}.npz")


def stacked(root: str, gravity: str, which: str, rebuild: bool = False, verbose: bool = True) -> dict:
    """collect() through a cache on the data root (<root>/tabemu/emulator/cache/<gravity>_<set>.npz, uncompressed; it can be deleted)."""
    p = cache_path(root, gravity, which)
    if not rebuild and os.path.exists(p):          # a stack made before the left-out list changed is built again
        with np.load(p, allow_pickle=False) as d, np.load(os.path.join(root, tabemu_dir(), "design", f"design_{gravity}.npz")) as des:
            rebuild = not np.array_equal(d["rows"], np.setdiff1d(np.arange(len(des[which])), left_out(root, gravity, which)))
    if rebuild or not os.path.exists(p):
        out = collect(root, gravity, which, verbose=verbose)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + ".tmp.npz"
        np.savez(tmp, **out)
        os.replace(tmp, p)
    with np.load(p, allow_pickle=False) as d:
        return {k: (str(d[k]) if d[k].dtype.kind in "US" and d[k].ndim == 0 else d[k]) for k in d.files}
