#!/usr/bin/env python3
"""The halo side of the exact theory at one cosmology: mass-bin tables of the pair density and of the eight velocity moments,
from the released emulators (this module uses haloemu, hence JAX).

It is the halo model of the galaxy velocity tests (code
halo_model_m40_m22_m04.halo_tables8, halo_model_c20_c02.zero_corners / classify / annyun_inputs, halo_model_pairtypes.MassFunction,
hod_vel_pt.bilinear / mixed / cube_of), written for any cosmology instead of a named simulation suite. The formulae are theirs:

  thresholds   the 28 trained density-threshold samples, plus samples at 0.05-dex mass edges beyond the trained edge down to
               lg n = -7.38 (window "full"); for all pairs: m10, m20, m02, m30, m12, m40, m22, m04 on the 59 shells from ONE call
               of vel_nbar_pt_m40_m22_m04 (it returns the lower moments it is built on), and 1 + xi_hh from xi_hh_nbar_pt;
  mass bins    the four-corner difference of the pair sums N = n n (1 + xi), N m10, ..., N m04, bilinear in (lg n_1, lg n_2) to
               the mass edges; a threshold cell inside its minimum pair separation counts as ZERO PAIRS (the corner rule);
               an edge denser than the densest sample or sparser than the sparsest one reads that sample;
  central moments of each pair of bins from the bin's own sums.

ONE DIFFERENCE from those tests: 1 + xi_hh is the POINT value at the centre of each shell, not the average over the shell,
because the streaming integral reads the tables as functions of r. The velocity moments are the emulators' shell averages,
assigned to the shell centres.
"""
from __future__ import annotations

import os
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np  # noqa: E402

import fm_contract as F  # noqa: E402

LABEL4 = "vel_nbar_pt_m40_m22_m04"
LOGM_CONT, LOGM_BOUND = 15.3, 15.5
R_FLOOR, R_MAX_SOURCE = 0.5, 154.0
VAR_FILL = 300.0 ** 2          # c20, c02 of cells that carry no pairs (never used by the sums)


# ------------------------------------------------------------------ small helpers (copies, see the module text)
def bilinear(cube, nodes, x1, x2):
    """Bilinear interpolation of cube [n_node, n_node, n_r] (nodes: lg n, strictly decreasing) at paired coordinates."""
    asc = np.asarray(nodes, float)[::-1]

    def bracket(x):
        j = np.clip(np.searchsorted(asc, x, side="right") - 1, 0, asc.size - 2)
        t = np.clip((x - asc[j]) / (asc[j + 1] - asc[j]), 0.0, 1.0)
        lo = asc.size - 1 - j
        return lo, lo - 1, t

    s1, d1, t1 = bracket(np.asarray(x1, float))
    s2, d2, t2 = bracket(np.asarray(x2, float))
    vals = np.stack([cube[s1, s2], cube[d1, s2], cube[s1, d2], cube[d1, d2]])
    w = np.stack([(1 - t1) * (1 - t2), t1 * (1 - t2), (1 - t1) * t2, t1 * t2])[:, :, None]
    return np.sum(np.where(w > 0, w * vals, 0.0), axis=0)


def mixed(Fc):
    """The four-corner mixed difference over edges (ascending mass) of a pair-sum cube [n_edge, n_edge, n_r], symmetrised."""
    Gb = Fc[:-1, :-1] - Fc[1:, :-1] - Fc[:-1, 1:] + Fc[1:, 1:]
    return 0.5 * (Gb + np.swapaxes(Gb, 0, 1))


def cube_of(pairs_val, pi, pj, n_level):
    out = np.full((n_level, n_level, pairs_val.shape[1]), np.nan)
    out[pi, pj] = pairs_val
    out[pj, pi] = pairs_val
    return out


class MassFunction:
    """n(>=M): the released hmf, continued to 10^15.3 on request, then its ratio to Tinker et al. (2008) held to 10^15.48."""

    def __init__(self, reg, gravity, theta):
        from haloemu.properties import hmf_reference
        self.ref = hmf_reference
        self.art = reg.load("hmf", gravity, F.REDSHIFT)
        meta = self.art.meta
        if meta.get("default_cleaning") != "strict" or meta.get("default_route") != "strict":
            raise RuntimeError("expected the current strict hmf")
        keys = list(self.art.theta_keys)
        if keys[:4] != ["Omega_m", "h", "n_s", "S_8"]:
            raise RuntimeError(f"unexpected parameter order of hmf: {keys}")
        self.reg, self.gravity = reg, gravity
        self.th = np.asarray(theta, float)[:len(keys)]
        self.th4 = self.th[:4]
        n_cont = self._served([LOGM_CONT])[0]
        self.held = n_cont / self.ref.reference_at(self.th4, F.REDSHIFT, [LOGM_CONT], 15.2)[0]

    def _served(self, m):
        return np.asarray(self.reg.predict_mass("hmf", self.gravity, F.REDSHIFT, self.th, np.asarray(m, float), extrapolate=True),
                          float).reshape(-1)

    def n_greater_than(self, logM):
        m = np.atleast_1d(np.asarray(logM, float))
        out = np.full(m.size, np.nan)
        a = m <= LOGM_CONT + 1e-12
        b = (m > LOGM_CONT + 1e-12) & (m < LOGM_BOUND - 1e-9)
        if a.any():
            out[a] = self._served(m[a])
        if b.any():
            out[b] = self.held * self.ref.reference_at(self.th4, F.REDSHIFT, np.minimum(m[b], F.LOGM_TAIL), 15.2)
        out[m >= LOGM_BOUND - 1e-9] = 0.0
        if np.isnan(out).any():
            raise ValueError("mass outside the support of the mass function")
        return out.reshape(np.shape(np.asarray(logM, float)))

    def mass_at(self, lgn):
        return float(np.asarray(self.art.mass_from_abundance(self.th, 10.0 ** np.asarray([lgn], float), extrapolate=True),
                                float).reshape(-1)[0])


# ------------------------------------------------------------------ the mass edges and the samples of a window
def edges_and_samples(mf, lev, window):
    """(mass edges, lg n of the samples: the 28 trained ones and, for the full window, the new ones; record)."""
    w = F.WINDOWS[window]
    lev = np.asarray(lev, float)
    m_dense, m_top = mf.mass_at(lev[0]), mf.mass_at(lev[-1])
    rec = {"window": window, "M_densest_sample": m_dense, "M_trained_edge": m_top}
    if w["logm_max"] is not None:
        if w["logm_max"] > m_top + 1e-9:
            raise ValueError(f"the window ends at {w['logm_max']}, above the trained edge {m_top:.3f} of this cosmology")
        n = int(round((w["logm_max"] - w["logm_min"]) / w["dlgm"]))
        return np.round(np.linspace(w["logm_min"], w["logm_max"], n + 1), 6), lev, rec
    m_ext = mf.mass_at(F.LGN_EXT)
    base = np.round(np.arange(w["logm_min"], m_top - 0.5 * w["dlgm"], w["dlgm"]), 6)
    grid = np.round(np.arange(w["logm_min"], m_ext, w["dlgm"]), 6)
    extra = np.array([float(x) for x in grid if x - m_top >= F.EXT_MIN_WIDTH and m_ext - x >= F.EXT_MIN_WIDTH] + [m_ext])
    lgn_new = np.log10(mf.n_greater_than(extra))
    if not (abs(lgn_new[-1] - F.LGN_EXT) < 1e-4 and np.all(np.diff(lgn_new) < 0) and lgn_new[0] < lev[-1]):
        raise RuntimeError(f"the continued samples are not ordered: {lgn_new}")
    lgn_new[-1] = F.LGN_EXT
    edges = np.concatenate([base, [m_top], extra, [F.LOGM_TAIL]])
    if np.any(np.diff(edges) <= 0):
        raise RuntimeError(f"the mass edges are not increasing: {edges}")
    rec.update({"M_last_sample": m_ext, "lg_n_new": lgn_new.tolist(), "mass_new": extra.tolist(),
                "bins_below_the_densest_sample": int(np.sum(edges[1:] <= m_dense + 1e-9))})
    return edges, np.concatenate([lev, lgn_new]), rec


# ------------------------------------------------------------------ thresholds
def threshold_inputs(reg, theta, req):
    """The eight moments [n_pair, 59], the minimum-separation mask, the grid, 1 + xi_hh [n, n, 59] at the shell centres."""
    req = [float(x) for x in req]
    p = reg.predict(LABEL4, F.GRAVITY, F.REDSHIFT, list(theta), lg_nbar=req)
    G = {"edges": np.asarray(p["r_edges"], float), "r": np.asarray(p["r"], float), "lgn": np.asarray(p["lg_nbar"], float),
         "pi": np.asarray(p["pair_i"]), "pj": np.asarray(p["pair_j"])}
    if not np.allclose(G["lgn"], req, atol=3e-3) or G["edges"].size != 60:
        raise RuntimeError("the velocity emulator did not return the samples asked for on the 59 shells")
    M = {k: np.asarray(p[k], float) for k in F.RAW8}
    inside = np.asarray(p["inside_r_min"], bool)
    xi_art = reg.load("xi_hh_nbar_pt", F.GRAVITY, F.REDSHIFT)
    xr = xi_art.predict(list(theta), r=G["r"], lg_nbar=req)
    if not np.allclose(np.asarray(xr["lg_nbar"], float), G["lgn"], atol=3e-3):
        raise RuntimeError("the xi samples are not the velocity emulator's")
    q = 1.0 + np.asarray(xr["xi_hh"], float)
    if q.shape != (len(req), len(req), G["r"].size) or not np.all(np.isfinite(q)):
        raise RuntimeError("xi_hh_nbar_pt returned an incomplete cube")
    rec = {k: int(np.asarray(p[k], bool).sum()) for k in ("inside_r_min", "not_covered", "held", "clipped", "held_edge", "extrapolated",
                                                         "beyond_validated", "c40_not_positive", "c22_not_positive") if k in p}
    rec.update({"xi_not_ok_pairs": int((~np.asarray(xr["ok"], bool)).sum()), "min_pair_density": float(q.min()),
                "b1E_xi_over_velocity_max_abs_minus_1": float(np.max(np.abs(np.asarray(xr["b1E"], float) / np.asarray(p["b1E"], float) - 1.0)))})
    return M, inside, G, q, rec


# ------------------------------------------------------------------ thresholds -> mass bins
def massbin_tables(M, q, G, edges, n_e, zero):
    """q and the central moments of every pair of mass bins [B, B, 59] (halo_tables8 with the corner rule: `zero` are the
    threshold cells that count as zero pairs)."""
    from haloemu.properties.xi_hh_massbin import interp_pair_density
    lev = np.asarray(G["lgn"], float)
    x_i = np.clip(np.log10(n_e), lev[-1], lev[0])
    E = edges.size
    e1, e2 = np.meshgrid(np.arange(E), np.arange(E), indexing="ij")
    x1, x2 = x_i[e1.ravel()], x_i[e2.ravel()]
    pi, pj = np.asarray(G["pi"]), np.asarray(G["pj"])
    F0 = (n_e[:, None] * n_e[None, :])[:, :, None] * interp_pair_density(q, lev, x1, x2).reshape(E, E, -1)
    touched = bilinear(np.nan_to_num(cube_of(np.asarray(zero, float), pi, pj, lev.size), nan=0.0), lev, x1, x2) > 0.0
    F0 = np.where(touched.reshape(F0.shape), 0.0, F0)
    G0 = mixed(F0)
    n_bin = n_e[:-1] - n_e[1:]
    S = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for k in F.RAW8:
            cube = cube_of(np.where(zero, 0.0, M[k]), pi, pj, lev.size)
            S[k] = mixed(F0 * bilinear(cube, lev, x1, x2).reshape(E, E, -1)) / G0
        tab = {"q": G0 / (n_bin[:, None, None] * n_bin[None, :, None]), **F.central(S)}
    return tab, n_bin, x_i


def classify(empty_rule, empty_other, G, x_i, tab):
    """Mass-bin cells that hold no pairs because all four corners are inside their minimum separation (rule), those empty for
    another reason (other), and those where the corner rule acts and pairs are kept (acts)."""
    lev = np.asarray(G["lgn"], float)
    pi, pj = np.asarray(G["pi"]), np.asarray(G["pj"])
    E = x_i.size
    e1, e2 = np.meshgrid(np.arange(E), np.arange(E), indexing="ij")
    x1, x2 = x_i[e1.ravel()], x_i[e2.ravel()]

    def bins(mask, every=False):
        C = bilinear(np.nan_to_num(cube_of(np.asarray(mask, float), pi, pj, lev.size), nan=0.0), lev, x1, x2).reshape(E, E, -1) > 0.0
        b = (C[:-1, :-1] & C[1:, :-1] & C[:-1, 1:] & C[1:, 1:]) if every else (C[:-1, :-1] | C[1:, :-1] | C[:-1, 1:] | C[1:, 1:])
        return b | np.swapaxes(b, 0, 1)

    touched = bins(empty_rule)
    rule = bins(empty_rule, every=True)
    other = bins(empty_other) & ~rule
    nopairs = ~(np.asarray(tab["q"], float) > 0.0)
    empty = np.any([~np.isfinite(tab[k]) for k in ("m10", "c20", "c02")], axis=0)
    left = empty & ~(rule | other | nopairs)
    if left.any():
        raise RuntimeError(f"{int(left.sum())} empty mass-bin cells are not explained by the threshold cells")
    return rule, other, nopairs, touched & ~rule


def build(reg, theta, window):
    """Everything the galaxy step needs at one cosmology, as plain arrays (a dictionary that can be saved or sent to workers)."""
    from annyun import CellStatus
    t0 = time.time()
    mf = MassFunction(reg, F.GRAVITY, theta)
    p0 = reg.predict("vel_nbar_pt_m10", F.GRAVITY, F.REDSHIFT, list(theta))
    lev = np.asarray(p0["lg_nbar"], float)
    edges, req, rec = edges_and_samples(mf, lev, window)
    M, inside, G, q, trec = threshold_inputs(reg, theta, req)
    n_e = mf.n_greater_than(edges)
    empty = np.any([~np.isfinite(M[k]) for k in F.RAW8], axis=0)
    tab, n_bin, x_i = massbin_tables(M, q, G, edges, n_e, empty & inside)
    rule, other, nopairs, acts = classify(empty & inside, empty & ~inside, G, x_i, tab)
    xi = np.asarray(tab["q"], float) - 1.0
    r = G["r"]
    supported = (r >= R_FLOOR) & (r <= R_MAX_SOURCE) & np.all(np.isfinite(xi), axis=(0, 1))
    sup = supported[None, None, :]
    V, X, MISS, TRIM = (int(getattr(CellStatus, k)) for k in ("VALID", "EXCLUDED", "MISSING", "TRIMMED"))
    status = np.full(xi.shape, V, dtype=np.int64)
    status[:, :, ~supported] = TRIM
    excl = (rule & sup) | ((xi <= -1.0 + 1e-9) & sup)
    status[excl] = X
    status[other & sup & ~excl] = MISS
    valid = status == V
    if (~np.isfinite(tab["m10"]) & valid).any():
        raise RuntimeError("a valid mass-bin cell has no m10")
    out = {"r": r, "r_edges": G["edges"], "mass_edges": edges, "n_bin": n_bin, "status": status,
           "xi_hh": np.where(excl, -1.0, np.where(np.isfinite(xi), xi, 0.0)), "theta": np.asarray(theta, float)}
    for k in F.MOMENTS:
        fill = VAR_FILL if k in ("c20", "c02") else 0.0
        out[k] = np.where(valid & np.isfinite(tab[k]), tab[k], fill)
    lo = 12.7 if window == "v1" else F.WINDOWS[window]["logm_min"]
    hi = 14.1 if window == "v1" else F.LOGM_TAIL
    grid = np.round(np.linspace(lo, hi, int(round((hi - lo) / 0.005)) + 1), 6)
    out["cmf_logm"], out["cmf_n"] = grid, mf.n_greater_than(grid)
    iu = np.triu_indices(xi.shape[0])
    with np.errstate(invalid="ignore"):
        counts = {"bins": int(edges.size - 1), "samples": int(req.size), "cells_valid": int(valid[iu].sum()),
                  "cells_no_pairs_all_corners_inside": int((rule & sup)[iu].sum()), "cells_corner_rule_acts": int((acts & valid)[iu].sum()),
                  "cells_missing": int((other & sup & ~excl)[iu].sum()),
                  "cells_c20_or_c02_not_positive": int(((~(tab["c20"] > 0) | ~(tab["c02"] > 0)) & valid)[iu].sum()),
                  "cells_c40_negative": int(((tab["c40"] < 0) & valid)[iu].sum()), "cells_c22_negative": int(((tab["c22"] < 0) & valid)[iu].sum()),
                  "first_supported_r": float(r[supported][0]), "seconds": round(time.time() - t0, 1)}
    out["record"] = {**rec, "thresholds": trec, **counts}
    return out
