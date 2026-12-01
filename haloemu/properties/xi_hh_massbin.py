"""``xi_hh_massbin``: the halo correlation function in mass bins, xi_hh(r | M_i, M_j), from the density-threshold PT
emulator (LCDM and fRn1, z = 0.25).

USER, 2026-11-13: "now turn to the threshold-to-mass bin conversion of the xi_hh emulator". Design and decisions:
``analysis/xi_hh_massbin_plan_20261113_v1/PLAN.md``; comparison with the simulations: ``REPORT.md`` there, summarised
in ``ACCURACY`` below and in ``validity['accuracy']`` of every result.

Method (three steps, no trained number of its own)
--------------------------------------------------
1. Mass edges to densities: x_e = lg n(>= M_e; theta) from the released mass function ``hmf`` (n in (h/Mpc)^3). The
   abundance of a bin is n(lower edge) - n(upper edge).
2. The pair density q = 1 + xi of the cumulative threshold samples at the edge densities, from ``xi_hh_nbar_pt``:
   between two trained levels by bilinear interpolation of ln q in (lg n_1, lg n_2), shell by shell (linear in q where a
   corner is not positive); exact at the levels. An edge sparser than the trained edge (lg n < -5.542) is not
   interpolated: the emulator is asked for that density itself, which it serves by its mass extrapolation.
3. Thresholds to bins by the four-corner mixed difference of pair counts, F(x, y) = n_x n_y q(x, y):

       q_bin = [F(a1, a2) - F(b1, a2) - F(a1, b2) + F(b1, b2)] / [(n_a1 - n_b1) (n_a2 - n_b2)],

   a = the lower mass edge of a bin (the denser sample), b = its upper edge. The identity is exact for shell averages,
   because pair counts add. No ratio and no bias is differenced.

Layers: the numerics (``interp_pair_density``, ``mixed_difference``, ``bin_mean_bias``, ``cell_status``) know nothing of
the emulators; ``convert`` composes them from three loaded emulators; ``XiHHMassBinProperty`` is the plugin.

Units and conventions: masses as log10 of M in Msun/h (the catalogues' total mass); r in Mpc/h; bins in ascending mass;
theta = (Omega_m, h, n_s, S_8[, logf_R0]); ONE cosmology per call.

Status of a cell (bin pair, radius), returned as ``status``:

    0  all four corners inside the trained levels, r >= 2.03 Mpc/h
    1  a corner from the mass extrapolation, with lg n >= -6.031 and r >= 5 Mpc/h (where the extrapolation was validated)
    2  a corner from the mass extrapolation outside that range (r < 5 Mpc/h or lg n < -6.031)
    3  r < 2.03 Mpc/h with all corners trained: one value per measurement bin, no halo exclusion model

Cells of status 2 and 3 are NaN unless ``allow_unvalidated=True`` (USER DECISION 2026-11-13: NaN by default).
"""
from __future__ import annotations

import numpy as np

from haloemu.properties.base import DerivedProperty

#: default mass-bin edges: 0.1 dex over [12.8, 14.1], inside the trained levels at each of the 68 training cosmologies of
#: both gravities (USER DECISION 2026-11-13)
DEFAULT_EDGES = np.round(np.arange(12.8, 14.1 + 1e-9, 0.1), 6)
#: status codes of a cell
STATUS_TRAINED, STATUS_EXTRAPOLATED, STATUS_EXTRAPOLATED_UNVALIDATED, STATUS_SMALL_R = 0, 1, 2, 3
STATUS_LABELS = {
    STATUS_TRAINED: "all four corners inside the trained levels, r >= 2.03 Mpc/h",
    STATUS_EXTRAPOLATED: "a corner from the mass extrapolation, lg n >= -6.031 and r >= 5 Mpc/h (its validated range)",
    STATUS_EXTRAPOLATED_UNVALIDATED: "a corner from the mass extrapolation outside its validated range (r < 5 Mpc/h or lg n < -6.031)",
    STATUS_SMALL_R: "r < 2.03 Mpc/h: one value per measurement bin, no halo exclusion model",
}
#: below this radius the emulator has one value per measurement bin [Mpc/h]
R_SMALL = 2.03
#: the mass extrapolation of the emulator was validated at and above this radius [Mpc/h] and down to this density
R_EXTRAP_VALIDATED = 5.0
LGN_EXTRAP_VALIDATED = -6.031
#: a density within this distance of a trained level is that level (the emulator's own rule)
LEVEL_SNAP_DEX = 3e-3
#: the mass function's trained masses end here; above, its continuation is used (to log10 M = 15.3)
HMF_NATIVE_MAX = 14.7
#: measured against boxes 6-100 of the three fiducials (analysis/xi_hh_massbin_plan_20261113_v1/REPORT.md, section 5)
ACCURACY = (
    "Measured at the LCDM fiducial, F5 and F6 only, against boxes 6-100, for 0.1-dex bins at 2.03-50 Mpc/h. The numbers "
    "are medians over the bin pairs of a class, with the noise of the simulations taken out; single pairs are 2-5 times "
    "worse. Two bins below the level cut of the threshold emulator at lg n = -4.2 (about 10^13.6-13.7 Msun/h at the "
    "fiducials): 0.5-2 per cent (F5 1.4-3.6). A bin below with a bin above: 1-3 per cent. Two bins above it: 2-7 per "
    "cent below 10 Mpc/h, 1-3.5 per cent at 10-30 Mpc/h, up to 6 per cent at 30-50 Mpc/h. The bin that contains "
    "lg n = -4.2: its crosses 1.5-3.5 per cent, its auto 2-16 per cent off (the emulator's step there). Bins with an "
    "extrapolated edge: crosses 1-5 per cent, low by that much at 5-50 Mpc/h; autos 1-7 per cent. Beyond 50 Mpc/h the "
    "simulations decide little (their own error is 2-9 per cent); autos with an extrapolated edge come out 8-16 per cent "
    "low there. Not measured: other bin widths and cosmologies away from the fiducials. The differencing enlarges the "
    "errors of the threshold emulator by about n(>= lower edge) / n_bin, returned as 'enlargement' (3-4.6 for the "
    "default bins at the LCDM fiducial); wider bins are expected to do better, bins narrower than 0.1 dex above 10^14 Msun/h "
    "and cosmologies far from the fiducial can be much worse, and bin autos that do not rise smoothly with mass are the "
    "sign of it. The conversion alone, applied to the measured threshold surface, agrees with the measured bins within "
    "their noise: no class is offset by more than 0.15 per cent, except the auto of the bin at lg n = -4.2 (+0.3 per "
    "cent; +1 to +1.6 per cent at 30-50 Mpc/h).")
INTERPOLANT = "bilinear in (lg n_1, lg n_2) of ln(1 + xi), linear in (1 + xi) where a corner is not positive"


# ---------------------------------------------------------------------------------------------- numerics
def interp_pair_density(q_cube, lgn_nodes, x1, x2):
    """The pair density q = 1 + xi at paired density coordinates, per radius.

    ``q_cube`` [n_node, n_node, n_r]: q on the nodes ``lgn_nodes`` (lg n, strictly decreasing: densest first), symmetric
    in its first two axes. ``x1``, ``x2``: equal-length arrays of lg n inside the node range. Bilinear in (x1, x2) of ln q
    where the four surrounding nodes are all positive, bilinear in q otherwise; at a node the node's value, bit for bit; a NaN corner that carries weight gives NaN.
    Returns q [len(x1), n_r]."""
    q_cube = np.asarray(q_cube, dtype=np.float64)
    nodes = np.asarray(lgn_nodes, dtype=np.float64)
    x1 = np.atleast_1d(np.asarray(x1, dtype=np.float64))
    x2 = np.atleast_1d(np.asarray(x2, dtype=np.float64))
    if nodes.ndim != 1 or nodes.size < 2 or np.any(np.diff(nodes) >= 0.0):
        raise ValueError("the density nodes must be strictly decreasing (densest first)")
    if q_cube.ndim != 3 or q_cube.shape[0] != nodes.size or q_cube.shape[1] != nodes.size:
        raise ValueError(f"the pair-density cube {q_cube.shape} does not match the {nodes.size} nodes")
    if x1.shape != x2.shape or x1.ndim != 1:
        raise ValueError("the paired coordinates must be one-dimensional arrays of one length")
    eps = 1e-9
    for x in (x1, x2):
        if np.any(x > nodes[0] + eps) or np.any(x < nodes[-1] - eps):
            raise ValueError("a density coordinate lies outside the nodes")
    asc = nodes[::-1]                                              # increasing lg n, for the search

    def bracket(x):
        j = np.clip(np.searchsorted(asc, x, side="right") - 1, 0, asc.size - 2)      # asc[j] <= x <= asc[j + 1]
        t = np.clip((x - asc[j]) / (asc[j + 1] - asc[j]), 0.0, 1.0)
        lo = asc.size - 1 - j                                       # index in `nodes` of the sparser bracketing node
        return lo, lo - 1, t                                        # sparser node, denser node, weight of the denser one

    s1, d1, t1 = bracket(x1)
    s2, d2, t2 = bracket(x2)
    values = np.stack([q_cube[s1, s2], q_cube[d1, s2], q_cube[s1, d2], q_cube[d1, d2]])       # [4, P, n_r]
    weights = np.stack([(1 - t1) * (1 - t2), t1 * (1 - t2), (1 - t1) * t2, t1 * t2])[:, :, None]
    linear = np.sum(np.where(weights > 0, weights * values, 0.0), axis=0)
    positive = np.all((values > 0.0) | (weights == 0.0), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        logq = np.sum(np.where(weights > 0, weights * np.log(np.where(values > 0, values, 1.0)), 0.0), axis=0)
    # at a node (one corner carries all the weight) the node's value is returned as it is, not through a logarithm and back
    at_node = np.max(weights, axis=0) == 1.0
    q = np.where(positive & ~at_node, np.exp(logq), linear)
    used_nan = np.any(np.isnan(values) & (weights > 0), axis=0)
    return np.where(used_nan, np.nan, q)


def mixed_difference(q_corner, n_edge):
    """Mass-bin pair densities from threshold pair densities by the four-corner mixed difference of pair counts.

    ``q_corner`` [n_edge, n_edge, n_r]: q = 1 + xi of the pairs of cumulative samples above each edge, edges in
    ascending mass; ``n_edge`` [n_edge]: their number densities (strictly decreasing). Returns ``(q_bin, n_bin)`` with
    q_bin [n_edge - 1, n_edge - 1, n_r] (symmetric, not floored) and n_bin [n_edge - 1] = n(lower) - n(upper)."""
    q = np.asarray(q_corner, dtype=np.float64)
    n = np.asarray(n_edge, dtype=np.float64)
    if n.ndim != 1 or n.size < 2 or np.any(np.diff(n) >= 0.0) or np.any(n <= 0.0):
        raise ValueError("the edge densities must be positive and strictly decreasing with mass")
    if q.ndim != 3 or q.shape[0] != n.size or q.shape[1] != n.size:
        raise ValueError(f"the corner cube {q.shape} does not match the {n.size} edges")
    F = n[:, None, None] * n[None, :, None] * q
    G = F[:-1, :-1] - F[1:, :-1] - F[:-1, 1:] + F[1:, 1:]
    n_bin = n[:-1] - n[1:]
    q_bin = G / (n_bin[:, None, None] * n_bin[None, :, None])
    iu, ju = np.triu_indices(n.size - 1, k=1)                       # the sums run in another order for (i, j) and (j, i)
    q_bin[ju, iu] = q_bin[iu, ju]
    return q_bin, n_bin


def bin_mean_bias(b_edge, n_edge):
    """The number-weighted mean bias of each bin from the bias of the cumulative samples above its edges:
    b_bin = [n_a b(>a) - n_b b(>b)] / (n_a - n_b). Edges in ascending mass."""
    b = np.asarray(b_edge, dtype=np.float64)
    n = np.asarray(n_edge, dtype=np.float64)
    return (n[:-1] * b[:-1] - n[1:] * b[1:]) / (n[:-1] - n[1:])


def cell_status(edge_extrapolated, edge_lgn, r):
    """The status code of every cell [n_bin, n_bin, n_r] (see the module text). ``edge_extrapolated`` [n_edge]: True
    where the edge's sample comes from the mass extrapolation; ``edge_lgn`` [n_edge]; ``r`` [n_r] in Mpc/h."""
    ext = np.asarray(edge_extrapolated, dtype=bool)
    lgn = np.asarray(edge_lgn, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    bin_ext = ext[:-1] | ext[1:]                                    # a bin with an extrapolated edge
    beyond = (ext & (lgn < LGN_EXTRAP_VALIDATED - 1e-9))
    bin_beyond = beyond[:-1] | beyond[1:]
    pair_ext = bin_ext[:, None] | bin_ext[None, :]
    pair_beyond = bin_beyond[:, None] | bin_beyond[None, :]
    status = np.full(pair_ext.shape + (r.size,), STATUS_TRAINED, dtype=np.int8)
    status[:, :, r < R_SMALL] = STATUS_SMALL_R
    status[pair_ext] = np.where(r[None, :] >= R_EXTRAP_VALIDATED, STATUS_EXTRAPOLATED, STATUS_EXTRAPOLATED_UNVALIDATED)
    status[pair_beyond] = STATUS_EXTRAPOLATED_UNVALIDATED
    return status


# ---------------------------------------------------------------------------------------------- the composition
def edge_densities(hmf, theta, edges):
    """lg n(>= M) at the mass edges from the mass function emulator, and whether its continuation above the trained
    masses was needed."""
    edges = np.asarray(edges, dtype=np.float64)
    continued = bool(edges[-1] > HMF_NATIVE_MAX + 1e-9)
    n = np.asarray(hmf.predict_mass(np.asarray(theta, dtype=np.float64), edges, **({"extrapolate": True} if continued else {})),
                   dtype=np.float64).reshape(-1)
    if n.shape != edges.shape or np.any(~np.isfinite(n)) or np.any(n <= 0.0) or np.any(np.diff(n) >= 0.0):
        raise RuntimeError("the mass function did not return positive, decreasing densities at the edges")
    return np.log10(n), continued


def convert(xi_art, b_art, hmf, theta, *, edges=None, r=None, allow_unvalidated=False, threads=1, seed_debias=None, tables="emulated"):
    """Mass-bin xi_hh at ONE cosmology from three loaded emulators (``xi_hh_nbar_pt``, ``b_nbar_pt``, ``hmf``).

    ``edges``: ascending log10 M bin edges (default 0.1 dex over [12.8, 14.1]). The lowest edge must not lie below the
    mass cut of the densest trained level at this cosmology (raises; with the default edges this happens in a corner of
    the fRn1 design, Omega_m near 0.44 with S_8 >= 0.9, where that mass cut is above 10^12.8); edges whose density is below the sparsest trained
    level are served by the emulator's mass extrapolation without a switch (down to lg n = -7.5; sparser raises).
    ``r``: radii for point values (default: the 40 shells, shell averages). ``allow_unvalidated``: return the numbers of
    the cells of status 2 and 3 instead of NaN. ``seed_debias`` is passed on and changes nothing. ``tables`` is passed on to
    ``xi_hh_nbar_pt`` and ``b_nbar_pt``: ``"emulated"`` (their default since 2026-11-19: the theory inputs from the table
    emulator ``tabemu_pt``) or ``"runtime"`` (CAMB and velocileptors, 30-55 s at a new cosmology).

    Returns a dict: ``r``, ``r_edges`` (None for point values), ``kind``, ``bin_edges``, ``xi_hh`` [n_bin, n_bin, n_r]
    (bins in ascending mass), ``status`` (int8, the same shape), ``n_bin`` [(h/Mpc)^3], ``b_bin`` (the number-weighted
    mean Eulerian bias b1E of each bin), ``density_edge_coordinates`` (lg n at the edges), ``edge_extrapolated``,
    ``xi_floored`` (cells where the mixed difference gave xi < -1; -1 is returned there with ``allow_unvalidated``, and
    none lies at r >= 2.03 Mpc/h at the fiducials), ``enlargement`` [n_bin] = n(>= lower edge) / n_bin, the factor by which
    the differencing enlarges the errors of the threshold emulator in a bin, ``validity``, ``theta``,
    ``theta_keys``, ``gravity``, ``redshift``, ``route``."""
    theta = np.asarray(theta, dtype=np.float64)
    if theta.ndim == 2 and theta.shape[0] == 1:
        theta = theta[0]
    if theta.ndim != 1 or theta.size != len(xi_art.theta_keys):
        raise ValueError(f"xi_hh_massbin takes ONE cosmology per call, theta = {tuple(xi_art.theta_keys)}; got shape {theta.shape}")
    edges = DEFAULT_EDGES.copy() if edges is None else np.asarray(edges, dtype=np.float64).reshape(-1)
    if edges.size < 2 or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0.0):
        raise ValueError("the mass-bin edges must be finite and strictly ascending (log10 M in Msun/h)")
    levels = np.asarray(xi_art.lg_nbar, dtype=np.float64)                       # densest first
    dense, sparse = float(levels[0]), float(levels[-1])
    x_e, hmf_continued = edge_densities(hmf, theta, edges)
    if x_e[0] > dense + LEVEL_SNAP_DEX:
        raise ValueError(
            f"the lowest edge log10 M = {edges[0]:g} has lg n = {x_e[0]:.3f} at this cosmology, denser than the densest trained "
            f"level ({dense:.3f}); raise the lowest edge (the default edges start at {DEFAULT_EDGES[0]:g})")
    ext = x_e < sparse - LEVEL_SNAP_DEX                                           # edges served by the mass extrapolation
    x_use = np.clip(x_e, None, dense)
    x_use = np.where(~ext & (x_use < sparse), sparse, x_use)                      # within the snap distance of the edge level
    if ext.any():
        nodes = np.concatenate([levels, np.unique(x_e[ext])[::-1]])               # densest first; the new ones are exact nodes
        res = xi_art.predict(theta, lg_nbar=nodes.tolist(), r=r, threads=threads, seed_debias=seed_debias, tables=tables)
    else:
        nodes = levels
        res = xi_art.predict(theta, r=r, threads=threads, seed_debias=seed_debias, tables=tables)
    if not np.allclose(np.asarray(res["lg_nbar"], dtype=np.float64), nodes, rtol=0.0, atol=1e-9):
        raise RuntimeError("the emulator returned other samples than those asked for")
    r_out = np.asarray(res["r"], dtype=np.float64)
    q_cube = 1.0 + np.asarray(res["xi_hh"], dtype=np.float64)
    g1, g2 = np.meshgrid(x_use, x_use, indexing="ij")
    q_corner = interp_pair_density(q_cube, nodes, g1.ravel(), g2.ravel()).reshape(edges.size, edges.size, r_out.size)
    q_bin, n_bin = mixed_difference(q_corner, 10.0 ** x_e)
    floored = q_bin < 0.0
    xi = np.where(np.isnan(q_bin), np.nan, np.maximum(q_bin, 0.0) - 1.0)
    status = cell_status(ext, x_e, r_out)
    if not allow_unvalidated:
        xi = np.where((status == STATUS_EXTRAPOLATED_UNVALIDATED) | (status == STATUS_SMALL_R), np.nan, xi)
    b = b_art.bias(theta, lg_nbar=x_use.tolist(), extrapolate=True, tables=tables)
    inner = res.get("validity") or {}
    validity = {
        "method": "mass edges to densities by the mass function; 1 + xi of the threshold pairs at those densities; the four-corner "
                  "mixed difference of pair counts",
        "interpolant": INTERPOLANT,
        "inputs": {"xi": "xi_hh_nbar_pt", "mass_to_density": "hmf", "bias": "b_nbar_pt", "versions": inner.get("versions")},
        "seed_treatment": "xi: halocat's seed-correction release v3.1 on the data side (xi_hh_nbar_pt); the mass-to-density map: "
                          "release v1 (hmf); no correction at prediction time; compare with realisations 6-100 of the fiducial "
                          "suites, never boxes 1-5",
        "status_labels": {int(k): v for k, v in STATUS_LABELS.items()},
        "unvalidated_cells": "returned" if allow_unvalidated else "NaN (status 2 and 3; pass allow_unvalidated=True for the numbers)",
        "trained_lg_nbar_window": [sparse, dense],
        "mass_function_continuation_used": hmf_continued,
        "n_edges_extrapolated": int(ext.sum()),
        "limits": {k: (inner.get("accuracy") or {}).get(k) for k in ("caveat", "below_2.03", "extrapolation")},
        "accuracy": ACCURACY,
        "record": "analysis/xi_hh_massbin_plan_20261113_v1/REPORT.md",
        "threshold_emulator": inner,
    }
    return {"r": r_out, "r_edges": None if res.get("r_edges") is None else np.array(res["r_edges"], dtype=np.float64),
            "kind": res.get("kind"), "bin_edges": edges.copy(), "xi_hh": xi, "status": status, "n_bin": n_bin,
            "b_bin": bin_mean_bias(np.asarray(b["b1E"], dtype=np.float64), 10.0 ** x_e),
            "density_edge_coordinates": x_e.copy(), "edge_extrapolated": ext.copy(), "xi_floored": floored,
            "enlargement": 10.0 ** x_e[:-1] / n_bin,
            "validity": validity, "theta": theta.copy(), "theta_keys": tuple(xi_art.theta_keys),
            "gravity": str(xi_art.gravity), "redshift": float(xi_art.redshift), "route": "pt_threshold_massbin"}


def predict_unregistered(registry, gravity, theta, redshift=0.25, **kw):
    """``convert`` on the three released emulators of a registry, for use before the label is in the inventory."""
    return convert(registry.load("xi_hh_nbar_pt", gravity, redshift), registry.load("b_nbar_pt", gravity, redshift),
                   registry.load("hmf", gravity, redshift), theta, **kw)


class XiHHMassBinProperty(DerivedProperty):
    """``xi_hh_massbin``: xi_hh(r | M_i, M_j) in mass bins from ``xi_hh_nbar_pt``, ``hmf`` and ``b_nbar_pt`` (see the
    module text and :func:`convert`)."""

    name = "xi_hh_massbin"
    depends_on = ("xi_hh_nbar_pt", "b_nbar_pt", "hmf")
    external_deps = ()

    def derive(self, deps: dict, theta, *, edges=None, r=None, allow_unvalidated=False, threads=1, seed_debias=None,
               return_var=False, tables="emulated"):
        if return_var:
            raise NotImplementedError("xi_hh_massbin serves no predictive variance (its threshold emulator has none)")
        return convert(deps["xi_hh_nbar_pt"], deps["b_nbar_pt"], deps["hmf"], theta, edges=edges, r=r,
                       allow_unvalidated=allow_unvalidated, threads=threads, seed_debias=seed_debias, tables=tables)


__all__ = ["XiHHMassBinProperty", "convert", "predict_unregistered", "interp_pair_density", "mixed_difference",
           "bin_mean_bias", "cell_status", "edge_densities", "DEFAULT_EDGES", "STATUS_LABELS", "STATUS_TRAINED",
           "STATUS_EXTRAPOLATED", "STATUS_EXTRAPOLATED_UNVALIDATED", "STATUS_SMALL_R", "INTERPOLANT", "ACCURACY"]
