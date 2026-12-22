"""``xi_hh_massbin``: the halo correlation function in mass bins, xi_hh(r | M_i, M_j), from the density-threshold PT
emulator (LCDM and fRn1; z = 0.25 and, since 2026-12-19, any true redshift from 0.25 to 1.00).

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

Other redshifts (2026-12-19; record ``analysis/xi_hh_massbin_redshift_20261219_v1/README.md``)
---------------------------------------------------------------------------------------------
``reg.predict("xi_hh_massbin", gravity, z, theta, ...)`` answers at any TRUE redshift z from 0.25 to 1.00 with the same
three steps, on ``hmf``, ``xi_hh_nbar_pt`` and ``b_nbar_pt`` at that same redshift (each of them is served there: the
emulators trained at z = 0.2538, 0.5054, 0.7482, 0.9990 and an interpolation in the scale factor between them). Within the
registry's tolerance of 0.25 (0.245 to 0.255) nothing changed: the recipe released at 0.25, every number and every text.
What differs away from 0.25:

- the mass function is trained to 10^14.2 Msun/h there (10^14.7 at z = 0.25) and from 10^12.5; its continuation is switched
  on for a higher edge. The limit is read from the mass function in use (``hmf_trained_max``), not from a constant;
- an edge sparser than the trained samples is continued as at z = 0.25, by the default of ``xi_hh_nbar_pt`` (the recipe
  passes no ``continuation``): since 2026-12-20 the edge sample's curve times the ratio measured in the fiducial LCDM boxes
  at each trained redshift (:mod:`haloemu.properties.pt_backbone.continuation_measured`). Until then these redshifts used
  ptbackbone's rule (the ratio of the linear biases); the accuracy quoted for bins with such an edge was measured again
  with the measured ratio on 2026-12-20;
- at higher redshift a given mass is a sparser sample: the trained samples end near 10^14.27, 14.14 and 14.00 Msun/h at
  z = 0.505, 0.748 and 0.999 at the fiducial cosmology, so the highest default bins meet the extrapolation sooner (the
  default edges are the same at every redshift);
- the result has ``redshift`` (the z asked for), ``from_redshifts`` (the trained redshifts used) and ``method``, and its
  ``validity`` carries the accuracy measured at those redshifts (``ACCURACY_REDSHIFT``), not the z = 0.25 text.

The status codes and their limits are the same at every redshift (the earlier rule for sparser samples was tested to
lg n = -6.031 at r >= 5 Mpc/h at each trained redshift, and the codes were kept when the measured ratio became the default
there). Outside 0.25-1.00 the label raises, as the threshold labels do.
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
#: where the trained masses of the mass function end when the mass function does not say (``hmf_trained_max``): the value of
#: the emulator released at z = 0.25. Above the limit the continuation of the mass function is used (to log10 M = 15.3)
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
#: the cosmologies at which accuracy is quoted (USER RULE: the limits the main observations allow; the edges of the trained
#: range are a buffer by design)
ACCURACY_LIMITS = ("Omega_m 0.22-0.37, h 0.65-0.75, n_s 0.95-0.985, S_8 0.70-0.90, log10|f_R0| below -4.8 (set from observations; "
                   "the edges of the trained range are a buffer by design and are not quoted)")
#: away from z = 0.25: measured on 2026-12-19 against mass bins counted in the fiducial runs (ptbackbone
#: scripts/z_massbin_measure.py and z_massbin_test.py; analysis/xi_hh_massbin_redshift_20261219_v1/README.md)
ACCURACY_REDSHIFT = (
    "Away from z = 0.25. Quoted only at cosmologies the main observations allow: " + ACCURACY_LIMITS + ". Measured on 2026-12-19 "
    "against mass bins counted in boxes 6-55 of the LCDM fiducial run at z = 0.529 (between two trained redshifts), 0.748 and "
    "0.999, and of F5 at z = 0.748; in effect one test, because the runs share their initial conditions. The numbers are the rms "
    "of prediction / measurement - 1 in per cent over the bin pairs of a class, INCLUDING the noise of the 50 boxes (the "
    "emulators' own error is about as large as that noise: the differences are 1.2-2.2 times the measurement error), at "
    "2-10 | 10-30 | 30-50 Mpc/h, for bins with all edges inside the trained samples. 'Low' and 'high' bins lie below and above "
    "the mass where lg n = -4.2 (10^13.54, 13.45 and 13.35 Msun/h at the three redshifts). Bins of 0.1 dex, LCDM: two low bins "
    "0.7-0.8 | 0.9-1.0 | 1.6-1.8, with mean offsets of -0.2 to -0.5 per cent at 2-30 Mpc/h; one low and one high 1.3-1.5 | "
    "1.2-1.4 | 2.3-2.6; two high 3.5-3.8 | 2.8-3.0 | 4.1-4.4. Bins of 0.3 dex, LCDM: two low 0.4 | 0.3-0.5 | 0.8-0.9; one low and "
    "one high 0.5-0.6 | 0.4-0.5 | 1.1-1.4; two high 1.3-1.6 | 0.6-0.9 | 1.3-1.6. F5 at z = 0.748: two low bins are 1.1-1.3 per "
    "cent low at all r (0.1 dex rms 1.8 | 1.7 | 2.4; 0.3 dex 1.5 | 1.4 | 1.9); one low and one high 1.9 | 1.8 | 3.3; two high "
    "4.6 | 3.7 | 7.0 (0.1 dex). Bins with an edge from the extrapolation to sparser samples (edges above about 10^14.2-14.3 "
    "Msun/h at z = 0.53 and 0.75, above 10^14.0 at z = 1), measured again on 2026-12-20 with the ratio measured in the fiducial "
    "boxes, which such an edge follows since that day as at z = 0.25 (what was tested of that ratio for the threshold samples: "
    "validity['threshold_emulator']['continuation']): bins of 0.1 dex, with a low bin, mean within 0.8 per cent, rms 2.1-2.9 | "
    "1.7-2.1 | 3.3-4.0 (1.0-1.9 times the measurement error); two high bins rms 6-9 | 4-6 | 7-9 (1.0-1.9 times the error: "
    "mostly noise). Bins of 0.3 dex: with a low bin 0.8-1.6 | 0.4-1.1 | 1.6-1.8; two high bins 3.2-4.5 | 0.9-2.7 | 3.4-4.6. With "
    "the rule served until then (the edge sample's curve times the ratio of the linear biases) the bins of 0.1 dex with a low "
    "bin had means of -2.4 to +1.4 per cent and rms 2.9-4.9 | 2.2-3.0 | 3.1-4.1. Not measured: other cosmologies (the mass function at "
    "the fiducial cosmology is built from this same run, so the mass-to-density step is not tested independently); f(R) other "
    "than F5 at one redshift; separations beyond 50 Mpc/h and below 2 Mpc/h. The conversion alone, applied to the measured "
    "threshold samples of the same boxes, reproduces the measured bins with mean offsets of 0.2 per cent or less (one class "
    "+0.4 per cent: two high bins at 30-50 Mpc/h in F5). The differencing enlarges the errors of the threshold emulator by about "
    "n(>= lower edge) / n_bin, returned as 'enlargement'. At higher redshift a given mass is a sparser sample (the trained "
    "samples end near 10^14.27, 14.14 and 14.00 Msun/h at z = 0.505, 0.748 and 0.999 at the fiducial cosmology), so the highest "
    "default bins meet the extrapolation sooner.")
RECORD_REDSHIFT = "analysis/xi_hh_massbin_redshift_20261219_v1/README.md"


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
def hmf_trained_max(hmf) -> float:
    """log10 of the highest trained mass of a mass function object [Msun/h]: the last of its ``coord`` (10^14.7 for the
    emulator released at z = 0.25, 10^14.2 for the mass function between z = 0.25 and 1.00); ``HMF_NATIVE_MAX`` for an
    object that does not say."""
    coord = getattr(hmf, "coord", None)
    if coord is None:
        return HMF_NATIVE_MAX
    return float(np.max(np.asarray(coord, dtype=np.float64)))


def edge_densities(hmf, theta, edges):
    """lg n(>= M) at the mass edges from the mass function emulator, and whether its continuation above the trained
    masses was needed (above the highest trained mass of the mass function in use: ``hmf_trained_max``)."""
    edges = np.asarray(edges, dtype=np.float64)
    continued = bool(edges[-1] > hmf_trained_max(hmf) + 1e-9)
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
    ``theta_keys``, ``gravity``, ``redshift``, ``route``.

    Away from z = 0.25 (the three objects are then those the registry gives for that redshift; see the module text) the
    dictionary has two more entries, ``from_redshifts`` (the trained redshifts used) and ``method``, ``redshift`` is the
    redshift asked for, and ``validity`` is the record of that redshift (``validity_at_redshift``). The mass function is
    trained from 10^12.5 to 10^14.2 Msun/h there: a lower edge is refused by the mass function (``ValueError``), a higher one
    uses its continuation (to 10^15.3)."""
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
    from_redshifts = getattr(xi_art, "from_redshifts", None)        # set by the objects that answer away from z = 0.25
    if from_redshifts is not None:                                  # the record of that redshift in place of the z = 0.25 one
        validity = validity_at_redshift(xi_art, hmf, inner, allow_unvalidated=allow_unvalidated, window=[sparse, dense],
                                        hmf_continued=hmf_continued, n_extrapolated=int(ext.sum()))
    out = {"r": r_out, "r_edges": None if res.get("r_edges") is None else np.array(res["r_edges"], dtype=np.float64),
           "kind": res.get("kind"), "bin_edges": edges.copy(), "xi_hh": xi, "status": status, "n_bin": n_bin,
           "b_bin": bin_mean_bias(np.asarray(b["b1E"], dtype=np.float64), 10.0 ** x_e),
           "density_edge_coordinates": x_e.copy(), "edge_extrapolated": ext.copy(), "xi_floored": floored,
           "enlargement": 10.0 ** x_e[:-1] / n_bin,
           "validity": validity, "theta": theta.copy(), "theta_keys": tuple(xi_art.theta_keys),
           "gravity": str(xi_art.gravity), "redshift": float(xi_art.redshift), "route": "pt_threshold_massbin"}
    if from_redshifts is not None:
        out.update({"from_redshifts": [float(z) for z in from_redshifts], "method": redshift_method(from_redshifts)})
    return out


def redshift_method(from_redshifts) -> str:
    """How a result away from z = 0.25 was made, in one sentence."""
    if len(from_redshifts) == 1:
        return ("the conversion on the emulators of this redshift (xi_hh_nbar_pt, b_nbar_pt) and the mass function hmf at the "
                "redshift asked for")
    return ("the conversion on xi_hh_nbar_pt and b_nbar_pt interpolated in the scale factor (monotone piecewise cubic) through the "
            "emulators of from_redshifts, and the mass function hmf at the redshift asked for")


def validity_at_redshift(xi_art, hmf, inner, *, allow_unvalidated, window, hmf_continued, n_extrapolated) -> dict:
    """The ``validity`` record of a result away from z = 0.25: the entries of the z = 0.25 record that hold at any redshift,
    the redshift asked for and the trained redshifts used, and the accuracy measured at the other redshifts
    (``ACCURACY_REDSHIFT``) in place of the z = 0.25 text. ``inner``: the record of the ``xi_hh_nbar_pt`` result."""
    from_redshifts = [float(z) for z in xi_art.from_redshifts]
    hmf_meta = getattr(hmf, "meta", None) or {}
    return {
        "method": "mass edges to densities by the mass function; 1 + xi of the threshold pairs at those densities; the four-corner "
                  "mixed difference of pair counts",
        "interpolant": INTERPOLANT,
        "inputs": {"xi": "xi_hh_nbar_pt", "mass_to_density": "hmf", "bias": "b_nbar_pt", "versions": inner.get("versions")},
        "redshift": float(xi_art.redshift),
        "from_redshifts": from_redshifts,
        "redshift_method": redshift_method(from_redshifts),
        "mass_function": {"redshift": float(getattr(hmf, "redshift", xi_art.redshift)), "representation": hmf_meta.get("representation"),
                          "trained_log10M_max": hmf_trained_max(hmf), "record": hmf_meta.get("record")},
        "seed_treatment": "xi and the bias: the seed-noise correction of each trained redshift on the training data (xi_hh_nbar_pt, "
                          "b_nbar_pt: halocat's release v3.1 at z = 0.25, its plain ratio at the other trained redshifts); the "
                          "mass-to-density map: the mass functions trained on seed-corrected counts (hmf); no correction at prediction "
                          "time; compare with realisations 6-100 of the fiducial runs, never boxes 1-5",
        "status_labels": {int(k): v for k, v in STATUS_LABELS.items()},
        "unvalidated_cells": "returned" if allow_unvalidated else "NaN (status 2 and 3; pass allow_unvalidated=True for the numbers)",
        "trained_lg_nbar_window": list(window),
        "mass_function_continuation_used": hmf_continued,
        "n_edges_extrapolated": n_extrapolated,
        "limits": {"quoted_inside": ACCURACY_LIMITS,
                   "below_2.03": "one value per measurement bin and no halo exclusion model (status 3); not compared with measured "
                                 "mass bins at these redshifts",
                   "extrapolation": "edges sparser than the trained samples: the default of xi_hh_nbar_pt, as at z = 0.25: since "
                                    "2026-12-20 the edge sample's curve times the ratio measured in the fiducial LCDM boxes at each "
                                    "trained redshift (tested for threshold samples at the fiducial cosmologies, one continued sample "
                                    "with a trained partner, r >= 3 Mpc/h: validity['threshold_emulator']['continuation']). The status "
                                    "codes keep the limits of the earlier rule's test (to lg n = -6.031 at r >= 5 Mpc/h), the accuracy "
                                    "text's numbers for bins with such an edge were measured again with the measured ratio on "
                                    "2026-12-20",
                   "known_limits_of_the_threshold_emulators": inner.get("known_limits")},
        "accuracy": ACCURACY_REDSHIFT,
        "record": RECORD_REDSHIFT,
        "threshold_emulator": inner,
    }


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
           "bin_mean_bias", "cell_status", "edge_densities", "hmf_trained_max", "validity_at_redshift", "redshift_method",
           "DEFAULT_EDGES", "STATUS_LABELS", "STATUS_TRAINED", "STATUS_EXTRAPOLATED", "STATUS_EXTRAPOLATED_UNVALIDATED",
           "STATUS_SMALL_R", "INTERPOLANT", "ACCURACY", "ACCURACY_REDSHIFT", "ACCURACY_LIMITS", "RECORD_REDSHIFT",
           "HMF_NATIVE_MAX"]
