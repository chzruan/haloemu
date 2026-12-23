"""``vel_massbin_onesided``: the one-sided velocities of halo pairs in mass bins (LCDM and fRn1, z = 0.25 only).

For a pair with one member in mass bin a and its partner in mass bin b, at separation r (rhat from the member to the
partner; the quantities the kSZ halo model needs, hm-hod-kSZ data/ksz_model_v1/README.md, entry of 2026-12-16):

    w[a, b, r]    = < v_a . rhat >            the mean velocity of the member towards its partner   [km/s, positive: infall]
    par[a, b, r]  = < (v_a . rhat)^2 >        its mean square velocity along the pair               [(km/s)^2, about zero]
    perp[a, b, r] = < |v_a,perp|^2 > / 2      one component across the pair                         [(km/s)^2]

None is symmetric in (a, b). ``w[a, b] + w[b, a] = -m10[a, b]``; the variance along the pair is ``par - w^2`` (returned as
``var_par``).

Method: the threshold-to-bin conversion of ``vel_massbin`` and ``xi_hh_massbin``, for ordered pairs. The mass edges are
mapped to number densities by ``hmf``; the pair density <1 + xi> of the samples above each pair of edges comes from
``xi_hh_nbar_pt`` (point values, r^2-weighted over each shell), and the three quantities of the member of the sample above
edge 1 with a partner in the sample above edge 2 from ``vel_nbar_pt_m10`` times ``vel_nbar_pt_onesided_share`` (w) and
``vel_nbar_pt_onesided_second`` (par, perp), on halocat's 33 nested samples; between two samples they are interpolated
linearly in (lg n_1, lg n_2) (ln(1 + xi) for the pair density). With F = n_1 n_2 <1 + xi> and F X the pair-weighted sums,
the bin pair is the four-corner difference

    N[a, b]   = F[a, b] - F[a+1, b] - F[a, b+1] + F[a+1, b+1]            X[a, b] = (the same difference of F X) / N[a, b]

(first index: the member's edge, second: the partner's; no symmetrisation). The last edge may be ``inf``: the top bin is
then every halo above the last finite edge.

Limits of the edges: the lowest edge not below the mass cut of the densest sample (lg n = -2.905) and the highest finite
edge not sparser than lg n = -7.38 (about 10^15.0 Msun/h at the fiducial cosmology) at the requested cosmology; outside, the
call raises. An edge sparser than the sparsest of the 33 trained samples (lg n = -6.031: 10^14.6 Msun/h at the fiducial
cosmology, 10^14.36 to 10^14.77 inside the limits set from observations) is served by the continuation measured in the
LCDM fiducial boxes (:mod:`haloemu.properties.pt_backbone.onesided`; ``edge_continued``, ``continued_corner``): tested at the
three fiducial cosmologies (LCDM, F5, F6) and at no other. In the shells centred inside 3.5 Mpc/h a bin cell with such a corner is
NaN by default (USER 2026-12-23; ``continued_small_r``; ``allow_unvalidated=True`` returns the numbers, 4-66 per cent too high).
The blank is made AFTER the four-corner difference: before it, a missing corner would spoil the neighbouring bins, and a corner
set to zero would be counted as pairs at rest. The blank is for single bin pairs. FOR A SUM OVER BINS (the kSZ halo model) pass
``allow_unvalidated=True``: with the numbers the sum over all bin pairs is within 2.3 per cent (w) and 3.2 per cent (par) of the
measured one at 2.23-3.54 Mpc/h in the three fiducial runs; with the marked cells left out it is 1-22 (w) and 0-26 (par) per cent
low, with zeros 1-27 and 1-31 per cent low (``OS.CONTINUED_SMALL_R``; analysis/onesided_highmass_20261222_v1/blank_sum_test.py). An edge sparser than lg n = -5.542 uses the continuation of
``vel_nbar_pt_m10`` and ``xi_hh_nbar_pt`` beyond their trained edge.

Empty cells: a threshold pair inside its minimum pair separation at the requested cosmology (``inside_r_min`` of
``vel_nbar_pt_m10``) counts as zero pairs, as in ``vel_massbin``. The cells of two rare samples that are not emulated are
built from cells with a dense partner (``fill=True``, the default of every one-sided label since the review of 2026-12-22;
:mod:`haloemu.properties.pt_backbone.onesided`); ``filled_corner`` marks the bin cells that use such a value; with
``fill=False`` those cells are NaN. (Until the review they were filled with the value of the pair's nearest emulated shell,
which gave errors of tens of per cent and impossible negative values for pairs of two massive bins.)

Where even the rule's ingredients are missing (some shells starting below 2.2 Mpc/h) a bin cell with pairs has no value:
``no_value``. From 2.3 Mpc/h every cell with pairs has one.

Marks for values no set of pairs can have, returned as they come: ``par_not_positive``, ``perp_not_positive``,
``var_par_negative``. ``small_r`` [n_r] marks the shells centred below 2.12 Mpc/h, where ``vel_massbin_m10`` returns NaN by
default (its status 3) and the accuracy for bins above about 10^13.6 Msun/h is poor.
"""
from __future__ import annotations

import numpy as np

from haloemu.properties import vel_massbin as VMB
from haloemu.properties import xi_hh_massbin as MB
from haloemu.properties.base import DerivedProperty
from haloemu.properties.pt_backbone import onesided as OS

LABEL = "vel_massbin_onesided"
RECORD = f"{OS.RECORD}/README.md"
DEFAULT_EDGES = MB.DEFAULT_EDGES.copy()
LEVEL_SNAP_DEX = OS.LEVEL_SNAP_DEX
QUAD_POINTS = VMB.QUAD_POINTS
QUANTITIES = ("w", "par", "perp")
UNITS = {"w": "km/s", "par": "(km/s)^2", "perp": "(km/s)^2", "var_par": "(km/s)^2", "m10": "km/s"}
DEFINITION = {
    "w": "w[a, b, r] = < v_a . rhat >: the mean velocity of the member in mass bin a towards its partner in mass bin b (positive: infall)",
    "par": "par[a, b, r] = < (v_a . rhat)^2 >: the mean square velocity along the pair of the member in bin a (about zero)",
    "perp": "perp[a, b, r] = < |v_a,perp|^2 > / 2: one velocity component across the pair of the member in bin a",
    "var_par": "par - w^2: the variance along the pair of the member's velocity",
    "m10": "-(w[a, b] + w[b, a]): the mean pairwise velocity of the bin pair (negative: infall)"}
#: measured accuracy (the record's README, section on mass bins; filled by the release)
#: how to read the measured accuracy; the numbers are the tables stored with the second-moment emulator by the release
#: (``meta["massbin_accuracy_tables"]``, from the record's data/served_accuracy.json), returned under validity["accuracy"]["tables"]
ACCURACY = {
    "how_to_read": (
        "tables[bins][run][quantity][class][range in Mpc/h] = {median, p95, noise, signed, cells}: the median and the 95th "
        "percentile of |emulated / measured - 1| in per cent, the median noise of the measurement, the median signed offset. "
        "Measured: mass-rank bins of the LCDM, F5 and F6 fiducial runs, boxes 6-100 (the haloes between halocat's samples; three "
        "samples per bin, about 0.2 dex in mass, or one, about 0.07 dex; top bin open); the edges given as densities. Classes by "
        "the member's and the partner's bin: light = below about 10^13.6 Msun/h (lg n >= -4.1), middle = 10^13.6 to 10^14.4, heavy "
        "= above 10^14.4 (one of the five rarest samples); 'cells with a corner built by the rule' are counted apart too"),
    "summary": (
        "BINS OF ABOUT 0.2 DEX, median ; 95th percentile in per cent, ranges over the three runs, at 2.1-5 / 5-20 / 20-60 Mpc/h. "
        "w: light member with a light or middle partner 0.7-1.1 ; 2.8-3.8 / 0.3-0.8 ; 1.2-2.1 / 0.2-0.8 ; 0.6-1.9; light member "
        "with heavy partner 1.1-2.0 ; 4.2-4.9 / 0.8-1.6 ; 2.3-3.5 / 1.0-1.7 ; 2.5-3.4; middle member 2.3-3.4 ; 7.8-16.6 / 1.1-2.9 ; "
        "5.1-10.0 / 0.5-1.7 ; 1.8-5.4; heavy member 4.2-10.4 ; 9.8-52 / 2.2-4.3 ; 7.1-17.5 / 1.3-3.8 ; 4.2-7.9. par: light member "
        "0.2-1.3 ; 0.8-3.5 / 0.2-0.9 ; 0.5-2.6 / 0.2-0.7 ; 0.3-1.5; middle or heavy member with a light partner 0.8-1.6 ; 2.6-5.3 / "
        "0.3-1.2 ; 1.5-3.5 / 0.3-0.6 ; 0.9-1.3; two bins above 10^13.6 2.0-7.7 ; 12.5-41 / 1.0-5.2 ; 4.5-13.1 / 0.5-3.2 ; 2.5-9.5. "
        "perp: as par or better (two bins above 10^13.6: 1.5-7.2 ; 10.8-32 / 0.8-4.5 ; 3.3-13.4 / 0.4-1.9 ; 1.5-4.2). A bin with "
        "itself: medians 0.4-1.6, 95th percentile 6-22 below 20 Mpc/h. CELLS WITH A CORNER BUILT BY THE RULE (pairs of two bins "
        "above about 10^14, inside about 12 Mpc/h; 303 of 6062 cells for these bins): w 4.1-5.7 ; 14-20, par 6.2-10.8 ; 16-56, perp "
        "5.2-7.8 ; 14-30. BINS OF ABOUT 0.07 DEX: two to four times worse (tables). The measurement's own noise is a third to two "
        "thirds of the medians in most classes"),
    "impossible_values": (
        "the four-corner difference can give values no set of pairs has; they are returned as they come and marked "
        "(par_not_positive, perp_not_positive, var_par_negative). At the LCDM fiducial with 0.2-dex bins: 3, 0 and 14 of 6062 "
        "cells (0, 0 and 10 beyond 2.1 Mpc/h), all in pairs of two bins above about 10^14.3; with 0.07-dex bins 146, 106 and 235 of "
        "54653. Before the review's fix: 24, 18 and 66; 849, 614 and 1456"),
    "pair_weights": (
        "N_bin against the measured pair counts (LCDM; F5 up to twice that): median ; 95th percentile 1.0 ; 9.5 per cent at 2.1-5 "
        "Mpc/h, 0.3 ; 3.3 at 5-20, 0.06 ; 0.7 at 20-60 for 0.2-dex bins; below 2.1 Mpc/h 3 ; 50 (near the minimum pair separation "
        "of cluster pairs the weights are off by large factors)"),
    "sums_over_bins": (
        "errors of single bin pairs largely cancel in a sum over all bins (adding bins undoes the differencing). Reviewer C, "
        "before the fix of the fill: the central-central kSZ sum with optical depth ~ M^0, M, M^1.5 was within 1.3 sigma (under 1 "
        "per cent) of the measured one from 4 Mpc/h and -1.4 to -2.1 per cent at 2.4 Mpc/h"),
    "small_separations": (
        "shells centred below 2.12 Mpc/h (marked small_r; vel_massbin_m10 returns NaN there by default): light bins 0.5-0.9 per "
        "cent (median); with a middle or heavy bin not reliable (the measured bins hold pairs inside the minimum separation that "
        "the recipe counts as zero)"),
    "offsets": "w of the heavier member is low inside 5 Mpc/h by 1-6 per cent in all three runs (an offset, not scatter: it does "
               "not average out in a sum; reviewer C, before the fix of the fill)",
    "mass_to_density": (
        "tested by reviewer C at the three fiducial cosmologies with the samples' own mass cuts as edges: the mass function is "
        "within -0.6 to +0.2 per cent of the samples' densities and changes w, par, perp by 0.00-0.16 per cent. Away from the "
        "fiducial cosmologies: not tested against measured bins"),
    "between_samples": (
        "bins not bounded by the samples: with every second sample left out (twice the served spacing) the interpolation error is "
        "below the measurement noise; bins bounded by the samples are close to the worst case, because the error of narrow bins "
        "is the scatter between neighbouring samples of the threshold quantities, enlarged by the differencing by about "
        "n(>= lower edge) / n_bin ('enlargement')"),
    "not_independent": OS.ACCURACY["not_independent"],
    "judged_inside": OS.ACCURACY["judged_inside"],
    "review": OS.ACCURACY["review"],
    "record": RECORD,
}
LIMITS = (
    "z = 0.25 only",
    "edges between lg n = -2.905 and -7.38 at the requested cosmology (about 10^12.55 to 10^15.0 Msun/h at the fiducial); the last "
    "edge may be inf (every halo above the last finite edge). An edge sparser than lg n = -6.031 (above 10^14.6 Msun/h at the "
    "fiducial, 10^14.36 to 10^14.77 inside the limits set from observations) is served by the continuation measured in the LCDM "
    "fiducial boxes (edge_continued, continued_corner): tested at the three fiducial cosmologies (LCDM, F5, F6) and at no "
    "other (the same realisations in all three, so the noise of the fit is not in these tests: 2-4 per cent in w of a member of "
    "the heaviest bins, under 1 for a light halo towards them, common to every bin above 10^14.6); w of a light halo towards a "
    "bin above 10^14.6 is 1-3 per cent low in LCDM, 3-4 in F5 and 0-3 in F6 at 5-60 Mpc/h (m10's own continuation); inside 3.5 "
    "Mpc/h w and par of a lighter halo next to such haloes are 4-66 per cent HIGH (threshold samples; the continuation's limits): "
    "since 2026-12-23 every bin cell with such a corner is NaN in the shells centred inside 3.5 Mpc/h (continued_small_r; USER: "
    "'blank inside 3.5 Mpc/h') unless allow_unvalidated=True; this takes in the bin just below the first such edge, and every "
    "partner of these bins. The blank is for single bin pairs: a sum over all bins should pass allow_unvalidated=True (with the "
    "numbers it is within 2.3 per cent in w and 3.2 in par of the measured sum at 2.23-3.54 Mpc/h in the three fiducial runs; with the "
    "cells left out or set to zero it is 1-27 per cent low in w and 0-31 in par, the more weight the massive haloes carry the more)",
    "lg n = -7.38 is 10^15.0 Msun/h at the fiducial cosmology but 10^14.74 to 10^15.22 inside the limits set from observations: a "
    "finite edge at 10^15.0 is refused at 6 of 10 such cosmologies, at 10^14.9 at 1 of 4, at 10^14.8 at 1 of 25, at 10^14.7 at "
    "none. When the cosmology varies, end the edges with inf and put no finite edge above 10^14.7",
    "accuracy measured at the three fiducial runs only, for bins bounded by the samples; single bin pairs are worse than the "
    "medians: read the 95th percentiles",
    "pairs of two bins above about 10^14 Msun/h inside about 12 Mpc/h (24 Mpc/h for bins of 0.07 dex) rest on the rule for cells "
    "without a trained value (marked filled_corner): 4-11 per cent off (median), up to 56 at the 95th percentile; for sums over "
    "bins, not for single bin pairs",
    "shells below 2.12 Mpc/h (small_r) are returned, unlike vel_massbin_m10's default; with a bin above about 10^13.6 Msun/h they "
    "are not reliable, and some cells starting below 2.2 Mpc/h have no value although the bins hold pairs (no_value): a sum over "
    "bins loses them",
    "var_par = par - w^2 is not reliable where w^2 is close to par: a light or middle member with a heavy partner below about 5 "
    "Mpc/h, and the cells marked var_par_negative",
    "an edge sparser than lg n = -5.542 uses the continuation of vel_nbar_pt_m10 and xi_hh_nbar_pt beyond their trained edge",
    "w of the member in the heavier bin is small (20-100 km/s) and a difference of larger numbers: 2-10 per cent off (median) for "
    "0.2-dex bins below 5 Mpc/h, more for narrower bins",
    "no covariance between the two members: it would have to be formed from vel_massbin_c20, vel_massbin_c02 and both orders of "
    "par and perp, a difference of large numbers that was not tested",
)


def mixed_difference_ordered(F):
    """The four-corner difference of threshold-pair sums for ORDERED pairs: ``F`` [n_edge, n_edge, ...] (first axis the member's
    edge, second the partner's, edges in ascending mass) gives [n_edge - 1, n_edge - 1, ...]. No symmetrisation."""
    F = np.asarray(F, dtype=np.float64)
    if F.ndim < 2 or F.shape[0] != F.shape[1] or F.shape[0] < 2:
        raise ValueError(f"the corner array {F.shape} is not [n_edge, n_edge, ...] with at least two edges")
    return F[:-1, :-1] - F[1:, :-1] - F[:-1, 1:] + F[1:, 1:]


#: a bin pair and shell whose pair weight is below this fraction of n_a n_b holds no pairs (rounding of the differences)
N_FLOOR = 1e-9
R_SMALL = VMB.R_SMALL


def bins_from_nodes(nodes, q_cube, cubes, x_edges, *, inside=None, marks=None, open_top: bool = False, n_edge=None) -> dict:
    """The mass-bin quantities from the threshold quantities on density nodes.

    ``nodes`` [n_node]: lg n of the samples, densest first; ``q_cube`` [n_node, n_node, n_r]: <1 + xi> of the pairs of
    samples; ``cubes``: name -> [n_node, n_node, n_r], the quantity of the member of sample i with a partner in sample j;
    ``x_edges``: lg n at the bin edges, strictly decreasing (ascending mass), inside the node range; ``inside``
    [n_node, n_node, n_r] bool: threshold pairs inside their minimum separation (zero pairs); ``marks``: name -> bool cube,
    carried to the bins (True where a corner with weight is marked); ``open_top``: add a top bin above the last edge;
    ``n_edge``: the number densities at the edges (default 10^x_edges).
    Returns ``N`` (the pair weight n_a n_b <1 + xi> of each bin pair and shell), ``n_bin``, the quantities under their names
    [n_bin, n_bin, n_r], ``inside_r_min`` (all four corners inside), ``zero_pair_corner`` and the marks."""
    nodes = np.asarray(nodes, float)
    x = np.asarray(x_edges, float)
    ne = x.size
    g1, g2 = (a.ravel() for a in np.meshgrid(x, x, indexing="ij"))
    nr = np.shape(q_cube)[-1]
    shape = (ne, ne, nr)
    q = MB.interp_pair_density(q_cube, nodes, g1, g2).reshape(shape)
    vals = {k: VMB.interp_linear(c, nodes, g1, g2).reshape(shape) for k, c in cubes.items()}
    ci = np.zeros(shape, bool) if inside is None else VMB.interp_linear(np.asarray(inside, float), nodes, g1, g2).reshape(shape) > 0.0
    mk = {k: VMB.interp_linear(np.asarray(c, float), nodes, g1, g2).reshape(shape) > 0.0 for k, c in (marks or {}).items()}
    n_edge = 10.0 ** x if n_edge is None else np.asarray(n_edge, float)
    F = n_edge[:, None, None] * n_edge[None, :, None] * np.where(ci, 0.0, q)
    FX = {k: np.where(ci, 0.0, F * v) for k, v in vals.items()}
    if open_top:                                                    # a last edge at infinite mass: no haloes, every sum zero
        pad = lambda a, fill: np.pad(a, ((0, 1), (0, 1), (0, 0)), constant_values=fill)   # noqa: E731
        F, FX = pad(F, 0.0), {k: pad(v, 0.0) for k, v in FX.items()}
        ci, mk = pad(ci, True), {k: pad(v, False) for k, v in mk.items()}
        n_edge = np.r_[n_edge, 0.0]
    N = mixed_difference_ordered(F)
    n_bin = n_edge[:-1] - n_edge[1:]
    ok = N > N_FLOOR * n_bin[:, None, None] * n_bin[None, :, None]
    N = np.where(ok, N, 0.0)
    out = {"N": N, "n_bin": n_bin, "n_edge": n_edge}
    for k, v in FX.items():
        out[k] = np.where(ok, mixed_difference_ordered(v) / np.where(ok, N, 1.0), np.nan)
    corners = lambda a: (a[:-1, :-1], a[1:, :-1], a[:-1, 1:], a[1:, 1:])                 # noqa: E731
    c4 = corners(ci)
    real = [np.ones_like(c4[0]), *(np.broadcast_to((n_edge[1:] > 0)[:, None, None], c4[0].shape),
                                   np.broadcast_to((n_edge[1:] > 0)[None, :, None], c4[0].shape))]
    real.append(real[1] & real[2])                                 # which of the four corners exist (not at infinite mass)
    all4 = np.all([c | ~e for c, e in zip(c4, real)], axis=0)
    any4 = np.any([c & e for c, e in zip(c4, real)], axis=0)
    out["inside_r_min"], out["zero_pair_corner"] = all4, any4 & ~all4
    for k, v in mk.items():
        out[k] = np.any(corners(v & ~ci), axis=0)
    return out


def node_inputs(m10_art, share_art, second_art, xi_art, theta, *, lg_extra=(), fill=True, tables="emulated", threads=1,
                seed_debias=None) -> dict:
    """The threshold quantities at one cosmology on the 33 trained samples and on the densities ``lg_extra`` sparser than them
    (served by the measured continuation): ``nodes`` (lg n, densest first), ``q`` (<1 + xi>), ``w``, ``par``, ``perp``
    [n, n, 59] ([member, partner]), ``inside``, ``filled`` and ``continued`` (bool cubes), ``r``, ``r_edges`` and the emulators'
    ``validity`` records."""
    extra = np.unique(np.asarray(lg_extra, float))[::-1]                 # densest first
    nodes = np.r_[np.asarray(share_art.lg_nbar_trained, float), extra]
    lg = nodes.tolist()
    m = m10_art.predict(theta, lg_nbar=lg, tables=tables, threads=threads, seed_debias=seed_debias)
    s = share_art.predict(theta, lg_nbar=lg, fill=fill)
    one = OS.onesided(m, s, allow_unvalidated=True)                      # the bins are blanked after the differencing (convert)
    r_edges = np.asarray(m["r_edges"], float)
    flip = lambda a: np.asarray(a)[::-1, ::-1]                          # densest first <-> halocat's order (sparsest first)   # noqa: E731
    par, perp, _, sec_filled, S = second_art.cubes_set(theta, OS.LGN_EDGE - extra[::-1], fill=fill, share=flip(s["cube"]), w=flip(one["w"]))
    sec = {"par": flip(par), "perp": flip(perp), "filled": flip(sec_filled),
           "validity": {"accuracy": dict(OS.SECOND_ACCURACY), "limits": list(OS.SECOND_LIMITS), "S_linear": S, "version": OS.SECOND_VERSION}}
    if not np.allclose(second_art.r_edges, r_edges):
        raise RuntimeError("the second moments are not on the shells of the share")
    rq, wq = VMB.shell_quadrature(r_edges, QUAD_POINTS)
    xres = xi_art.predict(theta, r=rq.ravel(), lg_nbar=lg, tables=tables, threads=threads, seed_debias=seed_debias)
    if not np.allclose(np.asarray(xres["lg_nbar"], float), nodes, rtol=0, atol=LEVEL_SNAP_DEX):
        raise RuntimeError("xi_hh_nbar_pt returned other samples than those asked for")
    q = 1.0 + VMB.shell_average(np.asarray(xres["xi_hh"], float), wq)
    n = nodes.size
    pi, pj = np.asarray(m["pair_i"], int), np.asarray(m["pair_j"], int)
    inside = VMB._pair_cube(np.asarray(m["inside_r_min"], bool), pi, pj, n, False)
    filled = VMB._pair_cube(np.asarray(s["filled"], bool), pi, pj, n, False) | np.asarray(sec["filled"], bool)
    cont = np.asarray(s["continued"], bool)
    continued = np.broadcast_to((cont[:, None] | cont[None, :])[:, :, None], filled.shape)
    return {"nodes": nodes, "q": q, "w": one["w"], "par": sec["par"], "perp": sec["perp"], "inside": inside, "filled": filled,
            "continued": continued,
            "r": np.asarray(m["r"], float), "r_edges": r_edges,
            "validity": {OS.LABEL: one["validity"], OS.SECOND_LABEL: sec["validity"], "xi_hh_nbar_pt": xres.get("validity")}}


def convert(m10_art, share_art, second_art, xi_art, hmf, theta, *, edges=None, density_edges=None, fill=True, tables="emulated",
            threads=1, seed_debias=None, allow_unvalidated=False) -> dict:
    """The one-sided velocities in mass bins at ONE cosmology from loaded emulators (module text).

    ``edges``: ascending log10 M bin edges in Msun/h (default 0.1 dex over [12.8, 14.1]); the last may be ``inf``.
    ``density_edges`` (in place of ``edges``, for tests against rank-selected bins): lg n at the edges, strictly decreasing; the
    mass function is then not used; a last value of ``-inf`` opens the top bin. ``allow_unvalidated``: return the numbers of the
    cells marked ``continued_small_r`` (a corner beyond the trained samples, shells centred inside 3.5 Mpc/h; NaN by default)."""
    theta = np.asarray(theta, dtype=np.float64)
    if theta.ndim == 2 and theta.shape[0] == 1:
        theta = theta[0]
    if theta.ndim != 1 or theta.size != len(share_art.theta_keys):
        raise ValueError(f"{LABEL} takes ONE cosmology per call, theta = {tuple(share_art.theta_keys)}; got shape {theta.shape}")
    trained = np.asarray(share_art.lg_nbar_trained, float)
    dense, sparse, floor = float(trained[0]), float(trained[-1]), OS.LGN_CONTINUED_MIN
    hmf_continued = None
    if density_edges is not None:
        if edges is not None:
            raise ValueError("give edges (masses) or density_edges, not both")
        x_all = np.asarray(density_edges, dtype=np.float64).reshape(-1)
        open_top = bool(np.isneginf(x_all[-1]))
        x_e = x_all[:-1] if open_top else x_all
        if x_e.size < (1 if open_top else 2) or not np.all(np.isfinite(x_e)) or np.any(np.diff(x_e) >= 0.0):
            raise ValueError("the density edges must be finite and strictly decreasing (the last may be -inf)")
        edges_out = np.full(x_all.size, np.nan)
    else:
        e_all = DEFAULT_EDGES.copy() if edges is None else np.asarray(edges, dtype=np.float64).reshape(-1)
        open_top = bool(np.isposinf(e_all[-1]))
        e = e_all[:-1] if open_top else e_all
        if e.size < (1 if open_top else 2) or not np.all(np.isfinite(e)) or np.any(np.diff(e) <= 0.0):
            raise ValueError("the mass-bin edges must be finite and strictly ascending (log10 M in Msun/h; the last may be inf)")
        x_e, hmf_continued = MB.edge_densities(hmf, theta, e)
        edges_out = e_all.copy()
    what = (lambda k: f"density edge lg n = {x_e[k]:.3f}") if density_edges is not None else (lambda k: f"edge log10 M = {edges_out[k]:g} (lg n = {x_e[k]:.3f} at this cosmology)")
    if x_e[0] > dense + LEVEL_SNAP_DEX:
        raise ValueError(f"the {what(0)} is denser than the densest trained sample ({dense:.3f}); raise the lowest edge")
    if x_e[-1] < floor - LEVEL_SNAP_DEX:
        k = int(np.argmax(x_e < floor - LEVEL_SNAP_DEX))
        raise ValueError(f"the {what(k)} is sparser than the sparsest density the one-sided velocities serve ({floor}); "
                         "lower the highest finite edge (the last edge may be inf for every halo above it)")
    ext = x_e < sparse - LEVEL_SNAP_DEX                                   # edges served by the measured continuation
    x_use = np.clip(x_e, None, dense)
    x_use = np.where(~ext & (x_use < sparse), sparse, x_use)              # within the snap distance of the sparsest trained sample
    inp = node_inputs(m10_art, share_art, second_art, xi_art, theta, lg_extra=x_e[ext], fill=fill, tables=tables, threads=threads,
                      seed_debias=seed_debias)
    nodes = inp["nodes"]
    b = bins_from_nodes(nodes, inp["q"], {k: inp[k] for k in QUANTITIES}, x_use, inside=inp["inside"],
                        marks={"filled_corner": inp["filled"], "continued_corner": inp["continued"]}, open_top=open_top, n_edge=10.0 ** x_e)
    n_bin = b["n_bin"]
    with np.errstate(invalid="ignore", divide="ignore"):
        q_bin = b["N"] / (n_bin[:, None, None] * n_bin[None, :, None])
    trained_edge = float(np.asarray(m10_art.lg_nbar, float)[-1])
    no_value = (b["N"] > 0.0) & ~np.isfinite(b["w"] + b["par"] + b["perp"])
    small = b["continued_corner"] & (inp["r"] < OS.R_CONTINUED_MIN)[None, None, :]
    if not allow_unvalidated:                                             # after the differencing (module text)
        for k in QUANTITIES:
            b[k] = np.where(small, np.nan, b[k])
    var_par = b["par"] - b["w"] ** 2
    with np.errstate(invalid="ignore"):
        signs = {"par_not_positive": np.isfinite(b["par"]) & ~(b["par"] > 0), "perp_not_positive": np.isfinite(b["perp"]) & ~(b["perp"] > 0),
                 "var_par_negative": np.isfinite(var_par) & (var_par < 0)}
    out = {"w": b["w"], "par": b["par"], "perp": b["perp"], "var_par": var_par, "m10": -(b["w"] + np.swapaxes(b["w"], 0, 1)), **signs,
           "small_r": inp["r"] < R_SMALL, "no_value": no_value, "continued_small_r": small,
           "r": inp["r"].copy(), "r_edges": inp["r_edges"].copy(), "kind": "bin averages", "bin_edges": edges_out,
           "n_bin": n_bin, "N_bin": b["N"], "xi_shell": q_bin - 1.0, "density_edge_coordinates": np.r_[x_e, -np.inf] if open_top else x_e.copy(),
           "inside_r_min": b["inside_r_min"], "zero_pair_corner": b["zero_pair_corner"], "filled_corner": b["filled_corner"],
           "continued_corner": b["continued_corner"], "edge_continued": np.r_[ext, True] if open_top else ext.copy(),
           "weight_nonpositive": ~(b["N"] > 0.0), "edge_beyond_trained_m10": np.r_[x_e, -np.inf][:n_bin.size + 1] < trained_edge - LEVEL_SNAP_DEX,
           "enlargement": b["n_edge"][:-1] / n_bin, "open_top_bin": open_top, "units": dict(UNITS), "definition": dict(DEFINITION),
           "theta": theta.copy(), "theta_keys": tuple(share_art.theta_keys), "gravity": str(share_art.gravity),
           "redshift": float(share_art.redshift), "route": "pt_threshold_onesided_massbin"}
    out["validity"] = {
        "method": "mass edges to densities by the mass function; the pair density <1 + xi> and the one-sided quantities of the "
                  "threshold pairs on halocat's 33 samples, interpolated linearly in (lg n_1, lg n_2) (ln(1 + xi) for the pair "
                  "density); the four-corner difference of the pair-weighted sums for ORDERED pairs (member, partner)",
        "inputs": {"w": f"{OS.M10_LABEL} x {OS.SHARE_LABEL}", "par, perp": OS.SECOND_LABEL, "pair_weights": "xi_hh_nbar_pt",
                   "mass_to_density": "hmf" if density_edges is None else "not used (density edges given)"},
        "fill": {"used": bool(fill), "cells_with_a_filled_corner": int(b["filled_corner"].sum()), "statement": OS.FILL},
        "sign_marks": {k: int(v.sum()) for k, v in signs.items()},
        "continuation": {"edges_continued": int(ext.sum()), "cells_with_a_continued_corner": int(b["continued_corner"].sum()),
                         "statement": OS.CONTINUATION, "limits": list(OS.CONTINUATION_LIMITS),
                         "accuracy": second_art.meta.get("continuation_accuracy"),
                         "small_separations": {"cells_marked": int(small.sum()), "returned": bool(allow_unvalidated),
                                               "statement": OS.CONTINUED_SMALL_R}},
        "accuracy": {**ACCURACY, "tables": second_art.meta.get("massbin_accuracy_tables")}, "limits": list(LIMITS), "record": RECORD,
        "mass_function_continuation_used": hmf_continued,
        "n_cells_inside_minimum_separation": int(b["inside_r_min"].sum()), "n_cells_zero_pair_corner": int(b["zero_pair_corner"].sum()),
        "n_cells_without_a_value": int((~np.isfinite(b["w"])).sum()), "n_cells_blanked_inside_3p5": int(small.sum()) * (not allow_unvalidated),
        "seed_treatment": {"share": OS.SEED_TREATMENT, "second moments": OS.SECOND_SEED_TREATMENT,
                           "m10, xi, hmf": "as their own labels (data side; no correction at prediction time)"},
        "threshold_emulators": inp["validity"], "redshift_true": OS.REDSHIFT_TRUE}
    return out


class VelMassBinOnesidedProperty(DerivedProperty):
    """``vel_massbin_onesided``: w, par, perp [n_bin, n_bin, 59] of the member in mass bin a with a partner in mass bin b."""

    name = LABEL
    depends_on = (OS.M10_LABEL, OS.SHARE_LABEL, OS.SECOND_LABEL, "xi_hh_nbar_pt", "hmf")
    external_deps = ()

    def derive(self, deps: dict, theta, *, edges=None, density_edges=None, fill=True, threads=1, seed_debias=None, return_var=False,
               tables="emulated", allow_unvalidated=False):
        if return_var:
            raise NotImplementedError(f"{self.name} serves no predictive variance (its threshold emulators have none)")
        return convert(deps[OS.M10_LABEL], deps[OS.SHARE_LABEL], deps[OS.SECOND_LABEL], deps["xi_hh_nbar_pt"], deps["hmf"], theta,
                       edges=edges, density_edges=density_edges, fill=fill, tables=tables, threads=threads, seed_debias=seed_debias,
                       allow_unvalidated=allow_unvalidated)

    def validate(self, deps: dict, theta=None, **kw) -> dict:
        return {"record": RECORD, "statement": dict(ACCURACY), "limits": list(LIMITS)}


__all__ = ["VelMassBinOnesidedProperty", "convert", "bins_from_nodes", "node_inputs", "mixed_difference_ordered", "LABEL", "ACCURACY",
           "LIMITS", "DEFAULT_EDGES"]
