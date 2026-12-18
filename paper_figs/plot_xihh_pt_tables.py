#!/usr/bin/env python3
"""Examples of the one-loop perturbation-theory tables of the halo correlation function (paper figure).

The backbone of the density-threshold emulators is

    xi_PT = sum_ab beta_a beta_b T_ab(r) + alpha_0 C(r) - 1,   beta = (1, b1L, b2L, 0, 0),

so that, with the tidal and cubic biases at zero, six entries of the symmetric table T matter: the transforms of
the terms of the one-loop Lagrangian power spectrum (Chen, Vlah & White 2020, their equation 4.11; the paper's
equations for P_LPT and its transform).  The figure shows, for one cosmology (default the F5 fiducial), r^2 times
the contribution of each term to xi_PT for one sample (default log10 nbar = -3.00), i.e. the term multiplied by its
bias parameters at the emulated b1 and alpha_0 of the cosmology: the matter term (the first entry of T minus one),
the term in b1L (2 b1L T_01), the term in b1L^2, the three terms with b2L together, and the counterterm alpha_0 C.
These five curves add up to the full xi_PT (black line, checked when drawn), drawn with the measured xi_hh of the
suite, the mean of its 100 realisations (points).  History: until 2026-12-18 the curves were the terms before
multiplication by the bias parameters, in two panels (b1L terms above; b2L terms and C times ten below); the
lower panel was removed and the curves weighted on 2026-12-18, so that they add up to xi_PT.

Nothing is computed: the script reads the tables stored by ptbackbone for the fiducial cosmologies
(``<data_root>/smallscale/v6/figures/runtime_tables_<FID>.npz``: the unbinned lattice tables ``rl``, ``T``
[5, 5, n] and ``C`` at the suite's cosmology, from CAMB and velocileptors as in the released emulator).  House
style (the style file beside ``haloemu/campaigns/plot_hmf_ratio.py``); one column, a 5.2 in
drawing printed at 3.33 in.

Example::

    python paper_figs/plot_xihh_pt_tables.py --out paper_figs/figs/xihh_pt_tables_fRn1.pdf
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
HOUSE_STYLE = os.path.join(os.path.dirname(_HERE), "haloemu", "campaigns", "chz-paper.mplstyle")
TABLES = "<data>/ptbackbone_explore/smallscale/v6/figures/runtime_tables_{fid}.npz"
SUITE = "<data>/ptbackbone_explore/smallscale/v6/smallscale_{fid}.npz"
PALETTE = ("#1d4e89", "#20b2aa", "#edae49", "#d1495b")
# the third term of each panel: rose and dash-dotted, in place of a gold dotted line, which was hard to see on
# white; the counterterm takes the purple of the paper palette, densely dotted
C_THIRD, LS_THIRD, C_COUNTER, LS_COUNTER = "#d1495b", "-.", "#6a4c93", (0, (1.0, 1.0))
R_MIN = 0.5                                     # the smallest data bin is at 0.57 Mpc/h (2026-12-18; was 1.8)
RS = 40.0                                       # the r axis: logarithmic below RS, linear above (no kink)
SLOPE = 1.0 / (RS * np.log(10.0))


def _fwd(r):
    r = np.asarray(r, float)
    return np.where(r < RS, np.log10(np.maximum(r, 1e-30)), np.log10(RS) + SLOPE * (r - RS))


def _inv(x):
    x = np.asarray(x, float)
    return np.where(x < np.log10(RS), 10.0 ** np.minimum(x, np.log10(RS)), RS + (x - np.log10(RS)) / SLOPE)


def mixed_axis(ax):
    ax.set_xscale("function", functions=(_fwd, _inv))
    ax.set_xlim(R_MIN, 125)
    ax.set_xticks([0.5, 1, 2, 5, 10, 40, 80, 120])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10", "40", "80", "120"])
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 3, 4, 6, 7, 8, 9, 20, 30, 60, 100], minor=True)


def b2_lagrangian(b1L):
    """The quadratic Lagrangian bias of the backbone: the mean relation of Lazeyras et al. (2016) for the Eulerian
    b2(b1), minus (8/21) b1L (as ptbackbone's ``ptbb.fit.core.b2_lazeyras_lagrangian``)."""
    bE = 1.0 + b1L
    return 0.412 - 2.143 * bE + 0.929 * bE ** 2 + 0.008 * bE ** 3 - 8.0 / 21.0 * b1L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(_HERE, "figs", "xihh_pt_tables_fRn1.pdf"))
    ap.add_argument("--fiducial", default="F5", choices=("LCDM", "F5", "F6"))
    ap.add_argument("--level", type=int, default=1,
                    help="the sample whose full xi_hh is drawn, as an index of the density grid, densest first "
                         "(default 1: log10 nbar = -3.00)")
    args = ap.parse_args(argv)

    c = np.load(TABLES.format(fid=args.fiducial))
    r, T, C = c["rl"], c["T"], c["C"]
    if not np.allclose(T, np.swapaxes(T, 0, 1)):
        raise ValueError("the table is not symmetric")
    m = (r >= R_MIN) & (r <= 125.0)
    r, T, C = r[m], T[:, :, m], C[m]
    # the sample: the emulated b1 and alpha_0 of the cosmology, and the measured xi_hh of the suite
    z = np.load(SUITE.format(fid=args.fiducial))
    if not np.array_equal(z["theta"], c["theta"]):
        raise ValueError("the tables and the suite's record are not at the same cosmology")
    lv = args.level
    pair = int(np.flatnonzero((z["pair_i"] == lv) & (z["pair_j"] == lv))[0])
    b1L, a0, lgn = float(z["b1E"][lv]) - 1.0, float(z["alpha0"]), float(z["lg_nbar"][lv])
    beta = np.array([1.0, b1L, b2_lagrangian(b1L), 0.0, 0.0])
    xi_pt = np.einsum("a,abr,b->r", beta, T, beta) + a0 * C - 1.0
    rs, xs, es = z["r_all"], z["xi100_all"][pair], z["sig100_all"][pair]
    ms = (rs >= R_MIN) & (rs <= 125.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.interp(rs[ms], r, xi_pt) / xs[ms] - 1.0
    print(f"sample lg nbar = {lgn:.3f}: b1 = {1 + b1L:.3f}, b2L = {beta[2]:.3f}, alpha0 = {a0:.2f}; "
          "sum / simulations - 1 at " + ", ".join(f"{a:.0f}: {100 * b:+.1f} per cent" for a, b in
                                                 zip(rs[ms][[4, 9, 14, 20, 30]], off[[4, 9, 14, 20, 30]])))
    # the contribution of each term to xi_PT (2026-12-18): the term times its bias parameters, so that they add up
    upper = [(T[0, 0] - 1.0, r"$1$", PALETTE[0], "-"),
             (2.0 * b1L * T[0, 1], r"$b_1^{\rm L}$", PALETTE[1], "--"),
             (b1L ** 2 * T[1, 1], r"$(b_1^{\rm L})^2$", C_THIRD, LS_THIRD),
             (2.0 * beta[2] * (T[0, 2] + b1L * T[1, 2]) + beta[2] ** 2 * T[2, 2], r"$b_2^{\rm L}$ terms", "#edae49", "-"),   # gold, solid: dotted gold is hard to see
             (a0 * C, r"$\alpha_0 C$", C_COUNTER, LS_COUNTER)]
    if not np.allclose(sum(y for y, *_ in upper), xi_pt):
        raise ValueError("the contributions do not add up to xi_PT")

    with plt.style.context(HOUSE_STYLE):
        # one panel since 2026-12-18 (see the module docstring), as tall as the former upper panel
        fig, ax = plt.subplots(figsize=(5.2, 4.3))
        for y, lab, col, ls in upper:
            ax.plot(r, r ** 2 * y, ls=ls, color=col, lw=1.7, label=lab)
        mixed_axis(ax)
        ax.set_ylabel(r"$r^2\xi_{\rm hh}\ [h^{-2}\,\mathrm{Mpc}^2]$")   # (2026-12-18, was "r^2 x term")
        ax.axhline(0.0, color="k", lw=0.8, zorder=0)       # some contributions change sign
        ax.set_ylim(-8, 72)
        terms_legend = ax.legend(loc="upper right", labelspacing=0.3)   # no title (2026-12-18)
        full, = ax.plot(r, r ** 2 * xi_pt, "-", color="k", lw=1.7, zorder=4)
        sim = ax.errorbar(rs[ms], (rs ** 2 * xs)[ms], (rs ** 2 * es)[ms], fmt="o", ms=4.4, mfc="white", mec="k", mew=0.9,
                          ecolor="k", elinewidth=0.8, capsize=0, ls="none", zorder=5)   # white centre, black edge
        ax.legend([sim, full], ["F5 simulations" if args.fiducial == "F5" else "simulations", r"$\xi_{\rm PT}$"],
                  loc="upper left", title=rf"$\log_{{10}}\bar n={lgn:.2f}$", title_fontsize=11.5,
                  labelspacing=0.3, borderaxespad=0.4)
        ax.add_artist(terms_legend)
        ax.set_xlabel(r"$r\ [h^{-1}\,\mathrm{Mpc}]$")
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        fig.savefig(args.out, bbox_inches="tight")
        plt.close(fig)
    for r0 in (5.0, 20.0, 50.0, 100.0):
        i = int(np.argmin(np.abs(r - r0)))
        print(f"r = {r[i]:6.1f}: " + ", ".join(f"{lab} {r[i] ** 2 * y[i]:+.2f}" for y, lab, _, _ in upper))
    print(f"[plot-xihh-pt-tables] {args.fiducial}, theta {c['theta']}; wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
