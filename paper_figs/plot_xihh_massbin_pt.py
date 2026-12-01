#!/usr/bin/env python3
"""The halo correlation function in mass bins against the simulations (paper figure).

The companion of ``plot_xihh_pt_fullrange.py`` for mass-selected samples, in
the same style (F5 black, F6 red, solid lines of one width, grey bands).  Two
rows of three columns:

- top row: the auto-correlations of three bins of 0.1 dex in halo mass;
- bottom row: the three cross-correlations of those bins;

and in every column an upper panel with r^2 xi_hh of the F5 and F6 fiducial
suites, the mean of realisations 6-100 (points, with the error of the mean)
and the prediction (lines), and a lower panel with xi_sim / xi_emu - 1 of the
two suites, the error of the F5 mean as a grey band.

The prediction is haloemu's ``xi_hh_massbin``: the emulator of the samples of
fixed number density (``xi_hh_nbar``) converted to mass bins, with the mass
edges turned into number densities by the emulated mass function.  Nothing is
computed here: the script reads the arrays of the recipe's test against the
simulations, ``analysis/xi_hh_massbin_plan_20261113_v1/results/arrays_A2_fRn1_imodel{0,-1}.npz``
(18 bins of 0.1 dex over [12.8, 14.6], 40 separation bins; written by that
folder's ``run_acceptance.py``).  Only separations from 2.03 Mpc/h outward
are drawn, the range for which the recipe serves numbers.

No panel shows training cosmologies: mass bins were measured for eight of
them only, on the realisations that share the training initial conditions
and without the correction for them, so they are no test of the prediction.

Example::

    python paper_figs/plot_xihh_massbin_pt.py --out paper_figs/figs/xihh_massbin_pt_fRn1.pdf
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
from haloemu.campaigns.paper_style import apply as apply_style, C_BAND, C_NOISE  # noqa: E402
apply_style(usetex=True)

RECORD = os.path.join(os.path.dirname(_HERE), "analysis", "xi_hh_massbin_plan_20261113_v1", "results")
SUITES = {"F5": "arrays_A2_fRn1_imodel0.npz", "F6": "arrays_A2_fRn1_imodel-1.npz"}
C_SUITE = {"F5": "black", "F6": "red"}          # as in the paper's Fig. 2
LW = 1.2
R_MIN = 2.03                                    # the recipe serves no numbers below
HANDOVER = (40.0, 50.0)                         # the hand-over of the threshold emulator to perturbation theory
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
    ax.set_xlim(1.8, 125)
    ax.set_xticks([2, 5, 10, 40, 80, 120])
    ax.set_xticklabels(["2", "5", "10", "40", "80", "120"])
    ax.set_xticks([3, 4, 6, 7, 8, 9, 20, 30, 60, 100], minor=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(_HERE, "figs", "xihh_massbin_pt_fRn1.pdf"))
    ap.add_argument("--bins", type=int, nargs=3, default=(0, 4, 12), metavar="I",
                    help="three mass bins, as indices of the 18 bins of 0.1 dex from 12.8 "
                         "(default 0 4 12: [12.8, 12.9), [13.2, 13.3) and [14.0, 14.1))")
    ap.add_argument("--ylim-auto", type=float, nargs=3, default=(5.0, 10.0, 15.0),
                    help="ranges of the difference panels of the auto-correlations, per cent")
    ap.add_argument("--ylim-cross", type=float, nargs=3, default=(5.0, 10.0, 10.0),
                    help="ranges of the difference panels of the cross-correlations, per cent")
    args = ap.parse_args(argv)
    b = list(args.bins)
    S = {name: np.load(os.path.join(RECORD, f)) for name, f in SUITES.items()}
    r, edges = S["F5"]["r"], S["F5"]["bin_edges"]
    for name in S:
        if not (np.allclose(S[name]["r"], r) and np.allclose(S[name]["bin_edges"], edges)):
            raise ValueError("the two suites are not on the same bins")
    m = (r >= R_MIN) & (r < 120.5)
    rows = [("auto", [(b[0], b[0]), (b[1], b[1]), (b[2], b[2])], args.ylim_auto),
            ("cross", [(b[0], b[1]), (b[0], b[2]), (b[1], b[2])], args.ylim_cross)]

    def lab(i):
        return rf"[{edges[i]:.1f},{edges[i + 1]:.1f})"

    def rms(v):
        return float(np.sqrt(np.nanmean(np.asarray(v) ** 2)))

    fig = plt.figure(figsize=(10.5, 7.8))
    outer = fig.add_gridspec(2, 3, hspace=0.30, wspace=0.26)
    rec = {"bin_edges": [float(e) for e in edges], "bins": b, "record": RECORD, "pairs": {}}
    for irow, (kind, pairs, ylims) in enumerate(rows):
        for k, (i, j) in enumerate(pairs):
            sub = outer[irow, k].subgridspec(2, 1, height_ratios=[2.1, 1.0], hspace=0.0)
            a, d = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
            for ax in (a, d):
                ax.axvspan(*HANDOVER, color=C_NOISE, alpha=0.22, lw=0, zorder=-3)
                ax.axhline(0.0, color="k", lw=0.7, zorder=-1)
            top, e = 0.0, {}
            for name in ("F6", "F5"):                       # F6 under F5: they coincide in places
                z, col, zo = S[name], C_SUITE[name], 3 if name == "F5" else 2
                t, s, p = z["truth"][i, j], z["sigma"][i, j], z["pred"][i, j]
                a.plot(r[m], (r ** 2 * p)[m], "-", color=col, lw=LW, zorder=zo)
                a.errorbar(r[m], (r ** 2 * t)[m], (r ** 2 * s)[m], fmt="o", ms=3.0, mfc="white", mec=col, mew=0.7,
                           ecolor=col, elinewidth=0.7, ls="none", zorder=zo + 4)
                top = max(top, np.nanmax((r ** 2 * t)[m]))
                with np.errstate(divide="ignore", invalid="ignore"):
                    res = 100 * (t / p - 1)
                d.plot(r[m], res[m], "-", color=col, lw=LW, zorder=zo)
                e[name] = {f"{lo:g}-{hi:g}": rms(res[(r >= lo) & (r < hi)])
                           for lo, hi in ((2.03, 10.0), (10.0, 30.0), (30.0, 50.0), (50.0, 120.5))}
            z5 = S["F5"]
            with np.errstate(divide="ignore", invalid="ignore"):
                band = 100 * (z5["sigma"][i, j] / np.abs(z5["pred"][i, j]))
            d.fill_between(r[m], -band[m], band[m], color=C_BAND, lw=0, zorder=-2)
            title = (rf"$\log_{{10}}M\in{lab(i)}$" if i == j else rf"${lab(i)}\times{lab(j)}$")
            a.set_title(title, fontsize=12, pad=4)
            a.set_ylim(-0.06 * top, 1.14 * top)
            d.set_ylim(-ylims[k], ylims[k])
            mixed_axis(a)
            mixed_axis(d)
            a.tick_params(labelbottom=False)
            d.set_xlabel(r"$r\ [h^{-1}\,\mathrm{Mpc}]$")
            if k == 0:
                a.set_ylabel(r"$r^2\xi_{\rm hh}\ [h^{-2}\,\mathrm{Mpc}^2]$")
                d.set_ylabel(r"$\xi_{\rm sim}/\xi_{\rm emu}-1\ (\%)$")
            if irow == 0 and k == 0:
                a.legend([Line2D([], [], color=C_SUITE["F5"], lw=LW), Line2D([], [], color=C_SUITE["F6"], lw=LW)],
                         ["F5", "F6"], loc="upper left", fontsize=9, handlelength=2.0, borderaxespad=0.3, labelspacing=0.2)
            rec["pairs"][f"{lab(i)}x{lab(j)}"] = e

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight", pad_inches=0.03)
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump(rec, f, indent=1)
    for key, e in rec["pairs"].items():
        print(key, {n: {rg: round(v, 2) for rg, v in q.items()} for n, q in e.items()})
    print(f"[plot-xihh-massbin-pt] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
