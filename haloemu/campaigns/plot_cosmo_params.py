#!/usr/bin/env python3
"""Parameter-space corner plot of the DEGRACE-pilot f(R) design.

Shows the five-dimensional theta = (Omega_m, h, S_8, n_s, log|f_R0|) of the
64-model training design and the two f(R) fiducial cosmologies at the Planck
parameters, F5 (imodel 0) and F6 (imodel -1; they differ in log|f_R0| alone,
so their stars coincide in the panels without it), in the style of
Fig. 1 of the halo streaming model paper (arXiv:2603.10179; its script is
freyja's ``paper_figs/cosmo_params.py``): a seaborn corner plot with the
default seaborn theme, black dots for the training cosmologies, stars for
the fiducial cosmologies (red here, navy there) and histograms on the
diagonal.  That paper splits its cosmologies into a training and a test
set; here all 64 are training cosmologies.

With ``--supplement`` the 8 supplemental infill models (imodel 65-72: the
screening-transition maximin 65-67 + the signal-weighted "widea" 68-72) are
drawn as red diamonds; the paper's figure leaves them out.  PDF only.

    python haloemu/campaigns/plot_cosmo_params.py
"""
from __future__ import annotations
import argparse
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns

from halocat.cosmology import get_cosmology  # noqa: E402

sns.set_theme()
matplotlib.rcParams.update({
    "text.usetex": True,
    "font.size": 24,
    "axes.titlesize": 18,
    "axes.labelsize": 26,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "xtick.top": True,
    "ytick.right": True,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "text.latex.preamble": r"\usepackage{amsmath}\usepackage{physics}",
})

PARAMS = [("Omega_m", r"$\Omega_{\mathrm{m}0}$"),
          ("h", r"$h$"),
          ("S_8", r"$S_{8}$"),
          ("n_s", r"$n_{\mathrm{s}}$"),
          ("logf_R0", r"$\log_{10}|f_{R0}|$")]
TRAIN_LABEL = r"$\mathrm{training}$"
SUPP_LABEL = r"$\mathrm{supplemental}$"
FIDUCIAL_LABEL = r"$\mathrm{fiducial}$"
STAR_COLOR = "red"          # matplotlib's red; the halo streaming model paper uses navy
# the points of the training cosmologies: a deep-blue face (the paper palette's blue, half
# transparent) with a thin white rim; the stars keep a dark outline, which lifts them off the points
DOT_FACE = matplotlib.colors.to_rgba("#1d4e89", 0.6)
DOT_EDGE = "white"
STAR_EDGE = "#1f2430"
DOT_LW = 0.6


def theta(imodels):
    return np.array([[get_cosmology("fRn1", m)[k] for k, _ in PARAMS]
                     for m in imodels], dtype=float)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.path.join(
        _HERE, "..", "..", "doc", "figs", "cosmo_params_fRn1.pdf"))
    p.add_argument("--supplement", action="store_true",
                   help="also draw the eight supplemental cosmologies (imodel 65-72)")
    p.add_argument("--dot-size", type=float, default=90.0,
                   help="area of the points of the training cosmologies, in points^2 (seaborn's default is 36)")
    args = p.parse_args(argv)

    columns = [lab for _, lab in PARAMS]
    design = theta(range(1, 65))
    frames = [pd.DataFrame(design, columns=columns).assign(dataset=TRAIN_LABEL)]
    hue_order, palette, markers = [TRAIN_LABEL], ["k"], ["."]
    if args.supplement:
        frames.append(pd.DataFrame(theta(range(65, 73)), columns=columns).assign(dataset=SUPP_LABEL))
        hue_order, palette, markers = hue_order + [SUPP_LABEL], palette + ["red"], markers + ["D"]
    df = pd.concat(frames, ignore_index=True)
    fids = [dict(zip(columns, t)) for t in theta([0, -1])]      # F5 and F6

    dot_kws = dict(s=args.dot_size, linewidth=DOT_LW)
    pair = sns.pairplot(df, diag_kind="hist", corner=True, plot_kws=dot_kws, height=1.8,
                        hue="dataset", hue_order=hue_order, palette=palette, markers=markers)
    pair.fig.subplots_adjust(hspace=0.05, wspace=0.05)
    for y_var, row in zip(pair.y_vars, pair.axes):
        for x_var, ax in zip(pair.x_vars, row):
            if ax is None or x_var == y_var:
                continue
            if not args.supplement:                         # face and outline of the training points (set after
                for coll in ax.collections:                 # seaborn's own colours, which tie the two together)
                    coll.set_facecolor(DOT_FACE)
                    coll.set_edgecolor(DOT_EDGE)
                    coll.set_linewidth(DOT_LW)
            for fid in fids:
                ax.scatter(fid[x_var], fid[y_var], marker="*", s=300, c=STAR_COLOR, edgecolors=STAR_EDGE,
                           linewidths=DOT_LW, zorder=10)
    if pair._legend is not None:
        pair._legend.remove()
    handles = [Line2D([], [], marker=".", linestyle="None", markersize=18, markerfacecolor=DOT_FACE,
                      markeredgecolor=DOT_EDGE, markeredgewidth=DOT_LW)]
    labels = [TRAIN_LABEL]
    if args.supplement:
        handles.append(Line2D([], [], marker="D", color="red", linestyle="None", markersize=9))
        labels.append(SUPP_LABEL)
    handles.append(Line2D([], [], marker="*", color=STAR_COLOR, markeredgecolor=STAR_EDGE, markeredgewidth=DOT_LW,
                          linestyle="None", markersize=16))
    labels.append(FIDUCIAL_LABEL)
    pair.fig.legend(handles=handles, labels=labels, loc="upper left", bbox_to_anchor=(.55, .90), frameon=True,
                    fontsize=26)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pair.fig.savefig(args.out, bbox_inches="tight", pad_inches=0.05)
    plt.close(pair.fig)
    print(f"[cosmo-params] design {design.shape[0]}, supplement {8 if args.supplement else 0}, "
          f"fiducial {len(fids)}; wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
