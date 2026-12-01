#!/usr/bin/env python3
"""The halo correlation function emulator against the simulations (paper figure).

The auto-correlations of three samples of fixed number density (default:
log10 nbar = -3.00, -4.47 and -5.15), one column each, drawn in the style of
the paper's Fig. 2 (F5 black, F6 red, solid lines of one width, grey bands):

- top row, upper panels: r^2 xi_hh of the F5 and F6 fiducial suites, the mean
  of their 100 realisations (points, with the error of the mean) and the
  emulator (lines); the shaded strip marks the hand-over from the small-scale
  part of the prediction to the perturbation-theory backbone;
- top row, lower panels: xi_sim / xi_emu - 1 of the two suites on the measured
  bins, with the error of the F5 100-realisation mean as a grey band;
- bottom row, upper panels: the data of the whole f(R) training set
  (five-realisation means, corrected for the shared initial phases);
- bottom row, lower panels: xi_sim / xi_emu - 1 for every training cosmology,
  each predicted by the emulator trained on all of them, with their median.

The emulators are the released ones (ptbackbone thr-v2.1 and smallscale-v6,
served by haloemu as b_nbar / xi_hh_nbar).  Nothing is refitted: the script
reads the arrays stored by ptbackbone's runs (its ``smallscale_<FID>.npz``,
``figures/runtime_tables_<FID>.npz`` and ``figures/training_bins_fRn1_*.npz``)
and evaluates the emulator at the two fiducial cosmologies with
``ptbb.smallscale.predict.XiHH``, as ptbackbone's own
``scripts/paper_smallscale_figures.py`` does.  It therefore runs with the
ptbackbone python (seconds, under 2 GB of memory).

Example, with ptbackbone and this repository on the Python path::

    python paper_figs/plot_xihh_pt_fullrange.py --out paper_figs/figs/xihh_pt_fullrange_fRn1.pdf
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

from haloemu.campaigns.paper_style import apply as apply_style, C_BAND, C_NOISE, C_TRAIN  # noqa: E402
apply_style(usetex=True)

from ptbb.config import load_config  # noqa: E402
from ptbb.smallscale import model  # noqa: E402
from ptbb.smallscale.predict import FILES, XiHH  # noqa: E402
from ptbb.smallscale.settings import Settings, output_dir  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
C_SUITE = {"F5": "black", "F6": "red"}          # as in the paper's Fig. 2
LW = 1.2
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
    ax.set_xlim(0.5, 125)
    ax.set_xticks([1, 2, 5, 10, 40, 80, 120])
    ax.set_xticklabels(["1", "2", "5", "10", "40", "80", "120"])
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 3, 4, 6, 7, 8, 9, 20, 30, 60, 100], minor=True)


def suite(src: str, name: str, P: XiHH, levels: list[int], st: Settings) -> dict:
    """One fiducial suite: for the auto-correlation of each level, the 100-realisation mean and the emulator on the
    bins and on a fine grid."""
    z = np.load(os.path.join(src, f"smallscale_{name}.npz"))
    c = np.load(os.path.join(src, "figures", f"runtime_tables_{name}.npz"))
    if not np.array_equal(c["theta"], z["theta"]):
        raise ValueError(f"{name}: the stored tables are not those of the suite's cosmology")
    tab = model.Tables(c["rl"], c["T"], c["C"], c["rlin"], c["xlin"])
    th = z["theta"]
    rq = np.exp(np.linspace(np.log(0.5), np.log(120.0), 900))
    xb = P.predict(th, tables=tab)["xi"]
    xq = P.predict(th, r=rq, tables=tab)["xi"]
    out = {"r": z["r_all"], "rq": rq, "lg_nbar": z["lg_nbar"], "theta": th, "levels": {}}
    for lv in levels:
        p = int(np.flatnonzero((z["pair_i"] == lv) & (z["pair_j"] == lv))[0])
        out["levels"][lv] = {"pair_index": p, "xi100": z["xi100_all"][p], "sig100": z["sig100_all"][p], "emu_bins": xb[p],
                             "emu": xq[p]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(_HERE, "figs", "xihh_pt_fullrange_fRn1.pdf"))
    ap.add_argument("--levels", type=int, nargs=3, default=(1, 16, 23), metavar="I",
                    help="three samples, as indices of the density grid, densest first "
                         "(default 1 16 23: log10 nbar = -3.00, -4.47 and -5.15)")
    ap.add_argument("--ylim-fid", type=float, nargs=3, default=(5.0, 5.0, 10.0),
                    help="ranges of the difference panels of the fiducial suites, per cent")
    ap.add_argument("--ylim-train", type=float, nargs=3, default=(10.0, 20.0, 40.0),
                    help="ranges of the difference panels of the training set, per cent")
    args = ap.parse_args(argv)
    levels = list(args.levels)

    st = Settings()
    src = output_dir(load_config()["paths"]["data_root"])
    P = XiHH("fRn1")
    S = {name: suite(src, name, P, levels, st) for name in ("F5", "F6")}
    tr = np.load(os.path.join(src, "figures", f"training_bins_fRn1_{FILES['fRn1'][:-4]}.npz"))
    r, rq, lgn = S["F5"]["r"], S["F5"]["rq"], S["F5"]["lg_nbar"]
    m = r < 120.5

    fig = plt.figure(figsize=(10.5, 7.8))
    outer = fig.add_gridspec(2, 3, hspace=0.24, wspace=0.26)
    box = dict(fc="white", ec="none", alpha=0.85, pad=1.0)
    rec = {"levels": levels, "lg_nbar": [float(lgn[lv]) for lv in levels], "emulator": P.path, "samples": {}}

    def rms(v):
        return float(np.sqrt(np.nanmean(np.asarray(v) ** 2)))

    for k, lv in enumerate(levels):
        sub_f = outer[0, k].subgridspec(2, 1, height_ratios=[2.1, 1.0], hspace=0.0)
        sub_t = outer[1, k].subgridspec(2, 1, height_ratios=[2.1, 1.0], hspace=0.0)
        a_f, b_f = fig.add_subplot(sub_f[0]), fig.add_subplot(sub_f[1])
        a_t, b_t = fig.add_subplot(sub_t[0]), fig.add_subplot(sub_t[1])
        for ax in (a_f, b_f, a_t, b_t):
            ax.axvspan(st.taper[0], st.taper[1], color=C_NOISE, alpha=0.22, lw=0, zorder=-3)

        # --- top row: the two fiducial suites
        top_f = 0.0
        for name in ("F6", "F5"):                           # F6 under F5: they coincide in places
            d, col, zo = S[name]["levels"][lv], C_SUITE[name], 3 if name == "F5" else 2
            a_f.plot(rq, rq ** 2 * d["emu"], "-", color=col, lw=LW, zorder=zo)
            a_f.errorbar(r[m], (r ** 2 * d["xi100"])[m], (r ** 2 * d["sig100"])[m], fmt="o", ms=3.0, mfc="white", mec=col,
                         mew=0.7, ecolor=col, elinewidth=0.7, ls="none", zorder=zo + 4)
            top_f = max(top_f, np.nanmax((r ** 2 * d["xi100"])[m]))
            with np.errstate(divide="ignore", invalid="ignore"):
                res = 100 * (d["xi100"] / d["emu_bins"] - 1)[m]
            b_f.plot(r[m], res, "-", color=col, lw=LW, zorder=zo)
        d5 = S["F5"]["levels"][lv]
        with np.errstate(divide="ignore", invalid="ignore"):
            band = 100 * (d5["sig100"] / np.abs(d5["emu_bins"]))[m]
        b_f.fill_between(r[m], -band, band, color=C_BAND, lw=0, zorder=-2)
        if k == 0:
            a_f.legend([Line2D([], [], color=C_SUITE["F5"], lw=LW), Line2D([], [], color=C_SUITE["F6"], lw=LW)], ["F5", "F6"],
                       loc="upper left", fontsize=9, handlelength=2.0, borderaxespad=0.3, labelspacing=0.2)

        # --- bottom row: the whole f(R) training set
        p = d5["pair_index"]
        TD, TE = tr["data"][:, p], tr["emu"][:, p]          # [cosmology, bin]
        for td in TD:
            a_t.plot(r[m], (r ** 2 * td)[m], "-", color=C_TRAIN, lw=0.5, zorder=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            trel = 100 * (TD / TE - 1)
        for row in trel:
            b_t.plot(r[m], row[m], "-", color=C_TRAIN, lw=0.5, zorder=1)
        with np.errstate(all="ignore"):
            b_t.plot(r[m], np.nanmedian(trel, axis=0)[m], "-", color="k", lw=LW, zorder=3)
        # the frame follows the bulk of the training set: the few cosmologies of the largest amplitude leave it
        top_t = 1.25 * np.nanpercentile(np.nanmax((r ** 2 * TD)[:, m], axis=1), 95)

        a_f.set_title(rf"$\log_{{10}}\bar n={lgn[lv]:.2f}$", fontsize=12, pad=4)
        a_f.text(0.97, 0.94, r"fiducial suites", transform=a_f.transAxes, ha="right", va="top", fontsize=10,
                 color="0.25", bbox=box)
        a_t.text(0.97, 0.94, r"$f(R)$ training set", transform=a_t.transAxes, ha="right", va="top", fontsize=10,
                 color="0.25", bbox=box)
        if k == 0:
            b_t.text(0.03, 0.9, r"median", transform=b_t.transAxes, ha="left", va="top", fontsize=10, color="k", bbox=box)
        for a, b, yl, top in ((a_f, b_f, args.ylim_fid[k], 1.12 * top_f), (a_t, b_t, args.ylim_train[k], top_t)):
            a.axhline(0.0, color="k", lw=0.7, zorder=-1)
            b.axhline(0.0, color="k", lw=0.7, zorder=-1)
            a.set_ylim(-0.06 * top, 1.12 * top)
            b.set_ylim(-yl, yl)
            mixed_axis(a)
            mixed_axis(b)
            a.tick_params(labelbottom=False)
            b.set_xlabel(r"$r\ [h^{-1}\,\mathrm{Mpc}]$")
            if k == 0:
                a.set_ylabel(r"$r^2\xi_{\rm hh}\ [h^{-2}\,\mathrm{Mpc}^2]$")
                b.set_ylabel(r"$\xi_{\rm sim}/\xi_{\rm emu}-1\ (\%)$")

        # the numbers behind the panels
        e = {"n_training_cosmologies": int(np.isfinite(TD).any(axis=1).sum()), "ranges_Mpc_h": {}}
        for lo, hi in ((0.5, 2.03), (2.03, 10.0), (10.0, 30.0), (30.0, 50.0), (50.0, 120.5)):
            s = (r >= lo) & (r < hi)
            with np.errstate(all="ignore"):
                q = {name: rms(100 * (S[name]["levels"][lv]["xi100"] / S[name]["levels"][lv]["emu_bins"] - 1)[s])
                     for name in ("F5", "F6")}
                q["training_median_abs"] = float(np.nanmedian(np.abs(trel[:, s])))
            e["ranges_Mpc_h"][f"{lo:g}-{hi:g}"] = q
        rec["samples"][f"{lgn[lv]:.3f}"] = e

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight", pad_inches=0.03)
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec, indent=1))
    print(f"[plot-xihh-pt-fullrange] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
