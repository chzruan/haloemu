#!/usr/bin/env python3
"""Figures of the halo mass function section of the f(R) emulation paper (z=0.25).

The emulators at z=0.25: LCDM (ratio of the cleaned counts to the Tinker et
al. 2008 formula, four eigen-curves, one Gaussian process each) and f(R)
(ratio to the paired LCDM counts relative to an analytical screening
reference, one Gaussian process over the cosmology and log10 of the mass in
units of the screening mass; the ratio continued below and above the trained
masses). Both are trained on the seed-corrected counts
(Section "Noise reduction" of the paper): the training table is the one of
the retrain (``--targets``, default the tracked record
``analysis/seedcorr_hmf_release_20261024_v1/targets-seedcorr-v1-V2.hdf5``),
and the fiducial comparisons use the independent realisations 6-100 only,
because realisations 1-5 carry the training seeds and enter the correction.
Reads only saved products: the corrected five-box training measurements of
the 69 training cosmologies, the cleaned measurements of the fiducial suites
(``hmf-all-boxes.hdf5``) and the emulators of the checkout that ``haloemu``
imports from. Nothing is measured or fitted; nothing is written outside
``--out-dir``.

Figures (vector PDF):

* ``hmf_signal_fRn1.pdf``: the training cosmologies; n(>M), its ratio to the
  formula, the f(R)/LCDM ratio B and the quotient B / B_ref, the last against
  x = log10(M / M_th), the mass coordinate of the f(R) emulator (2026-12-18).
* ``hmf_data_vs_emulator_fRn1.pdf``: the emulators against the fiducial
  suites (LCDM, F5, F6; realisations 6-100), with the mass-extrapolation
  above 10^14.7 (drawn in fixed layers, the shaded extrapolated range at the
  bottom).
* ``hmf_fr_ratio_continuation_fRn1.pdf``: the emulated f(R)/LCDM ratio at F5
  and F6 from 10^11 to 10^15.3 against the 95 paired fiducial realisations.

Example (from the checkout whose emulators are to be drawn)::

    JAX_PLATFORMS=cpu HALOEMU_GP_JIT=0 python haloemu/campaigns/plot_hmf_ratio.py \\
        --targets <checkout>/analysis/seedcorr_hmf_release_20261024_v1/targets-seedcorr-v1-V2.hdf5 \\
        --out-dir <paper>/figs
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # noqa: E402

# this dir shadows the PyPI `hmf` package when run as a script -- drop it
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path
               if os.path.abspath(p or os.getcwd()) != _HERE]

import h5py  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from haloemu.campaigns.paper_style import (  # noqa: E402
    apply as apply_style, C_TRAIN, DATA_KW, PALETTE)
apply_style(usetex=True)

C_SHADE = "0.94"          # mass ranges where the emulator is continued, not trained
# the house style (its style file lies beside this script), used
# for hmf_signal_fRn1.pdf: viridis for a continuous parameter, filled circles with thin black
# edges for data, frameless legends. That figure is printed at the full width (7.0 in) from a 10.9 in drawing,
# s = 0.64, so the style's 14 / 11.5 / 12 pt (axis labels / legends / ticks) are 9.0 / 7.4 / 7.7 pt on the page
HOUSE_STYLE = os.path.join(_HERE, "chz-paper.mplstyle")

from haloemu.properties import hmf_fr_reference  # noqa: E402
from haloemu.properties.hmf_fr_mass_gp import screening_mass  # noqa: E402
from haloemu.properties.hmf_reference import cumulative_reference  # noqa: E402
from haloemu.registry import Registry  # noqa: E402

REPO = Path(_HERE).resolve().parents[1]
TARGETS = REPO / "analysis" / "seedcorr_hmf_release_20261024_v1" / "targets-seedcorr-v1-V2.hdf5"
ALL_BOXES = Path("<data>/halocat/duplicate-cleaning/targets/hmf-only-v1/hmf-all-boxes.hdf5")
FIRST_INDEPENDENT = 6     # fiducial realisations 1-5 carry the training seeds and enter the correction

Z = 0.25
FIDUCIAL = (0.3089, 0.6774, 0.9667, 0.827914)
LOG_M_MAX = 15.3                                  # highest mass the emulators serve
XLABEL = r"$\log_{10}[M/(h^{-1}\mathrm{M}_\odot)]$"
# one hue per case: LCDM deep blue, F5 rose, F6 teal
CASES = (("LCDM", 0, r"$\Lambda$CDM", list(FIDUCIAL), PALETTE[0]),
         ("fRn1", 0, r"F5", list(FIDUCIAL) + [-5.0], PALETTE[3]),
         ("fRn1", -1, r"F6", list(FIDUCIAL) + [-6.0], PALETTE[1]))


def load_training(gravity):
    """Corrected five-box means of the training cosmologies (and the paired ratio for f(R))."""
    out = {}
    with h5py.File(TARGETS, "r") as f:
        g = f[f"{gravity}/z{Z:.2f}"]
        out["logM"] = g["coord"][...]
        out["theta"] = g["theta"][...]
        out["mean"] = g["strict/mean"][...]
        out["sem"] = g["strict/sem"][...]
        if gravity == "fRn1":
            out["ratio"] = g["strict/ratio_mean"][...]
            out["ratio_sem"] = g["strict/ratio_sem"][...]
    return out


def load_boxes(gravity, imodel):
    """Cleaned cumulative counts of the independent realisations (6-100) of one fiducial suite, by index."""
    with h5py.File(ALL_BOXES, "r") as f:
        rows = ((f["gravity"].asstr()[...] == gravity) & np.isclose(f["redshift"][...], Z)
                & (f["imodel"][...] == imodel) & (f["ibox"][...] >= FIRST_INDEPENDENT))
        logm = f["log10M_bin_left"][...]
        keep = logm <= LOG_M_MAX + 1e-9
        n = f["strict/n_gt_M"][...][rows][:, keep]
        ibox = f["ibox"][...][rows]
    order = np.argsort(ibox)
    assert len(ibox) == 101 - FIRST_INDEPENDENT, len(ibox)
    return logm[keep], n[order], ibox[order]


def paired_ratio(gravity, imodel):
    """f(R)/LCDM ratio of the summed counts of the paired fiducial realisations 6-100, with a jackknife error.

    The 95 pairs share their initial conditions realisation by realisation; a
    threshold is kept where the LCDM pairs hold at least 20 haloes in all (as
    in the release record).
    """
    logm_l, n_l, ibox_l = load_boxes("LCDM", 0)
    logm, n, ibox = load_boxes(gravity, imodel)
    pair = np.isin(ibox, ibox_l)
    a, b = n[pair], n_l[np.isin(ibox_l, ibox[pair])]
    assert np.array_equal(logm, logm_l) and pair.sum() == 101 - FIRST_INDEPENDENT
    ok = b.sum(axis=0) * 1024.0 ** 3 >= 20
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = a.sum(axis=0) / b.sum(axis=0)
        leave = np.array([(a.sum(axis=0) - a[i]) / (b.sum(axis=0) - b[i]) for i in range(len(a))])
    sem = np.sqrt((len(a) - 1) / len(a) * np.nansum((leave - np.nanmean(leave, axis=0)) ** 2, axis=0))
    return logm, mean, sem, ok


def coloured_lines(ax, x, curves, values, norm, cmap, **kw):
    segments = [np.column_stack([x, y]) for y in curves]
    lines = LineCollection(segments, colors=cmap(norm(values)), **kw)
    ax.add_collection(lines)
    ax.autoscale_view()
    return lines


def fig_signal(reg, out_dir, cmap_top="crest", cmap_bottom="flare"):
    """The training cosmologies: the abundance, its ratio to the formula, the f(R) ratio and the quotient.

    One colour map per row: seaborn's ``crest`` for Omega_m0 above and ``flare`` for
    log10|f_R0| below.  Both are perceptually uniform and stay dark enough at their light end to be read as
    thin lines on white, which the yellow end of viridis is not."""
    import seaborn  # noqa: F401  (registers crest, flare, mako and rocket with matplotlib)
    lcdm, fr = load_training("LCDM"), load_training("fRn1")
    logm = lcdm["logM"]
    formula = np.stack([cumulative_reference(row[:4], Z, logm) for row in lcdm["theta"]])
    art = reg.load("hmf", "fRn1", Z)
    b_ref = art.strict.reference_ratio(fr["theta"])
    # the quotient against x = log10(M / M_th), the mass coordinate of the f(R) emulator (2026-12-18), with M_th
    # from the screening numbers stored with the released emulator
    x_q = logm[None, :] - screening_mass(fr["theta"], Z, art.strict.screening)[:, None]
    fid_logm, fid_n, _ = load_boxes("LCDM", 0)
    trained = fid_logm <= logm[-1] + 1e-9

    with plt.style.context(HOUSE_STYLE):
        cmap_om, cmap_fr = plt.get_cmap(cmap_top), plt.get_cmap(cmap_bottom)
        norm_om = Normalize(lcdm["theta"][:, 0].min() - 0.005, lcdm["theta"][:, 0].max() + 0.005)
        norm_fr = Normalize(-7.0, -4.0)
        lw, note = 1.0, 11.5
        data_kw = dict(fmt="o", ms=4.2, mec="k", mew=0.4, lw=0, elinewidth=0.8, capsize=0, zorder=5)
        box = dict(fc="white", ec="none", alpha=0.8, pad=1.5)
        fig, axes = plt.subplots(2, 2, figsize=(10.9, 8.0), gridspec_kw={"wspace": 0.30, "hspace": 0.24})
        (ax_n, ax_r), (ax_b, ax_q) = axes

        coloured_lines(ax_n, logm, lcdm["mean"], lcdm["theta"][:, 0], norm_om, cmap_om, lw=lw)
        ax_n.errorbar(fid_logm[trained], fid_n.mean(axis=0)[trained], color="k", mfc="k",
                      label=f"fiducial, realisations {FIRST_INDEPENDENT}--100", **data_kw)
        ax_n.set_yscale("log")
        ax_n.set_ylabel(r"$n(>M)\ [h^{3}\,\mathrm{Mpc}^{-3}]$")
        ax_n.legend(loc="lower left")
        ax_n.text(0.96, 0.92, r"$\Lambda$CDM", transform=ax_n.transAxes, fontsize=note, ha="right", bbox=box)

        coloured_lines(ax_r, logm, lcdm["mean"] / formula, lcdm["theta"][:, 0], norm_om, cmap_om, lw=lw)
        ax_r.axhline(1.0, color="k", lw=0.8)
        ax_r.set_ylim(0.78, 1.14)
        ax_r.set_ylabel(r"$r = n(>M)\,/\,n_{\rm T08}(>M)$")
        # no text labels on the last three panels (2026-12-18): the y-axis labels and the caption say what is drawn

        coloured_lines(ax_b, logm, fr["ratio"], fr["theta"][:, 4], norm_fr, cmap_fr, lw=lw)
        for imodel, label, face in ((0, "F5 fiducial", "k"), (-1, "F6 fiducial", "w")):
            logm_f, ratio_f, sem_f, ok = paired_ratio("fRn1", imodel)
            keep = ok & (logm_f <= logm[-1] + 1e-9)
            ax_b.errorbar(logm_f[keep], ratio_f[keep], yerr=sem_f[keep], color="k", mfc=face, label=label, **data_kw)
        ax_b.axhline(1.0, color="k", lw=0.8)
        ax_b.set_ylim(0.9, 2.6)
        ax_b.set_ylabel(r"$B = n_{f(R)}(>M)\,/\,n_{\Lambda{\rm CDM}}(>M)$")
        ax_b.legend(loc="upper left")

        ax_q.add_collection(LineCollection([np.column_stack([x, y]) for x, y in zip(x_q, fr["ratio"] / b_ref)],
                                           colors=cmap_fr(norm_fr(fr["theta"][:, 4])), lw=lw))
        ax_q.axhline(1.0, color="k", lw=0.8)
        ax_q.set_ylim(0.9, 1.13)
        ax_q.set_ylabel(r"$B\,/\,B_{\rm ref}$")

        for ax in (ax_n, ax_r, ax_b):
            ax.set_xlim(12.45, 14.75)
        ax_q.set_xlim(x_q.min() - 0.1, x_q.max() + 0.1)
        ax_b.set_xlabel(XLABEL)
        ax_q.set_xlabel(r"$x=\log_{10}(M/M_{\rm th})$")
        bar = fig.colorbar(ScalarMappable(norm=norm_om, cmap=cmap_om), ax=list(axes[0]), pad=0.015)
        bar.set_label(r"$\Omega_{\rm m0}$")
        bar = fig.colorbar(ScalarMappable(norm=norm_fr, cmap=cmap_fr), ax=list(axes[1]), pad=0.015)
        bar.set_label(r"$\log_{10}|f_{R0}|$")
        out = out_dir / "hmf_signal_fRn1.pdf"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
    ratio = lcdm["mean"] / formula
    print(f"n(>M) max/min over cosmologies at 12.5, 13.5, 14.7: "
          f"{(lcdm['mean'].max(0) / lcdm['mean'].min(0))[[0, 10, 22]].round(1)}; "
          f"ratio to the formula {ratio.min():.3f}-{ratio.max():.3f}; "
          f"B {fr['ratio'].min():.3f}-{fr['ratio'].max():.3f}; "
          f"B/B_ref {(fr['ratio'] / b_ref).min():.3f}-{(fr['ratio'] / b_ref).max():.3f} at x = {x_q.min():.2f} to {x_q.max():.2f}; "
          f"B-1 at 12.5: {100 * (fr['ratio'][:, 0].min() - 1):+.1f} to {100 * (fr['ratio'][:, 0].max() - 1):+.1f} per cent, "
          f"at 14.7: {100 * (fr['ratio'][:, -1].min() - 1):+.1f} to {100 * (fr['ratio'][:, -1].max() - 1):+.1f} per cent")
    print("wrote", out)


# the f(R) fiducial suites of hmf_data_vs_emulator_fRn1.pdf, in the colours of the paper's other figures
# (F5 black, F6 red, as in Figs 2 and 3)
FR_CASES = (("fRn1", 0, r"F5", list(FIDUCIAL) + [-5.0], "black"),
            ("fRn1", -1, r"F6", list(FIDUCIAL) + [-6.0], "red"))


def fig_fiducials(reg, out_dir):
    """The f(R) emulator against the independent realisations (6-100) of the F5 and F6 suites, with the
    mass-extrapolation.  The LCDM suite is not drawn (this is the f(R) figure); the house
    style as in ``fig_signal``, here for one column: a 5.2 in drawing printed at 3.33 in.

    Layers (zorder): the shaded extrapolated range 0, the error band 0.5, the zero line 0.8, the training
    cosmologies 1, the fiducial emulators and measurements above them."""
    with plt.style.context(HOUSE_STYLE):
        fig, (ax, axr) = plt.subplots(2, 1, figsize=(5.2, 5.6), sharex=True,
                                      gridspec_kw={"height_ratios": (3.0, 1.7), "hspace": 0.0})
        cap = float(reg.load("hmf", "LCDM", Z).coord[-1])
        train = load_training("fRn1")                       # the f(R) training cosmologies as background
        for theta, curve in zip(train["theta"], train["mean"]):
            ax.plot(train["logM"], curve, color=C_TRAIN, lw=0.6, zorder=1)
            in_sample = np.ravel(reg.predict("hmf", "fRn1", Z, list(theta)))
            resid = 100.0 * (in_sample / curve - 1.0)
            axr.plot(train["logM"], resid, color=C_TRAIN, lw=0.6, zorder=1)
            if np.isclose(theta[0], train["theta"][:, 0].min()):   # the outlier: the lowest-density corner
                axr.annotate(rf"$\Omega_{{\rm m0}}={theta[0]:.2f}$", xy=(train["logM"][2], resid[2]),
                             xytext=(train["logM"][2] + 0.25, resid[2] + 1.7), fontsize=11, color="0.35",
                             arrowprops=dict(arrowstyle="-", color="0.35", lw=0.6, shrinkA=0.5, shrinkB=1.0))
        data_kw = dict(fmt="o", ms=4.2, mec="k", mew=0.4, lw=0, elinewidth=0.8, capsize=0)
        band = None
        for gravity, imodel, label, theta, colour in FR_CASES:
            logm, n, _ = load_boxes(gravity, imodel)
            mean, sem = n.mean(axis=0), n.std(axis=0, ddof=1) / np.sqrt(len(n))
            pred = reg.predict_mass("hmf", gravity, Z, theta, logm, extrapolate=True)
            trained = logm <= cap + 1e-9
            continued = logm >= cap - 1e-9                 # from the last trained threshold upwards
            ax.errorbar(logm, mean, yerr=sem, color=colour, mfc=colour, label=label, **{**data_kw, "zorder": 3})
            ax.plot(logm[trained], pred[trained], color=colour, lw=1.6, zorder=2)
            ax.plot(logm[continued], pred[continued], color=colour, lw=1.1, ls="--", zorder=2)
            resid = 100.0 * (pred / mean - 1.0)
            axr.plot(logm[trained], resid[trained], color=colour, lw=1.6, zorder=2)
            axr.plot(logm[continued], resid[continued], color=colour, lw=1.1, ls="--", zorder=2)
            if band is None:
                band = 100.0 * sem / mean                  # the error of the F5 mean
            print(f"{label}: {len(n)} realisations; rms on the trained thresholds {np.sqrt(np.mean(resid[trained] ** 2)):.2f} per cent "
                  f"(largest {resid[trained][np.argmax(np.abs(resid[trained]))]:+.2f} at {logm[trained][np.argmax(np.abs(resid[trained]))]:.1f}); "
                  f"mass-extrapolation {resid[~trained].min():+.1f} to {resid[~trained].max():+.1f} per cent")
        axr.axhline(0.0, color="k", lw=0.8, zorder=0.8)
        axr.fill_between(logm, -band, band, color="0.88", alpha=0.7, lw=0, zorder=0.5)
        for a in (ax, axr):
            a.axvspan(cap, LOG_M_MAX + 0.05, color="lightsteelblue", alpha=0.22, lw=0, zorder=0)   # the lowest layer
        ax.set_yscale("log")
        ax.set_ylabel(r"$n(>M)\ [h^{3}\,\mathrm{Mpc}^{-3}]$")
        handles, labels = ax.get_legend_handles_labels()
        handles += [Line2D([], [], color="0.3", lw=1.6), Line2D([], [], color="0.3", lw=1.1, ls="--"),
                    Line2D([], [], color=C_TRAIN, lw=0.8)]
        labels += ["emulator", "mass-extrapolation", r"$f(R)$ training cosmologies"]
        ax.set_ylim(7e-10, 3e-3)                       # just below the lowest point (1.5e-9 at 10^15.3)
        ax.legend(handles, labels, loc="lower left", labelspacing=0.3, handlelength=1.7, borderaxespad=0.4)
        ax.tick_params(labelbottom=False)
        axr.set_xlim(12.45, LOG_M_MAX + 0.05)
        axr.set_ylim(-5.5, 5.5)
        axr.set_xlabel(XLABEL)
        axr.set_ylabel(r"$n_{\rm emu}/n_{\rm sim}-1\ [\%]$")
        out = out_dir / "hmf_data_vs_emulator_fRn1.pdf"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
    print("wrote", out)


def fig_ratio_continuation(reg, out_dir):
    """The emulated f(R)/LCDM ratio at F5 and F6 with its extrapolations against the paired fiducial realisations.

    House style and colours as in ``fig_fiducials``, for one column: a 5.2 in drawing printed
    at 3.33 in.  The file keeps its name; the legend says "extrapolation" (the paper does not use "continuation")."""
    art = reg.load("hmf", "fRn1", Z)
    low, cap = float(art.coord[0]), float(art.coord[-1])
    fine = np.round(np.arange(11.0, LOG_M_MAX + 1e-9, 0.02), 8)
    trained = (fine >= low - 1e-9) & (fine <= cap + 1e-9)
    with plt.style.context(HOUSE_STYLE):
        fig, ax = plt.subplots(figsize=(5.2, 4.3))
        data_kw = dict(fmt="o", ms=4.2, mec="k", mew=0.4, lw=0, elinewidth=0.8, capsize=0, zorder=4)
        for gravity, imodel, label, theta, colour in FR_CASES:
            logm, mean, sem, ok = paired_ratio(gravity, imodel)
            emulated = art.ratio_to_lcdm_mass(theta, fine, extrapolate=True)
            form = hmf_fr_reference.ReferenceTable(theta, Z, fine).ratio(art.strict.screening)
            ax.errorbar(logm[ok], mean[ok], yerr=sem[ok], color=colour, mfc=colour, label=label, **data_kw)
            ax.plot(fine[trained], emulated[trained], color=colour, lw=1.6, zorder=3)
            ax.plot(fine[~trained & (fine < low)], emulated[~trained & (fine < low)], color=colour, lw=1.1, ls="--",
                    zorder=3)
            ax.plot(fine[fine >= cap], emulated[fine >= cap], color=colour, lw=1.1, ls="--", zorder=3)
            ax.plot(fine, form, color=colour, lw=0.9, ls=":", zorder=2)
            at = np.isin(np.round(fine, 2), np.round(logm, 2))
            resid = 100.0 * (emulated[at][ok] / mean[ok] - 1.0)
            print(f"{label}: ratio emulator/measured - 1 on the trained thresholds rms {np.sqrt(np.mean(resid[logm[ok] <= cap + 1e-9] ** 2)):.2f} per cent; "
                  f"above 10^14.7: {np.round(resid[logm[ok] > cap + 1e-9], 1)} at {logm[ok][logm[ok] > cap + 1e-9]}; "
                  f"extrapolated ratio at 11.0, 12.0, 12.5: {np.round(art.ratio_to_lcdm_mass(theta, [11.0, 12.0, 12.5], extrapolate=True), 3)}")
        ax.axvspan(11.0, low, color="lightsteelblue", alpha=0.22, lw=0, zorder=-3)
        ax.axvspan(cap, LOG_M_MAX + 0.05, color="lightsteelblue", alpha=0.22, lw=0, zorder=-3)
        ax.axhline(1.0, color="k", lw=0.8, zorder=1)
        handles, labels = ax.get_legend_handles_labels()
        handles += [Line2D([], [], color="0.3", lw=1.6), Line2D([], [], color="0.3", lw=1.1, ls="--"),
                    Line2D([], [], color="0.3", lw=0.9, ls=":")]
        labels += ["emulator", "extrapolation", "screening reference"]
        ax.legend(handles, labels, loc="upper left", labelspacing=0.3, handlelength=1.7, borderaxespad=0.4)
        ax.set_xlim(11.0, LOG_M_MAX + 0.05)
        ax.set_ylim(0.96, 1.42)
        ax.set_xlabel(XLABEL)
        ax.set_ylabel(r"$n_{f(R)}(>M)\,/\,n_{\Lambda{\rm CDM}}(>M)$")
        out = out_dir / "hmf_fr_ratio_continuation_fRn1.pdf"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
    print("wrote", out)


def main(argv=None) -> int:
    global TARGETS
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default=os.path.join(_HERE, "plots"))
    p.add_argument("--targets", default=str(TARGETS),
                   help="the training table of the emulators drawn (corrected five-box means)")
    p.add_argument("--cmaps", nargs=2, default=("crest", "flare"), metavar=("TOP", "BOTTOM"),
                   help="colour maps of the two rows of hmf_signal_fRn1.pdf (Omega_m0 above, log10|f_R0| below)")
    p.add_argument("--only", choices=("signal", "fiducials", "continuation"), default=None,
                   help="draw one of the three figures alone")
    p.add_argument("--allow-foreign-table", action="store_true",
                   help="draw even if the training table is not under the checkout the emulators are imported from")
    args = p.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    TARGETS = Path(args.targets)
    import haloemu
    print("haloemu from", haloemu.__file__, "| training table", TARGETS)
    # identity of what is drawn: the emulator files of the imported checkout, and the table
    # must belong to that checkout, so that corrected data are never drawn against other emulators by mistake
    pkg_dir = Path(haloemu.__file__).resolve().parent
    identity = {"haloemu": haloemu.__file__, "training_table": str(TARGETS.resolve()), "emulator_sha256": {}}
    for gravity in ("LCDM", "fRn1"):
        f = pkg_dir / "artifacts" / "hmf" / gravity / f"z{Z:.2f}" / "emulator.pkl"
        identity["emulator_sha256"][gravity] = hashlib.sha256(f.read_bytes()).hexdigest()
    if not TARGETS.is_file():
        raise SystemExit(f"training table not found: {TARGETS}")
    if TARGETS.resolve().parents[2] != pkg_dir.parent and not args.allow_foreign_table:
        raise SystemExit(f"the training table {TARGETS} is not under the checkout of the imported package "
                         f"({pkg_dir.parent}); run with PYTHONPATH set to that checkout, or pass --allow-foreign-table")
    print("emulator files", identity["emulator_sha256"])
    (out_dir / "hmf_figures_identity.json").write_text(json.dumps(identity, indent=1) + "\n")

    reg = Registry()
    for gravity in ("LCDM", "fRn1"):
        art = reg.load("hmf", gravity, Z)
        if type(art).__name__ != "HMFRatioRouter" or art.meta.get("default_cleaning") != "strict":
            raise RuntimeError("expected the released ratio emulators at z=0.25")
    if type(reg.load("hmf", "fRn1", Z).strict).__name__ != "HMFScreenedMassGPEmulator":
        raise RuntimeError("expected the f(R) emulator with the mass in units of the screening mass")
    if args.only in (None, "signal"):
        fig_signal(reg, out_dir, *args.cmaps)
    if args.only in (None, "fiducials"):
        fig_fiducials(reg, out_dir)
    if args.only in (None, "continuation"):
        fig_ratio_continuation(reg, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
