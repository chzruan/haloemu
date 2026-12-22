"""Shared publication figure style for the haloemu paper figures.

Mirrors the matplotlib style of the freyja ``paper_figs`` scripts:
Computer-Modern LaTeX text, inward ticks on all four sides, a custom colour
cycler, and clean frame-free legends.  Call :func:`apply` once near the top of
a plotting script (after ``matplotlib.use("Agg")``), then use the named colours
and :data:`CYCLER` so every panel of the f(R) emulation paper shares one look.

Freyja uses ``text.usetex=True``.  Here it is off by default and Computer-Modern
math is obtained through ``mathtext.fontset='cm'`` instead: visually near
identical, but robust to a fragile LaTeX installation and to stray unicode in
labels.  Pass ``apply(usetex=True)`` for pixel-faithful output if the LaTeX
toolchain is known-good and every label is pure LaTeX.
"""
from __future__ import annotations

import matplotlib
import numpy as np
from cycler import cycler

#: curated, harmonious, colour-blind-friendly palette (deep blue, teal,
#: gold, red, purple, bronze; red is matplotlib's "red", user rule 2026-12-16) — the halo_streaming paper_fig style
#: (plot_xi_hh_massrange.py / plot_halo_vm.py). One hue per case; for
#: cosmology-varying panels assign in S_8 order (blue = lowest).
PALETTE = ["#1d4e89", "lightseagreen", "#edae49", "red",
           "#6a4c93", "#8c6d31"]
CYCLER = cycler(color=PALETTE)

# semantic colours for the data-vs-emulator figures
C_TRAIN = "0.72"          # in-sample training envelope (thin grey)
C_DATA = "black"          # held-out fiducial measurement (points, +/-SEM)
C_EMU = "#1d4e89"         # single-case emulator prediction (deep blue line)
C_LIN = "0.45"            # analytic linear-theory / baseline curve (grey)
C_BAND = "0.88"           # +/-3 per cent (or noise) residual band fill
C_NOISE = "lightsteelblue"  # noise-dominated large-r shading

#: reference data-marker style for errorbar() — set color=/mfc= per call
DATA_KW = dict(fmt="o", ms=3.6, mec="k", mew=0.35, lw=0, elinewidth=0.7,
               capsize=0)


def residual_band(ax, lo: float = -3.0, hi: float = 3.0, *,
                  color: str = C_BAND, zero: bool = True):
    """Grey +/-band + zero line on a fractional-residual sub-panel."""
    ax.axhspan(lo, hi, color=color, alpha=0.7, zorder=-2)
    if zero:
        ax.axhline(0.0, color="k", lw=0.8, zorder=-1)


def noise_region(ax, x0: float, x1: float, *, label: bool = True,
                 y: float | None = None):
    """Shade a noise-dominated large-r region + optional label."""
    ax.axvspan(x0, x1, color=C_NOISE, alpha=0.22, zorder=-1)
    if label:
        yl = ax.get_ylim()
        yy = y if y is not None else yl[0] + 0.82 * (yl[1] - yl[0])
        ax.text(np.sqrt(x0 * x1), yy, r"noise-dominated", fontsize=8,
                ha="center", va="center", color="0.4")


def apply(usetex: bool = False) -> None:
    """Apply the freyja paper style to the global matplotlib rcParams.

    Both math *and* regular text render in Computer Modern, so nothing falls
    back to matplotlib's default DejaVu Serif: math via
    ``mathtext.fontset='cm'`` and label/legend/title text via the bundled
    ``cmr10`` serif face.  ``axes.formatter.use_mathtext`` + ``unicode_minus=
    False`` keep the (cmr10-less) U+2212 minus off the tick labels.
    """
    matplotlib.rcParams.update({
        "text.usetex": usetex,
        "font.size": 12,
        "font.family": "serif",
        "font.serif": ["cmr10", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "xtick.top": True,
        "ytick.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "axes.prop_cycle": CYCLER,
        "legend.frameon": False,
    })
    if usetex:
        matplotlib.rcParams["text.latex.preamble"] = (
            r"\usepackage{amsmath}\usepackage{physics}")
