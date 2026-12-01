#!/usr/bin/env python3
"""The s_min overlays for the cosmological parameters alone: Omega_m, h, S_8 and log10|f_R0|; n_s and the four HOD parameters are marginalised over. Same chains, colours,
layered filled contours and unit-area 1D curves as the nine-parameter overlays of s09_plot.py (s_min = 0.9, 5, 10, 20 Mpc/h; emcee, 524288 steps each,
s_max = 100 Mpc/h, nothing else changed). PDF only.

  figs/s09_triangle_<F5|F6>[_vol8]_smin_cosmo.pdf      102 and 8 (Gpc/h)^3
  figs/s09_triangle_<M2|M36|M3>_smin_cosmo.pdf         the training models, five boxes, 5.4 (Gpc/h)^3

  python plot_smin_cosmo.py [output folder [name ...]]

With --paper the figure is drawn as it is printed in the paper (KW_PAPER below). With --single S only the chain with s_min = S is drawn (the paper's figures of the training models,
S = 0.9): <prefix><name>_smin0p9_cosmo.pdf. --small draws the
3.9-inch version with larger labels, for a figure set several to a row.
  ... plot_smin_cosmo.py figs M2 M36 M3 --single 0.9 [--small]
"""
import argparse
import sys
from pathlib import Path

import fm_contract as F
import fm_models as M
import fm_s09 as S9
import plot_extra as PE

COSMO = ("Omega_m", "h", "S_8", "logf_R0")
FOUR, ALPHAS = PE.SMIN_FOUR, PE.SMIN_ALPHAS                   # filled contours laid over each other, s_min = 0.9 on top
LAB = lambda s: rf"$s_{{\min}}={s}\,h^{{-1}}{{\rm Mpc}}$"   # noqa: E731
DATA_TEXT = r"$\xi_0$, $\xi_2$, $n_{\rm g}$; $\log_{10}M\geq12.5$"
KW = {"width": 6.0, "fonts": (9, 13, 11, 10.5), "text_xy": (0.55, 0.75)}
KW_SMALL = {"width": 3.9, "fonts": (7.5, 11, 8, 7.5), "text_xy": (0.56, 0.80)}
#: the paper's figures (haloemu-fR-paper, Section 9). They are printed at about half the text width (3.4 inch, the four-curve
#: overlays) and a third (2.3 inch, the single-chain plots), and drawn 20 per cent larger than that,
#: so every size below appears on the page at 0.83 of its value. Fonts in points: tick labels,
#: axis labels, legend, text. Only a short label is printed inside the figure; the rest is in the caption.
KW_PAPER = {"width": 3.4 * 1.2, "fonts": (7, 9.5, 7.5, 9), "text_xy": (0.63, 0.72), "literal_fonts": True, "lw": 1.0}
KW_PAPER_SINGLE = {"width": 2.3 * 1.2, "fonts": (7, 8, 7, 7.5), "text_xy": (0.46, 0.95), "literal_fonts": True, "lw": 1.0}
SMIN_ORDER = (0.9, 5, 10, 20)                                  # the order of the entries of figures()


def figures():
    """name -> (entries, truth, bounds, text, short text for the paper's figures)"""
    out = {}
    old, new = F.HERE / "chains_pass2", S9.ROOT / "chains"
    for suite in F.SUITES:
        for vtag, vtext, base5 in (("", r"Abacus covariance," + "\n" + r"$102\,(h^{-1}{\rm Gpc})^3$", "emcee_chosen_long"),
                                   ("_vol8", r"Abacus covariance," + "\n" + r"$8\,(h^{-1}{\rm Gpc})^3$", "emcee_vol8")):
            entries = [(new / f"{suite}_emcee{vtag}", LAB(0.9)), (old / f"{suite}_{base5}", LAB(5)), (old / f"{suite}_emcee{vtag}_smin10", LAB(10)),
                       (old / f"{suite}_emcee{vtag}_smin20", LAB(20))]
            out[f"{suite}{vtag}"] = (entries, F.truth_vector(suite), F.BOUNDS, f"{suite} target, emcee\n{DATA_TEXT}\n{vtext}\n" + r"$n_{\rm s}$, HOD marginalised",
                                     suite)
    for label in M.MODELS:
        own = not M.inside_prior(label)
        new_m = S9.folder(label) / "chains"
        old_m = (M.model_dir(label) / "chains") if own else (F.HERE / "chains_models")
        entries = [(new_m / f"{label}_emcee", LAB(0.9)), (old_m / f"{label}_emcee", LAB(5)), (old_m / f"{label}_emcee_smin10", LAB(10)),
                   (old_m / f"{label}_emcee_smin20", LAB(20))]
        text = (f"training model {M.MODELS[label]['imodel']}, emcee\n" + rf"truth $\log_{{10}}|f_{{R0}}|={M.cosmology(label)['logf_R0']:.2f}$" + "\n" + DATA_TEXT + "\n"
                + r"five boxes, $5.4\,(h^{-1}{\rm Gpc})^3$" + "\n" + r"$n_{\rm s}$, HOD marginalised")
        out[label] = (entries, M.truth_vector(label), M.prior_box(label) if own else F.BOUNDS, text,
                      rf"true $\log_{{10}}|f_{{R0}}|={M.cosmology(label)['logf_R0']:.2f}$")
    return out


def draw(folder, names=(), prefix="s09_triangle_", single=None, paper=False, **kw):
    figs = figures()
    for name in (names or list(figs)):
        entries, truth, bounds, text, short = figs[name]
        if paper:
            text, kw = short, {**(KW_PAPER if single is None else KW_PAPER_SINGLE), **kw}
        if single is None:
            PE.triangle(entries, FOUR, True, truth, bounds, text, Path(folder) / f"{prefix}{name}_smin_cosmo.pdf", unit_area=True, params=COSMO, alphas=ALPHAS,
                        **{**KW, **kw})
            continue
        k = SMIN_ORDER.index(single)
        lo = 0.89 if single == 0.9 else single
        opts = {**KW, **kw}
        if not paper:
            opts["text_xy"] = (opts["text_xy"][0], 0.96)        # one chain: no legend, the text moves up into its place
            text = text + "\n" + rf"${lo:g}<s<100\,h^{{-1}}{{\rm Mpc}}$"
        PE.triangle([entries[k]], [FOUR[k]], True, truth, bounds, text,
                    Path(folder) / f"{prefix}{name}_smin{str(single).replace('.', 'p')}_cosmo.pdf", params=COSMO, alphas=[0.85], **opts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default=str(F.FIGS))
    ap.add_argument("names", nargs="*")
    ap.add_argument("--single", type=float, choices=SMIN_ORDER)
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--paper", action="store_true", help="the paper's version: printed width, literal font sizes, a short label only")
    ap.add_argument("--prefix", default="s09_triangle_")
    a = ap.parse_args()
    draw(a.folder, a.names, prefix=a.prefix, single=a.single, paper=a.paper, **(KW_SMALL if a.small else {}))
