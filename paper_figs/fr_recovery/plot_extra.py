#!/usr/bin/env python3
"""Triangle plots and a table for the chains that plot_recovery.py does not draw: the smallest separation
s_min = 5, 10, 20 Mpc/h for the F5 and F6 targets, and the training models as targets (model 2 on the campaign's surrogate;
models 36 and 3 with their own prior boxes and surrogates). The style is plot_recovery.py's. PDF only.

  figs/extra_triangle_<F5|F6>_smin.pdf, ..._vol8_smin.pdf     s_min = 5, 10, 20 (emcee), at 102 and at 8 (Gpc/h)^3
  figs/extra_triangle_<model>.pdf                             emcee against Nautilus, the model's five boxes
  figs/extra_triangle_<model>_smin.pdf                        s_min = 5, 10, 20 (emcee)
  tables/recovery_extra.txt                                   every chain: chi2, convergence, the nine parameters

A figure whose chains are not all there is left out and named in the output.

  python plot_extra.py
"""
import json
import os
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from getdist import MCSamples, plots  # noqa: E402

import fm_contract as F  # noqa: E402
import fm_models as M  # noqa: E402

LABELS = {"Omega_m": r"\Omega_{\rm m}", "h": "h", "S_8": "S_8", "n_s": "n_{\\rm s}", "logf_R0": r"\log_{10}|f_{R0}|",
          "logMcut": r"\log_{10}M_{\rm cut}", "logM1": r"\log_{10}M_1", "sigma": r"\sigma", "alpha": r"\alpha"}
PAIR = ["#68246D", "red"]                      # emcee filled in Durham purple, Nautilus in red
THREE = ["#1d4e89", "#d1495b", "#20b2aa"]
SMIN = ((5, ""), (10, "_smin10"), (20, "_smin20"))
#: the four-curve s_min overlays (s_min = 0.9, 5, 10, 20), as filled contours laid over each other: s_min = 0.9,
#: the tightest, on top, the most transparent, in rose; 5, 10, 20 beneath it in blues from dark to light, the widest at the
#: bottom and the most opaque. Used by plot_smin_cosmo.py.
SMIN_FOUR = ["#d1495b", "#1d4e89", "#3f9ac0", "#93c9e0"]
SMIN_ALPHAS = [0.60, 0.75, 0.85, 0.95]
#: four emcee chains of chains_pass2/ were shorter than 50 autocorrelation times with 524288 steps per walker (43, 22, 40, 29)
#: and were run again with 2097152 steps (155, 51, 100, 88 autocorrelation times):
#: triangle() below draws the longer chain wherever a figure names one of the first ones, and returns it,
#: so the tables list it too. The one visible change is the lower 95 per cent edge of log f_R0 for F5 at 102 (Gpc/h)^3 with
#: s_min = 20 (2.5th percentile -6.35 -> -6.12); otherwise no percentile moved by more than 0.03 half-widths.
LONGER = {"F5_emcee_vol8": "F5_emcee_vol8_x4", "F6_emcee_chosen_long": "F6_emcee_chosen_x4", "F5_emcee_smin20": "F5_emcee_smin20_x4",
          "F6_emcee_smin10": "F6_emcee_smin10_x4"}


def longer(path):
    """The chain to draw for this chain file (without extension): its four-times-longer run where there is one. Only in
    chains_pass2/: s09/chains/ has a chain of the same name as one of the four (F5_emcee_vol8, there the s_min = 0.9 chain)."""
    path = Path(path)
    return path.with_name(LONGER.get(path.name, path.name)) if path.parent.name == "chains_pass2" else path


def load(path, label, bounds):
    z = np.load(path, allow_pickle=False)
    names = [str(n) for n in z["names"]]
    return MCSamples(samples=z["samples"], names=names, labels=[LABELS[n] for n in names], ranges={n: bounds[n] for n in names}, label=label,
                     settings={"smooth_scale_2D": 0.5, "smooth_scale_1D": 0.5, "fine_bins_2D": 256})


def triangle(entries, colors, filled, truth, bounds, text, out, unit_area=False, width=9.0, fonts=(10, 12, 13, 12), text_xy=(0.56, 0.84), params=None, alphas=None,
             house=True, pad=0.0, literal_fonts=False, lw=1.4):
    """entries: [(chain file without extension, legend label)]. width [inch] and fonts (ticks, axis labels, legend, text) are the
    paper-size defaults; a smaller figure makes every label larger on the page. params: the parameters to draw (default all nine); the others are marginalised over. alphas: one opacity per entry, for
    filled contours laid over each other; the first entry is then drawn on top and the last at the bottom, so list the tightest posterior first.
    house applies the project's paper style
    (haloemu/campaigns/paper_style.py: LaTeX Computer Modern text, inward ticks on all four sides, frameless legend); pad, if
    not zero, widens every axis beyond the flat prior by that fraction of the prior's width on each side (by default
    the ranges are left to getdist); literal_fonts takes the font sizes as given in points, for a figure drawn at its printed width (getdist otherwise
    rescales them with the panel size); lw is the width of the 1D curves."""
    entries = [(longer(p), lab) for p, lab in entries]
    missing = [str(p) for p, _ in entries if not os.path.isfile(f"{p}.npz")]
    if missing:
        print(f"left out {out.name}: missing {[os.path.basename(m) for m in missing]}")
        return []
    if house:
        from haloemu.campaigns import paper_style
        paper_style.apply(usetex=True)
        thin = literal_fonts                      # a figure at its printed width: frame, ticks and truth lines scaled down with it
        matplotlib.rcParams.update({"axes.linewidth": 0.6 if thin else 0.8, "xtick.major.size": 2.5 if thin else 3.5, "ytick.major.size": 2.5 if thin else 3.5,
                                    "xtick.major.width": 0.5 if thin else 0.8, "ytick.major.width": 0.5 if thin else 0.8})
    samples = [load(f"{p}.npz", lab, bounds) for p, lab in entries]
    g = plots.get_subplot_plotter(width_inch=width)
    g.settings.figure_legend_frame = False
    if literal_fonts:
        g.settings.scaling = False
    g.settings.axes_fontsize = fonts[0]
    g.settings.lab_fontsize = fonts[1]
    g.settings.legend_fontsize = fonts[2]
    g.settings.alpha_filled_add = 0.75
    #: the 1D curves of one panel normalised to unit area, not to the same peak height (the s_min overlays compare
    #: posteriors of different widths, which a common peak height hides)
    g.settings.norm_1d_density = bool(unit_area)       # getdist 1.7.5 also needs normalized=True for the diagonal panels (below)
    n = len(samples)
    layers = None if alphas is None else [{"alpha": a, "zorder": 2 + n - i} for i, a in enumerate(alphas)]
    names = list(params or F.PARAMETER_NAMES)
    limits = {k: (bounds[k][0] - pad * (bounds[k][1] - bounds[k][0]), bounds[k][1] + pad * (bounds[k][1] - bounds[k][0])) for k in names} if pad else {}
    g.triangle_plot(samples, names, filled=filled, contour_colors=colors, line_args=[{"color": c, "lw": lw} for c in colors],
                    contour_args=layers, param_limits=limits,
                    markers=dict(zip(F.PARAMETER_NAMES, truth)), marker_args={"color": "0.3", "lw": 0.6 if literal_fonts else 0.9, "ls": "--", "zorder": 30}, legend_loc="upper right",
                    title_limit=0, diag1d_kwargs={"normalized": True} if unit_area else {})
    #: zorder 30 above: the dashed lines of the true values lie over the filled contours
    g.fig.text(*text_xy, text, fontsize=fonts[3], va="top")
    os.makedirs(out.parent, exist_ok=True)
    g.export(str(out))
    plt.close("all")
    print("written", out)
    return [p for p, _ in entries]


def table_lines(name, path):
    s = json.loads(open(f"{path}.json").read())
    head = f"{name}: bins {s.get('n_bins')}, chi2 truth {s['chi2_truth']:.1f} (multipoles {s['chi2_truth_multipoles']:.1f}), chi2 best {s['chi2_best']:.1f}, likelihood calls {s['n_likelihood']}"
    if "tau_max" in s:
        head += f", steps per autocorrelation time {s['steps_per_tau']:.0f}, converged {s['converged']}"
    if "log_evidence" in s:
        head += f", effective size {s['effective_size']:.0f}, log evidence {s['log_evidence']:.2f}"
    out = [head]
    for n, v in s["parameters"].items():
        out.append(f"  {n:8s} truth {v['truth']:9.4f} median {v['median']:9.4f} half68 {v['half68']:8.4f} shift/half68 {v['shift_over_half68']:+6.2f}")
    return out


def main():
    used = []
    data_text = r"$\xi_0$, $\xi_2$, $n_{\rm g}$; $\log_{10}M\geq12.5$"
    chains = F.HERE / "chains_pass2"
    for suite in F.SUITES:
        truth = F.truth_vector(suite)
        for vol, vtag, vtext in ((None, "", r"Abacus covariance, $102\,(h^{-1}{\rm Gpc})^3$"), (8, "_vol8", r"Abacus covariance, $8\,(h^{-1}{\rm Gpc})^3$")):
            #: at 102 (Gpc/h)^3 the long chain (524288 steps per walker, as every other chain of the overlay), not the first
            #: 65536-step one, which for F6 had not converged
            base = "emcee_chosen_long" if vol is None else "emcee_vol8"
            entries = [(chains / f"{suite}_{base if s == 5 else 'emcee' + vtag + tag}", rf"$s_{{\min}}={s}\,h^{{-1}}{{\rm Mpc}}$") for s, tag in SMIN]
            used += [(f"{suite} {os.path.basename(str(p))}", p) for p in
                     triangle(entries, THREE, False, truth, F.BOUNDS, f"{suite} target, emcee\n{data_text}\n{vtext}", F.FIGS / f"extra_triangle_{suite}{vtag}_smin.pdf", unit_area=True)]
    for label in M.MODELS:
        own = not M.inside_prior(label)
        folder = (M.model_dir(label) / "chains") if own else (F.HERE / "chains_models")
        bounds = M.prior_box(label) if own else F.BOUNDS
        truth = M.truth_vector(label)
        c = M.cosmology(label)
        text = (f"fRn1 training model {M.MODELS[label]['imodel']} as target\n" + rf"truth $\log_{{10}}|f_{{R0}}|={c['logf_R0']:.2f}$" + "\n"
                + r"$\xi_0$, $\xi_2$, $n_{\rm g}$; $\log_{10}M\geq12.5$" + "\n" + "five boxes, seed-corrected\n"
                + r"Abacus covariance, $5.4\,(h^{-1}{\rm Gpc})^3$")
        used += [(f"{label} {os.path.basename(str(p))}", p) for p in
                 triangle([(folder / f"{label}_emcee", "emcee"), (folder / f"{label}_nautilus", "Nautilus")], PAIR, [True, False], truth, bounds, text,
                          F.FIGS / f"extra_triangle_{label}.pdf")]
        entries = [(folder / f"{label}_emcee{tag}", rf"$s_{{\min}}={s}\,h^{{-1}}{{\rm Mpc}}$") for s, tag in SMIN]
        used += [(f"{label} {os.path.basename(str(p))}", p) for p in
                 triangle(entries, THREE, False, truth, bounds, text, F.FIGS / f"extra_triangle_{label}_smin.pdf", unit_area=True)]
        other = folder / f"{label}_nautilus_other"
        if os.path.isfile(f"{other}.json"):
            used.append((f"{label} {label}_nautilus_other", other))
    lines, seen = [], set()
    for name, path in used:
        if str(path) not in seen:
            seen.add(str(path))
            lines += table_lines(name, path)
    os.makedirs(F.TABLES, exist_ok=True)
    (F.TABLES / "recovery_extra.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
