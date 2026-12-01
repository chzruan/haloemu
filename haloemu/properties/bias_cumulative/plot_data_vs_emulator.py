#!/usr/bin/env python3
"""Plot the b(>M) bias-mass relation: training data + emulator on a test model.

Top panel: the measured b(>M) for the whole training suite (all training
cosmologies, thin lines coloured by imodel), with one or more *test* cosmologies
highlighted — measured data (solid, ±SEM band) vs the deployed emulator
prediction (dashed). The test models are **out-of-sample** (not in the training
set), so this shows true predictive skill.

Bottom panel: the fractional residual ``emulator/data − 1``. The training models
(thin) trace the in-sample agreement envelope; the highlighted test models
(thick) show where the out-of-sample prediction lands relative to it.

The default test model is the fiducial ``imodel=0`` (LCDM → DESI_MGx100/GR).

Example::

    micromamba run -n cosemu python3 \
        haloemu/properties/bias_cumulative/plot_data_vs_emulator.py \
        --train-imodels 1-64 --test-imodels 0
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.cm as cm  # noqa: E402
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from haloemu.core.emulator import SavedEmulator  # noqa: E402
from haloemu.core.grids import aligned_r_edges, discover_xi_AB_grid  # noqa: E402
from haloemu.core.util import parse_int_list  # noqa: E402
from haloemu.properties.bias_cumulative.data import load_training_data  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def load_one_b_eff(gravity, redshift, imodel, iboxes, *, disk_thresholds,
                   r_edges, r_lo, r_hi, min_halos, thresholds_keep):
    """Measured b(>M) (mean over iboxes, ±SEM) for one realisation, aligned
    to the emulator's ``thresholds_keep`` grid. Returns (b, sem) or None."""
    from halocat import BEffLoader
    with aligned_r_edges(r_edges):
        loader = BEffLoader(thresholds=disk_thresholds, r_lo=r_lo, r_hi=r_hi,
                            min_halos=min_halos)
        g = loader.get_grid([gravity], [redshift], [imodel], iboxes,
                            skip_missing=True)
    thr = g["thresholds"]
    barr = g["b"][0, 0][0]                              # (B, N_t)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")
        b_mean = np.nanmean(barr, axis=0)              # (N_t,)
        n_box = np.sum(np.isfinite(barr[:, :]), axis=0)
        b_sem = (np.nanstd(barr, axis=0, ddof=1)
                 / np.sqrt(np.maximum(n_box, 1)))
    # subselect the columns matching the emulator threshold grid
    idx = [int(np.argmin(np.abs(thr - t))) for t in thresholds_keep]
    return b_mean[idx], b_sem[idx]


def main(argv=None) -> int:
    from halocat.cosmology import get_cosmology

    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gravity", default="LCDM")
    p.add_argument("--redshift", type=float, default=0.25)
    p.add_argument("--train-imodels", default="1-64")
    p.add_argument("--test-imodels", default="0",
                   help="out-of-sample model(s) to highlight (default: 0)")
    p.add_argument("--iboxes", default="1-5")
    p.add_argument("--logM-max", type=float, default=14.0)
    p.add_argument("--r-lo", type=float, default=30.0)
    p.add_argument("--r-hi", type=float, default=60.0)
    p.add_argument("--min-halos", type=int, default=100)
    p.add_argument("--kind", choices=("peak", "plain"), default="peak",
                   help="emulator artifact: 'peak' (b(ν) baseline + GP, "
                        "default) or 'plain' (ExpSquared GP)")
    p.add_argument("--emulator", default=None,
                   help="emulator pkl path (defaults per --kind)")
    p.add_argument("--out", default=os.path.join(HERE, "plots",
                                                 "data_vs_emulator.pdf"))
    args = p.parse_args(argv)

    train = parse_int_list(args.train_imodels)
    test = parse_int_list(args.test_imodels)
    iboxes = parse_int_list(args.iboxes)

    # training suite: data + grid + θ-normalization
    td = load_training_data(args.gravity, args.redshift, train, iboxes,
                            logM_max=args.logM_max, r_lo=args.r_lo,
                            r_hi=args.r_hi, min_halos=args.min_halos,
                            logger=print)
    thr = td.thresholds

    if args.kind == "peak":
        from haloemu.properties.bias_cumulative.peak_emulator import (
            PeakHeightEmulator)
        path = args.emulator or os.path.join(HERE, "b_eff_peak_emulator.pkl")
        emu = PeakHeightEmulator.load(path)
    else:
        path = args.emulator or os.path.join(HERE, "b_eff_emulator.pkl")
        emu = SavedEmulator.load(path)
    if not np.allclose(emu.thresholds, thr):
        print("emulator threshold grid does not match the training grid",
              file=sys.stderr)
        return 2

    pred_train = emu.predict(td.X)                      # (N_train, Nt)

    # re-discover the on-disk grid (for the BEffLoader of test models);
    # alignment is scoped per call now, not a lingering config mutation
    disk_thr, r_edges = discover_xi_AB_grid(args.gravity, args.redshift,
                                            train[0], iboxes[0])

    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(7.8, 7.6), sharex=True,
        gridspec_kw={"height_ratios": [3, 1.4]})

    # --- training suite: grey backdrop (data) + in-sample residual envelope ---
    for i in range(len(td.imodels)):
        ax.plot(thr, td.Y[i], "-", color="0.65", lw=0.6, alpha=0.6)
        axr.plot(thr, pred_train[i] / td.Y[i] - 1.0, "-", color="0.65",
                 lw=0.5, alpha=0.5)

    # --- highlighted out-of-sample test models, coloured by imodel ---
    norm = mcolors.Normalize(vmin=min(test), vmax=max(test))
    cmap = cm.viridis
    band = len(test) <= 3            # only shade SEM when few test models
    test_err = []
    n_drawn_test = 0
    for m in test:
        try:
            theta = get_cosmology(args.gravity, m)
        except Exception as e:                          # noqa: BLE001
            print(f"skip test imodel={m}: {e}", file=sys.stderr)
            continue
        loaded = load_one_b_eff(
            args.gravity, args.redshift, m, iboxes,
            disk_thresholds=disk_thr, r_edges=r_edges,
            r_lo=args.r_lo, r_hi=args.r_hi,
            min_halos=args.min_halos, thresholds_keep=thr)
        if loaded is None:
            print(f"skip test imodel={m}: no data", file=sys.stderr)
            continue
        data, sem = loaded
        theta_vec = np.array([theta[k] for k in td.theta_keys])
        yp = emu.predict(theta_vec)[0]
        c = cmap(norm(m)) if len(test) > 1 else "crimson"
        if band:
            ax.fill_between(thr, data - sem, data + sem, color=c, alpha=0.20)
        ax.plot(thr, data, "-", color=c, lw=1.9)
        ax.plot(thr, yp, "--", color=c, lw=1.6)
        axr.plot(thr, yp / data - 1.0, "-", color=c, lw=1.7)
        test_err.append(np.abs(yp / data - 1.0))
        n_drawn_test += 1

    # legend proxies (line styles; colour = imodel via colorbar)
    ax.plot([], [], "-", color="0.65", lw=1.0,
            label=f"training data ({len(td.imodels)} imodels)")
    ax.plot([], [], "-", color="0.2", lw=1.9, label="test data")
    ax.plot([], [], "--", color="0.2", lw=1.6, label="test emulator")
    ax.set_ylabel(r"$b_{\rm eff}(>M)$")
    kind_lbl = ("peak-height (b(ν) + GP)" if args.kind == "peak"
                else "ExpSquared GP")
    ax.set_title(f"{args.gravity} z={args.redshift:g}: b(>M) — train on "
                 f"{len(td.imodels)} models, {kind_lbl} emulator on "
                 f"{n_drawn_test} held-out test models")
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(loc="upper left", fontsize=8.5)

    if test_err:
        te = np.concatenate(test_err)
        axr.text(0.98, 0.04,
                 f"test residual: RMS {100*np.sqrt(np.mean(te**2)):.2f}%  "
                 f"max {100*np.max(te):.2f}%",
                 transform=axr.transAxes, ha="right", va="bottom", fontsize=8.5)
    axr.axhline(0.0, color="k", lw=0.8)
    axr.set_ylabel("emu/data − 1")
    axr.set_xlabel(r"$>\log_{10}(M/[M_\odot/h])$")
    axr.grid(True, ls=":", alpha=0.4)
    axr.set_ylim(-0.12, 0.12)

    if n_drawn_test > 1:
        sm = cm.ScalarMappable(norm=norm, cmap=cmap)
        sm.set_array([])
        fig.colorbar(sm, ax=[ax, axr], label="test imodel")
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    print(f"[plot] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
