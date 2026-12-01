#!/usr/bin/env python3
"""Plot the b(>M) emulator and guarded high-mass continuation.

For each requested cosmology: the emulator curve over its trained range
(logM ≤ logM_max), the guarded empirical continuation above it, and — where
available — the measured b(>M) (incl. the noisy high-mass bins the emulator was
*not* trained on) as a validation overlay.

Example::

    micromamba run -n cosemu python3 \
        haloemu/properties/bias_cumulative/plot_extrapolation.py \
        --imodels 0 --logM-hi 15.0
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

from haloemu.core.grids import aligned_r_edges, discover_xi_AB_grid  # noqa: E402
from haloemu.core.util import parse_int_list  # noqa: E402
from haloemu.properties.bias_cumulative.peak_emulator import (  # noqa: E402
    PeakHeightEmulator)

HERE = os.path.dirname(os.path.abspath(__file__))


def measured_b(gravity, redshift, imodel, iboxes):
    from halocat import BEffLoader
    disk, redg = discover_xi_AB_grid(gravity, redshift, 1, 1)
    with aligned_r_edges(redg):
        ld = BEffLoader(thresholds=disk, r_lo=30.0, r_hi=60.0, min_halos=100)
        g = ld.get_grid([gravity], [redshift], [imodel], iboxes,
                        skip_missing=True)
    thr = g["thresholds"]
    arr = g["b"][0, 0][0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bm = np.nanmean(arr, axis=0)
        n = np.sum(np.isfinite(arr), axis=0)
        bs = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))
    fin = np.isfinite(bm)
    return thr[fin], bm[fin], bs[fin]


def main(argv=None) -> int:
    from halocat.cosmology import get_cosmology

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gravity", default="LCDM")
    p.add_argument("--redshift", type=float, default=0.25)
    p.add_argument("--imodels", default="0")
    p.add_argument("--iboxes", default="1-5")
    p.add_argument("--emulator", default=os.path.join(
        HERE, "b_eff_peak_emulator.pkl"))
    p.add_argument("--logM-hi", type=float, default=15.0)
    p.add_argument("--out", default=os.path.join(HERE, "plots",
                                                 "extrapolation.pdf"))
    args = p.parse_args(argv)

    emu = PeakHeightEmulator.load(args.emulator)
    imodels = parse_int_list(args.imodels)
    iboxes = parse_int_list(args.iboxes)
    cap = float(emu.thresholds[-1])

    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    norm = mcolors.Normalize(vmin=min(imodels), vmax=max(imodels) + 1e-9)
    cmap = cm.viridis
    Min = np.linspace(emu.thresholds[0], cap, 60)
    Mhi = np.linspace(cap, args.logM_hi, 40)

    for m in imodels:
        col = cmap(norm(m)) if len(imodels) > 1 else "navy"
        theta = [get_cosmology(args.gravity, m)[k] for k in emu.theta_keys]
        b_in = emu.predict_mass(theta, Min)
        b_hi = emu.predict_mass(theta, Mhi)
        ax.plot(Min, b_in, "-", color=col, lw=2,
                label=f"imodel={m} emulator" if len(imodels) <= 3 else None)
        ax.plot(Mhi, b_hi, "--", color=col, lw=2,
                label=(f"imodel={m} guarded continuation"
                       if len(imodels) <= 3 else None))
        # validation data overlay (where available)
        try:
            tD, bD, eD = measured_b(args.gravity, args.redshift, m, iboxes)
            ax.errorbar(tD, bD, yerr=eD, fmt="o", ms=3, color=col, alpha=0.45,
                        elinewidth=0.8, capsize=0,
                        label="measured (incl. untrained)" if len(imodels) <= 3
                        else None)
        except Exception as exc:                          # noqa: BLE001
            print(f"no measured data for imodel={m}: {exc}", file=sys.stderr)

    ax.axvline(cap, color="k", ls=":", lw=1)
    ax.text(cap - 0.03, ax.get_ylim()[0], "  training cap", rotation=90,
            va="bottom", ha="right", fontsize=8, color="0.3")
    ax.set_xlabel(r"$>\log_{10}(M/[M_\odot/h])$")
    ax.set_ylabel(r"$b_{\rm eff}(>M)$")
    ax.set_title(f"{args.gravity} z={args.redshift:g}: b(>M) emulator + "
                 "guarded high-mass continuation")
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"[plot] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
