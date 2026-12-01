#!/usr/bin/env python3
"""Validate the b_diff inversion against measured differential ξ_hh.

The differential linear-bias model says, on large (linear) scales,

    ξ_hh(r | M1, M2) = b(M1) · b(M2) · ξ_mm(r).

This harness takes b(M) from the **b_diff inversion** (cumulative emulator b(>M)
→ differential b(M)), forms the model for several differential mass-bin pairs
(auto + cross), and compares it to the **directly measured** ξ_hh(r | M1, M2). If
the inversion is correct, the ratio ξ_hh / (b1 b2 ξ_mm) → 1 in the linear window.

NOTE: this is an external *validation* harness — it intentionally reads measured
ξ_hh / ξ_mm as ground truth. It is NOT part of the walled-off inversion module.
It is also the harness the ξ_hh Phase-3 entry gate re-runs across design
imodels/redshifts (see SUITE_DESIGN.md).

Example::

    micromamba run -n cosemu python3 \
        haloemu/properties/bias_differential/validate_xihh.py \
        --imodel 0 --iboxes 1-5
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # noqa: E402

import numpy as np  # noqa: E402

import halocat.config as C  # noqa: E402
from halocat import HMFLoader, XiMMLoader  # noqa: E402
from halocat.b_eff_manager import _interp_xi_mm  # noqa: E402
from halocat.cosmology import get_cosmology  # noqa: E402
from halocat.io import read_halo_hdf5  # noqa: E402
from halocat.tpcf import _compute_xi_one  # noqa: E402

from haloemu.properties.bias_cumulative.peak_emulator import (  # noqa: E402
    PeakHeightEmulator)

from . import numerics  # noqa: E402
from .nbar import nbar_cumulative  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def differential_bias_fn(emu, theta, *, gravity, redshift):
    """b(log10M) from the b_diff inversion, as a callable on the support."""
    thr = np.asarray(emu.thresholds, float)
    x = np.round(np.arange(thr[0], thr[-1] + 1e-9, 0.02), 6)
    b_cum = emu.predict_mass(theta, x)               # within support
    nbar = nbar_cumulative(theta, emu.theta_keys, x,
                           gravity=gravity, redshift=redshift)
    b_diff = numerics.convert(x, b_cum, nbar)["b_primary"]
    return lambda q: np.interp(np.asarray(q, float), x, b_diff), (x, b_diff)


def number_weighted_bias(b_fn, gravity, redshift, imodel, iboxes, lo, hi):
    """N-weighted ⟨b⟩ over [lo, hi) using the measured HMF dn/dlog10M."""
    g = HMFLoader().get_grid([gravity], [redshift], [imodel], list(iboxes))
    rec = HMFLoader().get(gravity, redshift, imodel, iboxes[0])
    centre = np.asarray(rec.log10M_bin_centre, float)
    dnd = np.nanmean(g["dndlog10M"][0, 0, 0], axis=0)   # (K,) mean over boxes
    xb = np.linspace(lo, hi, 64)
    w = np.interp(xb, centre, dnd)
    w = np.clip(w, 0, None)
    return float(np.sum(b_fn(xb) * w) / np.sum(w))


def measure_xi_hh_pairs(gravity, redshift, imodel, iboxes, edges, pairs):
    """Measured ξ_hh(r) per pair, mean ± SEM over boxes. Returns r, dict."""
    r_edges = np.asarray(C.R_EDGES, float)
    r = 0.5 * (r_edges[:-1] + r_edges[1:])
    box = float(C.BOX_SIZE)
    acc = {p: [] for p in pairs}
    for ibox in iboxes:
        hp = os.path.join(C.get_output_dir(gravity, redshift, imodel, ibox),
                          "halo.hdf5")
        if not os.path.exists(hp):
            from halocat.dataloader import run_single
            run_single(gravity, redshift, imodel, ibox, overwrite=False,
                       do_halo=True, do_hmf=False, do_tpcf=False, do_vel=False)
        d = read_halo_hdf5(hp)
        lm = np.log10(d[C.MASS_COLUMN])
        xyz = np.array([d["x"], d["y"], d["z"]])
        sel = [xyz[:, (lm >= edges[i]) & (lm < edges[i + 1])]
               for i in range(len(edges) - 1)]
        for (i, j) in pairs:
            auto = i == j
            if sel[i].shape[1] == 0 or sel[j].shape[1] == 0:
                continue
            acc[(i, j)].append(_compute_xi_one(
                sel[i], None if auto else sel[j], r_edges, box))
    out = {}
    for p, lst in acc.items():
        a = np.array(lst)
        n = len(lst)
        out[p] = (np.nanmean(a, axis=0),
                  (np.nanstd(a, axis=0, ddof=1) / np.sqrt(n)) if n > 1
                  else np.full(r.size, np.nan))
    return r, out


def mean_xi_mm(gravity, redshift, imodel, iboxes, r):
    ld = XiMMLoader()
    vals = [_interp_xi_mm(ld.get(gravity, redshift, imodel, b), r)
            for b in iboxes]
    return np.nanmean(np.array(vals), axis=0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gravity", default="LCDM")
    p.add_argument("--redshift", type=float, default=0.25)
    p.add_argument("--imodel", type=int, default=0)
    p.add_argument("--iboxes", default="1-5")
    p.add_argument("--edges", default="12.6,12.9,13.2,13.5,13.8",
                   help="differential mass-bin edges (log10M)")
    p.add_argument("--r-lo", type=float, default=30.0)
    p.add_argument("--r-hi", type=float, default=60.0)
    p.add_argument("--r-min-plot", type=float, default=10.0,
                   help="only show r > this (Mpc/h) in the figure")
    p.add_argument("--emulator", default=None,
                   help="b_cum emulator pkl (default: registry artifact)")
    p.add_argument("--out", default=os.path.join(HERE, "out", "plots",
                                                 "validate_xihh.png"))
    p.add_argument("--cache", default=os.path.join(
        HERE, "out", "validate_xihh_cache.pkl"),
        help="measured-data cache (written after measuring; read with --replot)")
    p.add_argument("--replot", action="store_true",
                   help="re-make the figure from --cache without re-measuring")
    args = p.parse_args(argv)

    if args.replot:
        import pickle
        with open(args.cache, "rb") as f:
            ck = pickle.load(f)
        _plot(ck["r"], ck["rows"], ck["centres"], args, ck["xg"], ck["bg"],
              ck["b_bin"])
        return 0

    iboxes = []
    for part in args.iboxes.split(","):
        if "-" in part:
            a, b = part.split("-"); iboxes += list(range(int(a), int(b) + 1))
        elif part.strip():
            iboxes.append(int(part))
    edges = np.array([float(e) for e in args.edges.split(",")], float)
    n_bin = edges.size - 1
    centres = 0.5 * (edges[:-1] + edges[1:])
    # auto pairs + a low×high and a middle cross
    pairs = [(i, i) for i in range(n_bin)] + [(0, n_bin - 1), (1, n_bin - 2)]
    pairs = sorted(set(tuple(sorted(p)) for p in pairs))

    if args.emulator is None:
        from .driver import _default_emulator_path
        args.emulator = _default_emulator_path(args.gravity, args.redshift)
    emu = PeakHeightEmulator.load(args.emulator)
    theta = [get_cosmology(args.gravity, args.imodel)[k] for k in emu.theta_keys]
    b_fn, (xg, bg) = differential_bias_fn(emu, theta, gravity=args.gravity,
                                          redshift=args.redshift)
    b_bin = np.array([number_weighted_bias(b_fn, args.gravity, args.redshift,
                                           args.imodel, iboxes, edges[i],
                                           edges[i + 1]) for i in range(n_bin)])
    print(f"[validate] differential bias per bin (b_diff inversion, "
          f"N-weighted):")
    for i in range(n_bin):
        print(f"   bin {i} [{edges[i]:.2f},{edges[i+1]:.2f}) "
              f"⟨b⟩={b_bin[i]:.3f}")

    r, xi_hh = measure_xi_hh_pairs(args.gravity, args.redshift, args.imodel,
                                   iboxes, edges, pairs)
    xi_mm = mean_xi_mm(args.gravity, args.redshift, args.imodel, iboxes, r)
    win = (r >= args.r_lo) & (r <= args.r_hi)

    print(f"\n[validate] large-scale ratio ξ_hh / (b_i b_j ξ_mm) in "
          f"[{args.r_lo:g},{args.r_hi:g}] Mpc/h:")
    rows = []
    for (i, j) in pairs:
        if (i, j) not in xi_hh:
            continue
        meas, sem = xi_hh[(i, j)]
        model = b_bin[i] * b_bin[j] * xi_mm
        ratio = meas / model
        rmean = float(np.nanmean(ratio[win]))
        rstd = float(np.nanstd(ratio[win]))
        rows.append((i, j, rmean, rstd, meas, sem, model, ratio))
        print(f"   ({i},{j})  b_i b_j={b_bin[i]*b_bin[j]:.2f}  "
              f"ratio={rmean:.3f} ± {rstd:.3f}")

    # cache the measured data so the figure can be re-made cheaply (--replot)
    import pickle
    os.makedirs(os.path.dirname(args.cache), exist_ok=True)
    with open(args.cache, "wb") as f:
        pickle.dump({"r": r, "rows": rows, "centres": centres, "xg": xg,
                     "bg": bg, "b_bin": b_bin}, f)

    _plot(r, rows, centres, args, xg, bg, b_bin)
    return 0


def _plot(r, rows, centres, args, xg, bg, b_bin):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["text.usetex"] = False
    import matplotlib.cm as cm
    import matplotlib.pyplot as plt
    r = np.asarray(r)
    m = r > float(args.r_min_plot)                   # show only large scales
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = cm.viridis(np.linspace(0, 0.9, len(rows)))
    for c, (i, j, rmean, rstd, meas, sem, model, ratio) in zip(colors, rows):
        lab = f"({i},{j})"
        a0.plot(r[m], (r ** 2 * model)[m], "-", color=c, lw=1.4)
        a0.errorbar(r[m], (r ** 2 * meas)[m], yerr=(r ** 2 * np.abs(sem))[m],
                    fmt="o", ms=3, color=c, alpha=0.7, label=lab)
        a1.plot(r[m], ratio[m], "-", color=c, lw=1.3, label=lab)
    a0.set_xlim(left=float(args.r_min_plot))
    a1.set_xlim(left=float(args.r_min_plot))
    a0.set_xscale("log")
    a0.set_xlabel("r [Mpc/h]"); a0.set_ylabel(r"$r^2\,\xi$  [points: $\xi_{hh}$, lines: $b_ib_j\xi_{mm}$]")
    a0.set_title(f"{args.gravity} z={args.redshift:g} imodel={args.imodel}: "
                 "measured ξ_hh vs b_diff model")
    a0.grid(True, ls=":", alpha=0.4); a0.legend(fontsize=8, ncol=2)
    a1.axhspan(0.97, 1.03, color="0.85", alpha=0.6)
    a1.axhline(1.0, color="k", lw=0.8)
    a1.axvspan(args.r_lo, args.r_hi, color="orange", alpha=0.12)
    a1.set_xscale("log"); a1.set_ylim(0.7, 1.3)
    a1.set_xlabel("r [Mpc/h]")
    a1.set_ylabel(r"$\xi_{hh} / (b_i b_j\, \xi_{mm})$")
    a1.set_title("ratio → 1 on large scales validates b_diff")
    a1.grid(True, ls=":", alpha=0.4); a1.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"\n[validate] wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
