#!/usr/bin/env python3
"""Plot P_mm(k) in f(R) gravity: the training curves and the fRn1 emulator against the F5 and F6 suites.

Top panel: the five-realisation means of the design cosmologies after the correction for the shared initial
phases (thin grey; halocat's release v2, built in LCDM and applied unchanged in f(R); ``--train-seed-correction
none`` draws the raw means), the F5 (black) and F6 (red) fiducial cosmologies measured on their 100 realisations
(points) and the prediction of the fRn1 emulator (solid lines of the same colours, as in the paper's Fig. 2): the
boost on the raw seed-paired ratio composed on the LCDM emulator trained on the seed-corrected rows, served at
every k (no low-k anchor).

Bottom panel: the fractional residual emulator / data - 1 against the 100-realisation means of F5 (black) and
F6 (red), with the SEM of the F5 mean (grey band). The design cosmologies are not shown there. The corrected
curves are what the prediction estimates (the boost times the LCDM emulator trained on corrected rows); the boost
itself is fitted on the raw paired ratio, in which the correction cancels.

Example::

    python haloemu/campaigns/plot_pk_mm.py --out pk_mm_data_vs_emulator_fRn1.pdf

The band statistics (per cent rms and pulls, by band, for F5, F6 and the LCDM fiducial realisations 6-100) are
written to a JSON file beside the figure.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path
               if os.path.abspath(p or os.getcwd()) != _HERE]

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from haloemu.campaigns.paper_style import (  # noqa: E402
    apply as apply_style, C_TRAIN, C_DATA, residual_band)
apply_style(usetex=True)

from haloemu.core.util import parse_int_list  # noqa: E402
from haloemu.properties.pk_mm import load_pk_training_data  # noqa: E402
from haloemu.registry import Registry  # noqa: E402

C_SUITE = {"F5": "black", "F6": "red"}   # as in the paper's Fig. 2: solid lines of one width
LW = 1.2
# font sizes (larger legends and axis labels). The figure is printed at column width, 0.55 of
# its drawn size, so these are about 9.4, 7.8 and 7.2 pt on the page
FS_LABEL, FS_LEGEND, FS_TICK = 17, 14, 13
BANDS = (("k<0.03", 0.0, 0.03), ("0.03-0.1", 0.03, 0.1), ("0.1-0.3", 0.1, 0.3),
         ("0.3-1", 0.3, 1.0), ("1-6", 1.0, 6.0), ("0.1-6", 0.1, 6.0), ("k<0.1", 0.0, 0.1))
SUITES = (("F5", "fRn1", 0, "-"), ("F6", "fRn1", -1, "--"))


def band_stats(pred, mean, sem, k):
    e = pred / mean - 1.0
    chi = (pred - mean) / sem
    out = {}
    for name, lo, hi in BANDS:
        m = (k > lo) & (k <= hi)
        out[name] = {"rms_pct": float(100 * np.sqrt(np.mean(e[m] ** 2))),
                     "mean_pct": float(100 * np.mean(e[m])),
                     "pull_rms": float(np.sqrt(np.mean(chi[m] ** 2))),
                     "n_bins": int(m.sum())}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--redshift", type=float, default=0.25)
    p.add_argument("--train-imodels", default="1-64")
    p.add_argument("--iboxes", default="1-5", help="realisations of the training cosmologies")
    p.add_argument("--fid-iboxes", default="1-100", help="realisations of the fiducial suites")
    p.add_argument("--train-seed-correction", default="v2",
                   help="halocat's correction release applied to the training curves (the release the LCDM emulator is "
                        "trained on); 'none' draws the raw five-realisation means")
    p.add_argument("--out", default=os.path.join(_HERE, "..", "..", "doc", "figs",
                                                 "pk_mm_data_vs_emulator_fRn1.pdf"))
    args = p.parse_args(argv)
    quiet = dict(logger=lambda *_: None)
    fid_boxes = parse_int_list(args.fid_iboxes)

    reg = Registry()
    art = reg.load("pk_mm", "fRn1", args.redshift)
    k = np.asarray(art.coord, np.float64)

    train_sc = None if args.train_seed_correction.lower() == "none" else args.train_seed_correction
    td = load_pk_training_data("fRn1", args.redshift, parse_int_list(args.train_imodels),
                               parse_int_list(args.iboxes), seed_correction=train_sc, **quiet)
    if not np.allclose(td.coord, k, rtol=1e-9, atol=0):
        print("the emulator's k grid differs from the training grid", file=sys.stderr)
        return 2

    suites, stats = {}, {}
    for name, grav, im, _ in SUITES:
        fb = load_pk_training_data(grav, args.redshift, [im], fid_boxes, **quiet)
        if tuple(fb.theta_keys) != tuple(td.theta_keys):
            print("theta keys differ between the suite and the design", file=sys.stderr)
            return 2
        boxes = np.asarray(fb.Ybox[0], np.float64)
        mean, sem = boxes.mean(axis=0), boxes.std(axis=0, ddof=1) / np.sqrt(boxes.shape[0])
        pred = np.asarray(art.predict(fb.X[0]))[0]
        suites[name] = dict(mean=mean, sem=sem, pred=pred, n=boxes.shape[0], theta=fb.X[0].tolist())
        stats[name] = band_stats(pred, mean, sem, k)
    # the LCDM fiducial on its independent realisations 6-100 (the base alone)
    lb = load_pk_training_data("LCDM", args.redshift, [0], fid_boxes, **quiet)
    base = reg.load("pk_mm", "LCDM", args.redshift)
    lboxes = np.asarray(lb.Ybox[0], np.float64)[[i for i, b in enumerate(fid_boxes) if b >= 6]]
    lmean, lsem = lboxes.mean(axis=0), lboxes.std(axis=0, ddof=1) / np.sqrt(lboxes.shape[0])
    stats["LCDM 6-100"] = band_stats(np.asarray(base.predict(lb.X[0]))[0], lmean, lsem, k)
    stats["LCDM 6-100"]["n_boxes"] = int(lboxes.shape[0])

    for name in stats:
        s = stats[name]
        print(f"[plot-pk] {name}: 0.1<k<=6 rms {s['0.1-6']['rms_pct']:.3f} % (pull {s['0.1-6']['pull_rms']:.2f}); "
              f"k<0.1 rms {s['k<0.1']['rms_pct']:.2f} % (pull {s['k<0.1']['pull_rms']:.2f}); "
              f"0.3-1 rms {s['0.3-1']['rms_pct']:.3f} %")

    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(6, 6), sharex=True,
        gridspec_kw={"height_ratios": [2.5, 1], "hspace": 0})

    for i in range(td.Y.shape[0]):
        ax.loglog(k, td.Y[i], "-", color=C_TRAIN, lw=0.5, alpha=0.5)
    ax.plot([], [], "-", color=C_TRAIN, lw=1.0,
            label="training cosmologies" + ("" if train_sc else " (uncorrected)"))
    f5 = suites["F5"]
    for name in ("F6", "F5"):                               # F6 under F5: they coincide in places
        s, col, zo = suites[name], C_SUITE[name], 3 if name == "F5" else 2
        ax.loglog(k, s["pred"], "-", color=col, lw=LW, zorder=zo)
        ax.loglog(k, s["mean"], "o", ms=2.8, mfc="white", mec=col, mew=0.6, markevery=4, zorder=zo + 4)  # every 4th bin
    for name in ("F5", "F6"):
        ax.plot([], [], "-", color=C_SUITE[name], lw=LW, label=name)
    ax.set_ylabel(r"$P_{\rm mm}(k)\ [(h^{-1}\mathrm{Mpc})^{3}]$", fontsize=FS_LABEL)
    ax.set_xlim(k.min(), 6.0)
    ax.set_ylim(2.0, 5e5)
    ax.legend(loc="lower left", fontsize=FS_LEGEND)

    band = 100 * f5["sem"] / f5["mean"]
    axr.fill_between(k, -band, band, color="0.82", alpha=0.7, lw=0, label=r"$\pm$SEM of the F5 mean")
    for name in ("F6", "F5"):
        s = suites[name]
        axr.semilogx(k, 100 * (s["pred"] / s["mean"] - 1.0), "-", color=C_SUITE[name], lw=LW,
                     zorder=3 if name == "F5" else 2)
    residual_band(axr, -0.5, 0.5, color="0.92")
    axr.set_xlim(k.min(), 6.0)
    axr.set_ylim(-1.5, 1.5)
    axr.set_yticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    axr.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$", fontsize=FS_LABEL)
    axr.set_ylabel(r"$\varepsilon\ (\%)$", fontsize=FS_LABEL)
    axr.legend(loc="upper right", fontsize=FS_LEGEND - 1, frameon=False)
    for a in (ax, axr):
        a.tick_params(labelsize=FS_TICK)

    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.03)
    print(f"[plot-pk] wrote {out}")
    stem, _ = os.path.splitext(out)
    with open(stem + ".json", "w") as fh:
        json.dump({"created_at": datetime.now(timezone.utc).isoformat(),
                   "package": os.path.dirname(os.path.dirname(os.path.abspath(
                       sys.modules["haloemu"].__file__))),
                   "registry_root": str(reg.root),
                   "emulator_sha256": {f"pk_mm/{g}": (reg.entry("pk_mm", g, args.redshift) or {}).get("sha256")
                                       for g in ("fRn1", "LCDM")},
                   "redshift": args.redshift, "train_imodels": args.train_imodels,
                   "train_seed_correction": train_sc, "n_training_curves": int(td.Y.shape[0]),
                   "fiducial_boxes": args.fid_iboxes,
                   "suite_theta": {n: suites[n]["theta"] for n in suites},
                   "bands": {n: [lo, hi] for n, lo, hi in BANDS},
                   "stats": stats}, fh, indent=1)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
