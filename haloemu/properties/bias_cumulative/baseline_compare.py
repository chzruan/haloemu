#!/usr/bin/env python3
"""Gate the b_cum baseline choice for a non-LCDM gravity (interior LOO).

SUITE_DESIGN locked the LCDM b_cum representation (universal b(ν) poly in
GR peak height + θ-residual GP) but deferred non-LCDM gravities: ν is
computed from the 4 GR background parameters only (colossus EH98 carries
no logf_R0 dependence), so for fRn1 the b(ν) polynomial is a *coordinate*
fit on the fRn1 training data itself, not GR theory — the question is
whether that coordinate still centres enough variance to beat a plain GP
on raw b(>M), given the residual GP sees the full θ (incl. logf_R0).

This script answers it with the suite's standard corner-excluded
leave-one-out over the design:

  - ``peak``     : per-fold b(ν) poly (deg 5) + weighted-PCA residual GP
  - ``raw-pca``  : weighted-PCA GP on raw b(>M) (no baseline)
  - ``raw-logpca``: weighted-PCA GP on log b(>M) (no baseline)

Example::

    micromamba run -n cosemu python3 \
        haloemu/properties/bias_cumulative/baseline_compare.py \
        --gravity fRn1 --redshift 0.25
"""

from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # noqa: E402

import numpy as np  # noqa: E402

from haloemu.core.emulator import PCAGPEmulator  # noqa: E402
from haloemu.core.loo import corner_indices, metrics  # noqa: E402
from haloemu.core.util import parse_int_list  # noqa: E402
from haloemu.properties.bias_cumulative.data import load_training_data  # noqa: E402
from haloemu.properties.bias_cumulative.peak_height import nu_matrix_theta  # noqa: E402


def loo_variant(name, td, lognu, test_idx, *, base_deg, hyper, logger=print):
    """Interior LOO for one variant; returns pred (N, Nt) (NaN = unscored)."""
    n = td.Y.shape[0]
    pred = np.full_like(td.Y, np.nan)
    t0 = time.time()
    for c, i in enumerate(test_idx):
        tr = np.ones(n, dtype=bool)
        tr[i] = False
        if name == "peak":
            coef = np.polyfit(lognu[tr].ravel(), td.Y[tr].ravel(), base_deg)
            R = td.Y[tr] - np.polyval(coef, lognu[tr])
            Rbox = (None if td.Ybox is None else td.Ybox[tr]
                    - np.polyval(coef, lognu[tr])[:, None, :])
            inner = PCAGPEmulator(**hyper).fit(
                td.Xn[tr], R, td.Yerr[tr], Ybox=Rbox)
            pred[i] = (np.polyval(coef, lognu[i])
                       + inner.predict(td.Xn[i:i + 1])[0])
        else:
            emu = PCAGPEmulator(
                log_transform=(name == "raw-logpca"), **hyper,
            ).fit(td.Xn[tr], td.Y[tr], td.Yerr[tr],
                  Ybox=None if td.Ybox is None else td.Ybox[tr])
            pred[i] = emu.predict(td.Xn[i:i + 1])[0]
        if (c + 1) % 8 == 0 or c == len(test_idx) - 1:
            logger(f"[loo:{name}] {c + 1}/{len(test_idx)} folds "
                   f"({time.time() - t0:.1f}s)")
    return pred


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gravity", default="fRn1")
    p.add_argument("--redshift", type=float, default=0.25)
    p.add_argument("--imodels", default="1-64")
    p.add_argument("--iboxes", default="1-5")
    p.add_argument("--logM-max", type=float, default=14.0)
    p.add_argument("--base-deg", type=int, default=5)
    p.add_argument("--n-components", type=int, default=4)
    p.add_argument("--n-restarts", type=int, default=3)
    p.add_argument("--corner-radius", type=float, default=2.5)
    args = p.parse_args(argv)

    td = load_training_data(args.gravity, args.redshift,
                            parse_int_list(args.imodels),
                            parse_int_list(args.iboxes),
                            logM_max=args.logM_max, logger=print)
    nu = nu_matrix_theta(td.X, td.theta_keys, td.thresholds,
                         td.meta["redshift"])
    lognu = np.log(nu)

    corner = corner_indices(td.Xn, mode="radius", radius=args.corner_radius)
    test_idx = [i for i in range(len(td.imodels))
                if i not in set(corner.tolist())]
    excl = sorted(int(td.imodels[i]) for i in corner)
    print(f"[bcum-compare] {args.gravity} z={args.redshift:g}: interior LOO "
          f"over {len(test_idx)} cosmologies; corners excluded: {excl}")

    hyper = dict(kernel="expsquared", mean="constant",
                 n_components=args.n_components, weighted=True,
                 n_restarts=args.n_restarts)
    results = {}
    for name in ("peak", "raw-pca", "raw-logpca"):
        pred = loo_variant(name, td, lognu, test_idx,
                           base_deg=args.base_deg, hyper=hyper)
        m = metrics(pred, td.Y)
        results[name] = m
        print(f"[bcum-compare] {name:<11} LOO RMS={m['rms']:.4%}  "
              f"median|e|={m['median_abs']:.4%}  max|e|={m['max_abs']:.3%}")

    winner = min(results, key=lambda k: results[k]["rms"])
    print("[bcum-compare-gate] " + repr({
        "gravity": args.gravity,
        "redshift": args.redshift,
        "winner": winner,
        "loo_rms": {k: round(v["rms"], 6) for k, v in results.items()},
        "loo_median_abs": {k: round(v["median_abs"], 6)
                           for k, v in results.items()},
        "n_tested": int(results[winner]["n_tested"]),
        "corner_excluded_imodels": excl,
        "hyper": {**hyper, "base_deg": args.base_deg},
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
