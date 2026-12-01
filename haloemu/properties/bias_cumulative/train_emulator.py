#!/usr/bin/env python3
"""Train a plain b(>M) emulator on ALL cosmologies and save it.

No cross-validation — fit the chosen GP emulator on every available
(gravity, redshift) design point and persist a deployable
:class:`haloemu.core.emulator.SavedEmulator` that maps raw cosmology θ to
b(>M). (The *peak-height* variant trained by ``train_peak_emulator.py`` is the
default registry artifact; this plain one is the no-colossus alternative.)

Example::

    micromamba run -n cosemu python3 \
        haloemu/properties/bias_cumulative/train_emulator.py \
        --gravity LCDM --redshift 0.25 --imodels 1-64 --iboxes 1-5 \
        --logM-max 14.0 --method pca
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # noqa: E402

import numpy as np  # noqa: E402

from haloemu.core.emulator import (  # noqa: E402
    PCAGPEmulator, PerBinGPEmulator, SavedEmulator)
from haloemu.core.util import parse_int_list  # noqa: E402
from haloemu.properties.bias_cumulative.data import load_training_data  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gravity", default="LCDM")
    p.add_argument("--redshift", type=float, default=0.25)
    p.add_argument("--imodels", default="1-64")
    p.add_argument("--iboxes", default="1-5")
    p.add_argument("--logM-max", type=float, default=14.0)
    p.add_argument("--r-lo", type=float, default=30.0)
    p.add_argument("--r-hi", type=float, default=60.0)
    p.add_argument("--min-halos", type=int, default=100)
    p.add_argument("--method", choices=("pca", "perbin"), default="pca")
    p.add_argument("--n-restarts", type=int, default=3)
    p.add_argument("--var-target", type=float, default=0.999,
                   help="PCA cumulative-variance target (--method pca)")
    # winning ablation config (interior-LOO RMS ~0.45%, at the noise floor):
    # ExpSquared kernel + PCA(k=4) + log b. ExpSquared is the dominant lever.
    p.add_argument("--kernel", default="expsquared",
                   choices=("expsquared", "matern52", "matern32"))
    p.add_argument("--mean", default="constant",
                   choices=("constant", "linear"))
    p.add_argument("--log-b", dest="log_b", action="store_true", default=True,
                   help="emulate log b (default on)")
    p.add_argument("--linear-b", dest="log_b", action="store_false",
                   help="emulate b in linear space")
    p.add_argument("--n-components", type=int, default=4,
                   help="fixed PCA components (overrides --var-target)")
    p.add_argument("--weighted", action="store_true", default=True,
                   help="noise-weight the PCA (default on)")
    p.add_argument("--no-weighted", dest="weighted", action="store_false")
    p.add_argument("--save", default=os.path.join(HERE, "b_eff_emulator.pkl"))
    args = p.parse_args(argv)

    log = print
    td = load_training_data(
        args.gravity, args.redshift,
        parse_int_list(args.imodels), parse_int_list(args.iboxes),
        logM_max=args.logM_max, r_lo=args.r_lo, r_hi=args.r_hi,
        min_halos=args.min_halos, logger=log,
    )

    nr = args.n_restarts
    common = dict(kernel=args.kernel, mean=args.mean,
                  log_transform=args.log_b, n_restarts=nr)
    log(f"[train] fitting {args.method} on ALL {td.X.shape[0]} cosmologies "
        f"({td.thresholds.size} thresholds); kernel={args.kernel} "
        f"mean={args.mean} {'logb' if args.log_b else 'b'} n_restarts={nr}")

    if args.method == "pca":
        model = PCAGPEmulator(n_components=args.n_components,
                              var_target=args.var_target,
                              weighted=args.weighted,
                              **common).fit(
                                  td.Xn, td.Y, td.Yerr, Ybox=td.Ybox)
        log(f"[train] PCA kept {len(model.gps_)} components "
            f"(weighted={args.weighted})")
    else:
        model = PerBinGPEmulator(**common).fit(td.Xn, td.Y, td.Yerr)

    saved = SavedEmulator(
        model, x_mean=td.x_mean, x_std=td.x_std, coord=td.thresholds,
        coord_name="log10M", theta_keys=td.theta_keys,
        meta={**td.meta, "method": args.method, "trained_on": "all",
              "n_cosmologies": int(td.X.shape[0]), "n_restarts": nr,
              "kernel": args.kernel, "mean": args.mean, "log_b": args.log_b,
              "weighted": args.weighted, "n_components": args.n_components},
    )
    saved.save(args.save)
    log(f"[train] saved {args.method} emulator (trained on all "
        f"{td.X.shape[0]} cosmologies) -> {args.save}")

    reloaded = SavedEmulator.load(args.save)
    d = float(np.max(np.abs(saved.predict(td.X) - reloaded.predict(td.X))))
    log(f"[train] save/load max prediction diff: {d:.2e}")
    assert d == 0.0, "reloaded emulator disagrees with in-memory one"
    log("[train] done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
