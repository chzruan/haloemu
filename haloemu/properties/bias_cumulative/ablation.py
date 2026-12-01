#!/usr/bin/env python3
"""Ablation: score emulator variants by corner-excluded leave-one-out.

Sweeps {family} × {kernel} × {mean} × {linear/log b} × {n_components / weighted}
and ranks each by its LOO fractional-error RMS over the interior (non-corner)
cosmologies — the same metric used in ``run_compare.py``. Prints a sorted table
and writes it to ``plots/ablation_results.txt``.

Example::

    micromamba run -n cosemu python3 \
        haloemu/properties/bias_cumulative/ablation.py --n-restarts 2
"""

from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # noqa: E402

from haloemu.core.emulator import (  # noqa: E402
    PCAGPEmulator, PerBinGPEmulator)
from haloemu.core.loo import corner_indices, loo_predict, metrics  # noqa: E402
from haloemu.core.util import parse_int_list  # noqa: E402
from haloemu.properties.bias_cumulative.data import load_training_data  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def build_configs(nr):
    """Curated sweep. PCA gets the full factorial; per-bin a cheaper subset."""
    kernels = ["matern52", "matern32", "expsquared"]
    means = ["constant", "linear"]
    logs = [False, True]
    pca_variants = [dict(k=3), dict(k=4), dict(k=4, weighted=True)]
    cfgs = []
    for kern in kernels:
        for mean in means:
            for log in logs:
                for pv in pca_variants:
                    cfgs.append(dict(family="pca", kernel=kern, mean=mean,
                                     log=log, nr=nr, **pv))
    for kern in ["matern52", "expsquared"]:
        for log in logs:
            cfgs.append(dict(family="perbin", kernel=kern, mean="constant",
                             log=log, nr=nr))
    return cfgs


def make_factory(cfg):
    common = dict(kernel=cfg["kernel"], mean=cfg["mean"],
                  log_transform=cfg["log"], n_restarts=cfg["nr"])
    if cfg["family"] == "perbin":
        return lambda: PerBinGPEmulator(**common)
    return lambda: PCAGPEmulator(
        n_components=cfg.get("k"), weighted=cfg.get("weighted", False),
        **common)


def label(cfg):
    if cfg["family"] == "perbin":
        fam = "perbin"
    else:
        fam = f"pca{'/w' if cfg.get('weighted') else ''} k={cfg.get('k')}"
    return (f"{fam:<10} {cfg['kernel']:<10} {cfg['mean']:<8} "
            f"{'logb' if cfg['log'] else 'b':<4}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--imodels", default="1-64")
    p.add_argument("--iboxes", default="1-5")
    p.add_argument("--logM-max", type=float, default=14.0)
    p.add_argument("--n-restarts", type=int, default=2)
    p.add_argument("--corner-radius", type=float, default=2.5)
    p.add_argument("--out", default=os.path.join(HERE, "plots",
                                                 "ablation_results.txt"))
    args = p.parse_args(argv)

    imodels = parse_int_list(args.imodels)
    iboxes = parse_int_list(args.iboxes)

    td = load_training_data("LCDM", 0.25, imodels, iboxes,
                            logM_max=args.logM_max, logger=print)
    corner = corner_indices(td.Xn, mode="radius", radius=args.corner_radius)
    test_idx = [i for i in range(len(td.imodels))
                if i not in set(corner.tolist())]
    excl = sorted(int(td.imodels[i]) for i in corner)
    print(f"[ablation] interior LOO over {len(test_idx)} cosmologies; "
          f"corners excluded from test: {excl}")

    cfgs = build_configs(args.n_restarts)
    print(f"[ablation] {len(cfgs)} configs, n_restarts={args.n_restarts}")

    rows = []
    t0 = time.time()
    for i, cfg in enumerate(cfgs):
        pred = loo_predict(make_factory(cfg), td.Xn, td.Y, td.Yerr,
                           Ybox=td.Ybox,
                           test_idx=test_idx, label=f"{i+1}/{len(cfgs)}",
                           logger=lambda *_: None)
        m = metrics(pred, td.Y)
        rows.append((label(cfg), m["rms"], m["median_abs"], m["max_abs"]))
        print(f"[{i+1:2d}/{len(cfgs)}] {label(cfg)}  "
              f"RMS={m['rms']:.4%}  med={m['median_abs']:.4%}  "
              f"max={m['max_abs']:.3%}  ({time.time()-t0:.0f}s)")

    rows.sort(key=lambda r: r[1])
    lines = []
    lines.append(f"# b(>M) emulator ablation — interior LOO "
                 f"({len(test_idx)} cosmologies, corners {excl} excluded)")
    lines.append(f"# n_restarts={args.n_restarts}, logM_max={args.logM_max}, "
                 f"thresholds={td.thresholds.size}")
    lines.append(f"{'rank':<5}{'config':<36}{'RMS':>9}{'median':>9}{'max':>9}")
    for rank, (lab, rms, med, mx) in enumerate(rows, 1):
        lines.append(f"{rank:<5}{lab:<36}{rms:>8.3%}{med:>9.3%}{mx:>8.2%}")
    text = "\n".join(lines)
    print("\n" + text)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write(text + "\n")
    print(f"\n[ablation] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
