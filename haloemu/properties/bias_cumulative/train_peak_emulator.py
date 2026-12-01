#!/usr/bin/env python3
"""Train the deployable peak-height b(>M) emulator on ALL cosmologies and save.

Fits a universal b(ν) baseline + θ-residual GP (ExpSquared) and persists a
:class:`~.peak_emulator.PeakHeightEmulator` whose ``predict(θ)`` works for
arbitrary cosmology (ν computed analytically at call time). This is the
**default** deployed emulator; ``haloemu train b_cum`` wraps the same fit and
additionally registers the artifact + manifest entry.

Example::

    micromamba run -n cosemu python3 \
        haloemu/properties/bias_cumulative/train_peak_emulator.py \
        --gravity LCDM --redshift 0.25 --imodels 1-64 --iboxes 1-5 --logM-max 14.0
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # noqa: E402

import numpy as np  # noqa: E402

from haloemu.core.grids import aligned_r_edges, discover_xi_AB_grid  # noqa: E402
from haloemu.core.util import parse_int_list  # noqa: E402
from haloemu.properties.bias_cumulative.data import load_training_data  # noqa: E402
from haloemu.properties.bias_cumulative.peak_emulator import (  # noqa: E402
    PeakHeightEmulator, train_peak_emulator)

HERE = os.path.dirname(os.path.abspath(__file__))


def _fiducial_check(emu, td, gravity, redshift):
    """Out-of-sample sanity check against the fiducial imodel=0 data."""
    from halocat import BEffLoader
    from halocat.cosmology import get_cosmology
    disk, redg = discover_xi_AB_grid(gravity, redshift, 1, 1)
    with aligned_r_edges(redg):
        ld = BEffLoader(thresholds=disk, r_lo=td.meta["r_lo"],
                        r_hi=td.meta["r_hi"], min_halos=td.meta["min_halos"])
        g = ld.get_grid([gravity], [redshift], [0], [1, 2, 3, 4, 5],
                        skip_missing=True)
    thr0 = g["thresholds"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b0 = np.nanmean(g["b"][0, 0][0], axis=0)
    idx = [int(np.argmin(np.abs(thr0 - t))) for t in td.thresholds]
    data0 = b0[idx]
    theta0 = get_cosmology(gravity, 0)
    pred0 = emu.predict([theta0[k] for k in td.theta_keys])[0]
    e = pred0 / data0 - 1.0
    print(f"[peak-train] out-of-sample fiducial imodel=0: "
          f"RMS={100*np.sqrt(np.mean(e**2)):.2f}%  max={100*np.max(np.abs(e)):.2f}%")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gravity", default="LCDM")
    p.add_argument("--redshift", type=float, default=0.25)
    p.add_argument("--imodels", default="1-64")
    p.add_argument("--iboxes", default="1-5")
    p.add_argument("--logM-max", type=float, default=14.0)
    p.add_argument("--base-deg", type=int, default=5)
    p.add_argument("--inner", choices=("pca", "perbin", "none"), default="pca")
    p.add_argument("--kernel", default="expsquared")
    p.add_argument("--n-restarts", type=int, default=3)
    p.add_argument("--save", default=os.path.join(HERE,
                                                  "b_eff_peak_emulator.pkl"))
    args = p.parse_args(argv)

    td = load_training_data(args.gravity, args.redshift,
                            parse_int_list(args.imodels),
                            parse_int_list(args.iboxes),
                            logM_max=args.logM_max, logger=print)
    emu = train_peak_emulator(td, base_deg=args.base_deg, inner=args.inner,
                              kernel=args.kernel, n_restarts=args.n_restarts)
    emu.save(args.save)
    print(f"[peak-train] saved -> {args.save}")

    try:
        _fiducial_check(emu, td, args.gravity, args.redshift)
    except Exception as exc:                              # noqa: BLE001
        print(f"[peak-train] fiducial check skipped: {exc}")

    reloaded = PeakHeightEmulator.load(args.save)
    d = float(np.max(np.abs(emu.predict(td.X) - reloaded.predict(td.X))))
    print(f"[peak-train] save/load max prediction diff: {d:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
