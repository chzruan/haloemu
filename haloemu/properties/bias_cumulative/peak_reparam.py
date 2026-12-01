#!/usr/bin/env python3
"""Peak-height reparameterized b(>M) emulator + leave-one-out comparison.

Halo bias is approximately a *universal* function of peak height ν = δ_c/σ(M).
This builds an emulator that (1) fits a single universal baseline curve
b_univ(ν) shared by all cosmologies, then (2) emulates only the small residual
``b − b_univ(ν)`` as a function of θ. The residual carries ~1/12 of the raw
across-cosmology variance, so the GP has a much easier, flatter surface to learn
— which should help most at the parameter-space edges.

Runs the same corner-excluded interior leave-one-out used elsewhere and prints
the metrics for: the universal baseline alone, and the baseline + residual
emulator, against the best plain-b emulator.

Example::

    micromamba run -n cosemu python3 \
        haloemu/properties/bias_cumulative/peak_reparam.py --n-restarts 3
"""

from __future__ import annotations

import argparse
import os
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.cm as cm  # noqa: E402
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from haloemu.core.emulator import (  # noqa: E402
    PCAGPEmulator, PerBinGPEmulator)
from haloemu.core.loo import corner_indices, metrics  # noqa: E402
from haloemu.core.util import parse_int_list  # noqa: E402
from haloemu.properties.bias_cumulative.data import load_training_data  # noqa: E402
from haloemu.properties.bias_cumulative.peak_height import nu_matrix  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


class NuBaselineEmulator:
    """Universal b(ν) baseline + residual emulator in θ.

    Parameters
    ----------
    base_deg : int
        Degree of the polynomial baseline in ``log ν``.
    inner : {"pca", "perbin", "none"}
        Residual emulator family (``none`` = baseline only).
    kernel, mean, n_components, weighted, n_restarts : passed to the inner GP.
    """

    def __init__(self, *, base_deg: int = 5, inner: str = "pca",
                 kernel: str = "matern52", mean: str = "constant",
                 n_components: int | None = None, var_target: float = 0.999,
                 weighted: bool = False, n_restarts: int = 3):
        self.base_deg = int(base_deg)
        self.inner = inner
        self.kernel = kernel
        self.mean = mean
        self.n_components = n_components
        self.var_target = var_target
        self.weighted = weighted
        self.n_restarts = n_restarts
        self.coef_ = None
        self.inner_ = None

    def _baseline(self, nu):
        return np.polyval(self.coef_, np.log(nu))

    def fit(self, Xn, Y, nu, Yerr=None, *, Ybox=None):
        Y = np.asarray(Y, dtype=np.float64)
        nu = np.asarray(nu, dtype=np.float64)
        self.coef_ = np.polyfit(np.log(nu).ravel(), Y.ravel(), self.base_deg)
        R = Y - self._baseline(nu)
        Rbox = (None if Ybox is None else np.asarray(Ybox, dtype=np.float64)
                - self._baseline(nu)[:, None, :])
        if self.inner == "none":
            self.inner_ = None
            return self
        if self.inner == "perbin":
            inner = PerBinGPEmulator(kernel=self.kernel, mean=self.mean,
                                     n_restarts=self.n_restarts)
        else:
            inner = PCAGPEmulator(kernel=self.kernel, mean=self.mean,
                                  n_components=self.n_components,
                                  var_target=self.var_target,
                                  weighted=self.weighted,
                                  n_restarts=self.n_restarts)
        fit_kw = ({"Ybox": Rbox}
                  if isinstance(inner, PCAGPEmulator) else {})
        inner.fit(Xn, R, Yerr, **fit_kw)
        self.inner_ = inner
        return self

    def predict(self, Xn, nu):
        base = self._baseline(np.asarray(nu, dtype=np.float64))
        if self.inner_ is None:
            return base
        return base + self.inner_.predict(np.atleast_2d(Xn))


def loo_nu(td, nu, test_idx, *, logger=print, label="", **kw):
    n = len(td.imodels)
    pred = np.full_like(td.Y, np.nan)
    t0 = time.time()
    for c, i in enumerate(test_idx):
        tr = np.ones(n, dtype=bool)
        tr[i] = False
        Ybox = None if td.Ybox is None else td.Ybox[tr]
        emu = NuBaselineEmulator(**kw).fit(td.Xn[tr], td.Y[tr], nu[tr],
                                           td.Yerr[tr], Ybox=Ybox)
        pred[i] = emu.predict(td.Xn[i:i + 1], nu[i:i + 1])[0]
        if (c + 1) % 12 == 0 or c == len(test_idx) - 1:
            logger(f"[loo-nu:{label}] {c+1}/{len(test_idx)} ({time.time()-t0:.0f}s)")
    return pred


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--imodels", default="1-64")
    p.add_argument("--iboxes", default="1-5")
    p.add_argument("--logM-max", type=float, default=14.0)
    p.add_argument("--n-restarts", type=int, default=3)
    p.add_argument("--base-deg", type=int, default=5)
    p.add_argument("--corner-radius", type=float, default=2.5)
    p.add_argument("--out", default=os.path.join(HERE, "plots"))
    args = p.parse_args(argv)

    td = load_training_data("LCDM", 0.25, parse_int_list(args.imodels),
                            parse_int_list(args.iboxes),
                            logM_max=args.logM_max, logger=print)
    nu = nu_matrix("LCDM", 0.25, td.imodels, td.thresholds)   # (N, Nt)
    corner = corner_indices(td.Xn, mode="radius", radius=args.corner_radius)
    test_idx = [i for i in range(len(td.imodels))
                if i not in set(corner.tolist())]
    excl = sorted(int(td.imodels[i]) for i in corner)
    print(f"[peak] interior LOO over {len(test_idx)} cosmologies; "
          f"corners excluded: {excl}; ν∈[{nu.min():.2f},{nu.max():.2f}]")

    configs = {
        "baseline only b(ν)": dict(inner="none", base_deg=args.base_deg),
        "ν + PCA residual (matern52)":
            dict(inner="pca", kernel="matern52", base_deg=args.base_deg,
                 n_restarts=args.n_restarts),
        "ν + PCA residual (expsquared)":
            dict(inner="pca", kernel="expsquared", base_deg=args.base_deg,
                 n_restarts=args.n_restarts),
        "ν + per-bin residual (matern52)":
            dict(inner="perbin", kernel="matern52", base_deg=args.base_deg,
                 n_restarts=args.n_restarts),
    }

    results = {}
    for name, kw in configs.items():
        pred = loo_nu(td, nu, test_idx, label=name[:14], **kw)
        results[name] = metrics(pred, td.Y)
        m = results[name]
        print(f"  {name:<34} RMS={m['rms']:.3%}  med={m['median_abs']:.3%}  "
              f"max={m['max_abs']:.2%}")

    # --- plot: b–ν collapse + residual + LOO error vs threshold ---
    _plot(td, nu, results, args.out)
    return 0


def _plot(td, nu, results, outdir):
    os.makedirs(outdir, exist_ok=True)
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(12, 4.6))

    # (left) b vs ν collapse, coloured by imodel
    norm = mcolors.Normalize(vmin=min(td.imodels), vmax=max(td.imodels))
    for i, m in enumerate(td.imodels):
        a0.plot(nu[i], td.Y[i], ".", ms=2.5, color=cm.viridis(norm(m)),
                alpha=0.5)
    co = np.polyfit(np.log(nu).ravel(), td.Y.ravel(), 5)
    xg = np.linspace(nu.min(), nu.max(), 200)
    a0.plot(xg, np.polyval(co, np.log(xg)), "k-", lw=2,
            label="universal b(ν)")
    a0.set_xlabel(r"peak height $\nu=\delta_c/\sigma(M)$")
    a0.set_ylabel(r"$b_{\rm eff}(>M)$")
    a0.set_title("b(>M) collapses onto a universal ν-relation")
    a0.legend()
    a0.grid(True, ls=":", alpha=0.5)

    # (right) LOO RMS fractional error vs threshold for each config
    for name, m in results.items():
        a1.plot(td.thresholds, 100 * m["rms_per_threshold"], "-o", ms=3,
                label=name)
    a1.set_xlabel(r"$>\log_{10}(M/[M_\odot/h])$")
    a1.set_ylabel("LOO RMS fractional error [%]")
    a1.set_title("peak-height emulator: interior LOO error")
    a1.legend(fontsize=8)
    a1.grid(True, ls=":", alpha=0.5)

    fig.tight_layout()
    pth = os.path.join(outdir, "peak_reparam.png")
    fig.savefig(pth, dpi=150)
    plt.close(fig)
    print(f"[peak] wrote {pth}")


if __name__ == "__main__":
    sys.exit(main())
