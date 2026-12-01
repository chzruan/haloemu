#!/usr/bin/env python3
"""Compare per-bin vs PCA Gaussian-process emulators for b(>M).

For ``gravity=LCDM, z=0.25`` (default), load the cleaned b(>M) training set,
run leave-one-out cross-validation for *both* a per-bin GP emulator and a
PCA+GP emulator, report the fractional-error metrics, write diagnostic plots,
then train the better method on all cosmologies and save it as a deployable
:class:`haloemu.core.emulator.SavedEmulator`.

Example::

    micromamba run -n cosemu python3 \
        haloemu/properties/bias_cumulative/run_compare.py \
        --gravity LCDM --redshift 0.25 --imodels 1-64 --iboxes 1-5 \
        --logM-max 14.0
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from haloemu.core.emulator import (  # noqa: E402
    PCAGPEmulator, PerBinGPEmulator, SavedEmulator)
from haloemu.core.loo import corner_indices, loo_predict, metrics  # noqa: E402
from haloemu.core.util import parse_int_list  # noqa: E402
from haloemu.properties.bias_cumulative.data import load_training_data  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# back-compat alias (old emulator_b_eff.run_compare exported this name)
_parse_int_list = parse_int_list


def _print_table(thr, m_pb, m_pca, logger):
    logger("")
    logger("  LOO fractional-error summary (pred/true - 1)")
    logger("  " + "-" * 48)
    logger(f"  {'metric':<16}{'per-bin GP':>14}{'PCA+GP':>14}")
    for key, name in [("rms", "RMS"), ("median_abs", "median|e|"),
                      ("max_abs", "max|e|")]:
        logger(f"  {name:<16}{m_pb[key]:>14.4%}{m_pca[key]:>14.4%}")
    logger("  " + "-" * 48)
    winner = "PCA+GP" if m_pca["rms"] < m_pb["rms"] else "per-bin GP"
    logger(f"  winner (lowest LOO RMS): {winner}")
    logger("")


def make_plots(td, m_pb, m_pca, pca_full, outdir, logger):
    import matplotlib.cm as cm           # noqa: F401  (kept with old layout)
    os.makedirs(outdir, exist_ok=True)
    thr = td.thresholds

    # (a) RMS fractional error vs threshold
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(thr, 100 * m_pb["rms_per_threshold"], "-o", ms=3,
            label="per-bin GP")
    ax.plot(thr, 100 * m_pca["rms_per_threshold"], "-s", ms=3, label="PCA+GP")
    ax.set_xlabel(r"$>\log_{10}(M/[M_\odot/h])$")
    ax.set_ylabel("LOO RMS fractional error [%]")
    ax.set_title(f"{td.meta['gravity']} z={td.meta['redshift']:g}: "
                 "per-bin vs PCA emulator\n"
                 f"LOO over {m_pb['n_tested']} interior cosmologies "
                 "(box corners excluded from test)")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    p = os.path.join(outdir, "loo_rms_vs_threshold.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    logger(f"  wrote {p}")

    # (b) PCA spectrum + eigen-curves
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 4.2))
    k = len(pca_full.gps_)
    a0.plot(np.arange(1, k + 1), 100 * pca_full.var_explained_, "-o", ms=4)
    a0.set_xlabel("# PCA components")
    a0.set_ylabel("cumulative variance explained [%]")
    a0.set_title(f"PCA spectrum (k={k} kept)")
    a0.grid(True, ls=":", alpha=0.5)
    a1.plot(thr, pca_full.mean_curve_, "k-", lw=2, label="mean b(>M)")
    for j in range(min(3, k)):
        a1.plot(thr, pca_full.components_[j], label=fr"$\phi_{{{j + 1}}}$")
    a1.set_xlabel(r"$>\log_{10}(M/[M_\odot/h])$")
    a1.set_ylabel("amplitude")
    a1.set_title("mean curve + leading eigen-curves")
    a1.grid(True, ls=":", alpha=0.5)
    a1.legend()
    fig.tight_layout()
    p = os.path.join(outdir, "pca_spectrum.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    logger(f"  wrote {p}")

    # (c) predicted-vs-true scatter at low & high mass thresholds
    jlo, jhi = 0, thr.size - 1
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, j in zip(axes, (jlo, jhi)):
        for m, name, mk in [(m_pb, "per-bin", "o"), (m_pca, "PCA", "s")]:
            ytrue = td.Y[:, j]
            ypred = ytrue * (1 + m["frac_err"][:, j])
            ax.scatter(ytrue, ypred, s=14, marker=mk, alpha=0.7, label=name)
        lim = [td.Y[:, j].min(), td.Y[:, j].max()]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_xlabel("true b(>M)")
        ax.set_ylabel("LOO predicted b(>M)")
        ax.set_title(fr"$\log_{{10}}M>{thr[j]:.2f}$")
        ax.grid(True, ls=":", alpha=0.5)
        ax.legend()
    fig.tight_layout()
    p = os.path.join(outdir, "pred_vs_true.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    logger(f"  wrote {p}")

    # (d) example held-out curve with both LOO predictions + SEM band
    # pick the tested cosmology with the largest per-bin LOO error
    # (un-tested corner rows are all-NaN -> ignored by nanargmax)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        row_err = np.nanmean(np.abs(m_pb["frac_err"]), axis=1)
    worst = int(np.nanargmax(row_err))
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ytrue = td.Y[worst]
    yerr = td.Yerr[worst]
    ax.fill_between(thr, ytrue - yerr, ytrue + yerr, color="k", alpha=0.18,
                    label="±SEM (5 boxes)")
    ax.plot(thr, ytrue, "k-", lw=2, label="true (held out)")
    ax.plot(thr, ytrue * (1 + m_pb["frac_err"][worst]), "--", label="per-bin GP")
    ax.plot(thr, ytrue * (1 + m_pca["frac_err"][worst]), ":", label="PCA+GP")
    ax.set_xlabel(r"$>\log_{10}(M/[M_\odot/h])$")
    ax.set_ylabel(r"$b_{\rm eff}(>M)$")
    ax.set_title(f"held-out imodel={td.imodels[worst]} "
                 "(largest per-bin LOO error)")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    p = os.path.join(outdir, "example_heldout_curve.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    logger(f"  wrote {p}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gravity", default="LCDM")
    p.add_argument("--redshift", type=float, default=0.25)
    p.add_argument("--imodels", default="1-64")
    p.add_argument("--iboxes", default="1-5")
    p.add_argument("--logM-max", type=float, default=14.0)
    p.add_argument("--r-lo", type=float, default=30.0)
    p.add_argument("--r-hi", type=float, default=60.0)
    p.add_argument("--min-halos", type=int, default=100)
    p.add_argument("--n-restarts", type=int, default=3,
                   help="GP optimizer restarts per fit")
    p.add_argument("--var-target", type=float, default=0.999,
                   help="PCA cumulative-variance target")
    p.add_argument("--corner-mode", choices=("extreme", "radius", "none"),
                   default="radius",
                   help="which designs to EXCLUDE as LOO test points "
                        "(kept in training); 'radius' = far from design centre")
    p.add_argument("--corner-radius", type=float, default=2.5,
                   help="radius threshold (in std units) when "
                        "--corner-mode=radius")
    p.add_argument("--exclude-test", default="",
                   help="explicit imodel list to exclude as test points; "
                        "overrides --corner-mode")
    p.add_argument("--outdir", default=os.path.join(HERE, "plots"))
    p.add_argument("--save", default=os.path.join(
        HERE, "b_eff_emulator.pkl"))
    args = p.parse_args(argv)

    log = print
    td = load_training_data(
        args.gravity, args.redshift,
        parse_int_list(args.imodels), parse_int_list(args.iboxes),
        logM_max=args.logM_max, r_lo=args.r_lo, r_hi=args.r_hi,
        min_halos=args.min_halos, logger=log,
    )

    nr = args.n_restarts
    n_all = td.X.shape[0]

    # exclude parameter-space corners from the TEST set (they stay in training)
    if args.exclude_test.strip():
        excl_imodels = set(parse_int_list(args.exclude_test))
        corner = np.array([i for i, m in enumerate(td.imodels)
                           if int(m) in excl_imodels], dtype=int)
    else:
        corner = corner_indices(td.Xn, mode=args.corner_mode,
                                radius=args.corner_radius)
    test_idx = [i for i in range(n_all) if i not in set(corner.tolist())]
    excl = sorted(int(td.imodels[i]) for i in corner)
    log(f"[run] excluding {len(excl)} corner cosmologies from the LOO test "
        f"(kept in training): imodels {excl}")
    log(f"[run] LOO over {len(test_idx)} interior cosmologies "
        f"(of {n_all}), {td.thresholds.size} thresholds, n_restarts={nr}")

    pred_pb = loo_predict(lambda: PerBinGPEmulator(n_restarts=nr),
                          td.Xn, td.Y, td.Yerr, test_idx=test_idx,
                          label="perbin", logger=log)
    pred_pca = loo_predict(
        lambda: PCAGPEmulator(var_target=args.var_target, n_restarts=nr),
        td.Xn, td.Y, td.Yerr, Ybox=td.Ybox,
        test_idx=test_idx, label="pca", logger=log)

    m_pb = metrics(pred_pb, td.Y)
    m_pca = metrics(pred_pca, td.Y)
    _print_table(td.thresholds, m_pb, m_pca, log)

    # fit a full PCA on all data for the spectrum plot + (maybe) saving
    pca_full = PCAGPEmulator(var_target=args.var_target,
                             n_restarts=nr).fit(
                                 td.Xn, td.Y, td.Yerr, Ybox=td.Ybox)
    log(f"[run] full-data PCA kept {len(pca_full.gps_)} components "
        f"(>= {100 * args.var_target:.2f}% variance)")

    make_plots(td, m_pb, m_pca, pca_full, args.outdir, log)

    # train + save the winner on all cosmologies
    use_pca = m_pca["rms"] <= m_pb["rms"]
    if use_pca:
        model = pca_full
        winner = "PCA+GP"
    else:
        model = PerBinGPEmulator(n_restarts=nr).fit(td.Xn, td.Y, td.Yerr)
        winner = "per-bin GP"
    saved = SavedEmulator(
        model, x_mean=td.x_mean, x_std=td.x_std, coord=td.thresholds,
        coord_name="log10M", theta_keys=td.theta_keys,
        meta={**td.meta, "winner": winner,
              "loo_rms_perbin": m_pb["rms"], "loo_rms_pca": m_pca["rms"],
              "loo_excluded_corners": excl, "loo_n_tested": len(test_idx),
              "corner_mode": args.corner_mode,
              "n_restarts": nr, "var_target": args.var_target},
    )
    saved.save(args.save)
    log(f"[run] saved winner ({winner}) -> {args.save}")

    # verify reload reproduces predictions
    reloaded = SavedEmulator.load(args.save)
    d = np.max(np.abs(saved.predict(td.X) - reloaded.predict(td.X)))
    log(f"[run] save/load max prediction diff: {d:.2e}")
    assert d == 0.0, "reloaded emulator disagrees with in-memory one"
    log("[run] done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
