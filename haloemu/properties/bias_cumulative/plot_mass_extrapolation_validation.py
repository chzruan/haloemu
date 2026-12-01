#!/usr/bin/env python3
"""Validate the b(>M) high-mass extrapolation against many-box data.

Only pre-existing bias.hdf5 caches are read: missing boxes are skipped rather
than passed to BEffLoader.get_grid (which could derive and write new caches).
The raw curves at the realisation root are used when the cleaning-route path
of the loader does not exist (the strict default since 2026-09). With
``--bias-npz`` the per-realisation curves come from a measurement file
instead (keys ``thresholds``, ``b``, ``n_h_cum``, ``iboxes``), e.g. the
f(R) fiducial measurements of analysis/bias_fr_continuation_20261008_v1.
The upper panel compares the many-box mean and its SEM with the deployed
emulator on its trained mass support and with the guarded empirical tail above
that support. The lower panel shows

    100 * [b_emulator(>M) / b_data(>M) - 1].

Example
-------
MPLCONFIGDIR=/tmp/halobias-mplconfig \
micromamba run -n cosemu python3 \
    haloemu/properties/bias_cumulative/plot_mass_extrapolation_validation.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import h5py  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from haloemu.core.util import parse_int_list  # noqa: E402
from haloemu.properties.bias_cumulative.extrapolate import (  # noqa: E402
    MAX_EXTRAPOLATED_LOG10M,
)
from haloemu.registry import Registry  # noqa: E402

PALETTE = ("#1d4e89", "#20b2aa", "#edae49", "#d1495b")


def use_house_style() -> None:
    """Apply the project publication style without adding global style files."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.size": 12,
        "mathtext.fontset": "cm",
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{physics}",
        "axes.labelsize": 14,
        "axes.linewidth": 0.8,
        "axes.formatter.use_mathtext": True,
        "lines.linewidth": 1.7,
        "lines.markersize": 3.6,
        "xtick.direction": "in",
        "xtick.top": True,
        "xtick.major.size": 3.5,
        "xtick.minor.size": 2.0,
        "ytick.direction": "in",
        "ytick.right": True,
        "ytick.major.size": 3.5,
        "ytick.minor.size": 2.0,
        "legend.frameon": False,
        "legend.fontsize": 9.3,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.028,
    })


def load_cached_bias_boxes(gravity: str, redshift: float, imodel: int,
                           iboxes: list[int]) -> dict:
    """Read existing per-box bias caches on one common threshold grid."""
    from halocat.b_eff_manager import BEffLoader

    reference = None
    values = []
    halo_counts = []
    used = []
    paths = []
    cache_keys = set()
    attrs_first = {}
    for ibox in iboxes:
        path = BEffLoader().path(gravity, redshift, imodel, ibox)
        if not os.path.exists(path):
            # the raw (uncleaned) curve at the realisation root
            if "/cleaning/" in path:
                path = os.path.join(path.split("/cleaning/")[0], "bias.hdf5")
        if not os.path.exists(path):
            continue
        with h5py.File(path, "r") as h5:
            threshold = np.asarray(h5["thresholds"][:], dtype=np.float64)
            if reference is None:
                reference = threshold
                attrs_first = {str(k): h5.attrs[k] for k in h5.attrs}
            elif (threshold.shape != reference.shape
                  or not np.allclose(threshold, reference, atol=1e-10,
                                     rtol=0.0)):
                print(f"[skip] ibox={ibox}: threshold grid differs",
                      file=sys.stderr)
                continue
            values.append(np.asarray(h5["b"][:], dtype=np.float64))
            halo_counts.append(
                np.asarray(h5["n_h_cum"][:], dtype=np.float64))
            cache_keys.add(str(h5.attrs.get("cache_key", "")))
        used.append(int(ibox))
        paths.append(path)

    if not values or reference is None:
        raise FileNotFoundError(
            f"no cached bias.hdf5 files for {gravity} z={redshift:g} "
            f"imodel={imodel}")

    return summarise_boxes(np.stack(values), np.stack(halo_counts), reference,
                           used, paths, sorted(cache_keys), attrs_first)


def load_npz_bias_boxes(path: str, iboxes: list[int]) -> dict:
    """Per-realisation b(>M) curves from a measurement file."""
    with np.load(path) as z:
        thr = np.asarray(z["thresholds"], dtype=np.float64)
        b = np.asarray(z["b"], dtype=np.float64)
        n = np.asarray(z["n_h_cum"], dtype=np.float64)
        boxes = np.asarray(z["iboxes"], dtype=int)
        attrs = {k: jsonable(z[k]) for k in z.files
                 if k not in ("thresholds", "b", "n_h_cum", "iboxes", "xi_AB", "r_edges", "r")}
    keep = np.isin(boxes, iboxes)
    return summarise_boxes(b[keep], n[keep], thr, [int(v) for v in boxes[keep]],
                           [path], [], attrs)


def summarise_boxes(bias, n_halo, reference, used, paths, cache_keys, attrs_first) -> dict:
    n_box = np.sum(np.isfinite(bias), axis=0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        mean = np.nanmean(bias, axis=0)
        std = np.nanstd(bias, axis=0, ddof=1)
        sem = std / np.sqrt(np.maximum(n_box, 1))
        p16, p84 = np.nanpercentile(bias, [16.0, 84.0], axis=0)

    sem[n_box < 2] = np.nan
    return {
        "threshold": reference,
        "bias_boxes": bias,
        "n_halo_boxes": n_halo,
        "bias_mean": mean,
        "bias_std": std,
        "bias_sem": sem,
        "bias_p16": p16,
        "bias_p84": p84,
        "n_box": n_box,
        "used_boxes": np.asarray(used, dtype=int),
        "paths": paths,
        "cache_keys": sorted(cache_keys),
        "attrs_first": attrs_first,
    }


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def fractional_metrics(model, data, mask) -> dict:
    residual = np.asarray(model)[mask] / np.asarray(data)[mask] - 1.0
    if residual.size == 0:
        return {
            "n_thresholds": 0,
            "mean_percent": None,
            "rms_percent": None,
            "max_abs_percent": None,
        }
    return {
        "n_thresholds": int(mask.sum()),
        "mean_percent": float(100.0 * np.mean(residual)),
        "rms_percent": float(100.0 * np.sqrt(np.mean(residual ** 2))),
        "max_abs_percent": float(100.0 * np.max(np.abs(residual))),
    }


def main(argv=None) -> int:
    from halocat.cosmology import get_cosmology

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gravity", default="LCDM")
    parser.add_argument("--redshift", type=float, default=0.25)
    parser.add_argument("--imodel", type=int, default=0)
    parser.add_argument("--iboxes", default="1-100")
    parser.add_argument(
        "--out-prefix",
        default="doc/figs/bcum_mass_extrapolation_imodel0_boxes1-100")
    parser.add_argument(
        "--bias-npz", default=None,
        help="per-realisation b(>M) measurement file instead of the caches")
    args = parser.parse_args(argv)

    requested_boxes = parse_int_list(args.iboxes)
    if args.bias_npz:
        measured = load_npz_bias_boxes(args.bias_npz, requested_boxes)
    else:
        measured = load_cached_bias_boxes(
            args.gravity, args.redshift, args.imodel, requested_boxes)

    registry = Registry()
    artifact = registry.load("b_cum", args.gravity, args.redshift)
    cosmology = get_cosmology(args.gravity, args.imodel)
    theta = np.asarray(
        [cosmology[key] for key in artifact.theta_keys], dtype=np.float64)

    mass_data = measured["threshold"]
    public_max = min(float(mass_data[-1]), MAX_EXTRAPOLATED_LOG10M)
    mass_dense = np.linspace(mass_data[0], public_max, 600)
    bias_dense = registry.predict_mass(
        "b_cum", args.gravity, args.redshift, theta, mass_dense)
    supported = mass_data <= MAX_EXTRAPOLATED_LOG10M + 1.0e-10
    bias_at_data = np.full_like(mass_data, np.nan, dtype=float)
    bias_at_data[supported] = registry.predict_mass(
        "b_cum", args.gravity, args.redshift, theta, mass_data[supported])
    cap = float(artifact.thresholds[-1])

    finite_data = np.isfinite(measured["bias_mean"])
    trained_data = finite_data & (mass_data <= cap + 1e-10)
    extrapolated_data = (
        finite_data & supported & (mass_data > cap + 1e-10)
    )
    if not np.any(finite_data):
        raise RuntimeError("all measured bias thresholds are non-finite")
    data_limit = float(mass_data[finite_data][-1])
    all_box_mask = (
        finite_data
        & (measured["n_box"] == measured["used_boxes"].size)
    )
    all_box_limit = (
        float(mass_data[all_box_mask][-1]) if np.any(all_box_mask) else None
    )

    residual_pct = np.full_like(mass_data, np.nan)
    residual_sem_pct = np.full_like(mass_data, np.nan)
    residual_pct[finite_data] = 100.0 * (
        bias_at_data[finite_data] / measured["bias_mean"][finite_data] - 1.0)
    residual_sem_pct[finite_data] = 100.0 * (
        bias_at_data[finite_data] * measured["bias_sem"][finite_data]
        / measured["bias_mean"][finite_data] ** 2)

    metrics = {
        "trained_range": fractional_metrics(
            bias_at_data, measured["bias_mean"], trained_data),
        "extrapolated_with_data": fractional_metrics(
            bias_at_data, measured["bias_mean"], extrapolated_data),
        "all_finite_data": fractional_metrics(
            bias_at_data, measured["bias_mean"], finite_data & supported),
    }

    use_house_style()
    fig = plt.figure(figsize=(6.0, 6.0))
    grid = fig.add_gridspec(
        2, 1, height_ratios=(3.0, 1.35), hspace=0.0)
    ax = fig.add_subplot(grid[0])
    axr = fig.add_subplot(grid[1], sharex=ax)
    ax.tick_params(labelbottom=False)

    colour = PALETTE[0]
    for axis in (ax, axr):
        axis.axvspan(cap, mass_data[-1], color="lightsteelblue",
                    alpha=0.22, zorder=0)
        axis.axvline(cap, color="0.15", lw=0.9, ls=":", zorder=1)
        axis.axvline(data_limit, color="0.45", lw=0.8,
                    ls=(0, (3, 2)), zorder=1)

    scatter_mask = finite_data & np.isfinite(measured["bias_p16"])
    ax.fill_between(
        mass_data[scatter_mask],
        measured["bias_p16"][scatter_mask],
        measured["bias_p84"][scatter_mask],
        color=colour, alpha=0.14, lw=0, zorder=2)
    ax.errorbar(
        mass_data[finite_data], measured["bias_mean"][finite_data],
        yerr=measured["bias_sem"][finite_data],
        fmt="o", ms=3.5, color=colour, mfc=colour, mec="k", mew=0.35,
        lw=0, elinewidth=0.8, capsize=0, zorder=5)

    inside = mass_dense <= cap + 1e-10
    outside = mass_dense >= cap - 1e-10
    ax.plot(mass_dense[inside], bias_dense[inside], color=colour,
            lw=1.8, zorder=4)
    ax.plot(mass_dense[outside], bias_dense[outside], color=colour,
            lw=1.5, ls="--", zorder=4)

    axr.axhspan(-2.0, 2.0, color="0.88", alpha=0.7, zorder=0)
    axr.axhline(0.0, color="k", lw=0.8, zorder=1)
    axr.errorbar(
        mass_data[finite_data], residual_pct[finite_data],
        yerr=residual_sem_pct[finite_data],
        fmt="o", ms=3.3, color=colour, mfc=colour, mec="k", mew=0.35,
        lw=0, elinewidth=0.8, capsize=0, zorder=5)

    residual_extent = np.nanmax(
        np.abs(residual_pct[finite_data])
        + np.nan_to_num(residual_sem_pct[finite_data], nan=0.0))
    residual_limit = max(5.0, 2.0 * np.ceil(0.6 * residual_extent))
    axr.set_ylim(-residual_limit, residual_limit)
    axr.grid(True, ls=":", alpha=0.35)

    y_max = 1.06 * max(float(np.nanmax(bias_dense)),
                       float(np.nanmax(measured["bias_p84"])))
    y_min = 0.94 * min(float(np.nanmin(bias_dense)),
                       float(np.nanmin(measured["bias_p16"])))
    ax.set_ylim(y_min, y_max)
    ax.set_xlim(float(mass_data[0]), float(mass_data[-1]))
    ax.set_ylabel(r"$b_{\rm eff}(>M)$")
    axr.set_ylabel(
        r"$100\,[b_{\rm emu}/b_{\rm data}-1]$ [\%]",
        fontsize=11.5)
    axr.set_xlabel(r"$>\log_{10}(M/[M_\odot/h])$")

    ax.text(
        0.025, 0.955,
        rf"{args.gravity}, $z={args.redshift:g}$, imodel={args.imodel}; "
        rf"{measured['used_boxes'].size} boxes",
        transform=ax.transAxes, ha="left", va="top", fontsize=10.5)
    all_box_text = (
        rf"$N_{{\rm box}}={measured['used_boxes'].size}$ through "
        rf"{all_box_limit:.2f}; "
        if all_box_limit is not None else "no threshold has every box finite; "
    )
    ax.text(
        0.025, 0.895,
        all_box_text
        + rf"$N_{{\rm box}}={measured['n_box'][np.flatnonzero(finite_data)[-1]]}$ "
          rf"at {data_limit:.2f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=8.2,
        color="0.35")
    ax.text(
        cap + 0.035, 0.72 * y_max, "guarded continuation",
        color="0.35", fontsize=8.5, ha="left")
    if data_limit < mass_data[-1] - 0.1:
        ax.text(
            data_limit + 0.025, y_min + 0.07 * (y_max - y_min),
            "no finite\nmeasurements", color="0.42", fontsize=8,
            ha="left", va="bottom")
    axr.text(
        cap - 0.025, 0.92 * residual_limit, "training cap",
        color="0.3", fontsize=8, ha="right", va="top")
    axr.text(
        data_limit - 0.02, -0.90 * residual_limit, "data limit",
        color="0.42", fontsize=8, ha="right", va="bottom")

    legend_handles = [
        Line2D([], [], marker="o", ls="none", ms=4.0, mfc=colour,
               mec="k", mew=0.35,
               label=r"finite-box mean $\pm$ SEM"),
        Patch(facecolor=colour, edgecolor="none", alpha=0.14,
              label=r"box scatter (16--84\%)"),
        Line2D([], [], color=colour, lw=1.8,
               label=r"emulator ($\log_{10}M\leq14$)"),
        Line2D([], [], color=colour, lw=1.5, ls="--",
               label="guarded empirical tail"),
    ]
    ax.legend(handles=legend_handles, loc="upper left",
              bbox_to_anchor=(0.0, 0.79))

    output_prefix = Path(args.out_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = output_prefix.with_suffix(".pdf")
    png_path = output_prefix.with_suffix(".png")
    data_path = output_prefix.with_name(output_prefix.name + "_data.npz")
    meta_path = output_prefix.with_name(output_prefix.name + "_meta.json")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.028)
    fig.savefig(png_path, dpi=180, bbox_inches="tight", pad_inches=0.028)
    plt.close(fig)

    np.savez_compressed(
        data_path,
        threshold=mass_data,
        bias_boxes=measured["bias_boxes"],
        n_halo_boxes=measured["n_halo_boxes"],
        bias_mean=measured["bias_mean"],
        bias_std=measured["bias_std"],
        bias_sem=measured["bias_sem"],
        bias_p16=measured["bias_p16"],
        bias_p84=measured["bias_p84"],
        n_box=measured["n_box"],
        used_boxes=measured["used_boxes"],
        theta=theta,
        theta_keys=np.asarray(artifact.theta_keys),
        emulator_mass_dense=mass_dense,
        emulator_bias_dense=bias_dense,
        emulator_bias_at_data=bias_at_data,
        residual_percent=residual_pct,
        residual_sem_percent=residual_sem_pct,
        training_cap_log10M=cap,
        public_max_log10M=MAX_EXTRAPOLATED_LOG10M,
        public_support_mask=supported,
        finite_data_mask=finite_data,
    )

    meta = {
        "gravity": args.gravity,
        "redshift": float(args.redshift),
        "imodel": int(args.imodel),
        "requested_boxes": requested_boxes,
        "used_boxes": measured["used_boxes"],
        "n_used_boxes": int(measured["used_boxes"].size),
        "input_policy": (
            f"per-realisation curves from the measurement file {args.bias_npz}"
            if args.bias_npz else
            "read pre-existing bias.hdf5 only; never derive missing caches"),
        "bias_cache_keys": measured["cache_keys"],
        "first_cache_attrs": measured["attrs_first"],
        "mass_grid_log10M": [float(mass_data[0]), float(mass_data[-1])],
        "training_cap_log10M": cap,
        "highest_mass_all_boxes_finite_log10M": all_box_limit,
        "highest_mass_any_box_finite_log10M": data_limit,
        "n_box_at_data_limit": int(
            measured["n_box"][np.flatnonzero(finite_data)[-1]]),
        "emulator_route": (
            "Registry.predict_mass: trained emulator within support; "
            "guarded empirical cumulative-bias continuation in the Tinker "
            "(2010) differential-bias basis above support"),
        "public_max_log10M": MAX_EXTRAPOLATED_LOG10M,
        "residual_definition": "100 * (emulator / data_mean - 1)",
        "data_errorbars": "SEM across finite boxes at each threshold",
        "data_band": "16th-84th percentile across finite boxes",
        "metrics": metrics,
        "outputs": {
            "pdf": str(pdf_path),
            "png": str(png_path),
            "data": str(data_path),
        },
    }
    with open(meta_path, "w") as handle:
        json.dump(jsonable(meta), handle, indent=2)
        handle.write("\n")

    print(f"[data] used {measured['used_boxes'].size}/"
          f"{len(requested_boxes)} cached boxes")
    all_box_summary = (
        f"all boxes finite through {all_box_limit:.2f}; "
        if all_box_limit is not None else "no all-box-finite threshold; "
    )
    print(f"[data] mass grid {mass_data[0]:.2f}..{mass_data[-1]:.2f}; "
          f"{all_box_summary}"
          f"last finite threshold {data_limit:.2f} "
          f"({meta['n_box_at_data_limit']} boxes)")
    for name, values in metrics.items():
        if values["n_thresholds"]:
            print(f"[metric] {name}: mean={values['mean_percent']:+.3f}% "
                  f"rms={values['rms_percent']:.3f}% "
                  f"max={values['max_abs_percent']:.3f}%")
        else:
            print(f"[metric] {name}: no finite supported thresholds")
    print(f"[plot] wrote {pdf_path}")
    print(f"[plot] wrote {png_path}")
    print(f"[data] wrote {data_path}")
    print(f"[meta] wrote {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
