#!/usr/bin/env python3
"""Validate high-mass b(>M) extrapolation for representative training models.

The default comparison uses LCDM imodels 1, 33, and 70 with boxes 1--5.
Only pre-existing bias.hdf5 caches are read. Each column shows the box mean,
box scatter, deployed emulator, guarded empirical tail above log10M=14, and
the percent residual wherever measurements remain finite within public mass
support.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from haloemu.core.util import parse_int_list  # noqa: E402
from haloemu.registry import Registry  # noqa: E402

from haloemu.properties.bias_cumulative.plot_mass_extrapolation_validation import (  # noqa: E402
    PALETTE,
    MAX_EXTRAPOLATED_LOG10M,
    fractional_metrics,
    jsonable,
    load_cached_bias_boxes,
    use_house_style,
)


def main(argv=None) -> int:
    from halocat.cosmology import get_cosmology

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gravity", default="LCDM")
    parser.add_argument("--redshift", type=float, default=0.25)
    parser.add_argument("--imodels", default="1,33,70")
    parser.add_argument("--iboxes", default="1-5")
    parser.add_argument(
        "--out-prefix",
        default="doc/figs/bcum_mass_extrapolation_training_imodel1_33_70")
    args = parser.parse_args(argv)

    imodels = parse_int_list(args.imodels)
    iboxes = parse_int_list(args.iboxes)
    if len(imodels) != 3:
        raise ValueError("this three-column diagnostic requires 3 imodels")

    registry = Registry()
    artifact = registry.load("b_cum", args.gravity, args.redshift)
    cap = float(artifact.thresholds[-1])

    records = []
    reference_mass = None
    for imodel in imodels:
        measured = load_cached_bias_boxes(
            args.gravity, args.redshift, imodel, iboxes)
        mass = measured["threshold"]
        if reference_mass is None:
            reference_mass = mass
        elif (mass.shape != reference_mass.shape
              or not np.allclose(mass, reference_mass, atol=1e-10,
                                 rtol=0.0)):
            raise ValueError(f"imodel={imodel} uses a different mass grid")

        cosmology = get_cosmology(args.gravity, imodel)
        theta = np.asarray(
            [cosmology[key] for key in artifact.theta_keys],
            dtype=np.float64)
        supported = mass <= MAX_EXTRAPOLATED_LOG10M + 1.0e-10
        prediction = np.full_like(mass, np.nan, dtype=float)
        prediction[supported] = registry.predict_mass(
            "b_cum", args.gravity, args.redshift, theta, mass[supported])
        finite = np.isfinite(measured["bias_mean"])
        comparison = finite & supported
        trained = finite & (mass <= cap + 1e-10)
        extrapolated = comparison & (mass > cap + 1e-10)
        residual = np.full_like(mass, np.nan)
        residual_sem = np.full_like(mass, np.nan)
        residual[comparison] = 100.0 * (
            prediction[comparison] / measured["bias_mean"][comparison] - 1.0)
        residual_sem[comparison] = 100.0 * (
            prediction[comparison] * measured["bias_sem"][comparison]
            / measured["bias_mean"][comparison] ** 2)
        records.append({
            "imodel": int(imodel),
            "measured": measured,
            "theta": theta,
            "prediction": prediction,
            "finite": finite,
            "comparison": comparison,
            "residual": residual,
            "residual_sem": residual_sem,
            "data_limit": float(mass[finite][-1]),
            "metrics": {
                "trained_range": fractional_metrics(
                    prediction, measured["bias_mean"], trained),
                "extrapolated_with_data": fractional_metrics(
                    prediction, measured["bias_mean"], extrapolated),
                "all_finite_data": fractional_metrics(
                    prediction, measured["bias_mean"], comparison),
            },
        })

    mass = reference_mass
    mass_dense = np.linspace(
        mass[0], min(float(mass[-1]), MAX_EXTRAPOLATED_LOG10M), 600
    )
    for record in records:
        record["prediction_dense"] = registry.predict_mass(
            "b_cum", args.gravity, args.redshift,
            record["theta"], mass_dense)

    use_house_style()
    mpl.rcParams.update({
        "font.size": 10.8,
        "axes.labelsize": 13,
        "legend.fontsize": 9.0,
    })
    fig = plt.figure(figsize=(11.4, 5.5))
    grid = fig.add_gridspec(
        2, 3, height_ratios=(3.0, 1.35), hspace=0.0, wspace=0.10)
    axes = []
    residual_axes = []
    for column in range(3):
        share_main = axes[0] if axes else None
        share_residual = residual_axes[0] if residual_axes else None
        ax = fig.add_subplot(grid[0, column], sharex=share_main,
                             sharey=share_main)
        axr = fig.add_subplot(grid[1, column], sharex=ax,
                              sharey=share_residual)
        ax.tick_params(labelbottom=False)
        if column:
            ax.tick_params(labelleft=False)
            axr.tick_params(labelleft=False)
        axes.append(ax)
        residual_axes.append(axr)

    y_max = max(
        np.nanmax(record["prediction_dense"]) for record in records)
    y_max = max(
        y_max,
        max(np.nanmax(record["measured"]["bias_p84"])
            for record in records))
    y_min = min(
        np.nanmin(record["prediction_dense"]) for record in records)
    y_min = min(
        y_min,
        min(np.nanmin(record["measured"]["bias_p16"])
            for record in records))
    y_min *= 0.94
    y_max *= 1.06

    residual_extent = max(
        np.nanmax(
            np.abs(record["residual"][record["comparison"]])
            + np.nan_to_num(
                record["residual_sem"][record["comparison"]], nan=0.0))
        for record in records)
    residual_limit = max(6.0, 2.0 * np.ceil(residual_extent / 2.0))

    for column, (record, ax, axr) in enumerate(
            zip(records, axes, residual_axes)):
        colour = PALETTE[column]
        measured = record["measured"]
        finite = record["finite"]
        comparison = record["comparison"]
        data_limit = record["data_limit"]

        for axis in (ax, axr):
            axis.axvspan(cap, mass[-1], color="lightsteelblue",
                        alpha=0.22, zorder=0)
            axis.axvline(cap, color="0.15", lw=0.9, ls=":", zorder=1)
            axis.axvline(data_limit, color="0.45", lw=0.8,
                        ls=(0, (3, 2)), zorder=1)

        ax.fill_between(
            mass[finite],
            measured["bias_p16"][finite],
            measured["bias_p84"][finite],
            color=colour, alpha=0.14, lw=0, zorder=2)
        ax.errorbar(
            mass[finite], measured["bias_mean"][finite],
            yerr=measured["bias_sem"][finite],
            fmt="o", ms=3.2, color=colour, mfc=colour, mec="k", mew=0.32,
            lw=0, elinewidth=0.75, capsize=0, zorder=5)

        inside = mass_dense <= cap + 1e-10
        outside = mass_dense >= cap - 1e-10
        ax.plot(mass_dense[inside],
                record["prediction_dense"][inside],
                color=colour, lw=1.7, zorder=4)
        ax.plot(mass_dense[outside],
                record["prediction_dense"][outside],
                color=colour, lw=1.4, ls="--", zorder=4)

        axr.axhspan(-2.0, 2.0, color="0.88", alpha=0.7, zorder=0)
        axr.axhline(0.0, color="k", lw=0.8, zorder=1)
        axr.errorbar(
            mass[comparison], record["residual"][comparison],
            yerr=record["residual_sem"][comparison],
            fmt="o", ms=3.0, color=colour, mfc=colour, mec="k", mew=0.32,
            lw=0, elinewidth=0.75, capsize=0, zorder=5)
        axr.grid(True, ls=":", alpha=0.35)

        ax.set_xlim(float(mass[0]), float(mass[-1]))
        ax.set_ylim(y_min, y_max)
        axr.set_ylim(-residual_limit, residual_limit)
        ax.text(
            0.035, 0.955,
            rf"imodel={record['imodel']}; "
            rf"$N_{{\rm box}}={measured['used_boxes'].size}$",
            transform=ax.transAxes, ha="left", va="top", fontsize=10.2)
        ax.text(
            0.035, 0.885,
            rf"data through $\log_{{10}}M={data_limit:.2f}$",
            transform=ax.transAxes, ha="left", va="top",
            fontsize=8.2, color="0.35")
        rms = record["metrics"]["extrapolated_with_data"]["rms_percent"]
        maximum = record["metrics"]["extrapolated_with_data"][
            "max_abs_percent"]
        metric_text = (
            rf"extrap.: RMS {rms:.2f}\%, max {maximum:.2f}\%"
            if rms is not None else "no finite extrapolation data"
        )
        axr.text(
            0.035, 0.92, metric_text,
            transform=axr.transAxes, ha="left", va="top",
            fontsize=8.0, color="0.28")

    axes[0].set_ylabel(r"$b_{\rm eff}(>M)$")
    residual_axes[0].set_ylabel(
        r"$100\,[b_{\rm emu}/b_{\rm data}-1]$ [\%]",
        fontsize=11.2)
    fig.supxlabel(r"$>\log_{10}(M/[M_\odot/h])$", y=0.005, fontsize=14)

    legend = [
        Line2D([], [], marker="o", ls="none", ms=4.0, mfc="0.45",
               mec="k", mew=0.32, label=r"box mean $\pm$ SEM"),
        Patch(facecolor="0.45", edgecolor="none", alpha=0.14,
              label=r"box scatter (16--84\%)"),
        Line2D([], [], color="0.25", lw=1.7,
               label=r"emulator ($\log_{10}M\leq14$)"),
        Line2D([], [], color="0.25", lw=1.4, ls="--",
               label="guarded empirical tail"),
    ]
    fig.legend(handles=legend, loc="upper center",
               bbox_to_anchor=(0.5, 1.015), ncol=4,
               columnspacing=1.7, handlelength=2.2)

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
        imodels=np.asarray(imodels, dtype=int),
        threshold=mass,
        used_boxes=np.stack(
            [record["measured"]["used_boxes"] for record in records]),
        bias_boxes=np.stack(
            [record["measured"]["bias_boxes"] for record in records]),
        n_halo_boxes=np.stack(
            [record["measured"]["n_halo_boxes"] for record in records]),
        bias_mean=np.stack(
            [record["measured"]["bias_mean"] for record in records]),
        bias_std=np.stack(
            [record["measured"]["bias_std"] for record in records]),
        bias_sem=np.stack(
            [record["measured"]["bias_sem"] for record in records]),
        bias_p16=np.stack(
            [record["measured"]["bias_p16"] for record in records]),
        bias_p84=np.stack(
            [record["measured"]["bias_p84"] for record in records]),
        n_box=np.stack(
            [record["measured"]["n_box"] for record in records]),
        theta=np.stack([record["theta"] for record in records]),
        theta_keys=np.asarray(artifact.theta_keys),
        emulator_mass_dense=mass_dense,
        emulator_bias_dense=np.stack(
            [record["prediction_dense"] for record in records]),
        emulator_bias_at_data=np.stack(
            [record["prediction"] for record in records]),
        residual_percent=np.stack(
            [record["residual"] for record in records]),
        residual_sem_percent=np.stack(
            [record["residual_sem"] for record in records]),
        training_cap_log10M=cap,
        public_max_log10M=MAX_EXTRAPOLATED_LOG10M,
    )

    model_meta = []
    for record in records:
        measured = record["measured"]
        model_meta.append({
            "imodel": record["imodel"],
            "theta": dict(zip(artifact.theta_keys, record["theta"])),
            "used_boxes": measured["used_boxes"],
            "bias_cache_keys": measured["cache_keys"],
            "data_limit_log10M": record["data_limit"],
            "n_box_at_data_limit": int(
                measured["n_box"][np.flatnonzero(record["finite"])[-1]]),
            "metrics": record["metrics"],
        })
    meta = {
        "gravity": args.gravity,
        "redshift": float(args.redshift),
        "imodels": imodels,
        "requested_boxes": iboxes,
        "input_policy": (
            "read pre-existing bias.hdf5 only; never derive missing caches"),
        "mass_grid_log10M": [float(mass[0]), float(mass[-1])],
        "training_cap_log10M": cap,
        "emulator_route": (
            "Registry.predict_mass: trained emulator within support; "
            "guarded empirical cumulative-bias continuation in the Tinker "
            "(2010) differential-bias basis above support"),
        "public_max_log10M": MAX_EXTRAPOLATED_LOG10M,
        "residual_definition": "100 * (emulator / data_mean - 1)",
        "data_errorbars": "SEM across finite boxes at each threshold",
        "data_band": "16th-84th percentile across finite boxes",
        "models": model_meta,
        "outputs": {
            "pdf": str(pdf_path),
            "png": str(png_path),
            "data": str(data_path),
        },
    }
    with open(meta_path, "w") as handle:
        json.dump(jsonable(meta), handle, indent=2)
        handle.write("\n")

    for record in records:
        metric = record["metrics"]["extrapolated_with_data"]
        if metric["n_thresholds"]:
            print(f"[imodel={record['imodel']}] "
                  f"data_limit={record['data_limit']:.2f}; "
                  f"extrap mean={metric['mean_percent']:+.3f}% "
                  f"rms={metric['rms_percent']:.3f}% "
                  f"max={metric['max_abs_percent']:.3f}%")
        else:
            print(f"[imodel={record['imodel']}] "
                  "no finite supported extrapolation data")
    print(f"[plot] wrote {pdf_path}")
    print(f"[plot] wrote {png_path}")
    print(f"[data] wrote {data_path}")
    print(f"[meta] wrote {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
