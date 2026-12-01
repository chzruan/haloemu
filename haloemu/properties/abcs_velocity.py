"""ABCS pairwise velocity moments: eight phase-matched response emulators.

One trained property per moment over the merged velocity_moments.hdf5
files, columns flattened (mass-bin pair, r):

* ratio + log family (sign-definite): c20, c02, c40, c04, c22 — columns
  must be finite, strictly positive, and have pairs in EVERY realization;
* additive + arcsinh family (zero-crossing): m10, c12, c30 — m10 joins
  the additive family because it approaches zero at large r, where a
  ratio is unstable (c12/c30 are the note's zero-crossing cases).

The provisional noise model scales each column by 1/sqrt(pair count) —
an upper bound recalibrated on the matched-phase c001-c004 scatter at
anchor time.
"""

from __future__ import annotations

import h5py
import numpy as np

from haloemu.properties.base import TrainedProperty
from haloemu.properties.abcs_response import (
    REDSHIFT, SUITE_TAG, build_response_artifact, fiducial_simulation,
    grid_simulations, in_sample_response_metrics, response_bundle)
from haloemu.suites.abcs_grids import vel_pair_indices, vel_r_edges

#: moment -> (response mode, target transform, PCA components)
VEL_MOMENT_CONFIG = {
    "m10": ("additive", "arcsinh", 16),
    "c20": ("ratio", "log", 16),
    "c02": ("ratio", "log", 16),
    "c12": ("additive", "arcsinh", 16),
    "c30": ("additive", "arcsinh", 16),
    "c40": ("ratio", "log", 16),
    "c04": ("ratio", "log", 16),
    "c22": ("ratio", "log", 16),
}


def read_velocity_moment(simulation, moment: str):
    """Flat (pair, r) matrices for one moment plus the pair counts."""
    path = simulation.measurement_dir() / "velocity_moments.hdf5"
    pairs = vel_pair_indices()
    with h5py.File(path, "r") as h5:
        r_edges = h5["r_edges"][:]
        if not np.allclose(r_edges, vel_r_edges(), rtol=0, atol=1e-9):
            raise RuntimeError(f"{path} is not on the campaign r grid")
        values = np.empty((len(pairs), r_edges.size - 1))
        npairs = np.empty_like(values)
        for p, (i, j) in enumerate(pairs):
            group = h5[f"M{i}_M{j}"]
            values[p] = group[moment][:]
            npairs[p] = group["npairs"][:]
    return {"values": values, "npairs": npairs, "r_edges": r_edges}


def load_vel_response_data(sims, moment: str):
    mode, _, _ = VEL_MOMENT_CONFIG[moment]
    fid = read_velocity_moment(fiducial_simulation(), moment)
    rows = [read_velocity_moment(sim, moment) for sim in sims]
    values = np.stack([row["values"] for row in rows] + [fid["values"]])
    npairs = np.stack([row["npairs"] for row in rows] + [fid["npairs"]])
    r_edges = fid["r_edges"]
    r_centres = 0.5 * (r_edges[:-1] + r_edges[1:])
    pairs = np.array(vel_pair_indices())

    keep2d = np.isfinite(values).all(axis=0) & (npairs > 0).all(axis=0)
    if mode == "ratio":
        keep2d &= (values > 0).all(axis=0)
    if not keep2d.any():
        raise RuntimeError(f"vel_{moment} column mask removed every column")

    pair_idx, r_idx = np.nonzero(keep2d)
    S = values[:-1][:, pair_idx, r_idx]
    s0 = values[-1][pair_idx, r_idx]
    inv_np = 1.0 / npairs[:, pair_idx, r_idx]

    # per-column sampling scale ~ |value| / sqrt(pairs), combined for the
    # response (provisional upper bound)
    if mode == "ratio":
        yerr = np.abs(S / s0[None, :]) * np.sqrt(inv_np[:-1]
                                                 + inv_np[-1][None, :])
    else:
        yerr = np.sqrt(S ** 2 * inv_np[:-1]
                       + s0[None, :] ** 2 * inv_np[-1][None, :])
        scale = np.median(np.abs(s0)[np.abs(s0) > 0]) if np.any(s0) else 1.0
        yerr = np.maximum(yerr, 1e-6 * scale)

    return {
        "S": S, "s0": s0, "yerr": yerr, "coord": r_centres[r_idx],
        "col_meta": {"col_pair": pairs[pair_idx],
                     "col_r": r_centres[r_idx]},
        "meta": {
            "moment": moment, "response_family": mode,
            "kept_columns": int(pair_idx.size),
            "n_pairs_present": int(np.unique(pair_idx).size),
            "yerr_model": "pair-count sampling scale (provisional upper "
                          "bound; matched-phase recalibration at anchor "
                          "time)",
        },
    }


class _ABCSVelBase(TrainedProperty):
    coord_name = "r"
    train_depends = ()
    moment = ""

    def assemble(self, imodels, iboxes, **kw):
        del iboxes
        sims = grid_simulations(imodels)
        data = load_vel_response_data(sims, self.moment)
        mode, _, _ = VEL_MOMENT_CONFIG[self.moment]
        bundle = response_bundle(
            sims=sims, S=data["S"], s0=data["s0"], coord=data["coord"],
            mode=mode, yerr=data["yerr"], col_meta=data["col_meta"],
            meta={**data["meta"], "gravity": self.gravity,
                  "redshift": self.redshift, "property": self.name},
        )
        bundle.meta["col_meta"] = {k: v.tolist()
                                   for k, v in data["col_meta"].items()}
        return bundle

    def build(self, bundle, **hyper):
        mode, transform, n_components = VEL_MOMENT_CONFIG[self.moment]
        col_meta = {k: np.asarray(v)
                    for k, v in bundle.meta.get("col_meta", {}).items()}
        return build_response_artifact(
            bundle, mode=mode, transform=transform,
            n_components=int(hyper.pop("n_components", n_components)),
            coord_name=self.coord_name, col_meta=col_meta, **hyper)

    def validate(self, artifact, bundle) -> dict:
        return in_sample_response_metrics(artifact, bundle)


def _make_property(moment: str):
    mode, transform, _ = VEL_MOMENT_CONFIG[moment]
    cls = type(
        f"ABCSVel{moment.capitalize()}Property",
        (_ABCSVelBase,),
        {
            "name": f"abcs_vel_{moment}",
            "moment": moment,
            "representation": f"response-{transform}-pca",
            "__doc__": (f"ABCS {moment} response emulator "
                        f"({mode} mode, {transform} transform)."),
        },
    )
    return cls


ABCSVelM10Property = _make_property("m10")
ABCSVelC20Property = _make_property("c20")
ABCSVelC02Property = _make_property("c02")
ABCSVelC12Property = _make_property("c12")
ABCSVelC30Property = _make_property("c30")
ABCSVelC40Property = _make_property("c40")
ABCSVelC04Property = _make_property("c04")
ABCSVelC22Property = _make_property("c22")
