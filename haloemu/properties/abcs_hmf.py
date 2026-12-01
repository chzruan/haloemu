"""ABCS halo mass function: ratio response of n(>M) to the c000 phase twin.

Columns are the cumulative n(>M) on 0.05-dex left edges from log10 M = 11.5
up to wherever every kept cosmology still has >= MIN_CUMULATIVE_COUNT
haloes.  Targets R = n(theta)/n(c000) are smooth, near 1, and free of the
shared-phase fluctuation; the provisional noise model is the independent-
Poisson ratio error (an upper bound — the matched phases correlate the
counts; the c001-c004 matched-phase scatter recalibrates it at anchor
time, recorded in ``meta['yerr_model']``).
"""

from __future__ import annotations

import h5py
import numpy as np

from haloemu.properties.base import TrainedProperty
from haloemu.properties.abcs_response import (
    REDSHIFT, SUITE_TAG, build_response_artifact, fiducial_simulation,
    grid_simulations, in_sample_response_metrics, response_bundle)
from haloemu.suites.abcs_grids import hmf_edges

LOG10M_FLOOR = 11.5
MIN_CUMULATIVE_COUNT = 10
N_COMPONENTS = 4


def read_hmf(simulation):
    """(left edges, cumulative counts N(>M), volume) from hmf.hdf5."""
    path = simulation.measurement_dir() / "hmf.hdf5"
    with h5py.File(path, "r") as h5:
        edges = h5["log10M_bin_edges"][:]
        left = h5["log10M_bin_left"][:]
        n_gt = h5["n_gt_M"][:]
        volume = float(h5.attrs["volume"])
    if not np.allclose(edges, hmf_edges(), rtol=0, atol=1e-9):
        raise RuntimeError(f"{path} is not on the campaign hmf grid")
    return left, n_gt, volume


def load_hmf_response_data(sims):
    """Stack n(>M) for the grid + fiducial and build the column mask."""
    fid = fiducial_simulation()
    left, n0, vol0 = read_hmf(fid)
    rows, counts = [], []
    for sim in sims:
        _, n_gt, volume = read_hmf(sim)
        rows.append(n_gt)
        counts.append(n_gt * volume)
    S = np.vstack(rows)
    cum_counts = np.vstack(counts + [n0 * vol0])
    keep = (left >= LOG10M_FLOOR - 1e-9) \
        & (cum_counts.min(axis=0) >= MIN_CUMULATIVE_COUNT)
    if not keep.any():
        raise RuntimeError("hmf column mask removed every threshold")
    # independent-Poisson ratio error (provisional upper bound)
    with np.errstate(divide="ignore"):
        inv = 1.0 / cum_counts[:, keep]
    ratio = S[:, keep] / n0[None, keep]
    yerr = np.abs(ratio) * np.sqrt(inv[:-1] + inv[-1][None, :])
    return {
        "coord": left[keep], "S": S[:, keep], "s0": n0[keep], "yerr": yerr,
        "meta": {
            "kept_thresholds": int(keep.sum()),
            "log10M_floor": LOG10M_FLOOR,
            "min_cumulative_count": MIN_CUMULATIVE_COUNT,
            "yerr_model": "independent-Poisson ratio (provisional upper "
                          "bound; matched-phase recalibration at anchor "
                          "time)",
        },
    }


class ABCSHMFProperty(TrainedProperty):
    """Trained plugin: ``abcs_hmf`` under the ABCS suite tag."""

    name = "abcs_hmf"
    coord_name = "log10M"
    representation = "response-log-pca"
    train_depends = ()

    def assemble(self, imodels, iboxes, **kw):
        del iboxes                       # one phase per cosmology
        sims = grid_simulations(imodels)
        data = load_hmf_response_data(sims)
        return response_bundle(
            sims=sims, S=data["S"], s0=data["s0"], coord=data["coord"],
            mode="ratio", yerr=data["yerr"],
            meta={**data["meta"], "gravity": self.gravity,
                  "redshift": self.redshift, "property": self.name},
        )

    def build(self, bundle, **hyper):
        return build_response_artifact(
            bundle, mode="ratio", transform="log",
            n_components=int(hyper.pop("n_components", N_COMPONENTS)),
            coord_name=self.coord_name, **hyper)

    def validate(self, artifact, bundle) -> dict:
        return in_sample_response_metrics(artifact, bundle)


def _plugin(gravity: str = SUITE_TAG, redshift: float = REDSHIFT):
    return ABCSHMFProperty(gravity, redshift)
