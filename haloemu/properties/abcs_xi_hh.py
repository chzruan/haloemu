"""ABCS mass-binned xi_hh: phase-matched response emulators + exact rebin.

Two trained properties over the same measurement files:

* ``abcs_xi_hh``     — ratio response R = xi(theta)/xi(c000) on columns
  with r <= RATIO_R_MAX where xi is measured and positive in EVERY
  realization of the assembly set (the positivity mask, not the nominal
  window, decides the actual split);
* ``abcs_xi_hh_bao`` — additive response D = xi(theta) - xi(c000) on
  columns with r in [BAO_R_MIN, 200] (the correlation function crosses
  zero near ~130 Mpc/h, where a ratio is unstable).  The deliberate
  overlap window [BAO_R_MIN, RATIO_R_MAX] is a served-prediction
  consistency check between the two routes.

Columns are flattened (mass-bin pair, r) with ``col_pair`` / ``col_r``
labels stored on the artifact.  The provisional noise model is the
independent pair-count (Poisson) error propagated to the response — an
upper bound recalibrated on the matched-phase c001-c004 scatter at anchor
time.

:func:`rebin_xi_exact` is the exact-rebinning contract: coarse xi over
child bins is the analytic-RR-weighted mean with NaN children entering as
xi = -1 (they mean DD = 0), and every emulator edge must lie on the
measurement grid.
"""

from __future__ import annotations

import h5py
import numpy as np

from haloemu.properties.base import TrainedProperty
from haloemu.properties.abcs_response import (
    REDSHIFT, SUITE_TAG, build_response_artifact, fiducial_simulation,
    grid_simulations, in_sample_response_metrics, response_bundle)
from haloemu.suites.abcs_grids import (XIHH_MASS_EDGES, assert_nested,
                                       xihh_mass_bins, xihh_r_edges)

RATIO_R_MAX = 100.0
BAO_R_MIN = 80.0
RATIO_COMPONENTS = 16
BAO_COMPONENTS = 12


# ------------------------------------------------------------------ reading
def pair_keys():
    nbins = len(xihh_mass_bins())
    return [(i, j) for i in range(nbins) for j in range(i, nbins)]


def read_xi_hh(simulation):
    """Flat (pair, r) matrices from one xi_hh.hdf5: xi and pair counts."""
    path = simulation.measurement_dir() / "xi_hh.hdf5"
    pairs = pair_keys()
    with h5py.File(path, "r") as h5:
        r_edges = h5["r_edges"][:]
        if not np.allclose(r_edges, xihh_r_edges(), rtol=0, atol=1e-9):
            raise RuntimeError(f"{path} is not on the campaign r grid")
        xi = np.empty((len(pairs), r_edges.size - 1))
        n1 = np.empty(len(pairs))
        n2 = np.empty(len(pairs))
        for p, (i, j) in enumerate(pairs):
            group = h5[f"M{i}_M{j}"]
            xi[p] = group["xi"][:]
            n1[p] = float(group.attrs["n1"])
            n2[p] = float(group.attrs["n2"])
        box_size = float(h5.attrs["box_size"])
    return {"xi": xi, "n1": n1, "n2": n2, "r_edges": r_edges,
            "box_size": box_size}


def poisson_xi_sigma(xi, n1, n2, r_edges, box_size):
    """Independent pair-count error per (pair, r) column: (1+xi)/sqrt(DD)
    with the expected DD from the analytic shell volume."""
    shell = (4.0 / 3.0) * np.pi * np.diff(np.asarray(r_edges, float) ** 3)
    volume = float(box_size) ** 3
    expected_rr = np.outer(n1 * n2, shell / volume)     # cross counts
    auto = n1 == n2                                     # auto pairs: N(N-1)/2
    expected_rr[auto] = np.outer(n1[auto] * (n1[auto] - 1) / 2.0,
                                 2.0 * shell / volume)
    dd = expected_rr * np.clip(1.0 + xi, 1e-12, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (1.0 + xi) / np.sqrt(dd)


# -------------------------------------------------------------- exact rebin
def rebin_xi_exact(xi, r_edges, coarse_edges):
    """Exact coarse-binning of xi measured on ``r_edges``.

    xi may be (..., K).  Coarse xi = sum_i RR_i (1 + xi_i) / sum_i RR_i - 1
    with analytic RR_i ~ (r_hi^3 - r_lo^3); NaN children (DD = 0) enter as
    xi_i = -1, never skipped.  ``coarse_edges`` must nest in ``r_edges``.
    """
    r_edges = np.asarray(r_edges, dtype=float)
    coarse_edges = np.asarray(coarse_edges, dtype=float)
    assert_nested(coarse_edges, r_edges)
    xi = np.asarray(xi, dtype=float)
    weights = np.diff(r_edges ** 3)
    one_plus = np.where(np.isnan(xi), 0.0, 1.0 + xi)
    out = np.empty(xi.shape[:-1] + (coarse_edges.size - 1,))
    for k in range(coarse_edges.size - 1):
        lo = int(np.argmin(np.abs(r_edges - coarse_edges[k])))
        hi = int(np.argmin(np.abs(r_edges - coarse_edges[k + 1])))
        w = weights[lo:hi]
        out[..., k] = (one_plus[..., lo:hi] @ w) / w.sum() - 1.0
    return out


# ----------------------------------------------------------------- assembly
def load_xi_response_data(sims, *, window: str):
    """Stack xi for grid + fiducial; build the column mask for one route.

    ``window`` is ``"ratio"`` (r <= RATIO_R_MAX, xi > 0 everywhere) or
    ``"bao"`` (BAO_R_MIN <= r <= max, finite everywhere).
    """
    fid_data = read_xi_hh(fiducial_simulation())
    rows = [read_xi_hh(sim) for sim in sims]
    xi_all = np.stack([row["xi"] for row in rows] + [fid_data["xi"]])
    r_edges = fid_data["r_edges"]
    r_centres = 0.5 * (r_edges[:-1] + r_edges[1:])
    pairs = np.array(pair_keys())

    finite_everywhere = np.isfinite(xi_all).all(axis=0)
    if window == "ratio":
        keep2d = (finite_everywhere & (xi_all > 0).all(axis=0)
                  & (r_centres[None, :] <= RATIO_R_MAX))
    elif window == "bao":
        keep2d = finite_everywhere & (r_centres[None, :] >= BAO_R_MIN)
    else:
        raise ValueError(window)
    if not keep2d.any():
        raise RuntimeError(f"xi_hh {window} mask removed every column")

    pair_idx, r_idx = np.nonzero(keep2d)
    S = xi_all[:-1][:, pair_idx, r_idx]
    s0 = xi_all[-1][pair_idx, r_idx]

    sigma = np.stack([
        poisson_xi_sigma(row["xi"], row["n1"], row["n2"], r_edges,
                         row["box_size"])[pair_idx, r_idx]
        for row in rows])
    sigma0 = poisson_xi_sigma(fid_data["xi"], fid_data["n1"], fid_data["n2"],
                              r_edges, fid_data["box_size"])[pair_idx, r_idx]
    if window == "ratio":
        yerr = np.abs(S / s0[None, :]) * np.sqrt(
            (sigma / S) ** 2 + (sigma0[None, :] / s0[None, :]) ** 2)
    else:
        yerr = np.sqrt(sigma ** 2 + sigma0[None, :] ** 2)

    return {
        "S": S, "s0": s0, "yerr": yerr,
        "coord": r_centres[r_idx],
        "col_meta": {"col_pair": pairs[pair_idx], "col_r": r_centres[r_idx]},
        "meta": {
            "window": window,
            "n_pairs_present": int(np.unique(pair_idx).size),
            "kept_columns": int(pair_idx.size),
            "ratio_r_max": RATIO_R_MAX, "bao_r_min": BAO_R_MIN,
            "mass_bin_edges": [float(e) for e in XIHH_MASS_EDGES],
            "yerr_model": "independent pair-count error propagated to the "
                          "response (provisional upper bound; matched-phase "
                          "recalibration at anchor time)",
        },
    }


class _ABCSXiBase(TrainedProperty):
    coord_name = "r"
    train_depends = ()
    window = ""
    mode = ""
    transform = ""
    n_components = 0

    def assemble(self, imodels, iboxes, **kw):
        del iboxes
        sims = grid_simulations(imodels)
        data = load_xi_response_data(sims, window=self.window)
        bundle = response_bundle(
            sims=sims, S=data["S"], s0=data["s0"], coord=data["coord"],
            mode=self.mode, yerr=data["yerr"], col_meta=data["col_meta"],
            meta={**data["meta"], "gravity": self.gravity,
                  "redshift": self.redshift, "property": self.name},
        )
        bundle.meta["col_meta"] = {k: v.tolist()
                                   for k, v in data["col_meta"].items()}
        return bundle

    def build(self, bundle, **hyper):
        col_meta = {k: np.asarray(v)
                    for k, v in bundle.meta.get("col_meta", {}).items()}
        return build_response_artifact(
            bundle, mode=self.mode, transform=self.transform,
            n_components=int(hyper.pop("n_components", self.n_components)),
            coord_name=self.coord_name, col_meta=col_meta, **hyper)

    def validate(self, artifact, bundle) -> dict:
        return in_sample_response_metrics(artifact, bundle)


class ABCSXiHHProperty(_ABCSXiBase):
    """Ratio route: R = xi/xi_fid on sign-definite columns (r <= 100)."""

    name = "abcs_xi_hh"
    representation = "response-log-pca"
    window = "ratio"
    mode = "ratio"
    transform = "log"
    n_components = RATIO_COMPONENTS


class ABCSXiHHBaoProperty(_ABCSXiBase):
    """Additive route: D = xi - xi_fid across the BAO zero crossing."""

    name = "abcs_xi_hh_bao"
    representation = "response-arcsinh-pca"
    window = "bao"
    mode = "additive"
    transform = "arcsinh"
    n_components = BAO_COMPONENTS
