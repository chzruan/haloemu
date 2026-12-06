"""Property plugin of ``halo_dispersion`` (LCDM and fRn1, z = 0.25; USER REQUEST 2026-12-06: make the halo dispersion
emulator "a released haloemu property").

The released entries are version 3 of ``analysis/halo_dispersion_emulator_20261206_v1``, wrapped without a new fit by
``haloemu/campaigns/halo_dispersion_release_20261206.py``.  The training tables (per mass bin and cosmology: number of
haloes and the 16th, 50th and 84th percentiles of x, from boxes 1-5 pooled) are stored beside the emulators as
``source/design_<gravity>.npz``; they were measured from the BDM catalogues by ``measure.py`` of that folder.  ``assemble``
reads them, and ``build`` repeats the fit of the record (about three minutes for both gravities).  A released entry
carries a ``release`` block, so ``haloemu train`` does not replace it unless told to.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

from haloemu.core.bundle import TrainingBundle
from haloemu.core.theta import standardize
from haloemu.properties.base import TrainedProperty

from . import definitions as df
from .model import HaloDispersionEmulator, build_emulator, leave_one_out, stack_targets

RECORD = "analysis/halo_dispersion_emulator_20261206_v1/README.md"
RELEASE_RECORD = "analysis/halo_dispersion_release_20261206_v1/README.md"
#: mass ranges over which the leave-one-out errors are summarised (as in the record)
MASS_RANGES = ((12.4, 13.0), (13.0, 14.0), (14.0, 14.6), (14.6, 15.0))


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def source_dir(gravity, root=None):
    from haloemu.registry import artifact_dir
    return os.path.join(artifact_dir("halo_dispersion", gravity, df.REDSHIFT, root), "source")


def read_design(gravity, root=None):
    """The stored training table of one gravity: models, theta and the pooled per-bin statistics."""
    path = os.path.join(source_dir(gravity, root), f"design_{gravity}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"halo_dispersion: no training table {path}; it is written by measure.py of "
                                f"{os.path.dirname(RECORD)} and stored by the release script")
    with np.load(path) as d:
        return {"models": d["models"], "theta": d["theta"], "pooled": d["pooled"], "boxes": d["pooled_boxes"],
                "path": path, "sha256": _sha256(path)}


def range_rms(residual, rows):
    """Rms of ``residual[rows]`` over each of ``MASS_RANGES``, as fractions (differences of logarithms)."""
    out = {}
    for lo, hi in MASS_RANGES:
        bins = (df.CENTRES > lo) & (df.CENTRES < hi)
        out[f"{lo:g}-{hi:g}"] = float(np.sqrt(np.nanmean(residual[rows][:, bins] ** 2)))
    return out


class HaloDispersionProperty(TrainedProperty):
    """``halo_dispersion``: the median 1-D velocity dispersion of a halo's bound particles and its scatter within a
    0.1-dex mass bin, against log10 Mtot and cosmology (a dictionary from ``predict``; one quantity at chosen masses
    from ``predict_mass``)."""

    name = "halo_dispersion"
    artifact_class = HaloDispersionEmulator
    coord_name = "log10M"
    representation = ("per mass bin (26 bins of log10 Mtot, 12.4 to 15.0) one Gaussian process over the cosmology for ln(median of x) "
                      "and one for ln(scatter of x), x = (Vrms / sqrt 3) / V_ref(Mtot): Matern-5/2 on the Euclidean distance, one length "
                      "scale per parameter shared by the bins of a quantity, per bin an amplitude, an extra scatter and a constant mean; "
                      "fRn1 = the LCDM emulator times an emulator of the ratio measured from the paired simulations; linear in log10 M "
                      "between bin centres, continuation rules outside them")
    train_depends = ("halocat BDM catalogues at z = 0.25 (columns Mtot and Vrms; models 1-64 and 68-72, boxes 1-5 pooled), reduced to "
                     "per-bin percentiles: source/design_<gravity>.npz beside the emulator",)
    recipe_script = "analysis/halo_dispersion_emulator_20261206_v1/measure.py (the tables), then this plugin's assemble and build"

    def assemble(self, imodels=None, iboxes=None, root=None, **kw):
        """Training bundle from the stored tables: ``Y`` holds 26 bins of ln median, then 26 of ln scatter (for fRn1 of
        the ratio to the LCDM model of the same Omega_m, h, n_s, S_8)."""
        if abs(self.redshift - df.REDSHIFT) > 1e-6:
            raise ValueError("halo_dispersion is measured at z = 0.25 only")
        if iboxes is not None and tuple(int(b) for b in iboxes) != df.DESIGN_BOXES:
            raise ValueError("the stored tables pool boxes 1-5; other boxes need a new measurement (measure.py of the record)")
        own = read_design(self.gravity, root)
        sources = {self.gravity: own}
        m, e_m, s, e_s = df.targets(own["pooled"])
        meta = {"gravity": self.gravity, "redshift": df.REDSHIFT, "iboxes": list(df.DESIGN_BOXES),
                "targets": "columns 0-25: ln median of x per mass bin; 26-51: ln scatter of x",
                "representation": self.representation}
        if self.gravity == "fRn1":
            lcdm = read_design("LCDM", root)
            sources["LCDM"] = lcdm
            if not (np.array_equal(lcdm["models"], own["models"]) and np.allclose(lcdm["theta"], own["theta"][:, :4])):
                raise ValueError("the LCDM and fRn1 training tables are not paired model by model")
            m0, e_m0, s0, e_s0 = df.targets(lcdm["pooled"])
            meta["ratio_cap_low"] = float(np.exp(m - m0)[:, :3].max())
            m, e_m, s, e_s = m - m0, np.hypot(e_m, e_m0), s - s0, np.hypot(e_s, e_s0)
            meta["targets"] += "; both as the logarithm of the ratio to the paired LCDM model"
        Y, Yerr = stack_targets(m, e_m, s, e_s)
        rows = np.arange(len(own["models"]))
        if imodels is not None:
            wanted = [int(i) for i in imodels]
            absent = sorted(set(wanted) - set(int(i) for i in own["models"]))
            if absent:
                raise ValueError(f"models {absent} are not in the stored training table (it holds 1-64 and 68-72)")
            rows = np.array([int(np.flatnonzero(own["models"] == i)[0]) for i in wanted])
        theta = own["theta"][rows]
        Xn, x_mean, x_std = standardize(theta, df.KEYS[self.gravity])
        from haloemu.registry import PKG_ROOT
        meta["source"] = {g: {"path": os.path.relpath(v["path"], PKG_ROOT),
                              "sha256": v["sha256"]} for g, v in sources.items()}
        errors = os.path.join(source_dir(self.gravity, root), "continuation_errors.npz")
        if os.path.exists(errors):
            with np.load(errors) as d:
                meta["continuation_error"] = {k: d[k].tolist() for k in d.files}
        return TrainingBundle(X=theta, Xn=Xn, x_mean=x_mean, x_std=x_std, Y=Y[rows], Yerr=Yerr[rows],
                              coord=np.r_[df.CENTRES, df.CENTRES], theta_keys=df.KEYS[self.gravity],
                              imodels=np.asarray(own["models"][rows], dtype=int), meta=meta)

    def build(self, bundle, **hyper):
        """Fit the processes of the record's recipe.  ``hyper``: ``rounds``, ``scale_starts``, ``log`` of
        :func:`haloemu.properties.halo_dispersion.model.fit_processes`."""
        return build_emulator(self.gravity, bundle.X, bundle.Y, bundle.Yerr,
                              ratio_cap_low=bundle.meta.get("ratio_cap_low"),
                              continuation_error=bundle.meta.get("continuation_error"), **hyper)

    def validate(self, artifact, bundle) -> dict:
        """Leave-one-out errors of the emulator's own targets (for fRn1 the ratio to LCDM), interior cosmologies."""
        residual, interior = leave_one_out(artifact, bundle.X, bundle.Y, bundle.Yerr)
        what = "ratio to LCDM" if self.gravity == "fRn1" else "LCDM"
        return {"loo_median_rms_frac_by_mass_range": range_rms(residual["median"], interior),
                "loo_scatter_rms_frac_by_mass_range": range_rms(residual["scatter"], interior),
                "loo_what": f"leave-one-cosmology-out with the hyperparameters of the full fit, {len(interior)} interior "
                            f"cosmologies of {len(bundle.X)}; errors of the {what} targets as differences of logarithms",
                "record": RECORD}


__all__ = ["HaloDispersionProperty", "read_design", "source_dir", "range_rms", "MASS_RANGES"]
