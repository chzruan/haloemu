#!/usr/bin/env python3
"""Training models as MCMC targets: representative training models inside the parameter space (fRn1 model 2 on the
surrogate of the F5 / F6 campaign, whose prior box holds it; the others with their own prior boxes; the 5-box targets corrected
for the shared seeds with the LCDM fiducial catalogue's ratio, boxes 6-100 over boxes 1-5).

Models 2, 37 and 7 are the representative models of the galaxy velocity tests
(analysis/hod_velocity_m10_grid59_20261123_v1/training_models_summary/data/model_choice.md): model 2 nearest the centre of the
design, then 37 and 7 by a farthest-point rule. THE EMULATORS WERE TRAINED ON THESE MODELS: a recovery here tests the galaxy
model, the conversion to mass bins and the surrogate at other cosmologies, not the emulators at a new cosmology.

This file adds to fm_contract without changing it (fm_contract is read by running jobs)."""
import numpy as np

import fm_contract as F

#: models 36 and 3 (in place of 37 and 7): the most central models of the design after model 2. Model 2 lies inside this campaign's prior box and uses its surrogate; models 36
#: and 3 lie outside it and get their own prior boxes, theory runs and surrogates under models/<label>/.
MODELS = {"M2": {"gravity": "fRn1", "imodel": 2}, "M36": {"gravity": "fRn1", "imodel": 36}, "M3": {"gravity": "fRn1", "imodel": 3}}
#: the emulators' design range, and the margin kept from its edge (a fraction of the range)
DESIGN = {"Omega_m": (0.15, 0.445), "h": (0.596, 0.795), "S_8": (0.65, 0.945), "n_s": (0.94, 0.989), "logf_R0": (-7.0, -4.05)}
DESIGN_MARGIN = 0.005
SEED_REFERENCE = {"label": "LCDMfid", "gravity": "LCDM", "imodel": 0}      # the 100-box fiducial that shares boxes 1-5 with the design
MODEL_BOXES = tuple(range(1, 6))
COVARIANCE_VOLUME = 95 * F.BOX_SIZE**3 * 1e-9          # (Gpc/h)^3 of data/abacus_covariance.npz
MODEL_VOLUME = len(MODEL_BOXES) * F.BOX_SIZE**3 * 1e-9  # 5.37 (Gpc/h)^3


def cosmology(label):
    from halocat.cosmology import get_cosmology
    m = MODELS[label]
    c = get_cosmology(m["gravity"], m["imodel"])
    return {k: float(c[k]) for k in ("Omega_m", "h", "S_8", "n_s", "logf_R0")}


def truth_vector(label):
    t = {**cosmology(label), **F.TRUTH_HOD}
    return np.array([t[k] for k in F.PARAMETER_NAMES], float)


def inside_prior(label):
    v, b = truth_vector(label), F.bounds_array()
    return bool(np.all((v >= b[:, 0]) & (v <= b[:, 1])))


def model_dir(label):
    return F.HERE / "models" / label


def prior_box(label):
    """The prior box of a model that has its own theory run: the widths of this campaign's box in every parameter, centred on the
    model's truth in the five cosmological parameters and moved, where needed, to stay inside the emulators' design range; the
    HOD part is this campaign's. Returns {name: (low, high)} in the order of the contract's parameters."""
    c = cosmology(label)
    box = {}
    for k in F.PARAMETER_NAMES:
        lo, hi = F.BOUNDS[k]
        if k in c:
            w = hi - lo
            d_lo, d_hi = DESIGN[k]
            m = DESIGN_MARGIN * (d_hi - d_lo)
            lo = min(max(c[k] - 0.5 * w, d_lo + m), d_hi - m - w)
            hi = lo + w
        box[k] = (float(lo), float(hi))
    return box


def allow_densest_sample_below_floor():
    """At cosmologies with few halos (most of model 36's box) the densest trained sample, lg n = -2.905, lies below the mass
    floor 10^12.5, where the mass function serves nothing, and fm_halo's look-up of its mass stops. That mass is only written
    into the record: every mass edge is then sparser than the densest sample and no bin needs it. This makes the look-up return
    NaN in that case, in this process only (fm_halo.py itself is read by running jobs and is not changed)."""
    import fm_halo as H
    if getattr(H.MassFunction.mass_at, "_floor_patch", False):
        return
    original = H.MassFunction.mass_at

    def mass_at(self, lgn):
        try:
            return original(self, lgn)
        except ValueError:
            if float(self.n_greater_than([F.WINDOWS["full"]["logm_min"]])[0]) < 10.0 ** float(lgn):
                return float("nan")
            raise

    mass_at._floor_patch = True
    H.MassFunction.mass_at = mass_at
