#!/usr/bin/env python3
"""The test of the training-data correction on the F5 and F6 suites (paper figure).

Every training simulation starts from one of the white-noise fields of
realisations 1-5 of the LCDM fiducial suite, and realisations 2-5 of the F5
suite share them too (F5 realisation 1 is an independent run).  The correction
of the training data (halocat release ``outputs/seed_correction_v1``; the
paper's Section "Noise reduction of the training data") is built on the LCDM
fiducial suite alone.  Its test applies the same construction, built from LCDM
realisations 2-5 and 6-100, to F5 realisations 2-5 and compares them with the
mean of F5 realisations 6-100.  On the bins of the hybrid that mean is taken
after the control too (the F5 mean times the LCDM ratio of the controlled to the
raw mean of realisations 6-100, ``ref_transferred`` of ``hybrid.budget``), since
the raw 95-realisation mean is noisier there than a corrected value; the JSON
also gives the residual against the raw mean.  For six statistics at z=0.25 the
figure shows, above, the offset of the raw four-realisation mean with the
scatter of a raw four-realisation mean (grey band) and, below, the offset after
the correction with the error of a corrected value (grey band, the scatter of
the same correction over the disjoint four-realisation groups of F5
realisations 6-100); F5 is black, F6 red, solid lines of one width in both
rows.  Every residual is the release's own F5 test where the
record holds one (``extras["transfer_residual_frac_F5"]``), and is checked
against it:

- P_mm(k): hybrid to k = 1 h/Mpc, ratio to 6;
- xi_mm(r): the transform of the corrected spectrum, as r^2 xi;
- xi_hh(r) at nbar = 1e-3 (h/Mpc)^3 on the 120 Mpc/h grid, as r^2 xi: ratio
  on xi to 29.6 Mpc/h, hybrid beyond (the exclusion regime r < 2 Mpc/h and the
  last bin, 115.5-120.5, are not shown);
- the mean infall velocity m10 and the radial dispersion c20 of the same
  samples from 2 Mpc/h: m10 by the ratio, c20 (and c02, in the JSON) by the
  scaled offset of halocat ``seed_correction.scaled_offset`` (``--vel-form``;
  halocat's recipe ``v2-velslope``): F5 raises the
  dispersions by 11-27 per cent with an excess that does not follow the seeds,
  so the ratio over-corrects them by about 0.07 per cent; the scaled offset
  fits the slope of each suite's realisations 2-5 on the LCDM ones instead.
  ``--vel-form ratio`` draws release v2's ratio;
- the cumulative mass function n(>M) (ratio).

The same test on the F6 suite (realisations 2-5 against 6-100; ``--no-f6``
leaves it out) is drawn in red for P_mm, xi_mm, xi_hh and n(>M), and for m10
and c20 where the strict F6 velocity release exists (``VEL_F6_RELEASE``,
halocat ``outputs/velocity_density_coarse37_f6_v1``; the velocity panels stay
F5-only without it).  No control fields were made for the F6 suite, so every Zel'dovich
term of an F6 realisation is its LCDM twin's (the matter control as in
``build.matter_inputs``; for xi_hh the LCDM term of the same realisation,
realisation 1 being an independent run without one).  The F6 residuals of
P_mm and xi_mm are checked against the release's
``extras["transfer_residual_frac_F6"]``; the xi_hh record holds no F6 test,
and the n(>M) record's F5/F6 tests apply the ratio of realisations 1-5, not
the 2-5 of this figure, so neither is compared.  The grey bands stay the F5
suite's; the JSON gives the F6 bands as a ratio to them.

``--cache FILE`` keeps the computed arrays, so that the figure can be redrawn
without recomputing them; a cache made from another release is refused.

The data are computed with the builders of ``halocat.seed_correction.build``,
as by halocat's ``scripts/plot_seed_correction.py``; the RMS over the ranges of
the paper's table and the release identity are printed and written as JSON
next to the figure.  About one minute, under 4 GB of memory.

Example::

    python haloemu/campaigns/plot_noise_reduction_f5.py --out noise_reduction_f5.pdf
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path
               if os.path.abspath(p or os.getcwd()) != _HERE]

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from haloemu.campaigns.paper_style import apply as apply_style, C_BAND  # noqa: E402
apply_style(usetex=True)

from halocat.seed_correction import BoxSets, adapters, apply as A, build, verdict  # noqa: E402
from halocat.seed_correction.recipes import RECIPES, get_recipe  # noqa: E402
from halocat.seed_correction.hybrid import budget  # noqa: E402
from halocat.seed_correction.sets import CONSTRUCTION  # noqa: E402

# colours: the suites tell the curves apart, F5 black and F6 matplotlib "red", solid
# lines of one width in both rows; "raw" and "corrected" are the rows, named in each panel.  (The paper's
# other comparison figures keep red = without the remedy, mediumblue = with it.)
C_F5 = "black"
C_F6 = "red"
C_LABEL = "0.25"
BOXES = list(range(1, 101))
SETS_F5 = BoxSets(boxes_shared=(2, 3, 4, 5))   # F5 realisation 1 is an independent run
SETS_F6 = SETS_F5                              # and so is F6 realisation 1
LEVEL_LOG10_NBAR = -3.0
XI_HH_PRODUCT = "mixed40_v1"
XI_HH_RMAX = 115.5
# the strict F6 fiducial velocity moments on the same mixed37 grid (halocat scripts/measure_velocity_f6.py);
# the coarse37 fiducial release holds LCDM and F5 only.  Absent: the velocity panels stay F5-only.
VEL_F6_RELEASE = adapters.OUTPUTS_ROOT / "velocity_density_coarse37_f6_v1" / "measurement.hdf5"

# the ranges of the paper's table (tab:noise: the wide ones) and of the finer checks quoted in the text
RANGES = {
    "pk_mm": [(0.0, 0.1), (0.1, 6.0), (0.0, 0.03), (0.03, 0.1), (0.1, 1.0), (1.0, 6.0)],
    "xi_mm": [(2.0, 60.0), (60.0, 150.0), (2.0, 20.0), (20.0, 60.0), (60.0, 80.0), (80.0, 115.0), (115.0, 150.0)],
    "xi_hh": [(2.0, 29.6), (29.6, 60.5), (60.5, 115.5), (29.6, 40.5), (40.5, 60.5)],
    "m10": [(5.0, 153.0), (2.0, 5.0), (5.0, 40.5), (40.5, 153.0)],
    "c20": [(5.0, 153.0), (2.0, 5.0), (5.0, 40.5), (40.5, 153.0)],
    "c02": [(5.0, 153.0), (2.0, 5.0), (5.0, 40.5), (40.5, 153.0)],
    "hmf": [(12.5, 14.0), (14.0, 15.2), (14.0, 14.75), (14.75, 15.2)],
}
RANGES["xi_hh_pct"] = RANGES["xi_hh"]           # the same test as per cent of |xi|, the table's unit


def _pick(cons, use, by_code):
    """Per bin, the test of the bin's release construction; a used bin of any other construction is an error."""
    out = np.full(np.shape(cons), np.nan)
    for name, values in by_code.items():
        sel = cons == CONSTRUCTION[name]
        out[sel] = np.asarray(values)[sel]
    left = use & ~np.isin(cons, [CONSTRUCTION[name] for name in by_code])
    if left.any():
        raise ValueError(f"no test for the constructions {sorted(set(cons[left].tolist()))}")
    return out


def _level(values, target, tol=0.05):
    lv = int(np.argmin(np.abs(np.asarray(values) - target)))
    if abs(values[lv] - target) > tol:
        raise ValueError(f"no level within {tol} dex of log10 nbar = {target} (nearest {values[lv]:.3f})")
    return lv


def _check_release(stat, frac_record, res, ref, use, *, suite="F5"):
    """The figure's residual must be the release's own test (``extras["transfer_residual_frac_<suite>"]``)."""
    frac = np.asarray(frac_record)
    if not np.allclose((res / np.abs(ref))[use], frac[use], rtol=1e-6, atol=1e-12, equal_nan=True):
        raise RuntimeError(f"{stat}: the {suite} residual differs from the release's transfer_residual_frac_{suite}")


def _f6_entry(raw, corr, band_raw, band_corr, use) -> dict:
    """The F6 curves of one panel, in the panel's units."""
    return {"raw": np.asarray(raw), "corr": np.asarray(corr), "band_raw": np.asarray(band_raw),
            "band_corr": np.asarray(band_corr), "use": np.asarray(use, dtype=bool)}


def load_release(tag: str) -> tuple[dict, str]:
    rel = A.load_release(tag)
    hh_name = build.release_name("xi_hh_nbar", XI_HH_PRODUCT)
    rel.update(A.load_release(tag, [hh_name]))
    return rel, hh_name


def release_identity(rel: dict) -> dict:
    return {s: A.correction_identity(rec) for s, rec in rel.items()}


#: the velocity moments corrected by the scaled offset (as the halocat recipe v2-velslope)
VEL_SCALED_OFFSET_MOMENTS = ("c20", "c02")


def build_data(tag: str, *, with_f6: bool = True, vel_form: str = "scaled_offset") -> dict:
    """The F5 (and F6) test of every corrected statistic, in the units the figure plots.

    The release's recipe (``halocat.seed_correction.recipes``; a tag that names a recipe uses it, v1 otherwise) sets
    the ZeNBu tables of the controls and, for release v2, the hybrid rows re-centred on the raw mean of realisations
    6-100 (0.3 < k <= 1), so that the test is the one the release's own records carry."""
    rcp = get_recipe(tag if tag in RECIPES else None)
    with rcp.active():
        return _build_data(tag, rcp, with_f6=with_f6, vel_form=vel_form)


def _build_data(tag: str, rcp, *, with_f6: bool = True, vel_form: str = "scaled_offset") -> dict:
    rel, hh_name = load_release(tag)
    out = {"release": release_identity(rel), "recipe": rcp.to_json(), "with_f6": bool(with_f6), "vel_form": vel_form}
    if vel_form == "scaled_offset":
        try:
            from halocat.seed_correction import scaled_offset
        except ImportError as exc:
            raise SystemExit("--vel-form scaled_offset needs halocat's seed_correction.scaled_offset; "
                             "--vel-form ratio draws release v2") from exc
        from halocat.seed_correction.records import code_identity
        out["vel_scaled_offset_code"] = code_identity()

    # P_mm and xi_mm: the matter control of every fiducial realisation
    inputs = build.matter_inputs(SETS_F5, with_f6=with_f6)
    rc = build.recentre_rows(inputs["k"], verdict.default_construction("pk_mm", inputs["L"].bins,
                                                                       has_control=inputs["ctrl"].has),
                             rcp.k_recentre_min)
    bud = build.matter_budgets(inputs, SETS_F5, xi=True, suite="F5", recentre=rc)
    bP, cons = bud["P"], rel["pk_mm"].construction
    use = cons != CONSTRUCTION["none"]
    res = _pick(cons, use, {"hybrid": bP["res_c2"], "ratio": bP["res_a"]})
    _check_release("pk_mm", rel["pk_mm"].extras["transfer_residual_frac_F5"], res, bP["ref"], use)
    ref = np.abs(bP["ref"])
    out["pk_mm"] = {"x": inputs["k"], "raw": 100 * bP["F_raw"] / ref, "corr": 100 * res / ref,
                    "corr_raw_ref": 100 * _pick(cons, use, {"hybrid": bP["res_c"], "ratio": bP["res_a"]}) / ref,
                    "band_raw": 100 * bP["sig_un_raw"] / ref,
                    "band_corr": 100 * _pick(cons, use, {"hybrid": bP["sig_pair_c"], "ratio": bP["sig_pair_a"]}) / ref,
                    "use": use}
    bX, r = bud["xi"], np.asarray(rel["xi_mm"].bins["r"])
    use = np.ones(r.size, bool)
    _check_release("xi_mm", rel["xi_mm"].extras["transfer_residual_frac_F5"], bX["res_c2"], bX["ref"], use)
    out["xi_mm"] = {"x": r, "raw": r ** 2 * bX["F_raw"], "corr": r ** 2 * bX["res_c2"],
                    "corr_raw_ref": r ** 2 * bX["res_c"],
                    "band_raw": r ** 2 * bX["sig_un_raw"], "band_corr": r ** 2 * bX["sig_pair_c"], "use": use}
    if with_f6:
        # the F6 twin control is the LCDM record's (build.matter_inputs); F6 realisation 1 stays raw
        bud6 = build.matter_budgets(inputs, SETS_F6, xi=True, suite="F6", recentre=rc)
        bP6, cons6 = bud6["P"], rel["pk_mm"].construction
        use6 = cons6 != CONSTRUCTION["none"]
        res6 = _pick(cons6, use6, {"hybrid": bP6["res_c2"], "ratio": bP6["res_a"]})
        _check_release("pk_mm", rel["pk_mm"].extras["transfer_residual_frac_F6"], res6, bP6["ref"], use6, suite="F6")
        ref6 = np.abs(bP6["ref"])
        out["pk_mm"]["f6"] = _f6_entry(100 * bP6["F_raw"] / ref6, 100 * res6 / ref6, 100 * bP6["sig_un_raw"] / ref6,
                                       100 * _pick(cons6, use6, {"hybrid": bP6["sig_pair_c"], "ratio": bP6["sig_pair_a"]}) / ref6,
                                       use6)
        bX6 = bud6["xi"]
        _check_release("xi_mm", rel["xi_mm"].extras["transfer_residual_frac_F6"], bX6["res_c2"], bX6["ref"], use, suite="F6")
        out["xi_mm"]["f6"] = _f6_entry(r ** 2 * bX6["F_raw"], r ** 2 * bX6["res_c2"], r ** 2 * bX6["sig_un_raw"],
                                       r ** 2 * bX6["sig_pair_c"], use)

    # xi_hh at fixed density on the 120 Mpc/h grid, one level's auto-correlation
    hin = build.halo_inputs(SETS_F5, product=XI_HH_PRODUCT)
    H, F = hin["L"], hin["F"]
    lv = _level(H.bins["log10_nbar"], LEVEL_LOG10_NBAR)
    bH = build.halo_budget(hin, SETS_F5, lv)
    # the ratio on xi below the hybrid radius, tested on xi as by build.build_xi_hh_nbar (its raw terms alone)
    xi_L = lambda idx: H.q_of(idx)[:, lv, lv] - 1.0   # noqa: E731
    xi_F = lambda idx: F.q_of(idx)[:, lv, lv] - 1.0   # noqa: E731
    bXi = budget(xi_L, xi_L, SETS_F5, H.boxes, qF=xi_F, qFcv=xi_F)
    rec = rel[hh_name]
    cons = rec.construction[:, lv, lv]
    edges = np.asarray(H.bins["r_edges"])
    rh = 0.5 * (edges[:-1] + edges[1:])
    use = bH["use"] & (cons != CONSTRUCTION["none"]) & (rh < XI_HH_RMAX)
    res = _pick(cons, use, {"hybrid": bH["res_c2"], "xi_ratio": bXi["res_a"], "ratio": bH["res_a"]})
    res_raw_ref = _pick(cons, use, {"hybrid": bH["res_c"], "xi_ratio": bXi["res_a"], "ratio": bH["res_a"]})
    band = _pick(cons, use, {"hybrid": bH["sig_pair_c"], "xi_ratio": bXi["sig_pair_a"], "ratio": bH["sig_pair_a"]})
    _check_release("xi_hh", rec.extras["transfer_residual_frac_F5"][:, lv, lv], res, bH["ref"], use)
    out["xi_hh"] = {"x": rh, "raw": rh ** 2 * bH["F_raw"], "corr": rh ** 2 * res,
                    "corr_raw_ref": rh ** 2 * res_raw_ref,
                    "band_raw": rh ** 2 * bH["sig_un_raw"], "band_corr": rh ** 2 * band,
                    "use": use, "construction": cons,
                    "log10_nbar": float(H.bins["log10_nbar"][lv]), "level": lv}
    pct = 100 / np.abs(bH["ref"])                     # per cent of |xi| of F5 realisations 6-100
    out["xi_hh_pct"] = {"x": rh, "raw": pct * bH["F_raw"], "corr": pct * res, "corr_raw_ref": pct * res_raw_ref,
                        "band_raw": pct * bH["sig_un_raw"], "band_corr": pct * band, "use": use}
    if with_f6:
        F6 = adapters.load_xi_hh_nbar("fRn1", -1, BOXES, product=XI_HH_PRODUCT)
        if not (np.array_equal(F6.boxes, H.boxes) and np.allclose(F6.bins["r_edges"], edges)
                and np.allclose(F6.bins["log10_nbar"], H.bins["log10_nbar"])):
            raise ValueError("the F6 cube is not on the LCDM cube's boxes, r grid and ladder")
        # no F6 records: the term of every F6 realisation is its LCDM twin's (as the matter control above);
        # F6 realisation 1 is an independent run and carries none
        term_F6 = np.array(hin["term_L"], copy=True)
        term_F6[int(np.flatnonzero(F6.boxes == 1)[0])] = np.nan
        bH6 = build.halo_budget({"L": H, "term_L": hin["term_L"], "F": F6, "term_F": term_F6}, SETS_F6, lv)
        xi_F6 = lambda idx: F6.q_of(idx)[:, lv, lv] - 1.0   # noqa: E731
        bXi6 = budget(xi_L, xi_L, SETS_F6, H.boxes, qF=xi_F6, qFcv=xi_F6)
        use6 = bH6["use"] & (cons != CONSTRUCTION["none"]) & (rh < XI_HH_RMAX)
        res6 = _pick(cons, use6, {"hybrid": bH6["res_c2"], "xi_ratio": bXi6["res_a"], "ratio": bH6["res_a"]})
        band6 = _pick(cons, use6, {"hybrid": bH6["sig_pair_c"], "xi_ratio": bXi6["sig_pair_a"], "ratio": bH6["sig_pair_a"]})
        out["xi_hh"]["f6"] = _f6_entry(rh ** 2 * bH6["F_raw"], rh ** 2 * res6, rh ** 2 * bH6["sig_un_raw"], rh ** 2 * band6, use6)
        pct6 = 100 / np.abs(bH6["ref"])
        out["xi_hh_pct"]["f6"] = _f6_entry(pct6 * bH6["F_raw"], pct6 * res6, pct6 * bH6["sig_un_raw"], pct6 * band6, use6)

    # velocity moments of the same samples (ratio alone)
    VL, VF = adapters.load_velocity_release("LCDM"), adapters.load_velocity_release("fRn1")
    vrec = rel["vel_nbar"]
    ve = np.asarray(VL.bins["r_edges"])
    if not np.allclose(ve, vrec.bins["r_edges"]):
        raise ValueError("the velocity release and the vel_nbar record have different r grids")
    rv = 0.5 * (ve[:-1] + ve[1:])
    vlv = _level(np.asarray(VL.bins["log10_nbar"]), LEVEL_LOG10_NBAR)
    pair = int(np.flatnonzero((vrec.bins["pair_i"] == vlv) & (vrec.bins["pair_j"] == vlv))[0])
    moments = [str(m) for m in vrec.bins["moments"]]
    bV = build.velocity_budget(VL, VF, inputs["ctrl"], SETS_F5, vlv, moments=("m10", "c20", "c02"))
    bV6 = None
    if with_f6 and VEL_F6_RELEASE.exists():
        VF6 = adapters.load_velocity_release("fRn1", path=VEL_F6_RELEASE, imodel=-1)
        if not (np.allclose(VF6.bins["r_edges"], ve) and np.array_equal(VF6.boxes, VL.boxes)
                and np.allclose(VF6.bins["log10_nbar"], VL.bins["log10_nbar"])):
            raise ValueError("the F6 velocity release is not on the fiducial release's grid, ladder and boxes")
        bV6 = build.velocity_budget(VL, VF6, inputs["ctrl"], SETS_F6, vlv, moments=("m10", "c20", "c02"))
    elif with_f6:
        print(f"[plot-noise-reduction-f5] no F6 velocity release at {VEL_F6_RELEASE}: m10 and c20 stay F5-only", flush=True)
    ai = int(np.flatnonzero((VL.bins["pair_i"] == vlv) & (VL.bins["pair_j"] == vlv))[0])
    if vel_form == "scaled_offset" and VL.bins["log10_nbar"][vlv] < scaled_offset.LOG_N_MIN:
        raise ValueError("the level is sparser than the scaled offset's density cut: it keeps the ratio")

    def so_test(V, key):
        """The scaled offset's test of one suite (realisations 2-5 against 6-100): residual and paired sigma, per cent."""
        j = adapters.VEL_MOMENTS.index(key)
        res, sig, _, _ = scaled_offset.transfer_test(V.q_box[:, j, ai], VL.q_box[:, j, ai], SETS_F5, VL.boxes, rv)
        ref = np.abs(V.q_of(SETS_F5.positions(V.boxes)["ref"])[j, ai])
        return 100 * res / ref, 100 * sig / ref, ref

    for key in ("m10", "c20", "c02"):
        o = bV[key]
        cons = vrec.construction[moments.index(key), pair]
        use = cons != CONSTRUCTION["none"]
        ref = np.abs(o["ref"])
        out[key] = {"x": rv, "raw": 100 * o["F_raw"] / ref,
                    "corr": 100 * _pick(cons, use, {"ratio": o["res_a"]}) / ref,
                    "band_raw": 100 * o["sig_un_raw"] / ref,
                    "band_corr": 100 * _pick(cons, use, {"ratio": o["sig_pair_a"]}) / ref, "use": use,
                    "f6": None, "form": "ratio"}
        so = vel_form == "scaled_offset" and key in VEL_SCALED_OFFSET_MOMENTS
        if so:
            res_so, sig_so, ref_so = so_test(VF, key)
            if not np.allclose(ref_so, ref):
                raise RuntimeError(f"{key}: the scaled offset's reference is not the budget's")
            out[key].update({"corr": np.where(use, res_so, np.nan), "band_corr": np.where(use, sig_so, np.nan),
                             "corr_ratio": out[key]["corr"], "band_corr_ratio": out[key]["band_corr"], "form": "scaled_offset"})
        if bV6 is not None:
            o6 = bV6[key]
            ref6 = np.abs(o6["ref"])
            out[key]["f6"] = _f6_entry(100 * o6["F_raw"] / ref6, 100 * _pick(cons, use, {"ratio": o6["res_a"]}) / ref6,
                                       100 * o6["sig_un_raw"] / ref6, 100 * _pick(cons, use, {"ratio": o6["sig_pair_a"]}) / ref6, use)
            if so:
                res6, sig6, _ = so_test(VF6, key)
                out[key]["f6"].update({"corr_ratio": out[key]["f6"]["corr"], "corr": np.where(use, res6, np.nan),
                                       "band_corr": np.where(use, sig6, np.nan)})

    # the cumulative mass function (ratio on the strict counts of the compact release)
    Hm = adapters.load_hmf("LCDM", 0, BOXES, cleaning="strict")
    HF = adapters.load_hmf("fRn1", 0, BOXES, cleaning="strict")
    bM = budget(Hm.q_of, Hm.q_of, SETS_F5, Hm.boxes, qF=HF.q_of, qFcv=HF.q_of, relative=True)
    cons = rel["hmf"].construction
    use = cons != CONSTRUCTION["none"]
    out["hmf"] = {"x": np.asarray(Hm.bins["log10M_bin_left"]), "raw": 100 * bM["F_raw"],
                  "corr": 100 * _pick(cons, use, {"ratio": bM["res_a"]}), "band_raw": 100 * bM["sig_un_raw"],
                  "band_corr": 100 * _pick(cons, use, {"ratio": bM["sig_pair_a"]}), "use": use}
    if with_f6:
        HF6 = adapters.load_hmf("fRn1", -1, BOXES, cleaning="strict")
        bM6 = budget(Hm.q_of, Hm.q_of, SETS_F6, Hm.boxes, qF=HF6.q_of, qFcv=HF6.q_of, relative=True)
        out["hmf"]["f6"] = _f6_entry(100 * bM6["F_raw"], 100 * _pick(cons, use, {"ratio": bM6["res_a"]}),
                                     100 * bM6["sig_un_raw"], 100 * _pick(cons, use, {"ratio": bM6["sig_pair_a"]}), use)
    return out


def summarise(data: dict) -> dict:
    """RMS over the ranges of the paper's table (per cent, or h^-2 Mpc^2 for r^2 xi).

    ``after_rms_raw_reference`` is the residual against the raw mean of F5 realisations 6-100 on the hybrid bins
    (the figure and ``after_rms`` use that mean after the control)."""
    rms = lambda v: float(np.sqrt(np.nanmean(np.asarray(v) ** 2)))  # noqa: E731
    out = {"release": data["release"], "recipe": data.get("recipe"), "xi_hh_log10_nbar": data["xi_hh"]["log10_nbar"],
           "vel_form": data.get("vel_form", "ratio"), "vel_scaled_offset_code": data.get("vel_scaled_offset_code"),
           "units": {"pk_mm": "per cent", "xi_mm": "r^2 xi [h^-2 Mpc^2]", "xi_hh": "r^2 xi [h^-2 Mpc^2]",
                     "xi_hh_pct": "per cent of |xi| of F5 realisations 6-100",
                     "m10": "per cent", "c20": "per cent", "c02": "per cent", "hmf": "per cent"}}
    for stat, ranges in RANGES.items():
        d = data[stat]
        out[stat] = {}
        for lo, hi in ranges:
            m = d["use"] & (d["x"] >= lo - 1e-9) & (d["x"] < hi - 1e-9) & np.isfinite(d["corr"])
            s = {"n_bins": int(m.sum()), "before_rms": rms(d["raw"][m]), "after_rms": rms(d["corr"][m]),
                 "error_mean": float(np.mean(d["band_corr"][m])),
                 "after_max_over_error": float(np.max(np.abs(d["corr"][m]) / d["band_corr"][m]))}
            if "corr_raw_ref" in d:
                s["after_rms_raw_reference"] = rms(d["corr_raw_ref"][m])
            if "corr_ratio" in d:       # the velocity dispersions: the ratio of release v2 beside the scaled offset
                s["after_rms_ratio"] = rms(d["corr_ratio"][m])
                s["error_mean_ratio"] = float(np.mean(d["band_corr_ratio"][m]))
            f6 = d.get("f6")
            if f6 is not None:
                m6 = f6["use"] & (d["x"] >= lo - 1e-9) & (d["x"] < hi - 1e-9) & np.isfinite(f6["corr"])
                if "corr_ratio" in f6:
                    s["after_rms_ratio_f6"] = rms(f6["corr_ratio"][m6])
                s.update({"n_bins_f6": int(m6.sum()), "before_rms_f6": rms(f6["raw"][m6]), "after_rms_f6": rms(f6["corr"][m6]),
                          "error_mean_f6": float(np.mean(f6["band_corr"][m6])),
                          "after_max_over_error_f6": float(np.max(np.abs(f6["corr"][m6]) / f6["band_corr"][m6]))})
                both = m & m6
                if both.any():      # the F6 bands against the drawn (F5) ones
                    s["band_raw_f6_over_f5"] = float(np.mean(f6["band_raw"][both] / d["band_raw"][both]))
                    s["band_corr_f6_over_f5"] = float(np.mean(f6["band_corr"][both] / d["band_corr"][both]))
            out[stat][f"{lo:g}-{hi:g}"] = s
    return out


def panel(fig, spec, d, *, xlabel, ylabel, xscale="log", xlim=None, ylim=None, tag=None, legend=False):
    """One statistic: raw above, corrected below, on one y range (it shows the drop in the noise)."""
    sub = spec.subgridspec(2, 1, hspace=0.0)
    axr, axc = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    x, m = d["x"], d["use"]
    xs = np.where(m, x, np.nan)
    f6 = d.get("f6")
    for ax, y, band, key in ((axr, d["raw"], d["band_raw"], "raw"), (axc, d["corr"], d["band_corr"], "corr")):
        yy = np.where(m, y, np.nan)
        bb = np.where(m, band, np.nan)
        ax.fill_between(xs, -bb, bb, color=C_BAND, lw=0, zorder=-2)
        ax.axhline(0.0, color="k", lw=0.7, zorder=-1)
        if f6 is not None:                       # the F6 suite under the F5 curve (they coincide in places)
            m6 = f6["use"]
            ax.plot(np.where(m6, x, np.nan), np.where(m6, f6[key], np.nan), "-", color=C_F6, lw=1.2, zorder=2)
        ax.plot(xs, yy, "-", color=C_F5, lw=1.2, zorder=3)
        ax.set_xscale(xscale)
        if xlim is not None:
            ax.set_xlim(*xlim)
    if legend and f6 is not None:
        from matplotlib.lines import Line2D
        axr.legend([Line2D([], [], color=C_F5, lw=1.2), Line2D([], [], color=C_F6, lw=1.2)], ["F5", "F6"],
                   loc="upper right", fontsize=9, handlelength=2.0, borderaxespad=0.3, labelspacing=0.2)
    if ylim is not None:
        axr.set_ylim(*ylim)
        axc.set_ylim(*ylim)
    axr.tick_params(labelbottom=False)
    axc.set_xlabel(xlabel)
    axr.set_ylabel(ylabel)                       # one label for the pair, centred on their boundary
    axr.yaxis.set_label_coords(-0.21, 0.0)
    box = dict(fc="white", ec="none", alpha=0.85, pad=1.0)
    axr.text(0.04, 0.9, r"raw", transform=axr.transAxes, va="top", fontsize=10, color=C_LABEL, bbox=box)
    axc.text(0.04, 0.9, r"corrected", transform=axc.transAxes, va="top", fontsize=10, color=C_LABEL, bbox=box)
    if tag is not None:
        axr.set_title(tag, fontsize=12, pad=4)
    return axr, axc


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="v1", help="the halocat correction release")
    p.add_argument("--out", default=os.path.join(_HERE, "plots", "noise_reduction_f5.pdf"))
    p.add_argument("--cache", default=None,
                   help="pickle of the computed data: read if it exists, else written (redraw without recomputing)")
    p.add_argument("--no-f6", dest="with_f6", action="store_false", help="leave the F6 suite out (the F5-only figure)")
    p.add_argument("--vel-form", choices=("scaled_offset", "ratio"), default="scaled_offset",
                   help="c20 (and c02): the scaled offset "
                        "or release v2's ratio")
    p.add_argument("--r-scale", choices=("linear", "log"), default="linear",
                   help="x axis of the four separation panels (linear by default: the offsets sit beyond 40 Mpc/h)")
    args = p.parse_args(argv)

    if args.cache and os.path.exists(args.cache):
        with open(args.cache, "rb") as f:
            data = pickle.load(f)
        if data["release"] != release_identity(load_release(args.tag)[0]):
            raise SystemExit(f"{args.cache} was computed from another release; delete it to recompute")
        if data.get("with_f6", False) != args.with_f6:
            raise SystemExit(f"{args.cache} was computed {'with' if data.get('with_f6') else 'without'} F6; delete it to recompute")
        if data.get("vel_form", "ratio") != args.vel_form:
            raise SystemExit(f"{args.cache} was computed with the {data.get('vel_form', 'ratio')} velocity form; delete it to recompute")
    else:
        data = build_data(args.tag, with_f6=args.with_f6, vel_form=args.vel_form)
        if args.cache:
            with open(args.cache, "wb") as f:
                pickle.dump(data, f)
    summary = summarise(data)
    print(json.dumps({k: v for k, v in summary.items() if k != "release"}, indent=1))

    fig = plt.figure(figsize=(10.5, 7.6))
    outer = fig.add_gridspec(2, 3, hspace=0.34, wspace=0.40)
    lab_k = r"$k\ [h\,\mathrm{Mpc}^{-1}]$"
    lab_r = r"$r\ [h^{-1}\,\mathrm{Mpc}]$"
    lab_r2 = r"$r^2\Delta\xi\ [h^{-2}\,\mathrm{Mpc}^2]$"
    panel(fig, outer[0, 0], data["pk_mm"], xlabel=lab_k, ylabel=r"$\Delta P_{\rm mm}/P_{\rm mm}\ (\%)$",
          xlim=(6e-3, 6.0), ylim=(-25, 25), tag=r"$P_{\rm mm}$", legend=True)
    r_lo = 0.0 if args.r_scale == "linear" else 2.0
    rs = dict(xscale=args.r_scale)
    panel(fig, outer[0, 1], data["xi_mm"], xlabel=lab_r, ylabel=lab_r2,
          xlim=(r_lo, 150.0), ylim=(-6, 6), tag=r"$\xi_{\rm mm}$", **rs)
    dh = data["xi_hh"]
    panel(fig, outer[0, 2], dh, xlabel=lab_r, ylabel=lab_r2, xlim=(r_lo, XI_HH_RMAX),
          ylim=(-4.5, 4.5),
          tag=rf"$\xi_{{\rm hh}},\ \log_{{10}}\bar n={dh['log10_nbar']:.1f}$", **rs)
    panel(fig, outer[1, 0], data["m10"], xlabel=lab_r, ylabel=r"$\Delta m_{10}/|m_{10}|\ (\%)$",
          xlim=(r_lo, 153.0), ylim=(-6, 6), tag=r"$m_{10}$", **rs)
    panel(fig, outer[1, 1], data["c20"], xlabel=lab_r, ylabel=r"$\Delta c_{20}/c_{20}\ (\%)$",
          xlim=(r_lo, 153.0), ylim=(-1.2, 1.2), tag=r"$c_{20}$", **rs)
    panel(fig, outer[1, 2], data["hmf"], xlabel=r"$\log_{10}M\ [h^{-1}\,\mathrm{M}_\odot]$",
          ylabel=r"$\Delta n/n\ (\%)$", xscale="linear", xlim=(12.45, 15.15),
          ylim=(-11, 11), tag=r"$n(>M)$")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight", pad_inches=0.03)
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print(f"[plot-noise-reduction-f5] wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
