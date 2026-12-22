"""The mass-bin velocity labels ``vel_massbin_*`` at any true redshift from 0.25 to 1.00 (2026-12-21; record
analysis/vel_massbin_redshift_20261221_v1/README.md): the recipe of z = 0.25 (``vel_massbin.convert``, not changed) on the
threshold velocity labels, ``xi_hh_nbar_pt`` and ``hmf`` at the redshift asked for.

Light (the default theory tables; one gravity model per run keeps a run below 5 minutes and 8 GB: ``-k LCDM``, ``-k fRn1``,
``-k "not LCDM and not fRn1"``): a label at a trained redshift and at an interpolated one equals the recipe called directly with
the labels loaded at that redshift; what the result says about itself; z = 0.25 answers as before; the range; the refusals
that remain; the 37-shell labels and the other recipes stay at z = 0.25. No comparison with simulations here: that is
ptbackbone's test of 2026-12-21 (scripts/z_massbin_velocity_test.py), quoted in ``vel_massbin.ACCURACY_REDSHIFT``.
"""
import re

import numpy as np
import pytest

from haloemu.properties import vel_massbin as VB
from haloemu.registry import Registry

Z = {0.25: 0.25384, 0.50: 0.5053892936713436, 0.75: 0.7481906227055, 1.00: 0.9989605405189299}
THETA = {"LCDM": [0.31, 0.68, 0.965, 0.80], "fRn1": [0.31, 0.68, 0.965, 0.80, -5.5]}       # inside the limits accuracy is quoted in
EDGES = np.array([12.9, 13.2, 13.5, 13.8, 14.1, 14.4])          # 0.3 dex; the top edges are beyond the trained samples at these redshifts
#: (gravity, redshift): a trained redshift and an interpolated one per gravity model
CASES = [("LCDM", Z[0.75]), ("LCDM", 0.62), ("fRn1", Z[1.00]), ("fRn1", 0.40)]
#: one label of each order, and a central one that reads four moments of one threshold call
MOMENTS = ("m10", "c20", "m30", "c40")
NODE_LABELS = ("vel_nbar_pt_m10_node", "vel_nbar_pt_msum_mdif_node", "vel_nbar_pt_m30_m12_node", "vel_nbar_pt_m40_m22_m04_node",
               "xi_hh_nbar_pt_node", "hmf_node")


@pytest.fixture(scope="module")
def reg():
    registry = Registry()
    if (any(registry.entry(lab, g, k) is None for lab in NODE_LABELS for g in THETA for k in (0.50, 0.75, 1.00))
            or registry.entry("vel_massbin_m10", "LCDM", 0.25) is None):
        pytest.skip("the emulators of the redshifts 0.50, 0.75, 1.00 are not released in this checkout")
    return registry


def _direct(reg, gravity, z, moment, **kw):
    """Today's recipe called directly with the labels loaded at the redshift."""
    arts = {m: reg.load(VB.SOURCES[moment][m], gravity, z) for m in VB.needs(moment)}
    return VB.convert(arts, reg.load("xi_hh_nbar_pt", gravity, z), reg.load("hmf", gravity, z), THETA[gravity], moment=moment, **kw)


# ------------------------------------------------------------------ the labels at other redshifts
@pytest.mark.parametrize("gravity,z", CASES)
def test_label_is_the_recipe_on_the_labels_of_that_redshift(reg, gravity, z):
    trained = min(abs(z - v) for v in Z.values()) < 2e-3
    for moment in MOMENTS:
        label = f"vel_massbin_{moment}"
        out = reg.predict(label, gravity, z, THETA[gravity], edges=EDGES, allow_unvalidated=True)
        ref = _direct(reg, gravity, z, moment, edges=EDGES, allow_unvalidated=True)
        # every array of the recipe, identical; nothing is added to the arrays or taken away
        arrays = sorted(k for k, v in ref.items() if isinstance(v, np.ndarray))
        assert arrays == sorted(k for k, v in out.items() if isinstance(v, np.ndarray)) and moment in arrays and "status" in arrays
        for k in arrays:
            assert out[k].dtype == ref[k].dtype and np.array_equal(out[k], ref[k], equal_nan=ref[k].dtype.kind == "f"), (moment, k)
        nb = EDGES.size - 1
        assert out[moment].shape == (nb, nb, 59) and np.isfinite(out[moment]).sum() > 0.6 * out[moment].size
        assert np.array_equal(out[moment], np.swapaxes(out[moment], 0, 1), equal_nan=True)
        # the top edges are sparser than the trained samples: served by the threshold labels' continuation, marked by the status
        assert out["edge_extrapolated"][-1] and not out["edge_extrapolated"][0] and out["validity"]["n_edges_extrapolated"] >= 1
        assert out["validity"]["mass_function_continuation_used"] is True                  # the mass function is trained to 10^14.2 there
        assert set(np.unique(out["status"])) <= {0, 1, 2, 3, 4} and (out["status"][0, 0, out["r"] >= VB.R_SMALL] == 0).all()
        # the default: the cells the status hides are empty, every other cell is the same number
        masked = reg.predict(label, gravity, z, THETA[gravity], edges=EDGES)
        hide = (out["status"] == 2) | ((out["status"] == 3) & (moment == "m10"))
        assert np.all(np.isnan(masked[moment][hide])) and np.array_equal(masked[moment][~hide], out[moment][~hide], equal_nan=True)
        assert np.array_equal(masked[moment], _direct(reg, gravity, z, moment, edges=EDGES)[moment], equal_nan=True)
        # what the result says about itself: the redshift asked for, the trained redshifts used, the record of these redshifts
        assert out["redshift"] == z and out["gravity"] == gravity and out["route"] == "pt_threshold_velocity_massbin"
        assert out["moment"] == moment and out["units"] == VB.UNITS[moment] and out["definition"] == VB.DEFINITION[moment]
        assert out["from_redshifts"] == ([min(Z.values(), key=lambda v: abs(v - z))] if trained else list(Z.values()))
        assert out["method"] == VB.redshift_method(out["from_redshifts"])
        assert ("the emulators of this redshift" in out["method"]) == trained and ("interpolated in the scale factor" in out["method"]) != trained
        v = out["validity"]
        assert v["accuracy"] == VB.ACCURACY_REDSHIFT and v["accuracy"] != VB.ACCURACY_BY_MOMENT[moment] and v["record"] == VB.RECORD_REDSHIFT
        assert v["redshift"] == z and v["from_redshifts"] == out["from_redshifts"] and v["redshift_method"] == out["method"]
        assert v["status_labels"] == {int(k): t for k, t in VB.STATUS_LABELS_REDSHIFT.items()} and v["unvalidated_cells"] == "returned"
        assert v["limits"] == VB.LIMITS_REDSHIFT and v["limits"]["quoted_inside"] == VB.ACCURACY_LIMITS
        assert v["mass_function"]["trained_log10M_max"] == 14.2 and v["mass_function"]["redshift"] == z
        assert v["inputs"]["velocity"] == [VB.SOURCES[moment][m] for m in VB.needs(moment)]
        assert set(v["threshold_emulators"]) == set(v["inputs"]["velocity"]) | {"xi_hh_nbar_pt"}
        for key in ("method", "interpolant", "pair_weights", "trained_lg_nbar_window", "lg_nbar_extrapolation_floor", "n_cells_guard_flagged",
                    "n_cells_checked_not_validated", "n_cells_zero_pair_corner", "extrapolation"):
            assert v[key] == ref["validity"][key], key                                   # the entries of the recipe that hold at any redshift
        assert "hmf_dependency" not in out                                               # no entry of the label at this redshift
        if moment == "c40":                                                             # the sign marks and their note are the recipe's
            assert v["sign_marks"] == VB.SIGN_MARKS_NOTE and v["n_cells_c40_not_positive"] == int(out["c40_not_positive"].sum())
    # the recipe called through the module's own helper is the same thing
    un = VB.predict_unregistered(reg, gravity, THETA[gravity], moment="m10", redshift=z, edges=EDGES, allow_unvalidated=True)
    lab = reg.predict("vel_massbin_m10", gravity, z, THETA[gravity], edges=EDGES, allow_unvalidated=True)
    assert np.array_equal(un["m10"], lab["m10"], equal_nan=True) and un["validity"]["accuracy"] == VB.ACCURACY_REDSHIFT and un["redshift"] == z


def test_every_label_answers_between_the_redshifts(reg):
    z, th = 0.88, THETA["LCDM"]
    for moment in VB.ALL_MOMENTS:
        out = reg.predict(f"vel_massbin_{moment}", "LCDM", z, th, edges=[13.0, 13.4, 13.8])
        assert out[moment].shape == (2, 2, 59) and out["redshift"] == z and len(out["from_redshifts"]) == 4
        ok = out["r"] >= VB.R_SMALL
        assert np.all(np.isfinite(out[moment][:, :, ok])) and out["validity"]["accuracy"] == VB.ACCURACY_REDSHIFT
    assert len(VB.ALL_MOMENTS) == 13
    m10 = reg.predict("vel_massbin_m10", "LCDM", z, th, edges=[13.0, 13.4, 13.8])["m10"]
    assert np.all(m10[:, :, ok] < 0)                                                     # infall
    c20 = reg.predict("vel_massbin_c20", "LCDM", z, th, edges=[13.0, 13.4, 13.8])        # the bins' m10 inside c20 is the m10 label's
    assert np.array_equal(c20["m10"][:, :, ok], m10[:, :, ok]) and np.all(c20["c20"][:, :, ok] > 0)


def test_what_the_record_of_another_redshift_says():
    """The texts of a result away from z = 0.25: the test numbers of these redshifts, what was not tested, the step at z = 0.2558,
    the meaning of the status codes; not the z = 0.25 statements."""
    acc = VB.ACCURACY_REDSHIFT
    for phrase in ("Away from z = 0.25", "0.529", "0.748", "0.999", "F5 at z = 0.748", "boxes 6-55", "2-5 | 5-20 | 20-60 Mpc/h", "NOT TESTED",
                   "F6", "60.9 Mpc/h", VB.ACCURACY_LIMITS, "0.21 | 0.13 | 0.21", "52 | 7.2 | 0.44", "enlargement"):
        assert phrase in acc, phrase
    assert acc not in VB.ACCURACY_BY_MOMENT.values() and VB.RECORD_REDSHIFT.startswith("analysis/vel_massbin_redshift_20261221_v1/")
    lim = VB.LIMITS_REDSHIFT
    assert set(lim) >= {"quoted_inside", "densities", "step_at_z0.2558", "refused", "not_tested"}
    assert "-7.378" in lim["densities"] and "-6.031" in lim["densities"] and "measured" in lim["densities"]
    assert "0.2558" in lim["step_at_z0.2558"] and "c20" in lim["step_at_z0.2558"]
    assert "runtime" in lim["refused"] and "return_var" in lim["refused"]
    assert set(VB.STATUS_LABELS_REDSHIFT) == set(VB.STATUS_LABELS) and VB.STATUS_LABELS_REDSHIFT != VB.STATUS_LABELS
    for text in (acc, " ".join(map(str, lim.values())), " ".join(VB.STATUS_LABELS_REDSHIFT.values()), VB.redshift_method([0.5]),
                 VB.redshift_method([0.25, 0.5, 0.75, 1.0])):
        assert not re.search(r"artefact|artifact|ablation|provenance", text)
        assert "2026-11-23" not in text and "three fiducials" not in text                # the z = 0.25 checks are not claimed here


class _Art:
    """Stands in for a loaded emulator: with or without the trained redshifts it answers from."""

    def __init__(self, from_redshifts=None, redshift=0.25):
        self.redshift, self.coord, self.meta = redshift, [12.5, 14.2], {"representation": "a stand-in", "record": "none"}
        if from_redshifts is not None:
            self.from_redshifts = from_redshifts


def test_record_is_rewritten_away_from_z025_only():
    """``for_redshift`` leaves a result alone when the emulators are those released at z = 0.25 (they name no trained redshifts)
    and writes the record of the redshift when they do; the arrays are never touched."""
    def result():
        return {"moment": "m10", "m10": np.arange(4.0), "redshift": 0.6, "route": "pt_threshold_velocity_massbin",
                "validity": {"accuracy": VB.ACCURACY_BY_MOMENT["m10"], "record": "x", "status_labels": dict(VB.STATUS_LABELS),
                             "seed_treatment": "z = 0.25 text", "unvalidated_cells": "returned", "n_cells_guard_flagged": 3}}
    a = result()
    assert VB.for_redshift(a, {"m10": _Art()}, _Art(), _Art(), moment="m10") is a and a["validity"] == result()["validity"]
    assert "from_redshifts" not in a and "method" not in a
    zs = [0.25384, 0.5053892936713436, 0.7481906227055, 0.9989605405189299]
    b = VB.for_redshift(result(), {"m10": _Art(zs, 0.6)}, _Art(zs, 0.6), _Art(redshift=0.6), moment="m10")
    assert np.array_equal(b["m10"], np.arange(4.0)) and b["redshift"] == 0.6 and b["from_redshifts"] == zs
    assert "interpolated in the scale factor" in b["method"] and b["route"] == "pt_threshold_velocity_massbin"
    v = b["validity"]
    assert v["accuracy"] == VB.ACCURACY_REDSHIFT and v["record"] == VB.RECORD_REDSHIFT and v["n_cells_guard_flagged"] == 3
    assert v["status_labels"] == {int(k): t for k, t in VB.STATUS_LABELS_REDSHIFT.items()} and v["seed_treatment"] != "z = 0.25 text"
    assert v["mass_function"] == {"redshift": 0.6, "representation": "a stand-in", "trained_log10M_max": 14.2, "record": "none"}
    one = VB.for_redshift(result(), {"m10": _Art([zs[2]], 0.6)}, _Art([zs[2]], 0.6), _Art(redshift=0.6), moment="m10")
    assert one["from_redshifts"] == [zs[2]] and "the emulators of this redshift" in one["method"]
    with pytest.raises(RuntimeError, match="do not answer from the same trained redshifts"):
        VB.for_redshift(result(), {"m10": _Art([zs[1]], 0.6)}, _Art(zs, 0.6), _Art(redshift=0.6), moment="m10")


# ------------------------------------------------------------------ z = 0.25 as before
def test_z025_is_the_released_recipe(reg):
    th = THETA["LCDM"]
    for moment in ("m10", "c20", "c12", "m04"):
        label = f"vel_massbin_{moment}"
        a = reg.predict(label, "LCDM", 0.25, th)
        assert a["redshift"] == 0.25 and "from_redshifts" not in a and "method" not in a
        assert a["validity"]["accuracy"] == VB.ACCURACY_BY_MOMENT[moment] and "redshift" not in a["validity"] and "limits" not in a["validity"]
        assert a["validity"]["status_labels"] == {int(k): t for k, t in VB.STATUS_LABELS.items()} and "mass_function" not in a["validity"]
        assert a["hmf_dependency"]["property"] == "hmf"
        ref = VB.convert({m: reg.load(VB.SOURCES[moment][m], "LCDM", 0.25) for m in VB.needs(moment)}, reg.load("xi_hh_nbar_pt", "LCDM", 0.25),
                         reg.load("hmf", "LCDM", 0.25), th, moment=moment)
        assert np.array_equal(a[moment], ref[moment], equal_nan=True) and a["validity"]["record"] == ref["validity"]["record"]
        for z in (0.2538, 0.246, 0.2549):                                                # within the registry's tolerance of the label 0.25
            b = reg.predict(label, "LCDM", z, th)
            assert np.array_equal(a[moment], b[moment], equal_nan=True) and b["redshift"] == 0.25
            assert b["validity"]["accuracy"] == VB.ACCURACY_BY_MOMENT[moment]
    # the entries of the labels are those of z = 0.25 and nothing was added at another redshift
    for g in THETA:
        for moment in VB.ALL_MOMENTS:
            e = reg.entry(f"vel_massbin_{moment}", g, 0.25)
            assert e["kind"] == "derived" and [d["property"] for d in e["depends"]] == [f"vel_nbar_pt_{moment}", "xi_hh_nbar_pt", "hmf"]
            for k in (0.50, 0.75, 1.00):
                assert reg.entry(f"vel_massbin_{moment}", g, k) is None


# ------------------------------------------------------------------ the range and the refusals
def test_redshift_range(reg):
    from haloemu.properties.pt_backbone import threshold_redshift as TZ
    from haloemu.registry import RECIPES_AT_REDSHIFT, VEL_RECIPES_AT_REDSHIFT
    th = THETA["LCDM"]
    assert VEL_RECIPES_AT_REDSHIFT == tuple(f"vel_massbin_{m}" for m in VB.ALL_MOMENTS) and RECIPES_AT_REDSHIFT == ("xi_hh_massbin",)
    for z in (0.1, 0.20, 0.2449, 1.0005, 1.05, 1.5):                                  # outside 0.25-1.00: the error of the threshold labels
        for moment in ("m10", "c20", "m30", "c40"):
            with pytest.raises(TZ.RedshiftNotServed, match=f"vel_massbin_{moment} is served from z = 0.25 to 1.0") as exc:
                reg.predict(f"vel_massbin_{moment}", "LCDM", z, th)
            assert isinstance(exc.value, FileNotFoundError) and isinstance(exc.value, ValueError)
        with pytest.raises(TZ.RedshiftNotServed, match="vel_massbin_c02 is served from z = 0.25 to 1.0"):
            VB.predict_unregistered(reg, "fRn1", THETA["fRn1"], moment="c02", redshift=z)
    edges = [13.0, 13.4, 13.8]
    assert reg.predict("vel_massbin_m10", "LCDM", 1.0, th, edges=edges)["redshift"] == 1.0            # z = 1.00 itself is served
    # 0.255 to 0.2558: the velocity and xi emulators of z = 0.25 still answer (as for the threshold labels), with the record of a
    # redshift away from 0.25
    o = reg.predict("vel_massbin_m10", "LCDM", 0.2556, th, edges=edges)
    assert o["redshift"] == 0.2556 and o["from_redshifts"] == [Z[0.25]] and o["validity"]["accuracy"] == VB.ACCURACY_REDSHIFT


def test_refusals_that_remain(reg):
    th, z = THETA["LCDM"], 0.62
    with pytest.raises(NotImplementedError, match="no predictive variance"):
        reg.predict("vel_massbin_m10", "LCDM", z, th, return_var=True)
    with pytest.raises(ValueError, match="not served at this redshift"):                 # only the fast theory tables, as the threshold labels
        reg.predict("vel_massbin_m10", "LCDM", z, th, tables="runtime")
    with pytest.raises(ValueError, match="not served at this redshift"):
        reg.predict("vel_massbin_c20", "LCDM", Z[0.75], th, tables="runtime")
    with pytest.raises(TypeError):                                                       # no keyword of the threshold labels is taken
        reg.predict("vel_massbin_m10", "LCDM", z, th, continuation="rule")
    with pytest.raises(ValueError, match="ONE cosmology"):
        reg.predict("vel_massbin_m10", "LCDM", z, [th, th])
    with pytest.raises(ValueError, match="log10M outside"):                              # below the trained masses of the mass function
        reg.predict("vel_massbin_m10", "LCDM", z, th, edges=[12.4, 12.8])
    with pytest.raises(ValueError, match="sparser than the sparsest density the velocity emulators serve"):
        reg.predict("vel_massbin_m10", "LCDM", z, th, edges=[14.0, 15.2])
    with pytest.raises(ValueError):                                                      # a cosmology outside the training design
        reg.predict("vel_massbin_m10", "LCDM", z, [0.5, 0.7, 0.965, 0.8])
    # the 37-shell labels and the other recipes built on the threshold labels stay at z = 0.25
    for label in ("vel_nbar_pt_m10_mixed37", "vel_nbar_pt_c20_mixed37", "vel_nbar_pt_c02_mixed37"):
        for zz in (z, Z[0.75]):
            with pytest.raises(FileNotFoundError, match="kept at z = 0.25 only"):
                reg.predict(label, "LCDM", zz, th)
        # (the public release leaves out the 37-shell emulators; where they are released, they are still there)
        assert reg.entry(label, "LCDM", 0.25) is None or reg.load(label, "LCDM", 0.25).r.size == 37
    for label in ("b_nbar", "xi_hh_nbar"):
        with pytest.raises(FileNotFoundError, match="released at z = 0.25 only"):
            reg.predict(label, "LCDM", z, th)


def test_registry_without_the_new_entries(tmp_path):
    """Where the emulators of the other redshifts are not released, another redshift is reported missing as it always was."""
    scratch = Registry(root=str(tmp_path))
    for z, tag in ((0.6, "z0.60"), (1.5, "z1.50")):
        with pytest.raises(FileNotFoundError, match=f"no artifact for vel_nbar_pt_m10/LCDM/{tag}"):
            scratch.predict("vel_massbin_m10", "LCDM", z, [0.3, 0.7, 0.965, 0.8])
        with pytest.raises(FileNotFoundError, match=f"no artifact for vel_nbar_pt_c40/LCDM/{tag}"):
            VB.predict_unregistered(scratch, "LCDM", [0.3, 0.7, 0.965, 0.8], moment="c40", redshift=z)
