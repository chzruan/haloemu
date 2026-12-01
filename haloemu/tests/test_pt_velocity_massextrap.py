"""The mass extrapolation of the density-threshold PT velocity emulators vel_nbar_pt_m10 / c20 / c02 (LCDM and fRn1, z = 0.25):
ptbackbone's VelThr.predict_levels of 2026-11-18 behind `predict(theta, lg_nbar=[...])`, the keyword of xi_hh_nbar_pt
(transplanted 2026-11-19), in its guarded form of 2026-11-20 (ptbackbone 3bbb57f: the hold per class of pairs, the clip of the
ratio to the edge pair, nothing served beyond lg n = -6.031; record haloemu/campaigns/pt_velocity_massextrap_release_20261119.py).

Light: the copied code and what the entries record, ptbackbone's own predictions reproduced on the default path (the table
emulator; `source/reference_massextrap_<gravity>.npz` of each entry) and from the stored tables of the fiducials with the 33
levels of ptbackbone's test (and that test's served predictions, test_pred_guard_e.npz), the runaway regression at the design
points of ptbackbone's own (fRn1 held-out point 71 first), the properties of the scheme (trained levels are the emulator's own
pairs, the edge pair's value below the hold radius, continuity at the edge), the same b1 as xi_hh_nbar_pt, the dictionary with
the masks `held` and `clipped`, the refusals. No test here runs velocileptors; CAMB is not run either (the stored-table tests give the bias anchor the stored linear
P(k)), except in the one test under HALOEMU_PT_RUNTIME_TEST=1.
Since 2026-11-27 the v5 c20 and c02 emulators of this release are vel_nbar_pt_c20_mixed37 and vel_nbar_pt_c02_mixed37 (the same
trained files); the c20 and c02 cases below test them (the second moments on 59 shells: test_pt_velocity_second_grid59.py).
"""
import copy
import json
import os
import pickle

import numpy as np
import pytest

from haloemu.registry import PKG_ROOT, Registry, _sha256, artifact_dir, artifact_path

Z = 0.25
GRAVITIES = ("LCDM", "fRn1")
MOMENTS = ("m10", "c20", "c02")
#: since 2026-11-23 vel_nbar_pt_m10 is velthr-m10-v6-grid59 on 59 shells (haloemu/tests/test_pt_velocity_m10_grid59.py); the v5 m10
#: emulator of this release lives on as vel_nbar_pt_m10_mixed37 (the same trained file), and the m10 cases below test it
LABELS = {m: f"vel_nbar_pt_{m}_mixed37" for m in MOMENTS}
KEYS = [(m, g) for m in MOMENTS for g in GRAVITIES]
EMULATED = {"LCDM": ("fid", "h87"), "fRn1": ("F5", "h180")}
STORED = {"LCDM": (("stored_fid", "fid"),), "fRn1": (("stored_F5", "F5"), ("stored_F6", "F6"))}
SERVED = {"m10": "slope-4", "c20": "slope-4", "c02": "slope-8"}
R_HOLD_TWO = {"m10": 2.12, "c20": 5.0383, "c02": 5.0383}
CLIP_B = {"m10": (2.771, 3.540), "c20": (3.871, 4.832), "c02": (2.796, 4.245)}
LIMIT = -6.031
#: ptbackbone's tests/test_velthr_extrap.py, RUNAWAY: (moment, gravity, case of the reference, the clip acts there, the form of
#: 2026-11-18 left the interval there), and the other two moments at fRn1 held-out point 71 (no expectation of ptbackbone's)
RUNAWAY = [("c20", "fRn1", "r71", False, True), ("c20", "LCDM", "r87", False, True), ("c20", "fRn1", "t227", True, True),
           ("m10", "fRn1", "t771", True, True), ("c02", "fRn1", "t770", True, True), ("m10", "fRn1", "r71", False, None),
           ("c02", "fRn1", "r71", False, None)]
RTOL = 1e-12            # the same inputs give the same numbers (in fact no difference)


def _src(m, g):
    return os.path.join(artifact_dir(LABELS[m], g, Z), "source")


def _close(a, b, rtol=RTOL):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.array_equal(np.isfinite(a), np.isfinite(b)) and np.allclose(a, b, rtol=rtol, atol=0, equal_nan=True)


@pytest.fixture(scope="module")
def reg():
    registry = Registry()
    if any(registry.entry(lab, g, Z) is None for lab in list(LABELS.values()) + ["xi_hh_nbar_pt", "b_nbar_pt", "tabemu_pt"] for g in GRAVITIES):
        pytest.skip("the pt emulators are not released in this checkout")
    if not os.path.exists(os.path.join(_src("m10", "LCDM"), "reference_massextrap_LCDM.npz")):
        pytest.skip("the mass extrapolation's reference is not in this checkout")
    return registry


@pytest.fixture(scope="module")
def ref():
    """{(moment, gravity): (arrays, record)}: ptbackbone's VelThr.predict_levels, stored with each entry."""
    out = {}
    for m, g in KEYS:
        with np.load(os.path.join(_src(m, g), f"reference_massextrap_{g}.npz")) as a:
            arr = {k: a[k] for k in a.files}
        out[(m, g)] = (arr, json.load(open(os.path.join(_src(m, g), f"reference_massextrap_{g}.json"))))
    return out


@pytest.fixture(scope="module")
def stored():
    """The stored tables of the fiducials (the reference of the release of 2026-11-17) and ptbackbone's linear P(k) of the anchor."""
    tabs = {}
    for m, g in KEYS:
        with np.load(os.path.join(_src(m, g), f"reference_{g}.npz")) as a:
            tabs[(m, g)] = {k: a[k] for k in a.files}
    pk = {}
    for g in GRAVITIES:
        with np.load(os.path.join(artifact_dir("xi_hh_nbar_pt", g, Z), "source", f"reference_{g}.npz")) as a:
            pk[g] = {k: a[k] for k in a.files if k.endswith(("__theta", "__pk_k", "__pk"))}
    return tabs, pk


@pytest.fixture()
def clean_caches():
    from haloemu.properties.pt_backbone import threshold as TH
    TH.clear_threshold_cache()
    yield
    TH.clear_threshold_cache()


def _tables(S, fid):
    pre = f"{fid}__tab_"
    return {k[len(pre):]: v for k, v in S.items() if k.startswith(pre)}


def _twin(S, fid):
    return {q: float(S[f"{fid}__twin_inf_{q}"]) for q in ("lin20", "lin02")} if f"{fid}__twin_inf_lin20" in S else None


def _against(o, R, pre, m):
    new = np.asarray(R[pre + "extrapolated"], bool)
    assert _close(o[m], R[pre + "M"]) and _close(o["b1E"], R[pre + "b1"]) and _close(o["alpha0"], R[pre + "alpha0"])
    assert np.array_equal(o["pair_i"], R[pre + "pair_i"]) and np.array_equal(o["pair_j"], R[pre + "pair_j"])
    assert np.array_equal(o["extrapolated"], new) and np.array_equal(o["not_emulated"], R[pre + "below_floor"])
    assert _close(o["clipped_level_lg_nbar"], R[pre + "clipped_level_lg_nbar"]) and _close(o["lg_mass_cut"], R[pre + "lgM_cut_abundance_matched"])
    assert _close(o["b1E_err_frac"][new], R[pre + "b1_sigma_frac"][new])
    for k in ("held", "clipped"):                                                # the guard's masks, cell by cell
        assert o[k].dtype == bool and o[k].shape == o[m].shape and np.array_equal(o[k], R[pre + k]), k


def _guard_parts(art, th, lg):
    """ptbackbone's tests/test_velthr_extrap.py, _raw_and_edge, on haloemu's copies (the default path): the continuation with the
    served holds and no clip, the form of 2026-11-18 (the uniform hold below 2.12 Mpc/h, no clip), the edge pair's curve, the
    number of new members per pair."""
    from haloemu.properties.pt_backbone import velthr_extrap as VX
    from haloemu.properties.pt_backbone import velthr_predict as VP
    P = art.predictor()
    lg = np.asarray(lg, float)
    c, new = VX.clip_levels(lg, P.lg_nbar, VP.LGN_EXTRAP_MIN)
    tb, tw, src = P._inputs(th, None, None, "emulated")
    b_tr, a0 = P.backbone(th, src)
    b = b_tr[c].copy()
    b[new] = VX.bias_of_levels(P.bias, P.gravity, th, lg[new], source=src)[0]
    kw = dict(tb_twin=tw, clip=False)
    raw, pi, pj, _ = VX.extrapolate(P.sv, th, tb, b, c, new, b_tr, a0, P.G, **kw)
    old = VX.extrapolate(P.sv, th, tb, b, c, new, b_tr, a0, P.G, r_hold=VX.R_HOLD_BASE, **kw)[0]
    edge = VX.extrapolate(P.sv, th, tb, b, c, new, b_tr, a0, P.G, scheme="hold", r_hold=0.0, **kw)[0]
    return raw, old, edge, new[pi].astype(int) + new[pj].astype(int)


# ------------------------------------------------------------------ the copied code, the entries
def test_copied_code_and_constants():
    from haloemu.properties import pt_backbone as PB
    from haloemu.properties.pt_backbone import threshold as TH
    from haloemu.properties.pt_backbone import velocity as V
    from haloemu.properties.pt_backbone import velthr_extrap as VX
    from haloemu.properties.pt_backbone import velthr_predict as VP
    folder = os.path.dirname(PB.__file__)
    assert set(PB.VELOCITY_SOURCE_ADDED_20261119) == {"ptbb/velthr/extrap.py", "ptbb/velthr/predict.py"}
    for rel in PB.VELOCITY_SOURCE_ADDED_20261119:
        text = open(os.path.join(folder, PB.VELOCITY_SOURCE_MODULE[rel])).read()
        assert PB.VELOCITY_SOURCE_SHA256[rel] in text[:4000] and rel in text[:4000] and PB.VELOCITY_EXTRAP_PTBACKBONE_COMMIT in text[:400], rel
        assert not any(ln.lstrip().startswith(("from ptbb", "import ptbb")) for ln in text.split("\n")), rel
    # the guarded form (3bbb57f, not the first copy 2472e67), copied again on 2026-11-23 for the limit per moment (m10 to -7.38) and
    # on 2026-11-25 from ptbackbone master after the independent review of the m10 emulator on the 59 shells
    assert PB.VELOCITY_EXTRAP_PTBACKBONE_COMMIT == PB.VELOCITY_REVIEW_PTBACKBONE_COMMIT == "49ffc07" and PB.VELOCITY_GRID59_PTBACKBONE_COMMIT == "0f0c682"
    assert PB.VELOCITY_EXTRAP_PTBACKBONE_COMMIT_20261120 == "3bbb57f" and set(PB.VELOCITY_SOURCE_ADDED_20261119) <= set(PB.VELOCITY_SOURCE_RECOPIED_20261125)
    assert set(PB.VELOCITY_SOURCE_ADDED_20261119) <= set(PB.VELOCITY_SOURCE_RECOPIED_20261123)
    assert all(PB.VELOCITY_SOURCE_FIRST_COPY_20261119[rel] != PB.VELOCITY_SOURCE_SHA256[rel] for rel in PB.VELOCITY_SOURCE_ADDED_20261119)
    assert dict(VX.SERVED) == SERVED == V.EXTRAP_SERVED and VX.LGN_TOL == V.LEVEL_SNAP_DEX
    assert dict(VX.R_HOLD) == V.R_HOLD == {m: 2.12 for m in MOMENTS} and dict(VX.R_HOLD_TWO) == V.R_HOLD_TWO == R_HOLD_TWO
    assert {m: tuple(v) for m, v in VX.CLIP_B.items()} == V.CLIP_B == CLIP_B
    # c20, c02 (and the kept v5 m10) are served to the validated density and no further; m10 to -7.38; xi_hh keeps its own limit
    assert VP.LGN_EXTRAP_MIN == V.LGN_EXTRAP_MIN == VP.LGN_EXTRAP_VALIDATED == V.LGN_EXTRAP_VALIDATED == LIMIT and TH.LGN_EXTRAP_MIN == -7.5
    assert V.LGN_EXTRAP_MIN_BY_MOMENT == dict(VP.LGN_EXTRAP_MIN_BY_MOMENT) == {"m10": -7.38, "c20": LIMIT, "c02": LIMIT}
    assert V.VelNbarPTC20Emulator.LGN_MIN == V.VelNbarPTC02Emulator.LGN_MIN == V.VelNbarPTM10Mixed37Emulator.LGN_MIN == LIMIT
    assert V.VelNbarPTM10Emulator.LGN_MIN == -7.38 and V.GUARD_LIMITS == {"m10": V.GUARD_LIMITS_M10, "c20": V.GUARD_LIMITS_V5, "c02": V.GUARD_LIMITS_V5}
    text = " ".join(V.GUARD_LIMITS_V5)
    assert all(s in text for s in ("a bound, not a prediction", "nothing is validated below 2.12", "nothing is served beyond lg n = -6.031", "not repaired"))
    text = " ".join(V.GUARD_LIMITS_M10)
    assert all(s in text for s in ("a bound, not a prediction", "nothing is validated below 2.12", "VALIDATED down to lg n = -6.031 only", "CHECKED, NOT VALIDATED",
                                   "share their phases", "not usable", "read `clipped`", "not repaired", "-7.38"))
    assert "away_from_the_fiducials" not in V.EXTRAPOLATION and set(V.EXTRAPOLATION["guard"]) == set(MOMENTS)
    assert issubclass(V._Predictor, VP.VelThr) and V._Predictor.predict_levels is VP.VelThr.predict_levels      # ptbackbone's, not rewritten


@pytest.mark.parametrize("moment,gravity", KEYS)
def test_entries_record_the_extrapolation(reg, moment, gravity):
    from haloemu.properties.pt_backbone import VELOCITY_SOURCE_ADDED_20261119, VELOCITY_SOURCE_SHA256, VELOCITY_TRAINED_SHA256
    entry = reg.entry(LABELS[moment], gravity, Z)
    code = next(d for d in entry["depends"] if "copied code" in d.get("dep_kind", ""))
    assert code["sha256_by_file"] == VELOCITY_SOURCE_SHA256 and set(code["added_20261119_massextrap"]) == set(VELOCITY_SOURCE_ADDED_20261119)
    dep = next(d for d in entry["depends"] if d.get("role") == "acceptance reference (mass extrapolation)")
    assert _sha256(os.path.join(PKG_ROOT, dep["path"])) == dep["sha256"] and dep["path"].endswith(f"reference_massextrap_{gravity}.npz")
    art = reg.load(LABELS[moment], gravity, Z)
    me = art.meta["mass_extrapolation"]
    assert me["scheme"] == SERVED[moment] and me["served_to_lg_nbar"] == me["validated_to_lg_nbar"] == LIMIT and me["guarded_since"] == "2026-11-20"
    assert me["r_hold_Mpc_h"] == {"one_new_member": 2.12, "two_new_members": R_HOLD_TWO[moment]}
    assert me["clip_B"] == {"one_new_member": CLIP_B[moment][0], "two_new_members": CLIP_B[moment][1]} and me["ptbackbone"]["commit"] == "3bbb57f"
    assert "two new members" in me["validated"] and "TWO new members" in me["caveat"] and "unchanged" in me["added"]["emulator_file"]
    assert any("a bound, not a prediction" in x for x in me["limits"]) and any("not repaired" in x for x in me["limits"]) and "-7.5" not in me["what"]
    assert "away_from_the_fiducials" not in me and "test_pred_guard_e.npz" in me["ptbackbone"]["fiducial_reference"]
    acc = entry["accuracy"]["mass_extrapolation"]
    assert acc["scheme"] == SERVED[moment] and acc["reproduction"]["criteria_met"] is True and acc["reproduction"]["default_path"] <= RTOL
    assert acc["served_to_lg_nbar"] == LIMIT and acc["reproduction"]["ptbackbone_commit"] == "3bbb57f" and acc["limits"] == me["limits"]
    # the emulator file is the one of the release before: the trained file inside, and the object pickles to the file's bytes
    assert art.velocity_sha256 == VELOCITY_TRAINED_SHA256[f"<data_root>/velthr/{moment}/v5/emulator/emulator_{gravity}.npz"]
    if (moment, gravity) == ("m10", "LCDM"):
        raw = open(artifact_path(LABELS[moment], gravity, Z), "rb").read()
        assert pickle.dumps(pickle.loads(raw)) == raw
        art.predictor()                                                         # ptbackbone's VelThr is never part of the file
        assert b"_predictor_obj" not in pickle.dumps(art) and "_predictor_obj" not in art.__getstate__()


# ------------------------------------------------------------------ ptbackbone's numbers
def _record_of_20261120_is_kept(new, old):
    """ptbackbone's validity record of the guarded form (3bbb57f, stored with the entries) is still returned key by key. Since
    2026-11-23 (the density limit per moment) the record has more keys (served_to, density_standard, density_status), and for
    m10 two texts go on to speak of the range beyond -6.031 that ptbackbone serves for that moment; the kept v5 m10 label says
    its own limit in served_to_by_this_label."""
    for k, val in old.items():
        assert new[k] == val or (isinstance(val, str) and new[k].startswith(val)), k
    assert {"served_to", "density_standard", "density_status"} <= set(new)
    return True


@pytest.mark.parametrize("moment,gravity", KEYS)
def test_default_path_reproduces_ptbackbone(reg, ref, clean_caches, moment, gravity, monkeypatch):
    """`reg.predict(label, ..., lg_nbar=[...])` with no other keyword is ptbackbone's VelThr(moment, gravity).predict_levels(theta,
    lg_nbar): the tables and the bias anchor from the table emulator, neither CAMB nor velocileptors."""
    from haloemu.properties.pt_backbone import runtime as RT

    def never(*a, **k):
        raise AssertionError("the default path ran the run-time pipeline")
    monkeypatch.setattr(RT, "linear_pk", never)
    monkeypatch.setattr(RT, "lpt_tables", never)
    R, rec = ref[(moment, gravity)]
    lg = R["lg_levels"]
    for case in EMULATED[gravity]:
        o = reg.predict(LABELS[moment], gravity, Z, R[f"{case}__theta"], lg_nbar=lg)
        _against(o, R, f"{case}__{moment}__", moment)
        v = o["validity"]
        assert _record_of_20261120_is_kept(json.loads(json.dumps(v["extrapolation"])), rec["cases"][case]["validity"])      # ptbackbone's record, as data
        assert ("served_to_by_this_label" in v["extrapolation"]) == (moment == "m10")           # the kept v5 m10 stops at -6.031, ptbackbone's m10 at -7.38
        assert v["route_selection"]["tables"] == "emulated" and v["theory_inputs"]["anchor_linear_pk"] == "the table emulator tabemu_pt"
        assert v["lg_nbar_extrapolation_floor"] == LIMIT and v["pairs"] == {**v["pairs"], "n_pairs": 36, "n_with_a_new_member": 26, "n_with_two_new_members": 10}
        # the dictionary
        assert o[moment].shape == (36, 37) and o["cube"].shape == (8, 8, 37) and o["moment"] == moment and o["kind"] == "bin averages"
        assert np.array_equal(o["cube"], np.swapaxes(o["cube"], 0, 1), equal_nan=True) and np.array_equal(o["cube"][o["pair_i"], o["pair_j"]], o[moment], equal_nan=True)
        assert o["extrapolated"].tolist() == [False] * 4 + [True] * 4 and o["levels"].tolist() == [32, 29, 18, 5, -1, -1, -1, -1]
        assert np.array_equal(o["lg_nbar"], lg) and np.isnan(o["lg_mass_cut"][:4]).all() and np.all(np.diff(o["lg_mass_cut"][[4, 5, 6, 7]]) > 0)
        assert np.all(np.diff(o["b1E"][3:]) > 0) and np.all(o["b1E_err_frac"] > 0) and len(o["pair_keys"]) == 36
        assert lg[-1] == LIMIT and v["extrapolation"]["extrapolation"] is True and v["extrapolation"]["beyond_validated_density"] == [False] * 8
        assert SERVED[moment] in v["extrapolation"]["scheme"] and "2.12" in v["extrapolation"]["not_validated"]
        # the guard: the masks, ptbackbone's record of it, haloemu's summary with the limits
        nn = o["extrapolated"][o["pair_i"]].astype(int) + o["extrapolated"][o["pair_j"]].astype(int)
        want = ((nn == 1)[:, None] & (o["r"] < 2.12)[None]) | ((nn == 2)[:, None] & (o["r"] < R_HOLD_TWO[moment])[None])
        assert np.array_equal(o["held"], want) and not o["held"][nn == 0].any() and not (o["held"] & o["clipped"]).any()
        gd = v["extrapolation_guard"]
        assert gd["hold_below_Mpc_h"] == {"one_new_member": 2.12, "two_new_members": R_HOLD_TWO[moment]} and gd["n_held_cells"] == int(want.sum())
        assert gd["clip_B"] == {"one_new_member": CLIP_B[moment][0], "two_new_members": CLIP_B[moment][1]}
        assert gd["n_clipped_cells"] == v["extrapolation"]["n_clipped_cells"] == int(o["clipped"].sum()) and "bounded" in v["extrapolation"]
        assert any("a bound, not a prediction" in x for x in gd["limits"]) and "extrapolation_caveats" not in v
        assert not ({"M_PT", "M_ref", "nuisance"} & set(o))                              # an extrapolated moment is not a composition
        assert np.array_equal(np.isnan(o[moment]), o["not_emulated"])


@pytest.mark.parametrize("moment,gravity", KEYS)
def test_stored_tables_reproduce_ptbackbone_and_its_test(reg, ref, stored, clean_caches, moment, gravity):
    """`predict_from_tables` on the stored tables of the fiducials (the CAMB anchor) with the 33 levels of ptbackbone's test: its
    predict_levels on its stored tables, and the served predictions its test scored (test_pred_guard_e.npz, the guarded form's
    fiducial reference, stored as float32). No fiducial cell is clipped."""
    from haloemu.properties.pt_backbone import threshold as TH
    R, rec = ref[(moment, gravity)]
    tabs, pk = stored
    S = tabs[(moment, gravity)]
    art = reg.load(LABELS[moment], gravity, Z)
    for case, fid in STORED[gravity]:
        th = R[f"{case}__theta"]
        assert np.array_equal(th, S[f"{fid}__theta"]) and rec["cases"][case]["tables"].startswith("stored")
        TH.set_anchor_from_linear_pk(art.state, th, pk[gravity][f"{fid}__pk_k"], pk[gravity][f"{fid}__pk"])     # ptbackbone's CAMB spectrum, no CAMB run
        o = art.predict_from_tables(th, _tables(S, fid), twin_linear=_twin(S, fid), lg_nbar=R["lgn33"])
        pre = f"{case}__{moment}__"
        _against(o, R, pre, moment)
        served = R[pre + "test_pred_served"].astype(float)
        assert o[moment].shape == served.shape == (561, 37) and np.array_equal(np.isfinite(o[moment]), np.isfinite(served))
        assert np.allclose(o[moment], served, rtol=2e-6, atol=0, equal_nan=True)
        assert rec["what"].count("test_pred_guard_e.npz") == 1 and not o["clipped"].any() and o["validity"]["extrapolation"]["n_clipped_cells"] == 0
        assert o["held"].sum() == (775 if moment == "m10" else 820)          # 155 pairs x 5 bins below 2.12; + 15 pairs x 3 bins below 5.04
        assert o["extrapolated"].tolist() == [False] * 28 + [True] * 5 and o["validity"]["route_selection"]["tables"] == "given"
        assert o["validity"]["theory_inputs"]["anchor_linear_pk"] == "CAMB" and o["validity"]["extrapolation"]["beyond_validated_density"] == [False] * 33
        # the 406 trained pairs among the 561 are the emulator's own (the stored reference of the release of 2026-11-17)
        base = art.predict_from_tables(th, _tables(S, fid), twin_linear=_twin(S, fid))
        row = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(o["pair_i"], o["pair_j"]))}
        sel = np.array([row[(int(a), int(b))] for a, b in zip(base["pair_i"], base["pair_j"])])
        assert _close(o[moment][sel], base[moment]) and _close(base[moment], S[f"{fid}__M"])
        assert np.array_equal(base["extrapolated"], np.zeros(28, bool)) and np.isnan(base["lg_mass_cut"]).all()
        assert base["validity"]["extrapolation"]["extrapolation"] is False and "M_PT" in base
        assert base["held"].shape == base["clipped"].shape == (406, 37) and not base["held"].any() and not base["clipped"].any()


# ------------------------------------------------------------------ the runaway of the unguarded form, guarded
@pytest.mark.parametrize("moment,gravity,case,clips,old_outside", RUNAWAY)
def test_runaway_regression(reg, ref, clean_caches, moment, gravity, case, clips, old_outside):
    """Away from the fiducials, on the default path with the 33 levels of ptbackbone's runaway regression (first fRn1 held-out
    point 71, where the form of 2026-11-18 gave c20 of a pair of two new members 83 times the edge pair's value): every array is
    ptbackbone's, `held` and `clipped` cell by cell; the ratio to the edge pair is inside [1 / B, B] at r > 2.12 Mpc/h, with the
    edge pair's sign; `clipped` marks exactly the cells where the continuation (same holds, no clip) is outside; the old form
    left the interval where ptbackbone's test says, and every such cell is now held or clipped."""
    from haloemu.properties.pt_backbone import velthr_extrap as VX
    R, rec = ref[(moment, gravity)]
    th, lg = R[f"{case}__theta"], R["lgn33"]
    assert rec["cases"][case]["tables"].startswith("emulated (runaway") and rec["cases"][case]["levels"] == "lgn33"
    o = reg.predict(LABELS[moment], gravity, Z, th, lg_nbar=lg)
    _against(o, R, f"{case}__{moment}__", moment)                              # held and clipped among them
    assert _record_of_20261120_is_kept(json.loads(json.dumps(o["validity"]["extrapolation"])), rec["cases"][case]["validity"])
    assert o["validity"]["route_selection"]["tables"] == "emulated" and o["extrapolated"].tolist() == [False] * 28 + [True] * 5
    art = reg.load(LABELS[moment], gravity, Z)
    raw, old, edge, nn = _guard_parts(art, th, lg)
    r = o["r"]
    B = np.broadcast_to(np.where(nn == 2, CLIP_B[moment][1], CLIP_B[moment][0])[:, None], raw.shape)
    sel = (nn > 0)[:, None] & (r > 2.12)[None] & np.isfinite(edge) & (edge != 0)

    def outside(M):
        with np.errstate(invalid="ignore", divide="ignore"):
            q = M / edge
            return sel & np.isfinite(q) & ((q > B * (1 + 1e-9)) | (q < (1 - 1e-9) / B))

    assert (nn == 1).sum() == 140 and (nn == 2).sum() == 15 and sel.sum() > 3500
    assert not outside(o[moment]).any()                                         # bounded, the sign included
    with np.errstate(invalid="ignore", divide="ignore"):
        q = (o[moment] / edge)[sel]
    assert q.min() >= (1 - 1e-9) / CLIP_B[moment][1] and q.max() <= CLIP_B[moment][1] * (1 + 1e-9)
    held = ((nn == 1)[:, None] & (r < 2.12)[None]) | ((nn == 2)[:, None] & (r < R_HOLD_TWO[moment])[None])
    assert np.array_equal(o["held"], held) and np.array_equal(o[moment][held], edge[held], equal_nan=True)
    free = (nn > 0)[:, None] & ~o["held"] & np.isfinite(raw) & np.isfinite(edge)
    assert np.array_equal(o["clipped"], free & (VX.clip_to_edge(raw, edge, B) != raw))
    assert np.array_equal(o["clipped"] & sel, outside(raw)) and not (o["clipped"] & o["held"]).any()
    assert np.array_equal(o[moment][~o["clipped"]], raw[~o["clipped"]], equal_nan=True)            # untouched elsewhere
    assert bool(o["clipped"].any()) == clips and o["validity"]["extrapolation_guard"]["n_clipped_cells"] == int(o["clipped"].sum())
    if clips:                                                                    # a clipped cell sits at the end of the interval
        with np.errstate(invalid="ignore", divide="ignore"):
            qc = (o[moment] / edge)[o["clipped"]]
        Bc = B[o["clipped"]]
        assert np.all(np.isclose(qc, Bc, rtol=1e-12) | np.isclose(qc, 1 / Bc, rtol=1e-12))
    if old_outside is not None:
        assert bool(outside(old).any()) == old_outside and rec["runaway_expected"][case] == {"clips": clips, "form_of_20261118_outside": old_outside}
        assert np.all((o["held"] | o["clipped"])[outside(old)])                # every cell the old form left the interval in
    two = (nn == 2)[:, None] & (r > 2.12)[None]
    if moment == "m10":                                                         # m10's pairs of two new members are not held above 2.12
        assert not (o["held"] & two).any()
    else:                                                                       # the dispersions' are held below 5.04 (3 bins)
        assert (o["held"] & two).sum() == 15 * 3 and not (o["clipped"] & two).any()
    if (moment, case) == ("c20", "r71"):                                        # the number this transplant's first record reported
        with np.errstate(invalid="ignore", divide="ignore"):
            worst = np.nanmax(np.where(sel & (nn == 2)[:, None], old / edge, np.nan))
        assert 80 < worst < 85 and np.nanmax(np.where(sel & (nn == 2)[:, None], o[moment] / edge, np.nan)) < 1.5


# ------------------------------------------------------------------ the scheme
def test_the_scheme_at_the_lcdm_fiducial(reg, ref, clean_caches):
    """Trained levels give the emulator's own pairs; a new sample takes the joined bias rule and the continuation in ln b1 above
    the hold radius and the edge pair's value below (2.12 Mpc/h; 5.04 for the dispersions' pairs of two new members); continuous
    at the edge; a sparser sample infalls faster."""
    R, _ = ref[("m10", "LCDM")]
    th = R["fid__theta"]
    art = reg.load(LABELS["m10"], "LCDM", Z)
    base = reg.predict(LABELS["m10"], "LCDM", Z, th)
    lgt = art.lg_nbar
    lg = np.array([lgt[3], lgt[27], -5.640, -5.8355, -6.031])
    o = reg.predict(LABELS["m10"], "LCDM", Z, th, lg_nbar=lg)
    pair = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(o["pair_i"], o["pair_j"]))}
    full = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(base["pair_i"], base["pair_j"]))}
    assert o["m10"].shape == (15, 37) and np.array_equal(o["m10"][pair[(0, 1)]], base["m10"][full[(3, 27)]], equal_nan=True)
    assert np.array_equal(o["b1E"][:2], base["b1E"][[3, 27]]) and np.array_equal(o["b1E_err_frac"][:2], base["b1E_err_frac"][[3, 27]])
    low = o["r"] < 2.12
    assert low.sum() == 5
    for k in (2, 3, 4):
        assert np.allclose(o["m10"][pair[(0, k)]][low], base["m10"][full[(3, 27)]][low], rtol=1e-12, atol=0, equal_nan=True)
        assert np.allclose(o["m10"][pair[(k, k)]][low], base["m10"][full[(27, 27)]][low], rtol=1e-12, atol=0, equal_nan=True)
        assert not np.allclose(o["m10"][pair[(0, k)]][~low], base["m10"][full[(3, 27)]][~low], rtol=1e-3, atol=0, equal_nan=True)
        assert np.array_equal(o["held"][pair[(0, k)]], low) and np.array_equal(o["held"][pair[(k, k)]], low)     # m10: 2.12 for both classes
    assert not o["held"][pair[(0, 1)]].any() and not o["held"][pair[(1, 1)]].any() and not o["clipped"].any()   # no fiducial cell is clipped
    # a dispersion: the pairs of two new members hold the edge pair's value below 5.04 Mpc/h, the others below 2.12
    c = reg.predict(LABELS["c20"], "LCDM", Z, th, lg_nbar=lg)
    cb = reg.predict(LABELS["c20"], "LCDM", Z, th)
    low2 = c["r"] < 5.0383
    assert low2.sum() == 8 and np.array_equal(c["held"][pair[(3, 4)]], low2) and np.array_equal(c["held"][pair[(1, 4)]], low)
    assert np.array_equal(c["c20"][pair[(3, 4)]][low2], cb["c20"][full[(27, 27)]][low2], equal_nan=True)
    assert not np.allclose(c["c20"][pair[(3, 4)]][~low2], cb["c20"][full[(27, 27)]][~low2], rtol=1e-3, atol=0, equal_nan=True)
    mid = (o["r"] > 5.0) & (o["r"] < 60)
    assert np.all(o["m10"][pair[(1, 3)]][mid] < o["m10"][pair[(1, 2)]][mid]) and np.all(o["m10"][pair[(1, 2)]][mid] < o["m10"][pair[(1, 1)]][mid])
    e = reg.predict(LABELS["m10"], "LCDM", Z, th, lg_nbar=[lgt[27], lgt[27] - 0.004])
    assert e["extrapolated"].tolist() == [False, True] and np.nanmax(np.abs(e["m10"][1][~low] / e["m10"][0][~low] - 1)) < 0.01
    # all 28 trained levels through lg_nbar: the default call
    allt = reg.predict(LABELS["m10"], "LCDM", Z, th, lg_nbar=lgt)
    assert _close(allt["m10"], base["m10"]) and np.array_equal(allt["not_emulated"], base["not_emulated"]) and not allt["extrapolated"].any()
    assert allt["validity"]["extrapolation"]["extrapolation"] is False and np.array_equal(allt["levels"], base["levels"])
    # the default dictionary says the same things as xi_hh_nbar_pt's
    assert not base["extrapolated"].any() and np.array_equal(base["clipped_level_lg_nbar"], lgt) and np.isnan(base["lg_mass_cut"]).all()
    assert base["validity"]["extrapolation"]["extrapolation"] is False and "-6.031" in base["validity"]["extrapolation"]["validated"]


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_the_bias_of_the_samples_is_the_one_of_xi_hh(reg, ref, clean_caches, gravity):
    """xi_hh_nbar_pt and the velocity emulators see the same b1 for the same samples (the same rule, the same bias file)."""
    from haloemu.properties.pt_backbone.velocity import served_bias_sha256
    R, _ = ref[("m10", gravity)]
    case = EMULATED[gravity][1]
    th, lg = R[f"{case}__theta"], R["lg_levels"]
    x = reg.predict("xi_hh_nbar_pt", gravity, Z, th, lg_nbar=lg)
    b = reg.predict("b_nbar_pt", gravity, Z, th, lg_nbar=lg[4:], extrapolate=True)
    for m in MOMENTS:
        v = reg.predict(LABELS[m], gravity, Z, th, lg_nbar=lg)
        for k in ("b1E", "b1E_err_frac", "lg_mass_cut", "extrapolated", "clipped_level_lg_nbar", "levels", "lg_nbar"):
            assert np.array_equal(v[k], x[k], equal_nan=True), (m, k)
        assert v["alpha0"] == x["alpha0"] and np.array_equal(v["b1E"][4:], b["b1E"]) and np.array_equal(v["pair_i"], x["pair_i"])
        art = reg.load(LABELS[m], gravity, Z)
        assert art.saved().bias_sha256 == served_bias_sha256(gravity) == reg.load("b_nbar_pt", gravity, Z).meta["ptbackbone"]["bias_sha256"]


def test_pairs_and_copies(reg, ref, clean_caches):
    R, _ = ref[("c20", "fRn1")]
    th, lg = R["F5__theta"], R["lg_levels"]
    art = reg.load(LABELS["c20"], "fRn1", Z)
    o = art.predict(th, lg_nbar=lg)
    row = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(o["pair_i"], o["pair_j"]))}
    sub = art.predict(th, lg_nbar=lg, pairs=([0, 3, 5, 7], [3, 5, 5, 6]))
    assert sub["c20"].shape == (4, 37) and sub["pair_keys"] == [(0, 3), (3, 5), (5, 5), (7, 6)]
    for k, key in enumerate([(0, 3), (3, 5), (5, 5), (6, 7)]):
        assert np.array_equal(sub["c20"][k], o["c20"][row[key]], equal_nan=True)
    assert np.isnan(sub["cube"][0, 1]).all() and np.array_equal(sub["cube"][6, 7], sub["cube"][7, 6], equal_nan=True)
    assert sub["validity"]["pairs"]["n_pairs"] == 4 and sub["validity"]["pairs"]["n_with_two_new_members"] == 2
    rows = [row[key] for key in [(0, 3), (3, 5), (5, 5), (6, 7)]]                       # the masks follow the selected pairs
    assert sub["held"].shape == sub["clipped"].shape == (4, 37) and np.array_equal(sub["held"], o["held"][rows])
    assert np.array_equal(sub["clipped"], o["clipped"][rows]) and sub["validity"]["extrapolation_guard"]["n_held_cells"] == int(o["held"][rows].sum())
    assert "nonpositive_dispersion" in o["validity"] and o["validity"]["route_selection"]["fR_velocity_route"] == "F1za"
    assert np.array_equal(art.predict(th, lg_nbar=lg, extrapolate=True)["c20"], o["c20"], equal_nan=True)
    dense = art.predict(th, pairs=([0, 27], [27, 27]))                                # pairs of the 28 trained levels, no lg_nbar
    full = art.predict(th)
    assert dense["c20"].shape == (2, 37) and np.array_equal(dense["c20"][0], full["c20"][27], equal_nan=True) and dense["M_PT"].shape == (2, 37)
    o["r"] *= 0.0                                                                     # the returned arrays are copies
    o["lg_nbar"] *= 0.0
    again = art.predict(th, lg_nbar=lg)
    assert np.all(again["r"] > 0) and np.array_equal(again["lg_nbar"], lg) and np.all(art.lg_nbar < 0)


# ------------------------------------------------------------------ the refusals
def test_refusals(reg, ref, stored, clean_caches, monkeypatch):
    from haloemu.properties.pt_backbone import tabemu as TE
    from haloemu.properties.pt_backbone import velocity as V
    from haloemu.properties.pt_backbone.thrbias import RangeError
    R, _ = ref[("m10", "LCDM")]
    th = R["fid__theta"]
    art = reg.load(LABELS["m10"], "LCDM", Z)
    edge = float(art.lg_nbar[-1])
    with pytest.raises(ValueError, match="inside the trained range but not one of the 28 trained levels"):       # ptbackbone's refusal
        art.predict(th, lg_nbar=[-3.05])
    for bad in (-6.04, -6.5, -7.0, -7.6):                                                                         # ptbackbone's refusal
        with pytest.raises(ValueError, match="below the sparsest density served"):
            art.predict(th, lg_nbar=[edge, bad])
    for m, g in KEYS:                                                                                             # every entry refuses -6.04
        a = reg.load(LABELS[m], g, Z)
        with pytest.raises(ValueError, match=r"below the sparsest density served \(-6\.031\)"):
            a.predict(ref[(m, g)][0]["fid__theta" if g == "LCDM" else "F5__theta"], lg_nbar=[-6.04])
    for good in (-6.031, -6.033):                                                # the limit itself, and inside its 0.003 dex tolerance
        ok = art.predict(th, lg_nbar=[edge, good])
        assert ok["m10"].shape == (3, 37) and ok["extrapolated"].tolist() == [False, True]
        assert ok["validity"]["extrapolation"]["beyond_validated_density"] == [False, False]
    x = reg.predict("xi_hh_nbar_pt", "LCDM", Z, th, lg_nbar=[edge, -7.5])       # xi_hh keeps its own limit
    assert x["extrapolated"].tolist() == [False, True] and np.isfinite(x["b1E"]).all()
    with pytest.raises(ValueError, match="not one of the 28 trained levels"):
        art.predict(th, lg_nbar=[-2.0])
    with pytest.raises(RangeError, match="extrapolate=False"):
        art.predict(th, lg_nbar=[edge, -6.0], extrapolate=False)
    assert art.predict(th, lg_nbar=[art.lg_nbar[0], edge], extrapolate=False)["m10"].shape == (3, 37)             # nothing to extrapolate
    with pytest.raises(ValueError, match="finite"):
        art.predict(th, lg_nbar=[np.nan])
    with pytest.raises(ValueError, match="pairs must index"):
        art.predict(th, lg_nbar=[edge, -6.0], pairs=([0], [2]))
    with pytest.raises(NotImplementedError):
        art.predict(th, lg_nbar=[edge, -6.0], return_var=True)
    with pytest.raises(ValueError, match="tables must be"):
        art.predict(th, lg_nbar=[edge, -6.0], tables="stored")
    from haloemu.properties.pt_backbone import threshold as TH
    tabs, pk = stored
    c02 = reg.load(LABELS["c02"], "fRn1", Z)
    S = tabs[("c02", "fRn1")]
    TH.set_anchor_from_linear_pk(c02.state, S["F5__theta"], pk["fRn1"]["F5__pk_k"], pk["fRn1"]["F5__pk"])       # no CAMB run for the range check
    with pytest.raises(ValueError, match="twin_linear"):                                                          # an f(R) dispersion needs the twin
        c02.predict_from_tables(S["F5__theta"], _tables(S, "F5"), lg_nbar=[edge, -6.0])
    # a theta outside the design: RangeError before the table emulator is read
    def never(*a, **k):
        raise AssertionError("the table emulator was read for a theta outside the design")
    monkeypatch.setattr(TE, "released", never)
    with pytest.raises(RangeError):
        art.predict(np.r_[0.5, th[1:]], lg_nbar=[edge, -6.0])
    monkeypatch.undo()
    # ptbackbone's refusal of a velocity file trained against another bias emulator than the one served
    other = copy.copy(art.saved())
    other.bias_sha256 = "0" * 64
    with pytest.raises(RuntimeError, match="trained against another bias emulator"):
        V._Predictor("m10", "LCDM", saved=other, grid=art._grid_dict(), bias_state=art.state, label="test")
    assert art.predictor() is art.predictor() and art.predictor().sv is art.saved()


# ------------------------------------------------------------------ the run-time source (slow)
@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("HALOEMU_PT_RUNTIME_TEST") != "1",
                    reason="one run-time prediction (CAMB, velocileptors; about a minute): set HALOEMU_PT_RUNTIME_TEST=1")
def test_runtime_source_at_a_held_out_point(reg, ref, clean_caches):
    """`tables="runtime"` with new samples: its trained pairs are the run-time default's, and the default (the table emulator)
    differs from it by the table emulator's small error only."""
    R, _ = ref[("m10", "LCDM")]
    th, lg = R["h87__theta"], R["lg_levels"]
    for m in MOMENTS:
        run = reg.predict(LABELS[m], "LCDM", Z, th, lg_nbar=lg, tables="runtime")
        base = reg.predict(LABELS[m], "LCDM", Z, th, tables="runtime")
        fast = reg.predict(LABELS[m], "LCDM", Z, th, lg_nbar=lg)
        assert run["validity"]["route_selection"]["tables"] == "runtime" and run["validity"]["theory_inputs"]["anchor_linear_pk"] == "CAMB"
        full = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(base["pair_i"], base["pair_j"]))}
        assert _close(run[m][0], base[m][full[(0, 0)]]) and _close(run[m][3], base[m][full[(0, 27)]])
        assert np.array_equal(np.isfinite(run[m]), np.isfinite(fast[m])) and 0 < np.abs(fast["b1E"] / run["b1E"] - 1).max() < 1e-4
        scale = np.maximum(np.abs(run[m]), 0.02 * np.nanmax(np.abs(run[m]), axis=1, keepdims=True))
        e = np.abs(fast[m] - run[m]) / scale
        assert np.nanmax(e) < 0.05 and np.sqrt(np.nanmean(e ** 2)) < 5e-3, m
