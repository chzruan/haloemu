"""``vel_nbar_pt_m10`` since 2026-11-23: ptbackbone's velthr-m10-v6-grid59 on halocat's 59 grid59 shells (LCDM and fRn1, z = 0.25), with
the straight-line correction of the large scales (``far_line``) and the mass extrapolation down to lg n = -7.38 (validated to -6.031
only); the kept v5 m10 emulator ``vel_nbar_pt_m10_mixed37``; ``vel_massbin_m10`` on the 59 shells with its status 4. Released by
haloemu/campaigns/pt_velocity_m10_grid59_release_20261123.py; record analysis/pt_velocity_m10_grid59_release_20261123_v1/.

Released again on 2026-11-25 after the independent review of that emulator (haloemu/campaigns/pt_velocity_m10_review_20261125.py;
record analysis/pt_velocity_m10_review_20261125_v1/): no value inside the minimum pair separation of the requested cosmology (the
keys ``inside_r_min`` and ``r_c``), the edge pair's large-scale correction for a pair with a sample beyond the trained edge, one
large-scale correction for both gravities (the fRn1 file carries the LCDM emulator's coefficients).

The reference is ptbackbone's own ``VelThr`` on the grid59 emulator (master, commit 49ffc07), stored with each entry:
source/reference_<gravity>.npz, tags ``m10`` (the file with the correction) and ``m10plain`` (without).
"""
import hashlib
import json
import os
import pickle

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
from haloemu.registry import PKG_ROOT, Registry, artifact_dir, artifact_path  # noqa: E402

Z = 0.25
GRAVITIES = ("LCDM", "fRn1")
LABEL, KEPT = "vel_nbar_pt_m10", "vel_nbar_pt_m10_mixed37"
EMULATED = {"LCDM": ("fid", "h87"), "fRn1": ("F5", "F6", "h180")}
CLIP = {"LCDM": "r87", "fRn1": "t771"}
STORED = {"LCDM": "stored_fid", "fRn1": "stored_F5"}
TAGS = {"m10": {}, "m10plain": {"far_line": False}}
NOT_EMULATED = {"LCDM": 1571, "fRn1": 1607}        # the emulator's own empty cells: a fixed set, the same at every cosmology
FAR_LINE = (43.0, -0.01230958273720841, -0.004554819910410407, 0.0004441457592278945)     # the LCDM emulator's coefficients, for both gravities
FIDUCIALS = {"LCDM": ("fid",), "fRn1": ("F5", "F6")}
#: cells returned inside the fiducial's own minimum pair separation (halocat's mask of its fiducial product): none for LCDM and F6;
#: F5 at most a pair's first shell (the f(R) mass function is not in the abundance-matched cut). Until 2026-11-25: 593 / 680 / 557
INSIDE_OWN_MASK_LIMIT = {"fid": 0, "F5": 120, "F6": 0}
CHECKED = "checked, accepted by the user 2026-11-23 (NOT validated)"
RTOL = 1e-12            # the same inputs give the same numbers (in fact no difference)


def _released(*labels):
    """The labels released in this checkout. The public release leaves out the superseded 37-shell velocity emulators
    (the ``_mixed37`` labels); the checks that need them run only where they are released."""
    registry = Registry()
    return tuple(lab for lab in labels if registry.entry(lab, "LCDM", Z) is not None)


def _need_mixed37():
    if len(_released(KEPT, "vel_nbar_pt_c20_mixed37", "vel_nbar_pt_c02_mixed37")) < 3:
        pytest.skip("the 37-shell velocity emulators (the _mixed37 labels) are not released in this checkout")


def _sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _close(a, b, rtol=RTOL):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.array_equal(np.isfinite(a), np.isfinite(b)) and np.allclose(a, b, rtol=rtol, atol=0, equal_nan=True)


@pytest.fixture(scope="module")
def reg():
    registry = Registry()
    if any(registry.entry(lab, g, Z) is None for lab in (LABEL,) for g in GRAVITIES):
        pytest.skip("the grid59 m10 emulator is not released in this checkout")
    if registry.load(LABEL, "LCDM", Z).r.size != 59:
        pytest.skip("vel_nbar_pt_m10 is not the grid59 emulator in this checkout")
    return registry


@pytest.fixture(scope="module")
def ref():
    out = {}
    for g in GRAVITIES:
        src = os.path.join(artifact_dir(LABEL, g, Z), "source")
        with np.load(os.path.join(src, f"reference_{g}.npz")) as a:
            out[g] = ({k: a[k] for k in a.files}, json.load(open(os.path.join(src, f"reference_{g}.json"))))
    return out


def _levels_equal(o, R, pre):
    new = np.asarray(R[pre + "extrapolated"], bool)
    assert _close(o["m10"], R[pre + "M"]) and _close(o["b1E"], R[pre + "b1"]) and float(o["alpha0"]) == float(R[pre + "alpha0"])
    for a, b in (("pair_i", "pair_i"), ("pair_j", "pair_j"), ("extrapolated", "extrapolated"), ("not_emulated", "below_floor"), ("held", "held"),
                 ("clipped", "clipped")):
        assert np.array_equal(o[a], R[pre + b]), a
    assert _close(o["clipped_level_lg_nbar"], R[pre + "clipped_level_lg_nbar"]) and _close(o["lg_mass_cut"], R[pre + "lgM_cut_abundance_matched"])
    assert _close(o["b1E_err_frac"][new], R[pre + "b1_sigma_frac"][new])
    assert np.array_equal(o["inside_r_min"], R[pre + "inside_r_min"]) and _close(o["r_c"], R[pre + "r_c"])


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_entry_and_loading(reg, gravity):
    from haloemu.properties import pt_backbone as PB
    from haloemu.properties.pt_backbone import velocity as V
    entry = reg.entry(LABEL, gravity, Z)
    art = reg.load(LABEL, gravity, Z)
    assert entry["kind"] == "trained" and isinstance(art, V.VelNbarPTM10Emulator) and art.MOMENT == "m10" and art.GRID_NAME == "grid59"
    assert art.meta["versions"] == {"bias": {"LCDM": "thr-v2.1", "fRn1": "thr-v2.3"}[gravity], "velocity": "velthr-m10-v6-grid59"}
    assert art.r.size == 59 and art.r_edges.size == 60 and art.lg_nbar.size == 28 and len(art.pair_keys) == 406
    assert abs(art.r_edges[0] - 0.5) < 1e-12 and abs(art.r_edges[-1] - 153.3116) < 1e-3 and int((art.r < 2.12).sum()) == 13
    assert abs(art.r_edges[13] - 2.2334) < 1e-3 and np.allclose(np.diff(art.r_edges[40:]), 5.4375, atol=1e-3)
    st = art.settings
    assert st.version == "velthr-m10-v6-grid59" and st.velocity_grid == "grid59" and st.seed_release == "vel59-ratio-v1" and len(st.far_line) == 4
    key = f"<data_root>/velthr/m10/v6-grid59/emulator/{PB.VELOCITY_M10_SERVED_FILE[gravity]}"
    assert PB.VELOCITY_M10_SERVED_FILE == {"LCDM": "emulator_LCDM_line.npz", "fRn1": "emulator_fRn1_line_lcdm.npz"}
    stored = sorted(f for f in os.listdir(os.path.join(artifact_dir(LABEL, gravity, Z), "source")) if f.startswith("emulator_"))
    assert stored == [PB.VELOCITY_M10_SERVED_FILE[gravity]]                                          # the file served, and no other
    trained = next(d for d in entry["depends"] if str(d.get("external", "")).startswith(f"ptbackbone {key}"))
    assert _sha256(os.path.join(PKG_ROOT, trained["path"])) == trained["sha256"] == PB.VELOCITY_TRAINED_SHA256[key] == art.velocity_sha256
    code = next(d for d in entry["depends"] if "velocity code copied" in str(d.get("external", "")))
    assert code["sha256_by_file"] == PB.VELOCITY_SOURCE_SHA256 and code["ptbackbone_commit"] == PB.VELOCITY_REVIEW_PTBACKBONE_COMMIT == "49ffc07"
    assert set(PB.VELOCITY_SOURCE_RECOPIED_20261125) == {"ptbb/velthr/predict.py", "ptbb/velthr/extrap.py", "ptbb/velthr/settings.py"}
    assert sorted(d.get("gravity", gravity) for d in entry["depends"] if d.get("property") == "tabemu_pt") == sorted({gravity, "LCDM"})
    folder = os.path.dirname(PB.__file__)
    for rel in PB.VELOCITY_SOURCE_RECOPIED_20261123:
        text = open(os.path.join(folder, PB.VELOCITY_SOURCE_MODULE[rel])).read()
        commit = "49ffc07" if rel in PB.VELOCITY_SOURCE_RECOPIED_20261125 else "0f0c682"            # three files copied again after the review
        assert PB.VELOCITY_SOURCE_SHA256[rel] in text[:4000] and commit in text[:400] and PB.VELOCITY_SOURCE_RECOPIED_20261123[rel] != PB.VELOCITY_SOURCE_SHA256[rel]
        assert PB.VELOCITY_SOURCE_RECOPIED_20261125.get(rel) != PB.VELOCITY_SOURCE_SHA256[rel]
        assert not any(ln.lstrip().startswith(("from ptbb", "import ptbb")) for ln in text.split("\n")), rel
    m = art.meta
    assert m["radial_grid"]["n_shells"] == 59 and "are on the same 59 grid59 shells" in m["radial_grid"]["note"]       # the note recorded again 2026-11-27 and "reviewed independently on 2026-11-25" in m["review"]
    differ = ["argv", "settings"] if gravity == "LCDM" else ["argv", "far_line_source", "settings"]
    assert m["far_line"]["files"]["without"]["stored"] is False and m["far_line"]["files"]["without"]["compared"]["arrays_that_differ"] == differ
    assert ("served_until_20261125" in m["far_line"]["files"]) is (gravity == "fRn1") and "1.2-1.6 times the combined noise" in m["far_line"]["standing"]
    assert m["seed_treatment"]["release"].endswith("vel59-ratio-v1") and m["replaces"]["kept_as"] == KEPT and m["release"]["date"] == "2026-11-25"
    assert [x["date"] for x in m["previous_releases"]] == ["2026-11-23"] and "0.95 r_c" in m["minimum_separation"]["rule"]
    a = m["accuracy_statement"]
    assert {"fiducials_as_served", "fiducials_own_tables", "fiducials_beyond_52", "far_line_standing", "omega_m_trend", "not_emulated"} <= set(a)
    assert "as served by default" not in json.dumps(a) and "AS SERVED" in a["fiducials_as_served"] and "OWN theory tables" in a["fiducials_own_tables"]
    assert "not a measured accuracy" in a["fiducials_beyond_52"] and "best case of the design" in a["omega_m_trend"] and "two kinds" in a["not_emulated"]
    assert ("held_out_dense_class" in a) is (gravity == "fRn1")
    me = m["mass_extrapolation"]
    assert me["served_to_lg_nbar"] == -7.38 and me["validated_to_lg_nbar"] == -6.031 and list(me["density_standard"]) == ["validated", CHECKED, "refused"]
    assert "NOT validated" in me["checked"] and "13 shells" in me["r_hold_Mpc_h"]["on_grid59"] and "2.4-3.1" in me["validated"]
    acc = entry["accuracy"]
    assert acc["reproduction"]["criteria_met"] is True and acc["reproduction"]["default_path"] == 0.0 and acc["reproduction"]["ptbackbone_commit"] == "49ffc07"
    assert set(acc["fiducial_median_pair_pct_by_zone"]) >= {"as_served", "own_tables"}
    assert [p for p in reg.check()["problems"] if "vel_" in p.get("key", "")] == []


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_the_v5_emulator_is_kept_for_the_mass_bin_c20(reg, gravity):
    _need_mixed37()
    from haloemu.properties import pt_backbone as PB
    from haloemu.properties.pt_backbone import velocity as V
    kept = reg.load(KEPT, gravity, Z)
    assert isinstance(kept, V.VelNbarPTM10Mixed37Emulator) and kept.GRID_NAME == "mixed37" and kept.r.size == 37 and kept.settings.far_line == ()
    want = PB.VELOCITY_TRAINED_SHA256[f"<data_root>/velthr/m10/v5/emulator/emulator_{gravity}.npz"]
    assert kept.velocity_sha256 == want == _sha256(os.path.join(artifact_dir(KEPT, gravity, Z), "source", f"emulator_{gravity}.npz"))
    assert kept.meta["versions"]["velocity"] == "velthr-m10-v5" and "NOT the current m10" in kept.meta["kept"]["why"] and kept.LGN_MIN == -6.031
    # since 2026-11-27 vel_massbin_c20 reads the second moments on 59 shells (vel_nbar_pt_c20, with m10 from vel_nbar_pt_m10), not KEPT
    assert [d["property"] for d in reg.entry("vel_massbin_c20", gravity, Z)["depends"]] == ["vel_nbar_pt_c20", "xi_hh_nbar_pt", "hmf"]
    raw = open(artifact_path(KEPT, gravity, Z), "rb").read()
    assert pickle.dumps(pickle.loads(raw)) == raw
    th = np.r_[0.3089, 0.6774, 0.9667, 0.827914, [-5.0] * (gravity == "fRn1")]
    assert kept.predict(th)["m10"].shape == (406, 37) and reg.load("vel_nbar_pt_c20_mixed37", gravity, Z).r.size == 37
    with pytest.raises(ValueError, match="below the sparsest density served"):
        kept.predict(th, lg_nbar=[kept.lg_nbar[-1], -6.04])


@pytest.mark.parametrize("gravity,tag", [(g, t) for g in GRAVITIES for t in TAGS])
def test_default_path_reproduces_ptbackbone(reg, ref, gravity, tag):
    R, info = ref[gravity]
    art = reg.load(LABEL, gravity, Z)
    for case in EMULATED[gravity]:
        th, pre = R[f"{case}__theta"], f"{case}__{tag}__"
        p = reg.predict(LABEL, gravity, Z, th, **TAGS[tag])
        assert p["m10"].shape == (406, 59) and p["cube"].shape == (28, 28, 59) and p["r"].size == 59 and "59 grid59 shells" in p["r_convention"]
        assert _close(p["m10"], R[pre + "p_M"]) and _close(p["M_PT"], R[pre + "p_pt"]) and _close(p["M_ref"], R[pre + "p_ref"])
        assert _close(p["nuisance"], R[pre + "p_nuis"]) and np.array_equal(p["not_emulated"], R[pre + "p_below_floor"]) and _close(p["b1E"], R[pre + "p_b1"])
        assert np.array_equal(p["inside_r_min"], R[pre + "p_inside_r_min"]) and _close(p["r_c"], R[pre + "p_r_c"])
        assert p["validity"]["far_line"]["applied"] is (tag == "m10") and p["validity"]["theory_inputs"]["tables"] == "emulated"
        o = art.predict(th, lg_nbar=R["lg_levels_m10"], **TAGS[tag])
        _levels_equal(o, R, pre)
        assert o["m10"].shape == (55, 59) and "M_PT" not in o
        want = info["cases"][case]["validity"][tag]
        assert json.loads(json.dumps(o["validity"]["extrapolation"])) == want                     # ptbackbone's record, unchanged
        assert o["beyond_validated"].tolist() == [False] * 7 + [True] * 3 == want["beyond_validated_density"]
        assert o["density_status"] == ["trained"] * 4 + ["validated"] * 3 + [CHECKED] * 3
    case = "fid" if gravity == "LCDM" else "F5"
    assert int(reg.predict(LABEL, gravity, Z, R[f"{case}__theta"])["not_emulated"].sum()) == NOT_EMULATED[gravity]


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_far_line(reg, ref, gravity):
    """The straight-line correction is on by default; far_line=False composes without it and differs only where the hand-over
    lets M_PT in; only the m10 emulator takes the keyword."""
    R, _ = ref[gravity]
    th = R["fid__theta" if gravity == "LCDM" else "F5__theta"]
    art = reg.load(LABEL, gravity, Z)
    on, on2, off = art.predict(th), art.predict(th, far_line=True), art.predict(th, far_line=False)
    assert np.array_equal(on["m10"], on2["m10"], equal_nan=True)
    r, taper = on["r"], art.settings.taper
    assert tuple(taper) == (60.0, 80.0) and art.settings.far_line[0] == 43.0
    assert np.array_equal(on["m10"][:, r < taper[0]], off["m10"][:, r < taper[0]], equal_nan=True)
    far = r > taper[1]
    both = np.isfinite(on["m10"][:, far]) & np.isfinite(off["m10"][:, far])
    assert both.all() and np.all(on["m10"][:, far] != off["m10"][:, far])
    assert np.nanmax(np.abs(on["m10"][:, far] / off["m10"][:, far] - 1)) < 0.05                    # a correction of a few per cent
    assert np.array_equal(on["M_PT"], off["M_PT"], equal_nan=True) and np.array_equal(on["M_ref"], off["M_ref"], equal_nan=True)
    f = on["validity"]["far_line"]
    assert f["applied"] is True and off["validity"]["far_line"]["applied"] is False and f["r0_Mpc_h"] == 43.0 and set(f["coefficients"]) == {"c0", "c1", "c2"}
    assert f["held_out"]["with"]["52-130"] > f["held_out"]["without"]["52-130"] and f["held_out"]["with"]["130-152.7"] < f["held_out"]["without"]["130-152.7"]
    art.predictor(False)
    assert not {"_saved_plain", "_predictor_plain", "_predictor_obj"} & set(art.__getstate__()) and art.__getstate__()["_saved_obj"] is None
    for label in _released("vel_nbar_pt_c20", "vel_nbar_pt_c02", "vel_nbar_pt_c20_mixed37", "vel_nbar_pt_c02_mixed37", KEPT):
        with pytest.raises(ValueError, match="far_line is a keyword of vel_nbar_pt_m10"):
            reg.predict(label, gravity, Z, th, far_line=False)
    with pytest.raises(ValueError, match="True or False"):
        art.predict(th, far_line=0.5)


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_density_limits_and_what_is_validated(reg, ref, gravity):
    """m10 is served to lg n = -7.38 and says which part is validated; the kept v5 c20 and c02 stop at -6.031."""
    from haloemu.properties.pt_backbone import velocity as V
    from haloemu.properties.pt_backbone import velthr_predict as VP
    R, _ = ref[gravity]
    th = R["fid__theta" if gravity == "LCDM" else "F5__theta"]
    art = reg.load(LABEL, gravity, Z)
    edge = float(art.lg_nbar[-1])
    o = art.predict(th, lg_nbar=[edge, -6.031, -6.64, -7.38])
    assert o["extrapolated"].tolist() == [False, True, True, True] and o["beyond_validated"].tolist() == [False, False, True, True]
    v, x = o["validity"], o["validity"]["extrapolation"]
    assert v["lg_nbar_extrapolation_floor"] == -7.38 and v["lg_nbar_validated_floor"] == -6.031 and "vel59-ratio-v1" in v["seed_treatment"]
    assert x["density_status"] == ["trained", "validated", CHECKED, CHECKED] and "-7.38" in x["served_to"]
    assert VP.VALIDATED_GRID59["m10"]["line"] in x["validated"] and VP.VALIDATED["m10"] in x["validated"]      # this emulator's test, v5's beside it
    assert x["checked"] == VP.CHECKED["m10"] + VP.CHECKED_GRID59["m10"] and "not a validation" in x["checked"] and "10-23 % rms" in x["not_validated"]
    g = v["extrapolation_guard"]
    assert g["limits"] == list(V.GUARD_LIMITS_M10) and "NOT validated" in g["beyond_validated_density"] and v["pairs"]["n_with_a_member_beyond_the_validated_density"] == 7
    small = o["r"] < 2.12
    assert small.sum() == 13 and np.array_equal(o["held"][1:], np.tile(small, (9, 1))) and not o["held"][0].any()
    plain = art.predict(th, lg_nbar=[edge, -6.031], far_line=False)["validity"]["extrapolation"]["validated"]
    assert VP.VALIDATED_GRID59["m10"]["plain"] in plain and "without the straight-line correction" in plain
    base = art.predict(th)["validity"]
    assert base["extrapolation"]["extrapolation"] is False and "2.4-3.1" in base["extrapolation"]["validated"] and "NOT validated" in base["extrapolation"]["checked"]
    for bad in (-7.384, -7.39, -7.5):
        with pytest.raises(ValueError, match="below the sparsest density served"):
            art.predict(th, lg_nbar=[edge, bad])
    assert art.predict(th, lg_nbar=[edge, -7.382])["m10"].shape == (3, 59)                          # within the 0.003 dex of the levels
    for m in [m for m in ("c20", "c02") if _released(f"vel_nbar_pt_{m}_mixed37")]:
        a = reg.load(f"vel_nbar_pt_{m}_mixed37", gravity, Z)
        with pytest.raises(ValueError, match="below the sparsest density served"):
            a.predict(th, lg_nbar=[edge, -6.04])
        ok = a.predict(th, lg_nbar=[edge, -6.031])
        assert ok[m].shape == (3, 37) and "beyond_validated" not in ok and ok["validity"]["lg_nbar_extrapolation_floor"] == -6.031
        assert ok["validity"]["extrapolation_guard"]["limits"] == list(V.GUARD_LIMITS_V5) and "v2-velslope" in ok["validity"]["seed_treatment"]
    with pytest.raises(ValueError, match="not one of the 28 trained levels"):
        art.predict(th, lg_nbar=[-3.05])
    with pytest.raises(V.RangeError):
        art.predict(np.r_[0.5, th[1:]], lg_nbar=[edge, -7.0])


@pytest.mark.parametrize("gravity,tag", [(g, t) for g in GRAVITIES for t in TAGS])
def test_the_clip_away_from_the_fiducials(reg, ref, gravity, tag):
    """A design point where the guard's clip acts, the 28 trained levels and five sparser ones to -7.38: ptbackbone's numbers, and
    the guard's statements on them."""
    from haloemu.properties.pt_backbone import velocity as V
    R, _ = ref[gravity]
    case = CLIP[gravity]
    lg = R["lg_levels_33"]
    o = reg.predict(LABEL, gravity, Z, R[f"{case}__theta"], lg_nbar=lg, **TAGS[tag])
    _levels_equal(o, R, f"{case}__{tag}__")
    assert o["m10"].shape == (561, 59) and int(o["clipped"].sum()) == {"LCDM": 44, "fRn1": 431}[gravity] == o["validity"]["extrapolation"]["n_clipped_cells"]
    new, pi, pj, r, M = o["extrapolated"], o["pair_i"], o["pair_j"], o["r"], o["m10"]
    has = new[pi] | new[pj]
    assert np.array_equal(o["held"], has[:, None] & (r < 2.12)[None, :]) and not o["clipped"][~has].any() and not o["clipped"][:, r < 2.12].any()
    row = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(pi, pj))}
    E = np.array([M[row[(min(a, 27), min(b, 27))]] for a, b in zip(pi, pj)])                         # the edge pair's curve
    B = np.where(new[pi] & new[pj], V.CLIP_B["m10"][1], V.CLIP_B["m10"][0])[:, None] * np.ones_like(M)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = M / E
    free = has[:, None] & (r >= 2.12)[None, :] & np.isfinite(q)
    assert np.all(q[free] <= B[free] * (1 + 1e-9)) and np.all(q[free] >= (1 - 1e-9) / B[free])
    ok = o["held"] & ~o["inside_r_min"]              # a new sample has its own minimum pair separation, larger than its edge pair's
    assert np.array_equal(M[ok], E[ok], equal_nan=True) and np.all(np.isnan(M[o["inside_r_min"]]))


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_given_tables_reproduce_ptbackbone(reg, ref, gravity):
    R, _ = ref[gravity]
    case = STORED[gravity]
    pre = f"{case}__m10__tab_"
    tabs = {k[len(pre):]: v for k, v in R.items() if k.startswith(pre)}
    assert tabs["T_Xi10"].shape[-1] == 59
    art = reg.load(LABEL, gravity, Z)
    for tag, kw in TAGS.items():
        p = art.predict_from_tables(R[f"{case}__theta"], tabs, **kw)
        assert _close(p["m10"], R[f"{case}__{tag}__p_M"]) and _close(p["M_PT"], R[f"{case}__{tag}__p_pt"]) and p["validity"]["theory_inputs"]["tables"] == "given"
        _levels_equal(art.predict_from_tables(R[f"{case}__theta"], tabs, lg_nbar=R["lg_levels_m10"], **kw), R, f"{case}__{tag}__")
    if not _released("vel_nbar_pt_c20_mixed37"):
        return
    c20 = reg.load("vel_nbar_pt_c20_mixed37", gravity, Z)
    with pytest.raises(Exception):                                               # tables averaged on the 59 shells do not fit an emulator on 37
        c20.predict_from_tables(R[f"{case}__theta"], tabs, twin_linear={"lin20": 1.0, "lin02": 1.0})


def test_the_two_grids_are_registered_side_by_side(reg):
    _need_mixed37()
    from haloemu.properties.pt_backbone import velthr_source as VS
    m10, c20 = reg.load(LABEL, "LCDM", Z), reg.load("vel_nbar_pt_c20_mixed37", "LCDM", Z)
    g59, g37 = m10._grid_dict(), c20._grid_dict()
    assert g59["source"] == "grid59" and g37["source"] == "mixed37" and g59["r"].size == 59 and g37["r"].size == 37
    assert VS.grid("grid59") is g59 and VS.grid("mixed37") is g37 and np.array_equal(VS.grid()["lgn"], g59["lgn"])
    assert all(np.array_equal(g59[k], g37[k]) for k in VS.SHARED_ARRAYS)
    with pytest.raises(ValueError, match="another grid59 grid"):
        VS.set_grid({**{k: g59[k] for k in VS.GRID_ARRAYS}, "r": g59["r"] + 1e-3}, "grid59")
    with pytest.raises(ValueError, match="density levels and pairs"):
        VS.set_grid({**{k: g59[k] for k in VS.GRID_ARRAYS}, "lgn": g59["lgn"] - 0.1}, "another")
    with pytest.raises(RuntimeError, match="not registered"):
        VS.grid("another")


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_mass_bins_follow_on_the_59_shells(reg, gravity):
    """vel_massbin_m10: 59 shells; mass edges down to lg n = -7.38, the cells with a corner beyond -6.031 served under status 4;
    vel_massbin_c20 and vel_massbin_c02 on the 59 shells too since 2026-11-27 (the second moments, zero pairs inside the minimum
    separation, edges to lg n = -7.38 under status 4)."""
    from haloemu.properties import vel_massbin as VB
    th = np.r_[0.3089, 0.6774, 0.9667, 0.827914, [-5.0] * (gravity == "fRn1")]
    out = reg.predict("vel_massbin_m10", gravity, Z, th)
    assert out["m10"].shape == (13, 13, 59) and set(np.unique(out["status"])) == {0, 3} and int((out["r"] < 2.12).sum()) == 13
    # since 2026-11-27 the zero-pair rule: inside_r_min = all four corners inside, zero_pair_corner = the rule acts; for these edges
    # every such cell lies below 2.12 Mpc/h (status 3, hidden by default for m10), so the default call fills nothing new
    rule = out["inside_r_min"] | out["zero_pair_corner"]
    assert out["inside_r_min"].shape == (13, 13, 59) and out["zero_pair_corner"].any() and not rule[out["status"] != 3].any()
    assert out["validity"]["n_cells_zero_pair_corner_not_hidden"] == 0 and np.all(np.isfinite(out["m10"][out["status"] == 0]))
    full = reg.predict("vel_massbin_m10", gravity, Z, th, allow_unvalidated=True)                  # below 2.12 Mpc/h: filled to the r_min
    assert np.all(np.isfinite(full["m10"][full["zero_pair_corner"]])) and np.all(np.isnan(full["m10"][full["inside_r_min"]]))
    vis = (out["status"] != 2) & (out["status"] != 3)                                               # what the default call shows
    assert np.all(full["N_bin"][full["inside_r_min"]] == 0.0) and np.array_equal(full["m10"][vis], out["m10"][vis], equal_nan=True)
    assert "grid59" in out["validity"]["threshold_emulators"]["vel_nbar_pt_m10"]["versions"]["velocity"]
    edges = np.array([14.2, 14.5, 14.7, 14.9])
    o = reg.predict("vel_massbin_m10", gravity, Z, th, edges=edges)
    x = o["density_edge_coordinates"]
    assert x[2] < -6.034 and x[3] > -7.38 and o["edge_extrapolated"].tolist()[2:] == [True, True] and o["edge_beyond_validated"].tolist() == [False, False, True, True]
    s, r, v = o["status"], o["r"], o["validity"]
    assert set(np.unique(s)) <= {0, 1, 2, 3, 4} and np.all(s[1:, :, r < 2.12] == 2) and np.all(s[1, 1, r >= 2.12][s[1, 1, r >= 2.12] != 2] == 4)
    assert np.all((s[2, :, r >= 2.12] == 4) | (s[2, :, r >= 2.12] == 2)) and (s == 4).sum() == v["n_cells_checked_not_validated"] > 0
    assert np.all(np.isfinite(o["m10"][s == 4])) and np.all(np.isnan(o["m10"][(s == 2) | (s == 3)]))               # status 4 is served, 2 and 3 are not
    assert v["lg_nbar_extrapolation_floor"] == -7.38 and v["lg_nbar_validated_floor"] == -6.031 and v["n_edges_beyond_validated_density"] == 2
    assert "checked at the three fiducials" in v["status_labels"][4] and VB.STATUS_CHECKED == 4 and VB.LGN_EXTRAP_MIN_BY_MOMENT["m10"] == -7.38
    full = reg.predict("vel_massbin_m10", gravity, Z, th, edges=edges, allow_unvalidated=True)
    assert np.array_equal(full["m10"][s == 4], o["m10"][s == 4]) and np.array_equal(full["status"], s)
    for m in ("c20", "c02"):
        other = reg.predict(f"vel_massbin_{m}", gravity, Z, th)
        assert other[m].shape == (13, 13, 59) and {"inside_r_min", "zero_pair_corner"} <= set(other)
        deep = reg.predict(f"vel_massbin_{m}", gravity, Z, th, edges=edges)
        assert deep["edge_beyond_validated"].tolist() == [False, False, True, True] and 4 in set(np.unique(deep["status"]))
        with pytest.raises(ValueError, match=r"sparser than the sparsest density the velocity emulators serve \(-7.38\)"):
            reg.predict(f"vel_massbin_{m}", gravity, Z, th, edges=np.array([14.2, 15.25]))
    with pytest.raises(ValueError, match=r"sparser than the sparsest density the velocity emulators serve \(-7.38\)"):
        reg.predict("vel_massbin_m10", gravity, Z, th, edges=np.array([14.2, 15.25]))
    st = VB.cell_status(np.array([False, True, True]), np.array([1.0, 3.0]), None, np.array([False, False, True]))
    assert st[:, :, 0].tolist() == [[2, 2], [2, 2]] and st[:, :, 1].tolist() == [[1, 4], [4, 4]]
    with pytest.raises(ValueError, match="extrapolated edges only"):
        VB.cell_status(np.array([False, True]), np.array([3.0]), None, np.array([True, False]))


def test_one_large_scale_correction_for_both_gravities(reg):
    """USER 2026-11-25: the fRn1 emulator carries the LCDM emulator's coefficients; far_line=False still gives the file without the
    correction (the m10plain reference, compared in test_default_path_reproduces_ptbackbone)."""
    from haloemu.properties import pt_backbone as PB
    arts = {g: reg.load(LABEL, g, Z) for g in GRAVITIES}
    assert tuple(arts["LCDM"].settings.far_line) == tuple(arts["fRn1"].settings.far_line) == FAR_LINE
    assert arts["fRn1"].velocity_sha256 == PB.VELOCITY_TRAINED_SHA256["<data_root>/velthr/m10/v6-grid59/emulator/emulator_fRn1_line_lcdm.npz"]
    assert arts["fRn1"].velocity_sha256 == "ca1625af51ede78fd106d089024de68f12ac39493c3f5a37036a0f74eceb741c"
    assert arts["fRn1"].velocity_sha256 not in PB.VELOCITY_TRAINED_M10_FRN1_OWN_LINE_SHA256.values()
    th = np.r_[0.3089, 0.6774, 0.9667, 0.827914]
    f = [reg.predict(LABEL, "LCDM", Z, th)["validity"]["far_line"], reg.predict(LABEL, "fRn1", Z, np.r_[th, -6.0])["validity"]["far_line"]]
    assert f[0]["coefficients"] == f[1]["coefficients"] == dict(zip(("c0", "c1", "c2"), FAR_LINE[1:])) and f[0]["r0_Mpc_h"] == f[1]["r0_Mpc_h"] == 43.0
    assert "LCDM emulator's coefficients" in f[1]["one_correction_for_both_gravities"] and "edge pair" in f[1]["beyond_the_trained_edge"]
    assert "0.6 / 0.9 / 1.0-1.5 per cent" in f[1]["standing"]
    assert arts["fRn1"].saved(False).settings.far_line == () and arts["fRn1"].saved().settings.far_line == FAR_LINE


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_an_extrapolated_pair_carries_its_edge_pairs_correction(reg, ref, gravity):
    """Review of 2026-11-25: a pair with a sample beyond the trained edge carries the large-scale correction of its edge pair (the
    sparsest trained level in place of each new sample), whatever the partner and the density. Until then the correction's step from
    level to level was continued too: -5 per cent at 150 Mpc/h for two samples at lg n = -7.38, against -0.45 per cent at the edge."""
    R, _ = ref[gravity]
    art = reg.load(LABEL, gravity, Z)
    far = art.r > 80.0
    for case in FIDUCIALS[gravity]:
        th = R[f"{case}__theta"]
        lg = np.r_[art.lg_nbar[[0, 20, 27]], -5.64, -6.031, -6.64, -7.38]
        a, b = art.predict(th, lg_nbar=lg), art.predict(th, lg_nbar=lg, far_line=False)
        full, plain = art.predict(th), art.predict(th, far_line=False)
        row = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(full["pair_i"], full["pair_j"]))}
        node = {0: 0, 1: 20}                                                 # requested sample -> trained level; a new sample clips to 27
        edge = lambda i, j: (full["m10"] / plain["m10"])[row[(min(node.get(i, 27), node.get(j, 27)), 27)]][far]  # noqa: E731
        n = 0
        for k, (i, j) in enumerate(zip(a["pair_i"], a["pair_j"])):
            if j >= 3:                                                       # a new member
                ratio = (a["m10"][k] / b["m10"][k])[far]
                free = ~a["clipped"][k][far] & ~b["clipped"][k][far]
                assert free.any() and np.allclose(ratio[free], edge(int(i), int(j))[free], rtol=1e-12, atol=0.0), (case, i, j)
                assert np.all(np.abs(ratio[free] - edge(27, 27)[free]) < 2e-5) and np.all(ratio[free] < 1.0), (case, i, j)
                n += 1
        assert n == 22
        k66 = [k for k, (i, j) in enumerate(zip(a["pair_i"], a["pair_j"])) if (i, j) == (6, 6)][0]
        assert abs(100 * (a["m10"][k66, -1] / b["m10"][k66, -1] - 1.0)) < 0.6                        # two samples at -7.38: was -5 per cent
        k02 = [k for k, (i, j) in enumerate(zip(a["pair_i"], a["pair_j"])) if (i, j) == (0, 2)][0]
        assert np.array_equal(a["m10"][k02], full["m10"][row[(0, 27)]], equal_nan=True)              # trained pairs: the emulator's own curve
        assert "edge pair" in a["validity"]["extrapolation"]["large_scale_correction"]


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_no_value_inside_the_minimum_pair_separation(reg, ref, gravity):
    """Review of 2026-11-25: the emulator's own empty cells are a fixed set, smaller than any one cosmology's excluded zone. Now every
    cell whose lower edge lies below 0.95 r_c of the pair's heavier sample at the requested cosmology is NaN. Against the fiducials'
    own masks (halocat's, stored with the entry): no value returned inside them for LCDM and F6, at most a pair's first shell for F5."""
    R, _ = ref[gravity]
    art = reg.load(LABEL, gravity, Z)
    masks = np.load(os.path.join(artifact_dir(LABEL, gravity, Z), "source", f"fiducial_masks_{gravity}.npz"))
    lower = art.r_edges[:-1]
    for case in FIDUCIALS[gravity]:
        th = R[f"{case}__theta"]
        for kw in ({}, {"far_line": False}):
            p = reg.predict(LABEL, gravity, Z, th, **kw)
            ins, M, rc = p["inside_r_min"], p["m10"], p["r_c"]
            assert ins.shape == (406, 59) and ins.dtype == bool and rc.shape == (28,) and np.all(np.diff(rc) > 0) and 0.2 < rc[0] < rc[-1] < 1.6
            assert np.array_equal(ins, lower[None] < 0.95 * np.fmax(rc[p["pair_i"]], rc[p["pair_j"]])[:, None])        # the rule, written out
            assert np.all(np.isnan(M[ins])) and np.array_equal(np.isnan(M), ins | p["not_emulated"]) and not ins[:, lower >= 2.0].any()
            assert p["validity"]["minimum_separation"]["n_cells_inside"] == int(ins.sum()) > NOT_EMULATED[gravity]
            returned = np.isfinite(M) & masks[case]
            assert int(returned.sum()) <= INSIDE_OWN_MASK_LIMIT[case] and int(returned.sum(1).max(initial=0)) <= 1, (case, int(returned.sum()))
            assert int(returned.sum()) == int(masks[f"{case}__returned_inside"])                    # the count recorded at the release
        o = art.predict(th, lg_nbar=[art.lg_nbar[0], art.lg_nbar[27], -6.031, -7.38])                # a new sample takes its own mass cut
        rc, e = o["r_c"], art.r_edges
        assert rc.shape == (4,) and np.all(np.diff(rc) > 0) and o["inside_r_min"].shape == (10, 59) and np.all(np.isnan(o["m10"][o["inside_r_min"]]))
        k33 = [k for k, (i, j) in enumerate(zip(o["pair_i"], o["pair_j"])) if (i, j) == (3, 3)][0]
        first = int(np.argmax(np.isfinite(o["m10"][k33])))
        assert e[first] >= 0.95 * rc[3] > e[first - 1]                                               # the first shell returned starts at r_min


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_new_keys_and_texts_of_a_result(reg, gravity):
    """inside_r_min and r_c are returned by vel_nbar_pt_m10 only; the texts the review found stale are gone."""
    th = np.r_[0.3089, 0.6774, 0.9667, 0.827914, [-5.0] * (gravity == "fRn1")]
    p = reg.predict(LABEL, gravity, Z, th)
    assert {"inside_r_min", "r_c"} <= set(p) and p["validity"]["ptbackbone_commit"] == "49ffc07"
    x = p["validity"]["extrapolation"]
    assert "40-600" not in x["not_validated"] and "10-23 per cent rms" in x["not_validated"] and "down to lg n = -6.031" in x["not_validated"]
    sel = reg.predict(LABEL, gravity, Z, th, pairs=([0, 3], [5, 27]))
    assert sel["m10"].shape == sel["inside_r_min"].shape == (2, 59) and sel["r_c"].shape == (28,)
    lv = reg.predict(LABEL, gravity, Z, th, lg_nbar=[-5.5424, -6.5], pairs=([0], [1]))
    assert lv["m10"].shape == lv["inside_r_min"].shape == (1, 59) and lv["r_c"].shape == (2,) and "0.95 r_c" in lv["validity"]["extrapolation"]["minimum_separation"]
    acc = p["validity"]["accuracy"]
    assert "AS SERVED" in acc["fiducials_as_served"] and "as served by default" not in json.dumps(acc) and "Omega_m" in acc["omega_m_trend"]
    for label in _released("vel_nbar_pt_c20_mixed37", "vel_nbar_pt_c02_mixed37", KEPT):                      # unchanged v5 emulators: no new key
        q = reg.predict(label, gravity, Z, th)
        assert "inside_r_min" not in q and "r_c" not in q and q["validity"]["ptbackbone_commit"] == "93997be"
        assert "minimum_separation" not in q["validity"]
    for label in ("vel_nbar_pt_c20", "vel_nbar_pt_c02"):                                            # the second moments (2026-11-27): m10's mask
        q = reg.predict(label, gravity, Z, th)
        assert np.array_equal(q["inside_r_min"], p["inside_r_min"]) and q["validity"]["ptbackbone_commit"] == "6a0f446"


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_an_empty_or_non_finite_density_list_is_refused(reg, gravity):
    th = np.r_[0.3089, 0.6774, 0.9667, 0.827914, [-5.0] * (gravity == "fRn1")]
    for label in _released(LABEL, "vel_nbar_pt_c20", "vel_nbar_pt_c02", "vel_nbar_pt_c20_mixed37", "vel_nbar_pt_c02_mixed37", KEPT):
        with pytest.raises(ValueError, match="lg_nbar is empty"):
            reg.predict(label, gravity, Z, th, lg_nbar=[])
        with pytest.raises(ValueError, match="lg_nbar is empty"):
            reg.load(label, gravity, Z).predict(th, lg_nbar=np.array([]))
        with pytest.raises(ValueError, match="must be finite"):
            reg.predict(label, gravity, Z, th, lg_nbar=[-5.5424, np.nan])
