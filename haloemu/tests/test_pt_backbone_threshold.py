"""The released density-threshold PT emulators b_nbar_pt and xi_hh_nbar_pt (LCDM and fRn1, z = 0.25): ptbackbone's
thr-v2.1 (LCDM) and thr-v2.3 (fRn1) with smallscale-v8, released 2026-11-12 (thr-v2.1 + smallscale-v6) and updated for
fRn1 on 2026-11-15 (the LCDM entries serve the same files and numbers; smallscale-v8's LCDM emulator is v6's file).
Released again on 2026-11-19 with the same trained files: the default source of the theory inputs is now the table emulator
tabemu_pt (haloemu/tests/test_pt_tabemu.py tests that path). The tests here are those of the earlier releases: they pin the
CAMB anchor and the run-time tables, so their calls of `predict` pass `tables="runtime"` (the opt-out, the only path until
2026-11-19); `predict_from_tables` needs no keyword (given tables keep the CAMB anchor).

Light by default: loading from a fresh registry (with the checksums of the trained files and of the copied source files),
ptbackbone's own predictions at the 100-box fiducials reproduced from the stored inputs (the linear P(k) of the bias
anchor and the backbone tables: `source/reference_<gravity>.npz`), ptbackbone's pinned values, the mass extrapolation,
the dictionary contract and the refusals. One CAMB run (the fiducials share theta[:4]; a few seconds) covers the calls
that build the bias anchor inside haloemu. The runtime predictions (CAMB, velocileptors, the f(R) growth for fRn1;
30-55 s each) run only with HALOEMU_PT_RUNTIME_TEST=1.
"""

import json
import os

import numpy as np
import pytest

from haloemu.registry import PKG_ROOT, Registry, _sha256, artifact_dir

Z = 0.25
GRAVITIES = ("LCDM", "fRn1")
LABELS = ("b_nbar_pt", "xi_hh_nbar_pt")
KEYS = [(lab, g) for lab in LABELS for g in GRAVITIES]
REMOVED = ("xi_hh_pt", "xi_hh_pt_combined", "vel_pt_m10", "vel_pt_c20", "vel_pt_c02", "allhalo_pt", "xi_hh_nbar_pt_combined")
THETA = {"LCDM": [0.3089, 0.6774, 0.9667, 0.827914], "fRn1": [0.3089, 0.6774, 0.9667, 0.827914, -5.0]}
#: case of the reference -> (gravity, label of the fiducial in the trained file, name in emu_thr_extrap_expected.json)
CASES = {"fid": ("LCDM", "fid100", "LCDM"), "F5": ("fRn1", "fid100", "F5n1"), "F6": ("fRn1", "fid100_m-1", "F6n1")}
SMALL = {"LCDM": "emulator_LCDM.npz", "fRn1": "emulator_fRn1_diff_plusF5.npz"}
#: the versions served since 2026-11-15
VERSIONS = {"LCDM": {"bias": "thr-v2.1", "smallscale": "smallscale-v8"}, "fRn1": {"bias": "thr-v2.3", "smallscale": "smallscale-v8"}}
#: the LCDM trained files of the release of 2026-11-12, served unchanged
LCDM_FILES_20261112 = {"bias": "d8a180eddeaac41f829179650b0f4229771e01cd2ce173715bed65a7def938ba",
                       "smallscale": "442ab4f259c7851f63e7ed038ad7b8c36d8b252be8be28e4eb4729aa8b77c57a"}
RTOL = 1e-10            # "the same inputs give the same numbers": the acceptance criterion of the transplant


def _bdir(g):
    return os.path.join(artifact_dir("b_nbar_pt", g, Z), "source")


def _xdir(g):
    return os.path.join(artifact_dir("xi_hh_nbar_pt", g, Z), "source")


def _close(a, b, rtol=RTOL):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.array_equal(np.isfinite(a), np.isfinite(b)) and np.allclose(a, b, rtol=rtol, atol=0, equal_nan=True)


@pytest.fixture(scope="module")
def reg():
    registry = Registry()
    if any(registry.entry(lab, g, Z) is None for lab, g in KEYS):
        pytest.skip("the threshold pt emulators are not released in this checkout")
    return registry


@pytest.fixture(scope="module")
def ref():
    out = {}
    for g in GRAVITIES:
        with np.load(os.path.join(_xdir(g), f"reference_{g}.npz")) as a:
            out[g] = {k: a[k] for k in a.files}
    return out


def _seed(art, R, case):
    """Give the bias anchor the linear P(k) that ptbackbone used (no CAMB run, no dependence on its rounding)."""
    from haloemu.properties.pt_backbone import threshold as TH
    TH.set_anchor_from_linear_pk(art.state, R[case + "__theta"], R[case + "__pk_k"], R[case + "__pk"])


def _tables(R, case, which="stored"):
    return {k: R[f"{case}__{which}__tab_{k}"] for k in ("rl", "T", "C", "rlin", "xlin")}


@pytest.mark.parametrize("label,gravity", KEYS)
def test_entry_and_loading(reg, label, gravity):
    from haloemu.properties.pt_backbone import SOURCE_SHA256, TRAINED_SHA256
    entry = reg.entry(label, gravity, Z)
    assert entry["kind"] == "trained"
    assert entry["artifact_class"].startswith("haloemu.properties.pt_backbone.threshold.")
    src = entry["depends"][0]
    assert str(src["external"]).startswith("ptbackbone reports/EMU_thr/") and src["dep_kind"] == "train-time"
    assert _sha256(os.path.join(PKG_ROOT, src["path"])) == src["sha256"] == TRAINED_SHA256[f"reports/EMU_thr/final_emulator_{gravity}.pkl"]
    assert src["path"].startswith(f"artifacts/b_nbar_pt/{gravity}/")                 # the bias file is copied once per gravity
    rec = json.load(open(os.path.join(PKG_ROOT, src["json_path"])))
    assert rec["sha256"] == src["sha256"] and rec["record"]["version"] == VERSIONS[gravity]["bias"]
    pinned = json.load(open(os.path.join(_bdir(gravity), "emu_thr_expected.json")))[gravity]
    assert src["sha256"] == pinned["sha256"] and pinned["version"] == VERSIONS[gravity]["bias"]
    if gravity == "LCDM":
        assert src["sha256"] == LCDM_FILES_20261112["bias"]                          # the LCDM bias file of 2026-11-12
    code = next(d for d in entry["depends"] if "code copied into haloemu/properties/pt_backbone" in str(d.get("external", "")))
    assert code["sha256_by_file"] == SOURCE_SHA256
    refdep = next(d for d in entry["depends"] if d.get("role") == "acceptance reference")
    assert _sha256(os.path.join(PKG_ROOT, refdep["path"])) == refdep["sha256"]
    # the only released emulator read at prediction time is the table emulator (since 2026-11-19; no hmf)
    assert {d["property"] for d in entry["depends"] if d.get("property")} == {"tabemu_pt"}
    assert all(d["dep_kind"] == "predict-time" and d.get("pinned_sha256") for d in entry["depends"] if d.get("property"))
    assert "meta_sha256" in entry
    art = reg.load(label, gravity, Z)                                                 # verifies the emulator file's hash
    assert tuple(art.theta_keys) == (("Omega_m", "h", "n_s", "S_8") + (("logf_R0",) if gravity == "fRn1" else ()))
    assert art.meta["versions"] == VERSIONS[gravity] and art.meta["release"]["date"] == "2026-11-19" and art.meta["release"]["previous"]["date"] == "2026-11-15"
    assert art.meta["n_train"] == 68 and 69 in art.meta["training_models"] and 65 not in art.meta["training_models"] and 68 not in art.meta["training_models"]
    assert "release v3.1" in art.meta["training_data"] and art.meta["seed_treatment"]["predict_time_block"] == "none"
    assert art.lg_nbar.shape == (28,) and art.levels[0] == 32 and art.levels[-1] == 5
    assert np.all(np.diff(art.lg_nbar) < 0) and art.lg_nbar[0] == pytest.approx(-2.9046, abs=1e-4) and art.lg_nbar[-1] == pytest.approx(-5.5424, abs=1e-4)
    assert art.state["kind"] == ("product" if gravity == "fRn1" else "anchored")
    if gravity == "fRn1":
        assert art.state["lcdm"]["kind"] == "anchored" and "lcdm_artifact_equivalent" in art.meta
        assert art.meta["lcdm_artifact_sha256"] == reg.entry("b_nbar_pt", "LCDM", Z)["depends"][0]["sha256"]
        assert "lcdm_artifact_equivalent" in rec                                      # the field of ptbackbone's record is kept
        assert rec["lcdm_artifact_equivalent"]["sha256"] == LCDM_FILES_20261112["bias"]
        assert art.state["ratio"]["smooth_deg"] == 3 and art.meta["ratio_smooth_deg"] == 3     # thr-v2.3: the ratio's components are cubics in lg n
    if label == "xi_hh_nbar_pt":
        small = next(d for d in entry["depends"] if "smallscale/v8/emulator" in str(d.get("external", "")))
        want = TRAINED_SHA256[f"<data_root>/smallscale/v8/emulator/{SMALL[gravity]}"]
        assert _sha256(os.path.join(PKG_ROOT, small["path"])) == small["sha256"] == want == art.smallscale_sha256
        man = json.load(open(os.path.join(PKG_ROOT, small["manifest_path"])))
        assert man["version"] == "smallscale-v8" and man["final_emulators"][SMALL[gravity]]["sha256"] == want
        if gravity == "LCDM":
            assert want == LCDM_FILES_20261112["smallscale"]                          # smallscale-v8's LCDM emulator is v6's file
        grid = next(d for d in entry["depends"] if "arrays_all.npz" in str(d.get("external", "")))
        assert _sha256(os.path.join(PKG_ROOT, grid["path"])) == grid["grid_sha256"]
        assert art.r.shape == (40,) and art.r_edges.shape == (41,) and art.r_edges[0] == 0.5 and art.r_edges[-1] == 120.5
        assert np.allclose(art.r, 0.5 * (art.r_edges[:-1] + art.r_edges[1:]), rtol=0, atol=1e-12)
        assert len(art.pair_keys) == 406 and art.pair_keys[0] == (0, 0) and art.pair_keys[-1] == (27, 27)


def test_copied_code_names_its_origin():
    from haloemu.properties import pt_backbone as PB
    folder = os.path.dirname(PB.__file__)
    for rel, sha in PB.SOURCE_SHA256.items():
        head = open(os.path.join(folder, PB.SOURCE_MODULE[rel])).read(4000)
        assert sha in head and rel in head, rel
    assert not os.path.exists(os.path.join(folder, "evaluate.py")) and not os.path.exists(os.path.join(folder, "emulators.py"))


def test_removed_labels_are_gone(reg):
    from haloemu.properties import PROPERTY_MODULES
    for lab in REMOVED:
        assert lab not in PROPERTY_MODULES
        assert all(e["property"] != lab for e in reg.manifest()["artifacts"])
        assert not os.path.isdir(os.path.join(PKG_ROOT, "artifacts", lab))


@pytest.mark.parametrize("case", list(CASES))
def test_b_nbar_pt_reproduces_ptbackbone_at_the_fiducials(reg, ref, case):
    gravity, lab, _ = CASES[case]
    R = ref[gravity]
    art = reg.load("b_nbar_pt", gravity, Z)
    th = R[case + "__theta"]
    _seed(art, R, case)
    out = art.predict(th, tables="runtime")
    assert _close(out["b1E"], R[case + "__b1E"]) and _close(out["alpha0"], R[case + "__alpha0"])
    assert _close(out["b1E_err_frac"], R[case + "__b1E_sigma_frac"]) and _close(out["alpha0_err"], R[case + "__alpha0_sigma"])
    # ptbackbone's pinned values (its own tolerance: the anchor's linear P(k) comes from CAMB)
    e = json.load(open(os.path.join(_bdir(gravity), "emu_thr_expected.json")))[gravity]["fiducials"][lab]
    assert np.allclose(th, e["theta"]) and np.allclose(out["b1E"], e["b1E"], rtol=1e-6, atol=0) and abs(out["alpha0"] - e["alpha0"]) < 1e-7 * abs(e["alpha0"])
    # the contract
    assert out["lg_nbar"].shape == (28,) and np.array_equal(out["levels"], np.arange(32, 4, -1))
    assert np.all(np.diff(out["b1E"]) > 0)                                           # b1E rises toward the sparser levels
    assert out["b1E_err_frac"].shape == (28,) and np.all(out["b1E_err_frac"] > 0) and out["alpha0_err"] > 0
    assert np.allclose(out["b1L"], out["b1E"] - 1) and not out["extrapolated"].any() and np.isnan(out["lg_mass_cut"]).all()
    assert np.allclose(out["n_halo_per_box"], 10.0 ** out["lg_nbar"] * 1024.0**3)
    assert out["route"] == "pt_threshold" and out["gravity"] == gravity and out["redshift"] == 0.25
    v = out["validity"]
    assert v["versions"] == VERSIONS[gravity] and v["n_train"] == 68 and "release v3.1" in v["seed_correction"]
    assert v["lg_nbar_window"] == [pytest.approx(-5.5424, abs=1e-4), pytest.approx(-2.9046, abs=1e-4)]
    assert v["r_window_Mpc_h"] == [0.5, 120.5] and v["extrapolation"]["extrapolation"] is False
    assert "0.41 / 0.82 / 0.37" in v["accuracy"]["b1E"] and "not a calibrated error" in v["accuracy"]["errors"]
    # smooth across the nested levels (thr-v2.3 for fRn1: rms second difference of ln b1E 0.8 x 1e-3 at F5 / F6, it was 15 / 3
    # x 1e-3 with thr-v2.1; the LCDM emulator 0.5 x 1e-3 at its fiducial)
    assert np.sqrt(np.mean(np.diff(np.log(out["b1E"]), 2) ** 2)) < 2e-3
    assert "best case" in v["accuracy"]["caveat"] and v["seed_corrections_applied"] == {"halo_block": False, "matter_kernel": False}
    # inside the trained range: a level within 0.003 dex is that level, the others are interpolated in lg n
    mid = art.predict(th, lg_nbar=[out["lg_nbar"][1] + 1e-4, -4.5, out["lg_nbar"][-1]], tables="runtime")
    assert mid["levels"].tolist() == [31, -1, 5] and mid["b1E"][0] == out["b1E"][1] and mid["b1E"][2] == out["b1E"][-1]
    assert out["b1E"][16] < mid["b1E"][1] < out["b1E"][17]                          # lg n -4.5 lies between levels 16 and 15
    ends = art.predict(th, lg_nbar=[-2.9046, -5.5424], tables="runtime")                               # the end levels, rounded to four decimals
    assert ends["levels"].tolist() == [32, 5] and ends["b1E"][0] == out["b1E"][0] and ends["b1E"][1] == out["b1E"][-1]
    assert art.predict(th, return_var=True, tables="runtime")["b1E"][0] == out["b1E"][0]              # return_var is inert here
    assert art.predict(th, seed_debias=False, tables="runtime")["b1E"][0] == out["b1E"][0]            # and so is seed_debias


@pytest.mark.parametrize("case", list(CASES))
def test_xi_hh_nbar_pt_reproduces_ptbackbone_from_the_stored_tables(reg, ref, case):
    gravity = CASES[case][0]
    R = ref[gravity]
    art = reg.load("xi_hh_nbar_pt", gravity, Z)
    th, tab, pre = R[case + "__theta"], _tables(R, case), case + "__stored__"
    _seed(art, R, case)
    assert np.array_equal(art.r, R["grid_r"]) and np.array_equal(art.r_edges, R["grid_edges"]) and np.array_equal(art.lg_nbar, R["grid_lg_nbar"])
    PI, PJ = R["grid_pair_i"], R["grid_pair_j"]
    # the 40 shells (bin averages)
    out = art.predict_from_tables(th, tab)
    assert out["xi"].shape == (406, 40) and _close(out["xi"], R[pre + "bins_xi"]) and np.array_equal(out["ok"], R[pre + "bins_ok"])
    assert out["kind"] == "bin averages" and np.array_equal(out["r"], art.r) and np.array_equal(out["r_edges"], art.r_edges)
    assert np.array_equal(out["pair_i"], PI) and np.array_equal(out["pair_j"], PJ) and len(out["pair_keys"]) == 406
    assert out["xi_hh"].shape == (28, 28, 40) and np.array_equal(out["xi_hh"], np.swapaxes(out["xi_hh"], 0, 1), equal_nan=True)
    assert np.array_equal(out["xi_hh"][PI, PJ], out["xi"], equal_nan=True) and np.all(out["xi"][np.isfinite(out["xi"])] >= -1.0)
    assert _close(out["b1E"], R[case + "__b1E"]) and _close(out["alpha0"], R[case + "__alpha0"]) and out["b1E_err_frac"].shape == (28,)
    assert out["route"] == "pt_threshold" and out["growth"] == ("lcdm" if gravity == "LCDM" else "fR")
    v = out["validity"]
    assert v["route_selection"] == {"served": "pt_threshold", "tables": "given", "r": "bin averages", "growth": out["growth"]}
    assert v["pairs"]["n_pairs"] == 406 and v["r_shells"] == 40 and v["versions"] == VERSIONS[gravity]
    assert "0.34 / 0.29 / 0.65" in v["accuracy"]["xi"] and "one value per measurement bin" in v["accuracy"]["below_2.03"]
    assert np.all(out["xi"][0, 8:20] > 0) and np.all(np.diff(out["xi"][0][8:20]) < 0)   # the dense auto pair is positive and falls with r at 4-30 Mpc/h
    # point values: below 2.03 (interpolated between the bin values), on the curve, and above 50.5 (the PT backbone)
    rp = R["r_points"]
    pts = art.predict_from_tables(th, tab, r=rp)
    assert pts["xi"].shape == (406, rp.size) and _close(pts["xi"], R[pre + "points_xi"]) and pts["r_edges"] is None
    assert pts["kind"].startswith("point values") and (rp < 2.03).sum() >= 10 and (rp > 50.5).sum() >= 7
    assert np.allclose(pts["xi"][:, :6], out["xi"][:, :6], rtol=0, atol=1e-12, equal_nan=True)   # at the centres of the six node bins: the bin values
    # a chosen set of samples: four trained levels and four sparser than the trained edge (the mass extrapolation)
    lg = R["lg_levels"]
    # ptbackbone's continuation beyond the trained edge is continuation="rule" (the default until 2026-12-08)
    lev = art.predict_from_tables(th, tab, lg_nbar=lg, continuation="rule")
    assert lev["xi"].shape == (36, 40) and _close(lev["xi"], R[pre + "levels_bins_xi"]) and _close(lev["b1E"], R[pre + "levels_bins_b1"])
    assert lev["extrapolated"].tolist() == [False] * 4 + [True] * 4 and lev["levels"].tolist() == [32, 29, 18, 5, -1, -1, -1, -1]
    assert np.array_equal(lev["pair_i"], R[pre + "levels_bins_pair_i"]) and np.array_equal(lev["pair_j"], R[pre + "levels_bins_pair_j"])
    assert _close(lev["lg_mass_cut"][4:], R[pre + "levels_bins_lgM_cut_abundance_matched"][4:]) and np.isnan(lev["lg_mass_cut"][:4]).all()
    assert _close(lev["b1E_err_frac"][4:], R[pre + "levels_bins_b1_sigma_frac"][4:]) and np.all(np.diff(lev["b1E"][3:]) > 0)
    assert np.allclose(lev["clipped_level_lg_nbar"][4:], art.lg_nbar[-1]) and lev["xi_hh"].shape == (8, 8, 40)
    levp = art.predict_from_tables(th, tab, lg_nbar=lg, r=rp, continuation="rule")
    assert _close(levp["xi"], R[pre + "levels_points_xi"])
    ve = lev["validity"]["extrapolation"]
    assert ve["extrapolation"] is True and ve["beyond_validated_density"] == [False] * 6 + [True] * 2
    assert "r >= 5 h^-1 Mpc" in ve["validated"] and "r < 5 h^-1 Mpc" in ve["not_validated"]
    # two trained levels give the emulator's own pair; a new level is the edge level's curve times the bias ratio (floored at -1)
    row = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(lev["pair_i"], lev["pair_j"]))}
    full = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(PI, PJ))}
    assert np.array_equal(lev["xi"][row[(0, 3)]], out["xi"][full[(0, 27)]])
    scaled = np.maximum(-1.0, out["xi"][full[(27, 27)]] * (lev["b1E"][5] / out["b1E"][27]) ** 2)
    assert np.allclose(lev["xi"][row[(5, 5)]], scaled, rtol=1e-12, atol=0)
    # a selection of pairs of the requested samples
    sub = art.predict_from_tables(th, tab, lg_nbar=lg[[0, 3, 5]], pairs=([0, 1, 2], [1, 2, 2]), continuation="rule")
    assert sub["xi"].shape == (3, 40) and np.array_equal(sub["xi"][0], out["xi"][full[(0, 27)]]) and np.array_equal(sub["xi"][2], lev["xi"][row[(5, 5)]])
    # ptbackbone's runtime-table predictions are stored too (the runtime test compares with them)
    assert R[case + "__runtime__bins_xi"].shape == (406, 40)


@pytest.mark.parametrize("case", list(CASES))
def test_extrapolation_pinned_and_served(reg, ref, case):
    """The continuation of the bias to sparser samples: the copied code reproduces ptbackbone's pinned values (with the
    stored P(k) table and the measured cuts, not joined; and the form in use, joined with the abundance-matched cut), and
    the served call (`extrapolate=True`) reproduces ptbackbone's own call from the same linear P(k)."""
    from haloemu.properties.pt_backbone import threshold as TH
    from haloemu.properties.pt_backbone import thrext as TX
    from haloemu.properties.pt_backbone.runtime import Z_EXACT
    gravity, _, name = CASES[case]
    R = ref[gravity]
    d = _bdir(gravity)
    EX = json.load(open(os.path.join(d, "emu_thr_extrap_expected.json")))
    e = EX["fiducials"][name]
    art = reg.load("b_nbar_pt", gravity, Z)
    assert reg.entry("b_nbar_pt", gravity, Z)["depends"][0]["sha256"] == e["artifact_sha256"]
    lgn33, rule, th = np.asarray(EX["lgn33"], float), EX["rule"], np.asarray(e["theta"], float)
    anc = TX.anchor_from_table(os.path.join(d, "PkTable.dat"), e["omega_m"], Z_EXACT)
    mcut = TX.mcut_interpolator(lgn33, np.asarray(e["lgM_cut33"], float))
    mcL = TX.mcut_interpolator(lgn33, np.asarray(EX["fiducials"]["LCDM"]["lgM_cut33"], float)) if gravity == "fRn1" else None
    kw = dict(n_edge=rule["n_edge"], window=tuple(rule["window"]), mode=rule["mode"])
    out = TX.extrapolate_bias(art.state, th, lgn33, anc, mcut, join="none", mcut_lcdm_of_lgn=mcL, **kw)
    assert np.allclose(out["b1E"], e["b1E"], rtol=1e-9, atol=0) and abs(out["alpha0"] - e["alpha0"]) < 1e-9
    assert abs(out["join_mismatch"] - e["join_mismatch"]) < 1e-9 and abs(out["rho_edge"] - e["rho_edge"]) < 1e-12
    cut = anc.mcut_of_lgn
    jp = TX.extrapolate_bias(art.state, th, lgn33, anc, cut, join="full", mcut_lcdm_of_lgn=cut if gravity == "fRn1" else None, **kw)
    assert np.allclose(jp["b1E"], e["b1E_joined_am"], rtol=1e-6, atol=0)             # the form in use, pinned
    assert TH.EXTRAP_RULE == dict(n_edge=5, window=(-4.3, -4.0), mode="hold", weights="loo", join="full")
    # the served call, from the linear P(k) that ptbackbone used
    _seed(art, R, case)
    lg = R["lgn_extrap"]                                                             # the 33 pinned levels, two points inside, three sparser
    own = art.predict(th, lg_nbar=lg, extrapolate=True, tables="runtime")
    new = own["extrapolated"]
    assert new.tolist() == [False] * 28 + [True] * 5 + [False, False, True, True, True]
    assert _close(own["b1E"], R[case + "__ext_b1E"]) and _close(own["b1E_err_frac"][new], R[case + "__ext_sigma_frac"][new])
    assert _close(own["lg_mass_cut"][new], R[case + "__ext_mcut_new"][new]) and np.isnan(own["lg_mass_cut"][~new]).all()
    assert np.array_equal(own["b1E"][:28], art.predict(th, tables="runtime")["b1E"])                    # the trained levels are the emulator itself
    assert np.allclose(own["b1E"][28:33], np.asarray(e["b1E_joined_am"])[28:], rtol=2e-3)   # CAMB's P(k) against the stored table
    assert np.all(np.diff(own["b1E"][27:33]) > 0) and np.all(np.diff(own["b1E_err_frac"][28:33]) > 0)
    assert np.all(own["b1E_err_frac"][new] > 0.015) and np.all(own["lg_mass_cut"][28:33] > 14.4)
    assert abs(own["b1E"][-1] / R[case + "__ext_b1E"][-1] - 1) < RTOL and own["lg_nbar"][-1] == -7.5 and 6.0 < own["b1E"][-1] < 12.5
    v = own["validity"]["extrapolation"]
    assert v["extrapolation"] is True and v["n_extrapolated"] == 8 and v["settings"]["join"] == "full"
    assert abs(v["join_mismatch"] - 1) < 0.02 and "abundance matching" in v["mass_cuts"] and "about 2 per cent high" in v["validated"]
    assert v["beyond_validated_density"] == [False] * 33 + [False, False, True, True, True]
    edge = art.predict(th, lg_nbar=[art.lg_nbar[-1] - 0.004], extrapolate=True, tables="runtime")       # joined: continuous at the trained edge
    assert edge["extrapolated"][0] and 0 < edge["b1E"][0] / own["b1E"][27] - 1 < 5e-3


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_refusals(reg, ref, gravity):
    from haloemu.properties.pt_backbone.thrbias import RangeError
    case = "fid" if gravity == "LCDM" else "F5"
    R = ref[gravity]
    b = reg.load("b_nbar_pt", gravity, Z)
    x = reg.load("xi_hh_nbar_pt", gravity, Z)
    th, tab = np.asarray(R[case + "__theta"], float), _tables(R, case)
    _seed(b, R, case)
    assert issubclass(RangeError, ValueError)
    # theta outside the training design (no CAMB, no tables: the range is checked first)
    for bad in (np.r_[0.5, th[1:]], np.r_[th[1], th[0], th[2:]]):                    # Omega_m too high; the wrong order (h first)
        with pytest.raises(RangeError):
            b.predict(bad)
        with pytest.raises(RangeError):
            x.predict(bad)
        with pytest.raises(RangeError):
            x.predict_from_tables(bad, tab)
    if gravity == "fRn1":
        for bad in (np.r_[th[:4], -7.5], np.r_[th[:4], -3.9]):                       # lg|f_R0| outside the trained range
            with pytest.raises(RangeError):
                b.predict(bad)
            with pytest.raises(RangeError):
                x.predict(bad)
    with pytest.raises(ValueError):
        b.predict(th[:4] if gravity == "fRn1" else np.r_[th, -5.0])                   # a 4-entry theta for fRn1, a 5-entry for LCDM
    with pytest.raises(ValueError):
        x.predict(th[:3])
    with pytest.raises(ValueError):
        b.predict([th, th])                                                            # one cosmology per call
    # densities
    with pytest.raises(RangeError):
        b.predict(th, lg_nbar=[-2.0])                                                  # denser than the densest trained level
    with pytest.raises(RangeError):
        b.predict(th, lg_nbar=[-6.0])                                                  # sparser without extrapolate=True
    with pytest.raises(RangeError):
        b.predict(th, lg_nbar=[-7.6], extrapolate=True)                                # below the sparsest density served
    with pytest.raises(ValueError):
        b.predict(th, lg_nbar=[np.nan])
    with pytest.raises(ValueError, match="not one of the 28 trained levels"):
        x.predict_from_tables(th, tab, lg_nbar=[-3.05])                                # between two trained levels: no curve there
    with pytest.raises(ValueError, match="below the sparsest density served"):
        x.predict_from_tables(th, tab, lg_nbar=[b.lg_nbar[0], -7.6])
    with pytest.raises(ValueError):
        x.predict_from_tables(th, tab, lg_nbar=[-2.0])                                 # denser than the densest trained level
    with pytest.raises(RangeError):
        x.predict_from_tables(th, tab, lg_nbar=[b.lg_nbar[0], -6.0], extrapolate=False)   # the mass extrapolation refused on request
    # radii
    with pytest.raises(ValueError):
        x.predict_from_tables(th, tab, r=[0.3, 1.0])                                   # below the first bin edge (0.50 Mpc/h)
    with pytest.raises(ValueError):
        x.predict_from_tables(th, tab, r=[10.0, 400.0])                                # beyond the tables
    # the rest of the contract
    with pytest.raises(NotImplementedError):
        x.predict(th, return_var=True)
    with pytest.raises(ValueError):
        x.predict_from_tables(th, tab, pairs=([0], [28]))                              # a pair outside the requested samples
    with pytest.raises(ValueError):
        x.predict_from_tables(th, {"rl": tab["rl"], "T": tab["T"][:, :, :10], "C": tab["C"], "rlin": tab["rlin"], "xlin": tab["xlin"]})
    with pytest.raises(ValueError):
        x.predict_from_tables(th, {"T": tab["T"]})
    # S_8, not sigma_8: the fiducial's sigma_8 = 0.8159 as S_8 is inside the box and NOT caught (a convention, documented)
    assert b.predict(np.r_[th[:3], 0.8159, th[4:]])["b1E"][0] != b.predict(th)["b1E"][0]


def test_plugin_registration_and_integrity(reg):
    from haloemu.properties import get_plugin_class
    for lab in LABELS:
        cls = get_plugin_class(lab)
        plug = cls("LCDM", Z)
        assert plug.name == lab and plug.artifact_class.__module__ == "haloemu.properties.pt_backbone.threshold"
        with pytest.raises(NotImplementedError):
            plug.build(None)
    problems = [p for p in reg.check()["problems"] if any(f"{lab}/" in p.get("key", "") for lab in LABELS)]
    assert problems == []


def test_registry_predict_dispatch_with_the_anchor_from_camb(reg, ref):
    """`Registry.predict` end to end for the bias, the linear P(k) of the anchor from CAMB inside haloemu (one run: the three
    fiducials share theta[:4]): ptbackbone's numbers to its own tolerance for that code's rounding."""
    from haloemu.properties.pt_backbone import threshold as TH
    TH.clear_threshold_cache()
    out = reg.predict("b_nbar_pt", "LCDM", Z, THETA["LCDM"], tables="runtime")
    assert out["b1E"].shape == (28,) and out["route"] == "pt_threshold"
    assert np.allclose(out["b1E"], ref["LCDM"]["fid__b1E"], rtol=1e-6, atol=0)
    out5 = reg.predict("b_nbar_pt", "fRn1", Z, dict(zip(("Omega_m", "h", "n_s", "S_8", "logf_R0"), THETA["fRn1"])), tables="runtime")   # a named theta
    assert np.allclose(out5["b1E"], ref["fRn1"]["F5__b1E"], rtol=1e-6, atol=0)
    # the fRn1 product at |f_R0| = 1e-5 is the LCDM emulator times a ratio below one at the dense levels
    ratio = out5["b1E"] / out["b1E"]
    assert np.all(ratio[:4] < 1) and np.all(ratio[:4] > 0.95)
    ext = reg.predict("b_nbar_pt", "LCDM", Z, THETA["LCDM"], lg_nbar=[-5.64, -6.031], extrapolate=True, tables="runtime")
    assert np.allclose(ext["b1E"], ref["LCDM"]["fid__ext_b1E"][[28, 32]], rtol=1e-6, atol=0)
    TH.clear_threshold_cache()


@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("HALOEMU_PT_RUNTIME_TEST") != "1",
                    reason="one runtime prediction per gravity (CAMB, velocileptors, the f(R) growth; 30-55 s): set HALOEMU_PT_RUNTIME_TEST=1")
@pytest.mark.parametrize("gravity", GRAVITIES)
def test_runtime_prediction_at_the_fiducial(reg, ref, gravity):
    """Everything computed inside haloemu (CAMB, velocileptors, the lattice correction; the Hu-Sawicki growth for fRn1):
    ptbackbone's own runtime prediction to 1e-6, and within 1.5 per cent (median pair, 2-50 Mpc/h) of the prediction from
    the stored tables of the training."""
    from haloemu.properties.pt_backbone import threshold as TH
    TH.clear_threshold_cache()
    case = "fid" if gravity == "LCDM" else "F5"
    R = ref[gravity]
    th = R[case + "__theta"]
    out = reg.predict("xi_hh_nbar_pt", gravity, Z, th, tables="runtime")
    assert out["xi"].shape == (406, 40) and out["validity"]["route_selection"]["tables"] == "runtime"
    assert _close(out["xi"], R[case + "__runtime__bins_xi"], rtol=1e-6)
    lev = reg.predict("xi_hh_nbar_pt", gravity, Z, th, lg_nbar=R["lg_levels"], r=R["r_points"], tables="runtime", continuation="rule")   # cached tables
    assert _close(lev["xi"], R[case + "__runtime__levels_points_xi"], rtol=1e-6)
    s = (out["r"] > 2.03) & (out["r"] < 50.5)
    frac = np.abs(out["xi"][:, s] / R[case + "__stored__bins_xi"][:, s] - 1)
    assert np.nanmedian(np.nanmean(frac, axis=1)) < 0.015
    TH.clear_threshold_cache()
