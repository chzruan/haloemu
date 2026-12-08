"""The released table emulator tabemu_pt (LCDM and fRn1, z = 0.25; ptbackbone's tabemu, released 2026-11-19 by
haloemu/campaigns/pt_backbone_tabemu_release_20261119.py) and the default path of the five pt labels that read it
(b_nbar_pt, xi_hh_nbar_pt, vel_nbar_pt_m10 / c20 / c02 with tables="emulated").

Light: loading from a fresh registry (the checksums of ptbackbone's files, of the copied source files, the LCDM emulator
inside the fRn1 file), a round trip through a scratch registry, ptbackbone's served default predictions reproduced at one
fiducial and one held-out design point per gravity (`source/reference_<gravity>.npz` of the tabemu_pt entries; the same
inputs and code give the same numbers), the opt-out switch on stored inputs, what `Registry.check()` covers, threads and
the refusals. No test here runs velocileptors; CAMB is not run either (the opt-out tests give the bias anchor the stored
linear P(k)), except in the one test under HALOEMU_PT_RUNTIME_TEST=1 that compares the default with the run-time path.
"""
import io
import json
import os
import pickle
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from haloemu.registry import PKG_ROOT, Registry, _sha256, artifact_dir, embedded_base_problems

Z = 0.25
LABEL = "tabemu_pt"
GRAVITIES = ("LCDM", "fRn1")
MOMENTS = ("m10", "c20", "c02")
CONSUMERS = ("b_nbar_pt", "xi_hh_nbar_pt", "vel_nbar_pt_m10", "vel_nbar_pt_c20", "vel_nbar_pt_c02", "vel_nbar_pt_m10_mixed37",
             "vel_nbar_pt_c20_mixed37", "vel_nbar_pt_c02_mixed37")
#: the label that serves each moment as the reference of this release holds it (2026-11-19: v5 on the 37 mixed37 shells; since
#: 2026-11-23 vel_nbar_pt_m10 is v6-grid59 on 59 shells and the v5 m10 is vel_nbar_pt_m10_mixed37; since 2026-11-27 the v5 c20 and
#: c02 are vel_nbar_pt_c20_mixed37 and vel_nbar_pt_c02_mixed37, and vel_nbar_pt_c20 / _c02 are the second moments on 59 shells,
#: which read the table emulator through vel_nbar_pt_m10)
VEL = {"m10": "vel_nbar_pt_m10_mixed37", "c20": "vel_nbar_pt_c20_mixed37", "c02": "vel_nbar_pt_c02_mixed37"}


def _released(*labels):
    """The labels released in this checkout. The public release leaves out the superseded 37-shell velocity emulators
    (the ``_mixed37`` labels); the checks that need them run only where they are released."""
    registry = Registry()
    return tuple(lab for lab in labels if registry.entry(lab, "LCDM", Z) is not None)


CONSUMERS = tuple(lab for lab in CONSUMERS if not lab.endswith("_mixed37") or _released(lab))
#: the velocity checks against the stored reference need the 37-shell emulators the reference was made with
VEL_MOMENTS = MOMENTS if len(_released(*VEL.values())) == len(VEL) else ()
#: the release date each consumer's metadata names
RELEASE_DATE = {"vel_nbar_pt_m10": "2026-11-25", "vel_nbar_pt_c20": "2026-11-27", "vel_nbar_pt_c02": "2026-11-27"}
#: the cases of the stored reference: one 100-box fiducial and the worst held-out point of ptbackbone's acceptance per gravity
CASES = [("LCDM", "fid"), ("LCDM", "h87"), ("fRn1", "F5"), ("fRn1", "h180")]
N_GPS = {"LCDM": 1217, "fRn1": 1569}
N_BLOCKS = {"LCDM": 41, "fRn1": 57}
RTOL = 1e-12            # the default path gives ptbackbone's served defaults (the acceptance of the release; in fact no difference)


def _src(g):
    return os.path.join(artifact_dir(LABEL, g, Z), "source")


def _close(a, b, rtol=RTOL):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.array_equal(np.isfinite(a), np.isfinite(b)) and np.allclose(a, b, rtol=rtol, atol=0, equal_nan=True)


@pytest.fixture(scope="module")
def reg():
    registry = Registry()
    if any(registry.entry(lab, g, Z) is None for lab in (LABEL,) + CONSUMERS for g in GRAVITIES):
        pytest.skip("the table emulator or the pt emulators are not released in this checkout")
    return registry


@pytest.fixture(scope="module")
def ref():
    out = {}
    for g in GRAVITIES:
        with np.load(os.path.join(_src(g), f"reference_{g}.npz")) as a:
            out[g] = {k: a[k] for k in a.files}
    return out


@pytest.fixture(scope="module")
def stored():
    """ptbackbone's stored inputs of the earlier releases at the fiducials (the linear P(k) of the CAMB anchor, the backbone
    tables of the training): what the opt-out path is tested on without a CAMB or velocileptors run."""
    out = {}
    for g in GRAVITIES:
        with np.load(os.path.join(artifact_dir("xi_hh_nbar_pt", g, Z), "source", f"reference_{g}.npz")) as a:
            out[g] = {k: a[k] for k in a.files}
    return out


@pytest.fixture()
def clean_caches():
    from haloemu.properties.pt_backbone import threshold as TH
    TH.clear_threshold_cache()
    yield
    TH.clear_threshold_cache()


# ------------------------------------------------------------------ the inventory, the files, the copied code
@pytest.mark.parametrize("gravity", GRAVITIES)
def test_entry_and_loading(reg, gravity):
    from haloemu.properties.pt_backbone import TABEMU_SOURCE_SHA256, TABEMU_TRAINED_SHA256
    from haloemu.properties.pt_backbone.tabemu import PTTableEmulator
    entry = reg.entry(LABEL, gravity, Z)
    assert entry["kind"] == "trained" and entry["artifact_class"] == "haloemu.properties.pt_backbone.tabemu.PTTableEmulator"
    assert "meta_sha256" in entry
    art = reg.load(LABEL, gravity, Z)                                               # verifies the emulator file's hash
    assert isinstance(art, PTTableEmulator) and art.gravity == gravity
    want = TABEMU_TRAINED_SHA256[f"<data_root>/tabemu/emulator/tabemu_{gravity}.npz"]
    src = entry["depends"][0]
    assert str(src["external"]).startswith("ptbackbone <data_root>/tabemu/emulator/") and src["dep_kind"] == "train-time"
    assert src["sha256"] == want == art.npz_sha256 == art.meta["ptbackbone"]["trained_sha256"]     # the bytes inside are ptbackbone's file
    rec = json.load(open(os.path.join(PKG_ROOT, src["json_path"])))
    assert _sha256(os.path.join(PKG_ROOT, src["json_path"])) == src["json_sha256"] and rec["sha256"] == want
    assert rec["components_total"] == N_GPS[gravity] == art.n_gps and len(art.blocks) == N_BLOCKS[gravity]
    code = next(d for d in entry["depends"] if "copied code" in d.get("dep_kind", ""))
    assert code["sha256_by_file"] == TABEMU_SOURCE_SHA256
    refdep = next(d for d in entry["depends"] if d.get("role") == "acceptance reference")
    assert _sha256(os.path.join(PKG_ROOT, refdep["path"])) == refdep["sha256"]
    assert tuple(art.theta_keys) == (("Omega_m", "h", "n_s", "S_8") + (("logf_R0",) if gravity == "fRn1" else ()))
    assert art.meta["release"]["date"] == "2026-11-19" and art.meta["seed_treatment"]["predict_time_block"] == "none"
    assert art.r_range == (0.5, 300.0) and art.coord.size == sum(s.stop - s.start for s in art.columns.values())
    # the design box is the training range of the bias emulator of the gravity
    b = reg.load("b_nbar_pt", gravity, Z)
    assert np.allclose(art.theta_lo, b.theta_lo, rtol=0, atol=1e-12) and np.allclose(art.theta_hi, b.theta_hi, rtol=0, atol=1e-12)
    assert np.allclose(art.x_mean, 0.5 * (art.theta_lo + art.theta_hi))
    acc = entry["accuracy"]["held_out_pct_rms_p99_max"]
    assert acc["xi_hh"][0] <= 0.1 and acc["c20"][2] <= 2.0 and entry["accuracy"]["reproduction"]["criteria_met"] is True
    assert entry["accuracy"]["reproduction"]["default_path_largest_relative_difference"] <= RTOL
    if gravity == "LCDM":
        assert art.base_artifact is None and art.lcdm_sha256 is None and not any(d.get("property") for d in entry["depends"])
    else:
        lcdm = reg.entry(LABEL, "LCDM", Z)
        base = next(d for d in entry["depends"] if d.get("dep_kind") == "embedded-base")
        assert base["property"] == LABEL and base["gravity"] == "LCDM" and base["pinned_sha256"] == lcdm["sha256"]
        assert art.lcdm_sha256 == reg.load(LABEL, "LCDM", Z).npz_sha256 == base["lcdm_file_sha256"]
        assert art.lcdm_copy_differences() == []                                    # every array of the copy is the LCDM file's
        art.check_lcdm_copy()


def test_copied_code_names_its_origin():
    from haloemu.properties import pt_backbone as PB
    from haloemu.properties.pt_backbone import tabemu_exact
    folder = os.path.dirname(PB.__file__)
    for rel, sha in PB.TABEMU_SOURCE_SHA256.items():
        text = open(os.path.join(folder, PB.TABEMU_SOURCE_MODULE[rel])).read()
        assert sha in text[:4000] and rel in text[:4000] and PB.TABEMU_PTBACKBONE_COMMIT in text[:400], rel
        assert not any(ln.lstrip().startswith(("from ptbb", "import ptbb")) for ln in text.split("\n")), rel
    # the files copied again for the table emulator carry the new checksum, and the table of what they replaced is complete
    both = {**PB.SOURCE_SHA256, **PB.VELOCITY_SOURCE_SHA256}
    modules = {**PB.SOURCE_MODULE, **PB.VELOCITY_SOURCE_MODULE}
    assert set(PB.SOURCE_RECOPIED_20261119) == {"ptbb/emu/thrbias.py", "ptbb/smallscale/predict.py", "ptbb/smallscale/model.py", "ptbb/velthr/model.py"}
    for rel, was in PB.SOURCE_RECOPIED_20261119.items():
        head = open(os.path.join(folder, modules[rel])).read(4000)
        # ptbb/velthr/model.py was copied once more on 2026-11-23 (the m10 emulator on grid59), from another commit
        commit = PB.VELOCITY_GRID59_PTBACKBONE_COMMIT if rel in PB.VELOCITY_SOURCE_RECOPIED_20261123 else PB.TABEMU_PTBACKBONE_COMMIT
        assert both[rel] != was and both[rel] in head and commit in head, rel
    assert not hasattr(tabemu_exact, "theory_inputs") and hasattr(tabemu_exact, "twin") and hasattr(tabemu_exact, "anchor")


def test_plugin_and_entries_of_the_consumers(reg):
    from haloemu.properties import get_plugin_class
    plug = get_plugin_class(LABEL)("LCDM", Z)
    assert plug.name == LABEL and plug.artifact_class.__name__ == "PTTableEmulator"
    with pytest.raises(NotImplementedError):
        plug.build(None)
    for lab in CONSUMERS:
        for g in GRAVITIES:
            deps = [d for d in reg.entry(lab, g, Z)["depends"] if d.get("property") == LABEL]
            assert sorted(d.get("gravity", g) for d in deps) == sorted({g, "LCDM"}), (lab, g)
            for d in deps:                                                           # pinned to the released table emulator files
                assert d["dep_kind"] == "predict-time" and d["pinned_sha256"] == reg.entry(LABEL, d.get("gravity", g), Z)["sha256"]
            art = reg.load(lab, g, Z)
            # vel_nbar_pt_m10 was released again on 2026-11-23 (velthr-m10-v6-grid59) and on 2026-11-25 (after its independent
            # review), still on the table emulator by default; vel_nbar_pt_c20 / _c02 are the second moments since 2026-11-27
            assert art.meta["release"]["date"] == RELEASE_DATE.get(lab, "2026-11-19")
            assert "tables='emulated'" in art.meta["theory_inputs"]["default"]
            assert art._registry is reg and art.table_emulator() is reg.load(LABEL, g, Z)


# ------------------------------------------------------------------ the round trip
def test_round_trip_and_pin_in_a_scratch_registry(reg, ref, tmp_path):
    """The released object through pickle and through a scratch registry: the same bytes inside, the same numbers; a consumer's
    pin on it is checked by that registry's `check()`."""
    art = reg.load(LABEL, "LCDM", Z)
    th = ref["LCDM"]["h87__theta"]
    want = art.predict(th)
    again = pickle.loads(pickle.dumps(art))
    assert again._em is None and again._registry is None and again.npz == art.npz and again.npz_sha256 == art.npz_sha256
    assert np.array_equal(again.predict(th), want)
    scratch = Registry(root=str(tmp_path))
    e = scratch.register(LABEL, "LCDM", Z, artifact=art, kind="trained", meta=art.meta, depends=[], accuracy={}, pin_meta=True)
    back = Registry(root=str(tmp_path)).load(LABEL, "LCDM", Z)
    assert back is not art and back.npz_sha256 == art.npz_sha256 and np.array_equal(back.predict(th), want)
    assert back.meta["ptbackbone"]["trained_sha256"] == art.npz_sha256
    # a recipe-like entry that reads it: pinned by register; a re-released table emulator is reported by check()
    scratch.register("b_nbar", "LCDM", Z, kind="derived", depends=[{"property": LABEL, "dep_kind": "predict-time"}])
    pinned = scratch.entry("b_nbar", "LCDM", Z)["depends"][0]["pinned_sha256"]
    assert pinned == e["sha256"] and Registry(root=str(tmp_path)).check()["problems"] == []
    other = pickle.loads(pickle.dumps(art))
    other.meta = {**art.meta, "note": "released again"}
    e2 = scratch.register(LABEL, "LCDM", Z, artifact=other, kind="trained", meta=other.meta, depends=[], accuracy={}, pin_meta=True)
    assert e2["sha256"] != e["sha256"]
    problems = Registry(root=str(tmp_path)).check()["problems"]
    assert [(p["kind"], p["key"]) for p in problems] == [("pin", "b_nbar/LCDM/z0.25")] and LABEL in problems[0]["detail"]


# ------------------------------------------------------------------ ptbackbone's numbers
@pytest.mark.parametrize("gravity,case", CASES)
def test_table_emulator_reproduces_ptbackbone(reg, ref, gravity, case):
    art = reg.load(LABEL, gravity, Z)
    R = ref[gravity]
    th = R[case + "__theta"]
    flat = art.predict(th)
    assert flat.shape == (1, art.coord.size) and np.array_equal(flat[0], R[case + "__curves_flat"])
    assert list(R["block_names"]) == art.blocks and [s.stop - s.start for s in art.columns.values()] == list(R["block_sizes"])
    assert np.array_equal(art.theta_lo, R["box_lo"]) and np.array_equal(art.theta_hi, R["box_hi"])
    inp = art.inputs(th)
    for k in ("lin_k", "lin_pk", "sigma_u2", "u", "f", "D_ratio", "aH"):
        assert np.array_equal(np.asarray(inp[k], float), R[f"{case}__inp__{k}"]), k
    assert inp["source"] == "emulated" and inp["gravity"] == gravity and inp["T_Xi00"].shape == (5, 5, inp["r_lat"].size)
    assert inp["r_lat"][0] <= 0.5 and inp["r_lat"][-1] >= 300.0 and inp["r_lin"][0] <= 0.5 and inp["r_lin"][-1] >= 300.0
    cols = art.columns
    assert np.array_equal(inp["T_Xi00"][0, 1], flat[0][cols["T_Xi00:01"]]) and np.array_equal(inp["T_Xi00"][1, 0], inp["T_Xi00"][0, 1])
    assert np.array_equal(inp["T_Xi00"][0, 0], flat[0][cols["T_Xi00:00"]] + 1.0)   # that entry is emulated as T - 1
    assert np.array_equal(inp["CT_Xi02_s0"], inp["CT_Xi20_s0"]) and np.array_equal(inp["CT_Xi02_s2"], -0.5 * inp["CT_Xi20_s2"])
    if gravity == "fRn1":
        assert "lin_pk" not in cols and inp["dTza_Xi20"].shape == inp["T_Xi20"].shape and np.isfinite(inp["twin_sigma_u2"])
        # the anchor's spectrum and the twin are the LCDM emulator's at theta[:4]
        lcdm = reg.load(LABEL, "LCDM", Z).inputs(th[:4])
        assert np.array_equal(inp["lin_pk"], lcdm["lin_pk"]) and np.array_equal(inp["twin_psi_r"], lcdm["lin_psi_r"])
    inp["lin_pk"] *= 0.0                                                            # the returned arrays are copies
    assert np.array_equal(art.inputs(th)["lin_pk"], R[f"{case}__inp__lin_pk"])
    two = art.predict(np.array([th, art.x_mean]))                                   # several cosmologies, and a named one
    assert two.shape == (2, art.coord.size) and np.array_equal(two[0], flat[0])
    assert np.array_equal(art.predict(dict(zip(art.theta_keys, np.asarray(th, float).tolist()))), flat)
    assert np.array_equal(reg.predict(LABEL, gravity, Z, th), flat)
    assert np.array_equal(art.predict(th, seed_debias=False), flat)                 # inert


@pytest.mark.parametrize("gravity,case", CASES)
def test_default_path_reproduces_ptbackbone(reg, ref, clean_caches, gravity, case, monkeypatch):
    """`reg.predict` of the five labels with no keyword: ptbackbone's served defaults (XiHH(gravity).predict / predict_levels,
    VelThr(moment, gravity).predict, the bias with the table emulator's anchor), with neither CAMB nor velocileptors."""
    from haloemu.properties.pt_backbone import runtime as RT

    def never(*a, **k):
        raise AssertionError("the default path ran the run-time pipeline")
    monkeypatch.setattr(RT, "linear_pk", never)
    monkeypatch.setattr(RT, "lpt_tables", never)
    R = ref[gravity]
    pre = case + "__"
    th = R[pre + "theta"]
    sha = reg.load(LABEL, gravity, Z).npz_sha256
    b = reg.predict("b_nbar_pt", gravity, Z, th)
    assert _close(b["b1E"], R[pre + "b1E"]) and _close(b["alpha0"], R[pre + "alpha0"])
    assert _close(b["b1E_err_frac"], R[pre + "b1E_sigma_frac"]) and _close(b["alpha0_err"], R[pre + "alpha0_sigma"])
    ti = b["validity"]["theory_inputs"]
    assert ti["tables"] is None and ti["anchor_linear_pk"] == "the table emulator tabemu_pt" and ti["table_emulator"]["sha256"] == sha
    e = reg.predict("b_nbar_pt", gravity, Z, th, lg_nbar=R["lgn_extrap"], extrapolate=True)
    assert e["extrapolated"].all() and _close(e["b1E"], R[pre + "ext_b1E"]) and _close(e["b1E_err_frac"], R[pre + "ext_sigma_frac"])
    assert _close(e["lg_mass_cut"], R[pre + "ext_mcut"])
    x = reg.predict("xi_hh_nbar_pt", gravity, Z, th)
    assert x["xi"].shape == (406, 40) and _close(x["xi"], R[pre + "bins_xi"]) and np.array_equal(x["ok"], R[pre + "bins_ok"])
    assert _close(x["b1E"], R[pre + "b1E"]) and _close(x["alpha0"], R[pre + "alpha0"])
    v = x["validity"]
    assert v["route_selection"] == {"served": "pt_threshold", "tables": "emulated", "r": "bin averages", "growth": "lcdm" if gravity == "LCDM" else "fR"}
    assert v["theory_inputs"]["tables"] == "emulated" and v["theory_inputs"]["table_emulator"]["r_range_Mpc_h"] == [0.5, 300.0]
    p = reg.predict("xi_hh_nbar_pt", gravity, Z, th, r=R["r_points"])
    assert _close(p["xi"], R[pre + "points_xi"]) and R["r_points"].max() == 250.0
    # ptbackbone's continuation of the four samples beyond the trained edge is continuation="rule" (the default until 2026-12-08)
    lv = reg.predict("xi_hh_nbar_pt", gravity, Z, th, lg_nbar=R["lg_levels"], continuation="rule")
    assert _close(lv["xi"], R[pre + "levels_bins_xi"]) and _close(lv["b1E"], R[pre + "levels_bins_b1"])
    assert lv["extrapolated"].tolist() == [False] * 4 + [True] * 4 and _close(lv["lg_mass_cut"][4:], R[pre + "levels_bins_lgM_cut_abundance_matched"][4:])
    lp = reg.predict("xi_hh_nbar_pt", gravity, Z, th, lg_nbar=R["lg_levels"], r=R["r_points"], continuation="rule")
    assert _close(lp["xi"], R[pre + "levels_points_xi"])
    for m in VEL_MOMENTS:
        res = reg.predict(VEL[m], gravity, Z, th)
        assert res[m].shape == (406, 37) and _close(res[m], R[f"{pre}{m}__M"]) and _close(res["M_PT"], R[f"{pre}{m}__pt"])
        assert _close(res["M_ref"], R[f"{pre}{m}__ref"]) and _close(res["nuisance"], R[f"{pre}{m}__nuis"])
        assert np.array_equal(res["not_emulated"], R[f"{pre}{m}__below_floor"]) and _close(res["b1E"], R[pre + "b1E"])
        assert res["validity"]["route_selection"]["tables"] == "emulated" and res["validity"]["theory_inputs"]["table_emulator"]["sha256"] == sha
    # the plain labels and the mass-bin recipe take the default with their ingredients
    assert np.array_equal(reg.predict("b_nbar", gravity, Z, th)["b1E"], b["b1E"])
    assert np.array_equal(reg.predict("xi_hh_nbar", gravity, Z, th)["xi"], x["xi"], equal_nan=True)


# ------------------------------------------------------------------ the opt-out
def _seed_camb_anchor(art, S, case):
    from haloemu.properties.pt_backbone import threshold as TH
    TH.set_anchor_from_linear_pk(art.state, S[case + "__theta"], S[case + "__pk_k"], S[case + "__pk"])


@pytest.mark.parametrize("gravity,case", [("LCDM", "fid"), ("fRn1", "F5")])
def test_opt_out_switch(reg, stored, clean_caches, gravity, case):
    """`tables="runtime"` is the path of the earlier releases: with the CAMB anchor's stored linear P(k) and the stored tables in
    the run-time cache it gives their numbers; the default differs from it by the table emulator's small error only."""
    from haloemu.properties.pt_backbone import threshold as TH
    S = stored[gravity]
    th = S[case + "__theta"]
    b, x = reg.load("b_nbar_pt", gravity, Z), reg.load("xi_hh_nbar_pt", gravity, Z)
    _seed_camb_anchor(b, S, case)
    run = b.predict(th, tables="runtime")
    assert _close(run["b1E"], S[case + "__b1E"], rtol=1e-10) and run["validity"]["theory_inputs"]["anchor_linear_pk"] == "CAMB"
    assert run["validity"]["theory_inputs"]["table_emulator"] is None
    assert np.array_equal(b.predict(th, tables="exact")["b1E"], run["b1E"])        # ptbackbone's word for the same path
    fast = b.predict(th)
    assert np.array_equal(b.predict(th, tables="emulated")["b1E"], fast["b1E"])
    d = np.abs(fast["b1E"] / run["b1E"] - 1)
    assert 0 < d.max() < 5e-4                                                       # two different linear P(k): close, not equal
    ext_run = b.predict(th, lg_nbar=[-6.031], extrapolate=True, tables="runtime")["b1E"][0]
    ext_fast = b.predict(th, lg_nbar=[-6.031], extrapolate=True)["b1E"][0]
    assert 0 < abs(ext_fast / ext_run - 1) < 5e-4
    for bad in ("camb", "stored", None, True):
        with pytest.raises(ValueError, match="tables must be"):
            b.predict(th, tables=bad)
        with pytest.raises(ValueError, match="tables must be"):
            x.predict(th, tables=bad)
    # xi: the run-time path reads its own cache (here the stored tables of the training), not the table emulator
    TH._TABLE_CACHE[(gravity,) + TH._theta_key(th)] = TH.as_tables({k: S[f"{case}__stored__tab_{k}"] for k in ("rl", "T", "C", "rlin", "xlin")})
    xr = x.predict(th, tables="runtime")
    assert _close(xr["xi"], S[case + "__stored__bins_xi"], rtol=1e-10) and xr["validity"]["route_selection"]["tables"] == "runtime"
    assert xr["validity"]["theory_inputs"] == {**xr["validity"]["theory_inputs"], "tables": "runtime", "anchor_linear_pk": "CAMB", "table_emulator": None}
    xf = x.predict(th)
    assert xf["validity"]["route_selection"]["tables"] == "emulated" and not np.array_equal(xf["xi"], xr["xi"], equal_nan=True)
    s = (xf["r"] > 2.03) & (xf["r"] < 50.5)
    frac = np.abs(xf["xi"][:, s] / xr["xi"][:, s] - 1)
    assert np.nanmedian(np.nanmean(frac, axis=1)) < 0.015                           # CAMB's P(k) against the simulation's IC table, as before
    # given tables keep the CAMB anchor whatever the default is
    given = x.predict_from_tables(th, {k: S[f"{case}__stored__tab_{k}"] for k in ("rl", "T", "C", "rlin", "xlin")})
    assert np.array_equal(given["xi"], xr["xi"], equal_nan=True) and given["validity"]["theory_inputs"]["anchor_linear_pk"] == "CAMB"
    assert given["validity"]["route_selection"]["tables"] == "given"


def test_mass_bin_recipe_passes_the_keyword_on(reg, stored, clean_caches):
    from haloemu.properties import xi_hh_massbin as MB
    from haloemu.properties.pt_backbone import threshold as TH
    S = stored["LCDM"]
    th = np.asarray(S["fid__theta"], float)
    fast = reg.predict("xi_hh_massbin", "LCDM", Z, th)
    assert fast["validity"]["threshold_emulator"]["route_selection"]["tables"] == "emulated"
    _seed_camb_anchor(reg.load("xi_hh_nbar_pt", "LCDM", Z), S, "fid")
    TH._TABLE_CACHE[("LCDM",) + TH._theta_key(th)] = TH.as_tables({k: S[f"fid__stored__tab_{k}"] for k in ("rl", "T", "C", "rlin", "xlin")})
    run = reg.predict("xi_hh_massbin", "LCDM", Z, th, tables="runtime")
    assert run["validity"]["threshold_emulator"]["route_selection"]["tables"] == "runtime"
    assert np.array_equal(run["xi_hh"], MB.predict_unregistered(reg, "LCDM", th, tables="runtime")["xi_hh"], equal_nan=True)
    ok = np.isfinite(fast["xi_hh"]) & np.isfinite(run["xi_hh"]) & (fast["r"][None, None] > 2.03) & (fast["r"][None, None] < 30)
    assert ok.sum() > 1000 and np.median(np.abs(fast["xi_hh"][ok] / run["xi_hh"][ok] - 1)) < 0.02
    assert not np.array_equal(fast["b_bin"], run["b_bin"]) and np.allclose(fast["b_bin"], run["b_bin"], rtol=5e-4)


# ------------------------------------------------------------------ what check() covers
def _other_file(art, factor=1.0 + 1e-6):
    """A table emulator object of the same gravity whose file differs (its linear means scaled)."""
    from haloemu.properties.pt_backbone.tabemu import PTTableEmulator
    with np.load(io.BytesIO(art.npz), allow_pickle=False) as d:
        arr = {k: d[k] for k in d.files}
    arr["beta"] = arr["beta"] * factor
    buf = io.BytesIO()
    np.savez(buf, **arr)
    return PTTableEmulator(buf.getvalue(), gravity=art.gravity, meta={})


def test_check_coverage(reg, ref):
    """`Registry.check()` is clean on the released entries, and what it relies on reports a wrong table emulator: a different
    LCDM file against the copy inside the fRn1 file (the predictions, and the recorded sha256 at prediction time)."""
    labels = (LABEL,) + CONSUMERS + ("b_nbar", "xi_hh_nbar", "xi_hh_massbin")
    assert [p for p in reg.check()["problems"] if any(f"{lab}/" in p.get("key", "") for lab in labels)] == []
    fr, lcdm = reg.load(LABEL, "fRn1", Z), reg.load(LABEL, "LCDM", Z)
    dep = next(d for d in reg.entry(LABEL, "fRn1", Z)["depends"] if d.get("dep_kind") == "embedded-base")
    base = fr.base_artifact
    assert base is not None and tuple(base.theta_keys) == tuple(lcdm.theta_keys)
    assert np.array_equal(base.predict(lcdm.x_mean), lcdm.predict(lcdm.x_mean))    # the copy predicts what the LCDM entry does
    assert embedded_base_problems("tabemu_pt/fRn1/z0.25", fr, lcdm, dep) == []
    other = _other_file(lcdm)
    assert other.npz_sha256 != lcdm.npz_sha256
    problems = embedded_base_problems("tabemu_pt/fRn1/z0.25", fr, other, dep)
    assert len(problems) == 1 and problems[0]["kind"] == "embedded" and "predicts differently" in problems[0]["detail"]
    with pytest.raises(ValueError, match="carries the LCDM emulator"):
        fr.check_lcdm_copy(other)
    with pytest.raises(ValueError, match="carries the LCDM emulator"):
        fr.check_lcdm_copy(SimpleNamespace(npz_sha256=None))
    assert other.base_artifact is None and other.lcdm_copy_differences() == []     # an LCDM file has no copy inside
    bad_copy = SimpleNamespace(npz=other.npz, npz_sha256=other.npz_sha256)
    assert fr.lcdm_copy_differences(bad_copy) == ["beta"]


def test_another_file_clears_the_caches_and_the_anchors(reg, ref, clean_caches):
    """Putting another table emulator file in use drops the cached inputs and the bias anchors made from the old one (ptbackbone's
    review fix: no stale anchors), and takes the fRn1 emulator out of use until its LCDM copy is checked again."""
    from haloemu.properties.pt_backbone import tabemu_api as API
    from haloemu.properties.pt_backbone import thrbias as TB
    lcdm, fr = reg.load(LABEL, "LCDM", Z), reg.load(LABEL, "fRn1", Z)
    th5 = ref["fRn1"]["F5__theta"]
    b = reg.predict("b_nbar_pt", "fRn1", Z, th5)["b1E"]
    assert API._EMULATORS["LCDM"].haloemu_sha256 == lcdm.npz_sha256 and API._EMULATORS["fRn1"].haloemu_sha256 == fr.npz_sha256
    assert any(isinstance(k[-1], str) and k[-1] == "tabemu" for k in TB._ANCHORS) and len(API._INPUTS) > 0
    other = _other_file(lcdm, 1.0 + 1e-3)
    try:
        other.activate()
        assert API._EMULATORS["LCDM"] is other.emulator() and "fRn1" not in API._EMULATORS
        assert len(API._INPUTS) == 0 and not any(isinstance(k[-1], str) and k[-1] == "tabemu" for k in TB._ANCHORS)
        assert not np.array_equal(other.inputs(th5[:4])["lin_pk"], lcdm.emulator().inputs(th5[:4])["lin_pk"])
    finally:
        fr.activate()                                    # the released entries again (the LCDM one first, the copy checked)
    assert API._EMULATORS["LCDM"].haloemu_sha256 == lcdm.npz_sha256 and API._EMULATORS["fRn1"].haloemu_sha256 == fr.npz_sha256
    assert np.array_equal(reg.predict("b_nbar_pt", "fRn1", Z, th5)["b1E"], b)
    # the same file loaded through another registry is the same emulator in use: nothing is cleared
    n = len(API._INPUTS)
    again = Registry().load(LABEL, "fRn1", Z)
    again.activate()
    assert again is not fr and again.emulator() is fr.emulator() and len(API._INPUTS) == n


# ------------------------------------------------------------------ threads
def test_threads(reg, clean_caches):
    """Concurrent predictions give the serial numbers: the per-thread buffers of the Gaussian-process weights, the locks on the
    api's caches and on the anchor cache (ptbackbone's review fix), and haloemu's layer on top."""
    rng = np.random.default_rng(20261119)
    for g in GRAVITIES:
        art = reg.load(LABEL, g, Z)
        lo, hi = art.theta_lo, art.theta_hi
        thetas = lo + rng.uniform(0.05, 0.95, size=(12, lo.size)) * (hi - lo)
        serial = [art.predict(t)[0] for t in thetas]
        bias = [reg.predict("b_nbar_pt", g, Z, t)["b1E"] for t in thetas[:6]]
        art.activate()
        from haloemu.properties.pt_backbone import threshold as TH
        TH.clear_threshold_cache()
        out, errors = {}, []

        def work(k):
            try:
                for i in range(len(thetas)):
                    j = (i + k) % len(thetas)
                    out[(k, j)] = art.predict(thetas[j])[0]
                    if j < 6:
                        out[(k, j, "b")] = reg.predict("b_nbar_pt", g, Z, thetas[j])["b1E"]
                    if j == k % len(thetas):
                        out[(k, j, "pk")] = art.inputs(thetas[j])["lin_pk"]
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))
        threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
        for key, v in out.items():
            if len(key) == 2:
                assert np.array_equal(v, serial[key[1]]), (g, key)
            elif key[2] == "b":
                assert np.array_equal(v, bias[key[1]]), (g, key)
        assert sum(len(k) == 3 and k[2] == "pk" for k in out) == 8


# ------------------------------------------------------------------ the refusals
@pytest.mark.parametrize("gravity", GRAVITIES)
def test_refusals(reg, ref, gravity, monkeypatch):
    from haloemu.properties.pt_backbone import tabemu as TE
    from haloemu.properties.pt_backbone.thrbias import RangeError
    art = reg.load(LABEL, gravity, Z)
    th = np.asarray(ref[gravity]["fid__theta" if gravity == "LCDM" else "F5__theta"], float)
    outside = [np.r_[0.5, th[1:]], np.r_[th[:3], 0.60, th[4:]]] + ([np.r_[th[:4], -7.5], np.r_[th[:4], -3.9]] if gravity == "fRn1" else [])
    for bad in outside:
        with pytest.raises(ValueError, match="outside the design box"):
            art.predict(bad)
        with pytest.raises(ValueError, match="outside the design box"):
            art.inputs(bad)
    nan = th.copy()
    nan[2] = np.nan
    with pytest.raises(ValueError):
        art.predict(nan)
    with pytest.raises(ValueError, match="not finite"):                              # ptbackbone's own refusal (its review fix)
        art.emulator().check(nan)
    with pytest.raises(ValueError):
        art.predict(th[:3])
    with pytest.raises(ValueError):
        art.inputs([th, th])                                                         # one cosmology per call for the dict
    with pytest.raises(NotImplementedError):
        art.predict(th, return_var=True)
    with pytest.raises(NotImplementedError):
        art.predict_cov(th)
    # the pt emulators refuse a theta outside the design with their own RangeError before the table emulator is read
    def never(*a, **k):
        raise AssertionError("the table emulator was read for a theta outside the design")
    monkeypatch.setattr(TE, "released", never)
    for lab in CONSUMERS:
        for bad in outside:
            with pytest.raises(RangeError):
                reg.predict(lab, gravity, Z, bad)
    monkeypatch.undo()
    # where tabemu_pt is not released the default says so and names the opt-out
    lone = pickle.loads(pickle.dumps(reg.load("b_nbar_pt", gravity, Z)))
    lone.bind_registry(Registry(root=os.path.join(PKG_ROOT, "artifacts", "no_such_root")))
    with pytest.raises(FileNotFoundError, match="tables='runtime'"):
        lone.predict(th)


# ------------------------------------------------------------------ the default against the run-time path (slow)
@pytest.mark.slow
@pytest.mark.skipif(os.environ.get("HALOEMU_PT_RUNTIME_TEST") != "1",
                    reason="one run-time prediction (CAMB, velocileptors; about a minute): set HALOEMU_PT_RUNTIME_TEST=1")
def test_default_against_the_runtime_path_at_a_held_out_point(reg, ref, clean_caches):
    """Everything computed at run time inside haloemu (tables="runtime") against the default, at the worst LCDM held-out point
    of ptbackbone's acceptance: within its limits there (largest error below 2 per cent of the larger of the value and 2 per
    cent of the pair's largest value; b1 within 1e-4)."""
    th = ref["LCDM"]["h87__theta"]
    fast_b, run_b = reg.predict("b_nbar_pt", "LCDM", Z, th), reg.predict("b_nbar_pt", "LCDM", Z, th, tables="runtime")
    assert 0 < np.abs(fast_b["b1E"] / run_b["b1E"] - 1).max() < 1e-4
    fast, run = reg.predict("xi_hh_nbar_pt", "LCDM", Z, th), reg.predict("xi_hh_nbar_pt", "LCDM", Z, th, tables="runtime")
    assert run["validity"]["route_selection"]["tables"] == "runtime"

    def err(a, b):
        scale = np.maximum(np.abs(b), 0.02 * np.nanmax(np.abs(b), axis=1, keepdims=True))
        return np.abs(a - b) / scale
    e = err(fast["xi"], run["xi"])
    assert np.nanmax(e) < 0.02 and np.sqrt(np.nanmean(e ** 2)) < 2e-3
    for m in VEL_MOMENTS:
        f, r = reg.predict(VEL[m], "LCDM", Z, th), reg.predict(VEL[m], "LCDM", Z, th, tables="runtime")
        assert r["validity"]["route_selection"]["tables"] == "runtime" and np.array_equal(np.isfinite(f[m]), np.isfinite(r[m]))
        e = err(f[m], r[m])
        assert np.nanmax(e) < 0.02 and np.sqrt(np.nanmean(e ** 2)) < 2e-3, m
