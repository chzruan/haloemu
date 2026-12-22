"""The density-threshold emulators at other redshifts (released 2026-12-19 by
haloemu/campaigns/pt_backbone_redshift_release_20261219.py): ``b_nbar_pt`` and ``xi_hh_nbar_pt`` at any true redshift from 0.25
to 1.00, the entries of the trained redshifts 0.5054, 0.7482, 0.9990 (``b_nbar_pt_node``, ``xi_hh_nbar_pt_node``) and the table
emulators behind their default path (``tabemu_pt_low_s8``, ``tabemu_pt_node``).

Light by default (about a minute; no CAMB, no velocileptors): the inventory, the checksums of ptbackbone's files and of the
copied code, the one redshift table, the z = 0.25 emulators answering as before, ptbackbone's own predictions reproduced at the
three trained redshifts and between them (`source/reference_<gravity>.npz` of the entries of 0.50: the same inputs and code give
the same numbers), the dictionaries, the refusals. The run-time path (CAMB, velocileptors at another redshift; about a minute)
runs only with HALOEMU_PT_RUNTIME_TEST=1.

Since 2026-12-20 samples beyond the trained edge follow the measured ratio by default at these redshifts too
(test_continuation_measured_redshift.py); ptbackbone's own numbers for such samples are its rule, asked for here with
``continuation="rule"``.
"""
import ast
import hashlib
import io
import json
import os

import numpy as np
import pytest

from haloemu.registry import PKG_ROOT, Registry, _sha256, artifact_dir, artifact_path

GRAVITIES = ("LCDM", "fRn1")
LABELS = (0.50, 0.75, 1.00)
Z_EXACT = {0.25: 0.25384, 0.50: 0.5053892936713436, 0.75: 0.7481906227055, 1.00: 0.9989605405189299}
DELTA_MEAN = {0.25: 263.4, 0.50: 230.9, 0.75: 213.5, 1.00: 202.6}
SERVED = ("b_nbar_pt", "xi_hh_nbar_pt")
B_NODE, XI_NODE, TAB_NODE, LOW_S8 = "b_nbar_pt_node", "xi_hh_nbar_pt_node", "tabemu_pt_node", "tabemu_pt_low_s8"
BIAS_FOLDER = {0.50: "EMU_thr_z0.50b", 0.75: "EMU_thr_z0.75", 1.00: "EMU_thr_z1.00"}       # 0.50: set b, the served one
SMALL_FOLDER = {0.50: "z0.50b", 0.75: "z0.75", 1.00: "z1.00"}
SMALL_FILE = {"LCDM": "emulator_LCDM.npz", "fRn1": "emulator_fRn1_plusF5.npz"}
VERSIONS = {0.50: {"bias": "thr_z0.50b", "smallscale": "smallscale-z0.50b"}, 0.75: {"bias": "thr_z0.75", "smallscale": "smallscale-z0.75"},
            1.00: {"bias": "thr_z1.00", "smallscale": "smallscale-z1.00"}}
CASE = "new"            # (0.30, 0.70, 0.965, 0.80[, -5.5]): neither a fiducial nor a design point
RTOL = 1e-10            # "the same inputs give the same numbers": the acceptance criterion of the release (in fact no difference)
NODES = [(g, k) for g in GRAVITIES for k in LABELS]


def _close(a, b, rtol=RTOL):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a, b, rtol=rtol, atol=0, equal_nan=True)


@pytest.fixture(scope="module")
def reg():
    registry = Registry()
    if any(registry.entry(lab, g, k) is None for lab in (B_NODE, XI_NODE) for g, k in NODES) or registry.entry(LOW_S8, "LCDM", 0.25) is None:
        pytest.skip("the emulators of the redshifts 0.50, 0.75, 1.00 are not released in this checkout")
    return registry


@pytest.fixture(scope="module")
def ref():
    out = {}
    for g in GRAVITIES:
        with np.load(os.path.join(artifact_dir(XI_NODE, g, 0.50), "source", f"reference_{g}.npz")) as a:
            out[g] = {k: a[k] for k in a.files}
    return out


def _theta(ref, g, case=CASE):
    return np.asarray(ref[g][f"{case}__theta"], float)


# ------------------------------------------------------------------ the redshift table, the inventory, the files, the copied code
def test_one_redshift_table():
    from haloemu.properties import pt_backbone as PB
    from haloemu.properties.pt_backbone import redshifts as RZ
    from haloemu.properties.pt_backbone import tabemu_redshift as TR
    from haloemu.properties.pt_backbone import threshold_redshift as TZ
    assert TZ.REDSHIFTS is RZ.REDSHIFTS and TZ.LABELS == TR.LABELS == LABELS
    for k in (0.25,) + LABELS:
        assert RZ.REDSHIFTS[k] == {"z": Z_EXACT[k], "delta_mean": DELTA_MEAN[k]}
    assert RZ.SERVED_SET == {0.50: "b"} and RZ.zprod(0.50) == "z0.50b" and RZ.ztag(0.50) == "_z0.50b" and RZ.ztag(0.25) == ""
    text = open(RZ.__file__).read()
    a, b = text.index("# The redshifts of the threshold xi_hh / bias emulators"), text.index("# ---------------------------------------------------------------- end of the copy")
    assert hashlib.sha256(text[a:b].encode()).hexdigest() == PB.REDSHIFT_CONFIG_BLOCK_SHA256          # the block is ptbackbone's, unedited
    assert TZ.served_redshift(0.6) and TZ.served_redshift(1.0) and not TZ.served_redshift(1.01) and not TZ.served_redshift(0.2)
    assert TZ.trained_labels_for(0.7482) == (0.75,) and TZ.trained_labels_for(1.0) == (1.00,) and TZ.trained_labels_for(0.5) == (0.25, 0.50, 0.75, 1.00)


@pytest.mark.parametrize("label", [B_NODE, XI_NODE])
@pytest.mark.parametrize("gravity,key", NODES)
def test_entry_and_loading(reg, label, gravity, key):
    from haloemu.properties.pt_backbone import CURRENT_SOURCE_SHA256, REDSHIFT_TRAINED_SHA256
    from haloemu.properties.pt_backbone import threshold_redshift as TZ
    entry = reg.entry(label, gravity, key)
    assert entry["kind"] == "trained" and "meta_sha256" in entry
    assert entry["artifact_class"] == "haloemu.properties.pt_backbone.threshold_redshift." + ("BNbarPTNodeEmulator" if label == B_NODE else "XiHHNbarPTNodeEmulator")
    src = entry["depends"][0]
    want = REDSHIFT_TRAINED_SHA256[f"reports/{BIAS_FOLDER[key]}/final_emulator_{gravity}.pkl"]
    assert str(src["external"]).startswith(f"ptbackbone reports/{BIAS_FOLDER[key]}/") and src["dep_kind"] == "train-time"
    assert _sha256(os.path.join(PKG_ROOT, src["path"])) == src["sha256"] == want
    rec = json.load(open(os.path.join(PKG_ROOT, src["json_path"])))
    assert rec["sha256"] == want and rec["record"]["version"] == VERSIONS[key]["bias"] and rec["record"]["redshift"] == Z_EXACT[key]
    code = next(d for d in entry["depends"] if "code copied into haloemu/properties/pt_backbone" in str(d.get("external", "")))
    assert code["sha256_by_file"] == CURRENT_SOURCE_SHA256 and code["ptbackbone_commit"] == "2f4448a"
    refdep = next(d for d in entry["depends"] if d.get("role") == "acceptance reference")
    assert _sha256(os.path.join(PKG_ROOT, refdep["path"])) == refdep["sha256"]
    # the released emulators read at prediction time: the two LCDM table emulators, for f(R) the table emulator of the redshift,
    # and the z = 0.25 emulator of the interpolation in redshift; each pinned to the file that is there
    props = {(d["property"], d.get("gravity", gravity), float(d.get("redshift", key))) for d in entry["depends"] if d.get("property")}
    want_props = {("tabemu_pt", "LCDM", 0.25), (LOW_S8, "LCDM", 0.25), (label[:-5], gravity, 0.25)} | ({(TAB_NODE, "fRn1", key)} if gravity == "fRn1" else set())
    assert props == want_props
    for d in entry["depends"]:
        if d.get("property"):
            assert d["dep_kind"] == "predict-time"
            assert d["pinned_sha256"] == _sha256(artifact_path(d["property"], d.get("gravity", gravity), float(d.get("redshift", key))))
    art = reg.load(label, gravity, key)                                              # verifies the emulator file's hash
    assert isinstance(art, TZ.BNbarPTNodeEmulator if label == B_NODE else TZ.XiHHNbarPTNodeEmulator)
    assert art.redshift == key == art.label and art.z_exact == Z_EXACT[key] and art.delta_mean == DELTA_MEAN[key]
    A = (art.state["lcdm"] if gravity == "fRn1" else art.state)["anchor"]
    assert A["z"] == Z_EXACT[key] and A["delta_mean"] == DELTA_MEAN[key]            # the Tinker anchor at this redshift and its overdensity
    assert tuple(art.theta_keys) == (("Omega_m", "h", "n_s", "S_8") + (("logf_R0",) if gravity == "fRn1" else ()))
    assert art.meta["versions"] == VERSIONS[key] and art.meta["release"]["date"] == "2026-12-19" and art.meta["z_exact"] == Z_EXACT[key]
    assert art.meta["served_set"] == ("b" if key == 0.50 else "") and art.meta["seed_treatment"]["predict_time_block"] == "none"
    assert art.meta["n_train"] == 68 and 69 in art.meta["training_models"] and 65 not in art.meta["training_models"]
    assert art.lg_nbar.shape == (28,) and art.levels[0] == 32 and art.levels[-1] == 5 and np.all(np.diff(art.lg_nbar) < 0)
    z25 = reg.load(label[:-5], gravity, 0.25)
    assert np.allclose(art.lg_nbar, z25.lg_nbar, rtol=0, atol=1e-6) and np.array_equal(art.levels, z25.levels)       # the same samples as at 0.25
    assert np.allclose(art.theta_lo, z25.theta_lo, rtol=0, atol=1e-12) and np.allclose(art.theta_hi, z25.theta_hi, rtol=0, atol=1e-12)
    assert art.state["kind"] == ("product" if gravity == "fRn1" else "anchored")
    assert "limits" in art.meta["accuracy_statement"] and "per cent" in art.meta["accuracy_statement"]["b1E"]
    if gravity == "fRn1":
        assert art.meta["lcdm_artifact_sha256"] == REDSHIFT_TRAINED_SHA256[f"reports/{BIAS_FOLDER[key]}/final_emulator_LCDM.pkl"]
    if label == XI_NODE:
        assert art.smallscale_sha256 == REDSHIFT_TRAINED_SHA256[f"<data_root>/smallscale/{SMALL_FOLDER[key]}/emulator/{SMALL_FILE[gravity]}"]
        small = next(d for d in entry["depends"] if "/smallscale/" in str(d.get("external", "")) and d.get("sha256"))
        assert small["sha256"] == art.smallscale_sha256
        with np.load(io.BytesIO(art.smallscale_npz), allow_pickle=False) as a:
            assert float(a["redshift"]) == Z_EXACT[key]                             # the small-scale emulator of this redshift
        grid = next(d for d in entry["depends"] if d.get("grid_sha256"))
        assert _sha256(os.path.join(PKG_ROOT, grid["path"])) == grid["grid_sha256"]
        assert art.r.shape == (40,) and art.r_edges[0] == 0.5 and art.r_edges[-1] == 120.5 and len(art.pair_keys) == 406
        assert np.array_equal(art.r_edges, z25.r_edges)                              # the same shells as at 0.25


def test_table_emulator_entries(reg):
    from haloemu.properties.pt_backbone import CURRENT_SOURCE_SHA256, REDSHIFT_LCDM_PAIR_SHA256, REDSHIFT_TRAINED_SHA256, TABEMU_TRAINED_SHA256
    from haloemu.properties.pt_backbone import tabemu_redshift as TR
    low_entry, low = reg.entry(LOW_S8, "LCDM", 0.25), reg.load(LOW_S8, "LCDM", 0.25)
    assert isinstance(low, TR.PTTableEmulatorLowS8) and low.redshift == 0.25 and low.base_artifact is None
    assert low.npz_sha256 == REDSHIFT_TRAINED_SHA256["<data_root>/tabemu_lowS8/emulator/tabemu_LCDM.npz"] == low_entry["depends"][0]["sha256"]
    assert low.theta_lo[3] == pytest.approx(0.45) and low.theta_hi[3] == pytest.approx(0.65) and low.n_gps == 1223
    main = reg.load("tabemu_pt", "LCDM", 0.25)
    assert main.npz_sha256 == TABEMU_TRAINED_SHA256["<data_root>/tabemu/emulator/tabemu_LCDM.npz"]
    assert np.allclose(low.theta_lo[:3], main.theta_lo[:3]) and np.allclose(low.theta_hi[:3], main.theta_hi[:3]) and main.theta_lo[3] == pytest.approx(0.65)
    # one sha256 of the two LCDM files: ptbackbone's expression, the value every f(R) table emulator of the new redshifts records
    pair = hashlib.sha256((main.npz_sha256 + low.npz_sha256).encode()).hexdigest()
    assert pair == REDSHIFT_LCDM_PAIR_SHA256
    dep = [d for d in low_entry["depends"] if d.get("property")]
    assert [(d["property"], d["pinned_sha256"]) for d in dep] == [("tabemu_pt", reg.entry("tabemu_pt", "LCDM", 0.25)["sha256"])]
    for key in LABELS:
        entry, art = reg.entry(TAB_NODE, "fRn1", key), reg.load(TAB_NODE, "fRn1", key)
        assert isinstance(art, TR.PTTableEmulatorNode) and art.redshift == key and art.z_exact == Z_EXACT[key]
        assert art.npz_sha256 == REDSHIFT_TRAINED_SHA256[f"<data_root>/tabemu_z{key:.2f}/emulator/tabemu_fRn1.npz"] == entry["depends"][0]["sha256"]
        assert art.lcdm_sha256 == pair and art.base_artifact is None and float(art.emulator().meta["z"]) == Z_EXACT[key]
        pins = {d["property"]: d["pinned_sha256"] for d in entry["depends"] if d.get("property")}
        assert pins == {"tabemu_pt": reg.entry("tabemu_pt", "LCDM", 0.25)["sha256"], LOW_S8: low_entry["sha256"]}
        code = next(d for d in entry["depends"] if "copied code" in d.get("dep_kind", ""))
        assert code["sha256_by_file"] == CURRENT_SOURCE_SHA256
        b = reg.load(B_NODE, "fRn1", key)
        assert np.allclose(art.theta_lo, b.theta_lo, rtol=0, atol=1e-12) and np.allclose(art.theta_hi, b.theta_hi, rtol=0, atol=1e-12)
        left = json.load(open(os.path.join(artifact_dir(TAB_NODE, "fRn1", key), "source", "left_out_fRn1.json")))
        assert sorted(left["train"]) == sorted(art.meta["left_out_training_rows"]) and art.meta["accuracy_statement"]["pass_inside_limits"] is True
        assert art.meta["accuracy_statement"]["inside_limits_pct_rms_p99_max"]["xi"][0] <= 0.1
    # the z = 0.25 interface of tabemu_pt is not touched by the new table emulators
    from haloemu.properties.pt_backbone import tabemu_api as API
    low.activate()
    reg.load(TAB_NODE, "fRn1", 0.75).activate()
    main.activate()
    assert API._EMULATORS["LCDM"].haloemu_sha256 == main.npz_sha256


def test_another_lcdm_file_is_noticed(reg):
    """An f(R) table emulator of a new redshift refuses an LCDM pair it was not fitted against."""
    from types import SimpleNamespace
    from haloemu.properties.pt_backbone import tabemu_redshift as TR
    from haloemu.properties.pt_backbone import tabemu_zlcdm as ZL
    art = reg.load(TAB_NODE, "fRn1", 0.50)
    em = art.emulator()
    with ZL._LOCK:
        saved = dict(ZL._EM)
        ZL._EM["tabemu_lowS8"] = SimpleNamespace(haloemu_sha256="0" * 64)
    try:
        with pytest.raises(ValueError, match="fitted against"):
            art.check_lcdm_pair(em)
    finally:
        with ZL._LOCK:
            ZL._EM.clear()
            ZL._EM.update(saved)
    assert art.emulator() is em                                                      # the released pair is put in use again and accepted
    assert TR.pair_sha256(ZL._emulators().values()) == art.lcdm_sha256


def test_copied_code_names_its_origin():
    from haloemu.properties import pt_backbone as PB
    folder = os.path.dirname(PB.__file__)
    assert PB.REDSHIFT_PTBACKBONE_COMMIT == "2f4448a" and set(PB.SOURCE_RECOPIED_20261219) == {
        "ptbb/tabemu/emulator.py", "ptbb/tabemu/blocks.py", "ptbb/tabemu/api.py", "ptbb/tabemu/exact.py", "ptbb/smallscale/emulator.py",
        "ptbb/smallscale/model.py", "ptbb/smallscale/pipeline.py"}
    earlier = {**PB.SOURCE_SHA256, **PB.TABEMU_SOURCE_SHA256}
    for rel, sha in PB.REDSHIFT_SOURCE_SHA256.items():
        text = open(os.path.join(folder, PB.REDSHIFT_SOURCE_MODULE[rel])).read()
        assert sha in text[:4000] and rel in text[:4000] and PB.REDSHIFT_PTBACKBONE_COMMIT in text[:400], rel
        for node in ast.walk(ast.parse(text)):                                       # no import of ptbackbone is left
            names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names] if isinstance(node, ast.Import) else []
            assert not any(n == "ptbb" or n.startswith("ptbb.") for n in names), rel
        if rel in PB.SOURCE_RECOPIED_20261219:                                       # the header names the copy it replaces too
            assert PB.SOURCE_RECOPIED_20261219[rel] == earlier[rel] != sha and earlier[rel] in text[:4000], rel
    # the tables of the z = 0.25 entries are the record of their release and were not changed
    assert PB.CURRENT_SOURCE_SHA256 == {**earlier, **PB.REDSHIFT_SOURCE_SHA256}
    from haloemu.properties.pt_backbone import tabemu_exact
    assert not hasattr(tabemu_exact, "theory_inputs") and hasattr(tabemu_exact, "anchor")


def test_plugins_and_labels(reg):
    from haloemu.properties import PROPERTY_MODULES, get_plugin_class
    for lab in (B_NODE, XI_NODE, TAB_NODE, LOW_S8):
        cls = get_plugin_class(lab)
        assert cls.name == lab and lab in PROPERTY_MODULES
        with pytest.raises(NotImplementedError):
            cls("fRn1" if lab == TAB_NODE else "LCDM", 0.25 if lab == LOW_S8 else 0.5).build(None)
    # no entry of the new labels exists where none was released
    assert reg.entry(TAB_NODE, "LCDM", 0.50) is None and reg.entry(LOW_S8, "fRn1", 0.25) is None and reg.entry(B_NODE, "LCDM", 0.25) is None


# ------------------------------------------------------------------ z = 0.25 answers as before
@pytest.mark.parametrize("gravity", GRAVITIES)
def test_z025_is_the_released_emulator(reg, ref, gravity):
    from haloemu.properties.pt_backbone import threshold as TH
    from haloemu.properties.pt_backbone import threshold_redshift as TZ
    th = _theta(ref, gravity)
    for lab, cls in (("b_nbar_pt", TH.BNbarPTEmulator), ("xi_hh_nbar_pt", TH.XiHHNbarPTEmulator)):
        art = reg.load(lab, gravity, 0.25)
        assert type(art) is cls and not isinstance(art, TZ._NodeMixin)
        for z in (0.2538, 0.25384, 0.246, 0.2549):                                  # within the registry's tolerance of the label 0.25
            assert reg.load(lab, gravity, z) is art
    a, b = reg.predict("xi_hh_nbar_pt", gravity, 0.25, th), reg.predict("xi_hh_nbar_pt", gravity, 0.2538, th)
    assert np.array_equal(a["xi"], b["xi"], equal_nan=True) and a["redshift"] == b["redshift"] == 0.25 and "from_redshifts" not in a
    assert a["validity"]["versions"] == TH.VERSIONS[gravity]


# ------------------------------------------------------------------ ptbackbone's own predictions reproduced
@pytest.mark.parametrize("gravity,key", NODES)
def test_trained_redshift_reproduces_ptbackbone(reg, ref, gravity, key):
    R, th, z = ref[gravity], _theta(ref, gravity), Z_EXACT[key]
    pre = f"{CASE}__z{key:.2f}"
    lg, rp = [float(x) for x in R["levels_requested"]], [float(x) for x in R["r_points"]]
    x = reg.predict("xi_hh_nbar_pt", gravity, z, th)                                # the served label at the exact trained redshift
    assert _close(x["xi"], R[f"{pre}__bins__xi"]) and _close(x["b1E"], R[f"{pre}__bins__b1"]) and _close(x["alpha0"], R[f"{pre}__bins__alpha0"])
    assert np.array_equal(x["ok"], R[f"{pre}__bins__ok"]) and _close(x["r"], R[f"{pre}__bins__r"]) and _close(x["r_edges"], R[f"{pre}__bins__edges"])
    assert x["redshift"] == z and x["from_redshifts"] == [z] and x["method"] == "the emulator of this redshift" and x["redshift_exact"] == z
    assert x["xi"].shape == (406, 40) and x["xi_hh"].shape == (28, 28, 40) and x["kind"] == "bin averages" and x["continuation"] == "measured"
    assert np.array_equal(reg.predict("xi_hh_nbar_pt", gravity, z, th, continuation="rule")["xi"], x["xi"], equal_nan=True)       # no continued sample
    v = x["validity"]
    assert v["versions"] == VERSIONS[key] and v["redshift"]["z_exact"] == z and v["redshift"]["delta_mean"] == DELTA_MEAN[key]
    assert v["theory_inputs"]["tables"] == "emulated" and v["theory_inputs"]["anchor_linear_pk"] == "the table emulators of this redshift"
    assert len(v["theory_inputs"]["table_emulator"]["lcdm_pair"]) == 2 and ("fRn1" in v["theory_inputs"]["table_emulator"]) == (gravity == "fRn1")
    assert any("0.75" in s and "2 per cent low" in s for s in v["known_limits"])
    # the entry of the trained redshift, addressed by its label, is the same emulator
    n = reg.predict(XI_NODE, gravity, key, th)
    assert np.array_equal(n["xi"], x["xi"], equal_nan=True) and n["redshift"] == key and n["redshift_exact"] == z and "from_redshifts" not in n
    # within 0.002 of the trained redshift: that emulator itself
    assert np.array_equal(reg.predict("xi_hh_nbar_pt", gravity, z + 0.0015, th)["xi"], x["xi"], equal_nan=True)
    # point values; chosen samples, two of them sparser than the trained edge (ptbackbone's predict_levels)
    p = reg.predict("xi_hh_nbar_pt", gravity, z, th, r=rp)
    assert _close(p["xi"], R[f"{pre}__points__xi"]) and p["r_edges"] is None and p["kind"].startswith("point values")
    s = reg.predict("xi_hh_nbar_pt", gravity, z, th, lg_nbar=lg, r=rp, continuation="rule")       # ptbackbone's rule for the two sparser samples
    assert _close(s["xi"], R[f"{pre}__levels_points__xi"]) and _close(s["b1E"], R[f"{pre}__levels_points__b1"])
    assert np.array_equal(s["extrapolated"], R[f"{pre}__levels_points__extrapolated"]) and s["extrapolated"].tolist() == [False, False, False, True, True]
    assert _close(s["lg_mass_cut"], R[f"{pre}__levels_points__lgM_cut_abundance_matched"]) and _close(s["clipped_level_lg_nbar"], R[f"{pre}__levels_points__clipped_level_lg_nbar"])
    assert s["validity"]["extrapolation"]["redshift"] == z and s["validity"]["continuation"] == {"name": "rule"}
    # the bias label: the same b1E as in the xi dictionary, with the error bars of the trained emulator
    b = reg.predict("b_nbar_pt", gravity, z, th)
    assert _close(b["b1E"], R[f"{pre}__bias__b1E"]) and _close(b["alpha0"], R[f"{pre}__bias__alpha0"]) and np.array_equal(b["b1E"], x["b1E"])
    assert _close(b["b1E_err_frac"], R[f"{pre}__bias__b1E_err_frac"]) and _close(b["alpha0_err"], R[f"{pre}__bias__alpha0_err"])
    assert b["redshift"] == z and b["from_redshifts"] == [z] and np.array_equal(b["levels"], np.arange(32, 4, -1))
    be = reg.predict("b_nbar_pt", gravity, z, th, lg_nbar=lg, extrapolate=True)
    assert _close(be["b1E"], R[f"{pre}__levels_points__b1"]) and str(DELTA_MEAN[key]) in be["validity"]["extrapolation"]["rule"]


@pytest.mark.parametrize("gravity", GRAVITIES)
@pytest.mark.parametrize("z", [0.40, 0.62, 0.88])
def test_between_redshifts_reproduces_ptbackbone(reg, ref, gravity, z):
    from haloemu.properties.pt_backbone import threshold_redshift as TZ
    R, th = ref[gravity], _theta(ref, gravity)
    pre = f"{CASE}__z{z:.2f}"
    lg, rp = [float(x) for x in R["levels_requested"]], [float(x) for x in R["r_points"]]
    x = reg.predict("xi_hh_nbar_pt", gravity, z, th)
    assert _close(x["xi"], R[f"{pre}__bins__xi"]) and _close(x["b1E"], R[f"{pre}__bins__b1"]) and _close(x["alpha0"], R[f"{pre}__bins__alpha0"])
    assert np.array_equal(x["ok"], R[f"{pre}__bins__ok"]) and x["redshift"] == z and x["from_redshifts"] == [Z_EXACT[k] for k in (0.25,) + LABELS]
    assert "interpolated in the scale factor" in x["method"] and x["continuation"] == "measured"
    assert not any(k in x for k in TZ.DROPPED_BETWEEN) and x["validity"]["not_carried"] == list(TZ.DROPPED_BETWEEN)
    assert set(x["validity"]["versions"]) == {"0.25", "0.5", "0.75", "1.0"} and "per cent" in x["validity"]["accuracy"]["at_the_100_box_runs"]
    s = reg.predict("xi_hh_nbar_pt", gravity, z, th, lg_nbar=lg, r=rp, continuation="rule")       # ptbackbone's rule for the two sparser samples
    assert _close(s["xi"], R[f"{pre}__levels_points__xi"]) and _close(s["b1E"], R[f"{pre}__levels_points__b1"])
    assert s["extrapolated"].tolist() == [False, False, False, True, True] and s["validity"]["extrapolation"]["extrapolation"] is True
    assert s["continuation"] == "rule" and s["validity"]["continuation"] == {"name": "rule"}
    b = reg.predict("b_nbar_pt", gravity, z, th)
    assert np.array_equal(b["b1E"], x["b1E"]) and b["alpha0"] == x["alpha0"] and not any(k in b for k in TZ.DROPPED_BETWEEN)
    assert _close(reg.predict("b_nbar_pt", gravity, z, th, lg_nbar=lg, extrapolate=True)["b1E"], R[f"{pre}__levels_points__b1"])
    # the monotone interpolation: between two trained redshifts the result stays within their two values
    lo, hi = max(k for k in (0.25,) + LABELS if Z_EXACT[k] < z), min(k for k in LABELS if Z_EXACT[k] > z)
    xa, xb = (reg.predict("xi_hh_nbar_pt", gravity, Z_EXACT[k], th)["xi"] for k in (lo, hi))
    ok = np.isfinite(x["xi"]) & np.isfinite(xa) & np.isfinite(xb)
    tol = 1e-12 * np.maximum(1.0, np.abs(x["xi"][ok]))
    assert np.all(x["xi"][ok] >= np.minimum(xa, xb)[ok] - tol) and np.all(x["xi"][ok] <= np.maximum(xa, xb)[ok] + tol)


def test_dictionary_and_selection(reg, ref):
    th = _theta(ref, "LCDM")
    z25 = reg.predict("xi_hh_nbar_pt", "LCDM", 0.25, th)
    at = reg.predict("xi_hh_nbar_pt", "LCDM", Z_EXACT[0.75], th)
    mid = reg.predict("xi_hh_nbar_pt", "LCDM", 0.62, th)
    added = {"from_redshifts", "method"}
    assert set(at) == set(z25) | added | {"redshift_exact"}                          # a trained redshift: every key of z = 0.25
    assert set(mid) == (set(z25) | added) - {"b1E_err_frac", "alpha0_err", "lg_mass_cut"}
    b25, bmid = reg.predict("b_nbar_pt", "LCDM", 0.25, th), reg.predict("b_nbar_pt", "LCDM", 0.62, th)
    assert set(bmid) == (set(b25) | added) - {"b1E_err_frac", "alpha0_err", "lg_mass_cut"}
    # pairs and radii of chosen samples
    lg = [float(z25["lg_nbar"][2]), float(z25["lg_nbar"][27]), -6.0]
    full = reg.predict("xi_hh_nbar_pt", "LCDM", 0.62, th, lg_nbar=lg, r=[1.0, 5.0, 20.0, 80.0])
    sel = reg.predict("xi_hh_nbar_pt", "LCDM", 0.62, th, lg_nbar=lg, r=[1.0, 5.0, 20.0, 80.0], pairs=([0, 2], [2, 2]))
    assert full["xi"].shape == (6, 4) and sel["xi"].shape == (2, 4) and sel["pair_keys"] == [(0, 2), (2, 2)]
    assert np.array_equal(sel["xi"], full["xi"][[2, 5]]) and np.array_equal(full["levels"], [30, 5, -1])
    assert np.array_equal(full["xi_hh"][0, 2], full["xi"][2]) and np.array_equal(full["xi_hh"][2, 0], full["xi"][2])
    # the returned arrays are the caller's: changing them does not change the next prediction
    mid["r"] /= 0.7
    assert np.array_equal(reg.predict("xi_hh_nbar_pt", "LCDM", 0.62, th)["r"], z25["r"])
    # the object behind the label at another redshift
    obj = reg.load("xi_hh_nbar_pt", "fRn1", 0.62)
    assert obj.redshift == 0.62 and obj.gravity == "fRn1" and obj.meta["from_labels"] == [0.25, 0.50, 0.75, 1.00] and obj.r.shape == (40,)
    assert len(obj.theta_keys) == 5 and obj.lg_nbar.shape == (28,) and np.all(obj.theta_lo < obj.theta_hi)


def test_refusals(reg, ref):
    from haloemu.properties.pt_backbone import threshold_redshift as TZ
    th = _theta(ref, "LCDM")
    for lab in SERVED:
        for z in (0.1, 1.01, 1.5):                                                   # outside 0.25-1.00: a clear error of both kinds
            with pytest.raises(TZ.RedshiftNotServed, match="served from z = 0.25 to 1.0") as exc:
                reg.predict(lab, "LCDM", z, th)
            assert isinstance(exc.value, FileNotFoundError) and isinstance(exc.value, ValueError)
    # what is built on the two labels stays at z = 0.25 (except xi_hh_massbin, served at these redshifts since later on
    # 2026-12-19: test_xi_hh_massbin_redshift.py)
    for lab in ("b_nbar", "xi_hh_nbar"):
        with pytest.raises(FileNotFoundError, match="released at z = 0.25 only"):
            reg.predict(lab, "LCDM", 0.6, th)
    # (the threshold velocity labels answer from 0.25 to 1.00 since 2026-12-21, interpolated between the trained redshifts:
    # test_pt_velocity_zinterp.py; outside the range they are refused)
    assert len(reg.load("vel_nbar_pt_m10", "LCDM", 0.6).from_redshifts) == 4
    with pytest.raises(FileNotFoundError):
        reg.predict("vel_nbar_pt_m10", "LCDM", 1.5, th)
    for z in (0.62, Z_EXACT[0.75]):
        m = reg.predict("xi_hh_nbar_pt", "LCDM", z, th, lg_nbar=[-6.0], continuation="measured")     # served since 2026-12-20; the default
        assert m["continuation"] == "measured" and np.array_equal(m["xi"], reg.predict("xi_hh_nbar_pt", "LCDM", z, th, lg_nbar=[-6.0])["xi"])
        with pytest.raises(ValueError, match="continuation must be one of"):         # an unknown name
            reg.predict("xi_hh_nbar_pt", "LCDM", z, th, lg_nbar=[-6.0], continuation="other")
        with pytest.raises(NotImplementedError):
            reg.predict("xi_hh_nbar_pt", "LCDM", z, th, return_var=True)
        with pytest.raises(TZ.RangeError):                                           # a theta outside the training design
            reg.predict("xi_hh_nbar_pt", "LCDM", z, [0.5, 0.7, 0.965, 0.8])
        with pytest.raises(TZ.RangeError):
            reg.predict("b_nbar_pt", "LCDM", z, [0.3, 0.7, 0.965, 1.2])
        with pytest.raises(TZ.RangeError, match="extrapolate"):
            reg.predict("xi_hh_nbar_pt", "LCDM", z, th, lg_nbar=[-6.0], extrapolate=False)
        with pytest.raises(TZ.RangeError, match="extrapolate=True"):
            reg.predict("b_nbar_pt", "LCDM", z, th, lg_nbar=[-6.0])
        with pytest.raises(ValueError, match="trained levels"):                      # a density between two trained samples has no curve
            reg.predict("xi_hh_nbar_pt", "LCDM", z, th, lg_nbar=[-3.05])
        with pytest.raises(ValueError, match="tables must be"):
            reg.predict("xi_hh_nbar_pt", "LCDM", z, th, tables="stored")
    # z = 1: the corner the fast LCDM tables do not cover (the rescaled amplitude is below both table emulators)
    corner = [0.36, 0.70, 0.965, 0.655]
    for g, t in (("LCDM", corner), ("fRn1", corner + [-5.5])):
        for lab in SERVED:
            with pytest.raises(TZ.RangeError, match="tables='runtime'"):
                reg.predict(lab, g, 1.0, t)
            with pytest.raises(TZ.RangeError, match="tables='runtime'"):
                reg.predict(lab, g, 0.9, t)
    assert reg.predict("b_nbar_pt", "LCDM", 0.62, [0.30, 0.70, 0.965, 0.655])["b1E"].shape == (28,)       # the same amplitude at middling Omega_m is served
    # the new entries are ingredients addressed by their labels only
    with pytest.raises(FileNotFoundError):
        reg.load(XI_NODE, "LCDM", 0.62)


def test_registry_without_the_new_entries(tmp_path):
    """Where the emulators of the new redshifts are not released, another redshift is reported missing as it always was."""
    scratch = Registry(root=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="no artifact for xi_hh_nbar_pt/LCDM/z0.60"):
        scratch.load("xi_hh_nbar_pt", "LCDM", 0.6)
    with pytest.raises(FileNotFoundError):
        scratch.predict("b_nbar", "LCDM", 0.6, [0.3, 0.7, 0.965, 0.8])


def test_given_tables_between_redshifts(reg, ref):
    """predict_from_tables takes one set of tables per trained redshift used; with the emulated tables given it differs from the
    default only by the bias anchor's linear P(k) (CAMB instead of the table emulator), which the test replaces by the same one."""
    from haloemu.properties.pt_backbone import smallscale_model as M
    from haloemu.properties.pt_backbone import tabemu_api as API
    from haloemu.properties.pt_backbone import tabemu_zlcdm as ZL
    from haloemu.properties.pt_backbone import threshold as TH
    th = _theta(ref, "LCDM")
    obj = reg.load("xi_hh_nbar_pt", "LCDM", 0.62)
    default = obj.predict(th)
    tabs = {}
    TH.clear_threshold_cache()
    try:
        for k in obj.use:
            art = obj.node(k)
            art.table_emulator()
            inp = API.inputs(th, "LCDM", "emulated") if k == 0.25 else ZL.lcdm_inputs(th, Z_EXACT[k])
            tabs[k] = M.Tables.from_inputs(inp)
            TH.set_anchor_from_linear_pk(art.state, th, inp["lin_k"], inp["lin_pk"])  # the anchor the default path used (no CAMB run)
        given = obj.predict_from_tables(th, tabs)
        assert _close(given["xi"], default["xi"], rtol=1e-9) and given["validity"]["theory_inputs"]["tables"] == "given"
        with pytest.raises(ValueError, match="redshift labels"):
            obj.predict_from_tables(th, {0.25: tabs[0.25]})
    finally:
        TH.clear_threshold_cache()                                                    # the stand-in anchors are not left behind


@pytest.mark.skipif(os.environ.get("HALOEMU_PT_RUNTIME_TEST") != "1",
                    reason="one run-time prediction at another redshift (CAMB, velocileptors; about a minute): set HALOEMU_PT_RUNTIME_TEST=1")
def test_runtime_path_at_a_new_redshift(reg, ref):
    """tables='runtime' at a trained redshift against the default (fast) path: ptbackbone measured 0.012 per cent rms at this
    cosmology and redshift (2-80 Mpc/h), b1E within 0.0003 per cent."""
    th, z = _theta(ref, "LCDM"), Z_EXACT[0.75]
    fast, slow = reg.predict("xi_hh_nbar_pt", "LCDM", z, th), reg.predict("xi_hh_nbar_pt", "LCDM", z, th, tables="runtime")
    assert slow["validity"]["theory_inputs"]["tables"] == "runtime" and slow["validity"]["theory_inputs"]["anchor_linear_pk"] == "CAMB"
    assert np.max(np.abs(slow["b1E"] / fast["b1E"] - 1.0)) < 1e-5
    sel = (fast["r"] >= 2.03) & (fast["r"] <= 80.0)
    d = slow["xi"][:, sel] / fast["xi"][:, sel] - 1.0
    assert np.sqrt(np.nanmean(d ** 2)) < 5e-4 and np.nanmax(np.abs(d)) < 5e-3
