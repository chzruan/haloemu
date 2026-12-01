"""The released density-threshold PT velocity emulators vel_nbar_pt_m10, vel_nbar_pt_c20 and vel_nbar_pt_c02 (LCDM and fRn1,
z = 0.25): ptbackbone's velthr v5, released 2026-11-17 (haloemu/campaigns/pt_velocity_threshold_release_20261117.py).
Light by default: loading from a fresh registry (with the checksums of the trained files, of the bias files they were trained
against and of the copied source files), ptbackbone's own predictions at the 100-box fiducials reproduced from the stored
inputs (the backbone tables and the LCDM twin's linear asymptote: `source/reference_<gravity>.npz`), the dictionary contract
and the refusals. One CAMB run (the fiducials share theta[:4]) builds the bias anchor. The runtime predictions (CAMB,
velocileptors, the f(R) growth and f(k) increments for fRn1; about a minute per gravity) run only with HALOEMU_PT_RUNTIME_TEST=1.
Released again on 2026-11-19 with the same trained files: the default source of the tables is now the table emulator tabemu_pt
(haloemu/tests/test_pt_tabemu.py tests that path); the run-time test of the CAMB path passes `tables="runtime"`.
Since 2026-11-27 the v5 c20 and c02 emulators of this release live on as vel_nbar_pt_c20_mixed37 and vel_nbar_pt_c02_mixed37 (the
same trained files; vel_nbar_pt_c20 / _c02 are the second moments on 59 shells: haloemu/tests/test_pt_velocity_second_grid59.py), and
the cases below test them.
"""
import json
import os

import numpy as np
import pytest

from haloemu.registry import PKG_ROOT, Registry, _sha256, artifact_dir

Z = 0.25
GRAVITIES = ("LCDM", "fRn1")
MOMENTS = ("m10", "c20", "c02")
#: since 2026-11-23 vel_nbar_pt_m10 is velthr-m10-v6-grid59 on 59 shells (haloemu/tests/test_pt_velocity_m10_grid59.py); the v5 m10
#: emulator of this release lives on as vel_nbar_pt_m10_mixed37 (the same trained file), and the m10 cases below test it
LABELS = {m: f"vel_nbar_pt_{m}_mixed37" for m in MOMENTS}
KEYS = [(m, g) for m in MOMENTS for g in GRAVITIES]
FIDUCIALS = {"LCDM": ("fid",), "fRn1": ("F5", "F6")}
CASES = [(m, g, c) for m in MOMENTS for g in GRAVITIES for c in FIDUCIALS[g]]
BIAS = {"LCDM": "reports/EMU_thr/final_emulator_LCDM.pkl", "fRn1": "reports/EMU_thr/final_emulator_fRn1.pkl"}
NOT_EMULATED = {"LCDM": 28, "fRn1": 83}
RTOL = 1e-12            # the same inputs give the same numbers (the acceptance criterion of the release)
RTOL_RUNTIME = 1e-6     # the runtime tables from the simulation's own P(k), in units of the moment's scale S (the release's acceptance)


def _src(m, g):
    return os.path.join(artifact_dir(LABELS[m], g, Z), "source")


def _close(a, b, rtol=RTOL):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.array_equal(np.isfinite(a), np.isfinite(b)) and np.allclose(a, b, rtol=rtol, atol=0, equal_nan=True)


@pytest.fixture(scope="module")
def reg():
    registry = Registry()
    if any(registry.entry(LABELS[m], g, Z) is None for m, g in KEYS):
        pytest.skip("the velocity pt emulators are not released in this checkout")
    return registry


@pytest.fixture(scope="module")
def ref():
    out = {}
    for m, g in KEYS:
        with np.load(os.path.join(_src(m, g), f"reference_{g}.npz")) as a:
            out[(m, g)] = {k: a[k] for k in a.files}
    return out


def _tables(R, case):
    pre = f"{case}__tab_"
    return {k[len(pre):]: v for k, v in R.items() if k.startswith(pre)}


def _twin(R, case):
    return {q: float(R[f"{case}__twin_inf_{q}"]) for q in ("lin20", "lin02")} if f"{case}__twin_inf_lin20" in R else None


@pytest.mark.parametrize("moment,gravity", KEYS)
def test_entry_and_loading(reg, moment, gravity):
    from haloemu.properties.pt_backbone import TRAINED_SHA256, VELOCITY_SOURCE_SHA256, VELOCITY_TRAINED_SHA256
    from haloemu.properties.pt_backbone.velocity import (VelNbarPTC02Mixed37Emulator, VelNbarPTC20Mixed37Emulator,
                                                         VelNbarPTM10Mixed37Emulator)
    EMULATOR_CLASSES = {"m10": VelNbarPTM10Mixed37Emulator, "c20": VelNbarPTC20Mixed37Emulator, "c02": VelNbarPTC02Mixed37Emulator}
    label = LABELS[moment]
    entry = reg.entry(label, gravity, Z)
    assert entry["kind"] == "trained" and entry["property"] == label
    art = reg.load(label, gravity, Z)                                             # verifies the emulator file's hash
    assert isinstance(art, EMULATOR_CLASSES[moment]) and art.MOMENT == moment
    assert art.meta["versions"] == {"bias": {"LCDM": "thr-v2.1", "fRn1": "thr-v2.3"}[gravity], "velocity": f"velthr-{moment}-v5"}
    assert art.meta["release"]["date"] == "2026-11-19" and art.meta["release"]["previous"]["date"] == "2026-11-17"
    assert sorted(d.get("gravity", gravity) for d in entry["depends"] if d.get("property") == "tabemu_pt") == sorted({gravity, "LCDM"})
    deps = entry["depends"]
    trained = next(d for d in deps if str(d.get("external", "")).startswith(f"ptbackbone <data_root>/velthr/{moment}/v5/"))
    want = VELOCITY_TRAINED_SHA256[f"<data_root>/velthr/{moment}/v5/emulator/emulator_{gravity}.npz"]
    assert _sha256(os.path.join(PKG_ROOT, trained["path"])) == trained["sha256"] == want == art.velocity_sha256
    bias = next(d for d in deps if d.get("property") == "b_nbar_pt")
    assert _sha256(os.path.join(PKG_ROOT, bias["path"])) == bias["sha256"] == TRAINED_SHA256[BIAS[gravity]]
    code = next(d for d in deps if "copied code" in d.get("dep_kind", ""))
    assert code["sha256_by_file"] == VELOCITY_SOURCE_SHA256
    summ = json.load(open(os.path.join(_src(moment, gravity), f"emulate_{gravity}_summary.json")))
    assert summ["K"] == 20 and len(summ["models"]) == 68
    st = art.settings
    assert st.moment == moment and st.version == f"velthr-{moment}-v5"
    assert art.r.size == 37 and art.r_edges.size == 38 and art.lg_nbar.size == 28 and len(art.pair_keys) == 406
    assert art.pair_keys[0] == (0, 0) and art.pair_keys[-1] == (27, 27)


def test_velocity_levels_are_the_threshold_levels(reg):
    lv = reg.load(LABELS["m10"], "LCDM", Z).lg_nbar
    xi = reg.load("xi_hh_nbar_pt", "LCDM", Z).lg_nbar
    assert np.max(np.abs(lv - xi)) < 3e-3


def test_copied_code_names_its_origin():
    from haloemu.properties import pt_backbone as PB
    folder = os.path.dirname(PB.__file__)
    for rel, sha in PB.VELOCITY_SOURCE_SHA256.items():
        text = open(os.path.join(folder, PB.VELOCITY_SOURCE_MODULE[rel])).read()
        assert sha in text[:4000] and rel in text[:4000], rel
        assert not any(ln.lstrip().startswith(("from ptbb", "import ptbb")) for ln in text.split("\n")), rel


@pytest.mark.parametrize("moment,gravity,case", CASES)
def test_reproduces_ptbackbone_at_the_fiducials(reg, ref, moment, gravity, case):
    art = reg.load(LABELS[moment], gravity, Z)
    R = ref[(moment, gravity)]
    res = art.predict_from_tables(R[f"{case}__theta"], _tables(R, case), twin_linear=_twin(R, case))
    assert _close(res[moment], R[f"{case}__M"])
    assert _close(res["M_PT"], R[f"{case}__pt"]) and _close(res["M_ref"], R[f"{case}__ref"])
    assert _close(res["nuisance"], R[f"{case}__nuis"]) and _close(res["b1E"], R[f"{case}__b1E"])
    assert np.array_equal(res["not_emulated"], R[f"{case}__below_floor"])
    assert int(res["not_emulated"].sum()) == NOT_EMULATED[gravity] == int((~np.isfinite(res[moment])).sum())


def test_dictionary_contract(reg, ref):
    art = reg.load(LABELS["c20"], "fRn1", Z)
    R = ref[("c20", "fRn1")]
    res = art.predict_from_tables(R["F5__theta"], _tables(R, "F5"), twin_linear=_twin(R, "F5"))
    M, cube = res["c20"], res["cube"]
    assert M.shape == (406, 37) and cube.shape == (28, 28, 37) and res["units"] == "(km/s)^2"
    assert np.array_equal(cube, np.swapaxes(cube, 0, 1), equal_nan=True)
    i, j = res["pair_i"][100], res["pair_j"][100]
    assert np.array_equal(cube[i, j], M[100], equal_nan=True)
    far = np.isfinite(M) & (res["r"][None] > 2.12)
    assert np.all(M[far] > 0)                                                     # a dispersion
    bad = np.isfinite(M) & (M <= 0)                     # ptbackbone's emulator: some first shells of sparse pairs (served, counted)
    nonpos = res["validity"]["nonpositive_dispersion"]
    assert nonpos["n_cells"] == int(bad.sum()) and (nonpos["n_cells"] == 0 or nonpos["r_max_Mpc_h"] < 1.4)
    assert res["validity"]["not_emulated"]["n_cells"] == NOT_EMULATED["fRn1"]
    assert res["validity"]["route_selection"]["fR_velocity_route"] == "F1za"
    res["r"] *= 0.0                                                               # the returned arrays are copies
    assert np.all(art.r > 0)
    m10 = reg.load(LABELS["m10"], "LCDM", Z)
    R = ref[("m10", "LCDM")]
    r10 = m10.predict_from_tables(R["fid__theta"], _tables(R, "fid"))
    ok = np.isfinite(r10["m10"]) & (r10["r"][None] > 5) & (r10["r"][None] < 40)
    assert np.all(r10["m10"][ok] < 0) and r10["units"] == "km/s"                  # infall


def test_refusals(reg, ref):
    from haloemu.properties.pt_backbone.velocity import RangeError
    art = reg.load(LABELS["c02"], "fRn1", Z)
    R = ref[("c02", "fRn1")]
    with pytest.raises(ValueError, match="twin_linear"):
        art.predict_from_tables(R["F5__theta"], _tables(R, "F5"))
    with pytest.raises(NotImplementedError):
        art.predict_from_tables(R["F5__theta"], _tables(R, "F5"), twin_linear=_twin(R, "F5"), return_var=True)
    bad = np.array(R["F5__theta"], float)
    bad[0] = 0.9                                                                  # Omega_m outside the design
    with pytest.raises((RangeError, ValueError)):
        art.predict_from_tables(bad, _tables(R, "F5"), twin_linear=_twin(R, "F5"))
    with pytest.raises(ValueError):
        art.predict_from_tables(R["F5__theta"][:4], _tables(R, "F5"), twin_linear=_twin(R, "F5"))


def test_seed_debias_is_inert(reg, ref):
    art = reg.load(LABELS["m10"], "LCDM", Z)
    R = ref[("m10", "LCDM")]
    a = art.predict_from_tables(R["fid__theta"], _tables(R, "fid"), seed_debias=True)["m10"]
    b = art.predict_from_tables(R["fid__theta"], _tables(R, "fid"), seed_debias=False)["m10"]
    assert np.array_equal(a, b, equal_nan=True)


def _over_S(M, Mref, R, case, moment):
    u, su2 = float(R[f"{case}__tab_u"]), float(R[f"{case}__tab_su2"])
    S = u * np.sqrt(su2) if moment == "m10" else 2 * u ** 2 * su2
    assert np.array_equal(np.isfinite(M), np.isfinite(Mref))
    return float(np.nanmax(np.abs(M - Mref)) / S)


@pytest.mark.skipif(os.environ.get("HALOEMU_PT_RUNTIME_TEST") != "1", reason="runtime tables: set HALOEMU_PT_RUNTIME_TEST=1")
@pytest.mark.parametrize("gravity,case", [("LCDM", "fid"), ("fRn1", "F5")])
def test_runtime_tables_from_the_simulation_power_spectrum_match_ptbackbone(reg, ref, gravity, case):
    """The runtime pipeline on the z = 0 linear P(k) ptbackbone's stored tables were built from (the simulation's IC table)
    reproduces ptbackbone's predictions (the acceptance of the release: 1e-6 of the moment's scale S)."""
    for m in MOMENTS:
        R = ref[(m, gravity)]
        pk = (R[f"{case}__pk_k"], R[f"{case}__pk"])
        twin = (R[f"{case}__twin_pk_k"], R[f"{case}__twin_pk"]) if f"{case}__twin_pk_k" in R else None
        res = reg.load(LABELS[m], gravity, Z).predict(R[f"{case}__theta"], linear_pk=pk, twin_linear_pk=twin)
        assert res["validity"]["route_selection"]["tables"] == "given linear P(k)"
        assert _over_S(res[m], R[f"{case}__M"], R, case, m) < RTOL_RUNTIME, m


@pytest.mark.skipif(os.environ.get("HALOEMU_PT_RUNTIME_TEST") != "1", reason="runtime tables: set HALOEMU_PT_RUNTIME_TEST=1")
@pytest.mark.parametrize("gravity,case", [("LCDM", "fid"), ("fRn1", "F5")])
def test_runtime_prediction_with_camb(reg, ref, gravity, case):
    """The served path (CAMB's P(k) at theta) against ptbackbone's predictions on the simulation's IC table: the difference of the
    two spectra, recorded by the release (a few 1e-3 of S); here only a bound against gross failure."""
    for m in MOMENTS:
        R = ref[(m, gravity)]
        res = reg.predict(LABELS[m], gravity, Z, R[f"{case}__theta"], tables="runtime")
        assert res["validity"]["route_selection"]["tables"] == "runtime"
        assert _over_S(res[m], R[f"{case}__M"], R, case, m) < 1e-2, m
