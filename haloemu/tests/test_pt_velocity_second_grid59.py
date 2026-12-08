"""The second moments of the pairwise velocity on the 59 grid59 shells (2026-11-27): ``vel_nbar_pt_msum_mdif`` (ptbackbone's trained
files v3-grid59, held once), ``vel_nbar_pt_c20`` and ``vel_nbar_pt_c02`` (read from it), LCDM and fRn1, z = 0.25. Released by
haloemu/campaigns/pt_velocity_second_grid59_release_20261127.py; record analysis/pt_velocity_second_grid59_release_20261127_v1/.

Light (the table emulator, no CAMB): the entries and what they record, ptbackbone's own MsumMdif reproduced bit for bit at the
stored reference cases (``source/reference_<gravity>.npz`` of vel_nbar_pt_msum_mdif: the 406 trained pairs and the continuation to
sparser samples), m10 inside equal to vel_nbar_pt_m10, c20 = m20 - m10^2, the masks, the refusals, the one evaluation shared by c20
and c02, the copied call path and its checksum, the stored objects.
"""
import hashlib
import io
import os
import pickle
import sys

import numpy as np
import pytest

from haloemu.registry import PKG_ROOT, Registry, artifact_dir, artifact_path

Z = 0.25
GRAVITIES = ("LCDM", "fRn1")
SHARED = "vel_nbar_pt_msum_mdif"
LABELS = {"c20": "vel_nbar_pt_c20", "c02": "vel_nbar_pt_c02"}
CASES = {"LCDM": ("fid", "h87", "scr_c02_not_positive"), "fRn1": ("F5", "h71")}
CALLS = ("p", "lev", "mix")
QUANT = ("msum", "mdif", "m20", "m02", "c20", "c02", "m10")


@pytest.fixture(scope="module")
def reg():
    registry = Registry()
    if any(registry.entry(lab, g, Z) is None for lab in (SHARED, *LABELS.values(), "vel_nbar_pt_m10", "tabemu_pt") for g in GRAVITIES):
        pytest.skip("the second-moment emulators are not released in this checkout")
    return registry


@pytest.fixture(scope="module")
def ref():
    out = {}
    for g in GRAVITIES:
        with np.load(os.path.join(artifact_dir(SHARED, g, Z), "source", f"reference_{g}.npz")) as a:
            out[g] = {k: a[k] for k in a.files}
    return out


def _lg(R, call):
    return None if call == "p" else {"lev": R["lg_lev"], "mix": R["lg_mix"]}[call]


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and (np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else np.array_equal(a, b))


def _same_to_rounding(a, b):
    """As _same for flags and integers; floating-point arrays: the same empty cells and equal to rounding (1e-9 of the value, or of
    the array's largest value for cells near zero). The stored reference was made with two threads; with another number of threads
    the same code differs from it by rounding (measured 2026-11-27, one thread against two: at most 6e-14 relative in c20, 2e-15 in
    msum and mdif, a few cells in 20 thousand), so an exact comparison would fail on the thread count alone."""
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind != "f" or b.dtype.kind != "f":
        return _same(a, b)
    if a.shape != b.shape or not np.array_equal(np.isfinite(a), np.isfinite(b)):
        return False
    g = np.isfinite(b)
    scale = float(np.max(np.abs(b[g]))) if g.any() else 0.0
    return bool(np.allclose(a[g], b[g], rtol=1e-9, atol=1e-9 * scale))


# ------------------------------------------------------------------ the entries
@pytest.mark.parametrize("gravity", GRAVITIES)
def test_entries_and_stored_files(reg, gravity):
    from haloemu.properties.pt_backbone import MSUM_MDIF_TRAINED_FILE, MSUM_MDIF_TRAINED_SHA256
    from haloemu.properties.pt_backbone import velocity_second as VS2
    art = reg.load(SHARED, gravity, Z)
    want = MSUM_MDIF_TRAINED_SHA256[f"<data_root>/velthr/msum_mdif/v3-grid59/{MSUM_MDIF_TRAINED_FILE[gravity]}"]
    assert isinstance(art, VS2.VelNbarPTMsumMdifEmulator) and art.npz_sha256 == want == hashlib.sha256(art.npz).hexdigest()
    assert (art.lcdm_npz_sha256 is None) is (gravity == "LCDM")
    if gravity == "fRn1":
        assert art.lcdm_npz_sha256 == MSUM_MDIF_TRAINED_SHA256["<data_root>/velthr/msum_mdif/v3-grid59/emulator.npz"]
        assert hashlib.sha256(art.lcdm_npz()).hexdigest() == art.lcdm_npz_sha256         # read from the LCDM entry, no second copy
    src = os.path.join(artifact_dir(SHARED, gravity, Z), "source")
    assert not any(f.endswith(".npz") and f.startswith("emulator") for f in os.listdir(src))  # the trained file is stored once (in the .pkl)
    entry = reg.entry(SHARED, gravity, Z)
    deps = entry["depends"]
    assert {d["property"] for d in deps if "property" in d} >= {"vel_nbar_pt_m10", "tabemu_pt"}
    assert all(d.get("pinned_sha256") for d in deps if d.get("dep_kind") == "predict-time")
    for m, label in LABELS.items():
        e = reg.entry(label, gravity, Z)
        a = reg.load(label, gravity, Z)
        assert isinstance(a, VS2.EMULATOR_CLASSES[m]) and a.MOMENT == m and a.source() is art
        assert os.path.getsize(artifact_path(label, gravity, Z)) < 200_000                # small: the trained files are in SHARED
        assert [d for d in e["depends"] if d.get("property") == SHARED][0]["pinned_sha256"] == entry["sha256"]
        assert a.meta["release"]["date"] == "2026-11-27" and a.meta["replaces"]["kept_as"] == f"{label}_mixed37"
        assert "tables='emulated'" in a.meta["theory_inputs"]["default"]
        assert a.r.size == 59 and a.r_edges.size == 60 and a.lg_nbar.size == 28
    assert len(art.training_models) == 68 and art.npz_record["n_pairs"] == 406 and art.npz_record["n_shells"] == 59
    assert [p for p in reg.check()["problems"] if any(x in p.get("key", "") for x in ("vel_nbar_pt", "vel_massbin"))] == []


def test_the_copied_call_path():
    from haloemu.properties import pt_backbone as PB
    folder = os.path.dirname(PB.__file__)
    rel, sha = next(iter(PB.MSUM_MDIF_SOURCE_SHA256.items()))
    text = open(os.path.join(folder, PB.MSUM_MDIF_SOURCE_MODULE[rel])).read()
    head, body = text.split("\n", 9)[:9], text.split("\n", 9)[9]
    assert sha in "\n".join(head) and "commit 6a0f446" in "\n".join(head)
    # the source is the copy without its header, with the marked lines put back as ptbackbone has them
    back = {"from .smallscale_emulator import WeightEmulator  # noqa: E402": "from ptbb.smallscale.emulator import WeightEmulator  # noqa: E402",
            "from .smallscale_model import taper  # noqa: E402": "from ptbb.smallscale.model import taper  # noqa: E402",
            "from . import velthr_extrap as extrap  # noqa: E402": "from ptbb.velthr import extrap  # noqa: E402",
            "from .velthr_model import DATA_ROOT  # noqa: E402": "from ptbb.velthr.model import DATA_ROOT  # noqa: E402",
            "from .velthr_predict import VelThr": "from ptbb.velthr.predict import VelThr"}
    lines = []
    for ln in body.split("\n"):
        if ln.endswith("  # haloemu: relative import"):
            s = ln[: -len("  # haloemu: relative import")]
            ind = s[: len(s) - len(s.lstrip())]
            ln = ind + back[s.strip()]
        elif ln.endswith("  # haloemu: not run"):
            ln = ln[: -len("  # haloemu: not run")].replace("# ", "", 1)
        lines.append(ln)
    assert hashlib.sha256("\n".join(lines).encode()).hexdigest() == sha
    assert not any(ln.lstrip().startswith(("from ptbb", "import ptbb")) for ln in body.split("\n"))
    import subprocess                                                              # importing it does not touch sys.path (a fresh process:
    code = ("import sys; b = list(sys.path); import haloemu.properties.pt_backbone.velthr_msum_mdif; "   # reloading here would make a second
            "assert sys.path == b, 'sys.path changed'")                                                 # MsumMdif class)
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=os.path.dirname(PKG_ROOT),
                         env={**os.environ, "JAX_PLATFORMS": "cpu"})
    assert run.returncode == 0, run.stderr[-500:]


# ------------------------------------------------------------------ ptbackbone's numbers
@pytest.mark.parametrize("gravity", GRAVITIES)
def test_reproduces_ptbackbone(reg, ref, gravity):
    """ptbackbone's MsumMdif at the stored cases: flags identical, numbers equal to rounding (bit for bit with two threads, the
    setting of the reference; see _same_to_rounding). ptbackbone's continuation is ``continuation="rule"`` (the default until
    2026-12-08; the default since is the measured continuation of c20, tests/test_continuation_measured.py)."""
    R = ref[gravity]
    for case in CASES[gravity]:
        th = R[f"{case}__theta"]
        for call in CALLS:
            lg = _lg(R, call)
            pre = f"{case}__{call}__"
            keys = [k[len(pre):] for k in R if k.startswith(pre)]
            assert len(keys) >= 25
            for label in (SHARED, *LABELS.values()):
                o = reg.predict(label, gravity, Z, th, continuation="rule", **({} if lg is None else {"lg_nbar": lg.tolist()}))
                bad = [k for k in keys if not _same_to_rounding(o[k], R[pre + k])]
                assert bad == [], (case, call, label, bad)


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_m10_is_vel_nbar_pt_m10_and_c20_is_rebuilt(reg, ref, gravity):
    R = ref[gravity]
    th = R[f"{CASES[gravity][0]}__theta"]
    for lg in (None, R["lg_lev"].tolist()):
        kw = {} if lg is None else {"lg_nbar": lg}
        rule = {"continuation": "rule"}                 # ptbackbone's rebuilt c20 (the measured continuation: test_continuation_measured.py)
        c20, c02 = reg.predict(LABELS["c20"], gravity, Z, th, **kw, **rule), reg.predict(LABELS["c02"], gravity, Z, th, **kw, **rule)
        m10 = reg.predict("vel_nbar_pt_m10", gravity, Z, th, **kw)
        assert _same(c20["m10"], m10["m10"]) and _same(c20["inside_r_min"], m10["inside_r_min"]) and _same(c20["b1"], m10["b1E"])
        ok = np.isfinite(c20["c20"])
        assert np.array_equal(c20["c20"][ok], (c20["m20"] - c20["m10"] ** 2)[ok]) and np.array_equal(c02["c02"], np.where(c02["m02"] > 0, c02["m02"], np.nan), equal_nan=True)
        assert np.array_equal(c20["m20"], 0.5 * (c20["msum"] + c20["mdif"]), equal_nan=True)
        for m, o in (("c20", c20), ("c02", c02)):
            assert o["moment"] == m and o["cube"].shape[2] == 59 and o["units"] == "(km/s)^2"
            assert np.array_equal(o["cube"][o["pair_i"], o["pair_j"]], o[m], equal_nan=True)
            assert np.array_equal(o["cube"], np.swapaxes(o["cube"], 0, 1), equal_nan=True)
        assert np.all(np.isnan(c20["m20"][c20["inside_r_min"]])) and not np.isnan(c20["m20"][~c20["inside_r_min"] & ~c20["not_covered"]]).any()
        if lg is not None:
            assert c20["beyond_validated"].tolist() == (np.asarray(lg) < -6.031 - 3e-3).tolist()
            assert np.array_equal(c20["m10_held"], m10["held"]) and np.array_equal(c20["m10_clipped"], m10["clipped"])
            assert not c20["held"][~(c20["extrapolated"][c20["pair_i"]] & c20["extrapolated"][c20["pair_j"]])].any()   # two new samples only
            assert not c20["held"][:, c20["r"] >= 2.12].any()


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_validity_says_what_is_and_is_not_tested(reg, ref, gravity):
    R = ref[gravity]
    th = R[f"{CASES[gravity][0]}__theta"]
    o = reg.predict(LABELS["c20"], gravity, Z, th, lg_nbar=R["lg_lev"].tolist())
    v = o["validity"]
    assert v["lg_nbar_extrapolation_floor"] == -7.38 and v["lg_nbar_validated_floor"] == -6.031
    assert "TESTED TO lg n = -6.031 ONLY, NOT VALIDATED BEYOND" in v["continuation"]["status"] and v["continuation"]["used"] is True
    assert "8 sparsest trained samples" in v["continuation"]["form"] and "below 2.12 Mpc/h" in v["continuation"]["form"]
    assert "tables='emulated' only" in v["tables"] and "vel59-ratio-v1" in v["seed_correction"] and v["ptbackbone_commit"] == "6a0f446"
    assert v["label"] == LABELS["c20"] and v["moment"] == "c20" and "c20_caution" in v["caution"]
    if gravity == "fRn1":
        assert "after the retrain of 2026-11-27" in v["accuracy"]["leave_one_out"] and "NOT FIXED" in v["accuracy"]["weak_field_end"]
        assert "LCDM_part" in v["accuracy"]
    else:
        assert "63 interior cosmologies" in v["accuracy"]["leave_one_out"]


# ------------------------------------------------------------------ the call
@pytest.mark.parametrize("gravity", GRAVITIES)
def test_refusals(reg, ref, gravity):
    from haloemu.properties.pt_backbone.velocity import RangeError
    R = ref[gravity]
    th = R[f"{CASES[gravity][0]}__theta"]
    label = LABELS["c02"]
    edge = float(reg.load(label, gravity, Z).lg_nbar[-1])
    for kw, exc, text in ((dict(tables="runtime"), ValueError, "not served"), (dict(far_line=False), ValueError, "far_line is a keyword"),
                          (dict(linear_pk=(np.ones(3), np.ones(3))), ValueError, "linear_pk is not served"),
                          (dict(return_var=True), NotImplementedError, "variance"), (dict(lg_nbar=[]), ValueError, "lg_nbar is empty"),
                          (dict(lg_nbar=[edge, np.nan]), ValueError, "must be finite"), (dict(lg_nbar=[[edge]]), ValueError, "one dimension"),
                          (dict(lg_nbar=[edge, -6.5], extrapolate=False), RangeError, "extrapolate=False"),
                          (dict(lg_nbar=[edge, -7.4]), ValueError, "sparsest density served"),
                          (dict(lg_nbar=[-3.05]), ValueError, "not one of the 28 trained levels")):
        with pytest.raises(exc, match=text):
            reg.predict(label, gravity, Z, th, **kw)
    bad = np.array(th, float)
    bad[0] = 0.9
    with pytest.raises(RangeError):
        reg.predict(label, gravity, Z, bad)
    with pytest.raises(ValueError):
        reg.predict(label, gravity, Z, th[:3])
    with pytest.raises(TypeError):
        reg.predict(label, gravity, Z, th, moment="c20")
    a = reg.predict(label, gravity, Z, th, seed_debias=True)["c02"]                  # inert
    assert np.array_equal(a, reg.predict(label, gravity, Z, th, seed_debias=False)["c02"], equal_nan=True)
    assert reg.predict(label, gravity, Z, th, lg_nbar=[edge, -7.38])["beyond_validated"].tolist() == [False, True]


def test_pairs_and_one_evaluation_for_c20_and_c02(reg, ref):
    R = ref["LCDM"]
    th = R["fid__theta"]
    shared = reg.load(SHARED, "LCDM", Z)
    full = reg.predict(LABELS["c20"], "LCDM", Z, th)
    sub = reg.predict(LABELS["c20"], "LCDM", Z, th, pairs=([0, 5, 27], [3, 5, 2]))
    row = {k: p for p, k in enumerate(full["pair_keys"])}
    for k, key in enumerate([(0, 3), (5, 5), (2, 27)]):
        for q in QUANT + ("inside_r_min", "c20_caution", "held"):
            assert np.array_equal(sub[q][k], full[q][row[key]], equal_nan=True)
    assert sub["c20"].shape == (3, 59) and sub["b1"].shape == (28,)
    shared.clear_results()
    calls = []
    P = shared.predictor()
    orig = P.predict
    P.predict = lambda *a, **k: calls.append(1) or orig(*a, **k)
    try:
        th2 = np.array(th, float)
        th2[0] += 1e-4
        c20 = reg.predict(LABELS["c20"], "LCDM", Z, th2)
        c02 = reg.predict(LABELS["c02"], "LCDM", Z, th2)
    finally:
        del P.predict
    assert len(calls) == 1 and np.array_equal(c20["m02"], c02["m02"], equal_nan=True)
    c20["m20"][:] = 0.0                                                              # the returned arrays are copies
    assert not np.all(reg.predict(LABELS["c20"], "LCDM", Z, th2)["m20"][np.isfinite(c02["m20"])] == 0.0)


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_the_stored_objects(reg, ref, gravity):
    from haloemu.properties.pt_backbone import velocity_second as VS2
    art = reg.load(SHARED, gravity, Z)
    art.predict(ref[gravity][f"{CASES[gravity][0]}__theta"])                         # the predictor built and a result kept
    st = art.__getstate__()
    assert not {"_obj", "_registry", "_results", "_lock"} & set(st)
    raw = open(artifact_path(SHARED, gravity, Z), "rb").read()
    once = pickle.loads(raw)                    # what the file holds survives a round trip (pickle's sharing of equal strings may differ)
    again = pickle.loads(pickle.dumps(once))
    assert once.__getstate__().keys() == again.__getstate__().keys()
    assert all(once.__getstate__()[k] == again.__getstate__()[k] for k in once.__getstate__())
    assert once.npz == art.npz and once.npz_sha256 == art.npz_sha256 and once.lcdm_npz_sha256 == art.lcdm_npz_sha256
    back = pickle.loads(pickle.dumps(art))
    assert back._obj is None and back.npz == art.npz and len(back._results) == 0
    # ptbackbone's call path, unchanged: the subclass replaces only the constructor; the fRn1 twin's b1 by the bias call
    assert issubclass(VS2._MsumMdifBytes, VS2.MM.MsumMdif) and VS2._MsumMdifBytes.predict is VS2.MM.MsumMdif.predict
    assert VS2._MsumMdifBytes.predict_levels is VS2.MM.MsumMdif.predict_levels
    P = art.predictor()
    if gravity == "fRn1":
        th4 = np.asarray(ref[gravity]["F5__theta"], float)[:4]
        lcdm = reg.load("vel_nbar_pt_m10", "LCDM", Z)
        assert np.array_equal(P.m10_lcdm.predict(th4)["b1"], lcdm.predictor(True).predict(th4)["b1"])
        lg = ref[gravity]["lg_lev"]
        assert np.array_equal(P.m10_lcdm.predict_levels(th4, lg)["b1"], lcdm.predictor(True).predict_levels(th4, lg)["b1"])
    z = np.load(io.BytesIO(art.npz))
    assert z["r"].size == 59 and ("norm" in z.files) is (gravity == "fRn1")
    assert os.path.relpath(artifact_path(SHARED, gravity, Z), PKG_ROOT).startswith("artifacts/vel_nbar_pt_msum_mdif/")
