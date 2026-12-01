"""The third moments of the pairwise velocity on the 59 grid59 shells (2026-11-28): ``vel_nbar_pt_m30_m12`` (ptbackbone's trained
files, held once: since the update of the same day the retrained files v2-grid59), ``vel_nbar_pt_m30``, ``_m12``, ``_c30``,
``_c12`` (read from it) and the mass-bin labels ``vel_massbin_m30``, ``_m12``, ``_c30``, ``_c12``; LCDM and fRn1, z = 0.25.
Released by haloemu/campaigns/pt_velocity_third_grid59_release_v3_20261128.py; record
analysis/pt_velocity_third_grid59_release_v3_20261128_v1/ (first release: ..._release_20261128.py and ..._release_20261128_v1/).

Light (the table emulator, no CAMB): the entries, the copied call path and its checksums, ptbackbone's own M3 / M3Levels
reproduced to rounding at the stored reference cases (the fiducials and the low-Omega_m training model 32, where the straight-line
and fixed-shell marks are set; the continuation to sparser samples), m10 inside equal to vel_nbar_pt_m10, the identities of c30
and c12, the refusals, the mass-bin conversion against a four-corner sum made by hand. Since 2026-11-28 (after the independent
review of that day): the sign marks ``m30_not_negative`` and ``m12_not_negative`` of the mass-bin labels (every value that is not
negative is marked, none clipped or blanked) and both seed-correction releases named in their ``validity["seed_treatment"]``.
"""
import hashlib
import os

import numpy as np
import pytest

from haloemu.registry import Registry, artifact_dir, artifact_path

Z = 0.25
GRAVITIES = ("LCDM", "fRn1")
SHARED = "vel_nbar_pt_m30_m12"
LABELS = {"m30": "vel_nbar_pt_m30", "m12": "vel_nbar_pt_m12", "c30": "vel_nbar_pt_c30", "c12": "vel_nbar_pt_c12"}
CASES = {"LCDM": ("fid", "m32"), "fRn1": ("F5", "F6", "m32")}
CALLS = ("p", "lev")


@pytest.fixture(scope="module")
def reg():
    registry = Registry()
    need = (SHARED, *LABELS.values(), "vel_nbar_pt_msum_mdif", "vel_nbar_pt_m10", "tabemu_pt")
    if any(registry.entry(lab, g, Z) is None for lab in need for g in GRAVITIES) or not all(
            os.path.exists(artifact_path(SHARED, g, Z)) for g in GRAVITIES):
        pytest.skip("the third-moment emulators are not released in this checkout (or their trained files are not here)")
    return registry


@pytest.fixture(scope="module")
def ref():
    out = {}
    for g in GRAVITIES:
        with np.load(os.path.join(artifact_dir(SHARED, g, Z), "source", f"reference_{g}.npz")) as a:
            out[g] = {k: a[k] for k in a.files}
    return out


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and (np.array_equal(a, b, equal_nan=True) if a.dtype.kind == "f" else np.array_equal(a, b))


def _same_to_rounding(a, b):
    """As _same for flags and integers; floating-point arrays: the same empty cells and equal to rounding (1e-9 of the value, or of
    the array's largest value for cells near zero): the stored reference was made with two threads, and with another number of
    threads the same code differs from it by rounding (the rule of test_pt_velocity_second_grid59)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind != "f" or b.dtype.kind != "f":
        return _same(a, b)
    if a.shape != b.shape or not np.array_equal(np.isfinite(a), np.isfinite(b)):
        return False
    g = np.isfinite(b)
    scale = float(np.max(np.abs(b[g]))) if g.any() else 0.0
    return bool(np.allclose(a[g], b[g], rtol=1e-9, atol=1e-9 * scale))


def _kw(R, call):
    return {} if call == "p" else {"lg_nbar": R["lg_lev"]}


# ------------------------------------------------------------------ the entries and the copied code
@pytest.mark.parametrize("gravity", GRAVITIES)
def test_entries_and_stored_files(reg, gravity):
    from haloemu.properties.pt_backbone import M3_TRAINED_FILE, M3_TRAINED_SHA256
    from haloemu.properties.pt_backbone import velocity_third as VT
    art = reg.load(SHARED, gravity, Z)
    from haloemu.properties.pt_backbone import M3_FIRST_RELEASE, M3_TRAINED_VERSION
    assert M3_TRAINED_VERSION == "v2-grid59" and VT.VERSION == "velthr-m3-v2-grid59"       # the retrained files (2026-11-28)
    want = M3_TRAINED_SHA256[f"<data_root>/velthr/m3/{M3_TRAINED_VERSION}/{M3_TRAINED_FILE[gravity]}"]
    assert want not in M3_FIRST_RELEASE["trained_sha256"].values()
    assert isinstance(art, VT.VelNbarPTM30M12Emulator) and art.npz_sha256 == want == hashlib.sha256(art.npz).hexdigest()
    assert (art.lcdm_npz_sha256 is None) is (gravity == "LCDM")
    if gravity == "fRn1":
        assert hashlib.sha256(art.lcdm_npz()).hexdigest() == art.lcdm_npz_sha256 == M3_TRAINED_SHA256[f"<data_root>/velthr/m3/{M3_TRAINED_VERSION}/emulator.npz"]
    entry = reg.entry(SHARED, gravity, Z)
    assert {d["property"] for d in entry["depends"] if "property" in d} >= {"vel_nbar_pt_m10", "vel_nbar_pt_msum_mdif", "tabemu_pt"}
    for m, label in LABELS.items():
        a, e = reg.load(label, gravity, Z), reg.entry(label, gravity, Z)
        assert isinstance(a, VT.EMULATOR_CLASSES[m]) and a.MOMENT == m and a.source() is art
        assert os.path.getsize(artifact_path(label, gravity, Z)) < 200_000                # small: the trained files are in SHARED
        assert [d for d in e["depends"] if d.get("property") == SHARED][0]["pinned_sha256"] == entry["sha256"]
        assert a.r.size == 59 and a.r_edges.size == 60 and a.lg_nbar.size == 28
    assert len(art.training_models) == 68 and art.npz_record["n_pairs"] == 406 and art.npz_record["n_shells"] == 59
    assert [p for p in reg.check()["problems"] if any(x in p.get("key", "") for x in ("vel_nbar_pt", "vel_massbin"))] == []


def test_the_copied_call_path():
    """each copy, with its marked lines put back, is ptbackbone's file (the sha256 its header and the package record)"""
    from haloemu.properties import pt_backbone as PB
    folder = os.path.dirname(PB.__file__)
    back = {"from .smallscale_emulator import WeightEmulator  # noqa: E402": "from ptbb.smallscale.emulator import WeightEmulator  # noqa: E402",
            "from .smallscale_model import taper  # noqa: E402": "from ptbb.smallscale.model import taper  # noqa: E402",
            "from .velthr_model import DATA_ROOT  # noqa: E402": "from ptbb.velthr.model import DATA_ROOT  # noqa: E402",
            "from .velthr_msum_mdif import compose, r_infall_all  # noqa: E402   (the second-moment composition and r_infall, unchanged)":
                "from vel_msum_mdif_predict import compose, r_infall_all  # noqa: E402   (the second-moment composition and r_infall, unchanged)",
            "from .velthr_predict import VelThr": "from ptbb.velthr.predict import VelThr",
            "from . import velthr_extrap as extrap  # noqa: E402": "from ptbb.velthr import extrap  # noqa: E402",
            "from .velthr_m3 import M3, TARGETS, compose3  # noqa: E402": "from vel_m3_predict import M3, TARGETS, compose3  # noqa: E402",
            "from .velthr_msum_mdif import (CLIP_B, EXTRAP_K, LGN_EXTRAP_MIN, LGN_EXTRAP_VALIDATED, R_HOLD, _at_x, _cont,  # noqa: E402":
                "from vel_msum_mdif_predict import (CLIP_B, EXTRAP_K, LGN_EXTRAP_MIN, LGN_EXTRAP_VALIDATED, R_HOLD, _at_x, _cont,  # noqa: E402"}
    for rel, sha in PB.M3_SOURCE_SHA256.items():
        text = open(os.path.join(folder, PB.M3_SOURCE_MODULE[rel])).read()
        head, body = text.split("\n", 8)[:8], text.split("\n", 8)[8]
        assert sha in "\n".join(head) and f"commit {PB.M3_PTBACKBONE_COMMIT}" in "\n".join(head)
        lines = []
        for ln in body.split("\n"):
            if ln.endswith("  # haloemu: relative import"):
                s = ln[: -len("  # haloemu: relative import")]
                ln = s[: len(s) - len(s.lstrip())] + back[s.strip()]
            elif ln.endswith("  # haloemu: not run"):
                ln = ln[2: -len("  # haloemu: not run")]
            lines.append(ln)
        assert hashlib.sha256("\n".join(lines).encode()).hexdigest() == sha, rel


# ------------------------------------------------------------------ ptbackbone reproduced
@pytest.mark.parametrize("gravity", GRAVITIES)
def test_reproduces_ptbackbone(reg, ref, gravity):
    art, R = reg.load(SHARED, gravity, Z), ref[gravity]
    for case in CASES[gravity]:
        for call in CALLS:
            o = art.predict(R[f"{case}__theta"], **_kw(R, call))
            keys = [k[len(f"{case}__{call}__"):] for k in R if k.startswith(f"{case}__{call}__")]
            assert len(keys) >= 25
            bad = [k for k in keys if k not in o or not _same_to_rounding(o[k], R[f"{case}__{call}__{k}"])]
            assert bad == [], (gravity, case, call, bad)


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_marks_and_coverage_at_low_omega_m(reg, ref, gravity):
    """training model 32 (Omega_m = 0.159): pairs served on fixed shells and cells continued inwards by a straight line; every cell
    outside the minimum separation has a negative m30 and m12"""
    R = ref[gravity]
    o = reg.load(SHARED, gravity, Z).predict(R["m32__theta"])
    has = ~o["inside_r_min"]
    assert o["continued_inward"].sum() > 100 and o["on_fixed_shells"].sum() > 100 and o["no_infall_minimum"].sum() > 0
    assert not o["not_covered"].any() and not o["bridged"].any()
    for k in ("m30", "m12"):
        assert np.all(o[k][has] < 0) and not np.isfinite(o[k][~has]).any()
        assert _same(o[f"{k}_continued_inward"], R[f"m32__p__{k}_continued_inward"])
    assert np.array_equal(o["continued_inward"], o["m30_continued_inward"] | o["m12_continued_inward"])
    edge = o["edge_shell"]
    assert edge.sum(1).max() == 1 and np.all(has[edge]) and _same(edge, R["m32__p__edge_shell"])
    # c30, c12 have no value exactly where the second moments or m10 have none
    assert np.array_equal(np.isfinite(o["c30"]), has & ~o["second_no_value"] & ~o["m10_no_value"]) and o["second_no_value"].sum() > 0


# ------------------------------------------------------------------ the central moments, the four labels, m10
@pytest.mark.parametrize("gravity", GRAVITIES)
def test_identities_and_labels(reg, ref, gravity):
    R = ref[gravity]
    case = CASES[gravity][0]
    th = R[f"{case}__theta"]
    for call in CALLS:
        kw = _kw(R, call)
        o = reg.load(SHARED, gravity, Z).predict(th, **kw)
        s = reg.load("vel_nbar_pt_c20", gravity, Z).predict(th, **kw)
        p = reg.load("vel_nbar_pt_m10", gravity, Z).predict(th, **kw)
        assert _same(o["m10"], p["m10"]) and _same(o["inside_r_min"], p["inside_r_min"])
        assert _same(o["m20"], s["m20"]) and _same(o["m02"], s["m02"]) and _same(o["m10"], s["m10"])
        with np.errstate(invalid="ignore"):
            c20 = o["m20"] - o["m10"] ** 2
            assert _same_to_rounding(o["c30"], o["m30"] - 3 * o["m10"] * c20 - o["m10"] ** 3)
            assert _same_to_rounding(o["c12"], o["m12"] - o["m10"] * o["m02"])
        ok = np.isfinite(s["c20"]) & np.isfinite(o["c30"])                         # the served c20 gives the same c30 wherever it has a value
        assert np.allclose(o["c30"][ok], (o["m30"] - 3 * o["m10"] * s["c20"] - o["m10"] ** 3)[ok], rtol=1e-12)
        n = np.asarray(o["lg_nbar"]).size
        for m, label in LABELS.items():
            a = reg.load(label, gravity, Z).predict(th, **kw)
            assert a["moment"] == m and a["units"] == "(km/s)^3" and _same(a[m], o[m]) and a["cube"].shape == (n, n, 59)
            assert _same(a["cube"][a["pair_i"], a["pair_j"]], a[m]) and a["validity"]["label"] == label
            assert a["validity"]["kind"] == "pt_threshold_velocity_third_moments" and "nothing in haloemu" in a["validity"]["fitted"]


def test_continuation_flags_and_refusals(reg, ref):
    from haloemu.properties.pt_backbone import velocity_third as VT
    R = ref["LCDM"]
    art = reg.load(LABELS["m30"], "LCDM", Z)
    o = art.predict(R["fid__theta"], lg_nbar=R["lg_lev"])
    assert o["extrapolated"].tolist() == [False] * 4 + [True] * 3 and o["beyond_validated"].tolist() == [False] * 6 + [True]
    assert o["held"].any() and o["levels"].tolist()[4:] == [-1, -1, -1] and not o["not_covered"].any()
    assert o["validity"]["continuation"]["used"] and o["validity"]["continuation"]["n_samples_beyond_validated"] == 1
    assert np.all(o["m30"][~o["inside_r_min"]] < 0)
    with pytest.raises(VT.RangeError):
        art.predict(R["fid__theta"], lg_nbar=R["lg_lev"], extrapolate=False)
    with pytest.raises(Exception):
        art.predict(R["fid__theta"], lg_nbar=[-3.0, -7.6])                           # sparser than the served floor -7.38
    with pytest.raises(ValueError):
        art.predict(R["fid__theta"], tables="runtime")
    with pytest.raises(NotImplementedError):
        art.predict(R["fid__theta"], return_var=True)
    with pytest.raises(TypeError):
        art.predict(R["fid__theta"], moment="m12")


# ------------------------------------------------------------------ mass bins
#: the quantity with a sign mark that each mass-bin label returns (vel_massbin.SIGN_MARKS)
MASSBIN_MARKED = {"m30": ("m30",), "m12": ("m12",), "c30": ("m30",), "c12": ("m12",)}


def _check_sign_marks(o, names):
    """every returned quantity with a sign mark (m30, m12): the mark is True exactly where the value is finite and not negative,
    the count is in validity, and no other sign mark is returned. Returns the marks."""
    from haloemu.properties import vel_massbin as VB
    assert {k for k in o if k.endswith(("_not_positive", "_not_negative"))} == {VB.SIGN_MARKS[k][0] for k in names}
    marks = {}
    for k in names:
        mark, v = VB.SIGN_MARKS[k][0], np.asarray(o[k], float)
        with np.errstate(invalid="ignore"):
            wrong = np.isfinite(v) & ~(v < 0)
        assert o[mark].dtype == bool and o[mark].shape == v.shape and np.array_equal(o[mark], wrong), k
        assert o["validity"][f"n_cells_{mark}"] == int(wrong.sum())
        marks[k] = o[mark]
    assert o["validity"]["sign_marks"] == VB.SIGN_MARKS_NOTE
    return marks


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_massbin_four_corner_sum_by_hand(reg, ref, gravity, monkeypatch):
    """bins whose edges are trained levels (no interpolation between levels): vel_massbin's m30, m12, c30, c12 against a four-corner
    difference of N m made here from the threshold calls, a threshold pair inside its minimum separation counting as zero pairs"""
    from haloemu.properties import vel_massbin as VB
    from haloemu.properties import xi_hh_massbin as MB
    R = ref[gravity]
    th = R[f"{CASES[gravity][0]}__theta"]
    thr = reg.load(SHARED, gravity, Z).predict(th)
    lev = np.asarray(thr["lg_nbar"], float)
    use = [3, 10, 17, 22, 27]                                                    # edges in ascending mass = descending density
    x_e = lev[use]
    monkeypatch.setattr(MB, "edge_densities", lambda hmf, theta, edges: (x_e.copy(), False))
    xi_art, hmf = reg.load("xi_hh_nbar_pt", gravity, Z), reg.load("hmf", gravity, Z)
    out = {m: VB.convert({k: reg.load(VB.SOURCES[m][k], gravity, Z) for k in VB.needs(m)}, xi_art, hmf, th, moment=m, edges=-x_e,
                         allow_unvalidated=True) for m in VB.THIRD_MOMENTS}
    rq, wq = VB.shell_quadrature(np.asarray(thr["r_edges"], float), VB.QUAD_POINTS)
    q = 1.0 + VB.shell_average(np.asarray(xi_art.predict(th, r=rq.ravel())["xi_hh"], float), wq)[np.ix_(use, use)]
    n = 10.0 ** x_e
    N = n[:, None, None] * n[None, :, None] * q
    cube = lambda v: VB._pair_cube(np.asarray(v), thr["pair_i"], thr["pair_j"], lev.size, np.nan)[np.ix_(use, use)]  # noqa: E731
    inside = VB._pair_cube(thr["inside_r_min"], thr["pair_i"], thr["pair_j"], lev.size, False)[np.ix_(use, use)]
    N = np.where(inside, 0.0, N)
    S = {k: np.where(inside, 0.0, N * np.nan_to_num(cube(thr[k]))) for k in ("m10", "m20", "m02", "m30", "m12")}
    d = lambda t: t[:-1, :-1] - t[1:, :-1] - t[:-1, 1:] + t[1:, 1:]  # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):
        Nb = d(N)
        m10, m20, m02, m30, m12 = (d(S[k]) / Nb for k in ("m10", "m20", "m02", "m30", "m12"))
        hand = {"m30": m30, "m12": m12, "c30": m30 - 3 * m10 * (m20 - m10 ** 2) - m10 ** 3, "c12": m12 - m10 * m02}
    iu = np.triu_indices(len(use) - 1)
    for m in VB.THIRD_MOMENTS:
        a, b = out[m][m][iu], hand[m][iu]
        ok = np.isfinite(a) & np.isfinite(b) & (Nb[iu] > 0)
        assert ok.sum() > 400 and np.allclose(a[ok], b[ok], rtol=2e-7, atol=1e-9 * np.max(np.abs(b[ok]))), m
        assert out[m]["zero_pair_corner"].any() and np.isfinite(out[m][m][out[m]["zero_pair_corner"] & (out[m]["N_bin"] > 0)]).all()
        assert out[m]["units"] == "(km/s)^3" and out[m]["validity"]["record"].endswith("third_grid59_release_v3_20261128_v1/massbin/README.md")
        st = out[m]["validity"]["seed_treatment"]                                # both releases named (review of 2026-11-28, (b)5)
        assert "vel59-raw-ratio-v3 for the third moments m30 and m12" in st and "vel59-ratio-v1 for m10, c20 and c02" in st
        _check_sign_marks(out[m], MASSBIN_MARKED[m])
    c3 = out["c30"]
    with np.errstate(invalid="ignore"):
        assert _same_to_rounding(c3["c30"], c3["m30"] - 3 * c3["m10"] * c3["c20"] - c3["m10"] ** 3) and _same(c3["m30"], out["m30"]["m30"])
        c1 = out["c12"]
        assert _same_to_rounding(c1["c12"], c1["m12"] - c1["m10"] * c1["c02"])


def test_massbin_labels_registered(reg):
    from haloemu.properties import vel_massbin as VB
    for moment, cls in VB.PLUGIN_CLASSES_THIRD.items():
        for g in GRAVITIES:
            entry = reg.entry(cls.name, g, Z)
            assert entry is not None and [d["property"] for d in entry["depends"]] == list(cls.depends_on)
    th = [0.3089, 0.6774, 0.9667, 0.827914]
    o = reg.predict("vel_massbin_m30", "LCDM", Z, th)
    v = o["m30"][np.isfinite(o["m30"])]
    assert o["moment"] == "m30" and o["m30"].shape[-1] == 59 and np.median(v) < 0
    # 0.1-dex bins are differences of noisy threshold sums: single cells do come out not negative. Until 2026-11-28 this test
    # accepted up to 5 per cent of them without a mark; now EVERY such cell must be marked, in every label that returns m30 or m12,
    # with its value left as it comes (review of 2026-11-28, (c)1)
    bad = _check_sign_marks(o, MASSBIN_MARKED["m30"])["m30"]
    assert np.all(o["m30"][np.isfinite(o["m30"]) & ~bad] < 0) and np.all(o["m30"][bad] >= 0)
    assert np.all(o["status"][bad] == 3)                                         # the few of them lie below 2.12 Mpc/h
    for m in ("m12", "c30", "c12"):
        for g in GRAVITIES:
            a = reg.predict(f"vel_massbin_{m}", g, Z, th if g == "LCDM" else th + [-5.0])
            for k, mark in _check_sign_marks(a, MASSBIN_MARKED[m]).items():
                assert np.all(np.isfinite(a[k][mark])) and np.all(a["status"][mark] == 3)
            if m == "c30" and g == "LCDM":                                       # the same m30, marked the same way, as vel_massbin_m30
                assert np.array_equal(a["m30"], o["m30"], equal_nan=True) and np.array_equal(a["m30_not_negative"], bad)
