"""The fourth moments of the pairwise velocity on the 59 grid59 shells (2026-11-28): ``vel_nbar_pt_m40_m22_m04`` (ptbackbone's
trained files v2-grid59, held once), ``vel_nbar_pt_m40``, ``_m22``, ``_m04``, ``_c40``, ``_c22``, ``_c04`` (read from it) and the
mass-bin labels ``vel_massbin_m40``, ``_m22``, ``_m04``, ``_c40``, ``_c22``, ``_c04``; LCDM and fRn1, z = 0.25. Released by
haloemu/campaigns/pt_velocity_fourth_grid59_release_20261128.py; record analysis/pt_velocity_fourth_grid59_release_20261128_v1/.
The tests are those of the third moments (test_pt_velocity_third_grid59.py), changed only where the fourth moments force it.

Light (the table emulator, no CAMB): the entries, the copied call path and its checksums, ptbackbone's own M4 / M4fR / M4Levels
reproduced to rounding at the stored reference cases (the fiducials, where cells are served by the straight line, and the
low-Omega_m training model 32; the continuation to sparser samples), the lower moments inside equal to vel_nbar_pt_m30_m12 and
vel_nbar_pt_m10, the identities of c40, c22 and c04, the refusals, the mass-bin conversion against a four-corner sum made by hand.
Since 2026-11-28 (after the independent review of that day): the sign marks of the mass-bin labels (``c40_not_positive``,
``c22_not_positive``, ``m40_not_positive``, ``m22_not_positive``, ``m04_not_positive``, ``m30_not_negative``, ``m12_not_negative``):
every value with an impossible sign is marked, none is clipped or blanked (until then the last test accepted up to 5 per cent of
non-positive m40 without a mark).
"""
import ast
import hashlib
import os

import numpy as np
import pytest

from haloemu.registry import Registry, artifact_dir, artifact_path

Z = 0.25
GRAVITIES = ("LCDM", "fRn1")
SHARED = "vel_nbar_pt_m40_m22_m04"
THIRD = "vel_nbar_pt_m30_m12"
MOMENTS = ("m40", "m22", "m04", "c40", "c22", "c04")
LABELS = {m: f"vel_nbar_pt_{m}" for m in MOMENTS}
LOWER = ("m10", "m20", "m02", "m30", "m12")
CASES = {"LCDM": ("fid", "m32"), "fRn1": ("F5", "F6", "m32")}
CALLS = ("p", "lev")


@pytest.fixture(scope="module")
def reg():
    registry = Registry()
    need = (SHARED, *LABELS.values(), THIRD, "vel_nbar_pt_msum_mdif", "vel_nbar_pt_m10", "tabemu_pt")
    if any(registry.entry(lab, g, Z) is None for lab in need for g in GRAVITIES) or not all(
            os.path.exists(artifact_path(lab, g, Z)) for lab in (SHARED, THIRD) for g in GRAVITIES):
        pytest.skip("the fourth-moment emulators are not released in this checkout (or their trained files are not here)")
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
    threads the same code differs from it by rounding (the rule of test_pt_velocity_second_grid59). With two threads the release
    script found every array bit for bit (the record's reproduction.json)."""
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
    from haloemu.properties.pt_backbone import M4_TRAINED_FILE, M4_TRAINED_SHA256, M4_TRAINED_VERSION, M4_TRAINING_RELEASE
    from haloemu.properties.pt_backbone import velocity_fourth as VF
    art = reg.load(SHARED, gravity, Z)
    assert M4_TRAINED_VERSION == "v2-grid59" and VF.VERSION == "velthr-m4-v2-grid59" and M4_TRAINING_RELEASE == "vel59-raw-ratio-v3"
    want = M4_TRAINED_SHA256[f"<data_root>/velthr/m4/{M4_TRAINED_VERSION}/{M4_TRAINED_FILE[gravity]}"]
    assert isinstance(art, VF.VelNbarPTM40M22M04Emulator) and art.npz_sha256 == want == hashlib.sha256(art.npz).hexdigest()
    assert art.npz_record["release"] == M4_TRAINING_RELEASE
    assert (art.lcdm_npz_sha256 is None) is (gravity == "LCDM")
    if gravity == "fRn1":
        assert hashlib.sha256(art.lcdm_npz()).hexdigest() == art.lcdm_npz_sha256 == M4_TRAINED_SHA256[f"<data_root>/velthr/m4/{M4_TRAINED_VERSION}/emulator.npz"]
    entry = reg.entry(SHARED, gravity, Z)
    assert {d["property"] for d in entry["depends"] if "property" in d} >= {"vel_nbar_pt_m10", THIRD, "tabemu_pt"}
    for m, label in LABELS.items():
        a, e = reg.load(label, gravity, Z), reg.entry(label, gravity, Z)
        assert isinstance(a, VF.EMULATOR_CLASSES[m]) and a.MOMENT == m and a.source() is art
        assert os.path.getsize(artifact_path(label, gravity, Z)) < 200_000                # small: the trained files are in SHARED
        assert [d for d in e["depends"] if d.get("property") == SHARED][0]["pinned_sha256"] == entry["sha256"]
        assert a.r.size == 59 and a.r_edges.size == 60 and a.lg_nbar.size == 28
    assert len(art.training_models) == 68 and art.npz_record["n_pairs"] == 406 and art.npz_record["n_shells"] == 59
    assert [p for p in reg.check()["problems"] if any(x in p.get("key", "") for x in ("vel_nbar_pt", "vel_massbin"))] == []


def test_the_copied_call_path():
    """each copy, with its marked lines put back, is ptbackbone's file (the sha256 its header and the package record); the function
    fill, which the copies take from the third-moment copy, is the recorded one"""
    from haloemu.properties import pt_backbone as PB
    folder = os.path.dirname(PB.__file__)
    back = {"from .smallscale_emulator import WeightEmulator  # noqa: E402": "from ptbb.smallscale.emulator import WeightEmulator  # noqa: E402",
            "from .smallscale_model import taper  # noqa: E402": "from ptbb.smallscale.model import taper  # noqa: E402",
            "from .velthr_model import DATA_ROOT  # noqa: E402": "from ptbb.velthr.model import DATA_ROOT  # noqa: E402",
            "from .velthr_m3_levels import fill  # noqa: E402     (the straight-line rule of the third moments, unchanged)":
                "from vel_m3_levels import fill  # noqa: E402     (the straight-line rule of the third moments, unchanged)",
            "from .velthr_m3_levels import fill  # noqa: E402": "from vel_m3_levels import fill  # noqa: E402",
            "from .velthr_predict import VelThr": "from ptbb.velthr.predict import VelThr",
            "from .velthr_m3 import M3": "from vel_m3_predict import M3",
            "from .velthr_msum_mdif import MsumMdif": "from vel_msum_mdif_predict import MsumMdif",
            "from . import velthr_extrap as extrap  # noqa: E402": "from ptbb.velthr import extrap  # noqa: E402",
            "from .velthr_m4 import POWER, TARGETS, M4  # noqa: E402": "from vel_m4_predict import POWER, TARGETS, M4  # noqa: E402",
            "from .velthr_msum_mdif import (CLIP_B, EXTRAP_K, LGN_EXTRAP_MIN, LGN_EXTRAP_VALIDATED, R_HOLD, _at_x, _cont,  # noqa: E402":
                "from vel_msum_mdif_predict import (CLIP_B, EXTRAP_K, LGN_EXTRAP_MIN, LGN_EXTRAP_VALIDATED, R_HOLD, _at_x, _cont,  # noqa: E402"}
    for rel, sha in PB.M4_SOURCE_SHA256.items():
        text = open(os.path.join(folder, PB.M4_SOURCE_MODULE[rel])).read()
        head, body = text.split("\n", 8)[:8], text.split("\n", 8)[8]
        assert sha in "\n".join(head) and f"commit {PB.M4_PTBACKBONE_COMMIT}" in "\n".join(head)
        lines = []
        for ln in body.split("\n"):
            if ln.endswith("  # haloemu: relative import"):
                s = ln[: -len("  # haloemu: relative import")]
                ln = s[: len(s) - len(s.lstrip())] + back[s.strip()]
            elif ln.endswith("  # haloemu: not run"):
                ln = ln[2: -len("  # haloemu: not run")]
            lines.append(ln)
        assert hashlib.sha256("\n".join(lines).encode()).hexdigest() == sha, rel
    src = open(os.path.join(folder, "velthr_m3_levels.py")).read()
    fill = [ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "fill"]
    assert len(fill) == 1 and hashlib.sha256(fill[0].encode()).hexdigest() == PB.M4_FILL_FUNCTION_SHA256


# ------------------------------------------------------------------ ptbackbone reproduced
@pytest.mark.parametrize("gravity", GRAVITIES)
def test_reproduces_ptbackbone(reg, ref, gravity):
    art, R = reg.load(SHARED, gravity, Z), ref[gravity]
    for case in CASES[gravity]:
        for call in CALLS:
            o = art.predict(R[f"{case}__theta"], **_kw(R, call))
            keys = [k[len(f"{case}__{call}__"):] for k in R if k.startswith(f"{case}__{call}__")]
            assert len(keys) >= 22 and {"m40", "m22", "m04", "ln_m40_b4", "inside_r_min", "m40_continued_inward"} <= set(keys)
            bad = [k for k in keys if k not in o or not _same_to_rounding(o[k], R[f"{case}__{call}__{k}"])]
            assert bad == [], (gravity, case, call, bad)


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_marks_and_coverage(reg, ref, gravity):
    """the fiducial (cells continued inwards by a straight line) and training model 32 (Omega_m = 0.159: cells where a lower moment
    has no value): every cell outside the minimum separation has a positive m40, m22 and m04"""
    R = ref[gravity]
    art = reg.load(SHARED, gravity, Z)
    for case in (CASES[gravity][0], "m32"):
        o = art.predict(R[f"{case}__theta"])
        has = ~o["inside_r_min"]
        assert not o["not_covered"].any() and not o["bridged"].any()
        for k in ("m40", "m22", "m04"):
            assert np.all(o[k][has] > 0) and not np.isfinite(o[k][~has]).any()
            assert _same(o[f"{k}_continued_inward"], R[f"{case}__p__{k}_continued_inward"])
        assert np.array_equal(o["continued_inward"], o["m40_continued_inward"] | o["m22_continued_inward"] | o["m04_continued_inward"])
        assert bool(o["continued_inward"].sum() > 10) is (case != "m32")
        edge = o["edge_shell"]
        assert edge.sum(1).max() == 1 and np.all(has[edge]) and _same(edge, R[f"{case}__p__edge_shell"])
        # c40, c22 have no value exactly where a lower moment has none; c04 is m04
        assert np.array_equal(np.isfinite(o["c40"]), has & ~o["lower_no_value"]) and np.array_equal(np.isfinite(o["c22"]), has & ~o["lower_no_value"])
        assert bool(o["lower_no_value"].sum() > 0) is (case == "m32") and _same(o["c04"], o["m04"])
        assert np.array_equal(o["c40_not_positive"], np.isfinite(o["c40"]) & ~(o["c40"] > 0)) and o["c40_not_positive"].any()


# ------------------------------------------------------------------ the central moments, the six labels, the lower moments
@pytest.mark.parametrize("gravity", GRAVITIES)
def test_identities_and_labels(reg, ref, gravity):
    R = ref[gravity]
    case = CASES[gravity][0]
    th = R[f"{case}__theta"]
    for call in CALLS:
        kw = _kw(R, call)
        o = reg.load(SHARED, gravity, Z).predict(th, **kw)
        t = reg.load(THIRD, gravity, Z).predict(th, **kw)
        p = reg.load("vel_nbar_pt_m10", gravity, Z).predict(th, **kw)
        assert _same(o["m10"], p["m10"]) and _same(o["inside_r_min"], p["inside_r_min"])
        assert all(_same(o[k], t[k]) for k in LOWER) and _same(o["third_held"], t["held"]) and _same(o["second_held"], t["second_held"])
        with np.errstate(invalid="ignore"):
            assert _same_to_rounding(o["c40"], o["m40"] - 4 * o["m10"] * o["m30"] + 6 * o["m10"] ** 2 * o["m20"] - 3 * o["m10"] ** 4)
            assert _same_to_rounding(o["c22"], o["m22"] - 2 * o["m10"] * o["m12"] + o["m10"] ** 2 * o["m02"])
            # the same c40 from the served central moments of the lower orders (c20 = m20 - m10^2, c30 of vel_nbar_pt_m30_m12)
            c20 = o["m20"] - o["m10"] ** 2
            alt = o["m40"] - 4 * o["m10"] * t["c30"] - 6 * o["m10"] ** 2 * c20 - o["m10"] ** 4
            ok = np.isfinite(alt) & np.isfinite(o["c40"])
            assert ok.sum() > 0.8 * np.isfinite(o["c40"]).sum() and np.allclose(o["c40"][ok], alt[ok], rtol=0, atol=1e-9 * np.nanmax(np.abs(o["m40"])))
        assert _same(o["c04"], o["m04"])
        n = np.asarray(o["lg_nbar"]).size
        for m, label in LABELS.items():
            a = reg.load(label, gravity, Z).predict(th, **kw)
            assert a["moment"] == m and a["units"] == "(km/s)^4" and _same(a[m], o[m]) and a["cube"].shape == (n, n, 59)
            assert _same(a["cube"][a["pair_i"], a["pair_j"]], a[m]) and a["validity"]["label"] == label
            assert a["validity"]["kind"] == "pt_threshold_velocity_fourth_moments" and "nothing in haloemu" in a["validity"]["fitted"]
            assert ("caution" in a["validity"]) is (m in ("c40", "c22"))
            assert a["validity"]["ptbackbone_call"] == ({"LCDM": "M4.predict", "fRn1": "M4fR.predict"}[gravity] if call == "p" else "M4Levels.predict_levels")


def test_continuation_flags_and_refusals(reg, ref):
    from haloemu.properties.pt_backbone import velocity_fourth as VF
    R = ref["LCDM"]
    art = reg.load(LABELS["m40"], "LCDM", Z)
    o = art.predict(R["fid__theta"], lg_nbar=R["lg_lev"])
    assert o["extrapolated"].tolist() == [False] * 4 + [True] * 3 and o["beyond_validated"].tolist() == [False] * 6 + [True]
    assert o["held"].any() and o["levels"].tolist()[4:] == [-1, -1, -1] and not o["not_covered"].any()
    assert o["validity"]["continuation"]["used"] and o["validity"]["continuation"]["n_samples_beyond_validated"] == 1
    assert "scheme" not in o and "r/r_inf inside 10 Mpc/h" in o["validity"]["continuation"]["form"]      # the served rule only
    assert np.all(o["m40"][~o["inside_r_min"]] > 0)
    with pytest.raises(VF.RangeError):
        art.predict(R["fid__theta"], lg_nbar=R["lg_lev"], extrapolate=False)
    with pytest.raises(Exception):
        art.predict(R["fid__theta"], lg_nbar=[-3.0, -7.6])                           # sparser than the served floor -7.38
    with pytest.raises(ValueError):
        art.predict(R["fid__theta"], tables="runtime")
    with pytest.raises(NotImplementedError):
        art.predict(R["fid__theta"], return_var=True)
    with pytest.raises(TypeError):
        art.predict(R["fid__theta"], moment="m22")


# ------------------------------------------------------------------ mass bins
#: the quantities with a sign mark that each mass-bin label returns (vel_massbin.SIGN_MARKS)
MASSBIN_MARKED = {"m40": ("m40",), "m22": ("m22",), "m04": ("m04",), "c40": ("m30", "m40", "c40"), "c22": ("m12", "m22", "c22"), "c04": ("m04",)}


def _check_sign_marks(o, names):
    """every returned quantity with a sign mark: the mark is True exactly where the value is finite and has the impossible sign
    (c40, c22, m40, m22, m04 not positive; m30, m12 not negative), the count is in validity, and no other sign mark is returned.
    Returns the marks."""
    from haloemu.properties import vel_massbin as VB
    assert {k for k in o if k.endswith(("_not_positive", "_not_negative"))} == {VB.SIGN_MARKS[k][0] for k in names}
    marks = {}
    for k in names:
        mark, v = VB.SIGN_MARKS[k][0], np.asarray(o[k], float)
        with np.errstate(invalid="ignore"):
            wrong = np.isfinite(v) & (~(v < 0) if k in ("m30", "m12") else ~(v > 0))
        assert o[mark].dtype == bool and o[mark].shape == v.shape and np.array_equal(o[mark], wrong), k
        assert o["validity"][f"n_cells_{mark}"] == int(wrong.sum())
        marks[k] = o[mark]
    assert o["validity"]["sign_marks"] == VB.SIGN_MARKS_NOTE
    return marks


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_massbin_four_corner_sum_by_hand(reg, ref, gravity, monkeypatch):
    """bins whose edges are trained levels (no interpolation between levels): vel_massbin's m40, m22, m04, c40, c22, c04 against a
    four-corner difference of N m made here from the threshold calls, a threshold pair inside its minimum separation counting as
    zero pairs"""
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
                         allow_unvalidated=True) for m in VB.FOURTH_MOMENTS}
    rq, wq = VB.shell_quadrature(np.asarray(thr["r_edges"], float), VB.QUAD_POINTS)
    q = 1.0 + VB.shell_average(np.asarray(xi_art.predict(th, r=rq.ravel())["xi_hh"], float), wq)[np.ix_(use, use)]
    n = 10.0 ** x_e
    N = n[:, None, None] * n[None, :, None] * q
    cube = lambda v: VB._pair_cube(np.asarray(v), thr["pair_i"], thr["pair_j"], lev.size, np.nan)[np.ix_(use, use)]  # noqa: E731
    inside = VB._pair_cube(thr["inside_r_min"], thr["pair_i"], thr["pair_j"], lev.size, False)[np.ix_(use, use)]
    N = np.where(inside, 0.0, N)
    names = ("m10", "m20", "m02", "m30", "m12", "m40", "m22", "m04")
    S = {k: np.where(inside, 0.0, N * np.nan_to_num(cube(thr[k]))) for k in names}
    d = lambda t: t[:-1, :-1] - t[1:, :-1] - t[:-1, 1:] + t[1:, 1:]  # noqa: E731
    with np.errstate(invalid="ignore", divide="ignore"):
        Nb = d(N)
        m10, m20, m02, m30, m12, m40, m22, m04 = (d(S[k]) / Nb for k in names)
        hand = {"m40": m40, "m22": m22, "m04": m04, "c40": m40 - 4 * m10 * m30 + 6 * m10 ** 2 * m20 - 3 * m10 ** 4,
                "c22": m22 - 2 * m10 * m12 + m10 ** 2 * m02, "c04": m04}
    iu = np.triu_indices(len(use) - 1)
    for m in VB.FOURTH_MOMENTS:
        a, b, big = out[m][m][iu], hand[m][iu], np.abs(hand["m" + m[1:]][iu])   # (c40 and c22 are small differences: tolerance on the raw moment)
        ok = np.isfinite(a) & np.isfinite(b) & (Nb[iu] > 0)
        assert ok.sum() > 400 and np.all(np.abs(a[ok] - b[ok]) <= 2e-7 * big[ok] + 1e-9 * np.max(big[ok])), m
        assert out[m]["zero_pair_corner"].any() and np.isfinite(out[m][m][out[m]["zero_pair_corner"] & (out[m]["N_bin"] > 0)]).all()
        assert out[m]["units"] == "(km/s)^4" and out[m]["validity"]["record"].endswith("fourth_grid59_release_20261128_v1/massbin/README.md")
        assert "vel59-raw-ratio-v3" in out[m]["validity"]["seed_treatment"]
        _check_sign_marks(out[m], MASSBIN_MARKED[m])
    c4, c2 = out["c40"], out["c22"]
    with np.errstate(invalid="ignore"):
        assert _same_to_rounding(c4["c40"], c4["m40"] - 4 * c4["m10"] * c4["m30"] + 6 * c4["m10"] ** 2 * (c4["c20"] + c4["m10"] ** 2) - 3 * c4["m10"] ** 4)
        assert _same(c4["m40"], out["m40"]["m40"])
        assert _same_to_rounding(c2["c22"], c2["m22"] - 2 * c2["m10"] * c2["m12"] + c2["m10"] ** 2 * c2["c02"]) and _same(c2["m22"], out["m22"]["m22"])
    assert _same(out["c04"]["c04"], out["m04"]["m04"])


def test_massbin_labels_registered(reg):
    from haloemu.properties import vel_massbin as VB
    for moment, cls in VB.PLUGIN_CLASSES_FOURTH.items():
        for g in GRAVITIES:
            entry = reg.entry(cls.name, g, Z)
            assert entry is not None and [d["property"] for d in entry["depends"]] == list(cls.depends_on)
    th = [0.3089, 0.6774, 0.9667, 0.827914]
    o = reg.predict("vel_massbin_m40", "LCDM", Z, th)
    v = o["m40"][np.isfinite(o["m40"])]
    assert o["moment"] == "m40" and o["m40"].shape[-1] == 59 and np.median(v) > 0
    # 0.1-dex bins are differences of noisy threshold sums: single cells do come out with a sign no set of pairs can have. Until
    # 2026-11-28 this test accepted up to 5 per cent of non-positive m40 without a mark; now EVERY such cell must be marked, in every
    # label, with its value left as it comes (review of 2026-11-28, (c)1)
    m40_bad = _check_sign_marks(o, MASSBIN_MARKED["m40"])["m40"]
    assert np.all(o["m40"][np.isfinite(o["m40"]) & ~m40_bad] > 0) and np.all(o["m40"][m40_bad] <= 0)
    assert np.all(o["status"][m40_bad] == 3)                                     # the few non-positive m40 lie below 2.12 Mpc/h
    seen = {}
    for m in ("m22", "m04", "c40", "c22", "c04"):
        for g in GRAVITIES:
            a = reg.predict(f"vel_massbin_{m}", g, Z, th if g == "LCDM" else th + [-5.0])
            for k, mark in _check_sign_marks(a, MASSBIN_MARKED[m]).items():
                seen[k] = seen.get(k, 0) + int(mark.sum())
                assert np.all(np.isfinite(a[k][mark]))                           # marked, not blanked
            if m == "c40":                                                       # the same m40, marked the same way, as vel_massbin_m40
                assert np.array_equal(a["m40_not_positive"], np.isfinite(a["m40"]) & ~(a["m40"] > 0))
                if g == "LCDM":
                    assert np.array_equal(a["m40"], o["m40"], equal_nan=True) and np.array_equal(a["m40_not_positive"], m40_bad)
                frac = a["c40_not_positive"].sum() / np.isfinite(a["c40"]).sum()
                assert 0.0 < frac < 0.15 and np.all(a["c40"][a["c40_not_positive"]] <= 0)      # (5-6 per cent at the reviewer's cosmologies)
            if m == "c04":
                assert np.array_equal(a["c04"], a["m04"], equal_nan=True)
    assert seen["c40"] > 0 and seen["c22"] > 0
