"""The pairwise-velocity moments of the density-threshold samples BETWEEN the trained redshifts (2026-12-21; ptbackbone's
``ptbb/velthr/zinterp.py``, copied as ``zvelthr_zinterp.py``, on the released emulators): the rule for the cells, the copy, the
comparison with ptbackbone's own answers (``reference_pt_velocity_zinterp.npz``), a trained redshift unchanged, an interpolated
result within its two neighbours and filled where both are, both continuations, the redshift range, the refusals, the 37-shell
labels that stay at z = 0.25, and the mass-bin labels, which answer between the redshifts since later that day (their own tests:
test_vel_massbin_redshift.py)."""
import hashlib
import json
import os
import re

import numpy as np
import pytest

from haloemu.registry import Registry

GRAVITIES = ("LCDM", "fRn1")
Z = {0.25: 0.25384, 0.50: 0.5053892936713436, 0.75: 0.7481906227055, 1.00: 0.9989605405189299}
ZN = [Z[k] for k in (0.25, 0.50, 0.75, 1.00)]
ABOUT_ZERO = ("m10", "m20", "m02", "m30", "m12", "m40", "m22", "m04")
FOURTH, SECOND, M10 = "vel_nbar_pt_m40_m22_m04", "vel_nbar_pt_msum_mdif", "vel_nbar_pt_m10"
THETA = {"LCDM": [0.31, 0.68, 0.965, 0.80], "fRn1": [0.31, 0.68, 0.965, 0.80, -5.5]}
EDGE = -5.542349153419
LG = [-3.1, EDGE, -6.4]                       # a dense trained sample, the trained edge, one sample sparser than the edge
TOL = 1e-10
HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture(scope="module")
def reg():
    return Registry()


@pytest.fixture(scope="module")
def ref():
    with np.load(os.path.join(HERE, "reference_pt_velocity_zinterp.npz")) as z:
        return {k: z[k] for k in z.files}


def _close(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    fa, fb = np.isfinite(a), np.isfinite(b)
    return a.shape == b.shape and bool(np.array_equal(fa, fb)) and bool(np.all(np.abs(a[fa] - b[fa]) <= TOL * np.abs(b[fa])))


def _neighbours(z):
    return (0.25, 0.50) if z < Z[0.50] else ((0.50, 0.75) if z < Z[0.75] else (0.75, 1.00))


def _trained(reg, label, gravity, key, theta, cont, lg=LG):
    """The dictionary of one trained redshift as the interpolation takes it: the z = 0.25 end on the rule."""
    if key == 0.25:
        return reg.predict(label, gravity, 0.25, theta, lg_nbar=lg, **({} if label == M10 else {"continuation": "rule"}))
    return reg.predict(label, gravity, Z[key], theta, lg_nbar=lg, continuation=cont)


# ---------------------------------------------------------------- the rule for the cells (ptbackbone's tests/test_zvel_interp.py)
def test_cells_at_a_node_and_between():
    from haloemu.properties.pt_backbone.zvelthr_zinterp import interpolate_cells
    y = np.array([[1.0, 5.0], [2.0, 4.0], [4.0, 3.5], [4.5, 1.0]])
    for k, z in enumerate(ZN):
        np.testing.assert_allclose(interpolate_cells(ZN, y, z), y[k], rtol=1e-12)
    for z in (0.3, 0.45, 0.6, 0.7, 0.8, 0.95):
        j = int(np.searchsorted(ZN, z))
        v = interpolate_cells(ZN, y, z)
        assert np.all(v >= np.minimum(y[j - 1], y[j])) and np.all(v <= np.maximum(y[j - 1], y[j]))     # never outside the two neighbours


def test_cells_empty_at_some_redshift():
    """A cell is filled if both neighbours have it; a redshift without it drops out of the curve (two left: a straight line in a)."""
    from haloemu.properties.pt_backbone.zvelthr_zinterp import interpolate_cells
    nan = np.nan
    y = np.array([[nan, 1.0, 1.0, nan], [2.0, nan, 2.0, 2.0], [3.0, 3.0, 3.0, nan], [4.5, 4.0, nan, 4.0]])
    assert np.isfinite(interpolate_cells(ZN, y, 0.6)).tolist() == [True, False, True, False]
    assert np.isfinite(interpolate_cells(ZN, y, 0.3)).tolist() == [False, False, True, False]
    assert np.isfinite(interpolate_cells(ZN, y, 0.9)).tolist() == [True, True, False, False]
    a = 1 / (1 + np.array(ZN))
    z = 0.9                                                       # cell 0: the redshifts 0.50, 0.75, 1.00 have it
    full = interpolate_cells(ZN[1:], y[1:, 0], z)
    assert abs(interpolate_cells(ZN, y, z)[0] - full) < 1e-12
    two = np.array([[nan], [nan], [3.0], [4.0]])                  # two redshifts only: the straight line in the scale factor
    w = (1 / (1 + z) - a[3]) / (a[2] - a[3])
    assert abs(interpolate_cells(ZN, two, z)[0] - (w * 3.0 + (1 - w) * 4.0)) < 1e-12


def test_order_of_the_nodes_does_not_matter():
    from haloemu.properties.pt_backbone.zvelthr_zinterp import interpolate_cells
    rng = np.random.default_rng(3)
    y = rng.normal(size=(4, 7))
    o = [2, 0, 3, 1]
    np.testing.assert_allclose(interpolate_cells(np.array(ZN)[o], y[o], 0.62), interpolate_cells(ZN, y, 0.62), rtol=1e-12)


def test_the_copy_is_ptbackbones():
    """the copy, with its marked import lines put back, is ptbackbone's file (the sha256 its header and the package record); it
    uses the interpolation function haloemu already had for xi, not another copy. Since the review of 2026-12-22 the header and
    the records give the sha256 and the base commit and say nothing about what is committed in ptbackbone (the first header said
    "not committed" two minutes after the file was committed); where ptbackbone is on this machine, the recorded sha256 is
    compared with its file as it is today, so a copy that has fallen behind its source fails here"""
    from haloemu.properties import pt_backbone as PB
    from haloemu.properties.pt_backbone import smallscale_zinterp as ZI
    from haloemu.properties.pt_backbone import velocity_redshift as VZ
    from haloemu.properties.pt_backbone import zvelthr_zinterp as ZVI
    assert ZVI.interpolate is ZI.interpolate and ZVI.REDSHIFTS is VZ.REDSHIFTS and ZVI.Z_TOL == VZ.Z_MATCH
    mark = "  # haloemu: relative import"
    end = "# ---- end of the header written for haloemu; below it the file is ptbackbone's but for the marked lines ----\n"
    whole = {"from .redshifts import REDSHIFTS": "from ptbb.config import REDSHIFTS"}
    module = {".smallscale_zinterp": "ptbb.smallscale.zinterp", ".zvelthr_predict": "ptbb.velthr.predict", ".zvelthr_zpredict": "ptbb.velthr.zpredict",
              ".zvelthr_msum_mdif": "vel_msum_mdif_predict", ".zvelthr_m3_levels": "vel_m3_levels", ".zvelthr_m4_levels": "vel_m4_levels"}
    (rel, sha), = PB.VELOCITY_ZINTERP_SOURCE_SHA256.items()
    text = open(os.path.join(os.path.dirname(PB.__file__), PB.VELOCITY_ZINTERP_SOURCE_MODULE[rel])).read()
    head, body = text.split(end)
    assert sha in head and rel in head and f"base commit {PB.VELOCITY_ZINTERP_PTBACKBONE_HEAD}" in head
    assert "not committed" not in head and "uncommitted" not in head and PB.VELOCITY_ZINTERP_FIRST_COPY_SHA256[rel] in head
    assert VZ.BETWEEN_SOURCE["sha256"] == sha and VZ.BETWEEN_SOURCE["ptbackbone_base_commit"] == PB.VELOCITY_ZINTERP_PTBACKBONE_HEAD == "38e754a"
    assert "committed_in_ptbackbone" not in VZ.BETWEEN_SOURCE and not any("not committed" in str(v) for v in VZ.BETWEEN_SOURCE.values())
    source = os.path.join(PB.VELOCITY_REDSHIFT_PTBACKBONE_ROOT, rel)
    if os.path.exists(source):                    # ptbackbone is on this machine: its file today is the one copied
        assert hashlib.sha256(open(source, "rb").read()).hexdigest() == sha, f"{source} has changed since haloemu's copy"
    lines = []
    for ln in body.split("\n"):
        if ln.endswith(mark):
            s = ln[: -len(mark)]
            ind, code = s[: len(s) - len(s.lstrip())], s.strip()
            if code in whole:
                code = whole[code]
            else:
                m = re.match(r"from (\S+) import (.+)$", code)
                code = f"from {module[m.group(1)]} import {m.group(2)}"
            ln = ind + code
        lines.append(ln)
    assert hashlib.sha256("\n".join(lines).encode()).hexdigest() == sha
    assert len(PB.VELOCITY_REDSHIFT_SOURCE_SHA256) == 10 and rel not in PB.VELOCITY_REDSHIFT_SOURCE_SHA256      # the record of stage 1, untouched


# ---------------------------------------------------------------- against ptbackbone
@pytest.mark.parametrize("gravity", GRAVITIES)
def test_reproduces_ptbackbone_between(reg, ref, gravity):
    """every moment about zero, m_sum, m_dif and c20 of ptbackbone's VelAtRedshift.predict_levels at one redshift in each interval,
    both continuations, samples sparser than the trained edge included (down to lg n = -7.378)"""
    th, lg = ref[f"{gravity}__theta"], ref[f"{gravity}__lg_nbar"].tolist()
    info = json.loads(str(ref["record"]))
    from haloemu.properties import pt_backbone as PB
    assert info["source"][gravity]["zinterp_sha256"] == PB.VELOCITY_ZINTERP_SOURCE_SHA256["ptbb/velthr/zinterp.py"]
    n, n_bad = 0, 0
    for cont in ("measured", "rule"):
        fs = {z: reg.predict(FOURTH, gravity, z, th, lg_nbar=lg, continuation=cont) for z in ref["zs"].tolist()}
        ss = {z: reg.predict(SECOND, gravity, z, th, lg_nbar=lg, continuation=cont) for z in ref["zs"].tolist()}
        for z in ref["zs"].tolist():
            pre = f"{gravity}__{cont}__z{z:.3f}__"
            f, s = fs[z], ss[z]
            assert f["redshift"] == z and f["from_redshifts"] == ZN and f["continuation"] == cont and "interpolated" in f["method"]
            assert np.array_equal(f["pair_i"], ref[pre + "pair_i"]) and np.array_equal(f["pair_j"], ref[pre + "pair_j"])
            for m in ABOUT_ZERO:
                assert _close(f[m], ref[pre + m]), (cont, z, m)
                n += 1
            for m in ("m10", "m20", "m02", "msum", "mdif"):
                assert _close(s[m], ref[pre + m]), (cont, z, m)
                n += 1
            # c20: empty where m20 - m10^2 is not positive, in ptbackbone too since 2026-12-22 (its mark is not in the stored
            # reference: it is made here from ptbackbone's m20 and m10, the same numbers)
            raw = ref[pre + "m20"] - ref[pre + "m10"] ** 2
            with np.errstate(invalid="ignore"):
                bad = np.isfinite(raw) & (raw <= 0)
            assert np.array_equal(np.isnan(ref[pre + "c20"]), bad | ~np.isfinite(raw)), (cont, z)
            assert _close(s["c20"], ref[pre + "c20"]) and np.array_equal(s["c20_not_positive"], bad)
            n_bad += int(bad.sum())
    assert n == 2 * 3 * 13 and n_bad > 0


# ---------------------------------------------------------------- at a trained redshift nothing changed
@pytest.mark.parametrize("gravity", GRAVITIES)
def test_trained_redshift_is_unchanged(reg, gravity):
    """within 0.002 of a trained redshift the answer is that redshift's own emulator, bit for bit, with its own dictionary; within
    0.002 of z = 0.2538 the label as released at z = 0.25 (with its own default)"""
    from haloemu.properties.pt_backbone import velocity_redshift as VZ
    th = THETA[gravity]
    for label, m in ((M10, "m10"), ("vel_nbar_pt_c20", "c20"), ("vel_nbar_pt_c40", "c40")):
        node, moment = VZ.SERVED[label]
        for key, dz in ((0.50, 0.0019), (0.75, -0.0015), (1.00, 0.0019)):
            art = reg.load(label, gravity, Z[key] + dz)
            assert isinstance(art, VZ.VelocityAtRedshift) and art.label == key and art.z_exact == Z[key] and art.use == (key,)
            assert art.node() is reg.load(node, gravity, key) and art.method == "the emulator of this redshift"
            o = art.predict(th, lg_nbar=LG)
            own = reg.load(node, gravity, key).predict(th, lg_nbar=LG, **({} if label == M10 else {"moment": moment, "label": label}))
            assert o["from_redshifts"] == [Z[key]] and o["redshift"] == Z[key] + dz and o["redshift_exact"] == Z[key]
            assert set(o) == set(own) | {"from_redshifts", "method"}
            for k, v in own.items():
                if isinstance(v, np.ndarray):
                    assert np.array_equal(o[k], v, equal_nan=(v.dtype.kind == "f")), (label, key, k)
        # z = 0.2557: 0.0007 beyond the registry's 0.005 around 0.25, within 0.002 of the data's z = 0.2538
        art = reg.load(label, gravity, 0.2557)
        assert isinstance(art, VZ.VelocityAtRedshift) and art.label == 0.25 and art.node() is reg.load(label, gravity, 0.25)
        a, b = art.predict(th, lg_nbar=LG), reg.predict(label, gravity, 0.25, th, lg_nbar=LG)
        assert a["from_redshifts"] == [Z[0.25]] and a["redshift"] == 0.2557 and np.array_equal(a[m], b[m], equal_nan=True)
        assert set(a) == set(b) | {"from_redshifts", "method"}
    assert not isinstance(reg.load(M10, gravity, 0.2549), VZ.VelocityAtRedshift)                      # the registry's own z = 0.25


# ---------------------------------------------------------------- between: within the neighbours, filled where both are
@pytest.mark.parametrize("gravity", GRAVITIES)
def test_between_stays_within_its_neighbours_and_is_filled_where_both_are(reg, gravity):
    th = THETA[gravity]
    for z, cont in ((0.62, "measured"), (0.30, "measured"), (0.88, "rule")):
        k_lo, k_hi = _neighbours(z)
        o = reg.predict(FOURTH, gravity, z, th, lg_nbar=LG, continuation=cont)
        lo, hi = (_trained(reg, FOURTH, gravity, k, th, cont) for k in (k_lo, k_hi))
        assert o["from_redshifts"] == ZN and o["validity"]["neighbours"] == [Z[k_lo], Z[k_hi]] and o["m40"].shape == (6, 59)
        for m in ABOUT_ZERO:
            a, b, v = np.asarray(lo[m], float), np.asarray(hi[m], float), o[m]
            fin = np.isfinite(v)
            assert np.array_equal(fin, np.isfinite(a) & np.isfinite(b)), (z, m)                       # filled where both neighbours are
            tol = 1e-9 * np.abs(a[fin])
            assert np.all(v[fin] >= np.minimum(a, b)[fin] - tol) and np.all(v[fin] <= np.maximum(a, b)[fin] + tol), (z, m)
            assert fin.sum() > 150 and np.abs(v[fin] / a[fin] - 1).max() > 1e-3                       # (and it is not one of them)
        assert o["validity"]["cells"]["n_filled_at_one_neighbour_only"] == int((np.isfinite(lo["m10"]) != np.isfinite(hi["m10"])).sum())
        # the forms built from the interpolated moments, with the formulas of the trained redshifts
        with np.errstate(invalid="ignore"):
            c20 = o["m20"] - o["m10"] ** 2
            assert np.array_equal(o["msum"], o["m20"] + o["m02"], equal_nan=True) and np.array_equal(o["mdif"], o["m20"] - o["m02"], equal_nan=True)
            assert np.array_equal(o["c20"], np.where(c20 > 0, c20, np.nan), equal_nan=True)
            assert np.array_equal(o["c20_not_positive"], np.isfinite(c20) & (c20 <= 0))
            assert np.array_equal(o["c02"], np.where(o["m02"] > 0, o["m02"], np.nan), equal_nan=True)
            assert np.array_equal(o["c30"], o["m30"] - 3.0 * o["m10"] * c20 - o["m10"] ** 3, equal_nan=True)
            assert np.array_equal(o["c12"], o["m12"] - o["m10"] * o["m02"], equal_nan=True)
            assert np.array_equal(o["c40"], o["m40"] - 4.0 * o["m10"] * o["m30"] + 6.0 * o["m10"] ** 2 * o["m20"] - 3.0 * o["m10"] ** 4, equal_nan=True)
            assert np.array_equal(o["c22"], o["m22"] - 2.0 * o["m10"] * o["m12"] + o["m10"] ** 2 * o["m02"], equal_nan=True)
        assert np.array_equal(o["c04"], o["m04"], equal_nan=True)
        assert np.all(o["m10"][np.isfinite(o["m10"]) & (o["r"] > 5)[None]] < 0)                        # infall
        # the marks: set where set at either neighbour; b1E within its neighbours
        assert np.array_equal(o["inside_r_min"], lo["inside_r_min"] | hi["inside_r_min"])
        for k in ("held", "clipped", "m10_held", "second_held", "third_held", "m40_continued_inward", "lower_no_value"):
            assert np.array_equal(o[k], lo[k] | hi[k]), (z, k)
        assert np.array_equal(o["second_measured_ratio_held"], hi["second_measured_ratio_held"] | (lo["second_measured_ratio_held"] if k_lo != 0.25 else False))
        # the mark of the review of 2026-12-22 follows the same rule (the z = 0.25 emulators do not return it)
        assert np.array_equal(o["second_c20_edge_not_positive"], hi["second_c20_edge_not_positive"] | (lo["second_c20_edge_not_positive"] if k_lo != 0.25 else False))
        assert np.all(o["b1E"] >= np.minimum(lo["b1E"], hi["b1E"]) - 1e-12) and np.all(o["b1E"] <= np.maximum(lo["b1E"], hi["b1E"]) + 1e-12)
        assert o["extrapolated"].tolist() == [False, False, True] and o["beyond_validated"].tolist() == [False, False, True]
        assert o["validity"]["n_cells"]["inside_r_min"] == int(o["inside_r_min"].sum())
    # the single-moment labels return the arrays of the label that holds them, as `cube` too; a selection of pairs
    for label, m in (("vel_nbar_pt_c22", "c22"), ("vel_nbar_pt_m30", "m30"), ("vel_nbar_pt_c02", "c02")):
        v = reg.predict(label, gravity, 0.88, th, lg_nbar=LG, continuation="rule")
        want = o[m] if m in o else reg.predict(SECOND, gravity, 0.88, th, lg_nbar=LG, continuation="rule")[m]
        assert v["moment"] == m and np.array_equal(v[m], want, equal_nan=True)
        assert np.array_equal(v["cube"][v["pair_i"], v["pair_j"]], v[m], equal_nan=True) and np.array_equal(v["cube"], v["cube"].transpose(1, 0, 2), equal_nan=True)
    p = reg.predict(M10, gravity, 0.88, th, lg_nbar=LG, continuation="rule", pairs=([2, 0], [0, 1]))
    full = reg.predict(M10, gravity, 0.88, th, lg_nbar=LG, continuation="rule")
    assert np.array_equal(p["m10"], full["m10"][[2, 1]], equal_nan=True) and np.array_equal(p["held"], full["held"][[2, 1]])
    assert np.array_equal(full["m10"], o["m10"], equal_nan=True)                                       # the same m10 under every label
    # the 28 trained samples (no lg_nbar): the 406 pairs. The minimum pair separation moves with redshift, so some cells are filled
    # at one neighbour only: they are empty in between
    t = reg.predict(M10, gravity, 0.30, th)
    assert t["m10"].shape == (406, 59) and t["cube"].shape == (28, 28, 59) and not t["extrapolated"].any() and t["lg_nbar"].size == 28
    a, b = reg.predict(M10, gravity, 0.25, th)["m10"], reg.predict(M10, gravity, Z[0.50], th)["m10"]
    one_only = np.isfinite(a) != np.isfinite(b)
    assert one_only.sum() > 0 and not np.isfinite(t["m10"][one_only]).any() and np.array_equal(np.isfinite(t["m10"]), np.isfinite(a) & np.isfinite(b))
    assert t["validity"]["cells"]["n_filled_at_one_neighbour_only"] == int(one_only.sum())


# ---------------------------------------------------------------- the two continuations
@pytest.mark.parametrize("gravity", GRAVITIES)
def test_both_continuations_between(reg, gravity):
    """a pair with a sample sparser than the trained edge: the two continuations differ in m10 and c20 (through m20), agree in the
    moments that are on the rule at every redshift, and agree for trained pairs; the z = 0.25 end is the rule under both names"""
    th = THETA[gravity]
    a = reg.predict(FOURTH, gravity, 0.62, th, lg_nbar=LG)                                             # the default: measured
    b = reg.predict(FOURTH, gravity, 0.62, th, lg_nbar=LG, continuation="rule")
    new = a["pair_extrapolated"]
    assert a["continuation"] == "measured" and b["continuation"] == "rule" and new.tolist() == [False, False, True, False, True, True]
    for m in ABOUT_ZERO:
        assert np.array_equal(a[m][~new], b[m][~new], equal_nan=True), m                               # trained pairs: no continuation
    for m in ("m10", "m20"):
        fin = np.isfinite(a[m][new]) & np.isfinite(b[m][new])
        assert fin.sum() > 100 and np.abs(a[m][new][fin] / b[m][new][fin] - 1).max() > 1e-3, m
    for m in ("m02", "m30", "m12", "m40", "m22", "m04"):
        assert np.array_equal(a[m], b[m], equal_nan=True), m                                           # on the rule under both names
    va, vb = a["validity"]["continuation"], b["validity"]["continuation"]
    assert va["at_each_trained_redshift"] == {"0.25": "rule", "0.50": "measured", "0.75": "measured", "1.00": "measured"}
    assert vb["at_each_trained_redshift"] == {k: "rule" for k in ("0.25", "0.50", "0.75", "1.00")}
    assert va["used"] and va["n_new_samples"] == 1 and not va["mixed"] and not vb["mixed"]
    # between 0.2538 and 0.5054 the default mixes the rule (below) with the measured ratio (above): just above the z = 0.25 end
    # the answer is the RULE of z = 0.25, not the label's own default there (the measured ratio for c20)
    z0 = 0.2560
    s = reg.predict(SECOND, gravity, z0, th, lg_nbar=LG)
    assert s["validity"]["continuation"]["mixed"] and s["from_redshifts"] == ZN
    rule, own = _trained(reg, SECOND, gravity, 0.25, th, "measured"), reg.predict(SECOND, gravity, 0.25, th, lg_nbar=LG)
    hi = _trained(reg, SECOND, gravity, 0.50, th, "measured")
    fin = np.isfinite(s["m20"]) & new[:, None]
    assert fin.sum() > 100
    assert np.all(np.abs(s["m20"] - rule["m20"])[fin] <= 0.05 * np.abs(hi["m20"] - rule["m20"])[fin] + 1e-9 * np.abs(rule["m20"][fin]))
    assert np.abs(own["m20"] / rule["m20"] - 1)[fin].max() > 1e-2                                      # (the default of z = 0.25 is elsewhere)
    with pytest.raises(ValueError, match="continuation must be one of"):
        reg.predict(M10, gravity, 0.62, th, lg_nbar=LG, continuation="table")


# ---------------------------------------------------------------- the range, the refusals, what stays at z = 0.25
def test_redshift_range(reg):
    from haloemu.properties.pt_backbone import velocity_redshift as VZ
    for z in (0.20, 0.2440, 1.0011, 1.05, float("nan")):
        for label in (M10, "vel_nbar_pt_c20", "vel_nbar_pt_m30", "vel_nbar_pt_c40", FOURTH):
            for g in GRAVITIES:
                with pytest.raises(VZ.RedshiftNotServed, match="is served from z = 0.25 to 1.0"):
                    reg.load(label, g, z)
    with pytest.raises(FileNotFoundError):
        reg.predict(M10, "LCDM", 1.05, THETA["LCDM"])
    with pytest.raises(ValueError):
        reg.predict(M10, "LCDM", 0.20, THETA["LCDM"])
    for z, key in ((0.2559, None), (0.30, None), (0.50, None), (Z[0.50] - 0.0021, None), (Z[0.50] + 0.0021, None), (0.62, None),
                   (Z[1.00] - 0.0021, None), (0.2557, 0.25), (Z[0.50] + 0.0019, 0.50), (0.75, 0.75), (1.00, 1.00), (1.0009, 1.00)):
        for label in VZ.SERVED:
            art = reg.load(label, "fRn1", z)
            assert isinstance(art, VZ.VelocityAtRedshift) and art.label == key and art.redshift == z, (z, label)
            assert art.from_redshifts == (ZN if key is None else [Z[key]]) and art.r.size == 59 and art.lg_nbar.size == 28
            assert (art.z_exact is None) == (key is None) and art.meta["from_labels"] == ([0.25, 0.50, 0.75, 1.00] if key is None else [key])
    art = reg.load(M10, "LCDM", 0.62)
    assert "tested" in art.meta and "not_tested" in art.meta and art.meta["record"].startswith("analysis/pt_velocity_redshift_interp_20261221_v1")
    assert np.all(art.theta_lo <= np.array(THETA["LCDM"])) and np.all(art.theta_hi >= np.array(THETA["LCDM"]))


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_refusals_between(reg, gravity):
    """what a trained redshift refuses is refused in between, with the same kind of sentence"""
    from haloemu.properties.pt_backbone import velocity_redshift as VZ
    z, th = 0.62, THETA[gravity]
    for label in (M10, "vel_nbar_pt_c20", "vel_nbar_pt_m30", "vel_nbar_pt_m40"):
        with pytest.raises(ValueError, match="sparsest sample the continuation"):
            reg.predict(label, gravity, z, th, lg_nbar=[-3.1, -7.5])                                   # sparser than lg n = -7.378
        with pytest.raises(ValueError, match="not one of the 28 trained levels"):
            reg.predict(label, gravity, z, th, lg_nbar=[-3.15])
        with pytest.raises(VZ.RangeError, match="extrapolate=False"):
            reg.predict(label, gravity, z, th, lg_nbar=[-3.1, -6.0], extrapolate=False)
        for kw in ({"tables": "runtime"}, {"far_line": False}, {"linear_pk": (np.ones(3), np.ones(3))}):
            with pytest.raises(ValueError, match="not served at this redshift"):
                reg.predict(label, gravity, z, th, **kw)
        with pytest.raises(NotImplementedError):
            reg.predict(label, gravity, z, th, return_var=True)
        with pytest.raises(TypeError):
            reg.predict(label, gravity, z, th, moment="m10")
        outside = list(th)
        outside[0] = 0.05
        with pytest.raises(VZ.RangeError):
            reg.predict(label, gravity, z, outside)
        with pytest.raises(NotImplementedError):
            reg.load(label, gravity, z).predict_cov(th)
        with pytest.raises(NotImplementedError, match="predict_from_tables is not served at z = 0.62 .between the trained redshifts"):
            reg.load(label, gravity, z).predict_from_tables(th, {})               # (review of 2026-12-22: it was an AttributeError)
    assert np.isfinite(reg.predict("vel_nbar_pt_m30", gravity, z, th, lg_nbar=[-3.1, -7.378])["m30"]).any()    # the sparsest sample served


def test_mass_bins_follow_and_kept_labels_still_refuse(reg):
    """Until later on 2026-12-21 the mass-bin labels were refused between the redshifts and this test asserted it. Since then they
    read the interpolated threshold labels (haloemu/tests/test_vel_massbin_redshift.py); the 37-shell labels still refuse."""
    from haloemu.properties import vel_massbin
    for z in (0.40, 0.62, 0.88):
        for label in ("vel_nbar_pt_m10_mixed37", "vel_nbar_pt_c20_mixed37", "vel_nbar_pt_c02_mixed37"):
            with pytest.raises(FileNotFoundError, match="kept at z = 0.25 only"):
                reg.predict(label, "LCDM", z, THETA["LCDM"])
    edges = [13.0, 13.4, 13.8]
    o = reg.predict("vel_massbin_c20", "LCDM", 0.62, THETA["LCDM"], edges=edges)
    assert o["redshift"] == 0.62 and o["from_redshifts"] == ZN and np.isfinite(o["c20"]).any() and "interpolated" in o["method"]
    assert o["validity"]["accuracy"] == vel_massbin.ACCURACY_REDSHIFT
    u = vel_massbin.predict_unregistered(reg, "LCDM", THETA["LCDM"], moment="c20", redshift=0.62, edges=edges)
    assert np.array_equal(u["c20"], o["c20"], equal_nan=True) and u["redshift"] == 0.62


# ---------------------------------------------------------------- the record, and calls in any order
def test_record_of_an_interpolated_result(reg):
    from haloemu.properties.pt_backbone import velocity_redshift as VZ
    o = reg.predict("vel_nbar_pt_c20", "LCDM", 0.40, THETA["LCDM"], lg_nbar=LG)
    v = o["validity"]
    assert o["redshift"] == 0.40 and o["from_redshifts"] == ZN and o["method"] == VZ.METHOD_BETWEEN and o["moment"] == "c20"
    assert v["redshift"] == 0.40 and v["from_redshifts"] == ZN and v["neighbours"] == [Z[0.25], Z[0.50]] and v["method"] == o["method"]
    for key in ("interpolation", "tolerances", "continuation", "marks", "tested", "not_tested", "known_limits", "per_trained_redshift",
                "not_served", "not_carried", "cells", "n_cells", "pairs", "source", "record"):
        assert key in v, key
    assert v["tested"] == VZ.BETWEEN_TESTED and v["not_tested"] == list(VZ.BETWEEN_NOT_TESTED) and len(v["not_tested"]) >= 4
    assert set(v["per_trained_redshift"]) == {"0.25", "0.50", "0.75", "1.00"} and v["per_trained_redshift"]["0.25"]["continuation"] == "rule"
    assert v["continuation"]["mixed"] and v["cells"]["n_filled"] == int(np.isfinite(o["m10"]).sum())
    for key in VZ.BETWEEN_NOT_CARRIED:                              # statements about one trained emulator are not carried
        assert key not in o, key
    assert o["units"] == "(km/s)^2" and o["kind"] == "bin averages" and o["gravity"] == "LCDM" and o["levels"].tolist()[:2] != [-1, -1]
    m = reg.predict("vel_nbar_pt_m10", "LCDM", 0.40, THETA["LCDM"], lg_nbar=LG)
    assert isinstance(m["alpha0"], float) and m["units"] == "km/s" and m["validity"]["kind"] == "pt_threshold_velocity"
    for text in (VZ.BETWEEN_INTERPOLATION, VZ.BETWEEN_CONTINUATION, " ".join(VZ.BETWEEN_KNOWN_LIMITS), " ".join(map(str, VZ.BETWEEN_TESTED.values()))):
        assert not re.search(r"artefact|artifact|ablation|provenance", text)


def test_changing_a_returned_array_or_record_changes_no_later_answer(reg):
    """Review of 2026-12-22 (finding B1): an interpolated answer handed back the arrays kept for the next request (the pairs of
    the trained redshifts' outputs, the 0.5054 entry's own list of samples when none was asked for) and the trained redshifts'
    validity records. A caller who changed one in place broke later interpolated calls (AssertionError) or shifted the sample
    densities of the 0.5054 entry. Now every array and record of an answer is the caller's own: after overwriting all of them,
    the same request, another redshift and the trained redshift give what they gave before."""
    th = [0.30, 0.72, 0.955, 0.86]
    entry = reg.load("vel_nbar_pt_m10_node", "LCDM", 0.50)
    lg_entry, pi_entry = entry.lg_nbar.copy(), entry.pair_i.copy()

    def spoil(o):
        """overwrite every array of an answer in place, and write into its records"""
        n = 0
        for k, v in o.items():
            if isinstance(v, np.ndarray) and v.flags.writeable and v.size:
                assert not np.shares_memory(v, entry.lg_nbar), k
                v[...] = True if v.dtype == bool else 7
                n += 1
        o["validity"]["per_trained_redshift"]["0.50"]["validity"]["SPOILED"] = 1
        o["validity"]["tested"]["SPOILED"] = 1
        o["validity"]["known_limits"].append("SPOILED")
        o["validity"]["source"]["sha256"] = "SPOILED"
        o["from_redshifts"].append(9.9)
        return n

    for label, m, kw in ((M10, "m10", {}), (SECOND, "m20", {"lg_nbar": LG}), (FOURTH, "c40", {"lg_nbar": LG, "continuation": "rule"})):
        a = reg.predict(label, "LCDM", 0.62, th, **kw)
        other = reg.predict(label, "LCDM", 0.66, th, **kw)
        keep = {k: np.array(v, copy=True) for k, v in a.items() if isinstance(v, np.ndarray)}
        keep_other = {k: np.array(v, copy=True) for k, v in other.items() if isinstance(v, np.ndarray)}
        assert spoil(a) >= 10 and spoil(other) >= 10
        assert np.array_equal(entry.lg_nbar, lg_entry) and np.array_equal(entry.pair_i, pi_entry)       # the entry is untouched
        for z, want in ((0.62, keep), (0.66, keep_other), (0.62, keep)):
            b = reg.predict(label, "LCDM", z, th, **kw)
            assert set(k for k, v in b.items() if isinstance(v, np.ndarray)) == set(want)
            for k, v in want.items():
                assert np.array_equal(b[k], v, equal_nan=(v.dtype.kind == "f")), (label, z, k)
            v = b["validity"]
            assert "SPOILED" not in v["per_trained_redshift"]["0.50"]["validity"] and "SPOILED" not in v["tested"]
            assert "SPOILED" not in v["known_limits"] and v["source"]["sha256"] != "SPOILED" and b["from_redshifts"] == ZN
        assert np.isfinite(keep[m]).sum() > 100
    t = reg.predict(M10, "LCDM", Z[0.50], th)                              # the trained redshift's own answer afterwards
    assert np.array_equal(t["lg_nbar"], lg_entry) and t["m10"].shape == (406, 59)
    from haloemu.properties.pt_backbone import velocity_redshift as VZ
    assert "SPOILED" not in VZ.BETWEEN_TESTED and VZ.BETWEEN_SOURCE["sha256"] != "SPOILED"


@pytest.mark.parametrize("gravity", GRAVITIES)
def test_calls_in_any_order_give_the_same_numbers(reg, gravity):
    """interpolated calls, calls at trained redshifts and at z = 0.25, other labels, samples, continuations and cosmologies in
    between: an answer does not depend on what was asked before (the interpolator of the last request is kept and reused)"""
    th, th2 = THETA[gravity], list(THETA[gravity])
    th2[3] = 0.78
    calls = [(M10, 0.62, th, {"lg_nbar": LG}), ("vel_nbar_pt_c20", 0.62, th, {"lg_nbar": LG}), (M10, 0.30, th, {"lg_nbar": LG}),
             (M10, 0.62, th2, {"lg_nbar": LG}), ("vel_nbar_pt_c20", 0.25, th, {"lg_nbar": LG}), (M10, Z[0.75], th, {"lg_nbar": LG}),
             (M10, 0.62, th, {"lg_nbar": LG, "continuation": "rule"}), ("vel_nbar_pt_m30", 0.62, th, {"lg_nbar": LG}),
             (M10, 0.62, th, {"lg_nbar": [-3.1, EDGE]}), ("vel_nbar_pt_c20", 0.88, th, {"lg_nbar": LG})]
    key = {"vel_nbar_pt_m10": "m10", "vel_nbar_pt_c20": "c20", "vel_nbar_pt_m30": "m30"}
    first = [reg.predict(label, gravity, z, t, **kw)[key[label]].copy() for label, z, t, kw in calls]
    for i in (3, 0, 6, 1, 9, 2, 8, 7, 5, 4, 0, 1):
        label, z, t, kw = calls[i]
        assert np.array_equal(reg.predict(label, gravity, z, t, **kw)[key[label]], first[i], equal_nan=True), i
    assert not np.array_equal(first[0], first[3], equal_nan=True) and not np.array_equal(first[0], first[6], equal_nan=True)
    assert not np.array_equal(first[0], first[2], equal_nan=True)
