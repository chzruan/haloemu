"""The measured continuation of xi beyond the trained edge at every redshift from 0.25 to 1.00 (2026-12-20;
:mod:`haloemu.properties.pt_backbone.continuation_measured` with the tables ``continuation_table_z_v1`` of the trained
redshifts 0.5054, 0.7482, 0.9990, served by :mod:`haloemu.properties.pt_backbone.threshold_redshift`).

What is checked: the tables and the ratio made from them; z = 0.25 as before (the default and the earlier rule); the earlier
rule (``continuation="rule"``) as before at every redshift; at a trained redshift the default is that redshift's emulator for
the pair with the continued samples replaced by the trained edge, times the ratio written out here from the table; between
trained redshifts it is those values interpolated in the scale factor; without a continued sample the two rules agree; no
step larger than xi's own growth where one emulator hands over to the interpolation; the refusals; the mass bins follow.

The numbers "as before" are in ``reference_continuation_measured_redshift.npz`` beside this file (14 KB), written with the
code as it was BEFORE the change (commit c92ad32d): ``xi_hh_nbar_pt`` of five samples (the densest, a trained one, the trained
edge, two beyond it) at four separations and of five trained pairs on five shells, at seven redshifts, LCDM and fRn1. On the
machine that wrote it every number comes back identical; the comparison allows 1e-12 for another machine's arithmetic.

Light (about five minutes on a busy login node with two threads, 2 GB; the default theory tables). The run-time tables
(CAMB, velocileptors at another redshift; about a minute) run only with HALOEMU_PT_RUNTIME_TEST=1.
"""
import hashlib
import os

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from haloemu.properties.pt_backbone import continuation_measured as CM
from haloemu.properties.pt_backbone import continuation_table_v1 as T25
from haloemu.properties.pt_backbone import continuation_table_z_v1 as TZ1
from haloemu.registry import Registry

GRAVITIES = ("LCDM", "fRn1")
LABELS = (0.50, 0.75, 1.00)
Z_EXACT = {0.25: 0.25384, 0.50: 0.5053892936713436, 0.75: 0.7481906227055, 1.00: 0.9989605405189299}
HELD = {0.25: 2.369677064, 0.50: 2.111976907, 0.75: 1.882301399, 1.00: 1.882301399}       # inside: the ratio of that shell
TABLE_SHA256 = "b4d813e4d2198d21f9973bd647ec9239981b4ed7d77ea111ea783f002184ff25"         # the generated table, as received
REFERENCE = os.path.join(os.path.dirname(__file__), "reference_continuation_measured_redshift.npz")
EDGE, NEW = 2, (3, 4)                    # of the five samples of the reference: the trained edge, the two beyond it
RTOL = 1e-12
NODES = [(g, k) for g in GRAVITIES for k in LABELS]


def _close(a, b, rtol=RTOL):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a, b, rtol=rtol, atol=0, equal_nan=True)


def _table(label):
    """c1, c2, e [59] and the held separation of a redshift label, read from the table modules themselves."""
    if label == 0.25:
        return T25.COEFFICIENTS["xi"], float(T25.R_FIRST_FULL)
    t = TZ1.TABLES[f"{label:.2f}"]
    return t, float(t["r_first_full"])


def _ln_ratio(label, lgn, partner, r):
    """ln of the ratio for ONE sample of lg n = ``lgn`` with ONE partner, written out from the table (not from the module)."""
    table, held = _table(label)
    lr = np.log(np.maximum(np.asarray(r, float), held))
    c1, c2, e = (np.interp(lr, np.log(np.asarray(T25.R, float)), np.asarray(table[q], float)) for q in ("c1", "c2", "e"))
    delta = T25.LGN_EDGE - lgn if lgn < T25.LGN_EDGE - 3e-3 else 0.0
    x = min(max(partner, T25.LGN_EDGE), T25.LGN_DENSEST)
    return (c1 + e * (x - T25.X0)) * delta + c2 * delta**2


def _pair_ratio(label, lgn_a, lgn_b, r):
    """The factor on the curve of the pair with every continued sample replaced by the edge: one ratio per continued member."""
    return np.exp(_ln_ratio(label, lgn_a, lgn_b, r) + _ln_ratio(label, lgn_b, lgn_a, r))


def _rows(d):
    return {(int(a), int(b)): k for k, (a, b) in enumerate(zip(d["pair_i"], d["pair_j"]))}


def _unchanged_entries(a, b):
    """The entries that the choice of the continuation must not touch."""
    for k in ("b1E", "alpha0", "extrapolated", "lg_nbar", "pair_i", "pair_j", "ok", "clipped_level_lg_nbar", "levels", "r"):
        assert np.array_equal(np.asarray(a[k]), np.asarray(b[k]), equal_nan=np.asarray(a[k]).dtype.kind == "f"), k
    assert a["pair_keys"] == b["pair_keys"]
    for k in ("b1E_err_frac", "alpha0_err", "lg_mass_cut"):
        assert (k in a) == (k in b)
        if k in a:
            assert np.array_equal(np.asarray(a[k], float), np.asarray(b[k], float), equal_nan=True), k


@pytest.fixture(scope="module")
def reg():
    registry = Registry()
    if any(registry.entry("xi_hh_nbar_pt_node", g, k) is None for g, k in NODES) or registry.entry("xi_hh_nbar_pt", "LCDM", 0.25) is None:
        pytest.skip("the emulators of the redshifts 0.50, 0.75, 1.00 are not released in this checkout")
    return registry


@pytest.fixture(scope="module")
def ref():
    with np.load(REFERENCE) as a:
        out = {k: a[k] for k in a.files}
    out["theta"] = {"LCDM": out["theta_LCDM"], "fRn1": out["theta_fRn1"]}
    out["lgn"] = [float(np.log10(c / 1024.0**3)) for c in out["counts"]]
    out["rp"] = [float(x) for x in out["r_points"]]
    return out


# ------------------------------------------------------------------ the tables and the ratio
def test_tables():
    path = os.path.join(os.path.dirname(CM.__file__), "continuation_table_z_v1.py")
    assert hashlib.sha256(open(path, "rb").read()).hexdigest() == TABLE_SHA256              # the generated file, not edited
    assert list(TZ1.R) == list(T25.R) and sorted(TZ1.TABLES) == ["0.50", "0.75", "1.00"]
    assert CM.REDSHIFT_LABELS == (0.25, 0.50, 0.75, 1.00) and CM.redshift_label(None) == 0.25 and CM.redshift_label("0.50") == 0.5
    for k in LABELS:
        t = TZ1.TABLES[f"{k:.2f}"]
        assert abs(t["z"] - Z_EXACT[k]) < 1e-4 and t["r_first_full"] == HELD[k] and HELD[k] in T25.R
        assert all(len(t[q]) == len(T25.R) and np.all(np.isfinite(t[q])) for q in ("c1", "c2", "e"))
        assert CM.quantities(k) == ("xi",) and CM.r_held_below(k) == HELD[k] < CM.R_TESTED_FROM
    assert CM.quantities() == CM.quantities(0.25) == ("xi", "c20") and CM.r_held_below() == CM.R_HELD_BELOW == HELD[0.25]
    lgn = [float(np.log10(c / 1024.0**3)) for c in (1337498, 141035, 3080, 638, 45)]
    r = np.array([0.3, 0.55, 1.0, 1.9, 2.0, 2.2, 2.5, 4.0, 9.0, 30.0, 90.0, 150.0, 200.0, 300.0])
    # z = 0.25: with and without the keyword the same numbers, bit for bit
    for q in ("xi", "c20"):
        a = CM.pair_ln_ratio(q, [lgn[4], lgn[3], lgn[3]], [lgn[0], lgn[EDGE], lgn[4]], r)
        assert np.array_equal(a, CM.pair_ln_ratio(q, [lgn[4], lgn[3], lgn[3]], [lgn[0], lgn[EDGE], lgn[4]], r, redshift=0.25))
        assert np.array_equal(a, CM.pair_ln_ratio(q, [lgn[4], lgn[3], lgn[3]], [lgn[0], lgn[EDGE], lgn[4]], r, None))
    for k in (0.25,) + LABELS:
        for a in NEW:                                                                # one continued sample with every kind of partner
            for b in range(5):
                got = CM.ln_ratio("xi", [lgn[a]], [lgn[b]], r, redshift=k)[0]
                assert np.allclose(got, _ln_ratio(k, lgn[a], lgn[b], r), rtol=1e-12, atol=1e-14), (k, a, b)
        both = CM.pair_ln_ratio("xi", [lgn[3]], [lgn[4]], r, redshift=k)[0]          # two continued samples: the product of two ratios
        assert np.allclose(both, _ln_ratio(k, lgn[3], lgn[EDGE], r) + _ln_ratio(k, lgn[4], lgn[EDGE], r), rtol=1e-12, atol=1e-14)
        assert np.all(CM.ln_ratio("xi", [lgn[0], lgn[EDGE], CM.LGN_EDGE - 1e-3], [lgn[0]] * 3, r, redshift=k) == 0.0)      # trained samples; the snap at the edge
        assert np.array_equal(CM.ln_ratio("xi", [lgn[4]], [lgn[3]], r, redshift=k), CM.ln_ratio("xi", [lgn[4]], [lgn[EDGE]], r, redshift=k))   # a continued partner: the edge
        assert np.array_equal(CM.ln_ratio("xi", [lgn[4]], [-2.0], r, redshift=k), CM.ln_ratio("xi", [lgn[4]], [CM.LGN_DENSEST], r, redshift=k))  # a denser partner: the densest of the fit
        held = CM.ln_ratio("xi", [lgn[4], lgn[3]], [lgn[0], lgn[EDGE]], np.array([0.3, 0.55, 1.0, 1.5, HELD[k]]), redshift=k)
        assert np.all(held == held[:, -1:])                                          # inside the first full shell: that shell's ratio
        far = CM.ln_ratio("xi", [lgn[4]], [lgn[0]], np.array([float(T25.R[-1]), 200.0, 300.0]), redshift=k)
        assert np.all(far == far[:, :1])                                             # beyond the outermost shell: that shell's ratio
        every = CM.pair_ln_ratio("xi", [lgn[4]] * 3, [lgn[0], lgn[EDGE], lgn[4]], np.geomspace(0.1, 300.0, 200), redshift=k)
        assert np.all(np.isfinite(every)) and np.all(np.abs(every) < np.log(40.0)), k        # no factor without a bound
        lr = CM.ln_ratio("xi", [lgn[4]], [lgn[0]], np.array([5.0, 10.0, 20.0, 40.0]), redshift=k)
        assert np.all(lr > 0.0)                                                      # beyond the haloes: sparser means more clustered
    # the tables of the redshifts differ (each trained redshift has its own)
    assert not np.allclose(CM.ln_ratio("xi", [lgn[4]], [lgn[0]], r, redshift=0.75), CM.ln_ratio("xi", [lgn[4]], [lgn[0]], r), rtol=1e-3)
    # only xi at the other redshifts; a true redshift between trained ones has no table; unknown names
    for k in LABELS:
        with pytest.raises(KeyError, match="c20.*only"):
            CM.ln_ratio("c20", [lgn[4]], [lgn[0]], r, redshift=k)
        with pytest.raises(KeyError):
            CM.pair_ln_ratio("m10", [lgn[4]], [lgn[0]], r, redshift=k)
    for bad in (0.6, 0.5054, 1.5, "half"):
        with pytest.raises(ValueError, match="redshift labels"):
            CM.ln_ratio("xi", [lgn[4]], [lgn[0]], r, redshift=bad)
    with pytest.raises(ValueError):
        CM.check("other")
    assert CM.check(None) == "measured" and CM.validity() is CM.VALIDITY and CM.validity(0.25) is CM.VALIDITY
    for k in LABELS:
        v = CM.validity(k)
        assert v["ratio_held_inside_Mpc_h"] == HELD[k] and v["redshift_label"] == k and "fiducial cosmologies only" in v["tested"]
        assert "two continued samples" in v["not_tested_or_not_good"] and "xi" in v["applies_to"] and "z_sparse_fit.py" in v["record"]
    vb = CM.validity_between((0.25, 0.50, 0.75, 1.00))
    assert vb["ratio_held_inside_Mpc_h"] == {"0.25": HELD[0.25], "0.5": HELD[0.50], "0.75": HELD[0.75], "1.0": HELD[1.00]}
    assert vb["at_z_0.25"] == CM.VALIDITY and "0.604" in vb["between_redshifts"] and "at_z_0.25" not in CM.validity_between((0.50, 0.75))


# ------------------------------------------------------------------ as before: z = 0.25, and the earlier rule everywhere
@pytest.mark.parametrize("gravity", GRAVITIES)
def test_numbers_served_before_are_unchanged(reg, ref, gravity):
    g, th, lgn, rp = GRAVITIES.index(gravity), ref["theta"][gravity], ref["lgn"], ref["rp"]
    pairs, shells = list(zip(ref["grid_pair_i"].tolist(), ref["grid_pair_j"].tolist())), ref["grid_shells"]
    for n, z in enumerate(ref["z"].tolist()):
        if n:                                                                        # a default call first: it leaves nothing behind
            reg.predict("xi_hh_nbar_pt", gravity, z, th, lg_nbar=lgn, r=rp)
        o = reg.predict("xi_hh_nbar_pt", gravity, z, th, lg_nbar=lgn, r=rp, continuation="rule")
        assert o["continuation"] == "rule" and o["validity"]["continuation"] == {"name": "rule"}
        assert _close(o["xi"], ref["rule_points"][g, n]), (gravity, z)               # the earlier rule, with continued samples
        w = reg.predict("xi_hh_nbar_pt", gravity, z, th, continuation="rule")        # the 406 trained pairs on the 40 shells
        row = _rows(w)
        assert _close(w["xi"][[row[p] for p in pairs]][:, shells], ref["grid_rule"][g, n]), (gravity, z)
        d = reg.predict("xi_hh_nbar_pt", gravity, z, th)                             # no continued sample: the default is the same
        assert np.array_equal(d["xi"], w["xi"], equal_nan=True) and d["continuation"] == "measured" and d["validity"]["continuation"] == {"name": "measured"}
    d = reg.predict("xi_hh_nbar_pt", gravity, 0.25, th, lg_nbar=lgn, r=rp)           # z = 0.25: the default with continued samples
    assert d["continuation"] == "measured" and _close(d["xi"], ref["default_points_z025"][g])
    assert not _close(ref["default_points_z025"][g], ref["rule_points"][g, 0], rtol=1e-3)
    assert d["validity"]["continuation"]["ratio_held_inside_Mpc_h"] == HELD[0.25] and "124 training cosmologies" in d["validity"]["continuation"]["tested"]


# ------------------------------------------------------------------ a trained redshift: its own table
@pytest.mark.parametrize("gravity,key", NODES)
def test_measured_at_a_trained_redshift(reg, ref, gravity, key):
    th, lgn, z = ref["theta"][gravity], ref["lgn"], Z_EXACT[key]
    base = reg.predict("xi_hh_nbar_pt", gravity, z, th)                              # the trained pairs: the edge is sample 27
    brow, sample = _rows(base), {0: 0, 1: int(np.argmin(np.abs(base["lg_nbar"] - lgn[1]))), EDGE: 27}
    assert abs(base["lg_nbar"][27] - lgn[EDGE]) < 3e-3 and abs(base["lg_nbar"][0] - lgn[0]) < 3e-3
    for kw in ({}, {"r": [0.7, 1.5, 2.0, 2.5, 4.0, 9.0, 30.0, 90.0]}):               # the 40 shells; point values
        if kw:
            base = reg.predict("xi_hh_nbar_pt", gravity, z, th, **kw)
        old, new, default = (reg.predict("xi_hh_nbar_pt", gravity, z, th, lg_nbar=lgn, continuation=c, **kw) for c in ("rule", "measured", None))
        r, row = np.asarray(new["r"], float), _rows(new)
        assert new["continuation"] == default["continuation"] == "measured" and old["continuation"] == "rule"
        assert np.array_equal(new["xi"], default["xi"], equal_nan=True) and default["validity"]["continuation"] == new["validity"]["continuation"]
        _unchanged_entries(new, old)
        for a in range(EDGE + 1):                                                    # trained pairs: nothing is continued
            for b in range(a, EDGE + 1):
                assert np.array_equal(new["xi"][row[(a, b)]], old["xi"][row[(a, b)]], equal_nan=True)
                assert np.array_equal(new["xi"][row[(a, b)]], base["xi"][brow[(sample[a], sample[b])]], equal_nan=True)
        for a in NEW:                                                                # one continued sample with a trained partner
            for b in range(EDGE + 1):
                want = np.maximum(-1.0, base["xi"][brow[(sample[b], 27)]] * _pair_ratio(key, lgn[a], lgn[b], r))
                assert _close(new["xi"][row[(b, a)]], want), (a, b)
        want = np.maximum(-1.0, base["xi"][brow[(27, 27)]] * _pair_ratio(key, lgn[3], lgn[4], r))      # two: the edge with itself
        assert _close(new["xi"][row[(3, 4)]], want)
        assert np.array_equal(new["xi_hh"][0, 4], new["xi"][row[(0, 4)]], equal_nan=True) and np.all(new["xi"][np.isfinite(new["xi"])] >= -1.0)
        near = (r > 3.0) & (r < 40.0)
        assert np.all(new["xi"][row[(0, 4)]][near] < old["xi"][row[(0, 4)]][near])   # the earlier rule is too strongly clustered
    v = new["validity"]
    assert v["continuation"]["name"] == "measured" and v["continuation"]["ratio_held_inside_Mpc_h"] == HELD[key]
    assert v["continuation"]["redshift_label"] == key and "F5" in v["continuation"]["tested"] and "replaced_for_xi" in v["extrapolation"]
    assert old["validity"]["continuation"] == {"name": "rule"} and "replaced_for_xi" not in old["validity"]["extrapolation"]
    assert any("continuation='measured'" in s for s in v["known_limits"])
    # the entry of the trained redshift addressed by its label, and selected pairs
    n = reg.predict("xi_hh_nbar_pt_node", gravity, key, th, lg_nbar=lgn, **kw)
    assert np.array_equal(n["xi"], new["xi"], equal_nan=True) and n["continuation"] == "measured"
    sel = ([0, EDGE, 3], [4, 4, 4])
    part = reg.predict("xi_hh_nbar_pt", gravity, z, th, lg_nbar=lgn, pairs=sel, **kw)
    for k, p in enumerate(zip(*sel)):
        assert np.array_equal(part["xi"][k], new["xi"][row[p]], equal_nan=True)
    again = reg.predict("xi_hh_nbar_pt", gravity, z, th, lg_nbar=lgn, continuation="rule", **kw)      # after "measured" calls
    assert np.array_equal(again["xi"], old["xi"], equal_nan=True)


# ------------------------------------------------------------------ between trained redshifts
@pytest.mark.parametrize("gravity,z", [("LCDM", 0.33), ("LCDM", 0.60), ("LCDM", 0.88), ("fRn1", 0.60)])
def test_measured_between_trained_redshifts(reg, ref, gravity, z):
    th, lgn, rp = ref["theta"][gravity], ref["lgn"], [1.5, 2.0, 2.2, 4.0, 9.0, 30.0, 90.0]
    old, new, default = (reg.predict("xi_hh_nbar_pt", gravity, z, th, lg_nbar=lgn, r=rp, continuation=c) for c in ("rule", "measured", None))
    assert new["continuation"] == default["continuation"] == "measured" and old["continuation"] == "rule"
    assert np.array_equal(new["xi"], default["xi"], equal_nan=True) and "interpolated in the scale factor" in new["method"]
    _unchanged_entries(new, old)
    row = _rows(new)
    trained = [row[(a, b)] for a in range(EDGE + 1) for b in range(a, EDGE + 1)]
    cont = [k for k in range(new["xi"].shape[0]) if k not in trained]
    assert np.array_equal(new["xi"][trained], old["xi"][trained], equal_nan=True) and not _close(new["xi"][cont], old["xi"][cont], rtol=1e-3)
    # every trained redshift with its own measured continuation, then the monotone cubic in the scale factor (written out here)
    keys = (0.25,) + LABELS
    at = [reg.predict("xi_hh_nbar_pt", gravity, Z_EXACT[k], th, lg_nbar=lgn, r=rp, continuation="measured")["xi"] for k in keys]
    a = 1.0 / (1.0 + np.array([Z_EXACT[k] for k in keys]))
    o = np.argsort(a)
    want = PchipInterpolator(a[o], np.asarray(at)[o], axis=0)(1.0 / (1.0 + z))
    want = np.where(np.all([x <= -1.0 + 1e-6 for x in at], axis=0), -1.0, want)
    assert _close(new["xi"], want)
    lo, hi = max(k for k in keys if Z_EXACT[k] < z), min(k for k in keys if Z_EXACT[k] > z)       # within the two neighbours' values
    xa, xb = at[keys.index(lo)], at[keys.index(hi)]
    has = np.isfinite(new["xi"]) & np.isfinite(xa) & np.isfinite(xb)
    tol = 1e-12 * np.maximum(1.0, np.abs(new["xi"][has]))
    assert np.all(new["xi"][has] >= np.minimum(xa, xb)[has] - tol) and np.all(new["xi"][has] <= np.maximum(xa, xb)[has] + tol)
    v = new["validity"]
    assert v["continuation"]["name"] == "measured" and set(v["continuation"]["ratio_held_inside_Mpc_h"]) == {"0.25", "0.5", "0.75", "1.0"}
    assert v["continuation"]["at_z_0.25"]["ratio_held_inside_Mpc_h"] == HELD[0.25] and "0.883" in v["continuation"]["between_redshifts"]
    assert "replaced_for_xi" in v["extrapolation"] and "replaced_for_xi" not in old["validity"]["extrapolation"]
    assert old["validity"]["continuation"] == {"name": "rule"}
    # no sample beyond the trained edge: the two rules give the same numbers
    a3, b3 = (reg.predict("xi_hh_nbar_pt", gravity, z, th, lg_nbar=lgn[:EDGE + 1], r=rp, continuation=c) for c in ("measured", "rule"))
    assert np.array_equal(a3["xi"], b3["xi"], equal_nan=True) and a3["validity"]["continuation"] == {"name": "measured"}
    assert a3["validity"]["extrapolation"] == b3["validity"]["extrapolation"]
    sel = ([0, EDGE, 3], [4, 4, 4])
    part = reg.predict("xi_hh_nbar_pt", gravity, z, th, lg_nbar=lgn, r=rp, pairs=sel)
    for k, p in enumerate(zip(*sel)):
        assert np.array_equal(part["xi"][k], new["xi"][row[p]], equal_nan=True)


# ------------------------------------------------------------------ where one emulator hands over to the interpolation
@pytest.mark.parametrize("gravity", GRAVITIES)
def test_no_step_beyond_the_growth_of_xi(reg, ref, gravity):
    """Measured on 2026-12-20 (these two cosmologies, at 4, 9, 30 and 90 Mpc/h), the largest step in per cent of xi. Across
    z = 0.255 there is none: the z = 0.25 emulator answers on both sides, up to 0.2558. Where the interpolation takes over
    (0.2558): trained pairs 0.12, one continued sample 0.18 (0.34 with the trained edge as partner), two continued samples
    0.64; with the earlier rule 0.17 at most. Across the windows of 0.002 around the trained redshifts 0.5054, 0.7482, 0.9990:
    trained pairs 0.13, one continued sample 0.18, two 0.24 (the earlier rule 0.18). Until the change a continued sample jumped
    at z = 0.255, by 8.5-9.2 per cent (the 638 most massive haloes with the densest sample) and 24-30 per cent (the 45 most
    massive) at 4-9 Mpc/h."""
    th, lgn, rp = ref["theta"][gravity], ref["lgn"], [4.0, 9.0, 30.0, 90.0]

    def xi(z, c=None):
        o = reg.predict("xi_hh_nbar_pt", gravity, z, th, lg_nbar=lgn, r=rp, continuation=c)
        return o, _rows(o)

    def step(a, b, pairs):
        return max(float(np.max(np.abs(b[0]["xi"][b[1][p]] / a[0]["xi"][a[1][p]] - 1.0))) for p in pairs)

    one, two = [(0, 3), (0, 4), (1, 3), (1, 4), (EDGE, 3), (EDGE, 4)], [(3, 4), (3, 3), (4, 4)]
    trained = [(0, 0), (0, EDGE), (1, EDGE), (EDGE, EDGE)]
    below, above = xi(0.2549), xi(0.2551)                                            # either side of the registry's tolerance of 0.25
    assert np.array_equal(below[0]["xi"], above[0]["xi"], equal_nan=True) and above[0]["continuation"] == "measured"
    assert above[0]["from_redshifts"] == [Z_EXACT[0.25]] and np.array_equal(above[0]["xi"], xi(0.2557)[0]["xi"], equal_nan=True)
    was = xi(0.2551, "rule")                                                         # what was served above 0.255 until the change
    assert step(below, was, [(0, 3)]) > 0.04 and step(below, was, [(0, 4)]) > 0.15
    windows = [(0.2557, 0.2559)] + [(Z_EXACT[k] + s * 0.0019, Z_EXACT[k] + s * 0.0021) for k in LABELS for s in (-1, 1) if not (k == 1.00 and s == 1)]
    for inside, outside in windows:
        a, b = xi(inside), xi(outside)
        assert len(a[0]["from_redshifts"]) == 1 and len(b[0]["from_redshifts"]) == 4
        assert step(a, b, trained) < 3e-3 and step(a, b, one) < 6e-3 and step(a, b, two) < 1.2e-2, (inside, outside)


# ------------------------------------------------------------------ refusals
def test_refusals(reg, ref):
    from haloemu.properties.pt_backbone import threshold_redshift as TZ
    th, lgn = ref["theta"]["LCDM"], ref["lgn"]
    for z in (0.25, 0.2551, 0.60, Z_EXACT[0.75]):                                    # an unknown name, with and without a continued sample
        for kw in ({"lg_nbar": lgn}, {}):
            with pytest.raises(ValueError, match="continuation must be one of"):
                reg.predict("xi_hh_nbar_pt", "LCDM", z, th, continuation="other", **kw)
    with pytest.raises(ValueError, match="continuation must be one of"):
        reg.predict("xi_hh_nbar_pt_node", "LCDM", 0.75, th, continuation="linear")
    for z in (0.1, 0.24, 1.01, 1.5):                                                 # outside 0.25-1.00: refused as before, whatever the rule
        for c in (None, "measured", "rule"):
            with pytest.raises(TZ.RedshiftNotServed, match="served from z = 0.25 to 1.0"):
                reg.predict("xi_hh_nbar_pt", "LCDM", z, th, lg_nbar=lgn, continuation=c)
    for z in (0.60, Z_EXACT[0.75]):
        with pytest.raises(TZ.RangeError, match="extrapolate"):                      # the switch that refuses continued samples still does
            reg.predict("xi_hh_nbar_pt", "LCDM", z, th, lg_nbar=lgn, extrapolate=False)
        with pytest.raises(ValueError, match="below the sparsest density served"):
            reg.predict("xi_hh_nbar_pt", "LCDM", z, th, lg_nbar=[-7.6])
    # (the threshold velocity labels answer from 0.25 to 1.00 since 2026-12-21: test_pt_velocity_zinterp.py; outside they raise)
    assert len(reg.load("vel_nbar_pt_c20", "LCDM", 0.6).from_redshifts) == 4
    with pytest.raises(FileNotFoundError):
        reg.predict("vel_nbar_pt_c20", "LCDM", 1.5, th)


# ------------------------------------------------------------------ ready-made tables
def test_given_tables(reg, ref):
    """``predict_from_tables`` at a trained redshift and between two: the same continuation as the default path. With the
    emulated tables given, the only difference from the default is the bias anchor's linear P(k) (CAMB), which the test
    replaces by the same one (as test_pt_backbone_redshift does)."""
    from haloemu.properties.pt_backbone import smallscale_model as M
    from haloemu.properties.pt_backbone import tabemu_api as API
    from haloemu.properties.pt_backbone import tabemu_zlcdm as ZL
    from haloemu.properties.pt_backbone import threshold as TH
    th, lgn, rp = np.asarray(ref["theta"]["LCDM"], float), ref["lgn"], [1.5, 4.0, 9.0, 30.0]
    TH.clear_threshold_cache()
    try:
        for z in (Z_EXACT[0.75], 0.60):
            obj = reg.load("xi_hh_nbar_pt", "LCDM", z)
            fast = {c: obj.predict(th, lg_nbar=lgn, r=rp, continuation=c) for c in ("rule", "measured")}
            tabs = {}
            for k in obj.use:
                art = obj.node(k)
                art.table_emulator()
                inp = API.inputs(th, "LCDM", "emulated") if k == 0.25 else ZL.lcdm_inputs(th, Z_EXACT[k])
                tabs[k] = M.Tables.from_inputs(inp)
                TH.set_anchor_from_linear_pk(art.state, th, inp["lin_k"], inp["lin_pk"])
            given = {c: obj.predict_from_tables(th, tabs, lg_nbar=lgn, r=rp, continuation=c) for c in ("rule", "measured", None)}
            assert np.array_equal(given[None]["xi"], given["measured"]["xi"], equal_nan=True) and given[None]["continuation"] == "measured"
            for c in ("rule", "measured"):
                assert _close(given[c]["xi"], fast[c]["xi"], rtol=1e-9) and given[c]["validity"]["theory_inputs"]["tables"] == "given"
                assert given[c]["validity"]["continuation"]["name"] == c
            if len(obj.use) == 1:                                                    # the emulator of the trained redshift itself
                node = obj.node(0.75)
                own = node.predict_from_tables(th, tabs[0.75], lg_nbar=lgn, r=rp)
                assert np.array_equal(own["xi"], given["measured"]["xi"], equal_nan=True) and own["continuation"] == "measured"
                base, row = node.predict_from_tables(th, tabs[0.75], r=rp), _rows(own)
                want = np.maximum(-1.0, base["xi"][_rows(base)[(0, 27)]] * _pair_ratio(0.75, lgn[4], lgn[0], np.asarray(rp)))
                assert _close(own["xi"][row[(0, 4)]], want)
    finally:
        TH.clear_threshold_cache()                                                   # the stand-in anchors are not left behind


@pytest.mark.skipif(os.environ.get("HALOEMU_PT_RUNTIME_TEST") != "1",
                    reason="one run-time prediction at another redshift (CAMB, velocileptors; about a minute): set HALOEMU_PT_RUNTIME_TEST=1")
def test_runtime_tables_at_a_trained_redshift(reg, ref):
    """tables='runtime' at a trained redshift: the measured continuation on the run-time curves, the earlier rule on request."""
    th, lgn, z, rp = ref["theta"]["LCDM"], ref["lgn"], Z_EXACT[0.75], [4.0, 9.0, 30.0]
    slow = {c: reg.predict("xi_hh_nbar_pt", "LCDM", z, th, lg_nbar=lgn, r=rp, tables="runtime", continuation=c) for c in (None, "rule")}
    fast = {c: reg.predict("xi_hh_nbar_pt", "LCDM", z, th, lg_nbar=lgn, r=rp, continuation=c) for c in (None, "rule")}
    base = reg.predict("xi_hh_nbar_pt", "LCDM", z, th, r=rp, tables="runtime")
    row = _rows(slow[None])
    assert slow[None]["continuation"] == "measured" and slow[None]["validity"]["theory_inputs"]["tables"] == "runtime"
    want = np.maximum(-1.0, base["xi"][_rows(base)[(0, 27)]] * _pair_ratio(0.75, lgn[4], lgn[0], np.asarray(rp)))
    assert _close(slow[None]["xi"][row[(0, 4)]], want)
    for c in (None, "rule"):
        assert np.nanmax(np.abs(slow[c]["xi"] / fast[c]["xi"] - 1.0)) < 5e-3


# ------------------------------------------------------------------ the mass bins follow the default
def test_mass_bins_follow_the_default(reg):
    """``xi_hh_massbin`` passes no ``continuation``: a bin with an edge beyond the trained samples follows the default of
    ``xi_hh_nbar_pt`` at every redshift (the measured ratio), as at z = 0.25; the other bins do not change."""
    from haloemu.properties import xi_hh_massbin as MB
    if reg.entry("xi_hh_massbin", "LCDM", 0.25) is None or any(reg.entry("hmf_node", "LCDM", k) is None for k in LABELS):
        pytest.skip("xi_hh_massbin or the mass function of the redshifts 0.50, 0.75, 1.00 is not released in this checkout")

    class Rule:
        """The threshold emulator with the earlier rule forced: what the recipe read at these redshifts until 2026-12-20."""

        def __init__(self, art):
            self._art = art

        def __getattr__(self, name):
            return getattr(self._art, name)

        def predict(self, theta, **kw):
            return self._art.predict(theta, continuation="rule", **kw)

    theta, edges = [0.3089, 0.6774, 0.9667, 0.827914], np.array([13.2, 13.5, 13.8, 14.1, 14.5])
    for z in (0.25, Z_EXACT[0.75], 0.60):
        out = reg.predict("xi_hh_massbin", "LCDM", z, theta, edges=edges, allow_unvalidated=True)
        parts = [reg.load(lab, "LCDM", z) for lab in ("xi_hh_nbar_pt", "b_nbar_pt", "hmf")]
        ext = out["edge_extrapolated"]
        assert ext.tolist() == [False, False, False, False, True]                    # 10^14.5 is beyond the trained samples at each
        assert out["validity"]["threshold_emulator"]["continuation"]["name"] == "measured"
        assert "ratio_held_inside_Mpc_h" in out["validity"]["threshold_emulator"]["continuation"]
        rule = MB.convert(Rule(parts[0]), parts[1], parts[2], theta, edges=edges, allow_unvalidated=True)
        assert rule["validity"]["threshold_emulator"]["continuation"] == {"name": "rule"}
        assert np.array_equal(out["xi_hh"][:3, :3], rule["xi_hh"][:3, :3], equal_nan=True)            # no continued edge: no change
        far = out["r"] > 3.0
        assert not np.allclose(out["xi_hh"][3, 3][far], rule["xi_hh"][3, 3][far], rtol=1e-4)          # the bin with the continued edge
        for k in ("status", "n_bin", "b_bin", "density_edge_coordinates", "enlargement"):
            assert np.array_equal(out[k], rule[k], equal_nan=True), k
        if z != 0.25:
            assert "measured in the fiducial LCDM boxes" in out["validity"]["limits"]["extrapolation"]
            assert "measured again on 2026-12-20 with the ratio measured in the fiducial" in out["validity"]["accuracy"]
