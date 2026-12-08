"""The measured continuation of xi and c20 beyond the trained edge (``continuation="measured"``, the default since 2026-12-08;
:mod:`haloemu.properties.pt_backbone.continuation_measured`): it is the default, the earlier rule (``continuation="rule"``) is
served as before whatever was called first, trained samples are untouched, a continued value is the trained edge's value
times the tabulated ratio, and the labels that read m20 agree with each other.
"""
import numpy as np
import pytest

from haloemu.properties.pt_backbone import continuation_measured as CM
from haloemu.registry import Registry

Z = 0.25
THETA = {"LCDM": [0.31, 0.677, 0.967, 0.83], "fRn1": [0.31, 0.677, 0.967, 0.83, -5.5]}
COUNTS = (1337498, 141035, 3080, 638, 45)                     # the densest sample, a trained one, the trained edge, two continued
LGN = [float(np.log10(c / 1024.0**3)) for c in COUNTS]
EDGE, NEW = 2, (3, 4)
VELOCITY = ("vel_nbar_pt_c20", "vel_nbar_pt_m30_m12", "vel_nbar_pt_m40_m22_m04")


@pytest.fixture(scope="module")
def reg():
    registry = Registry()
    if any(registry.entry(lab, g, Z) is None for lab in ("xi_hh_nbar_pt", *VELOCITY, "tabemu_pt") for g in THETA):
        pytest.skip("the threshold emulators are not released in this checkout")
    return registry


def _arrays(d):
    return {k: np.asarray(v) for k, v in d.items() if isinstance(v, np.ndarray)}


def _rows(d):
    return {(int(a), int(b)): k for k, (a, b) in enumerate(zip(d["pair_i"], d["pair_j"]))}


def test_table():
    assert CM.QUANTITIES == ("xi", "c20")
    assert abs(CM.LGN_EDGE - LGN[EDGE]) < CM.SNAP_DEX and CM.LGN_SPARSEST_FITTED < CM.LGN_EDGE < CM.X0 < CM.LGN_DENSEST
    r = np.array([1.0, 5.0, 30.0, 200.0])
    assert np.all(CM.ln_ratio("xi", [LGN[0], LGN[EDGE], CM.LGN_EDGE - 1e-3], [LGN[0]] * 3, r) == 0.0)      # trained samples: no change
    lr = CM.ln_ratio("xi", [LGN[4]], [LGN[0]], r)
    assert np.all(lr[:, 1:] > 0.0) and np.all(np.isfinite(lr))                        # beyond the haloes: sparser means more clustered
    assert np.array_equal(CM.ln_ratio("xi", [LGN[4]], [LGN[3]], r), CM.ln_ratio("xi", [LGN[4]], [LGN[EDGE]], r))   # a continued partner: the edge
    both = CM.pair_ln_ratio("c20", [LGN[3]], [LGN[4]], r)
    assert np.allclose(both, CM.ln_ratio("c20", [LGN[3]], [LGN[EDGE]], r) + CM.ln_ratio("c20", [LGN[4]], [LGN[EDGE]], r))
    inner = np.array([0.3, 0.55, 1.06, 1.5, 2.0, CM.R_HELD_BELOW])                    # inside the first fully fitted shell: held
    for q in CM.QUANTITIES:
        held = CM.ln_ratio(q, [LGN[4], LGN[3]], [LGN[0], LGN[EDGE]], inner)
        assert np.all(held == held[:, -1:]), q
        every = CM.pair_ln_ratio(q, [LGN[4]] * 3, [LGN[0], LGN[EDGE], LGN[4]], np.geomspace(0.1, 300.0, 200))
        assert np.all(np.abs(every) < np.log(40.0)), q      # no factor without a bound (measured: up to 7 for one sample at 2.4-3.4 Mpc/h)
    assert 2.0 < CM.R_HELD_BELOW < CM.R_TESTED_FROM
    with pytest.raises(KeyError):
        CM.ln_ratio("m10", [LGN[4]], [LGN[0]], r)
    with pytest.raises(ValueError):
        CM.check("other")
    assert CM.DEFAULT == "measured" and CM.check(None) == "measured" and CM.check("measured") == "measured" and CM.check("rule") == "rule"


@pytest.mark.parametrize("gravity", sorted(THETA))
def test_xi(reg, gravity):
    art = reg.load("xi_hh_nbar_pt", gravity, Z)
    old, new, default = (art.predict(THETA[gravity], lg_nbar=LGN, continuation=c) for c in ("rule", "measured", None))
    again = art.predict(THETA[gravity], lg_nbar=LGN, continuation="rule")             # after "measured" calls
    for k, v in _arrays(old).items():
        assert np.array_equal(v, np.asarray(again[k]), equal_nan=True), k             # a "measured" call leaves nothing behind
        assert np.array_equal(np.asarray(new[k]), np.asarray(default[k]), equal_nan=True), k      # the default is the measured rule
    assert default["continuation"] == "measured" and default["validity"]["continuation"] == new["validity"]["continuation"]
    assert old["continuation"] == "rule" and new["continuation"] == "measured" and new["validity"]["continuation"]["name"] == "measured"
    xo, xn, r = np.asarray(old["xi_hh"]), np.asarray(new["xi_hh"]), np.asarray(new["r"], float)
    trained = np.ix_(range(EDGE + 1), range(EDGE + 1))
    assert np.array_equal(xo[trained], xn[trained], equal_nan=True)
    far = r > 3.0
    for a in NEW:
        for b in range(EDGE + 1):                                                     # a continued sample with a trained partner
            rho = np.exp(CM.pair_ln_ratio("xi", [LGN[a]], [LGN[b]], r))[0]
            assert np.allclose(xn[a, b], np.maximum(-1.0, xn[EDGE, b] * rho), rtol=1e-12, equal_nan=True)     # at every separation
        assert np.all(xn[a, 0][far] < xo[a, 0][far])                                  # the rule in use is too strongly clustered
    rho = np.exp(CM.pair_ln_ratio("xi", [LGN[3]], [LGN[4]], r))[0]                    # two continued samples: the edge with itself
    assert np.allclose(xn[3, 4], np.maximum(-1.0, xn[EDGE, EDGE] * rho), rtol=1e-12, equal_nan=True)
    assert np.all(xn[np.isfinite(xn)] >= -1.0)
    with np.errstate(invalid="ignore", divide="ignore"):                              # nothing wild inside the haloes either
        factor = (1.0 + xn[NEW[1]]) / (1.0 + xo[NEW[1]])
    assert np.all(factor[np.isfinite(factor)] < 40.0) and np.all(factor[np.isfinite(factor) & (xn[NEW[1]] > -1.0)] > 1.0 / 40.0)
    assert "replaced_for_xi" in new["validity"]["extrapolation"] and "replaced_for_xi" not in old["validity"]["extrapolation"]
    assert new["validity"]["continuation"]["ratio_held_inside_Mpc_h"] == CM.R_HELD_BELOW
    sel = ([0, EDGE, 3], [4, 4, 4])                                                   # selected pairs: the rows of the full call
    part = art.predict(THETA[gravity], lg_nbar=LGN, pairs=sel, continuation="measured")
    for k, (a, b) in enumerate(zip(*sel)):
        assert np.array_equal(part["xi"][k], xn[a, b], equal_nan=True)
    rq = np.array([0.7, 1.5, 2.2, 2.5, 4.0, 9.0, 30.0, 90.0])                         # point values
    po, pn = (art.predict(THETA[gravity], lg_nbar=LGN, r=rq, continuation=c) for c in ("rule", "measured"))
    rho = np.exp(CM.pair_ln_ratio("xi", [LGN[4]], [LGN[0]], rq))[0]
    assert np.allclose(pn["xi_hh"][4, 0], np.maximum(-1.0, pn["xi_hh"][EDGE, 0] * rho), rtol=1e-12, equal_nan=True)
    assert np.array_equal(po["xi_hh"][:EDGE + 1, :EDGE + 1], pn["xi_hh"][:EDGE + 1, :EDGE + 1], equal_nan=True)
    plain = reg.predict("xi_hh_nbar", gravity, Z, THETA[gravity], lg_nbar=LGN)        # the plain label, its default
    assert np.array_equal(plain["xi_hh"], xn, equal_nan=True) and plain["continuation"] == "measured"
    plain = reg.predict("xi_hh_nbar", gravity, Z, THETA[gravity], lg_nbar=LGN, continuation="rule")
    assert np.array_equal(plain["xi_hh"], xo, equal_nan=True) and plain["continuation"] == "rule"
    whole = art.predict(THETA[gravity])                                               # no sample asked for: nothing is continued
    assert np.array_equal(whole["xi"], art.predict(THETA[gravity], continuation="rule")["xi"], equal_nan=True)
    with pytest.raises(ValueError):
        art.predict(THETA[gravity], lg_nbar=LGN, continuation="other")


@pytest.mark.parametrize("gravity", sorted(THETA))
def test_velocity(reg, gravity):
    got = {}
    sel = ([0, EDGE, 3], [4, 4, 4])
    for label in VELOCITY:
        old, new, default = (reg.predict(label, gravity, Z, THETA[gravity], lg_nbar=LGN, continuation=c) for c in ("rule", "measured", None))
        again = reg.predict(label, gravity, Z, THETA[gravity], lg_nbar=LGN, continuation="rule")      # after "measured" calls
        for k, v in _arrays(old).items():
            assert np.array_equal(v, np.asarray(again[k]), equal_nan=True), (label, k)
            assert np.array_equal(np.asarray(new[k]), np.asarray(default[k]), equal_nan=True), (label, k)    # the default
        assert default["continuation"] == "measured" and default["validity"] == new["validity"]
        for k in ("m20", "c20", "c30", "c40"):                                        # the trained pairs: nothing is continued
            whole = [reg.predict(label, gravity, Z, THETA[gravity], continuation=c) for c in (None, "rule")]
            if k in whole[0]:
                assert np.array_equal(whole[0][k], whole[1][k], equal_nan=True), (label, k)
        assert old["validity"] == again["validity"] and "measured" not in old["validity"]["continuation"]
        val = new["validity"]
        assert val["continuation"]["name"] == "measured" and "rule" in val["continuation"]["measured"]
        for k, count in val["n_cells"].items():                                       # the counts are of the returned marks
            assert count == int(np.asarray(new[k], bool).sum()), (label, k)
        part = reg.predict(label, gravity, Z, THETA[gravity], lg_nbar=LGN, pairs=sel, continuation="measured")
        full = _rows(new)
        for k, (a, b) in enumerate(zip(*sel)):                                        # selected pairs: the rows of the full call
            assert np.array_equal(part["m20"][k], new["m20"][full[(a, b)]], equal_nan=True), label
        assert part["validity"]["n_cells"] == val["n_cells"]
        got[label] = (old, new)
    old, new = got["vel_nbar_pt_c20"]
    changed = {k for k, v in _arrays(old).items() if not np.array_equal(v, np.asarray(new[k]), equal_nan=True)}
    assert changed <= {"c20", "c20_not_positive", "c20_caution", "cube", "ln_mdif_b2", "ln_msum_b2", "m20", "mdif", "msum"} and "m20" in changed
    with np.errstate(invalid="ignore"):                                               # the caution mark describes the returned c20
        bad = np.isfinite(new["m20"]) & ~(new["m20"] - new["m10"] ** 2 > 0)
    assert np.all(new["c20_caution"][bad]) and np.array_equal(new["c20_not_positive"], bad)
    c02o, c02n = (reg.predict("vel_nbar_pt_c02", gravity, Z, THETA[gravity], lg_nbar=LGN, continuation=c) for c in ("rule", "measured"))
    assert np.array_equal(c02o["c02"], c02n["c02"], equal_nan=True) and np.array_equal(c02n["m20"], new["m20"], equal_nan=True)
    row, r = _rows(new), np.asarray(new["r"], float)
    far = r > 3.0
    for (a, b), k in row.items():
        if a <= EDGE and b <= EDGE:
            assert all(np.array_equal(old[q][k], new[q][k], equal_nan=True) for q in ("m20", "c20", "m10", "m02"))
    for a in NEW:
        k, ke = row[(0, a)], row[(0, EDGE)]
        c20 = new["m20"][k] - new["m10"][k] ** 2
        rho = np.exp(CM.pair_ln_ratio("c20", [LGN[a]], [LGN[0]], r))[0]
        has = np.isfinite(c20)                                                        # (inside the pair's minimum separation: no value)
        assert has[far].all() and np.allclose(c20[has], ((new["m20"][ke] - new["m10"][ke] ** 2) * rho)[has], rtol=1e-9)   # every separation
        assert np.all(c20[far] > 0.0)                                                 # a variance
        assert not np.any(new["c20_caution"][k][far] & ~new["c20_caution"][ke][far])  # beyond 3 Mpc/h: the trained pair's own mark
        assert np.all(new["c20_caution"][k][np.isfinite(new["m20"][k]) & (r < CM.R_TESTED_FROM)])
        assert np.allclose(new["msum"][k] - new["mdif"][k], 2.0 * new["m02"][k], rtol=1e-12, equal_nan=True)
    m20 = np.asarray(new["m20"], float)
    for label in VELOCITY[1:]:                                                        # the labels that read m20 carry the same one
        assert np.array_equal(np.asarray(got[label][1]["m20"], float), m20, equal_nan=True), label
    third, fourth = got[VELOCITY[1]][1], got[VELOCITY[2]][1]
    m10 = np.asarray(fourth["m10"], float)
    with np.errstate(invalid="ignore"):
        c30 = third["m30"] - 3.0 * m10 * (m20 - m10**2) - m10**3
        c40 = fourth["m40"] - 4.0 * m10 * fourth["m30"] + 6.0 * m10**2 * m20 - 3.0 * m10**4
    assert np.allclose(third["c30"], c30, equal_nan=True) and np.allclose(fourth["c40"], c40, equal_nan=True)
    for q in ("m30", "m12", "c12"):
        assert np.array_equal(got[VELOCITY[1]][0][q], third[q], equal_nan=True), q
    for q in ("m40", "m22", "m04", "c22", "c04", "m30", "m12", "m02", "m10"):
        assert np.array_equal(got[VELOCITY[2]][0][q], fourth[q], equal_nan=True), q
