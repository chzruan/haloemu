"""The mass-bin conversion ``xi_hh_massbin`` (haloemu/properties/xi_hh_massbin.py), step 1 of
analysis/xi_hh_massbin_plan_20261113_v1: the numerics on a synthetic surface with known bin values, the composition with
stand-in emulators (status codes, the NaN default, the refusals, the mass extrapolation for massive edges) and the real
emulators at the LCDM fiducial from ptbackbone's stored inputs (no CAMB, no velocileptors). No comparison with
simulations here: that is the acceptance of the plan (A1, A2).
"""

import os

import numpy as np
import pytest

from haloemu.properties import xi_hh_massbin as MB

Z = 0.25
LEVELS = -2.9046 - 0.09769 * np.arange(28)                      # the 28 trained levels, densest first
R = np.array([0.6, 1.5, 2.5, 4.0, 6.0, 12.0, 25.0, 45.0, 80.0, 110.0])


# ------------------------------------------------------------------ a synthetic halo population with known answers
class Synthetic:
    """A mass function and a differential bias on a fine mass grid; threshold samples have
    xi(r | >M1, >M2) = b(>M1) b(>M2) xi_m(r), so a mass bin has EXACTLY xi = b_bin,1 b_bin,2 xi_m(r)."""

    def __init__(self):
        self.m = np.linspace(12.0, 16.0, 40001)
        # shaped like the measured one: lg n(>= M) = -3.29 at 12.8, -4.99 at 14.1, -5.54 at 14.38, -6.03 at 14.58
        dndm = 10.0 ** (-2.6 - 0.92 * (self.m - 12.5)) * np.exp(-10.0 ** (0.8 * (self.m - 14.3)))
        bias = 0.9 + 0.55 * 10.0 ** (0.42 * (self.m - 12.5))
        step = np.diff(self.m)
        cum = lambda y: np.concatenate([np.cumsum((0.5 * (y[1:] + y[:-1]) * step)[::-1])[::-1], [0.0]])   # integral above m
        self.n_gt, self.nb_gt = cum(dndm), cum(dndm * bias)

    def n(self, m):
        return np.interp(m, self.m, self.n_gt)

    def nb(self, m):
        return np.interp(m, self.m, self.nb_gt)

    def mass_of_lgn(self, x):
        return np.interp(-np.asarray(x, float), -np.log10(self.n_gt[:-1]), self.m[:-1])

    def b_cum_of_lgn(self, x):
        m = self.mass_of_lgn(x)
        return self.nb(m) / self.n(m)

    @staticmethod
    def xi_m(r):
        return (np.asarray(r, float) / 5.0) ** -1.8

    def exact_bins(self, edges, r):
        n, nb = self.n(edges), self.nb(edges)
        b_bin = (nb[:-1] - nb[1:]) / (n[:-1] - n[1:])
        return b_bin, b_bin[:, None, None] * b_bin[None, :, None] * self.xi_m(r)[None, None, :], n[:-1] - n[1:]


class FakeXi:
    """Stands in for xi_hh_nbar_pt: the dictionary keys ``convert`` reads, for the synthetic population."""

    gravity, redshift, theta_keys = "LCDM", Z, ("Omega_m", "h", "n_s", "S_8")

    def __init__(self, pop, nan_pair=None):
        self.pop, self.lg_nbar, self.calls, self.nan_pair = pop, LEVELS.copy(), [], nan_pair

    def predict(self, theta, *, r=None, lg_nbar=None, threads=1, seed_debias=None, tables="emulated"):
        self.calls.append({"r": r, "lg_nbar": lg_nbar})
        x = self.lg_nbar.copy() if lg_nbar is None else np.asarray(lg_nbar, float)
        for v in x:
            inside = v >= self.lg_nbar[-1] - 3e-3
            if inside and np.min(np.abs(self.lg_nbar - v)) > 3e-3:
                raise ValueError("a density between two trained levels")
            if v < -7.5:
                raise ValueError("sparser than the emulator serves")
        rr = R if r is None else np.asarray(r, float)
        b = self.pop.b_cum_of_lgn(x)
        cube = b[:, None, None] * b[None, :, None] * self.pop.xi_m(rr)[None, None, :]
        if self.nan_pair is not None:
            i, j = self.nan_pair
            cube[i, j] = cube[j, i] = np.nan
        return {"r": rr, "r_edges": None, "kind": "synthetic", "lg_nbar": x, "xi_hh": cube,
                "validity": {"versions": {"bias": "synthetic"}, "accuracy": {"caveat": "none"}}}


class FakeBias:
    def __init__(self, pop):
        self.pop = pop

    def bias(self, theta, *, lg_nbar=None, extrapolate=False, tables="emulated"):
        return {"b1E": self.pop.b_cum_of_lgn(lg_nbar)}


class FakeHMF:
    def __init__(self, pop):
        self.pop, self.calls = pop, []

    def predict_mass(self, theta, log10M, **kw):
        self.calls.append(dict(kw))
        return self.pop.n(np.asarray(log10M, float))


@pytest.fixture(scope="module")
def pop():
    return Synthetic()


def _convert(pop, **kw):
    xi, hmf = FakeXi(pop, kw.pop("nan_pair", None)), FakeHMF(pop)
    return MB.convert(xi, FakeBias(pop), hmf, [0.3, 0.7, 0.96, 0.8], **kw), xi, hmf


# ------------------------------------------------------------------ the numerics
def test_mixed_difference_is_exact_for_exact_corners(pop):
    edges = np.array([12.8, 12.93, 13.4, 13.41, 14.2, 14.9])
    n = pop.n(edges)
    b = pop.nb(edges) / n
    q_corner = 1.0 + b[:, None, None] * b[None, :, None] * pop.xi_m(R)[None, None, :]
    q_bin, n_bin = MB.mixed_difference(q_corner, n)
    b_bin, xi_exact, n_exact = pop.exact_bins(edges, R)
    assert np.allclose(q_bin - 1.0, xi_exact, rtol=1e-9, atol=1e-12)
    assert np.allclose(n_bin, n_exact, rtol=1e-13) and np.array_equal(q_bin, np.swapaxes(q_bin, 0, 1))
    assert np.allclose(MB.bin_mean_bias(b, n), b_bin, rtol=1e-11)
    with pytest.raises(ValueError, match="strictly decreasing"):
        MB.mixed_difference(q_corner, n[::-1])
    with pytest.raises(ValueError, match="does not match"):
        MB.mixed_difference(q_corner[:-1], n)


def test_interpolation_is_exact_at_the_nodes_and_symmetric(pop):
    b = pop.b_cum_of_lgn(LEVELS)
    cube = 1.0 + b[:, None, None] * b[None, :, None] * pop.xi_m(R)[None, None, :]
    i, j = np.meshgrid(np.arange(28), np.arange(28), indexing="ij")
    q = MB.interp_pair_density(cube, LEVELS, LEVELS[i.ravel()], LEVELS[j.ravel()])
    assert np.array_equal(q.reshape(28, 28, R.size), cube)                       # exact at every pair of nodes
    x1, x2 = np.array([-3.01, -4.2, -5.5, -3.33]), np.array([-4.77, -4.2, -2.95, -3.33])
    q12, q21 = MB.interp_pair_density(cube, LEVELS, x1, x2), MB.interp_pair_density(cube, LEVELS, x2, x1)
    assert np.allclose(q12, q21, rtol=1e-13)
    lo, hi = cube.min(), cube.max()
    assert np.all((q12 >= lo) & (q12 <= hi))
    # between two nodes along one axis: ln q is linear in lg n
    mid = MB.interp_pair_density(cube, LEVELS, [0.5 * (LEVELS[3] + LEVELS[4])], [LEVELS[10]])[0]
    assert np.allclose(np.log(mid), 0.5 * (np.log(cube[3, 10]) + np.log(cube[4, 10])), rtol=1e-12)
    for bad in (np.array([LEVELS[0] + 0.01]), np.array([LEVELS[-1] - 0.01])):
        with pytest.raises(ValueError, match="outside the nodes"):
            MB.interp_pair_density(cube, LEVELS, bad, bad)
    with pytest.raises(ValueError, match="strictly decreasing"):
        MB.interp_pair_density(cube, LEVELS[::-1], x1, x2)


def test_interpolation_handles_zero_and_missing_corners(pop):
    cube = np.full((3, 3, 2), 2.0)
    nodes = np.array([-3.0, -3.1, -3.2])
    cube[2, 2] = 0.0                                                             # zero pair density at the sparsest auto
    q = MB.interp_pair_density(cube, nodes, [-3.15], [-3.15])[0]
    assert np.allclose(q, 0.75 * 2.0)                                            # linear in q where a corner is not positive
    cube[0, 1] = cube[1, 0] = np.nan
    assert np.all(np.isnan(MB.interp_pair_density(cube, nodes, [-3.05], [-3.1])))
    assert np.all(np.isfinite(MB.interp_pair_density(cube, nodes, [-3.2], [-3.1])))   # an exact node next to the missing pair


def test_status_codes():
    edges_lgn = np.array([-3.0, -4.0, -5.0, -5.8, -6.2])
    ext = np.array([False, False, False, True, True])
    r = np.array([1.0, 3.0, 5.0, 60.0])
    s = MB.cell_status(ext, edges_lgn, r)
    assert s.shape == (4, 4, 4)
    assert s[0, 1].tolist() == [3, 0, 0, 0]                                      # trained corners: only r < 2.03 is marked
    assert s[0, 2].tolist() == [2, 2, 1, 1] and s[2, 2].tolist() == [2, 2, 1, 1]  # a bin with an extrapolated edge
    assert s[3, 0].tolist() == [2, 2, 2, 2] and s[3, 3].tolist() == [2, 2, 2, 2]  # beyond lg n = -6.031: not validated
    assert np.array_equal(s, np.swapaxes(s, 0, 1))


# ------------------------------------------------------------------ the composition, on the synthetic population
def test_default_bins_reproduce_the_known_bin_values(pop):
    out, xi, hmf = _convert(pop, allow_unvalidated=True)
    assert np.array_equal(out["bin_edges"], MB.DEFAULT_EDGES) and out["bin_edges"][0] == 12.8 and out["bin_edges"][-1] == 14.1
    b_bin, xi_exact, n_exact = pop.exact_bins(MB.DEFAULT_EDGES, R)
    assert out["xi_hh"].shape == (13, 13, R.size) and np.array_equal(out["xi_hh"], np.swapaxes(out["xi_hh"], 0, 1))
    # the only approximation is the interpolation between levels: small on a smooth surface (the measured surface is A1)
    assert np.max(np.abs(out["xi_hh"] / xi_exact - 1.0)) < 2e-3                  # 1.1e-3 is reached
    assert np.allclose(out["enlargement"], pop.n(MB.DEFAULT_EDGES[:-1]) / n_exact, rtol=1e-12) and np.all(out["enlargement"] > 1)
    assert np.allclose(out["n_bin"], n_exact, rtol=1e-12) and np.allclose(out["b_bin"], b_bin, rtol=2e-3)
    assert np.all(np.diff(out["b_bin"]) > 0) and not out["edge_extrapolated"].any()
    assert xi.calls == [{"r": None, "lg_nbar": None}] and hmf.calls == [{}]      # trained levels only, no continuation
    assert out["validity"]["n_edges_extrapolated"] == 0 and out["validity"]["mass_function_continuation_used"] is False
    assert out["route"] == "pt_threshold_massbin" and out["gravity"] == "LCDM" and out["redshift"] == Z


def test_unvalidated_cells_are_nan_by_default(pop):
    out, _, _ = _convert(pop)
    small = R < 2.03
    assert np.all(out["status"][:, :, small] == MB.STATUS_SMALL_R) and np.all(out["status"][:, :, ~small] == MB.STATUS_TRAINED)
    assert np.all(np.isnan(out["xi_hh"][:, :, small])) and np.all(np.isfinite(out["xi_hh"][:, :, ~small]))
    full, _, _ = _convert(pop, allow_unvalidated=True)
    assert np.all(np.isfinite(full["xi_hh"])) and np.array_equal(full["xi_hh"][:, :, ~small], out["xi_hh"][:, :, ~small])
    assert "NaN" in out["validity"]["unvalidated_cells"] and full["validity"]["unvalidated_cells"] == "returned"


def test_massive_edges_trigger_the_mass_extrapolation(pop):
    # edges at chosen densities: three inside the trained levels, two in the validated range of the extrapolation
    # (lg n >= -6.031), one beyond it
    edges = pop.mass_of_lgn(np.array([-4.6, -4.8, -5.4, -5.7, -5.9, -6.3]))
    out, xi, hmf = _convert(pop, edges=edges, allow_unvalidated=True)
    ext = out["edge_extrapolated"]
    assert ext.tolist() == [False, False, False, True, True, True]
    asked = np.asarray(xi.calls[0]["lg_nbar"])
    assert np.array_equal(asked[:28], LEVELS) and np.allclose(asked[28:], out["density_edge_coordinates"][ext], atol=1e-12)
    assert np.all(np.diff(asked) < 0)                                            # densest first, the new samples as exact nodes
    b_bin, xi_exact, _ = pop.exact_bins(edges, R)
    assert np.max(np.abs(out["xi_hh"] / xi_exact - 1.0)) < 1e-2                  # the stand-in has no extrapolation error
    s = out["status"]
    big = R >= 5.0
    assert np.all(s[0, 0, R >= 2.03] == 0) and np.all(s[0, 0, R < 2.03] == 3)    # a bin of trained edges
    assert np.all(s[2, 2, big] == 1) and np.all(s[2, 2, ~big] == 2)              # a bin that reaches beyond the trained edge
    assert np.all(s[4, 4] == 2) and np.all(s[0, 4] == 2)                         # beyond lg n = -6.031
    masked, _, _ = _convert(pop, edges=edges)
    assert np.all(np.isnan(masked["xi_hh"][s >= 2])) and np.all(np.isfinite(masked["xi_hh"][s < 2]))
    assert hmf.calls == [{"extrapolate": True} if edges[-1] > 14.7 else {}]
    _, _, hmf2 = _convert(pop, edges=np.array([14.0, 14.3, 14.75]), allow_unvalidated=True)
    assert hmf2.calls == [{"extrapolate": True}]                                 # the mass function's continuation above 10^14.7


def test_refusals(pop):
    with pytest.raises(ValueError, match="denser than the densest trained level"):
        _convert(pop, edges=np.array([12.0, 13.0]))
    for bad in (np.array([13.0]), np.array([13.2, 13.0]), np.array([13.0, 13.0]), np.array([13.0, np.nan])):
        with pytest.raises(ValueError, match="strictly ascending"):
            _convert(pop, edges=bad)
    with pytest.raises(ValueError, match="sparser than the emulator serves"):
        _convert(pop, edges=np.array([14.0, float(pop.mass_of_lgn(-7.8))]))
    plugin = MB.XiHHMassBinProperty("LCDM", Z)
    assert plugin.name == "xi_hh_massbin" and plugin.depends_on == ("xi_hh_nbar_pt", "b_nbar_pt", "hmf")
    with pytest.raises(NotImplementedError):
        plugin.derive({}, [0.3, 0.7, 0.96, 0.8], return_var=True)


def test_point_values_and_missing_pairs(pop):
    r = np.array([3.0, 7.0, 30.0])
    out, xi, _ = _convert(pop, r=r)
    assert np.array_equal(out["r"], r) and out["xi_hh"].shape == (13, 13, 3) and xi.calls[0]["r"] is r
    # a pair of levels without a curve (NaN in the emulator's cube) makes the bins that use it NaN, and no others
    k = int(np.searchsorted(-LEVELS, 3.25))                                      # a level inside the first default bins
    bad, _, _ = _convert(pop, nan_pair=(k, k), allow_unvalidated=True)
    assert np.isnan(bad["xi_hh"]).any() and np.isfinite(bad["xi_hh"][-1, -1]).all()


# ------------------------------------------------------------------ the real emulators at the LCDM fiducial (stored inputs)
@pytest.fixture(scope="module")
def real():
    from haloemu.properties.pt_backbone import threshold as TH
    from haloemu.registry import Registry, artifact_dir
    reg = Registry()
    if any(reg.entry(lab, "LCDM", Z) is None for lab in ("xi_hh_nbar_pt", "b_nbar_pt", "hmf")):
        pytest.skip("the emulators are not released in this checkout")
    with np.load(os.path.join(artifact_dir("xi_hh_nbar_pt", "LCDM", Z), "source", "reference_LCDM.npz")) as a:
        ref = {k: a[k] for k in a.files}
    art = reg.load("xi_hh_nbar_pt", "LCDM", Z)
    TH.clear_threshold_cache()
    TH.set_anchor_from_linear_pk(art.state, ref["fid__theta"], ref["fid__pk_k"], ref["fid__pk"])
    TH._TABLE_CACHE[("LCDM",) + TH._theta_key(ref["fid__theta"])] = TH.as_tables(
        {k: ref[f"fid__stored__tab_{k}"] for k in ("rl", "T", "C", "rlin", "xlin")})
    yield reg, np.asarray(ref["fid__theta"], float)
    TH.clear_threshold_cache()


def test_real_emulators_default_call(real):
    reg, theta = real
    out = MB.predict_unregistered(reg, "LCDM", theta)
    assert out["xi_hh"].shape == (13, 13, 40) and out["r_edges"].shape == (41,) and out["status"].shape == (13, 13, 40)
    s, xi = out["status"], out["xi_hh"]
    assert set(np.unique(s)) == {0, 3} and np.all(np.isnan(xi[s == 3])) and np.all(np.isfinite(xi[s == 0]))
    assert np.nanmin(xi) >= -1.0 and np.array_equal(xi, np.swapaxes(xi, 0, 1), equal_nan=True)
    assert np.all(np.diff(out["b_bin"]) > 0) and 1.0 < out["b_bin"][0] < 2.0 and np.all(np.diff(out["n_bin"]) < 0)
    assert np.all(np.diff(out["density_edge_coordinates"]) < 0) and not out["edge_extrapolated"].any()
    i10 = int(np.argmin(np.abs(out["r"] - 11.8)))
    assert np.all(np.diff(np.diag(xi[:, :, i10])) > 0)                           # more massive bins cluster more strongly
    v = out["validity"]
    assert v["inputs"]["versions"] == {"bias": "thr-v2.1", "smallscale": "smallscale-v8"} and "release v3.1" in v["seed_treatment"]
    assert v["limits"]["caveat"] and v["limits"]["below_2.03"] and v["threshold_emulator"]["version"]
    full = MB.predict_unregistered(reg, "LCDM", theta, allow_unvalidated=True)
    assert np.all(np.isfinite(full["xi_hh"])) and np.array_equal(full["xi_hh"][s == 0], xi[s == 0])


def test_real_emulators_edges_on_levels_need_no_interpolation(real):
    """With edges at the masses of trained levels the corners are the emulator's own values: the recipe must equal the
    mixed difference of the emulator's cube at those levels."""
    reg, theta = real
    art, hmf = reg.load("xi_hh_nbar_pt", "LCDM", Z), reg.load("hmf", "LCDM", Z)
    masses = np.linspace(12.5, 14.7, 22001)
    lgn = np.log10(np.asarray(hmf.predict_mass(theta, masses), float))
    pick = np.array([4, 7, 12, 20])                                              # four levels, densest first
    edges = np.interp(-art.lg_nbar[pick], -lgn, masses)                          # their masses, ascending
    out = MB.predict_unregistered(reg, "LCDM", theta, edges=edges, allow_unvalidated=True)
    assert np.allclose(out["density_edge_coordinates"], art.lg_nbar[pick], atol=2e-5)
    cube = 1.0 + reg.predict("xi_hh_nbar_pt", "LCDM", Z, theta)["xi_hh"][np.ix_(pick, pick)]
    q_bin, _ = MB.mixed_difference(cube, 10.0 ** out["density_edge_coordinates"])
    assert np.allclose(out["xi_hh"], q_bin - 1.0, rtol=1e-3, atol=1e-5)


def test_real_emulators_massive_edges(real):
    reg, theta = real
    out = MB.predict_unregistered(reg, "LCDM", theta, edges=np.array([14.2, 14.3, 14.5, 14.6]))
    assert out["edge_extrapolated"].tolist() == [False, False, True, True] and out["validity"]["n_edges_extrapolated"] == 2
    s = out["status"]
    r = out["r"]
    assert np.all(s[0, 0, r >= 2.03] == 0) and np.all(s[1, 1, r >= 5.0] == 1) and np.all(s[1, 1, r < 5.0] == 2)
    assert np.all(np.isfinite(out["xi_hh"][s <= 1])) and np.all(np.isnan(out["xi_hh"][s >= 2]))
    with pytest.raises(ValueError, match="denser than the densest trained level"):
        MB.predict_unregistered(reg, "LCDM", theta, edges=np.array([12.5, 12.6]))


def test_the_label_is_served_by_the_inventory(real):
    """``reg.predict("xi_hh_massbin", ...)`` is the conversion of the three released emulators, and says how good it is."""
    reg, theta = real
    out = reg.predict("xi_hh_massbin", "LCDM", Z, theta)
    ref = MB.predict_unregistered(reg, "LCDM", theta)
    assert np.array_equal(out["bin_edges"], MB.DEFAULT_EDGES) and out["xi_hh"].shape == (13, 13, 40)
    assert np.allclose(out["xi_hh"], ref["xi_hh"], rtol=1e-9, atol=1e-12, equal_nan=True)
    assert out["validity"]["accuracy"] == MB.ACCURACY and "0.15 per cent" in MB.ACCURACY
    assert reg.entry("xi_hh_massbin", "fRn1", Z) is not None


def test_one_cosmology_per_call(pop):
    xi, hmf = FakeXi(pop), FakeHMF(pop)
    theta = [0.3, 0.7, 0.96, 0.8]
    one = MB.convert(xi, FakeBias(pop), hmf, [theta], allow_unvalidated=True)       # shape (1, 4) is one cosmology
    assert np.array_equal(one["xi_hh"], MB.convert(xi, FakeBias(pop), hmf, theta, allow_unvalidated=True)["xi_hh"])
    for bad in ([theta, theta], theta[:2], [[0.3, 0.7], [0.96, 0.8]]):
        with pytest.raises(ValueError, match="ONE cosmology per call"):
            MB.convert(xi, FakeBias(pop), hmf, bad)
