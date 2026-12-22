"""``xi_hh_massbin`` at any true redshift from 0.25 to 1.00 (2026-12-19; record
analysis/xi_hh_massbin_redshift_20261219_v1/README.md): the recipe of z = 0.25 on ``hmf``, ``xi_hh_nbar_pt`` and ``b_nbar_pt``
at the redshift asked for.

Light (about a minute; the default theory tables, no CAMB, no velocileptors): where the trained masses of the mass function
end is read from the mass function in use; the bias label between the redshifts has the ``bias`` call the recipe needs; the
registry serves the label at a trained redshift and between two of them, as the composition of the three labels there, with
the record of that redshift; z = 0.25 answers as before; the refusals. No comparison with simulations here: that is
ptbackbone's test of 2026-12-19 (scripts/z_massbin_test.py), repeated through the registry in the record folder.
"""
import os

import numpy as np
import pytest

from haloemu.properties import xi_hh_massbin as MB
from haloemu.registry import Registry, artifact_dir

GRAVITIES = ("LCDM", "fRn1")
LABELS = (0.50, 0.75, 1.00)
Z_EXACT = {0.25: 0.25384, 0.50: 0.5053892936713436, 0.75: 0.7481906227055, 1.00: 0.9989605405189299}
EDGES = np.round(np.arange(12.6, 14.4 + 1e-9, 0.3), 6)          # 10^12.6 ... 10^14.4 Msun/h in steps of 0.3 dex
CASES = [("LCDM", 0.529), ("LCDM", Z_EXACT[0.75]), ("fRn1", 0.62), ("fRn1", Z_EXACT[1.00])]


@pytest.fixture(scope="module")
def reg():
    registry = Registry()
    need = [("xi_hh_nbar_pt_node", k) for k in LABELS] + [("b_nbar_pt_node", k) for k in LABELS] + [("hmf_node", k) for k in LABELS]
    if any(registry.entry(lab, g, k) is None for lab, k in need for g in GRAVITIES) or registry.entry("xi_hh_massbin", "LCDM", 0.25) is None:
        pytest.skip("the emulators of the redshifts 0.50, 0.75, 1.00 are not released in this checkout")
    return registry


@pytest.fixture(scope="module")
def thetas():
    """(0.30, 0.70, 0.965, 0.80[, -5.5]): neither a fiducial nor a training cosmology (the one of the release's reference)."""
    out = {}
    for g in GRAVITIES:
        with np.load(os.path.join(artifact_dir("xi_hh_nbar_pt_node", g, 0.50), "source", f"reference_{g}.npz")) as a:
            out[g] = np.asarray(a["new__theta"], float)
    return out


# ------------------------------------------------------------------ the trained masses of the mass function
class _HMF:
    """Stands in for a mass function: a smooth n(>= M), the keywords it was called with, and (optionally) its trained masses."""

    def __init__(self, coord=None):
        self.calls = []
        if coord is not None:
            self.coord = np.asarray(coord, float)

    def predict_mass(self, theta, log10M, **kw):
        self.calls.append(dict(kw))
        return 10.0 ** (-3.0 - 1.3 * (np.asarray(log10M, float) - 12.5))


def test_trained_mass_limit_is_read_from_the_mass_function(reg):
    theta = [0.3, 0.7, 0.96, 0.8]
    assert MB.hmf_trained_max(_HMF()) == MB.HMF_NATIVE_MAX == 14.7                 # an object that does not say: the z = 0.25 value
    assert MB.hmf_trained_max(_HMF(coord=[12.5, 13.0, 14.2])) == 14.2
    for coord, top, continued in ((None, 14.7, False), (None, 14.75, True), ([12.5, 14.2], 14.2, False), ([12.5, 14.2], 14.3, True),
                                  ([12.5, 14.2], 14.7, True), ([12.5, 14.7], 14.7, False)):
        hmf = _HMF(coord)
        x, used = MB.edge_densities(hmf, theta, np.array([13.0, 13.5, top]))
        assert used is continued and hmf.calls == [{"extrapolate": True} if continued else {}] and np.all(np.diff(x) < 0)
    # the released objects: trained to 10^14.7 at z = 0.25, to 10^14.2 between z = 0.25 and 1.00
    assert MB.hmf_trained_max(reg.load("hmf", "LCDM", 0.25)) == 14.7 and MB.hmf_trained_max(reg.load("hmf", "fRn1", 0.25)) == 14.7
    for z in (0.6, Z_EXACT[0.75], 1.0):
        assert MB.hmf_trained_max(reg.load("hmf", "LCDM", z)) == 14.2
    # at another redshift the recipe as it was (continuation only above 10^14.7) stopped with the mass function's error here
    hmf = reg.load("hmf", "LCDM", 0.6)
    fid = [0.3089, 0.6774, 0.9667, 0.827914]
    with pytest.raises(ValueError, match="log10M outside"):
        hmf.predict_mass(fid, [13.0, 14.4])
    x, used = MB.edge_densities(hmf, fid, np.array([13.0, 14.2, 14.4]))
    assert used is True and np.allclose(10.0 ** x, hmf.predict_mass(fid, [13.0, 14.2, 14.4], extrapolate="high"), rtol=1e-13)
    assert MB.edge_densities(hmf, fid, np.array([13.0, 14.2]))[1] is False


# ------------------------------------------------------------------ the bias at chosen densities between the redshifts
def test_bias_call_between_redshifts(reg, thetas):
    from haloemu.properties.pt_backbone import smallscale_zinterp as ZI
    from haloemu.properties.pt_backbone import threshold_redshift as TZ
    lg = [-3.0, -4.2, -5.3, -5.9]                                                    # the last one sparser than the trained edge
    for g in GRAVITIES:
        th = thetas[g]
        obj = reg.load("b_nbar_pt", g, 0.62)
        assert isinstance(obj, TZ.BNbarPTAtRedshift) and obj.use == (0.25,) + LABELS
        out = obj.bias(th, lg_nbar=lg, extrapolate=True)
        nodes = [reg.load("b_nbar_pt" if k == 0.25 else "b_nbar_pt_node", g, k).bias(th, lg_nbar=lg, extrapolate=True) for k in obj.use]
        zs = [Z_EXACT[k] for k in obj.use]
        # the rule of the rest: the four emulators' own results at the same densities, the monotone cubic in the scale factor
        assert np.array_equal(out["b1E"], ZI.interpolate(zs, [n["b1E"] for n in nodes], 0.62))
        assert out["alpha0"] == float(ZI.interpolate(zs, [n["alpha0"] for n in nodes], 0.62))
        lo, hi = np.min([n["b1E"] for n in nodes[1:3]], axis=0), np.max([n["b1E"] for n in nodes[1:3]], axis=0)
        assert np.all(out["b1E"] >= lo - 1e-12) and np.all(out["b1E"] <= hi + 1e-12)         # within the values at 0.505 and 0.748
        assert np.all(np.isfinite(out["b1E"])) and np.all(np.diff(out["b1E"]) > 0)             # sparser samples are more biased
        assert out["extrapolated"].tolist() == [False, False, False, True] and out["extrapolation"]["n_extrapolated"] == 1
        assert set(out["extrapolation"]["per_trained_redshift"]) == {"0.25", "0.5", "0.75", "1.0"}
        assert out["redshift"] == 0.62 and out["from_redshifts"] == zs and "interpolated in the scale factor" in out["method"]
        assert not any(k in out for k in TZ.DROPPED_BETWEEN) and out["anchor_source"] == "tabemu"
        # the numbers of predict for the same arguments, and of the trained samples without arguments
        pred = obj.predict(th, lg_nbar=lg, extrapolate=True)
        assert np.array_equal(out["b1E"], pred["b1E"]) and out["alpha0"] == pred["alpha0"]
        full = obj.bias(th)
        assert full["b1E"].shape == (28,) and np.array_equal(full["b1E"], obj.predict(th)["b1E"]) and full["extrapolation"] is None
        with pytest.raises(TZ.RangeError, match="extrapolate=True"):
            obj.bias(th, lg_nbar=[-6.0])
        with pytest.raises(TZ.RangeError, match="denser than the densest"):
            obj.bias(th, lg_nbar=[-2.5], extrapolate=True)
        # within 0.002 of a trained redshift: that emulator's own call, every key
        at = reg.load("b_nbar_pt", g, Z_EXACT[0.75] + 0.001)
        own = reg.load("b_nbar_pt_node", g, 0.75).bias(th, lg_nbar=lg, extrapolate=True)
        got = at.bias(th, lg_nbar=lg, extrapolate=True)
        assert at.use == (0.75,) and np.array_equal(got["b1E"], own["b1E"]) and np.array_equal(got["b1E_err_frac"], own["b1E_err_frac"])
        assert set(got) == set(own) | {"redshift", "from_redshifts", "method"} and got["from_redshifts"] == [Z_EXACT[0.75]]
    # ptbackbone's own continued bias at z = 0.62 (the reference of the release) is reproduced by the call
    with np.load(os.path.join(artifact_dir("xi_hh_nbar_pt_node", "LCDM", 0.50), "source", "reference_LCDM.npz")) as a:
        want, asked = np.asarray(a["new__z0.62__levels_points__b1"], float), [float(x) for x in a["levels_requested"]]
    got = reg.load("b_nbar_pt", "LCDM", 0.62).bias(thetas["LCDM"], lg_nbar=asked, extrapolate=True)["b1E"]
    assert np.allclose(got, want, rtol=1e-10, atol=0)


# ------------------------------------------------------------------ the label at other redshifts
@pytest.mark.parametrize("gravity,z", CASES)
def test_served_at_other_redshifts(reg, thetas, gravity, z):
    from haloemu.properties.pt_backbone import threshold_redshift as TZ
    th = thetas[gravity]
    trained = min(abs(z - v) for v in Z_EXACT.values()) < 2e-3
    out = reg.predict("xi_hh_massbin", gravity, z, th, edges=EDGES, allow_unvalidated=True)
    # the composition of the three labels at the same redshift, nothing else
    parts = [reg.load(lab, gravity, z) for lab in ("xi_hh_nbar_pt", "b_nbar_pt", "hmf")]
    assert isinstance(parts[0], TZ.XiHHNbarPTAtRedshift) and isinstance(parts[1], TZ.BNbarPTAtRedshift) and parts[2].redshift == z
    ref = MB.convert(*parts, th, edges=EDGES, allow_unvalidated=True)
    for k in ("xi_hh", "status", "n_bin", "b_bin", "density_edge_coordinates", "edge_extrapolated", "enlargement", "r", "r_edges"):
        assert np.array_equal(out[k], ref[k], equal_nan=True), k
    nb = EDGES.size - 1
    assert out["xi_hh"].shape == (nb, nb, 40) and np.array_equal(out["bin_edges"], EDGES) and np.all(np.isfinite(out["xi_hh"]))
    assert np.array_equal(out["xi_hh"], np.swapaxes(out["xi_hh"], 0, 1))
    # the mass function of that redshift: its continuation above 10^14.2, the densities it gives at the edges
    hmf = parts[2]
    assert out["validity"]["mass_function_continuation_used"] is True and out["validity"]["mass_function"]["trained_log10M_max"] == 14.2
    assert np.allclose(10.0 ** out["density_edge_coordinates"], hmf.predict_mass(th, EDGES, extrapolate="high"), rtol=1e-13)
    assert np.allclose(out["n_bin"], -np.diff(10.0 ** out["density_edge_coordinates"]), rtol=1e-13) and np.all(out["n_bin"] > 0)
    # the mean bias of the bins: finite, rising with mass, from the bias label at the edge densities
    x_e = out["density_edge_coordinates"]
    b_edge = parts[1].bias(th, lg_nbar=x_e.tolist(), extrapolate=True)["b1E"]
    assert np.all(np.isfinite(out["b_bin"])) and np.all(np.diff(out["b_bin"]) > 0) and out["b_bin"][0] > 1.0
    assert np.array_equal(out["b_bin"], MB.bin_mean_bias(b_edge, 10.0 ** x_e))
    i10 = int(np.argmin(np.abs(out["r"] - 11.8)))
    assert np.all(np.diff(np.diag(out["xi_hh"][:, :, i10])) > 0)                    # more massive bins cluster more strongly
    # the edge 10^14.4 is sparser than the trained samples at these redshifts. The status codes and their limits are those of
    # z = 0.25: a bin with such an edge is 1 at r >= 5 Mpc/h and 2 below, and 2 everywhere once the edge is sparser than -6.031
    ext, s, r = out["edge_extrapolated"], out["status"], out["r"]
    assert ext[-1] and not ext[0] and out["validity"]["n_edges_extrapolated"] == int(ext.sum()) >= 1
    assert np.array_equal(s, MB.cell_status(ext, x_e, r)) and np.array_equal(ext, x_e < parts[0].lg_nbar.min() - MB.LEVEL_SNAP_DEX)
    last = 2 if x_e[-1] < MB.LGN_EXTRAP_VALIDATED else 1
    assert np.all(s[-1, -1, r >= 5.0] == last) and np.all(s[-1, -1, r < 5.0] == 2)
    assert np.all(s[0, 0, r >= MB.R_SMALL] == 0) and np.all(s[0, 0, r < MB.R_SMALL] == 3)
    masked = reg.predict("xi_hh_massbin", gravity, z, th, edges=EDGES)             # the default: NaN in the cells of status 2 and 3
    assert np.all(np.isnan(masked["xi_hh"][s >= 2])) and np.array_equal(masked["xi_hh"][s < 2], out["xi_hh"][s < 2])
    # what the result says about itself: the redshift asked for, the trained redshifts used, the accuracy of these redshifts
    assert out["redshift"] == z and out["gravity"] == gravity and out["route"] == "pt_threshold_massbin"
    assert out["from_redshifts"] == ([min(Z_EXACT.values(), key=lambda v: abs(v - z))] if trained else list(Z_EXACT.values()))
    assert ("the emulators of this redshift" in out["method"]) == trained and ("interpolated in the scale factor" in out["method"]) != trained
    v = out["validity"]
    assert v["accuracy"] == MB.ACCURACY_REDSHIFT and v["accuracy"] != MB.ACCURACY and v["record"] == MB.RECORD_REDSHIFT
    assert v["redshift"] == z and v["from_redshifts"] == out["from_redshifts"] and v["redshift_method"] == out["method"]
    assert v["limits"]["quoted_inside"] == MB.ACCURACY_LIMITS and "lg n = -6.031" in v["limits"]["extrapolation"]
    assert any("0.75" in t for t in v["limits"]["known_limits_of_the_threshold_emulators"])
    assert v["threshold_emulator"]["versions"] == v["inputs"]["versions"] and v["unvalidated_cells"] == "returned"
    assert v["status_labels"] == {int(k): t for k, t in MB.STATUS_LABELS.items()} and v["interpolant"] == MB.INTERPOLANT
    assert "hmf_dependency" not in out                                               # no entry of the recipe at this redshift
    # point values
    p = reg.predict("xi_hh_massbin", gravity, z, th, edges=EDGES, r=[3.0, 10.0, 40.0], allow_unvalidated=True)
    assert p["xi_hh"].shape == (nb, nb, 3) and p["r_edges"] is None and np.all(np.isfinite(p["xi_hh"]))


def test_edges_on_trained_samples_need_no_interpolation(reg, thetas):
    """With edges at the masses of trained samples the corners are the threshold emulator's own values at that redshift: the
    recipe must equal the four-corner difference of its cube at those samples (as tested at z = 0.25)."""
    th, z = thetas["LCDM"], 0.62
    art, hmf = reg.load("xi_hh_nbar_pt", "LCDM", z), reg.load("hmf", "LCDM", z)
    pick = np.array([4, 7, 12, 20])                                                  # four samples, densest first
    edges = np.asarray(hmf.mass_from_abundance(th, 10.0 ** art.lg_nbar[pick]), float)  # their masses, ascending
    out = reg.predict("xi_hh_massbin", "LCDM", z, th, edges=edges, allow_unvalidated=True)
    assert np.allclose(out["density_edge_coordinates"], art.lg_nbar[pick], atol=2e-5)
    cube = 1.0 + reg.predict("xi_hh_nbar_pt", "LCDM", z, th)["xi_hh"][np.ix_(pick, pick)]
    q_bin, _ = MB.mixed_difference(cube, 10.0 ** out["density_edge_coordinates"])
    assert np.allclose(out["xi_hh"], q_bin - 1.0, rtol=1e-3, atol=1e-5)


def test_default_edges_meet_the_extrapolation_sooner_at_high_redshift(reg, thetas):
    """The default edges are the same at every redshift, but a given mass is a sparser sample at higher redshift."""
    fid = [0.3089, 0.6774, 0.9667, 0.827914]
    n_ext = []
    for z in (0.25, Z_EXACT[0.50], Z_EXACT[0.75], 1.0):
        out = reg.predict("xi_hh_massbin", "LCDM", z, fid)
        assert np.array_equal(out["bin_edges"], MB.DEFAULT_EDGES) and out["xi_hh"].shape == (13, 13, 40)
        s, xi = out["status"], out["xi_hh"]
        assert np.all(np.isnan(xi[s >= 2])) and np.all(np.isfinite(xi[s < 2])) and np.all(np.diff(out["b_bin"]) > 0)
        n_ext.append(int(out["edge_extrapolated"].sum()))
    assert n_ext[0] == 0 and n_ext == sorted(n_ext) and n_ext[-1] >= 1               # at z = 1 the edge 10^14.1 is beyond the trained samples
    # the mass of the sparsest trained sample at the fiducial cosmology, as the documents quote it
    for k, want in ((0.50, 14.27), (0.75, 14.14), (1.00, 14.00)):
        hmf, art = reg.load("hmf", "LCDM", Z_EXACT[k]), reg.load("xi_hh_nbar_pt", "LCDM", Z_EXACT[k])
        assert abs(float(hmf.mass_from_abundance(fid, [10.0 ** art.lg_nbar[-1]], extrapolate="high")[0]) - want) < 0.006


# ------------------------------------------------------------------ z = 0.25 as before; the refusals
def test_z025_is_the_released_recipe(reg, thetas):
    th = thetas["LCDM"]
    a = reg.predict("xi_hh_massbin", "LCDM", 0.25, th)
    assert a["redshift"] == 0.25 and "from_redshifts" not in a and "method" not in a
    assert a["validity"]["accuracy"] == MB.ACCURACY == reg.entry("xi_hh_massbin", "LCDM", 0.25)["accuracy"]["statement"]
    assert a["validity"]["record"] == "analysis/xi_hh_massbin_plan_20261113_v1/REPORT.md" and "redshift" not in a["validity"]
    assert a["hmf_dependency"]["property"] == "hmf" and "mass_function" not in a["validity"]
    for z in (0.2538, 0.246, 0.2549):                                                # within the registry's tolerance of the label 0.25
        b = reg.predict("xi_hh_massbin", "LCDM", z, th)
        assert np.array_equal(a["xi_hh"], b["xi_hh"], equal_nan=True) and np.array_equal(a["b_bin"], b["b_bin"]) and b["redshift"] == 0.25
        assert b["validity"]["accuracy"] == MB.ACCURACY
    # the entries of the recipe are those of 2026-11-13 and nothing was added at another redshift
    for g in GRAVITIES:
        e = reg.entry("xi_hh_massbin", g, 0.25)
        assert e["kind"] == "derived" and [d["property"] for d in e["depends"]] == ["xi_hh_nbar_pt", "b_nbar_pt", "hmf"]
        for k in LABELS:
            assert reg.entry("xi_hh_massbin", g, k) is None


def test_refusals(reg, thetas):
    from haloemu.properties.pt_backbone import threshold_redshift as TZ
    from haloemu.registry import RECIPES_AT_REDSHIFT
    th = thetas["LCDM"]
    assert RECIPES_AT_REDSHIFT == ("xi_hh_massbin",)
    for z in (0.1, 0.2449, 1.0005, 1.01, 1.5):                                       # outside 0.25-1.00: the error of the threshold labels
        with pytest.raises(TZ.RedshiftNotServed, match="xi_hh_massbin is served from z = 0.25 to 1.0") as exc:
            reg.predict("xi_hh_massbin", "LCDM", z, th)
        assert isinstance(exc.value, FileNotFoundError) and isinstance(exc.value, ValueError)
    assert reg.predict("xi_hh_massbin", "LCDM", 1.0, th)["redshift"] == 1.0          # z = 1.00 itself is served
    # the other labels built on the threshold emulators stay at z = 0.25
    for lab in ("b_nbar", "xi_hh_nbar"):
        with pytest.raises(FileNotFoundError, match="released at z = 0.25 only"):
            reg.predict(lab, "LCDM", 0.6, th)
    # (the threshold velocity labels and the mass-bin velocity labels answer from 0.25 to 1.00 since 2026-12-21:
    # test_pt_velocity_zinterp.py, test_vel_massbin_redshift.py; outside the range they are refused)
    assert len(reg.load("vel_nbar_pt_m10", "LCDM", 0.6).from_redshifts) == 4
    for lab in ("vel_massbin_m10", "vel_massbin_c20", "vel_nbar_pt_m10"):
        with pytest.raises(FileNotFoundError):
            reg.predict(lab, "LCDM", 1.5, th)
    with pytest.raises(NotImplementedError):
        reg.predict("xi_hh_massbin", "LCDM", 0.6, th, return_var=True)
    with pytest.raises(ValueError):                                                  # one cosmology per call
        reg.predict("xi_hh_massbin", "LCDM", 0.6, [th, th])
    with pytest.raises(ValueError, match="log10M outside"):                          # below the trained masses of the mass function
        reg.predict("xi_hh_massbin", "LCDM", 0.6, th, edges=[12.4, 12.8])
    with pytest.raises(ValueError, match="below the sparsest density served"):       # an edge sparser than lg n = -7.5
        reg.predict("xi_hh_massbin", "LCDM", 0.6, th, edges=[14.0, 15.2])
    with pytest.raises(ValueError):                                                  # a theta outside the training design
        reg.predict("xi_hh_massbin", "LCDM", 0.6, [0.5, 0.7, 0.965, 0.8])


def test_registry_without_the_new_entries(tmp_path):
    """Where the emulators of the other redshifts are not released, another redshift is reported missing as it always was."""
    scratch = Registry(root=str(tmp_path))
    with pytest.raises(FileNotFoundError, match="no artifact for xi_hh_nbar_pt/LCDM/z0.60"):
        scratch.predict("xi_hh_massbin", "LCDM", 0.6, [0.3, 0.7, 0.965, 0.8])
    with pytest.raises(FileNotFoundError, match="no artifact for xi_hh_nbar_pt/LCDM/z1.50"):
        scratch.predict("xi_hh_massbin", "LCDM", 1.5, [0.3, 0.7, 0.965, 0.8])
