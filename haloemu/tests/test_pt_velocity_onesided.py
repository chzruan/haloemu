"""The one-sided velocities of halo pairs (2026-12-22): ``vel_nbar_pt_onesided_share`` (trained) and ``vel_nbar_pt_onesided``
(the recipe w[i, j] = -m10[i, j] * share[i, j] on ``vel_nbar_pt_m10``), LCDM and fRn1, z = 0.25. Released by
haloemu/campaigns/pt_velocity_onesided_release_20261222.py; record analysis/onesided_velocity_emulator_20261222_v1/.

Light (the table emulator, no CAMB): the entries and what they record, the stored reference reproduced, the algebra (the two
one-sided velocities add up to minus m10, the shares of the two members add up to one), the linear-theory limit of the share,
the marks, the rule for cells without a trained value (``fill``), the refusals and the stored objects.
"""
import hashlib
import os
import pickle

import numpy as np
import pytest

from haloemu.properties.pt_backbone import onesided as OS
from haloemu.registry import Registry, artifact_path

Z = 0.25
GRAVITIES = ("LCDM", "fRn1")
FID = (0.3089, 0.6774, 0.9667, 0.827914)
THETA = {"LCDM": FID, "fRn1": (*FID, -5.0)}
REFERENCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference_pt_velocity_onesided.npz")


@pytest.fixture(scope="module")
def reg():
    registry = Registry()
    if any(registry.entry(lab, g, Z) is None for lab in (OS.LABEL, OS.SHARE_LABEL, OS.M10_LABEL, "tabemu_pt") for g in GRAVITIES):
        pytest.skip("the one-sided velocities are not released in this checkout")
    return registry


@pytest.fixture(scope="module")
def ref():
    with np.load(REFERENCE) as d:
        return {k: d[k] for k in d.files}


@pytest.fixture(scope="module")
def fid(reg):
    return {g: reg.predict(OS.LABEL, g, Z, THETA[g]) for g in GRAVITIES}


def test_entries(reg):
    for g in GRAVITIES:
        share, recipe = reg.entry(OS.SHARE_LABEL, g, Z), reg.entry(OS.LABEL, g, Z)
        assert share["kind"] == "trained" and recipe["kind"] == "derived"
        assert share["artifact_class"].endswith("onesided.OnesidedShareEmulator") and share.get("meta_sha256")
        deps = {d["property"]: d for d in recipe["depends"]}
        assert set(deps) == {OS.M10_LABEL, OS.SHARE_LABEL}
        assert deps[OS.SHARE_LABEL]["pinned_sha256"] == share["sha256"]
        assert deps[OS.M10_LABEL]["pinned_sha256"] == reg.entry(OS.M10_LABEL, g, Z)["sha256"]
        for e in (share, recipe):
            assert e["accuracy"]["record"].startswith(OS.RECORD) and e["accuracy"]["limits"]


def test_stored_object(reg):
    for g in GRAVITIES:
        obj = reg.load(OS.SHARE_LABEL, g, Z)
        assert isinstance(obj, OS.OnesidedShareEmulator) and obj.gravity == g and obj.version == OS.VERSION
        assert obj.share_sha256 == OS.TRAINED_SHA256[g] == hashlib.sha256(obj.share_npz).hexdigest()
        raw = open(artifact_path(OS.SHARE_LABEL, g, Z), "rb").read()
        stored = pickle.loads(raw)
        assert stored.__dict__["_parsed"] is None                          # the fitted object is rebuilt from the bytes on first use
        assert stored.share_npz == obj.share_npz and len(raw) < len(obj.share_npz) + 100_000   # the trained file is held once
        assert obj.r.size == 59 and obj.lg_nbar.size == 28 and obj.lg_nbar_trained.size == 33
        assert np.all(np.diff(obj.lg_nbar_trained) < 0)                    # densest first
        assert np.allclose(obj.lg_nbar, reg.load(OS.M10_LABEL, g, Z).lg_nbar, rtol=0, atol=OS.LEVEL_SNAP_DEX)
        assert obj.meta["trained_file"]["sha256"] == OS.TRAINED_SHA256[g]
        assert len(obj.theta_lo) == len(obj.theta_keys) == (4 if g == "LCDM" else 5)


def test_reference(reg, ref):
    """What the release recorded is what the labels return now: the share bit for bit, w to rounding."""
    mix = ref["mix_lg_nbar"].tolist()
    n = 0
    for key in (k for k in ref if k.endswith("/theta")):
        g, name, _ = key.split("/")
        for call, kw in (("default", {}), ("mix", {"lg_nbar": mix})):
            s = reg.predict(OS.SHARE_LABEL, g, Z, ref[key], **kw)
            o = reg.predict(OS.LABEL, g, Z, ref[key], **kw)
            assert np.array_equal(s["cube"], ref[f"{g}/{name}/{call}/share"], equal_nan=True)
            assert np.allclose(o["w"], ref[f"{g}/{name}/{call}/w"], rtol=0, atol=1e-9, equal_nan=True)
            n += 1
    assert n == 12
    assert np.array_equal(reg.predict(OS.SHARE_LABEL, "LCDM", Z, FID, lg_nbar=mix)["levels"], ref["mix_levels"])


def test_algebra_and_marks(reg, fid):
    for g in GRAVITIES:
        o = fid[g]
        m = reg.predict(OS.M10_LABEL, g, Z, THETA[g])
        w, s, pi, pj = o["w"], o["share"], o["pair_i"], o["pair_j"]
        assert w.shape == (28, 28, 59) and s.shape == w.shape and o["m10"].shape == (406, 59)
        assert np.array_equal(o["m10"], m["m10"], equal_nan=True)
        assert np.array_equal(o["lg_nbar"], m["lg_nbar"]) and np.array_equal(pi, m["pair_i"]) and np.array_equal(pj, m["pair_j"])
        assert np.array_equal(o["levels"], m["levels"])
        ok = np.isfinite(w)
        assert np.allclose((w + np.swapaxes(w, 0, 1))[ok], -np.asarray(m["cube"])[ok], rtol=0, atol=1e-10)
        assert np.allclose((s + np.swapaxes(s, 0, 1))[np.isfinite(s)], 1.0, rtol=0, atol=1e-14)
        d = np.arange(28)
        assert np.all(s[d, d] == 0.5)
        assert np.array_equal(o["w_first"], w[pi, pj], equal_nan=True) and np.array_equal(o["w_second"], w[pj, pi], equal_nan=True)
        # w is empty exactly where m10 or the share is; the share is never empty where one sample is paired with itself
        assert np.array_equal(~np.isfinite(o["w_first"]), ~np.isfinite(o["m10"]) | o["no_share"])
        assert not o["no_share"][pi == pj].any() and o["filled_share"].any() and not (o["filled_share"] & o["no_share"]).any()
        assert o["validity"]["cells"]["with_a_value"] == int(np.isfinite(o["w_first"]).sum()) > 20000
        assert np.all((s > 0) & (s < 1) | ~np.isfinite(s))                  # a share, also where the rule built it
        assert o["units"] == "km/s" and o["redshift"] == Z and o["gravity"] == g
        # infall: both members move towards each other beyond 5 Mpc/h; of two samples at least 0.4 dex apart in density the
        # member of the denser (less massive) one is the faster
        far = o["r"] > 5.0
        apart = (pj - pi) >= 4
        assert np.nanmin(o["w_first"][:, far]) > 0 and np.nanmin(o["w_second"][:, far]) > 0
        assert np.nanmin((o["w_first"] - o["w_second"])[apart][:, (o["r"] > 5) & (o["r"] < 60)]) > 0


def test_linear_theory_limit(fid):
    """Beyond 30 Mpc/h the share is the partner's part of the summed bias, b_j / (b_i + b_j), to about 0.01."""
    for g in GRAVITIES:
        o = fid[g]
        b = np.asarray(o["b1E"])
        lin = b[None, :] / (b[:, None] + b[None, :])
        band = (o["r"] > 30) & (o["r"] < 100)
        got = np.nanmean(o["share"][:, :, band], axis=2)
        assert np.nanmax(np.abs(got - lin)) < 0.015, g


def test_measured_values(reg):
    """The reference numbers of halocat's data note (LCDM fiducial run, boxes 6-100): samples N = 18,623 and 852,903,
    8.89-9.98 Mpc/h, 86.27 and 296.55 km/s."""
    lg = reg.load(OS.SHARE_LABEL, "LCDM", Z).lg_nbar_trained            # halocat's levels 13 and 30 are entries 19 and 2
    o = reg.predict(OS.LABEL, "LCDM", Z, FID, lg_nbar=[lg[2], lg[19]])
    assert abs(o["r_edges"][25] - 8.89) < 0.01
    assert abs(o["w"][1, 0, 25] / 86.27 - 1) < 0.01 and abs(o["w"][0, 1, 25] / 296.55 - 1) < 0.01


def test_default_is_the_28_samples(reg, fid):
    for g in GRAVITIES:
        lg = reg.load(OS.SHARE_LABEL, g, Z).lg_nbar
        o = reg.predict(OS.LABEL, g, Z, THETA[g], lg_nbar=lg.tolist())
        assert np.array_equal(o["w"], fid[g]["w"], equal_nan=True)
        assert np.array_equal(o["levels"], np.arange(32, 4, -1))


def test_order_of_samples(reg):
    """Samples come back in the order asked for; exchanging two exchanges the members."""
    lg = reg.load(OS.SHARE_LABEL, "fRn1", Z).lg_nbar_trained
    a = reg.predict(OS.LABEL, "fRn1", Z, THETA["fRn1"], lg_nbar=[lg[3], lg[30]])
    b = reg.predict(OS.LABEL, "fRn1", Z, THETA["fRn1"], lg_nbar=[lg[30], lg[3]])
    assert np.array_equal(a["w"][0, 1], b["w"][1, 0], equal_nan=True) and np.array_equal(a["w"][1, 0], b["w"][0, 1], equal_nan=True)
    assert np.array_equal(a["levels"], [29, 2]) and "beyond_validated" in a


def test_fill(reg, fid):
    """Cells without a trained value: built from cells with a dense partner by default, NaN with fill=False."""
    for g in GRAVITIES:
        o, n = fid[g], reg.predict(OS.LABEL, g, Z, THETA[g], fill=False)
        assert o["validity"]["fill"]["used"] and not n["validity"]["fill"]["used"] and not n["filled_share"].any()
        assert np.array_equal(o["filled_share"], n["no_share"] & ~o["no_share"])      # the filled cells had no share
        same = ~o["filled_share"]
        assert np.array_equal(o["w_first"][same], n["w_first"][same], equal_nan=True)  # trained cells are not touched
        assert np.isfinite(o["w_first"]).sum() > np.isfinite(n["w_first"]).sum()
        # from 2.5 Mpc/h every cell m10 serves has a one-sided velocity
        far = o["r_edges"][:-1] >= 2.5
        assert np.array_equal(np.isfinite(o["w_first"][:, far]), np.isfinite(o["m10"][:, far]))
    # the rule itself: exact for a share that follows odds[i, j] = b_j / b_i
    b = np.linspace(1.0, 5.0, 33)[::-1]                                      # halocat order: sample 0 the most biased
    exact = np.repeat((b[None, :] / (b[:, None] + b[None, :]))[:, :, None], 4, axis=2)
    holes = exact.copy()
    holes[:8, :8] = np.nan                                                   # pairs of two rare samples lack a value
    holes[np.arange(8), np.arange(8)] = 0.5
    filled, mark = OS.fill_share(holes)
    assert np.allclose(filled, exact, rtol=1e-12) and mark.sum() == (64 - 8) * 4


def test_refusals(reg):
    th = THETA["LCDM"]
    with pytest.raises(FileNotFoundError, match="z = 0.25 only"):
        reg.predict(OS.LABEL, "LCDM", 0.5054, th)
    with pytest.raises(FileNotFoundError):
        reg.predict(OS.SHARE_LABEL, "LCDM", 0.5054, th)
    with pytest.raises(ValueError, match="not interpolated in density"):
        reg.predict(OS.LABEL, "LCDM", Z, th, lg_nbar=[-3.05, -4.0])
    with pytest.raises(ValueError, match="sparsest density"):
        reg.predict(OS.SHARE_LABEL, "LCDM", Z, th, lg_nbar=[-7.5])
    with pytest.raises(ValueError):
        reg.predict(OS.SHARE_LABEL, "LCDM", Z, (0.5, 0.7, 0.96, 0.8))
    with pytest.raises(ValueError):
        reg.predict(OS.LABEL, "fRn1", Z, (*FID, -3.5))
    with pytest.raises(ValueError):
        reg.predict(OS.SHARE_LABEL, "fRn1", Z, FID)                         # fRn1 needs five parameters
    with pytest.raises(NotImplementedError):
        reg.predict(OS.LABEL, "LCDM", Z, th, return_var=True)
    with pytest.raises(NotImplementedError):
        reg.predict(OS.SHARE_LABEL, "LCDM", Z, th, return_var=True)
    with pytest.raises(TypeError, match="lg_nbar"):
        reg.predict(OS.LABEL, "LCDM", Z, th, pairs=(0, 1))
    with pytest.raises(TypeError, match="unknown keyword"):
        reg.predict(OS.LABEL, "LCDM", Z, th, edges=[13.0, 13.5])
    with pytest.raises(TypeError):
        reg.predict(OS.LABEL, "LCDM", Z, th, hold=True)                     # the fill of the first version
    with pytest.raises(ValueError, match="finite"):
        reg.predict(OS.SHARE_LABEL, "LCDM", Z, th, lg_nbar=[float("nan")])
    with pytest.raises(ValueError, match="ONE cosmology"):
        reg.predict(OS.SHARE_LABEL, "LCDM", Z, [th, th])


def test_named_theta_and_m10_keywords(reg, fid):
    named = dict(zip(("Omega_m", "h", "n_s", "S_8"), FID))
    assert np.array_equal(reg.predict(OS.LABEL, "LCDM", Z, named)["w"], fid["LCDM"]["w"], equal_nan=True)
    plain = reg.predict(OS.LABEL, "LCDM", Z, FID, far_line=False)           # m10 without its large-scale correction
    m = reg.predict(OS.M10_LABEL, "LCDM", Z, FID, far_line=False)
    assert np.array_equal(plain["m10"], m["m10"], equal_nan=True)
    assert np.array_equal(plain["share"], fid["LCDM"]["share"], equal_nan=True)


# ---------------------------------------------------------------------------------------------- the second moments, the mass bins
MASSBIN = "vel_massbin_onesided"


@pytest.fixture(scope="module")
def reg2(reg):
    if any(reg.entry(lab, g, Z) is None for lab in (OS.SECOND_LABEL, MASSBIN, "xi_hh_nbar_pt", "hmf") for g in GRAVITIES):
        pytest.skip("the one-sided second moments and mass bins are not released in this checkout")
    return reg


def test_second_entries_and_object(reg2):
    for g in GRAVITIES:
        e, mb = reg2.entry(OS.SECOND_LABEL, g, Z), reg2.entry(MASSBIN, g, Z)
        assert e["kind"] == "trained" and mb["kind"] == "derived" and e.get("meta_sha256")
        assert {d.get("property") for d in e["depends"] if "property" in d} == {OS.TABLES_LABEL, OS.M10_LABEL, OS.SHARE_LABEL}
        assert {d["property"] for d in mb["depends"]} == {OS.M10_LABEL, OS.SHARE_LABEL, OS.SECOND_LABEL, "xi_hh_nbar_pt", "hmf"}
        assert all(len(d.get("pinned_sha256", "")) == 64 for d in mb["depends"])
        obj = reg2.load(OS.SECOND_LABEL, g, Z)
        assert isinstance(obj, OS.OnesidedSecondEmulator)
        assert obj.npz_sha256 == {m: OS.SECOND_TRAINED_SHA256[m, g] for m in OS.SECOND_MOMENTS}
        stored = pickle.loads(open(artifact_path(OS.SECOND_LABEL, g, Z), "rb").read())
        assert stored.__dict__["_parsed"] is None and stored.__dict__["_registry"] is None
        with pytest.raises(RuntimeError, match="through the"):
            stored.predict(THETA[g])                                         # the linear variance comes from the registry
        assert "NOT YET" not in str(mb["accuracy"]) + str(e["accuracy"]) + str(reg2.entry(OS.SHARE_LABEL, g, Z)["accuracy"])
        tables = obj.meta["accuracy_tables"]
        assert set(tables) >= {"LCDM", "F5", "F6", "left_out"} and "bins of three samples (about 0.2 dex)" in obj.meta["massbin_accuracy_tables"]
        assert reg2.load(OS.SHARE_LABEL, g, Z).meta["accuracy_tables"]["LCDM"]["w"]


def test_second_reference_and_physics(reg2, ref):
    for g, name in (("LCDM", "fid"), ("fRn1", "F5")):
        o = reg2.predict(OS.SECOND_LABEL, g, Z, ref[f"{g}/{name}/theta"])
        w = reg2.predict(OS.LABEL, g, Z, ref[f"{g}/{name}/theta"])["w"]
        for m in OS.SECOND_MOMENTS:
            assert o[m].shape == (28, 28, 59)
            assert np.allclose(o[m], ref[f"{g}/{name}/second/{m}"], rtol=1e-12, atol=0, equal_nan=True)
            assert np.array_equal(np.isnan(o[m]), o["not_emulated"])
            assert np.all(o[m][np.isfinite(o[m])] > 0)
        ok = np.isfinite(o["par"]) & np.isfinite(w) & (o["r"] > 2.1)[None, None, :]
        assert np.all((o["par"] - w ** 2)[ok] > 0)                           # a variance along the pair
        # the member is the FIRST index: near a massive partner the lighter halo moves fast along the pair, the massive one
        # does not (samples 2 and 19 of the 28: lg n = -3.10 and -4.76; 8.9-10.0 Mpc/h; measured 450 and 336 km/s at LCDM)
        light_near_heavy, heavy_near_light = np.sqrt(o["par"][2, 19, 25]), np.sqrt(o["par"][19, 2, 25])
        assert light_near_heavy > 1.25 * heavy_near_light
        if g == "LCDM":
            assert abs(light_near_heavy / 450.0 - 1) < 0.02 and abs(heavy_near_light / 336.0 - 1) < 0.02
        assert o["perp"][2, 19, 25] > o["perp"][19, 2, 25]
        far = o["r"] > 100
        # far from the partner: the same along and across the pair, and the same whatever the partner
        assert np.nanmax(np.abs(o["par"][:, :, far] / o["perp"][:, :, far] - 1)) < 0.03
        assert np.nanmax(np.abs(o["par"][:, :, far] / o["par"][:, :1, far] - 1)) < 0.03
        assert 0.6 < np.nanmedian(o["perp"][:, :, far]) / o["S_linear"] < 1.1  # near the linear-theory velocity variance
        n = reg2.predict(OS.SECOND_LABEL, g, Z, ref[f"{g}/{name}/theta"], fill=False)
        assert o["filled"].any() and not n["filled"].any() and np.array_equal(o["filled"], n["not_emulated"] & ~o["not_emulated"])
        assert np.array_equal(o["par"][~o["filled"]], n["par"][~o["filled"]], equal_nan=True)
    # the rule for par and perp: exact for moments that follow its form
    rng = np.random.default_rng(1)
    a, c, sh = 1.0 + rng.random(33), rng.random(33), np.full((33, 33, 3), 0.5)
    w = np.zeros((33, 33, 3))
    exact = np.repeat((a[:, None] + c[None, :])[:, :, None], 3, axis=2)      # member's own part + partner's part
    holes = exact.copy()
    holes[:6, :6] = np.nan
    par, perp, mark = OS.fill_second(holes, holes, sh, w)
    assert np.allclose(par, exact, rtol=1e-12) and mark.sum() == 36 * 3
    assert np.allclose(perp[6:, 6:], exact[6:, 6:]) and np.all(np.isfinite(perp))
    with pytest.raises(ValueError, match="not interpolated in density"):
        reg2.predict(OS.SECOND_LABEL, "LCDM", Z, FID, lg_nbar=[-3.05])
    with pytest.raises(NotImplementedError):
        reg2.predict(OS.SECOND_LABEL, "LCDM", Z, FID, return_var=True)
    with pytest.raises(FileNotFoundError):
        reg2.predict(OS.SECOND_LABEL, "LCDM", 0.5054, FID)


def test_massbin_reference_and_consistency(reg2, ref):
    for g, name in (("LCDM", "fid"), ("fRn1", "F5")):
        th = ref[f"{g}/{name}/theta"]
        o = reg2.predict(MASSBIN, g, Z, th)
        for k in ("w", "par", "perp", "N_bin"):
            assert np.allclose(o[k], ref[f"{g}/{name}/massbin/{k}"], rtol=1e-10, atol=0, equal_nan=True), (g, k)
        assert o["w"].shape == (13, 13, 59) and np.array_equal(o["bin_edges"], np.round(np.arange(12.8, 14.1 + 1e-9, 0.1), 6))
        assert np.allclose(o["N_bin"], np.swapaxes(o["N_bin"], 0, 1), rtol=1e-12, atol=0)       # pair weights are symmetric
        ok = np.isfinite(o["w"]) & np.isfinite(o["par"]) & np.isfinite(o["perp"])
        far = o["r_edges"][:-1] >= 2.2                                        # from there every cell with pairs has a value
        assert np.array_equal(~ok[:, :, far], o["weight_nonpositive"][:, :, far]) and not o["no_value"][:, :, far].any()
        assert np.array_equal(~ok, o["weight_nonpositive"] | o["no_value"]) and o["no_value"].any()
        assert not (o["inside_r_min"] & ~o["weight_nonpositive"]).any()
        assert np.all(o["var_par"][ok & (o["r"] > 2.1)[None, None, :]] > 0)
        assert not (o["par_not_positive"] | o["perp_not_positive"])[:, :, ~o["small_r"]].any() and o["small_r"].sum() == 13
        assert np.array_equal(o["var_par_negative"], np.isfinite(o["var_par"]) & (o["var_par"] < 0))
        # its mean pairwise velocity is that of vel_massbin_m10 (the same conversion on the released m10)
        m = reg2.predict("vel_massbin_m10", g, Z, th)["m10"]
        both = np.isfinite(m) & np.isfinite(o["m10"])
        assert both.sum() > 5000 and np.max(np.abs(o["m10"][both] / m[both] - 1)) < 1e-3
        # the member of the lighter bin is the faster one
        a, b = np.triu_indices(13, 3)
        band = (o["r"] > 5) & (o["r"] < 60)
        assert np.nanmin((o["w"][a, b] - o["w"][b, a])[:, band]) > 0


def test_massbin_sums_to_the_threshold_sample(reg2):
    """With an open top bin the bins partition every halo above the lowest edge: their pair-weighted sums add up to the
    threshold sample's (the differencing loses nothing)."""
    from haloemu.properties import vel_massbin_onesided as VMO
    g, th = "LCDM", np.asarray(FID)
    arts = [reg2.load(k, g, Z) for k in (OS.M10_LABEL, OS.SHARE_LABEL, OS.SECOND_LABEL, "xi_hh_nbar_pt")]
    inp = VMO.node_inputs(*arts, th)
    nodes = inp["nodes"]
    dens = np.r_[nodes[[3, 9, 10, 17, 26]] - np.array([0.0, 0.02, 0.0, 0.05, 0.0]), -np.inf]    # on and between the samples
    o = VMO.convert(*arts, None, th, density_edges=dens)
    far = o["r"] > 8.0                                                      # no pair inside its minimum separation there
    n0 = 10.0 ** dens[0]
    assert np.allclose(o["N_bin"].sum(axis=(0, 1))[far], (n0 * n0 * inp["q"][3, 3])[far], rtol=1e-10)
    for k in ("w", "par", "perp"):
        total = np.nansum(o["N_bin"] * o[k], axis=(0, 1))
        assert np.allclose(total[far], (n0 * n0 * inp["q"][3, 3] * inp[k][3, 3])[far], rtol=1e-9), k
    assert o["open_top_bin"] and o["w"].shape == (5, 5, 59) and np.isnan(o["bin_edges"]).all()


def test_massbin_edges_and_refusals(reg2):
    th = THETA["fRn1"]
    o = reg2.predict(MASSBIN, "fRn1", Z, th, edges=[13.0, 13.5, 14.0, 14.5, np.inf])
    assert o["w"].shape == (4, 4, 59) and o["open_top_bin"] and np.all(np.diff(o["n_bin"]) < 0)
    assert o["edge_beyond_trained_m10"].tolist() == [False, False, False, True, True]
    nf = reg2.predict(MASSBIN, "fRn1", Z, th, edges=[13.0, 13.5, 14.0, 14.5, np.inf], fill=False)
    assert np.isnan(nf["w"]).sum() > np.isnan(o["w"]).sum() and o["filled_corner"].any() and not nf["filled_corner"].any()
    assert o["validity"]["accuracy"]["tables"] and "impossible_values" in o["validity"]["accuracy"]
    with pytest.raises(ValueError, match="sparsest density"):
        reg2.predict(MASSBIN, "LCDM", Z, FID, edges=[13.0, 15.3])
    with pytest.raises(ValueError):
        reg2.predict(MASSBIN, "LCDM", Z, FID, edges=[12.0, 13.0])
    with pytest.raises(ValueError, match="strictly ascending"):
        reg2.predict(MASSBIN, "LCDM", Z, FID, edges=[13.5, 13.0])
    with pytest.raises(ValueError, match="not both"):
        reg2.predict(MASSBIN, "LCDM", Z, FID, edges=[13.0, 13.5], density_edges=[-3.5, -4.0])
    with pytest.raises(FileNotFoundError, match="z = 0.25 only"):
        reg2.predict(MASSBIN, "LCDM", 0.7482, FID)
    with pytest.raises(NotImplementedError):
        reg2.predict(MASSBIN, "LCDM", Z, FID, return_var=True)


# ---------------------------------------------------------------------------------------------- beyond the sparsest trained sample
def test_continued_samples(reg2):
    """Samples sparser than lg n = -6.031 (to -7.38): the measured continuation."""
    from haloemu.properties.pt_backbone import onesided_continuation_table_v1 as CT
    assert CT.C_ODDS.shape == (2, 59) and abs(CT.LG_NBAR_EDGE + 6.0309) < 1e-3 and OS.LGN_CONTINUED_MIN == -7.38
    for g in GRAVITIES:
        th = THETA[g]
        lg = [-3.100, -4.760, -6.031, -6.035, -6.6, -7.38]
        o = reg2.predict(OS.LABEL, g, Z, th, lg_nbar=lg)
        s2 = reg2.predict(OS.SECOND_LABEL, g, Z, th, lg_nbar=lg)
        assert o["continued"].tolist() == [False, False, False, True, True, True] and o["levels"].tolist() == [30, 13, 0, -1, -1, -1]
        assert o["w"].shape == (6, 6, 59) and s2["par"].shape == (6, 6, 59) and s2["continued"].tolist() == o["continued"].tolist()
        m = reg2.predict(OS.M10_LABEL, g, Z, th, lg_nbar=o["lg_nbar"].tolist())   # trained samples at their own densities
        ok = np.isfinite(o["w"])
        assert np.allclose((o["w"] + np.swapaxes(o["w"], 0, 1))[ok], -np.asarray(m["cube"])[ok], rtol=0, atol=1e-9)   # the sum rule holds
        far = (o["r"] > 5) & (o["r"] < 100)
        # just beyond the edge the continued sample joins the sparsest trained one (dense partner): to a few per cent, not
        # exactly, because the continued sample is built by the rule and the trained one is not
        for x in (o["w"], s2["par"], s2["perp"]):
            assert np.nanmax(np.abs(x[3, 0, far] / x[2, 0, far] - 1)) < 0.04 and np.nanmax(np.abs(x[0, 3, far] / x[0, 2, far] - 1)) < 0.04
        # rarer haloes move more slowly towards a light partner, and pull it harder (5-30 Mpc/h: further out the differences
        # are smaller than the step at the trained edge)
        near = (o["r"] > 5) & (o["r"] < 30)
        assert np.all(o["w"][5, 0, near] < o["w"][4, 0, near]) and np.all(o["w"][4, 0, near] < o["w"][2, 0, near])
        assert np.all(o["w"][0, 5, near] > o["w"][0, 4, near]) and np.all(o["w"][0, 4, near] > o["w"][0, 2, near])
        assert np.all(s2["par"][0, 5, (o["r"] > 5) & (o["r"] < 30)] > s2["par"][0, 2, (o["r"] > 5) & (o["r"] < 30)])
        assert np.all(np.isfinite(s2["par"][3:, :, far])) and np.all(s2["par"][3:, :, far] > 0) and np.all(s2["perp"][3:, :, far] > 0)
        assert o["validity"]["continuation"]["samples_continued"] == 3 and o["validity"]["continuation"]["limits"]
        with pytest.raises(ValueError, match="sparsest"):
            reg2.predict(OS.LABEL, g, Z, th, lg_nbar=[-3.100, -7.6])
        with pytest.raises(ValueError, match="extrapolate=False"):
            reg2.predict(OS.SHARE_LABEL, g, Z, th, lg_nbar=[-3.100, -6.5], extrapolate=False)
        with pytest.raises(ValueError, match="extrapolate=False"):
            reg2.predict(OS.SECOND_LABEL, g, Z, th, lg_nbar=[-3.100, -6.5], extrapolate=False)
    # a sample asked for alone or among others is the same sample
    a = reg2.predict(OS.SECOND_LABEL, "LCDM", Z, FID, lg_nbar=[-3.100, -6.6])
    b = reg2.predict(OS.SECOND_LABEL, "LCDM", Z, FID, lg_nbar=[-6.9, -6.6, -4.760, -3.100])
    assert np.allclose(a["par"][1, 0], b["par"][1, 3], rtol=1e-12, equal_nan=True) and np.allclose(a["perp"][0, 1], b["perp"][3, 1], rtol=1e-12, equal_nan=True)


def test_massbin_above_the_trained_samples(reg2):
    o = reg2.predict(MASSBIN, "LCDM", Z, FID, edges=[13.0, 14.0, 14.4, 14.6, 14.8, 15.0, np.inf])
    assert o["w"].shape == (6, 6, 59) and o["edge_continued"].tolist() == [False, False, False, True, True, True, True]
    assert o["continued_corner"].any() and not o["continued_corner"][:2, :2].any() and np.all(np.diff(o["n_bin"]) < 0)
    far = (o["r"] > 5) & (o["r"] < 100)
    assert np.all(np.isfinite(o["w"][:, :, far])) and np.all(o["par"][:, :, far] > 0) and np.all(o["perp"][:, :, far] > 0)
    near = (o["r"] > 5) & (o["r"] < 30)
    assert np.all(np.diff(o["w"][0][:, near], axis=0) > 0)                # a light halo falls faster towards a heavier bin
    assert np.all(np.diff(o["w"][:, 0][:, near], axis=0) < 0)             # and a heavier halo moves less towards it
    m = reg2.predict("vel_massbin_m10", "LCDM", Z, FID, edges=[13.0, 14.0, 14.4, 14.6, 14.8, 15.0])["m10"]
    both = np.isfinite(m) & np.isfinite(o["m10"][:5, :5]) & far[None, None, :]
    assert np.max(np.abs(o["m10"][:5, :5][both] / m[both] - 1)) < 5e-3    # the same m10 as vel_massbin_m10, continued edges too
    assert o["validity"]["continuation"]["edges_continued"] == 3
    with pytest.raises(ValueError, match="sparsest density"):
        reg2.predict(MASSBIN, "LCDM", Z, FID, edges=[13.0, 15.3])


def test_continuation_accuracy_of_three_runs(reg2):
    """The continuation's test at LCDM, F5 and F6 is returned with every result that uses it."""
    o = reg2.predict(MASSBIN, "fRn1", Z, THETA["fRn1"], edges=[13.0, 14.0, 14.8])
    acc = o["validity"]["continuation"]["accuracy"]
    assert {"threshold", "massbin", "F5", "F6", "measured_ratio"} <= set(acc)
    for suite in ("F5", "F6"):
        assert {"w", "par", "perp", "part_m10", "part_share"} <= set(acc[suite]["threshold"]) and "w" in acc[suite]["massbin"]
        assert set(acc["measured_ratio"][suite]) >= {"odds", "var_m", "var_p", "perp_m", "perp_p"}
    s = reg2.predict(OS.LABEL, "fRn1", Z, THETA["fRn1"], lg_nbar=[-3.100, -6.6])["validity"]["continuation"]
    assert {"F5", "F6", "measured_ratio"} <= set(s["accuracy"]) and any("F5" in t and "F6" in t for t in s["limits"])


def test_continued_second_moments_follow_their_tables(reg2):
    """Review of 2026-12-23: the four tables of the second moments are each used for the right member. With all nine dense
    reference samples as partners, the mean variance of a continued member over them is the edge sample's times the table
    var_m, and the mean variance of the dense members with a partner in it the edge's times var_p (exact by construction);
    perp the same to a few per cent. The two tables differ by tens of per cent at small separations, so an exchange fails."""
    from haloemu.properties.pt_backbone import onesided_continuation_table_v1 as CT
    for g in GRAVITIES:
        trained = np.asarray(reg2.load(OS.SHARE_LABEL, g, Z).lg_nbar_trained, float)
        ref = sorted((float(trained[np.argmin(np.abs(trained - x))]) for x in trained[np.argsort(trained)[::-1]][2:11]), reverse=True)
        edge, d = float(trained.min()), 1.0
        assert abs(edge - CT.LG_NBAR_EDGE) < 2e-3 and len(set(ref)) == 9 and -3.90 < min(ref) and max(ref) < -3.05
        lg = ref + [edge, edge - d]
        w = reg2.predict(OS.LABEL, g, Z, THETA[g], lg_nbar=lg, allow_unvalidated=True)["w"]      # the tables reach inside 3.5 Mpc/h
        s2 = reg2.predict(OS.SECOND_LABEL, g, Z, THETA[g], lg_nbar=lg, allow_unvalidated=True)
        var, perp, r = s2["par"] - w ** 2, s2["perp"], s2["r"]
        use = r > 2.6
        k = np.arange(9)
        ratio = {name: np.exp(getattr(CT, "C_" + name.upper())[0] * d + getattr(CT, "C_" + name.upper())[1] * d ** 2) for name in
                 ("var_m", "var_p", "perp_m", "perp_p")}
        got = {"var_m": var[10][k].mean(axis=0) / var[9][k].mean(axis=0), "var_p": var[k, 10].mean(axis=0) / var[k, 9].mean(axis=0),
               "perp_m": perp[10][k].mean(axis=0) / perp[9][k].mean(axis=0), "perp_p": perp[k, 10].mean(axis=0) / perp[k, 9].mean(axis=0)}
        assert np.allclose(got["var_m"][use], ratio["var_m"][use], rtol=1e-9) and np.allclose(got["var_p"][use], ratio["var_p"][use], rtol=1e-9)
        assert np.max(np.abs(got["perp_m"][use] / ratio["perp_m"][use] - 1)) < 0.02
        assert np.max(np.abs(got["perp_p"][use] / ratio["perp_p"][use] - 1)) < 0.05
        # the physics the tables hold: a ten times rarer sample is colder itself and heats a light halo next to it
        far, near = (r > 10) & (r < 100), (r > 2.6) & (r < 3.2)
        assert np.all(got["var_m"][far] < 0.99) and np.all(got["var_m"][far] > 0.85) and np.all(got["var_p"][near] > 1.5)
        assert np.max(np.abs(ratio["var_p"][near] / ratio["var_m"][near] - 1)) > 0.5       # so the two cannot be exchanged unnoticed


def test_continued_samples_are_blank_inside_3p5(reg2):
    """USER 2026-12-23 ("blank inside 3.5 Mpc/h"): a pair with a continued sample, and a mass-bin cell built with one, is NaN in
    the shells centred inside 3.5 Mpc/h unless ``allow_unvalidated=True``; every other number is unchanged, and so are the
    share, m10 and the pair weights."""
    lg = [-3.100, -6.031, -6.6]
    for g in GRAVITIES:
        th = THETA[g]
        o, oa = (reg2.predict(OS.LABEL, g, Z, th, lg_nbar=lg, allow_unvalidated=a) for a in (False, True))
        s, sa = (reg2.predict(OS.SECOND_LABEL, g, Z, th, lg_nbar=lg, allow_unvalidated=a) for a in (False, True))
        inner = o["r"] < 3.5
        assert OS.R_CONTINUED_MIN == 3.5 and o["r"][inner].max() < 3.4 and o["r"][~inner].min() > 3.7   # the last blank shell: 3.15-3.54
        mark = o["continued_small_r"]
        assert mark.shape == (3, 3, 59) and np.array_equal(mark, s["continued_small_r"]) and np.array_equal(mark, oa["continued_small_r"])
        assert mark[2][:, inner].all() and mark[:, 2][:, inner].all() and not mark[:2, :2].any() and not mark[:, :, ~inner].any()
        for x, xa in ((o["w"], oa["w"]), (s["par"], sa["par"]), (s["perp"], sa["perp"])):
            assert np.all(np.isnan(x[mark])) and np.array_equal(x[~mark], xa[~mark], equal_nan=True) and np.isfinite(xa[mark]).any()
        assert np.array_equal(o["share"], oa["share"], equal_nan=True) and np.array_equal(o["m10"], oa["m10"], equal_nan=True)
        assert np.isfinite(o["share"][mark]).any()                           # the share is returned as before
        for res, back in ((o, False), (oa, True), (s, False), (sa, True)):
            small = res["validity"]["continuation"]["small_separations"]
            assert small["returned"] is back and small["cells_marked"] == int(mark.sum()) and "NaN" in small["statement"]
    edges = [13.0, 14.0, 14.4, 14.7, np.inf]
    b, ba = (reg2.predict(MASSBIN, "LCDM", Z, FID, edges=edges, allow_unvalidated=a) for a in (False, True))
    mark, inner = b["continued_small_r"], b["r"] < 3.5
    assert np.array_equal(mark, b["continued_corner"] & inner[None, None, :]) and mark.any() and not mark[:2, :2].any()
    assert b["edge_continued"].tolist() == [False, False, False, True, True]
    for k in ("w", "par", "perp", "var_par", "m10"):
        assert np.all(np.isnan(b[k][mark])) and np.array_equal(b[k][~mark], ba[k][~mark], equal_nan=True)
    assert np.isfinite(ba["w"][mark]).any() and np.array_equal(b["N_bin"], ba["N_bin"]) and np.array_equal(b["no_value"], ba["no_value"])
    assert b["validity"]["n_cells_blanked_inside_3p5"] == int(mark.sum()) and ba["validity"]["n_cells_blanked_inside_3p5"] == 0
    assert not reg2.predict(MASSBIN, "LCDM", Z, FID)["continued_small_r"].any()      # the default bins end below the trained edge
