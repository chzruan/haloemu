"""``halo_dispersion``: the Gaussian processes with shared length scales, the continuation rules, the emulator class and its
plugin on made-up tables, and the released entries against the acceptance reference stored beside them."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from haloemu.properties.halo_dispersion import definitions as df
from haloemu.properties.halo_dispersion.continuation import continue_curve, extend
from haloemu.properties.halo_dispersion.model import (EXTRAPOLATION_RANGE, HaloDispersionEmulator, build_emulator,
                                                      stack_targets)
from haloemu.properties.halo_dispersion.plugin import HaloDispersionProperty, source_dir
from haloemu.properties.halo_dispersion.shared_gp import SharedScaleGP, matern52
from haloemu.registry import DEFAULT_MANIFEST, Registry, _sha256, artifact_path

FAST = {"rounds": 2, "scale_starts": (1.0,)}
LOW = np.array([0.20, 0.60, 0.94, 0.70])
HIGH = np.array([0.40, 0.78, 0.99, 0.92])


# ---------------- the processes ----------------

def test_matern_kernel_is_on_the_euclidean_distance():
    origin = np.zeros((1, 2))
    along, diagonal = np.array([[1.0, 0.0]]), np.array([[np.sqrt(0.5), np.sqrt(0.5)]])
    assert matern52(along, origin)[0, 0] == pytest.approx(matern52(diagonal, origin)[0, 0], rel=1e-14)
    points = np.random.default_rng(3).normal(size=(60, 5))
    assert np.linalg.eigvalsh(matern52(points, points)).min() > 0.0


def test_shared_scale_gp_recovers_a_smooth_function_and_skips_missing_values():
    rng = np.random.default_rng(11)
    X = rng.uniform(-1.5, 1.5, size=(45, 2))
    truth = lambda x: np.stack([0.3 * np.sin(x[:, 0]) + 0.1 * x[:, 1] + b for b in (0.0, 1.0, -2.0)], axis=1)
    Y, Yerr = truth(X), np.full((45, 3), 1e-3)
    Y = Y + Yerr * rng.normal(size=Y.shape)
    Y[4, 1] = np.nan
    gp = SharedScaleGP().fit(X, Y, Yerr, rounds=3, refine=False)
    assert gp.bins[1]["rows"].sum() == 44 and gp.bins[0]["rows"].sum() == 45
    query = rng.uniform(-1.2, 1.2, size=(30, 2))
    mean, var = gp.predict(query)
    assert np.sqrt(np.mean((mean - truth(query)) ** 2)) < 0.01
    assert np.all(var > 0.0)
    # leaving one cosmology out keeps the hyperparameters and predicts that cosmology from the others
    left_out, _ = gp.refit_without(X, Y, Yerr, 7)
    assert np.allclose(left_out[[0, 2]], Y[7, [0, 2]], atol=0.03)


# ---------------- the continuation rules ----------------

def test_continuation_rules_start_at_the_end_point_and_follow_their_laws():
    m = df.CENTRES
    line = 0.2 + 0.7 * (m - 13.0)
    beyond = np.array([15.0, 15.2, 15.45])
    assert np.allclose(extend(m, line, beyond, +1, "power", 5), 0.2 + 0.7 * (beyond - 13.0), atol=1e-12)
    assert np.allclose(extend(m, line, beyond, +1, "hold"), line[-1])
    curved = 0.3 * np.exp(-1.5 * (m - m[0]))                     # tends to zero towards high mass
    for rule in ("power", "quadratic", "decaying", "vanishing"):
        for side, end in ((-1, m[0]), (+1, m[-1])):
            at_end = extend(m, curved, np.array([end]), side, rule, 3)
            assert at_end[0] == pytest.approx(curved[0] if side < 0 else curved[-1], rel=1e-12)
    vanishing = extend(m, curved, beyond, +1, "vanishing", 3)
    assert np.all(vanishing > 0.0) and np.all(np.diff(vanishing) < 0.0) and vanishing[0] < curved[-1]
    with pytest.raises(ValueError, match="wrong side"):
        extend(m, line, np.array([14.0]), +1, "power", 5)
    falling = 0.2 - 0.7 * (m - 13.0)                             # rises towards low mass
    free = continue_curve(m, falling, np.array([12.0, 13.02]), ("power", 3), ("power", 3))
    assert free[0] == pytest.approx(0.2 + 0.7) and free[1] == pytest.approx(np.interp(13.02, m, falling))
    capped = continue_curve(m, falling, np.array([12.0, 12.4]), ("power", 3), ("power", 3), cap=falling[0] + 0.01)
    assert capped[0] == pytest.approx(falling[0] + 0.01)         # an upper limit on the low side
    assert capped[1] == pytest.approx(falling[0] + 0.01)
    low_cap = continue_curve(m, falling, np.array([12.0]), ("power", 3), ("power", 3), cap=falling[0] - 1.0)
    assert low_cap[0] == pytest.approx(falling[0])               # the limit is never below the end value


# ---------------- the emulator on made-up tables ----------------

def _made_up(n=26, seed=5):
    """Cosmologies and smooth targets for both gravities, paired model by model."""
    rng = np.random.default_rng(seed)
    theta = LOW + (HIGH - LOW) * rng.uniform(size=(n, 4))
    logf = rng.uniform(-7.0, -4.1, size=n)
    m = df.CENTRES - 13.0
    median = np.log(0.55) + 0.05 * m[None, :] + 0.3 * (theta[:, :1] - 0.3) + 0.2 * (theta[:, 3:] - 0.8)
    scatter = np.log(0.06) + 0.1 * m[None, :] ** 2 + 0.5 * (theta[:, :1] - 0.3)
    boost = 0.15 * np.exp(-1.2 * (df.CENTRES[None, :] - 12.4)) * ((logf[:, None] + 7.0) / 3.0)
    errors = (np.full_like(median, 2e-4), np.full_like(median, 2e-3))
    return theta, np.column_stack([theta, logf]), median, scatter, boost, errors


@pytest.fixture(scope="module")
def pair():
    theta, theta_fr, median, scatter, boost, (e_m, e_s) = _made_up()
    table = {"distance": np.array([0.1, 0.2, 0.3, 0.4, 0.5])}
    table.update({f"{t}|{s}": np.full(5, 0.01) for t in df.TARGETS for s in (-1, 1)})
    lcdm = build_emulator("LCDM", theta, *stack_targets(median, e_m, scatter, e_s), continuation_error=table, **FAST)
    ratio = build_emulator("fRn1", theta_fr, *stack_targets(boost, e_m, 0.2 * boost, e_s),
                           ratio_cap_low=float(np.exp(boost[:, :3]).max()), continuation_error=table, **FAST)
    return lcdm, ratio, theta, theta_fr, median, boost


def test_emulator_returns_the_documented_dictionary(pair):
    lcdm, _, theta, _, median, _ = pair
    out = lcdm.predict(theta[3])
    assert set(out) == {"log10m", "x", "sigma_1d", "sigma_3d", "scatter", "x_err", "scatter_err", "v_ref", "continued",
                        "extrapolated"}
    assert out["x"].shape == (1, df.N_BINS) and np.array_equal(out["log10m"], lcdm.coord)
    assert np.allclose(np.log(out["x"][0]), median[3], atol=2e-3)                 # a training cosmology
    assert np.allclose(out["sigma_1d"], out["x"] * out["v_ref"]) and np.allclose(out["sigma_3d"], np.sqrt(3) * out["sigma_1d"])
    assert np.allclose(out["v_ref"][0], df.v_ref(10.0 ** df.CENTRES, theta[3, 0]))
    assert not out["continued"].any() and not out["extrapolated"].any()
    stack = lcdm.predict(theta[:4], [13.0, 14.02])
    assert stack["scatter"].shape == (4, 2) and np.all(stack["x_err"] > 0.0)
    named = dict(zip(lcdm.theta_keys, theta[3]))
    assert np.array_equal(lcdm.predict(named)["x"], out["x"])
    assert np.array_equal(lcdm.predict(theta[3], seed_debias=False)["x"], out["x"])   # accepted, changes nothing


def test_emulator_guards_cosmology_and_mass(pair):
    lcdm, _, theta, _, _, _ = pair
    outside = theta[0].copy()
    outside[0] = 0.6
    with pytest.raises(ValueError, match="outside the trained range"):
        lcdm.predict(outside)
    assert np.isfinite(lcdm.predict(outside, allow_outside=True)["x"]).all()
    for masses, option in (([12.3], "high"), ([15.2], "low"), ([15.2], False), ([11.9], "both"), ([15.5], True)):
        with pytest.raises(ValueError, match="log10 M must lie between"):
            lcdm.predict(theta[0], masses, extrapolate=option)
    with pytest.raises(ValueError, match="extrapolate is"):
        lcdm.predict(theta[0], extrapolate="up")
    out = lcdm.predict(theta[0], [EXTRAPOLATION_RANGE[0], 12.42, 13.0, 14.97, EXTRAPOLATION_RANGE[1]], extrapolate="both")
    assert out["continued"].tolist() == [True, True, False, True, True]
    assert out["extrapolated"].tolist() == [True, False, False, False, True]
    assert out["x_err"][0, 0] > out["x_err"][0, 2]                                # the continuation's own error is added
    with pytest.raises(ValueError, match="4 parameters"):
        lcdm.predict(theta[0][:3])


def test_predict_mass_gives_one_quantity(pair):
    lcdm, _, theta, _, _, _ = pair
    masses = [12.6, 13.3, 14.1]
    full = lcdm.predict(theta[2], masses)
    one = lcdm.predict_mass(theta[2], masses)
    assert one.shape == (3,) and np.array_equal(one, full["sigma_1d"][0])
    assert np.array_equal(lcdm.predict_mass(theta[2], masses, quantity="scatter"), full["scatter"][0])
    assert lcdm.predict_mass(theta[:2], masses).shape == (2, 3)
    assert lcdm.predict_mass(dict(zip(lcdm.theta_keys, theta[2])), masses).shape == (3,)
    assert lcdm.predict_mass(theta[2], [15.2], extrapolate="high").shape == (1,)
    with pytest.raises(ValueError, match="quantity is one of"):
        lcdm.predict_mass(theta[2], masses, quantity="sigma")


def test_frn1_multiplies_the_lcdm_emulator(pair):
    lcdm, ratio, theta, theta_fr, _, boost = pair
    with pytest.raises(RuntimeError, match="released LCDM emulator"):
        ratio.predict(theta_fr[0])
    with pytest.raises(ValueError, match="with_base"):
        lcdm.with_base(lcdm)
    ratio.with_base(lcdm)
    try:
        fr, gr = ratio.predict(theta_fr[5]), lcdm.predict(theta[5])
        assert np.allclose(np.log(fr["x"] / gr["x"])[0], boost[5], atol=3e-3)
        assert np.all(fr["x_err"] >= gr["x_err"])
        low = ratio.predict(theta_fr[5], [11.95, 12.1], extrapolate="low")
        gr_low = lcdm.predict(theta[5], [11.95, 12.1], extrapolate="low")
        assert np.all(low["x"] / gr_low["x"] <= max(ratio.ratio_cap_low, fr["x"][0, 0] / gr["x"][0, 0]) + 1e-12)
    finally:
        ratio._base = None


def test_registry_round_trip_reads_the_lcdm_entry(pair, tmp_path):
    lcdm, ratio, theta, theta_fr, _, _ = pair
    reg = Registry(str(tmp_path))
    reg.register("halo_dispersion", "LCDM", 0.25, artifact=lcdm, meta={"gravity": "LCDM"})
    entry = reg.register("halo_dispersion", "fRn1", 0.25, artifact=ratio, meta={"gravity": "fRn1"},
                         depends=[{"property": "halo_dispersion", "gravity": "LCDM", "redshift": 0.25,
                                   "dep_kind": "predict-time"}])
    pinned = [d["pinned_sha256"] for d in entry["depends"]]
    assert pinned == [_sha256(artifact_path("halo_dispersion", "LCDM", 0.25, str(tmp_path)))]
    fresh = Registry(str(tmp_path))
    loaded = fresh.load("halo_dispersion", "fRn1", 0.25)
    assert loaded._base is None and loaded._registry is fresh               # no copy of the LCDM emulator in the file
    out = fresh.predict("halo_dispersion", "fRn1", 0.25, theta_fr[1], log10m=[13.0, 15.2], extrapolate="high")
    ratio.with_base(lcdm)
    try:
        direct = ratio.predict(theta_fr[1], [13.0, 15.2], extrapolate="high")
    finally:
        ratio._base = None
    for key in ("x", "scatter", "x_err", "scatter_err", "sigma_1d"):
        assert np.array_equal(out[key], direct[key])
    assert fresh.predict_mass("halo_dispersion", "LCDM", 0.25, theta[1], [13.0]).shape == (1,)
    assert fresh.check()["problems"] == []


# ---------------- the plugin ----------------

def _write_tables(root):
    theta, theta_fr, median, scatter, boost, _ = _made_up()
    models = np.arange(1, len(theta) + 1)
    for gravity, th, med, sca in (("LCDM", theta, median, scatter), ("fRn1", theta_fr, median + boost, scatter + 0.2 * boost)):
        s = np.exp(sca)
        pooled = np.stack([np.full_like(med, 4.0e4), np.exp(med - s), np.exp(med), np.exp(med + s),
                           np.ones_like(med), np.ones_like(med)], axis=-1)
        folder = source_dir(gravity, str(root))
        os.makedirs(folder, exist_ok=True)
        np.savez(os.path.join(folder, f"design_{gravity}.npz"), models=models, theta=th, pooled=pooled,
                 pooled_boxes=np.array(df.DESIGN_BOXES))
    return theta, theta_fr, median, boost


def test_plugin_assembles_and_builds_from_the_stored_tables(tmp_path):
    theta, theta_fr, median, boost = _write_tables(tmp_path)
    lcdm_plugin, fr_plugin = HaloDispersionProperty("LCDM", 0.25), HaloDispersionProperty("fRn1", 0.25)
    bundle = lcdm_plugin.assemble(root=str(tmp_path))
    assert bundle.Y.shape == (len(theta), 2 * df.N_BINS) and bundle.theta_keys == df.KEYS["LCDM"]
    assert np.allclose(bundle.Y[:, :df.N_BINS], median) and np.array_equal(bundle.imodels, np.arange(1, len(theta) + 1))
    fr_bundle = fr_plugin.assemble(root=str(tmp_path))
    assert np.allclose(fr_bundle.Y[:, :df.N_BINS], boost, atol=1e-12)        # the logarithm of the ratio to LCDM
    assert fr_bundle.meta["ratio_cap_low"] == pytest.approx(np.exp(boost[:, :3]).max())
    assert set(fr_bundle.meta["source"]) == {"LCDM", "fRn1"}
    subset = lcdm_plugin.assemble(imodels=[3, 1, 7], root=str(tmp_path))
    assert subset.imodels.tolist() == [3, 1, 7] and np.array_equal(subset.X, theta[[2, 0, 6]])
    with pytest.raises(ValueError, match="not in the stored training table"):
        lcdm_plugin.assemble(imodels=[1, 99], root=str(tmp_path))
    with pytest.raises(ValueError, match="pool boxes 1-5"):
        lcdm_plugin.assemble(iboxes=[1, 2], root=str(tmp_path))
    with pytest.raises(ValueError, match="z = 0.25 only"):
        HaloDispersionProperty("LCDM", 0.0).assemble(root=str(tmp_path))
    emulator = lcdm_plugin.build(bundle, **FAST)
    assert isinstance(emulator, HaloDispersionEmulator)
    assert np.allclose(np.log(emulator.predict(theta[4])["x"][0]), median[4], atol=2e-3)
    accuracy = lcdm_plugin.validate(emulator, bundle)
    assert set(accuracy["loo_median_rms_frac_by_mass_range"]) == {"12.4-13", "13-14", "14-14.6", "14.6-15"}
    assert max(accuracy["loo_median_rms_frac_by_mass_range"].values()) < 0.05


# ---------------- the released entries ----------------

def _released():
    try:
        with open(DEFAULT_MANIFEST) as f:
            keys = {e["key"] for e in json.load(f)["artifacts"]}
    except OSError:
        return False
    return {"halo_dispersion/LCDM/z0.25", "halo_dispersion/fRn1/z0.25"} <= keys


needs_release = pytest.mark.skipif(not _released(), reason="halo_dispersion is not released in this checkout")


@needs_release
@pytest.mark.parametrize("gravity", ["LCDM", "fRn1"])
def test_released_entry_reproduces_its_acceptance_reference(gravity):
    reg = Registry()
    reference = np.load(os.path.join(source_dir(gravity), "reference.npz"))
    centres = reg.predict("halo_dispersion", gravity, 0.25, reference["theta"])
    continued = reg.predict("halo_dispersion", gravity, 0.25, reference["theta"],
                            log10m=reference["log10m_continued"], extrapolate="both")
    # the error bars are small differences of larger numbers: their last digits depend on the number of threads of
    # the linear algebra (relative 5e-10 seen with four threads), so they get a looser tolerance than the values
    for key, rtol in (("x", 1e-10), ("sigma_1d", 1e-10), ("sigma_3d", 1e-10), ("scatter", 1e-10), ("v_ref", 1e-10),
                      ("x_err", 1e-6), ("scatter_err", 1e-6)):
        np.testing.assert_allclose(centres[key], reference[f"centres_{key}"], rtol=rtol, atol=0.0)
        np.testing.assert_allclose(continued[key], reference[f"continued_{key}"], rtol=rtol, atol=0.0)
    entry = reg.entry("halo_dispersion", gravity, 0.25)
    recorded = {d["path"].rsplit("/", 1)[-1]: d["sha256"] for d in entry["depends"] if d.get("path")}
    for name, checksum in recorded.items():
        assert _sha256(os.path.join(source_dir(gravity), name)) == checksum


@needs_release
def test_released_entries_are_wired_and_guarded(capsys):
    from haloemu.cli import _routed_entry, main
    reg = Registry()
    lcdm, fr = reg.load("halo_dispersion", "LCDM", 0.25), reg.load("halo_dispersion", "fRn1", 0.25)
    assert lcdm.meta["release"]["version"] == 3 and fr.meta["release"]["version"] == 3
    assert fr.theta_keys == df.KEYS["fRn1"] and fr._lcdm() is lcdm
    pin = next(d for d in reg.entry("halo_dispersion", "fRn1", 0.25)["depends"] if d.get("property") == "halo_dispersion")
    assert pin["pinned_sha256"] == reg.entry("halo_dispersion", "LCDM", 0.25)["sha256"]
    # the fiducial cosmologies: LCDM dispersions of the record, and the f(R) enhancement of unscreened haloes
    theta = [0.3089, 0.6774, 0.9667, 0.8279]
    gr = reg.predict("halo_dispersion", "LCDM", 0.25, theta, log10m=[12.45, 13.05, 14.95])
    f5 = reg.predict("halo_dispersion", "fRn1", 0.25, theta + [-5.0], log10m=[12.45, 13.05, 14.95])
    assert np.allclose(gr["sigma_1d"][0], [82.9, 172.8, 965.2], rtol=2e-3)
    assert np.allclose(f5["sigma_1d"][0] / gr["sigma_1d"][0], [1.163, 1.170, 1.010], atol=2e-3)
    assert np.all((gr["scatter"] > 0.03) & (gr["scatter"] < 0.12))
    # a routine retrain must not replace a released entry; the command line serves the trained masses
    assert _routed_entry(reg, "halo_dispersion", "LCDM", 0.25) is not None
    assert main(["train", "halo_dispersion", "--gravity", "LCDM"]) == 2
    assert "refusing to overwrite" in capsys.readouterr().err
    assert main(["predict", "halo_dispersion", "--theta", "0.3089,0.6774,0.9667,0.8279", "--log10M", "13.05,14.05"]) == 0
    assert "trained masses 12.4 to 15.0" in capsys.readouterr().out
    assert main(["predict", "halo_dispersion", "--theta", "0.3089,0.6774,0.9667,0.8279", "--log10M", "15.3"]) == 2
