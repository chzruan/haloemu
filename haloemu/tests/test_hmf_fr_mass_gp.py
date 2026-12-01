"""The fRn1 mass function emulated with the mass in units of the screening mass."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

from haloemu.tests.bitwise_environment import bitwise_environment

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from haloemu.properties import hmf_fr_reference
from haloemu.properties.hmf_fr_mass_gp import (MASS_GP, HMFScreenedMassGPEmulator, ScreeningMassGP,
                                               screening_mass)
from haloemu.properties.hmf_ratio import (CONTINUATION_MAX_LOG10M, RATIO_CONTINUATION, RATIO_HIGH_MASS_CONTINUATION,
                                          HMFRatioRouter, HMFScreenedRatioEmulator)
from haloemu.registry import Registry
from haloemu.tests.test_hmf_fr_reference import (BOUNDS, COORD, KEYS4, KEYS5, SCREENING, THETA, _base, _meta,
                                                 _router)

Z = 0.25


def _design(n=10, seed=3):
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(BOUNDS)
    return lo + rng.random((n, 5)) * (hi - lo)


def _truth(theta, coordinate):
    """A bump at a fixed distance below the screening mass whose height grows with the field."""
    return 1.0 + (0.02 + 0.01 * (theta[:, 4, None] + 7.0)) * np.exp(-((coordinate + 0.7) / 0.6) ** 2)


def _fitted(coordinate="log", n=10):
    theta = _design(n)
    mean, std = theta.mean(axis=0), theta.std(axis=0)
    model = ScreeningMassGP(coord=COORD, redshift=Z, screening=SCREENING, theta_mean=mean, theta_std=std,
                            coordinate=coordinate, n_restarts=2)
    x = COORD[None, :] - screening_mass(theta, Z, SCREENING)[:, None]
    y = _truth(theta, x)
    model.fit((theta - mean) / std, y, np.full_like(y, 2.0e-4))
    return model, theta, y


# ---------------------------------------------------------------- the mass coordinate

def test_mass_gp_record_is_frozen():
    assert MASS_GP["version"] == 1 and MASS_GP["inputs"][-1] == "mass coordinate"
    assert MASS_GP["mass_coordinate"].startswith("log10(M / M_th)")


def test_screening_mass_is_the_one_of_the_reference():
    theta = _design(6)
    masses = screening_mass(theta, Z, SCREENING)
    for row, mass in zip(theta, masses):
        table = hmf_fr_reference.ReferenceTable(row, Z, COORD)
        assert abs(table.threshold_mass(SCREENING) - mass) < 1.0e-12
        assert screening_mass(row, Z, SCREENING)[0] == mass                 # the same alone and in a batch
    stronger = screening_mass([*THETA[:4], -4.5], Z, SCREENING)[0]
    weaker = screening_mass([*THETA[:4], -6.5], Z, SCREENING)[0]
    assert stronger - weaker == pytest.approx(SCREENING[1] * 2.0, abs=1.0e-9)


# ---------------------------------------------------------------- the Gaussian process

def test_mass_gp_fits_a_feature_that_travels_with_the_screening_mass():
    model, theta, y = _fitted()
    xn = (theta - model.theta_mean) / model.theta_std
    mean, variance = model.predict(xn, return_var=True)
    assert mean.shape == variance.shape == y.shape
    assert np.abs(mean - y).max() < 2.0e-3 and (variance >= 0).all()
    np.testing.assert_array_equal(model.predict(xn[3]), mean[3:4])                # the same alone and in a batch
    # the numpy evaluation is the fitted process: same mean; the generic path adds sqrt(eps) to the variance
    generic_mean, generic_variance = model.gp.predict(model._inputs(xn[:3]), return_var=True)
    np.testing.assert_allclose(mean[:3].ravel(), generic_mean, rtol=1.0e-9, atol=0.0)
    np.testing.assert_allclose(variance[:3].ravel() + np.sqrt(np.finfo(float).eps), generic_variance,
                               rtol=1.0e-4, atol=1.0e-12)
    cov = model.predict_cov(xn[:2])
    assert cov.shape == (2, COORD.size, COORD.size)
    np.testing.assert_allclose(np.diagonal(cov, axis1=1, axis2=2), variance[:2], rtol=1.0e-10, atol=1.0e-18)
    np.testing.assert_allclose(cov, np.swapaxes(cov, 1, 2), rtol=0.0, atol=1.0e-15)
    # a cosmology that was not trained on
    new = np.array([0.3, 0.67, 0.96, 0.8, -5.4])
    x = COORD - screening_mass(new, Z, SCREENING)[0]
    predicted = model.predict((new - model.theta_mean) / model.theta_std)[0]
    assert np.abs(predicted - _truth(new[None, :], x[None, :])[0]).max() < 5.0e-3
    assert len(model.gps_) == 1 and len(model.length_scales()) == 6
    restored = pickle.loads(pickle.dumps(model))
    assert "_solved" not in restored.__dict__
    np.testing.assert_array_equal(restored.predict(xn), mean)
    with pytest.raises(ValueError):
        ScreeningMassGP(coord=COORD, redshift=Z, screening=SCREENING, theta_mean=np.zeros(5), theta_std=np.ones(5),
                        coordinate="sqrt")
    with pytest.raises(ValueError):
        ScreeningMassGP(coord=COORD, redshift=Z, screening=SCREENING[:4], theta_mean=np.zeros(5), theta_std=np.ones(5))
    with pytest.raises(ValueError):
        model.fit(xn, y[:, :5], np.ones_like(y[:, :5]))


def test_linear_mass_coordinate_is_a_separate_option():
    model, theta, _ = _fitted(coordinate="linear", n=6)
    xn = (theta - model.theta_mean) / model.theta_std
    coordinate = model.mass_coordinate(xn)
    np.testing.assert_allclose(np.log10(coordinate), COORD[None, :] - screening_mass(theta, Z, SCREENING)[:, None],
                               rtol=1.0e-12, atol=1.0e-12)
    assert coordinate.max() / coordinate.min() > 1.0e3                           # it spans decades


# ---------------------------------------------------------------- the emulator

def _emulator(model=None):
    model = model or _fitted()[0]
    return HMFScreenedMassGPEmulator(
        model, redshift=Z, screening=SCREENING, base_artifact=_base(), base_theta_keys=KEYS4,
        base_cols=np.arange(COORD.size), x_mean=model.theta_mean.copy(), x_std=model.theta_std.copy(),
        coord=COORD.copy(), coord_name="log10M", theta_keys=KEYS5, meta=_meta("fRn1"))


def test_emulator_is_quotient_times_reference_times_lcdm():
    emulator = _emulator()
    assert isinstance(emulator, HMFScreenedRatioEmulator) and emulator.mass_gp == MASS_GP
    quotient = emulator.model.predict((THETA - emulator.x_mean) / emulator.x_std)
    reference = hmf_fr_reference.reference_ratio(THETA, Z, COORD, SCREENING)
    lcdm = emulator.base_artifact.predict(THETA[:4])
    np.testing.assert_array_equal(emulator.ratio_to_lcdm(THETA), quotient * reference)
    np.testing.assert_array_equal(emulator.predict(THETA), quotient * reference * lcdm)
    mean, variance = emulator.predict(THETA, return_var=True)
    np.testing.assert_allclose(np.diagonal(emulator.predict_cov(THETA), axis1=-2, axis2=-1), variance, rtol=1e-12)
    continued = emulator.ratio_to_lcdm_mass(THETA, [11.0, 12.0, COORD[0], 15.0], extrapolate=True)
    assert continued[2] == emulator.ratio_to_lcdm(THETA)[0, 0] and (continued > 0).all()
    restored = pickle.loads(pickle.dumps(emulator))
    np.testing.assert_array_equal(restored.predict(THETA), mean)
    other = ScreeningMassGP(coord=COORD, redshift=Z, screening=(14.0, 1.0, 0.0, 2.0, 1.0),
                            theta_mean=emulator.x_mean, theta_std=emulator.x_std)
    with pytest.raises(ValueError, match="differ"):
        _emulator(other)
    with pytest.raises(ValueError, match="Gaussian process over the mass"):
        HMFScreenedMassGPEmulator(
            object(), redshift=Z, screening=SCREENING, base_artifact=_base(), base_theta_keys=KEYS4,
            base_cols=np.arange(COORD.size), x_mean=THETA.copy(), x_std=np.ones(5), coord=COORD.copy(),
            coord_name="log10M", theta_keys=KEYS5, meta=_meta("fRn1"))


def test_high_mass_continuation_is_the_process_times_the_reference():
    emulator = _emulator()
    emulated = emulator.ratio_to_lcdm(THETA)[0]
    cap = COORD[-1]
    grid, continued = emulator._high_mass_ratio(THETA, emulated)
    assert grid[0] == cap and grid[-1] == CONTINUATION_MAX_LOG10M and continued[0] == emulated[-1]
    xn = (THETA - emulator.x_mean) / emulator.x_std
    quotient = emulator.model.quotient_at(xn, grid)
    reference = hmf_fr_reference.ReferenceTable(THETA, Z, np.round(np.arange(COORD[0], CONTINUATION_MAX_LOG10M + 1e-9, 0.02), 8))
    full = np.maximum(quotient * reference.ratio(SCREENING)[int(round((cap - COORD[0]) / 0.02)):],
                      min(1.0, emulated[-1]))                                     # floored (version 2)
    np.testing.assert_allclose(continued[1:], full[1:], rtol=1e-12)
    assert abs(continued[0] / full[0] - 1.0) < 1.0e-12                            # the join is the emulator itself
    masses = [cap, 15.0, CONTINUATION_MAX_LOG10M]
    rule = emulator.ratio_to_lcdm_mass(THETA, masses, extrapolate=True)
    held = emulator.ratio_to_lcdm_mass(THETA, masses, extrapolate=True, high_mass="held")
    assert rule[0] == held[0] == emulated[-1] and (held[1:] == emulated[-1]).all()
    assert rule[1] != held[1] and np.isfinite(rule).all() and (rule > 0).all()
    # the quotient at the thresholds is the one of the fit
    np.testing.assert_allclose(emulator.model.quotient_at(xn, COORD), emulator.model.predict(xn)[0], rtol=1e-12)


def test_high_mass_continuation_never_falls_below_one(monkeypatch):
    """Beyond the trained range of the mass coordinate the process returns to its mean; the floor keeps B >= 1."""
    emulator = _emulator()
    emulated = emulator.ratio_to_lcdm(THETA)[0]
    monkeypatch.setattr(emulator.model, "quotient_at", lambda row, log10m: np.full(np.size(log10m), 0.5))
    grid, continued = emulator._high_mass_ratio(THETA, emulated)
    assert continued[0] == emulated[-1] and (continued[1:] == min(1.0, emulated[-1])).all()
    assert RATIO_HIGH_MASS_CONTINUATION["version"] == 2 and "floor" in RATIO_HIGH_MASS_CONTINUATION
    rule = emulator.ratio_to_lcdm_mass(THETA, [COORD[-1], 15.0, CONTINUATION_MAX_LOG10M], extrapolate=True)
    assert (rule >= min(1.0, emulated[-1]) * (1 - 1e-14)).all()


def test_router_serves_the_mass_gp_emulator(tmp_path):
    root = tmp_path / "registry"
    root.mkdir()
    router = _router(_emulator(), ratio_continuation=copy.deepcopy(RATIO_CONTINUATION), mass_gp=dict(MASS_GP))
    Registry(root=str(root)).register("hmf", "fRn1", 0.25, artifact=router, meta=router.meta)
    reg = Registry(root=str(root))
    art = reg.load("hmf", "fRn1", 0.25)
    assert type(art) is HMFRatioRouter and type(art.strict) is HMFScreenedMassGPEmulator
    np.testing.assert_array_equal(reg.predict("hmf", "fRn1", 0.25, THETA), router.strict.predict(THETA))
    masses = np.linspace(COORD[0], COORD[-1], 9)
    density = art.predict_mass(THETA, masses)
    np.testing.assert_allclose(art.mass_from_abundance(THETA, density), masses, rtol=0, atol=2.0e-10)
    ratio = art.ratio_to_lcdm_mass(THETA, [11.0, 12.0, 12.5, 15.0], extrapolate=True)
    assert np.isfinite(ratio).all() and ratio[2] == art.strict.ratio_to_lcdm(THETA)[0, 0]
    assert ratio[3] == art.strict.ratio_to_lcdm(THETA)[0, -1]                 # no record: held above the cap
    with pytest.raises(ValueError):
        art.predict([*THETA[:4], -3.5])
    # with the record: the process continued in the mass coordinate, and n_fR = LCDM continuation x ratio
    recorded = _router(_emulator(), ratio_continuation=copy.deepcopy(RATIO_CONTINUATION), mass_gp=dict(MASS_GP),
                       ratio_high_mass_continuation=copy.deepcopy(RATIO_HIGH_MASS_CONTINUATION))
    masses = np.array([COORD[-1], 15.0, CONTINUATION_MAX_LOG10M])
    ratio = recorded.ratio_to_lcdm_mass(THETA, masses, extrapolate=True)
    np.testing.assert_array_equal(ratio, recorded.strict.ratio_to_lcdm_mass(THETA, masses, extrapolate=True))
    assert ratio[1] != ratio[0]
    n_fr = recorded.predict_mass(THETA, masses, extrapolate=True)
    held_router = _router(_emulator(), ratio_continuation=copy.deepcopy(RATIO_CONTINUATION), mass_gp=dict(MASS_GP))
    n_held = held_router.predict_mass(THETA, masses, extrapolate=True)
    np.testing.assert_allclose(n_fr / n_held, ratio / ratio[0], rtol=1e-10)
    assert n_fr[0] == n_held[0] and (np.diff(n_fr) < 0).all()
    np.testing.assert_allclose(recorded.mass_from_abundance(THETA, n_fr, extrapolate=True), masses, rtol=0, atol=1e-9)
    with pytest.raises(ValueError, match="not the one of this code.*recorded version 1"):   # a version-1 file
        _router(_emulator(), ratio_continuation=copy.deepcopy(RATIO_CONTINUATION), mass_gp=dict(MASS_GP),
                ratio_high_mass_continuation={k: v for k, v in {**RATIO_HIGH_MASS_CONTINUATION, "version": 1}.items()
                                              if k != "floor"})
    with pytest.raises(ValueError, match="different process over the mass coordinate"):
        _router(_emulator(), ratio_continuation=copy.deepcopy(RATIO_CONTINUATION))          # record missing
    with pytest.raises(ValueError, match="different process over the mass coordinate"):
        _router(_emulator(), ratio_continuation=copy.deepcopy(RATIO_CONTINUATION),
                mass_gp={**MASS_GP, "version": 2})
    with pytest.raises(ValueError, match="different process over the mass coordinate"):
        _router(_emulator(_fitted(coordinate="linear", n=6)[0]), ratio_continuation=copy.deepcopy(RATIO_CONTINUATION),
                mass_gp=dict(MASS_GP))                                                        # the comparison variant


# ---------------------------------------------------------------- the released emulator

RELEASE = Path(__file__).resolve().parents[2] / "analysis" / "hmf_fr_mass_gp_release_20261002_v1"
#: later re-recordings of the same fit (version 2 of the high-mass continuation, 2026-10-03), newest first
RERECORDINGS = (Path(__file__).resolve().parents[2] / "analysis" / "hmf_slope_join_20261018_v1" / "records"
                / "hmf_fRn1.json",                     # the slope join of the continuation (2026-10-18)
                Path(__file__).resolve().parents[2] / "analysis" / "hmf_review_fixes_20261003_v1"
                / "high_mass_continuation_v2.json",)


@pytest.fixture(scope="module")
def released():
    """The live registry, read only; set HALOEMU_STRICT_TEST_REGISTRY=LIVE."""
    if os.environ.get("HALOEMU_STRICT_TEST_REGISTRY") != "LIVE":
        pytest.skip("set HALOEMU_STRICT_TEST_REGISTRY=LIVE to test the released emulators")
    receipts = [r for r in (*RERECORDINGS, RELEASE / "high_mass_continuation.json", RELEASE / "build.json")
                if r.is_file()]
    if not receipts:
        pytest.skip("the record of the fRn1 release with the mass in units of the screening mass is not present")
    reg = Registry()
    if type(reg.load("hmf", "fRn1", 0.25).strict) is not HMFScreenedMassGPEmulator:
        pytest.skip("the registry does not hold the fRn1 emulator of this record")
    if "replaced_shared_seed_emulator" in reg.load("hmf", "fRn1", 0.25).meta.get("components", {}):
        pytest.skip("the inventory holds the emulator retrained on the seed-corrected counts (2026-10-24); "
                    "its released-file tests are in test_hmf_seedcorr.py")
    with bitwise_environment():                                   # one BLAS thread, jit off: the evidence files' environment
        yield reg, {**json.loads(receipts[0].read_text()), "_receipt_dir": str(receipts[0].parent)}


def test_released_frn1_mass_gp_emulator(released):
    import h5py

    from haloemu.registry import artifact_path
    reg, receipt = released
    endpoint = receipt["endpoint"]
    art = reg.load("hmf", "fRn1", 0.25)
    assert type(art) is HMFRatioRouter and type(art.strict.model) is ScreeningMassGP
    assert art.strict.model.coordinate == "log" and art.strict.mass_gp == MASS_GP
    assert {k: v for k, v in art.meta["mass_gp"].items() if k in MASS_GP} == MASS_GP
    assert art.meta["fr_reference"]["screening_values"] == list(art.strict.screening)
    assert art.meta["ratio_continuation"] == RATIO_CONTINUATION
    path = Path(artifact_path("hmf", "fRn1", 0.25, reg.root))
    assert (hashlib.sha256(path.read_bytes()).hexdigest() == endpoint["entry"]["sha256"]
            == reg.entry("hmf", "fRn1", 0.25)["sha256"])
    assert art.meta["components"]["strict"] == json.loads((RELEASE / "build.json").read_text())["endpoint"]["components"]["strict"]
    with h5py.File(RELEASE / "fits" / "fRn1_z0.25_evidence.hdf5", "r") as f:
        theta, saved, variance, ratio = (f[f"full/{name}"][...] for name in (
            "theta", "prediction", "variance", "ratio_to_lcdm"))
    mean, actual_variance = reg.predict("hmf", "fRn1", 0.25, theta, return_var=True)
    np.testing.assert_array_equal(mean, saved)
    np.testing.assert_array_equal(actual_variance, variance)
    np.testing.assert_array_equal(art.strict.ratio_to_lcdm(theta), ratio)
    lcdm = reg.load("hmf", "LCDM", 0.25)
    np.testing.assert_array_equal(art.strict.base_artifact.predict(theta[:, :4]), lcdm.predict(theta[:, :4]))
    np.testing.assert_allclose(mean, ratio * lcdm.predict(theta[:, :4]), rtol=1e-13, atol=0)
    assert reg.entry("hmf", "fRn1", 0.25)["depends"][0]["pinned_sha256"] == reg.entry("hmf", "LCDM", 0.25)["sha256"]
    build = json.loads((RELEASE / "build.json").read_text())
    with h5py.File(RELEASE / "fits" / "fRn1_z0.25_continuation_evidence.hdf5", "r") as f:
        assert f.attrs["emulator_sha256"] == build["endpoint"]["entry"]["sha256"]       # written at the build
        masses, continued = f["log10M"][...], f["ratio_to_lcdm"][...]
    np.testing.assert_array_equal(art.ratio_to_lcdm_mass(theta, masses, extrapolate=True), continued)
    joined = receipt.get("high_mass_slope_join")
    if joined is not None:                                               # the slope join (2026-10-18)
        from haloemu.properties.hmf_ratio import HIGH_MASS_SLOPE_JOIN
        assert art.meta["high_mass_slope_join"] == HIGH_MASS_SLOPE_JOIN == joined
        assert art.meta["ratio_high_mass_continuation"] == RATIO_HIGH_MASS_CONTINUATION
        assert receipt["summary"]["trained_masses"].startswith("bit-identical")
        folder = Path(receipt["_receipt_dir"])
        evidence = np.load(folder / "hmf_fRn1_continuation_evidence.npz")
        assert str(evidence["emulator_sha256"]) == endpoint["entry"]["sha256"]
        np.testing.assert_array_equal(art.predict_mass(evidence["theta"], evidence["log10M"], extrapolate=True),
                                      evidence["n_joined"])
        # the continuation of version 2 of the ratio rule is unchanged outside the window of the join, and the
        # ratio to LCDM itself is unchanged everywhere
        with h5py.File(RERECORDINGS[1].parent / "fits" / "fRn1_z0.25_high_mass_v2_evidence.hdf5", "r") as f:
            v2_theta, v2_masses = f["theta"][...], f["log10M"][...]
            v2_ratio, v2_abundance = f["ratio_to_lcdm"][...], f["n_fR"][...]
        np.testing.assert_array_equal(art.ratio_to_lcdm_mass(v2_theta, v2_masses, extrapolate=True), v2_ratio)
        cap = float(art.coord[-1])
        outside = (v2_masses <= cap + 1e-9) | (v2_masses >= cap + HIGH_MASS_SLOPE_JOIN["width_dex"] - 1e-9)
        served = art.predict_mass(v2_theta, v2_masses, extrapolate=True)
        np.testing.assert_array_equal(served[:, outside], v2_abundance[:, outside])
        assert np.all(np.abs(served[:, ~outside] / v2_abundance[:, ~outside] - 1) < 0.02)
        assert (np.diff(served, axis=1) < 0).all()
        assert "floored at one" in art.meta["routes"]["strict"]["continuation"]["rule"]
        assert "high_mass_slope_join" in art.meta["routes"]["strict"]["continuation"]["rule"]
    recorded = receipt.get("ratio_high_mass_continuation")
    if recorded is not None:                                             # recorded after the build
        version = recorded["version"]
        folder = Path(receipt["_receipt_dir"])                           # the evidence of a re-recording sits beside its receipt
        high = (folder / "fits" / f"fRn1_z0.25_high_mass_v{version}_evidence.hdf5" if version > 1
                else RELEASE / "fits" / "fRn1_z0.25_high_mass_evidence.hdf5")
        assert art.meta["ratio_high_mass_continuation"] == RATIO_HIGH_MASS_CONTINUATION == recorded
        with h5py.File(high, "r") as f:
            assert f.attrs["emulator_sha256"] == endpoint["entry"]["sha256"]
            masses, continued, abundance = f["log10M"][...], f["ratio_to_lcdm"][...], f["n_fR"][...]
        np.testing.assert_array_equal(art.ratio_to_lcdm_mass(theta, masses, extrapolate=True), continued)
        np.testing.assert_array_equal(art.predict_mass(theta, masses, extrapolate=True), abundance)
        assert (np.diff(abundance, axis=1) < 0).all()
        assert (continued >= np.minimum(1.0, ratio[:, -1:]) * (1 - 1e-14)).all()       # the floor (version 2)
        assert art.meta["routes"]["strict"]["continuation"]["rule"].startswith("ratio to the Tinker et al. (2008)")
        assert "floored at one" in art.meta["routes"]["strict"]["continuation"]["rule"]
    # the stored inputs of the other emulators were carried over
    # (b_diff is the one consumer left since the removal of the old xi_hh chain and the velocity recipes, 2026-11-12)
    assert reg.dependency_info("b_diff", "hmf", "fRn1", 0.25)["component"] == "historical_raw"
    assert reg.load_dependency("b_diff", "hmf", "fRn1", 0.25) is art.raw
    assert reg.check()["problems"] == []
