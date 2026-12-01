"""The fRn1 mass function emulated as a ratio to an analytical screening reference."""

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

from haloemu.properties import hmf_fr_reference, hmf_reference
from haloemu.properties.hmf_ratio import (CONTINUATION_MAX_LOG10M, RATIO_CONTINUATION, HMFRatioEmulator,
                                          HMFRatioRouter, HMFScreenedRatioEmulator)
from haloemu.properties.hmf_strict_routes import HMFStrictRouter
from haloemu.registry import Registry

KEYS4 = ("Omega_m", "h", "n_s", "S_8")
KEYS5 = KEYS4 + ("logf_R0",)
F5 = np.array([0.3089, 0.6774, 0.9667, 0.827914, -5.0])
THETA = np.array([0.3, 0.67, 0.96, 0.8, -5.2])
COORD = np.round(12.5 + 0.1 * np.arange(23), 8)
SCREENING = (14.6009, 1.2926, -0.0628, 1.945, 0.8856)
BOUNDS = [[0.2, 0.5, 0.8, 0.6, -7.0], [0.4, 0.8, 1.1, 1.0, -4.0]]


def _meta(gravity):
    bounds = copy.deepcopy(BOUNDS) if gravity == "fRn1" else [row[:4] for row in BOUNDS]
    return {"cleaning": "strict", "bracket": "strict", "gravity": gravity, "redshift": 0.25,
            "theta_bounds": bounds, "quantity": "n_gt_M", "targets_sha256": "1" * 64,
            "compact_sha256": "2" * 64, "rule_sha256": "3" * 64,
            "estimator": {"log10M_upper_inclusive": 15.5}}


# ---------------------------------------------------------------- reference

def test_fr_reference_values_are_frozen():
    """The released numbers depend on these values: they must not drift."""
    growth = hmf_fr_reference.growth_enhancement(np.array([0.1, 1.0, 10.0]), 0.3089, 1.0e-5, 0.8)
    np.testing.assert_allclose(growth, [1.024404246385375, 1.163481509008434, 1.320783508401324], rtol=1e-12)
    ratio = hmf_fr_reference.reference_ratio(F5, 0.25, COORD, SCREENING)
    np.testing.assert_allclose(ratio[[0, 10, 20]], [1.1051303928504195, 1.1791718686625297, 1.153256914836316],
                               rtol=1e-12, atol=0.0)
    assert hmf_fr_reference.FR_REFERENCE["version"] == 1
    assert hmf_fr_reference.FR_REFERENCE["base_reference_version"] == hmf_reference.REFERENCE["version"]


def test_fr_reference_limits():
    table = hmf_fr_reference.ReferenceTable(F5, 0.25, COORD)
    assert (table.eps > 0).all() and (np.diff(table.eps) < 0).all()          # larger enhancement at low mass
    no_effect = table.ratio((14.6, 1.3, 0.0, 2.0, 0.0))
    np.testing.assert_array_equal(no_effect, np.ones(COORD.size))
    unscreened = table.ratio((30.0, 1.3, 0.0, 2.0, 1.0))
    assert (np.diff(unscreened) > 0).all() and unscreened[0] > 1.0           # rises with mass without screening
    screened = table.ratio(SCREENING)
    assert (screened > 1.0).all() and screened[-1] < unscreened[-1] and screened.argmax() not in (0, COORD.size - 1)
    weak = hmf_fr_reference.reference_ratio([*F5[:4], -9.0], 0.25, COORD, SCREENING)
    assert np.abs(weak - 1.0).max() < 1.0e-3
    stronger = hmf_fr_reference.reference_ratio([*F5[:4], -4.5], 0.25, COORD, SCREENING)
    assert (stronger[10:] > screened[10:]).all()
    assert table.threshold_mass(SCREENING) < hmf_fr_reference.ReferenceTable(
        [*F5[:4], -4.5], 0.25, COORD).threshold_mass(SCREENING)
    for bad in ((F5[:4], COORD, SCREENING), (F5, [12.5, 12.55, 12.61], SCREENING), (F5, COORD, SCREENING[:4])):
        with pytest.raises(ValueError):
            hmf_fr_reference.reference_ratio(bad[0], 0.25, bad[1], bad[2])


# ---------------------------------------------------------------- synthetic emulator

class _Model:
    """Stands in for a PCA + GP model (standardised theta in)."""

    def __init__(self, value, slope):
        self.value, self.slope = value, slope

    def predict(self, Xn, *, return_var=False):
        x = np.atleast_2d(np.asarray(Xn, dtype=float))
        mean = self.value + self.slope * x[:, :1] + 0.01 * (COORD[None, :] - 13.5)
        return (mean, np.full_like(mean, 1.0e-4)) if return_var else mean

    def predict_cov(self, Xn):
        x = np.atleast_2d(np.asarray(Xn, dtype=float))
        return np.stack([np.eye(COORD.size) * 1.0e-4 for _ in x])


class _Curve:
    def __init__(self, cleaning, scale, keys):
        self.coord, self.theta_keys, self.coord_name = COORD.copy(), keys, "log10M"
        self.x_mean, self.x_std, self.scale = THETA[:len(keys)].copy(), np.ones(len(keys)), scale
        gravity = "fRn1" if len(keys) == 5 else "LCDM"
        self.meta = {**_meta(gravity), "cleaning": cleaning, "bracket": cleaning, "default_route": "legacy"}

    def predict(self, theta, *, route=None, return_var=False, seed_debias=None):
        x = np.atleast_2d(np.asarray(theta, dtype=float))
        out = self.scale * (1 + x[:, :1]) * np.exp(-(self.coord - 12.5))
        return (out, out ** 2 * 0.01) if return_var else out

    def predict_cov(self, theta, *, route=None, seed_debias=None):
        return np.array([np.diag(row ** 2 * 0.01) for row in self.predict(theta)])


def _base():
    return HMFRatioEmulator(_Model(0.95, 0.05), redshift=0.25, x_mean=THETA[:4].copy(), x_std=np.ones(4),
                            coord=COORD.copy(), coord_name="log10M", theta_keys=KEYS4, meta=_meta("LCDM"))


def _emulator(screening=SCREENING):
    return HMFScreenedRatioEmulator(
        _Model(1.02, 0.01), redshift=0.25, screening=screening, base_artifact=_base(), base_theta_keys=KEYS4,
        base_cols=np.arange(COORD.size), x_mean=THETA.copy(), x_std=np.ones(5), coord=COORD.copy(),
        coord_name="log10M", theta_keys=KEYS5, meta=_meta("fRn1"))


def _router(strict=None, **changes):
    strict = strict or _emulator()
    previous = HMFStrictRouter(
        strict_artifact=_Curve("strict", 0.97, KEYS5), raw_artifact=_Curve("raw", 1.0, KEYS5),
        meta={**_meta("fRn1"), "default_cleaning": "strict", "default_route": "strict",
              "components": {"historical_raw": {"sha256": "5" * 64, "default_route": "legacy"}},
              "routes": {"strict": "bounded"}})
    meta = {**strict.meta, "default_cleaning": "strict", "default_route": "strict",
            "available_cleanings": ["strict"],
            "components": {"strict": {"sha256": "8" * 64}, "previous_default": {"sha256": "7" * 64},
                           "historical_raw": {"sha256": "5" * 64, "default_route": "legacy"}},
            "routes": {"strict": "ratio to the screening reference"},
            "fr_reference": {**hmf_fr_reference.FR_REFERENCE, "screening_values": list(strict.screening)}}
    meta.update(changes)
    return HMFRatioRouter(strict_artifact=strict, raw_artifact=previous.raw, previous_router=previous, meta=meta)


def test_emulator_is_ratio_times_reference_times_lcdm():
    emulator = _emulator()
    reference = hmf_fr_reference.reference_ratio(THETA, 0.25, COORD, SCREENING)
    model = _Model(1.02, 0.01).predict(np.zeros((1, 5)))
    lcdm = emulator.base_artifact.predict(THETA[:4])
    np.testing.assert_array_equal(emulator.reference_ratio(THETA)[0], reference)
    np.testing.assert_array_equal(emulator.ratio_to_lcdm(THETA), model * reference)
    np.testing.assert_array_equal(emulator.predict(THETA), model * reference * lcdm)
    mean, variance = emulator.predict(THETA, return_var=True)
    np.testing.assert_allclose(variance, 1.0e-4 * (reference * lcdm) ** 2, rtol=1.0e-14, atol=0.0)
    np.testing.assert_allclose(np.diagonal(emulator.predict_cov(THETA), axis1=-2, axis2=-1), variance, rtol=1e-14)
    batch = np.stack([THETA, THETA + [0.01, 0.0, 0.0, 0.0, 0.3]])
    assert emulator.predict(batch).shape == (2, COORD.size)
    np.testing.assert_array_equal(emulator.predict(dict(zip(KEYS5[::-1], THETA[::-1]))), mean)
    restored = pickle.loads(pickle.dumps(emulator))
    np.testing.assert_array_equal(restored.predict(THETA), mean)
    assert restored.screening == SCREENING and restored.fr_reference == hmf_fr_reference.FR_REFERENCE
    assert restored.mode == "ratio" and restored.redshift == 0.25
    with pytest.raises(ValueError):
        _emulator(screening=SCREENING[:4])


def test_router_serves_and_guards_the_screened_emulator(tmp_path):
    root = tmp_path / "registry"
    root.mkdir()
    router = _router()
    Registry(root=str(root)).register("hmf", "fRn1", 0.25, artifact=router, meta=router.meta)
    reg = Registry(root=str(root))
    art = reg.load("hmf", "fRn1", 0.25)
    assert type(art) is HMFRatioRouter and type(art.strict) is HMFScreenedRatioEmulator
    default = reg.predict("hmf", "fRn1", 0.25, THETA)
    np.testing.assert_array_equal(default, art.strict.predict(THETA))
    masses = np.linspace(COORD[0], COORD[-1], 9)
    density = art.predict_mass(THETA, masses)
    np.testing.assert_allclose(art.mass_from_abundance(THETA, density), masses, rtol=0, atol=2.0e-10)
    curve = art.predict_mass(THETA, [COORD[-1], 15.0, 15.3], extrapolate=True)
    assert (np.diff(curve) < 0).all() and (curve > 0).all()
    for removed in ({"route": "direct"}, {"cleaning": "raw"}):
        with pytest.raises(ValueError, match="removed on 2026-10-01"):
            art.predict(THETA, **removed)
    with pytest.raises(ValueError):
        art.predict([*THETA[:4], -3.5])
    other = _emulator()
    other.fr_reference = {**other.fr_reference, "version": 2}
    with pytest.raises(ValueError, match="different f\\(R\\) reference"):
        _router(other)
    with pytest.raises(ValueError, match="screening numbers"):
        _router(fr_reference={**hmf_fr_reference.FR_REFERENCE, "screening_values": [14.0, 1.0, 0.0, 2.0, 1.0]})
    with pytest.raises(ValueError, match="screening numbers"):
        _router(fr_reference={})


# ---------------------------------------------------------------- continuation of the ratio

def test_ratio_continuation_is_frozen():
    """Served numbers depend on this record; it is compared with the metadata of the emulator file."""
    assert RATIO_CONTINUATION["version"] == 1
    assert RATIO_CONTINUATION["min_log10M"] == 11.0 and RATIO_CONTINUATION["mass_step_dex"] == 0.02
    assert CONTINUATION_MAX_LOG10M == 15.3


def test_ratio_continuation_joins_the_emulator_and_returns_to_the_form():
    emulator = _emulator()
    emulated = emulator.ratio_to_lcdm(THETA)[0]
    low, cap = COORD[0], COORD[-1]
    np.testing.assert_array_equal(emulator.ratio_to_lcdm_mass(THETA, COORD), emulated)
    inside = emulator.ratio_to_lcdm_mass(THETA, [12.55, 13.33])
    assert emulated[1] < inside[0] < emulated[0] or emulated[0] < inside[0] < emulated[1]
    # held above the highest trained threshold
    np.testing.assert_array_equal(emulator.ratio_to_lcdm_mass(THETA, [cap, 15.0, CONTINUATION_MAX_LOG10M],
                                                              extrapolate=True), np.full(3, emulated[-1]))
    # continuous in value and slope at the lowest trained threshold
    near = emulator.ratio_to_lcdm_mass(THETA, [low - 0.1, low - 1.0e-7, low, low + 0.1], extrapolate=True)
    assert near[2] == emulated[0] and abs(near[1] - near[2]) < 1.0e-7
    assert abs((near[2] - near[0]) - (near[3] - near[2])) < 0.1 * 0.1          # slopes agree to 0.1 per dex
    # the offset from the form is kept at the join and gone a decade below
    masses = np.round(np.arange(11.0, low + 1.0e-9, 0.02), 8)
    table = hmf_fr_reference.ReferenceTable(THETA, 0.25, masses)
    form = table.ratio(SCREENING)
    continued = emulator.ratio_to_lcdm_mass(THETA, masses, extrapolate=True)
    offset = continued / form
    assert abs(offset[-1] - 1.0) > 0.005                                       # the synthetic emulator is off the form
    assert abs(offset[0] - 1.0) < 0.1 * abs(offset[-1] - 1.0) and abs(offset[25] - 1.0) < abs(offset[-1] - 1.0)
    assert (continued > 1.0).all() and np.isfinite(continued).all()
    # the implied differential ratio is positive: n_fR decreases with mass whatever the LCDM abundance
    lcdm = table.cumulative_lcdm[:masses.size]
    differential = np.diff(continued * lcdm) / np.diff(lcdm)
    assert (differential > 0).all()
    # an emulator that equals the form is continued by the form
    exact = HMFScreenedRatioEmulator(
        _Model(1.0, 0.0), redshift=0.25, screening=SCREENING, base_artifact=_base(), base_theta_keys=KEYS4,
        base_cols=np.arange(COORD.size), x_mean=THETA.copy(), x_std=np.ones(5), coord=COORD.copy(),
        coord_name="log10M", theta_keys=KEYS5, meta=_meta("fRn1"))
    exact.model.predict = lambda Xn, return_var=False: np.ones((len(np.atleast_2d(Xn)), COORD.size))
    np.testing.assert_allclose(exact.ratio_to_lcdm_mass(THETA, masses, extrapolate=True), form, rtol=2.0e-4)
    # shapes and refusals
    batch = np.stack([THETA, THETA + [0.01, 0.0, 0.0, 0.0, 0.3]])
    assert emulator.ratio_to_lcdm_mass(batch, [11.0, 12.0, 13.0, 15.0], extrapolate=True).shape == (2, 4)
    np.testing.assert_array_equal(emulator.ratio_to_lcdm_mass(dict(zip(KEYS5[::-1], THETA[::-1])), masses,
                                                              extrapolate=True), continued)
    for bad in (dict(log10M=[low - 0.1]), dict(log10M=[cap + 0.1]), dict(log10M=[10.9], extrapolate=True),
                dict(log10M=[15.4], extrapolate=True), dict(log10M=[[12.6]]), dict(log10M=[np.nan])):
        with pytest.raises(ValueError):
            emulator.ratio_to_lcdm_mass(THETA, **bad)


def test_router_serves_the_continuation_only_when_recorded():
    router = _router()
    np.testing.assert_array_equal(router.ratio_to_lcdm_mass(THETA, COORD), router.strict.ratio_to_lcdm(THETA)[0])
    with pytest.raises(ValueError, match="does not record the continuation"):
        router.ratio_to_lcdm_mass(THETA, [12.0], extrapolate=True)
    with pytest.raises(ValueError, match="ratio_to_lcdm_mass"):
        router.predict_mass(THETA, [12.0], extrapolate=True)                   # the abundance is not continued
    recorded = _router(ratio_continuation=copy.deepcopy(RATIO_CONTINUATION))
    np.testing.assert_array_equal(recorded.ratio_to_lcdm_mass(THETA, [11.0, 12.0, 12.5, 15.0], extrapolate=True),
                                  recorded.strict.ratio_to_lcdm_mass(THETA, [11.0, 12.0, 12.5, 15.0], extrapolate=True))
    with pytest.raises(ValueError):
        recorded.ratio_to_lcdm_mass([*THETA[:4], -3.5], [12.0], extrapolate=True)   # outside the trained cosmologies
    with pytest.raises(ValueError, match="removed on 2026-10-01"):
        recorded.ratio_to_lcdm_mass(THETA, [12.0], extrapolate=True, cleaning="raw")
    with pytest.raises(ValueError, match="not the one of this code"):
        _router(ratio_continuation={**RATIO_CONTINUATION, "min_log10M": 10.0})
    recorded.meta["ratio_continuation"] = {**RATIO_CONTINUATION, "version": 2}  # edited after loading
    with pytest.raises(ValueError, match="recorded contract"):
        recorded.ratio_to_lcdm_mass(THETA, [12.0], extrapolate=True)


# ---------------------------------------------------------------- the released emulator

RELEASE = Path(__file__).resolve().parents[2] / "analysis" / "hmf_fr_ratio_release_20261002_v1"


@pytest.fixture(scope="module")
def released():
    """The live registry, read only; set HALOEMU_STRICT_TEST_REGISTRY=LIVE."""
    if os.environ.get("HALOEMU_STRICT_TEST_REGISTRY") != "LIVE":
        pytest.skip("set HALOEMU_STRICT_TEST_REGISTRY=LIVE to test the released emulators")
    receipt = RELEASE / "continuation.json"
    if not (receipt.is_file() and (RELEASE / "build.json").is_file()):
        pytest.skip("the record of the fRn1 screening-reference release is not present")
    reg, record = Registry(), json.loads(receipt.read_text())
    if reg.entry("hmf", "fRn1", 0.25)["sha256"] != record["endpoint"]["entry"]["sha256"]:
        # replaced by the emulator with the mass in units of the screening mass (test_hmf_fr_mass_gp.py)
        pytest.skip("the registry no longer holds the fRn1 emulator of this record")
    with bitwise_environment():                                   # one BLAS thread, jit off: the evidence files' environment
        yield reg, record


def test_released_frn1_emulator(released):
    import h5py

    from haloemu.registry import artifact_path
    reg, receipt = released
    endpoint = receipt["endpoint"]
    art = reg.load("hmf", "fRn1", 0.25)
    assert type(art) is HMFRatioRouter and type(art.strict) is HMFScreenedRatioEmulator
    assert art.meta["fr_reference"]["screening_values"] == list(art.strict.screening)
    assert {k: v for k, v in art.meta["fr_reference"].items() if k in hmf_fr_reference.FR_REFERENCE} \
        == hmf_fr_reference.FR_REFERENCE
    path = Path(artifact_path("hmf", "fRn1", 0.25, reg.root))
    assert (hashlib.sha256(path.read_bytes()).hexdigest() == endpoint["entry"]["sha256"]
            == reg.entry("hmf", "fRn1", 0.25)["sha256"])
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
    # the stored inputs of the other emulators were carried over
    # (b_diff is the one consumer left since the removal of the old xi_hh chain and the velocity recipes, 2026-11-12)
    assert reg.dependency_info("b_diff", "hmf", "fRn1", 0.25)["component"] == "historical_raw"
    assert reg.load_dependency("b_diff", "hmf", "fRn1", 0.25) is art.raw
    assert reg.check()["problems"] == []
    # the fit is the one of the build record; the continuation of the ratio was recorded afterwards
    build = json.loads((RELEASE / "build.json").read_text())
    assert endpoint["previous"]["sha256"] == build["endpoint"]["entry"]["sha256"]
    assert art.meta["components"]["strict"] == build["endpoint"]["components"]["strict"]
    assert art.meta["ratio_continuation"] == RATIO_CONTINUATION == receipt["ratio_continuation"]
    with h5py.File(RELEASE / "fits" / "fRn1_z0.25_continuation_evidence.hdf5", "r") as f:
        assert f.attrs["emulator_sha256"] == endpoint["entry"]["sha256"]
        masses, continued = f["log10M"][...], f["ratio_to_lcdm"][...]
        np.testing.assert_array_equal(f["theta"][...], theta)
    np.testing.assert_array_equal(art.ratio_to_lcdm_mass(theta, masses, extrapolate=True), continued)
    np.testing.assert_array_equal(continued[:, -1], ratio[:, 0])
    assert masses[0] == 11.0 and (continued > 1.0).all()
    with pytest.raises(ValueError):
        art.predict_mass(theta[0], [12.4], extrapolate=True)
    with pytest.raises(ValueError):
        art.ratio_to_lcdm_mass(theta[0], [12.4])
    with pytest.raises(ValueError):
        reg.load("hmf", "LCDM", 0.25).ratio_to_lcdm_mass(theta[0, :4], [12.6])
