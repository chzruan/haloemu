"""The ratio-to-Tinker08 mass function emulators; the earlier emulators are stored inputs only."""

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

from haloemu.properties import hmf_reference
from haloemu.properties.hmf_ratio import (CONTINUATION_MAX_LOG10M, HIGH_MASS_SLOPE_JOIN, HMFRatioEmulator,
                                          HMFRatioRouter)

#: every way of asking for one of the emulators removed on 2026-10-01
REMOVED_CALLS = ({"route": "direct"}, {"cleaning": "raw"}, {"cleaning": "raw", "route": "legacy"},
                 {"cleaning": "raw", "route": "extrap"}, {"cleaning": "raw", "route": "direct"},
                 {"route": "legacy"}, {"route": "extrap"}, {"cleaning": "exact"})
from haloemu.properties.hmf_strict_routes import HMFStrictRouter
from haloemu.registry import ArtifactIntegrityError, Registry, meta_path

KEYS = ("Omega_m", "h", "n_s", "S_8")
FIDUCIAL = np.array([0.3089, 0.6774, 0.9667, 0.827914])
THETA = np.array([0.3, 0.67, 0.96, 0.8])
COORD = np.round(12.5 + 0.1 * np.arange(23), 8)
#: the record of the slope join of the continuation (2026-10-18): receipts and evidence of the joined curve
SLOPE_JOIN = Path(__file__).resolve().parents[2] / "analysis" / "hmf_slope_join_20261018_v1" / "records"
BOUNDS = [[0.2, 0.5, 0.8, 0.6], [0.4, 0.8, 1.1, 1.0]]
STRICT_META = {
    "cleaning": "strict", "bracket": "strict", "gravity": "LCDM", "redshift": 0.25,
    "theta_bounds": copy.deepcopy(BOUNDS), "quantity": "n_gt_M",
    "targets_sha256": "1" * 64, "compact_sha256": "2" * 64, "rule_sha256": "3" * 64,
    "estimator": {"log10M_upper_inclusive": 15.5, "mass_definition": "Mtot",
                  "mass_units": "Msun/h", "density_units": "(h/Mpc)^3"},
}


# ---------------------------------------------------------------- reference

def test_reference_values_are_frozen():
    """The released numbers depend on these values: they must not drift."""
    for z, thresholds, expected in (
            (0.25, 23, [0.0013871139092124615, 0.00010247637533001906, 5.0245961149799e-07]),
            (0.0, 25, [0.0014442562086790618, 0.00012426126422760884, 1.1261339927328501e-06])):
        coord = np.round(12.5 + 0.1 * np.arange(thresholds), 8)
        values = hmf_reference.cumulative_reference(FIDUCIAL, z, coord)
        np.testing.assert_allclose(values[[0, 10, 22]], expected, rtol=1.0e-12, atol=0.0)
        assert (np.diff(values) < 0).all() and (values > 0).all()
    np.testing.assert_allclose(hmf_reference.growth_ratio(0.25, 0.3089), 0.8767683130400212, rtol=1e-13)
    assert hmf_reference.REFERENCE["version"] == 1


def test_reference_is_bounded_and_interpolates_its_own_grid():
    grid, cumulative = hmf_reference.reference_curve(FIDUCIAL, 0.25, 12.5)
    assert grid[0] == 12.5 and np.isclose(grid[-1], 15.5) and cumulative[-1] == 0.0
    at_thresholds = hmf_reference.cumulative_reference(FIDUCIAL, 0.25, COORD)
    np.testing.assert_allclose(hmf_reference.reference_at(FIDUCIAL, 0.25, COORD, 12.5),
                               at_thresholds, rtol=1.0e-13)
    between = hmf_reference.reference_at(FIDUCIAL, 0.25, [13.013, 14.957], 12.5)
    assert (between > 0).all() and between[0] > between[1]
    for bad in ([12.4], [15.49]):
        with pytest.raises(ValueError):
            hmf_reference.reference_at(FIDUCIAL, 0.25, bad, 12.5)
    with pytest.raises(ValueError):
        hmf_reference.cumulative_reference(FIDUCIAL, 0.25, [12.5, 12.55, 12.61])
    with pytest.raises(ValueError):
        hmf_reference.reference_curve(FIDUCIAL[:3], 0.25, 12.5)


def test_reference_follows_the_amplitude_and_the_growth():
    low, high = FIDUCIAL.copy(), FIDUCIAL.copy()
    low[3], high[3] = 0.75, 0.90
    ratio = (hmf_reference.cumulative_reference(high, 0.25, COORD)
             / hmf_reference.cumulative_reference(low, 0.25, COORD))
    assert ratio[-1] > ratio[0] > 1.0                       # more massive haloes respond more
    late = hmf_reference.cumulative_reference(FIDUCIAL, 0.0, COORD)
    early = hmf_reference.cumulative_reference(FIDUCIAL, 0.25, COORD)
    assert late[-1] / early[-1] > late[0] / early[0] > 1.0


# ---------------------------------------------------------------- synthetic emulators

class _RatioModel:
    """Stands in for the PCA + GP model of the ratio (standardised theta in)."""

    def predict(self, Xn, *, return_var=False):
        x = np.atleast_2d(np.asarray(Xn, dtype=float))
        mean = 0.95 + 0.05 * x[:, :1] + 0.02 * (COORD[None, :] - 13.5)
        return (mean, np.full_like(mean, 1.0e-4)) if return_var else mean

    def predict_cov(self, Xn):
        x = np.atleast_2d(np.asarray(Xn, dtype=float))
        return np.stack([np.eye(COORD.size) * 1.0e-4 for _ in x])


class _Curve:
    """Array-only stand-in for an earlier emulator (cleaned direct fit or raw)."""

    def __init__(self, cleaning, scale):
        self.coord, self.theta_keys, self.coord_name = COORD.copy(), KEYS, "log10M"
        self.x_mean, self.x_std, self.scale = THETA.copy(), np.ones(4), scale
        self.meta = {**copy.deepcopy(STRICT_META), "cleaning": cleaning, "bracket": cleaning,
                     "default_route": "legacy"}

    def predict(self, theta, *, route=None, return_var=False, seed_debias=None):
        x = np.atleast_2d(np.asarray(theta, dtype=float))
        out = self.scale * (1 + x[:, :1]) * np.exp(-(self.coord - 12.5))
        return (out, out ** 2 * 0.01) if return_var else out

    def predict_cov(self, theta, *, route=None, seed_debias=None):
        return np.array([np.diag(row ** 2 * 0.01) for row in self.predict(theta)])


def _emulator():
    return HMFRatioEmulator(_RatioModel(), redshift=0.25, x_mean=THETA.copy(), x_std=np.ones(4),
                            coord=COORD.copy(), coord_name="log10M", theta_keys=KEYS,
                            meta=copy.deepcopy(STRICT_META))


def _previous():
    strict = _Curve("strict", 0.97)
    return HMFStrictRouter(
        strict_artifact=strict, raw_artifact=_Curve("raw", 1.0),
        meta={**strict.meta, "cleaning": "strict", "bracket": "strict", "default_cleaning": "strict",
              "default_route": "strict",
              "components": {"historical_raw": {"sha256": "5" * 64, "default_route": "legacy"}},
              "routes": {"strict": "bounded"}})


def _router():
    previous, strict = _previous(), _emulator()
    meta = {**strict.meta, "default_cleaning": "strict", "default_route": "strict",
            "available_cleanings": ["strict"],
            "components": {"strict": {"sha256": "8" * 64},
                           "previous_default": {"sha256": "7" * 64},
                           "historical_raw": {"sha256": "5" * 64, "default_route": "legacy"}},
            "routes": {"strict": "ratio to the reference"}}
    return HMFRatioRouter(strict_artifact=strict, raw_artifact=previous.raw,
                          previous_router=previous, meta=meta)


@pytest.fixture
def registry(tmp_path):
    root = tmp_path / "registry"
    root.mkdir()
    art = _router()
    Registry(root=str(root)).register("hmf", "LCDM", 0.25, artifact=art, meta=art.meta)
    return Registry(root=str(root)), root


def test_emulator_is_the_ratio_times_the_reference():
    emulator = _emulator()
    reference = hmf_reference.cumulative_reference(THETA, 0.25, COORD)
    ratio = _RatioModel().predict(np.zeros((1, 4)))
    np.testing.assert_array_equal(emulator.predict(THETA), ratio * reference)
    np.testing.assert_array_equal(emulator.ratio(THETA), ratio)
    mean, variance = emulator.predict(THETA, return_var=True)
    np.testing.assert_array_equal(variance, 1.0e-4 * reference[None, :] ** 2)
    np.testing.assert_allclose(np.diagonal(emulator.predict_cov(THETA), axis1=-2, axis2=-1),
                               variance, rtol=1.0e-14)
    batch = np.stack([THETA, THETA + [0.01, 0.0, 0.0, 0.0]])
    assert emulator.predict(batch).shape == (2, COORD.size)
    np.testing.assert_array_equal(emulator.predict(dict(zip(KEYS[::-1], THETA[::-1]))), mean)
    np.testing.assert_array_equal(emulator.predict(THETA, seed_debias=False), mean)
    restored = pickle.loads(pickle.dumps(emulator))
    np.testing.assert_array_equal(restored.predict(THETA), mean)
    assert restored.reference == hmf_reference.REFERENCE and restored.redshift == 0.25


def test_only_the_ratio_emulator_can_be_called(registry):
    reg, _ = registry
    art = reg.load("hmf", "LCDM", 0.25)
    assert isinstance(art, HMFRatioRouter) and isinstance(art, HMFStrictRouter)
    assert art.meta["default_cleaning"] == art.meta["default_route"] == art.meta["cleaning"] == "strict"
    assert art.meta["available_cleanings"] == ["strict"] and set(art.meta["routes"]) == {"strict"}
    default = reg.predict("hmf", "LCDM", 0.25, THETA)
    np.testing.assert_array_equal(default, art.strict.predict(THETA))
    for route in (None, "strict", "coarse"):
        np.testing.assert_array_equal(reg.predict("hmf", "LCDM", 0.25, THETA, route=route), default)
    np.testing.assert_array_equal(reg.predict("hmf", "LCDM", 0.25, THETA, cleaning="strict"), default)
    density = float(default[0, 5])
    for removed in REMOVED_CALLS:
        for call in (art.predict, art.predict_cov,
                     lambda theta, **kw: art.predict_mass(theta, [13.0], **kw),
                     lambda theta, **kw: art.predict_mass(theta, [15.0], extrapolate=True, **kw),
                     lambda theta, **kw: art.mass_from_abundance(theta, [density], **kw),
                     lambda theta, **kw: reg.predict("hmf", "LCDM", 0.25, theta, **kw),
                     lambda theta, **kw: reg.predict_mass("hmf", "LCDM", 0.25, theta, [13.0], **kw)):
            with pytest.raises(ValueError, match="removed on 2026-10-01"):
                call(THETA, **removed)
    outside = THETA.copy()
    outside[0] = 0.401
    with pytest.raises(ValueError):
        art.predict(outside)
    restored = pickle.loads(pickle.dumps(art))
    np.testing.assert_array_equal(restored.predict(THETA), default)
    # the stored inputs of the other emulators are intact, and are not the default
    assert restored.raw is restored.previous.raw
    np.testing.assert_array_equal(restored.previous.predict(THETA), art.previous.strict.predict(THETA))
    assert not np.array_equal(art.previous.predict(THETA), default)
    assert not np.array_equal(art.raw.predict(THETA), default)


def test_bounded_interpolation_is_unchanged_without_extrapolate(registry):
    from haloemu.properties.bias_differential.nbar import (_validate_hmf_tail_artifact,
                                                           nbar_from_hmf_artifact)
    reg, _ = registry
    art = reg.load("hmf", "LCDM", 0.25)
    knots = reg.predict_mass("hmf", "LCDM", 0.25, THETA, COORD)
    np.testing.assert_allclose(knots, art.strict.predict(THETA)[0], rtol=1.0e-14)
    masses = np.linspace(COORD[0], COORD[-1], 17)
    density = art.predict_mass(THETA, masses)
    np.testing.assert_allclose(art.mass_from_abundance(THETA, density), masses, rtol=0, atol=2.0e-10)
    np.testing.assert_array_equal(reg.predict_mass("hmf", "LCDM", 0.25, THETA, masses, extrapolate=False),
                                  density)
    np.testing.assert_array_equal(nbar_from_hmf_artifact(art, THETA, masses), density)
    spec = _validate_hmf_tail_artifact(art)
    assert spec["bounded"] and spec["route"] == "bounded-native" and spec["tail_max"] == COORD[-1]
    for outside in ([COORD[0] - 0.001], [COORD[-1] + 0.001], [15.0]):
        with pytest.raises(ValueError):
            reg.predict_mass("hmf", "LCDM", 0.25, THETA, outside)
        with pytest.raises(ValueError):
            nbar_from_hmf_artifact(art, THETA, outside)
    with pytest.raises(ValueError):
        art.mass_from_abundance(THETA, [knots[-1] * 0.999])


def test_continuation_holds_the_ratio_at_the_last_threshold(registry):
    reg, _ = registry
    art = reg.load("hmf", "LCDM", 0.25)
    cap = COORD[-1]
    masses = np.round(np.arange(COORD[0], CONTINUATION_MAX_LOG10M + 1.0e-9, 0.01), 8)
    curve = reg.predict_mass("hmf", "LCDM", 0.25, THETA, masses, extrapolate=True)
    inside = masses <= cap + 1.0e-12
    np.testing.assert_array_equal(curve[inside], reg.predict_mass("hmf", "LCDM", 0.25, THETA, masses[inside]))
    assert (curve > 0).all() and (np.diff(curve) < 0).all()
    above = masses[~inside]
    reference = hmf_reference.reference_at(THETA, 0.25, np.concatenate([[cap], above]), COORD[0])
    expected = art.strict.predict(THETA)[0, -1] * reference[1:] / reference[0]
    if art.meta.get("high_mass_slope_join") is None:
        np.testing.assert_allclose(curve[~inside], expected, rtol=1.0e-12)
    else:                                   # held from cap + width on; within 2 per cent of it in between
        width = HIGH_MASS_SLOPE_JOIN["width_dex"]
        held = above >= cap + width - 1.0e-9
        np.testing.assert_allclose(curve[~inside][held], expected[held], rtol=1.0e-12)
        assert np.all(np.abs(curve[~inside][~held] / expected[~held] - 1) < 0.02)
    np.testing.assert_allclose(art.mass_from_abundance(THETA, curve, extrapolate=True), masses,
                               rtol=0, atol=5.0e-9)
    batch = art.predict_mass(np.stack([THETA, THETA]), [14.0, 15.0], extrapolate=True)
    assert batch.shape == (2, 2) and np.array_equal(batch[0], batch[1])
    with pytest.raises(ValueError, match="lowest trained threshold"):
        art.predict_mass(THETA, [COORD[0] - 0.01], extrapolate=True)
    with pytest.raises(ValueError, match="served up to"):
        art.predict_mass(THETA, [CONTINUATION_MAX_LOG10M + 0.01], extrapolate=True)
    with pytest.raises(ValueError, match="removed on 2026-10-01"):
        art.mass_from_abundance(THETA, [curve[-1]], route="direct", extrapolate=True)
    with pytest.raises(ValueError):
        art.mass_from_abundance(THETA, [curve[-1] * 0.99], extrapolate=True)


def test_slope_join_of_the_continuation(registry):
    """With HIGH_MASS_SLOPE_JOIN recorded, ln n is continuous in slope at the highest trained threshold
    and equals the held continuation from 0.2 dex above it; without the record it joins in value only."""
    import copy
    reg, _ = registry
    art = reg.load("hmf", "LCDM", 0.25)
    meta = copy.deepcopy(art._contract_meta)
    meta.pop("high_mass_slope_join", None)
    held = HMFRatioRouter(strict_artifact=art.strict, raw_artifact=art.raw, previous_router=art.previous, meta=meta)
    joined = HMFRatioRouter(strict_artifact=art.strict, raw_artifact=art.raw, previous_router=art.previous,
                            meta={**meta, "high_mass_slope_join": copy.deepcopy(HIGH_MASS_SLOPE_JOIN)})
    cap, width, h = COORD[-1], HIGH_MASS_SLOPE_JOIN["width_dex"], 1.0e-4
    for theta in (THETA, np.array([0.26, 0.69, 0.95, 0.76])):
        ln_j = np.log(joined.predict_mass(theta, [cap - h, cap, cap + h], extrapolate=True))
        ln_h = np.log(held.predict_mass(theta, [cap - h, cap, cap + h], extrapolate=True))
        assert abs((ln_j[2] - ln_j[1]) / (ln_j[1] - ln_j[0]) - 1) < 2e-3
        assert ln_j[1] == ln_h[1]
        masses = np.round(np.arange(cap, CONTINUATION_MAX_LOG10M + 1e-9, 0.01), 8)
        a = joined.predict_mass(theta, masses, extrapolate=True)
        b = held.predict_mass(theta, masses, extrapolate=True)
        beyond = masses >= cap + width - 1e-9
        np.testing.assert_array_equal(a[beyond], b[beyond])
        assert np.all(np.diff(a) < 0) and np.all(np.abs(a / b - 1) < 0.02)
        np.testing.assert_allclose(joined.mass_from_abundance(theta, a, extrapolate=True), masses, rtol=0, atol=5e-9)
    with pytest.raises(ValueError, match="slope join"):
        HMFRatioRouter(strict_artifact=art.strict, raw_artifact=art.raw, previous_router=art.previous,
                       meta={**meta, "high_mass_slope_join": {**HIGH_MASS_SLOPE_JOIN, "width_dex": 0.3}})


def test_previous_default_is_served_to_a_recipe_by_its_checksum(registry):
    reg, root = registry
    art = reg.load("hmf", "LCDM", 0.25)
    dep = {"property": "hmf", "dep_kind": "predict-time", "pinned_sha256": "7" * 64,
           "component": "previous_default", "cleaning": "strict", "route": "direct"}
    manifest = copy.deepcopy(reg.manifest())
    manifest["artifacts"].append({"key": "b_nbar/LCDM/z0.25", "property": "b_nbar", "gravity": "LCDM",
                                  "redshift": 0.25, "kind": "derived", "depends": [dep]})
    reg._write_manifest(manifest)
    assert reg.load_dependency("b_nbar", "hmf", "LCDM", 0.25) is art.previous
    assert reg.check()["problems"] == []
    raw = {**dep, "pinned_sha256": "5" * 64, "component": "historical_raw", "cleaning": "raw",
           "route": "legacy"}
    for mutation in ({"pinned_sha256": "6" * 64}, {"route": "strict"}, {"cleaning": "raw"},
                     {"component": "strict"}, {"component": "previous"}):
        changed = copy.deepcopy(manifest)
        changed["artifacts"][-1]["depends"][0].update(mutation)
        reg._write_manifest(changed)
        with pytest.raises(ArtifactIntegrityError):
            reg.load_dependency("b_nbar", "hmf", "LCDM", 0.25)
        assert any(p["kind"] == "pin" for p in reg.check()["problems"])
    changed = copy.deepcopy(manifest)
    changed["artifacts"][-1]["depends"][0] = raw
    reg._write_manifest(changed)
    assert reg.load_dependency("b_nbar", "hmf", "LCDM", 0.25) is art.raw
    # a plain strict emulator has no preserved predecessor to hand out
    with pytest.raises(ArtifactIntegrityError):
        Registry._dependency_component("b_nbar", "hmf", art.previous, dep)
    with pytest.raises(ArtifactIntegrityError):
        art.pinned_previous_default(None)


def test_contract_guards(registry):
    reg, root = registry
    entry = reg.entry("hmf", "LCDM", 0.25)
    path = Path(meta_path("hmf", "LCDM", 0.25, root=str(root)))
    assert entry["artifact_class"].endswith(".HMFRatioRouter")
    assert entry["meta_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = json.loads(path.read_text())
    for mutation in ({"default_cleaning": "raw"}, {"default_route": "direct"},
                     {"components": {"previous_default": {"sha256": "9" * 64}}},
                     {"available_cleanings": ["strict", "raw"]},
                     {"routes": {**metadata["routes"], "raw-legacy": "historical"}},
                     {"redshift": 0.0}):
        path.write_text(json.dumps({**metadata, **mutation}))
        with pytest.raises(ArtifactIntegrityError):
            Registry(root=str(root)).predict("hmf", "LCDM", 0.25, THETA)
        with pytest.raises(ValueError):
            Registry(root=str(root), verify=False).predict("hmf", "LCDM", 0.25, THETA)
    previous, strict = _previous(), _emulator()
    meta = _router().meta
    with pytest.raises(ValueError, match="ratio emulator"):
        HMFRatioRouter(strict_artifact=previous.strict, raw_artifact=previous.raw,
                       previous_router=previous, meta=meta)
    with pytest.raises(ValueError, match="previous default"):
        HMFRatioRouter(strict_artifact=strict, raw_artifact=previous.raw,
                       previous_router=previous.strict, meta=meta)
    with pytest.raises(ValueError, match="recorded checksum"):
        HMFRatioRouter(strict_artifact=strict, raw_artifact=previous.raw, previous_router=previous,
                       meta={**meta, "components": {"historical_raw": meta["components"]["historical_raw"]}})
    for reopened in ({"available_cleanings": ["strict", "raw"]},
                     {"routes": {"strict": "ratio", "strict-direct": "previous default"}}):
        with pytest.raises(ValueError, match="only route"):
            HMFRatioRouter(strict_artifact=strict, raw_artifact=previous.raw, previous_router=previous,
                           meta={**meta, **reopened})
    other = _emulator()
    other.reference = {**other.reference, "version": 2}
    with pytest.raises(ValueError, match="different analytical reference"):
        HMFRatioRouter(strict_artifact=other, raw_artifact=previous.raw, previous_router=previous, meta=meta)


def test_cli_refuses_to_overwrite_the_ratio_router(registry, monkeypatch, capsys):
    from types import SimpleNamespace

    from haloemu.cli import _routed_entry, cmd_train
    from haloemu.properties import get_plugin_class
    reg, root = registry
    assert _routed_entry(reg, "hmf", "LCDM", 0.25) is not None

    def forbidden(*args, **kwargs):
        pytest.fail("ordinary training reached measurement-capable assembly")
    monkeypatch.setattr(get_plugin_class("hmf"), "assemble", forbidden)
    args = SimpleNamespace(property="hmf", gravity="LCDM", redshift=0.25, root=str(root),
                           force_legacy=False)
    assert cmd_train(args) == 2
    assert "refusing to overwrite" in capsys.readouterr().err


# ---------------------------------------------------------------- the released emulators

RELEASE = Path(__file__).resolve().parents[2] / "analysis" / "hmf_ratio_release_20261001_v1"
ENDPOINTS = (("LCDM", 0.25), ("fRn1", 0.25))               # z=0 was left as it is


@pytest.fixture(scope="module")
def released():
    """The live registry, read only; set HALOEMU_STRICT_TEST_REGISTRY=LIVE."""
    if os.environ.get("HALOEMU_STRICT_TEST_REGISTRY") != "LIVE":
        pytest.skip("set HALOEMU_STRICT_TEST_REGISTRY=LIVE to test the released emulators")
    receipt = RELEASE / "build.json"
    if not receipt.is_file():
        pytest.skip("the ratio release record is not present")
    reg = Registry()
    if "replaced_shared_seed_emulator" in reg.load("hmf", "LCDM", 0.25).meta.get("components", {}):
        pytest.skip("the inventory holds the emulators retrained on the seed-corrected counts (2026-10-24); "
                    "their released-file tests are in test_hmf_seedcorr.py")
    with bitwise_environment():                                   # one BLAS thread, jit off: the evidence files' environment
        yield reg, json.loads(receipt.read_text())


@pytest.mark.parametrize("gravity,redshift", ENDPOINTS)
def test_released_ratio_emulator_and_its_stored_inputs(released, gravity, redshift):
    import h5py

    from haloemu.registry import artifact_path
    reg, receipt = released
    endpoint = receipt["endpoints"][f"{gravity}/z{redshift:.2f}"]
    art = reg.load("hmf", gravity, redshift)
    assert type(art) is HMFRatioRouter
    assert art.meta["default_cleaning"] == art.meta["default_route"] == art.meta["cleaning"] == "strict"
    assert {"strict", "previous_default", "historical_raw"} <= set(art.meta["components"])
    assert art.meta["available_cleanings"] == ["strict"] and set(art.meta["routes"]) == {"strict"}
    assert art.meta["reference"] == hmf_reference.REFERENCE
    # the fRn1 file of this record was replaced on 2026-10-02 (screening reference, then the mass
    # in units of the screening mass); its own file and predictions are tested in
    # test_hmf_fr_reference.py and test_hmf_fr_mass_gp.py
    replaced = type(art.strict).__name__ in ("HMFScreenedRatioEmulator", "HMFScreenedMassGPEmulator")
    assert replaced == (gravity == "fRn1")
    path = Path(artifact_path("hmf", gravity, redshift, reg.root))
    if not replaced:
        current = hashlib.sha256(path.read_bytes()).hexdigest()
        assert current == reg.entry("hmf", gravity, redshift)["sha256"]
        if art.meta.get("high_mass_slope_join") is None:
            assert current == endpoint["entry"]["sha256"]
        else:                          # re-recorded on 2026-10-18 with the slope join: the receipt chain
            joined = json.loads((SLOPE_JOIN / f"hmf_{gravity}.json").read_text())
            assert joined["endpoint"]["entry"]["sha256"] == current
            assert joined["endpoint"]["previous"]["sha256"] == endpoint["entry"]["sha256"]
            assert art.meta["high_mass_slope_join"] == HIGH_MASS_SLOPE_JOIN
            evidence = np.load(SLOPE_JOIN / f"hmf_{gravity}_continuation_evidence.npz")
            assert str(evidence["emulator_sha256"]) == current
            np.testing.assert_array_equal(
                art.predict_mass(evidence["theta"], evidence["log10M"], extrapolate=True), evidence["n_joined"])
    assert art.meta["components"]["previous_default"]["sha256"] == endpoint["previous"]["sha256"]
    with h5py.File(RELEASE / "fits" / f"{gravity}_z{redshift:.2f}_evidence.hdf5", "r") as f:
        theta, saved, variance, previous = (f[f"full/{name}"][...] for name in (
            "theta", "prediction", "variance", "previous_default_prediction"))
    mean, actual_variance = reg.predict("hmf", gravity, redshift, theta, return_var=True)
    if not replaced:
        np.testing.assert_array_equal(mean, saved)
        np.testing.assert_array_equal(actual_variance, variance)
    for removed in REMOVED_CALLS:
        with pytest.raises(ValueError, match="removed on 2026-10-01"):
            reg.predict("hmf", gravity, redshift, theta, **removed)
        with pytest.raises(ValueError, match="removed on 2026-10-01"):
            reg.predict_mass("hmf", gravity, redshift, theta[10], [13.0], **removed)
    # stored inputs of the other emulators: bit for bit what they were
    np.testing.assert_array_equal(art.previous.predict(theta), previous)
    assert art.raw is art.previous.raw
    point = theta[10]
    masses = np.round(np.arange(art.coord[0], CONTINUATION_MAX_LOG10M + 1.0e-9, 0.05), 8)
    curve = reg.predict_mass("hmf", gravity, redshift, point, masses, extrapolate=True)
    assert (curve > 0).all() and (np.diff(curve) < 0).all()
    np.testing.assert_allclose(art.mass_from_abundance(point, curve, extrapolate=True), masses,
                               rtol=0, atol=5.0e-9)
    with pytest.raises(ValueError):
        reg.predict_mass("hmf", gravity, redshift, point, [art.coord[-1] + 0.05])
    reference = art._reference_emulator()
    assert isinstance(reference, HMFRatioEmulator) and reference.redshift == redshift
    if gravity == "fRn1":
        base = reg.load("hmf", "LCDM", redshift)
        assert art.base_artifact.meta["fit_identity"] == base.strict.meta["fit_identity"]
        assert (reg.entry("hmf", gravity, redshift)["depends"][0]["pinned_sha256"]
                == reg.entry("hmf", "LCDM", redshift)["sha256"])
        np.testing.assert_array_equal(art.base_artifact.predict(theta[:, :4]),
                                      base.predict(theta[:, :4]))


def test_released_consumers_keep_their_trained_ingredient(released):
    reg, _ = released
    report = reg.check()
    assert report["problems"] == [], report["problems"]
    for gravity in ("LCDM", "fRn1"):
        art = reg.load("hmf", gravity, 0.25)
        # b_diff is the one consumer left since the removal of the old xi_hh chain, b_nbar and the velocity
        # recipes (2026-11-12)
        for prop in ("b_diff",):
            dep = reg.dependency_info(prop, "hmf", gravity, 0.25)
            assert dep["component"] == "historical_raw"
            assert reg.load_dependency(prop, "hmf", gravity, 0.25) is art.raw
