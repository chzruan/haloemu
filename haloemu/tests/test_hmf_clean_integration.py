"""Public HMF bracket routing checks in isolated temporary registries."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from haloemu.core.theta import as_matrix
from haloemu.registry import MassPredictionNotSupportedError, Registry, meta_path


KEYS = ("Omega_m", "h", "n_s", "S_8")
THETA = np.array([0.3, 0.67, 0.96, 0.8])
COORD = np.linspace(12.5, 15.5, 31)[:23]
BOUNDS = [[0.2, 0.5, 0.8, 0.6], [0.4, 0.8, 1.1, 1.0]]


class _CurveArtifact:
    """Simple physical-unit curve with distinguishable brackets and routes."""

    def __init__(self, bracket, scale):
        self.coord = COORD.copy()
        self.coord_name = "log10M"
        self.theta_keys = KEYS
        self.x_mean = THETA.copy()
        self.x_std = np.ones(4)
        self.scale = scale
        self.meta = {
            "bracket": bracket, "cleaning": bracket, "gravity": "LCDM",
            "redshift": 0.25, "theta_bounds": copy.deepcopy(BOUNDS),
            "default_route": "legacy", "quantity": "n_gt_M",
            "targets_sha256": "1" * 64, "compact_sha256": "2" * 64,
            "rule_sha256": "3" * 64,
            "estimator": {"log10M_upper_inclusive": 15.5,
                          "mass_definition": "Mtot", "mass_units": "Msun/h",
                          "density_units": "(h/Mpc)^3"},
        }

    def predict(self, theta, *, route=None, return_var=False, seed_debias=None):
        x = as_matrix(theta, self.theta_keys)
        route = self.meta.get("default_route", "legacy") if route is None else route
        if route not in ("legacy", "coarse", "extrap"):
            raise ValueError("unknown route")
        amplitude = self.scale * (2 if route == "extrap" else 1)
        prediction = amplitude * (1 + x[:, :1]) * np.exp(-(self.coord - 12.5))[None, :]
        return (prediction, prediction ** 2 * 0.01) if return_var else prediction

    def predict_cov(self, theta, *, route=None, seed_debias=None):
        prediction = self.predict(theta, route=route)
        return np.array([np.diag(row ** 2 * 0.01) for row in prediction])

    def predict_mass(self, theta, log10M, *, route=None, **kwargs):
        if route != "extrap":
            raise MassPredictionNotSupportedError("historical legacy interface")
        x = as_matrix(theta, self.theta_keys)
        mass = np.atleast_1d(log10M)
        prediction = 2 * self.scale * (1 + x[:, :1]) * np.exp(-(mass - 12.5))[None, :]
        return prediction[0] if len(x) == 1 else prediction


def route_class():
    from haloemu.properties.hmf_clean_routes import HMFBracketRouter
    return HMFBracketRouter


class _ArrayOnlyCurveArtifact(_CurveArtifact):
    """Mirror composed artifacts whose internal base accepts numeric theta."""

    def predict(self, theta, **kwargs):
        return super().predict(np.asarray(theta, dtype=float), **kwargs)

    def predict_cov(self, theta, **kwargs):
        return super().predict_cov(np.asarray(theta, dtype=float), **kwargs)

    def predict_mass(self, theta, log10M, **kwargs):
        return super().predict_mass(np.asarray(theta, dtype=float), log10M, **kwargs)


def make_router(artifact_type=_CurveArtifact):
    return route_class()(
        strict_artifact=artifact_type("strict", 0.97),
        exact_artifact=artifact_type("exact", 0.999),
        raw_artifact=artifact_type("raw", 1.0),
        meta={"default_cleaning": "strict", "gravity": "LCDM", "redshift": 0.25},
    )


@pytest.fixture
def isolated_registry(tmp_path):
    root = tmp_path / "registry"
    root.mkdir()
    registry = Registry(root=str(root))
    art = make_router()
    registry.register("hmf", "LCDM", 0.25, artifact=art, meta=art.meta)
    return Registry(root=str(root)), root


def test_public_default_is_strict_with_explicit_exact_and_raw(isolated_registry):
    registry, _ = isolated_registry
    strict = registry.predict("hmf", "LCDM", 0.25, THETA)
    exact = registry.predict("hmf", "LCDM", 0.25, THETA, cleaning="exact")
    raw = registry.predict("hmf", "LCDM", 0.25, THETA, cleaning="raw")
    np.testing.assert_allclose(strict / raw, 0.97, rtol=2e-15, atol=0)
    np.testing.assert_allclose(exact / raw, 0.999, rtol=2e-15, atol=0)
    assert np.array_equal(strict, registry.predict("hmf", "LCDM", 0.25, THETA, cleaning="strict"))
    assert strict.shape == (1, 23)
    assert np.all(np.diff(strict, axis=1) < 0)


def test_registry_metadata_overlay_controls_default(isolated_registry):
    registry, root = isolated_registry
    before = registry.predict("hmf", "LCDM", 0.25, THETA)
    path = Path(meta_path("hmf", "LCDM", 0.25, root=str(root)))
    metadata = json.loads(path.read_text())
    metadata["default_cleaning"] = "exact"
    path.write_text(json.dumps(metadata))
    reloaded = Registry(root=str(root))
    default = reloaded.predict("hmf", "LCDM", 0.25, THETA)
    assert not np.array_equal(default, before)
    assert np.array_equal(default, registry.predict("hmf", "LCDM", 0.25, THETA, cleaning="exact"))


@pytest.mark.parametrize("bracket", ("strict", "exact"))
@pytest.mark.parametrize("method", ("predict", "predict_cov", "predict_mass"))
def test_cleaned_extrapolation_fails_without_raw_fallback(isolated_registry, bracket, method):
    registry, _ = isolated_registry
    art = registry.load("hmf", "LCDM", 0.25)
    with pytest.raises((ValueError, MassPredictionNotSupportedError)):
        if method == "predict_mass":
            registry.predict_mass("hmf", "LCDM", 0.25, THETA, [13.], cleaning=bracket, route="extrap")
        else:
            getattr(art, method)(THETA, cleaning=bracket, route="extrap")


def test_explicit_raw_keeps_historical_route(isolated_registry):
    registry, _ = isolated_registry
    raw = registry.predict("hmf", "LCDM", 0.25, THETA, cleaning="raw")
    extrap = registry.predict("hmf", "LCDM", 0.25, THETA, cleaning="raw", route="extrap")
    assert np.array_equal(extrap, 2 * raw)
    mass = registry.predict_mass("hmf", "LCDM", 0.25, THETA, [15.9], cleaning="raw", route="extrap")
    assert np.all(mass > 0)
    with pytest.raises(MassPredictionNotSupportedError):
        registry.predict_mass("hmf", "LCDM", 0.25, THETA, [13.], cleaning="raw", route="legacy")


@pytest.mark.parametrize("bracket", ("strict", "exact"))
def test_cleaned_mass_interpolation_is_bounded_and_agrees_at_knots(isolated_registry, bracket):
    registry, _ = isolated_registry
    knots = registry.predict("hmf", "LCDM", 0.25, THETA, cleaning=bracket)[0]
    interp = registry.predict_mass("hmf", "LCDM", 0.25, THETA, COORD, cleaning=bracket)
    np.testing.assert_allclose(np.squeeze(interp), knots, rtol=3e-15, atol=0)
    for outside in ([12.49], [14.71], [15.5], [np.nan]):
        with pytest.raises(ValueError):
            registry.predict_mass("hmf", "LCDM", 0.25, THETA, outside, cleaning=bracket)


@pytest.mark.parametrize("bracket", ("strict", "exact"))
def test_abundance_inverse_respects_bounded_support(isolated_registry, bracket):
    registry, _ = isolated_registry
    art = registry.load("hmf", "LCDM", 0.25)
    pred = registry.predict("hmf", "LCDM", 0.25, THETA, cleaning=bracket)[0]
    inversion = art.mass_from_abundance(THETA, pred[[0, 10, -1]], cleaning=bracket)
    np.testing.assert_allclose(np.squeeze(inversion), COORD[[0, 10, -1]], rtol=0, atol=1e-10)
    for invalid in ([pred[0] * 1.001], [pred[-1] * 0.999], [0.], [-1.], [np.nan]):
        with pytest.raises(ValueError):
            art.mass_from_abundance(THETA, invalid, cleaning=bracket)


@pytest.mark.parametrize("method", ("predict", "predict_cov", "predict_mass", "mass_from_abundance"))
def test_theta_domain_is_not_broadened(isolated_registry, method):
    registry, _ = isolated_registry
    art = registry.load("hmf", "LCDM", 0.25)
    theta = THETA.copy()
    theta[0] = 0.401
    with pytest.raises(ValueError):
        if method == "predict_mass": getattr(art, method)(theta, [13.])
        elif method == "mass_from_abundance": getattr(art, method)(theta, [0.3])
        else: getattr(art, method)(theta)


def test_brackets_cannot_be_relabelled_by_component_or_overlay(isolated_registry):
    bad = _CurveArtifact("raw", 1.0)
    with pytest.raises(ValueError):
        route_class()(strict_artifact=bad, exact_artifact=_CurveArtifact("exact", 1.),
                      raw_artifact=_CurveArtifact("raw", 1.), meta={})
    _, root = isolated_registry
    path = Path(meta_path("hmf", "LCDM", 0.25, root=str(root)))
    metadata = json.loads(path.read_text())
    metadata["cleaning"] = "raw"
    metadata["bracket"] = "raw"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        Registry(root=str(root)).predict("hmf", "LCDM", 0.25, THETA)


@pytest.mark.parametrize("mutation", ("gravity", "redshift", "coord", "theta_keys", "ceiling"))
def test_component_contract_mismatch_rejected(mutation):
    exact = _CurveArtifact("exact", 1.)
    if mutation == "gravity": exact.meta["gravity"] = "fRn1"
    elif mutation == "redshift": exact.meta["redshift"] = 0.
    elif mutation == "coord": exact.coord = exact.coord + 0.01
    elif mutation == "theta_keys": exact.theta_keys = tuple(reversed(KEYS))
    elif mutation == "ceiling": exact.meta["estimator"]["log10M_upper_inclusive"] = 16.5
    with pytest.raises(ValueError):
        route_class()(strict_artifact=_CurveArtifact("strict", 1.), exact_artifact=exact,
                      raw_artifact=_CurveArtifact("raw", 1.), meta={})


def test_serializer_keeps_component_routing_and_covariance(isolated_registry):
    registry, _ = isolated_registry
    art = registry.load("hmf", "LCDM", 0.25)
    restored = pickle.loads(pickle.dumps(art))
    for bracket in ("raw", "exact", "strict"):
        named = dict(zip(KEYS, THETA))
        mean, variance = restored.predict(named, cleaning=bracket, return_var=True)
        covariance = restored.predict_cov(THETA, cleaning=bracket)
        assert np.array_equal(mean, registry.predict("hmf", "LCDM", 0.25, THETA, cleaning=bracket))
        assert np.array_equal(np.diagonal(covariance, axis1=1, axis2=2), variance)


@pytest.mark.parametrize("bracket", ("strict", "exact", "raw"))
@pytest.mark.parametrize("method", ("predict", "predict_cov"))
def test_named_theta_normalized_before_array_only_component(bracket, method):
    router = make_router(artifact_type=_ArrayOnlyCurveArtifact)
    named = dict(zip(KEYS[::-1], THETA[::-1]))
    result = getattr(router, method)(named, cleaning=bracket)
    expected = getattr(router, method)(THETA, cleaning=bracket)
    assert np.array_equal(result, expected)
    batched = getattr(router, method)([named, named], cleaning=bracket)
    assert np.array_equal(batched, np.repeat(expected, 2, axis=0))


@pytest.mark.parametrize("bracket", ("strict", "exact"))
@pytest.mark.parametrize("method", ("predict_mass", "mass_from_abundance"))
def test_named_theta_normalized_in_bounded_mass_interfaces(bracket, method):
    router = make_router(artifact_type=_ArrayOnlyCurveArtifact)
    named = dict(zip(KEYS, THETA))
    argument = (np.array([12.5, 13.2, 14.7]) if method == "predict_mass"
                else router.predict(THETA, cleaning=bracket)[0, [0, 7, -1]])
    result = getattr(router, method)(named, argument, cleaning=bracket)
    expected = getattr(router, method)(THETA, argument, cleaning=bracket)
    assert np.array_equal(result, expected)


def test_named_theta_normalized_before_historical_raw_mass_delegation():
    router = make_router(artifact_type=_ArrayOnlyCurveArtifact)
    named = dict(zip(KEYS, THETA))
    actual = router.predict_mass(named, [15.9], cleaning="raw", route="extrap")
    expected = router.predict_mass(THETA, [15.9], cleaning="raw", route="extrap")
    assert np.array_equal(actual, expected)


@pytest.fixture(scope="module")
def production_registry(tmp_path_factory):
    """Explicit opt-in to completed production artifacts, never global writes."""
    campaign = os.environ.get("HALOEMU_HMF_TEST_CAMPAIGN")
    if campaign is None:
        pytest.skip("set HALOEMU_HMF_TEST_CAMPAIGN for real candidate integration")
    import h5py
    from haloemu.registry import artifact_path

    campaign = Path(campaign)
    root = tmp_path_factory.mktemp("production_hmf_registry")
    legacy = Path(__file__).resolve().parents[2] / 'analysis/hmf_strict_default_20260909_v1/legacy-registry'
    reg, historical = Registry(root=str(root)), Registry(root=str(legacy))
    pins = json.loads((campaign / "inputs/historical-served-predictions.json").read_text())
    references, theta = {}, {}
    digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    for entry in pins["artifacts"]:
        _, gravity, ztext = entry["key"].split("/")
        redshift = float(ztext[1:])
        assert digest(artifact_path("hmf", gravity, redshift, historical.root)) == entry["artifact_sha256"]
        assert digest(meta_path("hmf", gravity, redshift, historical.root)) == entry["metadata_sha256"]
        references[("raw", gravity, redshift)] = historical.load("hmf", gravity, redshift)
        for bracket in ("strict", "exact"):
            task = campaign / "runs/main-v1" / bracket / ztext / gravity
            result = json.loads((task / "result.json").read_text())
            assert result["status"] == "completed"
            assert digest(task / "full.pkl") == result["full_pickle_sha256"]
            references[(bracket, gravity, redshift)] = pickle.loads((task / "full.pkl").read_bytes())
            with h5py.File(task / "evidence.hdf5") as evidence:
                theta[(gravity, redshift)] = evidence["full/theta"][:]
    for gravity in ("LCDM", "fRn1"):
        for redshift in (0.0, 0.25):
            strict = references[("strict", gravity, redshift)]
            meta = {**strict.meta, "default_cleaning": "strict",
                    "bounded_log10M_upper_inclusive": 15.5,
                    "historical_extrapolation_cleaning": "raw",
                    "historical_extrapolation_log10M_ceiling": 16.5,
                    "release_status": "unresolved"}
            artifact = route_class()(
                strict_artifact=strict,
                exact_artifact=references[("exact", gravity, redshift)],
                raw_artifact=references[("raw", gravity, redshift)], meta=meta)
            depends = ([] if gravity == "LCDM" else [
                {"property": "hmf", "gravity": "LCDM", "redshift": redshift,
                 "dep_kind": "predict-time"}])
            reg.register("hmf", gravity, redshift, artifact=artifact,
                         meta=artifact.meta, depends=depends)
    reg = Registry(root=str(root))
    assert reg.check() == {"checked": 4, "problems": []}
    return reg, root, references, theta


@pytest.mark.parametrize("gravity", ("LCDM", "fRn1"))
@pytest.mark.parametrize("redshift", (0.0, 0.25))
def test_actual_production_registry_roundtrip(production_registry, gravity, redshift):
    registry, root, references, design = production_registry
    artifact = registry.load("hmf", gravity, redshift)
    theta = design[(gravity, redshift)][10]
    batch = design[(gravity, redshift)][[10, 31]]
    named = dict(zip(artifact.theta_keys[::-1], theta[::-1]))
    named_batch = [dict(zip(artifact.theta_keys[::-1], row[::-1])) for row in batch]
    ordinary = registry.predict("hmf", gravity, redshift, named)
    assert np.array_equal(ordinary, references[("strict", gravity, redshift)].predict(theta))
    for bracket in ("strict", "exact", "raw"):
        reference = references[(bracket, gravity, redshift)]
        mean, variance = registry.predict("hmf", gravity, redshift, theta,
                                          cleaning=bracket, return_var=True)
        np.testing.assert_array_equal(mean, reference.predict(theta))
        np.testing.assert_array_equal(mean, registry.predict("hmf", gravity, redshift, named, cleaning=bracket))
        np.testing.assert_array_equal(
            registry.predict("hmf", gravity, redshift, named_batch, cleaning=bracket),
            registry.predict("hmf", gravity, redshift, batch, cleaning=bracket))
        covariance = artifact.predict_cov(named, cleaning=bracket)
        np.testing.assert_array_equal(covariance, artifact.predict_cov(theta, cleaning=bracket))
        np.testing.assert_array_equal(covariance, reference.predict_cov(theta))
        np.testing.assert_allclose(np.diagonal(covariance, axis1=-2, axis2=-1), variance,
                                   rtol=1e-10, atol=1e-30)
        assert np.isfinite(mean).all() and (mean > 0).all() and (np.diff(mean, axis=-1) < 0).all()
        if bracket == "raw":
            continue
        knots = registry.predict_mass("hmf", gravity, redshift, named,
                                       artifact.coord, cleaning=bracket)
        # log-PCHIP evaluates exp(log(n)); tolerate its floating-point roundoff.
        np.testing.assert_allclose(knots, mean[0], rtol=1e-14, atol=0)
        masses = np.linspace(artifact.coord[0], artifact.coord[-1], 17)
        density = registry.predict_mass("hmf", gravity, redshift, named, masses, cleaning=bracket)
        inverse = artifact.mass_from_abundance(named, density, cleaning=bracket)
        np.testing.assert_allclose(inverse, masses, rtol=0, atol=2e-10)
        np.testing.assert_array_equal(inverse, artifact.mass_from_abundance(theta, density, cleaning=bracket))
        for outside in ([artifact.coord[0] - .001], [artifact.coord[-1] + .001], [15.5], [16.5]):
            with pytest.raises(ValueError):
                registry.predict_mass("hmf", gravity, redshift, named, outside, cleaning=bracket)
        for method in ("predict", "predict_cov", "predict_mass", "mass_from_abundance"):
            args = ((named,) if method in ("predict", "predict_cov") else
                    (named, [13.] if method == "predict_mass" else [density[0]]))
            with pytest.raises(ValueError):
                getattr(artifact, method)(*args, cleaning=bracket, route="extrap")
        outside = theta.copy()
        outside[0] = artifact.strict.meta["theta_bounds"][1][0] + .001
        with pytest.raises(ValueError):
            artifact.predict(outside, cleaning=bracket)
    raw = references[("raw", gravity, redshift)]
    np.testing.assert_array_equal(artifact.predict(named, cleaning="raw", route="extrap"),
                                  raw.predict(theta, route="extrap"))
    np.testing.assert_array_equal(artifact.predict_mass(named, [15.9], cleaning="raw", route="extrap"),
                                  raw.predict_mass(theta, [15.9], route="extrap"))
    restored = pickle.loads(pickle.dumps(artifact))
    np.testing.assert_array_equal(restored.predict(named), ordinary)
    path = Path(meta_path("hmf", gravity, redshift, root=str(root)))
    original = json.loads(path.read_text())
    try:
        path.write_text(json.dumps({**original, "default_cleaning": "exact"}))
        np.testing.assert_array_equal(Registry(root=str(root)).predict("hmf", gravity, redshift, named),
                                      references[("exact", gravity, redshift)].predict(theta))
        for mutation in ({"cleaning": "raw"}, {"bounded_log10M_upper_inclusive": 16.5},
                         {"historical_extrapolation_cleaning": "strict"}):
            path.write_text(json.dumps({**original, **mutation}))
            with pytest.raises(ValueError):
                Registry(root=str(root)).predict("hmf", gravity, redshift, named)
    finally:
        path.write_text(json.dumps(original))
