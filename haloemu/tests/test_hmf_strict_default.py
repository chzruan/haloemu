"""Strict-only live HMF contract, with explicit preserved historical raw access."""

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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from haloemu.core import memo
from haloemu.registry import ArtifactIntegrityError, Registry, meta_path


KEYS = ("Omega_m", "h", "n_s", "S_8")
THETA = np.array([0.3, 0.67, 0.96, 0.8])
COORD = np.linspace(12.5, 15.5, 31)[:23]
BOUNDS = [[0.2, 0.5, 0.8, 0.6], [0.4, 0.8, 1.1, 1.0]]


class _NumericCurve:
    """Array-only component catches composed-model named-theta regressions."""

    def __init__(self, cleaning, scale):
        self.coord, self.theta_keys = COORD.copy(), KEYS
        self.coord_name = "log10M"
        self.x_mean, self.x_std = THETA.copy(), np.ones(4)
        self.scale = scale
        self.meta = {
            "cleaning": cleaning, "bracket": cleaning, "gravity": "LCDM",
            "redshift": 0.25, "theta_bounds": copy.deepcopy(BOUNDS),
            "default_route": "legacy", "quantity": "n_gt_M",
            "targets_sha256": "1" * 64, "compact_sha256": "2" * 64,
            "rule_sha256": "3" * 64,
            "estimator": {"log10M_upper_inclusive": 15.5,
                          "mass_definition": "Mtot", "mass_units": "Msun/h",
                          "density_units": "(h/Mpc)^3"},
        }

    @memo.memoized
    def predict(self, theta, *, route=None, return_var=False, seed_debias=None):
        x = np.atleast_2d(np.asarray(theta, dtype=float))
        if route not in (None, "legacy", "coarse", "extrap"):
            raise ValueError("unknown historical route")
        factor = 2 if route == "extrap" else 1
        out = factor * self.scale * (1 + x[:, :1]) * np.exp(-(self.coord - 12.5))
        return (out, out**2 * 0.01) if return_var else out

    def predict_cov(self, theta, *, route=None, seed_debias=None):
        out = self.predict(theta, route=route)
        return np.array([np.diag(row**2 * 0.01) for row in out])

    def predict_mass(self, theta, mass, *, route=None, **kwargs):
        if route != "extrap":
            from haloemu.registry import MassPredictionNotSupportedError
            raise MassPredictionNotSupportedError("historical legacy interface")
        x = np.asarray(theta, dtype=float)
        out = 2 * self.scale * (1 + np.atleast_2d(x)[:, :1]) * np.exp(-(np.atleast_1d(mass) - 12.5))
        return out[0] if x.ndim == 1 else out


def _router():
    from haloemu.properties.hmf_strict_routes import HMFStrictRouter
    strict = _NumericCurve("strict", .97)
    return HMFStrictRouter(
        strict_artifact=strict,
        raw_artifact=_NumericCurve("raw", 1.),
        meta={**strict.meta, "default_cleaning": "strict", "default_route": "strict",
              "routes": {"strict": "bounded strict", "raw": "explicit historical replay"}})


@pytest.fixture
def registry(tmp_path):
    root = tmp_path / "registry"
    root.mkdir()
    reg = Registry(root=str(root))
    art = _router()
    reg.register("hmf", "LCDM", .25, artifact=art, meta=art.meta)
    return Registry(root=str(root)), root


def test_only_strict_new_component_is_served_by_default(registry):
    reg, _ = registry
    art = reg.load("hmf", "LCDM", .25)
    assert not hasattr(art, "exact")
    assert art.meta["default_cleaning"] == art.meta["cleaning"] == "strict"
    default = reg.predict("hmf", "LCDM", .25, THETA)
    np.testing.assert_array_equal(default, art.strict.predict(THETA))
    for route in (None, "strict", "coarse"):
        np.testing.assert_array_equal(default, reg.predict("hmf", "LCDM", .25, THETA, route=route))
    raw = reg.predict("hmf", "LCDM", .25, THETA, cleaning="raw")
    np.testing.assert_allclose(default / raw, .97, rtol=2e-15)


@pytest.mark.parametrize("method", ("predict", "predict_cov", "predict_mass", "mass_from_abundance"))
@pytest.mark.parametrize("invalid", ({"cleaning": "exact"}, {"route": "extrap"},
                                    {"route": "legacy"}, {"cleaning": "unknown"},
                                    {"cleaning": "raw", "route": "strict"}))
def test_unsupported_calls_never_fall_back_to_raw(registry, method, invalid):
    reg, _ = registry
    art = reg.load("hmf", "LCDM", .25)
    args = ((THETA,) if method in ("predict", "predict_cov") else
            (THETA, [13.] if method == "predict_mass" else [.4]))
    with pytest.raises(ValueError):
        getattr(art, method)(*args, **invalid)


@pytest.mark.parametrize("cleaning", ("strict", "raw"))
@pytest.mark.parametrize("method", ("predict", "predict_cov"))
def test_named_and_batched_theta_reaches_numeric_components(registry, cleaning, method):
    reg, _ = registry
    art = reg.load("hmf", "LCDM", .25)
    named = dict(zip(KEYS[::-1], THETA[::-1]))
    expected = getattr(art, method)(THETA, cleaning=cleaning)
    np.testing.assert_array_equal(getattr(art, method)(named, cleaning=cleaning), expected)
    np.testing.assert_array_equal(getattr(art, method)([named, named], cleaning=cleaning),
                                  getattr(art, method)([THETA, THETA], cleaning=cleaning))


def test_raw_extrapolation_requires_explicit_raw_selection(registry):
    reg, _ = registry
    named = dict(zip(KEYS, THETA))
    art = reg.load("hmf", "LCDM", .25)
    np.testing.assert_array_equal(art.predict(named, cleaning="raw", route="extrap"),
                                  art.raw.predict(THETA, route="extrap"))
    np.testing.assert_array_equal(reg.predict_mass("hmf", "LCDM", .25, named, [15.9],
                                                  cleaning="raw", route="extrap"),
                                  art.raw.predict_mass(THETA, [15.9], route="extrap"))


def test_supported_mass_interpolation_inverse_and_domain(registry):
    reg, _ = registry
    art = reg.load("hmf", "LCDM", .25)
    named = dict(zip(KEYS, THETA))
    knots = reg.predict_mass("hmf", "LCDM", .25, named, COORD)
    np.testing.assert_allclose(knots, art.strict.predict(THETA)[0], rtol=1e-14)
    mass = np.linspace(COORD[0], COORD[-1], 17)
    abundance = art.predict_mass(named, mass)
    np.testing.assert_allclose(art.mass_from_abundance(named, abundance), mass, rtol=0, atol=2e-10)
    for outside in ([COORD[0] - .001], [COORD[-1] + .001], [15.5], [16.5], [np.nan]):
        with pytest.raises(ValueError):
            reg.predict_mass("hmf", "LCDM", .25, named, outside)
    for outside in ([knots[0] * 1.001], [knots[-1] * .999], [0.], [np.nan]):
        with pytest.raises(ValueError):
            art.mass_from_abundance(named, outside)
    theta = THETA.copy()
    theta[0] = .401
    for method, args in (("predict", (theta,)), ("predict_cov", (theta,)),
                         ("predict_mass", (theta, [13.])), ("mass_from_abundance", (theta, [.4]))):
        with pytest.raises(ValueError):
            getattr(art, method)(*args)


def test_memo_scope_keeps_strict_raw_and_historical_routes_distinct(registry):
    reg, _ = registry
    art = reg.load("hmf", "LCDM", .25)
    reference = {"strict": art.predict(THETA), "raw": art.predict(THETA, cleaning="raw"),
                 "extrap": art.predict(THETA, cleaning="raw", route="extrap")}
    for order in (("strict", "raw", "extrap"), ("extrap", "raw", "strict")):
        with memo.scope():
            for label in order:
                options = {} if label == "strict" else {"cleaning": "raw"}
                if label == "extrap": options["route"] = "extrap"
                value = art.predict(THETA, **options)
                np.testing.assert_array_equal(value, reference[label])
                value[:] = -1
                np.testing.assert_array_equal(art.predict(THETA, **options), reference[label])
            with pytest.raises(ValueError):
                art.predict(THETA, route="extrap")


@pytest.mark.parametrize("mutation", ({"default_cleaning": "raw"}, {"default_cleaning": "exact"},
                                      {"default_route": "legacy"},
                                      {"bracket": "raw"}, {"bracket": "exact"},
                                      {"cleaning": "raw"}, {"bounded_log10M_upper_inclusive": 16.5},
                                      {"historical_extrapolation_cleaning": "strict"}))
def test_registry_overlay_cannot_reverse_strict_default_or_relabel(registry, mutation):
    _, root = registry
    path = Path(meta_path("hmf", "LCDM", .25, root=str(root)))
    metadata = json.loads(path.read_text())
    path.write_text(json.dumps({**metadata, **mutation}))
    with pytest.raises(ArtifactIntegrityError):
        Registry(root=str(root)).predict("hmf", "LCDM", .25, THETA)
    with pytest.raises(ValueError):
        Registry(root=str(root), verify=False).predict("hmf", "LCDM", .25, THETA)


def test_pickle_keeps_default_components_and_covariance(registry):
    reg, _ = registry
    art = reg.load("hmf", "LCDM", .25)
    restored = pickle.loads(pickle.dumps(art))
    assert not hasattr(restored, "exact")
    np.testing.assert_array_equal(restored.predict(THETA), art.predict(THETA))
    for cleaning in ("strict", "raw"):
        _, variance = restored.predict(THETA, cleaning=cleaning, return_var=True)
        covariance = restored.predict_cov(THETA, cleaning=cleaning)
        np.testing.assert_allclose(np.diagonal(covariance, axis1=-2, axis2=-1), variance, rtol=1e-12)


def test_nbar_uses_strict_support_even_after_old_tail_cache(registry):
    from haloemu.properties.bias_differential.nbar import (
        NBAR_ROUTE_VERSION, _TAIL_CACHE_ATTR, _validate_hmf_tail_artifact, nbar_from_hmf_artifact)
    reg, _ = registry
    art = reg.load("hmf", "LCDM", .25)
    setattr(art, _TAIL_CACHE_ATTR, {"route_version": NBAR_ROUTE_VERSION, "grid": COORD.copy(),
                                  "trained_max": COORD[-1], "tail_max": COORD[-1] + .5, "curves": {}})
    spec = _validate_hmf_tail_artifact(art)
    assert spec["bounded"] and spec["tail_max"] == COORD[-1]
    masses = [COORD[0], 13.5, COORD[-1]]
    np.testing.assert_array_equal(nbar_from_hmf_artifact(art, THETA, masses), art.predict_mass(THETA, masses))
    for outside in ([COORD[0] - .001], [COORD[-1] + .001]):
        with pytest.raises(ValueError):
            nbar_from_hmf_artifact(art, THETA, outside)
    with pytest.raises(ValueError):
        nbar_from_hmf_artifact(art, [THETA, THETA], masses)


def test_nbar_rejects_unbounded_bare_cleaned_artifact():
    from haloemu.properties.bias_differential.nbar import nbar_from_hmf_artifact
    with pytest.raises(ValueError):
        nbar_from_hmf_artifact(_NumericCurve("strict", .97), THETA, [13.])


@pytest.mark.parametrize("field,value", (("gravity", "fRn1"), ("redshift", 0.),
                                        ("targets_sha256", "9" * 64),
                                        ("compact_sha256", "9" * 64),
                                        ("rule_sha256", "9" * 64),
                                        ("theta_bounds", [[0.] * 4, [1.] * 4]),
                                        ("release_status", "validated"),
                                        ("available_cleanings", ["strict", "exact"]),
                                        ("design_sha256", "9" * 64),
                                        ("components", {"historical_raw": {"sha256": "9" * 64}}),
                                        ("estimator", {"log10M_upper_inclusive": 16.5}),
                                        ("routes", {"strict": "unbounded"}),
                                        ("quantity", "differential_counts"),
                                        ("accuracy", {"validated": True})))
def test_overlay_cannot_change_component_identity(registry, field, value):
    _, root = registry
    path = Path(meta_path("hmf", "LCDM", .25, root=str(root)))
    data = json.loads(path.read_text())
    data[field] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ArtifactIntegrityError):
        Registry(root=str(root)).load("hmf", "LCDM", .25)
    with pytest.raises(ValueError):
        Registry(root=str(root), verify=False).load("hmf", "LCDM", .25)
    assert any(p['kind'] == 'metadata' for p in Registry(root=str(root), verify=False).check()['problems'])


def test_explicit_strict_extrapolation_is_rejected(registry):
    reg, _ = registry
    for mass in ([13.0], [15.0]):
        with pytest.raises(ValueError, match='extrapolate=True'):
            reg.predict_mass('hmf', 'LCDM', .25, THETA, mass, extrapolate=True)
    np.testing.assert_array_equal(
        reg.predict_mass('hmf', 'LCDM', .25, THETA, [13.0]),
        reg.predict_mass('hmf', 'LCDM', .25, THETA, [13.0], extrapolate=False))


def test_recipe_component_requires_explicit_selector_and_matching_pin(tmp_path):
    art = _router()
    # Reconstruct the synthetic router with an original raw file identity.
    meta = {**art.meta, 'components': {'historical_raw': {
        'sha256': '5' * 64, 'default_route': 'legacy'}}}
    art = type(art)(strict_artifact=art.strict, raw_artifact=art.raw, meta=meta)
    reg = Registry(root=str(tmp_path))
    reg.register('hmf', 'LCDM', .25, artifact=art, meta=art.meta)
    # register() normally pins the wrapper. The explicit selector retains the
    # consumer's prior component pin instead; no pin refresh is appropriate.
    man = reg.manifest()
    dep = {'property': 'hmf', 'dep_kind': 'predict-time', 'pinned_sha256': '5' * 64,
           'component': 'historical_raw', 'cleaning': 'raw', 'route': 'legacy'}
    man['artifacts'].append({'key': 'b_diff/LCDM/z0.25', 'property': 'b_diff',
                            'gravity': 'LCDM', 'redshift': .25, 'kind': 'derived',
                            'depends': [dep]})
    reg._write_manifest(man)
    np.testing.assert_array_equal(reg.load_dependency('b_diff', 'hmf', 'LCDM', .25).predict(THETA),
                                  art.raw.predict(THETA))
    np.testing.assert_array_equal(reg.predict('hmf', 'LCDM', .25, THETA), art.strict.predict(THETA))
    assert reg.check()['problems'] == []
    for mutation in ({'pinned_sha256': '6' * 64}, {'route': 'extrap'},
                     {'cleaning': 'strict'}, {'component': 'strict'}):
        changed = copy.deepcopy(man)
        changed['artifacts'][-1]['depends'][0].update(mutation)
        reg._write_manifest(changed)
        with pytest.raises(ArtifactIntegrityError):
            reg.load_dependency('b_diff', 'hmf', 'LCDM', .25)
        assert any(p['kind'] == 'pin' for p in reg.check()['problems'])
    # Without a component selector, an ordinary dependency still means strict.
    changed['artifacts'][-1]['depends'][0] = {'property': 'hmf'}
    reg._write_manifest(changed)
    assert reg.load_dependency('b_diff', 'hmf', 'LCDM', .25) is reg.load('hmf', 'LCDM', .25)
    entry = reg.register('b_diff', 'LCDM', .25, kind='derived', depends=[dep])
    assert entry['depends'][0]['pinned_sha256'] == '5' * 64
    with pytest.raises(ArtifactIntegrityError):
        reg.register('b_diff', 'LCDM', .25, kind='derived',
                     depends=[{**dep, 'pinned_sha256': '6' * 64}])


@pytest.mark.parametrize("metadata_routes", (True, False))
def test_cli_refuses_router_overwrite_before_assembly(registry, monkeypatch, capsys, metadata_routes):
    from types import SimpleNamespace
    from haloemu.cli import _routed_entry, cmd_train
    from haloemu.properties import get_plugin_class
    reg, root = registry
    if not metadata_routes:
        path = Path(meta_path("hmf", "LCDM", .25, root=str(root)))
        metadata = json.loads(path.read_text())
        del metadata["routes"]
        path.write_text(json.dumps(metadata))
    assert _routed_entry(reg, "hmf", "LCDM", .25) is not None
    def forbidden(*args, **kwargs):
        pytest.fail("ordinary training reached measurement-capable assembly")
    monkeypatch.setattr(get_plugin_class("hmf"), "assemble", forbidden)
    args = SimpleNamespace(property="hmf", gravity="LCDM", redshift=.25,
                           root=str(root), force_legacy=False)
    assert cmd_train(args) == 2
    assert "refusing to overwrite" in capsys.readouterr().err


def test_nbar_protocol_distinguishes_bounded_support_from_raw_tail(registry):
    from haloemu.properties.bias_differential.nbar import NBAR_ROUTE_VERSION, _validate_hmf_tail_artifact
    reg, _ = registry
    art = reg.load("hmf", "LCDM", .25)
    strict = _validate_hmf_tail_artifact(art)
    raw = _validate_hmf_tail_artifact(art.raw)
    assert NBAR_ROUTE_VERSION == strict["route_version"] == raw["route_version"] == 4
    assert strict["route"] == "bounded-native" and strict["tail_model_version"] is None
    assert raw["route"] == "historical-schechter" and raw["tail_model_version"] == 3
    assert strict["tail_max"] == COORD[-1] and raw["tail_max"] == COORD[-1] + .5


@pytest.fixture(scope="module")
def production_registry():
    """Exercise stage or live explicitly, without any registration or edits."""
    location = os.environ.get("HALOEMU_STRICT_TEST_REGISTRY")
    if location is None:
        pytest.skip("set HALOEMU_STRICT_TEST_REGISTRY to a staged root or LIVE")
    promotion = Path(__file__).resolve().parents[2] / "analysis/hmf_strict_default_20260909_v1"
    receipt = json.loads((promotion / "provenance/stage.json").read_text())
    reg = Registry() if location == "LIVE" else Registry(root=location)
    legacy = Registry(root=str(promotion / 'legacy-registry'))
    assert legacy.check() == {"checked": 4, "problems": []}
    current = json.loads((promotion.parent / 'hmf_review_fixes_20260909_v1/serving.json').read_text())
    for path, expected in current["serving_source_sha256"].items():
        assert hashlib.sha256((promotion.parents[1] / path).read_bytes()).hexdigest() == expected
    return reg, legacy, receipt


@pytest.mark.parametrize("gravity,redshift", (("LCDM", 0.), ("LCDM", .25), ("fRn1", 0.), ("fRn1", .25)))
def test_actual_strict_default_all_design_rows_and_public_routes(production_registry, gravity, redshift, monkeypatch):
    import h5py
    from types import SimpleNamespace
    from haloemu.cli import _routed_entry, cmd_train
    from haloemu.properties import get_plugin_class
    from haloemu.properties.hmf_strict_routes import HMFStrictRouter
    from haloemu.properties.bias_differential.nbar import _validate_hmf_tail_artifact, nbar_from_hmf_artifact
    from haloemu.registry import artifact_path
    reg, legacy, receipt = production_registry
    endpoint = receipt["endpoints"][f"{gravity}/z{redshift:.2f}"]
    art = reg.load("hmf", gravity, redshift)
    assert isinstance(art, HMFStrictRouter) and not hasattr(art, "exact")
    assert art.meta["default_cleaning"] == art.meta["default_route"] == art.meta["cleaning"] == art.meta["bracket"] == "strict"
    assert art.meta["available_cleanings"] == ["strict", "raw"]
    assert set(art.meta["components"]) == {"strict", "historical_raw"}
    assert art.meta["routes"]
    strict_identity = endpoint["components"]["strict"]
    assert art.strict.meta["fit_identity"] == strict_identity["fit_identity"]
    assert art.strict.meta["base_identity"] == strict_identity["base_identity"]
    path = Path(artifact_path("hmf", gravity, redshift, reg.root))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == endpoint["entry"]["sha256"] == reg.entry("hmf", gravity, redshift)["sha256"]
    with h5py.File(Path(strict_identity["path"]).with_name("evidence.hdf5")) as f:
        theta, saved, variance = (f[f"full/{name}"][:] for name in ("theta", "prediction", "variance"))
    mean, actual_variance = reg.predict("hmf", gravity, redshift, theta, return_var=True)
    np.testing.assert_array_equal(mean, saved)
    np.testing.assert_array_equal(actual_variance, variance)
    for route in ("strict", "coarse"):
        np.testing.assert_array_equal(reg.predict("hmf", gravity, redshift, theta, route=route), saved)
    point = theta[10]
    named = dict(zip(art.theta_keys[::-1], point[::-1]))
    named_batch = [dict(zip(art.theta_keys[::-1], row[::-1])) for row in theta[[10, 31]]]
    np.testing.assert_array_equal(reg.predict("hmf", gravity, redshift, named), art.strict.predict(point))
    np.testing.assert_array_equal(reg.predict("hmf", gravity, redshift, named_batch), art.strict.predict(theta[[10, 31]]))
    np.testing.assert_array_equal(art.predict_cov(named), art.strict.predict_cov(point))
    raw = legacy.load("hmf", gravity, redshift)
    np.testing.assert_array_equal(reg.predict("hmf", gravity, redshift, theta, cleaning="raw"), raw.predict(theta))
    np.testing.assert_array_equal(art.predict(named, cleaning="raw", route="extrap"), raw.predict(point, route="extrap"))
    np.testing.assert_array_equal(reg.predict_mass("hmf", gravity, redshift, named, [15.9], cleaning="raw", route="extrap"),
                                  raw.predict_mass(point, [15.9], route="extrap"))
    masses = np.linspace(art.coord[0], art.coord[-1], 17)
    density = reg.predict_mass("hmf", gravity, redshift, named, masses)
    np.testing.assert_allclose(art.mass_from_abundance(named, density), masses, rtol=0, atol=2e-10)
    np.testing.assert_array_equal(nbar_from_hmf_artifact(art, named, masses), density)
    spec = _validate_hmf_tail_artifact(art)
    assert spec["route"] == "bounded-native" and spec["tail_model_version"] is None
    assert spec["tail_max"] == art.coord[-1]
    with pytest.raises(ValueError):
        nbar_from_hmf_artifact(art, point, [art.coord[-1] + .001])
    for method in ("predict", "predict_cov", "predict_mass", "mass_from_abundance"):
        args = ((named,) if method in ("predict", "predict_cov") else
                (named, [13.] if method == "predict_mass" else [density[0]]))
        for options in ({"cleaning": "exact"}, {"route": "legacy"}, {"route": "extrap"}):
            with pytest.raises(ValueError):
                getattr(art, method)(*args, **options)
    with memo.scope():
        np.testing.assert_array_equal(art.predict(named, cleaning="raw"), raw.predict(point))
        np.testing.assert_array_equal(art.predict(named), art.strict.predict(point))
        np.testing.assert_array_equal(art.predict(named, cleaning="raw", route="extrap"), raw.predict(point, route="extrap"))
        np.testing.assert_array_equal(art.predict(named), art.strict.predict(point))
    assert _routed_entry(reg, "hmf", gravity, redshift) is not None
    def forbidden(*args, **kwargs):
        pytest.fail("staged/live ordinary training reached measurement-capable assembly")
    monkeypatch.setattr(get_plugin_class("hmf"), "assemble", forbidden)
    # The package default stores its manifest beside artifacts/, whereas
    # explicit custom roots store manifest.json inside that root.
    cli_root = None if os.environ.get("HALOEMU_STRICT_TEST_REGISTRY") == "LIVE" else reg.root
    assert cmd_train(SimpleNamespace(property="hmf", gravity=gravity, redshift=redshift,
                                    root=cli_root, force_legacy=False)) == 2
    if gravity == "fRn1":
        base = reg.load("hmf", "LCDM", redshift)
        assert art.base_artifact.meta["fit_identity"] == base.strict.meta["fit_identity"]
        assert reg.entry("hmf", gravity, redshift)["depends"][0]["pinned_sha256"] == reg.entry("hmf", "LCDM", redshift)["sha256"]


def test_actual_registry_audits_explicit_historical_consumer_pins(production_registry):
    reg, _, _ = production_registry
    report = reg.check()
    # b_diff is the one remaining recipe on the stored raw mass function (the old xi_hh chain and the velocity
    # recipes, removed on 2026-11-12, were the others); 24 trained emulators are left in the inventory
    expected = {f"{prop}/{gravity}/z0.25" for prop in ("b_diff",) for gravity in ("LCDM", "fRn1")}
    assert report["checked"] == 24
    assert report["problems"] == []
    for name in expected:
        prop, gravity, z = name.split('/')
        dep = reg.dependency_info(prop, 'hmf', gravity, float(z[1:]))
        assert dep['component'] == 'historical_raw'
        assert dep['cleaning'] == 'raw' and dep['route'] == 'legacy'
        assert reg.load_dependency(prop, 'hmf', gravity, float(z[1:])) is reg.load('hmf', gravity, float(z[1:])).raw
