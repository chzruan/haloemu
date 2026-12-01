"""Historical raw routing fixtures and the current strict HMF default."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from haloemu.properties.hmf_extrap.router import (  # noqa: E402
    HMFRoutedEmulator,
)

ON_COSMA = os.path.isdir(
    "<data>/degrace_pilot/gravity_LCDM")


class _Stub:
    """Minimal SavedEmulator stand-in."""

    def __init__(self, coord, theta_keys, scale):
        self.coord = np.asarray(coord, dtype=np.float64)
        self.theta_keys = tuple(theta_keys)
        self.x_mean = np.zeros(len(theta_keys))
        self.x_std = np.ones(len(theta_keys))
        self.scale = float(scale)

    def predict(self, theta, *, return_var=False, seed_debias=None):
        from haloemu.core.theta import as_matrix
        x = as_matrix(theta, self.theta_keys)
        base = self.scale * np.exp(-self.coord / 4.0)
        out = (1.0 + 0.01 * x[:, :1]) * base[None, :]
        if return_var:
            return out, 1e-6 * out**2
        return out

    def predict_cov(self, theta, *, seed_debias=None):
        # a non-diagonal covariance whose diagonal is predict's variance
        mean, var = self.predict(theta, return_var=True)
        sd = np.sqrt(var)
        rho = 0.5 ** np.abs(np.subtract.outer(np.arange(self.coord.size),
                                              np.arange(self.coord.size)))
        return sd[:, :, None] * sd[:, None, :] * rho[None]


def _router():
    keys4 = ("Omega_m", "h", "n_s", "S_8")
    extrap = _Stub(11.0 + 0.02 * np.arange(251), keys4, 1.0)
    legacy = _Stub(np.arange(12.5, 14.71, 0.1), keys4, 2.0)
    return HMFRoutedEmulator(legacy_artifact=legacy,
                             extrap_lcdm=extrap,
                             meta={"default_route": "extrap"})


def _router_frn1():
    keys5 = ("Omega_m", "h", "n_s", "S_8", "logf_R0")
    grid = 11.0 + 0.02 * np.arange(251)
    extrap = _Stub(grid, keys5[:4], 1.0)
    boost = _Stub(grid, keys5, 1.3)
    legacy = _Stub(np.arange(12.5, 14.71, 0.1), keys5, 2.0)
    return HMFRoutedEmulator(legacy_artifact=legacy, extrap_lcdm=extrap,
                             extrap_boost=boost,
                             meta={"default_route": "extrap"})


def test_routes_and_grid_slicing():
    router = _router()
    theta = [0.3, 0.7, 0.96, 0.8]
    new = router.predict(theta)
    old = router.predict(theta, route="legacy")
    assert new.shape == old.shape == (1, router.coord.size)
    # extrap = stub scale 1 on the sliced grid; legacy = scale 2
    assert np.allclose(old / new, 2.0)
    expected = (1.0 + 0.003) * np.exp(-router.coord / 4.0)
    assert np.allclose(new[0], expected, rtol=1e-12)
    with pytest.raises(ValueError, match="unknown hmf route"):
        router.predict(theta, route="schechter")


def test_default_route_comes_from_meta():
    router = _router()
    router.meta["default_route"] = "legacy"
    theta = [0.3, 0.7, 0.96, 0.8]
    assert np.allclose(router.predict(theta),
                       router.predict(theta, route="legacy"))


def test_return_var_and_theta_validation():
    router = _router()
    mean, var = router.predict([0.3, 0.7, 0.96, 0.8], return_var=True)
    assert mean.shape == var.shape and np.all(var > 0)
    named = router.predict({"Omega_m": 0.3, "h": 0.7, "n_s": 0.96,
                            "S_8": 0.8})
    assert np.array_equal(named, router.predict([0.3, 0.7, 0.96, 0.8]))
    with pytest.raises(Exception):
        router.predict([0.3, 0.7, 0.96])          # wrong width


def test_predict_mass_guards():
    from haloemu.registry import MassPredictionNotSupportedError
    router = _router()
    theta = [0.3, 0.7, 0.96, 0.8]
    out = router.predict_mass(theta, np.array([12.34, 15.9]))
    assert out.shape == (2,) and np.all(out > 0)
    with pytest.raises(ValueError, match="outside the served grid"):
        router.predict_mass(theta, np.array([16.4]))
    with pytest.raises(MassPredictionNotSupportedError):
        router.predict_mass(theta, np.array([13.0]), route="legacy")


def test_memo_key_distinguishes_route():
    """R4-01 regression: inside a derived recipe's memo scope a
    ``route="legacy"`` call must never be served the cached extrap
    value (and vice versa) — the cache key carries the ``route`` kwarg."""
    from haloemu.core import memo
    router = _router()
    theta = [0.3, 0.7, 0.96, 0.8]
    new_out = router.predict(theta)
    old_out = router.predict(theta, route="legacy")
    assert not np.array_equal(new_out, old_out)
    with memo.scope() as cache:
        a = router.predict(theta)                  # extrap fills the cache
        b = router.predict(theta, route="legacy")  # must miss it
        c = router.predict(theta, route="extrap")
        d = router.predict(theta)                  # a hit, as a copy
        n_entries = len(cache)
        assert router.predict(theta, route="legacy") is not b
        assert len(cache) == n_entries             # second legacy call hit
    np.testing.assert_array_equal(a, new_out)
    np.testing.assert_array_equal(b, old_out)
    np.testing.assert_array_equal(c, new_out)
    np.testing.assert_array_equal(d, new_out)
    with memo.scope():                             # and the other order
        b2 = router.predict(theta, route="legacy")
        a2 = router.predict(theta)
    np.testing.assert_array_equal(b2, old_out)
    np.testing.assert_array_equal(a2, new_out)


def test_predict_cov_completes_the_curve_artifact_contract():
    """R4-01: the router is the ``hmf`` CurveArtifact every consumer
    programs against, so it must carry ``predict_cov`` on both routes,
    with a diagonal equal to ``predict(return_var=True)``."""
    from haloemu.core.artifact import Artifact, CurveArtifact
    for router, theta in ((_router(), [0.3, 0.7, 0.96, 0.8]),
                          (_router_frn1(), [0.3, 0.7, 0.96, 0.8, -5.5])):
        assert isinstance(router, Artifact)
        assert isinstance(router, CurveArtifact)
        mean, var = router.predict(theta, return_var=True)
        cov = router.predict_cov(theta)
        assert cov.shape == (1, router.coord.size, router.coord.size)
        np.testing.assert_allclose(np.diagonal(cov, axis1=1, axis2=2), var,
                                   rtol=1e-12)
        assert np.allclose(cov, np.swapaxes(cov, 1, 2))
        assert cov[0, 0, 1] != 0.0                # off-diagonals kept
        np.testing.assert_array_equal(
            router.predict_cov(theta, route="legacy"),
            router.legacy.predict_cov(theta))
        assert not np.array_equal(router.predict_cov(theta, route="legacy"),
                                  cov)
        # batched, named
        named = dict(zip(router.theta_keys, theta))
        np.testing.assert_array_equal(router.predict_cov(named), cov)
        assert router.predict_cov([theta, theta]).shape[0] == 2


def test_predict_mass_batched_and_named_theta():
    """R4-03 regression: a list of mappings is a batch, not one θ —
    the old single-θ test (``np.asarray(theta, dtype=object).ndim == 1``)
    returned only the first cosmology's curve for ``[dict, dict]``."""
    router = _router()
    keys = router.theta_keys
    th = np.array([[0.3, 0.7, 0.96, 0.8], [0.32, 0.68, 0.95, 0.82]])
    masses = [13.0, 14.0, 15.5]
    two = router.predict_mass(th, masses)
    assert two.shape == (2, 3)
    assert not np.array_equal(two[0], two[1])
    lod = router.predict_mass([dict(zip(keys, th[0])),
                               dict(zip(keys, th[1]))], masses)
    np.testing.assert_array_equal(lod, two)
    one = router.predict_mass(dict(zip(keys, th[0])), masses)
    assert one.shape == (3,)
    np.testing.assert_array_equal(one, two[0])
    np.testing.assert_array_equal(router.predict_mass(th[0], masses), two[0])
    assert router.predict_mass(th[:1], masses).shape == (1, 3)
    # on the legacy grid predict_mass reproduces predict exactly
    np.testing.assert_allclose(router.predict_mass(th[0], router.coord),
                               router.predict(th[0])[0], rtol=1e-12)


def test_grid_mismatch_is_refused():
    keys4 = ("Omega_m", "h", "n_s", "S_8")
    extrap = _Stub(11.0 + 0.02 * np.arange(251), keys4, 1.0)
    legacy = _Stub(np.array([12.505, 12.605]), keys4, 2.0)  # off-grid
    with pytest.raises(ValueError, match="not a subset"):
        HMFRoutedEmulator(legacy_artifact=legacy, extrap_lcdm=extrap,
                          meta={})


@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE data not available")
def test_registered_hmf_uses_strict_default_with_explicit_raw_routes():
    from haloemu import get_registry
    from haloemu.properties.hmf_strict_routes import HMFStrictRouter
    reg = get_registry()
    for gravity, z, n_pts in (("LCDM", 0.25, 23), ("fRn1", 0.25, 23),
                              ("LCDM", 0.00, 25), ("fRn1", 0.00, 25)):
        art = reg.load("hmf", gravity, z)
        assert isinstance(art, HMFStrictRouter)
        assert not hasattr(art, "exact")
        assert art.coord.size == n_pts
        # 2026-09-09 explicit user adoption: strict is ordinary serving;
        # historical coarse and extrap routes require cleaning="raw".
        assert art.meta["default_cleaning"] == "strict"
        theta = art.x_mean
        default = np.asarray(reg.predict("hmf", gravity, z, theta))
        strict = np.asarray(reg.predict("hmf", gravity, z, theta, cleaning="strict"))
        np.testing.assert_array_equal(default, strict)
        np.testing.assert_array_equal(default, art.strict.predict(theta))
        # z=0.25 since 2026-10-01: the ratio emulator is the only route; the
        # raw emulator is a stored input of the recipes trained with it.
        ratio_only = type(art) is not HMFStrictRouter
        if ratio_only:
            for removed in ({"cleaning": "raw", "route": "legacy"}, {"cleaning": "raw", "route": "extrap"},
                            {"cleaning": "raw"}, {"route": "direct"}):
                with pytest.raises(ValueError, match="removed on 2026-10-01"):
                    reg.predict("hmf", gravity, z, theta, **removed)
            assert reg.load_dependency("b_diff", "hmf", gravity, z) is art.raw
        else:
            raw = np.asarray(reg.predict("hmf", gravity, z, theta, cleaning="raw", route="legacy"))
            raw_extrap = np.asarray(reg.predict("hmf", gravity, z, theta, cleaning="raw", route="extrap"))
            np.testing.assert_array_equal(raw, art.raw.predict(theta, route="legacy"))
            np.testing.assert_array_equal(raw_extrap, art.raw.predict(theta, route="extrap"))
            assert default.shape == raw.shape == raw_extrap.shape
        with pytest.raises(ValueError):
            reg.predict_mass("hmf", gravity, z, theta, np.array([15.5]))
        with pytest.raises(ValueError):
            reg.predict("hmf", gravity, z, theta, route="extrap")
        with pytest.raises(ValueError):
            reg.predict("hmf", gravity, z, theta, cleaning="exact")
        if ratio_only:
            pm = reg.predict_mass("hmf", gravity, z, theta, np.array([15.3]), extrapolate=True)
        else:
            pm = reg.predict_mass("hmf", gravity, z, theta,
                                  np.array([15.5]), cleaning="raw", route="extrap")
        assert np.all(np.asarray(pm) > 0)
        # the registered router honours the CurveArtifact contract
        from haloemu.core.artifact import CurveArtifact
        assert isinstance(art, CurveArtifact)
        _, var = art.predict(theta, return_var=True)
        cov = art.predict_cov(theta)
        np.testing.assert_allclose(np.diagonal(cov, axis1=1, axis2=2), var,
                                   rtol=1e-10)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
