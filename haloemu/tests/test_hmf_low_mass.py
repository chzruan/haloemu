"""Low-mass extrapolation of the released LCDM mass functions (hmf_low_mass)."""

from __future__ import annotations

import numpy as np
import pytest

from haloemu.properties import hmf_reference
from haloemu.properties.hmf_low_mass import LOW_MASS_EXTRAPOLATION, split_sides
from haloemu.registry import Registry

FIDUCIAL = np.array([0.3089, 0.6774, 0.9667, 0.827914])          # Omega_m, h, n_s, S_8
LOW = LOW_MASS_EXTRAPOLATION["min_log10M"]


@pytest.fixture(scope="module")
def reg():
    return Registry()


def cosmologies(art):
    """The fiducial, the centre of the design and the corners of two parameters that matter most."""
    lo, hi = np.asarray(art.strict.meta["theta_bounds"])
    rows = [FIDUCIAL, art.x_mean]
    for om in (lo[0], hi[0]):
        for s8 in (lo[3], hi[3]):
            row = np.array(art.x_mean)
            row[[0, 3]] = om, s8
            rows.append(row)
    return np.array(rows)


@pytest.mark.parametrize("z", (0.0, 0.25))
def test_differential_returns_to_the_formula(reg, z):
    """dn over the formula, in fine bins, is q_j^(M/M_j): monotone from the emulator at M_j towards one."""
    art = reg.load("hmf", "LCDM", z)
    join = float(art.coord[0])
    masses = np.linspace(LOW, join, 76)
    centres = 0.5 * (masses[1:] + masses[:-1])
    for theta in cosmologies(art):
        served = np.diff(art.predict_mass(theta, masses, extrapolate="low"))
        formula = np.diff(hmf_reference.reference_at(theta, z, masses, LOW - 0.1))
        edge = art._low_mass_curves(theta, None, None)[0].ratio_at_join
        np.testing.assert_allclose(served / formula, edge ** 10.0 ** (centres - join), rtol=3.0e-4)


@pytest.mark.parametrize("z", (0.0, 0.25))
def test_smooth_at_the_join(reg, z):
    """No step in dn/dM at M_j: the slopes of ln n(>=M) from below and above agree."""
    art = reg.load("hmf", "LCDM", z)
    join, h = float(art.coord[0]), 1.0e-5
    lo, hi = np.asarray(art.strict.meta["theta_bounds"])
    random = lo + (hi - lo) * np.random.default_rng(3).random((40, 4))
    for theta in np.concatenate([cosmologies(art), random]):
        ln = np.log(art.predict_mass(theta, [join - h, join, join + h], extrapolate="low"))
        np.testing.assert_allclose(ln[1] - ln[0], ln[2] - ln[1], rtol=1.0e-4)
        # below the join the local slope of dn/dM changes gradually: no kink, no wiggle
        fine = np.linspace(LOW, join, 151)
        ln_density = np.log(-np.gradient(art.predict_mass(theta, fine, extrapolate="low"), fine))[2:-2]
        assert np.abs(np.diff(ln_density, 2)).max() < 3.0e-4


@pytest.mark.parametrize("z", (0.0, 0.25))
def test_continuous_monotonic_and_unchanged_on_the_trained_masses(reg, z):
    art = reg.load("hmf", "LCDM", z)
    join, cap = float(art.coord[0]), float(art.coord[-1])
    masses = np.round(np.arange(LOW, cap + 1.0e-9, 0.01), 8)
    trained = masses >= join - 1.0e-12
    for theta in cosmologies(art):
        curve = art.predict_mass(theta, masses, extrapolate="low")
        assert np.isfinite(curve).all() and (curve > 0).all() and (np.diff(curve) < 0).all()
        np.testing.assert_array_equal(curve[trained], art.predict_mass(theta, masses[trained]))
        near = art.predict_mass(theta, [join - 1.0e-9, join], extrapolate="low")
        np.testing.assert_allclose(near[0], near[1], rtol=1.0e-7)
        np.testing.assert_allclose(art.mass_from_abundance(theta, curve, extrapolate="low"), masses, rtol=0, atol=5.0e-9)


def test_both_sides_at_z025(reg):
    art = reg.load("hmf", "LCDM", 0.25)
    masses = np.round(np.arange(LOW, 15.3 + 1.0e-9, 0.05), 8)
    above = masses >= art.coord[0] - 1.0e-12
    curve = art.predict_mass(FIDUCIAL, masses, extrapolate="both")
    np.testing.assert_array_equal(curve[above], art.predict_mass(FIDUCIAL, masses[above], extrapolate=True))
    np.testing.assert_array_equal(curve[~above], art.predict_mass(FIDUCIAL, masses[~above], extrapolate="low"))
    np.testing.assert_array_equal(art.predict_mass(FIDUCIAL, masses[above], extrapolate="high"), curve[above])
    np.testing.assert_allclose(art.mass_from_abundance(FIDUCIAL, curve, extrapolate="both"), masses, rtol=0, atol=5.0e-9)


@pytest.mark.parametrize("z", (0.0, 0.25))
def test_shapes_and_several_cosmologies(reg, z):
    art = reg.load("hmf", "LCDM", z)
    rows = cosmologies(art)
    batch = art.predict_mass(rows, [11.0, 12.0, 13.0], extrapolate="low")
    assert batch.shape == (len(rows), 3)
    for row, values in zip(rows, batch):
        np.testing.assert_allclose(art.predict_mass(row, [11.0, 12.0, 13.0], extrapolate="low"), values, rtol=1.0e-10)
    named = dict(zip(art.theta_keys, FIDUCIAL))
    np.testing.assert_array_equal(art.predict_mass(named, [12.0], extrapolate="low"),
                                  art.predict_mass(FIDUCIAL, [12.0], extrapolate="low"))


@pytest.mark.parametrize("z", (0.0, 0.25))
def test_served_on_request_only(reg, z):
    art = reg.load("hmf", "LCDM", z)
    for extrapolate in (None, False, True, "high"):
        with pytest.raises(ValueError):
            art.predict_mass(FIDUCIAL, [12.0], extrapolate=extrapolate)
    dense = art.predict_mass(FIDUCIAL, [12.0], extrapolate="low")
    with pytest.raises(ValueError):
        art.mass_from_abundance(FIDUCIAL, dense)
    for bad in ([LOW - 0.01], [float(art.coord[-1]) + 0.01], [np.nan], [[12.0]]):
        with pytest.raises(ValueError):
            art.predict_mass(FIDUCIAL, bad, extrapolate="low")
    top = art.predict_mass(FIDUCIAL, [LOW], extrapolate="low")
    with pytest.raises(ValueError, match="outside"):
        art.mass_from_abundance(FIDUCIAL, top * 1.001, extrapolate="low")
    outside = np.array(FIDUCIAL)
    outside[0] = 0.9
    with pytest.raises(ValueError, match="parameter domain"):
        art.predict_mass(outside, [12.0], extrapolate="low")
    with pytest.raises(ValueError):
        art.predict_mass(FIDUCIAL, [12.0], extrapolate="low", cleaning="raw")
    with pytest.raises(ValueError, match='"low", "high" or "both"'):
        art.predict_mass(FIDUCIAL, [12.0], extrapolate="lower")


def test_z0_has_no_high_side(reg):
    art = reg.load("hmf", "LCDM", 0.0)
    for masses in ([12.0], [14.0], [12.0, 13.0], [15.0]):
        with pytest.raises(ValueError, match="z=0.25 only"):
            art.predict_mass(FIDUCIAL, masses, extrapolate="both")
    with pytest.raises(ValueError, match="z=0.25 only"):
        art.mass_from_abundance(FIDUCIAL, [1.0e-3], extrapolate="both")
    for extrapolate in (True, "high"):
        with pytest.raises(ValueError):
            art.predict_mass(FIDUCIAL, [14.0], extrapolate=extrapolate)


@pytest.mark.parametrize("z", (0.0, 0.25))
def test_ratio_at_the_join_is_the_emulators_own(reg, z):
    """q_j from finite differences of the served emulator and of the formula above and around M_j."""
    art = reg.load("hmf", "LCDM", z)
    join, h = float(art.coord[0]), 1.0e-4
    for theta in cosmologies(art):
        n = art.predict_mass(theta, [join, join + h])
        formula = hmf_reference.reference_at(theta, z, [join - 0.02, join + 0.02], LOW - 0.1)
        expected = (n[0] - n[1]) / h / ((formula[0] - formula[1]) / 0.04)
        curve = art._low_mass_curves(theta, None, None)[0]
        np.testing.assert_allclose(curve.ratio_at_join, expected, rtol=2.0e-3)


@pytest.mark.parametrize("z", (0.0, 0.25))
def test_inversion_of_several_cosmologies_and_empty_lists(reg, z):
    art = reg.load("hmf", "LCDM", z)
    rows, masses = cosmologies(art)[:3], np.array([11.9, 12.3])
    dense = art.predict_mass(FIDUCIAL, masses, extrapolate="low")
    together = art.mass_from_abundance(rows, dense, extrapolate="low")
    assert together.shape == (3, 2)
    for row, values in zip(rows, together):
        np.testing.assert_allclose(art.mass_from_abundance(row, dense, extrapolate="low"), values, rtol=0, atol=1.0e-8)
    np.testing.assert_allclose(together[0], masses, rtol=0, atol=5.0e-9)
    named = dict(zip(art.theta_keys, FIDUCIAL))
    np.testing.assert_allclose(art.mass_from_abundance(named, dense, extrapolate="low"), masses, rtol=0, atol=5.0e-9)
    assert art.predict_mass(FIDUCIAL, [], extrapolate="low").size == 0
    assert art.mass_from_abundance(FIDUCIAL, [], extrapolate="low").size == 0


@pytest.mark.parametrize("z", (0.0, 0.25))
def test_fr_abundance_is_not_extrapolated(reg, z):
    theta = np.append(FIDUCIAL, -5.0)
    for extrapolate in ("low", "both"):
        with pytest.raises(ValueError, match="LCDM only"):
            reg.predict_mass("hmf", "fRn1", z, theta, [12.0], extrapolate=extrapolate)
        with pytest.raises(ValueError, match="LCDM only"):
            reg.load("hmf", "fRn1", z).mass_from_abundance(theta, [1.0e-3], extrapolate=extrapolate)


def test_split_sides():
    assert [split_sides(v) for v in (None, False, True)] == [(False, None), (False, False), (False, True)]
    assert [split_sides(v) for v in ("low", "high", "both")] == [(True, False), (False, True), (True, True)]
