"""The mass function between z = 0.25 and 1.00 (hmf_redshift)."""

from __future__ import annotations

import json
import pickle
import shutil

import numpy as np
import pytest

from haloemu.properties import hmf_redshift as hz
from haloemu.properties.hmf_reference import cumulative_reference
from haloemu.registry import DEFAULT_ROOT, Registry

FIDUCIAL = np.array(hz.FIDUCIAL)
THETA = {"LCDM": FIDUCIAL, "fRn1": np.append(FIDUCIAL, -5.0)}
#: cosmologies the main observations allow (Omega_m, h, n_s, S_8, log10|f_R0|)
ALLOWED = np.array([[0.20, 0.65, 0.95, 0.70, -7.0], [0.40, 0.75, 0.985, 0.90, -4.8]])


@pytest.fixture(scope="module")
def reg():
    return Registry()


def random_cosmologies(gravity, n, seed=3):
    d = len(hz.THETA_KEYS[gravity])
    low, high = ALLOWED[:, :d]
    return low + (high - low) * np.random.default_rng(seed).random((n, d))


@pytest.mark.parametrize("gravity", ("LCDM", "fRn1"))
def test_trained_redshifts_return_the_emulators(reg, gravity):
    for theta in (THETA[gravity], *random_cosmologies(gravity, 2)):
        for label, z in list(hz.NODES.items())[1:]:
            node = reg.load("hmf_node", gravity, label)
            np.testing.assert_allclose(reg.predict("hmf", gravity, z, theta)[0], node.predict(theta[None])[0][:18], rtol=1e-12)
            top = node.coord[-1]                                            # also above 14.2, up to the trained edge
            np.testing.assert_allclose(reg.predict_mass("hmf", gravity, z, theta, [top], extrapolate="high"),
                                       node.predict(theta[None])[0][-1:], rtol=1e-12)


@pytest.mark.parametrize("gravity", ("LCDM", "fRn1"))
def test_released_redshifts_are_untouched(reg, gravity):
    for z in (0.0, 0.25, 0.2538):
        assert type(reg.load("hmf", gravity, z)).__name__ in ("HMFStrictRouter", "HMFRatioRouter")
        assert reg.entry("hmf", gravity, z) is not None
    assert isinstance(reg.load("hmf", gravity, 0.2551), hz.HMFAtRedshift)
    for z in (0.1, 0.2, 1.01, 1.5):
        with pytest.raises(FileNotFoundError):
            reg.load("hmf", gravity, z)


def test_the_extrapolation_of_z025_at_its_true_redshift(reg):
    """With the formula at the label 0.25 instead of 0.2538 the curve is the released extrapolation."""
    x = np.linspace(11.0, 15.3, 44)
    art = reg.load("hmf", "LCDM", 0.25)
    curve = hz.NodeCurve(np.asarray(art.coord), art.predict(FIDUCIAL)[0], hz.ln_formula(FIDUCIAL, 0.25))
    np.testing.assert_allclose(np.exp(curve(x)), art.predict_mass(FIDUCIAL, x, extrapolate="both"), rtol=2.0e-5)


def test_formula_is_the_reference_above_overdensity_200():
    for z in (0.0, 0.25, 0.6, 0.95):
        np.testing.assert_allclose(np.exp(hz.ln_formula(FIDUCIAL, z)(hz.LOG10M)), cumulative_reference(FIDUCIAL, z, hz.LOG10M), rtol=1e-4)
    theta = np.array([0.40, *FIDUCIAL[1:]])                                 # overdensity 194.5 at z = 0.999
    z = np.linspace(0.55, 1.0, 46)                                          # smooth in redshift through overdensity 200
    ln = np.array([hz.ln_formula(theta, v)(14.2) for v in z])
    held = np.array([np.log(cumulative_reference(theta, v, hz.LOG10M)[-1]) for v in z])
    assert np.abs(np.diff(ln, 3)).max() < 0.2 * np.abs(np.diff(held, 3)).max()


@pytest.mark.parametrize("gravity", ("LCDM", "fRn1"))
def test_smooth_and_falling_with_mass(reg, gravity):
    x, h = np.linspace(11.0, 15.3, 216), 1.0e-4
    joins = np.array([12.5, 14.2, 14.4, 14.5, 14.7])
    for theta in random_cosmologies(gravity, 3):
        for z in (0.35, 0.6, 1.0):
            n = reg.predict_mass("hmf", gravity, z, theta, x, extrapolate="both")
            assert np.isfinite(n).all() and (n > 0).all() and (np.diff(n) < 0).all()
            ln = np.log(reg.predict_mass("hmf", gravity, z, theta, (joins[:, None] + h * np.array([-1, 0, 1])).ravel(),
                                         extrapolate="both")).reshape(-1, 3)
            step = np.abs((ln[:, 2] - ln[:, 1]) / (ln[:, 1] - ln[:, 0]) - 1.0)
            assert (step[1:] < 1.0e-3).all()
            assert step[0] < (1.0e-3 if gravity == "LCDM" else 0.04)        # the f(R) ratio keeps its October rule


def test_smooth_in_redshift(reg):
    z = np.linspace(0.26, 1.0, 38)
    for gravity, theta in THETA.items():
        ln = np.log([reg.predict_mass("hmf", gravity, v, theta, [11.5, 12.5, 13.5, 14.2, 15.0], extrapolate="both") for v in z])
        assert (np.diff(ln[:, 1:], axis=0) < 0).all()                       # fewer resolved haloes at higher redshift
        assert np.abs(np.diff(ln, 2, axis=0)).max() < 0.01


def test_fiducial_run_left_out_is_recovered():
    """The LCDM fiducial run at a snapshot that the interpolation has not seen."""
    reg = Registry()
    table = json.loads(open(f"{DEFAULT_ROOT}/hmf_node/{hz.FIDUCIAL_FILE}").read())
    for label in (0.53, 0.60, 0.88):
        i = table["snapshot_labels"].index(label)
        z = 1.0 / table["scale_factor"][i] - 1.0
        one = hz.HMFAtRedshift(hz.RedshiftInterpolator(reg, leave_out_snapshot=z), "LCDM", z)
        error = one.predict(FIDUCIAL)[0] / np.array(table["n_gt_M"][i]) - 1.0
        assert np.sqrt(np.mean(error[:15] ** 2)) < 2.0e-3 and np.abs(error).max() < 6.0e-3


@pytest.mark.parametrize("gravity", ("LCDM", "fRn1"))
def test_calls(reg, gravity):
    art, theta = reg.load("hmf", gravity, 0.6), THETA[gravity]
    x = np.array([11.3, 12.5, 13.37, 14.2, 15.1])
    n = art.predict_mass(theta, x, extrapolate="both")
    np.testing.assert_allclose(art.mass_from_abundance(theta, n, extrapolate="both"), x, rtol=0, atol=2.0e-5)
    np.testing.assert_array_equal(art.predict_mass(theta, x[1:], extrapolate=True), art.predict_mass(theta, x[1:], extrapolate="high"))
    np.testing.assert_allclose(art.predict_mass(dict(zip(art.theta_keys, theta)), x[1:4]), n[1:4], rtol=1e-13)
    rows = np.stack([theta, random_cosmologies(gravity, 1)[0]])
    both = art.predict_mass(rows, x[1:4])
    assert both.shape == (2, 3) and art.predict(rows).shape == (2, 18) and art.predict(theta).shape == (1, 18)
    np.testing.assert_allclose(both[0], n[1:4], rtol=1e-12)
    for bad in (dict(log10M=[12.4]), dict(log10M=[14.3]), dict(log10M=[12.0], extrapolate="high"), dict(log10M=[14.5], extrapolate="low"),
                dict(log10M=[10.9], extrapolate="both"), dict(log10M=[15.4], extrapolate="both"), dict(log10M=[np.nan]),
                dict(log10M=[13.0], cleaning="raw"), dict(log10M=[13.0], extrapolate="up")):
        with pytest.raises(ValueError):
            art.predict_mass(theta, **bad)
    outside = np.array(theta)
    outside[0] = 0.6
    with pytest.raises(ValueError, match="parameter domain"):
        art.predict(outside)
    with pytest.raises(ValueError):
        art.predict(theta[:3])
    with pytest.raises(ValueError):
        art.mass_from_abundance(theta, n[:1])                               # denser than at 10^12.5, without "low"


def test_ratio_to_lcdm(reg):
    theta, x = THETA["fRn1"], np.array([11.0, 12.5, 13.5, 14.2, 15.0])
    ratio = reg.load("hmf", "fRn1", 0.748191).ratio_to_lcdm_mass(theta, x, extrapolate="both")
    node = reg.load("hmf_node", "fRn1", 0.75)
    np.testing.assert_allclose(ratio[:2], np.ravel(node.ratio_to_lcdm_mass(theta, x[:2], extrapolate=True)), rtol=1e-9)
    assert (ratio > 0.998).all()
    with pytest.raises(ValueError, match="fRn1 only"):
        reg.load("hmf", "LCDM", 0.75).ratio_to_lcdm_mass(FIDUCIAL, [13.0])


def test_ratio_true_means_both_sides_as_at_z025(reg):
    theta, x = THETA["fRn1"], [11.0, 13.0, 15.0]
    for z in (0.25, 0.6):
        art = reg.load("hmf", "fRn1", z)
        assert art.ratio_to_lcdm_mass(theta, x, extrapolate=True).shape == (3,)


@pytest.mark.parametrize("gravity", ("LCDM", "fRn1"))
def test_hand_over_from_the_released_emulator(reg, gravity):
    """At z = 0.2538 the interpolation is the released emulator, extrapolation included; small change across z = 0.255."""
    released = reg.load("hmf", gravity, 0.25)
    exact = hz.HMFAtRedshift(reg.load("hmf", gravity, 0.6)._shared, gravity, hz.NODES[0.25])
    x = np.linspace(11.0 if gravity == "LCDM" else 12.5, 15.3, 44)
    for theta in (THETA[gravity], *random_cosmologies(gravity, 2)):
        np.testing.assert_allclose(exact.predict_mass(theta, x, extrapolate="both"),
                                   released.predict_mass(theta, x, extrapolate="both" if gravity == "LCDM" else True), rtol=3.0e-5)
        inner = np.linspace(12.5, 14.2, 18)
        step = reg.predict_mass("hmf", gravity, 0.2551, theta, inner) / reg.predict_mass("hmf", gravity, 0.2549, theta, inner) - 1
        assert np.abs(step).max() < 0.007


def test_can_be_pickled_after_use(reg):
    for gravity, theta in THETA.items():
        art = reg.load("hmf", gravity, 0.6)
        n = art.predict(theta)
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(art)).predict(theta), n)


def test_products_of_z025_still_refuse_other_redshifts(reg):
    # xi_hh_massbin is served from z = 0.25 to 1.00 since 2026-12-19 (test_xi_hh_massbin_redshift.py), and the mass-bin velocity
    # labels since 2026-12-21 (test_vel_massbin_redshift.py); outside that range they raise
    for prop in ("b_diff", "b_nbar", "xi_hh_nbar", "halo_dispersion", "b_cum"):
        with pytest.raises(FileNotFoundError):
            reg.predict(prop, "LCDM", 0.5, FIDUCIAL)
    with pytest.raises(FileNotFoundError):
        reg.predict("vel_massbin_m10", "LCDM", 1.5, FIDUCIAL)


def test_altered_fiducial_table_is_refused(tmp_path):
    for prop in ("hmf", "hmf_node"):
        shutil.copytree(f"{DEFAULT_ROOT}/{prop}", tmp_path / prop)
    shutil.copy(Registry().manifest_path, tmp_path / "manifest.json")
    Registry(root=str(tmp_path)).load("hmf", "LCDM", 0.6)
    path = tmp_path / "hmf_node" / hz.FIDUCIAL_FILE
    path.write_text(path.read_text().replace("0.0", "0.1", 1))
    with pytest.raises(ValueError, match="checksum"):
        Registry(root=str(tmp_path)).load("hmf", "LCDM", 0.6)
