"""Tests for the hmf_extrap σ-table library (spec §1)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from haloemu.properties.hmf_extrap import sigma as hs  # noqa: E402

ON_COSMA = os.path.isdir(
    "<data>/degrace_pilot/gravity_LCDM")


# --- window function ------------------------------------------------------

def test_top_hat_window_matches_closed_form_and_series_joins():
    x = np.array([1e-6, 1e-3, 0.2, 0.349, 0.351, 1.0, 5.0, 20.0])
    w = hs.top_hat_window(x)
    exact = 3.0 * (np.sin(x) - x * np.cos(x)) / x**3
    assert np.allclose(w[2:4], exact[2:4], rtol=1e-11)   # series region
    assert np.allclose(w[4:], exact[4:], rtol=1e-13)     # closed form
    assert abs(w[0] - 1.0) < 1e-12
    # both branch formulas agree at the switch point itself
    xs = 0.35
    series = (1.0 - xs**2 / 10.0 + xs**4 / 280.0 - xs**6 / 15120.0
              + xs**8 / 1330560.0)
    closed = 3.0 * (np.sin(xs) - xs * np.cos(xs)) / xs**3
    assert abs(series - closed) < 1e-11


def test_window_derivative_matches_numerical_gradient():
    x = np.concatenate([np.linspace(1e-4, 0.49, 40),
                        np.linspace(0.51, 30.0, 200)])
    h = 1e-6
    numeric = (hs.top_hat_window(x + h) - hs.top_hat_window(x - h)) / (2 * h)
    analytic = hs.top_hat_window_derivative(x)
    assert np.allclose(analytic, numeric, rtol=2e-5, atol=1e-9)


# --- growth ---------------------------------------------------------------

def test_growth_eds_is_scale_factor():
    z = np.array([0.0, 0.5, 1.0, 3.0, 99.0])
    d = hs.growth_factor(z, 1.0)
    assert np.allclose(d, 1.0 / (1.0 + z), rtol=1e-8)


def test_growth_normalisation_and_monotonicity():
    z = np.linspace(0.0, 5.0, 21)
    d = hs.growth_factor(z, 0.3089)
    assert abs(d[0] - 1.0) < 1e-12
    assert np.all(np.diff(d) < 0.0)
    # low-Ωm suppression: D(z)·(1+z) grows toward high z
    assert d[-1] * (1.0 + z[-1]) > 1.0


def test_growth_rejects_bad_input():
    with pytest.raises(ValueError):
        hs.growth_factor(0.5, 0.0)
    with pytest.raises(ValueError):
        hs.growth_factor(-1.5, 0.3)


# --- lattice multiplicities ----------------------------------------------

def test_lattice_r3_known_small_shells():
    m, r3 = hs.lattice_multiplicities(4)
    table = dict(zip(m.tolist(), r3.tolist()))
    # classic r3 values; m = 7 = 8·0+7 is not a sum of three squares
    assert table[1] == 6 and table[2] == 12 and table[3] == 8
    assert table[4] == 6 and table[5] == 24 and table[6] == 24
    assert 7 not in table
    assert table[9] == 30


def test_lattice_r3_matches_brute_force():
    n_max = 12
    axis = np.arange(-n_max, n_max + 1)
    ii, jj, kk = np.meshgrid(axis, axis, axis, indexing="ij")
    m_all = (ii**2 + jj**2 + kk**2).ravel()
    m_all = m_all[(m_all >= 1) & (m_all <= n_max**2)]
    brute = np.bincount(m_all, minlength=n_max**2 + 1)
    m, r3 = hs.lattice_multiplicities(n_max)
    assert np.array_equal(r3, brute[m])
    assert np.array_equal(m, np.nonzero(brute)[0])


def test_lattice_total_count_tracks_sphere_volume():
    n_max = 32
    _, r3 = hs.lattice_multiplicities(n_max)
    total = r3.sum()
    sphere = 4.0 * np.pi / 3.0 * n_max**3
    assert abs(total / sphere - 1.0) < 0.01


def test_lattice_cache_round_trip(tmp_path):
    m1, r1 = hs.lattice_multiplicities(8, cache_dir=str(tmp_path))
    assert (tmp_path / "lattice_r3_nmax8.npz").exists()
    m2, r2 = hs.lattice_multiplicities(8, cache_dir=str(tmp_path))
    assert np.array_equal(m1, m2) and np.array_equal(r1, r2)


# --- σ² on synthetic power-law spectra -----------------------------------

def _powerlaw_table(n_index, k_lo=1e-5, k_hi=1e4, n_pts=2500, amp=1.0):
    k = np.geomspace(k_lo, k_hi, n_pts)
    return k, amp * k**n_index


def test_continuum_powerlaw_slope_matches_analytic():
    # For P = A k^n, σ² ∝ R^-(n+3) so dlnσ/dlnM = −(n+3)/6 exactly.
    n_index = -1.5
    k, p = _powerlaw_table(n_index)
    radii = np.geomspace(0.5, 20.0, 30)
    s2, ds2 = hs.sigma2_continuum(radii, k, p, k_lo=1e-4, k_hi=1e3)
    dlnsig_dlnm = ds2 / (6.0 * s2)
    assert np.allclose(dlnsig_dlnm, -(n_index + 3.0) / 6.0, atol=2e-4)
    # and the amplitude scaling σ²(2R)/σ²(R) = 2^-(n+3)
    s2b, _ = hs.sigma2_continuum(2.0 * radii, k, p, k_lo=1e-4, k_hi=1e3)
    assert np.allclose(s2b / s2, 2.0 ** -(n_index + 3.0), rtol=1e-3)


def test_lattice_tail_consistency_between_n_max():
    # Swapping lattice shells for continuum tail must not move σ²: results
    # with n_max = 24 and 48 agree to a few 1e-4 (the residual is the real
    # lattice-vs-continuum difference in the swapped band, which is tiny).
    k, p = _powerlaw_table(-2.0)
    radii = np.geomspace(1.0, 50.0, 12)
    s2_a, _, _ = hs.sigma2_lattice_plus_tail(radii, k, p, box_size=1024.0,
                                             n_max=24)
    s2_b, _, _ = hs.sigma2_lattice_plus_tail(radii, k, p, box_size=1024.0,
                                             n_max=48)
    assert np.allclose(s2_a, s2_b, rtol=5e-4)


def test_box_correction_suppresses_large_r_variance():
    # Removing the k < 2π/L modes must lower σ at large R and leave small
    # R essentially untouched.
    k, p = _powerlaw_table(-2.0)
    radii = np.array([0.5, 8.0, 60.0])
    s2_box, _, _ = hs.sigma2_lattice_plus_tail(radii, k, p, box_size=1024.0,
                                               n_max=32)
    s2_unc, _ = hs.sigma2_continuum(radii, k, p, k_lo=1e-4, k_hi=1e3)
    ratio = np.sqrt(s2_box / s2_unc)
    assert ratio[2] < ratio[1] < 1.0
    assert ratio[0] > 0.995


def test_realised_binned_sum_reproduces_lattice_grouping():
    # Feeding the exact lattice shells through the "binned" realised path
    # (n_modes = r₃, P = ensemble at the shell) must reproduce the lattice
    # part of the ensemble sum: same discrete object, different packaging.
    k, p = _powerlaw_table(-2.0)
    box = 1024.0
    m, r3 = hs.lattice_multiplicities(24)
    k_shell = 2.0 * np.pi * np.sqrt(m.astype(float)) / box
    ic = {"k": k_shell, "n_modes": r3.astype(float),
          "power": hs._interp_power_glam(k_shell, k, p),
          "a_expn": 1.0, "redshift": 0.0, "path": "synthetic"}
    radii = np.geomspace(1.0, 30.0, 8)
    k_c = k_shell[-1] * (1.0 + 1e-12)
    s2_real, _, tail = hs.sigma2_realised(radii, ic, k, p, box_size=box,
                                          omega_m=0.3, k_max=k_c)
    s2_lat, _ = hs._sigma2_sum(radii, k_shell, r3.astype(float),
                               ic["power"], box)
    s2_tail, _ = hs.sigma2_continuum(radii, k, p, k_lo=k_c, k_hi=1e3)
    assert np.allclose(s2_real, s2_lat + s2_tail, rtol=1e-12)
    assert np.all((tail > 0) & (tail < 1))


def test_realised_tail_survives_short_table():
    # The fiducial PkTables end at k = 5.2, below the particle Nyquist
    # 6.28 where the realised tail starts; the tail must continue into
    # the GLAM k^-3 branch instead of refusing (array-job regression).
    k = np.geomspace(1e-4, 5.2, 400)
    p = 1e4 * k / (1.0 + (k / 0.02) ** 3)
    ic = {"k": np.geomspace(0.006, 6.2, 60),
          "n_modes": np.full(60, 100.0), "power": np.full(60, 10.0),
          "a_expn": 1.0 / 101.0, "redshift": 100.0, "path": "synthetic"}
    radii = np.array([1.0, 8.0])
    s2, ds2, tail = hs.sigma2_realised(radii, ic, k, p, box_size=1024.0,
                                       omega_m=0.3, k_max=6.2832)
    assert np.all(np.isfinite(s2)) and np.all(s2 > 0)
    assert np.all(tail > 0)


def test_interp_power_glam_edge_branches():
    k = np.geomspace(1e-3, 10.0, 50)
    p = k**-1.0
    kq = np.array([1e-4, 5e-4, 1.0, 20.0])
    out = hs._interp_power_glam(kq, k, p)
    assert np.allclose(out[0], p[0] * 1e-4 / 1e-3)      # P ∝ k below
    assert np.allclose(out[3], p[-1] * (10.0 / 20.0) ** 3)  # P ∝ k⁻³ above
    assert np.allclose(out[2], 1.0, rtol=1e-6)


# --- node resolution / campaign wiring -----------------------------------

def test_node_labels_cover_design_and_fiducials():
    labels = hs.node_labels()
    assert len(labels) == 75
    assert labels[0] == "design_m01" and labels[71] == "design_m72"
    assert set(labels[72:]) == {"fid_gr", "fid_f5n1", "fid_f6n1"}


def test_resolve_node_rejects_unknown_labels():
    pytest.importorskip("halocat")  # halocat (the simulation-catalogue package) is not public
    with pytest.raises(ValueError, match="unknown node label"):
        hs.resolve_node("design_x3")
    with pytest.raises(ValueError, match="out of range"):
        hs.resolve_node("design_m99")


def test_plugin_is_listed_and_needs_products(tmp_path):
    # serving behaviour is covered in test_hmf_extrap_products; here:
    # the name resolves, and without a product file the derive fails
    # loudly instead of inventing anything
    from haloemu.properties import get_plugin_class
    cls = get_plugin_class("hmf_extrap")
    plugin = cls("LCDM", 0.25)
    with pytest.raises((FileNotFoundError, OSError)):
        plugin.derive({}, None, node="design_m01",
                      out_root=str(tmp_path / "nowhere"))


def test_log10m_grid_matches_spec():
    lg = hs.log10m_grid()
    assert lg.size == 801
    assert lg[0] == 9.0 and lg[-1] == 17.0
    assert np.allclose(np.diff(lg), 0.01)


# --- on-COSMA integration (one node; login-safe) --------------------------

@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE data not available")
def test_design_node_sigma8_and_box_ratio():
    node = hs.resolve_node("design_m01")
    spectrum = hs.load_node_power(node)
    # spec §1 test (i): uncut continuum σ8 vs the node's target < 0.1%
    s2, _ = hs.sigma2_continuum(np.array([8.0]), spectrum.k, spectrum.power,
                                k_lo=1e-5, k_hi=float(spectrum.k[-1]))
    assert abs(np.sqrt(s2[0]) / node["sigma8_theta"] - 1.0) < 1e-3
    # spec §1 test (ii): box-corrected σ(8)/σ8 below 1 by a few tenths of %
    s2_box, _, _ = hs.sigma2_lattice_plus_tail(
        np.array([8.0]), spectrum.k, spectrum.power, box_size=1024.0,
        n_max=64)
    ratio = np.sqrt(s2_box[0] / s2[0])
    assert 0.985 < ratio < 0.9999


@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE data not available")
def test_realised_ic_parse_smoke():
    node = hs.resolve_node("design_m01")
    path = node["ic_power_paths"][1]
    if not os.path.isfile(path):
        pytest.skip("no PowerDM.log.0000 for design_m01 box 1")
    ic = hs.parse_powerdm_ic(path)
    assert ic["redshift"] == pytest.approx(100.0)
    assert 0.0095 < ic["a_expn"] < 0.0105
    assert ic["k"][0] == pytest.approx(2 * np.pi / 1024.0, rel=1e-3)


@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE data not available")
def test_sigma_table_round_trip(tmp_path):
    tables = hs.build_sigma_tables("design_m01", n_max=32,
                                   cache_dir=str(tmp_path))
    out = str(tmp_path / "design_m01.h5")
    hs.write_sigma_table(out, tables)
    back = hs.read_sigma_table(out)
    assert np.array_equal(back["log10M"], tables["log10M"])
    assert np.allclose(back["sigma_ensemble_discrete"],
                       tables["sigma_ensemble_discrete"])
    assert back["sigma_realised"].shape[0] == len(tables["realised_iboxes"])
    assert back["attrs"]["delta_c"] == pytest.approx(1.686)
    assert "normalization_method" in back["attrs"]
    # dlnσ/dlnM must be negative and smooth across the whole grid
    d = back["dlnsigma_dlnM_ensemble_discrete"]
    assert np.all(d < 0.0) and np.all(np.isfinite(d))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


# --- IC amplitude convention (R1 review 2026-09-03) -----------------------

def _synthetic_ic_records(scale, n_boxes, seed=3):
    rng = np.random.default_rng(seed)
    k = np.exp(np.linspace(np.log(0.006), np.log(6.0), 120))
    n_modes = np.maximum(1.0, np.round(4.0e6 * k**3))
    pred = 1.0e4 * k / (1.0 + (k / 0.02) ** 2.5)          # tune-free P D^2
    records = []
    for _ in range(n_boxes):
        noise = rng.standard_normal(k.size) / np.sqrt(n_modes)
        records.append({"k": k, "n_modes": n_modes,
                        "power": pred * scale * (1.0 + 0.7 * noise)})
    return records, pred


def test_ic_amplitude_ratio_measures_the_tune_convention():
    tune = hs.GLAM_PK_TUNE_POWER
    untuned, pred = _synthetic_ic_records(1.0, 20)
    amp = hs.ic_amplitude_ratio(untuned, pred, k_max=0.4)
    assert amp["closer_to"] == "untuned"
    assert abs(amp["mean_ratio_vs_untuned"] - 1.0) < 4.0 * amp["sem"]
    assert np.isclose(amp["mean_ratio_vs_tuned"],
                      amp["mean_ratio_vs_untuned"] / tune)
    assert amp["n_boxes"] == 20 and np.isfinite(amp["sem"])
    tuned, pred = _synthetic_ic_records(tune, 20)
    amp_t = hs.ic_amplitude_ratio(tuned, pred, k_max=0.4)
    assert amp_t["closer_to"] == "tuned"
    assert abs(amp_t["mean_ratio_vs_tuned"] - 1.0) < 4.0 * amp_t["sem"]
    # one box: no across-box error, but the ratios are still defined
    single = hs.ic_amplitude_ratio(untuned[:1], pred, k_max=0.4)
    assert np.isnan(single["sem"]) and single["n_boxes"] == 1
    with pytest.raises(ValueError):
        hs.ic_amplitude_ratio(untuned, pred, k_max=0.001)
    with pytest.raises(ValueError):
        hs.ic_amplitude_ratio(untuned, pred[:-1], k_max=0.4)


@pytest.mark.skipif(not ON_COSMA, reason="needs the DEGRACE IC files")
def test_design_ic_amplitude_is_untuned():
    """R1 finding: the 1.005 Pk tune is NOT in the boxes (design_m02)."""
    node = hs.resolve_node("design_m02")
    spec = hs.load_node_power(node)
    recs = [hs.parse_powerdm_ic(node["ic_power_paths"][b])
            for b in node["iboxes"]
            if os.path.isfile(node["ic_power_paths"][b])]
    assert len(recs) == 5
    d = hs.growth_factor(recs[0]["redshift"], node["omega_m"])
    pred = hs._interp_power_glam(recs[0]["k"], spec.k, spec.power) * d**2
    amp = hs.ic_amplitude_ratio(recs, pred, k_max=0.4)
    assert amp["closer_to"] == "untuned"
    # the shared-seed design boxes sit within 0.3% of the untuned table
    assert abs(amp["mean_ratio_vs_untuned"] - 1.0) < 3e-3
    assert abs(amp["mean_ratio_vs_tuned"] - 1.0) > 7e-3
