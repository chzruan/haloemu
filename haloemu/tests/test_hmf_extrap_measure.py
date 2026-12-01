"""Tests for the hmf_extrap fine-measurement layer (spec §2)."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from haloemu.properties.hmf_extrap import measure as hm  # noqa: E402
from haloemu.properties.hmf_extrap.sigma import DELTA_C  # noqa: E402

ON_COSMA = os.path.isdir(
    "<data>/degrace_pilot/gravity_LCDM")
OUT_ROOT = "<data>/degrace_pilot/hmf"


# --- fine histogram -------------------------------------------------------

def test_fine_edges_match_spec():
    edges = hm.fine_edges()
    assert edges.size == 651
    assert edges[0] == 10.0 and edges[-1] == pytest.approx(16.5)
    assert np.allclose(np.diff(edges), 0.01)


def test_fine_histogram_accounting():
    mass = np.array([0.0, -5.0,          # non-positive: dropped
                     1e9,                # underflow (log10 = 9)
                     10**16.7,           # overflow
                     10**12.005, 10**12.005, 10**14.55])
    out = hm.fine_histogram(mass)
    assert out["n_total"] == 7 and out["n_nonpositive"] == 2
    assert out["n_underflow"] == 1 and out["n_overflow"] == 1
    assert out["counts"].sum() == 3
    edges = hm.fine_edges()
    idx = int(round((12.00 - edges[0]) / 0.01))
    assert out["counts"][idx] == 2
    assert out["max_log10M"] == pytest.approx(16.7)


def test_rebin_counts_and_alignment():
    fine = np.zeros(650, dtype=np.int64)
    fine[0] = 1
    fine[9] = 2       # same first 0.1-dex analysis bin
    fine[10] = 5      # second bin
    edges, coarse = hm.rebin_counts(fine)
    assert coarse.size == 65 and edges[0] == 10.0
    assert coarse[0] == 3 and coarse[1] == 5
    assert coarse.sum() == fine.sum()
    stacked = np.stack([fine, fine])
    _, coarse2 = hm.rebin_counts(stacked)
    assert coarse2.shape == (2, 65) and np.array_equal(coarse2[0], coarse)
    with pytest.raises(ValueError, match="multiple of the"):
        hm.rebin_counts(fine, dlog10m=0.015)


def test_resolution_mask():
    edges = np.array([12.0, 12.5, 13.0])
    mask = hm.resolution_mask(edges, m_p=1e10, n_min=200)  # cut 2e12
    assert mask.tolist() == [False, True]


# --- paired ratio ---------------------------------------------------------

def test_paired_ratio_identical_twins_hit_the_floor():
    counts = np.array([[100, 10, 0], [90, 12, 0]], dtype=float)
    out = hm.paired_count_ratio(counts, counts)
    assert np.allclose(out["ratio"][:2], 1.0)
    assert np.isnan(out["ratio"][2])            # 0/0 stays NaN
    assert np.all(out["floor_used"][:2])        # jackknife collapses to 0
    assert out["err"][0] == pytest.approx(1.0 / 190.0)


def test_paired_ratio_known_offset():
    rng = np.random.default_rng(7)
    base = rng.poisson(400.0, size=(5, 4)).astype(float)
    out = hm.paired_count_ratio(1.2 * base, base)
    assert np.allclose(out["ratio"], 1.2)
    assert np.all(out["err_floor"] >= np.sqrt(0.2 * base.sum(axis=0) - 1)
                  / base.sum(axis=0) - 1e-12)
    with pytest.raises(ValueError, match="matching"):
        hm.paired_count_ratio(base, base[:, :2])


# --- f(sigma) estimator on a synthetic sigma table ------------------------

def _synthetic_table(dln=-0.4, omega_m=0.3):
    """White-box SigmaTable with power-law sigma (constant dlnσ/dlnM)."""
    table = hm.SigmaTable.__new__(hm.SigmaTable)
    table.label = "synthetic"
    table.log10m = 9.0 + 0.01 * np.arange(801)
    table.omega_m = omega_m
    table.rho_m = 2.77536627e11 * omega_m
    table.box_size = 1024.0
    table.volume = 1024.0**3
    sigma = 3.0 * (10.0**table.log10m / 1e13) ** dln
    table._sigma = {"ensemble": sigma,
                    "realised": np.stack([sigma, 1.02 * sigma])}
    table._dln = {"ensemble": np.full(801, dln),
                  "realised": np.full((2, 801), dln)}
    table._iboxes = {1: 0, 2: 1}
    table._growth = {0.25: 0.9, 0.0: 1.0}
    table._z_exact = {0.25: 0.2538, 0.0: -0.0026}
    return table


def test_bin_weights_match_analytic_closed_form():
    table = _synthetic_table()
    edges = np.array([13.0, 13.5, 14.0])
    weights = table.bin_weights(edges)
    m_lo, m_hi = 10.0**edges[:-1], 10.0**edges[1:]
    analytic = table.volume * table.rho_m * 0.4 * (1 / m_lo - 1 / m_hi)
    assert np.allclose(weights, analytic, rtol=1e-4)


def test_f_estimator_recovers_constant_multiplicity():
    table = _synthetic_table()
    edges = np.array([12.5, 13.0, 13.5, 14.0])
    f0 = 0.2
    counts = f0 * table.bin_weights(edges)
    est = hm.f_sigma_estimate(counts, edges, table, 0.25)
    assert np.allclose(est["f"], f0, rtol=1e-12)
    # pooled two-realisation input halves nothing: same f, tighter error
    est2 = hm.f_sigma_estimate(np.stack([counts, counts]), edges, table,
                               0.25)
    assert np.allclose(est2["f"], f0, rtol=1e-12)
    assert np.all(est2["f_err"] < est["f_err"])


def test_nu_uses_exact_growth_and_variants():
    table = _synthetic_table()
    nu = table.nu(13.0, 0.25)
    assert nu == pytest.approx(DELTA_C / (3.0 * 0.9))
    nu_z0 = table.nu(13.0, 0.0)
    assert nu_z0 < nu                       # sigma grows toward z=0
    assert table.nu(13.0, 0.25, "realised", ibox=2) \
        == pytest.approx(nu / 1.02)
    mean = table.nu(13.0, 0.25, "realised_mean")
    assert nu / 1.02 < mean < nu
    with pytest.raises(KeyError):
        table.growth(0.5)
    with pytest.raises(ValueError, match="needs an ibox"):
        table.sigma0(13.0, "realised")


def test_bin_weights_reject_offgrid_edges():
    table = _synthetic_table()
    with pytest.raises(ValueError, match="sigma-table grid"):
        table.bin_weights(np.array([13.005, 13.105]))


# --- on-COSMA integration -------------------------------------------------

@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE data not available")
def test_header_parse_matches_known_values():
    from halocat import config as C
    path = C.get_catalogue_path("LCDM", 1, 1, 137)
    header = hm.parse_catalogue_header(path)
    assert header["a_expn"] == pytest.approx(0.79755)
    assert header["m_p"] == pytest.approx(5.2013e9, rel=1e-4)
    assert header["delta_vir_mean"] == pytest.approx(370.798, rel=1e-4)
    assert header["omega_m_header"] == pytest.approx(0.15)


@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE data not available")
def test_coarse_rebuild_matches_halocat_stored_hmf():
    """Mandated Prompt-2 unit test: fine → coarse == stored hmf.hdf5.

    The raw selector is explicit because this layer measures the raw
    catalogue: :func:`read_mtot` histograms every positive mass in the
    ``halo.hdf5`` mirror and applies no cleaning. ``HMFLoader``'s own
    default is ``cleaning="strict"``, which reads a different product
    (``cleaning/<hash>/strict/hmf.hdf5``) with the duplicates dropped --
    1234 of 396948 counts, 0.31 per cent, in this box -- so the default
    would compare two different halo selections.
    """
    from halocat import HMFLoader
    rec = HMFLoader(cleaning="raw").get("LCDM", 0.25, 1, 1)
    result = hm.measure_one("LCDM", 1, 1, 0.25)
    edges, coarse = hm.rebin_counts(result["counts"])
    lo = int(round((12.5 - edges[0]) / 0.1))
    hi = int(round((15.5 - edges[0]) / 0.1))
    assert np.array_equal(coarse[lo:hi], rec.counts.astype(np.int64))
    volume = 1024.0**3
    assert np.allclose(coarse[lo:hi] / (0.1 * volume), rec.dndlog10M)


@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE data not available")
def test_dat_and_mirror_readers_agree():
    import h5py
    from halocat import config as C
    mirror = os.path.join(C.get_output_dir("LCDM", 0.25, 1, 1),
                          "halo.hdf5")
    if not os.path.isfile(mirror):
        pytest.skip("no halo.hdf5 mirror for LCDM m1 b1 z0.25")
    with h5py.File(mirror, "r") as f:
        mass_mirror = f[C.MASS_COLUMN][...]
    col = C.CATALOGUE_COLUMNS.index(C.MASS_COLUMN)
    dat = C.get_catalogue_path("LCDM", 1, 1, 137)
    mass_dat = np.loadtxt(dat, skiprows=C.CATALOGUE_HEADER_LINES,
                          usecols=col)
    assert np.array_equal(np.sort(mass_mirror), np.sort(mass_dat))


@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE data not available")
def test_measurement_round_trip(tmp_path):
    result = hm.measure_one("LCDM", 1, 1, 0.25)
    path = str(tmp_path / "unit.h5")
    hm.write_measurement(path, "LCDM", 1, 1, [result])
    back = hm.read_measurement(path)
    rec = back["per_z"][0.25]
    assert np.array_equal(rec["counts"], result["counts"])
    assert rec["m_p"] == result["m_p"]
    assert back["attrs"]["node_label"] == "design_m01"


@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE data not available")
def test_sigma_table_accessor_on_design_m01():
    if not os.path.isfile(os.path.join(OUT_ROOT, "sigma",
                                       "design_m01.h5")):
        pytest.skip("sigma table not built")
    table = hm.SigmaTable("design_m01", OUT_ROOT)
    lg = np.array([12.5, 13.5, 14.5, 15.5])
    nu = table.nu(lg, 0.25)
    assert np.all(np.diff(nu) > 0)          # nu increases with mass
    assert table.growth(0.25) == pytest.approx(0.9121, abs=2e-4)
    weights = table.bin_weights(np.array([13.0, 13.1, 13.2]))
    assert np.all(weights > 0)
    nu_r = table.nu(lg, 0.25, "realised", ibox=1)
    assert np.all(np.isfinite(nu_r))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
