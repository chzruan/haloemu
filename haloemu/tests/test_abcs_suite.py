"""Tests for the AbacusSummit suite layer (metadata, io, join cleaning)."""

import hashlib
import json

import h5py
import numpy as np
import pytest

from haloemu.suites import abacus
from haloemu.suites.abacus import (
    ABCS_THETA_KEYS,
    Cosmology,
    Simulation,
    base_suite,
    theta_from_cosmology,
    theta_matrix,
)
from haloemu.suites.abcs_io import (
    load_cleaned_halos,
    require_cleaned,
    shift_positions_inplace,
)
from haloemu.suites.abcs_cleaning import apply_join_cleaning, verify_alignment


# ----------------------------------------------------------- cosmology table
def test_vendored_table_hash_and_size():
    digest = hashlib.sha256(abacus.COSMOLOGY_CSV.read_bytes()).hexdigest()
    assert digest == abacus.COSMOLOGY_CSV_SHA256
    assert len(abacus._table()) == 98


def test_c000_parameters_match_published_values():
    c000 = Cosmology.from_id("c000")
    p = c000.parameters
    assert p["omega_b"] == 0.02237
    assert p["omega_cdm"] == 0.12
    assert p["h"] == 0.6736
    assert p["n_s"] == 0.9649
    assert p["sigma8_cb"] == 0.811355
    assert p["w0_fld"] == -1.0 and p["wa_fld"] == 0.0
    # derived values against the simulation header
    assert c000.Omega_m == pytest.approx(0.315192, abs=2e-6)
    assert c000.sum_mnu == pytest.approx(0.06, abs=1e-3)
    assert c000.N_eff == pytest.approx(3.046, abs=1e-3)
    assert c000.sigma8 == 0.811355
    assert c000.ns == 0.9649 and c000.w0 == -1.0 and c000.wa == 0.0


def test_massless_neutrino_row_c009():
    c009 = Cosmology.from_id(9)
    assert c009.parameters["N_ncdm"] == 0.0
    assert c009.sum_mnu == 0.0
    assert c009.N_eff == pytest.approx(3.046, abs=1e-4)


def test_from_id_variants_share_one_object():
    a = Cosmology.from_id("c000")
    assert Cosmology.from_id(0) is a
    assert Cosmology.from_id("000") is a
    assert Cosmology.from_id("abacus_cosm000") is a


def test_unknown_cosmology_raises():
    with pytest.raises(KeyError):
        Cosmology.from_id("c127")


# ---------------------------------------------------------------- simulation
def test_simulation_name_parsing():
    sim = Simulation("AbacusSummit_base_c000_ph000")
    assert sim.suite == "base"
    assert sim.cosmology.id == "c000"
    assert sim.phase == 0
    assert sim.name == "AbacusSummit_base_c000_ph000"
    # realizations share one Cosmology object
    other = Simulation("AbacusSummit_base_c000_ph013")
    assert other.cosmology is sim.cosmology
    # 4-digit phases (small-box style) parse too
    small = Simulation("AbacusSummit_small_c000_ph3000")
    assert small.suite == "small" and small.phase == 3000


def test_simulation_paths_are_suite_scoped():
    sim = Simulation.from_parts("c001", 3)
    assert sim.name == "AbacusSummit_base_c001_ph003"
    cleaned = sim.cleaned_path()
    assert str(cleaned).endswith("cleaned/base/c001/ph003/halos_cleaned.hdf5")
    assert str(sim.measurement_dir()).endswith("measurements/base/c001/ph003")


def test_grid_realization_sets():
    suite = base_suite()
    assert len(suite.GRID) == 79
    assert len(suite.ANCHOR_C000) == 25
    assert len(suite.ANCHOR_SECONDARY) == 24
    assert len(suite.all_z050()) == 128
    ids = [sim.cosmology.id for sim in suite.GRID]
    assert ids[0] == "c100" and ids[26] == "c126"
    assert ids[27] == "c130" and ids[-1] == "c181"
    assert all(sim.phase == 0 for sim in suite.GRID)
    assert {sim.phase for sim in suite.ANCHOR_C000} == set(range(25))


# -------------------------------------------------------------- theta adapter
def test_theta_adapter_order_and_values():
    theta = theta_from_cosmology(Cosmology.from_id("c000"))
    assert theta.shape == (len(ABCS_THETA_KEYS),) == (8,)
    expected = [0.02237, 0.12, 0.811355, 0.9649, 0.0, 2.0328, -1.0, 0.0]
    np.testing.assert_allclose(theta, expected)


def test_grid_theta_matrix_is_finite_and_varied():
    grid = base_suite().grid_theta_matrix()
    assert grid.shape == (79, 8)
    assert np.isfinite(grid).all()
    # every retained parameter actually varies across the grid
    assert (grid.max(axis=0) - grid.min(axis=0) > 0).all()
    assert theta_matrix([Cosmology.from_id("c130")]).shape == (1, 8)


# ------------------------------------------------------------ coordinate shift
def test_shift_positions_covers_boundaries():
    box = 2000.0
    pos = np.array([[-1000.0, 0.0, 999.9999], [-0.5, 500.0, -999.9999]],
                   dtype=np.float32)
    out = shift_positions_inplace(pos.copy(), box)
    assert (out >= 0.0).all() and (out < box).all()
    np.testing.assert_allclose(out[0, 0], 0.0)
    np.testing.assert_allclose(out[1, 1], 1500.0)


# --------------------------------------------------------------- join cleaning
def _toy_reduced_file(path, n_rows=10, particle_mass=2.0e9, box=2000.0):
    rng = np.random.default_rng(7)
    n = rng.integers(35, 500, size=n_rows).astype(np.uint32)
    header = {"BoxSizeHMpc": box, "ParticleMassHMsun": particle_mass,
              "Redshift": 0.5}
    with h5py.File(path, "w") as h5:
        h5.create_dataset("id", data=np.arange(n_rows, dtype=np.uint64) * 10)
        h5.create_dataset("N", data=n)
        h5.create_dataset("mass", data=(n * particle_mass).astype(np.float32))
        h5.create_dataset(
            "position",
            data=rng.uniform(-box / 2, box / 2, (n_rows, 3))
            .astype(np.float32))
        h5.create_dataset(
            "velocity",
            data=rng.normal(0, 300, (n_rows, 3)).astype(np.float32))
        h5.attrs["n_halos"] = n_rows
        h5.attrs["header_json"] = json.dumps(header)
    return n


def _toy_cleaning(n, merged_rows=(2, 5), boosted=(0, 7)):
    n_total = n.astype(np.int64).copy()
    for row in merged_rows:
        n_total[row] = 0
    for row in boosted:
        n_total[row] += 111          # survivors gain particles
    # haloindex is a per-slab sequential row label (slab prefix + row),
    # NOT the CompaSO id — mirror the real cleaning files
    return {
        "fields": {"N_total": n_total,
                   "haloindex": 788_000_000_000_000
                   + np.arange(n.size, dtype=np.int64)},
        "files": ["cleaned_halo_info_000.asdf"],
        "rows_per_file": [int(n.size)],
    }


def test_join_cleaning_on_toy_catalogue(tmp_path):
    reduced = tmp_path / "reduced.hdf5"
    n = _toy_reduced_file(reduced)
    cleaning = _toy_cleaning(n)
    out = tmp_path / "halos_cleaned.hdf5"

    summary = verify_alignment(reduced, cleaning)
    assert summary["n_merged_away"] == 2
    receipt = apply_join_cleaning(reduced, None, out, cleaning=cleaning,
                                  logger=lambda *_: None)
    assert receipt["verification"]["passed"]

    with h5py.File(out, "r") as h5:
        assert bool(h5.attrs["cleaned"]) is True
        assert h5.attrs["n_halos"] == n.size - 2
        kept = cleaning["fields"]["N_total"] > 0
        np.testing.assert_array_equal(
            h5["N"][:], cleaning["fields"]["N_total"][kept])
        # mass recomputed from the cleaned particle count
        np.testing.assert_array_equal(
            h5["mass"][:],
            (cleaning["fields"]["N_total"][kept] * 2.0e9)
            .astype(np.float32))
        # positions/velocities are the surviving raw rows, unchanged
        with h5py.File(reduced, "r") as src:
            np.testing.assert_array_equal(h5["position"][:],
                                          src["position"][:][kept])
            np.testing.assert_array_equal(h5["velocity"][:],
                                          src["velocity"][:][kept])

    # receipt makes the catalogue loadable; mass floor applies
    require_cleaned(out)
    data, info = load_cleaned_halos(out, 0.0)
    assert info["n_kept"] == n.size - 2
    assert (data["x"] >= 0).all() and (data["x"] < 2000.0).all()
    heavy, _ = load_cleaned_halos(out, np.log10(200 * 2.0e9))
    assert heavy["Mtot"].size < info["n_kept"]


def test_join_cleaning_rejects_misalignment(tmp_path):
    reduced = tmp_path / "reduced.hdf5"
    n = _toy_reduced_file(reduced)

    shuffled = _toy_cleaning(n)
    shuffled["fields"]["haloindex"] = shuffled["fields"]["haloindex"][::-1]
    with pytest.raises(RuntimeError, match="haloindex not sequential"):
        verify_alignment(reduced, shuffled)

    shrunk = _toy_cleaning(n, merged_rows=(), boosted=())
    shrunk["fields"]["N_total"][3] = 1          # 0 < N_total < N
    with pytest.raises(RuntimeError, match="cleaning invariant"):
        verify_alignment(reduced, shrunk)

    # every survivor gaining particles is positionally implausible
    inflated = _toy_cleaning(n, merged_rows=(),
                             boosted=tuple(range(n.size)))
    with pytest.raises(RuntimeError, match="N_total == N"):
        verify_alignment(reduced, inflated)

    short = _toy_cleaning(n)
    for name in short["fields"]:
        short["fields"][name] = short["fields"][name][:-1]
    with pytest.raises(RuntimeError, match="row-count mismatch"):
        verify_alignment(reduced, short)


def test_uncleaned_catalogue_is_refused(tmp_path):
    reduced = tmp_path / "reduced.hdf5"
    _toy_reduced_file(reduced)
    with pytest.raises(RuntimeError, match="not marked cleaned"):
        require_cleaned(reduced)
    with pytest.raises(RuntimeError):
        load_cleaned_halos(reduced, 0.0)


# ----------------------------------------------------------------- rebinning
def test_rebin_xi_exact_identity_and_nan_children():
    from haloemu.properties.abcs_xi_hh import rebin_xi_exact

    edges = np.array([1.0, 2.0, 3.0, 4.0, 6.0])
    xi = np.array([0.5, 0.2, np.nan, 0.1])
    # identity on the same grid, with NaN children entering as xi = -1
    same = rebin_xi_exact(xi, edges, edges)
    np.testing.assert_allclose(same[[0, 1, 3]], [0.5, 0.2, 0.1])
    np.testing.assert_allclose(same[2], -1.0)
    # merged bin = shell-volume-weighted mean of (1 + xi) minus one
    merged = rebin_xi_exact(np.array([0.5, 0.2, 0.3, 0.1]), edges,
                            np.array([1.0, 3.0, 6.0]))
    w = np.diff(edges ** 3)
    expect0 = (w[0] * 1.5 + w[1] * 1.2) / (w[0] + w[1]) - 1.0
    expect1 = (w[2] * 1.3 + w[3] * 1.1) / (w[2] + w[3]) - 1.0
    np.testing.assert_allclose(merged, [expect0, expect1])
    # edges off the measurement grid are refused
    with pytest.raises(AssertionError, match="not on the measurement grid"):
        rebin_xi_exact(xi, edges, np.array([1.0, 2.5, 6.0]))


# ------------------------------------------------------- response emulators
def _toy_response_bundle(mode):
    from haloemu.properties.abcs_response import response_bundle

    sims = [Simulation.from_parts(c, 0) for c in range(100, 112)]
    rng = np.random.default_rng(3)
    n_cols = 15
    s0 = 10.0 ** rng.uniform(0, 2, n_cols)
    amplitude = np.array([s.cosmology.sigma8 for s in sims]) / 0.8
    if mode == "ratio":
        S = amplitude[:, None] ** 2 * s0[None, :]
    else:
        S = s0[None, :] + (amplitude[:, None] - 1.0) * 5.0
    S *= 1.0 + rng.normal(0, 1e-4, S.shape)
    yerr = np.full(S.shape, 1e-3)
    return response_bundle(sims=sims, S=S, s0=s0,
                           coord=np.arange(n_cols, dtype=float), mode=mode,
                           yerr=yerr, meta={"property": f"toy-{mode}"})


@pytest.mark.parametrize("mode", ["ratio", "additive"])
def test_response_artifact_anchoring(mode):
    from haloemu.properties.abcs_response import (
        build_anchor_block, build_response_artifact,
        in_sample_response_metrics)

    bundle = _toy_response_bundle(mode)
    transform = "log" if mode == "ratio" else "arcsinh"
    artifact = build_response_artifact(bundle, mode=mode,
                                       transform=transform, n_components=2,
                                       coord_name="r", n_restarts=2)
    s0 = artifact.s0_ph000
    assert not artifact.anchored

    # ph000-frame prediction = response x / + the stored fiducial statistic
    resp = artifact.predict_response(bundle.X)
    plain = artifact.predict(bundle.X)
    if mode == "ratio":
        np.testing.assert_allclose(plain, resp * s0[None, :], rtol=1e-12)
    else:
        np.testing.assert_allclose(plain, resp + s0[None, :], rtol=1e-12)

    # attach the ensemble anchor and check both prediction frames exactly
    rng = np.random.default_rng(5)
    s_ens = s0 * (1.0 + rng.normal(0, 0.02, s0.size)) if mode == "ratio" \
        else s0 + rng.normal(0, 0.5, s0.size)
    sem = np.abs(s_ens) * 0.005 + 1e-3
    artifact.seed_debias_ = build_anchor_block(
        mode, s0, s_ens, sem, date="2026-08-05", calibration="toy")
    assert artifact.anchored

    anchored = artifact.predict(bundle.X)                 # default ON
    ph000 = artifact.predict(bundle.X, seed_debias=False)
    np.testing.assert_allclose(ph000, plain, rtol=1e-12)
    if mode == "ratio":
        np.testing.assert_allclose(anchored, resp * s_ens[None, :],
                                   rtol=1e-10)
    else:
        np.testing.assert_allclose(anchored, resp + s_ens[None, :],
                                   rtol=1e-10)

    # anchor calibration noise enters the returned variance
    _, var_on = artifact.predict(bundle.X, return_var=True)
    _, var_off = artifact.predict(bundle.X, return_var=True,
                                  seed_debias=False)
    assert (var_on >= var_off * 0.999).all() and var_on.sum() > var_off.sum()

    metrics = in_sample_response_metrics(artifact, bundle)
    assert metrics["n_models"] == 12 and metrics["n_columns"] == 15
    assert metrics["in_sample_median_frac"] < 0.05


def test_anchor_block_refuses_sign_flips():
    from haloemu.properties.abcs_response import build_anchor_block

    s0 = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="sign-consistent"):
        build_anchor_block("ratio", s0, np.array([1.0, -2.0]),
                           np.array([0.1, 0.1]), date="d", calibration="c")


def test_abcs_plugins_resolve():
    from haloemu.properties import PROPERTY_MODULES, get_plugin_class

    names = [n for n in PROPERTY_MODULES if n.startswith("abcs_")]
    assert len(names) == 11
    for name in names:
        cls = get_plugin_class(name)
        plugin = cls("ABCS", 0.5)
        assert plugin.name == name and plugin.gravity == "ABCS"
