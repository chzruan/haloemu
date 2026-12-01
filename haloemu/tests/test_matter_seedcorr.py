"""Tests of the seed-corrected matter training path (session 2 of the retrain of 2026-10-25).

Synthetic tests run everywhere; the data tests need the DEGRACE caches and halocat's release v1 on COSMA.
"""

import os

import numpy as np
import pytest

from haloemu.core.emulator import PCAGPEmulator
from haloemu.properties import seed_correction as sc

ON_COSMA = os.path.isdir("<data>/halocat/outputs/seed_correction_v1")


def _synthetic(n=12, b=5, nc=20, seed=3):
    rng = np.random.default_rng(seed)
    Xn = rng.normal(size=(n, 3))
    coord = np.linspace(1.0, 2.0, nc)
    Y = 1.0 + 0.3 * Xn[:, :1] * coord[None, :] + 0.1 * np.sin(3 * coord)[None, :]
    noise = 0.02 * rng.normal(size=(n, b, nc)) * (1 + coord[None, None, :])
    Ybox = Y[:, None, :] + noise
    Y = Ybox.mean(axis=1)
    Yerr = Ybox.std(axis=1, ddof=1) / np.sqrt(b)
    return Xn, Y, Yerr, Ybox, coord


def test_cov_of_mean_matches_the_ybox_route_of_the_fit():
    Xn, Y, Yerr, Ybox, coord = _synthetic()
    cfg = dict(kernel="expsquared", mean="constant", n_components=3, weighted=True, n_restarts=1)
    via_box = PCAGPEmulator(log_transform=False, **cfg)
    via_cov = PCAGPEmulator(log_transform=False, **cfg)
    via_box.fit(Xn, Y, Yerr, Ybox=Ybox)
    Yerr_eff, Ycov = sc.training_noise(Ybox, Yerr, None)
    assert Ycov is None and Yerr_eff is Yerr or np.array_equal(Yerr_eff, Yerr)
    via_cov.fit(Xn, Y, Yerr, Ycov=sc.cov_of_mean(Ybox))
    for a, b in zip(via_box.gps_, via_cov.gps_):
        np.testing.assert_allclose(a.yerr if hasattr(a, "yerr") else a.params_["log_jitter"],
                                   b.yerr if hasattr(b, "yerr") else b.params_["log_jitter"], rtol=1e-8, atol=1e-12)
    th = Xn[:3]
    np.testing.assert_allclose(via_box.predict(th), via_cov.predict(th), rtol=1e-7, atol=1e-10)


def test_cov_of_mean_matches_the_ybox_route_with_the_log_transform():
    # the pk_mm recipe fits ln P (review finding 9): the Ycov route must equal the Ybox route there too
    rng = np.random.default_rng(7)
    n, b, nc = 14, 5, 30
    Xn = rng.normal(size=(n, 3))
    coord = np.linspace(0.5, 2.0, nc)
    truth = np.exp(0.2 * Xn[:, :1] * coord[None, :] + 0.05 * np.sin(4 * coord)[None, :])
    Ybox = truth[:, None, :] * (1 + 0.03 * rng.normal(size=(n, b, nc)))
    Y, Yerr = Ybox.mean(axis=1), Ybox.std(axis=1, ddof=1) / np.sqrt(b)
    assert np.all(Ybox > 0)
    cfg = dict(kernel="expsquared", mean="constant", n_components=4, weighted=True, n_restarts=2)
    via_box = PCAGPEmulator(log_transform=True, **cfg)
    via_cov = PCAGPEmulator(log_transform=True, **cfg)
    via_box.fit(Xn, Y, Yerr, Ybox=Ybox)
    via_cov.fit(Xn, Y, Yerr, Ycov=sc.cov_of_mean(Ybox))
    # the noise each component's GP receives is the same (4e-16 measured); the fitted jitter is an optimizer end
    # point and is not compared
    np.testing.assert_allclose(via_box.coeff_error_covariance_ratio_, via_cov.coeff_error_covariance_ratio_,
                               rtol=1e-12, atol=1e-12)
    for a, c in zip(via_box.gps_, via_cov.gps_):
        np.testing.assert_allclose(a._yerr, c._yerr, rtol=1e-12, atol=0)
    th = rng.normal(size=(5, 3))
    np.testing.assert_allclose(via_box.predict(th), via_cov.predict(th), rtol=1e-10, atol=0)     # 7e-15 measured


def test_served_variance_scope_names_the_anchor_only_when_it_is_served():
    # review finding 5: the retrained pk_mm serves no low-k anchor (decision D2.1)
    assert "and the low-k anchor" in sc.served_variance_scope("pk_mm", "LCDM", anchor=True)["return_var_gives"]
    assert "no low-k anchor" in sc.served_variance_scope("pk_mm", "LCDM")["return_var_gives"]
    assert "anchor" not in sc.served_variance_scope("xi_mm", "LCDM")["return_var_gives"]


def test_independent_row_needs_the_release_in_every_mode(monkeypatch):
    pytest.importorskip("haloemu.campaigns")  # the training scripts are not part of the public package
    # review finding 7: --holdout ran the split-half test on raw design rows without refusing
    from haloemu.campaigns import ximm_register_fid_augmented as ximm

    def forbidden(*a, **k):
        pytest.fail("reached the data before refusing")
    monkeypatch.setattr(ximm, "Registry", forbidden)
    for mode in ("--holdout", "--register"):
        with pytest.raises(SystemExit, match="--seed-correction"):
            ximm.main([mode, "--seed-convention", "independent"])


def test_cov_of_mean_handles_missing_realisations_like_the_fit():
    Xn, Y, Yerr, Ybox, coord = _synthetic()
    Ybox = np.concatenate([Ybox, np.full((Ybox.shape[0], 90, Ybox.shape[2]), np.nan)], axis=1)
    cov = sc.cov_of_mean(Ybox)
    assert cov.shape == (Y.shape[0], coord.size, coord.size)
    np.testing.assert_allclose(np.einsum("nii->ni", cov), Yerr ** 2, rtol=1e-10)
    with pytest.raises(ValueError):
        bad = Ybox.copy()
        bad[0, 1:, 0] = np.nan
        sc.cov_of_mean(bad)


def test_paired_error_fraction_floor_and_row_mask():
    block = {"sigma_paired_frac": np.array([0.01, 0.02, 0.0]), "amplitude_floor": 0.5, "row_mask": [True, False]}
    Y = np.array([[2.0, -0.1, 3.0], [4.0, 0.2, 1.0]])
    err = sc.paired_error(block, Y)
    np.testing.assert_allclose(err[0], [0.02, 0.02 * 0.5, 0.0])
    assert np.all(err[1] == 0.0)
    assert sc.paired_error(None, Y) is None
    with pytest.raises(ValueError):
        sc.paired_error({"sigma_paired_frac": np.array([0.01]), "amplitude_floor": 0.0}, Y)


def test_paired_error_is_zero_where_the_record_corrects_nothing():
    # the xi_mm record stores NaN on the bins it does not correct (construction 0); those carry no paired term
    block = {"sigma_paired_frac": np.array([0.01, np.nan, np.nan]), "amplitude_floor": 0.0,
             "construction": np.array([2, 0, 0])}
    Y = np.array([[2.0, 1.0, 3.0]])
    np.testing.assert_allclose(sc.paired_error(block, Y)[0], [0.02, 0.0, 0.0])
    with pytest.raises(ValueError):
        sc.paired_error({"sigma_paired_frac": np.array([np.nan, 0.01, 0.01]), "amplitude_floor": 0.0,
                         "construction": np.array([2, 2, 0])}, Y)


def test_training_noise_adds_the_paired_term_in_quadrature_on_the_diagonal():
    Xn, Y, Yerr, Ybox, coord = _synthetic()
    paired = 0.5 * Yerr
    Yerr_eff, Ycov = sc.training_noise(Ybox, Yerr, paired)
    np.testing.assert_allclose(Yerr_eff, np.sqrt(Yerr ** 2 + paired ** 2))
    base = sc.cov_of_mean(Ybox)
    np.testing.assert_allclose(np.einsum("nii->ni", Ycov), np.einsum("nii->ni", base) + paired ** 2)
    off = ~np.eye(coord.size, dtype=bool)
    np.testing.assert_array_equal(Ycov[:, off], base[:, off])


def test_assembler_kwargs():
    assert sc.assembler_kwargs(None) == {}
    assert sc.assembler_kwargs("v1") == {"seed_correction": "v1"}


@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE caches and the seed-correction release are not on disk")
def test_corrected_pk_loader_applies_halocat_and_records_the_block():
    from halocat.seed_correction.apply import assembler_context, corrected_pk_box

    from haloemu.properties import pk_mm as pk_mod
    quiet = lambda *_: None  # noqa: E731
    raw = pk_mod.load_pk_training_data("LCDM", 0.25, [1, 2], range(1, 6), logger=quiet)
    same = pk_mod.load_pk_training_data("LCDM", 0.25, [1, 2], range(1, 6), seed_correction=None, logger=quiet)
    assert same.meta["cache_key"] == raw.meta["cache_key"] and "seed_correction" not in same.meta
    np.testing.assert_array_equal(same.Ybox, raw.Ybox)
    cor = pk_mod.load_pk_training_data("LCDM", 0.25, [1, 2], range(1, 6), seed_correction="v1", logger=quiet)
    block = cor.meta["seed_correction"]
    assert block["treatment"] == "data-side" and block["predict_time_block"] == "none"
    assert cor.meta["cache_key"] != raw.meta["cache_key"]
    ctx = assembler_context("pk_mm", "v1")
    assert block["record"]["cache_key"] == ctx["record"].cache_key
    want = corrected_pk_box(ctx["record"], ctx["terms"], "LCDM", 2, 3, raw.coord, raw.Ybox[1, 2])
    np.testing.assert_array_equal(cor.Ybox[1, 2], want)
    codes = np.asarray(block["construction"])
    assert set(np.unique(codes)) <= {0, 1, 2} and np.all(codes[cor.coord > 6.0] == 0)
    np.testing.assert_array_equal(cor.Ybox[:, :, codes == 0], raw.Ybox[:, :, codes == 0])
    assert np.all(np.asarray(block["sigma_paired_frac"]) > 0)
    assert block["assembler_construction_matches_record"] is True
    # the boost bundle evaluates the construction check for both legs (review finding 9)
    from haloemu.properties import boost as boost_mod
    pkb = boost_mod.load_boost_training_data("pk_mm", "fRn1", 0.25, [1, 2], range(1, 6), seed_correction="v1",
                                             sem_floor="column-min", logger=quiet)
    assert pkb.meta["seed_correction"]["assembler_construction_matches_record"] is True
    assert pkb.meta["seed_correction"]["assembler_construction_matches_record_by_leg"] == {"fRn1": True, "LCDM": True}


@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE caches and the seed-correction release are not on disk")
def test_corrected_xi_loader_and_boosts_carry_the_block():
    from haloemu.properties import boost as boost_mod
    from haloemu.properties import xi_mm as xi_mod
    quiet = lambda *_: None  # noqa: E731
    raw = xi_mod.load_xi_training_data("LCDM", 0.25, [1], range(1, 6), logger=quiet)
    cor = xi_mod.load_xi_training_data("LCDM", 0.25, [1], range(1, 6), seed_correction="v1", logger=quiet)
    block = cor.meta["seed_correction"]
    assert block["statistic"] == "xi_mm" and block["amplitude_floor"] > 0
    assert cor.coord.shape == raw.coord.shape and not np.array_equal(cor.Y, raw.Y)
    assert np.asarray(block["sigma_paired_frac"]).shape == cor.coord.shape
    boost = boost_mod.load_boost_training_data("xi_mm", "fRn1", 0.25, [1], range(1, 6), seed_correction="v1",
                                               logger=quiet)
    assert set(boost.meta["seed_correction"]["assembler_cache_keys"]) == {"LCDM", "fRn1"}
    assert boost.meta["seed_correction"]["assembler_construction_matches_record"] is True
    assert boost.meta["seed_correction"]["assembler_construction_matches_record_by_leg"] == {"fRn1": True,
                                                                                             "LCDM": True}
    assert boost.meta["seed_correction"]["paired_error_scale"].startswith("the target gravity")
    with pytest.raises(ValueError):
        boost_mod.paired_grids("hmf", 0.25, [1], range(1, 6), seed_correction="v1")


@pytest.mark.skipif(not ON_COSMA, reason="DEGRACE caches and the seed-correction release are not on disk")
def test_model_68_has_no_corrected_pk():
    from haloemu.properties import pk_mm as pk_mod
    with pytest.raises(Exception):
        pk_mod.load_pk_training_data("LCDM", 0.25, [68], range(1, 6), seed_correction="v1", logger=lambda *_: None)


# ------------------------------------------------------------------- release v2: the applied reference (D2.10)

ON_COSMA_V2 = os.path.isdir("<data>/halocat/outputs/seed_correction_v2")


def test_applied_row_needs_the_release_and_the_reference():
    pytest.importorskip("haloemu.campaigns")  # the training scripts are not part of the public package
    from haloemu.campaigns import ximm_register_fid_augmented as ximm
    with pytest.raises(SystemExit, match="applied"):
        ximm._require_correction("applied", None)
    with pytest.raises(ValueError, match="release and"):
        ximm.fiducial_row("LCDM", 0.25, 0, [6, 7], np.arange(3.0), ("a",), seed_convention="applied")
    with pytest.raises(SystemExit, match="reference-boxes"):
        ximm._reference_boxes(type("A", (), {"reference_boxes": None})())


@pytest.mark.skipif(not ON_COSMA_V2, reason="needs halocat's release v2 and the box records on COSMA")
def test_reference_row_equals_the_record_and_keeps_its_boxes(tmp_path):
    from halocat.seed_correction.apply import load_release
    ref = sc.applied_reference_boxes("v2", logger=lambda *_: None)
    path = tmp_path / "boxes.npz"
    sha = sc.write_reference_boxes(ref, path)
    back = sc.read_reference_boxes(path, expected_sha256=sha)
    with pytest.raises(RuntimeError, match="not the recorded"):
        sc.read_reference_boxes(path, expected_sha256="0" * 64)
    with pytest.raises(FileExistsError):
        sc.write_reference_boxes(ref, path)
    rec = load_release("v2", ["pk_mm", "xi_mm"])
    k = np.asarray(rec["pk_mm"].bins["k"])
    theta = np.array([0.3089, 0.6774, 0.9667, 0.827914])
    row = sc.reference_row("pk_mm", "v2", k, theta, back)
    np.testing.assert_allclose(row["Y"], rec["pk_mm"].extras["q_ref_cv"], rtol=1e-12, atol=0)
    np.testing.assert_allclose(row["sem"], rec["pk_mm"].sigma_common, rtol=1e-12, atol=0)
    assert row["Ybox"].shape == (95, k.size)
    r_rec = np.asarray(rec["xi_mm"].bins["r"])
    r = r_rec[(r_rec >= 2.0) & (r_rec <= 125.0)]
    xrow = sc.reference_row("xi_mm", "v2", r, theta, back)
    keep = np.isin(r_rec, r)
    np.testing.assert_allclose(xrow["Y"], rec["xi_mm"].extras["xi_ref_cv"][keep], rtol=0,
                               atol=1e-9 * float(np.max(rec["xi_mm"].extras["sigma_common_raw"][keep])))
    np.testing.assert_allclose(xrow["Ybox"].mean(axis=0), xrow["Y"], rtol=1e-14, atol=1e-15)
    assert xrow["info"]["per_box_transform_shift_over_sem_max"] < 0.05          # 0.017 measured (2026-10-26)
    half = sc.reference_row("pk_mm", "v2", k, theta, back, boxes=range(6, 56), half=True)
    assert half["Ybox"].shape == (50, k.size) and "equals_record" not in half["info"]
    assert list(back["first_half_boxes"]) == list(range(6, 56))
    assert list(back["second_half_boxes"]) == list(range(56, 101))


# ------------------------------------------------------------------- session 2d: the grid tolerance (review finding 9)

class _GridRecord:
    def __init__(self, k):
        n = k.size
        self.bins = {"k": k}
        self.C = self.D = self.q_ref = np.ones(n)
        self.sigma_common = self.sigma_paired = self.sigma_unpaired = np.full(n, 1e-3)
        self.sigma_fixed = None
        self.construction = np.full(n, 2)
        self.attrs = {}


def test_record_on_grid_takes_halocats_tolerance_and_refuses_another_grid(monkeypatch):
    pytest.importorskip("halocat")  # halocat (the simulation-catalogue package) is not public
    import halocat.seed_correction.apply as apply
    k = np.geomspace(0.006, 12.0, 147)                     # the record's spacing, >= 3 per cent
    monkeypatch.setattr(apply, "load_release", lambda release, names: {"pk_mm": _GridRecord(k)})
    monkeypatch.setattr(apply, "correction_identity", lambda rec: {"cache_key": "c"})
    shifted = k[:-10] * (1 + 4e-6)                           # the supplement models' grid (review finding 9)
    out = sc.record_on_grid("pk_mm", "v2", shifted)
    np.testing.assert_array_equal(out["index"], np.arange(k.size - 10))
    assert sc.GRID_RTOL == 1e-3
    with pytest.raises(ValueError, match="not a subset"):
        sc.record_on_grid("pk_mm", "v2", np.sqrt(k[:-1] * k[1:]))      # halfway between the record's bins
    with pytest.raises(ValueError, match="not a subset"):
        sc.record_on_grid("pk_mm", "v2", k * (1 + 2e-3))
    assert np.min(np.diff(np.log(k))) > 2 * sc.GRID_RTOL


@pytest.mark.skipif(not ON_COSMA_V2, reason="needs halocat's release v2 and the DEGRACE caches on COSMA")
def test_a_lone_supplement_model_is_corrected_as_halocat_corrects_it():
    # review finding 9 of session 2b: model 70 alone was refused (its k grid is 4e-6 off the record's)
    from halocat.seed_correction.apply import assembler_context, corrected_pk_box

    from haloemu.properties import pk_mm as pk_mod
    quiet = lambda *_: None  # noqa: E731
    raw = pk_mod.load_pk_training_data("LCDM", 0.25, [70], range(1, 6), logger=quiet)
    cor = pk_mod.load_pk_training_data("LCDM", 0.25, [70], range(1, 6), seed_correction="v2", logger=quiet)
    assert [int(m) for m in cor.imodels] == [70] and cor.Ybox.shape == raw.Ybox.shape
    np.testing.assert_array_equal(cor.coord, raw.coord)
    ctx = assembler_context("pk_mm", "v2")
    for i, box in enumerate(range(1, 6)):
        want = corrected_pk_box(ctx["record"], ctx["terms"], "LCDM", 70, box, raw.coord, raw.Ybox[0, i])
        np.testing.assert_array_equal(cor.Ybox[0, i], want)
    block = cor.meta["seed_correction"]
    assert block["release"] == "v2" and block["assembler_construction_matches_record"] is True
    assert np.max(np.abs(cor.coord / ctx["record"].bins["k"] - 1)) > 1e-6          # the case the old tolerance refused
