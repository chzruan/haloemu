"""Registry, manifest, shim, and artifact-parity tests.

The synthetic registry tests run anywhere; the parity tests need the real
trained artifact + colossus (cosma) and skip cleanly elsewhere.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from haloemu import registry as regmod  # noqa: E402
from haloemu.registry import Registry, artifact_path, key  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
LEGACY_PKL = os.path.join(REPO, "emulator_b_eff", "b_eff_peak_emulator.pkl")
THETA_TEST = np.array([
    [0.31, 0.677, 0.967, 0.83],
    [0.27, 0.65, 0.93, 0.78],
    [0.35, 0.71, 1.00, 0.88],
])


def test_key_format():
    assert key("b_cum", "LCDM", 0.25) == "b_cum/LCDM/z0.25"
    assert key("xi_mm", "fRn1", 1.5) == "xi_mm/fRn1/z1.50"


def _tiny_saved_emulator():
    from haloemu.core.emulator import PCAGPEmulator, SavedEmulator
    rng = np.random.RandomState(0)
    X = rng.randn(20, 4)
    t = np.linspace(12.6, 14.0, 6)
    Y = 2.0 + 0.3 * X[:, :1] @ np.ones((1, 6)) + 0.05 * np.sin(t)[None, :]
    model = PCAGPEmulator(n_components=1, n_restarts=1).fit(
        (X - X.mean(0)) / X.std(0), Y, np.full_like(Y, 0.01))
    return SavedEmulator(model, x_mean=X.mean(0), x_std=X.std(0), coord=t,
                         theta_keys=("Omega_m", "h", "n_s", "S_8"),
                         meta={"redshift": 0.25}), X


def test_register_load_predict_roundtrip(tmp_path):
    art, X = _tiny_saved_emulator()
    reg = Registry(root=str(tmp_path))
    entry = reg.register("b_cum", "LCDM", 0.25, artifact=art, kind="trained",
                         meta={"note": "synthetic"},
                         depends=[{"property": "xi_AB",
                                   "dep_kind": "train-time"}],
                         accuracy={"in_sample_rms_frac": 0.001})
    assert entry["key"] == "b_cum/LCDM/z0.25"
    assert entry["kind"] == "trained"
    assert os.path.exists(os.path.join(str(tmp_path), "b_cum", "LCDM",
                                       "z0.25", "emulator.pkl"))
    # manifest lists it
    assert [e["key"] for e in reg.list()] == ["b_cum/LCDM/z0.25"]
    # load + predict == direct predict
    got = reg.predict("b_cum", "LCDM", 0.25, X[:3])
    want = art.predict(X[:3])
    assert np.array_equal(got, want)


def test_load_merges_authoritative_metadata_sidecar(tmp_path):
    art, _ = _tiny_saved_emulator()
    art.meta["pickle_only"] = "preserved"
    reg = Registry(root=str(tmp_path))
    reg.register(
        "b_cum", "LCDM", 0.25, artifact=art, kind="trained",
        meta={"support": {"hard_upper_log10M": 15.0}},
    )
    loaded = Registry(root=str(tmp_path)).load("b_cum", "LCDM", 0.25)
    assert loaded.meta["pickle_only"] == "preserved"
    assert loaded.meta["support"]["hard_upper_log10M"] == 15.0


def test_z_snap_tolerance(tmp_path):
    art, X = _tiny_saved_emulator()
    reg = Registry(root=str(tmp_path))
    reg.register("b_cum", "LCDM", 0.25, artifact=art, kind="trained")
    # a float z within Z_TOL of the registered key must resolve
    got = reg.predict("b_cum", "LCDM", 0.2501, X[:2])
    assert np.array_equal(got, art.predict(X[:2]))
    with pytest.raises(FileNotFoundError):
        reg.load("b_cum", "LCDM", 0.50)


def test_registry_predict_mass_dispatch(tmp_path):
    pytest.importorskip("colossus")
    from haloemu.properties.bias_cumulative.peak_emulator import (
        PeakHeightEmulator)

    thresholds = np.linspace(12.6, 14.0, 8)
    art = PeakHeightEmulator(
        coef=np.array([0.8, 1.0]), inner=None, x_mean=np.zeros(4),
        x_std=np.ones(4), thresholds=thresholds,
        theta_keys=("Omega_m", "h", "n_s", "S_8"), redshift=0.25, meta={})
    reg = Registry(root=str(tmp_path))
    reg.register("b_cum", "LCDM", 0.25, artifact=art, kind="trained")

    theta = [0.31, 0.677, 0.967, 0.83]
    mass = [13.8, 14.0, 14.5, 15.0]
    assert np.array_equal(
        reg.predict_mass("b_cum", "LCDM", 0.25, theta, mass),
        art.predict_mass(theta, mass))


def test_registry_predict_mass_rejects_unsupported_artifact(tmp_path):
    art, X = _tiny_saved_emulator()
    reg = Registry(root=str(tmp_path))
    reg.register("b_cum", "LCDM", 0.25, artifact=art, kind="trained")
    with pytest.raises(TypeError, match="does not support arbitrary-mass"):
        reg.predict_mass("b_cum", "LCDM", 0.25, X[0], [14.5])


def test_train_cli_refuses_derived(tmp_path, capsys):
    from haloemu.cli import main
    rc = main(["--root", str(tmp_path), "train", "b_diff"])
    assert rc == 2
    assert "DERIVED" in capsys.readouterr().err


def test_train_cli_refuses_to_clobber_a_routed_artifact(tmp_path, capsys,
                                                        monkeypatch):
    """R4-06: ``haloemu train hmf`` must not silently replace the promoted
    router (extrap default + embedded legacy) with a plain artifact;
    ``--force-legacy`` is the explicit override."""
    from haloemu.cli import main
    from haloemu.properties.hmf_extrap.router import HMFRoutedEmulator

    art, X = _tiny_saved_emulator()
    router = HMFRoutedEmulator(legacy_artifact=art, extrap_lcdm=art,
                               meta={"default_route": "extrap",
                                     "routes": ["extrap", "legacy"]})
    reg = Registry(root=str(tmp_path))
    entry = reg.register("hmf", "LCDM", 0.25, artifact=router,
                         kind="trained", meta=router.meta)
    assert entry["artifact_class"].endswith(".HMFRoutedEmulator")
    p = artifact_path("hmf", "LCDM", 0.25, str(tmp_path))
    sha_before = regmod._sha256(p)

    class StubPlugin:                      # never reached without --force
        representation = "stub"
        train_depends = ()

        def __init__(self, gravity, z):
            self.calls = []

        def assemble(self, imodels, iboxes):
            from haloemu.core.bundle import TrainingBundle
            return TrainingBundle(
                X=X, Xn=X, x_mean=X.mean(0), x_std=X.std(0),
                Y=np.ones((X.shape[0], 6)), Yerr=np.ones((X.shape[0], 6)),
                coord=art.coord, theta_keys=art.theta_keys,
                imodels=np.arange(X.shape[0]), meta={})

        def build(self, bundle):
            return art

        def validate(self, artifact, bundle):
            return {"stub": 1.0}

    monkeypatch.setattr("haloemu.properties.get_plugin_class",
                        lambda name: StubPlugin)
    rc = main(["--root", str(tmp_path), "train", "hmf", "--gravity",
               "LCDM", "--redshift", "0.25"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "routed" in err and "--force-legacy" in err
    assert regmod._sha256(p) == sha_before                # untouched
    assert isinstance(Registry(root=str(tmp_path)).load("hmf", "LCDM", 0.25),
                      HMFRoutedEmulator)
    # a z within the snapping tolerance is the same key
    assert main(["--root", str(tmp_path), "train", "hmf", "--redshift",
                 "0.2501"]) == 2
    capsys.readouterr()
    rc = main(["--root", str(tmp_path), "train", "hmf", "--gravity",
               "LCDM", "--redshift", "0.25", "--force-legacy"])
    assert rc == 0
    e = Registry(root=str(tmp_path)).entry("hmf", "LCDM", 0.25)
    assert not e["artifact_class"].endswith(".HMFRoutedEmulator")
    assert regmod._sha256(p) != sha_before
    # a plain (unrouted) artifact is trainable without the flag
    assert main(["--root", str(tmp_path), "train", "hmf"]) == 0


def test_train_cli_refuses_a_raw_paired_boost_on_a_corrected_base(tmp_path, capsys):
    """Decision D2.7 of the seed-corrected retrain (session 2b, 2026-10-26): an f(R) boost fitted on the raw
    seed-paired ratio and composed on a corrected LCDM base is refused by ``haloemu train`` with or without
    ``--seed-correction`` (the first would correct both legs with the LCDM term, review finding R2.2; the second
    would drop the record of the treatment); the file is left alone."""
    from haloemu.cli import main

    art, X = _tiny_saved_emulator()
    reg = Registry(root=str(tmp_path))
    reg.register("pk_mm", "fRn1", 0.25, artifact=art, kind="trained",
                 accuracy={"seed_treatment": {"treatment": "data-side", "release": "v2", "boost_legs": "raw"}})
    p = artifact_path("pk_mm", "fRn1", 0.25, str(tmp_path))
    sha_before = regmod._sha256(p)
    for extra in ([], ["--seed-correction", "v2"]):
        rc = main(["--root", str(tmp_path), "train", "pk_mm", "--gravity", "fRn1", "--redshift", "0.25"] + extra)
        assert rc == 2
        assert "D2.7" in capsys.readouterr().err
    assert regmod._sha256(p) == sha_before


def test_train_cli_refuses_a_data_side_entry_without_the_release(tmp_path, capsys,
                                                                  monkeypatch):
    """Review finding 7 of the seed-corrected matter retrain (2026-10-25): a
    plain ``haloemu train`` of an emulator trained on seed-corrected data
    refits the raw rows; it is refused unless ``--seed-correction`` names
    the release, and the new entry keeps the treatment, so the refusal stays."""
    from haloemu.cli import main
    from haloemu.core.bundle import TrainingBundle

    art, X = _tiny_saved_emulator()
    reg = Registry(root=str(tmp_path))
    reg.register("pk_mm", "LCDM", 0.25, artifact=art, kind="trained",
                 accuracy={"seed_treatment": {"treatment": "data-side",
                                              "release": "v1"}})
    p = artifact_path("pk_mm", "LCDM", 0.25, str(tmp_path))
    sha_before = regmod._sha256(p)
    calls = []
    block = {"release": "v1", "statistic": "pk_mm",
             "record": {"cache_key": "c" * 32, "sha256": "0" * 64,
                        "path": "pk_mm.hdf5"},
             "construction": np.array([2, 2, 1, 1, 0, 0]),
             "sigma_paired_frac": np.full(6, 1e-4),
             "sigma_common_frac": np.full(6, 2e-4)}

    class StubPlugin:
        representation = "stub"
        train_depends = ()

        def __init__(self, gravity, z):
            pass

        def assemble(self, imodels, iboxes, **kw):
            calls.append(kw)
            return TrainingBundle(
                X=X, Xn=X, x_mean=X.mean(0), x_std=X.std(0),
                Y=np.ones((X.shape[0], 6)), Yerr=np.ones((X.shape[0], 6)),
                coord=art.coord, theta_keys=art.theta_keys,
                imodels=np.arange(X.shape[0]),
                meta={"seed_correction": block} if kw.get("seed_correction")
                else {})

        def build(self, bundle):
            return art

        def validate(self, artifact, bundle):
            return {"stub": 1.0}

    monkeypatch.setattr("haloemu.properties.get_plugin_class",
                        lambda name: StubPlugin)
    assert main(["--root", str(tmp_path), "train", "pk_mm"]) == 2
    err = capsys.readouterr().err
    assert "data-side" in err and "--seed-correction" in err
    assert "for example" not in err                          # review finding 5 of session 2b
    assert calls == [] and regmod._sha256(p) == sha_before   # before assembly
    assert main(["--root", str(tmp_path), "train", "pk_mm",
                 "--seed-correction", "v1"]) == 0
    assert calls == [{"seed_correction": "v1"}]
    st = Registry(root=str(tmp_path)).entry(
        "pk_mm", "LCDM", 0.25)["accuracy"]["seed_treatment"]
    assert st["treatment"] == "data-side" and st["release"] == "v1"
    capsys.readouterr()
    assert main(["--root", str(tmp_path), "train", "pk_mm"]) == 2
    assert len(calls) == 1


def test_train_cli_refuses_an_entry_with_a_recipe_of_record(tmp_path, capsys, monkeypatch):
    """Review finding 5 of session 2b (2026-10-26): ``haloemu train pk_mm|xi_mm --seed-correction v1|v2`` trained
    another recipe (models 1-64, the plugin's defaults, no fiducial row) over an emulator a release script built. An
    entry whose ``accuracy.seed_treatment`` names a recipe of record is refused with and without the release and with
    ``--force-legacy``, before any assembly, with a message naming the script; the file is left alone."""
    from haloemu.cli import main

    art, X = _tiny_saved_emulator()
    recipe = {"script": "haloemu/campaigns/matter_seedcorr_release.py",
              "arguments": "--seed-correction v2 --pk-anchor remove --stage all"}
    reg = Registry(root=str(tmp_path))
    for prop, gravity, extra in (("pk_mm", "LCDM", {}), ("xi_mm", "fRn1", {"boost_legs": "raw"})):
        reg.register(prop, gravity, 0.25, artifact=art, kind="trained",
                     accuracy={"seed_treatment": {"treatment": "data-side", "release": "v2", **extra,
                                                  "recipe_of_record": recipe}})
    calls = []

    class Untouchable:
        def __init__(self, gravity, z):
            calls.append((gravity, z))

    monkeypatch.setattr("haloemu.properties.get_plugin_class", lambda name: Untouchable)
    for prop, gravity in (("pk_mm", "LCDM"), ("xi_mm", "fRn1")):
        p = artifact_path(prop, gravity, 0.25, str(tmp_path))
        sha_before = regmod._sha256(p)
        for extra in ([], ["--seed-correction", "v2"], ["--seed-correction", "v1"], ["--force-legacy"]):
            rc = main(["--root", str(tmp_path), "train", prop, "--gravity", gravity, "--redshift", "0.25"] + extra)
            err = capsys.readouterr().err
            assert rc == 2
            assert "recipe of record" in err and "matter_seedcorr_release.py --seed-correction v2" in err
            assert "for example" not in err
        assert regmod._sha256(p) == sha_before
    assert calls == []


def test_shims_resolve_to_haloemu_classes():
    pytest.importorskip("emulator_b_eff")  # the old compatibility packages are not part of the public package
    import emulator_b_eff
    import b_diff.driver as legacy_driver
    from haloemu.properties.bias_cumulative.peak_emulator import (
        PeakHeightEmulator)
    from haloemu.properties.bias_differential.driver import convert_one
    assert emulator_b_eff.PeakHeightEmulator is PeakHeightEmulator
    assert legacy_driver.convert_one is convert_one
    from emulator_b_eff.emulator import SavedEmulator as ShimSaved
    from haloemu.core.emulator import SavedEmulator
    assert ShimSaved is SavedEmulator


# ---------------------------------------------------------------------------
# parity gates against the real trained artifact (cosma-only; skip elsewhere)
# ---------------------------------------------------------------------------

needs_artifact = pytest.mark.skipif(
    not os.path.exists(LEGACY_PKL), reason="legacy artifact not on disk")


@needs_artifact
def test_legacy_pickle_loads_as_haloemu_class():
    pytest.importorskip("colossus")
    from emulator_b_eff import PeakHeightEmulator as ShimPHE
    emu = ShimPHE.load(LEGACY_PKL)
    assert type(emu).__module__ == (
        "haloemu.properties.bias_cumulative.peak_emulator")
    b = emu.predict(THETA_TEST)
    assert b.shape == (3, emu.thresholds.size)
    assert np.all(np.isfinite(b))


@needs_artifact
def test_registry_artifact_parity_with_legacy():
    """Phase-0 acceptance gate: the registered b_cum artifact is bit-identical
    to the legacy pickle (predict, predict_cov, predict_mass).

    Applies only while the registered artifact IS the phase-0 translation:
    once a later campaign retrains b_cum (the 2026-07 supplement fold-in
    trains on 69 models vs the legacy 64), bit-parity no longer holds by
    design and the gate is skipped.
    """
    pytest.importorskip("colossus")
    reg_pkl = artifact_path("b_cum", "LCDM", 0.25)
    if not os.path.exists(reg_pkl):
        pytest.skip("registry artifact not yet translated")
    import json
    from haloemu.registry import meta_path
    reg_meta_path = meta_path("b_cum", "LCDM", 0.25)
    if os.path.exists(reg_meta_path):
        with open(reg_meta_path) as f:
            reg_meta = json.load(f)
        if (reg_meta.get("train_supplement")
                or len(reg_meta.get("imodels", []) or []) not in (0, 64)):
            pytest.skip("registered b_cum retrained past the phase-0 "
                        "translation (train set "
                        f"{len(reg_meta.get('imodels', []))} models); "
                        "bit-parity with the legacy pickle no longer "
                        "applies")
    from emulator_b_eff import PeakHeightEmulator as ShimPHE
    old = ShimPHE.load(LEGACY_PKL)
    reg = Registry()
    new = reg.load("b_cum", "LCDM", 0.25)
    assert np.array_equal(old.thresholds, new.thresholds)
    assert old.theta_keys == new.theta_keys
    assert np.array_equal(old.predict(THETA_TEST), new.predict(THETA_TEST))
    assert np.array_equal(old.predict_cov(THETA_TEST),
                          new.predict_cov(THETA_TEST))
    hi = np.arange(12.6, 15.01, 0.1)
    assert np.array_equal(old.predict_mass(THETA_TEST[0], hi),
                          new.predict_mass(THETA_TEST[0], hi))
    # registry predict dispatch goes through the same artifact
    assert np.array_equal(reg.predict("b_cum", "LCDM", 0.25, THETA_TEST),
                          new.predict(THETA_TEST))


@needs_artifact
def test_b_diff_registry_route_matches_direct(tmp_path):
    """Derived dispatch: registry b_diff == calling convert_one directly.

    Post-swap: n̄ comes from the in-suite hmf artifact (no freyja)."""
    pytest.importorskip("colossus")
    for prop in ("b_cum", "hmf"):
        if not os.path.exists(artifact_path(prop, "LCDM", 0.25)):
            pytest.skip(f"{prop} artifact not registered")
    from haloemu.properties.bias_differential.driver import convert_one
    reg = Registry()
    theta = THETA_TEST[0]
    kw = dict(logM_hi=14.5, n_replays=25, seed=7)
    via_registry = reg.predict("b_diff", "LCDM", 0.25, theta, **kw)
    direct = convert_one(reg.load("b_cum", "LCDM", 0.25), theta,
                         hmf_artifact=reg.load_dependency("b_diff", "hmf", "LCDM", 0.25), **kw)
    assert via_registry["nbar_source"] == "haloemu_hmf_artifact"
    assert via_registry["nbar_route_version"] == 4
    assert np.array_equal(via_registry["b_diff"], direct["b_diff"])
    assert np.array_equal(via_registry["cov"], direct["cov"])
    assert via_registry["checks"]["b_le_bcum"]
    automatic = convert_one(reg.load("b_cum", "LCDM", 0.25), theta, **kw)
    np.testing.assert_array_equal(automatic['b_diff'], direct['b_diff'])
    assert automatic['hmf_dependency']['component'] == 'historical_raw'
    from haloemu.properties.bias_differential.driver import write_hdf5
    import h5py
    import json
    destination = str(tmp_path / 'b_diff.hdf5')
    write_hdf5(via_registry, destination)
    with h5py.File(destination) as saved:
        assert json.loads(saved.attrs['hmf_dependency']) == via_registry['hmf_dependency']
    with pytest.raises(ValueError, match='strict HMF mass outside retained support'):
        convert_one(reg.load('b_cum', 'LCDM', .25), theta, logM_hi=15.,
                    n_replays=1, hmf_artifact=reg.load('hmf', 'LCDM', .25))


def test_b_diff_manifest_pins_deps():
    """The committed manifest entry must pin b_cum + hmf (required) and
    carry the optional r_ab guard dep (the Phase-3 dependency set)."""
    reg = Registry()
    e = reg.entry("b_diff", "LCDM", 0.25)
    if e is None:
        pytest.skip("b_diff not registered in this checkout")
    deps = {d.get("property"): d for d in e["depends"]}
    assert set(deps) == {"b_cum", "hmf", "r_ab"}
    for name in ("b_cum", "hmf"):
        assert deps[name]["dep_kind"] == "predict-time"
        assert len(deps[name].get("pinned_sha256", "")) == 64
    assert deps["r_ab"]["dep_kind"] == "predict-time-optional"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))


# ---------------------------------------------------------------------------
# artifact contract, theta validation, integrity, memoisation
# ---------------------------------------------------------------------------


def test_named_theta_matches_positional_and_rejects_by_name():
    art, X = _tiny_saved_emulator()
    keys = art.theta_keys
    named = dict(zip(keys, X[0]))
    np.testing.assert_array_equal(art.predict(named), art.predict(X[0]))
    np.testing.assert_array_equal(
        art.predict([named, dict(zip(keys, X[1]))]), art.predict(X[:2]))
    with pytest.raises(ValueError, match="unknown"):
        art.predict({**named, "sigma8": 0.8})
    with pytest.raises(ValueError, match="missing"):
        art.predict({k: v for k, v in named.items() if k != "S_8"})
    with pytest.raises(ValueError, match="4 parameters"):
        art.predict(X[0][:3])
    with pytest.raises(ValueError, match="non-finite"):
        art.predict([0.31, 0.677, np.nan, 0.83])


def test_seed_debias_keyword_is_universal_and_honoured():
    """Every curve artifact takes ``seed_debias``; the ones carrying a block
    must actually act on it (an inert kwarg would hide a double correction)."""
    from haloemu.core import debias
    from haloemu.core.artifact import Artifact, CurveArtifact
    art, X = _tiny_saved_emulator()
    assert isinstance(art, Artifact) and isinstance(art, CurveArtifact)
    raw = art.predict(X[:1], seed_debias=False)
    eps = np.linspace(1.1, 1.2, art.coord.size)
    art.seed_debias_ = {"version": 1, "mode": "multiplicative",
                        "default_on": True, "correction": eps.tolist(),
                        "correction_sem": np.zeros_like(eps).tolist()}
    np.testing.assert_allclose(art.predict(X[:1]), raw / eps, rtol=1e-12)
    np.testing.assert_array_equal(art.predict(X[:1], seed_debias=False), raw)
    assert debias.get_block(art) is not None
    # the covariance path follows the same switch
    assert not np.array_equal(art.predict_cov(X[:1]),
                              art.predict_cov(X[:1], seed_debias=False))


def test_load_verifies_the_recorded_hash(tmp_path):
    art, X = _tiny_saved_emulator()
    reg = Registry(root=str(tmp_path))
    reg.register("hmf", "LCDM", 0.25, artifact=art, kind="trained")
    p = artifact_path("hmf", "LCDM", 0.25, str(tmp_path))
    reg.load("hmf", "LCDM", 0.25)                       # clean
    with open(p, "ab") as f:                            # corrupt it
        f.write(b"\0")
    fresh = Registry(root=str(tmp_path))
    with pytest.raises(regmod.ArtifactIntegrityError, match="sha256"):
        fresh.load("hmf", "LCDM", 0.25)
    assert Registry(root=str(tmp_path), verify=False).load(
        "hmf", "LCDM", 0.25) is not None


def test_check_reports_a_broken_pin(tmp_path):
    art, _ = _tiny_saved_emulator()
    reg = Registry(root=str(tmp_path))
    reg.register("xi_mm", "LCDM", 0.25, artifact=art, kind="trained")
    reg.register("xi_mm", "fRn1", 0.25, artifact=art, kind="trained",
                 depends=[{"property": "xi_mm", "gravity": "LCDM",
                           "redshift": 0.25, "dep_kind": "predict-time"}])
    # a DERIVED recipe pins the same upstream (b_diff -> hmf pattern)
    reg.register("b_diff", "LCDM", 0.25, kind="derived",
                 depends=[{"property": "xi_mm", "dep_kind": "predict-time"}])
    assert reg.check() == {"checked": 2, "problems": []}
    with open(artifact_path("xi_mm", "LCDM", 0.25, str(tmp_path)), "ab") as f:
        f.write(b"\0")
    problems = Registry(root=str(tmp_path), verify=False).check()["problems"]
    kinds = [p["kind"] for p in problems]
    assert "file" in kinds and "pin" in kinds
    # R4-05 regression: the recipe's stale pin is reported too (the audit
    # loop used to skip every non-trained entry)
    assert {p["key"] for p in problems if p["kind"] == "pin"} == {
        "xi_mm/fRn1/z0.25", "b_diff/LCDM/z0.25"}


def test_check_audits_the_files_of_its_own_root(tmp_path):
    """R4-05 regression: ``check`` resolved artifact files against the
    package root, so a scratch COPY of the registry (manifest paths
    unchanged) was audited on the live files, never its own."""
    import shutil
    art, _ = _tiny_saved_emulator()
    live = tmp_path / "live"
    Registry(root=str(live)).register("hmf", "LCDM", 0.25, artifact=art,
                                      kind="trained")
    copy = tmp_path / "copy"
    shutil.copytree(live, copy)                  # manifest paths still say live
    with open(artifact_path("hmf", "LCDM", 0.25, str(copy)), "ab") as f:
        f.write(b"\0")
    assert Registry(root=str(live)).check()["problems"] == []
    bad = Registry(root=str(copy), verify=False).check()["problems"]
    assert [(p["kind"], p["key"]) for p in bad] == [("file",
                                                     "hmf/LCDM/z0.25")]


def test_memoisation_is_scoped_and_returns_copies():
    from haloemu.core import memo
    art, X = _tiny_saved_emulator()
    calls = []
    inner = art.model.predict
    art.model.predict = lambda *a, **k: (calls.append(1), inner(*a, **k))[1]
    art.predict(X[:1])
    art.predict(X[:1])
    assert len(calls) == 2                          # no cache outside a scope
    calls.clear()
    with memo.scope():
        a = art.predict(X[:1])
        b = art.predict(X[:1])
        assert len(calls) == 1                      # cached inside
        np.testing.assert_array_equal(a, b)
        a[:] = -99.0                                # writing into a result
        np.testing.assert_array_equal(art.predict(X[:1]), b)   # cache intact
    calls.clear()
    art.predict(X[:1])
    assert len(calls) == 1                          # scope closed again


def test_cli_theta_accepts_named_and_positional():
    from haloemu.cli import _theta
    assert _theta("0.31,0.677") == [0.31, 0.677]
    assert _theta("Omega_m=0.31, h=0.677") == {"Omega_m": 0.31, "h": 0.677}
    with pytest.raises(ValueError, match="all positional"):
        _theta("Omega_m=0.31,0.677")
