"""Acceptance specification v2: loading, statistics, stage separation."""

from types import SimpleNamespace

import numpy as np
import pytest

from haloemu.properties.env_bias import acceptance
from haloemu.properties.env_bias.data import (
    INDEPENDENT_ANCHOR_IBOXES, MEASUREMENTS, N_MASS, N_QUARTILES, N_REQUIRED_TARGETS,
    N_TARGETS, SHARED_ANCHOR_IBOXES,
)

RNG = np.random.default_rng(20261005)


def test_spec_loads_and_is_hashed():
    spec, digest = acceptance.load_spec()
    assert len(digest) == 64 and int(digest, 16) >= 0
    assert spec["version"] == 2 and spec["frozen"] == "2026-10-05"
    assert spec["required_targets"] == N_REQUIRED_TARGETS
    assert spec["candidate"]["hyperparameters"]["variant"] == "mass_pca"
    assert spec["fallback"]["hyperparameters"]["variant"] == "regional_pca"
    assert not spec["candidate"]["hyperparameters"]["shared_noise"]
    dev, ind = spec["development"], spec["independent"]
    assert dev["D2_rms_z_range"][0] < 1 < dev["D2_rms_z_range"][1]
    assert dev["D3b_quartile_excess_error_max"]["E1_E3"] < dev["D3a_cell_excess_error_max"]["E1_E3"]
    assert ind["I1_abs_z_max"] <= ind["I1_abs_z_hard_max"]
    assert sorted(dev["D4_information_cells"]) == ["E1", "E2", "E3", "E4"]


def test_excess_error_recovers_a_known_emulator_error():
    sem = RNG.uniform(0.01, 0.04, 5000)
    sigma = 0.02
    residual = RNG.normal(0, np.sqrt(sigma ** 2 + sem ** 2))
    assert abs(acceptance.excess_error(residual, sem) - sigma) < 0.003
    # pure noise floors at zero, never imaginary
    assert acceptance.excess_error(RNG.normal(0, sem), sem) < 0.006
    assert np.isnan(acceptance.excess_error([np.nan], [0.1]))


def _synthetic(n=68, seed=3):
    """Designs with an exact sum rule, calibrated noise and a perfect emulator."""
    rng = np.random.default_rng(seed)
    pattern = np.tile([-1.5, -0.5, 0.2, 1.8], N_MASS)
    X = rng.uniform(-1, 1, (n, 4))
    truth = 1 + (1 + .3 * X[:, :1]) * pattern          # mean over quartiles is exactly 1
    sem = rng.uniform(0.01, 0.03, truth.shape)
    Y = truth + rng.normal(0, sem)
    imodels = np.array(list(range(1, 65)) + [69, 70, 71, 72])[:n]

    def sample(iboxes, scale):
        e = np.full((1, N_TARGETS), scale)
        return {"iboxes": list(iboxes), "n_boxes": np.full(N_MASS, len(iboxes)),
                "Y": 1 + pattern[None] + rng.normal(0, e), "Yerr": e, "valid_mask": np.ones((1, N_TARGETS), bool)}

    anchor = {"imodel": 0, "label": "synthetic fiducial", "X": np.zeros((1, 4)),
              "shared": sample(range(1, 6), 0.02), "independent": sample(range(6, 101), 0.005)}
    bundle = SimpleNamespace(X=X, Y=Y, Yerr=sem, imodels=imodels,
                             meta={"anchors": {"0": anchor}})
    return bundle, truth, pattern


class _PerfectArtifact:
    def __init__(self, pattern, spec_sha256=None):
        self.pattern = pattern
        self.meta = {"acceptance": {"spec_sha256": spec_sha256}}

    def predict(self, X, *, return_var=False):
        X = np.asarray(X)
        mean = 1 + (1 + .3 * X[:, :1]) * self.pattern[None]
        var = np.full_like(mean, 1e-6)
        return (mean, var) if return_var else mean


def test_development_checks_pass_for_a_calibrated_perfect_emulator():
    spec, digest = acceptance.load_spec()
    bundle, truth, pattern = _synthetic()
    loo = {"prediction": truth.copy(), "variance": np.full_like(truth, 1e-6)}
    record = acceptance.development_checks(loo, bundle, _PerfectArtifact(pattern, digest), spec)
    assert record["passed"], record["gates"]
    assert record["independent_boxes_touched"] is False
    assert 0.9 < record["pooled"]["rms_z"] < 1.1
    assert all(v["excess_error"] < 0.006 for v in record["quartile_excess_error"].values())
    assert record["sum_rule_max_deviation"] < 1e-12
    assert record["model_1"]["imodel"] == 1
    assert len(record["per_target"]) == N_TARGETS
    # the information check applies exactly where the specification says
    applies = [row["D4_applies"] for row in record["per_target"][:N_REQUIRED_TARGETS]]
    assert sum(applies) == 7 + 4 + 7


def test_development_checks_fail_a_biased_or_overconfident_emulator():
    spec, digest = acceptance.load_spec()
    bundle, truth, pattern = _synthetic()
    biased = {"prediction": truth + 0.05, "variance": np.full_like(truth, 1e-6)}
    record = acceptance.development_checks(biased, bundle, _PerfectArtifact(pattern, digest), spec)
    assert not record["gates"]["D3b_quartile_excess_error"]
    assert not record["gates"]["D2_calibration_cells"]
    assert record["failed_required_cells"]["D3a"]


def test_independent_evidence_is_gated_and_scored():
    spec, digest = acceptance.load_spec()
    bundle, truth, pattern = _synthetic()
    artifact = _PerfectArtifact(pattern, digest)
    with pytest.raises(RuntimeError, match="passed every development check"):
        acceptance.independent_evidence(artifact, bundle, spec, spec_sha256=digest,
                                        development={"passed": False})
    with pytest.raises(RuntimeError, match="hash"):
        acceptance.independent_evidence(_PerfectArtifact(pattern, "0" * 64), bundle, spec,
                                        spec_sha256=digest, development={"passed": True})
    record = acceptance.independent_evidence(artifact, bundle, spec, spec_sha256=digest,
                                             development={"passed": True})
    assert record["passed"], record["gates"]
    anchor = record["anchors_independent"]["0"]
    assert anchor["iboxes"][0] == 6 and anchor["n_required_scored"] == N_REQUIRED_TARGETS
    assert anchor["max_abs_residual_over_tolerance"] < 1


def test_tolerance_blocks_follow_the_quartile():
    block = {"E1_E3": 0.02, "E4": 0.03}
    assert [acceptance.tolerance(block, q) for q in range(1, 5)] == [0.02, 0.02, 0.02, 0.03]


# --- The real strict exports (read only; the shared and independent box sets) --

real_exports = pytest.mark.skipif(
    not all(path.exists() for path in MEASUREMENTS.values()),
    reason="strict 2026-10-03 halocat exports are not available on this filesystem")


@real_exports
def test_anchor_box_samples_are_disjoint_and_complete():
    from haloemu.properties.env_bias.data import load_training_data

    for gravity in ("LCDM", "fRn1"):
        bundle = load_training_data(gravity)
        for key, anchor in bundle.meta["anchors"].items():
            model = int(key)
            shared, independent = anchor["shared"], anchor["independent"]
            assert shared["iboxes"] == list(SHARED_ANCHOR_IBOXES[(gravity, model)])
            assert independent["iboxes"] == list(INDEPENDENT_ANCHOR_IBOXES[(gravity, model)])
            assert not set(shared["iboxes"]) & set(independent["iboxes"])
            required = slice(0, N_REQUIRED_TARGETS)
            assert np.isfinite(shared["Y"][0, required]).all()
            assert np.isfinite(independent["Y"][0, required]).all()
            assert (shared["n_boxes"][:N_REQUIRED_TARGETS // N_QUARTILES] == len(shared["iboxes"])).all()
            # the 95 independent boxes measure the anchor far better than 4-5 shared ones
            assert np.nanmedian(independent["Yerr"][0, required]) < 0.5 * np.nanmedian(shared["Yerr"][0, required])


# --- Specification v3 (2026-10-06): shared-phase calibration bound and anchor rule ---

def _unit(values):
    values = values - values.mean(axis=1, keepdims=True)
    return values / np.sqrt((values ** 2).sum(axis=1, keepdims=True))


def _factors(sem, rng, common_weight=0.0):
    """Per-box influences (n, 5, Nc), centred, with sum_b f^2 = sem^2.

    ``common_weight`` in [0, 1] is the amplitude of a unit pattern shared by
    all designs; the common-mode fraction is then about ``common_weight**2``.
    """
    n, nc = sem.shape
    pattern = _unit(rng.normal(size=(1, 5, nc)))
    own = _unit(rng.normal(size=(n, 5, nc)))
    f = common_weight * pattern + np.sqrt(1 - common_weight ** 2) * own
    return f * (sem / np.sqrt((f ** 2).sum(axis=1)))[:, None, :]


def test_spec_v3_names_the_changes_and_the_emulators():
    spec, digest = acceptance.load_spec("v3")
    v2, v2_digest = acceptance.load_spec("v2")
    assert spec["version"] == 3 and spec["_file"] == "env_bias_acceptance_v3.json" and len(digest) == 64
    assert spec["supersedes"]["sha256"] == v2_digest and len(spec["supersedes"]["changes"]) == 2
    dev = spec["development"]
    assert "D2_rms_z_range" not in dev and dev["D2_rms_z_max"] == v2["development"]["D2_rms_z_range"][1]
    assert dev["D2_rms_z_independent_min"] == v2["development"]["D2_rms_z_range"][0]
    assert (dev["D6_abs_z_max"], dev["D6_cells_allowed_above"], dev["D6_abs_z_hard_max"]) == (3.0, 1, 4.0)
    # nothing else moved: tolerances and the independent evidence are those of v2
    for key in ("D2_tail_fraction_max", "D2b_pooled_rms_z_range", "D2b_pooled_tail_fraction_max",
                "D3a_cell_excess_error_max", "D3b_quartile_excess_error_max", "D4_information_cells", "D5_sum_rule_max"):
        assert dev[key] == v2["development"][key]
    assert {k: v for k, v in spec["independent"].items()} == v2["independent"]
    assert spec["training_designs"] == v2["training_designs"] and spec["required_targets"] == v2["required_targets"]
    for name in ("LCDM", "LCDM_fallback", "fRn1"):
        assert len(spec["models"][name]["emulator_sha256"]) == 64 and len(spec["models"][name]["loo_record_sha256"]) == 64


def test_common_mode_fraction_separates_shared_from_independent_phases():
    rng = np.random.default_rng(5)
    sem = rng.uniform(0.01, 0.03, (68, N_TARGETS))
    independent = acceptance.common_mode_fraction(_factors(sem, rng, 0.0))
    shared = acceptance.common_mode_fraction(_factors(sem, rng, 0.85))
    assert np.all(independent < 0.08), independent.max()
    assert np.all(abs(shared - 0.85 ** 2) < 0.12), (shared.min(), shared.max())
    # one pattern, different amplitudes per design: still mostly common, below one
    scaled = acceptance.common_mode_fraction(_factors(sem, rng, 1.0))
    assert np.all((scaled > 0.85) & (scaled < 0.95))
    # one pattern, one amplitude: fully common, clipped so that 1 - C stays positive
    full = acceptance.common_mode_fraction(_factors(np.full_like(sem, 0.02), rng, 1.0))
    assert np.allclose(full, 0.95)
    with pytest.raises(ValueError):
        acceptance.common_mode_fraction(sem)


def test_v3_lower_bound_uses_the_independent_part_of_the_error():
    v2, _ = acceptance.load_spec("v2")
    v3, digest = acceptance.load_spec("v3")
    bundle, truth, pattern = _synthetic()
    rng = np.random.default_rng(8)
    bundle.noise_factors = _factors(bundle.Yerr, rng, 0.85)
    common = acceptance.common_mode_fraction(bundle.noise_factors)
    # shared phases: only the independent part of each design's noise shows in a held-out residual
    bundle.Y = truth + rng.normal(0, np.sqrt(1 - common)[None, :] * bundle.Yerr)
    loo = {"prediction": truth.copy(), "variance": np.full_like(truth, 1e-8)}
    artifact = _PerfectArtifact(pattern, digest)
    old = acceptance.development_checks(loo, bundle, artifact, v2)
    new = acceptance.development_checks(loo, bundle, artifact, v3)
    assert not old["gates"]["D2_calibration_cells"]          # under-dispersed against the full error
    assert new["gates"]["D2_calibration_cells"], new["failed_required_cells"]
    rows = new["per_target"][:N_REQUIRED_TARGETS]
    assert all(0.7 <= row["rms_z_independent"] <= 1.4 for row in rows)
    assert all(row["rms_z"] < row["rms_z_independent"] for row in rows)
    # the upper bound still bites: an overconfident emulator fails v3 as well
    wide = {"prediction": truth + rng.normal(0, 2 * bundle.Yerr), "variance": loo["variance"]}
    assert not acceptance.development_checks(wide, bundle, artifact, v3)["gates"]["D2_calibration_cells"]


@pytest.mark.parametrize("offsets, passes", [((3.5,), True), ((3.5, 3.2), False), ((4.5,), False), ((), True)])
def test_v3_anchor_rule_allows_one_cell_above_three_none_above_four(offsets, passes):
    v3, digest = acceptance.load_spec("v3")
    bundle, truth, pattern = _synthetic()
    bundle.noise_factors = _factors(bundle.Yerr, np.random.default_rng(9), 0.0)
    artifact = _PerfectArtifact(pattern, digest)
    shared = bundle.meta["anchors"]["0"]["shared"]
    prediction, variance = artifact.predict(bundle.meta["anchors"]["0"]["X"], return_var=True)
    shared["Y"] = prediction.copy()
    for cell, z in enumerate(offsets):
        shared["Y"][0, cell] = prediction[0, cell] - z * np.sqrt(variance[0, cell] + shared["Yerr"][0, cell] ** 2)
    loo = {"prediction": truth.copy(), "variance": np.full_like(truth, 1e-6)}
    record = acceptance.development_checks(loo, bundle, artifact, v3)
    assert record["gates"]["D6_shared_anchor"] is passes
    assert record["anchors_shared"]["0"]["n_cells_abs_z_above_3"] == len(offsets)


# --- Specification v4 (2026-10-06): the shared-phase term in the predicted variance ---

class _SharedPhaseArtifact(_PerfectArtifact):
    """A perfect latent emulator whose predictions sit a fixed offset from the many-phase mean."""

    def __init__(self, pattern, spec_sha256, offset, sigma):
        super().__init__(pattern, spec_sha256)
        self.offset = np.asarray(offset, float)
        self.shared_phase_covariance = np.diag(np.asarray(sigma, float) ** 2)
        self.calls = []

    def predict(self, X, *, return_var=False, shared_phase=True):
        self.calls.append(shared_phase)
        mean, var = super().predict(X, return_var=True)
        mean = mean + self.offset[None]
        if shared_phase:
            var = var + np.diag(self.shared_phase_covariance)[None]
        return (mean, var) if return_var else mean


def _v4_spec(**independent_changes):
    spec, _ = acceptance.load_spec("v3")
    spec = {**spec, "version": 4, "independent": {**spec["independent"], **independent_changes}}
    return spec, "f" * 64


def _v4_case(sigma=0.012, seed=21):
    """Designs and shared boxes carry the five-phase offset; independent boxes do not."""
    bundle, truth, pattern = _synthetic()
    rng = np.random.default_rng(seed)
    bundle.noise_factors = _factors(bundle.Yerr, rng, 0.0)
    offset = rng.normal(0, sigma, N_TARGETS).reshape(N_MASS, N_QUARTILES)
    offset = (offset - offset.mean(axis=1, keepdims=True)).ravel()          # keeps the sum rule
    anchor = bundle.meta["anchors"]["0"]
    anchor["shared"]["Y"] = anchor["shared"]["Y"] + offset[None]            # same phases as the design
    return bundle, truth + offset[None], pattern, offset


def test_v4_keeps_the_term_out_of_development_and_puts_it_into_the_independent_z():
    spec, digest = _v4_spec()
    bundle, truth, pattern, offset = _v4_case()
    bundle.Y = bundle.Y + offset[None]
    artifact = _SharedPhaseArtifact(pattern, digest, offset, np.full(N_TARGETS, 0.012))
    loo = {"prediction": truth.copy(), "variance": np.full_like(truth, 1e-6)}
    development = acceptance.development_checks(loo, bundle, artifact, spec)
    assert development["passed"], development["gates"]
    assert artifact.calls == [False]                                   # shared boxes: no term
    assert development["anchors_shared"]["0"]["shared_phase_term_in_variance"] is False
    record = acceptance.independent_evidence(artifact, bundle, spec, spec_sha256=digest, development=development)
    assert artifact.calls[-1] is True                                  # independent boxes: with the term
    anchor = record["anchors_independent"]["0"]
    assert anchor["shared_phase_term_in_variance"] is True
    assert anchor["pass_I1"] and anchor["pass_I2"], (anchor["rms_z_required"], anchor["max_abs_z_required"])
    # the same offset judged without the term is far outside the quoted error
    v3, v3_digest = acceptance.load_spec("v3")
    blind = _SharedPhaseArtifact(pattern, v3_digest, offset, np.zeros(N_TARGETS))
    old = acceptance.independent_evidence(blind, bundle, v3, spec_sha256=v3_digest, development={"passed": True})
    assert old["anchors_independent"]["0"]["rms_z_required"] > 1.5 and not old["gates"]["I2_pooled"]


def test_v4_refuses_an_emulator_without_the_term():
    spec, digest = _v4_spec()
    bundle, truth, pattern, offset = _v4_case()
    with pytest.raises(RuntimeError, match="shared-phase term"):
        acceptance.independent_evidence(_PerfectArtifact(pattern, digest), bundle, spec,
                                        spec_sha256=digest, development={"passed": True})


def test_absolute_accuracy_rule_per_cell_or_pooled_per_quartile():
    bundle, truth, pattern, offset = _v4_case(sigma=0.0)
    big = np.zeros(N_TARGETS)
    big[4 * 6] = 0.046                                                  # one E1 cell, mass bin 6
    cell_spec, digest = _v4_spec()
    artifact = _SharedPhaseArtifact(pattern, digest, big, np.full(N_TARGETS, 0.02))
    per_cell = acceptance.independent_evidence(artifact, bundle, cell_spec, spec_sha256=digest, development={"passed": True})
    assert not per_cell["gates"]["I3_absolute"]
    assert per_cell["anchors_independent"]["0"]["I3_rule"].startswith("abs residual per cell")
    pooled_spec, _ = _v4_spec(I3_quartile_rms_residual_max={"E1_E3": 0.02, "E4": 0.03})
    del pooled_spec["independent"]["I3_abs_residual_max"]
    pooled = acceptance.independent_evidence(artifact, bundle, pooled_spec, spec_sha256=digest, development={"passed": True})
    q = pooled["anchors_independent"]["0"]["quartile_rms_residual"]
    assert pooled["gates"]["I3_absolute"] and q["E1"]["rms_residual"] < 0.02 and set(q) == {"E1", "E2", "E3", "E4"}
    lines = "\n".join(acceptance.summary_lines(pooled))
    assert "rms residual E1" in lines and "Shared-phase term" in lines


def test_spec_v4_differs_from_v3_only_as_stated():
    v3, v3_digest = acceptance.load_spec("v3")
    v4, digest = acceptance.load_spec("v4")
    assert v4["version"] == 4 and v4["supersedes"]["sha256"] == v3_digest and len(digest) == 64
    assert v4["development"] == v3["development"]
    assert v4["models"] == v3["models"] and v4["training_designs"] == v3["training_designs"]
    assert v4["required_mass_bins"] == v3["required_mass_bins"] and v4["difference"] == v3["difference"]
    ind3, ind4 = v3["independent"], v4["independent"]
    for key in ("I1_abs_z_max", "I1_cells_allowed_above", "I1_abs_z_hard_max", "I2_rms_z_max", "I2_abs_mean_z_max"):
        assert ind4[key] == ind3[key]
    assert "I3_abs_residual_max" not in ind4
    assert ind4["I3_quartile_rms_residual_max"] == v3["development"]["D3b_quartile_excess_error_max"]
    assert "LCDM" in v4["spent_samples"] and "fRn1" not in v4["spent_samples"]
    assert "known_limitation" in v4["independent_test"]
