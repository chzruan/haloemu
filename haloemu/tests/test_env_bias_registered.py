"""The released environment-quartile bias-ratio emulators (2026-10-07)."""

import numpy as np
import pytest

from haloemu.properties.env_bias.data import N_QUARTILES, N_REQUIRED_MASS, N_TARGETS
from haloemu.registry import Registry

PROPERTY = "env_bias_ratio"
FIDUCIAL = {"LCDM": [0.3089, 0.6774, 0.9667, 0.8279], "fRn1": [0.3089, 0.6774, 0.9667, 0.8279, -5.0]}


@pytest.fixture(scope="module")
def reg():
    registry = Registry()
    if registry.entry(PROPERTY, "LCDM", 0.25) is None or registry.entry(PROPERTY, "fRn1", 0.25) is None:
        pytest.skip("env_bias_ratio is not registered in this checkout")
    return registry


@pytest.mark.parametrize("gravity", ["LCDM", "fRn1"])
def test_registered_entry_and_prediction(reg, gravity):
    entry = reg.entry(PROPERTY, gravity, 0.25)
    assert entry["kind"] == "trained" and entry["artifact_class"].startswith("haloemu.properties.env_bias.")
    assert any(d.get("external") == "halocat.environment-property-measurements" for d in entry["depends"])
    art = reg.load(PROPERTY, gravity, 0.25)
    mean, var = art.predict(FIDUCIAL[gravity], return_var=True)
    assert mean.shape == (1, N_TARGETS) and np.isfinite(mean).all() and np.all(var > 0)
    assert np.allclose(mean.reshape(-1, N_QUARTILES).mean(axis=1), 1, atol=1e-10)      # sum rule
    assert mean[0, 0] < 0 < mean[0, 1] < mean[0, 2] < mean[0, 3]                        # E1 < E2 < E3 < E4 at low mass
    latent = art.predict(FIDUCIAL[gravity], return_var=True, shared_phase=False)[1]
    term = np.diag(art.shared_phase_covariance)
    assert np.allclose(var, latent + term[None]) and np.all(term[:N_REQUIRED_MASS * N_QUARTILES] > 0)
    assert np.allclose(reg.predict(PROPERTY, gravity, 0.25, FIDUCIAL[gravity]), mean)
    notes = " ".join(art.meta["support_notes"])
    assert "shared-phase term" in notes and "Validated only in mass bins 0-6" in notes
    assert art.meta["release"]["specification"] == "env_bias_acceptance_v4.json"
    assert "validation" not in art.meta                                                  # records stay in the campaign folder


def test_frn1_states_the_f5_miss_and_pins_its_lcdm_base(reg):
    entry = reg.entry(PROPERTY, "fRn1", 0.25)
    base = next(d for d in entry["depends"] if d.get("dep_kind") == "embedded-base")
    assert base["property"] == PROPERTY and base["gravity"] == "LCDM"
    assert base["pinned_sha256"] == reg.entry(PROPERTY, "LCDM", 0.25)["sha256"]
    art = reg.load(PROPERTY, "fRn1", 0.25)
    notes = " ".join(art.meta["support_notes"])
    assert "F5" in notes and "FAILED" in notes and "mass bin 4" in notes and "F6" in notes
    assert entry["accuracy"]["independent_verdict"].startswith("F6 pass")
    # the embedded LCDM copy predicts exactly what the released LCDM emulator predicts
    lcdm = reg.load(PROPERTY, "LCDM", 0.25)
    theta4 = FIDUCIAL["fRn1"][:4]
    assert np.allclose(art.base_artifact.predict(theta4), lcdm.predict(theta4), rtol=1e-12, atol=0)
    # a weak field returns to LCDM within a few hundredths
    weak = art.predict([*theta4, -7.0])
    assert np.max(abs(weak - lcdm.predict(theta4))[0, :N_REQUIRED_MASS * N_QUARTILES]) < 0.08


def test_integrity_check_is_clean_for_the_environment_entries(reg):
    problems = [p for p in reg.check()["problems"] if PROPERTY in p.get("key", "")]
    assert problems == []
