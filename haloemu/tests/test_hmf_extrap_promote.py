"""Tests for the promotion script's registry gate (R4-05).

The first promotion's ``[check]`` line iterated the dict that
``Registry.check`` returns, so it tested the two keys ``"checked"`` and
``"problems"`` and printed ``['checked', 'problems']`` on a clean AND on
a broken registry.  ``registry_problems`` is the corrected reduction and
``cmd_promote`` now aborts before the after-snapshot when it is non-empty.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from haloemu.registry import Registry, artifact_path  # noqa: E402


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
                         meta={"redshift": 0.25})


def test_registry_problems_is_the_problem_list(tmp_path):
    promote = pytest.importorskip("haloemu.campaigns.hmf_extrap_promote")
    art = _tiny_saved_emulator()
    reg = Registry(root=str(tmp_path))
    reg.register("hmf", "LCDM", 0.25, artifact=art, kind="trained")
    reg.register("hmf", "fRn1", 0.25, artifact=art, kind="trained",
                 depends=[{"property": "hmf", "gravity": "LCDM",
                           "redshift": 0.25, "dep_kind": "predict-time"}])
    assert promote.registry_problems(reg) == []
    # the pre-R4 expression saw a "problem" even on this clean registry
    assert [p for p in reg.check() if p] == ["checked", "problems"]
    with open(artifact_path("hmf", "LCDM", 0.25, str(tmp_path)), "ab") as f:
        f.write(b"\0")
    problems = promote.registry_problems(Registry(root=str(tmp_path),
                                                  verify=False))
    kinds = {p["kind"] for p in problems}
    assert "file" in kinds and "pin" in kinds


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
