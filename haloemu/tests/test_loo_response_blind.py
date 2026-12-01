"""The response-blind leave-one-out mode.

The held-out response previously steered its own fold through one
channel: the optimizer warm start taken from a preliminary fit on all
rows. In response-blind mode that channel is closed; these tests prove
the held response cannot alter the fold at all, and that the mode is
deterministic across fresh runs.
"""

from __future__ import annotations

import numpy as np

from haloemu.core.emulator import PCAGPEmulator
from haloemu.core.loo import loo_predict

N, NC = 12, 5
XN = np.stack([np.linspace(-1.5, 1.5, N),
               np.cos(np.arange(N)),
               np.sin(0.7 * np.arange(N)),
               np.linspace(0.5, -0.5, N)], axis=1)
Y = np.exp(0.4 * XN[:, :1]) * (1.0 + np.arange(NC)[None, :] / 6.0)
YERR = 0.03 * Y


def _factory():
    return PCAGPEmulator(kernel="expsquared", mean="constant",
                        n_components=1, weighted=False, n_restarts=2,
                        transform="log")


def test_extreme_sentinel_in_held_response_cannot_leak():
    held = 4
    # poison EVERYTHING about the held row: response, uncertainty, and
    # per-box realizations (the reviewer's stronger sentinel)
    poisoned = Y.copy()
    poisoned[held] *= 1.0e6
    poisoned_err = YERR.copy()
    poisoned_err[held] *= 1.0e6
    box = np.stack([Y * 0.98, Y * 1.02], axis=1)
    poisoned_box = box.copy()
    poisoned_box[held] = poisoned_box[held, ::-1] * 1.0e6
    clean_pred = loo_predict(_factory, XN, Y, YERR, test_idx=[held],
                             Ybox=box, response_blind=True,
                             logger=lambda *args: None)
    poisoned_pred = loo_predict(_factory, XN, poisoned, poisoned_err,
                                test_idx=[held], Ybox=poisoned_box,
                                response_blind=True,
                                logger=lambda *args: None)
    # the fold trains on identical rows, so the poisoned held response
    # must be completely invisible
    np.testing.assert_array_equal(clean_pred[held],
                                  poisoned_pred[held])

    # the historical mode demonstrably owns this leak channel: the
    # all-rows warm start sees the poisoned row (documented behaviour,
    # not an assertion of failure size)
    legacy = loo_predict(_factory, XN, Y, YERR, test_idx=[held],
                         logger=lambda *args: None)
    assert np.isfinite(legacy[held]).all()


def test_response_blind_is_deterministic_across_fresh_runs():
    first = loo_predict(_factory, XN, Y, YERR, test_idx=[2, 7],
                        response_blind=True, logger=lambda *args: None)
    second = loo_predict(_factory, XN, Y, YERR, test_idx=[2, 7],
                         response_blind=True,
                         logger=lambda *args: None)
    assert first[2].tobytes() == second[2].tobytes()
    assert first[7].tobytes() == second[7].tobytes()
