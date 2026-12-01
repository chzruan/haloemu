"""Property-agnostic emulator engine.

GP regression (:mod:`.gp`), curve emulators + deployable wrapper
(:mod:`.emulator`), the corner-excluded LOO harness (:mod:`.loo`), and the
scoped halocat grid-alignment utilities (:mod:`.grids`). Nothing in here knows
about any specific halo property.
"""

from .emulator import PCAGPEmulator, PerBinGPEmulator, SavedEmulator
from .gp import GPRegressor
from .loo import corner_indices, loo_predict, metrics

__all__ = [
    "GPRegressor",
    "PerBinGPEmulator",
    "PCAGPEmulator",
    "SavedEmulator",
    "corner_indices",
    "loo_predict",
    "metrics",
]
