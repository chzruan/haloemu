"""b_cum — cumulative effective bias b(>M) (trained property).

Moved from the original ``emulator_b_eff`` package (which remains importable
as a compatibility shim). The deployed representation is the peak-height
emulator: a universal b(ν) baseline + θ-residual GP, with a guarded Tinker
(2010)-basis high-mass continuation for LCDM. This is an empirical
continuation of cumulative bias, not the differential Tinker prediction;
modified-gravity support ends at the trained edge.
"""

from haloemu.core.emulator import (PCAGPEmulator, PerBinGPEmulator,
                                   SavedEmulator)
from haloemu.core.gp import GPRegressor
from haloemu.core.loo import corner_indices

from .data import TrainingData, discover_xi_AB_grid, load_training_data
from .peak_emulator import PeakHeightEmulator, train_peak_emulator
from .plugin import BCumProperty

__all__ = [
    "TrainingData",
    "load_training_data",
    "discover_xi_AB_grid",
    "corner_indices",
    "GPRegressor",
    "PerBinGPEmulator",
    "PCAGPEmulator",
    "SavedEmulator",
    "PeakHeightEmulator",
    "train_peak_emulator",
    "BCumProperty",
]
