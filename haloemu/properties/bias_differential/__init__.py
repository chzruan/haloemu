"""b_diff — cumulative b(>log10M) → differential b(log10M) (derived property).

Walled-off downstream module: inputs are the cumulative-bias emulator + a
cumulative number density only (no pair counts / ξ_hh / ξ_AB). n̄ comes from
the **in-suite ``hmf`` artifact** — the gated freyja→hmf swap was taken on
the Phase-1 comparison evidence (see SUITE_DESIGN.md and
``hmf_validation.py``); freyja stays available in :mod:`.nbar` as an
explicit cross-check source only.

Moved from the original ``b_diff`` package (which remains importable as a
compatibility shim).
"""

from . import numerics, physics
from .nbar import nbar_cumulative

__all__ = ["physics", "numerics", "nbar_cumulative"]
