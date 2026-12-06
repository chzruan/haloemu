"""haloemu — DEGRACE-pilot halo-property emulator suite (umbrella package).

One emulator artifact per ``(property, gravity, redshift)`` key, behind a
single registry::

    from haloemu import get_registry
    reg = get_registry()
    b = reg.predict("b_cum", "LCDM", 0.25, [0.31, 0.677, 0.967, 0.83])
    b_hi = reg.predict_mass("b_cum", "LCDM", 0.25,
                            [0.31, 0.677, 0.967, 0.83], [14.2, 14.5])
    res = reg.predict("b_diff", "LCDM", 0.25, [0.31, 0.677, 0.967, 0.83])

Evolved from the ``halobias`` packages ``emulator_b_eff`` (cumulative bias
b(>M) GP emulator) and ``b_diff`` (cumulative→differential inversion); both
remain importable as thin compatibility shims. See ``SUITE_DESIGN.md`` for
the suite plan and ``DOCUMENTATION.md`` for usage.
"""

from __future__ import annotations

__version__ = "0.4.0"


def get_registry(root=None):
    """Return the artifact registry (lazy import keeps ``import haloemu`` light)."""
    from .registry import Registry
    return Registry(root)


__all__ = ["get_registry", "__version__"]
