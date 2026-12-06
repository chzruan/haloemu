"""Rules for continuing a curve y(m) beyond its first or last point (m = log10 M, y a logarithm): the mass
continuation of ``halo_dispersion`` (the file ``extrapolation.py`` of the record
``analysis/halo_dispersion_emulator_20261206_v1``, unchanged).

Every rule is continuous at the end point it starts from, and its result changes continuously with the
values of the curve (no switch between rules).

hold            y stays at its end value
power n         straight line in (m, y), i.e. a power law in mass, with the slope of the ``n`` end points
quadratic n     the slope keeps changing at the rate measured between the two groups of ``n`` end points
decaying n      the slope changes geometrically at that rate: the curve bends towards a constant on the
                side where its slope is already falling
vanishing n     for a quantity that tends to zero (the logarithm of a ratio that tends to one):
                y shrinks geometrically at the rate of its ``n`` end points and never changes sign

For "quadratic" and "decaying" the straight-line slope of a group of points is taken as the slope at the
middle of that group and carried on to the end point by the same law (version 2 used it at the end point
itself, which made the continued curves too flat).  The change of the slope stops ``FREEZE`` dex from the end
point; from there the curve goes on as a power law.
"""
from __future__ import annotations

import numpy as np

FREEZE = 0.5            # dex
RATIO_LIMITS = (0.2, 5.0)   # of the slopes of the two end groups; outside, the nearer limit is used
RULES = ("hold", "power", "quadratic", "decaying", "vanishing")


def _ends(m, y, side, n, group=0):
    """The ``n`` points at the low (side -1) or high (side +1) end; ``group`` 1 = the next ``n`` inwards."""
    sel = slice(group * n, (group + 1) * n) if side < 0 else slice(len(m) - (group + 1) * n, len(m) - group * n)
    return m[sel], y[sel]


def _slope(m, y):
    return np.polyfit(m, y, 1)[0]


def _slope_ratio(g1, g2):
    """Change of the slope from the inner group to the end group, kept inside ``RATIO_LIMITS``.

    Slopes of opposite sign, or a vanishing inner slope, count as the largest growth: the result is then
    continuous when the inner slope passes through zero, and when the end slope does (the continuation is
    proportional to it).
    """
    if g2 == 0.0 or g1 / g2 < 0.0:
        return RATIO_LIMITS[1]
    return float(np.clip(g1 / g2, *RATIO_LIMITS))


def extend(m, y, m_new, side, rule="power", n=5):
    """Values of the continued curve at ``m_new`` (all below ``m[0]`` for side -1, above ``m[-1]`` for +1)."""
    m, y, m_new = (np.asarray(v, dtype=np.float64) for v in (m, y, m_new))
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}")
    m0, y0 = (m[0], y[0]) if side < 0 else (m[-1], y[-1])
    d = m_new - m0                                   # negative on the low side
    if m_new.size and np.any(side * d < -1e-12):
        raise ValueError("a continued mass lies on the wrong side of the end point")
    if rule == "hold":
        return np.full_like(m_new, y0)
    if rule == "vanishing":
        me, ye = _ends(m, y, side, n)
        if np.any(ye * y0 <= 0):
            return np.full_like(m_new, y0)
        k = _slope(me, np.log(np.abs(ye)))           # d ln|y| / dm
        return y0 * np.exp(min(k * side, 0.0) * side * d)      # never growing outwards
    g1 = _slope(*_ends(m, y, side, n))
    if rule == "power":
        return y0 + g1 * d
    g2 = _slope(*_ends(m, y, side, n, 1))
    spacing = m[1] - m[0]
    step = side * n * spacing                        # from the middle of the inner group to that of the end group
    to_end = side * 0.5 * (n - 1) * spacing          # from the middle of the end group to the end point
    near = np.clip(d, -FREEZE, FREEZE)               # the slope changes over this part only
    if rule == "quadratic":
        c = (g1 - g2) / step
        g_end = g1 + c * to_end
        return y0 + g_end * near + 0.5 * c * near ** 2 + (g_end + c * side * FREEZE) * (d - near)
    ratio = _slope_ratio(g1, g2)
    k = np.log(ratio) / step                         # slope(m) = g_end exp(k d)
    g_end = g1 * np.exp(k * to_end)
    grown = near if abs(k) < 1e-9 else np.expm1(k * near) / k
    return y0 + g_end * grown + g_end * np.exp(k * side * FREEZE) * (d - near)


def continue_curve(m, y, m_query, low, high, cap=None):
    """The curve at any ``m_query``: linear interpolation between the points, the rules ``low`` and ``high``
    (each ``(rule, n)``) outside them.  ``cap``: upper limit applied on the low side only."""
    m, y, q = (np.asarray(v, dtype=np.float64) for v in (m, y, m_query))
    out = np.interp(q, m, y)
    below, above = q < m[0], q > m[-1]
    if below.any():
        out[below] = extend(m, y, q[below], -1, *low)
        if cap is not None:
            out[below] = np.minimum(out[below], max(cap, y[0]))
    if above.any():
        out[above] = extend(m, y, q[above], +1, *high)
    return out
