"""The mass-bin conversion of the velocity moments, ``vel_massbin_{m10,c20,c02}`` (haloemu/properties/vel_massbin.py), step 1 of
analysis/vel_massbin_plan_20261120_v1: the numerics on synthetic populations with known bin moments (a point set counted pair
by pair; a smooth population through the 28 levels), the composition with stand-in emulators (status codes, the NaN default,
the refusals, the mass extrapolation for massive edges) and the real emulators at the LCDM fiducial. No comparison with
simulations here: that is A1 and A2 of the plan.

Since 2026-11-27 (analysis/pt_velocity_second_grid59_plan_20261127_v1/PLAN.md) the mass-bin c20 and c02 are built from the second
moments (m10 and m20 of one call of ``vel_nbar_pt_c20``, m02 of ``vel_nbar_pt_c02``) on the 59 grid59 shells, with m20 and m02
interpolated themselves between levels, ZERO PAIRS inside the minimum separation (``test_zero_pairs_inside_the_minimum_separation``),
status 3 served for c20 and c02, and edges to lg n = -7.38. The stand-in ``FakeVel(pop, "second")`` plays the second-moment
label (m10, m20, m02 of one call, with ``m10_held`` and ``m10_clipped``).

Since 2026-11-28 (after the independent review of that day) the third- and fourth-moment labels return SIGN MARKS
(``VB.SIGN_MARKS``: ``c40_not_positive``, ``m40_not_positive``, ``m30_not_negative``, ...) and their status depends on the label:
``test_sign_marks_of_the_third_and_fourth_moments`` and ``test_status_depends_on_the_label`` with the stand-in ``FakeHigh``.

The interpolation variable (PLAN.md section 2, "fixed in step 1 by a synthetic test"). Rule, written before the numbers were
seen: on the smooth synthetic population, default bins, shells at r >= 2.12 Mpc/h, the score of a variable is the largest over
the three moments of the largest |converted / exact - 1|; the variable with the smallest score is used, and "moment" (the
simplest: the moments as the emulators serve them) is kept if its score is within a factor 1.2 of the smallest.
``test_interpolation_variable_is_the_one_the_rule_picks`` holds the module to that rule.
"""

import time

import numpy as np
import pytest

from haloemu.properties import vel_massbin as VB

Z = 0.25
LEVELS = -2.9046 - 0.09769 * np.arange(28)                      # the 28 trained levels, densest first
R_EDGES = np.concatenate([np.geomspace(0.5, 21.34768787430749, 14),
                          21.34768787430749 + 5.47208917876929 * np.arange(1, 25)])       # halocat's mixed37 shells
R = 0.5 * (R_EDGES[:-1] + R_EDGES[1:])
THETA = [0.3, 0.7, 0.96, 0.8]


# ------------------------------------------------------------------ a smooth synthetic halo population with known answers
class Synthetic:
    """A mass function, a differential bias b(M) and a second mass-dependent function a(M) on a fine mass grid. Pairs of
    haloes of masses (M1, M2) in a shell have, per unit dn1 dn2,

        q    = 1 + b1 b2 xi_m                                       pair density
        s1   = -(b1 + b2) / 2 V                                     sum of v_r         (pair conservation's form)
        s2r  = sr2 (1 + b1 b2 xi_m) (1 + c (a1 + a2)) + b1 b2 W     sum of v_r^2
        s2t  = st2 (1 + b1 b2 xi_m) (1 + c (a1 + a2))               sum of v_t^2

    with xi_m, V, W, sr2, st2 functions of the shell. Every term is separable, so the sums of threshold pairs and of bin
    pairs are EXACT products of one-dimensional integrals (n, n b, n a, n a b above a mass or inside a bin)."""

    C = 0.15

    def __init__(self):
        self.m = np.linspace(12.0, 16.0, 40001)
        # shaped like the measured one: lg n(>= M) = -3.29 at 12.8, -4.99 at 14.1, -5.54 at 14.38, -6.03 at 14.58
        dndm = 10.0 ** (-2.6 - 0.92 * (self.m - 12.5)) * np.exp(-10.0 ** (0.8 * (self.m - 14.3)))
        bias = 0.9 + 0.55 * 10.0 ** (0.42 * (self.m - 12.5))
        a = 10.0 ** (0.5 * (self.m - 13.5))
        step = np.diff(self.m)
        cum = lambda y: np.concatenate([np.cumsum((0.5 * (y[1:] + y[:-1]) * step)[::-1])[::-1], [0.0]])   # integral above m
        self.cums = {"n": cum(dndm), "b": cum(dndm * bias), "a": cum(dndm * a), "ab": cum(dndm * a * bias)}
        g = 1.8                                                      # xi_m = (r / 5)^-g, averaged over the shells with r^2 weights
        lo, hi = R_EDGES[:-1], R_EDGES[1:]
        self.xi_m_shell = 5.0 ** g * (hi ** (3 - g) - lo ** (3 - g)) / (3 - g) / ((hi ** 3 - lo ** 3) / 3)
        self.V = 260.0 * (R / 8.0) ** -0.7 / (1.0 + (1.2 / R) ** 2)  # km/s
        self.W = 120.0 ** 2 * (R / 10.0) ** -1.0
        self.sr2 = 310.0 ** 2 * (1.0 + 0.5 * np.exp(-R / 10.0))
        self.st2 = 290.0 ** 2 * (1.0 + 0.3 * np.exp(-R / 14.0))

    @staticmethod
    def xi_m(r):
        return (np.asarray(r, float) / 5.0) ** -1.8

    def cum(self, key, m):
        return np.interp(m, self.m, self.cums[key])

    def n(self, m):
        return self.cum("n", m)

    def mass_of_lgn(self, x):
        return np.interp(-np.asarray(x, float), -np.log10(self.cums["n"][:-1]), self.m[:-1])

    def _moments(self, w, wb, wa, wab):
        """Moments of the pairs of samples with weights (integrals of dn, dn b, dn a, dn a b): [S, S, 37] each."""
        B, A, AB = wb / w, wa / w, wab / w
        bb = B[:, None, None] * B[None, :, None]
        q = 1.0 + bb * self.xi_m_shell
        s1 = -0.5 * (B[:, None, None] + B[None, :, None]) * self.V
        mass = (1.0 + bb * self.xi_m_shell + self.C * (A[:, None, None] + A[None, :, None])
                + self.C * self.xi_m_shell * (AB[:, None, None] * B[None, :, None] + B[:, None, None] * AB[None, :, None]))
        s2r = self.sr2 * mass + bb * self.W
        s2t = self.st2 * mass
        m10 = s1 / q
        return {"q": q, "m10": m10, "c20": s2r / q - m10 ** 2, "c02": s2t / q, "s1": m10, "s2r": s2r / q, "s2t": s2t / q,
                "m20": s2r / q, "m02": s2t / q}

    def thresholds(self, masses):
        """Exact moments of the pairs of the cumulative samples above ``masses``."""
        return self._moments(*(self.cum(k, masses) for k in ("n", "b", "a", "ab")))

    def thresholds_of_lgn(self, x):
        return self.thresholds(self.mass_of_lgn(x))

    def exact_bins(self, edges):
        """Exact moments of the pairs of the mass bins between ``edges``, and the bins' abundances."""
        d = {k: self.cum(k, edges)[:-1] - self.cum(k, edges)[1:] for k in ("n", "b", "a", "ab")}
        return self._moments(d["n"], d["b"], d["a"], d["ab"]), d["n"]


class FakeVel:
    """Stands in for vel_nbar_pt_<moment>: the keys ``convert`` reads, for the synthetic population. A sample sparser than
    the trained edge is served exactly (no extrapolation error) and flagged as the guard would: held below 2.12 Mpc/h (c20
    and c02 with two new members below 5.04), and one chosen cell clipped. ``moment="second"``: the second-moment label of
    2026-11-27 (m10, m20, m02 of one call; `held` only for two new members below 2.12 Mpc/h, `m10_held` below 2.12 for every
    pair with a new member, `m10_clipped`; served to lg n = -7.38). ``inside``: a function of (lg n of the pair's sparser
    sample, the lower shell edges) giving the minimum-separation mask (`inside_r_min`), None for none."""

    gravity, redshift, theta_keys = "LCDM", Z, ("Omega_m", "h", "n_s", "S_8")

    def __init__(self, pop, moment, clip_shell=None, inside=None):
        self.pop, self.moment, self.lg_nbar, self.calls, self.clip_shell = pop, moment, LEVELS.copy(), [], clip_shell
        self.inside = inside

    def predict(self, theta, *, lg_nbar=None, tables="emulated", threads=1, seed_debias=None):
        self.calls.append({"lg_nbar": lg_nbar, "tables": tables})
        x = self.lg_nbar.copy() if lg_nbar is None else np.asarray(lg_nbar, float)
        new = x < self.lg_nbar[-1] - 3e-3
        for v, is_new in zip(x, new):
            if not is_new and np.min(np.abs(self.lg_nbar - v)) > 3e-3:
                raise ValueError("a density between two trained levels")
            floor = -7.38 if self.moment in ("m10", "second") else -6.031
            if v < floor - 3e-3:
                raise ValueError(f"lg n is below the sparsest density served ({floor})")
        th = self.pop.thresholds_of_lgn(x)
        pi, pj = np.triu_indices(x.size)
        two, one = new[pi] & new[pj], new[pi] | new[pj]
        clipped = np.zeros((pi.size, R.size), bool)
        if self.clip_shell is not None:
            clipped[one & ~two, self.clip_shell] = True
        out = {"pair_i": pi, "pair_j": pj, "clipped": clipped, "lg_nbar": x, "extrapolated": new, "r": R.copy(), "r_edges": R_EDGES.copy(),
               "validity": {"versions": {"velocity": "synthetic"}, "extrapolation": {"extrapolation": bool(new.any())}}}
        if self.moment == "second":
            out.update({k: th[k][pi, pj] for k in ("m10", "m20", "m02")})
            out["held"] = two[:, None] & (R[None, :] < 2.12)
            out["m10_held"] = one[:, None] & (R[None, :] < 2.12)
            out["m10_clipped"] = clipped.copy()
        else:
            hold_two = 5.04 if self.moment in ("c20", "c02") else 2.12
            out["held"] = (one[:, None] & (R[None, :] < 2.12)) | (two[:, None] & (R[None, :] < hold_two))
            out.update({"moment": self.moment, self.moment: th[self.moment][pi, pj], "cube": th[self.moment]})
        if self.inside is not None:
            sparse = np.minimum(x[pi], x[pj])
            out["inside_r_min"] = self.inside(sparse[:, None], R_EDGES[None, :-1])
            for k in ("m10", "m20", "m02", self.moment):
                if k in out and np.ndim(out[k]) == 2 and np.shape(out[k])[0] == pi.size:
                    out[k] = np.where(out["inside_r_min"], np.nan, out[k])
        return out


class FakeHigh(FakeVel):
    """Stands in for a third- or fourth-moment threshold label (``vel_nbar_pt_c40`` and the like): one call returns m10, m20, m02
    and the five higher moments about zero, with the marks ``convert`` reads (the moment's own ``held`` / ``clipped``, and
    ``m10_held``, ``second_held``, ``third_held`` of the lower orders). The higher moments are fixed multiples of the lower ones in
    every threshold cell, m30 = K m10, m12 = K m10 (negative), m40 = K m20, m22 = K m02, m04 = K m02 (positive), so the pair sums add
    and EVERY bin has the right sign; ``noise`` multiplies each threshold cell by 1 + noise * u, u uniform in (-1, 1) (the same
    numbers at every call): the stand-in for the emulators' errors, which the four-corner difference magnifies."""

    K = {"m30": ("m10", 2.1e5), "m12": ("m10", 0.7e5), "m40": ("m20", 3.3e5), "m22": ("m02", 1.2e5), "m04": ("m02", 2.9e5)}

    def __init__(self, pop, noise=0.0, inside=None):
        super().__init__(pop, "second", None, inside)
        self.noise = noise

    def predict(self, theta, **kw):
        out = super().predict(theta, **kw)
        rng = np.random.default_rng(20261128)
        for name, (base, k) in self.K.items():
            out[name] = k * out[base] * (1.0 + self.noise * rng.uniform(-1.0, 1.0, out[base].shape))
        for order in ("second", "third"):
            out[f"{order}_held"], out[f"{order}_clipped"] = out["held"].copy(), out["clipped"].copy()
        return out


class FakeXi:
    """Stands in for xi_hh_nbar_pt: point values of xi of the threshold pairs."""

    gravity, redshift, theta_keys = "LCDM", Z, ("Omega_m", "h", "n_s", "S_8")

    def __init__(self, pop):
        self.pop, self.lg_nbar, self.calls = pop, LEVELS.copy(), []

    def predict(self, theta, *, r=None, lg_nbar=None, tables="emulated", threads=1, seed_debias=None):
        self.calls.append({"r": r, "lg_nbar": lg_nbar})
        x = self.lg_nbar.copy() if lg_nbar is None else np.asarray(lg_nbar, float)
        m = self.pop.mass_of_lgn(x)
        b = self.pop.cum("b", m) / self.pop.cum("n", m)
        cube = b[:, None, None] * b[None, :, None] * self.pop.xi_m(r)[None, None, :]
        return {"r": np.asarray(r, float), "r_edges": None, "kind": "point values", "lg_nbar": x, "xi_hh": cube,
                "validity": {"versions": {"bias": "synthetic"}}}


class FakeHMF:
    def __init__(self, pop):
        self.pop, self.calls = pop, []

    def predict_mass(self, theta, log10M, **kw):
        self.calls.append(dict(kw))
        return self.pop.n(np.asarray(log10M, float))


@pytest.fixture(scope="module")
def pop():
    return Synthetic()


def _convert(pop, moment, clip_shell=None, inside=None, noise=0.0, **kw):
    if moment in VB.THIRD_MOMENTS or moment in VB.FOURTH_MOMENTS:       # one call serves every moment the label is built from
        fake = FakeHigh(pop, noise, inside)
        vel = {m: fake for m in VB.needs(moment)}
    elif moment in VB.SECOND_MOMENTS:                                   # one second-moment call serves m10 and m20 (or m02)
        fake = FakeVel(pop, "second", clip_shell, inside)
        vel = {m: fake for m in VB.NEEDS[moment]}
    else:
        vel = {m: FakeVel(pop, m, clip_shell, inside) for m in VB.NEEDS[moment]}
    xi, hmf = FakeXi(pop), FakeHMF(pop)
    return VB.convert(vel, xi, hmf, THETA, moment=moment, **kw), vel, xi, hmf


# ------------------------------------------------------------------ the numerics: pair-weighted sums add
def _pair_sums(pos, vel, box, in1, in2):
    """Counts and sums of v_r, v_r^2, v_t^2 over the ordered pairs (i in sample 1, j in sample 2, i != j), in the shells
    ``PT_EDGES``: counted pair by pair. v_t: the component along e_theta of the pair's direction."""
    d = pos[:, None, :] - pos[None, :, :]
    d -= box * np.round(d / box)
    dv = vel[:, None, :] - vel[None, :, :]
    r = np.sqrt(np.sum(d * d, axis=-1))
    use = in1[:, None] & in2[None, :] & (r > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        vr = np.sum(dv * d, axis=-1) / r
        rxy = np.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2)
        ct, st, cp, sp = d[..., 2] / r, rxy / r, d[..., 0] / rxy, d[..., 1] / rxy
        vt = dv[..., 0] * ct * cp + dv[..., 1] * ct * sp - dv[..., 2] * st
    k = np.searchsorted(PT_EDGES, r, side="right") - 1
    n, s1, s2r, s2t = (np.zeros(PT_EDGES.size - 1, dtype=t) for t in (np.int64, float, float, float))
    for b in range(PT_EDGES.size - 1):
        sel = use & (k == b)
        n[b], s1[b], s2r[b], s2t[b] = sel.sum(), vr[sel].sum(), (vr[sel] ** 2).sum(), (vt[sel] ** 2).sum()
    return n, s1, s2r, s2t


PT_EDGES = np.array([1.0, 4.0, 9.0, 16.0, 24.0])


def test_pair_weighted_sums_add_exactly_on_a_point_set():
    """A point set with masses, positions and velocities, counted pair by pair: the mixed difference of the sums of the
    threshold pairs IS the sum of the bin pairs (integers for the counts, round-off for the velocity sums), and so are the
    moments. Velocities correlate with mass and position, so no symmetry hides an error."""
    rng = np.random.default_rng(20261120)
    npt, box = 420, 50.0
    pos = rng.uniform(0.0, box, (npt, 3))
    lgm = 12.8 + rng.exponential(0.45, npt)
    vel = 300.0 * rng.standard_normal((npt, 3)) * (1.0 + 0.4 * (lgm[:, None] - 12.8)) - 4.0 * (pos - box / 2) * (lgm[:, None] - 12.0)
    edges = np.array([12.8, 12.95, 13.2, 13.25, 13.9, 14.6])
    above = [lgm >= e for e in edges]
    ne = edges.size
    T = [np.zeros((ne, ne, PT_EDGES.size - 1), dtype=t) for t in (np.int64, float, float, float)]
    for i in range(ne):
        for j in range(ne):
            for arr, val in zip(T, _pair_sums(pos, vel, box, above[i], above[j])):
                arr[i, j] = val
    n_bin, s1_bin, s2r_bin, s2t_bin = (VB.mixed_difference_sums(t) for t in T)
    assert n_bin.dtype == np.int64
    bins = [(lgm >= lo) & (lgm < hi) for lo, hi in zip(edges[:-1], edges[1:])]
    tol = [1e-11 * np.abs(t).max() for t in T]
    for i in range(ne - 1):
        for j in range(ne - 1):
            n, s1, s2r, s2t = _pair_sums(pos, vel, box, bins[i], bins[j])
            assert np.array_equal(n_bin[i, j], n)                                          # to the integer
            assert np.allclose(s1_bin[i, j], s1, rtol=0, atol=tol[1]) and np.allclose(s2r_bin[i, j], s2r, rtol=0, atol=tol[2])
            assert np.allclose(s2t_bin[i, j], s2t, rtol=0, atol=tol[3])
            got = VB.moments_from_sums(n_bin[i, j], s1_bin[i, j], s2r_bin[i, j], s2t_bin[i, j])
            ok = n > 0
            ref = VB.moments_from_sums(n, s1, s2r, s2t)
            for key in VB.MOMENTS:
                assert np.allclose(got[key][ok], ref[key][ok], rtol=1e-9, atol=1e-6) and np.all(np.isnan(got[key][~ok]))
    assert n_bin.sum() > 3000 and (n_bin[0, 0] > 0).all()                                 # the test is not empty


def test_mixed_difference_with_exact_corners_is_exact(pop):
    edges = np.array([12.8, 12.93, 13.4, 13.41, 14.2, 14.9])
    th = pop.thresholds(edges)
    mom, q_bin, n_bin = VB.bins_from_corners(th, pop.n(edges))
    exact, n_exact = pop.exact_bins(edges)
    assert np.allclose(n_bin, n_exact, rtol=1e-13) and np.allclose(q_bin, exact["q"], rtol=1e-9)
    for key in VB.MOMENTS:
        assert np.allclose(mom[key], exact[key], rtol=1e-8), key                          # round-off of the differencing
        assert np.array_equal(mom[key], np.swapaxes(mom[key], 0, 1))
    assert np.max(np.abs(mom["m10"] / exact["m10"] - 1)) < 1e-9 and np.max(np.abs(mom["c02"] / exact["c02"] - 1)) < 1e-9
    only = VB.bins_from_corners({k: th[k] for k in ("q", "s2t")}, pop.n(edges))[0]
    assert set(only) == {"c02"} and np.array_equal(only["c02"], mom["c02"])
    with pytest.raises(ValueError, match="c20 needs the sum of v_r"):
        VB.moments_from_sums(q_bin, s2r=q_bin)
    with pytest.raises(ValueError, match="not \\[n_edge, n_edge"):
        VB.mixed_difference_sums(np.zeros((3, 4, 2)))
    assert np.all(np.isnan(VB.moments_from_sums(np.array([0.0, -1.0]), s1=np.array([1.0, 1.0]))["m10"]))


def test_shell_quadrature_is_the_r2_weighted_average(pop):
    r, w = VB.shell_quadrature(R_EDGES)
    assert r.shape == w.shape == (37, VB.QUAD_POINTS) and np.allclose(w.sum(axis=1), 1.0, rtol=1e-14)
    assert np.all(r > R_EDGES[:-1, None]) and np.all(r < R_EDGES[1:, None])
    avg = VB.shell_average(pop.xi_m(r.ravel()), w)
    assert np.allclose(avg, pop.xi_m_shell, rtol=1e-12)                                    # a power law over each shell
    lo, hi = R_EDGES[:-1], R_EDGES[1:]
    assert np.allclose(VB.shell_average(r.ravel(), w), 0.75 * (hi ** 4 - lo ** 4) / (hi ** 3 - lo ** 3), rtol=1e-13)
    assert VB.shell_average(np.ones((3, 2, r.size)), w).shape == (3, 2, 37)
    with pytest.raises(ValueError, match="strictly increasing"):
        VB.shell_quadrature([1.0, 1.0, 2.0])
    with pytest.raises(ValueError, match="point values"):
        VB.shell_average(np.ones(10), w)


def test_interpolation_is_exact_at_the_nodes_and_symmetric(pop):
    th = pop.thresholds_of_lgn(LEVELS)
    i, j = np.meshgrid(np.arange(28), np.arange(28), indexing="ij")
    at = VB.interp_linear(th["m10"], LEVELS, LEVELS[i.ravel()], LEVELS[j.ravel()])
    assert np.array_equal(at.reshape(28, 28, 37), th["m10"])                              # bit for bit
    for variable in VB.INTERPOLATION_VARIABLES:                                            # every variable agrees at the nodes
        c = VB.corner_values(th["q"], {k: th[k] for k in VB.MOMENTS}, LEVELS, LEVELS[i.ravel()], LEVELS[j.ravel()], variable)
        assert np.array_equal(c["q"].reshape(28, 28, 37), th["q"])
        for key in ("s1", "s2r", "s2t"):
            assert np.allclose(c[key].reshape(28, 28, 37), th[key], rtol=1e-13), (variable, key)
    x1, x2 = np.array([-3.01, -4.2, -5.5, -3.33]), np.array([-4.77, -4.2, -2.95, -3.33])
    a, b = VB.interp_linear(th["c20"], LEVELS, x1, x2), VB.interp_linear(th["c20"], LEVELS, x2, x1)
    assert np.allclose(a, b, rtol=1e-13) and np.all((a >= th["c20"].min()) & (a <= th["c20"].max()))
    mid = VB.interp_linear(th["m10"], LEVELS, [0.5 * (LEVELS[3] + LEVELS[4])], [LEVELS[10]])[0]
    assert np.allclose(mid, 0.5 * (th["m10"][3, 10] + th["m10"][4, 10]), rtol=1e-12)
    for bad in (np.array([LEVELS[0] + 0.01]), np.array([LEVELS[-1] - 0.01])):
        with pytest.raises(ValueError, match="outside the nodes"):
            VB.interp_linear(th["m10"], LEVELS, bad, bad)
    with pytest.raises(ValueError, match="strictly decreasing"):
        VB.interp_linear(th["m10"], LEVELS[::-1], x1, x2)
    with pytest.raises(ValueError, match="interpolation variable"):
        VB.corner_values(th["q"], {"m10": th["m10"]}, LEVELS, x1, x2, "other")
    with pytest.raises(ValueError, match="c20 needs m10"):
        VB.corner_values(th["q"], {"c20": th["c20"]}, LEVELS, x1, x2)
    cube = np.full((3, 3, 2), 2.0)
    nodes = np.array([-3.0, -3.1, -3.2])
    cube[0, 1] = cube[1, 0] = np.nan
    assert np.all(np.isnan(VB.interp_linear(cube, nodes, [-3.05], [-3.1])))
    assert np.all(np.isfinite(VB.interp_linear(cube, nodes, [-3.2], [-3.1])))             # an exact node next to the missing pair


def interpolation_errors(pop, edges=None):
    """Largest |converted / exact - 1| per interpolation variable and moment through the 28 levels (shells at r >= 2.12)."""
    edges = VB.DEFAULT_EDGES if edges is None else edges
    th = pop.thresholds_of_lgn(LEVELS)
    x = np.log10(pop.n(edges))
    g1, g2 = np.meshgrid(x, x, indexing="ij")
    exact, _ = pop.exact_bins(edges)
    big = R >= VB.R_SMALL
    out = {}
    for variable in VB.INTERPOLATION_VARIABLES:
        c = {k: v.reshape(edges.size, edges.size, R.size) for k, v in
             VB.corner_values(th["q"], {k: th[k] for k in VB.MOMENTS}, LEVELS, g1.ravel(), g2.ravel(), variable).items()}
        mom = VB.bins_from_corners(c, pop.n(edges))[0]
        out[variable] = {k: {"max": float(np.max(np.abs(mom[k] / exact[k] - 1.0)[:, :, big])),
                             "median": float(np.median(np.abs(mom[k] / exact[k] - 1.0)[:, :, big]))} for k in VB.MOMENTS}
    return out


def test_interpolation_variable_is_the_one_the_rule_picks(pop):
    err = interpolation_errors(pop)
    score = {v: max(err[v][k]["max"] for k in VB.MOMENTS) for v in VB.INTERPOLATION_VARIABLES}
    best = min(score, key=score.get)
    pick = "moment" if score["moment"] <= 1.2 * score[best] else best
    print("\ninterpolation error through the 28 levels, default bins, r >= 2.12 Mpc/h (largest, median):")
    for v in VB.INTERPOLATION_VARIABLES:
        print(f"  {v:9s} " + "  ".join(f"{k} {err[v][k]['max']:.2e} {err[v][k]['median']:.2e}" for k in VB.MOMENTS) + f"   score {score[v]:.2e}")
    assert VB.INTERPOLATION_VARIABLE == pick, (score, pick)
    assert score[pick] < 5e-3                                                              # a smooth surface: small


# ------------------------------------------------------------------ status codes
def test_status_codes():
    ext = np.array([False, False, False, True, True])
    r = np.array([1.0, 3.0, 5.0, 60.0])
    s = VB.cell_status(ext, r)
    assert s.shape == (4, 4, 4)
    assert s[0, 1].tolist() == [3, 0, 0, 0]                                               # trained corners: only r < 2.12 is marked
    assert s[0, 2].tolist() == [2, 1, 1, 1] and s[3, 3].tolist() == [2, 1, 1, 1]          # an extrapolated corner: held below 2.12
    flag = np.zeros((5, 5, 4), bool)
    flag[4, 4, 1] = True                                                                   # two new members held at 3 Mpc/h
    flag[1, 3, 3] = flag[3, 1, 3] = True                                                   # a clipped cell of (trained, new)
    s = VB.cell_status(ext, r, flag)
    assert s[3, 3].tolist() == [2, 2, 1, 1] and s[2, 3].tolist() == [2, 1, 1, 1]          # only the bin pair with the corner (4, 4)
    assert s[0, 3].tolist() == [2, 1, 1, 2] and s[1, 3].tolist() == [2, 1, 1, 2]          # the bin pairs with the corner (1, 3)
    assert s[2, 2].tolist() == [2, 1, 1, 1]                                               # corners (2, 2), (2, 3), (3, 3): not flagged
    assert s[1, 2].tolist() == [2, 1, 1, 2] and s[2, 1].tolist() == [2, 1, 1, 2] and s[0, 2].tolist() == [2, 1, 1, 2]
    assert s[0, 0].tolist() == [3, 0, 0, 0] and s[0, 1].tolist() == [3, 0, 0, 0]          # flags never touch a trained cell
    assert np.array_equal(s, np.swapaxes(s, 0, 1))
    with pytest.raises(ValueError, match="corner flags"):
        VB.cell_status(ext, r, flag[:4])
    s2 = VB.cell_status(ext, r, flag, hold_small_r=False)               # c20, c02 since 2026-11-27: only the flags make status 2
    assert s2[2, 2].tolist() == [1, 1, 1, 1] and s2[3, 3].tolist() == [1, 2, 1, 1] and s2[0, 0].tolist() == [3, 0, 0, 0]
    assert np.array_equal(s2[s != 2], s[s != 2])


# ------------------------------------------------------------------ the composition, on the synthetic population
@pytest.mark.parametrize("moment", VB.MOMENTS)
def test_default_bins_reproduce_the_known_bin_moments(pop, moment):
    out, vel, xi, hmf = _convert(pop, moment, allow_unvalidated=True)
    assert np.array_equal(out["bin_edges"], VB.DEFAULT_EDGES) and out["bin_edges"][0] == 12.8 and out["bin_edges"][-1] == 14.1
    exact, n_exact = pop.exact_bins(VB.DEFAULT_EDGES)
    val = out[moment]
    assert out["moment"] == moment and val.shape == (13, 13, 37) and np.array_equal(val, np.swapaxes(val, 0, 1))
    # the only approximations: the interpolation between levels and the quadrature of 1 + xi over the shells
    assert np.max(np.abs(val / exact[moment] - 1.0)) < 3e-3
    assert np.allclose(out["N_bin"], n_exact[:, None, None] * n_exact[None, :, None] * exact["q"], rtol=2e-3)
    assert np.allclose(out["xi_shell"], exact["q"] - 1.0, rtol=3e-3, atol=1e-6)
    assert np.allclose(out["n_bin"], n_exact, rtol=1e-12) and np.allclose(out["enlargement"], pop.n(VB.DEFAULT_EDGES[:-1]) / n_exact, rtol=1e-12)
    assert not out["edge_extrapolated"].any() and not out["weight_nonpositive"].any()
    assert np.array_equal(out["r"], R) and np.array_equal(out["r_edges"], R_EDGES) and out["units"] == VB.UNITS[moment]
    assert set(vel) == set(VB.NEEDS[moment]) and all(c == {"lg_nbar": None, "tables": "emulated"} for v in vel.values() for c in v.calls)
    assert sum(len(v.calls) for v in {id(v): v for v in vel.values()}.values()) == len(VB.NEEDS[moment])
    assert len(xi.calls) == 1 and xi.calls[0]["lg_nbar"] is None and xi.calls[0]["r"].size == 37 * VB.QUAD_POINTS
    assert hmf.calls == [{}]                                                              # trained levels only, no continuation
    v = out["validity"]
    assert v["n_edges_extrapolated"] == 0 and v["mass_function_continuation_used"] is False and v["n_cells_guard_flagged"] == 0
    assert v["inputs"]["velocity"] == [f"vel_nbar_pt_{m}" for m in VB.NEEDS[moment]] and v["inputs"]["pair_weights"] == "xi_hh_nbar_pt"
    assert out["route"] == "pt_threshold_velocity_massbin" and out["gravity"] == "LCDM" and out["redshift"] == Z
    if moment == "c20":                                                                   # c20 returns the m10 it was built with
        assert np.max(np.abs(out["m10"] / exact["m10"] - 1.0)) < 3e-3
        assert out["c20_caution"].shape == val.shape and not out["c20_caution"].any()  # the synthetic c20 is far above m10^2
    else:
        assert not ({"m10", "c20", "c02"} - {moment}) & set(out)
    if moment in VB.ZERO_PAIRS_INSIDE:                                                     # m20, m02 interpolated themselves
        assert v["interpolant"]["velocity"] == VB.INTERPOLANT["moment"]


def test_unvalidated_cells_are_nan_by_default(pop):
    """m10: status 3 (r < 2.12 Mpc/h) is NaN by default; c20 and c02 (since 2026-11-27): served, marked by their status."""
    out, _, _, _ = _convert(pop, "m10")
    small = R < 2.12
    assert small.sum() == 5
    assert np.all(out["status"][:, :, small] == VB.STATUS_SMALL_R) and np.all(out["status"][:, :, ~small] == VB.STATUS_TRAINED)
    assert np.all(np.isnan(out["m10"][:, :, small])) and np.all(np.isfinite(out["m10"][:, :, ~small]))
    full, _, _, _ = _convert(pop, "m10", allow_unvalidated=True)
    assert np.all(np.isfinite(full["m10"])) and np.array_equal(full["m10"][:, :, ~small], out["m10"][:, :, ~small])
    assert np.all(np.isfinite(out["N_bin"])) and np.array_equal(out["N_bin"], full["N_bin"])        # the weights are never hidden
    assert "NaN" in out["validity"]["unvalidated_cells"] and full["validity"]["unvalidated_cells"] == "returned"
    for moment in VB.SECOND_MOMENTS:
        sec, _, _, _ = _convert(pop, moment)
        assert np.all(sec["status"][:, :, small] == VB.STATUS_SMALL_R) and np.all(np.isfinite(sec[moment]))
        assert "status 3 served" in sec["validity"]["unvalidated_cells"]
        if moment == "c20":
            assert np.all(np.isfinite(sec["m10"]))


def test_zero_pairs_inside_the_minimum_separation(pop):
    """c20 and c02, and since the same day m10 (2026-11-27): a threshold pair inside its minimum separation counts as zero pairs;
    with edges on levels the result is the four-corner difference of the sums with those corners set to zero (the rule of
    ptbackbone's scripts/vel_msum_mdif_massbin_test.py), the pair weights N_bin are those of the zeroed corners (0 where all four
    are inside), a bin with all four corners inside has no value, and a corner between levels is zero wherever a level pair
    carrying weight in it is inside. m10 keeps its own status rules (status 3 hidden by default)."""
    rmin = lambda lgn: 0.6 + 0.9 * (-lgn - 2.9)                           # noqa: E731  (the sparser sample's r_min, Mpc/h)
    inside = lambda lgn, lower: lower < rmin(lgn)                         # noqa: E731
    pick = np.array([2, 6, 11, 18, 25])
    edges = pop.mass_of_lgn(LEVELS[pick])                                  # edges on levels: no interpolation of the moments
    th = pop.thresholds_of_lgn(LEVELS[pick])
    ins = inside(np.minimum(LEVELS[pick][:, None], LEVELS[pick][None, :])[:, :, None], R_EDGES[None, None, :-1])
    assert VB.ZERO_PAIRS_INSIDE == ("m10", "c20", "c02") and VB.SECOND_MOMENTS == ("c20", "c02")
    keys = {"m10": ("q", "s1"), "c20": ("q", "s1", "s2r"), "c02": ("q", "s2t")}
    for moment in VB.ZERO_PAIRS_INSIDE:
        out, _, _, _ = _convert(pop, moment, inside=inside, edges=edges, allow_unvalidated=True)
        corner = {"q": np.where(ins, 0.0, th["q"]), "s1": np.where(ins, 0.0, th["m10"]), "s2r": np.where(ins, 0.0, th["m20"]),
                  "s2t": np.where(ins, 0.0, th["m02"])}
        ref, q_bin, n_bin = VB.bins_from_corners({k: corner[k] for k in keys[moment]}, pop.n(edges))
        has = np.isfinite(ref[moment])
        assert np.allclose(out[moment][has], ref[moment][has], rtol=1e-8) and np.all(np.isnan(out[moment][~has]))
        # the pair weights are those of the zeroed corners: 0 where all four corners are inside
        assert np.allclose(out["N_bin"], n_bin[:, None, None] * n_bin[None, :, None] * q_bin, rtol=1e-8, atol=0)
        all4 = ins[:-1, :-1] & ins[1:, :-1] & ins[:-1, 1:] & ins[1:, 1:]
        any4 = ins[:-1, :-1] | ins[1:, :-1] | ins[:-1, 1:] | ins[1:, 1:]
        assert np.array_equal(out["inside_r_min"], all4) and np.array_equal(out["zero_pair_corner"], any4 & ~all4)
        assert np.all(np.isnan(out[moment][all4])) and np.all(np.isfinite(out[moment][any4 & ~all4]))
        assert out["zero_pair_corner"].any() and out["validity"]["n_cells_zero_pair_corner"] == int((any4 & ~all4).sum())
        # the curve of a bin runs down to the minimum separation of its two lower cuts, below that of its upper cuts
        lower_b = R_EDGES[:-1]
        k = np.flatnonzero(~all4[0, 0])[0]
        assert lower_b[k] >= rmin(LEVELS[pick][0]) and (k == 0 or lower_b[k - 1] < rmin(LEVELS[pick][0]))
        assert np.isfinite(out[moment][0, 0, k]) and ins[1, 1, k]                          # the upper cut's pairs are inside there
        assert np.all(out["N_bin"][all4] == 0.0) and np.all(out["weight_nonpositive"][all4])
        if moment == "m10":                                                                # m10 keeps status 3 hidden by default
            hid = _convert(pop, moment, inside=inside, edges=edges)[0]
            small = R < VB.R_SMALL
            assert np.all(np.isnan(hid["m10"][:, :, small])) and np.array_equal(hid["m10"][:, :, ~small], out["m10"][:, :, ~small], equal_nan=True)
            assert np.array_equal(hid["N_bin"], out["N_bin"])
    # between levels: a corner is zero wherever a level pair that carries weight in it is inside
    mid = pop.mass_of_lgn(np.array([0.5 * (LEVELS[2] + LEVELS[3]), 0.5 * (LEVELS[10] + LEVELS[11])]))
    out, _, _, _ = _convert(pop, "c02", inside=inside, edges=mid)
    x = np.log10(pop.n(mid))
    corner_in = (R_EDGES[:-1] < rmin(LEVELS[11]))                          # the sparser bracketing level of the upper edge
    assert np.array_equal(out["inside_r_min"][0, 0], corner_in & (R_EDGES[:-1] < rmin(LEVELS[3])))
    assert x[0] > LEVELS[3] and x[1] > LEVELS[11]
    # m10 with the rule equals the m10 inside the c20 conversion for the same edges, wherever both have a value
    m10 = _convert(pop, "m10", inside=inside, edges=edges, allow_unvalidated=True)[0]
    c20 = _convert(pop, "c20", inside=inside, edges=edges, allow_unvalidated=True)[0]
    both = np.isfinite(m10["m10"]) & np.isfinite(c20["m10"])
    assert both.any() and np.allclose(m10["m10"][both], c20["m10"][both], rtol=1e-12, atol=0)
    assert np.array_equal(m10["inside_r_min"], c20["inside_r_min"]) and np.array_equal(m10["zero_pair_corner"], c20["zero_pair_corner"])


# ------------------------------------------------------------------ the third and fourth moments: sign marks, status by label
#: the quantities each label returns that carry a sign mark
MARKED = {"m30": ("m30",), "m12": ("m12",), "c30": ("m30",), "c12": ("m12",), "m40": ("m40",), "m22": ("m22",), "m04": ("m04",),
          "c40": ("m30", "m40", "c40"), "c22": ("m12", "m22", "c22"), "c04": ("m04",)}
SUMS = {"m10": "s1", "m20": "s2r", "m02": "s2t", "m30": "s3r", "m12": "s3t", "m40": "s4r", "m22": "s4m", "m04": "s4t"}


def _wrong_sign(name, v):
    with np.errstate(invalid="ignore"):
        return np.isfinite(v) & (~(v < 0.0) if name in ("m30", "m12") else ~(v > 0.0))


def test_sign_marks_of_the_third_and_fourth_moments(pop):
    """Review of 2026-11-28: the mass-bin labels served values with an impossible sign without a mark. Every label that returns
    c40, c22, m40, m22, m04, m30 or m12 returns the mark of that quantity, True exactly where the value is finite and has the
    wrong sign, with its count in validity; the VALUES are those of the four-corner difference, neither clipped nor blanked."""
    assert set(VB.SIGN_MARKS) == {"c40", "c22", "m40", "m22", "m04", "m30", "m12"} and set(MARKED) == set(VB.THIRD_MOMENTS + VB.FOURTH_MOMENTS)
    pick = np.arange(10, 15)                                               # edges on neighbouring levels: narrow bins, no interpolation
    edges = pop.mass_of_lgn(LEVELS[pick])
    q = pop.thresholds_of_lgn(LEVELS[pick])["q"]
    seen = set()
    for noise in (0.0, 0.6):
        thr = FakeHigh(pop, noise).predict(THETA)
        cube = {k: VB._pair_cube(thr[k], thr["pair_i"], thr["pair_j"], LEVELS.size, np.nan)[np.ix_(pick, pick)] for k in SUMS}
        for moment in VB.THIRD_MOMENTS + VB.FOURTH_MOMENTS:
            out, _, _, _ = _convert(pop, moment, noise=noise, edges=edges)
            marks = {k for k in out if k.endswith(("_not_positive", "_not_negative"))}
            assert marks == {VB.SIGN_MARKS[k][0] for k in MARKED[moment]}, moment
            ref, _, _ = VB.bins_from_corners({"q": q, **{SUMS[k]: cube[k] for k in VB.needs(moment)}}, pop.n(edges))
            for k in MARKED[moment] + (moment,):                           # the values are those of the plain four-corner difference
                assert np.all(np.isfinite(out[k])) and np.allclose(out[k], ref[k], rtol=1e-7, atol=1e-7 * np.max(np.abs(ref[k]))), (moment, k)
            for k in MARKED[moment]:
                mark = VB.SIGN_MARKS[k][0]
                assert out[mark].dtype == bool and out[mark].shape == out[k].shape == (4, 4, R.size)
                assert np.array_equal(out[mark], _wrong_sign(k, out[k])), (moment, k)
                assert out["validity"][f"n_cells_{mark}"] == int(out[mark].sum())
                if k[0] == "m" and noise == 0.0:                           # the moments about zero: right in every cell without errors
                    assert not out[mark].any(), (moment, k)
                if out[mark].any():
                    seen.add(mark)
            assert "NOT clipped" in out["validity"]["sign_marks"] and out["validity"]["sign_marks"] == VB.SIGN_MARKS_NOTE
            if moment == "c04":
                assert np.array_equal(out["c04"], out["m04"])
    # with errors of the threshold moments the narrow bins do come out with the wrong sign, and every such cell is marked
    assert {"m40_not_positive", "m22_not_positive", "m04_not_positive", "m30_not_negative", "m12_not_negative", "c40_not_positive"} <= seen
    # the three labels of 2026-11-27 are as they were: no sign mark, no note
    for moment in VB.MOMENTS:
        out, _, _, _ = _convert(pop, moment, edges=edges)
        assert not [k for k in out if k.endswith(("_not_positive", "_not_negative"))] and "sign_marks" not in out["validity"]
        assert not [k for k in out["validity"] if k.endswith(("_not_positive", "_not_negative"))]


def test_sign_marks_skip_the_hidden_cells(pop):
    """a cell that is NaN by default (status 2) carries no mark; with allow_unvalidated=True its value and its mark are returned"""
    edges = pop.mass_of_lgn(np.array([LEVELS[20], LEVELS[21], -5.70, -5.80]))
    shown, _, _, _ = _convert(pop, "m40", noise=0.9, edges=edges, allow_unvalidated=True)
    hidden, _, _, _ = _convert(pop, "m40", noise=0.9, edges=edges)
    hid = shown["status"] == VB.STATUS_EXTRAPOLATED_GUARDED
    assert hid.any() and np.all(np.isnan(hidden["m40"][hid])) and not hidden["m40_not_positive"][hid].any()
    assert np.array_equal(shown["m40_not_positive"], _wrong_sign("m40", shown["m40"]))
    assert np.array_equal(hidden["m40_not_positive"], shown["m40_not_positive"] & ~hid)
    assert np.array_equal(hidden["m40"][~hid], shown["m40"][~hid], equal_nan=True)


def test_status_depends_on_the_label(pop):
    """Review of 2026-11-28, (c)3, documented and not changed: a label takes the guard marks of every threshold moment it is built
    from. With an edge beyond the trained range vel_massbin_c40 (m10, m20, m30, m40) has more cells of status 2 than
    vel_massbin_m40 (m40 alone), so by default its m40 has more empty cells; with allow_unvalidated=True the two m40 are equal."""
    edges = pop.mass_of_lgn(np.array([LEVELS[20], LEVELS[23], -5.70, -5.85]))
    m4, _, _, _ = _convert(pop, "m40", edges=edges)
    c4, _, _, _ = _convert(pop, "c40", edges=edges)
    s_m, s_c = m4["status"] == VB.STATUS_EXTRAPOLATED_GUARDED, c4["status"] == VB.STATUS_EXTRAPOLATED_GUARDED
    assert s_m.any() and np.all(s_c[s_m]) and s_c.sum() > s_m.sum()        # the stand-in's m10 is held where its m40 is not
    assert np.all(np.isnan(c4["m40"][s_c])) and np.all(np.isfinite(m4["m40"][s_c & ~s_m]))
    assert np.array_equal(c4["m40"][~s_c], m4["m40"][~s_c], equal_nan=True)
    assert c4["validity"]["n_cells_guard_flagged"] == int(s_c.sum()) > m4["validity"]["n_cells_guard_flagged"] == int(s_m.sum())
    full_m, full_c = (_convert(pop, m, edges=edges, allow_unvalidated=True)[0] for m in ("m40", "c40"))
    assert np.array_equal(full_m["m40"], full_c["m40"], equal_nan=True) and np.all(np.isfinite(full_c["m40"]))
    # the same for the third order: vel_massbin_c30 (m10, m20, m30) against vel_massbin_m30
    m3, c3 = (_convert(pop, m, edges=edges)[0] for m in ("m30", "c30"))
    assert (c3["status"] == 2).sum() > (m3["status"] == 2).sum() and np.array_equal(c3["status"], c4["status"])


@pytest.mark.parametrize("moment", VB.MOMENTS)
def test_massive_edges_trigger_the_mass_extrapolation(pop, moment):
    # edges at chosen densities: three inside the trained levels, three in the range of the velocity extrapolation
    edges = pop.mass_of_lgn(np.array([-4.6, -4.8, -5.4, -5.7, -5.9, -6.02]))
    out, vel, xi, hmf = _convert(pop, moment, clip_shell=20, edges=edges, allow_unvalidated=True)
    ext = out["edge_extrapolated"]
    assert ext.tolist() == [False, False, False, True, True, True]
    for v in list(vel.values()) + [xi]:
        asked = np.asarray(v.calls[0]["lg_nbar"])
        assert np.array_equal(asked[:28], LEVELS) and np.allclose(asked[28:], out["density_edge_coordinates"][ext], atol=1e-12)
        assert np.all(np.diff(asked) < 0)                                                  # densest first, the new samples as exact nodes
    exact, _ = pop.exact_bins(edges)
    assert np.max(np.abs(out[moment] / exact[moment] - 1.0)) < 2e-2                        # the stand-in has no extrapolation error
    s = out["status"]
    small = R < 2.12
    assert np.all(s[0, 0, ~small] == 0) and np.all(s[0, 0, small] == 3)                    # a bin of trained edges
    if moment == "c02":                                                                    # second moments: only two new members held below 2.12
        assert np.all(s[3:, 3:][:, :, small] == 2) and np.all(s[0, 2][small] == 1) and np.all(s[2, 2][small] == 2)
    else:                                                                                  # m10, and c20 through its m10: held below 2.12
        assert np.all(s[:, 2:][:, :, small] == 2) and np.all(s[2:][:, :, small] == 2)
    mid = (R >= 2.12) & (R < 5.04)
    for i in (2, 3, 4):                                                                    # autos of bins with a new upper edge: not held
        assert np.all(s[i, i, mid] == 1)                                                   # above 2.12 Mpc/h (since 2026-11-27 for c20, c02)
    assert np.all(s[3, 4, mid] == 1) and np.all(s[0, 1, mid] == 0)
    assert np.all(s[0, 3, mid] == 1) and np.all(s[1, 2, mid] == 1)                         # one new member per corner: not held there
    # the clipped shell: the stand-in clips the pairs of one trained and one new sample, so bin pairs whose corners are all
    # pairs of two new samples are not flagged there
    assert np.all(s[0, 2:, 20] == 2) and np.all(s[2, 2:, 20] == 2) and np.all(s[3:, 3:, 20] == 1) and np.all(s[0, :2, 20] == 0)
    far = (R >= 5.04) & (np.arange(R.size) != 20)
    assert np.all(s[2:][:, :, far] == 1) and np.all(s[:, 2:][:, :, far] == 1) and np.all(s[:2, :2][:, :, far] == 0)
    masked, _, _, _ = _convert(pop, moment, clip_shell=20, edges=edges)
    hidden = (s == 2) | ((s == 3) & (moment == "m10"))
    assert np.all(np.isnan(masked[moment][hidden])) and np.all(np.isfinite(masked[moment][~hidden]))
    assert out["validity"]["n_edges_extrapolated"] == 3 and out["validity"]["n_cells_guard_flagged"] == int((s == 2).sum())
    assert hmf.calls == [{}]


def test_refusals(pop):
    with pytest.raises(ValueError, match="denser than the densest trained level"):
        _convert(pop, "m10", edges=np.array([12.0, 13.0]))
    for bad in (np.array([13.0]), np.array([13.2, 13.0]), np.array([13.0, 13.0]), np.array([13.0, np.nan])):
        with pytest.raises(ValueError, match="strictly ascending"):
            _convert(pop, "m10", edges=bad)
    sparse = float(pop.mass_of_lgn(-7.40))                                                 # beyond the velocity extrapolation's floor
    for moment in VB.MOMENTS:                                                              # -7.38 for every moment since 2026-11-27
        with pytest.raises(ValueError, match="sparser than the sparsest density the velocity emulators serve"):
            _convert(pop, moment, edges=np.array([14.0, sparse]))
    deep = _convert(pop, "c02", edges=np.array([14.0, float(pop.mass_of_lgn(-6.5)), float(pop.mass_of_lgn(-7.38))]))[0]
    assert deep["edge_beyond_validated"].tolist() == [False, True, True] and VB.STATUS_CHECKED in set(np.unique(deep["status"]))
    with pytest.raises(ValueError, match="moment must be one of"):
        VB.convert({}, FakeXi(pop), FakeHMF(pop), THETA, moment="c50")       # (until 2026-11-28 "c12", then "c40": both are served moments now)
    with pytest.raises(ValueError, match="needs the threshold emulators"):
        VB.convert({"c20": FakeVel(pop, "c20")}, FakeXi(pop), FakeHMF(pop), THETA, moment="c20")
    assert VB.NEEDS == {"m10": ("m10",), "c20": ("m10", "m20"), "c02": ("m02",)}
    for moment, cls in VB.PLUGIN_CLASSES.items():
        plugin = cls("LCDM", Z)
        assert plugin.name == f"vel_massbin_{moment}" == VB.LABELS[moment] and plugin.MOMENT == moment
        assert plugin.depends_on[0] == f"vel_nbar_pt_{moment}" and plugin.depends_on[-2:] == ("xi_hh_nbar_pt", "hmf")
        assert set(plugin.depends_on) == {VB.SOURCES[moment][m] for m in VB.NEEDS[moment]} | {"xi_hh_nbar_pt", "hmf"}
        assert VB.SOURCES["c20"] == {"m10": "vel_nbar_pt_c20", "m20": "vel_nbar_pt_c20"} and VB.SOURCES["m10"]["m10"] == "vel_nbar_pt_m10"
        with pytest.raises(NotImplementedError):
            plugin.derive({}, THETA, return_var=True)


def test_plugin_derive_is_convert(pop):
    deps = {"vel_nbar_pt_c20": FakeVel(pop, "second"), "xi_hh_nbar_pt": FakeXi(pop), "hmf": FakeHMF(pop)}
    got = VB.VelMassBinC20Property("LCDM", Z).derive(deps, THETA, edges=np.array([13.0, 13.3, 13.9]), tables="runtime")
    ref, _, _, _ = _convert(pop, "c20", edges=np.array([13.0, 13.3, 13.9]))
    assert np.array_equal(got["c20"], ref["c20"], equal_nan=True) and got["c20"].shape == (2, 2, 37)
    assert deps["vel_nbar_pt_c20"].calls == [{"lg_nbar": None, "tables": "runtime"}] * 2   # tables= is passed on (m10 and m20 of one label)


def test_one_cosmology_per_call(pop):
    one = VB.convert({"m10": FakeVel(pop, "m10")}, FakeXi(pop), FakeHMF(pop), [THETA], moment="m10", allow_unvalidated=True)
    assert np.array_equal(one["m10"], _convert(pop, "m10", allow_unvalidated=True)[0]["m10"])
    for bad in ([THETA, THETA], THETA[:2], [[0.3, 0.7], [0.96, 0.8]]):
        with pytest.raises(ValueError, match="ONE cosmology per call"):
            VB.convert({"m10": FakeVel(pop, "m10")}, FakeXi(pop), FakeHMF(pop), bad, moment="m10")


# ------------------------------------------------------------------ the real emulators at the LCDM fiducial
#: the shells of each label: m10 on the 59 grid59 shells since 2026-11-23, c20 and c02 since 2026-11-27
NR = {"m10": 59, "c20": 59, "c02": 59}


@pytest.fixture(scope="module")
def real():
    import os

    from haloemu.registry import Registry, artifact_dir
    reg = Registry()
    labels = ("vel_nbar_pt_m10", "vel_nbar_pt_msum_mdif", "vel_nbar_pt_c20", "vel_nbar_pt_c02", "xi_hh_nbar_pt", "hmf", "tabemu_pt")
    if any(reg.entry(lab, "LCDM", Z) is None for lab in labels):
        pytest.skip("the emulators are not released in this checkout")
    with np.load(os.path.join(artifact_dir("xi_hh_nbar_pt", "LCDM", Z), "source", "reference_LCDM.npz")) as a:
        theta = np.asarray(a["fid__theta"], float)
    return reg, theta


@pytest.mark.parametrize("moment", VB.MOMENTS)
def test_real_emulators_default_call(real, moment):
    reg, theta = real
    t0 = time.time()
    out = VB.predict_unregistered(reg, "LCDM", theta, moment=moment)
    first = time.time() - t0
    t0 = time.time()
    VB.predict_unregistered(reg, "LCDM", theta, moment=moment)
    print(f"\n{moment}: one call {first:.2f} s, repeated {time.time() - t0:.2f} s")
    val, s = out[moment], out["status"]
    nr = NR[moment]                                                              # m10 on the 59 grid59 shells since 2026-11-23, c20 and c02 on 37
    assert val.shape == (13, 13, nr) and out["r_edges"].shape == (nr + 1,) and s.shape == (13, 13, nr)
    assert int((out["r"] < 2.12).sum()) == {37: 5, 59: 13}[nr] and not out["edge_beyond_validated"].any()
    assert set(np.unique(s)) == {0, 3} and np.all(np.isfinite(val[s == 0]))
    if moment == "m10":
        assert np.all(np.isnan(val[s == 3]))
    else:                                                                        # served below 2.12 Mpc/h, down to the lower cuts' r_min
        assert np.all(np.isfinite(val[(s == 3) & ~out["inside_r_min"]])) and np.all(np.isnan(val[out["inside_r_min"]]))
        assert out["zero_pair_corner"].any() and np.isfinite(val[0, 0, 0] if not out["inside_r_min"][0, 0, 0] else 1.0)
    assert np.array_equal(val, np.swapaxes(val, 0, 1), equal_nan=True)
    assert np.all(np.diff(out["n_bin"]) < 0) and np.all(np.diff(out["density_edge_coordinates"]) < 0) and not out["edge_extrapolated"].any()
    assert not out["weight_nonpositive"][s == 0].any() and np.all(out["N_bin"][s == 0] > 0)
    mid = (out["r"] > 5.0) & (out["r"] < 50.0)
    if moment == "m10":
        assert np.all(val[:, :, mid] < 0.0) and np.all(val[:, :, mid] > -1500.0)          # infall, km/s
    else:
        assert np.all(val[:, :, mid] > 100.0 ** 2) and np.all(val[:, :, mid] < 1500.0 ** 2)
    v = out["validity"]
    if moment == "m10":
        assert v["inputs"]["versions"]["velocity"]["m10"]["velocity"] == "velthr-m10-v6-grid59"
    else:                                                                        # the second moments on 59 shells (2026-11-27)
        assert v["threshold_emulators"][f"vel_nbar_pt_{moment}"]["version"] == "velthr-msum-mdif-v3-grid59"
    assert "vel59-ratio-v1" in v["seed_treatment"]
    assert v["inputs"]["velocity"] == [VB.SOURCES[moment][m] for m in VB.NEEDS[moment]]
    if moment == "c20":                                                          # the bins' m10, from the m10 of the same call
        assert out["m10"].shape == (13, 13, 59) and out["c20_caution"].shape == (13, 13, 59)
    assert v["threshold_emulators"]["xi_hh_nbar_pt"]["version"] and v["accuracy"] == VB.ACCURACY_BY_MOMENT[moment]
    full = VB.predict_unregistered(reg, "LCDM", theta, moment=moment, allow_unvalidated=True)
    assert np.array_equal(full[moment][s == 0], val[s == 0])


@pytest.mark.parametrize("moment", VB.MOMENTS)
def test_real_emulators_edges_on_levels_need_no_interpolation(real, moment):
    """With edges at the masses of trained levels the corners are the emulators' own values: the recipe must equal the mixed
    difference of the emulators' cubes at those levels, with <1 + xi> averaged over the velocity shells."""
    reg, theta = real
    xi_art, hmf = reg.load("xi_hh_nbar_pt", "LCDM", Z), reg.load("hmf", "LCDM", Z)
    masses = np.linspace(12.5, 14.7, 22001)
    lgn = np.log10(np.asarray(hmf.predict_mass(theta, masses), float))
    pick = np.array([4, 7, 12, 20])                                              # four levels, densest first
    edges = np.interp(-xi_art.lg_nbar[pick], -lgn, masses)                       # their masses, ascending
    out = VB.predict_unregistered(reg, "LCDM", theta, moment=moment, edges=edges, allow_unvalidated=True)
    assert np.allclose(out["density_edge_coordinates"], xi_art.lg_nbar[pick], atol=2e-5)
    rq, wq = VB.shell_quadrature(out["r_edges"])
    q = 1.0 + VB.shell_average(reg.predict("xi_hh_nbar_pt", "LCDM", Z, theta, r=rq.ravel())["xi_hh"], wq)[np.ix_(pick, pick)]
    def cube_of(label, key):
        res = reg.predict(label, "LCDM", Z, theta)
        c = np.full((28, 28, res[key].shape[1]), np.nan)
        c[res["pair_i"], res["pair_j"]] = c[res["pair_j"], res["pair_i"]] = res[key]
        ins = np.zeros(c.shape, bool)
        ins[res["pair_i"], res["pair_j"]] = ins[res["pair_j"], res["pair_i"]] = res["inside_r_min"]
        return c[np.ix_(pick, pick)], ins[np.ix_(pick, pick)]
    cubes = {m: cube_of(VB.SOURCES[moment][m], m) for m in VB.NEEDS[moment]}
    ins = cubes[VB.NEEDS[moment][0]][1]
    zero = moment in VB.ZERO_PAIRS_INSIDE                                        # the independent four-corner sum of ptbackbone's test
    z = (lambda a: np.where(ins, 0.0, a)) if zero else (lambda a: a)              # noqa: E731
    corner = {"q": z(q)}
    if "m10" in cubes:
        corner["s1"] = z(cubes["m10"][0])
    if "m20" in cubes:
        corner["s2r"] = z(cubes["m20"][0])
    if "m02" in cubes:
        corner["s2t"] = z(cubes["m02"][0])
    ref = VB.bins_from_corners(corner, 10.0 ** out["density_edge_coordinates"])[0][moment]
    ok = np.isfinite(ref)
    assert ok[:, :, out["r"] >= 2.12].all()
    assert np.array_equal(np.isfinite(out[moment]), ok)
    assert np.allclose(out[moment][ok], ref[ok], rtol=2e-3, atol=1e-3 * np.nanmax(np.abs(ref)))


@pytest.mark.parametrize("moment", VB.MOMENTS)
def test_real_emulators_massive_edges(real, moment):
    reg, theta = real
    out = VB.predict_unregistered(reg, "LCDM", theta, moment=moment, edges=np.array([14.2, 14.3, 14.5, 14.59]))
    assert out["edge_extrapolated"].tolist() == [False, False, True, True] and out["validity"]["n_edges_extrapolated"] == 2
    s, r = out["status"], out["r"]
    assert np.all(s[0, 0, r >= 2.12] == 0) and np.all(s[0, 0, r < 2.12] == 3)
    if moment == "m10":                                                          # m10: every extrapolated cell below 2.12 is held
        assert np.all(s[1:, :, r < 2.12] == 2)
    elif moment == "c20":                                                        # c20 through its m10, where the corner has pairs (not
        sm = s[1:, :, r < 2.12]                                                  # inside its minimum separation: zero pairs, no flag)
        assert set(np.unique(sm)) <= {1, 2} and (sm == 2).any()
    assert np.all(s[0, 1, r >= 2.12] == 1)
    assert np.all(s[2, 2, (r >= 2.12) & (r < 5.04)] == 1)                         # two new members are held below 2.12 only
    assert set(np.unique(s[1:, :, r >= 5.04])) <= {1, 2}                                   # 2 only where the guard clipped
    hidden = (s == 2) | ((s == 3) & (moment == "m10"))
    shown = ~hidden & ~out.get("inside_r_min", np.zeros(s.shape, bool))
    assert np.all(np.isfinite(out[moment][shown & (s <= 1)])) and np.all(np.isnan(out[moment][hidden]))
    rec = out["validity"]["extrapolation"][VB.NEEDS[moment][-1]]
    assert rec["extrapolation"] is True if moment == "m10" else rec["used"] is True
    with pytest.raises(ValueError, match="denser than the densest trained level"):
        VB.predict_unregistered(reg, "LCDM", theta, moment=moment, edges=np.array([12.5, 12.6]))
    with pytest.raises(ValueError, match="sparser than the sparsest density the velocity emulators serve"):      # served to lg n = -7.38
        VB.predict_unregistered(reg, "LCDM", theta, moment=moment, edges=np.array([14.2, 15.25]))
    deep = VB.predict_unregistered(reg, "LCDM", theta, moment=moment, edges=np.array([14.2, 14.7]))   # beyond the validated density: status 4
    assert deep["edge_beyond_validated"].tolist() == [False, True] and 4 in set(np.unique(deep["status"]))


@pytest.mark.parametrize("moment", VB.MOMENTS)
def test_the_labels_are_served_by_the_inventory(real, moment):
    """``reg.predict("vel_massbin_<moment>", ...)`` is the conversion of the released emulators, pinned to them, and says how
    good it is and where it was not tested."""
    reg, theta = real
    label = f"vel_massbin_{moment}"
    out = reg.predict(label, "LCDM", Z, theta)
    ref = VB.predict_unregistered(reg, "LCDM", theta, moment=moment)
    assert np.array_equal(out["bin_edges"], VB.DEFAULT_EDGES) and out[moment].shape == (13, 13, NR[moment])
    assert np.allclose(out[moment], ref[moment], rtol=1e-9, atol=1e-9, equal_nan=True)
    edges = np.array([13.0, 13.4, 14.0])
    got = reg.predict(label, "LCDM", Z, theta, edges=edges, allow_unvalidated=True)
    assert got[moment].shape == (2, 2, NR[moment]) and np.all(np.isfinite(got[moment][:, :, got["r"] >= 2.12]))
    assert out["validity"]["accuracy"] == VB.ACCURACY_BY_MOMENT[moment]
    for phrase in ("not tested end to end", "0.24 per cent", "enlargement", "-6.031", "120.5 Mpc/h"):
        assert phrase in VB.ACCURACY, phrase
    for phrase in ("ZERO PAIRS", "TESTED TO lg n = -6.031 ONLY", "enlargement", "No mass-bin accuracy below 2 Mpc/h"):
        assert phrase in VB.ACCURACY_SECOND_GRID59, phrase
    for g in ("LCDM", "fRn1"):
        entry = reg.entry(label, g, Z)
        assert entry is not None and entry["kind"] == "derived"
        assert [d["property"] for d in entry["depends"]] == list(VB.PLUGIN_CLASSES[moment].depends_on)
        assert all(d.get("pinned_sha256") for d in entry["depends"])
