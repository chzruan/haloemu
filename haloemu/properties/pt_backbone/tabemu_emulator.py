# Copied from ptbackbone ptbb/tabemu/emulator.py (commit 2f4448a, sha256 700531f1b968e08557bdfd535bc4dff184f31bc57ba7ff296bf926f197bbf104) for haloemu's pt emulators
# (haloemu/properties/pt_backbone/tabemu_emulator.py; copied again on 2026-12-19 for the new redshifts: it replaces the copy of commit 2472e67, sha256 8e85205ecc69d58ff53f8ae7e76ce41df4b498ae50615235e1d3413b2ce4e38a). Only the import lines marked below were changed (relative
# imports inside this subpackage); nothing else was edited. Origin: <data>/ptbackbone (branch xi-z0505-20261217).
# load() gives an f(R) emulator of another redshift (meta z) its LCDM part: here haloemu's subclass of tabemu_zlcdm.LCDMAtRedshift,
# which reads the released LCDM table emulators (tabemu_redshift.py). The z = 0.25 files (no z in their meta) are read as before.
"""The table emulator: the theory inputs of ptbb.tabemu.exact at any cosmology of the design box in a few milliseconds
(plan reports/TABEMU_PLAN_20261118.md section 5; report reports/TABEMU_20261118.md part B).

Per gravity and per block (ptbb.tabemu.blocks: one table entry, counterterm, linear piece, the linear P(k), a scalar):

    transform   z = ln(s y), s = +-1, where the block keeps one sign at every training point and grid point; else the
                amplitude-normalised form (plan amendment 3; 'amp', amp_forward): z = y / (sc A) with sc [grid] the block's rms over
                the training design and A the curve's own amplitude (the rms over the grid of y / sc), and ln A emulated by one more
                GP. (The plan's first rule, z = y / sc, 'lin', failed c20 on a training-internal validation: report B.4.)
    PCA         z = mu + sum_k w_k V_k over the training points, K components by a fixed rule (truncation_K)
    weights     w_k(theta) = a linear mean in x + one Gaussian process per weight, x = theta scaled to [-1, 1] over the box; an ARD
                Matern-5/2 (or squared-exponential) kernel with a fitted nugget (gp_fit below)

fRn1 is the LCDM emulator at theta[:4] plus a 5-d emulator of the difference in the transformed variable (ln: the log ratio; else
(y_fR - y_LCDM) / sc), for every block with an LCDM partner (BASE_OF); the Gaussian increments dTza_* have none and are emulated
directly. The fRn1 file carries its LCDM emulator, so one file per gravity is complete. The bias anchor's spectrum lin_pk and the
LCDM twin's linear pieces of an fRn1 cosmology are the LCDM emulator's at theta[:4] (they are functions of theta[:4] alone; at the
32 fRn1 corners that are LCDM training points the campaign's twin_* equal the LCDM lin_* exactly).

The grids: the lattice tables are emulated on r_lat from the second point below 0.5 to the second point above 300 h^-1 Mpc, the linear
pieces on r_lin from the second point below 0.5 (plan amendment 3: no consumer reads below 0.5, and c20 / c02 read the tables at
r = 300, ptbb.velthr.model.R_Z); the emulated dict's r_lat and r_lin are these cut grids.

The GP: ptbb.smallscale.emulator.gp_fit (the repository's) bounds the white noise from below at exp(-14) of the weight's variance
(0.09 % of its spread) and the signal variance from above; on these noise-free targets both bounds are reached and the error stays
at 1e-3 of each weight (measured, report B.2). gp_fit here is the same model with the signal variance profiled out, the nugget free
down to 1e-12, an analytic gradient, and the Matern-5/2 kernel as an option.

    em = load(path);  inp = em.inputs(theta)      a theory-inputs dict (the keys the consumers read)
"""
from __future__ import annotations

import json
import threading

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from . import tabemu_blocks as B  # haloemu: relative import

FORMAT = "tabemu-emulator-v1"
R_MIN, R_MAX = 0.5, 300.0              # the range the consumers read (bins from 0.5; the constants at r = 300)
BASE_OF = {"fk_xibar_v": "lin_xibar", "fk_psi_r_v": "lin_psi_r", "fk_psi_perp_v": "lin_psi_perp", "fk_sigma_u2_v": "sigma_u2"}
FROM_LCDM = ("lin_pk",)                # fRn1 blocks that ARE the LCDM emulator's at theta[:4]
NOT_EMULATED = ("fk_w",)               # in the exact dict for the record; no consumer reads it
TOL = 2e-5                             # the truncation rule's tolerance (truncation_K): rms PCA residual of the fitted points
# The blocks that need a tighter one. The consumers use sigma_u^2 - psi_perp (c02's linear moment), which is 100 times smaller than
# psi_perp below 1 h^-1 Mpc, so psi_perp's truncation error is amplified there: at 2e-5 (8 components) the PCA reconstruction of
# the fitted points alone moved c02 by up to 0.52 % (limit of the truncation check: 0.2 %; report B.6).
TOL_BLOCK = {"lin_psi_perp": 1e-6, "fk_psi_perp_v": 1e-6}


def grid_cut(grids: dict) -> dict:
    """The index ranges of the emulated grids: {'lat': slice, 'lin': slice, 'k': slice, 'scalar': slice}."""
    rl, rn = np.asarray(grids["r_lat"]), np.asarray(grids["r_lin"])
    i0 = max(0, int(np.searchsorted(rl, R_MIN, side="right")) - 2)
    i1 = min(rl.size, int(np.searchsorted(rl, R_MAX, side="left")) + 2)
    j0 = max(0, int(np.searchsorted(rn, R_MIN, side="right")) - 2)
    assert rl[i0] <= R_MIN and rl[i1 - 1] >= R_MAX and rn[j0] <= R_MIN and rn[-1] >= R_MAX
    return {"lat": slice(i0, i1), "lin": slice(j0, rn.size), "k": slice(0, np.asarray(grids["lin_k"]).size), "scalar": slice(0, 1)}


def emulated_specs(gravity: str) -> list:
    return [s for s in B.specs(gravity) if s["name"] not in NOT_EMULATED and not (gravity == "fRn1" and s["name"] in FROM_LCDM)]


def base_of(gravity: str, name: str):
    """The LCDM block an fRn1 block is emulated as a difference from (None: emulated directly)."""
    if gravity != "fRn1" or name.startswith("dTza_"):
        return None
    return BASE_OF.get(name, name)


# ---------------------------------------------------------------- the Gaussian process
def kernel(r2: np.ndarray, kind: str) -> np.ndarray:
    """The correlation at scaled squared distance r2 = sum_d (dx_d / ls_d)^2: 'se' exp(-r2 / 2); 'm52' Matern-5/2."""
    if kind == "se":
        return np.exp(-0.5 * r2)
    assert kind == "m52", kind
    s = np.sqrt(5.0 * r2)
    return (1.0 + s + s * s / 3.0) * np.exp(-s)


def _dkernel(r2, kind):
    """-2 dk / d r2 (so that dk / d ln ls_d = this * dx_d^2 / ls_d^2)."""
    if kind == "se":
        return np.exp(-0.5 * r2)
    s = np.sqrt(5.0 * r2)
    return (5.0 / 3.0) * (1.0 + s) * np.exp(-s)


def pair_d2(x: np.ndarray) -> np.ndarray:
    """[d, n, n] squared coordinate differences of the training inputs (shared by all the GPs of a design)."""
    return np.array([(x[:, None, j] - x[None, :, j]) ** 2 for j in range(x.shape[1])])


def gp_fit(x: np.ndarray, y: np.ndarray, kind: str = "m52", starts=(0.7, 2.5), ls_bounds=(0.05, 50.0), g_bounds=(1e-12, 1e-1),
           d2: np.ndarray = None) -> dict:
    """A zero-mean GP on y [n] at x [n, d]: covariance sf2 [k(x, x'; ls) + g delta], ARD length scales ls [d] and the relative nugget
    g by maximum marginal likelihood with sf2 profiled out (sf2 = y' A^-1 y / n, A = k + g I), L-BFGS-B with the analytic gradient,
    from each start (all ls equal to it). Returns ls, g, sf2, alpha = A^-1 y (the mean at x* is k(x*, x) alpha) and the concentrated
    negative log likelihood."""
    n, d = x.shape
    d2 = pair_d2(x) if d2 is None else d2
    eye = np.eye(n)
    yy = max(float(y @ y), 1e-300)

    def parts(h):
        ils2 = np.exp(-2.0 * h[:d])
        r2 = np.tensordot(ils2, d2, axes=1)
        A = kernel(r2, kind)
        A[np.diag_indices(n)] += np.exp(h[d])
        return ils2, r2, A

    def nll(h):
        ils2, r2, A = parts(h)
        try:
            c = cho_factor(A, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return 1e30, np.zeros(d + 1)
        al = cho_solve(c, y, check_finite=False)
        s2 = max(float(y @ al), 1e-300 * yy) / n
        val = 0.5 * n * np.log(s2) + np.sum(np.log(np.diag(c[0])))
        G = cho_solve(c, eye, check_finite=False) - np.outer(al, al) / s2
        dk = G * _dkernel(r2, kind)
        grad = np.empty(d + 1)
        for j in range(d):
            grad[j] = 0.5 * ils2[j] * np.sum(dk * d2[j])
        grad[d] = 0.5 * np.exp(h[d]) * np.trace(G)
        return val, grad

    bnds = [(np.log(ls_bounds[0]), np.log(ls_bounds[1]))] * d + [(np.log(g_bounds[0]), np.log(g_bounds[1]))]
    best = None
    for l0 in starts:
        o = minimize(nll, np.r_[np.full(d, np.log(l0)), np.log(1e-8)], jac=True, method="L-BFGS-B", bounds=bnds)
        if best is None or o.fun < best.fun:
            best = o
    ils2, r2, A = parts(best.x)
    jit = 0.0
    while True:                                                    # the optimum always factorises; a guard all the same
        try:
            c = cho_factor(A + jit * eye, lower=True, check_finite=False)
            break
        except np.linalg.LinAlgError:
            jit = max(10 * jit, 1e-12)
    al = cho_solve(c, y, check_finite=False)
    return {"ls": np.exp(best.x[:d]), "g": float(np.exp(best.x[d])) + jit, "sf2": float(y @ al) / n, "alpha": al, "nll": float(best.fun), "kind": kind}


def gp_mean(xn: np.ndarray, t: np.ndarray, ls: np.ndarray, alpha: np.ndarray, kind: str) -> np.ndarray:
    """The means at xn [m, d] of ONE GP (training inputs t, its ls [d] and alpha [n]): the reference form of weights()."""
    d = (np.atleast_2d(xn)[:, None, :] - t[None, :, :]) / ls
    return kernel(np.sum(d * d, axis=-1), kind) @ alpha


def weights(x: np.ndarray, t: np.ndarray, ils2: np.ndarray, alpha: np.ndarray, beta: np.ndarray, kind: str) -> np.ndarray:
    """All the weights [K] at one x [d]: the linear means [1, x] beta plus the GP means, K GPs sharing the training inputs t [n, d];
    ils2 [K, d] = 1 / ls^2, alpha [K, n], beta [d + 1, K]."""
    D2 = (x[None, :] - t) ** 2
    return beta[0] + x @ beta[1:] + np.einsum("kn,kn->k", kernel(ils2 @ D2.T, kind), alpha)


# ---------------------------------------------------------------- one block
def choose_transform(Y: np.ndarray, Ybase: np.ndarray = None):
    """('ln', sign) where the block (and its base) keeps one sign over the training points and the grid, else ('lin', 0)."""
    for s in (1.0, -1.0):
        if np.all(s * Y > 0) and (Ybase is None or np.all(s * Ybase > 0)):
            return "ln", s
    return "lin", 0.0


def forward(Y, tr: str, sign: float, sc: np.ndarray, Ybase=None) -> np.ndarray:
    """The transformed variable of curves Y [n, npts] (the difference from the base's for a difference block)."""
    if tr == "ln":
        Z = np.log(sign * Y)
        return Z if Ybase is None else Z - np.log(sign * Ybase)
    return (Y if Ybase is None else Y - Ybase) / sc


def inverse(Z, tr: str, sign: float, sc: np.ndarray, Ybase=None) -> np.ndarray:
    if tr == "ln":
        return sign * np.exp(Z) if Ybase is None else Ybase * np.exp(Z)
    return Z * sc if Ybase is None else Ybase + Z * sc


def amplitude(Y, sc: np.ndarray) -> np.ndarray:
    """The curve's own amplitude: the rms over the grid of y / sc, per curve [n]."""
    return np.sqrt(np.mean((np.atleast_2d(Y) / sc) ** 2, axis=1))


def amp_forward(Y, sc: np.ndarray, Ybase=None):
    """The amplitude-normalised form (transform 'amp'; plan amendment 3): (z, a) with z = y / (sc A) the
    curve divided by the per-point scale and by its own amplitude A = amplitude(y), and a = ln A. For a difference block the
    difference of both from the base's: z - z_base, ln A - ln A_base."""
    A = amplitude(Y, sc)
    z, a = Y / sc / A[:, None], np.log(A)
    if Ybase is None:
        return z, a
    Ab = amplitude(Ybase, sc)
    return z - Ybase / sc / Ab[:, None], a - np.log(Ab)


def amp_inverse(Z, a, sc: np.ndarray, Ybase=None) -> np.ndarray:
    if Ybase is None:
        return Z * sc * np.exp(a)[..., None]
    Ab = amplitude(Ybase, sc)
    return (Z + np.atleast_2d(Ybase) / sc / Ab[:, None]) * sc * (Ab * np.exp(a))[..., None]


def block_curves(st: dict, W: np.ndarray, Ybase=None, K: int = None) -> np.ndarray:
    """The curves [m, npts] of a block's state from weights W [m, K (+ 1: the amplitude's, last)], the first K components."""
    amp = st["tr"] == "amp"
    kf = st["V"].shape[0]
    K = kf if K is None else min(K, kf)
    Z = st["mu"] + W[:, :K] @ st["V"][:K]
    if amp:
        return amp_inverse(Z, float(st["amu"]) + W[:, kf], st["sc"], Ybase)
    return inverse(Z, st["tr"], st["sign"], st["sc"], Ybase)


def curve_error(st: dict, Yhat: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """The error of curves in one measure for every transform: 'ln' blocks ln(yhat / y); the others (yhat - y) / (sc A(y)), the
    difference in units of the per-point scale times the curve's own amplitude."""
    if st["tr"] == "ln":
        return np.log(Yhat / Y)
    return (Yhat - Y) / st["sc"] / amplitude(Y, st["sc"])[:, None]


def truncation_K(sv: np.ndarray, n: int, npts: int, tol: float, kmax: int) -> int:
    """The fixed rule: the smallest K whose PCA reconstruction of the training points has an rms residual (over points and grid, in
    the transformed variable) <= tol, at most kmax. sv: the singular values of the centred training matrix [n, npts]."""
    tail = np.sqrt(np.maximum(np.cumsum((sv ** 2)[::-1])[::-1], 0.0) / (n * npts))      # rms residual keeping the first k: tail[k]
    tail = np.r_[tail, 0.0]
    return int(min(kmax, int(np.argmax(tail <= tol))))


def fit_block(x: np.ndarray, Y: np.ndarray, *, K: int = None, tol: float = None, kmax: int = 40, kind: str = "m52", Ybase: np.ndarray = None,
              d2: np.ndarray = None, fit_rows: np.ndarray = None, log=None, norm: str = "none") -> dict:
    """One block's emulator from the training curves Y [n, npts] at the scaled inputs x [n, d] (Ybase: the LCDM emulator's curves of
    the base block at the same points, for a difference block). K components, or the rule truncation_K(tol, kmax). fit_rows: the
    rows used (default all; the others are predicted and returned as 'W_pred' for a training-internal validation). norm 'amp': the
    blocks that change sign take the amplitude-normalised form (amp_forward) in place of the plan's y / sc, with one more GP for
    ln A (the last column of W, beta, ls, g, alpha; 'amu' its mean).
    Returns the state: tr, sign, sc, mu, V [K, npts], sv, beta [d + 1, K], ls [K, d], g [K], alpha [K, n_fit], W [n, K]."""
    n = len(Y)
    rows = np.arange(n) if fit_rows is None else np.asarray(fit_rows, int)
    tr, sign = choose_transform(Y[rows], None if Ybase is None else Ybase[rows])
    sc = np.sqrt(np.mean(Y[rows] ** 2, axis=0))
    a = None
    if tr == "lin" and norm == "amp" and Y.shape[1] > 1:
        tr = "amp"
        Z, a = amp_forward(Y, sc, Ybase)
    else:
        assert norm in ("none", "amp"), norm
        Z = forward(Y, tr, sign, sc, Ybase)
    mu = Z[rows].mean(axis=0)
    if Z.shape[1] == 1:
        sv, V = np.array([np.sqrt(np.sum((Z[rows] - mu) ** 2))]), np.ones((1, 1))
        K = 1
    else:
        _, sv, V = np.linalg.svd(Z[rows] - mu, full_matrices=False)
        if K is None:
            K = max(1, truncation_K(sv, rows.size, Z.shape[1], tol, kmax))
        V = V[:K]
    W = (Z - mu) @ V.T
    amu = 0.0
    if a is not None:                                              # the amplitude's weight: the last column
        amu = float(a[rows].mean())
        W = np.column_stack([W, a - amu])
    xf = x[rows]
    des = np.column_stack([np.ones(rows.size), xf])
    beta = np.linalg.lstsq(des, W[rows], rcond=None)[0]
    R = W[rows] - des @ beta
    d2 = pair_d2(xf) if (d2 is None or fit_rows is not None) else d2
    gps = []
    for k in range(W.shape[1]):
        gps.append(gp_fit(xf, R[:, k], kind=kind, d2=d2))
        if log is not None:
            log(f"    comp {k}: sd {W[rows, k].std():.3e}, ls {np.round(gps[-1]['ls'], 2).tolist()}, g {gps[-1]['g']:.1e}")
    out = {"tr": tr, "sign": sign, "sc": sc, "mu": mu, "V": V, "sv": sv, "beta": beta, "ls": np.array([q["ls"] for q in gps]),
           "g": np.array([q["g"] for q in gps]), "alpha": np.array([q["alpha"] for q in gps]), "W": W, "kind": kind, "K": K,
           "amu": amu, "x_fit": xf, "fit_rows": rows}
    if fit_rows is not None:
        xa = np.column_stack([np.ones(n), x])
        out["W_pred"] = xa @ beta + np.column_stack([gp_mean(x, xf, q["ls"], q["alpha"], kind) for q in gps])
    return out


# ---------------------------------------------------------------- the emulator of one gravity
_TLS_LOCK = threading.Lock()


class Emulator:
    """The saved emulator of one gravity: curves(theta) -> {block: curve}, inputs(theta) -> the theory-inputs dict."""

    def __init__(self, gravity, lo, hi, t, kind, grids, cut, block_states: dict, meta: dict = None, lcdm: "Emulator" = None, K: dict = None):
        """block_states {name: fit_block's state}; K {name: components kept} (default: all fitted)."""
        self.gravity, self.kind = gravity, kind
        self.lo, self.hi, self.t = np.asarray(lo, float), np.asarray(hi, float), np.asarray(t, float)
        self.grids = {k: np.asarray(v, float) for k, v in grids.items()}                    # the FULL run-time grids
        self.cut = cut
        self.lcdm = lcdm
        self.meta = dict(meta or {})
        self.specs = [s for s in emulated_specs(gravity) if s["name"] in block_states]
        self.blocks, ils2, alpha, beta, Wt, a = [], [], [], [], [], 0
        for s in self.specs:
            st = block_states[s["name"]]
            kf = int(st["V"].shape[0])
            k = int(kf if K is None or s["name"] not in K else min(K[s["name"]], kf))
            amp = str(st["tr"]) == "amp"
            idx = np.r_[np.arange(k), [kf]] if amp else np.arange(k)        # an 'amp' block: its amplitude's GP last
            base = st["base"] if "base" in st else base_of(gravity, s["name"])      # '' / None: emulated directly (no LCDM base)
            self.blocks.append({"name": s["name"], "tr": str(st["tr"]), "sign": float(st["sign"]), "sc": np.asarray(st["sc"], float),
                                "mu": np.asarray(st["mu"], float), "V": np.asarray(st["V"], float)[:k], "a": a, "b": a + idx.size,
                                "base": (str(base) or None) if base is not None else None, "grid": s["grid"],
                                "amu": float(st["amu"]) if amp else 0.0})
            ils2.append(1.0 / np.asarray(st["ls"], float)[idx] ** 2)
            alpha.append(np.asarray(st["alpha"], float)[idx])
            beta.append(np.asarray(st["beta"], float)[:, idx])
            Wt.append(np.asarray(st["W"], float)[np.asarray(st["fit_rows"], int)][:, idx])
            a += idx.size
        self.ils2, self.alpha, self.beta = np.concatenate(ils2), np.concatenate(alpha), np.concatenate(beta, axis=1)
        self.W = np.concatenate(Wt, axis=1)                         # the fitted points' own PCA weights [n, K_total]
        self.grid_out = {"r_lat": self.grids["r_lat"][cut["lat"]].copy(), "r_lin": self.grids["r_lin"][cut["lin"]].copy(),
                         "lin_k": self.grids["lin_k"].copy()}

    # -- prediction
    def scale(self, theta) -> np.ndarray:
        return 2.0 * (np.asarray(theta, float) - self.lo) / (self.hi - self.lo) - 1.0

    def check(self, theta, tol: float = 1e-9) -> np.ndarray:
        th = np.asarray(theta, float).reshape(-1)
        if th.size != self.lo.size:
            raise ValueError(f"{self.gravity}: theta has {th.size} entries, the emulator {self.lo.size}")
        if not np.all(np.isfinite(th)):
            raise ValueError(f"theta {th.tolist()} is not finite")
        w = tol * (self.hi - self.lo)
        if np.any(th < self.lo - w) or np.any(th > self.hi + w):
            raise ValueError(f"theta {th.tolist()} is outside the design box {self.lo.tolist()} - {self.hi.tolist()} of the table emulator")
        return th

    def weights(self, theta) -> np.ndarray:
        """All the weights [K_total] at theta: weights() of this module; for the squared-exponential kernel computed in buffers kept
        per THREAD on the object (no array of K x n is allocated per call: about half the time; per thread, so that concurrent calls
        do not overwrite each other's buffers: review 2026-11-19, finding 1)."""
        x = self.scale(theta)
        if self.kind != "se":
            return weights(x, self.t, self.ils2, self.alpha, self.beta, self.kind)
        tl = self._thread_buffers()
        np.square((x[None, :] - self.t).T, out=tl.d2)
        np.dot(tl.nh, tl.d2, out=tl.buf)
        np.exp(tl.buf, out=tl.buf)
        return self.beta[0] + x @ self.beta[1:] + np.einsum("kn,kn->k", tl.buf, self.alpha)

    def _thread_buffers(self):
        """This thread's buffers of weights() (made on first use; from_arrays bypasses __init__, hence the lazy creation)."""
        tls = self.__dict__.get("_tls")
        if tls is None:
            with _TLS_LOCK:
                tls = self.__dict__.setdefault("_tls", threading.local())
        if getattr(tls, "buf", None) is None:
            tls.nh = np.ascontiguousarray(-0.5 * self.ils2)
            tls.d2 = np.empty((self.t.shape[1], self.t.shape[0]))
            tls.buf = np.empty((self.ils2.shape[0], self.t.shape[0]))
        return tls

    def curves(self, theta, base: dict = None, w: np.ndarray = None) -> dict:
        """{block: curve [npts]} at theta (offsets subtracted, as ptbb.tabemu.blocks.value). base: the LCDM emulator's curves at
        theta[:4] (computed when not given). w: the weights [K_total] in place of the emulated ones (a fitted point's own row of
        self.W: the PCA reconstruction alone, the truncation check)."""
        th = self.check(theta)
        w = self.weights(th) if w is None else np.asarray(w, float)
        if self.lcdm is not None and base is None:
            base = self.lcdm.curves(th[:4])
        out = {}
        for b in self.blocks:
            yb = None if b["base"] is None else base[b["base"]]
            if b["tr"] == "amp":
                z = b["mu"] + w[b["a"]:b["b"] - 1] @ b["V"]
                out[b["name"]] = amp_inverse(z[None], np.array([b["amu"] + w[b["b"] - 1]]), b["sc"], None if yb is None else yb[None])[0]
            else:
                out[b["name"]] = inverse(b["mu"] + w[b["a"]:b["b"]] @ b["V"], b["tr"], b["sign"], b["sc"], yb)
        return out

    def inputs(self, theta, w: np.ndarray = None) -> dict:
        """The theory-inputs dict at theta (ptbb.tabemu.exact's keys that a consumer reads; r_lat and r_lin are the cut grids). For
        fRn1 with the LCDM twin's linear pieces twin_* and the anchor's lin_pk from the LCDM emulator at theta[:4]. w: as curves()."""
        th = self.check(theta)
        base = self.lcdm.curves(th[:4]) if self.lcdm is not None else None
        cv = self.curves(th, base, w)
        if base is not None:
            for name in FROM_LCDM:
                cv[name] = base[name]
        out = B.assemble(self.gravity, th, cv, self.grid_out, z=self.meta.get("z"))       # None: z = 0.25384 (the files of November 2026)
        if base is not None:
            for q in B.exact.LIN_NAMES:
                out[f"twin_{q}"] = base[f"lin_{q}"]
            out["twin_sigma_u2"] = float(base["sigma_u2"][0])
        out["source"] = "emulated"
        return out

    # -- the file
    def to_arrays(self, pre: str = "") -> dict:
        arr = {pre + "lo": self.lo, pre + "hi": self.hi, pre + "t": self.t, pre + "ils2": self.ils2, pre + "alpha": self.alpha, pre + "beta": self.beta,
               pre + "W": self.W,
               **{pre + "grid:" + k: v for k, v in self.grids.items()}}
        rec = []
        for b in self.blocks:
            for q in ("sc", "mu", "V"):
                arr[f"{pre}{q}:{b['name']}"] = b[q]
            rec.append({k: b[k] for k in ("name", "tr", "sign", "a", "b", "base", "grid", "amu")})
        head = {"format": FORMAT, "gravity": self.gravity, "kind": self.kind, "blocks": rec,
                "cut": {k: [v.start, v.stop] for k, v in self.cut.items()}, "meta": self.meta}
        arr[pre + "head"] = np.array(json.dumps(head))
        return arr

    def save(self, path: str) -> None:
        import os
        arr = self.to_arrays()
        if self.lcdm is not None and hasattr(self.lcdm, "to_arrays"):       # another redshift: the LCDM part is ptbb.tabemu.zlcdm (load attaches it)
            arr.update(self.lcdm.to_arrays("L:"))
        tmp = path + ".tmp.npz"
        np.savez(tmp, **arr)
        os.replace(tmp, path)

    @classmethod
    def from_arrays(cls, d, pre: str = "", lcdm: "Emulator" = None) -> "Emulator":
        head = json.loads(str(d[pre + "head"]))
        assert head["format"] == FORMAT, head["format"]
        self = cls.__new__(cls)
        self.gravity, self.kind, self.meta, self.lcdm = head["gravity"], head["kind"], head["meta"], lcdm
        self.lo, self.hi, self.t, self.ils2, self.alpha, self.beta = (np.asarray(d[pre + k]) for k in ("lo", "hi", "t", "ils2", "alpha", "beta"))
        self.W = np.asarray(d[pre + "W"])
        self.grids = {k: np.asarray(d[pre + "grid:" + k]) for k in ("r_lat", "r_lin", "lin_k")}
        self.cut = {k: slice(*v) for k, v in head["cut"].items()}
        self.blocks = [{**b, **{q: np.asarray(d[f"{pre}{q}:{b['name']}"]) for q in ("sc", "mu", "V")}} for b in head["blocks"]]
        names = {b["name"] for b in self.blocks}
        self.specs = [s for s in emulated_specs(self.gravity) if s["name"] in names]
        self.grid_out = {"r_lat": self.grids["r_lat"][self.cut["lat"]].copy(), "r_lin": self.grids["r_lin"][self.cut["lin"]].copy(),
                         "lin_k": self.grids["lin_k"].copy()}
        return self

    def n_components(self) -> dict:
        """{block: the number of GPs} (an 'amp' block: its PCA components and one for the amplitude)."""
        return {b["name"]: b["b"] - b["a"] for b in self.blocks}


def load(path: str) -> Emulator:
    """The emulator of a saved file (an fRn1 file carries its LCDM emulator under the prefix 'L:')."""
    with np.load(path, allow_pickle=False) as d:
        lcdm = Emulator.from_arrays(d, "L:") if "L:head" in d.files else None
        em = Emulator.from_arrays(d, "", lcdm)
    if em.gravity == "fRn1" and lcdm is None and em.meta.get("z") is not None:      # an f(R) emulator of another redshift (2026-12-19)
        from .tabemu_redshift import LCDMAtRedshift  # haloemu: relative import (haloemu's subclass of tabemu_zlcdm.LCDMAtRedshift: the sha256 of the released files)
        em.lcdm = LCDMAtRedshift(em.meta["z"])
        assert em.lcdm.sha256() == em.meta["lcdm_sha256"], "the LCDM table emulators are not those this f(R) emulator was fitted against"
    em.path = path
    return em


def file_sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
