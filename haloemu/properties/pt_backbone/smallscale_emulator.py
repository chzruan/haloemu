# Copied from ptbackbone ptbb/smallscale/emulator.py (commit 2f4448a, sha256 5a3e54beb1681379e0e54d8a730c9d9b545ca62e4a86d405be505dc044ef8de6) for haloemu's pt emulators
# (haloemu/properties/pt_backbone/smallscale_emulator.py; copied again on 2026-12-19 for the new redshifts: it replaces the copy of commit 60c4046, sha256 7461308e05a874b64d281d8f0899d9a31f2f78e06aac2a046d6c37afb5d7a5d8). Nothing was edited (the file has no ptbb import). Origin: <data>/ptbackbone (branch xi-z0505-20261217).
# Since the copy it replaces the file gained a wider search of the fit (GP_SEARCH, wide_search, set_gp_search, _gp_fit_wide: training
# only, off by default); load_emulator, the emulator classes, a_bins and coefficients, which the predictor uses, did not change.
"""The emulator of the small-scale ratio A across cosmologies (reviews/2026-11-10/RESPONSE.md, step 4; finding 8).

Target: A at the 26 bin centres of all 406 pairs of one cosmology, a vector of 10,556 numbers, each divided by its typical error (the
median over the training cosmologies of the fit's error A_centres_err there; scripts/smallscale_compress.py ranks the components by
signal to noise this way).

    A(theta) = mu + sc * sum_k w_k(theta) V_k,    w_k(theta) = linear in theta + GP_k(theta)

- V_k: principal components of the complete training cosmologies (all 406 pairs measured);
- the weights of a cosmology with pairs not measured (model 1) come from its measured cells, weighted by its own errors, with a ridge
  toward the mean set by the spread of the complete cosmologies' weights (the basis restricted to fewer cells is less well conditioned);
- one GP per component (ARD squared exponential + a fitted white noise) on the residual of a linear mean; theta scaled to [-1, 1] over
  the training design.

A at the centres determines the spline coefficients exactly (the 20 basis functions on 26 centres have full column rank), so the
curve and its bin averages follow from `coefficients`.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize


def _kern(t1, t2, ls):
    d = (t1[:, None, :] - t2[None, :, :]) / ls
    return np.exp(-0.5 * np.sum(d * d, axis=-1))


# The search of the smoothness settings (length scales, signal and noise level) of gp_fit.
#   None (the default): the search every emulator saved until 2026-11-28 was made with: two starting points (all length scales 0.5,
#       then 1.5), slopes of the likelihood by finite differences, scipy's default stopping rules. Bit for bit as before.
#   a dict from wide_search(n_starts): the wider search asked for after the independent review of 2026-11-28 (fourth-moment report,
#       finding A2: the two-start search stops short of the best fit in several components of every table and its result changes when
#       the targets move by 1e-12). It differs in three ways, all needed to make a refit come out the same:
#         - n_starts starting points: the two old ones first, then length scales 0.2, 6, 1, 3, 0.1, 12 (all equal), then, beyond
#           eight, points with unequal length scales and other noise levels drawn from a fixed-seed generator (the same for every
#           call, so the search has no randomness from run to run);
#         - the exact slopes of the likelihood in place of finite differences (whose rounding noise stops the search early on the
#           flat parts of the likelihood);
#         - tight stopping rules (ftol 1e-13, gtol 1e-7, at most 1000 steps).
#         - scan > 0 (wide_search(n_starts, scan)): before the starts above, the likelihood is evaluated at `scan` fixed points
#           spread over the whole allowed box of length scales and noise-to-signal ratios (a scrambled Sobol set with a fixed seed;
#           at each point the signal level is the best one for that point, which is known in closed form), and the scan_keep best
#           of them become further starting points. A descent that starts near a peak is short and comes out the same when the
#           targets change by rounding; a long descent from a far starting point does not (measured 2026-11-28: with six far
#           starts alone a 1e-12 change of the targets still moved one component of the second-moment tables).
#       The best of the starts is kept; a later start replaces an earlier one only if its likelihood is higher by more than 1e-6
#       (so two starts that reach the same peak do not swap on rounding).
# Set for a whole run with set_gp_search (the training scripts' --gp-starts), or per call with gp_fit(..., search=...).
GP_SEARCH = None
_WIDE_FIXED = (0.5, 1.5, 0.2, 6.0, 1.0, 3.0, 0.1, 12.0)


def wide_search(n_starts: int = 6, scan: int = 0, scan_keep: int = 8, seed: int = 20261128) -> dict:
    """The record of a wider search with n_starts starting points and, with scan > 0, a first scan of the likelihood at `scan` fixed
    points whose scan_keep best become starting points too (see GP_SEARCH above); goes into a run's summary as it is."""
    n_starts, scan = int(n_starts), int(scan)
    assert n_starts >= 2, "the wider search keeps the two old starting points: n_starts >= 2"
    return {"n_starts": n_starts, "scan": scan, "scan_keep": int(scan_keep) if scan else 0, "seed": int(seed), "slopes": "exact", "ftol": 1e-13,
            "gtol": 1e-7, "maxiter": 1000, "keep_margin": 1e-6, "equal_length_scales": list(_WIDE_FIXED[:n_starts])}


_SCAN_CACHE = {}                 # one entry: the scan's matrices depend on the design t and the noise weights only, not on the targets,
#                                  so the K components of a block (same t) share them


def _scan_starts(t, D2, y, nm, v, lo, hi, s: dict) -> list:
    """The scan_keep best points of the fixed scan as starting points h (see GP_SEARCH). Per scan point (length scales, ratio rho of
    noise to signal variance): K = sf2 C, C = R + diag(rho nm + 1e-9); the best sf2 is y^T C^-1 y / n, and then
    -ln L = n / 2 + ln|C| / 2 + n ln(sf2) / 2. The matrices C^-1/2 are kept for the next call with the same t and nm."""
    from scipy.stats import qmc
    n, d = t.shape
    M = int(s["scan"])
    key = (t.tobytes(), nm.tobytes(), M, int(s["seed"]))
    if _SCAN_CACHE.get("key") != key:
        u = qmc.Sobol(d + 1, scramble=True, seed=int(s["seed"])).random(M)
        lls = lo[:d] + u[:, :d] * (hi[:d] - lo[:d])
        lrho = -14.0 + u[:, d] * 17.0                                        # ln(sn2 / sf2) from -14 to 3
        Li, hld, ok = np.zeros((M, n, n)), np.full(M, np.inf), np.zeros(M, bool)
        eye = np.eye(n)
        for a in range(0, M, 256):
            sl = slice(a, min(a + 256, M))
            R = np.exp(-0.5 * np.einsum("ijk,mk->mij", D2, np.exp(-2.0 * lls[sl])))
            C = R + (np.exp(lrho[sl])[:, None] * nm[None, :] + 1e-9)[:, :, None] * eye[None]
            try:                                                             # the whole chunk at once ...
                L = np.linalg.cholesky(C)
                Li[sl], hld[sl], ok[sl] = np.linalg.solve(L, np.broadcast_to(eye, L.shape)), np.log(np.diagonal(L, axis1=1, axis2=2)).sum(1), True
            except np.linalg.LinAlgError:                                    # ... or one by one, leaving out a matrix that fails
                for b in range(C.shape[0]):
                    try:
                        L = np.linalg.cholesky(C[b])
                    except np.linalg.LinAlgError:
                        continue
                    Li[a + b], hld[a + b], ok[a + b] = np.linalg.solve(L, eye), np.sum(np.log(np.diag(L))), True
        _SCAN_CACHE.clear()
        _SCAN_CACHE.update({"key": key, "lls": lls, "lrho": lrho, "Li": Li, "hld": hld, "ok": ok})
    c = _SCAN_CACHE
    q = np.sum((c["Li"] @ y) ** 2, axis=1)                                   # y^T C^-1 y
    with np.errstate(all="ignore"):
        lsf2 = np.clip(np.log(np.maximum(q / n, 1e-300)), lo[d], hi[d])
        f = np.where(c["ok"], 0.5 * q / np.exp(lsf2) + c["hld"] + 0.5 * n * lsf2, np.inf)
    out = []
    for i in np.argsort(f, kind="stable")[:int(s["scan_keep"])]:
        if np.isfinite(f[i]):
            out.append(np.clip(np.r_[c["lls"][i], lsf2[i], lsf2[i] + c["lrho"][i]], lo, hi))
    return out


def set_gp_search(search: dict = None):
    """Set the search of every later gp_fit call of this process (None: the two-start search, as before); returns the earlier one."""
    global GP_SEARCH
    old, GP_SEARCH = GP_SEARCH, (None if search is None else dict(search))
    return old


def gp_search_record() -> dict:
    """What the summaries record: the search in force."""
    return {"search": "two starts (0.5, 1.5), finite-difference slopes (the search of every emulator saved until 2026-11-28)"} if GP_SEARCH is None \
        else {"search": "wide", **GP_SEARCH}


def _wide_starts(d: int, v: float, s: dict) -> list:
    """The starting points h = (ln length scales [d], ln signal variance, ln noise variance) of the wider search."""
    n = int(s["n_starts"])
    out = [np.r_[np.full(d, np.log(l0)), np.log(v), np.log(0.05 * v)] for l0 in _WIDE_FIXED[:n]]
    if n > len(_WIDE_FIXED):
        rng = np.random.default_rng([int(s["seed"]), d])                 # the same points for every call with d inputs
        for _ in range(n - len(_WIDE_FIXED)):
            out.append(np.r_[rng.uniform(np.log(0.1), np.log(10.0), d), np.log(v) + rng.uniform(-1.0, 0.5), np.log(v) + rng.uniform(-7.0, 0.0)])
    return out


def _gp_fit_wide(t, y, nm, v, s: dict) -> dict:
    """gp_fit with the wider search s (wide_search): the same model, likelihood and bounds as the two-start search."""
    n, d = t.shape
    D2 = (t[:, None, :] - t[None, :, :]) ** 2                             # [n, n, d]
    eye = np.eye(n)

    def unpack(h):
        return np.exp(h[:d]), np.exp(h[d]), np.exp(h[d + 1])

    def nll_grad(h):
        ls, sf2, sn2 = unpack(h)
        R = np.exp(-0.5 * np.sum(D2 / ls ** 2, axis=-1))
        try:
            c = cho_factor(sf2 * R + np.diag(sn2 * nm + 1e-9 * sf2), lower=True)
        except np.linalg.LinAlgError:
            return 1e30, np.zeros(d + 2)
        a = cho_solve(c, y)
        f = 0.5 * y @ a + np.sum(np.log(np.diag(c[0])))
        Q = cho_solve(c, eye) - np.outer(a, a)                             # K^-1 - a a^T; d nll / d theta = tr(Q dK / d theta) / 2
        g = np.empty(d + 2)
        QR = Q * R
        for j in range(d):
            g[j] = 0.5 * sf2 * np.sum(QR * D2[:, :, j]) / ls[j] ** 2
        g[d] = 0.5 * sf2 * (np.sum(QR) + 1e-9 * np.trace(Q))
        g[d + 1] = 0.5 * sn2 * np.sum(np.diag(Q) * nm)
        return f, g

    bnds = [(np.log(0.05), np.log(20.0))] * d + [(np.log(v) - 10, np.log(v) + 3), (np.log(v) - 14, np.log(v) + 1)]
    lo, hi = np.array([b[0] for b in bnds]), np.array([b[1] for b in bnds])
    best, funs = None, []
    starts = _wide_starts(d, v, s)
    if s.get("scan"):
        starts = _scan_starts(t, D2, y, nm, v, lo, hi, s) + starts
    for h0 in starts:
        o = minimize(nll_grad, np.clip(h0, lo, hi), jac=True, method="L-BFGS-B", bounds=bnds,
                     options={"ftol": s["ftol"], "gtol": s["gtol"], "maxiter": int(s["maxiter"]), "maxfun": 20 * int(s["maxiter"])})
        funs.append(float(o.fun))
        if best is None or o.fun < best.fun - s["keep_margin"]:
            best = o
    ls, sf2, sn2 = unpack(best.x)
    c = cho_factor(sf2 * _kern(t, t, ls) + np.diag(sn2 * nm + 1e-9 * sf2), lower=True)
    return {"ls": ls, "sf2": sf2, "sn2": sn2, "alpha": cho_solve(c, y), "t": t, "chol": c[0], "nll": float(best.fun), "nll_starts": funs}


def gp_fit(t: np.ndarray, y: np.ndarray, starts=(0.5, 1.5), noise_mult: np.ndarray = None, search: dict = None) -> dict:
    """GP on y [n] at t [n, d]: ARD squared exponential + white noise (times noise_mult per point, heteroscedastic, if given),
    hyperparameters by maximum marginal likelihood. search: None takes the process-wide GP_SEARCH (None there: the two-start search
    from `starts`, unchanged since the first emulators); a dict from wide_search(n_starts): the wider search (GP_SEARCH's comment)."""
    n, d = t.shape
    v = max(float(np.var(y)), 1e-12)
    nm = np.ones(n) if noise_mult is None else np.asarray(noise_mult, float)
    search = GP_SEARCH if search is None else search
    if search is not None:
        return _gp_fit_wide(t, y, nm, v, search)

    def unpack(h):
        return np.exp(h[:d]), np.exp(h[d]), np.exp(h[d + 1])

    def nll(h):
        ls, sf2, sn2 = unpack(h)
        try:
            c = cho_factor(sf2 * _kern(t, t, ls) + np.diag(sn2 * nm + 1e-9 * sf2), lower=True)
        except np.linalg.LinAlgError:
            return 1e30
        return 0.5 * y @ cho_solve(c, y) + np.sum(np.log(np.diag(c[0])))

    bnds = [(np.log(0.05), np.log(20.0))] * d + [(np.log(v) - 10, np.log(v) + 3), (np.log(v) - 14, np.log(v) + 1)]
    best = min((minimize(nll, np.r_[np.full(d, np.log(l0)), np.log(v), np.log(0.05 * v)], method="L-BFGS-B", bounds=bnds)
                for l0 in starts), key=lambda o: o.fun)
    ls, sf2, sn2 = unpack(best.x)
    c = cho_factor(sf2 * _kern(t, t, ls) + np.diag(sn2 * nm + 1e-9 * sf2), lower=True)
    return {"ls": ls, "sf2": sf2, "sn2": sn2, "alpha": cho_solve(c, y), "t": t, "chol": c[0], "nll": float(best.fun)}


def gp_pred(g: dict, tn: np.ndarray, var: bool = False):
    ks = g["sf2"] * _kern(np.atleast_2d(tn), g["t"], g["ls"])
    m = ks @ g["alpha"]
    if not var:
        return m
    v = g["sf2"] - np.sum(ks * cho_solve((g["chol"], True), ks.T).T, axis=1)
    return m, np.maximum(v, 0.0)


def _design(x):
    return np.column_stack([np.ones(len(x)), x])


class WeightEmulator:
    """A [cosmology, pair, r] at the bin centres, E its errors, TH [cosmology, theta]; K components (predict may use fewer)."""

    def __init__(self, TH: np.ndarray, A: np.ndarray, E: np.ndarray, K: int, row_weight: np.ndarray = None, noise_mult: np.ndarray = None):
        """row_weight [cosmology]: weights in the basis (default equal); noise_mult [cosmology]: relative white-noise variance of each
        cosmology's weights in the GPs and the linear mean (default equal)."""
        n = A.shape[0]
        self.shape = A.shape[1:]
        X, S = A.reshape(n, -1), E.reshape(n, -1)
        self.sc = np.nanmedian(S, axis=0)
        full = np.all(np.isfinite(X), axis=1)
        rw = np.ones(n) if row_weight is None else np.asarray(row_weight, float)        # weights of the cosmologies in the basis
        self.mu = np.average(X[full], axis=0, weights=rw[full])
        _, sv, Vt = np.linalg.svd(np.sqrt(rw[full])[:, None] * (X[full] - self.mu) / self.sc, full_matrices=False)
        self.K = K
        self.V = Vt[:K]
        self.variance_fraction = (sv ** 2 / np.sum(sv ** 2))[:K]
        W = np.full((n, K), np.nan)
        W[full] = ((X[full] - self.mu) / self.sc) @ self.V.T
        med = np.median(W[full], axis=0)
        self.prior = np.maximum((1.4826 * np.median(np.abs(W[full] - med), axis=0)) ** 2, 1e-12)
        for k in np.flatnonzero(~full):                                    # measured cells only, own errors, ridge to the mean
            c = np.isfinite(X[k]) & np.isfinite(S[k]) & (S[k] > 0)
            s = S[k, c] / self.sc[c]
            M = np.vstack([self.V[:, c].T / s[:, None], np.diag(1 / np.sqrt(self.prior))])
            b = np.r_[((X[k, c] - self.mu[c]) / self.sc[c]) / s, np.zeros(K)]
            W[k] = np.linalg.lstsq(M, b, rcond=None)[0]
        self.W = W
        self.lo, self.hi = TH.min(0), TH.max(0)
        x = self.scale(TH)
        iw = 1.0 if noise_mult is None else 1.0 / np.sqrt(np.asarray(noise_mult, float))[:, None]
        self.beta = np.linalg.lstsq(iw * _design(x), iw * W, rcond=None)[0]
        R = W - _design(x) @ self.beta
        self.noise_mult = None if noise_mult is None else np.asarray(noise_mult, float)
        self.gps = [gp_fit(x, R[:, k], noise_mult=self.noise_mult) for k in range(K)]

    def scale(self, th):
        return 2 * (np.atleast_2d(th) - self.lo) / (self.hi - self.lo) - 1

    def weights(self, th, var=False):
        x = self.scale(th)
        lin = _design(x) @ self.beta
        if not var:
            return lin + np.column_stack([gp_pred(g, x) for g in self.gps])
        mv = [gp_pred(g, x, var=True) for g in self.gps]
        return lin + np.column_stack([m for m, _ in mv]), np.column_stack([v for _, v in mv])

    def predict(self, th, K: int = None) -> np.ndarray:
        """A at the bin centres [n_theta, pair, r] from the first K components."""
        K = self.K if K is None else K
        w = self.weights(th)[:, :K]
        return (self.mu + (w @ self.V[:K]) * self.sc).reshape((-1,) + self.shape)

    def hyper(self) -> list:
        return [{"ls": g["ls"].tolist(), "sf2": float(g["sf2"]), "sn2": float(g["sn2"])} for g in self.gps]

    def to_arrays(self, pre: str = "", K: int = None) -> dict:
        """The trained state truncated to K components (enough to predict the mean and the GP variance)."""
        K = self.K if K is None else K
        gp = self.gps[:K]
        return {pre + "mu": self.mu, pre + "sc": self.sc, pre + "V": self.V[:K], pre + "beta": self.beta[:, :K], pre + "lo": self.lo,
                pre + "hi": self.hi, pre + "t": gp[0]["t"], pre + "ls": np.array([q["ls"] for q in gp]), pre + "sf2": np.array([q["sf2"] for q in gp]),
                pre + "sn2": np.array([q["sn2"] for q in gp]), pre + "alpha": np.array([q["alpha"] for q in gp]),
                pre + "chol": np.array([q["chol"] for q in gp]), pre + "W": self.W[:, :K], pre + "shape": np.array(self.shape),
                pre + "variance_fraction": self.variance_fraction[:K]}

    @classmethod
    def from_arrays(cls, d, pre: str = "") -> "WeightEmulator":
        em = cls.__new__(cls)
        em.mu, em.sc, em.V, em.beta, em.lo, em.hi = (np.asarray(d[pre + k]) for k in ("mu", "sc", "V", "beta", "lo", "hi"))
        em.W, em.variance_fraction, em.shape = np.asarray(d[pre + "W"]), np.asarray(d[pre + "variance_fraction"]), tuple(d[pre + "shape"])
        em.K = em.V.shape[0]
        t = np.asarray(d[pre + "t"])
        em.gps = [{"ls": d[pre + "ls"][k], "sf2": float(d[pre + "sf2"][k]), "sn2": float(d[pre + "sn2"][k]), "alpha": d[pre + "alpha"][k],
                   "chol": d[pre + "chol"][k], "t": t} for k in range(em.K)]
        return em


class DifferenceEmulator:
    """fRn1 as LCDM plus the matched difference:  A_fR(theta5) = A_LCDM(theta5[:4]) + dA(theta5),  dA = A_fR - A_LCDM.

    The training dA comes from the matched simulations (the same model number: the same four LCDM parameters and the same initial
    conditions), so their shared sample variance cancels. dA / A_LCDM at 2-10 h^-1 Mpc grows as |fR0|^0.5, from ~1 % at lg |fR0| = -7 to
    ~16 % at -4.3 (re-check N4); with fr_coord="sqrt" the difference emulator takes s = |fR0|^0.5 = 10^(logf_R0 / 2) in place of
    logf_R0, in the linear mean and in the kernel, so that dA is close to linear in its input and vanishes at s = 0.
    The difference, not the ratio: A is near or below 0 in the exclusion bins (below 2 h^-1 Mpc), where a ratio of A is undefined;
    elsewhere dA = A_LCDM (ratio - 1). A_fR_rows / A_L_rows / E_fR_rows: [cosmology, pair, r] on the same rows as TH5; TH_L, A_L, E_L:
    the LCDM training set of the LCDM emulator."""

    def __init__(self, TH5, A_fR_rows, E_fR_rows, A_L_rows, TH_L, A_L, E_L, K: int, K_lcdm: int = None, fr_coord: str = "log",
                 scaled: bool = False):
        """scaled (re-check N4, route 2): emulate dA / s with s = |fR0|^0.5, of order one across the design; each cosmology's
        errors scale as 1 / s, so its weight in the basis is (s / s_max)^2 and its white noise in the GPs (s_max / s)^2."""
        self.fr_coord, self.scaled = fr_coord, scaled
        self.lcdm = WeightEmulator(TH_L, A_L, E_L, K_lcdm or K)
        if scaled:
            sv = self.s_of(TH5)
            self.diff = WeightEmulator(self.coord(TH5), (A_fR_rows - A_L_rows) / sv[:, None, None], E_fR_rows / sv[:, None, None], K,
                                       row_weight=(sv / sv.max()) ** 2, noise_mult=(sv.max() / sv) ** 2)
        else:
            self.diff = WeightEmulator(self.coord(TH5), A_fR_rows - A_L_rows, E_fR_rows, K)
        self.K = K
        self.variance_fraction = self.diff.variance_fraction

    @staticmethod
    def s_of(th) -> np.ndarray:
        return 10.0 ** (0.5 * np.atleast_2d(np.asarray(th, float))[:, 4])

    def coord(self, th) -> np.ndarray:
        th = np.array(np.atleast_2d(th), float)
        if self.fr_coord == "sqrt":
            th[:, 4] = 10.0 ** (0.5 * th[:, 4])
        return th

    def predict(self, th, K: int = None) -> np.ndarray:
        """K components in both parts (the LCDM part at most its own K)."""
        th = np.atleast_2d(th)
        KL = None if K is None else min(K, self.lcdm.K)
        d = self.diff.predict(self.coord(th), K=K)
        if getattr(self, "scaled", False):
            d = d * self.s_of(th)[:, None, None]
        return self.lcdm.predict(th[:, :4], K=KL) + d

    def hyper(self) -> dict:
        return {"lcdm": self.lcdm.hyper(), "diff": self.diff.hyper()}

    @classmethod
    def from_parts(cls, lcdm: WeightEmulator, diff: WeightEmulator, fr_coord: str = "log", scaled: bool = False) -> "DifferenceEmulator":
        em = cls.__new__(cls)
        em.lcdm, em.diff, em.fr_coord, em.scaled = lcdm, diff, fr_coord, scaled
        em.K, em.variance_fraction = diff.K, diff.variance_fraction
        return em


def save_emulator(path: str, em, K: int, **meta) -> None:
    """One trained emulator in one .npz: 'direct' (a WeightEmulator) or 'diff' (a DifferenceEmulator: lcdm_* and diff_* arrays)."""
    if isinstance(em, DifferenceEmulator):
        arrs = {"target": "diff", "fr_coord": em.fr_coord, "scaled": bool(getattr(em, "scaled", False)), **em.lcdm.to_arrays("lcdm_", min(K, em.lcdm.K)), **em.diff.to_arrays("diff_", K)}
    else:
        arrs = {"target": "direct", **em.to_arrays("", K)}
    np.savez(path, **arrs, **meta)


def load_emulator(path: str):
    """The emulator saved by save_emulator; predict(theta) gives A at the bin centres [n_theta, pair, r]."""
    d = np.load(path)
    if str(d["target"]) == "diff":
        fc = str(d["fr_coord"]) if "fr_coord" in d.files else "log"
        sc = bool(d["scaled"]) if "scaled" in d.files else False
        return DifferenceEmulator.from_parts(WeightEmulator.from_arrays(d, "lcdm_"), WeightEmulator.from_arrays(d, "diff_"), fc, sc)
    return WeightEmulator.from_arrays(d)


def coefficients(A_centres: np.ndarray, BC: np.ndarray) -> np.ndarray:
    """Spline coefficients [pair, p] from A at the bin centres [pair, r]; BC [r, p] the basis at the centres (A = 1 + BC c)."""
    return np.linalg.lstsq(BC, (A_centres - 1.0).T, rcond=None)[0].T


def a_bins(coef: np.ndarray, ops: list) -> np.ndarray:
    """A on the fit bins (the r^2-weighted bin average against xi_ref, point values at the node bins) from the coefficients."""
    out = np.full((coef.shape[0], ops[next(i for i, o in enumerate(ops) if o is not None)][0].shape[0]), np.nan)
    for p, o in enumerate(ops):
        if o is not None and np.all(np.isfinite(coef[p])):
            out[p] = 1.0 + o[0] @ coef[p]
    return out
