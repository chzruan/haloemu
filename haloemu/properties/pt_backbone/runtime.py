# Copied from ptbackbone ptbb/emu/runtime.py (commit 94ce26b, sha256 0e782fa76e41d4e6425ba0a8fc3c1ebb03b06633c76841e8b3a315ad547d76f8) for haloemu's pt threshold emulators
# (haloemu/properties/pt_backbone/runtime.py). Only the import lines marked below were changed (relative
# imports inside this subpackage); nothing else was edited. Origin: ptbackbone.
# Replaces the copy of commit 885308e (sha256 6df3e3580cd64aea64e196f6e460afc2c3f846f880cdee5c60c851e95897496c) made on 2026-11-05: lpt_tables(logfR0=...) and a 5-entry theta in runtime_inputs (the Hu-Sawicki f(R) linear growth of theory_mg_growth); the LCDM path is unchanged.
"""Runtime inputs of the FINAL ptbackbone emulators at an arbitrary LCDM cosmology (the haloemu integration,
reports/HANDOFF_haloemu_integration.md, steps 1-4 of the runtime pipeline).

theta = (Omega_m, h, n_s, S_8), z = 0.25 (z_exact = 0.25384, snapshot 137 of the DEGRACE boxes):
  1. ``linear_pk(theta)``: the z = 0 linear P(k) as GLAM's initial conditions had it. CAMB (python camb; the design
     tables came from the Fortran CAMB "Nov13"/"Feb15" of mg_glam/ICs/CAMB/camb_kmouflage_nov2013) with the DEGRACE IC
     settings (``camb_params``; generate_camb_params.py of the design: ombh2 = 0.0224, omnuh2 = 0.00064 in one massive
     neutrino, N_eff 3.046, T_CMB 2.7255, Y_He 0.2453, flat, w = -1, n_s of the design, A_s irrelevant; CAMB's Hubble
     constant is h_CAMB = sqrt(h^2 + omnuh2 / Omega_m) and omch2 = Omega_m h_CAMB^2 - ombh2 - omnuh2, so that the
     N-body box has Omega_m with h; the design theta carries the N-body h), on CAMB's output grid
     k_i = 1e-4 exp(0.02 i) h/Mpc, then the spectral SHAPE normalised like the GLAM IC setup (PMP2init.f90:
     Sn = sigma_8^2 / I8 with GLAM's own I8 integral, ``glam_normalise``; the convention of halocat.sigma, with which
     the design PkTable_normalised.dat files were made) to sigma_8 = S_8 sqrt(0.3 / Omega_m).
  2. ``lpt_tables(theta, k, pk)``: LCDM growth (no radiation) to z_exact, the velocileptors one-loop LPT tables
     (ptbb.theory.lpt, kmax 5, nk 250), the lattice (finite periodic box L = 1024, NMAX 16) correction of the linear
     pieces (ptbb.theory.lattice) and the linear-theory anchors (ptbb.theory.linear), exactly as
     scripts/m4_model_tables.py wrote <data_root>/theory/glam_lcdm_m{m}/z0.25/lpt_tables.h5 (groups full, lattice,
     linear).
  3. ``xi_tables(tab, edges)``: the r^2-weighted bin averages T [5, 5, nr], C [nr] of the lattice Xi00 tables on the
     emulator's r grid (scripts/g_mgrid.py ``tables`` / ``binavg``; ``EMULATOR_R_EDGES``);
     ``vel_tables(tab, edges)``: the velocity-moment emulator's tables (scripts/g_mgrid_vel.py ``tables``: T, CT, the
     one-loop constants at r_Z = 300, u = aHf, sigma_u^2 and the linear dispersions).
  4. ``nu_of_bins(lgm, theta, k, pk)``: peak heights of the bins' mean masses (ptbb.emu.core.nu_bins);
     ``mean_lgm_in_bins(log10M, n_cum, edges)``: the number-weighted mean lg M per bin from a cumulative mass
     function n(>= M) (haloemu's strict HMF at runtime; in training the catalogues' means).
  ``runtime_inputs(theta, lgm, edges)`` chains 1-4 into the arguments of ptbb.emu.final.predict_xi / predict_vel.

FILES TO COPY WITH THIS MODULE (relative imports: keep the layout <pkg>/emu/runtime.py, <pkg>/theory/{linear,lpt,
lattice}.py with (empty) __init__.py files in <pkg>, <pkg>/emu and <pkg>/theory):
  ptbb/theory/linear.py    numpy, scipy (scipy.integrate.quad; scipy.ndimage only for the diagnostic bao_damping)
  ptbb/theory/lpt.py       numpy, scipy (scipy.signal), velocileptors 3.1 (LPT.gaussian_streaming_model_fftw,
                           Utils.loginterp; velocileptors needs pyfftw)
  ptbb/theory/lattice.py   numpy
  this module              numpy, camb (1.6.5 here; velocileptors and h5py are not imported here)
The emulators themselves (ptbb/emu/final.py with ptbb/emu/core.py, ptbb/emu/velpt.py, ptbb/fit/core.py: numpy, scipy)
read the artifacts reports/{EMU_mgrid,EMU_vel}/final_emulator.pkl. Nothing here reads config.yaml, halocat or the
data root: every constant is an argument with the production default.
"""
from __future__ import annotations

import time

import numpy as np

from .theory_lattice import binned_deltas, deltas, table_delta  # haloemu: relative import
from .theory_linear import E, LinearTheory, growth, growth_rate  # haloemu: relative import
from .theory_lpt import MOMENTS, LPTTables  # haloemu: relative import

# ---------------------------------------------------------------- production constants (config.yaml of the training)
Z_EXACT = 0.25384                 # snapshot 137: a = 0.79755 (DESI_MGx100/snapnum_to_z.txt)
BOX_SIZE = 1024.0                 # h^-1 Mpc
KMAX_LPT, NK_LPT = 5.0, 250       # velocileptors settings of S2 / M4
NMAX_LATTICE = 16                 # lattice modes |n| <= NMAX (M0)
R_Z = 300.0                       # radius of the one-loop constants of the velocity backbone (g_mgrid_vel.py)
RHO_CRIT = 2.775e11               # (Msun/h) (Mpc/h)^-3, as ptbb.emu.core (halocat quotes 2.77536627e11)
DELTA_C = 1.686
# DEGRACE IC CAMB settings (mg_glam/ICs/CAMB/camb_kmouflage_nov2013/hmf_DurMun/generate_camb_params.py and the
# resolved *_params.ini of the design; the fiducial's own ini differs: see FIDUCIAL_CAMB_OVERRIDES)
DEGRACE_CAMB = {"ombh2": 0.0224, "omnuh2": 0.00064, "nnu": 3.046, "num_massive_neutrinos": 1, "TCMB": 2.7255,
                "YHe": 0.2453, "As": 2.142e-9, "omk": 0.0, "reionization": False,
                "k_per_logint": 0,          # python camb's optimised sampling; the Fortran run used 5 (see the report)
                "minkh": 1e-4, "dlnkh": 0.02, "npoints": 691,      # CAMB's matterpower grid to k = 98.7 h/Mpc
                "kmax_factor": 1.02}        # CAMB Transfer.kmax = kmax_factor x (last k) x h_CAMB  [Mpc^-1]
# the GR fiducial's IC table (DESI_MGx100: the Planck15 ini of mg_glam/ICs/ICs/p15): h_CAMB = h = 0.6774 (no
# neutrino shift), ombh2 0.0223, omch2 0.1188 (Omega_m = 0.308889), omnuh2 0.00064; its table was used by the
# training as CAMB wrote it (A_s-normalised, sigma_8 = 0.8160) and GLAM normalised it to 0.8159 at IC time.
FIDUCIAL_CAMB_OVERRIDES = {"H0": 67.74, "ombh2": 0.0223, "omch2": 0.1188}
# GLAM's sigma_8 normalisation (PMP2init.f90 Ptophat; halocat.sigma.glam_sigma8_shape_integral)
GLAM_SIGMA8_RADIUS, GLAM_SIGMA8_K_MIN, GLAM_SIGMA8_LOW_K_SWITCH, GLAM_SIGMA8_K_MAX = 8.0, 1.0e-5, 1.0e-4, 5.0e1


def emulator_r_edges():
    """The 53 edges of the xi_hh / velocity emulators' r grid (52 bins): log bins (0.057 dex) on [0.5, 20], 2.5 h^-1 Mpc
    to 30, 5 h^-1 Mpc to 130 (ptbb.config.r_edges rebinned by 2 on [30, 130]; reports/G_mgrid_rebin2 'edges')."""
    return np.concatenate([np.geomspace(0.5, 20.0, 29)[:-1], 20.0 + 2.5 * np.arange(4), 30.0 + 5.0 * np.arange(21)])


def s1_r_edges():
    """The 81 native S1 measurement edges (80 bins): the log bins to 20, then 2.5 h^-1 Mpc to 150 (ptbb.config.r_edges)."""
    return np.concatenate([np.geomspace(0.5, 20.0, 29)[:-1], 20.0 + 2.5 * np.arange(53)])


EMULATOR_R_EDGES = emulator_r_edges()


# ---------------------------------------------------------------- 1. linear P(k) at z = 0 as GLAM's ICs had it
def camb_params(theta, *, ombh2=DEGRACE_CAMB["ombh2"], omnuh2=DEGRACE_CAMB["omnuh2"], overrides=None):
    """The CAMB cosmology of the DEGRACE IC for theta: H0 = 100 sqrt(h^2 + omnuh2 / Omega_m), omch2 = Omega_m
    (H0/100)^2 - ombh2 - omnuh2, n_s, and the target sigma_8 = S_8 sqrt(0.3 / Omega_m). `overrides` (H0, ombh2, omch2,
    omnuh2, ns) replace the derived values, e.g. FIDUCIAL_CAMB_OVERRIDES for the GR fiducial's own ini."""
    om, h, ns, s8 = (float(x) for x in theta)
    h_camb = np.sqrt(h**2 + omnuh2 / om)
    p = {"H0": 100.0 * h_camb, "ombh2": ombh2, "omnuh2": omnuh2, "omch2": om * h_camb**2 - ombh2 - omnuh2, "ns": ns,
         "sigma8": s8 * np.sqrt(0.3 / om)}
    if overrides:
        p.update({k: float(v) for k, v in overrides.items()})
    p["Omega_m_camb"] = (p["ombh2"] + p["omch2"] + p["omnuh2"]) / (p["H0"] / 100) ** 2
    return p


def camb_pk(theta, *, settings=None, overrides=None):
    """CAMB's linear total-matter P(k) at z = 0 (A_s-normalised, (Mpc/h)^3 against k/h) on the DEGRACE output grid
    k_i = minkh exp(dlnkh i), i < npoints. Returns (k, P, info); info has the CAMB cosmology and its sigma_8."""
    import camb
    s = dict(DEGRACE_CAMB)
    if settings:
        s.update(settings)
    cp = camb_params(theta, ombh2=s["ombh2"], omnuh2=s["omnuh2"], overrides=overrides)
    pars = camb.CAMBparams()
    # set_cosmology takes the neutrino mass; invert its omnuh2(mnu) so that pars.omnuh2 is the ini's value
    mnu = cp["omnuh2"] * camb.constants.neutrino_mass_fac * (camb.constants.COBE_CMBTemp / s["TCMB"]) ** 3 \
        / (max(s["nnu"], camb.constants.default_nnu) / 3.0) ** 0.75
    pars.set_cosmology(H0=cp["H0"], ombh2=cp["ombh2"], omch2=cp["omch2"], omk=s["omk"], mnu=mnu, nnu=s["nnu"],
                       num_massive_neutrinos=s["num_massive_neutrinos"], TCMB=s["TCMB"], YHe=s["YHe"],
                       standard_neutrino_neff=max(s["nnu"], camb.constants.default_nnu))
    if abs(pars.omnuh2 - cp["omnuh2"]) > 1e-12:
        raise RuntimeError(f"camb omnuh2 {pars.omnuh2} != {cp['omnuh2']}")
    pars.InitPower.set_params(As=s["As"], ns=cp["ns"])
    pars.Reion.Reionization = bool(s["reionization"])
    pars.WantCls = False
    k = s["minkh"] * np.exp(s["dlnkh"] * np.arange(int(s["npoints"])))
    pars.set_matter_power(redshifts=[0.0], kmax=s["kmax_factor"] * k[-1] * cp["H0"] / 100.0,
                          k_per_logint=int(s["k_per_logint"]), nonlinear=False, silent=True)
    res = camb.get_results(pars)
    kh, _, pk = res.get_matter_power_spectrum(minkh=k[0], maxkh=k[-1], npoints=k.size)
    if not np.allclose(kh, k, rtol=1e-10):
        raise RuntimeError("camb returned a different k grid")
    info = {"camb_version": camb.__version__, **cp, "sigma8_camb_As": float(res.get_sigma8_0()),
            "mnu_eV": mnu, "settings": s}
    return k, np.asarray(pk[0], dtype=np.float64), info


def _top_hat(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    small = np.abs(x) < 1e-3
    xs = x[small]
    out[small] = 1.0 - xs**2 / 10.0 + xs**4 / 280.0 - xs**6 / 15120.0
    xl = x[~small]
    out[~small] = 3.0 * (np.sin(xl) - xl * np.cos(xl)) / xl**3
    return out


def glam_sigma8_shape_integral(k, power, quadrature_order=16):
    """GLAM's unnormalised Ptophat integral I8 = int_1e-5^50 k^2 P(k) W_TH^2(8 k) dk, P linearly interpolated in k
    between the table rows, P(k_min) k / k_min below the table, P(k_max) (k_max / k)^3 above it, and the source's
    k^3 branch below 1e-4 (PMP2init.f90). Verbatim halocat.sigma.glam_sigma8_shape_integral."""
    k, power = np.asarray(k, dtype=np.float64), np.asarray(power, dtype=np.float64)
    order = int(quadrature_order)
    table_boundaries = k[(k > GLAM_SIGMA8_LOW_K_SWITCH) & (k < GLAM_SIGMA8_K_MAX)]
    high_start = max(float(k[-1]), GLAM_SIGMA8_LOW_K_SWITCH)
    if high_start < GLAM_SIGMA8_K_MAX:
        half_period = np.pi / GLAM_SIGMA8_RADIUS
        n_high = max(1, int(np.ceil((GLAM_SIGMA8_K_MAX - high_start) / half_period)))
        high_boundaries = np.linspace(high_start, GLAM_SIGMA8_K_MAX, n_high + 1)[1:-1]
    else:
        high_boundaries = np.empty(0, dtype=np.float64)
    boundaries = np.unique(np.concatenate(([GLAM_SIGMA8_LOW_K_SWITCH], table_boundaries, high_boundaries,
                                           [GLAM_SIGMA8_K_MAX])))
    nodes, weights = np.polynomial.legendre.leggauss(order)
    lower, upper = boundaries[:-1, None], boundaries[1:, None]
    samples = 0.5 * (lower + upper) + 0.5 * (upper - lower) * nodes
    sample_power = np.interp(samples.ravel(), k, power).reshape(samples.shape)
    below, above = samples < k[0], samples >= k[-1]
    sample_power[below] = power[0] * samples[below] / k[0]
    sample_power[above] = power[-1] * (k[-1] / samples[above]) ** 3
    window = _top_hat(GLAM_SIGMA8_RADIUS * samples)
    interval_integrals = 0.5 * (upper - lower) * np.sum(weights * samples**2 * sample_power * window**2, axis=1,
                                                       keepdims=True)
    low_k_integral = (GLAM_SIGMA8_LOW_K_SWITCH**4 - GLAM_SIGMA8_K_MIN**4) / 4.0
    return float(low_k_integral + np.sum(interval_integrals))


def glam_normalise(k, p_shape, sigma8):
    """P_lin = 2 pi^2 (sigma8^2 / I8) P_shape (GLAM's Sn; halocat.sigma.normalize_glam_ic_power). Returns (P, multiplier)."""
    mult = 2.0 * np.pi**2 * float(sigma8) ** 2 / glam_sigma8_shape_integral(k, p_shape)
    return np.asarray(p_shape, dtype=np.float64) * mult, float(mult)


def linear_pk(theta, *, settings=None, overrides=None, return_info=False):
    """The z = 0 linear P(k) of GLAM's initial conditions at theta: camb_pk shape, GLAM-normalised to
    sigma_8 = S_8 sqrt(0.3 / Omega_m) (k in h/Mpc, P in (Mpc/h)^3). With return_info also the CAMB record."""
    k, p, info = camb_pk(theta, settings=settings, overrides=overrides)
    pk, mult = glam_normalise(k, p, info["sigma8"])
    info.update({"glam_multiplier": mult, "sigma8_target": info["sigma8"]})
    return (k, pk, info) if return_info else (k, pk)


# ---------------------------------------------------------------- 2. growth, LPT and lattice tables
def growth_factors(omega_m, z=Z_EXACT):
    """(D(a)/D(1), f, aH [km/s per h^-1 Mpc], a) of flat LCDM without radiation (ptbb.theory.linear)."""
    om, ol, a = float(omega_m), 1.0 - float(omega_m), 1.0 / (1.0 + z)
    return growth(a, om, ol) / growth(1.0, om, ol), growth_rate(a, om, ol), 100.0 * a * E(a, om, ol), a


def lpt_tables(theta, k, pk, *, z=Z_EXACT, kmax=KMAX_LPT, nk=NK_LPT, nmax=NMAX_LATTICE, box_size=BOX_SIZE,
               threads=1, s1_edges=None, timing=None, logfR0=None):
    """The tables of lpt_tables.h5 for theta from the z = 0 linear P(k): P_L(z) = P(k) [D(a)/D(1)]^2, then
    LPTTables (full), the lattice correction T_lattice = T_full + Delta T_lin (CT unchanged) and the linear anchors.
    Returns {'r', 'full': {'T': {n: [5, 5, nr]}, 'CT': {c: [nr]}}, 'lattice': {...}, 'linear': {'r', 'xi', 'xibar',
    'psi_r', 'psi_perp', 'sigma_u2'}, 'cosmology': {...}, 'settings': {...}}; with s1_edges (the 81 S1 edges) also
    the r^2-weighted bin averages 'T_binavg_S1', 'CT_binavg_S1' of both groups (lattice: with binned_deltas).
    logfR0 (EMU_thr, 2026-11-07; the fRn1 runtime path): the Hu-Sawicki n = 1 LINEAR growth of ptbb.theory.mg_growth
    in the input spectrum, P_L(k, z) = P(k) [D(a)/D(1)]^2 [D_fR(k, a) / D_LCDM(a)]^2, exactly as
    scripts/m4_model_tables.py --growth fR wrote the glam_frn1_m<m>_fRgrowth / glam_fid_f5_fRgrowth tables (the linear
    anchors and the lattice correction from the same P_L(z); f, aH the LCDM scalars; only the Xi00 tables are
    consistent with the scale-dependent growth, the velocity tables are not). None (default): the LCDM path unchanged."""
    om = float(theta[0])
    ol = 1.0 - om
    k, pk = np.asarray(k, dtype=np.float64), np.asarray(pk, dtype=np.float64)
    D, f, aH, a = growth_factors(om, z)
    u = aH * f
    t = {} if timing is None else timing
    t0 = time.time()
    if logfR0 is not None:
        from .theory_mg_growth import Z_INIT, fr_growth_table, ratio_on  # haloemu: relative import
        gt = fr_growth_table(om, float(logfR0), z)
        Dk = ratio_on(k, gt)
        plz = pk * D**2 * Dk**2
        t["fr_growth"] = time.time() - t0
        t0 = time.time()
    else:
        Dk, plz = None, pk * D**2
    T = LPTTables(k, plz, f, aH, kmax=kmax, nk=nk, threads=threads)
    t["lpt"] = time.time() - t0
    t0 = time.time()
    lt = LinearTheory(None, om, ol, z, pk_table=(k, plz), pk_at_z=True) if logfR0 is not None else LinearTheory(None, om, ol, z, pk_table=(k, pk))
    t["linear"] = time.time() - t0
    t0 = time.time()
    dfull, sig_def = deltas(lt, T.r, box_size, nmax)
    Dfull = table_delta(dfull, u)
    t["lattice"] = time.time() - t0
    out = {"r": T.r.copy(),
           "full": {"T": {n: T.T[n].copy() for n in MOMENTS}, "CT": {c: v.copy() for c, v in T.CT.items()}},
           "lattice": {"T": {n: T.T[n] + Dfull[n] for n in MOMENTS}, "CT": {c: v.copy() for c, v in T.CT.items()}},
           "linear": {q: getattr(lt, q).copy() for q in ("r", "xi", "xibar", "psi_r", "psi_perp")},
           "cosmology": {"Omega_m": om, "Omega_L": ol, "z": z, "a": a, "D_ratio": D, "f": f, "aH": aH, "aHf": u,
                         "sigma_u2": lt.sigma_u2, "sigma_u2_lattice_deficit": sig_def / lt.sigma_u2,
                         "growth": "lcdm" if logfR0 is None else "fR", "logf_R0": None if logfR0 is None else float(logfR0),
                         **({} if logfR0 is None else {"z_init": float(Z_INIT), "D_ratio_fR_at_k_0.1_0.3_1": [float(ratio_on(kk, gt)) for kk in (0.1, 0.3, 1.0)]})},
           "settings": {**T.settings, "nmax": nmax, "box_size": box_size, "threads": threads}}
    out["linear"]["sigma_u2"] = lt.sigma_u2
    if s1_edges is not None:
        t0 = time.time()
        edges = np.asarray(s1_edges, dtype=np.float64)
        dbin, _ = binned_deltas(lt, edges, box_size, nmax)
        Dbin = table_delta(dbin, u)
        out["full"]["T_binavg_S1"] = {n: T.binavg(edges, T.T[n]) for n in MOMENTS}
        out["lattice"]["T_binavg_S1"] = {n: out["full"]["T_binavg_S1"][n] + Dbin[n] for n in MOMENTS}
        out["full"]["CT_binavg_S1"] = {c: T.binavg(edges, v) for c, v in T.CT.items()}
        out["lattice"]["CT_binavg_S1"] = {c: v.copy() for c, v in out["full"]["CT_binavg_S1"].items()}
        t["s1_binning"] = time.time() - t0
    return out


# ---------------------------------------------------------------- 3. the emulators' bin-averaged tables
def binavg(r, arr, edges):
    """r^2-weighted averages of arr (..., nr) on r over the bins of edges (41-point trapezoid per bin; the training's
    g_mgrid.py / g_mgrid_vel.py binavg, which is LPTTables.binavg)."""
    out = np.empty(arr.shape[:-1] + (len(edges) - 1,))
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        x = np.linspace(lo, hi, 41)
        w = x**2 / np.trapezoid(x**2, x)
        out[..., i] = np.trapezoid(np.apply_along_axis(lambda y: np.interp(x, r, y), -1, arr) * w, x, axis=-1)
    return out


def xi_tables(tab, edges=EMULATOR_R_EDGES):
    """(T [5, 5, nr], C [nr]) of the xi_hh emulator: the lattice Xi00 table and its counterterm, bin-averaged
    (scripts/g_mgrid.py tables; model xi = beta T beta + alpha C - 1)."""
    return binavg(tab["r"], tab["lattice"]["T"]["Xi00"], edges), binavg(tab["r"], tab["lattice"]["CT"]["Xi00"], edges)


def vel_tables(tab, edges=EMULATOR_R_EDGES, r_z=R_Z):
    """The velocity-moment emulator's PT inputs (scripts/g_mgrid_vel.py tables; ptbb.emu.velpt.model_tables order):
    {'T00', 'C00' (xi_tables), 'T': {Xi10, Xi20, Xi02}, 'CT': {Xi10, Xi20_s0, Xi20_s2, Xi02_s0, Xi02_s2} bin-averaged,
    'inf': the lattice tables at r_z (T00, T20, T02 [5, 5], C00) with the linear dispersions there (lin20, lin02) and
    'r': r_z, 'u' = aHf, 'su2' = sigma_u^2, 'lin': {c20, c02} the bin-averaged linear dispersions 2 u^2 (sigma_u^2 - psi)}."""
    r, lat, lin = tab["r"], tab["lattice"], tab["linear"]
    u, su2 = float(tab["cosmology"]["aHf"]), float(lin["sigma_u2"])
    if not (lin["r"][-1] >= r_z and r[-1] >= r_z):
        raise ValueError("r_z lies outside the tables")
    T00, C00 = xi_tables(tab, edges)
    T = {n: binavg(r, lat["T"][n], edges) for n in ("Xi10", "Xi20", "Xi02")}
    CT = {c: binavg(r, lat["CT"][c], edges) for c in ("Xi10", "Xi20_s0", "Xi20_s2", "Xi02_s0", "Xi02_s2")}
    at = lambda t: np.array([[np.interp(r_z, r, t[i, j]) for j in range(5)] for i in range(5)])  # noqa: E731
    inf = {"T00": at(lat["T"]["Xi00"]), "T20": at(lat["T"]["Xi20"]), "T02": at(lat["T"]["Xi02"]),
           "C00": float(np.interp(r_z, r, lat["CT"]["Xi00"])), "r": float(r_z),
           "lin20": 2 * u**2 * (su2 - np.interp(r_z, lin["r"], lin["psi_r"])),
           "lin02": 2 * u**2 * (su2 - np.interp(r_z, lin["r"], lin["psi_perp"]))}
    lin_b = {"c20": binavg(lin["r"], 2 * u**2 * (su2 - lin["psi_r"]), edges),
             "c02": binavg(lin["r"], 2 * u**2 * (su2 - lin["psi_perp"]), edges)}
    return {"T00": T00, "C00": C00, "T": T, "CT": CT, "inf": inf, "u": u, "su2": su2, "lin": lin_b}


# ---------------------------------------------------------------- 4. peak heights and mean masses
def nu_of_bins(lgm, theta, k, pk, *, z=Z_EXACT, rho_crit=RHO_CRIT, delta_c=DELTA_C):
    """nu = delta_c / sigma(M, z) of the masses 10^lgm (Lagrangian top hat of the mean density Omega_m rho_crit;
    sigma from the z = 0 P(k) by the trapezoid rule on its k grid, times D(a)/D(1)); ptbb.emu.core.nu_bins with the
    table as an argument."""
    om = float(theta[0])
    k, pk = np.asarray(k, dtype=np.float64), np.asarray(pk, dtype=np.float64)
    Dz = growth_factors(om, z)[0]
    Rl = (3 * 10.0 ** np.asarray(lgm, dtype=np.float64) / (4 * np.pi * rho_crit * om)) ** (1 / 3)
    x = np.outer(Rl, k)
    W = 3 * (np.sin(x) - x * np.cos(x)) / x**3
    return delta_c / (np.sqrt(np.trapezoid(k**2 * pk * W**2, k, axis=1) / (2 * np.pi**2)) * Dz)


def mean_lgm_in_bins(log10M, n_cum, edges, *, top=15.5, dlg=1e-3):
    """Number-weighted mean lg M per bin [edges[i], edges[i+1]) of a cumulative mass function n(>= M) tabulated at
    log10M (ln n interpolated linearly in lg M; the last bin's upper edge is replaced by `top` when it lies above the
    table's last point or is the open edge, and n(> top) = 0 beyond the table). By parts,
        <lg M> = [lo n(lo) - hi n(hi) + int_lo^hi n(x) dx] / [n(lo) - n(hi)],
    integrated on a dlg grid. Returns lgm [nbins]."""
    x0 = np.asarray(log10M, dtype=np.float64)
    n0 = np.asarray(n_cum, dtype=np.float64)
    if np.any(n0 <= 0) or np.any(np.diff(n0) >= 0):
        raise ValueError("n(>= M) must be positive and strictly decreasing")
    ln_n = np.log(n0)
    edges = np.asarray(edges, dtype=np.float64).copy()
    if edges[-1] > x0[-1]:
        edges[-1] = float(top)

    def n_of(x):
        x = np.asarray(x, dtype=np.float64)
        n = np.exp(np.interp(x, x0, ln_n))
        return np.where(x > x0[-1], 0.0, n)

    out = np.empty(edges.size - 1)
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        if lo < x0[0] - 1e-9:
            raise ValueError(f"bin edge {lo} below the tabulated masses")
        x = np.linspace(lo, hi, int(np.ceil((hi - lo) / dlg)) + 1)
        n = n_of(x)
        out[i] = (lo * n[0] - hi * n[-1] + np.trapezoid(n, x)) / (n[0] - n[-1])
    return out


# ---------------------------------------------------------------- everything at once
def runtime_inputs(theta, lgm, edges=EMULATOR_R_EDGES, *, k=None, pk=None, tab=None, z=Z_EXACT, kmax=KMAX_LPT,
                   nk=NK_LPT, nmax=NMAX_LATTICE, box_size=BOX_SIZE, r_z=R_Z, threads=1, camb_settings=None,
                   camb_overrides=None, logfR0=None):
    """The arguments of ptbb.emu.final.predict_xi(S, theta, lgm, nu, T, C) and predict_vel(S, theta, lgm, nu, u, su2,
    T00, C00, T, CT, inf) at theta for the bins' mean masses lgm: {'theta', 'lgm', 'nu', 'T', 'C', 'vel': vel_tables,
    'k', 'pk', 'tables', 'timing'}. k, pk (the z = 0 linear P(k)) and tab (lpt_tables) are computed when not given.
    theta may carry a fifth entry logf_R0 (the fRn1 design), or logfR0 may be given (both: they must agree): the tables
    then take the f(R) linear growth (lpt_tables), 'vel' is None (the velocity tables are not consistent with f(k)) and
    'growth' is 'fR'; CAMB and nu use the first four entries ('theta_camb'; 'theta' is returned as given). With `tab`
    given, its growth mode and logf_R0 must match the request."""
    theta_in = np.asarray(theta, dtype=np.float64)
    if theta_in.size == 5:
        if logfR0 is not None and abs(float(theta_in[4]) - float(logfR0)) > 1e-12:
            raise ValueError(f"theta[4] = {theta_in[4]} and logfR0 = {logfR0} disagree")
        logfR0 = float(theta_in[4])
    theta = theta_in[:4]
    if tab is not None:
        tg = tab.get("cosmology", {}).get("growth", "lcdm")
        if (tg == "fR") != (logfR0 is not None) or (logfR0 is not None and abs(float(tab["cosmology"].get("logf_R0")) - float(logfR0)) > 1e-12):
            raise ValueError(f"the given tables have growth {tg!r} (logf_R0 {tab['cosmology'].get('logf_R0')}) but logfR0 = {logfR0} was requested")
    timing = {}
    if k is None or pk is None:
        t0 = time.time()
        k, pk, info = linear_pk(theta, settings=camb_settings, overrides=camb_overrides, return_info=True)
        timing["camb"] = time.time() - t0
    else:
        info = None
    if tab is None:
        tab = lpt_tables(theta, k, pk, z=z, kmax=kmax, nk=nk, nmax=nmax, box_size=box_size, threads=threads,
                         timing=timing, logfR0=logfR0)
    t0 = time.time()
    T, C = xi_tables(tab, edges)
    # the velocity tables are built with the LCDM scalar f and are NOT consistent with the scale-dependent f(R) growth
    # (lpt_tables docstring): in fR mode they are not returned
    vel = None if logfR0 is not None else vel_tables(tab, edges, r_z)
    timing["binning"] = time.time() - t0
    nu = nu_of_bins(lgm, theta, k, pk, z=z)
    return {"theta": theta_in, "theta_camb": theta, "logf_R0": logfR0, "growth": "fR" if logfR0 is not None else "lcdm",
            "lgm": np.asarray(lgm, dtype=np.float64), "nu": nu, "T": T, "C": C, "vel": vel,
            "k": k, "pk": pk, "pk_info": info, "tables": tab, "timing": timing}
