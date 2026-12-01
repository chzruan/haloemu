"""hmf_extrap — high-mass HMF extrapolation (campaign in progress).

Input contract (walled off, per `doc/hmf_extrapolation_spec.md`):

- σ(M) comes ONLY from the tables built by :mod:`.sigma` — the node's
  normalised GLAM IC spectrum (never EH98), box-corrected by the exact
  k-lattice sum, with the realised per-realisation variant from the
  measured z=100 IC power. δ_c = 1.686 constant; ν is always ν_GR.
- Growth is the exact flat matter+Λ integral at the EXACT snapshot
  redshift (snap 137 ⇒ z = 0.2538), never the nominal label.
- The existing ``hmf`` artifact (n(>M) to log10M = 14.7) and its
  consumers are untouched; this package extends, it does not replace.

Status: σ-table library (Prompt 1), fine measurement / ν-attachment
(Prompt 2, :mod:`.measure`), reference forms + Poisson likelihood +
anchored-ratio models (Prompt 3, :mod:`.forms` / :mod:`.likelihood` /
:mod:`.ratio`; design imodels 65–68 excluded from fits by the
2026-09-02 user decision recorded in the spec). Products (§6) arrive
with Prompt 5.
"""

from __future__ import annotations

from . import (  # noqa: F401
    forms,
    fr_growth,
    likelihood,
    measure,
    products,
    ratio,
)

from .sigma import (  # noqa: F401
    DELTA_C,
    SPEC_VERSION,
    build_sigma_tables,
    camb_linear_power,
    growth_factor,
    lattice_multiplicities,
    load_node_power,
    log10m_grid,
    node_labels,
    parse_powerdm_ic,
    read_sigma_table,
    resolve_node,
    sigma2_continuum,
    sigma2_lattice_plus_tail,
    sigma2_realised,
    top_hat_window,
    top_hat_window_derivative,
    write_sigma_table,
)
