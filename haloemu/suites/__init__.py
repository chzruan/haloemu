"""Simulation-suite metadata layers (AbacusSummit and future suites).

The suite layer separates Cosmology -> SimulationSuite -> Simulation
(realization) so parameters are defined once per cosmology and analysis
modules never hard-code them.
"""

from .abacus import (          # noqa: F401
    ABCS_THETA_KEYS,
    Cosmology,
    Realization,
    Simulation,
    SimulationSuite,
    base_suite,
    theta_from_cosmology,
    theta_matrix,
)
