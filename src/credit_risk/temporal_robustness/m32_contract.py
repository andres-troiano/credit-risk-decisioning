"""M3.2 temporal replay engine contracts. Synthetic fitting only."""

from __future__ import annotations

from credit_risk.predictive_benchmark.m24_calibration import SAFEGUARD_EPS, SAFEGUARD_VERSION
from credit_risk.predictive_benchmark.m26_calibration import MAPPING_SETTINGS_VERSION, SOLVER_NAME
from credit_risk.temporal_robustness.m31_contract import (
    ALIAS_FAMILY,
    ALIAS_ROLES,
    ALIAS_SPECIFICATION,
    PRIMARY_ALIASES,
    REPLAY_ALIASES,
    SENSITIVITY_ALIASES,
)

ENGINE_VERSION = "m3.2-temporal-replay-engine-v1"
HANDOFF_VERSION = "m2.6-recipe-handoff-v1"

MAPPING_SETTINGS_VERSION = MAPPING_SETTINGS_VERSION
MAPPING_SOLVER = SOLVER_NAME
SAFEGUARD_VERSION = SAFEGUARD_VERSION
SAFEGUARD_EPS = SAFEGUARD_EPS

PRIMARY_ALIASES = PRIMARY_ALIASES
SENSITIVITY_ALIASES = SENSITIVITY_ALIASES
REPLAY_ALIASES = REPLAY_ALIASES
ALIAS_FAMILY = ALIAS_FAMILY
ALIAS_SPECIFICATION = ALIAS_SPECIFICATION
ALIAS_ROLES = ALIAS_ROLES

# Frozen before any direct-fit comparison.
MARGIN_ATOL = 1e-12
MAPPING_ATOL = 1e-12
PROBABILITY_ATOL = 1e-12

MEMORY_BOUND = (
    "Active fitted pipelines and mappings, one monthly scoring partition "
    "and small history metadata. Historical heavyweight objects are retained "
    "only while a launch still needs the original or current base. No "
    "replay-wide loan rows or assessment results."
)
