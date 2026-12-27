"""M3.1 synthetic simulation contracts. No fitting and no live artifact I/O."""

from __future__ import annotations

from credit_risk.analytical_dataset.m13_contract import (
    DEVELOPMENT_SCORING_END,
    DEVELOPMENT_SCORING_START,
    FAMILIES,
    OUTER_ASSESSMENT_CUTOFF,
    PREDICTOR_FIELDS,
    STRATEGIES,
)
from credit_risk.predictive_benchmark.m21_contract import FAMILY_SPECIFICATIONS, LOGISTIC_SPECIFICATIONS
from credit_risk.predictive_benchmark.m24_calibration import SAFEGUARD_EPS, SAFEGUARD_VERSION
from credit_risk.predictive_benchmark.m26_calibration import MAPPING_SETTINGS_VERSION, SOLVER_NAME

CONTRACT_VERSION = "m3.1-simulation-contracts-v1"
SEAL_VERSION = "m3.1-replay-seal-v1"
HANDOFF_VERSION = "m2.6-recipe-handoff-v1"
HANDOFF_DIGEST_EXCLUSIONS: tuple[str, ...] = ("content_digest", "output_dir", "frozen_at")

MAPPING_SETTINGS_VERSION = MAPPING_SETTINGS_VERSION
MAPPING_SOLVER = SOLVER_NAME
SAFEGUARD_VERSION = SAFEGUARD_VERSION
SAFEGUARD_EPS = SAFEGUARD_EPS

FAMILIES = FAMILIES
STRATEGIES = STRATEGIES
LOGISTIC_SPECIFICATIONS = LOGISTIC_SPECIFICATIONS
FAMILY_SPECIFICATIONS = FAMILY_SPECIFICATIONS
PREDICTOR_FIELDS = PREDICTOR_FIELDS
DEVELOPMENT_SCORING_START = DEVELOPMENT_SCORING_START
DEVELOPMENT_SCORING_END = DEVELOPMENT_SCORING_END
OUTER_ASSESSMENT_CUTOFF = OUTER_ASSESSMENT_CUTOFF

PRIMARY_ALIASES: tuple[str, ...] = ("RCS-01", "WOE-01", "LGB-04")
SENSITIVITY_ALIASES: tuple[str, ...] = ("LIN-01",)
REPLAY_ALIASES: tuple[str, ...] = PRIMARY_ALIASES + SENSITIVITY_ALIASES
DECLARED_LAUNCHES: tuple[int, ...] = (2008, 2010, 2013, 2016)
SCOPE_CONFIG_FIELDS: tuple[str, ...] = (
    "launches",
    "recipes",
    "specifications",
    "families",
    "schedule",
    "scoring_months",
    "strategies",
)

ALIAS_ROLES: dict[str, str] = {
    "RCS-01": "primary",
    "WOE-01": "primary",
    "LGB-04": "primary",
    "LIN-01": "m3_sensitivity_only",
}
ALIAS_FAMILY: dict[str, str] = {
    "RCS-01": "logistic",
    "LIN-01": "logistic",
    "WOE-01": "scorecard",
    "LGB-04": "lightgbm",
}
ALIAS_SPECIFICATION: dict[str, str] = {
    "RCS-01": "spline",
    "LIN-01": "linear",
    "WOE-01": "scorecard",
    "LGB-04": "lightgbm",
}
HANDOFF_ROLE_KEYS: dict[str, str] = {
    "primary_spline": "RCS-01",
    "primary_scorecard": "WOE-01",
    "primary_lightgbm": "LGB-04",
    "linear_control": "LIN-01",
}

CONTROL_MONTHS = 12
N_JANUARY_UPDATES = 11
N_LAUNCH_YEAR_SLOTS = 18
N_LAUNCH_MONTHS = 213
N_DISTINCT_MONTHS = 129
N_SHARED_MONTHS = 84
N_POST_CONTROL_SLOTS = 165
N_POST_CONTROL_DISTINCT_MONTHS = 117

STATISTICAL_CALIBRATION_FAILURES: tuple[str, ...] = (
    "one_class",
    "constant_score",
    "complete_separation",
    "quasi_complete_separation",
    "nonpositive_slope",
    "nonconvergence",
    "nonfinite_coefficients",
    "singular_information",
    "score_dispersion",
)

PREDICTION_FIELDS: tuple[str, ...] = (
    "loan_identifier",
    "decision_month",
    "launch",
    "family",
    "specification",
    "recipe",
    "strategy",
    "scheduled_update",
    "effective_base_update",
    "effective_mapping_update",
    "preprocessing_ref",
    "base_ref",
    "mapping_ref",
    "raw_margin",
    "predicted_probability",
    "safeguard_version",
)

ASSESSMENT_ADAPTER_NOTE = (
    "M1.3 later assessment keys predictions by launch, family and strategy. "
    "Logistic specifications stay distinct in M3 records and are assessed one "
    "specification at a time through that family field."
)

MEMORY_BOUND = (
    "Active launch/specification/recipe state, one monthly scoring partition "
    "and small metadata. Stream hashes over monthly files. A second pass may "
    "re-read sealed bytes. No replay-wide row list or global loan-key set."
)
UNMEASURED_MEMORY = (
    "Peak RSS, allocator fragmentation and real-data partition sizes remain "
    "unmeasured in this synthetic phase."
)
