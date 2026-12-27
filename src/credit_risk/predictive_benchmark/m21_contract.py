"""M2.1 predictive-benchmark contract. No model fitting lives here."""

from __future__ import annotations

from credit_risk.analytical_dataset.m13_contract import (
    ACCESS_VERSION,
    CALENDAR_VERSION,
    DEVELOPMENT_SCORING_END,
    DEVELOPMENT_SCORING_START,
    DEVELOPMENT_UPDATES,
    EXPOSURE_FIELDS,
    FAMILIES,
    FORBIDDEN_PREDICTOR_FIELDS,
    HISTORICAL_RUN_ID,
    KEY_FIELDS,
    OUTER_ASSESSMENT_CUTOFF,
    PREDICTOR_FIELDS,
    REQUIRED_INDEX_VERSION,
    REQUIRED_M11_DATASET_VERSION,
    REQUIRED_M12_DATASET_VERSION,
    REQUIRED_M12_INTERFACE_VERSION,
    STRATEGIES,
)
from credit_risk.analytical_dataset.m14_contract import RECONCILIATION_VERSION

CONTRACT_VERSION = "m2.1-predictive-contracts-v1"
REQUIRED_ACCESS_VERSION = ACCESS_VERSION
REQUIRED_CALENDAR_VERSION = CALENDAR_VERSION
REQUIRED_RECONCILIATION_VERSION = RECONCILIATION_VERSION
REQUIRED_INDEX_VERSION = REQUIRED_INDEX_VERSION
REQUIRED_M11_DATASET_VERSION = REQUIRED_M11_DATASET_VERSION
REQUIRED_M12_DATASET_VERSION = REQUIRED_M12_DATASET_VERSION
REQUIRED_M12_INTERFACE_VERSION = REQUIRED_M12_INTERFACE_VERSION
HISTORICAL_RUN_ID = HISTORICAL_RUN_ID
DEVELOPMENT_UPDATES = DEVELOPMENT_UPDATES
DEVELOPMENT_SCORING_START = DEVELOPMENT_SCORING_START
DEVELOPMENT_SCORING_END = DEVELOPMENT_SCORING_END
OUTER_ASSESSMENT_CUTOFF = OUTER_ASSESSMENT_CUTOFF
PREDICTOR_FIELDS = PREDICTOR_FIELDS
FORBIDDEN_PREDICTOR_FIELDS = FORBIDDEN_PREDICTOR_FIELDS
KEY_FIELDS = KEY_FIELDS
EXPOSURE_FIELDS = EXPOSURE_FIELDS
FAMILIES = FAMILIES
RESERVED_STRATEGIES = STRATEGIES

N_DEVELOPMENT_UPDATES = 11
N_LAUNCH_MONTH_MEMBERSHIPS = 213
N_SHARED_MONTHS = 84
N_UNIQUE_SCORING_MONTHS = 129

LOGISTIC_SPECIFICATIONS: tuple[str, ...] = ("spline", "linear")
FAMILY_SPECIFICATIONS: dict[str, tuple[str, ...]] = {
    "logistic": LOGISTIC_SPECIFICATIONS,
    "scorecard": ("scorecard",),
    "lightgbm": ("lightgbm",),
}

MAPPING_VARIANTS: tuple[str, ...] = ("raw", "intercept_only", "primary_logistic")
DIAGNOSTIC_MAPPING_VARIANTS: tuple[str, ...] = ("raw", "intercept_only")
PRIMARY_MAPPING_VARIANT = "primary_logistic"

CALIBRATION_SCENARIOS: tuple[str, ...] = (
    "resolved_only",
    "collisions_as_positive",
    "unresolved_as_negative",
    "unresolved_as_positive",
)
PRIMARY_CALIBRATION_SCENARIO = "resolved_only"
SENSITIVITY_CALIBRATION_SCENARIOS: tuple[str, ...] = (
    "collisions_as_positive",
    "unresolved_as_negative",
    "unresolved_as_positive",
)

FAILURE_STAGES: tuple[str, ...] = (
    "base_fit",
    "mapping",
    "diagnostic_mapping",
    "sensitivity_mapping",
    "scoring",
    "coverage",
)

SOURCE_LAUNCH_RULE = "earliest_valid_active_launch"

PREDICTION_KEY_FIELDS: tuple[str, ...] = (
    "run_id",
    "index_version",
    "m11_dataset_version",
    "m12_dataset_version",
    "access_version",
    "calendar_version",
    "contract_version",
    "family",
    "specification",
    "settings_version",
    "settings_digest",
    "seed",
    "candidate_id",
    "update_year",
    "decision_month",
    "loan_identifier",
    "mapping_variant",
    "calibration_scenario",
    "base_ref",
    "mapping_ref",
)

MARGIN_FIELDS: tuple[str, ...] = PREDICTION_KEY_FIELDS + ("raw_margin",)
MAPPED_PREDICTION_FIELDS: tuple[str, ...] = MARGIN_FIELDS + ("predicted_probability",)

ASSESSMENT_OUTCOME_FIELDS: tuple[str, ...] = (
    "loan_identifier",
    "decision_month",
    "outcome_state",
    "binary_label",
    "availability_month",
    "horizon_end_month",
)
