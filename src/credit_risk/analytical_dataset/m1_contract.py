"""M1 analytical-dataset contract. M1.1 owns the first three objects only."""

from __future__ import annotations

from credit_risk.feasibility.m02_contract import (
    PINNED_ACCEPTED_PATH,
    PINNED_ENTRY_MAX,
    PINNED_ENTRY_MIN,
    PINNED_INDEX_VERSION,
    PINNED_N_INDEX,
    PINNED_PRETEST_CUTOFF,
    PINNED_RUN_ID,
)
from credit_risk.feasibility.m03_contract import (
    ENTRY_STATES,
    EXCLUSION_REASONS,
    PENDING_REASONS,
    WATERFALL_STEPS,
)

DATASET_VERSION = "m1.1-entries-v1.1"
REQUIRED_INDEX_VERSION = PINNED_INDEX_VERSION
HISTORICAL_RUN_ID = PINNED_RUN_ID
ACCEPTED_M0_PATH = PINNED_ACCEPTED_PATH
DEVELOPMENT_ENTRY_MIN = PINNED_ENTRY_MIN
DEVELOPMENT_ENTRY_MAX = PINNED_ENTRY_MAX
PRETEST_CUTOFF = PINNED_PRETEST_CUTOFF
HISTORICAL_INDEX_COUNT = PINNED_N_INDEX

ENTRY_AUDIT_FIELDS: tuple[str, ...] = (
    "index_version",
    "run_id",
    "dataset_version",
    "loan_identifier",
    "entry_month",
    "disposition",
    "exclusive_reason",
    "source_vintage",
    "flag_inconsistent_key_or_month",
    "flag_unlinked_origination",
    "flag_conflicting_first_records",
    "flag_duplicate_first_month_rows",
    "flag_inactive_at_entry",
    "flag_missing_or_unparseable_upb",
    "flag_nonpositive_entry_upb",
    "flag_status_00",
    "flag_status_not_00",
    "flag_unknown_or_missing_status",
    "flag_modified_current",
    "flag_modified_prior",
    "flag_modification_unrecognized",
    "flag_pre_first_payment",
    "flag_first_payment_same_month",
    "flag_delayed_entry",
    "flag_missing_first_payment",
    "flag_malformed_dates",
    "flag_age_missing_or_invalid",
    "flag_age_exception",
    "flag_age_le_6",
    "flag_contractual_age_mismatch",
    "flag_ltv_outside_vintage_range",
    "flag_ltv_outside_documented_domain",
    "flag_disclosure_regime_unknown",
    "flag_borrower_count_unexpected_encoding",
)

CANDIDATE_FIELDS: tuple[str, ...] = (
    "index_version",
    "run_id",
    "dataset_version",
    "loan_identifier",
    "decision_month",
    "entry_upb",
    "age_at_most_six",
)

ESTIMATOR_FIELDS: tuple[str, ...] = (
    "classic_fico",
    "original_ltv",
    "original_dti",
    "original_principal",
    "contractual_rate",
    "original_term",
    "loan_purpose",
    "occupancy_status",
    "borrower_count",
    "entry_age",
)

FEATURE_KEY_FIELDS: tuple[str, ...] = (
    "index_version",
    "run_id",
    "dataset_version",
    "loan_identifier",
    "decision_month",
)

FEATURE_FIELDS: tuple[str, ...] = FEATURE_KEY_FIELDS + ESTIMATOR_FIELDS

FORBIDDEN_ESTIMATOR_FIELDS: tuple[str, ...] = (
    "loan_identifier",
    "decision_month",
    "entry_month",
    "entry_upb",
    "entry_current_actual_upb",
    "entry_delinquency_status",
    "vantagescore_4_0",
    "index_version",
    "run_id",
    "dataset_version",
    "disposition",
    "exclusive_reason",
    "original_upb",
    "number_of_borrowers",
    "entry_loan_age",
    "postal_code",
    "first_payment_date",
    "maturity_date",
    "entry_modification_flag",
    "entry_zero_balance_code",
    "label_state",
    "resolution",
)

# Public M0 report totals used only for post-build reconciliation.
REFERENCE_INDEXED = 979_520
REFERENCE_INACTIVE = 833
REFERENCE_NONPOSITIVE_UPB = 7
REFERENCE_STATUS = 520
REFERENCE_ADDITIONAL_MODIFIED = 4
REFERENCE_PENDING = 0
REFERENCE_ELIGIBLE = 978_156
REFERENCE_ELIGIBLE_UPB = "180177977716.96"
REFERENCE_AGE_LE_6 = 961_862
REFERENCE_MISSING_FICO = 2_001
REFERENCE_MISSING_DTI = 95_265
REFERENCE_MISSING_LTV = 43
REFERENCE_MISSING_PURPOSE = 3
REFERENCE_MISSING_BORROWER = 193

FUTURE_OUTCOME_INTERFACE = {
    "object": "outcomes",
    "grain": "one row per eligible key",
    "keys": ["loan_identifier", "decision_month"],
    "contents": (
        "E/N/U, nullable binary label, event and exit evidence if known, "
        "primary reason, overlapping flags, unresolved collision flag, "
        "horizon end and availability month"
    ),
    "visibility": "Restricted to mature fitting or later evaluation. Not built in M1.1.",
}

FUTURE_CALENDAR_INTERFACE = {
    "object": "calendar",
    "grain": "one row per distinct annual update plus launch-to-scoring-month mapping",
    "keys": ["update_year", "launch", "scoring_month"],
    "contents": "Training, calibration, maturation and scoring windows. Repeated launch membership does not duplicate candidates.",
    "visibility": "Development splits and structural tests. Not built in M1.1.",
}
