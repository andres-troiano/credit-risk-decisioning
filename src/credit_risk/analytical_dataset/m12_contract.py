"""M1.2 outcome-table contract. Classification policy stays in the outcome module."""

from __future__ import annotations

from credit_risk.feasibility.m02_contract import (
    PINNED_ACCEPTED_PATH,
    PINNED_ENTRY_MAX,
    PINNED_ENTRY_MIN,
    PINNED_INDEX_VERSION,
    PINNED_LATEST_FOLLOWUP_MONTH,
    PINNED_N_FOLLOWUP,
    PINNED_N_INDEX,
    PINNED_PRETEST_CUTOFF,
    PINNED_RUN_ID,
)
from credit_risk.analytical_dataset.m1_contract import DATASET_VERSION as M11_DATASET_VERSION
from credit_risk.analytical_dataset.m1_contract import ESTIMATOR_FIELDS, FEATURE_FIELDS

INTERFACE_VERSION = "m1.2-outcome-fn-v1"
OUTCOME_DATASET_VERSION = "m1.2-outcomes-v1"
REQUIRED_M11_DATASET_VERSION = M11_DATASET_VERSION
REQUIRED_INDEX_VERSION = PINNED_INDEX_VERSION
HISTORICAL_RUN_ID = PINNED_RUN_ID
ACCEPTED_M0_PATH = PINNED_ACCEPTED_PATH
DEVELOPMENT_ENTRY_MIN = PINNED_ENTRY_MIN
DEVELOPMENT_ENTRY_MAX = PINNED_ENTRY_MAX
LATEST_FOLLOWUP_MONTH = PINNED_LATEST_FOLLOWUP_MONTH
PRETEST_CUTOFF = PINNED_PRETEST_CUTOFF
HISTORICAL_INDEX_COUNT = PINNED_N_INDEX
HISTORICAL_FOLLOWUP_COUNT = PINNED_N_FOLLOWUP
HORIZON_MONTHS = 24
LABEL_LAG_MONTHS = 3
MATURITY_OFFSET = HORIZON_MONTHS + LABEL_LAG_MONTHS

BASELINE_PATH_MARKERS: tuple[str, ...] = (
    "baseline",
    "_previous_",
    "smoke",
)

CLASSIFIER_RETURN_FIELDS: tuple[str, ...] = (
    "loan_identifier",
    "decision_month",
    "horizon_end_month",
    "availability_month",
    "outcome_state",
    "binary_label",
    "primary_reason",
    "first_event_month",
    "first_event_offset",
    "first_event_status",
    "exit_month",
    "exit_offset",
    "exit_code",
    "exit_effective_date",
    "early_payoff",
    "onset_uncertain",
    "unresolved_collision",
    "flag_missing_history",
    "flag_duplicate_months",
    "flag_conflicting_duplicates",
    "flag_special_status_ra",
    "flag_special_status_xx",
    "flag_unknown_status",
    "flag_other_exit",
    "flag_unverified_voluntary_exit",
    "flag_missing_effective_date",
    "flag_inconsistent_effective_date",
    "flag_same_month_event_and_exit",
    "flag_event_after_exit",
    "flag_cure_after_event",
    "flag_status_03_vs_exit_03",
    "flag_out_of_window_rows_ignored",
)

OUTCOME_KEY_FIELDS: tuple[str, ...] = (
    "index_version",
    "run_id",
    "dataset_version",
    "interface_version",
)

OUTCOME_FIELDS: tuple[str, ...] = OUTCOME_KEY_FIELDS + CLASSIFIER_RETURN_FIELDS

OUTCOME_STATES: tuple[str, ...] = ("E", "N", "U")

PRIMARY_REASONS: tuple[str, ...] = (
    "confirmed_event",
    "verified_early_payoff_or_maturity",
    "complete_event_free_horizon",
    "same_month_event_exit",
    "other_exit",
    "unverified_voluntary_exit",
    "missing_history",
    "conflicting_duplicates",
    "special_or_unknown_status",
    "other",
)

FORBIDDEN_SCORING_FIELDS: tuple[str, ...] = CLASSIFIER_RETURN_FIELDS + (
    "outcome_state",
    "binary_label",
    "primary_reason",
    "label_state",
    "resolution",
    "early_payoff",
    "unresolved_collision",
)

SCORING_ESTIMATOR_FIELDS = ESTIMATOR_FIELDS
SCORING_FEATURE_FIELDS = FEATURE_FIELDS

# Post-build checks only. Never classification rules.
REFERENCE_ELIGIBLE = 978_156
REFERENCE_ELIGIBLE_UPB = "180177977716.96"
REFERENCE_E = 11_874
REFERENCE_E_UPB = "2220703225.06"
REFERENCE_N = 964_739
REFERENCE_N_UPB = "177686556606.67"
REFERENCE_U = 1_543
REFERENCE_U_UPB = "270717885.23"
REFERENCE_EARLY_N = 249_844
REFERENCE_EARLY_N_UPB = "48949249306.68"
REFERENCE_M12_EARLY_N = 237_336
REFERENCE_M12_EARLY_N_UPB = "46615111480.55"
REFERENCE_MONTH24_VERIFIED_N = 12_508
REFERENCE_MONTH24_VERIFIED_N_UPB = "2334137826.13"
REFERENCE_U_COLLISIONS = 523
REFERENCE_U_OTHER_EXITS = 987
REFERENCE_U_MISSING_MONTHS = 33

M11_CANDIDATE_FILES: tuple[str, ...] = (
    "candidates.csv.gz",
    "features.csv.gz",
    "entry_audit.csv.gz",
    "run_manifest.json",
)
