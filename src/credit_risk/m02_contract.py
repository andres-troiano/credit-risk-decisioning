"""Shared M0.2 audit contract. Orchestrator-owned. Agents must not edit this file."""

from __future__ import annotations

AUDIT_VERSION = "m0.2-audit-v1"
POPULATION_AUDIT_ID = "population"
FOLLOWUP_AUDIT_ID = "follow_up"

PINNED_RUN_ID = "20261224T165250Z_full"
PINNED_INDEX_VERSION = "m0.1-entry-v2"
PINNED_ACCEPTED_PATH = "data/interim/m0/accepted"
PINNED_N_INDEX = 979_520
PINNED_N_FOLLOWUP = 21_019_121
PINNED_N_ZERO_HISTORY = 833
PINNED_LATEST_FOLLOWUP_MONTH = "2020-09"
PINNED_ENTRY_MIN = "1999-01"
PINNED_ENTRY_MAX = "2018-09"
PINNED_PRETEST_CUTOFF = "2020-12"
PINNED_EXTRACTION_ALLOWANCE_MONTHS = 3
HORIZON_MONTHS = 24

POPULATION_STATES = ("passes_basic_checks", "fails_basic_checks", "needs_review")
FOLLOWUP_STATES = ("positive", "negative", "unresolved")

# Index fields allowed to each audit. Population may use the full index.
# Follow-up may use only key and entry month, plus index_version for identity checks.
FOLLOWUP_INDEX_FIELDS: tuple[str, ...] = (
    "index_version",
    "loan_identifier",
    "entry_month",
)

POPULATION_EVIDENCE_FIELDS: tuple[str, ...] = (
    "index_version",
    "run_id",
    "audit_version",
    "loan_identifier",
    "entry_month",
    "provisional_state",
    "entry_upb_raw",
    "entry_upb_parsed",
    "entry_upb_missing",
    "flag_unlinked_origination",
    "flag_conflicting_first_records",
    "flag_duplicate_first_month_rows",
    "flag_invalid_entry_month",
    "flag_index_month_mismatch",
    "flag_inactive_zero_balance_at_entry",
    "flag_missing_or_unparseable_entry_upb",
    "flag_nonpositive_entry_upb",
    "flag_unknown_or_missing_status",
    "flag_entry_status_delinquent",
    "flag_entry_status_reo",
    "flag_status_other",
    "flag_missing_or_unparseable_first_payment_date",
    "flag_pre_first_payment_entry",
    "flag_first_payment_same_month_as_entry",
    "flag_status_00",
    "flag_status_00_pre_first_payment",
    "flag_age_missing_or_unparseable",
    "flag_age_discrepancy",
    "flag_seasoned_age_gt_1",
    "flag_seasoned_age_gt_6",
    "flag_seasoned_age_gt_12",
    "flag_delayed_entry_after_first_payment",
    "flag_modified_current",
    "flag_modified_prior",
    "flag_modification_other",
    "flag_malformed_dates",
)

FOLLOWUP_EVIDENCE_FIELDS: tuple[str, ...] = (
    "index_version",
    "run_id",
    "audit_version",
    "loan_identifier",
    "entry_month",
    "provisional_state",
    "n_followup_rows",
    "n_unique_offsets",
    "n_gap_offsets",
    "n_duplicate_offsets",
    "n_conflicting_duplicate_offsets",
    "first_event_offset",
    "first_event_period",
    "first_event_status",
    "onset_uncertain",
    "exit_offset",
    "exit_period",
    "exit_code",
    "exit_effective_date",
    "exit_verified_voluntary",
    "flag_zero_history",
    "flag_missing_months",
    "flag_duplicate_months",
    "flag_conflicting_duplicates",
    "flag_special_status_ra",
    "flag_special_status_xx",
    "flag_unknown_status",
    "flag_other_exit",
    "flag_exit_code_01_unverified",
    "flag_missing_effective_date",
    "flag_inconsistent_effective_date",
    "flag_same_month_event_and_exit",
    "flag_event_after_exit",
    "flag_post_exit_activity",
    "flag_timing_collision",
    "flag_status_03_vs_zb_03",
    "flag_incomplete_through_24",
    "flag_cure_after_event",
)

INTEGRATED_EVIDENCE_FIELDS: tuple[str, ...] = (
    "index_version",
    "run_id",
    "audit_version",
    "loan_identifier",
    "entry_month",
    "population_state",
    "followup_state",
    "entry_upb_parsed",
    "entry_upb_missing",
    "followup_zero_history",
)
