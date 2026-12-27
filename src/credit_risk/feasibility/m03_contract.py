"""M0.3 feasibility-audit contract. Development-only. No reserved outcomes."""

from __future__ import annotations

from credit_risk.feasibility.m02_contract import (
    PINNED_ACCEPTED_PATH,
    PINNED_ENTRY_MAX,
    PINNED_ENTRY_MIN,
    PINNED_INDEX_VERSION,
    PINNED_N_FOLLOWUP,
    PINNED_N_INDEX,
    PINNED_N_ZERO_HISTORY,
    PINNED_PRETEST_CUTOFF,
    PINNED_RUN_ID,
)

AUDIT_VERSION = "m0.3-feasibility-v1"
HORIZON_MONTHS = 24
LABEL_LAG_MONTHS = 3
MATURITY_OFFSET = HORIZON_MONTHS + LABEL_LAG_MONTHS  # 27
TRAIN_MONTHS = 60
CALIBRATION_MONTHS = 12

EXPECTED_INDEXED_LOANS = PINNED_N_INDEX
EXPECTED_ENTRY_UPB = "180262036540.53"
EXPECTED_POSITIVE = 11_922
EXPECTED_NEGATIVE = 965_218
EXPECTED_UNRESOLVED = 2_380
EXPECTED_ZERO_HISTORY = PINNED_N_ZERO_HISTORY
EXPECTED_BASIC_FAILURES = 1_360
EXPECTED_FURTHER_MODIFIED = 4
EXPECTED_ELIGIBLE = 978_156
EXPECTED_COLLISIONS = 525

ENTRY_STATES = ("eligible", "excluded", "pending")
LABEL_STATES = ("positive", "negative", "unresolved")

AGE_BINS = ("0", "1", "2-6", "7-12", "13+", "missing_or_invalid")

CANDIDATE_PREDICTORS = (
    "classic_fico",
    "original_ltv",
    "original_dti",
    "original_upb",
    "original_interest_rate",
    "original_loan_term",
    "loan_purpose",
    "occupancy_status",
    "number_of_borrowers",
    "entry_loan_age",
)

WATERFALL_STEPS = (
    "indexed",
    "inconsistent_key_or_month",
    "inactive_at_entry",
    "nonpositive_or_missing_upb",
    "status_not_00",
    "modified_at_entry",
    "pending_indeterminate",
    "eligible",
)

EXCLUSION_REASONS = (
    "inconsistent_key_or_month",
    "inactive_at_entry",
    "nonpositive_entry_upb",
    "status_not_00",
    "modified_at_entry",
)

PENDING_REASONS = (
    "missing_or_unparseable_upb",
    "unknown_or_missing_status",
    "missing_or_unparseable_first_payment",
    "modification_flag_unrecognized",
    "duplicate_or_conflicting_first_record",
    "malformed_dates",
)

UNRESOLVED_REASONS = (
    "zero_history",
    "same_month_event_exit",
    "exit_01_unverified",
    "other_exit",
    "missing_months",
    "conflicting_duplicates",
    "other",
)

DEVELOPMENT_UPDATE_YEARS = tuple(range(2008, 2019))
STRUCTURAL_UPDATE_YEARS = tuple(range(2019, 2024))

LAUNCHES = (
    {
        "launch": 2007,
        "role": "original_proposal",
        "scoring_start": "2007-01",
        "scoring_end": "2011-12",
        "updates": (2007, 2008, 2009, 2010, 2011),
        "empirical": False,
    },
    {
        "launch": 2008,
        "role": "candidate_replacement",
        "scoring_start": "2008-01",
        "scoring_end": "2012-12",
        "updates": (2008, 2009, 2010, 2011, 2012),
        "empirical": True,
    },
    {
        "launch": 2010,
        "role": "development",
        "scoring_start": "2010-01",
        "scoring_end": "2014-12",
        "updates": (2010, 2011, 2012, 2013, 2014),
        "empirical": True,
    },
    {
        "launch": 2013,
        "role": "development",
        "scoring_start": "2013-01",
        "scoring_end": "2017-12",
        "updates": (2013, 2014, 2015, 2016, 2017),
        "empirical": True,
    },
    {
        "launch": 2016,
        "role": "development_cut",
        "scoring_start": "2016-01",
        "scoring_end": "2018-09",
        "updates": (2016, 2017, 2018),
        "empirical": True,
    },
    {
        "launch": 2019,
        "role": "reserved_structural",
        "scoring_start": "2019-01",
        "scoring_end": "2023-12",
        "updates": (2019, 2020, 2021, 2022, 2023),
        "empirical": False,
    },
)

M03_EVIDENCE_FIELDS = (
    "index_version",
    "run_id",
    "audit_version",
    "loan_identifier",
    "entry_month",
    "entry_state",
    "exclusive_reason",
    "label_state",
    "provisional_followup_state",
    "unresolved_reason",
    "entry_upb",
    "entry_upb_missing",
    "age_bin",
    "reported_age",
    "first_payment_gap",
    "collision_unresolved",
    "early_payoff_negative",
    "zero_history",
)
