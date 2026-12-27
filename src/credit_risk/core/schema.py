"""July 2026 Standard Dataset positional schema and M0.1 allowlists."""

from __future__ import annotations

ORIGINATION_FIELDS: tuple[str, ...] = (
    "classic_fico",
    "first_payment_date",
    "first_time_homebuyer_indicator",
    "maturity_date",
    "msa_or_metropolitan_division",
    "mortgage_insurance_percentage",
    "number_of_units",
    "occupancy_status",
    "original_cltv",
    "original_dti",
    "original_upb",
    "original_ltv",
    "original_interest_rate",
    "channel",
    "prepayment_penalty_indicator",
    "amortization_type",
    "property_state",
    "property_type",
    "postal_code",
    "loan_identifier",
    "loan_purpose",
    "original_loan_term",
    "number_of_borrowers",
    "seller_name",
    "super_conforming_flag",
    "pre_harp_loan_sequence_number",
    "special_eligibility_program",
    "harp_indicator",
    "property_valuation_method",
    "interest_only_indicator",
    "vantagescore_4_0",
)

PERFORMANCE_FIELDS: tuple[str, ...] = (
    "loan_identifier",
    "period",
    "current_actual_upb",
    "current_loan_delinquency_status",
    "loan_age",
    "remaining_months_to_legal_maturity",
    "defect_settlement_date",
    "modification_flag",
    "zero_balance_code",
    "zero_balance_effective_date",
    "current_interest_rate",
    "current_non_interest_bearing_upb",
    "ddlpi",
    "mi_recoveries",
    "net_sales_proceeds",
    "non_mi_recoveries",
    "total_expenses",
    "legal_costs",
    "maintenance_and_preservation_costs",
    "taxes_and_insurance",
    "miscellaneous_expenses",
    "actual_loss",
    "cumulative_modification_costs",
    "interest_rate_step_indicator",
    "payment_deferral_flag",
    "estimated_ltv",
    "zero_balance_removal_upb",
    "delinquent_accrued_interest",
    "delinquency_due_to_disaster",
    "borrower_assistance_plan",
    "current_period_modification_costs",
    "current_interest_bearing_upb",
    "mortgage_insurance_cancellation_indicator",
    "servicer_name",
    "bankruptcy_cramdown_costs",
)

ORIGINATION_FIELD_COUNT = len(ORIGINATION_FIELDS)
PERFORMANCE_FIELD_COUNT = len(PERFORMANCE_FIELDS)

ORIG_LOAN_ID_IDX = ORIGINATION_FIELDS.index("loan_identifier")
PERF_LOAN_ID_IDX = PERFORMANCE_FIELDS.index("loan_identifier")
PERF_PERIOD_IDX = PERFORMANCE_FIELDS.index("period")

# Population view: origination predictors plus entry-month evidence. No later performance.
POPULATION_ORIGINATION_ALLOWLIST: tuple[str, ...] = (
    "loan_identifier",
    "classic_fico",
    "vantagescore_4_0",
    "first_payment_date",
    "maturity_date",
    "occupancy_status",
    "original_cltv",
    "original_dti",
    "original_upb",
    "original_ltv",
    "original_interest_rate",
    "loan_purpose",
    "original_loan_term",
    "number_of_borrowers",
    "channel",
    "property_type",
    "number_of_units",
    "postal_code",
)

POPULATION_ENTRY_ALLOWLIST: tuple[str, ...] = (
    "entry_month",
    "entry_current_actual_upb",
    "entry_delinquency_status",
    "entry_loan_age",
    "entry_remaining_months_to_legal_maturity",
    "entry_modification_flag",
    "entry_zero_balance_code",
    "entry_zero_balance_effective_date",
)

POPULATION_VIEW_FIELDS: tuple[str, ...] = (
    "index_version",
    *POPULATION_ORIGINATION_ALLOWLIST,
    *POPULATION_ENTRY_ALLOWLIST,
    "origination_linked",
    "entry_row_count",
    "conflicting_first_records",
    "duplicate_first_month_rows",
)

# Follow-up: identity, authorized periods, status, balance, exit evidence. No predictors.
FOLLOWUP_VIEW_FIELDS: tuple[str, ...] = (
    "index_version",
    "loan_identifier",
    "entry_month",
    "period",
    "months_since_entry",
    "current_loan_delinquency_status",
    "current_actual_upb",
    "zero_balance_code",
    "zero_balance_effective_date",
)

ENTRY_INDEX_FIELDS: tuple[str, ...] = (
    "index_version",
    "loan_identifier",
    "entry_month",
    "source_vintage",
    "n_performance_rows",
    "n_entry_month_rows",
    "conflicting_first_records",
    "duplicate_first_month_rows",
    "cross_file_duplicate",
    "origination_linked",
)

# Fields inspected on the first observed month to detect conflicting first records.
FIRST_RECORD_EVIDENCE_FIELDS: tuple[str, ...] = (
    "current_actual_upb",
    "current_loan_delinquency_status",
    "loan_age",
    "modification_flag",
    "zero_balance_code",
    "zero_balance_effective_date",
)


def normalize_header_token(value: str) -> str:
    cleaned = (
        value.replace("®", "")
        .replace(".", " ")
        .replace("/", " ")
        .replace("-", " ")
        .replace("(", " ")
        .replace(")", " ")
        .replace("%", " ")
    )
    return " ".join(cleaned.upper().split())
