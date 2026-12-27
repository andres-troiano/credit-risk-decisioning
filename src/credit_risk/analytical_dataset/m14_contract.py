"""M1.4 reconciliation and unresolved-profile contract.

Descriptive groups are frozen here before any segment outcomes are examined.
These bands are diagnostic only. They are not model bins.
"""

from __future__ import annotations

from credit_risk.analytical_dataset.m13_contract import (
    ACCESS_VERSION,
    CALENDAR_VERSION,
    DEVELOPMENT_SCORING_END,
    DEVELOPMENT_SCORING_START,
    DEVELOPMENT_UPDATES,
    FAMILIES,
    HISTORICAL_RUN_ID,
    PREDICTOR_FIELDS,
    REQUIRED_INDEX_VERSION,
    REQUIRED_M11_DATASET_VERSION,
    REQUIRED_M12_DATASET_VERSION,
    REQUIRED_M12_INTERFACE_VERSION,
    STRATEGIES,
)

RECONCILIATION_VERSION = "m1.4-reconciliation-v1"
PROFILE_VERSION = "m1.4-resolution-profile-v1"
REQUIRED_ACCESS_VERSION = ACCESS_VERSION
REQUIRED_CALENDAR_VERSION = CALENDAR_VERSION
REQUIRED_INDEX_VERSION = REQUIRED_INDEX_VERSION
REQUIRED_M11_DATASET_VERSION = REQUIRED_M11_DATASET_VERSION
REQUIRED_M12_DATASET_VERSION = REQUIRED_M12_DATASET_VERSION
REQUIRED_M12_INTERFACE_VERSION = REQUIRED_M12_INTERFACE_VERSION
HISTORICAL_RUN_ID = HISTORICAL_RUN_ID
DEVELOPMENT_UPDATES = DEVELOPMENT_UPDATES
DEVELOPMENT_SCORING_START = DEVELOPMENT_SCORING_START
DEVELOPMENT_SCORING_END = DEVELOPMENT_SCORING_END
PREDICTOR_FIELDS = PREDICTOR_FIELDS
FAMILIES = FAMILIES
STRATEGIES = STRATEGIES

N_DECISION_MONTHS = 237
N_SCORING_MONTHS = 129
N_LAUNCH_MONTH_PAIRS = 213
N_SHARED_LAUNCH_MONTHS = 84

# Source units confirmed from the accepted M1.1 feature dictionary before grouping.
SOURCE_UNITS = {
    "classic_fico": "score points",
    "original_ltv": "percent",
    "original_dti": "percent",
    "original_principal": "USD, source disclosure rounded to the nearest 1,000",
    "contractual_rate": "percent",
    "original_term": "months",
    "loan_purpose": "category",
    "occupancy_status": "category",
    "borrower_count": "harmonized category",
    "entry_age": "months",
}

# Upper-inclusive numeric bands unless a range is named. Missing stays visible.
FICO_BANDS = (
    "below_620",
    "620_659",
    "660_699",
    "700_739",
    "740_779",
    "780_plus",
    "missing",
)
LTV_BANDS = (
    "le_60",
    "61_80",
    "81_90",
    "91_95",
    "96_100",
    "gt_100",
    "missing",
)
DTI_BANDS = (
    "le_20",
    "21_30",
    "31_40",
    "41_50",
    "gt_50",
    "missing",
)
PRINCIPAL_BANDS = (
    "le_100k",
    "100k_200k",
    "200k_300k",
    "300k_500k",
    "gt_500k",
    "missing",
)
RATE_BANDS = (
    "le_4",
    "4_5",
    "5_6",
    "6_7",
    "7_8",
    "gt_8",
    "missing",
)
TERM_BANDS = (
    "term_180",
    "term_240",
    "term_360",
    "term_other",
    "missing",
)
AGE_BANDS = (
    "0",
    "1",
    "2_6",
    "7_12",
    "13_plus",
    "missing",
)
PURPOSE_BANDS = ("P", "C", "N", "R", "other", "missing")
OCCUPANCY_BANDS = ("P", "I", "S", "other", "missing")
BORROWER_BANDS = ("one", "multiple", "missing")

U_REASON_GROUPS = (
    "same_month_event_exit",
    "other_exit",
    "missing_history",
    "other_unresolved",
)

SPARSE_COUNT_THRESHOLD = 50
INCOMPLETE_YEAR_NOTES = {
    "1999": "early_1999_incomplete_monthly_pools",
    "2018": "partial_2018_january_through_september",
}

REFERENCE_INDEXED = 979_520
REFERENCE_INDEXED_UPB = "180262036540.53"
REFERENCE_ELIGIBLE = 978_156
REFERENCE_ELIGIBLE_UPB = "180177977716.96"
REFERENCE_EXCLUDED = 1_364
REFERENCE_PENDING = 0
REFERENCE_AGE_LE_6 = 961_862
REFERENCE_E = 11_874
REFERENCE_E_UPB = "2220703225.06"
REFERENCE_N = 964_739
REFERENCE_N_UPB = "177686556606.67"
REFERENCE_U = 1_543
REFERENCE_U_UPB = "270717885.23"
REFERENCE_EARLY_N = 237_336
REFERENCE_EARLY_N_UPB = "46615111480.55"
REFERENCE_MONTH24_N = 12_508
REFERENCE_MONTH24_N_UPB = "2334137826.13"
REFERENCE_M03_VOLUNTARY_N = 249_844
REFERENCE_M03_VOLUNTARY_N_UPB = "48949249306.68"
REFERENCE_U_COLLISIONS = 523
REFERENCE_U_OTHER_EXITS = 987
REFERENCE_U_MISSING_MONTHS = 33
REFERENCE_MISSING_FICO = 2_001
REFERENCE_MISSING_DTI = 95_265
REFERENCE_MISSING_LTV = 43
REFERENCE_MISSING_PURPOSE = 3
REFERENCE_MISSING_BORROWER = 193

REFERENCE_SCORING_ELIGIBLE = 537_925
REFERENCE_SCORING_E = 5_761
REFERENCE_SCORING_N = 531_344
REFERENCE_SCORING_U = 820

REFERENCE_2018_TRAIN_ELIGIBLE = 246_302
REFERENCE_2018_TRAIN_E = 1_451
REFERENCE_2018_TRAIN_N = 244_439
REFERENCE_2018_TRAIN_U = 412
REFERENCE_2018_TRAIN_RESOLVED = 245_890
REFERENCE_2008_CAL_RESOLVED = 49_953
REFERENCE_2018_CAL_RESOLVED = 50_824

JANUARY_2015_CAL_MONTHS = ("2011-10", "2012-09")
