"""M1.3 historical calendar and temporal-access contract."""

from __future__ import annotations

from credit_risk.feasibility.m02_contract import (
    PINNED_ACCEPTED_PATH,
    PINNED_ENTRY_MAX,
    PINNED_ENTRY_MIN,
    PINNED_INDEX_VERSION,
    PINNED_PRETEST_CUTOFF,
    PINNED_RUN_ID,
)
from credit_risk.analytical_dataset.m1_contract import (
    CANDIDATE_FIELDS,
    DATASET_VERSION as M11_DATASET_VERSION,
    ESTIMATOR_FIELDS,
    FEATURE_FIELDS,
)
from credit_risk.analytical_dataset.m12_contract import (
    INTERFACE_VERSION,
    OUTCOME_DATASET_VERSION,
    OUTCOME_FIELDS,
    OUTCOME_STATES,
)

ACCESS_VERSION = "m1.3-temporal-access-v1"
CALENDAR_VERSION = "m1.3-calendar-v1"
REQUIRED_INDEX_VERSION = PINNED_INDEX_VERSION
REQUIRED_M11_DATASET_VERSION = M11_DATASET_VERSION
REQUIRED_M12_DATASET_VERSION = OUTCOME_DATASET_VERSION
REQUIRED_M12_INTERFACE_VERSION = INTERFACE_VERSION
HISTORICAL_RUN_ID = PINNED_RUN_ID
ACCEPTED_M0_PATH = PINNED_ACCEPTED_PATH
DEVELOPMENT_ENTRY_MIN = PINNED_ENTRY_MIN
DEVELOPMENT_ENTRY_MAX = PINNED_ENTRY_MAX
PRETEST_CUTOFF = PINNED_PRETEST_CUTOFF
HORIZON_MONTHS = 24
LABEL_LAG_MONTHS = 3
MATURITY_OFFSET = HORIZON_MONTHS + LABEL_LAG_MONTHS
TRAIN_MONTHS = 60
CALIBRATION_MONTHS = 12
OBSERVED_HISTORY_START = "1999-01"
DEVELOPMENT_UPDATES: tuple[int, ...] = tuple(range(2008, 2019))
STRUCTURAL_UPDATES: tuple[int, ...] = (2007, *range(2019, 2024))
DEVELOPMENT_SCORING_START = "2008-01"
DEVELOPMENT_SCORING_END = "2018-09"
OUTER_ASSESSMENT_CUTOFF = PRETEST_CUTOFF

DEVELOPMENT_LAUNCHES: tuple[dict[str, object], ...] = (
    {
        "launch": 2008,
        "scoring_start": "2008-01",
        "scoring_end": "2012-12",
        "updates": (2008, 2009, 2010, 2011, 2012),
    },
    {
        "launch": 2010,
        "scoring_start": "2010-01",
        "scoring_end": "2014-12",
        "updates": (2010, 2011, 2012, 2013, 2014),
    },
    {
        "launch": 2013,
        "scoring_start": "2013-01",
        "scoring_end": "2017-12",
        "updates": (2013, 2014, 2015, 2016, 2017),
    },
    {
        "launch": 2016,
        "scoring_start": "2016-01",
        "scoring_end": "2018-09",
        "updates": (2016, 2017, 2018),
    },
)

FAMILIES: tuple[str, ...] = ("logistic", "scorecard", "lightgbm")
STRATEGIES: tuple[str, ...] = ("F", "C", "R")

BASELINE_PATH_MARKERS: tuple[str, ...] = (
    "baseline",
    "_previous_",
    "smoke",
)

KEY_FIELDS: tuple[str, ...] = ("loan_identifier", "decision_month")
EXPOSURE_FIELDS: tuple[str, ...] = ("entry_upb", "age_at_most_six")
PREDICTOR_FIELDS: tuple[str, ...] = ESTIMATOR_FIELDS
CANDIDATE_TABLE_FIELDS = CANDIDATE_FIELDS
FEATURE_TABLE_FIELDS = FEATURE_FIELDS
OUTCOME_TABLE_FIELDS = OUTCOME_FIELDS

FITTING_LABEL_FIELDS: tuple[str, ...] = (
    "loan_identifier",
    "decision_month",
    "binary_label",
    "outcome_state",
)

SENSITIVITY_SIDE_FIELDS: tuple[str, ...] = (
    "loan_identifier",
    "decision_month",
    "outcome_state",
    "binary_label",
    "unresolved_collision",
)

ASSESSMENT_OUTCOME_FIELDS: tuple[str, ...] = (
    "loan_identifier",
    "decision_month",
    "outcome_state",
    "binary_label",
    "availability_month",
    "horizon_end_month",
)

PREDICTION_FIELDS: tuple[str, ...] = (
    "loan_identifier",
    "decision_month",
    "launch",
    "scoring_month",
    "family",
    "strategy",
)

FORBIDDEN_PREDICTOR_FIELDS: tuple[str, ...] = (
    "loan_identifier",
    "decision_month",
    "entry_upb",
    "age_at_most_six",
    "outcome_state",
    "binary_label",
    "unresolved_collision",
    "availability_month",
    "horizon_end_month",
    "primary_reason",
    "early_payoff",
    "resolution",
)

M11_REQUIRED_FILES: tuple[str, ...] = (
    "candidates.csv.gz",
    "features.csv.gz",
    "run_manifest.json",
)
M12_REQUIRED_FILES: tuple[str, ...] = (
    "outcomes.csv.gz",
    "outcomes_manifest.json",
)

OUTCOME_STATE_SET = frozenset(OUTCOME_STATES)
