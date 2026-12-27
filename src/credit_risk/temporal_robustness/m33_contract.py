"""M3.3 predictive evaluation contracts. Frozen before synthetic examples.

This module records reporting rules, pairing keys, tolerances and output
shapes. It does not compute losses or join outcomes.
"""

from __future__ import annotations

from credit_risk.analytical_dataset.m13_contract import PREDICTOR_FIELDS
from credit_risk.predictive_benchmark.m24_calibration import SAFEGUARD_EPS, SAFEGUARD_VERSION
from credit_risk.predictive_benchmark.m24_metrics import (
    DIAGNOSTIC_COEF_LIMIT,
    DIAGNOSTIC_GRAD_TOL,
    DIAGNOSTIC_MAX_ITER,
    LOGIT_CONVENTION,
)
from credit_risk.temporal_robustness.m31_contract import (
    ALIAS_ROLES,
    ALIAS_SPECIFICATION,
    CONTROL_MONTHS,
    N_DISTINCT_MONTHS,
    N_LAUNCH_MONTHS,
    N_POST_CONTROL_DISTINCT_MONTHS,
    N_POST_CONTROL_SLOTS,
    N_SHARED_MONTHS,
    PRIMARY_ALIASES,
    REPLAY_ALIASES,
    SENSITIVITY_ALIASES,
    STRATEGIES,
)

EVALUATION_VERSION = "m3.3-predictive-evaluation-v1"
REPORTING_CONTRACT_VERSION = "m3.3-reporting-contract-v1"

PRIMARY_ALIASES = PRIMARY_ALIASES
SENSITIVITY_ALIASES = SENSITIVITY_ALIASES
REPLAY_ALIASES = REPLAY_ALIASES
ALIAS_ROLES = ALIAS_ROLES
ALIAS_SPECIFICATION = ALIAS_SPECIFICATION
STRATEGIES = STRATEGIES
PREDICTOR_FIELDS = PREDICTOR_FIELDS
SAFEGUARD_EPS = SAFEGUARD_EPS
SAFEGUARD_VERSION = SAFEGUARD_VERSION
CONTROL_MONTHS = CONTROL_MONTHS
N_LAUNCH_MONTHS = N_LAUNCH_MONTHS
N_DISTINCT_MONTHS = N_DISTINCT_MONTHS
N_SHARED_MONTHS = N_SHARED_MONTHS
N_POST_CONTROL_SLOTS = N_POST_CONTROL_SLOTS
N_POST_CONTROL_DISTINCT_MONTHS = N_POST_CONTROL_DISTINCT_MONTHS

# Frozen numerical checks. These are not a practical-equivalence margin.
MEAN_LOSS_ATOL = 1e-12
WIDTH_ATOL = 1e-12
RECONCILE_ATOL = 1e-12
ENDPOINT_ZERO_ATOL = 1e-12
IDENTITY_ATOL = 0.0

# Diagnostic solver settings reused from M2. Distinct from the 1e-12 checks.
DIAGNOSTIC_MAX_ITER = DIAGNOSTIC_MAX_ITER
DIAGNOSTIC_GRAD_TOL = DIAGNOSTIC_GRAD_TOL
DIAGNOSTIC_COEF_LIMIT = DIAGNOSTIC_COEF_LIMIT
LOGIT_CONVENTION = LOGIT_CONVENTION

ORDERED_PAIRS: tuple[tuple[str, str], ...] = (("C", "R"), ("F", "C"), ("F", "R"))
PAIR_LABELS: dict[tuple[str, str], str] = {
    ("C", "R"): "C_minus_R",
    ("F", "C"): "F_minus_C",
    ("F", "R"): "F_minus_R",
}

LOG_LOSS_CONVENTION = "natural_log_of_stored_safeguarded_probability_with_log1p"
WEIGHTING = "equal_loan_weight"
POSITIVE_DIFFERENCE = "positive_favors_second_strategy"

OUTCOME_STATES: tuple[str, ...] = ("E", "N", "U")
RESOLVED_STATES: tuple[str, ...] = ("E", "N")

INTERVAL_CLASSES: tuple[str, ...] = (
    "strictly_positive",
    "strictly_negative",
    "touching_zero",
    "straddling_zero",
    "collapsed_zero",
    "undefined",
)

AGE_GROUPS: tuple[str, ...] = ("age_le_6", "age_gt_6")
DTI_GROUPS: tuple[str, ...] = ("dti_observed", "dti_missing")

# Launch-January reference. Quantile edges are estimated only from that pool.
DECISION_REFERENCE = "launch_january_scoring_pool"
FICO_BIN_QUANTILES: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
SCORE_BIN_QUANTILES: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
MISSING_CATEGORY = "missing"
OVERFLOW_LOW = "overflow_low"
OVERFLOW_HIGH = "overflow_high"

# Fixed reliability bands. Cutoff-specific diagnostics are deferred to M4.
RELIABILITY_EDGES: tuple[float, ...] = (
    0.0,
    0.005,
    0.01,
    0.02,
    0.05,
    0.10,
    0.20,
    0.50,
    1.0,
)

ROLLING_BLOCK_LENGTHS: tuple[int, ...] = (6, 12)

PAIR_INPUT_FIELDS: tuple[str, ...] = (
    "loan_identifier",
    "decision_month",
    "launch",
    "specification",
    "recipe",
    "strategy",
    "predicted_probability",
    "raw_margin",
    "outcome_state",
    "binary_label",
    "entry_upb",
    "age_at_most_six",
    "dti_missing",
    "mature",
)

CONTRAST_OUTPUT_FIELDS: tuple[str, ...] = (
    "pair",
    "pair_label",
    "n_events",
    "n_negatives",
    "n_unresolved",
    "n_resolved",
    "n_eligible",
    "upb_events",
    "upb_negatives",
    "upb_unresolved",
    "upb_resolved",
    "upb_eligible",
    "resolved_sum",
    "resolved_mean",
    "lower",
    "upper",
    "width",
    "width_from_logits",
    "interval_class",
    "undefined_reason",
    "equal_month_resolved_mean",
    "equal_month_lower",
    "equal_month_upper",
    "resolved_months",
    "endpoint_months",
    "n_resolved_months",
    "n_endpoint_months",
)

MAINTENANCE_EXCLUSION_NOTE = (
    "The first 12 months of each launch are a control period. They are "
    "excluded from maintenance summaries even when the same calendar month "
    "is post-control for an older launch."
)
NO_POOLING_NOTE = "Launch effects are reported separately and are never pooled."
NO_EQUIVALENCE_NOTE = (
    "Numerical tolerances define identity and sign checks only. They are not "
    "a practical-equivalence margin. No confidence, causal or equivalence "
    "claim is authorized."
)
MEMORY_BOUND = (
    "One monthly verified partition, current launch/specification summaries "
    "and small metadata. Do not retain replay-wide loan rows or one "
    "heavyweight fit per past update on the forward path."
)
