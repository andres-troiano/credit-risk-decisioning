"""M5.1 synthetic contracts for the locked 2019 final-evaluation calendar.

Scientific choices, numeric rules and reporting settings live here.
Authorization is enforced separately by the dispatch guard. There is no live
binding, production entry point or authorization switch.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping

CONTRACT_VERSION = "m5.1-synthetic-preparation-v1"
CALENDAR_VERSION = "m5.1-final-calendar-v1"
NUMERIC_SEMANTICS_VERSION = "m4.1-numeric-semantics-v2"
REPORTING_SETTINGS_VERSION = "m5.1-reporting-settings-v1"
GUARD_VERSION = "m5.1-dispatch-guard-v1"
SEAL_VERSION = "m5.1-synthetic-seal-v1"
EVALUATION_VERSION = "m5.1-synthetic-evaluation-v1"
SAFEGUARD_VERSION = "m2.4-probability-safeguard-v1"
MAPPING_SETTINGS_VERSION = "m2.6-calibration-mapping-v1"
MAPPING_SOLVER = "profiled_scalar_root"
RECIPE_HANDOFF_VERSION = "m2.6-recipe-handoff-v1"
ACCESS_SEMANTICS = "m1.3-temporal-access-v1"

LIVE_BINDING_ENABLED = False
SEED = 42

LAUNCH = 2019
UPDATE_YEARS: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023)
HORIZON_MONTHS = 24
LABEL_LAG_MONTHS = 3
MATURITY_OFFSET = HORIZON_MONTHS + LABEL_LAG_MONTHS
TRAIN_MONTHS = 60
CALIBRATION_MONTHS = 12
SCORING_START = "2019-01"
SCORING_END = "2023-12"
RUN_IN_START = "2019-01"
RUN_IN_END = "2020-12"
RESERVED_START = "2021-01"
RESERVED_END = "2023-12"
FITTING_HISTORY_MONTHS: tuple[str, ...] = ("2018-10", "2018-11", "2018-12")
EVALUATION_CUTOFF = "2026-03"
FOLLOWUP_REQUIRED_THROUGH = "2025-12"
LAST_FITTING_COHORT = "2020-09"
N_SCORING_MONTHS = 60
N_RUN_IN_MONTHS = 24
N_RESERVED_MONTHS = 36
N_EVALUATION_REQUESTS = 108

PRIMARY_ALIASES: tuple[str, ...] = ("RCS-01", "WOE-01", "LGB-04")
FORBIDDEN_ALIASES: tuple[str, ...] = ("LIN-01", "LIN", "M3.6")
STRATEGIES: tuple[str, ...] = ("F", "C", "R")
POLICIES: tuple[str, ...] = ("absolute_risk_limit", "fixed_share")
ORDERED_PAIRS: tuple[tuple[str, str], ...] = (("C", "R"), ("F", "C"), ("F", "R"))
SCENARIOS: tuple[str, ...] = ("half_loss", "base", "double_loss")
OUTCOME_STATES: tuple[str, ...] = ("E", "N", "U")
MEMBERSHIP_GROUPS: tuple[str, ...] = ("both", "added", "dropped", "neither")
H6_BANDS: tuple[str, ...] = (
    "far_below",
    "near_below",
    "near_at_or_above",
    "far_above",
)
PURPOSES: tuple[str, ...] = (
    "structural_validation",
    "training",
    "calibration",
    "scoring",
    "seal_verification",
    "assessment",
)
LABEL_PURPOSES: frozenset[str] = frozenset({"training", "calibration", "assessment"})

ALIAS_FAMILY: dict[str, str] = {
    "RCS-01": "logistic",
    "WOE-01": "scorecard",
    "LGB-04": "lightgbm",
}
ALIAS_SPECIFICATION: dict[str, str] = {
    "RCS-01": "spline",
    "WOE-01": "scorecard",
    "LGB-04": "lightgbm",
}
RECIPE_SETTINGS: dict[str, dict[str, Any]] = {
    "RCS-01": {"l2": 0.0001, "family": "logistic", "specification": "spline"},
    "WOE-01": {"l2": 0.0001, "conservative": True, "family": "scorecard"},
    "LGB-04": {
        "num_leaves": 15,
        "max_depth": 4,
        "min_data_in_leaf": 500,
        "lambda_l2": 5,
        "num_boost_round": 150,
        "family": "lightgbm",
    },
}

PREDICTOR_FIELDS: tuple[str, ...] = (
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
FORBIDDEN_SCORING_FIELDS: tuple[str, ...] = (
    "outcome_state",
    "binary_label",
    "resolution",
    "unresolved_collision",
    "availability_month",
    "horizon_end_month",
    "early_payoff",
    "exit_month",
    "followup",
    "future",
    "label",
    "y",
    "event",
)
KEY_FIELDS: tuple[str, ...] = ("loan_identifier", "decision_month")
EXPOSURE_FIELDS: tuple[str, ...] = ("entry_upb",)

TAU = Decimal("0.0093")
QUOTA_NUMERATOR = 4
QUOTA_DENOMINATOR = 5
NEAR_BAND_LOW = Decimal("0.00744")
NEAR_BAND_HIGH = Decimal("0.01116")
GAIN_PER_UPB = Decimal("0.00093")
LOSS_PER_UPB: dict[str, Decimal] = {
    "half_loss": Decimal("0.049535"),
    "base": Decimal("0.09907"),
    "double_loss": Decimal("0.19814"),
}
PAYOFF_SCALE = Decimal("0.10")
SAFEGUARD_EPS = 1e-12
COMPARE_ATOL = 1e-12
ENDPOINT_ZERO_ATOL = 1e-12

NUMERIC_SEMANTICS = {
    "version": NUMERIC_SEMANTICS_VERSION,
    "declared_parameters": "exact_decimal_proportion",
    "stored_float": "shortest_roundtrip_decimal",
    "quota": "declared_decimal_integer_ratio_floor_division",
    "threshold": "strict_decimal_probability_less_than_tau",
    "h6_band": "inclusive_declared_decimal_edges",
    "no_epsilon_or_boundary_clipping": True,
}

REPORTING_SETTINGS = {
    "version": REPORTING_SETTINGS_VERSION,
    "monthly_paths": True,
    "annual_estimates": True,
    "half_years": (
        "2021H1",
        "2021H2",
        "2022H1",
        "2022H2",
        "2023H1",
        "2023H2",
    ),
    "within_month_margin_auc": True,
    "flag_single_class_months": True,
    "brier": True,
    "observed_over_expected": True,
    "calibration_intercept_slope": True,
    "reliability": True,
    "age_sensitivity_max_entry_age": 6,
    "collision_sensitivity": "collisions_as_E_other_U_unknown_decisions_fixed",
    "no_equivalence_margin": True,
}

PLAN_TABLE: tuple[dict[str, str], ...] = (
    {
        "january": "2019",
        "T": "2018-12",
        "m": "2016-09",
        "training": "2010-10/2015-09",
        "calibration": "2015-10/2016-09",
        "role": "launch_and_run_in",
    },
    {
        "january": "2020",
        "T": "2019-12",
        "m": "2017-09",
        "training": "2011-10/2016-09",
        "calibration": "2016-10/2017-09",
        "role": "run_in",
    },
    {
        "january": "2021",
        "T": "2020-12",
        "m": "2018-09",
        "training": "2012-10/2017-09",
        "calibration": "2017-10/2018-09",
        "role": "evaluation",
    },
    {
        "january": "2022",
        "T": "2021-12",
        "m": "2019-09",
        "training": "2013-10/2018-09",
        "calibration": "2018-10/2019-09",
        "role": "evaluation",
    },
    {
        "january": "2023",
        "T": "2022-12",
        "m": "2020-09",
        "training": "2014-10/2019-09",
        "calibration": "2019-10/2020-09",
        "role": "evaluation",
    },
)

CODE_FILES: tuple[str, ...] = (
    "src/credit_risk/held_out_evaluation/m51_contract.py",
    "src/credit_risk/held_out_evaluation/m51_calendar.py",
    "src/credit_risk/held_out_evaluation/m51_labels.py",
    "src/credit_risk/held_out_evaluation/m51_guard.py",
    "src/credit_risk/held_out_evaluation/m51_access.py",
    "src/credit_risk/held_out_evaluation/m51_state.py",
    "src/credit_risk/held_out_evaluation/m51_select.py",
    "src/credit_risk/held_out_evaluation/m51_metrics.py",
    "src/credit_risk/held_out_evaluation/m51_seal.py",
    "src/credit_risk/held_out_evaluation/m51_eval.py",
    "src/credit_risk/held_out_evaluation/m51_engine.py",
)

MEMORY_BOUND = (
    "One monthly partition, current request buffers and bounded aggregate "
    "accumulators. Stream hashes over monthly bytes. No full-history row list "
    "or outcome join before seal verification."
)


class ContractError(Exception):
    """Safe contract failure. Messages never include row contents."""


class IntegrityError(ContractError):
    """Coverage, identity, chronology or tamper failure. Fail closed."""


class GuardError(ContractError):
    """Permission or dispatch failure. Fail closed before any callback."""


class AccessError(ContractError):
    """Synthetic reader failure. Messages never include row contents."""


class CalendarError(ContractError):
    """Calendar or role failure."""


class LabelError(ContractError):
    """Outcome or maturity failure."""


class SealError(IntegrityError):
    """Seal publication or verification failure."""


class EvaluationError(ContractError):
    """Safe evaluation failure."""


class StateError(ContractError):
    """Fitting, mapping or carry-forward failure."""


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def digest_payload(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_loan_key(value: Any) -> str:
    key = str(value if value is not None else "").strip()
    if not key:
        raise IntegrityError("loan identifier is missing")
    return key


def parse_upb(value: Any) -> Decimal:
    if isinstance(value, float):
        raise ContractError("entry UPB must not be a float")
    text = str(value if value is not None else "").strip()
    if not text:
        raise ContractError("entry UPB is missing")
    try:
        amount = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise ContractError("entry UPB is not an exact decimal") from exc
    if not amount.is_finite():
        raise ContractError("entry UPB is not finite")
    if amount <= 0:
        raise ContractError("entry UPB must be strictly positive")
    return amount


def declared_decimal(value: Any, label: str) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ContractError(f"{label} is not numeric")
    try:
        if isinstance(value, Decimal):
            amount = value
        elif isinstance(value, int):
            amount = Decimal(value)
        elif isinstance(value, float):
            if not math.isfinite(value):
                raise ContractError(f"{label} is not finite")
            amount = Decimal(str(value))
        else:
            text = str(value).strip()
            if not text:
                raise ContractError(f"{label} is not numeric")
            amount = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise ContractError(f"{label} is not numeric") from exc
    if not amount.is_finite():
        raise ContractError(f"{label} is not finite")
    return amount


def shortest_roundtrip_decimal(value: Any) -> Decimal:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ContractError("stored float is not numeric") from exc
    if not math.isfinite(number):
        raise ContractError("stored float is not finite")
    return Decimal(str(number))


def require_finite_margin(value: Any) -> float:
    try:
        margin = float(value)
    except (TypeError, ValueError) as exc:
        raise IntegrityError("oriented margin is not numeric") from exc
    if not math.isfinite(margin):
        raise IntegrityError("oriented margin is not finite")
    return margin


def require_saved_probability(value: Any) -> float:
    try:
        probability = float(value)
    except (TypeError, ValueError) as exc:
        raise IntegrityError("predicted probability is not numeric") from exc
    if not math.isfinite(probability):
        raise IntegrityError("predicted probability is not finite")
    if probability < SAFEGUARD_EPS or probability > 1.0 - SAFEGUARD_EPS:
        raise IntegrityError("predicted probability is outside the safeguarded domain")
    if probability <= 0.0 or probability >= 1.0:
        raise IntegrityError("predicted probability is unsafeguarded")
    return probability


def safeguard_probability(value: float) -> float:
    if not math.isfinite(value):
        raise IntegrityError("mapped probability is not finite")
    if value < SAFEGUARD_EPS:
        return SAFEGUARD_EPS
    if value > 1.0 - SAFEGUARD_EPS:
        return 1.0 - SAFEGUARD_EPS
    return value


def format_decimal(value: Decimal) -> str:
    return format(value, "f")


def reject_future_fields(row: Mapping[str, Any]) -> None:
    lowered = {str(name).strip().lower() for name in row}
    for field in FORBIDDEN_SCORING_FIELDS:
        if field in lowered:
            raise IntegrityError("scoring or decision input contains future or outcome information")


def require_alias(recipe: str) -> str:
    token = str(recipe or "").strip()
    if token not in PRIMARY_ALIASES:
        raise GuardError("recipe is not a locked primary alias")
    return token


def require_strategy(strategy: str) -> str:
    token = str(strategy or "").strip()
    if token not in STRATEGIES:
        raise GuardError("strategy is not declared")
    return token


def membership_group(selected_a: bool, selected_b: bool) -> str:
    if selected_a and selected_b:
        return "both"
    if (not selected_a) and selected_b:
        return "added"
    if selected_a and (not selected_b):
        return "dropped"
    return "neither"


def payoff_terms(entry_upb: Decimal, scenario: str) -> tuple[Decimal, Decimal]:
    if scenario not in LOSS_PER_UPB:
        raise ContractError("scenario is not declared")
    return (GAIN_PER_UPB * entry_upb, LOSS_PER_UPB[scenario] * entry_upb)


def reporting_settings() -> dict[str, Any]:
    return dict(REPORTING_SETTINGS)


def numeric_settings() -> dict[str, Any]:
    return dict(NUMERIC_SEMANTICS)


@dataclass(frozen=True)
class PolicySettings:
    tau: Decimal = TAU
    quota_numerator: int = QUOTA_NUMERATOR
    quota_denominator: int = QUOTA_DENOMINATOR
    near_low: Decimal = NEAR_BAND_LOW
    near_high: Decimal = NEAR_BAND_HIGH
    numeric_version: str = NUMERIC_SEMANTICS_VERSION

    def fingerprint(self) -> str:
        return digest_payload(
            {
                "tau": format_decimal(self.tau),
                "quota": [self.quota_numerator, self.quota_denominator],
                "near": [format_decimal(self.near_low), format_decimal(self.near_high)],
                "numeric_version": self.numeric_version,
            }
        )
