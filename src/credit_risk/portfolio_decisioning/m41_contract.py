"""M4.1 synthetic portfolio-decision contracts.

Immutable, outcome-free inputs, policy configuration, decision records and
evaluation constants. No live artifact I/O and no numeric policy lock.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping

from credit_risk.analytical_dataset.m13_contract import (
    DEVELOPMENT_SCORING_END,
    DEVELOPMENT_SCORING_START,
    HORIZON_MONTHS,
    LABEL_LAG_MONTHS,
    MATURITY_OFFSET,
    OUTER_ASSESSMENT_CUTOFF,
    PREDICTOR_FIELDS,
)
from credit_risk.predictive_benchmark.m24_calibration import SAFEGUARD_EPS, SAFEGUARD_VERSION
from credit_risk.temporal_robustness.m31_contract import (
    ALIAS_FAMILY,
    ALIAS_SPECIFICATION,
    CONTROL_MONTHS,
    DECLARED_LAUNCHES,
    N_DISTINCT_MONTHS,
    N_LAUNCH_MONTHS,
    N_POST_CONTROL_DISTINCT_MONTHS,
    N_POST_CONTROL_SLOTS,
    PRIMARY_ALIASES,
    REPLAY_ALIASES,
    SENSITIVITY_ALIASES,
    STRATEGIES,
)

CONTRACT_VERSION = "m4.1-portfolio-decisioning-v1"
SEAL_VERSION = "m4.1-decision-seal-v1"
EVALUATION_VERSION = "m4.1-delayed-evaluation-v1"
SCHEMA_VERSION = "m4.1-decision-schema-v1"
NUMERIC_SEMANTICS_VERSION = "m4.1-numeric-semantics-v2"
NUMERIC_SEMANTICS = {
    "version": NUMERIC_SEMANTICS_VERSION,
    "declared_parameters": "exact_decimal_proportion",
    "stored_float": "shortest_roundtrip_decimal",
    "quota": "declared_decimal_integer_ratio_floor_division",
    "threshold": "strict_decimal_probability_less_than_tau",
    "scenario": "probability_times_gain_plus_loss_strictly_less_than_gain",
    "both_zero_payoff": "skip",
    "h6_band": "inclusive_declared_decimal_edges",
    "no_epsilon_or_boundary_clipping": True,
}
UPSTREAM_CONTRACT_VERSION = "m3.4-development-replay-runner-v1"

PRIMARY_ALIASES = PRIMARY_ALIASES
SENSITIVITY_ALIASES = SENSITIVITY_ALIASES
REPLAY_ALIASES = REPLAY_ALIASES
ALIAS_FAMILY = ALIAS_FAMILY
ALIAS_SPECIFICATION = ALIAS_SPECIFICATION
DECLARED_LAUNCHES = DECLARED_LAUNCHES
STRATEGIES = STRATEGIES
PREDICTOR_FIELDS = PREDICTOR_FIELDS
CONTROL_MONTHS = CONTROL_MONTHS
N_LAUNCH_MONTHS = N_LAUNCH_MONTHS
N_DISTINCT_MONTHS = N_DISTINCT_MONTHS
N_POST_CONTROL_SLOTS = N_POST_CONTROL_SLOTS
N_POST_CONTROL_DISTINCT_MONTHS = N_POST_CONTROL_DISTINCT_MONTHS
DEVELOPMENT_SCORING_START = DEVELOPMENT_SCORING_START
DEVELOPMENT_SCORING_END = DEVELOPMENT_SCORING_END
FOLLOWUP_END = "2020-09"
OUTER_ASSESSMENT_CUTOFF = OUTER_ASSESSMENT_CUTOFF
HORIZON_MONTHS = HORIZON_MONTHS
LABEL_LAG_MONTHS = LABEL_LAG_MONTHS
MATURITY_OFFSET = MATURITY_OFFSET
SAFEGUARD_VERSION = SAFEGUARD_VERSION
SAFEGUARD_EPS = SAFEGUARD_EPS

LAUNCH_DURATIONS: dict[int, int] = {2008: 60, 2010: 60, 2013: 60, 2016: 33}
LAUNCH_MAINTENANCE_MONTHS: dict[int, int] = {2008: 48, 2010: 48, 2013: 48, 2016: 21}

POLICIES: tuple[str, ...] = ("absolute_risk_limit", "fixed_share", "scenario_value")
ORDERED_PAIRS: tuple[tuple[str, str], ...] = (("C", "R"), ("F", "C"), ("F", "R"))
PAIR_LABELS: dict[tuple[str, str], str] = {
    ("C", "R"): "C_minus_R",
    ("F", "C"): "F_minus_C",
    ("F", "R"): "F_minus_R",
}
MEMBERSHIP_GROUPS: tuple[str, ...] = ("both", "added", "dropped", "neither")
OUTCOME_STATES: tuple[str, ...] = ("E", "N", "U")
RESOLVED_STATES: tuple[str, ...] = ("E", "N")

NEAR_BAND_LOW = 0.8
NEAR_BAND_HIGH = 1.2
ILLUSTRATIVE_PAYOFF_SCALE = Decimal("0.10")

COMPARE_ATOL = 1e-12
ENDPOINT_ZERO_ATOL = 1e-12
IDENTITY_ATOL = 0.0
RECONCILE_ATOL = Decimal("0")

MEMORY_BOUND = (
    "One monthly candidate or decision partition, current launch/recipe/policy "
    "selection buffers and aggregate sufficient statistics. Stream hashes over "
    "monthly files. No full-history row list, global loan-key set or outcome join."
)
UNMEASURED_MEMORY = (
    "Peak RSS, allocator fragmentation and real-data partition sizes remain "
    "unmeasured in this synthetic phase."
)

CODE_FILES: tuple[str, ...] = (
    "src/credit_risk/portfolio_decisioning/m41_contract.py",
    "src/credit_risk/portfolio_decisioning/m41_calendar.py",
    "src/credit_risk/portfolio_decisioning/m41_select.py",
    "src/credit_risk/portfolio_decisioning/m41_metrics.py",
    "src/credit_risk/portfolio_decisioning/m41_seal.py",
    "src/credit_risk/portfolio_decisioning/m41_eval.py",
    "src/credit_risk/portfolio_decisioning/m41_engine.py",
)

FORBIDDEN_DECISION_FIELDS: tuple[str, ...] = (
    "outcome_state",
    "binary_label",
    "resolution",
    "y",
    "event",
    "label",
    "followup",
    "future",
)

CANDIDATE_FIELDS: tuple[str, ...] = (
    "loan_identifier",
    "decision_month",
    "launch",
    "family",
    "specification",
    "recipe",
    "strategy",
    "scheduled_update",
    "effective_base_update",
    "effective_mapping_update",
    "oriented_margin",
    "predicted_probability",
    "entry_upb",
    "safeguard_version",
)

DECISION_FIELDS: tuple[str, ...] = CANDIDATE_FIELDS + (
    "policy_id",
    "selected",
    "quota_k",
    "boundary_tie",
    "safeguard_probability_tie",
    "scenario_id",
    "gain",
    "loss",
    "near_band",
    "below_tau",
    "control_month",
    "carry_forward",
    "contract_version",
    "policy_tau",
    "policy_q",
)

OUTCOME_FIELDS: tuple[str, ...] = (
    "loan_identifier",
    "decision_month",
    "outcome_state",
    "binary_label",
    "mature",
)

UPSTREAM_PIN_ROLES: tuple[str, ...] = (
    "prepared_config",
    "seal_config",
    "prediction_seal",
    "stage_bind",
)


class ContractError(Exception):
    """Safe contract failure. Messages never include row contents."""


class IntegrityError(ContractError):
    """Coverage, identity, chronology or tamper failure. Fail closed."""


def parse_upb(value: Any) -> Decimal:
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


def parse_payoff(value: Any, label: str) -> Decimal:
    text = str(value if value is not None else "").strip()
    if text == "":
        raise ContractError(f"{label} is missing")
    try:
        amount = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise ContractError(f"{label} is not an exact decimal") from exc
    if not amount.is_finite():
        raise ContractError(f"{label} is not finite")
    if amount < 0:
        raise ContractError(f"{label} must be nonnegative")
    return amount


def require_open_unit_interval(value: Any, label: str) -> float:
    declared = declared_proportion(value, label)
    return float(declared)


def declared_decimal(value: Any, label: str) -> Decimal:
    """Interpret a declared numeric parameter with shortest round-trip floats."""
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


def declared_proportion(value: Any, label: str) -> Decimal:
    """Interpret a declared policy parameter as an exact decimal proportion."""
    amount = declared_decimal(value, label)
    if not Decimal("0") < amount < Decimal("1"):
        raise ContractError(f"{label} must lie in (0, 1)")
    return amount


def shortest_roundtrip_decimal(value: Any) -> Decimal:
    """Shortest round-trip decimal of a stored float. Does not alter the stored value."""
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


def canonical_loan_key(value: Any) -> str:
    key = str(value if value is not None else "").strip()
    if not key:
        raise IntegrityError("loan identifier is missing")
    return key


def format_decimal(value: Decimal) -> str:
    return format(value, "f")


def reject_future_fields(row: Mapping[str, Any]) -> None:
    lowered = {str(name).strip().lower() for name in row}
    for field in FORBIDDEN_DECISION_FIELDS:
        if field in lowered:
            raise IntegrityError("decision input contains future or outcome information")


def require_alias_identity(*, recipe: str, family: str, specification: str) -> None:
    if recipe not in REPLAY_ALIASES:
        raise IntegrityError("recipe is not declared")
    if family != ALIAS_FAMILY[recipe] or specification != ALIAS_SPECIFICATION[recipe]:
        raise IntegrityError("family or specification does not match the recipe")


@dataclass(frozen=True)
class PayoffSchedule:
    scenario_id: str
    gain_per_upb: Decimal
    loss_per_upb: Decimal

    def terms(self, entry_upb: Decimal) -> tuple[Decimal, Decimal]:
        return (self.gain_per_upb * entry_upb, self.loss_per_upb * entry_upb)

    def to_dict(self) -> dict[str, str]:
        return {
            "scenario_id": self.scenario_id,
            "gain_per_upb": format_decimal(self.gain_per_upb),
            "loss_per_upb": format_decimal(self.loss_per_upb),
        }


@dataclass(frozen=True)
class PolicyConfig:
    tau: float
    q: float
    schedules: tuple[PayoffSchedule, ...]
    primary_scenario_id: str
    near_band_low: float = NEAR_BAND_LOW
    near_band_high: float = NEAR_BAND_HIGH
    tau_declared: Decimal = Decimal("0")
    q_declared: Decimal = Decimal("0")

    def schedule(self, scenario_id: str | None = None) -> PayoffSchedule:
        wanted = self.primary_scenario_id if scenario_id is None else scenario_id
        for item in self.schedules:
            if item.scenario_id == wanted:
                return item
        raise ContractError("requested payoff scenario is not declared")

    def to_dict(self) -> dict[str, Any]:
        return {
            "tau": self.tau,
            "q": self.q,
            "tau_declared": format_decimal(self.tau_declared),
            "q_declared": format_decimal(self.q_declared),
            "primary_scenario_id": self.primary_scenario_id,
            "near_band_low": self.near_band_low,
            "near_band_high": self.near_band_high,
            "schedules": [item.to_dict() for item in self.schedules],
            "tie_rule": "oriented_margin_then_canonical_loan_key",
            "threshold_rule": "strict_decimal_probability_less_than_tau",
            "quota_rule": "declared_decimal_integer_ratio_floor_division",
            "scenario_rule": "probability_times_gain_plus_loss_strictly_less_than_gain",
            "numeric_semantics": dict(NUMERIC_SEMANTICS),
        }


def illustrative_schedule(
    *,
    tau: float,
    scale: Decimal | str | float = ILLUSTRATIVE_PAYOFF_SCALE,
    scenario_id: str = "base",
) -> PayoffSchedule:
    tau_dec = declared_proportion(tau, "tau")
    scale_value = parse_payoff(scale, "payoff scale")
    return PayoffSchedule(
        scenario_id=scenario_id,
        gain_per_upb=scale_value * tau_dec,
        loss_per_upb=scale_value * (Decimal("1") - tau_dec),
    )


def stress_loss_schedule(base: PayoffSchedule, factor: Decimal | str | float, scenario_id: str) -> PayoffSchedule:
    multiplier = parse_payoff(factor, "stress factor")
    return PayoffSchedule(
        scenario_id=scenario_id,
        gain_per_upb=base.gain_per_upb,
        loss_per_upb=base.loss_per_upb * multiplier,
    )


def build_policy_config(
    *,
    tau: Any,
    q: Any,
    schedules: tuple[PayoffSchedule, ...] | None = None,
    payoff_scale: Any = ILLUSTRATIVE_PAYOFF_SCALE,
    primary_scenario_id: str = "base",
) -> PolicyConfig:
    tau_declared = declared_proportion(tau, "tau")
    q_declared = declared_proportion(q, "q")
    tau_value = float(tau_declared)
    q_value = float(q_declared)
    if schedules is None:
        base = illustrative_schedule(tau=tau_declared, scale=payoff_scale, scenario_id="base")
        schedules = (
            base,
            stress_loss_schedule(base, Decimal("0.5"), "half_loss"),
            stress_loss_schedule(base, Decimal("2"), "double_loss"),
        )
    if not schedules:
        raise ContractError("at least one payoff schedule is required")
    ids = [item.scenario_id for item in schedules]
    if len(ids) != len(set(ids)):
        raise ContractError("payoff scenario identifiers must be unique")
    if primary_scenario_id not in ids:
        raise ContractError("primary payoff scenario is not declared")
    return PolicyConfig(
        tau=tau_value,
        q=q_value,
        schedules=schedules,
        primary_scenario_id=primary_scenario_id,
        tau_declared=tau_declared,
        q_declared=q_declared,
    )


@dataclass(frozen=True)
class CandidateRecord:
    loan_identifier: str
    decision_month: str
    launch: int
    family: str
    specification: str
    recipe: str
    strategy: str
    scheduled_update: int
    effective_base_update: int
    effective_mapping_update: int
    oriented_margin: float
    predicted_probability: float
    entry_upb: Decimal
    safeguard_version: str

    def key(self) -> tuple[str, str]:
        return (self.loan_identifier, self.decision_month)

    def coverage_key(self) -> tuple[Any, ...]:
        return (
            self.loan_identifier,
            self.decision_month,
            self.launch,
            self.recipe,
            self.strategy,
        )


@dataclass(frozen=True)
class OutcomeRecord:
    loan_identifier: str
    decision_month: str
    outcome_state: str
    binary_label: int | None
    mature: bool

    def key(self) -> tuple[str, str]:
        return (self.loan_identifier, self.decision_month)


@dataclass(frozen=True)
class DecisionRecord:
    candidate: CandidateRecord
    policy_id: str
    selected: bool
    quota_k: int | None
    boundary_tie: bool
    safeguard_probability_tie: bool
    scenario_id: str
    gain: Decimal
    loss: Decimal
    near_band: bool
    below_tau: bool
    control_month: bool
    carry_forward: bool
    contract_version: str
    policy_tau: float
    policy_q: float

    def to_row(self) -> dict[str, Any]:
        row = {
            "loan_identifier": self.candidate.loan_identifier,
            "decision_month": self.candidate.decision_month,
            "launch": self.candidate.launch,
            "family": self.candidate.family,
            "specification": self.candidate.specification,
            "recipe": self.candidate.recipe,
            "strategy": self.candidate.strategy,
            "scheduled_update": self.candidate.scheduled_update,
            "effective_base_update": self.candidate.effective_base_update,
            "effective_mapping_update": self.candidate.effective_mapping_update,
            "oriented_margin": self.candidate.oriented_margin,
            "predicted_probability": self.candidate.predicted_probability,
            "entry_upb": format_decimal(self.candidate.entry_upb),
            "safeguard_version": self.candidate.safeguard_version,
            "policy_id": self.policy_id,
            "selected": self.selected,
            "quota_k": "" if self.quota_k is None else self.quota_k,
            "boundary_tie": self.boundary_tie,
            "safeguard_probability_tie": self.safeguard_probability_tie,
            "scenario_id": self.scenario_id,
            "gain": format_decimal(self.gain),
            "loss": format_decimal(self.loss),
            "near_band": self.near_band,
            "below_tau": self.below_tau,
            "control_month": self.control_month,
            "carry_forward": self.carry_forward,
            "contract_version": self.contract_version,
            "policy_tau": self.policy_tau,
            "policy_q": self.policy_q,
        }
        return row


def membership_group(selected_a: bool, selected_b: bool) -> str:
    if selected_a and selected_b:
        return "both"
    if (not selected_a) and selected_b:
        return "added"
    if selected_a and (not selected_b):
        return "dropped"
    return "neither"
