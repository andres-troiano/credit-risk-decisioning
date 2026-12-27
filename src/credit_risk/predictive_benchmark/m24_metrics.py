"""M2.4 predictive assessment metrics. Independent of mapping fits.

Consume saved predictions only after the M2.1 delayed-assessment gate.
Evaluate the staged safeguarded probabilities exactly. Do not refit mappings,
reclip probabilities, or select winners.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import minimize

from credit_risk.analytical_dataset.m13_access import KeyRow
from credit_risk.analytical_dataset.m13_calendar import CalendarError, is_mature_at, require_iso_month
from credit_risk.predictive_benchmark.m21_access import M2AssessmentBatch
from credit_risk.predictive_benchmark.m21_contract import (
    DIAGNOSTIC_MAPPING_VARIANTS,
    PRIMARY_CALIBRATION_SCENARIO,
    PRIMARY_MAPPING_VARIANT,
    SENSITIVITY_CALIBRATION_SCENARIOS,
)
from credit_risk.predictive_benchmark.m21_identity import DataLineage, IdentityError, validate_mapping_request
from credit_risk.predictive_benchmark.m21_predictions import FailureRecord, MappedPrediction, MarginRecord
from credit_risk.predictive_benchmark.m24_calibration import (
    SAFEGUARD_EPS,
    SAFEGUARD_LOWER,
    SAFEGUARD_UPPER,
    SAFEGUARD_VERSION,
)


METRICS_VERSION = "m2.4-assessment-metrics-v1"
PROBABILITY_EPS = SAFEGUARD_EPS
PROBABILITY_LOWER = SAFEGUARD_LOWER
PROBABILITY_UPPER = SAFEGUARD_UPPER
LOGIT_CONVENTION = "natural_log_logit_of_staged_safeguarded_probability"
PAIRED_LOSS_DIRECTION = "alternative_minus_primary"
ASSESSMENT_OPERATION = "m2_later_assessment"
AGE_FIELD = "age_at_most_six"
DIAGNOSTIC_MAX_ITER = 100
DIAGNOSTIC_GRAD_TOL = 1e-10
DIAGNOSTIC_COEF_LIMIT = 40.0


class MetricsError(Exception):
    """Safe assessment-metric failure. Messages never include row contents."""


@dataclass(frozen=True)
class MetricValue:
    value: float | None
    available: bool
    reason: str | None
    numerator: float | None = None
    denominator: float | None = None

    def __post_init__(self) -> None:
        if self.available:
            if self.value is None or not math.isfinite(self.value):
                raise MetricsError("available metric is missing a finite value")
            if self.reason is not None:
                raise MetricsError("available metric carries an unavailable reason")
        else:
            if self.value is not None:
                raise MetricsError("unavailable metric cannot carry a numeric value")
            if not str(self.reason or "").strip():
                raise MetricsError("unavailable metric is missing a reason")


@dataclass(frozen=True)
class AssessmentScope:
    lineage: DataLineage
    candidate_id: str
    family: str
    specification: str
    update_year: int
    decision_month: str
    mapping_variant: str
    calibration_scenario: str
    base_ref: str
    mapping_ref: str | None
    assessment_cutoff: str


@dataclass(frozen=True)
class CoverageSupport:
    n_eligible: int
    n_events: int
    n_negatives: int
    n_unresolved: int
    n_resolved: int
    expected_keys: int
    complete: bool
    missing_keys: int
    extra_keys: int


@dataclass(frozen=True)
class OrderingReport:
    n_original_margin_ties: int
    n_induced_probability_ties: int
    n_reversals: int
    n_inconsistent_tied_margins: int
    reversed: bool
    safeguard_or_precision_ties: bool


@dataclass(frozen=True)
class CalibrationDiagnostic:
    kind: str
    available: bool
    reason: str | None
    intercept: float | None
    slope: float | None
    n_resolved: int
    n_events: int
    logit_convention: str = LOGIT_CONVENTION


@dataclass(frozen=True)
class EligiblePredictionSummary:
    n_eligible: int
    mean_predicted_probability: MetricValue
    note: str = "all_eligible_predictions_including_unresolved"


@dataclass(frozen=True)
class MonthAssessment:
    scope: AssessmentScope
    metrics_version: str
    safeguard_version: str
    support: CoverageSupport
    log_loss: MetricValue
    brier: MetricValue
    observed_event_rate: MetricValue
    predicted_event_rate: MetricValue
    observed_expected_ratio: MetricValue
    auc: MetricValue
    single_class: bool
    empty_resolved: bool
    ordering: OrderingReport
    calibration_in_the_large: CalibrationDiagnostic
    calibration_intercept_slope: CalibrationDiagnostic
    eligible_prediction_summary: EligiblePredictionSummary
    age_restricted: bool


@dataclass(frozen=True)
class AggregateAssessment:
    mapping_variant: str
    calibration_scenario: str
    metrics_version: str
    expected_months: tuple[str, ...]
    present_months: tuple[str, ...]
    missing_months: tuple[str, ...]
    failed: bool
    failure_reasons: tuple[str, ...]
    complete: bool
    eligible_for_comparison: bool
    n_eligible: int
    n_events: int
    n_negatives: int
    n_unresolved: int
    n_resolved: int
    n_months_present: int
    n_contributing_loss_months: int
    n_contributing_auc_months: int
    n_single_class_months: int
    n_empty_resolved_months: int
    loan_weighted_log_loss: MetricValue
    loan_weighted_brier: MetricValue
    loan_weighted_observed_event_rate: MetricValue
    loan_weighted_predicted_event_rate: MetricValue
    loan_weighted_observed_expected_ratio: MetricValue
    equal_month_log_loss: MetricValue
    equal_month_brier: MetricValue
    equal_month_auc: MetricValue
    annual_log_loss: dict[str, MetricValue]
    annual_equal_month_log_loss: dict[str, MetricValue]
    monthly: tuple[MonthAssessment, ...]
    selection_metric: MetricValue
    note: str = "no_winner_selected"


@dataclass(frozen=True)
class PairedLossComparison:
    direction: str
    primary_variant: str
    primary_scenario: str
    alternative_variant: str
    alternative_scenario: str
    available: bool
    reason: str | None
    n_paired_resolved: int
    mean_loss_difference: MetricValue
    primary_mean_loss: MetricValue
    alternative_mean_loss: MetricValue


@dataclass(frozen=True)
class _JoinedRow:
    loan_identifier: str
    decision_month: str
    raw_margin: float
    predicted_probability: float
    outcome_state: str
    binary_label: int | None
    age_at_most_six: bool
    resolved: bool


def unavailable(reason: str, *, denominator: float | None = None) -> MetricValue:
    return MetricValue(
        value=None,
        available=False,
        reason=reason,
        numerator=None,
        denominator=denominator,
    )


def available(value: float, *, numerator: float | None = None, denominator: float | None = None) -> MetricValue:
    return MetricValue(
        value=float(value),
        available=True,
        reason=None,
        numerator=numerator,
        denominator=denominator,
    )


def require_safeguarded_probability(value: Any) -> float:
    try:
        probability = float(value)
    except (TypeError, ValueError) as exc:
        raise MetricsError("probability is not numeric") from exc
    if not math.isfinite(probability):
        raise MetricsError("probability is not finite")
    if probability <= 0.0 or probability >= 1.0:
        raise MetricsError("metric received an unsafeguarded probability endpoint")
    if probability < PROBABILITY_LOWER or probability > PROBABILITY_UPPER:
        raise MetricsError("probability is outside the safeguarded assessment domain")
    return probability


def _finite_margin(value: Any) -> float:
    try:
        margin = float(value)
    except (TypeError, ValueError) as exc:
        raise MetricsError("margin is not numeric") from exc
    if not math.isfinite(margin):
        raise MetricsError("margin is not finite")
    return margin


def natural_log_loss(probability: float, label: int) -> float:
    p = require_safeguarded_probability(probability)
    if label == 1:
        return -math.log(p)
    if label == 0:
        return -math.log(1.0 - p)
    raise MetricsError("log loss requires a binary resolved label")


def brier_score(probability: float, label: int) -> float:
    p = require_safeguarded_probability(probability)
    if label not in {0, 1}:
        raise MetricsError("Brier score requires a binary resolved label")
    delta = p - float(label)
    return delta * delta


def logit_probability(probability: float) -> float:
    p = require_safeguarded_probability(probability)
    return math.log(p) - math.log1p(-p)


def _truthy_age(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    token = str(value or "").strip().lower()
    if token in {"true", "1", "yes"}:
        return True
    if token in {"false", "0", "no"}:
        return False
    raise MetricsError("age eligibility metadata is invalid")


def _resolved_label(state: str, label: Any) -> tuple[bool, int | None]:
    if state == "E":
        if label != 1:
            raise MetricsError("outcome state and label are inconsistent")
        return True, 1
    if state == "N":
        if label != 0:
            raise MetricsError("outcome state and label are inconsistent")
        return True, 0
    if state == "U":
        if label is not None:
            raise MetricsError("unresolved outcome cannot carry a binary label")
        return False, None
    raise MetricsError("outcome state is invalid")


def _scope_from_batch(batch: M2AssessmentBatch) -> AssessmentScope:
    if not batch.predictions:
        raise MetricsError("assessment batch has no staged predictions")
    first = batch.predictions[0]
    mapping_ref = first.get("mapping_ref")
    return AssessmentScope(
        lineage=batch.lineage,
        candidate_id=str(first.get("candidate_id") or ""),
        family=batch.family,
        specification=batch.specification,
        update_year=int(batch.update_year),
        decision_month=batch.scoring_month,
        mapping_variant=batch.mapping_variant,
        calibration_scenario=batch.calibration_scenario,
        base_ref=str(first.get("base_ref") or ""),
        mapping_ref=None if mapping_ref in {None, ""} else str(mapping_ref),
        assessment_cutoff=batch.assessment_cutoff,
    )


def _mapping_token(value: Any) -> str | None:
    if value in {None, ""}:
        return None
    return str(value)


def _staged_lookup(
    staged_rows: Sequence[MappedPrediction | Mapping[str, Any]] | None,
) -> dict[tuple[str, str], Mapping[str, Any] | MappedPrediction]:
    lookup: dict[tuple[str, str], Mapping[str, Any] | MappedPrediction] = {}
    if not staged_rows:
        return lookup
    for row in staged_rows:
        if isinstance(row, MappedPrediction):
            pair = (row.key.loan_identifier, row.key.decision_month)
        elif isinstance(row, MarginRecord):
            raise MetricsError("staged margin rows do not include safeguarded probabilities")
        else:
            pair = (str(row.get("loan_identifier") or ""), str(row.get("decision_month") or ""))
        if pair in lookup:
            raise MetricsError("staged rows contain a duplicate key")
        lookup[pair] = row
    return lookup


def _probability_from_sources(
    prediction: Mapping[str, Any],
    staged: Mapping[str, Any] | MappedPrediction | None,
) -> float:
    if "predicted_probability" in prediction and prediction.get("predicted_probability") is not None:
        return require_safeguarded_probability(prediction.get("predicted_probability"))
    if staged is None:
        raise MetricsError("assessment is missing a staged safeguarded probability")
    if isinstance(staged, MappedPrediction):
        return require_safeguarded_probability(staged.predicted_probability)
    if "predicted_probability" not in staged:
        raise MetricsError("assessment is missing a staged safeguarded probability")
    return require_safeguarded_probability(staged.get("predicted_probability"))


def join_assessment_rows(
    batch: M2AssessmentBatch,
    expected_keys: Sequence[KeyRow],
    *,
    staged_rows: Sequence[MappedPrediction | Mapping[str, Any]] | None = None,
    age_at_most_six_only: bool = False,
) -> tuple[AssessmentScope, tuple[_JoinedRow, ...], CoverageSupport]:
    if not isinstance(batch, M2AssessmentBatch):
        raise MetricsError("assessment requires an M2.1 later-assessment batch")
    if batch.operation != ASSESSMENT_OPERATION:
        raise MetricsError("predictions were not consumed after the delayed-assessment gate")
    try:
        require_iso_month(batch.scoring_month, "scoring month")
        require_iso_month(batch.assessment_cutoff, "assessment cutoff")
        validate_mapping_request(batch.mapping_variant, batch.calibration_scenario)
    except (CalendarError, IdentityError) as exc:
        raise MetricsError(str(exc)) from exc
    if not is_mature_at(batch.scoring_month, batch.assessment_cutoff):
        raise MetricsError("assessment cohort is immature at the cutoff")
    expected = [(key.loan_identifier, key.decision_month) for key in expected_keys]
    if len(expected) != len(set(expected)):
        raise MetricsError("expected scoring membership contains duplicate keys")
    if any(month != batch.scoring_month for _loan, month in expected):
        raise MetricsError("expected scoring membership contains a month mismatch")
    observed_keys = [(key.loan_identifier, key.decision_month) for key in batch.keys]
    if len(observed_keys) != len(set(observed_keys)):
        raise MetricsError("assessment keys contain duplicates")
    if set(observed_keys) != set(expected) or len(observed_keys) != len(expected):
        raise MetricsError("assessment keys do not match independent scoring membership")
    if not (
        len(batch.predictions) == len(batch.outcomes) == len(batch.exposure) == len(batch.keys)
    ):
        raise MetricsError("assessment rows are not aligned")
    staged = _staged_lookup(staged_rows)
    joined: list[_JoinedRow] = []
    seen: set[tuple[str, str]] = set()
    scope = _scope_from_batch(batch)
    if scope.candidate_id == "" or scope.base_ref == "":
        raise MetricsError("assessment scope is incomplete")
    for key, prediction, outcome, exposure in zip(
        batch.keys, batch.predictions, batch.outcomes, batch.exposure, strict=True
    ):
        pair = (key.loan_identifier, key.decision_month)
        if pair in seen:
            raise MetricsError("duplicate assessment key")
        seen.add(pair)
        if (
            str(prediction.get("loan_identifier") or "") != key.loan_identifier
            or str(prediction.get("decision_month") or "") != key.decision_month
        ):
            raise MetricsError("prediction key does not match the assessment key")
        if (
            str(outcome.get("loan_identifier") or "") != key.loan_identifier
            or str(outcome.get("decision_month") or "") != key.decision_month
        ):
            raise MetricsError("outcome key does not match the assessment key")
        if str(prediction.get("candidate_id") or "") != scope.candidate_id:
            raise MetricsError("prediction candidate does not match the assessment scope")
        if str(prediction.get("family") or "") != batch.family:
            raise MetricsError("prediction family does not match the assessment scope")
        if str(prediction.get("specification") or "") != batch.specification:
            raise MetricsError("prediction specification does not match the assessment scope")
        if int(prediction.get("update_year")) != batch.update_year:
            raise MetricsError("prediction update does not match the assessment scope")
        if str(prediction.get("mapping_variant") or "") != batch.mapping_variant:
            raise MetricsError("prediction variant does not match the assessment scope")
        if str(prediction.get("calibration_scenario") or "") != batch.calibration_scenario:
            raise MetricsError("prediction scenario does not match the assessment scope")
        if str(prediction.get("base_ref") or "") != scope.base_ref:
            raise MetricsError("prediction base reference is stale or mismatched")
        if _mapping_token(prediction.get("mapping_ref")) != scope.mapping_ref:
            raise MetricsError("prediction mapping reference is stale or mismatched")
        if tuple(
            prediction.get(name)
            for name in (
                "run_id",
                "index_version",
                "m11_dataset_version",
                "m12_dataset_version",
                "access_version",
                "calendar_version",
                "contract_version",
            )
        ) != batch.lineage.as_key():
            raise MetricsError("prediction lineage does not match the assessment run")
        availability = str(outcome.get("availability_month") or "")
        if availability > batch.assessment_cutoff:
            raise MetricsError("assessment attached an immature cohort")
        resolved, label = _resolved_label(
            str(outcome.get("outcome_state") or ""),
            outcome.get("binary_label"),
        )
        staged_row = staged.get(pair)
        if staged_rows is not None and staged_row is None:
            raise MetricsError("staged rows are missing an assessment key")
        assessed_margin = _finite_margin(prediction.get("raw_margin"))
        if staged_row is not None:
            _validate_staged_row(staged_row, batch, scope, assessed_margin)
        has_assessed_probability = (
            "predicted_probability" in prediction and prediction.get("predicted_probability") is not None
        )
        if has_assessed_probability and staged_row is not None:
            assessed_probability = require_safeguarded_probability(prediction.get("predicted_probability"))
            staged_probability = _probability_from_sources({}, staged_row)
            if staged_probability != assessed_probability:
                raise MetricsError("staged probability conflicts with the assessed probability")
            probability = assessed_probability
        else:
            probability = _probability_from_sources(prediction, staged_row)
        joined.append(
            _JoinedRow(
                loan_identifier=key.loan_identifier,
                decision_month=key.decision_month,
                raw_margin=assessed_margin,
                predicted_probability=probability,
                outcome_state=str(outcome.get("outcome_state") or ""),
                binary_label=label,
                age_at_most_six=_truthy_age(exposure.get(AGE_FIELD)),
                resolved=resolved,
            )
        )
    if staged_rows is not None and set(staged) != seen:
        raise MetricsError("staged rows do not match assessment keys")
    selected = tuple(
        row for row in joined if (row.age_at_most_six or not age_at_most_six_only)
    )
    n_events = sum(1 for row in selected if row.binary_label == 1)
    n_negatives = sum(1 for row in selected if row.binary_label == 0)
    n_unresolved = sum(1 for row in selected if not row.resolved)
    support = CoverageSupport(
        n_eligible=len(selected),
        n_events=n_events,
        n_negatives=n_negatives,
        n_unresolved=n_unresolved,
        n_resolved=n_events + n_negatives,
        expected_keys=len(expected),
        complete=True,
        missing_keys=0,
        extra_keys=0,
    )
    return scope, selected, support


def _validate_staged_row(
    staged_row: Mapping[str, Any] | MappedPrediction,
    batch: M2AssessmentBatch,
    scope: AssessmentScope,
    assessed_margin: float,
) -> None:
    if isinstance(staged_row, MappedPrediction):
        if staged_row.key.lineage != batch.lineage:
            raise MetricsError("staged row lineage does not match the assessment")
        if staged_row.key.candidate.candidate_id != scope.candidate_id:
            raise MetricsError("staged row candidate does not match the assessment")
        if staged_row.key.update_year != batch.update_year:
            raise MetricsError("staged row update does not match the assessment")
        if staged_row.key.decision_month != batch.scoring_month:
            raise MetricsError("staged row month does not match the assessment")
        if staged_row.key.mapping_variant != batch.mapping_variant:
            raise MetricsError("staged row variant does not match the assessment")
        if staged_row.key.calibration_scenario != batch.calibration_scenario:
            raise MetricsError("staged row scenario does not match the assessment")
        if staged_row.key.base_ref != scope.base_ref:
            raise MetricsError("staged row base reference is stale or mismatched")
        if staged_row.key.mapping_ref != scope.mapping_ref:
            raise MetricsError("staged row mapping reference is stale or mismatched")
        if staged_row.raw_margin != assessed_margin:
            raise MetricsError("staged margin does not match the assessed margin")
        return
    if str(staged_row.get("mapping_variant") or batch.mapping_variant) != batch.mapping_variant:
        raise MetricsError("staged row variant does not match the assessment")
    if (
        str(staged_row.get("calibration_scenario") or batch.calibration_scenario)
        != batch.calibration_scenario
    ):
        raise MetricsError("staged row scenario does not match the assessment")
    if "raw_margin" in staged_row and _finite_margin(staged_row.get("raw_margin")) != assessed_margin:
        raise MetricsError("staged margin does not match the assessed margin")
    if "candidate_id" in staged_row and str(staged_row.get("candidate_id") or "") != scope.candidate_id:
        raise MetricsError("staged row candidate does not match the assessment")
    if "base_ref" in staged_row and str(staged_row.get("base_ref") or "") != scope.base_ref:
        raise MetricsError("staged row base reference is stale or mismatched")
    if "mapping_ref" in staged_row and _mapping_token(staged_row.get("mapping_ref")) != scope.mapping_ref:
        raise MetricsError("staged row mapping reference is stale or mismatched")
    if "update_year" in staged_row and int(staged_row.get("update_year")) != batch.update_year:
        raise MetricsError("staged row update does not match the assessment")
    if "safeguard_version" in staged_row and str(staged_row.get("safeguard_version") or "") != SAFEGUARD_VERSION:
        raise MetricsError("staged row safeguard metadata is incompatible")
    if "run_id" in staged_row and str(staged_row.get("run_id") or "") != batch.lineage.run_id:
        raise MetricsError("staged row lineage does not match the assessment")


def _mean_metric(values: Sequence[float], *, empty_reason: str) -> MetricValue:
    if not values:
        return unavailable(empty_reason, denominator=0.0)
    total = float(sum(values))
    n = float(len(values))
    return available(total / n, numerator=total, denominator=n)


def within_month_auc(margins: Sequence[float], labels: Sequence[int]) -> MetricValue:
    if len(margins) != len(labels):
        raise MetricsError("AUC inputs are not aligned")
    n = len(margins)
    if n == 0:
        return unavailable("empty_month", denominator=0.0)
    n_pos = sum(1 for label in labels if label == 1)
    n_neg = sum(1 for label in labels if label == 0)
    if n_pos + n_neg != n:
        raise MetricsError("AUC requires resolved binary labels")
    if n_pos == 0 or n_neg == 0:
        return unavailable("single_class_month", denominator=0.0)
    order = sorted(range(n), key=lambda i: (margins[i], i))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and margins[order[j]] == margins[order[i]]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    rank_sum_pos = sum(ranks[i] for i, label in enumerate(labels) if label == 1)
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return available(auc, numerator=rank_sum_pos, denominator=float(n_pos * n_neg))


def ordering_report(margins: Sequence[float], probabilities: Sequence[float]) -> OrderingReport:
    if len(margins) != len(probabilities):
        raise MetricsError("ordering inputs are not aligned")
    if not margins:
        return OrderingReport(0, 0, 0, 0, False, False)
    order = sorted(range(len(margins)), key=lambda i: (margins[i], probabilities[i], i))
    original_ties = 0
    induced_ties = 0
    reversals = 0
    inconsistent = 0
    for left, right in zip(order, order[1:]):
        if margins[left] == margins[right]:
            original_ties += 1
            if probabilities[left] != probabilities[right]:
                inconsistent += 1
        elif probabilities[left] == probabilities[right]:
            induced_ties += 1
        elif probabilities[left] > probabilities[right]:
            reversals += 1
    return OrderingReport(
        n_original_margin_ties=original_ties,
        n_induced_probability_ties=induced_ties,
        n_reversals=reversals,
        n_inconsistent_tied_margins=inconsistent,
        reversed=reversals > 0,
        safeguard_or_precision_ties=induced_ties > 0,
    )


def _sigmoid(values: np.ndarray) -> np.ndarray:
    out = np.empty_like(values, dtype=np.float64)
    positive = values >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    out[~positive] = exp_values / (1.0 + exp_values)
    return out


def _diagnostic_unavailable(kind: str, reason: str, n_resolved: int, n_events: int) -> CalibrationDiagnostic:
    return CalibrationDiagnostic(
        kind=kind,
        available=False,
        reason=reason,
        intercept=None,
        slope=None,
        n_resolved=n_resolved,
        n_events=n_events,
    )


def _fit_offset(logits: np.ndarray, labels: np.ndarray) -> CalibrationDiagnostic:
    n = int(labels.size)
    n_events = int(labels.sum())
    if n == 0:
        return _diagnostic_unavailable("calibration_in_the_large", "no_resolved_rows", n, n_events)
    if n_events == 0 or n_events == n:
        return _diagnostic_unavailable("calibration_in_the_large", "single_class", n, n_events)

    def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
        offset = float(params[0])
        pred = _sigmoid(offset + logits)
        loss = float(-np.mean(labels * np.log(pred) + (1.0 - labels) * np.log(1.0 - pred)))
        grad = np.array([float(np.mean(pred - labels))], dtype=np.float64)
        return loss, grad

    result = minimize(
        lambda p: objective(p)[0],
        x0=np.array([0.0], dtype=np.float64),
        jac=lambda p: objective(p)[1],
        method="BFGS",
        options={"maxiter": DIAGNOSTIC_MAX_ITER, "gtol": DIAGNOSTIC_GRAD_TOL},
    )
    intercept = float(result.x[0])
    _loss, grad = objective(result.x)
    if (not result.success) or (not math.isfinite(intercept)) or abs(intercept) > DIAGNOSTIC_COEF_LIMIT:
        return _diagnostic_unavailable("calibration_in_the_large", "undefined_fit", n, n_events)
    if abs(float(grad[0])) > 1e-6:
        return _diagnostic_unavailable("calibration_in_the_large", "undefined_fit", n, n_events)
    return CalibrationDiagnostic(
        kind="calibration_in_the_large",
        available=True,
        reason=None,
        intercept=intercept,
        slope=1.0,
        n_resolved=n,
        n_events=n_events,
    )


def _separation_flag(logits: np.ndarray, labels: np.ndarray) -> str | None:
    pos = logits[labels == 1]
    neg = logits[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return "single_class"
    if np.max(neg) < np.min(pos) or np.max(pos) < np.min(neg):
        return "separation"
    if np.max(neg) <= np.min(pos) or np.max(pos) <= np.min(neg):
        return "quasi_separation"
    return None


def _fit_intercept_slope(logits: np.ndarray, labels: np.ndarray) -> CalibrationDiagnostic:
    n = int(labels.size)
    n_events = int(labels.sum())
    if n == 0:
        return _diagnostic_unavailable("calibration_intercept_slope", "no_resolved_rows", n, n_events)
    if n_events == 0 or n_events == n:
        return _diagnostic_unavailable("calibration_intercept_slope", "single_class", n, n_events)
    if float(np.max(logits) - np.min(logits)) == 0.0:
        return _diagnostic_unavailable("calibration_intercept_slope", "no_predictor_variation", n, n_events)
    separated = _separation_flag(logits, labels)
    if separated in {"separation", "quasi_separation"}:
        return _diagnostic_unavailable("calibration_intercept_slope", separated, n, n_events)

    def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
        intercept = float(params[0])
        slope = float(params[1])
        pred = _sigmoid(intercept + slope * logits)
        loss = float(-np.mean(labels * np.log(pred) + (1.0 - labels) * np.log(1.0 - pred)))
        residual = pred - labels
        grad = np.array(
            [float(np.mean(residual)), float(np.mean(residual * logits))],
            dtype=np.float64,
        )
        return loss, grad

    result = minimize(
        lambda p: objective(p)[0],
        x0=np.array([0.0, 1.0], dtype=np.float64),
        jac=lambda p: objective(p)[1],
        method="BFGS",
        options={"maxiter": DIAGNOSTIC_MAX_ITER, "gtol": DIAGNOSTIC_GRAD_TOL},
    )
    intercept = float(result.x[0])
    slope = float(result.x[1])
    _loss, grad = objective(result.x)
    if (
        (not result.success)
        or (not math.isfinite(intercept))
        or (not math.isfinite(slope))
        or abs(intercept) > DIAGNOSTIC_COEF_LIMIT
        or abs(slope) > DIAGNOSTIC_COEF_LIMIT
        or float(np.max(np.abs(grad))) > 1e-6
    ):
        return _diagnostic_unavailable("calibration_intercept_slope", "undefined_fit", n, n_events)
    return CalibrationDiagnostic(
        kind="calibration_intercept_slope",
        available=True,
        reason=None,
        intercept=intercept,
        slope=slope,
        n_resolved=n,
        n_events=n_events,
    )


def _resolved_arrays(rows: Sequence[_JoinedRow]) -> tuple[list[float], list[float], list[int]]:
    margins: list[float] = []
    probabilities: list[float] = []
    labels: list[int] = []
    for row in rows:
        if not row.resolved:
            continue
        if row.binary_label not in {0, 1}:
            raise MetricsError("resolved row is missing a binary label")
        margins.append(row.raw_margin)
        probabilities.append(row.predicted_probability)
        labels.append(row.binary_label)
    return margins, probabilities, labels


def assess_month(
    batch: M2AssessmentBatch,
    expected_keys: Sequence[KeyRow],
    *,
    staged_rows: Sequence[MappedPrediction | Mapping[str, Any]] | None = None,
    age_at_most_six_only: bool = False,
) -> MonthAssessment:
    scope, rows, support = join_assessment_rows(
        batch,
        expected_keys,
        staged_rows=staged_rows,
        age_at_most_six_only=age_at_most_six_only,
    )
    margins, probabilities, labels = _resolved_arrays(rows)
    losses = [natural_log_loss(p, y) for p, y in zip(probabilities, labels, strict=True)]
    briers = [brier_score(p, y) for p, y in zip(probabilities, labels, strict=True)]
    empty_resolved = support.n_resolved == 0
    empty_reason = "no_resolved_rows" if empty_resolved else ""
    if support.n_resolved == 0:
        observed = unavailable("no_resolved_rows", denominator=0.0)
        predicted = unavailable("no_resolved_rows", denominator=0.0)
        ratio = unavailable("no_resolved_rows", denominator=0.0)
        log_loss = unavailable("no_resolved_rows", denominator=0.0)
        brier = unavailable("no_resolved_rows", denominator=0.0)
    else:
        observed_num = float(sum(labels))
        predicted_num = float(sum(probabilities))
        observed = available(
            observed_num / support.n_resolved,
            numerator=observed_num,
            denominator=float(support.n_resolved),
        )
        predicted = available(
            predicted_num / support.n_resolved,
            numerator=predicted_num,
            denominator=float(support.n_resolved),
        )
        if predicted_num == 0.0:
            ratio = unavailable("zero_expected_events", denominator=0.0)
        else:
            ratio = available(
                observed_num / predicted_num,
                numerator=observed_num,
                denominator=predicted_num,
            )
        log_loss = _mean_metric(losses, empty_reason=empty_reason or "no_resolved_rows")
        brier = _mean_metric(briers, empty_reason=empty_reason or "no_resolved_rows")
    single_class = support.n_resolved > 0 and (support.n_events == 0 or support.n_negatives == 0)
    auc = within_month_auc(margins, labels)
    logits = np.array([logit_probability(p) for p in probabilities], dtype=np.float64)
    label_array = np.array(labels, dtype=np.float64)
    eligible_probs = [row.predicted_probability for row in rows]
    eligible_summary = EligiblePredictionSummary(
        n_eligible=len(rows),
        mean_predicted_probability=_mean_metric(
            eligible_probs,
            empty_reason="no_eligible_rows",
        ),
    )
    return MonthAssessment(
        scope=scope,
        metrics_version=METRICS_VERSION,
        safeguard_version=SAFEGUARD_VERSION,
        support=support,
        log_loss=log_loss,
        brier=brier,
        observed_event_rate=observed,
        predicted_event_rate=predicted,
        observed_expected_ratio=ratio,
        auc=auc,
        single_class=single_class,
        empty_resolved=empty_resolved,
        ordering=ordering_report(
            [row.raw_margin for row in rows],
            [row.predicted_probability for row in rows],
        ),
        calibration_in_the_large=_fit_offset(logits, label_array),
        calibration_intercept_slope=_fit_intercept_slope(logits, label_array),
        eligible_prediction_summary=eligible_summary,
        age_restricted=age_at_most_six_only,
    )


def _pool_mean(month_values: Sequence[MetricValue], weights: Sequence[int], *, reason: str) -> MetricValue:
    usable = [
        (metric, weight)
        for metric, weight in zip(month_values, weights, strict=True)
        if metric.available and weight > 0
    ]
    if not usable:
        return unavailable(reason, denominator=0.0)
    numerator = sum(float(metric.numerator or 0.0) for metric, _weight in usable)
    denominator = sum(float(metric.denominator or 0.0) for metric, _weight in usable)
    if denominator == 0.0:
        return unavailable(reason, denominator=0.0)
    return available(numerator / denominator, numerator=numerator, denominator=denominator)


def _equal_month_mean(month_values: Sequence[MetricValue], *, reason: str) -> MetricValue:
    usable = [metric.value for metric in month_values if metric.available and metric.value is not None]
    if not usable:
        return unavailable(reason, denominator=0.0)
    total = float(sum(usable))
    n = float(len(usable))
    return available(total / n, numerator=total, denominator=n)


def summarize_months(
    months: Sequence[MonthAssessment],
    *,
    expected_months: Sequence[str],
    failures: Sequence[FailureRecord] = (),
    mapping_variant: str | None = None,
    calibration_scenario: str | None = None,
) -> AggregateAssessment:
    expected = tuple(expected_months)
    if len(expected) != len(set(expected)):
        raise MetricsError("expected months contain duplicates")
    for month in expected:
        require_iso_month(month, "expected month")
    present = tuple(item.scope.decision_month for item in months)
    if len(present) != len(set(present)):
        raise MetricsError("monthly assessments contain a duplicate month")
    extra = [month for month in present if month not in set(expected)]
    if extra:
        raise MetricsError("assessment contains a month outside the declared membership")
    if months:
        variant = mapping_variant or months[0].scope.mapping_variant
        scenario = calibration_scenario or months[0].scope.calibration_scenario
        candidate_id = months[0].scope.candidate_id
        for item in months:
            if item.scope.mapping_variant != variant or item.scope.calibration_scenario != scenario:
                raise MetricsError("monthly assessments mix mapping scopes")
            if item.scope.candidate_id != candidate_id:
                raise MetricsError("monthly assessments mix candidates")
    else:
        if mapping_variant is None or calibration_scenario is None:
            raise MetricsError("empty assessment requires an explicit mapping scope")
        variant = mapping_variant
        scenario = calibration_scenario
        candidate_id = ""
    missing = tuple(month for month in expected if month not in set(present))
    expected_updates = {int(month[:4]) for month in expected}
    matched_failures = tuple(
        failure
        for failure in failures
        if failure.mapping_variant == variant
        and failure.calibration_scenario == scenario
        and failure.update_year in expected_updates
        and (candidate_id == "" or failure.candidate.candidate_id == candidate_id)
    )
    failed = bool(matched_failures)
    complete = (not missing) and (not failed) and bool(expected) and all(
        item.support.complete for item in months
    )
    n_eligible = sum(item.support.n_eligible for item in months)
    n_events = sum(item.support.n_events for item in months)
    n_negatives = sum(item.support.n_negatives for item in months)
    n_unresolved = sum(item.support.n_unresolved for item in months)
    n_resolved = sum(item.support.n_resolved for item in months)
    by_month = {item.scope.decision_month: item for item in months}
    ordered = tuple(by_month[month] for month in expected if month in by_month)
    loss_metrics = [item.log_loss for item in ordered]
    brier_metrics = [item.brier for item in ordered]
    auc_metrics = [item.auc for item in ordered]
    resolved_weights = [item.support.n_resolved for item in ordered]
    loan_loss = _pool_mean(loss_metrics, resolved_weights, reason="no_resolved_rows")
    loan_brier = _pool_mean(brier_metrics, resolved_weights, reason="no_resolved_rows")
    if n_resolved == 0:
        observed = unavailable("no_resolved_rows", denominator=0.0)
        predicted = unavailable("no_resolved_rows", denominator=0.0)
        ratio = unavailable("no_resolved_rows", denominator=0.0)
    else:
        observed = available(n_events / n_resolved, numerator=float(n_events), denominator=float(n_resolved))
        predicted_num = 0.0
        for item in ordered:
            if item.predicted_event_rate.available:
                predicted_num += float(item.predicted_event_rate.numerator or 0.0)
        predicted = available(
            predicted_num / n_resolved,
            numerator=predicted_num,
            denominator=float(n_resolved),
        )
        if predicted_num == 0.0:
            ratio = unavailable("zero_expected_events", denominator=0.0)
        else:
            ratio = available(
                float(n_events) / predicted_num,
                numerator=float(n_events),
                denominator=predicted_num,
            )
    annual_log_loss: dict[str, MetricValue] = {}
    annual_equal: dict[str, MetricValue] = {}
    years = sorted({month[:4] for month in expected})
    for year in years:
        year_items = [item for item in ordered if item.scope.decision_month.startswith(year)]
        annual_log_loss[year] = _pool_mean(
            [item.log_loss for item in year_items],
            [item.support.n_resolved for item in year_items],
            reason="no_resolved_rows",
        )
        annual_equal[year] = _equal_month_mean(
            [item.log_loss for item in year_items],
            reason="no_contributing_months",
        )
    selection = loan_loss if complete else unavailable("incomplete_primary_coverage")
    return AggregateAssessment(
        mapping_variant=variant,
        calibration_scenario=scenario,
        metrics_version=METRICS_VERSION,
        expected_months=expected,
        present_months=tuple(item.scope.decision_month for item in ordered),
        missing_months=missing,
        failed=failed,
        failure_reasons=tuple(failure.reason for failure in matched_failures),
        complete=complete,
        eligible_for_comparison=complete,
        n_eligible=n_eligible,
        n_events=n_events,
        n_negatives=n_negatives,
        n_unresolved=n_unresolved,
        n_resolved=n_resolved,
        n_months_present=len(ordered),
        n_contributing_loss_months=sum(1 for metric in loss_metrics if metric.available),
        n_contributing_auc_months=sum(1 for metric in auc_metrics if metric.available),
        n_single_class_months=sum(1 for item in ordered if item.single_class),
        n_empty_resolved_months=sum(1 for item in ordered if item.empty_resolved),
        loan_weighted_log_loss=loan_loss,
        loan_weighted_brier=loan_brier,
        loan_weighted_observed_event_rate=observed,
        loan_weighted_predicted_event_rate=predicted,
        loan_weighted_observed_expected_ratio=ratio,
        equal_month_log_loss=_equal_month_mean(loss_metrics, reason="no_contributing_months"),
        equal_month_brier=_equal_month_mean(brier_metrics, reason="no_contributing_months"),
        equal_month_auc=_equal_month_mean(auc_metrics, reason="no_contributing_months"),
        annual_log_loss=annual_log_loss,
        annual_equal_month_log_loss=annual_equal,
        monthly=ordered,
        selection_metric=selection,
    )


def _require_same_base_scope(primary: MonthAssessment, alternative: MonthAssessment) -> None:
    left = primary.scope
    right = alternative.scope
    if left.lineage != right.lineage:
        raise MetricsError("paired comparison lineage mismatch")
    if left.candidate_id != right.candidate_id:
        raise MetricsError("paired comparison candidate mismatch")
    if left.specification != right.specification or left.family != right.family:
        raise MetricsError("paired comparison specification mismatch")
    if left.update_year != right.update_year or left.decision_month != right.decision_month:
        raise MetricsError("paired comparison month mismatch")
    if left.base_ref != right.base_ref:
        raise MetricsError("paired comparison base reference mismatch")


def _allowed_pair(primary: AssessmentScope, alternative: AssessmentScope) -> None:
    if (
        primary.mapping_variant == PRIMARY_MAPPING_VARIANT
        and primary.calibration_scenario == PRIMARY_CALIBRATION_SCENARIO
        and alternative.mapping_variant in DIAGNOSTIC_MAPPING_VARIANTS
        and alternative.calibration_scenario == PRIMARY_CALIBRATION_SCENARIO
    ):
        return
    if (
        primary.mapping_variant == PRIMARY_MAPPING_VARIANT
        and primary.calibration_scenario == PRIMARY_CALIBRATION_SCENARIO
        and alternative.mapping_variant == PRIMARY_MAPPING_VARIANT
        and alternative.calibration_scenario in SENSITIVITY_CALIBRATION_SCENARIOS
    ):
        return
    raise MetricsError("paired comparison is outside the declared mapping or scenario contrast")


def paired_month_loss(
    primary_batch: M2AssessmentBatch,
    alternative_batch: M2AssessmentBatch,
    expected_keys: Sequence[KeyRow],
    *,
    primary_staged: Sequence[MappedPrediction | Mapping[str, Any]] | None = None,
    alternative_staged: Sequence[MappedPrediction | Mapping[str, Any]] | None = None,
    age_at_most_six_only: bool = False,
) -> PairedLossComparison:
    _scope_p, primary_rows, _support_p = join_assessment_rows(
        primary_batch,
        expected_keys,
        staged_rows=primary_staged,
        age_at_most_six_only=age_at_most_six_only,
    )
    _scope_a, alternative_rows, _support_a = join_assessment_rows(
        alternative_batch,
        expected_keys,
        staged_rows=alternative_staged,
        age_at_most_six_only=age_at_most_six_only,
    )
    primary_month = assess_month(
        primary_batch,
        expected_keys,
        staged_rows=primary_staged,
        age_at_most_six_only=age_at_most_six_only,
    )
    alternative_month = assess_month(
        alternative_batch,
        expected_keys,
        staged_rows=alternative_staged,
        age_at_most_six_only=age_at_most_six_only,
    )
    _require_same_base_scope(primary_month, alternative_month)
    _allowed_pair(primary_month.scope, alternative_month.scope)
    primary_map = {
        (row.loan_identifier, row.decision_month): row for row in primary_rows if row.resolved
    }
    alternative_map = {
        (row.loan_identifier, row.decision_month): row for row in alternative_rows if row.resolved
    }
    if set(primary_map) != set(alternative_map):
        metric = unavailable("missing_paired_support")
        return PairedLossComparison(
            direction=PAIRED_LOSS_DIRECTION,
            primary_variant=primary_month.scope.mapping_variant,
            primary_scenario=primary_month.scope.calibration_scenario,
            alternative_variant=alternative_month.scope.mapping_variant,
            alternative_scenario=alternative_month.scope.calibration_scenario,
            available=False,
            reason="missing_paired_support",
            n_paired_resolved=0,
            mean_loss_difference=metric,
            primary_mean_loss=metric,
            alternative_mean_loss=metric,
        )
    if not primary_map:
        metric = unavailable("no_resolved_rows", denominator=0.0)
        return PairedLossComparison(
            direction=PAIRED_LOSS_DIRECTION,
            primary_variant=primary_month.scope.mapping_variant,
            primary_scenario=primary_month.scope.calibration_scenario,
            alternative_variant=alternative_month.scope.mapping_variant,
            alternative_scenario=alternative_month.scope.calibration_scenario,
            available=False,
            reason="no_resolved_rows",
            n_paired_resolved=0,
            mean_loss_difference=metric,
            primary_mean_loss=metric,
            alternative_mean_loss=metric,
        )
    primary_losses = []
    alternative_losses = []
    for key in sorted(primary_map):
        left = primary_map[key]
        right = alternative_map[key]
        if left.binary_label != right.binary_label:
            raise MetricsError("paired comparison labels disagree")
        if left.raw_margin != right.raw_margin:
            raise MetricsError("paired comparison margins disagree")
        label = int(left.binary_label)  # type: ignore[arg-type]
        primary_losses.append(natural_log_loss(left.predicted_probability, label))
        alternative_losses.append(natural_log_loss(right.predicted_probability, label))
    primary_mean = _mean_metric(primary_losses, empty_reason="no_resolved_rows")
    alternative_mean = _mean_metric(alternative_losses, empty_reason="no_resolved_rows")
    differences = [
        alt - base for alt, base in zip(alternative_losses, primary_losses, strict=True)
    ]
    delta = _mean_metric(differences, empty_reason="no_resolved_rows")
    return PairedLossComparison(
        direction=PAIRED_LOSS_DIRECTION,
        primary_variant=primary_month.scope.mapping_variant,
        primary_scenario=primary_month.scope.calibration_scenario,
        alternative_variant=alternative_month.scope.mapping_variant,
        alternative_scenario=alternative_month.scope.calibration_scenario,
        available=True,
        reason=None,
        n_paired_resolved=len(primary_losses),
        mean_loss_difference=delta,
        primary_mean_loss=primary_mean,
        alternative_mean_loss=alternative_mean,
    )


def compare_label_scenario_support(
    primary_batch: M2AssessmentBatch,
    scenario_batch: M2AssessmentBatch,
    expected_keys: Sequence[KeyRow],
) -> tuple[tuple[str, str], ...]:
    """Evaluation support stays the later resolved mask, independent of mapping labels."""
    _scope_p, primary_rows, _ = join_assessment_rows(primary_batch, expected_keys)
    _scope_s, scenario_rows, _ = join_assessment_rows(scenario_batch, expected_keys)
    primary_support = tuple(
        (row.loan_identifier, row.decision_month) for row in primary_rows if row.resolved
    )
    scenario_support = tuple(
        (row.loan_identifier, row.decision_month) for row in scenario_rows if row.resolved
    )
    if primary_support != scenario_support:
        raise MetricsError("label scenario redefined evaluation support")
    return primary_support


DECLARED_PAIRED_CONTRASTS: tuple[tuple[str, str], ...] = (
    ("raw", PRIMARY_CALIBRATION_SCENARIO),
    ("intercept_only", PRIMARY_CALIBRATION_SCENARIO),
    (PRIMARY_MAPPING_VARIANT, "collisions_as_positive"),
    (PRIMARY_MAPPING_VARIANT, "unresolved_as_negative"),
    (PRIMARY_MAPPING_VARIANT, "unresolved_as_positive"),
)
