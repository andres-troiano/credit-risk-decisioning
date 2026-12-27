"""Fit, apply and stage M2.4 mappings from a frozen M2 base.

A owns mapping fits, sensitivity scenarios and prediction staging. Assessment
metrics remain a separate workstream. Join later assessment rows to staged
predictions by exact scope and key.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from credit_risk.analytical_dataset.m13_access import FittingBatch, KeyRow, SensitivityBatch
from credit_risk.analytical_dataset.m13_contract import SENSITIVITY_SIDE_FIELDS
from credit_risk.predictive_benchmark.m21_access import BenchmarkAccess, M2AssessmentBatch, M2ScoringBatch
from credit_risk.predictive_benchmark.m21_contract import (
    DIAGNOSTIC_MAPPING_VARIANTS,
    PRIMARY_CALIBRATION_SCENARIO,
    PRIMARY_MAPPING_VARIANT,
    SENSITIVITY_CALIBRATION_SCENARIOS,
)
from credit_risk.predictive_benchmark.m21_estimator import (
    EstimatorContractError,
    emit_margins,
    fitted_candidate_identity,
    fitted_raw_fit_ref,
)
from credit_risk.predictive_benchmark.m21_identity import (
    ArtifactRef,
    CandidateIdentity,
    DataLineage,
    IdentityError,
    UpdateFitRef,
    make_artifact_ref,
    validate_mapping_request,
)
from credit_risk.predictive_benchmark.m21_predictions import (
    FailureRecord,
    MappedPrediction,
    MarginRecord,
    PredictionError,
    PredictionStore,
    attach_mapping,
    records_from_margins,
)
from credit_risk.predictive_benchmark.m21_schedule import ScheduleError, authorized_m2_update_schedule
from credit_risk.predictive_benchmark.m24_calibration import (
    MAPPING_SETTINGS_VERSION,
    SAFEGUARD_VERSION,
    CalibrationFitError,
    CalibrationIntegrityError,
    CalibrationRequestError,
    apply_intercept_only,
    apply_primary_mapping,
    apply_raw_mapping,
    mapping_settings,
    require_m24_probability,
)
from credit_risk.predictive_benchmark.m24_calibration_fit import (
    MappingFit,
    fit_intercept_only,
    fit_primary_logistic,
    score_spread,
)


FAILURE_STAGE_BY_VARIANT = {
    "intercept_only": "diagnostic_mapping",
    "primary_logistic": "mapping",
}


@dataclass(frozen=True)
class FrozenBase:
    fitted: Any
    identity: CandidateIdentity
    raw_fit: UpdateFitRef
    lineage: DataLineage
    update_year: int
    preprocessing_token: str
    base_token: str


@dataclass(frozen=True)
class ScopedMapping:
    mapping_variant: str
    calibration_scenario: str
    success: bool
    intercept: float | None
    slope: float | None
    mapping_ref: ArtifactRef | None
    fit: UpdateFitRef | None
    reason: str | None
    failure_kind: str | None
    diagnostics: dict[str, Any]
    uncertainty: dict[str, Any]
    fit_keys: tuple[tuple[str, str], ...]
    included_count: int
    omitted_count: int
    event_count: int
    negative_count: int


@dataclass(frozen=True)
class AppliedRow:
    loan_identifier: str
    decision_month: str
    raw_margin: float
    linear_predictor: float
    unsafeguarded_probability: float
    predicted_probability: float
    saturated: bool
    clipped: bool


@dataclass(frozen=True)
class RawProbabilityRecord:
    """Immutable safeguarded raw probability bound to one staged scoring key."""

    lineage: DataLineage
    candidate_id: str
    update_year: int
    decision_month: str
    loan_identifier: str
    mapping_variant: str
    calibration_scenario: str
    base_ref: str
    mapping_ref: None
    raw_margin: float
    predicted_probability: float
    safeguard_version: str

    def as_metric_row(self) -> dict[str, Any]:
        return {
            "run_id": self.lineage.run_id,
            "loan_identifier": self.loan_identifier,
            "decision_month": self.decision_month,
            "candidate_id": self.candidate_id,
            "update_year": self.update_year,
            "mapping_variant": self.mapping_variant,
            "calibration_scenario": self.calibration_scenario,
            "base_ref": self.base_ref,
            "mapping_ref": self.mapping_ref,
            "raw_margin": self.raw_margin,
            "predicted_probability": self.predicted_probability,
            "safeguard_version": self.safeguard_version,
        }


@dataclass(frozen=True)
class CalibrationRunResult:
    frozen: FrozenBase
    mappings: dict[tuple[str, str], ScopedMapping]
    monthly_support: tuple[dict[str, Any], ...]
    lomo: tuple[dict[str, Any], ...]
    staged_scopes: tuple[tuple[str, str, str], ...]
    raw_rows: dict[str, tuple[AppliedRow, ...]]
    raw_probability_rows: dict[str, tuple[RawProbabilityRecord, ...]]
    mapped_rows: dict[tuple[str, str, str], tuple[AppliedRow, ...]]
    sensitivity_shift: dict[str, dict[str, Any]]
    settings: dict[str, Any]


def _pair(key: KeyRow) -> tuple[str, str]:
    return (key.loan_identifier, key.decision_month)


def consume_frozen_base(
    fitted: Any,
    *,
    update_year: int,
    lineage: DataLineage | None = None,
    candidate: CandidateIdentity | None = None,
) -> FrozenBase:
    try:
        identity = fitted_candidate_identity(fitted)
        raw_fit = fitted_raw_fit_ref(fitted)
    except EstimatorContractError as exc:
        raise CalibrationIntegrityError(str(exc)) from exc
    if raw_fit.mapping_variant != "raw" or raw_fit.calibration_scenario != PRIMARY_CALIBRATION_SCENARIO:
        raise CalibrationIntegrityError("calibration requires the accepted raw base fit reference")
    if raw_fit.candidate != identity:
        raise CalibrationIntegrityError("fitted identity does not match the raw fit reference")
    if raw_fit.update_year != int(update_year):
        raise CalibrationIntegrityError("fitted base update year does not match the calibration request")
    if lineage is not None and (identity.lineage != lineage or raw_fit.lineage != lineage):
        raise CalibrationIntegrityError("fitted base lineage does not match the requested lineage")
    if candidate is not None and identity != candidate:
        raise CalibrationIntegrityError("fitted base identity does not match the requested candidate")
    try:
        authorized_m2_update_schedule(int(update_year))
    except ScheduleError as exc:
        raise CalibrationIntegrityError(str(exc)) from exc
    return FrozenBase(
        fitted=fitted,
        identity=identity,
        raw_fit=raw_fit,
        lineage=identity.lineage,
        update_year=int(update_year),
        preprocessing_token=raw_fit.preprocessing.token,
        base_token=raw_fit.base.token,
    )


def _assert_frozen_unchanged(frozen: FrozenBase) -> None:
    current = consume_frozen_base(
        frozen.fitted,
        update_year=frozen.update_year,
        lineage=frozen.lineage,
        candidate=frozen.identity,
    )
    if (
        current.preprocessing_token != frozen.preprocessing_token
        or current.base_token != frozen.base_token
        or current.raw_fit.fit_token != frozen.raw_fit.fit_token
    ):
        raise CalibrationIntegrityError("frozen base or preprocessing artifact changed")


def _score_keys(
    frozen: FrozenBase,
    keys: Sequence[KeyRow],
    predictors: Sequence[Mapping[str, Any]],
) -> tuple[float, ...]:
    try:
        return emit_margins(
            frozen.fitted,
            keys,
            predictors,
            expected_keys=keys,
        )
    except EstimatorContractError as exc:
        raise CalibrationIntegrityError(str(exc)) from exc


def _require_primary_batch(batch: FittingBatch, frozen: FrozenBase) -> None:
    if not isinstance(batch, FittingBatch):
        raise CalibrationRequestError("primary calibration requires a fitting batch")
    if batch.operation != "primary_calibration":
        raise CalibrationIntegrityError("mapping fits consume only the primary calibration request")
    if batch.update_year != frozen.update_year:
        raise CalibrationIntegrityError("calibration update year does not match the frozen base")
    schedule = authorized_m2_update_schedule(frozen.update_year)
    if batch.window_start != schedule.cal_start or batch.window_end != schedule.cal_end:
        raise CalibrationIntegrityError("calibration window does not match the canonical schedule")
    if batch.T != schedule.T:
        raise CalibrationIntegrityError("calibration information cutoff does not match the update")
    if len(batch.keys) != len(batch.predictors) or len(batch.keys) != len(batch.labels):
        raise CalibrationIntegrityError("primary calibration rows are not aligned")
    if any(label not in {0, 1} for label in batch.labels):
        raise CalibrationIntegrityError("primary calibration labels must be resolved binary values")


def _require_sensitivity_batch(batch: SensitivityBatch, frozen: FrozenBase) -> None:
    if not isinstance(batch, SensitivityBatch):
        raise CalibrationRequestError("sensitivity mapping requires a sensitivity batch")
    if batch.operation != "calibration_sensitivity":
        raise CalibrationIntegrityError("sensitivity fits consume only the restricted sensitivity request")
    if batch.update_year != frozen.update_year:
        raise CalibrationIntegrityError("sensitivity update year does not match the frozen base")
    schedule = authorized_m2_update_schedule(frozen.update_year)
    if batch.window_start != schedule.cal_start or batch.window_end != schedule.cal_end:
        raise CalibrationIntegrityError("sensitivity window does not match the canonical schedule")
    if batch.T != schedule.T:
        raise CalibrationIntegrityError("sensitivity information cutoff does not match the update")
    if not (len(batch.keys) == len(batch.predictors) == len(batch.side) == len(batch.exposure)):
        raise CalibrationIntegrityError("sensitivity rows are not aligned")
    if batch.side and tuple(batch.side[0]) != SENSITIVITY_SIDE_FIELDS:
        raise CalibrationIntegrityError("sensitivity side-information schema mismatch")


def _require_scoring_batch(batch: M2ScoringBatch, frozen: FrozenBase) -> None:
    if not isinstance(batch, M2ScoringBatch):
        raise CalibrationRequestError("monthly scoring requires an M2 scoring batch")
    if batch.operation != "m2_monthly_scoring":
        raise CalibrationIntegrityError("mappings apply only to a monthly scoring pool")
    if batch.update_year != frozen.update_year:
        raise CalibrationIntegrityError("scoring update year does not match the frozen base")
    if batch.lineage != frozen.lineage:
        raise CalibrationIntegrityError("scoring lineage does not match the frozen base")
    if len(batch.keys) != len(batch.predictors):
        raise CalibrationIntegrityError("scoring keys and predictors are not aligned")


def verify_sensitivity_resolved_subset(
    primary: FittingBatch,
    sensitivity: SensitivityBatch,
) -> None:
    resolved_pairs: list[tuple[str, str, int]] = []
    for key, side in zip(sensitivity.keys, sensitivity.side, strict=True):
        if side.get("loan_identifier") != key.loan_identifier or side.get("decision_month") != key.decision_month:
            raise CalibrationIntegrityError("sensitivity side information is not aligned with keys")
        state = side.get("outcome_state")
        label = side.get("binary_label")
        if state in {"E", "N"}:
            if label not in {0, 1}:
                raise CalibrationIntegrityError("resolved sensitivity label is invalid")
            resolved_pairs.append((key.loan_identifier, key.decision_month, int(label)))
        elif state == "U":
            if label is not None:
                raise CalibrationIntegrityError("unresolved sensitivity label must remain null")
        else:
            raise CalibrationIntegrityError("sensitivity outcome state is invalid")
    primary_pairs = [
        (key.loan_identifier, key.decision_month, int(label))
        for key, label in zip(primary.keys, primary.labels, strict=True)
    ]
    if resolved_pairs != primary_pairs:
        raise CalibrationIntegrityError("sensitivity resolved subset does not match the primary request")


def monthly_calibration_support(
    keys: Sequence[KeyRow],
    labels: Sequence[int],
    margins: Sequence[float],
) -> tuple[dict[str, Any], ...]:
    grouped: dict[str, dict[str, Any]] = {}
    for key, label, margin in zip(keys, labels, margins, strict=True):
        bucket = grouped.setdefault(
            key.decision_month,
            {"decision_month": key.decision_month, "n": 0, "events": 0, "negatives": 0, "scores": []},
        )
        bucket["n"] += 1
        bucket["events"] += int(label == 1)
        bucket["negatives"] += int(label == 0)
        bucket["scores"].append(float(margin))
    rows = []
    for month in sorted(grouped):
        bucket = grouped[month]
        scores = np.asarray(bucket.pop("scores"), dtype=np.float64)
        spread = score_spread(scores) if scores.size else {
            "n_unique": 0,
            "minimum": None,
            "maximum": None,
            "spread": None,
            "std": None,
            "constant": True,
        }
        bucket["score_spread"] = spread
        rows.append(bucket)
    return tuple(rows)


def _mapping_ref(
    frozen: FrozenBase,
    *,
    mapping_variant: str,
    calibration_scenario: str,
    intercept: float,
    slope: float,
) -> ArtifactRef:
    return make_artifact_ref(
        "mapping",
        frozen.identity.candidate_id,
        frozen.update_year,
        frozen.preprocessing_token,
        frozen.base_token,
        mapping_variant,
        calibration_scenario,
        MAPPING_SETTINGS_VERSION,
        SAFEGUARD_VERSION,
        float(intercept),
        float(slope),
    )


def mapped_fit_ref(frozen: FrozenBase, mapping: ScopedMapping) -> UpdateFitRef:
    if not mapping.success or mapping.mapping_ref is None:
        raise CalibrationRequestError("failed mapping has no fit reference")
    return UpdateFitRef(
        lineage=frozen.lineage,
        candidate=frozen.identity,
        update_year=frozen.update_year,
        preprocessing=frozen.raw_fit.preprocessing,
        base=frozen.raw_fit.base,
        mapping_variant=mapping.mapping_variant,
        calibration_scenario=mapping.calibration_scenario,
        mapping=mapping.mapping_ref,
    )


def _failed_mapping(
    *,
    mapping_variant: str,
    calibration_scenario: str,
    reason: str,
    failure_kind: str,
    fit_keys: tuple[tuple[str, str], ...],
    included_count: int,
    omitted_count: int,
    event_count: int,
    negative_count: int,
    diagnostics: dict[str, Any] | None = None,
) -> ScopedMapping:
    return ScopedMapping(
        mapping_variant=mapping_variant,
        calibration_scenario=calibration_scenario,
        success=False,
        intercept=None,
        slope=None,
        mapping_ref=None,
        fit=None,
        reason=reason,
        failure_kind=failure_kind,
        diagnostics=dict(diagnostics or {}),
        uncertainty={"defined": False, "reason": reason},
        fit_keys=fit_keys,
        included_count=included_count,
        omitted_count=omitted_count,
        event_count=event_count,
        negative_count=negative_count,
    )


def _successful_mapping(
    frozen: FrozenBase,
    fitted: MappingFit,
    *,
    calibration_scenario: str,
    fit_keys: tuple[tuple[str, str], ...],
    included_count: int,
    omitted_count: int,
    event_count: int,
    negative_count: int,
) -> ScopedMapping:
    ref = _mapping_ref(
        frozen,
        mapping_variant=fitted.variant,
        calibration_scenario=calibration_scenario,
        intercept=fitted.intercept,
        slope=fitted.slope,
    )
    mapping = ScopedMapping(
        mapping_variant=fitted.variant,
        calibration_scenario=calibration_scenario,
        success=True,
        intercept=fitted.intercept,
        slope=fitted.slope,
        mapping_ref=ref,
        fit=None,
        reason=None,
        failure_kind=None,
        diagnostics=dict(fitted.diagnostics),
        uncertainty=dict(fitted.uncertainty),
        fit_keys=fit_keys,
        included_count=included_count,
        omitted_count=omitted_count,
        event_count=event_count,
        negative_count=negative_count,
    )
    return replace(mapping, fit=mapped_fit_ref(frozen, mapping))


def _count_labels(labels: Sequence[int]) -> tuple[int, int]:
    events = int(sum(label == 1 for label in labels))
    negatives = int(sum(label == 0 for label in labels))
    return events, negatives


def _fit_variant(
    frozen: FrozenBase,
    *,
    mapping_variant: str,
    calibration_scenario: str,
    scores: Sequence[float],
    labels: Sequence[int],
    fit_keys: tuple[tuple[str, str], ...],
    omitted_count: int,
    max_iter: int | None,
) -> ScopedMapping:
    included = len(labels)
    events, negatives = _count_labels(labels)
    try:
        validate_mapping_request(mapping_variant, calibration_scenario)
    except IdentityError as exc:
        raise CalibrationRequestError(str(exc)) from exc
    try:
        if mapping_variant == "intercept_only":
            if calibration_scenario != PRIMARY_CALIBRATION_SCENARIO:
                raise CalibrationRequestError("diagnostic mapping variants use resolved-only labels")
            fitted = fit_intercept_only(scores, labels, max_iter=max_iter)
        elif mapping_variant == PRIMARY_MAPPING_VARIANT:
            fitted = fit_primary_logistic(scores, labels, max_iter=max_iter)
        else:
            raise CalibrationRequestError("estimated mapping variant is not declared")
    except CalibrationRequestError:
        raise
    except CalibrationFitError as exc:
        kind = "sensitivity_mapping" if calibration_scenario != PRIMARY_CALIBRATION_SCENARIO else "model"
        return _failed_mapping(
            mapping_variant=mapping_variant,
            calibration_scenario=calibration_scenario,
            reason=exc.reason,
            failure_kind=kind,
            fit_keys=fit_keys,
            included_count=included,
            omitted_count=omitted_count,
            event_count=events,
            negative_count=negatives,
        )
    return _successful_mapping(
        frozen,
        fitted,
        calibration_scenario=calibration_scenario,
        fit_keys=fit_keys,
        included_count=included,
        omitted_count=omitted_count,
        event_count=events,
        negative_count=negatives,
    )


def scenario_labels(
    sensitivity: SensitivityBatch,
    scenario: str,
) -> tuple[tuple[KeyRow, ...], tuple[int, ...], int]:
    if scenario not in SENSITIVITY_CALIBRATION_SCENARIOS:
        raise CalibrationRequestError("sensitivity scenario is not declared")
    keys: list[KeyRow] = []
    labels: list[int] = []
    omitted = 0
    for key, side in zip(sensitivity.keys, sensitivity.side, strict=True):
        state = side.get("outcome_state")
        collision = bool(side.get("unresolved_collision"))
        if state == "E":
            keys.append(key)
            labels.append(1)
            continue
        if state == "N":
            keys.append(key)
            labels.append(0)
            continue
        if state != "U":
            raise CalibrationIntegrityError("sensitivity outcome state is invalid")
        if scenario == "collisions_as_positive":
            if collision:
                keys.append(key)
                labels.append(1)
            else:
                omitted += 1
            continue
        if scenario == "unresolved_as_negative":
            keys.append(key)
            labels.append(0)
            continue
        if scenario == "unresolved_as_positive":
            keys.append(key)
            labels.append(1)
            continue
        raise CalibrationRequestError("sensitivity scenario is not declared")
    return tuple(keys), tuple(labels), omitted


def _apply_mapping_rows(
    mapping: ScopedMapping,
    keys: Sequence[KeyRow],
    margins: Sequence[float],
) -> tuple[AppliedRow, ...]:
    if not mapping.success or mapping.intercept is None or mapping.slope is None:
        raise CalibrationRequestError("cannot apply a failed mapping")
    rows: list[AppliedRow] = []
    for key, margin in zip(keys, margins, strict=True):
        if mapping.mapping_variant == "intercept_only":
            applied = apply_intercept_only(margin, mapping.intercept)
        elif mapping.mapping_variant == PRIMARY_MAPPING_VARIANT:
            applied = apply_primary_mapping(margin, mapping.intercept, mapping.slope)
        else:
            raise CalibrationRequestError("cannot apply this mapping variant")
        rows.append(
            AppliedRow(
                loan_identifier=key.loan_identifier,
                decision_month=key.decision_month,
                raw_margin=applied.raw_margin,
                linear_predictor=applied.linear_predictor,
                unsafeguarded_probability=applied.unsafeguarded_probability,
                predicted_probability=applied.predicted_probability,
                saturated=applied.saturated,
                clipped=applied.clipped,
            )
        )
    return tuple(rows)


def _raw_rows(keys: Sequence[KeyRow], margins: Sequence[float]) -> tuple[AppliedRow, ...]:
    rows = []
    for key, margin in zip(keys, margins, strict=True):
        applied = apply_raw_mapping(margin)
        rows.append(
            AppliedRow(
                loan_identifier=key.loan_identifier,
                decision_month=key.decision_month,
                raw_margin=applied.raw_margin,
                linear_predictor=applied.linear_predictor,
                unsafeguarded_probability=applied.unsafeguarded_probability,
                predicted_probability=applied.predicted_probability,
                saturated=applied.saturated,
                clipped=applied.clipped,
            )
        )
    return tuple(rows)


class _Fenwick:
    def __init__(self, size: int) -> None:
        self._size = size
        self._tree = [0] * (size + 1)

    def add(self, index: int, delta: int = 1) -> None:
        while index <= self._size:
            self._tree[index] += delta
            index += index & -index

    def prefix(self, index: int) -> int:
        total = 0
        while index > 0:
            total += self._tree[index]
            index -= index & -index
        return total


def ranking_report(margins: Sequence[float], probabilities: Sequence[float]) -> dict[str, Any]:
    if len(margins) != len(probabilities):
        raise CalibrationRequestError("ranking inputs are not aligned")
    checked = [require_m24_probability(value) for value in probabilities]
    margin_values = [float(value) for value in margins]
    by_margin: dict[float, list[float]] = {}
    for margin, probability in zip(margin_values, checked, strict=True):
        by_margin.setdefault(margin, []).append(probability)

    pre_existing_ties = 0
    reversals = 0
    same_margin_same_probability = 0
    for grouped in by_margin.values():
        count = len(grouped)
        pairs = count * (count - 1) // 2
        pre_existing_ties += pairs
        probability_counts: dict[float, int] = {}
        for probability in grouped:
            probability_counts[probability] = probability_counts.get(probability, 0) + 1
        tied = sum(value * (value - 1) // 2 for value in probability_counts.values())
        same_margin_same_probability += tied
        reversals += pairs - tied

    probability_counts = {}
    for probability in checked:
        probability_counts[probability] = probability_counts.get(probability, 0) + 1
    same_probability_pairs = sum(value * (value - 1) // 2 for value in probability_counts.values())
    numerical_ties = same_probability_pairs - same_margin_same_probability

    unique_probabilities = sorted(probability_counts)
    ranks = {probability: index + 1 for index, probability in enumerate(unique_probabilities)}
    tree = _Fenwick(len(unique_probabilities))
    seen = 0
    for margin in sorted(by_margin):
        grouped = by_margin[margin]
        for probability in grouped:
            # Rows already inserted have a strictly smaller original margin.
            reversals += seen - tree.prefix(ranks[probability])
        for probability in grouped:
            tree.add(ranks[probability])
            seen += 1
    return {
        "pre_existing_score_ties": pre_existing_ties,
        "numerical_ties": numerical_ties,
        "reversals": reversals,
        "order_preserved": reversals == 0,
    }


def _stage_raw(
    store: PredictionStore,
    frozen: FrozenBase,
    scored: M2ScoringBatch,
    margins: Sequence[float],
) -> None:
    records = records_from_margins(frozen.raw_fit, scored.keys, margins)
    store.stage(
        records,
        scored.keys,
        lineage=frozen.lineage,
        candidate=frozen.identity,
        update_year=frozen.update_year,
        scoring_month=scored.scoring_month,
        mapping_variant="raw",
        calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
        source_launch=scored.source_launch,
        fit=frozen.raw_fit,
    )


def _stage_mapped(
    store: PredictionStore,
    frozen: FrozenBase,
    scored: M2ScoringBatch,
    raw_records: Sequence[MarginRecord],
    mapping: ScopedMapping,
    applied: Sequence[AppliedRow],
) -> None:
    if mapping.fit is None or mapping.mapping_ref is None:
        raise CalibrationIntegrityError("successful mapping is missing a fit reference")
    mapped = tuple(
        attach_mapping(
            record,
            mapping_variant=mapping.mapping_variant,
            calibration_scenario=mapping.calibration_scenario,
            mapping_ref=mapping.mapping_ref.token,
            predicted_probability=row.predicted_probability,
        )
        for record, row in zip(raw_records, applied, strict=True)
    )
    store.stage(
        mapped,
        scored.keys,
        lineage=frozen.lineage,
        candidate=frozen.identity,
        update_year=frozen.update_year,
        scoring_month=scored.scoring_month,
        mapping_variant=mapping.mapping_variant,
        calibration_scenario=mapping.calibration_scenario,
        source_launch=scored.source_launch,
        fit=mapping.fit,
    )


def _record_failure(
    store: PredictionStore,
    frozen: FrozenBase,
    mapping: ScopedMapping,
) -> None:
    if mapping.calibration_scenario != PRIMARY_CALIBRATION_SCENARIO:
        stage = "sensitivity_mapping"
    else:
        stage = FAILURE_STAGE_BY_VARIANT[mapping.mapping_variant]
    store.record_failure(
        FailureRecord(
            lineage=frozen.lineage,
            candidate=frozen.identity,
            update_year=frozen.update_year,
            mapping_variant=mapping.mapping_variant,
            calibration_scenario=mapping.calibration_scenario,
            stage=stage,
            reason=str(mapping.reason or "mapping failed"),
        )
    )


def leave_one_month_out_primary(
    frozen: FrozenBase,
    primary: FittingBatch,
    margins: Sequence[float],
    *,
    max_iter: int | None = None,
) -> tuple[dict[str, Any], ...]:
    months = sorted({key.decision_month for key in primary.keys})
    rows: list[dict[str, Any]] = []
    for omitted in months:
        keep_scores: list[float] = []
        keep_labels: list[int] = []
        keep_keys: list[tuple[str, str]] = []
        omitted_count = 0
        for key, label, margin in zip(primary.keys, primary.labels, margins, strict=True):
            if key.decision_month == omitted:
                omitted_count += 1
                continue
            keep_keys.append(_pair(key))
            keep_scores.append(float(margin))
            keep_labels.append(int(label))
        fitted = _fit_or_empty_failure(
            frozen,
            mapping_variant=PRIMARY_MAPPING_VARIANT,
            calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
            scores=keep_scores,
            labels=keep_labels,
            fit_keys=tuple(keep_keys),
            omitted_count=omitted_count,
            max_iter=max_iter,
        )
        rows.append(
            {
                "omitted_month": omitted,
                "omitted_count": omitted_count,
                "success": fitted.success,
                "reason": fitted.reason,
                "intercept": fitted.intercept,
                "slope": fitted.slope,
                "included_count": fitted.included_count,
                "event_count": fitted.event_count,
                "negative_count": fitted.negative_count,
            }
        )
    return tuple(rows)


def _fit_or_empty_failure(
    frozen: FrozenBase,
    *,
    mapping_variant: str,
    calibration_scenario: str,
    scores: Sequence[float],
    labels: Sequence[int],
    fit_keys: tuple[tuple[str, str], ...],
    omitted_count: int,
    max_iter: int | None,
) -> ScopedMapping:
    if not scores or not labels:
        events, negatives = _count_labels(labels)
        return _failed_mapping(
            mapping_variant=mapping_variant,
            calibration_scenario=calibration_scenario,
            reason="empty_calibration_subset",
            failure_kind="model",
            fit_keys=fit_keys,
            included_count=len(labels),
            omitted_count=omitted_count,
            event_count=events,
            negative_count=negatives,
        )
    return _fit_variant(
        frozen,
        mapping_variant=mapping_variant,
        calibration_scenario=calibration_scenario,
        scores=scores,
        labels=labels,
        fit_keys=fit_keys,
        omitted_count=omitted_count,
        max_iter=max_iter,
    )


def _align_margins_to_keys(
    source_keys: Sequence[KeyRow],
    source_margins: Sequence[float],
    target_keys: Sequence[KeyRow],
) -> tuple[float, ...]:
    lookup = {_pair(key): float(margin) for key, margin in zip(source_keys, source_margins, strict=True)}
    aligned: list[float] = []
    for key in target_keys:
        pair = _pair(key)
        if pair not in lookup:
            raise CalibrationIntegrityError("requested scoring key is missing a frozen margin")
        aligned.append(lookup[pair])
    return tuple(aligned)


def run_calibration_update(
    access: BenchmarkAccess,
    fitted: Any,
    *,
    update_year: int,
    scoring_months: Sequence[str],
    store: PredictionStore,
    include_sensitivity: bool = True,
    include_lomo: bool = False,
    max_iter: int | None = None,
    primary_batch: FittingBatch | None = None,
    sensitivity_batch: SensitivityBatch | None = None,
) -> CalibrationRunResult:
    if not isinstance(access, BenchmarkAccess):
        raise CalibrationRequestError("calibration requires the M2 access adapter")
    if not isinstance(store, PredictionStore):
        raise CalibrationRequestError("calibration requires an M2.1 prediction store")
    if not scoring_months:
        raise CalibrationRequestError("at least one scoring month is required")
    frozen = consume_frozen_base(
        fitted,
        update_year=update_year,
        lineage=access.lineage,
    )
    primary = access.primary_calibration(update_year) if primary_batch is None else primary_batch
    _require_primary_batch(primary, frozen)
    cal_margins = _score_keys(frozen, primary.keys, primary.predictors)
    _assert_frozen_unchanged(frozen)
    monthly_support = monthly_calibration_support(primary.keys, primary.labels, cal_margins)
    fit_keys = tuple(_pair(key) for key in primary.keys)
    mappings: dict[tuple[str, str], ScopedMapping] = {}
    intercept = _fit_variant(
        frozen,
        mapping_variant="intercept_only",
        calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
        scores=cal_margins,
        labels=primary.labels,
        fit_keys=fit_keys,
        omitted_count=0,
        max_iter=max_iter,
    )
    primary_map = _fit_variant(
        frozen,
        mapping_variant=PRIMARY_MAPPING_VARIANT,
        calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
        scores=cal_margins,
        labels=primary.labels,
        fit_keys=fit_keys,
        omitted_count=0,
        max_iter=max_iter,
    )
    mappings[("intercept_only", PRIMARY_CALIBRATION_SCENARIO)] = intercept
    mappings[(PRIMARY_MAPPING_VARIANT, PRIMARY_CALIBRATION_SCENARIO)] = primary_map
    sensitivity_shift: dict[str, dict[str, Any]] = {}
    if include_sensitivity:
        sensitivity = (
            access.calibration_sensitivity(update_year)
            if sensitivity_batch is None
            else sensitivity_batch
        )
        _require_sensitivity_batch(sensitivity, frozen)
        verify_sensitivity_resolved_subset(primary, sensitivity)
        sensitivity_margins = _score_keys(frozen, sensitivity.keys, sensitivity.predictors)
        _assert_frozen_unchanged(frozen)
        for scenario in SENSITIVITY_CALIBRATION_SCENARIOS:
            scenario_keys, scenario_y, omitted = scenario_labels(sensitivity, scenario)
            aligned_scores = _align_margins_to_keys(sensitivity.keys, sensitivity_margins, scenario_keys)
            fitted_scenario = _fit_variant(
                frozen,
                mapping_variant=PRIMARY_MAPPING_VARIANT,
                calibration_scenario=scenario,
                scores=aligned_scores,
                labels=scenario_y,
                fit_keys=tuple(_pair(key) for key in scenario_keys),
                omitted_count=omitted,
                max_iter=max_iter,
            )
            mappings[(PRIMARY_MAPPING_VARIANT, scenario)] = fitted_scenario
    lomo = (
        leave_one_month_out_primary(frozen, primary, cal_margins, max_iter=max_iter)
        if include_lomo
        else ()
    )
    if include_lomo:
        current_primary = mappings[(PRIMARY_MAPPING_VARIANT, PRIMARY_CALIBRATION_SCENARIO)]
        if current_primary != primary_map:
            raise CalibrationIntegrityError("leave-one-month-out diagnostics altered the primary fit")
    for mapping in mappings.values():
        if not mapping.success:
            _record_failure(store, frozen, mapping)
    raw_rows: dict[str, tuple[AppliedRow, ...]] = {}
    raw_probability_rows: dict[str, tuple[RawProbabilityRecord, ...]] = {}
    mapped_rows: dict[tuple[str, str, str], tuple[AppliedRow, ...]] = {}
    staged_scopes: list[tuple[str, str, str]] = []
    primary_snapshot = deepcopy(
        {
            "intercept": primary_map.intercept,
            "slope": primary_map.slope,
            "success": primary_map.success,
            "mapping_token": None if primary_map.mapping_ref is None else primary_map.mapping_ref.token,
        }
    )
    for month in scoring_months:
        scored = access.monthly_scoring(month)
        _require_scoring_batch(scored, frozen)
        scoring_margins = _score_keys(frozen, scored.keys, scored.predictors)
        _assert_frozen_unchanged(frozen)
        raw_records = records_from_margins(frozen.raw_fit, scored.keys, scoring_margins)
        _stage_raw(store, frozen, scored, scoring_margins)
        staged_scopes.append((month, "raw", PRIMARY_CALIBRATION_SCENARIO))
        raw_rows[month] = _raw_rows(scored.keys, scoring_margins)
        raw_probability_rows[month] = _bind_raw_probability_rows(
            frozen,
            scored,
            raw_records,
            raw_rows[month],
        )
        for mapping in mappings.values():
            if not mapping.success:
                continue
            applied = _apply_mapping_rows(mapping, scored.keys, scoring_margins)
            ranking = ranking_report(scoring_margins, [row.predicted_probability for row in applied])
            if ranking["reversals"]:
                raise CalibrationIntegrityError("mapped probabilities reversed the original margin order")
            _stage_mapped(store, frozen, scored, raw_records, mapping, applied)
            staged_scopes.append((month, mapping.mapping_variant, mapping.calibration_scenario))
            mapped_rows[(month, mapping.mapping_variant, mapping.calibration_scenario)] = applied
        if include_sensitivity and primary_map.success:
            primary_applied = mapped_rows.get((month, PRIMARY_MAPPING_VARIANT, PRIMARY_CALIBRATION_SCENARIO))
            for scenario in SENSITIVITY_CALIBRATION_SCENARIOS:
                scenario_map = mappings[(PRIMARY_MAPPING_VARIANT, scenario)]
                shift: dict[str, Any] = {
                    "scenario": scenario,
                    "success": scenario_map.success,
                    "reason": scenario_map.reason,
                    "included_count": scenario_map.included_count,
                    "omitted_count": scenario_map.omitted_count,
                    "event_count": scenario_map.event_count,
                    "negative_count": scenario_map.negative_count,
                    "intercept_shift": None,
                    "slope_shift": None,
                    "probability_changes": None,
                }
                if scenario_map.success and primary_applied is not None and scenario_map.intercept is not None:
                    scenario_applied = mapped_rows[(month, PRIMARY_MAPPING_VARIANT, scenario)]
                    shift["intercept_shift"] = float(scenario_map.intercept - primary_map.intercept)
                    shift["slope_shift"] = float(scenario_map.slope - primary_map.slope)
                    shift["probability_changes"] = tuple(
                        {
                            "loan_identifier": left.loan_identifier,
                            "decision_month": left.decision_month,
                            "delta": float(right.predicted_probability - left.predicted_probability),
                        }
                        for left, right in zip(primary_applied, scenario_applied, strict=True)
                    )
                sensitivity_shift[f"{month}:{scenario}"] = shift
    current_primary = mappings[(PRIMARY_MAPPING_VARIANT, PRIMARY_CALIBRATION_SCENARIO)]
    if (
        current_primary.success != primary_snapshot["success"]
        or current_primary.intercept != primary_snapshot["intercept"]
        or current_primary.slope != primary_snapshot["slope"]
        or (
            None if current_primary.mapping_ref is None else current_primary.mapping_ref.token
        )
        != primary_snapshot["mapping_token"]
    ):
        raise CalibrationIntegrityError("sensitivity or staging altered the primary mapping")
    _assert_frozen_unchanged(frozen)
    return CalibrationRunResult(
        frozen=frozen,
        mappings=mappings,
        monthly_support=monthly_support,
        lomo=lomo,
        staged_scopes=tuple(staged_scopes),
        raw_rows=raw_rows,
        raw_probability_rows=raw_probability_rows,
        mapped_rows=mapped_rows,
        sensitivity_shift=sensitivity_shift,
        settings=mapping_settings(),
    )


def pair_staged_with_assessment(
    store: PredictionStore,
    assessment: M2AssessmentBatch,
    *,
    fit: UpdateFitRef,
) -> tuple[dict[str, Any], ...]:
    """Join staged rows to a mature assessment batch by exact scope and key."""
    if not isinstance(store, PredictionStore):
        raise CalibrationRequestError("pairing requires an M2.1 prediction store")
    if not isinstance(assessment, M2AssessmentBatch):
        raise CalibrationRequestError("pairing requires an M2 assessment batch")
    if fit.mapping_variant != assessment.mapping_variant or fit.calibration_scenario != assessment.calibration_scenario:
        raise CalibrationIntegrityError("pairing fit reference does not match the assessment scope")
    try:
        staged = store.staged(
            lineage=assessment.lineage,
            candidate=fit.candidate,
            update_year=assessment.update_year,
            scoring_month=assessment.scoring_month,
            mapping_variant=assessment.mapping_variant,
            calibration_scenario=assessment.calibration_scenario,
            fit=fit,
        )
    except PredictionError as exc:
        raise CalibrationIntegrityError(str(exc)) from exc
    if len(staged) != len(assessment.keys) or len(assessment.predictions) != len(assessment.keys):
        raise CalibrationIntegrityError("assessment rows are not aligned with staged predictions")
    paired: list[dict[str, Any]] = []
    for key, record, prediction, outcome in zip(
        assessment.keys,
        staged,
        assessment.predictions,
        assessment.outcomes,
        strict=True,
    ):
        if (
            record.key.loan_identifier != key.loan_identifier
            or record.key.decision_month != key.decision_month
            or prediction.get("loan_identifier") != key.loan_identifier
            or prediction.get("decision_month") != key.decision_month
            or outcome.get("loan_identifier") != key.loan_identifier
            or outcome.get("decision_month") != key.decision_month
        ):
            raise CalibrationIntegrityError("paired assessment keys do not match")
        if (
            record.key.mapping_variant != assessment.mapping_variant
            or record.key.calibration_scenario != assessment.calibration_scenario
            or record.key.candidate.candidate_id != fit.candidate.candidate_id
            or record.key.base_ref != fit.base.token
        ):
            raise CalibrationIntegrityError("paired assessment scope does not match")
        payload = {
            "loan_identifier": key.loan_identifier,
            "decision_month": key.decision_month,
            "mapping_variant": assessment.mapping_variant,
            "calibration_scenario": assessment.calibration_scenario,
            "raw_margin": record.raw_margin,
            "outcome_state": outcome.get("outcome_state"),
            "binary_label": outcome.get("binary_label"),
        }
        if isinstance(record, MappedPrediction):
            payload["predicted_probability"] = require_m24_probability(record.predicted_probability)
            if prediction.get("predicted_probability") != record.predicted_probability:
                raise CalibrationIntegrityError("assessment probability does not match the staged value")
        paired.append(payload)
    return tuple(paired)


def _bind_raw_probability_rows(
    frozen: FrozenBase,
    scored: M2ScoringBatch,
    raw_records: Sequence[MarginRecord],
    applied: Sequence[AppliedRow],
) -> tuple[RawProbabilityRecord, ...]:
    if not (len(scored.keys) == len(raw_records) == len(applied)):
        raise CalibrationIntegrityError("raw probability rows are not aligned with scoring keys")
    bound: list[RawProbabilityRecord] = []
    for key, record, row in zip(scored.keys, raw_records, applied, strict=True):
        if record.key.mapping_variant != "raw" or record.key.mapping_ref is not None:
            raise CalibrationIntegrityError("raw probabilities require the margin-only raw scope")
        if (
            record.key.loan_identifier != key.loan_identifier
            or record.key.decision_month != key.decision_month
            or row.loan_identifier != key.loan_identifier
            or row.decision_month != key.decision_month
        ):
            raise CalibrationIntegrityError("raw probability key does not match the scoring key")
        if record.raw_margin != row.raw_margin:
            raise CalibrationIntegrityError("raw probability is not bound to the staged margin")
        if record.key.candidate.candidate_id != frozen.identity.candidate_id:
            raise CalibrationIntegrityError("raw probability candidate does not match the frozen base")
        if record.key.base_ref != frozen.base_token:
            raise CalibrationIntegrityError("raw probability base reference is stale or mismatched")
        bound.append(
            RawProbabilityRecord(
                lineage=frozen.lineage,
                candidate_id=frozen.identity.candidate_id,
                update_year=frozen.update_year,
                decision_month=key.decision_month,
                loan_identifier=key.loan_identifier,
                mapping_variant="raw",
                calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
                base_ref=frozen.base_token,
                mapping_ref=None,
                raw_margin=record.raw_margin,
                predicted_probability=require_m24_probability(row.predicted_probability),
                safeguard_version=SAFEGUARD_VERSION,
            )
        )
    return tuple(bound)


def raw_staged_rows_for_assessment(
    result: CalibrationRunResult,
    store: PredictionStore,
    assessment: M2AssessmentBatch,
    expected_keys: Sequence[KeyRow],
) -> tuple[dict[str, Any], ...]:
    """Return retained raw probabilities after the M2.1 delayed-assessment gate."""
    if not isinstance(result, CalibrationRunResult):
        raise CalibrationRequestError("raw assessment requires a calibration run result")
    if not isinstance(assessment, M2AssessmentBatch):
        raise CalibrationRequestError("raw assessment requires an M2 assessment batch")
    if assessment.mapping_variant != "raw" or assessment.calibration_scenario != PRIMARY_CALIBRATION_SCENARIO:
        raise CalibrationIntegrityError("raw assessment adapter requires the raw resolved-only scope")
    if assessment.operation != "m2_later_assessment":
        raise CalibrationIntegrityError("raw probabilities are released only after the delayed-assessment gate")
    retained = result.raw_probability_rows.get(assessment.scoring_month)
    if retained is None:
        raise CalibrationIntegrityError("raw probabilities were not retained for the assessed month")
    try:
        staged = store.staged(
            lineage=assessment.lineage,
            candidate=result.frozen.identity,
            update_year=assessment.update_year,
            scoring_month=assessment.scoring_month,
            mapping_variant="raw",
            calibration_scenario=PRIMARY_CALIBRATION_SCENARIO,
            fit=result.frozen.raw_fit,
        )
    except PredictionError as exc:
        raise CalibrationIntegrityError(str(exc)) from exc
    expected = [(key.loan_identifier, key.decision_month) for key in expected_keys]
    if len(expected) != len(set(expected)):
        raise CalibrationIntegrityError("expected scoring membership contains duplicate keys")
    retained_lookup = {(row.loan_identifier, row.decision_month): row for row in retained}
    staged_lookup = {(record.key.loan_identifier, record.key.decision_month): record for record in staged}
    assessed_lookup = {
        (str(row.get("loan_identifier") or ""), str(row.get("decision_month") or "")): row
        for row in assessment.predictions
    }
    if set(retained_lookup) != set(expected) or set(staged_lookup) != set(expected):
        raise CalibrationIntegrityError("raw probability keys do not match independent scoring membership")
    if set(assessed_lookup) != set(expected):
        raise CalibrationIntegrityError("assessment keys do not match independent scoring membership")
    rows: list[dict[str, Any]] = []
    for pair in expected:
        retained_row = retained_lookup[pair]
        staged_row = staged_lookup[pair]
        assessed_row = assessed_lookup[pair]
        if not isinstance(staged_row, MarginRecord):
            raise CalibrationIntegrityError("raw staging must remain margin-only")
        if "predicted_probability" in assessed_row and assessed_row.get("predicted_probability") is not None:
            assessed_probability = require_m24_probability(assessed_row.get("predicted_probability"))
            if assessed_probability != retained_row.predicted_probability:
                raise CalibrationIntegrityError("raw probability conflicts across assessment sources")
        if (
            retained_row.raw_margin != staged_row.raw_margin
            or retained_row.raw_margin != float(assessed_row.get("raw_margin"))
        ):
            raise CalibrationIntegrityError("raw probability is not bound to the staged margin")
        if (
            retained_row.candidate_id != result.frozen.identity.candidate_id
            or retained_row.base_ref != result.frozen.base_token
            or retained_row.update_year != assessment.update_year
            or retained_row.lineage != assessment.lineage
            or retained_row.safeguard_version != SAFEGUARD_VERSION
        ):
            raise CalibrationIntegrityError("raw probability identity does not match the assessment scope")
        rows.append(retained_row.as_metric_row())
    return tuple(rows)


def mapped_staged_rows_for_assessment(
    store: PredictionStore,
    assessment: M2AssessmentBatch,
    *,
    fit: UpdateFitRef,
) -> tuple[MappedPrediction, ...]:
    try:
        staged = store.staged(
            lineage=assessment.lineage,
            candidate=fit.candidate,
            update_year=assessment.update_year,
            scoring_month=assessment.scoring_month,
            mapping_variant=assessment.mapping_variant,
            calibration_scenario=assessment.calibration_scenario,
            fit=fit,
        )
    except PredictionError as exc:
        raise CalibrationIntegrityError(str(exc)) from exc
    mapped = tuple(record for record in staged if isinstance(record, MappedPrediction))
    if len(mapped) != len(staged):
        raise CalibrationIntegrityError("mapped assessment requires staged probabilities")
    return mapped


def diagnostic_variants() -> tuple[str, ...]:
    return DIAGNOSTIC_MAPPING_VARIANTS
