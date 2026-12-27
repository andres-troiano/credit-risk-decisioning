"""M2 prediction keys, mapping attachment, staging and coverage checks."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from credit_risk.analytical_dataset.m13_access import KeyRow
from credit_risk.analytical_dataset.m13_calendar import CalendarError, require_iso_month
from credit_risk.predictive_benchmark.m21_contract import (
    FAILURE_STAGES,
    MAPPED_PREDICTION_FIELDS,
    MARGIN_FIELDS,
    PREDICTION_KEY_FIELDS,
)
from credit_risk.predictive_benchmark.m21_identity import (
    CandidateIdentity,
    DataLineage,
    IdentityError,
    UpdateFitRef,
    validate_mapping_request,
)
from credit_risk.predictive_benchmark.m21_schedule import (
    ScheduleError,
    authorized_m2_update_schedule,
    choose_source_launch,
    unique_scoring_months,
)


class PredictionError(Exception):
    """Safe prediction-handoff failure. Messages never include row contents."""


def _finite_probability(value: Any) -> float:
    try:
        probability = float(value)
    except (TypeError, ValueError) as exc:
        raise PredictionError("probability is not numeric") from exc
    if not math.isfinite(probability) or probability < 0.0 or probability > 1.0:
        raise PredictionError("probability is invalid")
    return probability


def _finite_margin(value: Any) -> float:
    try:
        margin = float(value)
    except (TypeError, ValueError) as exc:
        raise PredictionError("margin is not numeric") from exc
    if not math.isfinite(margin):
        raise PredictionError("margin is not finite")
    return margin


@dataclass(frozen=True)
class PredictionKey:
    lineage: DataLineage
    candidate: CandidateIdentity
    update_year: int
    decision_month: str
    loan_identifier: str
    mapping_variant: str
    calibration_scenario: str
    base_ref: str
    mapping_ref: str | None

    def __post_init__(self) -> None:
        if self.candidate.lineage != self.lineage:
            raise PredictionError("candidate lineage does not match the prediction lineage")
        try:
            require_iso_month(self.decision_month, "decision month")
            validate_mapping_request(self.mapping_variant, self.calibration_scenario)
            authorized_m2_update_schedule(self.update_year)
        except (CalendarError, IdentityError, ScheduleError) as exc:
            raise PredictionError(str(exc)) from exc
        if self.decision_month not in unique_scoring_months():
            raise PredictionError("decision month is outside the development scoring boundary")
        if self.decision_month[:4] != str(self.update_year):
            raise PredictionError("decision month is not served by the declared annual update")
        if not self.loan_identifier:
            raise PredictionError("prediction key is missing a loan identifier")
        if not self.base_ref:
            raise PredictionError("prediction key is missing a base-fit reference")
        if self.mapping_variant == "raw":
            if self.mapping_ref is not None:
                raise PredictionError("raw scores do not attach a mapping reference")
        elif not self.mapping_ref:
            raise PredictionError("mapped variants require a mapping reference")

    def as_tuple(self) -> tuple[Any, ...]:
        return (
            *self.lineage.as_key(),
            self.candidate.family,
            self.candidate.specification,
            self.candidate.settings.settings_version,
            self.candidate.settings_digest,
            self.candidate.seed,
            self.candidate.candidate_id,
            self.update_year,
            self.decision_month,
            self.loan_identifier,
            self.mapping_variant,
            self.calibration_scenario,
            self.base_ref,
            self.mapping_ref,
        )

    def variant_scope(self) -> tuple[Any, ...]:
        return (
            *self.lineage.as_key(),
            self.candidate.candidate_id,
            self.update_year,
            self.decision_month,
            self.mapping_variant,
            self.calibration_scenario,
            self.base_ref,
            self.mapping_ref,
        )


@dataclass(frozen=True)
class MarginRecord:
    key: PredictionKey
    raw_margin: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_margin", _finite_margin(self.raw_margin))


@dataclass(frozen=True)
class MappedPrediction:
    key: PredictionKey
    raw_margin: float
    predicted_probability: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_margin", _finite_margin(self.raw_margin))
        object.__setattr__(self, "predicted_probability", _finite_probability(self.predicted_probability))


@dataclass(frozen=True)
class FailureRecord:
    lineage: DataLineage
    candidate: CandidateIdentity
    update_year: int
    mapping_variant: str
    calibration_scenario: str
    stage: str
    reason: str

    def __post_init__(self) -> None:
        if self.candidate.lineage != self.lineage:
            raise PredictionError("failure lineage does not match the candidate")
        if self.stage not in FAILURE_STAGES:
            raise PredictionError("failure stage is not declared")
        if not str(self.reason or "").strip():
            raise PredictionError("failure reason is missing")
        try:
            validate_mapping_request(self.mapping_variant, self.calibration_scenario)
            authorized_m2_update_schedule(self.update_year)
        except (IdentityError, ScheduleError) as exc:
            raise PredictionError(str(exc)) from exc


def prediction_key_from_fit(
    fit: UpdateFitRef,
    *,
    decision_month: str,
    loan_identifier: str,
) -> PredictionKey:
    return PredictionKey(
        lineage=fit.lineage,
        candidate=fit.candidate,
        update_year=fit.update_year,
        decision_month=decision_month,
        loan_identifier=loan_identifier,
        mapping_variant=fit.mapping_variant,
        calibration_scenario=fit.calibration_scenario,
        base_ref=fit.base.token,
        mapping_ref=None if fit.mapping is None else fit.mapping.token,
    )


def attach_mapping(
    record: MarginRecord,
    *,
    mapping_variant: str,
    calibration_scenario: str,
    mapping_ref: str,
    predicted_probability: float,
) -> MappedPrediction:
    """Attach a later mapping without replacing the raw margin."""
    try:
        validate_mapping_request(mapping_variant, calibration_scenario)
    except IdentityError as exc:
        raise PredictionError(str(exc)) from exc
    if mapping_variant == "raw":
        raise PredictionError("raw scores are not a mapped probability variant")
    mapped_key = replace(
        record.key,
        mapping_variant=mapping_variant,
        calibration_scenario=calibration_scenario,
        mapping_ref=mapping_ref,
    )
    return MappedPrediction(
        key=mapped_key,
        raw_margin=record.raw_margin,
        predicted_probability=predicted_probability,
    )


def records_from_margins(
    fit: UpdateFitRef,
    keys: Sequence[KeyRow],
    margins: Sequence[float],
) -> tuple[MarginRecord, ...]:
    if len(keys) != len(margins):
        raise PredictionError("margin rows are not aligned with scoring keys")
    return tuple(
        MarginRecord(
            key=prediction_key_from_fit(
                fit,
                decision_month=key.decision_month,
                loan_identifier=key.loan_identifier,
            ),
            raw_margin=margin,
        )
        for key, margin in zip(keys, margins, strict=True)
    )


def validate_complete_coverage(
    records: Sequence[MarginRecord | MappedPrediction],
    expected_keys: Sequence[KeyRow],
    *,
    lineage: DataLineage,
    candidate: CandidateIdentity,
    update_year: int,
    scoring_month: str,
    mapping_variant: str,
    calibration_scenario: str,
    source_launch: int,
    fit: UpdateFitRef,
) -> tuple[MarginRecord | MappedPrediction, ...]:
    if fit.lineage != lineage or fit.candidate != candidate or fit.update_year != update_year:
        raise PredictionError("fit reference does not match the requested update")
    if fit.mapping_variant != mapping_variant or fit.calibration_scenario != calibration_scenario:
        raise PredictionError("fit reference does not match the requested variant")
    try:
        chosen = choose_source_launch(scoring_month)
    except ScheduleError as exc:
        raise PredictionError(str(exc)) from exc
    if source_launch != chosen:
        raise PredictionError("source membership does not match the deterministic M2 launch")
    expected = {(key.loan_identifier, key.decision_month) for key in expected_keys}
    if any(key.decision_month != scoring_month for key in expected_keys):
        raise PredictionError("scoring keys contain a month mismatch")
    observed: dict[tuple[str, str], MarginRecord | MappedPrediction] = {}
    for record in records:
        key = record.key
        if key.lineage != lineage:
            raise PredictionError("prediction lineage does not match the assessment run")
        if key.candidate.candidate_id != candidate.candidate_id:
            raise PredictionError("prediction candidate does not match the requested candidate")
        if key.update_year != update_year or key.decision_month != scoring_month:
            raise PredictionError("prediction month or update does not match the request")
        if key.mapping_variant != mapping_variant or key.calibration_scenario != calibration_scenario:
            raise PredictionError("prediction variant does not match the request")
        if key.base_ref != fit.base.token:
            raise PredictionError("prediction base reference is stale or mismatched")
        expected_mapping = None if fit.mapping is None else fit.mapping.token
        if key.mapping_ref != expected_mapping:
            raise PredictionError("prediction mapping reference is stale or mismatched")
        pair = (key.loan_identifier, key.decision_month)
        if pair in observed:
            raise PredictionError("duplicate prediction key")
        if pair not in expected:
            raise PredictionError("prediction contains an extra key")
        _finite_margin(record.raw_margin)
        if isinstance(record, MappedPrediction):
            _finite_probability(record.predicted_probability)
        observed[pair] = record
    if set(observed) != expected:
        raise PredictionError("prediction coverage is incomplete")
    return tuple(observed[(key.loan_identifier, key.decision_month)] for key in expected_keys)


def row_from_record(record: MarginRecord | MappedPrediction) -> dict[str, Any]:
    key = record.key
    payload = {
        "run_id": key.lineage.run_id,
        "index_version": key.lineage.index_version,
        "m11_dataset_version": key.lineage.m11_dataset_version,
        "m12_dataset_version": key.lineage.m12_dataset_version,
        "access_version": key.lineage.access_version,
        "calendar_version": key.lineage.calendar_version,
        "contract_version": key.lineage.contract_version,
        "family": key.candidate.family,
        "specification": key.candidate.specification,
        "settings_version": key.candidate.settings.settings_version,
        "settings_digest": key.candidate.settings_digest,
        "seed": key.candidate.seed,
        "candidate_id": key.candidate.candidate_id,
        "update_year": key.update_year,
        "decision_month": key.decision_month,
        "loan_identifier": key.loan_identifier,
        "mapping_variant": key.mapping_variant,
        "calibration_scenario": key.calibration_scenario,
        "base_ref": key.base_ref,
        "mapping_ref": key.mapping_ref,
        "raw_margin": record.raw_margin,
    }
    if isinstance(record, MappedPrediction):
        payload["predicted_probability"] = record.predicted_probability
        if tuple(payload) != MAPPED_PREDICTION_FIELDS:
            raise PredictionError("mapped prediction schema mismatch")
    elif tuple(name for name in payload if name != "raw_margin") != PREDICTION_KEY_FIELDS:
        raise PredictionError("prediction key schema mismatch")
    elif tuple(payload) != MARGIN_FIELDS:
        raise PredictionError("margin schema mismatch")
    return payload


class PredictionStore:
    """In-memory staging area. Complete predictions and failures stay separate."""

    def __init__(self) -> None:
        self._complete: dict[tuple[Any, ...], tuple[MarginRecord | MappedPrediction, ...]] = {}
        self._failures: list[FailureRecord] = []

    def stage(
        self,
        records: Sequence[MarginRecord | MappedPrediction],
        expected_keys: Sequence[KeyRow],
        **scope: Any,
    ) -> tuple[MarginRecord | MappedPrediction, ...]:
        validated = validate_complete_coverage(records, expected_keys, **scope)
        token = validated[0].key.variant_scope() if validated else None
        if token is None:
            if expected_keys:
                raise PredictionError("prediction coverage is incomplete")
            token = (
                *scope["lineage"].as_key(),
                scope["candidate"].candidate_id,
                scope["update_year"],
                scope["scoring_month"],
                scope["mapping_variant"],
                scope["calibration_scenario"],
                scope["fit"].base.token,
                None if scope["fit"].mapping is None else scope["fit"].mapping.token,
            )
        existing = self._complete.get(token)
        if existing is not None and existing != validated:
            raise PredictionError("staged predictions cannot be overwritten")
        self._complete[token] = validated
        return validated

    def record_failure(self, failure: FailureRecord) -> None:
        self._failures.append(failure)

    def staged(
        self,
        *,
        lineage: DataLineage,
        candidate: CandidateIdentity,
        update_year: int,
        scoring_month: str,
        mapping_variant: str,
        calibration_scenario: str,
        fit: UpdateFitRef,
    ) -> tuple[MarginRecord | MappedPrediction, ...]:
        token = (
            *lineage.as_key(),
            candidate.candidate_id,
            update_year,
            scoring_month,
            mapping_variant,
            calibration_scenario,
            fit.base.token,
            None if fit.mapping is None else fit.mapping.token,
        )
        records = self._complete.get(token)
        if records is None:
            raise PredictionError("assessment requires staged complete predictions")
        return records

    def failures(self) -> tuple[FailureRecord, ...]:
        return tuple(self._failures)

    def complete_scopes(self) -> tuple[tuple[Any, ...], ...]:
        return tuple(self._complete)
