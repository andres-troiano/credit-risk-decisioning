"""M2 access adapter over the accepted M1.3 reader. No second table reader."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from credit_risk.analytical_dataset.m13_access import (
    CalibrationSensitivityRequest,
    FittingBatch,
    KeyRow,
    MonthlyScoringRequest,
    PrimaryCalibrationRequest,
    SensitivityBatch,
    TemporalAccess,
    TemporalAccessError,
    TemporalReader,
    TrainingRequest,
)
from credit_risk.analytical_dataset.m13_calendar import CalendarError, is_mature_at, require_iso_month
from credit_risk.analytical_dataset.m13_contract import ACCESS_VERSION, OUTER_ASSESSMENT_CUTOFF, PREDICTOR_FIELDS
from credit_risk.predictive_benchmark.m21_contract import ASSESSMENT_OUTCOME_FIELDS, CONTRACT_VERSION
from credit_risk.predictive_benchmark.m21_estimator import validate_estimator_matrix
from credit_risk.predictive_benchmark.m21_identity import CandidateIdentity, DataLineage, UpdateFitRef
from credit_risk.predictive_benchmark.m21_predictions import (
    MappedPrediction,
    PredictionError,
    PredictionStore,
    row_from_record,
    validate_complete_coverage,
)
from credit_risk.predictive_benchmark.m21_schedule import (
    ScheduleError,
    annual_scoring_requests,
    authorized_m2_update_schedule,
    choose_source_launch,
    development_updates,
    fresh_fit_source,
    unique_scoring_months,
    valid_source_launches,
)


class BenchmarkAccessError(Exception):
    """Safe M2 access failure. Messages never include row contents."""


@dataclass(frozen=True)
class M2ScoringBatch:
    operation: str
    scoring_month: str
    update_year: int
    source_launch: int
    valid_launches: tuple[int, ...]
    keys: tuple[KeyRow, ...]
    predictors: tuple[dict[str, str], ...]
    exposure: tuple[dict[str, str], ...]
    lineage: DataLineage


@dataclass(frozen=True)
class M2AssessmentBatch:
    operation: str
    scoring_month: str
    update_year: int
    source_launch: int
    family: str
    specification: str
    mapping_variant: str
    calibration_scenario: str
    assessment_cutoff: str
    keys: tuple[KeyRow, ...]
    predictions: tuple[dict[str, Any], ...]
    outcomes: tuple[dict[str, Any], ...]
    exposure: tuple[dict[str, str], ...]
    lineage: DataLineage


def lineage_from_source(source: TemporalReader | TemporalAccess) -> DataLineage:
    if isinstance(source, TemporalAccess):
        return DataLineage(
            run_id=str(source.pinned_m0["run_id"]),
            index_version=str(source.pinned_m0["index_version"]),
            m11_dataset_version=str(source.identity["m11_dataset_version"]),
            m12_dataset_version=str(source.identity["m12_dataset_version"]),
            access_version=source.access_version,
        )
    tables = source.tables
    return DataLineage(
        run_id=tables.run_id,
        index_version=tables.index_version,
        m11_dataset_version=tables.m11_dataset_version or "",
        m12_dataset_version=tables.m12_dataset_version or "",
        access_version=ACCESS_VERSION,
    )


def _underlying_reader(source: TemporalReader | TemporalAccess) -> TemporalReader:
    return source.reader if isinstance(source, TemporalAccess) else source


class BenchmarkAccess:
    """Typed M2 requests. Calendar, cutoff and integrity checks stay in M1.3."""

    def __init__(self, source: TemporalReader | TemporalAccess) -> None:
        if not isinstance(source, (TemporalReader, TemporalAccess)):
            raise BenchmarkAccessError("M2 access requires an M1.3 reader or pinned session")
        self.source = source
        self.lineage = lineage_from_source(source)
        self.contract_version = CONTRACT_VERSION

    def training(
        self,
        update_year: int,
        *,
        schedule: Any | None = None,
        cutoff: str | None = None,
    ) -> FittingBatch:
        try:
            authorized_m2_update_schedule(update_year, schedule)
            batch = self.source.training(
                TrainingRequest(update_year=update_year, schedule=schedule, cutoff=cutoff)
            )
        except (ScheduleError, TemporalAccessError) as exc:
            raise BenchmarkAccessError(str(exc)) from exc
        validate_estimator_matrix(
            batch.keys, batch.predictors, labels=batch.labels, exposure=batch.exposure
        )
        return batch

    def primary_calibration(
        self,
        update_year: int,
        *,
        schedule: Any | None = None,
        cutoff: str | None = None,
    ) -> FittingBatch:
        try:
            authorized_m2_update_schedule(update_year, schedule)
            batch = self.source.primary_calibration(
                PrimaryCalibrationRequest(
                    update_year=update_year, schedule=schedule, cutoff=cutoff
                )
            )
        except (ScheduleError, TemporalAccessError) as exc:
            raise BenchmarkAccessError(str(exc)) from exc
        validate_estimator_matrix(
            batch.keys, batch.predictors, labels=batch.labels, exposure=batch.exposure
        )
        train_ids = {key.loan_identifier for key in self.training(update_year).keys}
        if {key.loan_identifier for key in batch.keys} & train_ids:
            raise BenchmarkAccessError("training and calibration keys overlap")
        return batch

    def calibration_sensitivity(
        self,
        update_year: int,
        *,
        schedule: Any | None = None,
        cutoff: str | None = None,
    ) -> SensitivityBatch:
        try:
            authorized_m2_update_schedule(update_year, schedule)
            batch = self.source.calibration_sensitivity(
                CalibrationSensitivityRequest(
                    update_year=update_year, schedule=schedule, cutoff=cutoff
                )
            )
        except (ScheduleError, TemporalAccessError) as exc:
            raise BenchmarkAccessError(str(exc)) from exc
        validate_estimator_matrix(batch.keys, batch.predictors, exposure=batch.exposure)
        for predictor, side in zip(batch.predictors, batch.side, strict=True):
            leaked = [
                name
                for name in side
                if name not in {"loan_identifier", "decision_month"} and name in predictor
            ]
            if leaked:
                raise BenchmarkAccessError("sensitivity fields leaked into predictors")
        return batch

    def monthly_scoring(
        self,
        scoring_month: str,
        *,
        valid_launches: Sequence[int] | None = None,
    ) -> M2ScoringBatch:
        try:
            source = fresh_fit_source(scoring_month)
            launch = choose_source_launch(scoring_month, valid_launches)
            scored = self.source.monthly_scoring(
                MonthlyScoringRequest(launch=launch, scoring_month=source["scoring_month"])
            )
        except (ScheduleError, TemporalAccessError) as exc:
            raise BenchmarkAccessError(str(exc)) from exc
        validate_estimator_matrix(scored.keys, scored.predictors, exposure=scored.exposure)
        return M2ScoringBatch(
            operation="m2_monthly_scoring",
            scoring_month=scored.scoring_month,
            update_year=scored.update_year,
            source_launch=launch,
            valid_launches=valid_source_launches(scored.scoring_month),
            keys=scored.keys,
            predictors=scored.predictors,
            exposure=scored.exposure,
            lineage=self.lineage,
        )

    def later_assessment(
        self,
        store: PredictionStore,
        *,
        candidate: CandidateIdentity,
        scoring_month: str,
        mapping_variant: str,
        calibration_scenario: str,
        assessment_cutoff: str,
        fit: UpdateFitRef,
        require_probabilities: bool | None = None,
    ) -> M2AssessmentBatch:
        if candidate.lineage != self.lineage or fit.lineage != self.lineage:
            raise BenchmarkAccessError("assessment lineage does not match the pinned input")
        try:
            cutoff = require_iso_month(assessment_cutoff, "assessment cutoff").iso()
            source = fresh_fit_source(scoring_month)
        except (CalendarError, ScheduleError) as exc:
            raise BenchmarkAccessError(str(exc)) from exc
        if cutoff > OUTER_ASSESSMENT_CUTOFF:
            raise BenchmarkAccessError("assessment cutoff exceeds the outer development cutoff")
        month = str(source["scoring_month"])
        if not is_mature_at(month, cutoff):
            raise BenchmarkAccessError("requested assessment cohort is immature at the cutoff")
        scored = self.monthly_scoring(month)
        needs_probabilities = mapping_variant != "raw" if require_probabilities is None else require_probabilities
        try:
            staged = store.staged(
                lineage=self.lineage,
                candidate=candidate,
                update_year=int(source["update_year"]),
                scoring_month=month,
                mapping_variant=mapping_variant,
                calibration_scenario=calibration_scenario,
                fit=fit,
            )
            validated = validate_complete_coverage(
                staged,
                scored.keys,
                lineage=self.lineage,
                candidate=candidate,
                update_year=int(source["update_year"]),
                scoring_month=month,
                mapping_variant=mapping_variant,
                calibration_scenario=calibration_scenario,
                source_launch=scored.source_launch,
                fit=fit,
            )
        except PredictionError as exc:
            raise BenchmarkAccessError(str(exc)) from exc
        if needs_probabilities and any(not isinstance(row, MappedPrediction) for row in validated):
            raise BenchmarkAccessError("complete mapped assessment requires staged probabilities")
        reader = _underlying_reader(self.source)
        try:
            outcomes = reader.require_outcomes()
        except TemporalAccessError as exc:
            raise BenchmarkAccessError(str(exc)) from exc
        outcome_rows: list[dict[str, Any]] = []
        prediction_rows: list[dict[str, Any]] = []
        for key_row, record in zip(scored.keys, validated, strict=True):
            verified = outcomes.get(key_row.loan_identifier)
            if verified is None:
                raise BenchmarkAccessError("assessment is missing an outcome record")
            if not is_mature_at(key_row.decision_month, cutoff):
                raise BenchmarkAccessError("assessment attached an immature cohort")
            if verified["availability_month"] > cutoff:
                raise BenchmarkAccessError("assessment attached an immature cohort")
            outcome_rows.append(
                {
                    "loan_identifier": key_row.loan_identifier,
                    "decision_month": key_row.decision_month,
                    "outcome_state": verified["outcome_state"],
                    "binary_label": verified["binary_label"],
                    "availability_month": verified["availability_month"],
                    "horizon_end_month": verified["horizon_end_month"],
                }
            )
            prediction_rows.append(row_from_record(record))
        if outcome_rows and tuple(outcome_rows[0]) != ASSESSMENT_OUTCOME_FIELDS:
            raise BenchmarkAccessError("assessment outcome schema mismatch")
        if isinstance(self.source, TemporalAccess):
            self.source.recheck()
        return M2AssessmentBatch(
            operation="m2_later_assessment",
            scoring_month=month,
            update_year=int(source["update_year"]),
            source_launch=scored.source_launch,
            family=candidate.family,
            specification=candidate.specification,
            mapping_variant=mapping_variant,
            calibration_scenario=calibration_scenario,
            assessment_cutoff=cutoff,
            keys=scored.keys,
            predictions=tuple(prediction_rows),
            outcomes=tuple(outcome_rows),
            exposure=scored.exposure,
            lineage=self.lineage,
        )

    def schedule_summary(self) -> dict[str, Any]:
        requests = annual_scoring_requests()
        return {
            "contract_version": CONTRACT_VERSION,
            "n_updates": len(development_updates()),
            "n_unique_scoring_months": len(unique_scoring_months()),
            "n_scoring_requests": len(requests),
            "updates": list(development_updates()),
            "scoring_months": list(unique_scoring_months()),
        }


def fitting_target(batch: FittingBatch) -> tuple[int, ...]:
    """The only label vector a future base fit may consume."""
    if batch.operation not in {"training", "primary_calibration"}:
        raise BenchmarkAccessError("fitting target is unavailable for this operation")
    if any(label not in {0, 1} for label in batch.labels):
        raise BenchmarkAccessError("fitting target contains a non-binary label")
    if batch.predictors and tuple(batch.predictors[0]) != PREDICTOR_FIELDS:
        raise BenchmarkAccessError("fitting predictors do not match the approved schema")
    return batch.labels
