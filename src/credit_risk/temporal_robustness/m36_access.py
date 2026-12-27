"""Typed delayed requests over the frozen M1.3 reader."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from credit_risk.analytical_dataset.m13_access import (
    FittingBatch,
    MonthlyScoringRequest,
    PrimaryCalibrationRequest,
    ScoringBatch,
    TemporalAccessError,
    TemporalReader,
    TrainingRequest,
)
from credit_risk.analytical_dataset.m13_calendar import CalendarError, is_mature_at
from credit_risk.temporal_robustness.m31_access import M31Access, reject_decision_month_before_read
from credit_risk.temporal_robustness.m32_evidence import (
    EvidenceError,
    FitEvidence,
    assert_windows_disjoint,
    capture_fit_evidence,
    recapture_and_match,
)
from credit_risk.temporal_robustness.m36_calendar import (
    DelayCalendarError,
    DelayedSchedule,
    delayed_update_schedule,
    is_delayed_mature_at,
)
from credit_risk.temporal_robustness.m36_contract import PRIMARY_ALIASES


class DelayAccessError(Exception):
    """Safe delayed-access failure. Messages never include row contents."""


@dataclass(frozen=True)
class DelayedTrainingRequest:
    launch: int
    scheduled_year: int


@dataclass(frozen=True)
class DelayedCalibrationRequest:
    launch: int
    scheduled_year: int


@dataclass(frozen=True)
class DelayedFittingBatch:
    schedule: DelayedSchedule
    batch: FittingBatch
    evidence: FitEvidence
    delayed_cutoff: str
    m13_request_year: int
    m13_request_cutoff: str


def _assert_delayed_maturity(batch: FittingBatch, schedule: DelayedSchedule) -> None:
    months = {key.decision_month for key in batch.keys}
    expected = set(schedule.train_months if batch.operation == "training" else schedule.cal_months)
    if months - expected:
        raise DelayAccessError("fitting batch contains a month outside the delayed window")
    for month in schedule.train_months if batch.operation == "training" else schedule.cal_months:
        if schedule.is_launch:
            if not is_mature_at(month, schedule.T):
                raise DelayAccessError("launch window contains an immature cohort")
        elif not is_delayed_mature_at(month, schedule.T):
            raise DelayAccessError("delayed window contains a cohort immature under the delayed lag")
        if month > schedule.m:
            raise DelayAccessError("fitting window exceeds the delayed latest mature month")


def _assert_window_equality(batch: FittingBatch, schedule: DelayedSchedule, *, training: bool) -> None:
    start = schedule.train_start if training else schedule.cal_start
    end = schedule.train_end if training else schedule.cal_end
    if batch.window_start != start or batch.window_end != end:
        raise DelayAccessError("M1.3 windows do not match the independently derived delayed windows")
    if batch.update_year != schedule.window_year:
        raise DelayAccessError("M1.3 request year does not match the delayed window year")
    if batch.T != schedule.m13_request_cutoff:
        raise DelayAccessError("M1.3 cutoff does not match the canonical request used to fetch windows")


class DelayedAccess:
    """Calendar truth for delay stays in the adapter. Rows still come from M1.3."""

    def __init__(self, reader: TemporalReader) -> None:
        if not isinstance(reader, TemporalReader):
            raise DelayAccessError("delayed access requires an M1.3 reader")
        self.reader = reader
        self.primary = M31Access(reader)

    def schedule(self, *, launch: int, scheduled_year: int) -> DelayedSchedule:
        try:
            return delayed_update_schedule(launch=launch, scheduled_year=scheduled_year)
        except DelayCalendarError as exc:
            raise DelayAccessError(str(exc)) from exc

    def training(self, request: DelayedTrainingRequest) -> DelayedFittingBatch:
        schedule = self.schedule(launch=request.launch, scheduled_year=request.scheduled_year)
        try:
            batch = self.reader.training(TrainingRequest(update_year=schedule.window_year))
            evidence = capture_fit_evidence(self.reader, batch)
            recapture_and_match(self.reader, batch, evidence)
        except (TemporalAccessError, EvidenceError, CalendarError) as exc:
            raise DelayAccessError(str(exc)) from exc
        _assert_window_equality(batch, schedule, training=True)
        _assert_delayed_maturity(batch, schedule)
        return DelayedFittingBatch(
            schedule=schedule,
            batch=batch,
            evidence=evidence,
            delayed_cutoff=schedule.T,
            m13_request_year=schedule.window_year,
            m13_request_cutoff=schedule.m13_request_cutoff,
        )

    def primary_calibration(self, request: DelayedCalibrationRequest) -> DelayedFittingBatch:
        schedule = self.schedule(launch=request.launch, scheduled_year=request.scheduled_year)
        try:
            batch = self.reader.primary_calibration(
                PrimaryCalibrationRequest(update_year=schedule.window_year)
            )
            evidence = capture_fit_evidence(self.reader, batch)
            recapture_and_match(self.reader, batch, evidence)
        except (TemporalAccessError, EvidenceError, CalendarError) as exc:
            raise DelayAccessError(str(exc)) from exc
        _assert_window_equality(batch, schedule, training=False)
        _assert_delayed_maturity(batch, schedule)
        return DelayedFittingBatch(
            schedule=schedule,
            batch=batch,
            evidence=evidence,
            delayed_cutoff=schedule.T,
            m13_request_year=schedule.window_year,
            m13_request_cutoff=schedule.m13_request_cutoff,
        )

    def fitting_pair(
        self, *, launch: int, scheduled_year: int
    ) -> tuple[DelayedFittingBatch, DelayedFittingBatch]:
        train = self.training(DelayedTrainingRequest(launch=launch, scheduled_year=scheduled_year))
        cal = self.primary_calibration(
            DelayedCalibrationRequest(launch=launch, scheduled_year=scheduled_year)
        )
        try:
            assert_windows_disjoint(train.batch, cal.batch)
        except EvidenceError as exc:
            raise DelayAccessError(str(exc)) from exc
        return train, cal

    def monthly_scoring(self, *, launch: int, scoring_month: str) -> ScoringBatch:
        month = reject_decision_month_before_read(scoring_month)
        try:
            return self.primary.monthly_scoring(launch=launch, scoring_month=month)
        except Exception as exc:
            raise DelayAccessError(str(exc)) from exc

    def reject_recipe(self, recipe: str) -> str:
        if recipe not in PRIMARY_ALIASES:
            raise DelayAccessError("delayed extension accepts only RCS-01, WOE-01 and LGB-04")
        return recipe

    def identity_payload(self, fitted: DelayedFittingBatch) -> dict[str, Any]:
        return {
            "launch": fitted.schedule.launch,
            "scheduled_year": fitted.schedule.scheduled_year,
            "delayed_cutoff": fitted.delayed_cutoff,
            "window_year": fitted.m13_request_year,
            "m13_request_cutoff": fitted.m13_request_cutoff,
            "window_start": fitted.batch.window_start,
            "window_end": fitted.batch.window_end,
            "evidence_digest": fitted.evidence.digest(),
            "n_rows": fitted.evidence.n_rows,
        }
