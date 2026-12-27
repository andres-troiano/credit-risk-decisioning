"""M3.1 calendar and temporal-access facade over the accepted M1.3 interface."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
from credit_risk.analytical_dataset.m13_calendar import (
    CalendarError,
    assert_launch_month_pair,
    authorized_update_schedule,
    launch_month_mapping,
    launch_scoring_months,
    require_iso_month,
)
from credit_risk.analytical_dataset.m13_contract import (
    DEVELOPMENT_SCORING_END,
    DEVELOPMENT_SCORING_START,
    FORBIDDEN_PREDICTOR_FIELDS,
    PREDICTOR_FIELDS,
)
from credit_risk.temporal_robustness.m31_contract import CONTROL_MONTHS


class AccessError(Exception):
    """Safe M3.1 access failure. Messages never include row contents."""


def reject_decision_month_before_read(scoring_month: str) -> str:
    try:
        month = require_iso_month(scoring_month, "scoring month").iso()
    except CalendarError as exc:
        raise AccessError(str(exc)) from exc
    if month < DEVELOPMENT_SCORING_START or month > DEVELOPMENT_SCORING_END:
        raise AccessError("decision month is outside the development scoring boundary")
    return month


def control_months(launch: int) -> tuple[str, ...]:
    months = launch_scoring_months(launch)
    if len(months) < CONTROL_MONTHS:
        raise AccessError("launch is shorter than the control year")
    return months[:CONTROL_MONTHS]


def is_control_month(launch: int, scoring_month: str) -> bool:
    month = reject_decision_month_before_read(scoring_month)
    return month in control_months(launch)


def replay_membership() -> tuple[dict[str, Any], ...]:
    return launch_month_mapping()


def shared_scoring_months() -> dict[str, tuple[int, ...]]:
    grouped: dict[str, list[int]] = {}
    for row in launch_month_mapping():
        grouped.setdefault(str(row["scoring_month"]), []).append(int(row["launch"]))
    return {
        month: tuple(sorted(launches))
        for month, launches in grouped.items()
        if len(launches) > 1
    }


def _reject_altered_update(request: TrainingRequest | PrimaryCalibrationRequest) -> None:
    try:
        canonical = authorized_update_schedule(request.update_year)
    except CalendarError as exc:
        raise AccessError(str(exc)) from exc
    if request.schedule is not None and request.schedule != canonical:
        raise AccessError("supplied update schedule does not match the canonical calendar")
    if request.cutoff is not None and request.cutoff != canonical.T:
        raise AccessError("caller-supplied cutoff cannot expand or replace the update cutoff")


def _assert_scoring_isolation(batch: ScoringBatch) -> None:
    if tuple(batch.predictors[0]) != PREDICTOR_FIELDS if batch.predictors else False:
        raise AccessError("scoring predictors must contain exactly the approved fields")
    for predictor in batch.predictors:
        leaked = [name for name in predictor if name in FORBIDDEN_PREDICTOR_FIELDS]
        if leaked:
            raise AccessError("scoring predictors contain forbidden fields")
        if tuple(predictor) != PREDICTOR_FIELDS:
            raise AccessError("scoring predictors must contain exactly the approved fields")
    if len(batch.keys) != len(batch.predictors) or len(batch.keys) != len(batch.exposure):
        raise AccessError("scoring keys, predictors and exposure are not aligned")


class M31Access:
    """Typed M3 requests. Calendar truth stays in M1.3."""

    def __init__(self, reader: TemporalReader) -> None:
        if not isinstance(reader, TemporalReader):
            raise AccessError("M3.1 access requires an M1.3 reader")
        self.reader = reader

    def training(self, request: TrainingRequest) -> FittingBatch:
        _reject_altered_update(request)
        try:
            return self.reader.training(request)
        except TemporalAccessError as exc:
            raise AccessError(str(exc)) from exc

    def primary_calibration(self, request: PrimaryCalibrationRequest) -> FittingBatch:
        _reject_altered_update(request)
        try:
            return self.reader.primary_calibration(request)
        except TemporalAccessError as exc:
            raise AccessError(str(exc)) from exc

    def monthly_scoring(self, *, launch: int, scoring_month: str) -> ScoringBatch:
        month = reject_decision_month_before_read(scoring_month)
        try:
            assert_launch_month_pair(launch, month)
            batch = self.reader.monthly_scoring(
                MonthlyScoringRequest(launch=launch, scoring_month=month)
            )
        except (CalendarError, TemporalAccessError) as exc:
            raise AccessError(str(exc)) from exc
        _assert_scoring_isolation(batch)
        return batch

    def shared_month_agreement(self, scoring_month: str) -> tuple[ScoringBatch, ...]:
        month = reject_decision_month_before_read(scoring_month)
        launches = shared_scoring_months().get(month)
        if not launches:
            batch = self.monthly_scoring(launch=_unique_launch(month), scoring_month=month)
            return (batch,)
        batches = tuple(self.monthly_scoring(launch=launch, scoring_month=month) for launch in launches)
        reference = batches[0]
        for batch in batches[1:]:
            if batch.keys != reference.keys:
                raise AccessError("shared scoring months must return identical keys")
            if batch.predictors != reference.predictors:
                raise AccessError("shared scoring months must return identical predictors")
            if batch.exposure != reference.exposure:
                raise AccessError("shared scoring months must return identical balances")
        return batches


def _unique_launch(scoring_month: str) -> int:
    launches = [
        int(row["launch"])
        for row in launch_month_mapping()
        if row["scoring_month"] == scoring_month
    ]
    if len(launches) != 1:
        raise AccessError("scoring month does not have a unique launch")
    return launches[0]


def scoring_keys_for_month(access: M31Access, scoring_month: str) -> tuple[tuple[str, str], ...]:
    batches = access.shared_month_agreement(scoring_month)
    return tuple((key.loan_identifier, key.decision_month) for key in batches[0].keys)


def assert_fitting_disjoint(train: FittingBatch, cal: FittingBatch) -> None:
    train_ids = {key.loan_identifier for key in train.keys}
    cal_ids = {key.loan_identifier for key in cal.keys}
    if train_ids & cal_ids:
        raise AccessError("training and calibration keys overlap")
    train_months = {key.decision_month for key in train.keys}
    cal_months = {key.decision_month for key in cal.keys}
    if train_months & cal_months:
        raise AccessError("training and calibration months overlap")
    if train.window_end >= cal.window_start:
        raise AccessError("training window is not strictly before calibration")


def predictors_are_outcome_free(predictors: Sequence[Mapping[str, Any]]) -> bool:
    forbidden = set(FORBIDDEN_PREDICTOR_FIELDS)
    return all(forbidden.isdisjoint(row) for row in predictors)
