"""Locked M5 calendar. Month roles stay distinct from label maturity."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from credit_risk.held_out_evaluation.m51_contract import (
    CALENDAR_VERSION,
    CALIBRATION_MONTHS,
    EVALUATION_CUTOFF,
    FITTING_HISTORY_MONTHS,
    HORIZON_MONTHS,
    LABEL_LAG_MONTHS,
    LAST_FITTING_COHORT,
    LAUNCH,
    MATURITY_OFFSET,
    N_RESERVED_MONTHS,
    N_RUN_IN_MONTHS,
    N_SCORING_MONTHS,
    PLAN_TABLE,
    PRIMARY_ALIASES,
    RESERVED_END,
    RESERVED_START,
    RUN_IN_END,
    RUN_IN_START,
    SCORING_END,
    SCORING_START,
    TRAIN_MONTHS,
    UPDATE_YEARS,
    CalendarError,
)
from credit_risk.core.months import Month, parse_iso_month


def require_iso_month(value: str, label: str = "month") -> Month:
    token = str(value or "").strip()
    try:
        parsed = parse_iso_month(token)
    except (ValueError, AttributeError) as exc:
        raise CalendarError(f"{label} is not a valid ISO month") from exc
    if parsed is None or parsed.iso() != token:
        raise CalendarError(f"{label} is not a valid ISO month")
    return parsed


def month_range(start: str, end: str) -> tuple[str, ...]:
    first = require_iso_month(start, "range start")
    last = require_iso_month(end, "range end")
    if last < first:
        raise CalendarError("month range end precedes start")
    months: list[str] = []
    current = first
    while current <= last:
        months.append(current.iso())
        current = current.add(1)
    return tuple(months)


def add_months(month: str, delta: int) -> str:
    return require_iso_month(month).add(delta).iso()


def followup_end_month(decision_month: str) -> str:
    return add_months(decision_month, HORIZON_MONTHS)


def availability_month(decision_month: str) -> str:
    return add_months(decision_month, MATURITY_OFFSET)


def is_mature_at(decision_month: str, cutoff: str) -> bool:
    return require_iso_month(availability_month(decision_month)) <= require_iso_month(
        cutoff, "cutoff"
    )


SCORING_MONTHS: tuple[str, ...] = month_range(SCORING_START, SCORING_END)
RUN_IN_MONTHS: tuple[str, ...] = month_range(RUN_IN_START, RUN_IN_END)
RESERVED_MONTHS: tuple[str, ...] = month_range(RESERVED_START, RESERVED_END)


def scoring_role(decision_month: str) -> str:
    month = require_iso_month(decision_month, "decision month").iso()
    if month in FITTING_HISTORY_MONTHS:
        return "fitting_history_only"
    if month in RUN_IN_MONTHS:
        return "launch_and_run_in" if month < "2020-01" else "run_in"
    if month in RESERVED_MONTHS:
        return "reserved_evaluation"
    raise CalendarError("decision month has no M5 scoring or fitting-history role")


def update_cutoff(update_year: int) -> str:
    if update_year not in UPDATE_YEARS:
        raise CalendarError("update year is outside the locked M5 calendar")
    return Month(update_year - 1, 12).iso()


def latest_mature_month(update_year: int) -> str:
    return add_months(update_cutoff(update_year), -MATURITY_OFFSET)


@dataclass(frozen=True)
class UpdateSchedule:
    calendar_version: str
    launch: int
    update_year: int
    T: str
    m: str
    train_start: str
    train_end: str
    cal_start: str
    cal_end: str
    train_months: tuple[str, ...]
    cal_months: tuple[str, ...]
    score_months: tuple[str, ...]
    scoring_role: str
    is_launch: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["train_months"] = list(self.train_months)
        payload["cal_months"] = list(self.cal_months)
        payload["score_months"] = list(self.score_months)
        return payload


def update_schedule(update_year: int, *, launch: int = LAUNCH) -> UpdateSchedule:
    if launch != LAUNCH:
        raise CalendarError("launch is not the locked 2019 launch")
    if update_year not in UPDATE_YEARS:
        raise CalendarError("update year is outside the locked M5 calendar")
    cutoff = update_cutoff(update_year)
    mature = latest_mature_month(update_year)
    train_end = add_months(mature, -CALIBRATION_MONTHS)
    train_start = add_months(mature, -(TRAIN_MONTHS + CALIBRATION_MONTHS - 1))
    cal_start = add_months(mature, -(CALIBRATION_MONTHS - 1))
    cal_end = mature
    train_months = month_range(train_start, train_end)
    cal_months = month_range(cal_start, cal_end)
    if len(train_months) != TRAIN_MONTHS or len(cal_months) != CALIBRATION_MONTHS:
        raise CalendarError("derived window length is not the locked 60/12 design")
    if set(train_months) & set(cal_months):
        raise CalendarError("training and calibration windows overlap")
    score_start = f"{update_year:04d}-01"
    score_end = f"{update_year:04d}-12"
    score_months = month_range(score_start, score_end)
    role = scoring_role(score_start)
    if update_year == 2019:
        role = "launch_and_run_in"
    elif update_year == 2020:
        role = "run_in"
    else:
        role = "evaluation"
    return UpdateSchedule(
        calendar_version=CALENDAR_VERSION,
        launch=launch,
        update_year=update_year,
        T=cutoff,
        m=mature,
        train_start=train_start,
        train_end=train_end,
        cal_start=cal_start,
        cal_end=cal_end,
        train_months=train_months,
        cal_months=cal_months,
        score_months=score_months,
        scoring_role=role,
        is_launch=update_year == LAUNCH,
    )


def derived_plan_table() -> tuple[dict[str, str], ...]:
    rows = []
    for year in UPDATE_YEARS:
        schedule = update_schedule(year)
        rows.append(
            {
                "january": str(year),
                "T": schedule.T,
                "m": schedule.m,
                "training": f"{schedule.train_start}/{schedule.train_end}",
                "calibration": f"{schedule.cal_start}/{schedule.cal_end}",
                "role": schedule.scoring_role,
            }
        )
    return tuple(rows)


def assert_plan_table() -> None:
    derived = derived_plan_table()
    if derived != PLAN_TABLE:
        raise CalendarError("derived windows do not match the locked plan table")
    if len(SCORING_MONTHS) != N_SCORING_MONTHS:
        raise CalendarError("scoring month count is not 60")
    if len(RUN_IN_MONTHS) != N_RUN_IN_MONTHS:
        raise CalendarError("run-in month count is not 24")
    if len(RESERVED_MONTHS) != N_RESERVED_MONTHS:
        raise CalendarError("reserved month count is not 36")
    first_cal_2018 = [
        month
        for month in FITTING_HISTORY_MONTHS
        if month in update_schedule(2022).cal_months
    ]
    if first_cal_2018 != list(FITTING_HISTORY_MONTHS):
        raise CalendarError("October-December 2018 must first enter calibration in January 2022")
    if any(month in update_schedule(2021).cal_months for month in FITTING_HISTORY_MONTHS):
        raise CalendarError("October-December 2018 entered calibration before January 2022")
    if any(month in update_schedule(2022).train_months for month in FITTING_HISTORY_MONTHS):
        raise CalendarError("October-December 2018 entered training before January 2023")
    if not all(month in update_schedule(2023).train_months for month in FITTING_HISTORY_MONTHS):
        raise CalendarError("October-December 2018 must enter training in January 2023")
    if update_schedule(2023).m != LAST_FITTING_COHORT:
        raise CalendarError("September 2020 is not the last fitting cohort")
    if followup_end_month("2023-12") != "2025-12":
        raise CalendarError("December 2023 follow-up is not December 2025")
    if availability_month("2023-12") != EVALUATION_CUTOFF:
        raise CalendarError("December 2023 availability is not March 2026")
    if any(month >= "2020-10" for month in update_schedule(2023).cal_months):
        raise CalendarError("a post-September 2020 cohort entered fitting")
    if any(not is_mature_at(month, update_schedule(year).T) for year in UPDATE_YEARS for month in update_schedule(year).train_months + update_schedule(year).cal_months):
        raise CalendarError("a fitting window contains an immature cohort")


def evaluation_requests() -> tuple[tuple[int, str, str], ...]:
    requests = []
    for month in RESERVED_MONTHS:
        for recipe in PRIMARY_ALIASES:
            requests.append((LAUNCH, month, recipe))
    if len(requests) != 108:
        raise CalendarError("evaluation plan is not 108 requests")
    return tuple(requests)


def scoring_requests() -> tuple[tuple[int, str, str], ...]:
    requests = []
    for month in SCORING_MONTHS:
        for recipe in PRIMARY_ALIASES:
            requests.append((LAUNCH, month, recipe))
    return tuple(requests)


def training_requests() -> tuple[tuple[int, int], ...]:
    return tuple((LAUNCH, year) for year in UPDATE_YEARS)


def calibration_requests() -> tuple[tuple[int, int], ...]:
    return tuple((LAUNCH, year) for year in UPDATE_YEARS)


def reject_forged_calendar(caller_table: tuple[dict[str, str], ...] | list[dict[str, str]]) -> None:
    if tuple(caller_table) != derived_plan_table():
        raise CalendarError("caller calendar does not match the locked M5 calendar")


def scheduled_update_for_scoring_month(decision_month: str) -> int:
    month = require_iso_month(decision_month, "decision month")
    if month.iso() not in SCORING_MONTHS:
        raise CalendarError("scoring month is outside the locked 2019 launch")
    return month.year
