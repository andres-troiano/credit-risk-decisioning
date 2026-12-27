"""Delayed January schedule adapter. Launch keeps the primary lag."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from credit_risk.analytical_dataset.m13_calendar import (
    CalendarError,
    authorized_update_schedule,
    launch_scoring_months,
    launch_spec,
    month_range,
    require_iso_month,
    structural_update_schedule,
    update_cutoff,
)
from credit_risk.analytical_dataset.m13_contract import CALIBRATION_MONTHS, TRAIN_MONTHS
from credit_risk.temporal_robustness.m31_access import is_control_month
from credit_risk.temporal_robustness.m36_contract import (
    CALENDAR_VERSION,
    CONTROL_MONTHS,
    DECLARED_LAUNCHES,
    DELAYED_LAG_MONTHS,
    DELAYED_MATURITY_OFFSET,
    FIRST_POST_LAUNCH_MONTHS,
    PRIMARY_LAG_MONTHS,
    PRIMARY_MATURITY_OFFSET,
)
from credit_risk.core.months import Month


class DelayCalendarError(Exception):
    """Safe delayed-calendar failure. Messages never include row contents."""


def delayed_availability_month(decision_month: str) -> str:
    return require_iso_month(decision_month, "decision month").add(DELAYED_MATURITY_OFFSET).iso()


def is_delayed_mature_at(decision_month: str, cutoff: str) -> bool:
    return require_iso_month(delayed_availability_month(decision_month)) <= require_iso_month(
        cutoff, "cutoff"
    )


def delayed_latest_mature_month(update_year: int) -> Month:
    return update_cutoff(update_year).add(-DELAYED_MATURITY_OFFSET)


@dataclass(frozen=True)
class DelayedSchedule:
    calendar_version: str
    launch: int
    scheduled_year: int
    lag_months: int
    T: str
    m: str
    train_start: str
    train_end: str
    cal_start: str
    cal_end: str
    train_months: tuple[str, ...]
    cal_months: tuple[str, ...]
    window_year: int
    m13_request_cutoff: str
    is_launch: bool
    first_post_launch: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["train_months"] = list(self.train_months)
        payload["cal_months"] = list(self.cal_months)
        return payload


def _windows_from_mature(mature: Month) -> tuple[Month, Month, Month, Month, tuple[str, ...], tuple[str, ...]]:
    train_start = mature.add(-(TRAIN_MONTHS + CALIBRATION_MONTHS - 1))
    train_end = mature.add(-CALIBRATION_MONTHS)
    cal_start = mature.add(-(CALIBRATION_MONTHS - 1))
    cal_end = mature
    train_months = tuple(month.iso() for month in month_range(train_start, train_end))
    cal_months = tuple(month.iso() for month in month_range(cal_start, cal_end))
    if len(train_months) != TRAIN_MONTHS or len(cal_months) != CALIBRATION_MONTHS:
        raise DelayCalendarError("fitting windows must contain 60 and 12 months")
    if set(train_months) & set(cal_months):
        raise DelayCalendarError("training and calibration windows must be disjoint")
    return train_start, train_end, cal_start, cal_end, train_months, cal_months


def delayed_update_schedule(*, launch: int, scheduled_year: int) -> DelayedSchedule:
    try:
        spec = launch_spec(launch)
    except CalendarError as exc:
        raise DelayCalendarError(str(exc)) from exc
    if scheduled_year not in spec.updates:
        raise DelayCalendarError("scheduled year is outside the launch updates")
    cutoff = update_cutoff(scheduled_year)
    if scheduled_year == launch:
        try:
            primary = authorized_update_schedule(scheduled_year)
        except CalendarError as exc:
            raise DelayCalendarError(str(exc)) from exc
        return DelayedSchedule(
            calendar_version=CALENDAR_VERSION,
            launch=launch,
            scheduled_year=scheduled_year,
            lag_months=PRIMARY_LAG_MONTHS,
            T=primary.T,
            m=primary.m,
            train_start=primary.train_start,
            train_end=primary.train_end,
            cal_start=primary.cal_start,
            cal_end=primary.cal_end,
            train_months=primary.train_months,
            cal_months=primary.cal_months,
            window_year=scheduled_year,
            m13_request_cutoff=primary.T,
            is_launch=True,
            first_post_launch=False,
        )
    mature = delayed_latest_mature_month(scheduled_year)
    train_start, train_end, cal_start, cal_end, train_months, cal_months = _windows_from_mature(mature)
    if not is_delayed_mature_at(mature.iso(), cutoff.iso()):
        raise DelayCalendarError("delayed latest cohort is immature at the scheduled cutoff")
    window_year = scheduled_year - 1
    try:
        prior = authorized_update_schedule(window_year)
    except CalendarError as exc:
        raise DelayCalendarError(str(exc)) from exc
    if (
        prior.train_start != train_start.iso()
        or prior.train_end != train_end.iso()
        or prior.cal_start != cal_start.iso()
        or prior.cal_end != cal_end.iso()
        or prior.train_months != train_months
        or prior.cal_months != cal_months
        or prior.m != mature.iso()
    ):
        raise DelayCalendarError("delayed windows do not match the canonical M1.3 request for y-1")
    primary_now = structural_update_schedule(scheduled_year)
    if primary_now.m <= mature.iso():
        raise DelayCalendarError("delayed latest cohort is not strictly earlier than the primary cohort")
    first_post = scheduled_year == launch + 1
    if first_post:
        launch_schedule = authorized_update_schedule(launch)
        if (
            launch_schedule.train_months != train_months
            or launch_schedule.cal_months != cal_months
        ):
            raise DelayCalendarError("first delayed update must reuse the original launch windows")
    return DelayedSchedule(
        calendar_version=CALENDAR_VERSION,
        launch=launch,
        scheduled_year=scheduled_year,
        lag_months=DELAYED_LAG_MONTHS,
        T=cutoff.iso(),
        m=mature.iso(),
        train_start=train_start.iso(),
        train_end=train_end.iso(),
        cal_start=cal_start.iso(),
        cal_end=cal_end.iso(),
        train_months=train_months,
        cal_months=cal_months,
        window_year=window_year,
        m13_request_cutoff=prior.T,
        is_launch=False,
        first_post_launch=first_post,
    )


def primary_visible_but_delayed_forbidden(decision_month: str, scheduled_year: int) -> bool:
    month = require_iso_month(decision_month, "decision month").iso()
    cutoff = update_cutoff(scheduled_year).iso()
    primary = structural_update_schedule(scheduled_year)
    delayed_m = delayed_latest_mature_month(scheduled_year).iso()
    primary_mature = require_iso_month(month).add(PRIMARY_MATURITY_OFFSET).iso() <= cutoff
    delayed_mature = is_delayed_mature_at(month, cutoff)
    return primary_mature and not delayed_mature and delayed_m < month <= primary.m


def launch_period_months(launch: int) -> dict[str, tuple[str, ...]]:
    months = launch_scoring_months(launch)
    control = months[:CONTROL_MONTHS]
    maintenance = months[CONTROL_MONTHS:]
    first_post = maintenance[:FIRST_POST_LAUNCH_MONTHS]
    later = maintenance[FIRST_POST_LAUNCH_MONTHS:]
    return {
        "all": months,
        "control": control,
        "maintenance": maintenance,
        "months_13_24": first_post,
        "months_25_onward": later,
    }


def delayed_calendar() -> dict[str, Any]:
    updates = []
    for launch in DECLARED_LAUNCHES:
        for year in launch_spec(launch).updates:
            updates.append(delayed_update_schedule(launch=launch, scheduled_year=year).to_dict())
    return {
        "calendar_version": CALENDAR_VERSION,
        "primary_lag_months": PRIMARY_LAG_MONTHS,
        "delayed_lag_months": DELAYED_LAG_MONTHS,
        "updates": updates,
        "launches": [
            {
                "launch": launch,
                **{name: list(values) for name, values in launch_period_months(launch).items()},
            }
            for launch in DECLARED_LAUNCHES
        ],
    }


def scoring_uses_current_year(launch: int, scoring_month: str) -> dict[str, Any]:
    month = require_iso_month(scoring_month, "scoring month").iso()
    if month not in launch_scoring_months(launch):
        raise DelayCalendarError("scoring month is outside the launch period")
    return {
        "launch": launch,
        "scoring_month": month,
        "scheduled_year": int(month[:4]),
        "control": is_control_month(launch, month),
    }
