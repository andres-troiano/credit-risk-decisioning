"""M2 annual schedule derived from the accepted M1.3 calendar. No date-range API."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

from credit_risk.analytical_dataset.m13_calendar import (
    CalendarError,
    assert_canonical_schedule,
    authorized_update_schedule,
    development_calendar,
    launch_month_mapping,
    launch_scoring_months,
    require_iso_month,
    scoring_months_for_update,
    update_year_for_scoring_month,
)
from credit_risk.analytical_dataset.m13_contract import DEVELOPMENT_SCORING_END, DEVELOPMENT_SCORING_START
from credit_risk.predictive_benchmark.m21_contract import (
    DEVELOPMENT_UPDATES,
    N_DEVELOPMENT_UPDATES,
    N_LAUNCH_MONTH_MEMBERSHIPS,
    N_SHARED_MONTHS,
    N_UNIQUE_SCORING_MONTHS,
    SOURCE_LAUNCH_RULE,
)


class ScheduleError(Exception):
    """Safe schedule failure. Messages never include row contents."""


def development_updates() -> tuple[int, ...]:
    years = tuple(DEVELOPMENT_UPDATES)
    if years != tuple(range(2008, 2019)) or len(years) != N_DEVELOPMENT_UPDATES:
        raise ScheduleError("development updates do not match the accepted calendar")
    return years


@lru_cache(maxsize=1)
def unique_scoring_months() -> tuple[str, ...]:
    calendar = development_calendar()
    months = tuple(str(month) for month in calendar["scoring_months"])
    if len(months) != N_UNIQUE_SCORING_MONTHS:
        raise ScheduleError("unique scoring-month count does not match the accepted calendar")
    if months[0] != DEVELOPMENT_SCORING_START or months[-1] != DEVELOPMENT_SCORING_END:
        raise ScheduleError("scoring-month bounds do not match the accepted calendar")
    return months


def launch_month_memberships() -> tuple[dict[str, Any], ...]:
    mapping = launch_month_mapping()
    if len(mapping) != N_LAUNCH_MONTH_MEMBERSHIPS:
        raise ScheduleError("launch-month membership count does not match the accepted calendar")
    return mapping


def valid_source_launches(scoring_month: str) -> tuple[int, ...]:
    try:
        month = require_iso_month(scoring_month, "scoring month").iso()
    except CalendarError as exc:
        raise ScheduleError(str(exc)) from exc
    if month < DEVELOPMENT_SCORING_START or month > DEVELOPMENT_SCORING_END:
        raise ScheduleError("scoring month is outside the development boundary")
    launches = sorted(
        {
            int(row["launch"])
            for row in launch_month_memberships()
            if row["scoring_month"] == month
        }
    )
    if not launches:
        raise ScheduleError("scoring month has no authorized launch membership")
    update_year = update_year_for_scoring_month(month)
    if update_year not in development_updates():
        raise ScheduleError("scoring month is not served by a development update")
    if month not in scoring_months_for_update(update_year):
        raise ScheduleError("scoring month is not served by its annual update")
    return tuple(launches)


def shared_scoring_months() -> tuple[str, ...]:
    counts: dict[str, int] = {}
    for row in launch_month_memberships():
        month = str(row["scoring_month"])
        counts[month] = counts.get(month, 0) + 1
    shared = tuple(month for month, n in sorted(counts.items()) if n > 1)
    if len(shared) != N_SHARED_MONTHS:
        raise ScheduleError("shared-month count does not match the accepted calendar")
    return shared


def choose_source_launch(
    scoring_month: str,
    valid_launches: Sequence[int] | None = None,
) -> int:
    """Earliest valid active launch. Independent of caller input order."""
    authorized = valid_source_launches(scoring_month)
    if valid_launches is None:
        candidates = authorized
    else:
        provided = tuple(int(item) for item in valid_launches)
        unknown = [launch for launch in provided if launch not in authorized]
        if unknown:
            raise ScheduleError("source membership is not valid for the scoring month")
        candidates = tuple(sorted(set(provided) & set(authorized)))
    if not candidates:
        raise ScheduleError("no valid source membership")
    return min(candidates)


def fresh_fit_source(scoring_month: str) -> dict[str, Any]:
    month = require_iso_month(scoring_month, "scoring month").iso()
    launch = choose_source_launch(month)
    return {
        "scoring_month": month,
        "update_year": update_year_for_scoring_month(month),
        "source_launch": launch,
        "valid_launches": list(valid_source_launches(month)),
        "source_launch_rule": SOURCE_LAUNCH_RULE,
    }


def annual_scoring_requests() -> tuple[dict[str, Any], ...]:
    requests = tuple(fresh_fit_source(month) for month in unique_scoring_months())
    if len(requests) != N_UNIQUE_SCORING_MONTHS:
        raise ScheduleError("annual scoring requests must cover each unique month once")
    months = [row["scoring_month"] for row in requests]
    if len(set(months)) != len(months):
        raise ScheduleError("overlapping months were counted more than once")
    return requests


def authorized_m2_update_schedule(update_year: int, schedule: Any | None = None) -> Any:
    try:
        canonical = authorized_update_schedule(update_year)
        if schedule is not None:
            assert_canonical_schedule(schedule, update_year)
    except CalendarError as exc:
        raise ScheduleError(str(exc)) from exc
    return canonical


def assert_launch_serves_month(launch: int, scoring_month: str) -> None:
    try:
        allowed = set(launch_scoring_months(launch))
    except CalendarError as exc:
        raise ScheduleError(str(exc)) from exc
    month = require_iso_month(scoring_month, "scoring month").iso()
    if month not in allowed:
        raise ScheduleError("launch-month pair is not authorized")
