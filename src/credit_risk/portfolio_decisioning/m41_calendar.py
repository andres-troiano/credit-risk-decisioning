"""M4.1 calendar arithmetic and pre-read request gates."""

from __future__ import annotations

from typing import Any

from credit_risk.analytical_dataset.m13_calendar import (
    CalendarError,
    followup_end_month,
    launch_month_mapping,
    launch_scoring_months,
    launch_spec,
    require_iso_month,
)
from credit_risk.temporal_robustness.m31_access import control_months, is_control_month
from credit_risk.portfolio_decisioning.m41_contract import (
    CONTRACT_VERSION,
    CONTROL_MONTHS,
    DECLARED_LAUNCHES,
    DEVELOPMENT_SCORING_END,
    DEVELOPMENT_SCORING_START,
    FOLLOWUP_END,
    LAUNCH_DURATIONS,
    LAUNCH_MAINTENANCE_MONTHS,
    MATURITY_OFFSET,
    N_DISTINCT_MONTHS,
    N_LAUNCH_MONTHS,
    N_POST_CONTROL_DISTINCT_MONTHS,
    N_POST_CONTROL_SLOTS,
    OUTER_ASSESSMENT_CUTOFF,
    IntegrityError,
)
from credit_risk.core.months import Month


class CalendarGateError(IntegrityError):
    """Out-of-range or inconsistent calendar request. Fail before any reader."""


def reject_decision_month_before_read(scoring_month: str) -> str:
    try:
        month = require_iso_month(scoring_month, "decision month").iso()
    except CalendarError as exc:
        raise CalendarGateError(str(exc)) from exc
    if month < DEVELOPMENT_SCORING_START or month > DEVELOPMENT_SCORING_END:
        raise CalendarGateError("decision month is outside the development scoring boundary")
    return month


def reject_launch_month_before_read(launch: int, scoring_month: str) -> str:
    month = reject_decision_month_before_read(scoring_month)
    if launch not in DECLARED_LAUNCHES:
        raise CalendarGateError("launch is not an authorized development launch")
    allowed = launch_scoring_months(launch)
    if month not in allowed:
        raise CalendarGateError("launch and decision month are outside the declared replay")
    return month


def reject_followup_or_cutoff(decision_month: str) -> None:
    month = reject_decision_month_before_read(decision_month)
    followup = followup_end_month(month)
    if followup > FOLLOWUP_END:
        raise CalendarGateError("follow-up exceeds the September 2020 limit")
    availability = require_iso_month(month).add(MATURITY_OFFSET).iso()
    if availability > OUTER_ASSESSMENT_CUTOFF:
        raise CalendarGateError("decision is immature at the outer evaluation cutoff")


def authorized_launch_months() -> tuple[dict[str, Any], ...]:
    rows = launch_month_mapping()
    if len(rows) != N_LAUNCH_MONTHS:
        raise CalendarGateError("canonical launch-month support does not match 213")
    months = []
    seen: set[str] = set()
    for row in rows:
        month = str(row["scoring_month"])
        reject_followup_or_cutoff(month)
        if month not in seen:
            seen.add(month)
            months.append(month)
    if len(months) != N_DISTINCT_MONTHS:
        raise CalendarGateError("canonical distinct-month support does not match 129")
    return rows


def maintenance_launch_months() -> tuple[dict[str, Any], ...]:
    rows = [
        row
        for row in authorized_launch_months()
        if not is_control_month(int(row["launch"]), str(row["scoring_month"]))
    ]
    months = []
    seen: set[str] = set()
    for row in rows:
        month = str(row["scoring_month"])
        if month not in seen:
            seen.add(month)
            months.append(month)
    if len(rows) != N_POST_CONTROL_SLOTS or len(months) != N_POST_CONTROL_DISTINCT_MONTHS:
        raise CalendarGateError("canonical maintenance support does not match 165/117")
    return tuple(rows)


def calendar_support() -> dict[str, Any]:
    launches = []
    for launch in DECLARED_LAUNCHES:
        spec = launch_spec(launch)
        scoring = launch_scoring_months(launch)
        if len(scoring) != LAUNCH_DURATIONS[launch]:
            raise CalendarGateError("launch duration does not match the frozen calendar")
        controls = control_months(launch)
        if len(controls) != CONTROL_MONTHS:
            raise CalendarGateError("control year length is not 12")
        maintenance = tuple(month for month in scoring if month not in controls)
        if len(maintenance) != LAUNCH_MAINTENANCE_MONTHS[launch]:
            raise CalendarGateError("maintenance duration does not match the frozen calendar")
        launches.append(
            {
                "launch": launch,
                "scoring_start": spec.scoring_start,
                "scoring_end": spec.scoring_end,
                "duration": len(scoring),
                "control_months": list(controls),
                "maintenance_months": list(maintenance),
                "n_maintenance": len(maintenance),
            }
        )
    mapping = authorized_launch_months()
    maintenance = maintenance_launch_months()
    distinct = []
    seen: set[str] = set()
    for row in mapping:
        month = str(row["scoring_month"])
        if month not in seen:
            seen.add(month)
            distinct.append(month)
    maint_distinct = []
    maint_seen: set[str] = set()
    for row in maintenance:
        month = str(row["scoring_month"])
        if month not in maint_seen:
            maint_seen.add(month)
            maint_distinct.append(month)
    overlapping: dict[str, list[int]] = {}
    for row in mapping:
        overlapping.setdefault(str(row["scoring_month"]), []).append(int(row["launch"]))
    shared = {
        month: launches_
        for month, launches_ in overlapping.items()
        if len(launches_) > 1
    }
    last_decision = DEVELOPMENT_SCORING_END
    return {
        "contract_version": CONTRACT_VERSION,
        "launches": launches,
        "n_launch_months": len(mapping),
        "n_distinct_months": len(distinct),
        "n_maintenance_launch_months": len(maintenance),
        "n_maintenance_distinct_months": len(maint_distinct),
        "scoring_start": DEVELOPMENT_SCORING_START,
        "scoring_end": DEVELOPMENT_SCORING_END,
        "followup_end": FOLLOWUP_END,
        "outer_assessment_cutoff": OUTER_ASSESSMENT_CUTOFF,
        "last_followup_end": followup_end_month(last_decision),
        "last_availability": Month(2018, 9).add(MATURITY_OFFSET).iso(),
        "overlapping_months": {month: list(items) for month, items in shared.items()},
        "train_months": 60,
        "calibration_months": 12,
        "maturity_offset": MATURITY_OFFSET,
    }


def is_maintenance_month(launch: int, scoring_month: str) -> bool:
    month = reject_launch_month_before_read(launch, scoring_month)
    return not is_control_month(launch, month)
