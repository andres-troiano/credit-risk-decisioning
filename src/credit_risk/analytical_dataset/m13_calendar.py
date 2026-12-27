"""Historical calendar arithmetic. Early outcomes never accelerate maturity."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

from credit_risk.analytical_dataset.m13_contract import (
    CALIBRATION_MONTHS,
    CALENDAR_VERSION,
    DEVELOPMENT_LAUNCHES,
    DEVELOPMENT_SCORING_END,
    DEVELOPMENT_SCORING_START,
    DEVELOPMENT_UPDATES,
    HORIZON_MONTHS,
    LABEL_LAG_MONTHS,
    MATURITY_OFFSET,
    OBSERVED_HISTORY_START,
    TRAIN_MONTHS,
)
from credit_risk.core.months import Month, parse_iso_month


class CalendarError(Exception):
    """Safe calendar or request failure. Messages never include row contents."""


def require_iso_month(value: str, label: str = "month") -> Month:
    token = str(value or "").strip()
    try:
        parsed = parse_iso_month(token)
    except (ValueError, AttributeError) as exc:
        raise CalendarError(f"{label} is not a valid ISO month") from exc
    if parsed.iso() != token:
        raise CalendarError(f"{label} is not a valid ISO month")
    return parsed


def month_range(start: Month, end: Month) -> list[Month]:
    if end < start:
        raise CalendarError("month range end precedes start")
    months: list[Month] = []
    current = start
    while current <= end:
        months.append(current)
        current = current.add(1)
    return months


def iso_range(start: str, end: str) -> list[str]:
    return [month.iso() for month in month_range(require_iso_month(start), require_iso_month(end))]


def update_cutoff(update_year: int) -> Month:
    """T is the previous December for a January update."""
    if not isinstance(update_year, int) or update_year < 1900:
        raise CalendarError("update year is invalid")
    return Month(update_year - 1, 12)


def latest_mature_month(update_year: int) -> Month:
    return update_cutoff(update_year).add(-MATURITY_OFFSET)


def followup_end_month(decision_month: str) -> str:
    return require_iso_month(decision_month, "decision month").add(HORIZON_MONTHS).iso()


def availability_month(decision_month: str) -> str:
    return require_iso_month(decision_month, "decision month").add(MATURITY_OFFSET).iso()


def is_mature_at(decision_month: str, cutoff: str) -> bool:
    return require_iso_month(availability_month(decision_month)) <= require_iso_month(
        cutoff, "cutoff"
    )


@dataclass(frozen=True)
class UpdateSchedule:
    calendar_version: str
    update_year: int
    T: str
    m: str
    train_start: str
    train_end: str
    cal_start: str
    cal_end: str
    score_start: str
    score_end_unclipped: str
    score_end_development: str
    train_months: tuple[str, ...]
    cal_months: tuple[str, ...]
    history_available: bool
    development_authorized: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["train_months"] = list(self.train_months)
        payload["cal_months"] = list(self.cal_months)
        return payload


@dataclass(frozen=True)
class LaunchSpec:
    launch: int
    scoring_start: str
    scoring_end: str
    updates: tuple[int, ...]


def _launch_specs() -> tuple[LaunchSpec, ...]:
    specs = []
    for item in DEVELOPMENT_LAUNCHES:
        specs.append(
            LaunchSpec(
                launch=int(item["launch"]),
                scoring_start=str(item["scoring_start"]),
                scoring_end=str(item["scoring_end"]),
                updates=tuple(int(year) for year in item["updates"]),
            )
        )
    return tuple(specs)


LAUNCH_SPECS = _launch_specs()


def structural_update_schedule(update_year: int) -> UpdateSchedule:
    """Pure date calculation. Later years are permitted here for structural tests only."""
    cutoff = update_cutoff(update_year)
    mature = latest_mature_month(update_year)
    train_start = mature.add(-(TRAIN_MONTHS + CALIBRATION_MONTHS - 1))
    train_end = mature.add(-CALIBRATION_MONTHS)
    cal_start = mature.add(-(CALIBRATION_MONTHS - 1))
    cal_end = mature
    train_months = tuple(month.iso() for month in month_range(train_start, train_end))
    cal_months = tuple(month.iso() for month in month_range(cal_start, cal_end))
    if len(train_months) != TRAIN_MONTHS or len(cal_months) != CALIBRATION_MONTHS:
        raise CalendarError("fitting windows must contain 60 and 12 months")
    if set(train_months) & set(cal_months):
        raise CalendarError("training and calibration windows must be disjoint")
    if require_iso_month(train_end.iso()).add(1) != cal_start:
        raise CalendarError("calibration must start the month after training ends")
    gap = month_range(mature.add(1), cutoff)
    if len(gap) != MATURITY_OFFSET:
        raise CalendarError("maturity gap must equal H + lag")
    score_start = cutoff.add(1)
    score_end = cutoff.add(12)
    history_start = require_iso_month(OBSERVED_HISTORY_START)
    history_available = train_start >= history_start
    score_end_development = score_end
    development_end = require_iso_month(DEVELOPMENT_SCORING_END)
    if score_end_development > development_end:
        score_end_development = development_end
    return UpdateSchedule(
        calendar_version=CALENDAR_VERSION,
        update_year=update_year,
        T=cutoff.iso(),
        m=mature.iso(),
        train_start=train_start.iso(),
        train_end=train_end.iso(),
        cal_start=cal_start.iso(),
        cal_end=cal_end.iso(),
        score_start=score_start.iso(),
        score_end_unclipped=score_end.iso(),
        score_end_development=score_end_development.iso(),
        train_months=train_months,
        cal_months=cal_months,
        history_available=history_available,
        development_authorized=update_year in DEVELOPMENT_UPDATES and history_available,
    )


@lru_cache(maxsize=None)
def authorized_update_schedule(update_year: int) -> UpdateSchedule:
    schedule = structural_update_schedule(update_year)
    if update_year not in DEVELOPMENT_UPDATES:
        raise CalendarError("update year is outside the authorized development calendar")
    if not schedule.history_available:
        raise CalendarError("required fitting history is unavailable")
    return schedule


def launch_spec(launch: int) -> LaunchSpec:
    for item in LAUNCH_SPECS:
        if item.launch == launch:
            return item
    raise CalendarError("launch is not an authorized development launch")


def launch_scoring_months(launch: int) -> tuple[str, ...]:
    spec = launch_spec(launch)
    return tuple(iso_range(spec.scoring_start, spec.scoring_end))


def update_year_for_scoring_month(scoring_month: str) -> int:
    month = require_iso_month(scoring_month, "scoring month")
    return month.year


def scoring_months_for_update(update_year: int, *, development: bool = True) -> tuple[str, ...]:
    schedule = (
        authorized_update_schedule(update_year)
        if development
        else structural_update_schedule(update_year)
    )
    end = schedule.score_end_development if development else schedule.score_end_unclipped
    start = require_iso_month(schedule.score_start)
    finish = require_iso_month(end)
    if finish < start:
        return ()
    return tuple(month.iso() for month in month_range(start, finish))


def launch_month_mapping() -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    for spec in LAUNCH_SPECS:
        for scoring_month in launch_scoring_months(spec.launch):
            update_year = update_year_for_scoring_month(scoring_month)
            if update_year not in spec.updates:
                raise CalendarError("launch-month pair is not served by a declared update")
            rows.append(
                {
                    "launch": spec.launch,
                    "scoring_month": scoring_month,
                    "update_year": update_year,
                }
            )
    return tuple(rows)


def development_calendar() -> dict[str, Any]:
    updates = [authorized_update_schedule(year).to_dict() for year in DEVELOPMENT_UPDATES]
    mapping = launch_month_mapping()
    scoring_months = tuple(
        iso_range(DEVELOPMENT_SCORING_START, DEVELOPMENT_SCORING_END)
    )
    return {
        "calendar_version": CALENDAR_VERSION,
        "n_updates": len(updates),
        "n_scoring_months": len(scoring_months),
        "n_launch_month_pairs": len(mapping),
        "updates": updates,
        "scoring_months": list(scoring_months),
        "launch_month_mapping": list(mapping),
        "launches": [
            {
                "launch": spec.launch,
                "scoring_start": spec.scoring_start,
                "scoring_end": spec.scoring_end,
                "updates": list(spec.updates),
            }
            for spec in LAUNCH_SPECS
        ],
    }


def assert_canonical_schedule(schedule: UpdateSchedule, update_year: int) -> UpdateSchedule:
    canonical = authorized_update_schedule(update_year)
    if schedule != canonical:
        raise CalendarError("supplied update schedule does not match the canonical calendar")
    return canonical


def assert_launch_month_pair(launch: int, scoring_month: str) -> dict[str, Any]:
    month = require_iso_month(scoring_month, "scoring month").iso()
    spec = launch_spec(launch)
    allowed = set(launch_scoring_months(launch))
    if month not in allowed:
        raise CalendarError("launch-month pair is not authorized")
    if month < DEVELOPMENT_SCORING_START or month > DEVELOPMENT_SCORING_END:
        raise CalendarError("scoring month is outside the development boundary")
    update_year = update_year_for_scoring_month(month)
    if update_year not in spec.updates:
        raise CalendarError("launch-month pair is not served by a declared update")
    return {"launch": launch, "scoring_month": month, "update_year": update_year}


def january_2007_history_note() -> dict[str, Any]:
    schedule = structural_update_schedule(2007)
    return {
        "update_year": 2007,
        "train_start": schedule.train_start,
        "required_history_start": "1998-10",
        "observed_index_start": OBSERVED_HISTORY_START,
        "history_available": False,
        "development_authorized": False,
        "T": schedule.T,
        "m": schedule.m,
        "train_end": schedule.train_end,
        "cal_start": schedule.cal_start,
        "cal_end": schedule.cal_end,
    }
