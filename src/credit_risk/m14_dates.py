"""Independent calendar ranges for the M1.4 audit.

This module does not import the M1.3 calendar helpers. The audit uses these
ranges as the reference side of each window check.
"""

from __future__ import annotations


class IndependentDateError(Exception):
    """Safe date failure. Messages never include row contents."""


def parse_iso(value: str) -> tuple[int, int]:
    token = str(value or "").strip()
    if len(token) != 7 or token[4] != "-":
        raise IndependentDateError("month is not a valid ISO month")
    year_s, month_s = token.split("-")
    if not year_s.isdigit() or not month_s.isdigit():
        raise IndependentDateError("month is not a valid ISO month")
    year = int(year_s)
    month = int(month_s)
    if year < 1900 or month < 1 or month > 12:
        raise IndependentDateError("month is not a valid ISO month")
    if token != f"{year:04d}-{month:02d}":
        raise IndependentDateError("month is not a valid ISO month")
    return year, month


def format_iso(year: int, month: int) -> str:
    if month < 1 or month > 12:
        raise IndependentDateError("month is not a valid ISO month")
    return f"{year:04d}-{month:02d}"


def add_months(value: str, delta: int) -> str:
    year, month = parse_iso(value)
    total = year * 12 + (month - 1) + delta
    new_year, month0 = divmod(total, 12)
    return format_iso(new_year, month0 + 1)


def month_range(start: str, end: str) -> list[str]:
    current = parse_iso(start)
    finish = parse_iso(end)
    if finish < current:
        raise IndependentDateError("month range end precedes start")
    months: list[str] = []
    year, month = current
    while (year, month) <= finish:
        months.append(format_iso(year, month))
        month += 1
        if month == 13:
            month = 1
            year += 1
    return months


def independent_update_windows(update_year: int) -> dict[str, object]:
    if not isinstance(update_year, int):
        raise IndependentDateError("update year is invalid")
    cutoff = format_iso(update_year - 1, 12)
    mature = add_months(cutoff, -27)
    train_start = add_months(mature, -71)
    train_end = add_months(mature, -12)
    cal_start = add_months(mature, -11)
    cal_end = mature
    train_months = month_range(train_start, train_end)
    cal_months = month_range(cal_start, cal_end)
    if len(train_months) != 60 or len(cal_months) != 12:
        raise IndependentDateError("fitting windows must contain 60 and 12 months")
    if set(train_months) & set(cal_months):
        raise IndependentDateError("training and calibration windows must be disjoint")
    return {
        "update_year": update_year,
        "T": cutoff,
        "m": mature,
        "train_start": train_start,
        "train_end": train_end,
        "cal_start": cal_start,
        "cal_end": cal_end,
        "train_months": train_months,
        "cal_months": cal_months,
        "horizon_offset": 24,
        "availability_offset": 27,
    }


def independent_horizon_end(decision_month: str) -> str:
    return add_months(decision_month, 24)


def independent_availability(decision_month: str) -> str:
    return add_months(decision_month, 27)


def independent_development_scoring_months() -> list[str]:
    return month_range("2008-01", "2018-09")


def independent_decision_months() -> list[str]:
    return month_range("1999-01", "2018-09")


INDEPENDENT_LAUNCHES: tuple[dict[str, object], ...] = (
    {"launch": 2008, "scoring_start": "2008-01", "scoring_end": "2012-12"},
    {"launch": 2010, "scoring_start": "2010-01", "scoring_end": "2014-12"},
    {"launch": 2013, "scoring_start": "2013-01", "scoring_end": "2017-12"},
    {"launch": 2016, "scoring_start": "2016-01", "scoring_end": "2018-09"},
)


def independent_launch_month_pairs() -> list[tuple[int, str]]:
    pairs: list[tuple[int, str]] = []
    for item in INDEPENDENT_LAUNCHES:
        for month in month_range(str(item["scoring_start"]), str(item["scoring_end"])):
            pairs.append((int(item["launch"]), month))
    return pairs


def independent_shared_months() -> list[str]:
    counts: dict[str, int] = {}
    for _launch, month in independent_launch_month_pairs():
        counts[month] = counts.get(month, 0) + 1
    return [month for month, n in sorted(counts.items()) if n > 1]
