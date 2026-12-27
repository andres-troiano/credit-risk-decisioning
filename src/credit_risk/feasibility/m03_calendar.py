"""Calendar-month windows for annual updates. Early outcomes never accelerate maturity."""

from __future__ import annotations

from typing import Any

from credit_risk.feasibility.m03_contract import (
    CALIBRATION_MONTHS,
    HORIZON_MONTHS,
    LABEL_LAG_MONTHS,
    MATURITY_OFFSET,
    TRAIN_MONTHS,
)
from credit_risk.core.months import Month, parse_iso_month


def month_range(start: Month, end: Month) -> list[Month]:
    if end < start:
        raise ValueError("month range end precedes start")
    months: list[Month] = []
    current = start
    while current <= end:
        months.append(current)
        current = current.add(1)
    return months


def iso_range(start: str, end: str) -> list[str]:
    return [month.iso() for month in month_range(parse_iso_month(start), parse_iso_month(end))]


def update_cutoff(update_year: int) -> Month:
    """T is the previous December for a January update."""
    return Month(update_year - 1, 12)


def latest_mature_month(update_year: int, *, lag: int = LABEL_LAG_MONTHS) -> Month:
    return update_cutoff(update_year).add(-(HORIZON_MONTHS + lag))


def update_windows(update_year: int, *, lag: int = LABEL_LAG_MONTHS) -> dict[str, Any]:
    mature = latest_mature_month(update_year, lag=lag)
    train_start = mature.add(-(TRAIN_MONTHS + CALIBRATION_MONTHS - 1))
    train_end = mature.add(-CALIBRATION_MONTHS)
    cal_start = mature.add(-(CALIBRATION_MONTHS - 1))
    cal_end = mature
    train_months = month_range(train_start, train_end)
    cal_months = month_range(cal_start, cal_end)
    if len(train_months) != TRAIN_MONTHS or len(cal_months) != CALIBRATION_MONTHS:
        raise RuntimeError("window lengths must be 60 and 12")
    overlap = set(train_months) & set(cal_months)
    if overlap:
        raise RuntimeError("training and calibration windows must be disjoint")
    if train_end.add(1) != cal_start:
        raise RuntimeError("calibration must start the month after training ends")
    cutoff = update_cutoff(update_year)
    maturity_gap = month_range(mature.add(1), cutoff)
    if len(maturity_gap) != HORIZON_MONTHS + lag:
        raise RuntimeError("maturity gap must equal H + lag")
    return {
        "update_year": update_year,
        "T": cutoff.iso(),
        "m": mature.iso(),
        "lag_months": lag,
        "horizon_months": HORIZON_MONTHS,
        "train_start": train_start.iso(),
        "train_end": train_end.iso(),
        "cal_start": cal_start.iso(),
        "cal_end": cal_end.iso(),
        "train_months": [month.iso() for month in train_months],
        "cal_months": [month.iso() for month in cal_months],
        "maturity_gap_months": [month.iso() for month in maturity_gap],
        "windows_disjoint": True,
    }


def supervised_available_month(decision_month: str, *, lag: int = LABEL_LAG_MONTHS) -> str:
    """A cohort is usable for supervised fitting only after t+H+lag, even after an early event."""
    return parse_iso_month(decision_month).add(HORIZON_MONTHS + lag).iso()


def followup_end_month(decision_month: str) -> str:
    return parse_iso_month(decision_month).add(HORIZON_MONTHS).iso()


def scoring_months(start: str, end: str) -> list[str]:
    return iso_range(start, end)


def original_2007_history_note() -> dict[str, Any]:
    windows = update_windows(2007)
    return {
        "launch": 2007,
        "train_start": windows["train_start"],
        "required_history_start": "1998-10",
        "observed_index_start": "1999-01",
        "available": False,
        "reason": (
            "January 2007 with a 24-month horizon and 3-month label lag requires "
            "training from October 1998. The annual samples begin in 1999, so that "
            "history is unavailable. A larger later extract cannot recover 1998."
        ),
        "windows": {
            "T": windows["T"],
            "m": windows["m"],
            "train_start": windows["train_start"],
            "train_end": windows["train_end"],
            "cal_start": windows["cal_start"],
            "cal_end": windows["cal_end"],
        },
    }


def maturity_examples() -> dict[str, Any]:
    return {
        "january_2008": update_windows(2008),
        "january_2021": {
            **{k: update_windows(2021)[k] for k in ("update_year", "T", "m", "train_start", "train_end", "cal_start", "cal_end")},
            "latest_mature_cohort": "2018-09",
            "empirical_support": "unverified",
        },
        "december_2023_decision": {
            "decision_month": "2023-12",
            "followup_end": followup_end_month("2023-12"),
            "supervised_available": supervised_available_month("2023-12"),
            "note": (
                "December 2023 decisions require observation through December 2025 "
                "and mature in March 2026 under the assumed 3-month lag. Reserved "
                "outcomes were not inspected."
            ),
        },
        "early_event_does_not_accelerate": {
            "decision_month": "2018-10",
            "example_early_payoff_offset": 2,
            "supervised_available": supervised_available_month("2018-10"),
            "usable_at_january_2021": supervised_available_month("2018-10") <= "2020-12",
        },
    }
