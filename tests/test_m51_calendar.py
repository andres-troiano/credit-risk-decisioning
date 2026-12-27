"""Named synthetic M5.1 calendar checks."""

from __future__ import annotations

import pytest

from credit_risk.held_out_evaluation.m51_calendar import (
    RESERVED_MONTHS,
    RUN_IN_MONTHS,
    SCORING_MONTHS,
    assert_plan_table,
    availability_month,
    derived_plan_table,
    evaluation_requests,
    followup_end_month,
    is_mature_at,
    reject_forged_calendar,
    scoring_role,
    update_schedule,
)
from credit_risk.held_out_evaluation.m51_contract import PLAN_TABLE, CalendarError


def test_plan_table_matches_month_arithmetic() -> None:
    assert_plan_table()
    assert derived_plan_table() == PLAN_TABLE
    assert len(SCORING_MONTHS) == 60
    assert len(RUN_IN_MONTHS) == 24
    assert len(RESERVED_MONTHS) == 36
    assert update_schedule(2019).train_start == "2010-10"
    assert update_schedule(2022).cal_start == "2018-10"
    assert "2018-10" in update_schedule(2023).train_months
    assert "2018-10" not in update_schedule(2022).train_months
    assert update_schedule(2023).m == "2020-09"
    assert followup_end_month("2023-12") == "2025-12"
    assert availability_month("2023-12") == "2026-03"


def test_roles_are_distinct_from_maturity() -> None:
    assert scoring_role("2019-01") == "launch_and_run_in"
    assert scoring_role("2020-06") == "run_in"
    assert scoring_role("2021-01") == "reserved_evaluation"
    assert scoring_role("2018-10") == "fitting_history_only"
    assert is_mature_at("2018-10", "2021-12") is True
    assert is_mature_at("2023-12", "2026-02") is False
    assert is_mature_at("2023-12", "2026-03") is True


def test_one_month_error_and_forged_calendar_fail() -> None:
    forged = [dict(row) for row in PLAN_TABLE]
    forged[0]["m"] = "2016-08"
    with pytest.raises(CalendarError):
        reject_forged_calendar(forged)
    with pytest.raises(CalendarError):
        update_schedule(2018)
    with pytest.raises(CalendarError):
        update_schedule(2019, launch=2016)


def test_evaluation_plan_has_108_requests() -> None:
    plan = evaluation_requests()
    assert len(plan) == 108
    assert len(set(plan)) == 108
    assert plan[0] == (2019, "2021-01", "RCS-01")
    assert all(month >= "2021-01" for _, month, _ in plan)
    assert {recipe for _, _, recipe in plan} == {"RCS-01", "WOE-01", "LGB-04"}
