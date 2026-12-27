"""M4.1 calendar arithmetic and pre-read gates."""

from __future__ import annotations

import pytest

from credit_risk.analytical_dataset.m13_calendar import followup_end_month, launch_scoring_months
from credit_risk.portfolio_decisioning.m41_calendar import (
    CalendarGateError,
    authorized_launch_months,
    calendar_support,
    maintenance_launch_months,
    reject_decision_month_before_read,
    reject_followup_or_cutoff,
)
from credit_risk.portfolio_decisioning.m41_engine import reject_before_reader
from credit_risk.portfolio_decisioning.m41_seal import MockMonthReader


def test_launch_durations_and_support_counts() -> None:
    support = calendar_support()
    durations = {item["launch"]: item["duration"] for item in support["launches"]}
    assert durations == {2008: 60, 2010: 60, 2013: 60, 2016: 33}
    assert support["n_launch_months"] == 213
    assert support["n_distinct_months"] == 129
    assert support["n_maintenance_launch_months"] == 165
    assert support["n_maintenance_distinct_months"] == 117
    assert support["scoring_end"] == "2018-09"
    assert support["followup_end"] == "2020-09"
    assert support["outer_assessment_cutoff"] == "2020-12"
    assert support["last_followup_end"] == "2020-09"
    assert support["last_availability"] == "2020-12"
    assert support["train_months"] == 60
    assert support["calibration_months"] == 12
    assert support["maturity_offset"] == 27
    assert len(launch_scoring_months(2008)) == 60
    assert len(launch_scoring_months(2016)) == 33
    assert len(authorized_launch_months()) == 213
    assert len(maintenance_launch_months()) == 165


def test_followup_limits_for_boundary_months() -> None:
    reject_followup_or_cutoff("2018-09")
    assert followup_end_month("2018-09") == "2020-09"
    with pytest.raises(CalendarGateError):
        reject_decision_month_before_read("2018-10")
    with pytest.raises(CalendarGateError):
        reject_decision_month_before_read("2020-12")
    with pytest.raises(CalendarGateError):
        reject_followup_or_cutoff("2018-10")


def test_out_of_range_request_never_reaches_reader() -> None:
    reader = MockMonthReader({"2009-03": []})
    with pytest.raises(CalendarGateError):
        reject_before_reader(reader, "2018-10")
    assert reader.calls == []
    with pytest.raises(CalendarGateError):
        reject_before_reader(reader, "2007-12")
    assert reader.calls == []
    with pytest.raises(CalendarGateError):
        reject_before_reader(reader, "2013-01", launch=2008)
    assert reader.calls == []
