"""Independent calendar-date tests. Expected months are literals, not helper output."""

from __future__ import annotations

import pytest

from credit_risk.analytical_dataset.m13_calendar import (
    CalendarError,
    authorized_update_schedule,
    availability_month,
    development_calendar,
    followup_end_month,
    january_2007_history_note,
    launch_month_mapping,
    scoring_months_for_update,
    structural_update_schedule,
)


def test_january_2007_requires_unavailable_october_1998_history() -> None:
    schedule = structural_update_schedule(2007)
    assert schedule.T == "2006-12"
    assert schedule.m == "2004-09"
    assert schedule.train_start == "1998-10"
    assert schedule.train_end == "2003-09"
    assert schedule.cal_start == "2003-10"
    assert schedule.cal_end == "2004-09"
    assert schedule.history_available is False
    note = january_2007_history_note()
    assert note["required_history_start"] == "1998-10"
    with pytest.raises(CalendarError, match="outside the authorized development calendar"):
        authorized_update_schedule(2007)


def test_january_2008_windows() -> None:
    schedule = authorized_update_schedule(2008)
    assert schedule.T == "2007-12"
    assert schedule.m == "2005-09"
    assert schedule.train_start == "1999-10"
    assert schedule.train_end == "2004-09"
    assert schedule.cal_start == "2004-10"
    assert schedule.cal_end == "2005-09"
    assert len(schedule.train_months) == 60
    assert len(schedule.cal_months) == 12
    assert set(schedule.train_months).isdisjoint(schedule.cal_months)
    assert schedule.train_months[0] == "1999-10"
    assert schedule.train_months[-1] == "2004-09"
    assert schedule.cal_months[0] == "2004-10"
    assert schedule.cal_months[-1] == "2005-09"


def test_january_2015_windows_and_adjacent_boundaries() -> None:
    schedule = authorized_update_schedule(2015)
    assert schedule.T == "2014-12"
    assert schedule.m == "2012-09"
    assert schedule.train_start == "2006-10"
    assert schedule.train_end == "2011-09"
    assert schedule.cal_start == "2011-10"
    assert schedule.cal_end == "2012-09"
    assert "2011-09" in schedule.train_months
    assert "2011-10" not in schedule.train_months
    assert "2011-10" in schedule.cal_months
    assert "2012-09" in schedule.cal_months
    assert "2012-10" not in schedule.cal_months
    assert "2012-10" not in schedule.train_months
    assert availability_month("2012-09") == "2014-12"
    assert availability_month("2012-10") == "2015-01"
    assert availability_month("2012-10") > schedule.T


def test_development_calendar_counts_and_2018_clip() -> None:
    calendar = development_calendar()
    assert calendar["n_updates"] == 11
    assert calendar["n_scoring_months"] == 129
    assert calendar["n_launch_month_pairs"] == 213
    assert calendar["scoring_months"][0] == "2008-01"
    assert calendar["scoring_months"][-1] == "2018-09"
    years = [row["update_year"] for row in calendar["updates"]]
    assert years == list(range(2008, 2019))
    last = authorized_update_schedule(2018)
    assert last.T == "2017-12"
    assert last.m == "2015-09"
    assert last.train_start == "2009-10"
    assert last.train_end == "2014-09"
    assert last.cal_start == "2014-10"
    assert last.cal_end == "2015-09"
    assert len(last.train_months) == 60
    assert len(last.cal_months) == 12
    assert last.score_start == "2018-01"
    assert last.score_end_unclipped == "2018-12"
    assert last.score_end_development == "2018-09"
    assert scoring_months_for_update(2018) == (
        "2018-01",
        "2018-02",
        "2018-03",
        "2018-04",
        "2018-05",
        "2018-06",
        "2018-07",
        "2018-08",
        "2018-09",
    )


def test_overlapping_launches_share_scoring_months() -> None:
    mapping = launch_month_mapping()
    jan_2016 = [row for row in mapping if row["scoring_month"] == "2016-01"]
    assert {row["launch"] for row in jan_2016} == {2013, 2016}
    assert {row["update_year"] for row in jan_2016} == {2016}
    jan_2013 = [row for row in mapping if row["scoring_month"] == "2013-01"]
    assert {row["launch"] for row in jan_2013} == {2010, 2013}


def test_synthetic_later_calendar_arithmetic() -> None:
    sep_2018 = structural_update_schedule(2021)
    assert sep_2018.T == "2020-12"
    assert sep_2018.m == "2018-09"
    assert availability_month("2018-09") == "2020-12"
    assert availability_month("2018-10") == "2021-01"
    assert availability_month("2018-10") > "2020-12"
    jan_2022 = structural_update_schedule(2022)
    assert jan_2022.cal_start == "2018-10"
    assert jan_2022.cal_end == "2019-09"
    assert "2018-10" in jan_2022.cal_months
    assert "2018-12" in jan_2022.cal_months
    assert "2018-10" not in jan_2022.train_months
    jan_2023 = structural_update_schedule(2023)
    assert jan_2023.train_start == "2014-10"
    assert jan_2023.train_end == "2019-09"
    assert "2018-10" in jan_2023.train_months
    assert "2018-12" in jan_2023.train_months
    assert followup_end_month("2023-12") == "2025-12"
    assert availability_month("2023-12") == "2026-03"
    with pytest.raises(CalendarError, match="outside the authorized development calendar"):
        authorized_update_schedule(2021)
    with pytest.raises(CalendarError, match="outside the authorized development calendar"):
        authorized_update_schedule(2022)
    with pytest.raises(CalendarError, match="outside the authorized development calendar"):
        authorized_update_schedule(2023)
