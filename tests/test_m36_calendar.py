"""Delayed calendar adapter checks against frozen M1.3 windows."""

from __future__ import annotations

from credit_risk.analytical_dataset.m13_calendar import authorized_update_schedule, is_mature_at, structural_update_schedule
from credit_risk.analytical_dataset.m13_contract import DEVELOPMENT_LAUNCHES
from credit_risk.temporal_robustness.m36_calendar import (
    delayed_calendar,
    delayed_update_schedule,
    is_delayed_mature_at,
    launch_period_months,
    primary_visible_but_delayed_forbidden,
)
from credit_risk.temporal_robustness.m36_contract import DECLARED_LAUNCHES, PRIMARY_ALIASES


def test_delayed_windows_equal_canonical_m13_for_prior_year() -> None:
    for item in DEVELOPMENT_LAUNCHES:
        launch = int(item["launch"])
        for year in item["updates"]:
            schedule = delayed_update_schedule(launch=launch, scheduled_year=int(year))
            if int(year) == launch:
                primary = authorized_update_schedule(launch)
                assert schedule.train_months == primary.train_months
                assert schedule.cal_months == primary.cal_months
                continue
            prior = authorized_update_schedule(int(year) - 1)
            assert schedule.window_year == int(year) - 1
            assert schedule.train_start == prior.train_start
            assert schedule.train_end == prior.train_end
            assert schedule.cal_start == prior.cal_start
            assert schedule.cal_end == prior.cal_end
            assert schedule.m == prior.m
            assert schedule.T != prior.T
            current_primary = authorized_update_schedule(int(year))
            assert schedule.m < current_primary.m


def test_january_2011_literal_boundary() -> None:
    schedule = delayed_update_schedule(launch=2008, scheduled_year=2011)
    assert schedule.train_start == "2001-10"
    assert schedule.train_end == "2006-09"
    assert schedule.cal_start == "2006-10"
    assert schedule.cal_end == "2007-09"
    assert schedule.m == "2007-09"
    assert schedule.T == "2010-12"
    primary = authorized_update_schedule(2011)
    assert primary.cal_start == "2007-10"
    assert "2007-10" in primary.cal_months
    assert "2007-10" not in schedule.cal_months
    assert primary_visible_but_delayed_forbidden("2007-10", 2011)
    assert is_mature_at("2007-10", "2010-12")
    assert not is_delayed_mature_at("2007-10", "2010-12")


def test_january_2018_and_first_delayed_update() -> None:
    schedule = delayed_update_schedule(launch=2016, scheduled_year=2018)
    assert schedule.m == "2014-09"
    first = delayed_update_schedule(launch=2008, scheduled_year=2009)
    launch = delayed_update_schedule(launch=2008, scheduled_year=2008)
    assert first.train_months == launch.train_months
    assert first.cal_months == launch.cal_months
    assert first.window_year == 2008
    assert first.first_post_launch is True


def test_evaluation_maturity_is_not_censored_by_delayed_lag() -> None:
    assert is_mature_at("2018-09", "2020-12")
    assert not is_delayed_mature_at("2018-09", "2020-12")
    calendar = delayed_calendar()
    assert calendar["delayed_lag_months"] == 15
    periods = launch_period_months(2008)
    assert periods["control"][0] == "2008-01"
    assert periods["months_13_24"][0] == "2009-01"
    assert periods["months_25_onward"][0] == "2010-01"
    assert DECLARED_LAUNCHES == (2008, 2010, 2013, 2016)
    assert PRIMARY_ALIASES == ("RCS-01", "WOE-01", "LGB-04")
    assert structural_update_schedule(2011).m == "2008-09"
