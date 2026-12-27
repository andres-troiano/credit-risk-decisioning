"""Independent M3.1 calendar and access tests. Expected dates are literals."""

from __future__ import annotations

import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from credit_risk.analytical_dataset.m13_access import PrimaryCalibrationRequest, TemporalReader, TrainingRequest
from credit_risk.analytical_dataset.m13_calendar import authorized_update_schedule, launch_month_mapping, launch_scoring_months
from credit_risk.temporal_robustness.m31_access import AccessError, M31Access, control_months, is_control_month, shared_scoring_months
from m31_fixtures import feature, replay_fixture


JANUARY_DATES = tuple(range(2008, 2019))
LAUNCH_LENGTHS = {2008: 60, 2010: 60, 2013: 60, 2016: 33}


def test_replay_calendar_counts_and_control_flags() -> None:
    mapping = launch_month_mapping()
    months = [row["scoring_month"] for row in mapping]
    launches = sorted({int(row["launch"]) for row in mapping})
    years = sorted({int(str(row["scoring_month"])[:4]) for row in mapping})
    assert JANUARY_DATES == tuple(range(2008, 2019))
    assert len(JANUARY_DATES) == 11
    assert launches == [2008, 2010, 2013, 2016]
    assert len({(row["launch"], str(row["scoring_month"])[:4]) for row in mapping}) == 18
    assert len(mapping) == 213
    assert len(set(months)) == 129
    shared = [month for month in set(months) if months.count(month) > 1]
    assert len(shared) == 84
    assert {launch: len(launch_scoring_months(launch)) for launch in LAUNCH_LENGTHS} == LAUNCH_LENGTHS
    assert years[0] == 2008 and max(months) == "2018-09"
    control_slots = 0
    post_control_months: set[str] = set()
    post_control_slots = 0
    for launch, length in LAUNCH_LENGTHS.items():
        controls = control_months(launch)
        assert len(controls) == 12
        assert controls[0] == f"{launch}-01"
        assert all(is_control_month(launch, month) for month in controls)
        rest = launch_scoring_months(launch)[12:]
        assert len(rest) == length - 12
        control_slots += 12
        post_control_slots += len(rest)
        post_control_months.update(rest)
        assert not is_control_month(launch, rest[0])
    assert control_slots == 48
    assert post_control_slots == 165
    assert len(post_control_months) == 117
    assert is_control_month(2010, "2010-01")
    assert not is_control_month(2008, "2010-01")
    assert "2010-01" in launch_scoring_months(2008)
    assert "2010-01" in launch_scoring_months(2010)


JANUARY_WINDOWS = (
    (2008, "2007-12", "2005-09", "1999-10", "2004-09", "2004-10", "2005-09"),
    (2009, "2008-12", "2006-09", "2000-10", "2005-09", "2005-10", "2006-09"),
    (2010, "2009-12", "2007-09", "2001-10", "2006-09", "2006-10", "2007-09"),
    (2011, "2010-12", "2008-09", "2002-10", "2007-09", "2007-10", "2008-09"),
    (2012, "2011-12", "2009-09", "2003-10", "2008-09", "2008-10", "2009-09"),
    (2013, "2012-12", "2010-09", "2004-10", "2009-09", "2009-10", "2010-09"),
    (2014, "2013-12", "2011-09", "2005-10", "2010-09", "2010-10", "2011-09"),
    (2015, "2014-12", "2012-09", "2006-10", "2011-09", "2011-10", "2012-09"),
    (2016, "2015-12", "2013-09", "2007-10", "2012-09", "2012-10", "2013-09"),
    (2017, "2016-12", "2014-09", "2008-10", "2013-09", "2013-10", "2014-09"),
    (2018, "2017-12", "2015-09", "2009-10", "2014-09", "2014-10", "2015-09"),
)


def test_all_january_windows_match_independent_literals() -> None:
    for year, cutoff, mature, train_start, train_end, cal_start, cal_end in JANUARY_WINDOWS:
        schedule = authorized_update_schedule(year)
        assert schedule.T == cutoff
        assert schedule.m == mature
        assert schedule.train_start == train_start
        assert schedule.train_end == train_end
        assert schedule.cal_start == cal_start
        assert schedule.cal_end == cal_end
        assert len(schedule.train_months) == 60
        assert len(schedule.cal_months) == 12
        assert set(schedule.train_months).isdisjoint(schedule.cal_months)


def test_january_2008_and_2018_windows_are_literal() -> None:
    first = authorized_update_schedule(2008)
    last = authorized_update_schedule(2018)
    assert first.T == "2007-12"
    assert first.m == "2005-09"
    assert (first.train_start, first.train_end) == ("1999-10", "2004-09")
    assert (first.cal_start, first.cal_end) == ("2004-10", "2005-09")
    assert last.T == "2017-12"
    assert last.m == "2015-09"
    assert (last.train_start, last.train_end) == ("2009-10", "2014-09")
    assert (last.cal_start, last.cal_end) == ("2014-10", "2015-09")
    assert "2004-09" in first.train_months and "2004-10" not in first.train_months
    assert "2004-10" in first.cal_months and "2005-10" not in first.cal_months
    assert "2014-09" in last.train_months and "2014-10" not in last.train_months
    assert "2015-09" in last.cal_months and "2015-10" not in last.cal_months


def test_access_rejects_altered_requests_early_labels_and_later_decisions() -> None:
    reader = TemporalReader(replay_fixture())
    access = M31Access(reader)
    train = access.training(TrainingRequest(update_year=2008))
    cal = access.primary_calibration(PrimaryCalibrationRequest(update_year=2008))
    assert train.window_start == "1999-10" and train.window_end == "2004-09"
    assert cal.window_start == "2004-10" and cal.window_end == "2005-09"
    assert [key.loan_identifier for key in train.keys] == ["T08S", "T08E"]
    assert [key.loan_identifier for key in cal.keys] == ["C08S", "T08AFTER", "C08E"]
    assert "EARLY08" not in [key.loan_identifier for key in cal.keys]
    assert "PAY08" not in [key.loan_identifier for key in cal.keys]
    last_train = access.training(TrainingRequest(update_year=2018))
    last_cal = access.primary_calibration(PrimaryCalibrationRequest(update_year=2018))
    assert last_train.window_start == "2009-10" and last_train.window_end == "2014-09"
    assert last_cal.window_start == "2014-10" and last_cal.window_end == "2015-09"
    assert "EARLY18" not in [key.loan_identifier for key in last_cal.keys]
    widened = replace(authorized_update_schedule(2008), train_start="1999-09")
    with pytest.raises(AccessError, match="canonical calendar"):
        access.training(TrainingRequest(update_year=2008, schedule=widened))
    with pytest.raises(AccessError, match="cutoff"):
        access.training(TrainingRequest(update_year=2008, cutoff="2008-01"))
    with pytest.raises(AccessError, match="outside the development scoring boundary"):
        access.monthly_scoring(launch=2016, scoring_month="2018-10")
    with pytest.raises(AccessError):
        access.monthly_scoring(launch=2016, scoring_month="2018-11")


def test_scoring_isolation_shared_months_and_invariance() -> None:
    tables = replay_fixture()
    access = M31Access(TemporalReader(tables))
    scored = access.monthly_scoring(launch=2013, scoring_month="2015-01")
    assert tuple(scored.predictors[0]) == (
        "classic_fico",
        "original_ltv",
        "original_dti",
        "original_principal",
        "contractual_rate",
        "original_term",
        "loan_purpose",
        "occupancy_status",
        "borrower_count",
        "entry_age",
    )
    assert scored.exposure[0]["entry_upb"] == "40.00"
    assert "binary_label" not in scored.predictors[0]
    assert "outcome_state" not in scored.predictors[0]
    shared = access.shared_month_agreement("2010-01")
    assert len(shared) == 2
    assert shared[0].keys == shared[1].keys
    assert shared[0].predictors == shared[1].predictors
    assert shared[0].exposure == shared[1].exposure
    assert set(shared_scoring_months()["2010-01"]) == {2008, 2010}

    mutated_outcomes = deepcopy(tables.outcomes or [])
    for row in mutated_outcomes:
        if row["decision_month"] >= "2015-02":
            row["outcome_state"] = "E"
            row["binary_label"] = "1"
    mutated_features = deepcopy(tables.features)
    for row in mutated_features:
        if row["loan_identifier"] == "S2016-01":
            row["classic_fico"] = "610"
    mutated = TemporalReader(
        type(tables)(
            candidates=tables.candidates,
            features=mutated_features,
            outcomes=mutated_outcomes,
            run_id=tables.run_id,
        )
    )
    after = M31Access(mutated)
    before_score = access.monthly_scoring(launch=2013, scoring_month="2015-01")
    after_score = after.monthly_scoring(launch=2013, scoring_month="2015-01")
    assert before_score.keys == after_score.keys
    assert before_score.predictors == after_score.predictors
    before_train = access.training(TrainingRequest(update_year=2015))
    after_train = after.training(TrainingRequest(update_year=2015))
    assert before_train.keys == after_train.keys
    assert before_train.labels == after_train.labels
    target = access.monthly_scoring(launch=2010, scoring_month="2014-06")
    after_target = after.monthly_scoring(launch=2010, scoring_month="2014-06")
    assert target.predictors == after_target.predictors
    assert feature("S2014-06", "2014-06")["classic_fico"] == "720"
