"""Synthetic temporal-access tests. Memberships are declared independently of window helpers."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from credit_risk.feasibility.m02_io import write_csv_gz, write_json
from credit_risk.analytical_dataset.m13_access import (
    AssessmentRequest,
    CalibrationSensitivityRequest,
    MonthlyScoringRequest,
    PrimaryCalibrationRequest,
    TemporalAccess,
    TemporalAccessError,
    TemporalReader,
    TemporalTables,
    TrainingRequest,
)
from credit_risk.analytical_dataset.m13_calendar import authorized_update_schedule, structural_update_schedule
from credit_risk.analytical_dataset.m13_contract import (
    CANDIDATE_TABLE_FIELDS,
    FEATURE_TABLE_FIELDS,
    OUTCOME_TABLE_FIELDS,
    PREDICTOR_FIELDS,
)
from credit_risk.analytical_dataset.m13_run import run_m13_preflight
from credit_risk.core.inventory import sha256_file

INDEX = "m0.1-entry-v2"
RUN = "20261224T180000Z_full"


def _candidate(loan_id: str, month: str, upb: str = "100000.00") -> dict[str, str]:
    return {
        "index_version": INDEX,
        "run_id": RUN,
        "dataset_version": "m1.1-entries-v1.1",
        "loan_identifier": loan_id,
        "decision_month": month,
        "entry_upb": upb,
        "age_at_most_six": "true",
    }


def _feature(loan_id: str, month: str, fico: str = "720") -> dict[str, str]:
    return {
        "index_version": INDEX,
        "run_id": RUN,
        "dataset_version": "m1.1-entries-v1.1",
        "loan_identifier": loan_id,
        "decision_month": month,
        "classic_fico": fico,
        "original_ltv": "80",
        "original_dti": "35",
        "original_principal": "200000",
        "contractual_rate": "4.25",
        "original_term": "360",
        "loan_purpose": "P",
        "occupancy_status": "P",
        "borrower_count": "one",
        "entry_age": "2",
    }


def _add_months(month: str, delta: int) -> str:
    year = int(month[:4])
    mon = int(month[5:7])
    total = year * 12 + (mon - 1) + delta
    year, mon0 = divmod(total, 12)
    return f"{year:04d}-{mon0 + 1:02d}"


def _outcome(
    loan_id: str,
    month: str,
    *,
    state: str = "N",
    collision: str = "false",
    first_event_month: str = "",
    first_event_offset: str = "",
    horizon: str | None = None,
    availability: str | None = None,
    label: str | None = None,
) -> dict[str, str]:
    default_label = {"E": "1", "N": "0", "U": ""}[state]
    row = {name: "" for name in OUTCOME_TABLE_FIELDS}
    row.update(
        {
            "index_version": INDEX,
            "run_id": RUN,
            "dataset_version": "m1.2-outcomes-v1",
            "interface_version": "m1.2-outcome-fn-v1",
            "loan_identifier": loan_id,
            "decision_month": month,
            "horizon_end_month": horizon if horizon is not None else _add_months(month, 24),
            "availability_month": availability if availability is not None else _add_months(month, 27),
            "outcome_state": state,
            "binary_label": default_label if label is None else label,
            "primary_reason": {
                "E": "confirmed_event",
                "N": "complete_event_free_horizon",
                "U": "missing_history",
            }[state],
            "first_event_month": first_event_month,
            "first_event_offset": first_event_offset,
            "early_payoff": "false",
            "onset_uncertain": "false",
            "unresolved_collision": collision,
        }
    )
    for name in OUTCOME_TABLE_FIELDS:
        if name.startswith("flag_") and row[name] == "":
            row[name] = "false"
    return row


def _tables(loans: list[tuple[str, str, str, str]]) -> TemporalTables:
    """Each loan is (id, month, state, upb)."""
    candidates = [_candidate(loan_id, month, upb) for loan_id, month, _state, upb in loans]
    features = [_feature(loan_id, month) for loan_id, month, _state, _upb in loans]
    outcomes = [_outcome(loan_id, month, state=state) for loan_id, month, state, _upb in loans]
    return TemporalTables(candidates=candidates, features=features, outcomes=outcomes, run_id=RUN)


def _ids(batch) -> list[str]:
    return [key.loan_identifier for key in batch.keys]


def _january_2015_fixture() -> TemporalTables:
    return _tables(
        [
            ("TR-START", "2006-10", "N", "11.00"),
            ("TR-END", "2011-09", "E", "12.00"),
            ("TR-BEFORE", "2006-09", "N", "13.00"),
            ("CAL-START", "2011-10", "N", "14.00"),
            ("CAL-END", "2012-09", "E", "15.00"),
            ("CAL-U", "2012-09", "U", "16.00"),
            ("EARLY-OCT", "2012-10", "E", "17.00"),
            ("SCORE-U", "2015-01", "U", "18.00"),
            ("SCORE-N", "2015-01", "N", "19.00"),
            ("FUTURE", "2016-01", "N", "20.00"),
        ]
    )


def test_january_2015_training_and_calibration_membership() -> None:
    reader = TemporalReader(_january_2015_fixture())
    train = reader.training(TrainingRequest(update_year=2015))
    cal = reader.primary_calibration(PrimaryCalibrationRequest(update_year=2015))
    assert train.window_start == "2006-10"
    assert train.window_end == "2011-09"
    assert cal.window_start == "2011-10"
    assert cal.window_end == "2012-09"
    assert _ids(train) == ["TR-START", "TR-END"]
    assert _ids(cal) == ["CAL-START", "CAL-END"]
    assert "CAL-U" not in _ids(cal)
    assert "EARLY-OCT" not in _ids(train) + _ids(cal)
    assert set(_ids(train)).isdisjoint(_ids(cal))
    assert train.labels == (0, 1)
    assert tuple(train.predictors[0]) == PREDICTOR_FIELDS
    assert "loan_identifier" not in train.predictors[0]
    assert train.exposure[0]["entry_upb"] == "11.00"


def test_primary_calibration_keys_are_shared() -> None:
    reader = TemporalReader(_january_2015_fixture())
    first = reader.primary_calibration(PrimaryCalibrationRequest(update_year=2015))
    second = reader.primary_calibration(PrimaryCalibrationRequest(update_year=2015))
    assert _ids(first) == _ids(second) == ["CAL-START", "CAL-END"]


def test_sensitivity_keeps_unresolved_side_information() -> None:
    reader = TemporalReader(_january_2015_fixture())
    batch = reader.calibration_sensitivity(CalibrationSensitivityRequest(update_year=2015))
    assert _ids(batch) == ["CAL-START", "CAL-END", "CAL-U"]
    side = {row["loan_identifier"]: row for row in batch.side}
    assert side["CAL-U"]["outcome_state"] == "U"
    assert side["CAL-U"]["binary_label"] is None
    assert "unresolved_collision" in side["CAL-U"]
    for predictor in batch.predictors:
        assert tuple(predictor) == PREDICTOR_FIELDS
        assert "unresolved_collision" not in predictor
        assert "binary_label" not in predictor
    assert "TR-END" not in _ids(batch)
    assert "EARLY-OCT" not in _ids(batch)


def test_scoring_includes_unresolved_and_ignores_outcomes() -> None:
    tables = _january_2015_fixture()
    reader = TemporalReader(tables)
    scored = reader.monthly_scoring(MonthlyScoringRequest(launch=2013, scoring_month="2015-01"))
    assert _ids(scored) == ["SCORE-N", "SCORE-U"]
    assert scored.exposure[0]["entry_upb"] == "19.00"
    assert scored.exposure[1]["entry_upb"] == "18.00"
    isolated = TemporalReader(
        TemporalTables(
            candidates=tables.candidates,
            features=tables.features,
            outcomes=None,
            run_id=RUN,
        )
    )
    isolated_scored = isolated.monthly_scoring(
        MonthlyScoringRequest(launch=2013, scoring_month="2015-01")
    )
    assert _ids(isolated_scored) == _ids(scored)
    assert isolated_scored.predictors == scored.predictors
    with pytest.raises(TemporalAccessError, match="requires the outcome table"):
        isolated.training(TrainingRequest(update_year=2015))


def test_scoring_month_outcome_mutation_does_not_change_candidates() -> None:
    tables = _january_2015_fixture()
    reader = TemporalReader(tables)
    before = reader.monthly_scoring(MonthlyScoringRequest(launch=2013, scoring_month="2015-01"))
    mutated = deepcopy(tables.outcomes or [])
    for row in mutated:
        if row["decision_month"] == "2015-01":
            row["outcome_state"] = "E"
            row["binary_label"] = "1"
            row["early_payoff"] = "true"
            row["exit_month"] = "2015-03"
            row["unresolved_collision"] = "true"
    after = TemporalReader(
        TemporalTables(
            candidates=tables.candidates,
            features=tables.features,
            outcomes=mutated,
            run_id=RUN,
        )
    ).monthly_scoring(MonthlyScoringRequest(launch=2013, scoring_month="2015-01"))
    assert _ids(before) == _ids(after)
    assert before.predictors == after.predictors
    assert before.exposure == after.exposure


def test_future_label_mutation_leaves_earlier_fitting_rows() -> None:
    tables = _january_2015_fixture()
    before_train = TemporalReader(tables).training(TrainingRequest(update_year=2015))
    before_cal = TemporalReader(tables).primary_calibration(PrimaryCalibrationRequest(update_year=2015))
    mutated_outcomes = deepcopy(tables.outcomes or [])
    for row in mutated_outcomes:
        if row["decision_month"] >= "2012-10":
            row["outcome_state"] = "E"
            row["binary_label"] = "1"
    mutated_outcomes.append(_outcome("APPENDED", "2017-06", state="E"))
    mutated = TemporalTables(
        candidates=tables.candidates + [_candidate("APPENDED", "2017-06", "99.00")],
        features=tables.features + [_feature("APPENDED", "2017-06")],
        outcomes=mutated_outcomes,
        run_id=RUN,
    )
    after_train = TemporalReader(mutated).training(TrainingRequest(update_year=2015))
    after_cal = TemporalReader(mutated).primary_calibration(PrimaryCalibrationRequest(update_year=2015))
    after_score = TemporalReader(mutated).monthly_scoring(
        MonthlyScoringRequest(launch=2013, scoring_month="2015-01")
    )
    before_score = TemporalReader(tables).monthly_scoring(
        MonthlyScoringRequest(launch=2013, scoring_month="2015-01")
    )
    assert _ids(before_train) == _ids(after_train)
    assert before_train.labels == after_train.labels
    assert before_train.predictors == after_train.predictors
    assert _ids(before_cal) == _ids(after_cal)
    assert before_cal.labels == after_cal.labels
    assert _ids(before_score) == _ids(after_score)
    assert before_score.predictors == after_score.predictors


def test_month_24_event_unavailable_until_t_plus_27() -> None:
    tables = _tables(
        [
            ("M24", "2012-10", "E", "21.00"),
            ("MATURE", "2012-09", "E", "22.00"),
        ]
    )
    tables.outcomes[0]["first_event_month"] = "2014-10"
    tables.outcomes[0]["first_event_offset"] = "24"
    tables.outcomes[0]["availability_month"] = "2015-01"
    reader = TemporalReader(tables)
    cal = reader.primary_calibration(PrimaryCalibrationRequest(update_year=2015))
    train = reader.training(TrainingRequest(update_year=2015))
    assert "M24" not in _ids(cal)
    assert "M24" not in _ids(train)
    assert "MATURE" in _ids(cal)
    later = reader.primary_calibration(PrimaryCalibrationRequest(update_year=2016))
    # January 2016 T=2015-12, calibration is 2012-10 through 2013-09.
    assert "M24" in _ids(later)


def test_exact_availability_and_preceding_month() -> None:
    tables = _tables([("EDGE", "2012-09", "N", "23.00")])
    reader = TemporalReader(tables)
    cal = reader.primary_calibration(PrimaryCalibrationRequest(update_year=2015))
    assert _ids(cal) == ["EDGE"]
    tables.outcomes[0]["availability_month"] = "2015-01"
    with pytest.raises(TemporalAccessError, match="availability contradicts"):
        TemporalReader(tables)


def test_null_u_versus_absent_outcome_row() -> None:
    tables = _tables([("U-ONLY", "2012-09", "U", "24.00")])
    reader = TemporalReader(tables)
    cal = reader.primary_calibration(PrimaryCalibrationRequest(update_year=2015))
    assert _ids(cal) == []
    sensitivity = reader.calibration_sensitivity(CalibrationSensitivityRequest(update_year=2015))
    assert _ids(sensitivity) == ["U-ONLY"]
    missing = TemporalTables(
        candidates=tables.candidates,
        features=tables.features,
        outcomes=[],
        run_id=RUN,
    )
    with pytest.raises(TemporalAccessError, match="missing a candidate key"):
        TemporalReader(missing)


def test_cohort_containing_only_u() -> None:
    tables = _tables(
        [
            ("U1", "2011-10", "U", "1.00"),
            ("U2", "2012-09", "U", "2.00"),
        ]
    )
    reader = TemporalReader(tables)
    cal = reader.primary_calibration(PrimaryCalibrationRequest(update_year=2015))
    sensitivity = reader.calibration_sensitivity(CalibrationSensitivityRequest(update_year=2015))
    assert _ids(cal) == []
    assert _ids(sensitivity) == ["U1", "U2"]
    scored = reader.monthly_scoring(MonthlyScoringRequest(launch=2013, scoring_month="2015-01"))
    assert _ids(scored) == []


def test_missing_or_extra_predictors_rejected() -> None:
    tables = _january_2015_fixture()
    broken = deepcopy(tables.features)
    del broken[0]["classic_fico"]
    with pytest.raises(TemporalAccessError, match="missing required fields"):
        TemporalReader(TemporalTables(tables.candidates, broken, tables.outcomes, run_id=RUN))
    extra = deepcopy(tables.features)
    extra[0]["entry_upb"] = "11.00"
    with pytest.raises(TemporalAccessError, match="unexpected fields"):
        TemporalReader(TemporalTables(tables.candidates, extra, tables.outcomes, run_id=RUN))


def test_duplicate_or_mismatched_keys_rejected() -> None:
    tables = _january_2015_fixture()
    dup = tables.candidates + [tables.candidates[0]]
    with pytest.raises(TemporalAccessError, match="duplicate keys"):
        TemporalReader(TemporalTables(dup, tables.features, tables.outcomes, run_id=RUN))
    mismatched_features = deepcopy(tables.features)
    mismatched_features[0]["decision_month"] = "2006-11"
    with pytest.raises(TemporalAccessError, match="decision months do not match"):
        TemporalReader(
            TemporalTables(tables.candidates, mismatched_features, tables.outcomes, run_id=RUN)
        )
    mismatched_outcomes = deepcopy(tables.outcomes or [])
    mismatched_outcomes[0]["decision_month"] = "2006-11"
    with pytest.raises(TemporalAccessError, match="does not match the candidate"):
        TemporalReader(
            TemporalTables(tables.candidates, tables.features, mismatched_outcomes, run_id=RUN)
        )


def test_invalid_dates_and_contradictory_state_label() -> None:
    tables = _january_2015_fixture()
    bad_candidates = deepcopy(tables.candidates)
    bad_features = deepcopy(tables.features)
    bad_candidates[0]["decision_month"] = "2006-13"
    bad_features[0]["decision_month"] = "2006-13"
    with pytest.raises(TemporalAccessError, match="not a valid ISO month"):
        TemporalReader(TemporalTables(bad_candidates, bad_features, tables.outcomes, run_id=RUN))
    bad_label = deepcopy(tables.outcomes or [])
    bad_label[0]["binary_label"] = "1"
    with pytest.raises(TemporalAccessError, match="contradict"):
        TemporalReader(TemporalTables(tables.candidates, tables.features, bad_label, run_id=RUN))
    bad_horizon = deepcopy(tables.outcomes or [])
    bad_horizon[0]["horizon_end_month"] = "2008-01"
    with pytest.raises(TemporalAccessError, match="horizon contradicts"):
        TemporalReader(TemporalTables(tables.candidates, tables.features, bad_horizon, run_id=RUN))


def test_tampered_schedule_and_later_cutoff_rejected() -> None:
    reader = TemporalReader(_january_2015_fixture())
    canonical = authorized_update_schedule(2015)
    widened = replace(canonical, train_start="2006-09", train_months=("2006-09",) + canonical.train_months)
    with pytest.raises(TemporalAccessError, match="does not match the canonical calendar"):
        reader.training(TrainingRequest(update_year=2015, schedule=widened))
    with pytest.raises(TemporalAccessError, match="caller-supplied cutoff"):
        reader.training(TrainingRequest(update_year=2015, cutoff="2020-12"))
    with pytest.raises(TemporalAccessError, match="outside the authorized development calendar"):
        reader.training(TrainingRequest(update_year=2021))


def test_illegal_scoring_requests() -> None:
    reader = TemporalReader(_january_2015_fixture())
    with pytest.raises(TemporalAccessError, match="launch-month pair is not authorized"):
        reader.monthly_scoring(MonthlyScoringRequest(launch=2008, scoring_month="2013-01"))
    with pytest.raises(TemporalAccessError, match="launch-month pair is not authorized"):
        reader.monthly_scoring(MonthlyScoringRequest(launch=2016, scoring_month="2018-10"))
    with pytest.raises(TemporalAccessError, match="not an authorized development launch"):
        reader.monthly_scoring(MonthlyScoringRequest(launch=2019, scoring_month="2019-01"))


def _predictions(keys, *, launch: int, month: str, family: str, strategy: str) -> list[dict]:
    return [
        {
            "loan_identifier": key.loan_identifier,
            "decision_month": key.decision_month,
            "launch": launch,
            "scoring_month": month,
            "family": family,
            "strategy": strategy,
            "predicted_probability": 0.1,
        }
        for key in keys
    ]


def test_assessment_requires_complete_coverage_and_keeps_unresolved() -> None:
    reader = TemporalReader(_january_2015_fixture())
    scored = reader.monthly_scoring(MonthlyScoringRequest(launch=2013, scoring_month="2015-01"))
    preds = _predictions(scored.keys, launch=2013, month="2015-01", family="logistic", strategy="F")
    preds += _predictions(scored.keys, launch=2013, month="2015-01", family="logistic", strategy="C")
    assessed = reader.later_assessment(
        AssessmentRequest(
            launch=2013,
            scoring_month="2015-01",
            family="logistic",
            strategies=("F", "C"),
            assessment_cutoff="2017-04",
            predictions=tuple(preds),
            comparison_scope="paired",
        )
    )
    assert _ids(assessed) == ["SCORE-N", "SCORE-U"]
    outcomes = {row["loan_identifier"]: row for row in assessed.outcomes}
    assert outcomes["SCORE-U"]["outcome_state"] == "U"
    assert outcomes["SCORE-U"]["binary_label"] is None
    assert assessed.exposure[1]["entry_upb"] == "18.00"
    with pytest.raises(TemporalAccessError, match="incomplete"):
        reader.later_assessment(
            AssessmentRequest(
                launch=2013,
                scoring_month="2015-01",
                family="logistic",
                strategies=("F",),
                assessment_cutoff="2017-04",
                predictions=tuple(preds[:1]),
            )
        )
    extra = preds + [
        {
            "loan_identifier": "EXTRA",
            "decision_month": "2015-01",
            "launch": 2013,
            "scoring_month": "2015-01",
            "family": "logistic",
            "strategy": "F",
        }
    ]
    with pytest.raises(TemporalAccessError, match="extra key"):
        reader.later_assessment(
            AssessmentRequest(
                launch=2013,
                scoring_month="2015-01",
                family="logistic",
                strategies=("F", "C"),
                assessment_cutoff="2017-04",
                predictions=tuple(extra),
            )
        )
    dup = preds + [preds[0]]
    with pytest.raises(TemporalAccessError, match="duplicate prediction"):
        reader.later_assessment(
            AssessmentRequest(
                launch=2013,
                scoring_month="2015-01",
                family="logistic",
                strategies=("F", "C"),
                assessment_cutoff="2017-04",
                predictions=tuple(dup),
            )
        )


def test_assessment_rejects_immature_cohort_and_later_cutoff() -> None:
    tables = _tables([("SEP", "2015-01", "N", "30.00")])
    reader = TemporalReader(tables)
    scored = reader.monthly_scoring(MonthlyScoringRequest(launch=2013, scoring_month="2015-01"))
    preds = _predictions(scored.keys, launch=2013, month="2015-01", family="scorecard", strategy="R")
    with pytest.raises(TemporalAccessError, match="immature"):
        reader.later_assessment(
            AssessmentRequest(
                launch=2013,
                scoring_month="2015-01",
                family="scorecard",
                strategies=("R",),
                assessment_cutoff="2017-03",
                predictions=tuple(preds),
            )
        )
    with pytest.raises(TemporalAccessError, match="outer development cutoff"):
        reader.later_assessment(
            AssessmentRequest(
                launch=2013,
                scoring_month="2015-01",
                family="scorecard",
                strategies=("R",),
                assessment_cutoff="2021-01",
                predictions=tuple(preds),
            )
        )


def test_assessment_cutoff_does_not_override_update_cutoff() -> None:
    reader = TemporalReader(_january_2015_fixture())
    train = reader.training(TrainingRequest(update_year=2015, cutoff=None))
    assert "EARLY-OCT" not in _ids(train)
    with pytest.raises(TemporalAccessError, match="caller-supplied cutoff"):
        reader.primary_calibration(PrimaryCalibrationRequest(update_year=2015, cutoff="2020-12"))


def _write_m0_pin(root: Path) -> None:
    from credit_risk.core.schema import ENTRY_INDEX_FIELDS, FOLLOWUP_VIEW_FIELDS, POPULATION_VIEW_FIELDS

    accepted = root / "data/interim/m0/accepted"
    accepted.mkdir(parents=True, exist_ok=True)
    index_row = {name: "" for name in ENTRY_INDEX_FIELDS}
    index_row.update(
        {
            "index_version": INDEX,
            "loan_identifier": "PIN1",
            "entry_month": "2015-01",
            "source_vintage": "2015",
        }
    )
    pop_row = {name: "" for name in POPULATION_VIEW_FIELDS}
    pop_row.update({"index_version": INDEX, "loan_identifier": "PIN1", "entry_month": "2015-01"})
    follow_row = {name: "" for name in FOLLOWUP_VIEW_FIELDS}
    follow_row.update(
        {
            "index_version": INDEX,
            "loan_identifier": "PIN1",
            "entry_month": "2015-01",
            "period": "2015-02",
            "months_since_entry": "1",
        }
    )
    write_csv_gz(accepted / "entry_index.csv.gz", ENTRY_INDEX_FIELDS, [index_row])
    write_csv_gz(accepted / "population_view.csv.gz", POPULATION_VIEW_FIELDS, [pop_row])
    write_csv_gz(accepted / "followup_view.csv.gz", FOLLOWUP_VIEW_FIELDS, [follow_row])
    write_csv_gz(
        accepted / "followup_coverage.csv.gz",
        ("index_version", "loan_identifier", "entry_month", "n_followup_rows"),
        [
            {
                "index_version": INDEX,
                "loan_identifier": "PIN1",
                "entry_month": "2015-01",
                "n_followup_rows": "1",
            }
        ],
    )
    write_json(
        accepted / "run_manifest.json",
        {"run_id": RUN, "label": "full", "index_version": INDEX, "years_read": [2015]},
    )
    write_json(
        root / "data/interim/m0/CURRENT.json",
        {
            "accepted_path": "data/interim/m0/accepted",
            "run_id": RUN,
            "index_version": INDEX,
            "files": {
                name: sha256_file(accepted / name)
                for name in (
                    "entry_index.csv.gz",
                    "population_view.csv.gz",
                    "followup_view.csv.gz",
                    "followup_coverage.csv.gz",
                    "run_manifest.json",
                )
            },
        },
    )
    write_json(
        root / "artifacts/m0_1/access_config.json",
        {
            "pretest_information_cutoff": "2020-12",
            "extraction_allowance_months": 3,
            "horizon_months": 24,
            "latest_allowed_decision": "2018-09",
            "followup_start_offset": 1,
            "followup_end_offset": 24,
        },
    )


def _write_m1_artifacts(root: Path, tables: TemporalTables, *, run_id: str = RUN) -> None:
    interim = root / "data/interim/m1" / run_id
    write_csv_gz(interim / "candidates.csv.gz", CANDIDATE_TABLE_FIELDS, tables.candidates)
    write_csv_gz(interim / "features.csv.gz", FEATURE_TABLE_FIELDS, tables.features)
    write_csv_gz(interim / "outcomes.csv.gz", OUTCOME_TABLE_FIELDS, tables.outcomes or [])
    write_json(
        interim / "run_manifest.json",
        {
            "dataset_version": "m1.1-entries-v1.1",
            "run_id": run_id,
            "index_version": INDEX,
        },
    )
    write_json(
        interim / "outcomes_manifest.json",
        {
            "dataset_version": "m1.2-outcomes-v1",
            "interface_version": "m1.2-outcome-fn-v1",
            "m11_dataset_version": "m1.1-entries-v1.1",
            "run_id": run_id,
            "index_version": INDEX,
            "files": {
                "m11_candidates_sha256": sha256_file(interim / "candidates.csv.gz"),
                "m11_features_sha256": sha256_file(interim / "features.csv.gz"),
            },
        },
    )


def test_stale_artifacts_and_mixed_runs_rejected(tmp_path: Path) -> None:
    _write_m0_pin(tmp_path)
    tables = _tables([("PIN1", "2015-01", "N", "40.00")])
    _write_m1_artifacts(tmp_path, tables)
    access = TemporalAccess(tmp_path, expected_run_id=RUN)
    scored = access.monthly_scoring(MonthlyScoringRequest(launch=2013, scoring_month="2015-01"))
    assert _ids(scored) == ["PIN1"]
    candidate_path = tmp_path / "data/interim/m1" / RUN / "candidates.csv.gz"
    write_csv_gz(
        candidate_path,
        CANDIDATE_TABLE_FIELDS,
        [_candidate("PIN1", "2015-01", "41.00")],
    )
    with pytest.raises(TemporalAccessError, match="candidate identity"):
        TemporalAccess(tmp_path, expected_run_id=RUN)
    _write_m1_artifacts(tmp_path, tables)
    mixed = deepcopy(tables.features)
    mixed[0]["run_id"] = "other_full"
    write_csv_gz(tmp_path / "data/interim/m1" / RUN / "features.csv.gz", FEATURE_TABLE_FIELDS, mixed)
    manifest = tmp_path / "data/interim/m1" / RUN / "outcomes_manifest.json"
    payload = {
        "dataset_version": "m1.2-outcomes-v1",
        "interface_version": "m1.2-outcome-fn-v1",
        "m11_dataset_version": "m1.1-entries-v1.1",
        "run_id": RUN,
        "index_version": INDEX,
        "files": {
            "m11_candidates_sha256": sha256_file(tmp_path / "data/interim/m1" / RUN / "candidates.csv.gz"),
            "m11_features_sha256": sha256_file(tmp_path / "data/interim/m1" / RUN / "features.csv.gz"),
        },
    }
    write_json(manifest, payload)
    with pytest.raises(TemporalAccessError, match="mixed run"):
        TemporalAccess(tmp_path, expected_run_id=RUN)


def test_baseline_copy_path_rejected(tmp_path: Path) -> None:
    _write_m0_pin(tmp_path)
    tables = _tables([("PIN1", "2015-01", "N", "40.00")])
    baseline_id = f"{RUN}_baseline_m11"
    _write_m1_artifacts(tmp_path, tables, run_id=RUN)
    with pytest.raises(TemporalAccessError):
        from credit_risk.analytical_dataset.m13_access import inspect_m1_identity

        inspect_m1_identity(tmp_path, baseline_id)


def test_preflight_pin_mismatch(tmp_path: Path) -> None:
    _write_m0_pin(tmp_path)
    tables = _tables([("PIN1", "2015-01", "N", "40.00")])
    _write_m1_artifacts(tmp_path, tables)
    report = run_m13_preflight(tmp_path, expected_run_id="20261224T190000Z_full")
    assert report["ok"] is False


def test_development_reader_rejects_later_replay_months() -> None:
    tables = _tables([("SEALED", "2018-09", "N", "50.00")])
    reader = TemporalReader(tables)
    scored = reader.monthly_scoring(MonthlyScoringRequest(launch=2016, scoring_month="2018-09"))
    assert _ids(scored) == ["SEALED"]
    with pytest.raises(TemporalAccessError):
        reader.monthly_scoring(MonthlyScoringRequest(launch=2016, scoring_month="2018-10"))
    schedule = structural_update_schedule(2022)
    assert "2018-10" in schedule.cal_months
