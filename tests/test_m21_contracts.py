"""Synthetic M2.1 contract tests. No private reports, archives or real tables."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from credit_risk.analytical_dataset.m13_access import (
    AssessmentRequest,
    KeyRow,
    MonthlyScoringRequest,
    TemporalAccess,
    TemporalAccessError,
    TemporalReader,
    TemporalTables,
)
from credit_risk.analytical_dataset.m13_calendar import authorized_update_schedule
from credit_risk.analytical_dataset.m13_contract import OUTCOME_TABLE_FIELDS, PREDICTOR_FIELDS
from credit_risk.analytical_dataset.m14_dates import (
    independent_development_scoring_months,
    independent_launch_month_pairs,
    independent_shared_months,
    independent_update_windows,
)
from credit_risk.predictive_benchmark.m21_access import BenchmarkAccess, BenchmarkAccessError, fitting_target
from credit_risk.predictive_benchmark.m21_contract import (
    CONTRACT_VERSION,
    FAMILIES,
    HISTORICAL_RUN_ID,
    N_LAUNCH_MONTH_MEMBERSHIPS,
    N_SHARED_MONTHS,
    N_UNIQUE_SCORING_MONTHS,
    PREDICTOR_FIELDS as M21_PREDICTOR_FIELDS,
    REQUIRED_INDEX_VERSION,
    RESERVED_STRATEGIES,
)
from credit_risk.predictive_benchmark.m21_estimator import (
    EstimatorContractError,
    emit_margins,
    validate_estimator_matrix,
    validate_predictor_row,
)
from credit_risk.predictive_benchmark.m21_identity import (
    CandidateIdentity,
    DataLineage,
    IdentityError,
    UpdateFitRef,
    VersionedSettings,
    expected_historical_lineage,
    make_artifact_ref,
    validate_family_specification,
    validate_mapping_request,
)
from credit_risk.predictive_benchmark.m21_predictions import (
    FailureRecord,
    MappedPrediction,
    PredictionError,
    PredictionStore,
    attach_mapping,
    records_from_margins,
    validate_complete_coverage,
)
from credit_risk.predictive_benchmark.m21_schedule import (
    ScheduleError,
    annual_scoring_requests,
    choose_source_launch,
    development_updates,
    launch_month_memberships,
    shared_scoring_months,
    unique_scoring_months,
    valid_source_launches,
)
from test_m13_access import (
    INDEX,
    RUN,
    _candidate,
    _feature,
    _ids,
    _outcome,
    _predictions,
    _tables,
    _write_m0_pin,
    _write_m1_artifacts,
)


class SyntheticFittedBase:
    """Deterministic synthetic margin. Not a fitted model."""

    def predict_margins(self, keys, predictors):
        del keys
        margins = []
        for row in predictors:
            token = "|".join(row[name] for name in PREDICTOR_FIELDS)
            margins.append((sum(ord(ch) for ch in token) % 997) / 100.0 - 4.5)
        return margins


def _lineage(run_id: str = RUN) -> DataLineage:
    return DataLineage(run_id=run_id, index_version=INDEX)


def _settings() -> VersionedSettings:
    return VersionedSettings.from_mapping("m2.1-synthetic-settings-v1", {"recipe": "interface-only"})


def _candidate_id(
    family: str = "logistic",
    specification: str = "spline",
    *,
    seed: int = 7,
    run_id: str = RUN,
) -> CandidateIdentity:
    return CandidateIdentity(
        family=family,
        specification=specification,
        settings=_settings(),
        seed=seed,
        lineage=_lineage(run_id),
    )


def _fit(
    candidate: CandidateIdentity,
    update_year: int,
    *,
    mapping_variant: str = "raw",
    scenario: str = "resolved_only",
    mapping_token: str | None = None,
) -> UpdateFitRef:
    mapping = None
    if mapping_variant != "raw":
        mapping = make_artifact_ref(
            "mapping",
            candidate.candidate_id,
            update_year,
            mapping_variant,
            scenario,
            mapping_token or "synthetic-map",
        )
    return UpdateFitRef(
        lineage=candidate.lineage,
        candidate=candidate,
        update_year=update_year,
        preprocessing=make_artifact_ref("preprocessing", candidate.candidate_id, update_year),
        base=make_artifact_ref("base", candidate.candidate_id, update_year),
        mapping_variant=mapping_variant,
        calibration_scenario=scenario,
        mapping=mapping,
    )


def _boundary_tables() -> TemporalTables:
    loans = [
        ("T08S", "1999-10", "N", "11.00"),
        ("T08E", "2004-09", "E", "12.00"),
        ("C08S", "2004-10", "N", "13.00"),
        ("C08E", "2005-09", "E", "14.00"),
        ("S08", "2008-01", "N", "15.00"),
        ("TR-START", "2006-10", "N", "21.00"),
        ("TR-END", "2011-09", "E", "22.00"),
        ("CAL-START", "2011-10", "N", "23.00"),
        ("CAL-END", "2012-09", "E", "24.00"),
        ("CAL-U", "2012-09", "U", "25.00"),
        ("EARLY-OCT", "2012-10", "E", "26.00"),
        ("SCORE-U", "2015-01", "U", "27.00"),
        ("SCORE-N", "2015-01", "N", "28.00"),
        ("SCORE-ZERO", "2015-01", "N", "29.00"),
        ("T18S", "2009-10", "N", "31.00"),
        ("T18E", "2014-09", "E", "32.00"),
        ("C18S", "2014-10", "N", "33.00"),
        ("C18E", "2015-09", "E", "34.00"),
        ("S18JAN", "2018-01", "N", "35.00"),
        ("S18SEP", "2018-09", "U", "36.00"),
        ("SHARE-A", "2016-01", "N", "37.00"),
        ("SHARE-B", "2016-01", "U", "38.00"),
    ]
    tables = _tables(loans)
    for feature in tables.features:
        if feature["loan_identifier"] == "SCORE-ZERO":
            feature["original_dti"] = "0"
            feature["entry_age"] = "0"
            feature["classic_fico"] = "720"
        if feature["loan_identifier"] == "SCORE-N":
            feature["original_dti"] = ""
    for candidate in tables.candidates:
        if candidate["loan_identifier"] == "SCORE-ZERO":
            candidate["age_at_most_six"] = "true"
        if candidate["loan_identifier"] == "SCORE-N":
            candidate["age_at_most_six"] = "false"
    tables.outcomes[next(i for i, row in enumerate(tables.outcomes) if row["loan_identifier"] == "EARLY-OCT")][
        "first_event_month"
    ] = "2013-01"
    tables.outcomes[next(i for i, row in enumerate(tables.outcomes) if row["loan_identifier"] == "EARLY-OCT")][
        "first_event_offset"
    ] = "3"
    return tables


def _score_and_stage(
    access: BenchmarkAccess,
    store: PredictionStore,
    candidate: CandidateIdentity,
    month: str,
    *,
    mapping_variant: str = "primary_logistic",
    scenario: str = "resolved_only",
    probability: float = 0.2,
) -> tuple:
    scored = access.monthly_scoring(month)
    raw_fit = _fit(candidate, scored.update_year, mapping_variant="raw")
    margins = emit_margins(
        SyntheticFittedBase(),
        scored.keys,
        scored.predictors,
        expected_keys=scored.keys,
    )
    raw_records = records_from_margins(raw_fit, scored.keys, margins)
    if mapping_variant == "raw":
        fit = raw_fit
        staged = store.stage(
            raw_records,
            scored.keys,
            lineage=access.lineage,
            candidate=candidate,
            update_year=scored.update_year,
            scoring_month=month,
            mapping_variant="raw",
            calibration_scenario="resolved_only",
            source_launch=scored.source_launch,
            fit=fit,
        )
        return scored, fit, staged
    fit = _fit(candidate, scored.update_year, mapping_variant=mapping_variant, scenario=scenario)
    mapped = tuple(
        attach_mapping(
            record,
            mapping_variant=mapping_variant,
            calibration_scenario=scenario,
            mapping_ref=fit.mapping.token,
            predicted_probability=probability,
        )
        for record in raw_records
    )
    staged = store.stage(
        mapped,
        scored.keys,
        lineage=access.lineage,
        candidate=candidate,
        update_year=scored.update_year,
        scoring_month=month,
        mapping_variant=mapping_variant,
        calibration_scenario=scenario,
        source_launch=scored.source_launch,
        fit=fit,
    )
    return scored, fit, staged


def test_contract_expectations_and_family_identifiers() -> None:
    assert CONTRACT_VERSION == "m2.1-predictive-contracts-v1"
    assert FAMILIES == ("logistic", "scorecard", "lightgbm")
    assert RESERVED_STRATEGIES == ("F", "C", "R")
    assert REQUIRED_INDEX_VERSION == "m0.1-entry-v2"
    assert HISTORICAL_RUN_ID == "20261224T165250Z_full"
    lineage = expected_historical_lineage()
    assert lineage.run_id == HISTORICAL_RUN_ID
    assert lineage.index_version == REQUIRED_INDEX_VERSION
    assert M21_PREDICTOR_FIELDS == PREDICTOR_FIELDS
    spline = _candidate_id("logistic", "spline")
    linear = _candidate_id("logistic", "linear")
    assert spline.candidate_id != linear.candidate_id
    validate_family_specification("scorecard", "scorecard")
    validate_family_specification("lightgbm", "lightgbm")
    with pytest.raises(IdentityError, match="specification is not valid"):
        validate_family_specification("scorecard", "linear")
    with pytest.raises(IdentityError, match="reserved for M3"):
        validate_family_specification("F", "spline")
    with pytest.raises(IdentityError, match="diagnostic mapping"):
        validate_mapping_request("intercept_only", "unresolved_as_positive")
    with pytest.raises(IdentityError, match="resolved-only labels"):
        validate_mapping_request("raw", "collisions_as_positive")
    with pytest.raises(IdentityError, match="calibration scenario is not declared"):
        validate_mapping_request("primary_logistic", "not_a_scenario")


def test_launch_month_counts_and_deterministic_shared_source() -> None:
    memberships = launch_month_memberships()
    unique_months = unique_scoring_months()
    shared = shared_scoring_months()
    requests = annual_scoring_requests()
    independent_pairs = independent_launch_month_pairs()
    independent_months = independent_development_scoring_months()
    independent_shared = independent_shared_months()
    assert development_updates() == tuple(range(2008, 2019))
    assert len(memberships) == N_LAUNCH_MONTH_MEMBERSHIPS == 213
    assert len(independent_pairs) == 213
    assert len(shared) == N_SHARED_MONTHS == 84
    assert shared == tuple(independent_shared)
    assert len(unique_months) == N_UNIQUE_SCORING_MONTHS == 129
    assert list(unique_months) == independent_months
    assert len(requests) == 129
    assert len({row["scoring_month"] for row in requests}) == 129
    jan_2016 = valid_source_launches("2016-01")
    assert jan_2016 == (2013, 2016)
    assert choose_source_launch("2016-01") == 2013
    assert choose_source_launch("2016-01", (2016, 2013)) == 2013
    assert choose_source_launch("2016-01", (2013, 2016)) == 2013
    sources = [row["source_launch"] for row in requests]
    assert all(isinstance(launch, int) for launch in sources)
    assert {row["scoring_month"] for row in requests} == set(unique_months)


def test_update_windows_and_rejected_boundaries() -> None:
    access = BenchmarkAccess(TemporalReader(_boundary_tables()))
    for year, train_start, train_end, cal_start, cal_end, score_end in (
        (2008, "1999-10", "2004-09", "2004-10", "2005-09", "2008-12"),
        (2015, "2006-10", "2011-09", "2011-10", "2012-09", "2015-12"),
        (2018, "2009-10", "2014-09", "2014-10", "2015-09", "2018-09"),
    ):
        independent = independent_update_windows(year)
        train = access.training(year)
        cal = access.primary_calibration(year)
        assert independent["train_start"] == train_start
        assert independent["train_end"] == train_end
        assert independent["cal_start"] == cal_start
        assert independent["cal_end"] == cal_end
        assert train.window_start == train_start
        assert train.window_end == train_end
        assert cal.window_start == cal_start
        assert cal.window_end == cal_end
        assert set(_ids(train)).isdisjoint(_ids(cal))
        months = [row["scoring_month"] for row in annual_scoring_requests() if row["update_year"] == year]
        assert months[-1] == score_end
    train_2018 = access.training(2018)
    assert "T18S" in _ids(train_2018)
    assert "T18E" in _ids(train_2018)
    scored_2018 = [access.monthly_scoring(month) for month in (
        "2018-01",
        "2018-02",
        "2018-03",
        "2018-04",
        "2018-05",
        "2018-06",
        "2018-07",
        "2018-08",
        "2018-09",
    )]
    assert [batch.scoring_month for batch in scored_2018][-1] == "2018-09"
    assert "S18SEP" in _ids(scored_2018[-1])
    with pytest.raises(BenchmarkAccessError, match="outside the authorized development calendar"):
        access.training(2007)
    with pytest.raises(BenchmarkAccessError, match="outside the development boundary"):
        access.monthly_scoring("2018-10")
    with pytest.raises(BenchmarkAccessError, match="outside the development boundary"):
        access.monthly_scoring("2019-01")
    canonical = authorized_update_schedule(2015)
    widened = replace(canonical, train_start="2006-09", train_months=("2006-09",) + canonical.train_months)
    with pytest.raises(BenchmarkAccessError, match="does not match the canonical calendar"):
        access.training(2015, schedule=widened)
    with pytest.raises(BenchmarkAccessError, match="caller-supplied cutoff"):
        access.training(2015, cutoff="2020-12")
    train_2015 = access.training(2015)
    cal_2015 = access.primary_calibration(2015)
    assert "EARLY-OCT" not in _ids(train_2015) + _ids(cal_2015)
    assert set(_ids(train_2015)).isdisjoint(_ids(cal_2015))


def test_assessment_maturity_and_protected_months() -> None:
    access = BenchmarkAccess(TemporalReader(_boundary_tables()))
    store = PredictionStore()
    candidate = _candidate_id()
    scored, fit, _staged = _score_and_stage(access, store, candidate, "2018-09")
    assert scored.source_launch == 2016
    with pytest.raises(BenchmarkAccessError, match="immature"):
        access.later_assessment(
            store,
            candidate=candidate,
            scoring_month="2018-09",
            mapping_variant="primary_logistic",
            calibration_scenario="resolved_only",
            assessment_cutoff="2020-11",
            fit=fit,
        )
    assessed = access.later_assessment(
        store,
        candidate=candidate,
        scoring_month="2018-09",
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
        assessment_cutoff="2020-12",
        fit=fit,
    )
    assert _ids(assessed) == ["S18SEP"]
    assert assessed.outcomes[0]["binary_label"] is None
    with pytest.raises(BenchmarkAccessError, match="outside the development boundary"):
        access.monthly_scoring("2018-10")
    train = access.training(2015, cutoff=None)
    assert "EARLY-OCT" not in _ids(train)
    with pytest.raises(BenchmarkAccessError, match="caller-supplied cutoff"):
        access.primary_calibration(2015, cutoff="2020-12")


def test_future_mutation_reorder_and_unrelated_score_do_not_change_frozen_row() -> None:
    tables = _boundary_tables()
    access = BenchmarkAccess(TemporalReader(tables))
    train_before = access.training(2015)
    cal_before = access.primary_calibration(2015)
    score_before = access.monthly_scoring("2015-01")
    margins_before = emit_margins(SyntheticFittedBase(), score_before.keys, score_before.predictors)
    mutated_outcomes = deepcopy(tables.outcomes or [])
    for row in mutated_outcomes:
        if row["decision_month"] >= "2012-10":
            row["outcome_state"] = "E"
            row["binary_label"] = "1"
    mutated_features = deepcopy(tables.features)
    mutated_candidates = deepcopy(tables.candidates)
    for feature in mutated_features:
        if feature["loan_identifier"] == "SCORE-U":
            feature["classic_fico"] = "640"
    mutated_features = list(reversed(mutated_features))
    mutated_candidates = list(reversed(mutated_candidates))
    mutated_outcomes = list(reversed(mutated_outcomes))
    after = BenchmarkAccess(
        TemporalReader(
            TemporalTables(
                candidates=mutated_candidates,
                features=mutated_features,
                outcomes=mutated_outcomes,
                run_id=RUN,
            )
        )
    )
    train_after = after.training(2015)
    cal_after = after.primary_calibration(2015)
    score_after = after.monthly_scoring("2015-01")
    margins_after = emit_margins(SyntheticFittedBase(), score_after.keys, score_after.predictors)
    assert _ids(train_before) == _ids(train_after)
    assert train_before.labels == train_after.labels
    assert train_before.predictors == train_after.predictors
    assert _ids(cal_before) == _ids(cal_after)
    assert cal_before.predictors == cal_after.predictors
    assert set(_ids(score_before)) == set(_ids(score_after)) == {"SCORE-N", "SCORE-U", "SCORE-ZERO"}
    before_map = {
        key.loan_identifier: (predictor, margin)
        for key, predictor, margin in zip(
            score_before.keys, score_before.predictors, margins_before, strict=True
        )
    }
    after_map = {
        key.loan_identifier: (predictor, margin)
        for key, predictor, margin in zip(
            score_after.keys, score_after.predictors, margins_after, strict=True
        )
    }
    assert before_map["SCORE-N"] == after_map["SCORE-N"]
    assert before_map["SCORE-ZERO"] == after_map["SCORE-ZERO"]
    assert before_map["SCORE-U"] != after_map["SCORE-U"]
    zero = next(row for key, row in zip(score_before.keys, score_before.predictors, strict=True) if key.loan_identifier == "SCORE-ZERO")
    missing = next(row for key, row in zip(score_before.keys, score_before.predictors, strict=True) if key.loan_identifier == "SCORE-N")
    assert zero["original_dti"] == "0"
    assert zero["entry_age"] == "0"
    assert missing["original_dti"] == ""
    assert "age_at_most_six" not in zero
    flagged = deepcopy(tables.candidates)
    for candidate in flagged:
        candidate["age_at_most_six"] = "false" if candidate["age_at_most_six"] == "true" else "true"
    flagged_score = BenchmarkAccess(
        TemporalReader(
            TemporalTables(flagged, tables.features, tables.outcomes, run_id=RUN)
        )
    ).monthly_scoring("2015-01")
    assert flagged_score.predictors == score_before.predictors
    store = PredictionStore()
    candidate = _candidate_id()
    _scored, fit, _staged = _score_and_stage(access, store, candidate, "2015-01")
    assessed = access.later_assessment(
        store,
        candidate=candidate,
        scoring_month="2015-01",
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
        assessment_cutoff="2017-04",
        fit=fit,
    )
    outcomes = {row["loan_identifier"]: row for row in assessed.outcomes}
    assert set(outcomes) == {"SCORE-N", "SCORE-U", "SCORE-ZERO"}
    assert outcomes["SCORE-U"]["outcome_state"] == "U"
    assert outcomes["SCORE-U"]["binary_label"] is None
    assert "binary_label" not in assessed.predictions[0]
    sensitivity = access.calibration_sensitivity(2015)
    for predictor in sensitivity.predictors:
        assert "unresolved_collision" not in predictor
        assert "binary_label" not in predictor
        assert "age_at_most_six" not in predictor


def test_estimator_rejects_unexpected_fields_and_swapped_keys() -> None:
    access = BenchmarkAccess(TemporalReader(_boundary_tables()))
    scored = access.monthly_scoring("2015-01")
    validate_estimator_matrix(scored.keys, scored.predictors, exposure=scored.exposure)
    broken = dict(scored.predictors[0])
    broken["entry_upb"] = "28.00"
    with pytest.raises(EstimatorContractError, match="unexpected predictor"):
        validate_predictor_row(broken)
    leaked = dict(scored.predictors[0])
    leaked["age_at_most_six"] = "true"
    with pytest.raises(EstimatorContractError, match="unexpected predictor"):
        validate_predictor_row(leaked)
    swapped_keys = tuple(reversed(scored.keys))
    with pytest.raises(EstimatorContractError, match="do not match the scoring batch"):
        emit_margins(
            SyntheticFittedBase(),
            swapped_keys,
            scored.predictors,
            expected_keys=scored.keys,
        )
    swapped_predictors = tuple(reversed(scored.predictors))
    margins = emit_margins(SyntheticFittedBase(), scored.keys, swapped_predictors)
    aligned = emit_margins(SyntheticFittedBase(), scored.keys, scored.predictors)
    assert margins != aligned


def test_prediction_identity_coverage_and_failure_isolation() -> None:
    access = BenchmarkAccess(TemporalReader(_boundary_tables()))
    store = PredictionStore()
    spline = _candidate_id("logistic", "spline")
    linear = _candidate_id("logistic", "linear")
    scored_s, fit_s, staged_s = _score_and_stage(access, store, spline, "2015-01")
    scored_l, fit_l, staged_l = _score_and_stage(access, store, linear, "2015-01")
    assert scored_s.keys == scored_l.keys
    assert {row.key.candidate.specification for row in staged_s} == {"spline"}
    assert {row.key.candidate.specification for row in staged_l} == {"linear"}
    assessed_s = access.later_assessment(
        store,
        candidate=spline,
        scoring_month="2015-01",
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
        assessment_cutoff="2017-04",
        fit=fit_s,
    )
    assessed_l = access.later_assessment(
        store,
        candidate=linear,
        scoring_month="2015-01",
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
        assessment_cutoff="2017-04",
        fit=fit_l,
    )
    assert assessed_s.specification == "spline"
    assert assessed_l.specification == "linear"
    store.record_failure(
        FailureRecord(
            lineage=access.lineage,
            candidate=spline,
            update_year=2015,
            mapping_variant="intercept_only",
            calibration_scenario="resolved_only",
            stage="diagnostic_mapping",
            reason="synthetic diagnostic failure",
        )
    )
    still_primary = access.later_assessment(
        store,
        candidate=spline,
        scoring_month="2015-01",
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
        assessment_cutoff="2017-04",
        fit=fit_s,
    )
    assert still_primary.predictions == assessed_s.predictions
    assert len(store.failures()) == 1
    with pytest.raises(BenchmarkAccessError, match="staged complete predictions"):
        access.later_assessment(
            store,
            candidate=spline,
            scoring_month="2015-01",
            mapping_variant="intercept_only",
            calibration_scenario="resolved_only",
            assessment_cutoff="2017-04",
            fit=_fit(spline, 2015, mapping_variant="intercept_only"),
        )
    stale = _fit(spline, 2015, mapping_variant="primary_logistic")
    stale = replace(stale, base=make_artifact_ref("base", "other-base"))
    with pytest.raises((BenchmarkAccessError, PredictionError)):
        access.later_assessment(
            store,
            candidate=spline,
            scoring_month="2015-01",
            mapping_variant="primary_logistic",
            calibration_scenario="resolved_only",
            assessment_cutoff="2017-04",
            fit=stale,
        )
    other_run = BenchmarkAccess(
        TemporalReader(
            TemporalTables(
                candidates=_boundary_tables().candidates,
                features=_boundary_tables().features,
                outcomes=_boundary_tables().outcomes,
                run_id="20261224T190000Z_full",
            )
        )
    )
    with pytest.raises(BenchmarkAccessError, match="lineage does not match"):
        other_run.later_assessment(
            store,
            candidate=spline,
            scoring_month="2015-01",
            mapping_variant="primary_logistic",
            calibration_scenario="resolved_only",
            assessment_cutoff="2017-04",
            fit=fit_s,
        )
    with pytest.raises(BenchmarkAccessError, match="candidate does not match|staged complete"):
        access.later_assessment(
            store,
            candidate=linear,
            scoring_month="2015-01",
            mapping_variant="primary_logistic",
            calibration_scenario="resolved_only",
            assessment_cutoff="2017-04",
            fit=fit_s,
        )
    partial = staged_s[:1]
    with pytest.raises(PredictionError, match="incomplete"):
        store.stage(
            partial,
            scored_s.keys,
            lineage=access.lineage,
            candidate=spline,
            update_year=2015,
            scoring_month="2015-01",
            mapping_variant="primary_logistic",
            calibration_scenario="resolved_only",
            source_launch=scored_s.source_launch,
            fit=fit_s,
        )
    extra = staged_s + (
        MappedPrediction(
            key=replace(staged_s[0].key, loan_identifier="EXTRA"),
            raw_margin=staged_s[0].raw_margin,
            predicted_probability=0.2,
        ),
    )
    with pytest.raises(PredictionError, match="extra key"):
        store.stage(
            extra,
            scored_s.keys,
            lineage=access.lineage,
            candidate=spline,
            update_year=2015,
            scoring_month="2015-01",
            mapping_variant="primary_logistic",
            calibration_scenario="resolved_only",
            source_launch=scored_s.source_launch,
            fit=fit_s,
        )
    dup = staged_s + (staged_s[0],)
    with pytest.raises(PredictionError, match="duplicate"):
        store.stage(
            dup,
            scored_s.keys,
            lineage=access.lineage,
            candidate=spline,
            update_year=2015,
            scoring_month="2015-01",
            mapping_variant="primary_logistic",
            calibration_scenario="resolved_only",
            source_launch=scored_s.source_launch,
            fit=fit_s,
        )
    nonfinite = MappedPrediction(
        key=staged_s[0].key,
        raw_margin=staged_s[0].raw_margin,
        predicted_probability=0.2,
    )
    object.__setattr__(nonfinite, "raw_margin", math.nan)
    with pytest.raises(PredictionError, match="not finite"):
        store.stage(
            (nonfinite,) + staged_s[1:],
            scored_s.keys,
            lineage=access.lineage,
            candidate=spline,
            update_year=2015,
            scoring_month="2015-01",
            mapping_variant="primary_logistic",
            calibration_scenario="resolved_only",
            source_launch=scored_s.source_launch,
            fit=fit_s,
        )
    wrong_month = tuple(
        MappedPrediction(
            key=replace(row.key, decision_month="2015-02"),
            raw_margin=row.raw_margin,
            predicted_probability=row.predicted_probability,
        )
        for row in staged_s
    )
    with pytest.raises(PredictionError):
        store.stage(
            wrong_month,
            scored_s.keys,
            lineage=access.lineage,
            candidate=spline,
            update_year=2015,
            scoring_month="2015-01",
            mapping_variant="primary_logistic",
            calibration_scenario="resolved_only",
            source_launch=scored_s.source_launch,
            fit=fit_s,
        )


def test_mapping_attachment_preserves_raw_margin_and_repeatability() -> None:
    access = BenchmarkAccess(TemporalReader(_boundary_tables()))
    candidate = _candidate_id()
    first_store = PredictionStore()
    second_store = PredictionStore()
    scored, fit, staged = _score_and_stage(access, first_store, candidate, "2015-01")
    _scored_b, _fit_b, staged_b = _score_and_stage(access, second_store, candidate, "2015-01")
    raw_fit = _fit(candidate, 2015, mapping_variant="raw")
    raw_records = records_from_margins(
        raw_fit,
        scored.keys,
        emit_margins(SyntheticFittedBase(), scored.keys, scored.predictors),
    )
    mapped = attach_mapping(
        raw_records[0],
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
        mapping_ref=fit.mapping.token,
        predicted_probability=0.2,
    )
    assert mapped.raw_margin == raw_records[0].raw_margin
    assert mapped.key.mapping_variant == "primary_logistic"
    assert [row.raw_margin for row in staged] == [row.raw_margin for row in staged_b]
    assert [row.key.as_tuple() for row in staged] == [row.key.as_tuple() for row in staged_b]
    first = access.later_assessment(
        first_store,
        candidate=candidate,
        scoring_month="2015-01",
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
        assessment_cutoff="2017-04",
        fit=fit,
    )
    second = access.later_assessment(
        second_store,
        candidate=candidate,
        scoring_month="2015-01",
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
        assessment_cutoff="2017-04",
        fit=fit,
    )
    assert first.predictions == second.predictions
    assert first.outcomes == second.outcomes
    assert fitting_target(access.training(2015)) == access.training(2015).labels


def test_shared_month_scoring_uses_one_source_and_keeps_all_keys() -> None:
    access = BenchmarkAccess(TemporalReader(_boundary_tables()))
    first = access.monthly_scoring("2016-01", valid_launches=(2016, 2013))
    second = access.monthly_scoring("2016-01", valid_launches=(2013, 2016))
    reader = TemporalReader(_boundary_tables())
    launch_2013 = reader.monthly_scoring(MonthlyScoringRequest(launch=2013, scoring_month="2016-01"))
    launch_2016 = reader.monthly_scoring(MonthlyScoringRequest(launch=2016, scoring_month="2016-01"))
    assert first.source_launch == second.source_launch == 2013
    assert first.valid_launches == (2013, 2016)
    assert _ids(first) == _ids(second) == _ids(launch_2013) == _ids(launch_2016) == ["SHARE-A", "SHARE-B"]
    assert first.predictors == launch_2013.predictors == launch_2016.predictors
    assert first.update_year == 2016


def test_m1_replay_assessment_still_requires_strategies() -> None:
    reader = TemporalReader(_boundary_tables())
    scored = reader.monthly_scoring(MonthlyScoringRequest(launch=2013, scoring_month="2015-01"))
    preds = _predictions(scored.keys, launch=2013, month="2015-01", family="logistic", strategy="F")
    assessed = reader.later_assessment(
        AssessmentRequest(
            launch=2013,
            scoring_month="2015-01",
            family="logistic",
            strategies=("F",),
            assessment_cutoff="2017-04",
            predictions=tuple(preds),
        )
    )
    assert _ids(assessed) == ["SCORE-N", "SCORE-U", "SCORE-ZERO"]
    with pytest.raises(TemporalAccessError, match="strategy is not declared"):
        reader.later_assessment(
            AssessmentRequest(
                launch=2013,
                scoring_month="2015-01",
                family="logistic",
                strategies=("primary_logistic",),
                assessment_cutoff="2017-04",
                predictions=tuple(preds),
            )
        )


def test_pinned_session_rejects_stale_artifacts(tmp_path: Path) -> None:
    _write_m0_pin(tmp_path)
    tables = _tables([("PIN1", "2015-01", "N", "40.00")])
    _write_m1_artifacts(tmp_path, tables)
    access = BenchmarkAccess(TemporalAccess(tmp_path, expected_run_id=RUN))
    scored = access.monthly_scoring("2015-01")
    assert _ids(scored) == ["PIN1"]
    assert access.lineage.run_id == RUN
    candidate_path = tmp_path / "data/interim/m1" / RUN / "candidates.csv.gz"
    from credit_risk.feasibility.m02_io import write_csv_gz
    from credit_risk.analytical_dataset.m13_contract import CANDIDATE_TABLE_FIELDS

    write_csv_gz(candidate_path, CANDIDATE_TABLE_FIELDS, [_candidate("PIN1", "2015-01", "41.00")])
    with pytest.raises(TemporalAccessError, match="candidate identity"):
        TemporalAccess(tmp_path, expected_run_id=RUN)


def test_invalid_probability_and_schedule_errors() -> None:
    with pytest.raises(ScheduleError, match="outside the development boundary"):
        choose_source_launch("2018-10")
    with pytest.raises(ScheduleError, match="not valid"):
        choose_source_launch("2016-01", (2008, 2016))
    access = BenchmarkAccess(TemporalReader(_boundary_tables()))
    store = PredictionStore()
    candidate = _candidate_id()
    scored, _fit_unused, staged = _score_and_stage(access, store, candidate, "2015-01")
    with pytest.raises(PredictionError, match="probability is invalid"):
        MappedPrediction(
            key=staged[0].key,
            raw_margin=staged[0].raw_margin,
            predicted_probability=1.5,
        )
    with pytest.raises(PredictionError, match="raw scores are not a mapped probability variant"):
        attach_mapping(
            records_from_margins(
                _fit(candidate, 2015),
                scored.keys,
                emit_margins(SyntheticFittedBase(), scored.keys, scored.predictors),
            )[0],
            mapping_variant="raw",
            calibration_scenario="resolved_only",
            mapping_ref="nope",
            predicted_probability=0.2,
        )


def test_assessment_coverage_is_independent_per_variant_and_rejects_substitution() -> None:
    access = BenchmarkAccess(TemporalReader(_boundary_tables()))
    store = PredictionStore()
    candidate = _candidate_id()
    scored, primary_fit, primary = _score_and_stage(access, store, candidate, "2015-01")
    unresolved = [key.loan_identifier for key in scored.keys if key.loan_identifier == "SCORE-U"]
    assert unresolved == ["SCORE-U"]
    raw_fit = _fit(candidate, 2015, mapping_variant="raw")
    raw_records = records_from_margins(
        raw_fit,
        scored.keys,
        emit_margins(SyntheticFittedBase(), scored.keys, scored.predictors),
    )
    omitted = tuple(row for row in raw_records if row.key.loan_identifier != "SCORE-U")
    with pytest.raises(PredictionError, match="incomplete"):
        store.stage(
            omitted,
            scored.keys,
            lineage=access.lineage,
            candidate=candidate,
            update_year=2015,
            scoring_month="2015-01",
            mapping_variant="raw",
            calibration_scenario="resolved_only",
            source_launch=scored.source_launch,
            fit=raw_fit,
        )
    assessed = access.later_assessment(
        store,
        candidate=candidate,
        scoring_month="2015-01",
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
        assessment_cutoff="2017-04",
        fit=primary_fit,
    )
    assert {row["loan_identifier"] for row in assessed.outcomes} == {
        key.loan_identifier for key in scored.keys
    }
    assert any(row["loan_identifier"] == "SCORE-U" and row["binary_label"] is None for row in assessed.outcomes)
    substituted = tuple(
        MappedPrediction(
            key=replace(row.key, loan_identifier="SUBSTITUTE")
            if row.key.loan_identifier == "SCORE-U"
            else row.key,
            raw_margin=row.raw_margin,
            predicted_probability=row.predicted_probability,
        )
        for row in primary
    )
    assert len(substituted) == len(primary)
    with pytest.raises(PredictionError, match="extra key"):
        store.stage(
            substituted,
            scored.keys,
            lineage=access.lineage,
            candidate=candidate,
            update_year=2015,
            scoring_month="2015-01",
            mapping_variant="primary_logistic",
            calibration_scenario="resolved_only",
            source_launch=scored.source_launch,
            fit=primary_fit,
        )


def test_assessment_requires_matching_staged_scope_and_outcomes() -> None:
    tables = _boundary_tables()
    access = BenchmarkAccess(TemporalReader(tables))
    store = PredictionStore()
    spline = _candidate_id("logistic", "spline")
    linear = _candidate_id("logistic", "linear")
    scored, fit_s, staged_s = _score_and_stage(access, store, spline, "2015-01")
    with pytest.raises(PredictionError, match="fit reference does not match"):
        validate_complete_coverage(
            staged_s,
            scored.keys,
            lineage=access.lineage,
            candidate=linear,
            update_year=2015,
            scoring_month="2015-01",
            mapping_variant="primary_logistic",
            calibration_scenario="resolved_only",
            source_launch=scored.source_launch,
            fit=fit_s,
        )
    other_fit = replace(fit_s, mapping=make_artifact_ref("mapping", "other-map"))
    with pytest.raises(BenchmarkAccessError, match="staged complete predictions"):
        access.later_assessment(
            store,
            candidate=spline,
            scoring_month="2015-01",
            mapping_variant="primary_logistic",
            calibration_scenario="resolved_only",
            assessment_cutoff="2017-04",
            fit=other_fit,
        )
    store.record_failure(
        FailureRecord(
            lineage=access.lineage,
            candidate=spline,
            update_year=2015,
            mapping_variant="primary_logistic",
            calibration_scenario="resolved_only",
            stage="mapping",
            reason="synthetic primary failure cannot fill coverage",
        )
    )
    empty = PredictionStore()
    empty.record_failure(
        FailureRecord(
            lineage=access.lineage,
            candidate=spline,
            update_year=2015,
            mapping_variant="primary_logistic",
            calibration_scenario="resolved_only",
            stage="mapping",
            reason="synthetic missing prediction",
        )
    )
    with pytest.raises(BenchmarkAccessError, match="staged complete predictions"):
        access.later_assessment(
            empty,
            candidate=spline,
            scoring_month="2015-01",
            mapping_variant="primary_logistic",
            calibration_scenario="resolved_only",
            assessment_cutoff="2017-04",
            fit=fit_s,
        )
    isolated = TemporalReader(
        TemporalTables(
            candidates=tables.candidates,
            features=tables.features,
            outcomes=None,
            run_id=RUN,
        )
    )
    isolated_access = BenchmarkAccess(isolated)
    isolated_score = isolated_access.monthly_scoring("2015-01")
    assert _ids(isolated_score) == _ids(scored)
    assert all("binary_label" not in row and "outcome_state" not in row for row in isolated_score.predictors)
    with pytest.raises(BenchmarkAccessError, match="requires the outcome table"):
        isolated_access.later_assessment(
            store,
            candidate=spline,
            scoring_month="2015-01",
            mapping_variant="primary_logistic",
            calibration_scenario="resolved_only",
            assessment_cutoff="2017-04",
            fit=fit_s,
        )
    missing_outcomes = deepcopy(tables.outcomes or [])
    missing_outcomes = [row for row in missing_outcomes if row["loan_identifier"] != "SCORE-U"]
    with pytest.raises(TemporalAccessError, match="missing a candidate key"):
        TemporalReader(
            TemporalTables(tables.candidates, tables.features, missing_outcomes, run_id=RUN)
        )
    duplicate_outcomes = list(tables.outcomes or []) + [tables.outcomes[0]]
    with pytest.raises(TemporalAccessError, match="duplicate keys"):
        TemporalReader(
            TemporalTables(tables.candidates, tables.features, duplicate_outcomes, run_id=RUN)
        )
    mismatched = deepcopy(tables.outcomes or [])
    mismatched[0]["decision_month"] = "2006-11"
    with pytest.raises(TemporalAccessError, match="does not match the candidate"):
        TemporalReader(TemporalTables(tables.candidates, tables.features, mismatched, run_id=RUN))
    assessed = access.later_assessment(
        store,
        candidate=spline,
        scoring_month="2015-01",
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
        assessment_cutoff="2017-04",
        fit=fit_s,
    )
    assert [row["loan_identifier"] for row in assessed.outcomes] == [
        key.loan_identifier for key in scored.keys
    ]
    assert all("binary_label" not in row for row in assessed.predictions)
    future_only = access.monthly_scoring("2016-01")
    assert {key.loan_identifier for key in assessed.keys}.isdisjoint(
        {key.loan_identifier for key in future_only.keys}
    )


def test_nonfinite_emitted_margin_is_rejected() -> None:
    access = BenchmarkAccess(TemporalReader(_boundary_tables()))
    scored = access.monthly_scoring("2015-01")

    class BadBase:
        def predict_margins(self, keys, predictors):
            del keys, predictors
            return [math.inf] * len(scored.keys)

    with pytest.raises(EstimatorContractError, match="not finite"):
        emit_margins(BadBase(), scored.keys, scored.predictors, expected_keys=scored.keys)


def test_pinned_assessment_rechecks_identity(tmp_path: Path) -> None:
    _write_m0_pin(tmp_path)
    tables = _tables(
        [
            ("PIN-N", "2015-01", "N", "40.00"),
            ("PIN-U", "2015-01", "U", "41.00"),
        ]
    )
    _write_m1_artifacts(tmp_path, tables)
    access = BenchmarkAccess(TemporalAccess(tmp_path, expected_run_id=RUN))
    store = PredictionStore()
    candidate = _candidate_id()
    scored, fit, _staged = _score_and_stage(access, store, candidate, "2015-01")
    assessed = access.later_assessment(
        store,
        candidate=candidate,
        scoring_month="2015-01",
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
        assessment_cutoff="2017-04",
        fit=fit,
    )
    assert _ids(assessed) == ["PIN-N", "PIN-U"]
    assert assessed.outcomes[1]["binary_label"] is None
    from credit_risk.feasibility.m02_io import write_csv_gz
    from credit_risk.analytical_dataset.m13_contract import CANDIDATE_TABLE_FIELDS

    write_csv_gz(
        tmp_path / "data/interim/m1" / RUN / "candidates.csv.gz",
        CANDIDATE_TABLE_FIELDS,
        [_candidate("PIN-N", "2015-01", "42.00"), _candidate("PIN-U", "2015-01", "41.00")],
    )
    with pytest.raises((BenchmarkAccessError, TemporalAccessError)):
        access.later_assessment(
            store,
            candidate=candidate,
            scoring_month="2015-01",
            mapping_variant="primary_logistic",
            calibration_scenario="resolved_only",
            assessment_cutoff="2017-04",
            fit=fit,
        )


def test_feature_helpers_remain_available() -> None:
    row = {name: "1" for name in PREDICTOR_FIELDS}
    row["original_dti"] = ""
    row["entry_age"] = "0"
    validated = validate_predictor_row(row)
    assert validated["original_dti"] == ""
    assert validated["entry_age"] == "0"
    assert _feature("X", "2015-01")["classic_fico"] == "720"
    assert _candidate("X", "2015-01")["age_at_most_six"] == "true"
    assert _outcome("X", "2015-01", state="U")["binary_label"] == ""
    assert OUTCOME_TABLE_FIELDS
    assert KeyRow("X", "2015-01").loan_identifier == "X"
