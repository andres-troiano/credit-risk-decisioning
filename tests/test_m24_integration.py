"""M2.4 integration of mapping fits, raw probabilities and assessment metrics."""

from __future__ import annotations

import math
from copy import deepcopy

import pytest

from credit_risk.analytical_dataset.m13_access import TemporalReader, TemporalTables
from credit_risk.analytical_dataset.m13_calendar import scoring_months_for_update
from credit_risk.analytical_dataset.m13_contract import FEATURE_TABLE_FIELDS, OUTCOME_TABLE_FIELDS
from credit_risk.predictive_benchmark.m21_access import BenchmarkAccess, BenchmarkAccessError, fitting_target
from credit_risk.predictive_benchmark.m21_estimator import emit_margins
from credit_risk.predictive_benchmark.m21_predictions import FailureRecord, PredictionStore
from credit_risk.predictive_benchmark.m22_logistic import fit_logistic
from credit_risk.predictive_benchmark.m22_scorecard import PROFILE_CONSERVATIVE, ScorecardSettings, fit_scorecard_from_training
from credit_risk.predictive_benchmark.m23_lightgbm import LightGBMSettings, fit_lightgbm_from_training
from credit_risk.predictive_benchmark.m24_calibration import (
    SAFEGUARD_EPS,
    SAFEGUARD_VERSION,
    CalibrationIntegrityError,
    apply_raw_mapping,
    require_m24_probability,
    sigmoid,
)
from credit_risk.predictive_benchmark.m24_calibration_fit import (
    fit_intercept_only,
    fit_primary_logistic,
    independent_intercept_only_offset,
)
from credit_risk.predictive_benchmark.m24_calibration_run import (
    mapped_staged_rows_for_assessment,
    raw_staged_rows_for_assessment,
    run_calibration_update,
)
from credit_risk.predictive_benchmark.m24_metrics import (
    MetricsError,
    assess_month,
    paired_month_loss,
    require_safeguarded_probability,
    summarize_months,
)

INDEX = "m0.1-entry-v2"
RUN = "synthetic-m24-integration"
DATASET = "m1.1-entries-v1.1"
UPDATE_YEAR = 2015
MONTH_A = "2015-01"
MONTH_B = "2015-02"
MATURE_CUTOFF = "2017-04"
MONTH_B_CUTOFF = "2017-05"
PREMATURE_CUTOFF = "2017-03"
SPECS = ("linear", "spline", "scorecard", "lightgbm")
CAL_MONTHS = (
    "2011-10",
    "2011-11",
    "2011-12",
    "2012-01",
    "2012-02",
    "2012-03",
    "2012-04",
    "2012-05",
    "2012-06",
    "2012-07",
    "2012-08",
    "2012-09",
)


def _add_months(month: str, delta: int) -> str:
    year = int(month[:4])
    mon = int(month[5:7])
    total = year * 12 + (mon - 1) + delta
    year, mon0 = divmod(total, 12)
    return f"{year:04d}-{mon0 + 1:02d}"


def _candidate(loan_id: str, month: str, *, age: str = "true") -> dict[str, str]:
    return {
        "index_version": INDEX,
        "run_id": RUN,
        "dataset_version": DATASET,
        "loan_identifier": loan_id,
        "decision_month": month,
        "entry_upb": "100000.00",
        "age_at_most_six": age,
    }


def _feature(loan_id: str, month: str, **overrides: str) -> dict[str, str]:
    row = {
        "index_version": INDEX,
        "run_id": RUN,
        "dataset_version": DATASET,
        "loan_identifier": loan_id,
        "decision_month": month,
        "classic_fico": "720",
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
    row.update(overrides)
    return {name: row[name] for name in FEATURE_TABLE_FIELDS}


def _outcome(loan_id: str, month: str, state: str, *, collision: str = "false") -> dict[str, str]:
    row = {name: "" for name in OUTCOME_TABLE_FIELDS}
    row.update(
        {
            "index_version": INDEX,
            "run_id": RUN,
            "dataset_version": "m1.2-outcomes-v1",
            "interface_version": "m1.2-outcome-fn-v1",
            "loan_identifier": loan_id,
            "decision_month": month,
            "horizon_end_month": _add_months(month, 24),
            "availability_month": _add_months(month, 27),
            "outcome_state": state,
            "binary_label": {"E": "1", "N": "0", "U": ""}[state],
            "primary_reason": {
                "E": "confirmed_event",
                "N": "complete_event_free_horizon",
                "U": "missing_history",
            }[state],
            "early_payoff": "false",
            "onset_uncertain": "false",
            "unresolved_collision": collision,
        }
    )
    for name in OUTCOME_TABLE_FIELDS:
        if name.startswith("flag_") and row[name] == "":
            row[name] = "false"
    return row


def _profile(index: int, *, separated: bool = False) -> tuple[dict[str, str], str]:
    fico_level = index % 8
    if separated:
        event = fico_level < 4
        fico = 620 + fico_level * 20
    else:
        events_by_level = (4, 3, 3, 2, 2, 2, 1, 1)
        event = (index // 8) < events_by_level[fico_level]
        fico = 640 + fico_level * 20
    return (
        {
            "classic_fico": str(fico),
            "original_ltv": str(70 + (index % 5) * 5),
            "original_dti": "" if index % 11 == 0 else str(index % 40),
            "original_principal": str(120000 + (index % 7) * 10000),
            "contractual_rate": f"{3.5 + (index % 6) * 0.25:.2f}",
            "original_term": ("120", "180", "240", "300", "360")[index % 5],
            "loan_purpose": ("P", "C", "N", "R")[index % 4],
            "occupancy_status": ("P", "I", "S")[index % 3],
            "borrower_count": ("one", "multiple")[index % 2],
            "entry_age": str((0, 1, 2, 6, 7, 12, 13)[index % 7]),
        },
        "E" if event else "N",
    )


def _tables(*, separated_calibration: bool = False, two_score_months: bool = True) -> TemporalTables:
    candidates: list[dict[str, str]] = []
    features: list[dict[str, str]] = []
    outcomes: list[dict[str, str]] = []

    def add(
        loan_id: str,
        month: str,
        state: str,
        overrides: dict[str, str],
        *,
        age: str = "true",
        collision: str = "false",
    ) -> None:
        candidates.append(_candidate(loan_id, month, age=age))
        features.append(_feature(loan_id, month, **overrides))
        outcomes.append(_outcome(loan_id, month, state, collision=collision))

    train_months = (
        "2006-10",
        "2007-04",
        "2007-10",
        "2008-04",
        "2008-10",
        "2009-04",
        "2009-10",
        "2010-04",
        "2010-10",
        "2011-03",
        "2011-06",
        "2011-09",
    )
    for index in range(48):
        overrides, state = _profile(index)
        add(f"TR-{index:02d}", train_months[index % len(train_months)], state, overrides)
    for month_index, month in enumerate(CAL_MONTHS):
        for offset in range(4):
            index = month_index * 4 + offset
            overrides, state = _profile(index + 3, separated=separated_calibration)
            add(f"CAL-{month_index:02d}-{offset}", month, state, overrides)
    add("CAL-COL", "2012-03", "U", {"classic_fico": "700"}, collision="true")
    add("CAL-U", "2012-08", "U", {"classic_fico": "730"})
    add("S-N", MONTH_A, "N", {"classic_fico": "760"}, age="true")
    add("S-E", MONTH_A, "E", {"classic_fico": "650"}, age="true")
    add("S-U", MONTH_A, "U", {"classic_fico": "700"}, age="true")
    add("S-OLD", MONTH_A, "N", {"classic_fico": "740", "entry_age": "13"}, age="false")
    if two_score_months:
        add("S2-N", MONTH_B, "N", {"classic_fico": "770"}, age="true")
        add("S2-E", MONTH_B, "E", {"classic_fico": "640"}, age="false")
        add("S2-U", MONTH_B, "U", {"classic_fico": "710"}, age="true")
    return TemporalTables(
        candidates=candidates,
        features=features,
        outcomes=outcomes,
        run_id=RUN,
        index_version=INDEX,
    )


def _scorecard_settings() -> ScorecardSettings:
    return ScorecardSettings(
        profile=PROFILE_CONSERVATIVE,
        min_share=0.05,
        min_events=1,
        min_negatives=1,
        max_ordinary_bins=5,
        l2=1.0,
        h=20.0,
        seed=42,
    )


def _lightgbm_settings() -> LightGBMSettings:
    return LightGBMSettings(
        num_leaves=7,
        max_depth=3,
        min_data_in_leaf=4,
        lambda_l2=1.0,
        num_boost_round=12,
        learning_rate=0.1,
        seed=42,
        term_vocabulary="expanded",
    )


def _fit(spec: str, access: BenchmarkAccess):
    if spec in {"linear", "spline"}:
        train = access.training(UPDATE_YEAR)
        return fit_logistic(
            train.keys,
            train.predictors,
            fitting_target(train),
            specification=spec,
            l2=1.0,
            lineage=access.lineage,
            update_year=UPDATE_YEAR,
            seed=42,
            term_vocabulary="expanded",
        )
    if spec == "scorecard":
        return fit_scorecard_from_training(access, UPDATE_YEAR, settings=_scorecard_settings())
    return fit_lightgbm_from_training(access, UPDATE_YEAR, settings=_lightgbm_settings())


def _assess_scope(access, store, result, month, variant, scenario, fit, *, cutoff: str | None = None):
    scored = access.monthly_scoring(month)
    batch = access.later_assessment(
        store,
        candidate=result.frozen.identity,
        scoring_month=month,
        mapping_variant=variant,
        calibration_scenario=scenario,
        assessment_cutoff=cutoff or (MONTH_B_CUTOFF if month == MONTH_B else MATURE_CUTOFF),
        fit=fit,
    )
    if variant == "raw":
        staged = raw_staged_rows_for_assessment(result, store, batch, scored.keys)
    else:
        staged = mapped_staged_rows_for_assessment(store, batch, fit=fit)
    return scored, batch, staged, assess_month(batch, scored.keys, staged_rows=staged)


def test_safeguard_bounds_and_adjacent_floats() -> None:
    assert SAFEGUARD_VERSION == "m2.4-probability-safeguard-v1"
    assert require_m24_probability(SAFEGUARD_EPS) == SAFEGUARD_EPS
    assert require_m24_probability(1.0 - SAFEGUARD_EPS) == 1.0 - SAFEGUARD_EPS
    assert require_safeguarded_probability(SAFEGUARD_EPS) == SAFEGUARD_EPS
    below = math.nextafter(SAFEGUARD_EPS, 0.0)
    above = math.nextafter(1.0 - SAFEGUARD_EPS, 1.0)
    with pytest.raises(MetricsError, match="safeguarded assessment domain"):
        require_safeguarded_probability(below)
    with pytest.raises(MetricsError, match="safeguarded assessment domain"):
        require_safeguarded_probability(above)
    with pytest.raises(MetricsError, match="unsafeguarded"):
        require_safeguarded_probability(0.0)
    with pytest.raises(MetricsError, match="unsafeguarded"):
        require_safeguarded_probability(1.0)


def test_grouped_recovery_and_later_diagnostic_calibration() -> None:
    scores = ([-1.0] * 5) + ([0.0] * 3) + ([1.0] * 2)
    labels = ([1] + [0] * 4) + ([1] + [0] * 2) + ([1] + [0])
    fitted = fit_primary_logistic(scores, labels)
    assert fitted.intercept == pytest.approx(-math.log(2.0), abs=1e-8)
    assert fitted.slope == pytest.approx(math.log(2.0), abs=1e-8)
    assert sigmoid(fitted.intercept + fitted.slope * -1.0) == pytest.approx(0.2, abs=1e-8)
    assert sigmoid(fitted.intercept + fitted.slope * 0.0) == pytest.approx(1.0 / 3.0, abs=1e-8)
    assert sigmoid(fitted.intercept + fitted.slope * 1.0) == pytest.approx(0.5, abs=1e-8)
    later_scores = ([-1.0] * 5) + ([0.0] * 3) + ([1.0] * 2)
    later_labels = labels[:]
    later_probs = [
        sigmoid(fitted.intercept + fitted.slope * score) for score in later_scores
    ]
    logits = [math.log(p) - math.log1p(-p) for p in later_probs]
    # Reconstruct the later diagnostic from B's recovered mapping on identical frequencies.
    diagnostic = fit_primary_logistic(logits, later_labels)
    assert diagnostic.intercept == pytest.approx(0.0, abs=1e-6)
    assert diagnostic.slope == pytest.approx(1.0, abs=1e-6)

    offset_scores = ([-math.log(2.0)] * 2) + ([math.log(2.0)] * 5)
    offset_labels = [1, 0] + [1, 1, 1, 1, 0]
    offset = fit_intercept_only(offset_scores, offset_labels)
    independent = independent_intercept_only_offset(offset_scores, offset_labels)
    assert offset.intercept == pytest.approx(math.log(2.0), abs=1e-8)
    assert independent == pytest.approx(math.log(2.0), abs=1e-8)
    residual = sum(
        sigmoid(offset.intercept + score) - label
        for score, label in zip(offset_scores, offset_labels, strict=True)
    )
    assert abs(residual) < 1e-8
    reversed_fit_scores = [-1.5, -0.2, 0.0, 0.4, 1.25]
    reversed_labels = [1, 0, 1, 0, 0]
    from credit_risk.predictive_benchmark.m24_calibration import CalibrationFitError

    with pytest.raises(CalibrationFitError, match="nonpositive_slope"):
        fit_primary_logistic(reversed_fit_scores, reversed_labels)


def test_hand_computed_loss_identity() -> None:
    expected = (-math.log(0.2) - math.log(0.6)) / 2.0
    assert expected == pytest.approx(1.0601317681000455)
    assert ((0.2 - 1.0) ** 2 + (0.4 - 0.0) ** 2) / 2.0 == pytest.approx(0.4)


@pytest.mark.parametrize("spec", SPECS)
def test_four_model_end_to_end_calibration_and_assessment(spec: str) -> None:
    tables = _tables()
    access = BenchmarkAccess(TemporalReader(tables))
    fitted = _fit(spec, access)
    fingerprint = fitted.learned_fingerprint() if hasattr(fitted, "learned_fingerprint") else (
        fitted.identity.candidate_id,
        fitted.raw_fit_ref().fit_token if hasattr(fitted, "raw_fit_ref") else fitted.fit_ref.fit_token,
    )
    store = PredictionStore()
    result = run_calibration_update(
        access,
        fitted,
        update_year=UPDATE_YEAR,
        scoring_months=(MONTH_A, MONTH_B),
        store=store,
        include_sensitivity=True,
        include_lomo=True,
    )
    if hasattr(fitted, "learned_fingerprint"):
        assert fitted.learned_fingerprint() == fingerprint
    primary = result.mappings[("primary_logistic", "resolved_only")]
    intercept = result.mappings[("intercept_only", "resolved_only")]
    assert intercept.success is True
    assert intercept.slope == 1.0
    assert result.lomo
    assert result.mappings[("primary_logistic", "resolved_only")] == primary
    raw_fit = result.frozen.raw_fit
    with pytest.raises(BenchmarkAccessError, match="immature"):
        access.later_assessment(
            store,
            candidate=result.frozen.identity,
            scoring_month=MONTH_A,
            mapping_variant="raw",
            calibration_scenario="resolved_only",
            assessment_cutoff=PREMATURE_CUTOFF,
            fit=raw_fit,
        )
    scored_a, raw_batch, raw_staged, raw_month = _assess_scope(
        access, store, result, MONTH_A, "raw", "resolved_only", raw_fit
    )
    assert {key.loan_identifier for key in scored_a.keys} == {"S-N", "S-E", "S-U", "S-OLD"}
    assert raw_month.support.n_eligible == 4
    assert raw_month.support.n_unresolved == 1
    assert raw_month.log_loss.available is True
    assert raw_month.safeguard_version == SAFEGUARD_VERSION
    permuted = tuple(reversed(scored_a.keys))
    permuted_month = assess_month(raw_batch, permuted, staged_rows=raw_staged)
    assert permuted_month.log_loss.value == raw_month.log_loss.value
    retained = {row.loan_identifier: row.predicted_probability for row in result.raw_probability_rows[MONTH_A]}
    for record, staged_row in zip(raw_batch.predictions, raw_staged, strict=True):
        assert "predicted_probability" not in record
        assert staged_row["predicted_probability"] == retained[record["loan_identifier"]]
        assert staged_row["predicted_probability"] == apply_raw_mapping(record["raw_margin"]).predicted_probability
    assert primary.success is True
    assert primary.slope > 0.0
    assert primary.uncertainty["defined"] in {True, False}
    scored_a, primary_batch, primary_staged, primary_month = _assess_scope(
        access,
        store,
        result,
        MONTH_A,
        "primary_logistic",
        "resolved_only",
        primary.fit,
    )
    aged = assess_month(
        primary_batch,
        scored_a.keys,
        staged_rows=primary_staged,
        age_at_most_six_only=True,
    )
    assert aged.support.n_eligible == 3
    assert aged.age_restricted is True
    paired_raw = paired_month_loss(
        primary_batch,
        raw_batch,
        scored_a.keys,
        primary_staged=primary_staged,
        alternative_staged=raw_staged,
    )
    assert paired_raw.available is True
    assert paired_raw.direction == "alternative_minus_primary"
    intercept_scope = _assess_scope(
        access,
        store,
        result,
        MONTH_A,
        "intercept_only",
        "resolved_only",
        intercept.fit,
    )
    intercept_paired = paired_month_loss(
        primary_batch,
        intercept_scope[1],
        scored_a.keys,
        primary_staged=primary_staged,
        alternative_staged=intercept_scope[2],
    )
    assert intercept_paired.available is True
    for scenario in (
        "collisions_as_positive",
        "unresolved_as_negative",
        "unresolved_as_positive",
    ):
        mapping = result.mappings[("primary_logistic", scenario)]
        assert mapping.included_count >= primary.included_count
        if mapping.success:
            _scored, scenario_batch, scenario_staged, _metrics = _assess_scope(
                access,
                store,
                result,
                MONTH_A,
                "primary_logistic",
                scenario,
                mapping.fit,
            )
            scenario_paired = paired_month_loss(
                primary_batch,
                scenario_batch,
                scored_a.keys,
                primary_staged=primary_staged,
                alternative_staged=scenario_staged,
            )
            assert scenario_paired.available is True
    month_b = _assess_scope(
        access,
        store,
        result,
        MONTH_B,
        "primary_logistic",
        "resolved_only",
        primary.fit,
    )[3]
    expected_months = tuple(
        month for month in scoring_months_for_update(UPDATE_YEAR) if month in {MONTH_A, MONTH_B, "2015-03"}
    )
    summary = summarize_months(
        [primary_month, month_b],
        expected_months=expected_months,
    )
    assert summary.missing_months == ("2015-03",)
    assert summary.complete is False
    mutated = deepcopy(tables.outcomes or [])
    for row in mutated:
        if row["loan_identifier"] in {"S-N", "S-E"}:
            row["outcome_state"] = "E" if row["outcome_state"] == "N" else "N"
            row["binary_label"] = "1" if row["outcome_state"] == "E" else "0"
    later = BenchmarkAccess(
        TemporalReader(
            TemporalTables(tables.candidates, tables.features, mutated, run_id=RUN, index_version=INDEX)
        )
    )
    later_batch = later.later_assessment(
        store,
        candidate=result.frozen.identity,
        scoring_month=MONTH_A,
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
        assessment_cutoff=MATURE_CUTOFF,
        fit=primary.fit,
    )
    assert [row["predicted_probability"] for row in later_batch.predictions] == [
        row["predicted_probability"] for row in primary_batch.predictions
    ]
    broken = list(primary_staged)
    object.__setattr__(broken[0], "predicted_probability", 0.11)
    with pytest.raises(MetricsError, match="conflicts"):
        assess_month(primary_batch, scored_a.keys, staged_rows=broken)


def test_failed_primary_keeps_raw_and_marks_scope_incomplete() -> None:
    tables = _tables(two_score_months=False)
    access = BenchmarkAccess(TemporalReader(tables))
    fitted = _fit("linear", access)
    cal = access.primary_calibration(UPDATE_YEAR)
    margins = emit_margins(fitted, cal.keys, cal.predictors)
    ranked = sorted(zip(cal.keys, margins, strict=True), key=lambda item: item[1])
    separated_outcomes = deepcopy(tables.outcomes or [])
    outcome_by_id = {row["loan_identifier"]: row for row in separated_outcomes}
    midpoint = len(ranked) // 2
    for index, (key, _margin) in enumerate(ranked):
        row = outcome_by_id[key.loan_identifier]
        if index < midpoint:
            row["outcome_state"] = "N"
            row["binary_label"] = "0"
            row["primary_reason"] = "complete_event_free_horizon"
        else:
            row["outcome_state"] = "E"
            row["binary_label"] = "1"
            row["primary_reason"] = "confirmed_event"
    access = BenchmarkAccess(
        TemporalReader(
            TemporalTables(tables.candidates, tables.features, separated_outcomes, run_id=RUN, index_version=INDEX)
        )
    )
    store = PredictionStore()
    result = run_calibration_update(
        access,
        fitted,
        update_year=UPDATE_YEAR,
        scoring_months=(MONTH_A,),
        store=store,
        include_sensitivity=True,
    )
    raw_month = _assess_scope(
        access, store, result, MONTH_A, "raw", "resolved_only", result.frozen.raw_fit
    )[3]
    assert raw_month.log_loss.available is True
    primary = result.mappings[("primary_logistic", "resolved_only")]
    assert primary.success is False
    assert primary.reason in {"complete_separation", "quasi_complete_separation"}
    summary = summarize_months(
        [],
        expected_months=(MONTH_A,),
        failures=store.failures(),
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
    )
    assert summary.failed is True
    assert summary.complete is False
    intercept = result.mappings[("intercept_only", "resolved_only")]
    assert intercept.success is True
    intercept_month = _assess_scope(
        access, store, result, MONTH_A, "intercept_only", "resolved_only", intercept.fit
    )[3]
    assert intercept_month.log_loss.available is True


def test_failed_diagnostic_leaves_primary_usable() -> None:
    tables = _tables(two_score_months=False)
    access = BenchmarkAccess(TemporalReader(tables))
    fitted = _fit("linear", access)
    store = PredictionStore()
    result = run_calibration_update(
        access,
        fitted,
        update_year=UPDATE_YEAR,
        scoring_months=(MONTH_A,),
        store=store,
        include_sensitivity=False,
    )
    primary = result.mappings[("primary_logistic", "resolved_only")]
    assert primary.success is True
    scored, batch, staged, month = _assess_scope(
        access,
        store,
        result,
        MONTH_A,
        "primary_logistic",
        "resolved_only",
        primary.fit,
    )
    store.record_failure(
        FailureRecord(
            lineage=access.lineage,
            candidate=result.frozen.identity,
            update_year=UPDATE_YEAR,
            mapping_variant="intercept_only",
            calibration_scenario="resolved_only",
            stage="diagnostic_mapping",
            reason="synthetic diagnostic failure",
        )
    )
    again = assess_month(batch, scored.keys, staged_rows=staged)
    assert again.log_loss.value == month.log_loss.value
    failed = summarize_months(
        [month],
        expected_months=(MONTH_A,),
        failures=store.failures(),
    )
    assert failed.failed is False


def test_raw_adapter_rejects_missing_and_mismatched_rows() -> None:
    tables = _tables(two_score_months=False)
    access = BenchmarkAccess(TemporalReader(tables))
    fitted = _fit("linear", access)
    store = PredictionStore()
    result = run_calibration_update(
        access,
        fitted,
        update_year=UPDATE_YEAR,
        scoring_months=(MONTH_A,),
        store=store,
        include_sensitivity=False,
    )
    scored = access.monthly_scoring(MONTH_A)
    batch = access.later_assessment(
        store,
        candidate=result.frozen.identity,
        scoring_month=MONTH_A,
        mapping_variant="raw",
        calibration_scenario="resolved_only",
        assessment_cutoff=MATURE_CUTOFF,
        fit=result.frozen.raw_fit,
    )
    rows = raw_staged_rows_for_assessment(result, store, batch, scored.keys)
    with pytest.raises(MetricsError, match="missing an assessment key"):
        assess_month(batch, scored.keys, staged_rows=rows[:-1])
    stale = dict(rows[0])
    stale["base_ref"] = "stale-base"
    with pytest.raises(MetricsError, match="stale or mismatched"):
        assess_month(batch, scored.keys, staged_rows=(stale, *rows[1:]))
    with pytest.raises(CalibrationIntegrityError, match="duplicate"):
        raw_staged_rows_for_assessment(result, store, batch, scored.keys + scored.keys[:1])
