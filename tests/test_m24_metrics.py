"""Independent M2.4 metric checks on synthetic M2.1 assessment batches."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from credit_risk.analytical_dataset.m13_access import KeyRow, TemporalReader, TemporalTables
from credit_risk.analytical_dataset.m13_contract import FEATURE_TABLE_FIELDS, OUTCOME_TABLE_FIELDS
from credit_risk.predictive_benchmark.m21_access import BenchmarkAccess, M2AssessmentBatch
from credit_risk.predictive_benchmark.m21_identity import (
    CandidateIdentity,
    DataLineage,
    UpdateFitRef,
    VersionedSettings,
    make_artifact_ref,
)
from credit_risk.predictive_benchmark.m21_predictions import (
    FailureRecord,
    MappedPrediction,
    MarginRecord,
    PredictionStore,
    prediction_key_from_fit,
)
from credit_risk.predictive_benchmark.m24_metrics import (
    METRICS_VERSION,
    PAIRED_LOSS_DIRECTION,
    PROBABILITY_EPS,
    SAFEGUARD_VERSION,
    MetricsError,
    assess_month,
    compare_label_scenario_support,
    natural_log_loss,
    paired_month_loss,
    require_safeguarded_probability,
    summarize_months,
    within_month_auc,
)

INDEX = "m0.1-entry-v2"
RUN = "synthetic-m24-metrics"
CUTOFF = "2020-12"
MONTH_A = "2015-01"
MONTH_B = "2015-02"
MONTH_U = "2015-03"


def _add_months(month: str, delta: int) -> str:
    year = int(month[:4])
    mon = int(month[5:7])
    total = year * 12 + (mon - 1) + delta
    year, mon0 = divmod(total, 12)
    return f"{year:04d}-{mon0 + 1:02d}"


def _candidate_row(loan_id: str, month: str, *, age_at_most_six: str = "true") -> dict[str, str]:
    return {
        "index_version": INDEX,
        "run_id": RUN,
        "dataset_version": "m1.1-entries-v1.1",
        "loan_identifier": loan_id,
        "decision_month": month,
        "entry_upb": "100000.00",
        "age_at_most_six": age_at_most_six,
    }


def _feature_row(loan_id: str, month: str) -> dict[str, str]:
    row = {
        "index_version": INDEX,
        "run_id": RUN,
        "dataset_version": "m1.1-entries-v1.1",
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
    return {name: row[name] for name in FEATURE_TABLE_FIELDS}


def _outcome_row(loan_id: str, month: str, state: str) -> dict[str, str]:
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
            "unresolved_collision": "false",
        }
    )
    for name in OUTCOME_TABLE_FIELDS:
        if name.startswith("flag_") and row[name] == "":
            row[name] = "false"
    return row


def _tables(loans: list[tuple[str, str, str, str]]) -> TemporalTables:
    """Each loan is (id, month, state, age_at_most_six)."""
    return TemporalTables(
        candidates=[
            _candidate_row(loan_id, month, age_at_most_six=age)
            for loan_id, month, _state, age in loans
        ],
        features=[_feature_row(loan_id, month) for loan_id, month, _state, _age in loans],
        outcomes=[_outcome_row(loan_id, month, state) for loan_id, month, state, _age in loans],
        run_id=RUN,
        index_version=INDEX,
    )


def _candidate() -> CandidateIdentity:
    return CandidateIdentity(
        family="logistic",
        specification="spline",
        settings=VersionedSettings.from_mapping(
            "m2.4-synthetic-metrics-v1", {"recipe": "hand-computed"}
        ),
        seed=11,
        lineage=DataLineage(run_id=RUN, index_version=INDEX),
    )


def _fit(
    candidate: CandidateIdentity,
    update_year: int,
    *,
    mapping_variant: str,
    scenario: str = "resolved_only",
) -> UpdateFitRef:
    mapping = None
    if mapping_variant != "raw":
        mapping = make_artifact_ref(
            "mapping",
            candidate.candidate_id,
            update_year,
            mapping_variant,
            scenario,
            "hand-map",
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


def _stage_month(
    access: BenchmarkAccess,
    store: PredictionStore,
    candidate: CandidateIdentity,
    month: str,
    rows: dict[str, tuple[float, float]],
    *,
    mapping_variant: str = "primary_logistic",
    scenario: str = "resolved_only",
) -> tuple[object, UpdateFitRef, tuple[MappedPrediction, ...]]:
    scored = access.monthly_scoring(month)
    fit = _fit(candidate, scored.update_year, mapping_variant=mapping_variant, scenario=scenario)
    records = []
    for key in scored.keys:
        if key.loan_identifier not in rows:
            raise AssertionError("fixture is missing a hand-computed prediction")
        margin, probability = rows[key.loan_identifier]
        records.append(
            MappedPrediction(
                key=prediction_key_from_fit(
                    fit,
                    decision_month=key.decision_month,
                    loan_identifier=key.loan_identifier,
                ),
                raw_margin=margin,
                predicted_probability=probability,
            )
        )
    staged = store.stage(
        records,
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


def _later(
    access: BenchmarkAccess,
    store: PredictionStore,
    candidate: CandidateIdentity,
    month: str,
    fit: UpdateFitRef,
    *,
    mapping_variant: str = "primary_logistic",
    scenario: str = "resolved_only",
) -> M2AssessmentBatch:
    return access.later_assessment(
        store,
        candidate=candidate,
        scoring_month=month,
        mapping_variant=mapping_variant,
        calibration_scenario=scenario,
        assessment_cutoff=CUTOFF,
        fit=fit,
    )


def _pair_auc(margins: list[float], labels: list[int]) -> float:
    positives = [margin for margin, label in zip(margins, labels, strict=True) if label == 1]
    negatives = [margin for margin, label in zip(margins, labels, strict=True) if label == 0]
    credit = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                credit += 1.0
            elif pos == neg:
                credit += 0.5
    return credit / (len(positives) * len(negatives))


def test_m21_still_accepts_closed_unit_interval_endpoints() -> None:
    candidate = _candidate()
    fit = _fit(candidate, 2015, mapping_variant="primary_logistic")
    key = prediction_key_from_fit(fit, decision_month=MONTH_A, loan_identifier="L1")
    mapped = MappedPrediction(key=key, raw_margin=0.0, predicted_probability=0.0)
    assert mapped.predicted_probability == 0.0
    with pytest.raises(MetricsError, match="unsafeguarded"):
        require_safeguarded_probability(0.0)
    with pytest.raises(MetricsError, match="unsafeguarded"):
        require_safeguarded_probability(1.0)
    with pytest.raises(MetricsError, match="safeguarded assessment domain"):
        require_safeguarded_probability(1e-13)
    with pytest.raises(MetricsError, match="not finite"):
        require_safeguarded_probability(math.nan)


def test_hand_computed_loss_brier_rates_and_ratio() -> None:
    # Expected values, fixed before assessment:
    # L1: p=0.2, y=1, loss=-ln(0.2), Brier=0.64
    # L2: p=0.4, y=0, loss=-ln(0.6), Brier=0.16
    # mean loss = (-ln(0.2)-ln(0.6))/2, Brier=0.4, obs=0.5, pred=0.3, O/E=5/3
    expected_loss = (-math.log(0.2) - math.log(0.6)) / 2.0
    tables = _tables(
        [
            ("L1", MONTH_A, "E", "true"),
            ("L2", MONTH_A, "N", "true"),
            ("L3", MONTH_A, "U", "true"),
        ]
    )
    access = BenchmarkAccess(TemporalReader(tables))
    store = PredictionStore()
    candidate = _candidate()
    scored, fit, staged = _stage_month(
        access,
        store,
        candidate,
        MONTH_A,
        {"L1": (-1.0, 0.2), "L2": (0.0, 0.4), "L3": (2.0, 0.99)},
    )
    batch = _later(access, store, candidate, MONTH_A, fit)
    result = assess_month(batch, scored.keys, staged_rows=staged)
    assert result.metrics_version == METRICS_VERSION
    assert result.safeguard_version == SAFEGUARD_VERSION
    assert result.support.n_eligible == 3
    assert result.support.n_resolved == 2
    assert result.support.n_unresolved == 1
    assert result.support.n_events == 1
    assert result.log_loss.value == pytest.approx(expected_loss)
    assert result.brier.value == pytest.approx(0.4)
    assert result.observed_event_rate.value == pytest.approx(0.5)
    assert result.predicted_event_rate.value == pytest.approx(0.3)
    assert result.observed_expected_ratio.value == pytest.approx(5.0 / 3.0)
    assert result.eligible_prediction_summary.mean_predicted_probability.value == pytest.approx(
        (0.2 + 0.4 + 0.99) / 3.0
    )
    assert natural_log_loss(0.2, 1) == pytest.approx(-math.log(0.2))


def test_unresolved_prediction_changes_do_not_alter_resolved_metrics() -> None:
    tables = _tables(
        [
            ("L1", MONTH_A, "E", "true"),
            ("L2", MONTH_A, "N", "true"),
            ("L3", MONTH_A, "U", "true"),
        ]
    )
    access = BenchmarkAccess(TemporalReader(tables))
    candidate = _candidate()
    first_store = PredictionStore()
    scored, fit, staged = _stage_month(
        access,
        first_store,
        candidate,
        MONTH_A,
        {"L1": (-1.0, 0.2), "L2": (0.0, 0.4), "L3": (8.0, 1.0 - PROBABILITY_EPS)},
    )
    first = assess_month(
        _later(access, first_store, candidate, MONTH_A, fit),
        scored.keys,
        staged_rows=staged,
    )
    second_store = PredictionStore()
    _scored, fit2, staged2 = _stage_month(
        access,
        second_store,
        candidate,
        MONTH_A,
        {"L1": (-1.0, 0.2), "L2": (0.0, 0.4), "L3": (-8.0, PROBABILITY_EPS)},
    )
    second = assess_month(
        _later(access, second_store, candidate, MONTH_A, fit2),
        scored.keys,
        staged_rows=staged2,
    )
    assert first.log_loss.value == second.log_loss.value
    assert first.brier.value == second.brier.value
    assert first.auc.value == second.auc.value
    assert first.observed_event_rate.value == second.observed_event_rate.value
    assert (
        first.eligible_prediction_summary.mean_predicted_probability.value
        != second.eligible_prediction_summary.mean_predicted_probability.value
    )


def test_unequal_months_separate_loan_weighted_and_equal_month_loss() -> None:
    # Month A: one resolved loan, p=0.1, y=0, loss=-ln(0.9)
    # Month B: three resolved loans, p=0.5, y=1, each loss=-ln(0.5)
    month_a_loss = -math.log(0.9)
    month_b_loss = -math.log(0.5)
    expected_loan = (month_a_loss + 3.0 * month_b_loss) / 4.0
    expected_equal = (month_a_loss + month_b_loss) / 2.0
    tables = _tables(
        [
            ("A1", MONTH_A, "N", "true"),
            ("B1", MONTH_B, "E", "true"),
            ("B2", MONTH_B, "E", "true"),
            ("B3", MONTH_B, "E", "true"),
        ]
    )
    access = BenchmarkAccess(TemporalReader(tables))
    store = PredictionStore()
    candidate = _candidate()
    scored_a, fit_a, staged_a = _stage_month(
        access, store, candidate, MONTH_A, {"A1": (0.0, 0.1)}
    )
    scored_b, fit_b, staged_b = _stage_month(
        access,
        store,
        candidate,
        MONTH_B,
        {"B1": (1.0, 0.5), "B2": (1.1, 0.5), "B3": (1.2, 0.5)},
    )
    month_a = assess_month(
        _later(access, store, candidate, MONTH_A, fit_a), scored_a.keys, staged_rows=staged_a
    )
    month_b = assess_month(
        _later(access, store, candidate, MONTH_B, fit_b), scored_b.keys, staged_rows=staged_b
    )
    summary = summarize_months([month_a, month_b], expected_months=(MONTH_A, MONTH_B))
    assert month_a.log_loss.value == pytest.approx(month_a_loss)
    assert month_b.log_loss.value == pytest.approx(month_b_loss)
    assert summary.loan_weighted_log_loss.value == pytest.approx(expected_loan)
    assert summary.equal_month_log_loss.value == pytest.approx(expected_equal)
    assert summary.loan_weighted_log_loss.value != pytest.approx(expected_equal)
    assert summary.n_contributing_loss_months == 2
    assert summary.complete is True
    assert summary.selection_metric.value == pytest.approx(expected_loan)
    assert summary.annual_log_loss["2015"].value == pytest.approx(expected_loan)
    assert summary.annual_equal_month_log_loss["2015"].value == pytest.approx(expected_equal)


def test_all_unresolved_and_single_class_months_keep_counts() -> None:
    tables = _tables(
        [
            ("S1", MONTH_A, "N", "true"),
            ("S2", MONTH_A, "N", "true"),
            ("U1", MONTH_U, "U", "true"),
            ("U2", MONTH_U, "U", "true"),
        ]
    )
    access = BenchmarkAccess(TemporalReader(tables))
    store = PredictionStore()
    candidate = _candidate()
    scored_s, fit_s, staged_s = _stage_month(
        access, store, candidate, MONTH_A, {"S1": (-0.2, 0.3), "S2": (0.2, 0.4)}
    )
    scored_u, fit_u, staged_u = _stage_month(
        access, store, candidate, MONTH_U, {"U1": (0.0, 0.2), "U2": (1.0, 0.8)}
    )
    single = assess_month(
        _later(access, store, candidate, MONTH_A, fit_s), scored_s.keys, staged_rows=staged_s
    )
    unresolved = assess_month(
        _later(access, store, candidate, MONTH_U, fit_u), scored_u.keys, staged_rows=staged_u
    )
    assert single.single_class is True
    assert single.log_loss.available is True
    assert single.auc.available is False
    assert single.auc.reason == "single_class_month"
    assert single.auc.value is None
    assert unresolved.empty_resolved is True
    assert unresolved.support.n_unresolved == 2
    assert unresolved.support.n_eligible == 2
    assert unresolved.log_loss.available is False
    assert unresolved.log_loss.reason == "no_resolved_rows"
    assert unresolved.log_loss.value is None
    assert unresolved.observed_expected_ratio.available is False
    summary = summarize_months(
        [single, unresolved], expected_months=(MONTH_A, MONTH_U)
    )
    assert summary.n_single_class_months == 1
    assert summary.n_empty_resolved_months == 1
    assert summary.n_contributing_auc_months == 0
    assert summary.n_contributing_loss_months == 1
    assert summary.equal_month_auc.available is False
    assert summary.n_unresolved == 2


def test_auc_ties_perfect_and_reversed_ordering() -> None:
    perfect_margins = [-1.0, 0.0, 1.0]
    perfect_labels = [0, 0, 1]
    reversed_labels = [1, 1, 0]
    tied_margins = [0.0, 0.0, 1.0]
    tied_labels = [0, 1, 1]
    assert within_month_auc(perfect_margins, perfect_labels).value == pytest.approx(
        _pair_auc(perfect_margins, perfect_labels)
    )
    assert within_month_auc(perfect_margins, perfect_labels).value == pytest.approx(1.0)
    assert within_month_auc(perfect_margins, reversed_labels).value == pytest.approx(0.0)
    assert within_month_auc(tied_margins, tied_labels).value == pytest.approx(
        _pair_auc(tied_margins, tied_labels)
    )
    assert within_month_auc(tied_margins, tied_labels).value == pytest.approx(0.75)

    tables = _tables(
        [
            ("P1", MONTH_A, "N", "true"),
            ("P2", MONTH_A, "N", "true"),
            ("P3", MONTH_A, "E", "true"),
        ]
    )
    access = BenchmarkAccess(TemporalReader(tables))
    store = PredictionStore()
    candidate = _candidate()
    scored, fit, staged = _stage_month(
        access,
        store,
        candidate,
        MONTH_A,
        {"P1": (-1.0, 0.2), "P2": (0.0, 0.3), "P3": (1.0, 0.8)},
    )
    result = assess_month(
        _later(access, store, candidate, MONTH_A, fit), scored.keys, staged_rows=staged
    )
    labels = [0, 0, 1]
    margins = [-1.0, 0.0, 1.0]
    # Keys sort as P1, P2, P3.
    assert [key.loan_identifier for key in scored.keys] == ["P1", "P2", "P3"]
    assert result.auc.value == pytest.approx(_pair_auc(margins, labels))
    assert result.ordering.reversed is False
    assert result.ordering.n_original_margin_ties == 0


def test_safeguard_ties_are_distinct_from_original_margin_ties() -> None:
    tables = _tables(
        [
            ("T1", MONTH_A, "N", "true"),
            ("T2", MONTH_A, "E", "true"),
            ("T3", MONTH_A, "N", "true"),
        ]
    )
    access = BenchmarkAccess(TemporalReader(tables))
    store = PredictionStore()
    candidate = _candidate()
    scored, fit, staged = _stage_month(
        access,
        store,
        candidate,
        MONTH_A,
        {
            "T1": (-20.0, PROBABILITY_EPS),
            "T2": (-19.0, PROBABILITY_EPS),
            "T3": (0.0, 0.4),
        },
    )
    result = assess_month(
        _later(access, store, candidate, MONTH_A, fit), scored.keys, staged_rows=staged
    )
    assert result.ordering.safeguard_or_precision_ties is True
    assert result.ordering.n_induced_probability_ties == 1
    assert result.ordering.n_original_margin_ties == 0
    # Resolved labels in key order T1=0, T2=1, T3=0. Margins -20, -19, 0.
    assert result.auc.value == pytest.approx(_pair_auc([-20.0, -19.0, 0.0], [0, 1, 0]))


def test_mapping_reversal_is_flagged_without_changing_margin_auc() -> None:
    tables = _tables(
        [
            ("R1", MONTH_A, "N", "true"),
            ("R2", MONTH_A, "N", "true"),
            ("R3", MONTH_A, "E", "true"),
            ("R4", MONTH_A, "E", "true"),
        ]
    )
    access = BenchmarkAccess(TemporalReader(tables))
    store = PredictionStore()
    candidate = _candidate()
    scored, fit, staged = _stage_month(
        access,
        store,
        candidate,
        MONTH_A,
        {
            "R1": (-1.0, 0.8),
            "R2": (-0.5, 0.4),
            "R3": (0.5, 0.6),
            "R4": (1.0, 0.2),
        },
    )
    result = assess_month(
        _later(access, store, candidate, MONTH_A, fit), scored.keys, staged_rows=staged
    )
    assert result.ordering.reversed is True
    assert result.ordering.n_reversals >= 1
    assert result.auc.value == pytest.approx(_pair_auc([-1.0, -0.5, 0.5, 1.0], [0, 0, 1, 1]))
    assert result.auc.value == pytest.approx(1.0)
    assert result.calibration_intercept_slope.available is True
    assert result.calibration_intercept_slope.slope is not None
    assert result.calibration_intercept_slope.slope < 0.0


def test_rejects_missing_substituted_and_incompatible_keys() -> None:
    tables = _tables(
        [
            ("L1", MONTH_A, "E", "true"),
            ("L2", MONTH_A, "N", "true"),
        ]
    )
    access = BenchmarkAccess(TemporalReader(tables))
    store = PredictionStore()
    candidate = _candidate()
    scored, fit, staged = _stage_month(
        access, store, candidate, MONTH_A, {"L1": (-1.0, 0.2), "L2": (0.0, 0.4)}
    )
    batch = _later(access, store, candidate, MONTH_A, fit)
    with pytest.raises(MetricsError, match="independent scoring membership"):
        assess_month(batch, scored.keys[:1], staged_rows=staged)
    substituted = (KeyRow("ZZ", MONTH_A), scored.keys[1])
    with pytest.raises(MetricsError, match="independent scoring membership"):
        assess_month(batch, substituted, staged_rows=staged)
    broken = replace(batch, operation="monthly_scoring")
    with pytest.raises(MetricsError, match="delayed-assessment gate"):
        assess_month(broken, scored.keys, staged_rows=staged)


def test_incomplete_month_cannot_become_selection_eligible() -> None:
    tables = _tables(
        [
            ("A1", MONTH_A, "N", "true"),
            ("B1", MONTH_B, "E", "true"),
        ]
    )
    access = BenchmarkAccess(TemporalReader(tables))
    store = PredictionStore()
    candidate = _candidate()
    scored_a, fit_a, staged_a = _stage_month(
        access, store, candidate, MONTH_A, {"A1": (0.0, 0.2)}
    )
    month_a = assess_month(
        _later(access, store, candidate, MONTH_A, fit_a), scored_a.keys, staged_rows=staged_a
    )
    summary = summarize_months([month_a], expected_months=(MONTH_A, MONTH_B))
    assert summary.complete is False
    assert summary.missing_months == (MONTH_B,)
    assert summary.eligible_for_comparison is False
    assert summary.selection_metric.available is False
    assert summary.selection_metric.reason == "incomplete_primary_coverage"
    assert summary.loan_weighted_log_loss.available is True

    store.record_failure(
        FailureRecord(
            lineage=candidate.lineage,
            candidate=candidate,
            update_year=2015,
            mapping_variant="primary_logistic",
            calibration_scenario="resolved_only",
            stage="mapping",
            reason="synthetic mapping failure",
        )
    )
    failed = summarize_months(
        [month_a],
        expected_months=(MONTH_A,),
        failures=store.failures(),
    )
    assert failed.failed is True
    assert failed.complete is False
    assert failed.selection_metric.available is False


def test_paired_loss_and_label_scenario_support() -> None:
    # Primary p=0.25/0.25; raw p=0.5/0.5 on the same resolved loans.
    # y = 1, 0. Primary losses: -ln(0.25), -ln(0.75). Raw: -ln(0.5), -ln(0.5).
    primary_losses = (-math.log(0.25), -math.log(0.75))
    raw_losses = (-math.log(0.5), -math.log(0.5))
    expected_delta = ((raw_losses[0] - primary_losses[0]) + (raw_losses[1] - primary_losses[1])) / 2.0
    tables = _tables(
        [
            ("L1", MONTH_A, "E", "true"),
            ("L2", MONTH_A, "N", "true"),
            ("L3", MONTH_A, "U", "true"),
        ]
    )
    access = BenchmarkAccess(TemporalReader(tables))
    store = PredictionStore()
    candidate = _candidate()
    scored, primary_fit, primary_staged = _stage_month(
        access,
        store,
        candidate,
        MONTH_A,
        {"L1": (-1.0, 0.25), "L2": (0.0, 0.25), "L3": (1.0, 0.9)},
        mapping_variant="primary_logistic",
    )
    _scored, raw_fit, raw_staged = _stage_month(
        access,
        store,
        candidate,
        MONTH_A,
        {"L1": (-1.0, 0.5), "L2": (0.0, 0.5), "L3": (1.0, 0.5)},
        mapping_variant="raw",
    )
    _scored, sens_fit, sens_staged = _stage_month(
        access,
        store,
        candidate,
        MONTH_A,
        {"L1": (-1.0, 0.3), "L2": (0.0, 0.2), "L3": (1.0, 0.7)},
        mapping_variant="primary_logistic",
        scenario="unresolved_as_positive",
    )
    primary_batch = _later(access, store, candidate, MONTH_A, primary_fit)
    raw_batch = _later(
        access, store, candidate, MONTH_A, raw_fit, mapping_variant="raw"
    )
    sens_batch = _later(
        access,
        store,
        candidate,
        MONTH_A,
        sens_fit,
        scenario="unresolved_as_positive",
    )
    paired = paired_month_loss(
        primary_batch,
        raw_batch,
        scored.keys,
        primary_staged=primary_staged,
        alternative_staged=raw_staged,
    )
    assert paired.direction == PAIRED_LOSS_DIRECTION
    assert paired.available is True
    assert paired.n_paired_resolved == 2
    assert paired.mean_loss_difference.value == pytest.approx(expected_delta)
    support = compare_label_scenario_support(primary_batch, sens_batch, scored.keys)
    assert support == (("L1", MONTH_A), ("L2", MONTH_A))
    primary_metrics = assess_month(primary_batch, scored.keys, staged_rows=primary_staged)
    scenario_metrics = assess_month(sens_batch, scored.keys, staged_rows=sens_staged)
    assert primary_metrics.support.n_resolved == scenario_metrics.support.n_resolved == 2
    assert primary_metrics.observed_event_rate.value == scenario_metrics.observed_event_rate.value

    _scored, intercept_fit, intercept_staged = _stage_month(
        access,
        store,
        candidate,
        MONTH_A,
        {"L1": (-1.0, 0.35), "L2": (0.0, 0.15), "L3": (1.0, 0.55)},
        mapping_variant="intercept_only",
    )
    intercept_batch = _later(
        access,
        store,
        candidate,
        MONTH_A,
        intercept_fit,
        mapping_variant="intercept_only",
    )
    intercept_paired = paired_month_loss(
        primary_batch,
        intercept_batch,
        scored.keys,
        primary_staged=primary_staged,
        alternative_staged=intercept_staged,
    )
    expected_intercept_delta = (
        (-math.log(0.35) - (-math.log(0.25))) + (-math.log(0.85) - (-math.log(0.75)))
    ) / 2.0
    assert intercept_paired.available is True
    assert intercept_paired.mean_loss_difference.value == pytest.approx(expected_intercept_delta)

    for scenario, probs in (
        ("collisions_as_positive", {"L1": (-1.0, 0.22), "L2": (0.0, 0.28), "L3": (1.0, 0.66)}),
        ("unresolved_as_negative", {"L1": (-1.0, 0.18), "L2": (0.0, 0.32), "L3": (1.0, 0.44)}),
    ):
        _scored, scenario_fit, scenario_staged = _stage_month(
            access,
            store,
            candidate,
            MONTH_A,
            probs,
            mapping_variant="primary_logistic",
            scenario=scenario,
        )
        scenario_batch = _later(
            access,
            store,
            candidate,
            MONTH_A,
            scenario_fit,
            scenario=scenario,
        )
        compare_label_scenario_support(primary_batch, scenario_batch, scored.keys)
        scenario_paired = paired_month_loss(
            primary_batch,
            scenario_batch,
            scored.keys,
            primary_staged=primary_staged,
            alternative_staged=scenario_staged,
        )
        assert scenario_paired.available is True
        assert scenario_paired.n_paired_resolved == 2
        assert scenario_paired.direction == "alternative_minus_primary"


def test_age_restriction_uses_frozen_predictions_and_separate_metadata() -> None:
    tables = _tables(
        [
            ("Y1", MONTH_A, "E", "true"),
            ("Y2", MONTH_A, "N", "true"),
            ("O1", MONTH_A, "E", "false"),
        ]
    )
    access = BenchmarkAccess(TemporalReader(tables))
    store = PredictionStore()
    candidate = _candidate()
    scored, fit, staged = _stage_month(
        access,
        store,
        candidate,
        MONTH_A,
        {"Y1": (-1.0, 0.2), "Y2": (0.0, 0.4), "O1": (1.0, 0.9)},
    )
    batch = _later(access, store, candidate, MONTH_A, fit)
    full = assess_month(batch, scored.keys, staged_rows=staged)
    aged = assess_month(batch, scored.keys, staged_rows=staged, age_at_most_six_only=True)
    assert full.support.n_eligible == 3
    assert aged.support.n_eligible == 2
    assert aged.support.expected_keys == 3
    assert aged.age_restricted is True
    expected_age_loss = (-math.log(0.2) - math.log(0.6)) / 2.0
    assert aged.log_loss.value == pytest.approx(expected_age_loss)
    assert full.log_loss.value != aged.log_loss.value


def test_three_group_mapping_fixture_for_independent_integration() -> None:
    """Scores -1, 0, 1 with 1/5, 1/3 and 1/2 events.

    Group logits lie on intercept -ln(2) and slope ln(2):
    logit(1/5) = -2 ln(2), logit(1/3) = -ln(2), logit(1/2) = 0.
    Apply without importing a calibrator: stage these group probabilities on
    later resolved loans and read B's diagnostic intercept/slope, which should
    recover a near-zero intercept and unit slope. A can fit the same grouped
    scores independently and compare staged probabilities with 0.2, 1/3, 0.5.
    """
    intercept = -math.log(2.0)
    slope = math.log(2.0)
    assert intercept + slope * (-1.0) == pytest.approx(math.log(0.2 / 0.8))
    assert intercept + slope * 0.0 == pytest.approx(math.log((1.0 / 3.0) / (2.0 / 3.0)))
    assert intercept + slope * 1.0 == pytest.approx(0.0)
    loans = []
    predictions: dict[str, tuple[float, float]] = {}
    for index in range(5):
        loan_id = f"G1{index}"
        state = "E" if index == 0 else "N"
        loans.append((loan_id, MONTH_A, state, "true"))
        predictions[loan_id] = (-1.0, 0.2)
    for index in range(3):
        loan_id = f"G2{index}"
        state = "E" if index == 0 else "N"
        loans.append((loan_id, MONTH_A, state, "true"))
        predictions[loan_id] = (0.0, 1.0 / 3.0)
    for index in range(2):
        loan_id = f"G3{index}"
        state = "E" if index == 0 else "N"
        loans.append((loan_id, MONTH_A, state, "true"))
        predictions[loan_id] = (1.0, 0.5)
    tables = _tables(loans)
    access = BenchmarkAccess(TemporalReader(tables))
    store = PredictionStore()
    candidate = _candidate()
    scored, fit, staged = _stage_month(access, store, candidate, MONTH_A, predictions)
    result = assess_month(
        _later(access, store, candidate, MONTH_A, fit), scored.keys, staged_rows=staged
    )
    assert result.support.n_resolved == 10
    assert result.support.n_events == 3
    assert result.observed_event_rate.value == pytest.approx(0.3)
    assert result.predicted_event_rate.value == pytest.approx(0.3)
    assert result.calibration_in_the_large.available is True
    assert result.calibration_in_the_large.intercept == pytest.approx(0.0, abs=1e-8)
    assert result.calibration_in_the_large.slope == 1.0
    assert result.calibration_intercept_slope.available is True
    assert result.calibration_intercept_slope.intercept == pytest.approx(0.0, abs=1e-6)
    assert result.calibration_intercept_slope.slope == pytest.approx(1.0, abs=1e-6)
    frozen = tuple(row.predicted_probability for row in staged)
    assess_month(_later(access, store, candidate, MONTH_A, fit), scored.keys, staged_rows=staged)
    assert tuple(row.predicted_probability for row in staged) == frozen


def test_separation_and_undefined_denominators_are_flagged() -> None:
    tables = _tables(
        [
            ("C1", MONTH_A, "N", "true"),
            ("C2", MONTH_A, "N", "true"),
            ("C3", MONTH_A, "E", "true"),
        ]
    )
    access = BenchmarkAccess(TemporalReader(tables))
    store = PredictionStore()
    candidate = _candidate()
    scored, fit, staged = _stage_month(
        access,
        store,
        candidate,
        MONTH_A,
        {"C1": (-2.0, 0.1), "C2": (-1.0, 0.2), "C3": (2.0, 0.9)},
    )
    result = assess_month(
        _later(access, store, candidate, MONTH_A, fit), scored.keys, staged_rows=staged
    )
    assert result.calibration_intercept_slope.available is False
    assert result.calibration_intercept_slope.reason in {"separation", "quasi_separation"}
    assert result.calibration_intercept_slope.slope is None


def test_raw_assessment_without_staged_probabilities_fails_explicitly() -> None:
    tables = _tables([("L1", MONTH_A, "N", "true")])
    access = BenchmarkAccess(TemporalReader(tables))
    store = PredictionStore()
    candidate = _candidate()
    scored = access.monthly_scoring(MONTH_A)
    raw_fit = _fit(candidate, 2015, mapping_variant="raw")
    records = (
        MarginRecord(
            key=prediction_key_from_fit(
                raw_fit, decision_month=MONTH_A, loan_identifier="L1"
            ),
            raw_margin=0.0,
        ),
    )
    store.stage(
        records,
        scored.keys,
        lineage=access.lineage,
        candidate=candidate,
        update_year=2015,
        scoring_month=MONTH_A,
        mapping_variant="raw",
        calibration_scenario="resolved_only",
        source_launch=scored.source_launch,
        fit=raw_fit,
    )
    batch = access.later_assessment(
        store,
        candidate=candidate,
        scoring_month=MONTH_A,
        mapping_variant="raw",
        calibration_scenario="resolved_only",
        assessment_cutoff=CUTOFF,
        fit=raw_fit,
    )
    assert "predicted_probability" not in batch.predictions[0]
    with pytest.raises(MetricsError, match="safeguarded probability"):
        assess_month(batch, scored.keys)
    with pytest.raises(MetricsError, match="do not include safeguarded probabilities"):
        assess_month(batch, scored.keys, staged_rows=records)


def test_assessment_rejects_unsafeguarded_endpoint_after_m21_staging() -> None:
    tables = _tables([("L1", MONTH_A, "N", "true")])
    access = BenchmarkAccess(TemporalReader(tables))
    store = PredictionStore()
    candidate = _candidate()
    scored, fit, staged = _stage_month(
        access, store, candidate, MONTH_A, {"L1": (0.0, 0.0)}
    )
    batch = _later(access, store, candidate, MONTH_A, fit)
    assert batch.predictions[0]["predicted_probability"] == 0.0
    with pytest.raises(MetricsError, match="unsafeguarded"):
        assess_month(batch, scored.keys, staged_rows=staged)


def test_original_margin_ties_are_counted() -> None:
    tables = _tables(
        [
            ("E1", MONTH_A, "N", "true"),
            ("E2", MONTH_A, "E", "true"),
        ]
    )
    access = BenchmarkAccess(TemporalReader(tables))
    store = PredictionStore()
    candidate = _candidate()
    scored, fit, staged = _stage_month(
        access,
        store,
        candidate,
        MONTH_A,
        {"E1": (0.5, 0.4), "E2": (0.5, 0.4)},
    )
    result = assess_month(
        _later(access, store, candidate, MONTH_A, fit), scored.keys, staged_rows=staged
    )
    assert result.ordering.n_original_margin_ties == 1
    assert result.auc.value == pytest.approx(0.5)
