"""Synthetic M2.4 mapping-fit tests. No private reports, archives or real tables."""

from __future__ import annotations

import math

import numpy as np
import pytest

from credit_risk.predictive_benchmark.m21_predictions import MappedPrediction, PredictionError
from credit_risk.predictive_benchmark.m24_calibration import (
    FAILURE_COMPLETE_SEPARATION,
    FAILURE_CONSTANT_SCORE,
    FAILURE_NONCONVERGENCE,
    FAILURE_NONPOSITIVE_SLOPE,
    FAILURE_ONE_CLASS,
    FAILURE_QUASI_SEPARATION,
    MAPPING_SETTINGS_VERSION,
    SAFEGUARD_EPS,
    SAFEGUARD_VERSION,
    CalibrationFitError,
    CalibrationRequestError,
    apply_primary_mapping,
    apply_raw_mapping,
    mapping_settings,
    require_m24_probability,
    sigmoid,
)
from credit_risk.predictive_benchmark.m24_calibration_fit import (
    classify_separation,
    fit_intercept_only,
    fit_primary_logistic,
    independent_intercept_only_offset,
)
from credit_risk.predictive_benchmark.m24_calibration_run import ranking_report


def _sigmoid_array(linear: np.ndarray) -> np.ndarray:
    values = np.empty_like(linear, dtype=np.float64)
    positive = linear >= 0.0
    values[positive] = 1.0 / (1.0 + np.exp(-linear[positive]))
    exp_neg = np.exp(linear[~positive])
    values[~positive] = exp_neg / (1.0 + exp_neg)
    return values


def test_settings_are_versioned_and_document_safeguard() -> None:
    settings = mapping_settings()
    assert settings["settings_version"] == MAPPING_SETTINGS_VERSION
    assert settings["safeguard_version"] == SAFEGUARD_VERSION
    assert settings["safeguard_eps"] == SAFEGUARD_EPS == 1e-12
    assert settings["safeguard_bounds"] == [1e-12, 1.0 - 1e-12]
    assert settings["penalty"] is None
    assert settings["event_count_gate"] is None
    assert settings["review_before_m25_freeze"] is True
    assert "constant" in settings["constant_score_note"]


def test_grouped_counts_recover_known_slope_and_intercept() -> None:
    true_intercept = -0.35
    true_slope = 1.25
    scores = np.array([-2.0, -1.0, 0.0, 0.0, 1.0, 2.0], dtype=np.float64)
    trials = np.array([40.0, 80.0, 50.0, 50.0, 80.0, 40.0], dtype=np.float64)
    events = trials * _sigmoid_array(true_intercept + true_slope * scores)
    fitted = fit_primary_logistic(scores, events, trials=trials)
    assert fitted.slope == pytest.approx(true_slope, abs=1e-8)
    assert fitted.intercept == pytest.approx(true_intercept, abs=1e-8)
    assert fitted.slope > 0.0
    assert fitted.diagnostics["used_penalized_m22_helper"] is False
    assert fitted.diagnostics["probability_logit_round_trip"] is False
    assert abs(fitted.diagnostics["intercept_score_equation"]) < 1e-8
    assert abs(fitted.diagnostics["slope_score_equation"]) < 1e-8
    assert fitted.uncertainty["defined"] is True
    offset = fit_intercept_only(scores, events, trials=trials)
    independent = independent_intercept_only_offset(scores, events, trials=trials)
    assert offset.slope == 1.0
    assert offset.intercept == pytest.approx(independent, abs=1e-8)
    probabilities = _sigmoid_array(offset.intercept + scores)
    assert abs(float(np.sum(trials * probabilities - events))) < 1e-8


def test_score_ties_extreme_margins_safeguard_and_ranking() -> None:
    scores = [-1.5, -1.5, -0.2, 0.0, 0.4, 1.25, 40.0, -40.0]
    labels = [0, 0, 1, 0, 1, 1, 1, 0]
    fitted = fit_primary_logistic(scores, labels)
    applied = [apply_primary_mapping(score, fitted.intercept, fitted.slope) for score in scores]
    raw = [apply_raw_mapping(score) for score in scores]
    assert applied[0].predicted_probability == applied[1].predicted_probability
    assert raw[-1].saturated or raw[-1].clipped
    assert raw[-2].saturated or raw[-2].clipped
    for row in applied + raw:
        assert SAFEGUARD_EPS <= row.predicted_probability <= 1.0 - SAFEGUARD_EPS
        require_m24_probability(row.predicted_probability)
    ranking = ranking_report(scores, [row.predicted_probability for row in applied])
    assert ranking["pre_existing_score_ties"] >= 1
    assert ranking["order_preserved"] is True
    assert ranking["reversals"] == 0
    distinct = ranking_report(
        [-1.5, 0.0, 1.25],
        [
            apply_primary_mapping(-1.5, fitted.intercept, fitted.slope).predicted_probability,
            apply_primary_mapping(0.0, fitted.intercept, fitted.slope).predicted_probability,
            apply_primary_mapping(1.25, fitted.intercept, fitted.slope).predicted_probability,
        ],
    )
    assert distinct["numerical_ties"] == 0
    assert distinct["order_preserved"] is True


def test_safeguard_rejects_unsafeguarded_endpoints_and_m21_still_accepts_unit_interval() -> None:
    with pytest.raises(CalibrationRequestError, match="unsafeguarded"):
        require_m24_probability(0.0)
    with pytest.raises(CalibrationRequestError, match="unsafeguarded"):
        require_m24_probability(1.0)
    with pytest.raises(CalibrationRequestError, match="not finite"):
        apply_raw_mapping(math.inf)
    from credit_risk.predictive_benchmark.m21_identity import (
        CandidateIdentity,
        DataLineage,
        VersionedSettings,
        make_artifact_ref,
    )
    from credit_risk.predictive_benchmark.m21_predictions import PredictionKey

    lineage = DataLineage(run_id="20261224T180000Z_full")
    candidate = CandidateIdentity(
        family="logistic",
        specification="spline",
        settings=VersionedSettings.from_mapping("m2.4-test", {"recipe": "safeguard"}),
        seed=1,
        lineage=lineage,
    )
    key = PredictionKey(
        lineage=lineage,
        candidate=candidate,
        update_year=2015,
        decision_month="2015-01",
        loan_identifier="SYN-1",
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
        base_ref=make_artifact_ref("base", "synthetic").token,
        mapping_ref=make_artifact_ref("mapping", "synthetic").token,
    )
    accepted = MappedPrediction(key=key, raw_margin=-40.0, predicted_probability=0.0)
    assert accepted.predicted_probability == 0.0
    with pytest.raises(PredictionError, match="invalid"):
        MappedPrediction(key=key, raw_margin=-40.0, predicted_probability=-0.1)


def test_one_class_constant_separated_and_negative_slope_are_model_failures() -> None:
    with pytest.raises(CalibrationFitError, match=FAILURE_ONE_CLASS) as one_class:
        fit_primary_logistic([0.1, 0.2, 0.3], [0, 0, 0])
    assert one_class.value.reason == FAILURE_ONE_CLASS
    with pytest.raises(CalibrationFitError) as constant:
        fit_primary_logistic([0.4, 0.4, 0.4, 0.4], [0, 1, 0, 1])
    assert constant.value.reason == FAILURE_CONSTANT_SCORE
    offset = fit_intercept_only([0.4, 0.4, 0.4, 0.4], [0, 1, 0, 1])
    assert offset.slope == 1.0
    assert math.isfinite(offset.intercept)
    with pytest.raises(CalibrationFitError) as complete:
        fit_primary_logistic([-1.0, -0.5, 0.5, 1.0], [0, 0, 1, 1])
    assert complete.value.reason == FAILURE_COMPLETE_SEPARATION
    with pytest.raises(CalibrationFitError) as quasi:
        fit_primary_logistic([-1.0, 0.0, 0.0, 1.0], [0, 0, 1, 1])
    assert quasi.value.reason == FAILURE_QUASI_SEPARATION
    assert classify_separation(
        np.array([-1.0, 0.0, 0.0, 1.0]),
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.ones(4),
    ) == FAILURE_QUASI_SEPARATION
    with pytest.raises(CalibrationFitError) as negative:
        fit_primary_logistic([-2.0, -1.0, -0.2, 0.0, 0.4, 1.0, 2.0], [1, 1, 0, 1, 0, 0, 0])
    assert negative.value.reason == FAILURE_NONPOSITIVE_SLOPE
    intercept = fit_intercept_only([-2.0, -1.0, -0.2, 0.0, 0.4, 1.0, 2.0], [1, 1, 0, 1, 0, 0, 0])
    assert math.isfinite(intercept.intercept)


def test_nonconvergence_and_malformed_requests_are_distinct() -> None:
    scores = [-2.0, -1.0, -0.3, 0.0, 0.4, 1.0, 2.0]
    labels = [0, 0, 1, 0, 1, 1, 1]
    with pytest.raises(CalibrationFitError) as failed:
        fit_primary_logistic(scores, labels, max_iter=1)
    assert failed.value.reason == FAILURE_NONCONVERGENCE
    with pytest.raises(CalibrationRequestError, match="aligned"):
        fit_primary_logistic(scores, labels[:-1])
    with pytest.raises(CalibrationRequestError, match="non-finite"):
        fit_primary_logistic([0.1, math.nan, 0.3, 0.4], [0, 1, 0, 1])
    with pytest.raises(CalibrationRequestError, match="binary"):
        fit_primary_logistic([0.1, 0.2, 0.3, 0.4], [0, 1, 0, 2])
    recovered = fit_primary_logistic(scores, labels)
    assert recovered.slope > 0.0
    assert sigmoid(0.0) == pytest.approx(0.5)


def _exhaustive_ranking(margins, probabilities):
    pre_existing_ties = 0
    numerical_ties = 0
    reversals = 0
    for i in range(len(margins)):
        require_m24_probability(probabilities[i])
        for j in range(i + 1, len(margins)):
            left_margin = float(margins[i])
            right_margin = float(margins[j])
            left_p = float(probabilities[i])
            right_p = float(probabilities[j])
            if left_margin == right_margin:
                pre_existing_ties += 1
                if left_p != right_p:
                    reversals += 1
                continue
            if left_p == right_p:
                numerical_ties += 1
            ordered = (left_margin < right_margin and left_p <= right_p) or (
                left_margin > right_margin and left_p >= right_p
            )
            if not ordered:
                reversals += 1
    return {
        "pre_existing_score_ties": pre_existing_ties,
        "numerical_ties": numerical_ties,
        "reversals": reversals,
        "order_preserved": reversals == 0,
    }


def test_ranking_report_matches_exhaustive_pair_counts() -> None:
    scores = [-1.5, -1.5, -0.2, 0.0, 0.4, 1.25, 40.0, -40.0]
    labels = [0, 0, 1, 0, 1, 1, 1, 0]
    fitted = fit_primary_logistic(scores, labels)
    applied = [apply_primary_mapping(score, fitted.intercept, fitted.slope).predicted_probability for score in scores]
    assert ranking_report(scores, applied) == _exhaustive_ranking(scores, applied)

    collapsed = [
        apply_primary_mapping(30.0, 0.0, 1.0).predicted_probability,
        apply_primary_mapping(40.0, 0.0, 1.0).predicted_probability,
        apply_primary_mapping(-1.0, 0.0, 1.0).predicted_probability,
    ]
    assert collapsed[0] == collapsed[1]
    assert ranking_report([30.0, 40.0, -1.0], collapsed) == _exhaustive_ranking([30.0, 40.0, -1.0], collapsed)
    assert ranking_report([30.0, 40.0, -1.0], collapsed)["numerical_ties"] >= 1

    reversed_probs = [0.6, 0.4, 0.4, 0.8]
    reversed_margins = [0.0, 1.0, 1.0, -1.0]
    report = ranking_report(reversed_margins, reversed_probs)
    assert report == _exhaustive_ranking(reversed_margins, reversed_probs)
    assert report["reversals"] > 0
    assert report["pre_existing_score_ties"] == 1

    rng = np.random.default_rng(7)
    for _ in range(25):
        n = int(rng.integers(2, 40))
        margins = rng.normal(size=n)
        margins[: max(1, n // 5)] = margins[0]
        probabilities = [
            apply_primary_mapping(float(margin), 0.05, 1.1).predicted_probability for margin in margins
        ]
        order = rng.permutation(n)
        shuffled_margins = [float(margins[i]) for i in order]
        shuffled_probs = [probabilities[i] for i in order]
        assert ranking_report(shuffled_margins, shuffled_probs) == _exhaustive_ranking(
            shuffled_margins, shuffled_probs
        )
        january = ranking_report(shuffled_margins[: n // 2], shuffled_probs[: n // 2])
        february = ranking_report(shuffled_margins[n // 2 :], shuffled_probs[n // 2 :])
        assert january == _exhaustive_ranking(shuffled_margins[: n // 2], shuffled_probs[: n // 2])
        assert february == _exhaustive_ranking(shuffled_margins[n // 2 :], shuffled_probs[n // 2 :])

    with pytest.raises(CalibrationRequestError, match="aligned"):
        ranking_report([0.0, 1.0], [0.4])
    with pytest.raises(CalibrationRequestError, match="unsafeguarded"):
        ranking_report([0.0, 1.0], [0.4, 1.0])
    with pytest.raises(CalibrationRequestError, match="not finite"):
        ranking_report([0.0], [math.nan])
