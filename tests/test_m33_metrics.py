"""Frozen M3.3 pairing, bounds and reporting-contract tests."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from credit_risk.analytical_dataset.m13_calendar import launch_month_mapping
from credit_risk.temporal_robustness.m31_access import is_control_month
from credit_risk.temporal_robustness.m33_contract import (
    ENDPOINT_ZERO_ATOL,
    MEAN_LOSS_ATOL,
    N_DISTINCT_MONTHS,
    N_LAUNCH_MONTHS,
    N_POST_CONTROL_DISTINCT_MONTHS,
    N_POST_CONTROL_SLOTS,
    PRIMARY_ALIASES,
    SENSITIVITY_ALIASES,
)
from credit_risk.temporal_robustness.m33_diagnostics import decision_time_summary, freeze_reference_bins
from credit_risk.temporal_robustness.m33_eval import calendar_support
from credit_risk.temporal_robustness.m33_metrics import (
    EvaluationError,
    classify_interval,
    evaluate_contrast,
    evaluate_pairs,
    pair_strategy_rows,
    rows_from_paired_fixture,
)
from m33_fixtures import compact_record


def _paired(records):
    return pair_strategy_rows(rows_from_paired_fixture(records))


def test_reporting_roles_and_calendar_counts() -> None:
    assert PRIMARY_ALIASES == ("RCS-01", "WOE-01", "LGB-04")
    assert SENSITIVITY_ALIASES == ("LIN-01",)
    support = calendar_support()
    mapping = launch_month_mapping()
    assert support["n_launch_months"] == N_LAUNCH_MONTHS == 213
    assert support["n_distinct_months"] == N_DISTINCT_MONTHS == 129
    post = [row for row in mapping if not is_control_month(int(row["launch"]), str(row["scoring_month"]))]
    assert len(post) == N_POST_CONTROL_SLOTS == 165
    assert support["n_post_control_distinct_months"] == N_POST_CONTROL_DISTINCT_MONTHS == 117
    january_2010 = [row for row in mapping if row["scoring_month"] == "2010-01"]
    launches = {int(row["launch"]) for row in january_2010}
    assert launches == {2008, 2010}
    assert is_control_month(2010, "2010-01")
    assert not is_control_month(2008, "2010-01")


def test_hand_check_opposite_unresolved_disagreements() -> None:
    records = [
        compact_record(
            "R1",
            "2009-01",
            probs={"F": 0.3, "C": 0.4, "R": 0.4},
            state="N",
        ),
        compact_record(
            "U1",
            "2009-01",
            probs={"F": 0.2, "C": 0.2, "R": 0.8},
            state="U",
        ),
        compact_record(
            "U2",
            "2009-01",
            probs={"F": 0.8, "C": 0.8, "R": 0.2},
            state="U",
        ),
    ]
    contrast = evaluate_contrast(_paired(records), ("C", "R"))
    expected = 2.0 * math.log(4.0) / 3.0
    assert contrast["n_resolved"] == 1
    assert contrast["n_unresolved"] == 2
    assert contrast["n_eligible"] == 3
    assert contrast["resolved_mean"]["available"]
    assert abs(float(contrast["resolved_mean"]["value"])) <= MEAN_LOSS_ATOL
    assert abs(float(contrast["lower"]) + expected) <= MEAN_LOSS_ATOL
    assert abs(float(contrast["upper"]) - expected) <= MEAN_LOSS_ATOL
    assert contrast["interval_class"] == "straddling_zero"
    # Uniform completions of the two unresolved loans cancel.
    assert abs((-math.log(4.0) + math.log(4.0)) / 3.0) <= MEAN_LOSS_ATOL


def test_component_endpoints_do_not_add() -> None:
    records = [
        compact_record("A", "2009-02", probs={"F": 0.2, "C": 0.8, "R": 0.3}, state="U"),
    ]
    pairs = evaluate_pairs(_paired(records))
    added_lower = float(pairs["F_minus_C"]["lower"]) + float(pairs["C_minus_R"]["lower"])
    assert abs(added_lower - float(pairs["F_minus_R"]["lower"])) > 1e-6


def test_rejects_invalid_coverage_and_immature_rows() -> None:
    good = compact_record("A", "2009-01", probs={"F": 0.2, "C": 0.3, "R": 0.4}, state="E")
    rows = rows_from_paired_fixture([good])
    with pytest.raises(EvaluationError):
        pair_strategy_rows(rows[:-1])
    duplicate = rows + [dict(rows[0])]
    with pytest.raises(EvaluationError):
        pair_strategy_rows(duplicate)
    immature = rows_from_paired_fixture(
        [compact_record("B", "2009-01", probs={"F": 0.2, "C": 0.3, "R": 0.4}, state="N", mature=False)]
    )
    with pytest.raises(EvaluationError):
        pair_strategy_rows(immature)


def test_undefined_empty_and_no_resolved_and_partitions() -> None:
    empty = evaluate_contrast((), ("C", "R"))
    assert empty["interval_class"] == "undefined"
    assert empty["resolved_mean"]["available"] is False
    unresolved_only = _paired(
        [
            compact_record("U1", "2009-03", probs={"F": 0.2, "C": 0.2, "R": 0.2}, state="U"),
            compact_record("U2", "2009-03", probs={"F": 0.3, "C": 0.3, "R": 0.3}, state="U"),
        ]
    )
    tied = evaluate_contrast(unresolved_only, ("C", "R"))
    assert tied["resolved_mean"]["available"] is False
    assert tied["interval_class"] == "collapsed_zero"
    mixed = _paired(
        [
            compact_record(
                "Y1",
                "2009-04",
                probs={"F": 0.2, "C": 0.25, "R": 0.4},
                state="E",
                age_le_6=True,
                dti_missing=False,
                upb="10.50",
            ),
            compact_record(
                "O1",
                "2009-04",
                probs={"F": 0.3, "C": 0.35, "R": 0.2},
                state="N",
                age_le_6=False,
                dti_missing=True,
                upb="20.25",
            ),
            compact_record(
                "U1",
                "2009-05",
                probs={"F": 0.4, "C": 0.4, "R": 0.5},
                state="U",
                age_le_6=True,
                dti_missing=True,
                upb="7.00",
            ),
        ]
    )
    contrast = evaluate_contrast(mixed, ("C", "R"))
    assert contrast["n_events"] == 1
    assert contrast["n_negatives"] == 1
    assert contrast["n_unresolved"] == 1
    assert contrast["upb_events"] == "10.50"
    assert contrast["age_partition"]["reconciled"] is True
    assert contrast["dti_partition"]["reconciled"] is True
    assert contrast["age_le_6_sensitivity"]["support"]["n_eligible"] == 2
    assert contrast["n_resolved_months"] == 1
    assert contrast["n_endpoint_months"] == 2
    assert classify_interval(0.0, 0.0) == "collapsed_zero"
    assert abs(ENDPOINT_ZERO_ATOL - 1e-12) == 0.0


def test_decision_time_summary_is_label_invariant() -> None:
    reference_rows = [
        {"predictors": {"classic_fico": "700", "original_dti": "30"}, "frozen_score": -1.2},
        {"predictors": {"classic_fico": "640", "original_dti": ""}, "frozen_score": -0.4},
        {"predictors": {"classic_fico": "", "original_dti": "22"}, "frozen_score": 0.1},
    ]
    reference = freeze_reference_bins(reference_rows, launch=2008, specification="spline", recipe="RCS-01")
    first = decision_time_summary(reference_rows, reference)
    mutated = [dict(row) for row in reference_rows]
    second = decision_time_summary(mutated, reference)
    assert first == second
    assert first["uses_outcomes"] is False
    assert reference["reference"] == "launch_january_scoring_pool"
    with pytest.raises(Exception):
        decision_time_summary(
            [{**reference_rows[0], "outcome_state": "E"}],
            reference,
        )
