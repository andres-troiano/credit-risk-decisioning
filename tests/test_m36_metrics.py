"""Joint delayed contrast arithmetic and the adversarial H example."""

from __future__ import annotations

import math

import pytest

from credit_risk.temporal_robustness.m36_metrics import (
    DelayEvaluationError,
    evaluate_joint_contrasts,
    first_post_launch_identity,
    loan_contrast,
    require_joint_row,
    spurious_g_interval_difference,
)


def _row(**kwargs):
    payload = {
        "loan_identifier": kwargs.get("loan_identifier", "L1"),
        "decision_month": kwargs.get("decision_month", "2011-01"),
        "launch": 2008,
        "recipe": "RCS-01",
        "F": kwargs.get("F", 0.3),
        "C3": kwargs["C3"],
        "R3": kwargs["R3"],
        "C15": kwargs["C15"],
        "R15": kwargs["R15"],
        "outcome_state": kwargs.get("outcome_state", "U"),
        "binary_label": kwargs.get("binary_label"),
    }
    return payload


def test_adversarial_h_is_constant_while_g_intervals_are_wide() -> None:
    rows = [_row(C3=0.6, R3=0.8, C15=0.2, R15=0.4)]
    summary = evaluate_joint_contrasts(rows)
    g3 = summary["contrasts"]["G3"]
    g15 = summary["contrasts"]["G15"]
    h = summary["contrasts"]["H"]
    parsed = require_joint_row(rows[0])
    assert g3["width"] > 0
    assert g15["width"] > 0
    assert abs(loan_contrast(parsed, "H", 0) - math.log(1.5)) <= 1e-12
    assert abs(loan_contrast(parsed, "H", 1) - math.log(1.5)) <= 1e-12
    assert abs(h["lower"] - math.log(1.5)) <= 1e-12
    assert abs(h["upper"] - math.log(1.5)) <= 1e-12
    assert h["width"] <= 1e-12
    spurious_lower, spurious_upper = spurious_g_interval_difference(g15, g3)
    assert spurious_lower < 0 < spurious_upper


def test_enumeration_cases_cover_required_shapes() -> None:
    opposite = evaluate_joint_contrasts(
        [
            _row(loan_identifier="A", C3=0.2, R3=0.8, C15=0.7, R15=0.3, outcome_state="U"),
            _row(loan_identifier="B", C3=0.8, R3=0.2, C15=0.3, R15=0.7, outcome_state="E", binary_label=1),
        ]
    )
    assert opposite["contrasts"]["H"]["n_unresolved"] == 1
    all_u = evaluate_joint_contrasts(
        [
            _row(loan_identifier="A", C3=0.4, R3=0.5, C15=0.4, R15=0.5),
            _row(loan_identifier="B", C3=0.6, R3=0.2, C15=0.1, R15=0.9),
        ]
    )
    assert all_u["contrasts"]["G3"]["resolved_mean"] is None
    none_u = evaluate_joint_contrasts(
        [_row(C3=0.2, R3=0.3, C15=0.25, R15=0.28, outcome_state="N", binary_label=0)]
    )
    assert none_u["contrasts"]["H"]["width"] == 0
    empty = evaluate_joint_contrasts([])
    assert empty["contrasts"]["H"]["interval_class"] == "undefined"
    unequal = evaluate_joint_contrasts(
        [
            _row(loan_identifier="A", decision_month="2011-01", C3=0.2, R3=0.4, C15=0.3, R15=0.5, outcome_state="E", binary_label=1),
            _row(loan_identifier="B", decision_month="2011-02", C3=0.2, R3=0.4, C15=0.3, R15=0.5, outcome_state="N", binary_label=0),
            _row(loan_identifier="C", decision_month="2011-02", C3=0.3, R3=0.3, C15=0.3, R15=0.3, outcome_state="U"),
        ]
    )
    assert unequal["equal_month"]["H"]["resolved_months"] == ["2011-01", "2011-02"]
    near = evaluate_joint_contrasts(
        [_row(C3=1e-12, R3=1 - 1e-12, C15=1e-12, R15=1 - 1e-12, outcome_state="U")]
    )
    assert near["contrasts"]["H"]["width"] <= 1e-12
    identical = evaluate_joint_contrasts(
        [_row(C3=0.4, R3=0.4, C15=0.4, R15=0.4, outcome_state="U")]
    )
    assert identical["contrasts"]["H"]["width"] <= 1e-12


def test_first_post_launch_h_bounds() -> None:
    rows = [
        _row(loan_identifier="A", F=0.35, C3=0.2, R3=0.4, C15=0.35, R15=0.35, outcome_state="E", binary_label=1),
        _row(loan_identifier="B", F=0.35, C3=0.25, R3=0.45, C15=0.35, R15=0.35, outcome_state="U"),
    ]
    summary = first_post_launch_identity(rows)
    g3 = summary["contrasts"]["G3"]
    h = summary["contrasts"]["H"]
    assert abs(h["lower"] + g3["upper"]) <= 1e-12
    assert abs(h["upper"] + g3["lower"]) <= 1e-12


def test_null_unresolved_is_distinct_from_absent_outcome() -> None:
    with pytest.raises(DelayEvaluationError, match="absent outcome"):
        require_joint_row(_row(C3=0.2, R3=0.3, C15=0.2, R15=0.3, outcome_state="", binary_label=None))
    parsed = require_joint_row(_row(C3=0.2, R3=0.3, C15=0.2, R15=0.3, outcome_state="U", binary_label=None))
    assert parsed["binary_label"] is None
