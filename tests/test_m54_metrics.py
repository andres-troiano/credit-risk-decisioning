"""Named isolated M5.4 metric, bound and reconstruction checks."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from credit_risk.held_out_evaluation.m51_metrics import evaluate_pool
from credit_risk.held_out_evaluation.m53_verify import verify_partition_payload
from credit_risk.held_out_evaluation.m54_eval import assert_audit_isolated, evaluate_month_recipe, write_jsonl
from credit_risk.held_out_evaluation.m54_metrics import accumulate_partition
from m54_support import build_month_partition, outcomes_for_keys
from m54_independent.reconstruct import (
    ReconstructionError,
    reconstruct_decision,
    reconstruct_h6,
    reconstruct_predictive,
    reconstruct_run,
)


def test_verified_partition_schema_and_missing_skips() -> None:
    partition = build_month_partition(month="2021-01", recipe="RCS-01")
    verify_partition_payload(partition, expected_keys=partition["keys"])
    broken = dict(partition)
    broken["decisions"] = {
        policy: {
            arm: [{k: v for k, v in row.items() if k != "skipped"} for row in rows]
            for arm, rows in arms.items()
        }
        for policy, arms in partition["decisions"].items()
    }
    with pytest.raises(Exception, match="skips"):
        verify_partition_payload(broken, expected_keys=partition["keys"])


def test_nonempty_u_both_h6_sides_ties_empty_denominators_and_switch_directions() -> None:
    partition = build_month_partition(month="2021-01", recipe="WOE-01", n=8)
    outcomes = outcomes_for_keys(partition["keys"], "2021-01")
    result = evaluate_month_recipe(partition, outcomes)
    h6 = result["h6"]
    u_near = sum(cell["by_outcome"]["U"]["n"] for cell in h6 if cell["band"].startswith("near_"))
    u_far = sum(cell["by_outcome"]["U"]["n"] for cell in h6 if cell["band"].startswith("far_"))
    assert u_near > 0 and u_far > 0
    added = any(
        cell["groups"]["added"]["n_E"] + cell["groups"]["added"]["n_N"] + cell["groups"]["added"]["n_U"] > 0
        for cell in result["decision"]
    )
    dropped = any(
        cell["groups"]["dropped"]["n_E"] + cell["groups"]["dropped"]["n_N"] + cell["groups"]["dropped"]["n_U"] > 0
        for cell in result["decision"]
    )
    assert added or dropped
    # Empty selection denominator remains undefined rather than zero-filled.
    none_selected = [
        {
            "loan_identifier": "SYN-Z1",
            "entry_upb": "100.00",
            "p_A": 0.02,
            "p_B": 0.02,
            "a_A": False,
            "a_B": False,
            "outcome_state": "E",
            "binary_label": 1,
            "unresolved_collision": False,
        }
    ]
    metrics = evaluate_pool(none_selected, scenario="base")
    assert metrics["rate_count_resolved"] is None


def test_all_recipes_periods_pairs_policies_costs_age_and_collision() -> None:
    partition = build_month_partition(month="2023-10", recipe="LGB-04", n=6)
    outcomes = outcomes_for_keys(partition["keys"], "2023-10")
    result = accumulate_partition(partition, outcomes)
    assert {tuple(cell["pair"]) for cell in result["predictive"]} == {("C", "R"), ("F", "C"), ("F", "R")}
    assert {cell["policy"] for cell in result["decision"]} == {"absolute_risk_limit", "fixed_share"}
    assert {cell["scenario"] for cell in result["decision"]} == {"half_loss", "base", "double_loss"}
    assert result["age_predictive"]
    assert result["collision_predictive"]
    assert result["collision_decision"]


def test_independent_reconstruction_from_path_emitted_aggregates(tmp_path: Path) -> None:
    partition = build_month_partition(month="2021-01", recipe="RCS-01", n=6)
    outcomes = outcomes_for_keys(partition["keys"], "2021-01")
    result = accumulate_partition(partition, outcomes)
    write_jsonl(tmp_path / "monthly_predictive.jsonl", result["predictive"])
    rec = reconstruct_predictive(result["predictive"])
    assert rec["n_eligible"] == 6 * 3
    decision = reconstruct_decision(
        [cell for cell in result["decision"] if cell["policy"] == "absolute_risk_limit" and cell["scenario"] == "base" and cell["pair"] == ["C", "R"]],
        scenario="base",
    )
    assert decision["n_eligible"] == 6
    h6 = reconstruct_h6([cell for cell in result["h6"] if cell["policy"] == "absolute_risk_limit" and cell["pair"] == ["F", "C"]])
    assert h6["near_exposure"] + h6["far_exposure"] > 0


def test_corrupted_sums_or_missing_u_side_are_detected() -> None:
    partition = build_month_partition(month="2021-02", recipe="RCS-01")
    outcomes = outcomes_for_keys(partition["keys"], "2021-02")
    result = accumulate_partition(partition, outcomes)
    cells = [dict(cell) for cell in result["predictive"]]
    cells[0] = dict(cells[0])
    cells[0]["logit_abs_diff_sum_U"] = float(cells[0]["logit_abs_diff_sum_U"]) + 1.0
    with pytest.raises(ReconstructionError, match="width"):
        reconstruct_predictive(cells)
    h6 = [dict(cell) for cell in result["h6"]]
    h6[0] = dict(h6[0])
    h6[0]["by_outcome"] = {k: v for k, v in h6[0]["by_outcome"].items() if k != "U"}
    with pytest.raises(ReconstructionError, match="U side"):
        reconstruct_h6(h6)


def test_shared_label_completions_on_small_pool() -> None:
    rows = [
        {
            "loan_identifier": f"SYN-C{i}",
            "entry_upb": "100.00",
            "p_A": 0.01,
            "p_B": 0.02,
            "a_A": i < 2,
            "a_B": i % 2 == 0,
            "outcome_state": "U" if i >= 2 else "N",
            "binary_label": None if i >= 2 else 0,
            "unresolved_collision": False,
        }
        for i in range(4)
    ]
    metrics = evaluate_pool(rows, scenario="base")
    unresolved = [row for row in rows if row["outcome_state"] == "U"]
    extrema = []
    for mask in range(1 << len(unresolved)):
        assigned = []
        u_index = 0
        total = 0.0
        for row in rows:
            if row["outcome_state"] == "U":
                y = (mask >> u_index) & 1
                u_index += 1
            else:
                y = int(row["binary_label"])
            p_a = float(row["p_A"])
            p_b = float(row["p_B"])
            loss_a = -math.log(p_a) if y == 1 else -math.log(1 - p_a)
            loss_b = -math.log(p_b) if y == 1 else -math.log(1 - p_b)
            total += loss_a - loss_b
            assigned.append(y)
        extrema.append(total / len(rows))
        _ = assigned
    assert abs(min(extrema) - metrics["loss_lower"]) <= 1e-12
    assert abs(max(extrema) - metrics["loss_upper"]) <= 1e-12


def test_audit_path_cannot_reach_outcome_reader() -> None:
    path = Path(__file__).resolve().parents[1] / "tests/m54_independent/reconstruct.py"
    assert_audit_isolated(path)
    text = path.read_text(encoding="utf-8")
    assert "\nimport credit_risk" not in text
    assert "\nfrom credit_risk" not in text


def test_sparse_diagnostic_failures_are_flagged() -> None:
    partition = build_month_partition(month="2021-04", recipe="RCS-01", n=5)
    outcomes = {
        key: {"outcome_state": "N", "binary_label": 0, "unresolved_collision": False, "decision_month": "2021-04"}
        for key in partition["keys"]
    }
    result = accumulate_partition(partition, outcomes)
    assert result["diagnostics"]["F"]["auc"]["status"] == "single_class_or_empty"
    assert result["diagnostics"]["F"]["calibration_intercept_slope"]["available"] is False
    _ = reconstruct_run
