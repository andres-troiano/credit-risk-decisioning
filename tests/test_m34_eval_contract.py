"""M3.4 evaluation-contract checks reused at the runner boundary."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "m33_independent"))

from credit_risk.temporal_robustness.m33_contract import MEAN_LOSS_ATOL
from credit_risk.temporal_robustness.m33_diagnostics import rolling_blocks
from credit_risk.temporal_robustness.m33_metrics import EvaluationError, evaluate_contrast, pair_strategy_rows, rows_from_paired_fixture
from fixtures import FIXTURES, HAND_CHECK_RECORDS, INVALID_STRATEGY_ROW_FIXTURES
from reference import evaluate_pair


def test_exported_metrics_match_independent_nonzero_and_group_fixtures() -> None:
    production = evaluate_contrast(
        pair_strategy_rows(rows_from_paired_fixture(FIXTURES["unequal_month_sizes"]["records"])),
        ("C", "R"),
    )
    independent = evaluate_pair(FIXTURES["unequal_month_sizes"]["records"], ("C", "R"))
    assert production["resolved_mean"]["available"] is True
    assert production["resolved_mean"]["value"] != 0
    assert abs(production["resolved_mean"]["value"] - independent["resolved_mean"]) <= MEAN_LOSS_ATOL
    assert abs(production["equal_month_resolved_mean"]["value"] - independent["equal_month_resolved_mean"]) <= MEAN_LOSS_ATOL

    grouped = evaluate_contrast(
        pair_strategy_rows(rows_from_paired_fixture(FIXTURES["missingness_and_age_partitions"]["records"])),
        ("C", "R"),
    )
    independent_groups = evaluate_pair(FIXTURES["missingness_and_age_partitions"]["records"], ("C", "R"))
    assert grouped["age_partition"]["reconciled"] is True
    assert grouped["dti_partition"]["reconciled"] is True
    assert abs(
        grouped["age_partition"]["groups"]["age_le_6"]["contribution_resolved_mean"]
        - independent_groups["age_groups"]["age_le_6"]["resolved_mean_share"]
    ) <= MEAN_LOSS_ATOL


def test_overlap_control_month_stays_launch_specific() -> None:
    records = FIXTURES["overlapping_control_maintenance_month"]["records"]
    launches = sorted({int(row["launch"]) for row in records})
    assert launches == [2008, 2010]
    for launch in launches:
        subset = [row for row in records if int(row["launch"]) == launch]
        production = evaluate_contrast(pair_strategy_rows(rows_from_paired_fixture(subset)), ("C", "R"))
        independent = evaluate_pair(subset, ("C", "R"))
        assert abs(production["resolved_mean"]["value"] - independent["resolved_mean"]) <= MEAN_LOSS_ATOL


def test_rolling_block_does_not_bridge_a_gap() -> None:
    monthly = [
        {"decision_month": "2010-01", "resolved_mean": 0.1},
        {"decision_month": "2010-02", "resolved_mean": 0.2},
        {"decision_month": "2010-03", "resolved_mean": None},
        {"decision_month": "2010-04", "resolved_mean": 0.3},
        {"decision_month": "2010-05", "resolved_mean": 0.4},
        {"decision_month": "2010-06", "resolved_mean": 0.5},
        {"decision_month": "2010-07", "resolved_mean": 0.6},
    ]
    blocks = rolling_blocks(monthly, length=3, value_key="resolved_mean")
    assert blocks["bridged_gaps"] is False
    assert all("2010-03" not in block["months"] for block in blocks["blocks"])
    assert blocks["n_valid_blocks"] < 5


def test_extra_strategy_rows_fail_before_compact_normalization() -> None:
    rows = rows_from_paired_fixture(HAND_CHECK_RECORDS)
    extra = dict(rows[0])
    extra["strategy"] = "X"
    rows.append(extra)
    with pytest.raises(EvaluationError, match="strategy is not declared"):
        pair_strategy_rows(rows)
    for spec in INVALID_STRATEGY_ROW_FIXTURES.values():
        with pytest.raises(EvaluationError):
            pair_strategy_rows(spec["rows"])
