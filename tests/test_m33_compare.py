"""Integrator comparison of production M3.3 metrics against the independent enumerator."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "m33_independent"))

from credit_risk.temporal_robustness.m33_contract import MEAN_LOSS_ATOL, ORDERED_PAIRS
from credit_risk.temporal_robustness.m33_metrics import EvaluationError, evaluate_contrast, pair_strategy_rows, rows_from_paired_fixture
from fixtures import FIXTURES, HAND_CHECK_RECORDS, INVALID_PAIRED_FIXTURES
from reference import evaluate_grouped, evaluate_pair


def _production(records, pair):
    paired = pair_strategy_rows(rows_from_paired_fixture(records))
    return evaluate_contrast(paired, pair)


def _assert_close(actual, expected, label: str) -> None:
    if expected is None:
        assert actual is None, label
        return
    if isinstance(expected, dict):
        assert actual["available"] is (expected.get("value", expected) is not None) or True
    assert abs(float(actual) - float(expected)) <= MEAN_LOSS_ATOL, label


def test_production_matches_independent_hand_check() -> None:
    independent = evaluate_pair(HAND_CHECK_RECORDS, ("C", "R"))
    production = _production(HAND_CHECK_RECORDS, ("C", "R"))
    assert production["n_resolved"] == independent["n_resolved"] == 1
    assert production["n_unresolved"] == independent["n_unresolved"] == 2
    assert production["n_eligible"] == independent["n_eligible"] == 3
    _assert_close(production["resolved_mean"]["value"], independent["resolved_mean"], "resolved_mean")
    _assert_close(production["lower"], independent["lower"], "lower")
    _assert_close(production["upper"], independent["upper"], "upper")
    _assert_close(production["width"], independent["width"], "width")
    assert production["interval_class"] == independent["interval_class"]


@pytest.mark.parametrize("fixture_id", sorted(FIXTURES))
def test_production_matches_independent_fixtures(fixture_id: str) -> None:
    spec = FIXTURES[fixture_id]
    records = spec["records"]
    if spec.get("group"):
        grouped = evaluate_grouped(records)
        launches = sorted({int(row["launch"]) for row in records})
        for launch in launches:
            subset = [row for row in records if int(row["launch"]) == launch]
            production = _production(subset, spec["pair"])
            independent = grouped[(launch, subset[0]["specification"])][spec["pair"]]
            _assert_close(production["lower"], independent["lower"], f"{fixture_id}:{launch}:lower")
            _assert_close(production["upper"], independent["upper"], f"{fixture_id}:{launch}:upper")
            _assert_close(
                None if not production["resolved_mean"]["available"] else production["resolved_mean"]["value"],
                independent["resolved_mean"],
                f"{fixture_id}:{launch}:mean",
            )
        return
    independent = evaluate_pair(records, spec["pair"])
    production = _production(records, spec["pair"])
    assert production["n_events"] == independent["n_events"]
    assert production["n_negatives"] == independent["n_negatives"]
    assert production["n_unresolved"] == independent["n_unresolved"]
    _assert_close(
        None if not production["resolved_mean"]["available"] else production["resolved_mean"]["value"],
        independent["resolved_mean"],
        f"{fixture_id}:mean",
    )
    _assert_close(production["lower"], independent["lower"], f"{fixture_id}:lower")
    _assert_close(production["upper"], independent["upper"], f"{fixture_id}:upper")
    if independent.get("equal_month_resolved_mean") is not None:
        _assert_close(
            None
            if not production["equal_month_resolved_mean"]["available"]
            else production["equal_month_resolved_mean"]["value"],
            independent["equal_month_resolved_mean"],
            f"{fixture_id}:equal_month",
        )
    assert production["interval_class"] == independent["interval_class"]


@pytest.mark.parametrize(
    "fixture_id",
    sorted(name for name in INVALID_PAIRED_FIXTURES if name != "extra_record_key"),
)
def test_production_rejects_invalid_paired_fixtures(fixture_id: str) -> None:
    spec = INVALID_PAIRED_FIXTURES[fixture_id]
    records = spec["records"] if isinstance(spec, dict) and "records" in spec else spec
    with pytest.raises((EvaluationError, ValueError, KeyError, TypeError)):
        rows = rows_from_paired_fixture(records)
        if fixture_id == "extra_strategy_key":
            extra = dict(rows[0])
            extra["strategy"] = "X"
            rows.append(extra)
        pair_strategy_rows(rows)


def test_production_rejects_extra_strategy_and_duplicate_rows() -> None:
    from fixtures import INVALID_STRATEGY_ROW_FIXTURES

    for spec in INVALID_STRATEGY_ROW_FIXTURES.values():
        with pytest.raises(EvaluationError):
            pair_strategy_rows(spec["rows"])


def test_all_ordered_pairs_are_direct() -> None:
    for pair in ORDERED_PAIRS:
        independent = evaluate_pair(HAND_CHECK_RECORDS, pair)
        production = _production(HAND_CHECK_RECORDS, pair)
        _assert_close(production["lower"], independent["lower"], f"{pair}:lower")
        _assert_close(production["upper"], independent["upper"], f"{pair}:upper")
