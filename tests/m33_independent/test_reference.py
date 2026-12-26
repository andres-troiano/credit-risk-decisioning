"""Self-checks for the independent M3.3 enumeration reference.

These tests do not import production evaluation modules. They compare the
enumerator to hand formulas stored with the fixtures.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fixtures as independent_fixtures
from fixtures import (
    FIXTURES,
    HAND_CHECK_LOWER,
    HAND_CHECK_UPPER,
    HAND_CHECK_RECORDS,
    INVALID_PAIRED_FIXTURES,
    INVALID_STRATEGY_ROW_FIXTURES,
    LN4,
    SKIPPED_UPDATE_RECORDS,
)
from reference import (
    ATOL,
    ORDERED_PAIRS,
    closed_form_bounds,
    evaluate_grouped,
    evaluate_pair,
    evaluate_pool,
    interval_class,
    join_strategy_rows,
    paired_diff,
)


INDEPENDENT_DIR = Path(__file__).resolve().parent
BANNED_IMPORT_PREFIXES = (
    "credit_risk.m33_metrics",
    "credit_risk.m33_eval",
    "credit_risk.m33_diagnostics",
    "credit_risk.m33_join",
    "credit_risk.m24_metrics",
)

VALID_FIXTURE_IDS = [
    name
    for name, spec in FIXTURES.items()
    if "expected" in spec
]


def _approx(value: float) -> float:
    return pytest.approx(value, abs=ATOL, rel=0.0)


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def _assert_numeric_fields(actual: dict, expected: dict) -> None:
    for key, wanted in expected.items():
        if key in {"age_groups", "dti_groups", "uniform_completion_means", "recipes"}:
            continue
        observed = actual[key]
        if wanted is None:
            assert observed is None, key
        elif isinstance(wanted, float):
            assert observed == _approx(wanted), key
        elif isinstance(wanted, tuple) and wanted and isinstance(wanted[0], str):
            assert observed == wanted, key
        else:
            assert observed == wanted, key


def test_independent_sources_do_not_import_production_eval() -> None:
    for filename in ("reference.py", "fixtures.py", "test_reference.py"):
        imported = _imported_modules(INDEPENDENT_DIR / filename)
        for name in imported:
            for banned in BANNED_IMPORT_PREFIXES:
                assert name != banned
                assert not name.startswith(banned + ".")


def test_hand_check_interval_and_uniform_completions() -> None:
    result = evaluate_pair(HAND_CHECK_RECORDS, ("C", "R"))
    assert result["n_resolved"] == 1
    assert result["n_unresolved"] == 2
    assert result["n_eligible"] == 3
    assert result["resolved_sum"] == _approx(0.0)
    assert result["resolved_mean"] == _approx(0.0)
    assert result["lower"] == _approx(HAND_CHECK_LOWER)
    assert result["upper"] == _approx(HAND_CHECK_UPPER)
    assert result["width"] == _approx(4.0 * LN4 / 3.0)
    assert result["interval_class"] == "straddling_zero"
    assert HAND_CHECK_LOWER == pytest.approx(-2.0 * math.log(4.0) / 3.0, abs=ATOL)
    assert HAND_CHECK_UPPER == pytest.approx(2.0 * math.log(4.0) / 3.0, abs=ATOL)

    completions = {item["bits"]: item["mean"] for item in result["completions"]}
    assert completions[(0, 0)] == _approx(0.0)
    assert completions[(1, 1)] == _approx(0.0)
    assert completions[(1, 0)] == _approx(HAND_CHECK_LOWER)
    assert completions[(0, 1)] == _approx(HAND_CHECK_UPPER)
    assert min(completions.values()) == _approx(HAND_CHECK_LOWER)
    assert max(completions.values()) == _approx(HAND_CHECK_UPPER)


def test_hand_check_enumeration_matches_closed_form() -> None:
    result = evaluate_pair(HAND_CHECK_RECORDS, ("C", "R"))
    closed = closed_form_bounds(HAND_CHECK_RECORDS, ("C", "R"))
    assert result["lower"] == _approx(closed["lower"])
    assert result["upper"] == _approx(closed["upper"])
    assert result["width"] == _approx(result["width_from_logits"])


@pytest.mark.parametrize("fixture_id", VALID_FIXTURE_IDS)
def test_fixture_expectations(fixture_id: str) -> None:
    spec = FIXTURES[fixture_id]
    result = evaluate_pair(spec["records"], spec["pair"])
    _assert_numeric_fields(result, spec["expected"])
    if result["width"] is not None and result["width_from_logits"] is not None:
        assert result["width"] == _approx(result["width_from_logits"])
    if result["n_eligible"] > 0:
        closed = result["closed_form"]
        assert result["lower"] == _approx(closed["lower"])
        assert result["upper"] == _approx(closed["upper"])


def test_empty_pool_has_no_invented_denominators() -> None:
    result = evaluate_pair([], ("C", "R"))
    assert result["interval_class"] == "undefined"
    assert result["undefined_reason"] == "no_eligible_loans"
    assert result["equal_month_resolved_mean"] is None
    assert result["equal_month_lower"] is None
    assert result["equal_month_upper"] is None
    assert result["completions"] is None or result["completions"] == []


def test_component_endpoints_do_not_add() -> None:
    spec = FIXTURES["component_endpoints_do_not_add"]
    pool = evaluate_pool(spec["records"])
    expected = spec["component_expected"]
    for pair, bounds in expected.items():
        assert pool[pair]["lower"] == _approx(bounds["lower"])
        assert pool[pair]["upper"] == _approx(bounds["upper"])
    summed_lower = pool[("F", "C")]["lower"] + pool[("C", "R")]["lower"]
    summed_upper = pool[("F", "C")]["upper"] + pool[("C", "R")]["upper"]
    assert abs(pool[("F", "R")]["lower"] - summed_lower) > ATOL
    assert abs(pool[("F", "R")]["upper"] - summed_upper) > ATOL


def test_missingness_and_age_partitions_reconcile() -> None:
    spec = FIXTURES["missingness_and_age_partitions"]
    result = evaluate_pair(spec["records"], spec["pair"])
    for family, expected_groups in (
        ("age_groups", spec["expected"]["age_groups"]),
        ("dti_groups", spec["expected"]["dti_groups"]),
    ):
        actual_groups = result[family]
        for name, expected in expected_groups.items():
            actual = actual_groups[name]
            for key, wanted in expected.items():
                if isinstance(wanted, float):
                    assert actual[key] == _approx(wanted), f"{family}.{name}.{key}"
                else:
                    assert actual[key] == wanted, f"{family}.{name}.{key}"
        resolved_parts = [group["resolved_sum"] for group in actual_groups.values()]
        lower_parts = [group["numerator_lower"] for group in actual_groups.values()]
        upper_parts = [group["numerator_upper"] for group in actual_groups.values()]
        assert sum(resolved_parts) == _approx(result["resolved_sum"])
        assert sum(lower_parts) / result["n_eligible"] == _approx(result["lower"])
        assert sum(upper_parts) / result["n_eligible"] == _approx(result["upper"])
        share_sum = sum(group["resolved_mean_share"] for group in actual_groups.values())
        assert share_sum == _approx(result["resolved_mean"])


def test_overlapping_control_maintenance_month_keeps_launches_separate() -> None:
    spec = FIXTURES["overlapping_control_maintenance_month"]
    with pytest.raises(ValueError, match="mixed launch"):
        evaluate_pair(spec["records"], spec["pair"])
    grouped = evaluate_grouped(spec["records"])
    assert set(grouped) == {(2008, "primary"), (2010, "primary")}
    for key, expected in spec["expected_groups"].items():
        actual = grouped[key][spec["pair"]]
        _assert_numeric_fields(actual, expected)
        assert actual["n_eligible"] == 1
    pooled_events = sum(
        grouped[key][spec["pair"]]["n_events"] for key in grouped
    )
    assert pooled_events == 1
    assert grouped[(2008, "primary")][spec["pair"]]["n_events"] == 1
    assert grouped[(2010, "primary")][spec["pair"]]["n_negatives"] == 1


def test_skipped_update_is_not_dropped() -> None:
    result = evaluate_pair(SKIPPED_UPDATE_RECORDS, ("C", "R"))
    recipes = tuple(record["recipe"] for record in SKIPPED_UPDATE_RECORDS)
    assert recipes == ("refit", "carry_forward", "refit")
    assert result["n_eligible"] == 3
    assert result["n_endpoint_months"] == 3
    assert result["endpoint_months"] == ("2010-02", "2010-03", "2010-04")
    assert "2010-03" in result["resolved_months"]
    assert result["resolved_mean"] == _approx(math.log(2.0) / 3.0)


@pytest.mark.parametrize("fixture_id", sorted(INVALID_PAIRED_FIXTURES))
def test_invalid_paired_records_raise(fixture_id: str) -> None:
    spec = INVALID_PAIRED_FIXTURES[fixture_id]
    with pytest.raises(ValueError, match=spec["match"]):
        evaluate_pair(spec["records"], spec["pair"])


@pytest.mark.parametrize("fixture_id", sorted(INVALID_STRATEGY_ROW_FIXTURES))
def test_invalid_strategy_rows_raise(fixture_id: str) -> None:
    spec = INVALID_STRATEGY_ROW_FIXTURES[fixture_id]
    with pytest.raises(ValueError, match=spec["match"]):
        join_strategy_rows(spec["rows"])


def test_equal_month_extrema_match_average_of_monthly_enumeration() -> None:
    spec = FIXTURES["unequal_month_sizes"]
    result = evaluate_pair(spec["records"], spec["pair"])
    completions = result["completions"]
    assert completions is not None
    equal_month_means = [item["equal_month_mean"] for item in completions]
    assert min(equal_month_means) == _approx(result["equal_month_lower"])
    assert max(equal_month_means) == _approx(result["equal_month_upper"])
    assert result["resolved_mean"] == _approx(3.0 * math.log(2.0) / 4.0)
    assert result["equal_month_resolved_mean"] == _approx(math.log(2.0) / 2.0)
    assert result["resolved_mean"] != _approx(result["equal_month_resolved_mean"])


def test_interval_class_edges() -> None:
    assert interval_class(None, None) == "undefined"
    assert interval_class(0.0, 0.0) == "collapsed_zero"
    assert interval_class(ATOL / 2.0, ATOL / 2.0) == "collapsed_zero"
    assert interval_class(1e-6, 2e-6) == "strictly_positive"
    assert interval_class(-2e-6, -1e-6) == "strictly_negative"
    assert interval_class(0.0, 1e-6) == "touching_zero"
    assert interval_class(-1e-6, 0.0) == "touching_zero"
    assert interval_class(-1e-6, 1e-6) == "straddling_zero"


def test_width_identity_on_hand_check() -> None:
    result = evaluate_pair(HAND_CHECK_RECORDS, ("C", "R"))
    width_from_diffs = 0.0
    for record in HAND_CHECK_RECORDS:
        if record["outcome_state"] != "U":
            continue
        d0 = paired_diff(record["strategy_probs"]["C"], record["strategy_probs"]["R"], 0)
        d1 = paired_diff(record["strategy_probs"]["C"], record["strategy_probs"]["R"], 1)
        width_from_diffs += abs(d1 - d0)
    assert result["width"] == _approx(width_from_diffs / 3.0)
    assert result["width_from_logits"] == _approx(width_from_diffs / 3.0)


def test_only_unresolved_has_undefined_resolved_mean() -> None:
    result = evaluate_pair(FIXTURES["only_unresolved"]["records"], ("C", "R"))
    assert result["resolved_mean"] is None
    assert result["n_resolved"] == 0
    assert result["lower"] is not None
    assert result["equal_month_resolved_mean"] is None
    assert result["equal_month_lower"] == _approx(-LN4)
    assert result["equal_month_upper"] == _approx(LN4)


def test_evaluate_pool_emits_all_ordered_pairs() -> None:
    pool = evaluate_pool(FIXTURES["exact_ties"]["records"])
    assert tuple(pool) == ORDERED_PAIRS
    for result in pool.values():
        assert result["interval_class"] == "collapsed_zero"


def test_fixture_module_is_the_independent_package() -> None:
    assert independent_fixtures.FIXTURES["hand_check_opposite_unresolved"]["pair"] == (
        "C",
        "R",
    )
