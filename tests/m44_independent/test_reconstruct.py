"""Self-checks for the independent M4.4 reconstructor.

These tests import only files in this directory. Production modules are banned.
"""

from __future__ import annotations

import ast
import json
import sys
from decimal import Decimal
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fixtures  # noqa: E402
import reconstruct as R  # noqa: E402

FREEZE_PATH = HERE / "FREEZE.json"
TOLERANCE = Decimal("1e-12")
BANNED_PREFIXES = (
    "credit_risk",
    "m41",
    "m43",
    "m44_contract",
    "m44_verify",
    "m44_membership",
    "m44_eval",
    "m44_adapter",
    "m44_entry",
)
SCAN_FILES = ("reconstruct.py", "fixtures.py", "test_reconstruct.py")


def _load_freeze() -> dict:
    return json.loads(FREEZE_PATH.read_text())


def _as_decimal(value):
    if value is None:
        return None
    return Decimal(str(value))


def _close(left, right) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return abs(_as_decimal(left) - _as_decimal(right)) <= TOLERANCE


def _assert_same(actual, expected, path: str) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        for key, value in expected.items():
            assert key in actual, f"{path}.{key} missing"
            _assert_same(actual[key], value, f"{path}.{key}")
        return
    if isinstance(expected, list):
        assert isinstance(actual, list), path
        assert len(actual) == len(expected), path
        for idx, (a_item, e_item) in enumerate(zip(actual, expected)):
            _assert_same(a_item, e_item, f"{path}[{idx}]")
        return
    if isinstance(expected, bool) or expected is None or isinstance(expected, int):
        assert actual == expected, f"{path}: {actual!r} != {expected!r}"
        return
    if isinstance(expected, str):
        if actual == expected:
            return
        try:
            assert _close(actual, expected), f"{path}: {actual!r} != {expected!r}"
            return
        except Exception:
            raise AssertionError(f"{path}: {actual!r} != {expected!r}")
    assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                names.add(node.module)
    return names


def test_production_imports_are_banned():
    for name in SCAN_FILES:
        imported = _imported_modules(HERE / name)
        for module in imported:
            root = module.split(".")[0]
            assert root != "credit_risk", f"{name} imports {module}"
            for banned in BANNED_PREFIXES:
                assert not module.startswith(banned), f"{name} imports {module}"
    for module_name in sys.modules:
        root = module_name.split(".")[0]
        assert root != "credit_risk"
        assert not module_name.startswith("credit_risk.")


def test_freeze_records_no_production_consultation():
    freeze = _load_freeze()
    assert freeze["production_code_consulted"] is False
    ids = [case["id"] for case in freeze["cases"]]
    assert ids == [
        "01_no_unresolved",
        "02_all_unresolved",
        "03_opposite_switches_unequal_denominators",
        "04_common_unresolved_unequal_W",
        "05_fc_quota_identity",
        "06_empty_selected_portfolio",
        "07_all_u_selected_portfolio",
        "08_base_decomposition_identity",
        "09_pooled_months_recompute_W",
        "10_uniform_assignment_misses_extremum",
    ]


@pytest.mark.parametrize("case_id", list(fixtures.CASES))
def test_freeze_case_reconstructs_expected_endpoints(case_id):
    freeze = _load_freeze()
    frozen = next(case for case in freeze["cases"] if case["id"] == case_id)
    live = fixtures.CASES[case_id]
    actual = R.public_result(R.reconstruct(live["input"]))
    _assert_same(actual, frozen["expected"], case_id)
    _assert_same(live["input"], frozen["input"], f"{case_id}.input")


@pytest.mark.parametrize(
    "case_id",
    [case_id for case_id, case in fixtures.CASES.items() if case["enumerate"] or case["pool"]],
)
def test_enumeration_confirms_analytic_extrema(case_id):
    live = fixtures.CASES[case_id]
    payload = live["input"]
    if live["pool"]:
        pooled = R.pool_cells(payload["cells"])
        groups = pooled["groups"]
        gain, loss = pooled["gain_per_upb"], pooled["loss_per_upb"]
        result = R.reconstruct_pool(payload)
    else:
        parsed = R.parse_pair_cell(payload)
        groups = parsed["groups"]
        gain, loss = parsed["gain_per_upb"], parsed["loss_per_upb"]
        result = R.reconstruct_cell(payload)
    count_enum = R.enumerate_rate_extrema(R.expand_count_loans(groups), "count")
    upb_enum = R.enumerate_rate_extrema(R.expand_upb_loans(groups), "upb")
    value_enum = R.enumerate_value_extrema(R.expand_upb_loans(groups), gain, loss)
    if count_enum["lower"] is None:
        assert result["_rate_count"]["_lower"] is None
        assert result["_rate_upb"]["_lower"] is None
    else:
        assert count_enum["lower"] == result["_rate_count"]["_lower"]
        assert count_enum["upper"] == result["_rate_count"]["_upper"]
        assert upb_enum["lower"] == result["_rate_upb"]["_lower"]
        assert upb_enum["upper"] == result["_rate_upb"]["_upper"]
        assert count_enum["W_a"] == result["_rate_count"]["_W_a"]
        assert count_enum["W_b"] == result["_rate_count"]["_W_b"]
    assert value_enum["lower"] == result["_value"]["_contrast_lower"]
    assert value_enum["upper"] == result["_value"]["_contrast_upper"]
    assert value_enum["width"] == result["_value"]["_width"]


def test_case_01_no_unresolved_collapses_bounds():
    result = R.reconstruct_cell(fixtures.CASE_01_NO_UNRESOLVED)
    assert result["rate_count_a_minus_b"]["resolved"] == result["rate_count_a_minus_b"]["lower"]
    assert result["rate_count_a_minus_b"]["lower"] == result["rate_count_a_minus_b"]["upper"]
    assert result["value_b_minus_a"]["width"] == "0"
    assert result["eligible"]["n_unresolved"] == 0


def test_case_02_all_unresolved_resolved_undefined_bounds_defined():
    result = R.reconstruct_cell(fixtures.CASE_02_ALL_UNRESOLVED)
    assert result["rate_count_a_minus_b"]["resolved"] is None
    assert result["rate_upb_a_minus_b"]["resolved"] is None
    assert result["rate_count_a_minus_b"]["available"] is True
    assert result["rate_count_a_minus_b"]["lower"] is not None
    assert result["value_b_minus_a"]["contrast_resolved"] is None
    assert result["value_b_minus_a"]["contrast_lower"] is not None
    assert result["base_decomposition"] is None


def test_case_03_opposite_switches_unequal_denominators():
    result = R.reconstruct_cell(fixtures.CASE_03_OPPOSITE_SWITCHES)
    rate = result["rate_count_a_minus_b"]
    assert rate["W_a"] != rate["W_b"]
    assert result["groups"]["added"]["n_eligible"] > 0
    assert result["groups"]["dropped"]["n_eligible"] > 0
    parsed = R.parse_pair_cell(fixtures.CASE_03_OPPOSITE_SWITCHES)
    enum = R.enumerate_rate_extrema(R.expand_count_loans(parsed["groups"]), "count")
    assert enum["lower"] != enum["uniform_zero"] or enum["upper"] != enum["uniform_zero"]


def test_case_04_common_unresolved_still_affect_rates_when_W_differs():
    result = R.reconstruct_cell(fixtures.CASE_04_COMMON_UNRESOLVED)
    rate = result["rate_count_a_minus_b"]
    assert result["groups"]["both"]["n_unresolved"] > 0
    assert result["groups"]["added"]["n_unresolved"] == 0
    assert result["groups"]["dropped"]["n_unresolved"] == 0
    assert rate["W_a"] != rate["W_b"]
    assert rate["resolved"] == "0"
    assert rate["lower"] != rate["upper"]
    # Common selections cancel in value even when W differs.
    assert result["value_b_minus_a"]["width"] == "0"


def test_case_05_fc_quota_identity_zero_contrasts():
    result = R.reconstruct_cell(fixtures.CASE_05_FC_QUOTA_IDENTITY)
    assert result["pair"] == "F_C"
    assert result["policy_id"] == "fixed_share"
    assert result["gross_switches"] == 0
    assert result["value_b_minus_a"]["contrast_resolved"] == "0"
    assert result["value_b_minus_a"]["contrast_lower"] == "0"
    assert result["value_b_minus_a"]["contrast_upper"] == "0"
    assert result["value_b_minus_a"]["interval_class"] == "collapsed_zero"
    assert result["rate_count_a_minus_b"]["resolved"] == "0"
    assert result["rate_count_a_minus_b"]["interval_class"] == "collapsed_zero"
    assert result["rate_upb_a_minus_b"]["resolved"] == "0"
    assert result["rate_count_a_minus_b"]["W_a"] == result["rate_count_a_minus_b"]["W_b"]


def test_case_06_empty_selected_portfolio():
    result = R.reconstruct_cell(fixtures.CASE_06_EMPTY_SELECTED)
    assert result["rate_count_a_minus_b"]["available"] is False
    assert result["rate_count_a_minus_b"]["reason"] == "empty_portfolio"
    assert result["rate_count_a_minus_b"]["resolved"] is None
    assert result["rate_upb_a_minus_b"]["available"] is False
    assert result["value_b_minus_a"]["contrast_resolved"] == "0"
    assert result["value_b_minus_a"]["contrast_lower"] == "0"
    assert result["value_b_minus_a"]["contrast_upper"] == "0"


def test_case_07_all_u_selected_resolved_rates_undefined():
    result = R.reconstruct_cell(fixtures.CASE_07_ALL_U_SELECTED)
    assert result["selected_a"]["n_resolved"] == 0
    assert result["selected_b"]["n_resolved"] == 0
    assert result["rate_count_a_minus_b"]["resolved"] is None
    assert result["rate_upb_a_minus_b"]["resolved"] is None
    assert result["rate_count_a_minus_b"]["available"] is True
    assert result["rate_count_a_minus_b"]["lower"] is not None
    assert result["rate_upb_a_minus_b"]["upper"] is not None
    assert result["eligible"]["n_resolved"] > 0


def test_case_08_base_decomposition_identity():
    result = R.reconstruct_cell(fixtures.CASE_08_BASE_DECOMPOSITION)
    added = result["groups"]["added"]
    dropped = result["groups"]["dropped"]
    net_resolved_upb = R.F(added["upb_resolved"]) - R.F(dropped["upb_resolved"])
    net_event_upb = R.F(added["upb_events"]) - R.F(dropped["upb_events"])
    identity = R.BASE_FACTOR * (R.BASE_HAIRCUT * net_resolved_upb - net_event_upb)
    assert R.json_number(identity) == result["base_decomposition"]
    assert result["base_decomposition"] == result["value_b_minus_a"]["contrast_resolved"]
    assert net_resolved_upb != 0
    assert net_event_upb != 0


def test_case_09_pooled_W_recomputed_from_totals_not_monthly_endpoints():
    cells = fixtures.CASE_09_POOLED_MONTHS["cells"]
    pooled = R.reconstruct_pool({"cells": cells})
    month_results = [R.reconstruct_cell(cell) for cell in cells]
    monthly_resolved = [item["_rate_count"]["_resolved"] for item in month_results]
    average_monthly = sum(monthly_resolved) / R.F(len(monthly_resolved))
    pooled_resolved = pooled["_rate_count"]["_resolved"]
    assert average_monthly != pooled_resolved

    monthly_lower = [item["_rate_count"]["_lower"] for item in month_results]
    monthly_upper = [item["_rate_count"]["_upper"] for item in month_results]
    assert sum(monthly_lower) / 2 != pooled["_rate_count"]["_lower"]
    assert sum(monthly_upper) / 2 != pooled["_rate_count"]["_upper"]

    pooled_groups = R.pool_cells(cells)["groups"]
    selected_a = R.derive_group(R.arm_selected(pooled_groups, "A"))
    selected_b = R.derive_group(R.arm_selected(pooled_groups, "B"))
    assert pooled["rate_count_a_minus_b"]["W_a"] == selected_a["n_eligible"]
    assert pooled["rate_count_a_minus_b"]["W_b"] == selected_b["n_eligible"]
    month_w_a = sum(item["rate_count_a_minus_b"]["W_a"] for item in month_results)
    month_w_b = sum(item["rate_count_a_minus_b"]["W_b"] for item in month_results)
    assert pooled["rate_count_a_minus_b"]["W_a"] == month_w_a
    assert pooled["rate_count_a_minus_b"]["W_b"] == month_w_b

    # Reconstruct the pooled count rate from pooled event totals and pooled W.
    events_a = selected_a["n_events"]
    events_b = selected_b["n_events"]
    resolved_a = selected_a["n_resolved"]
    resolved_b = selected_b["n_resolved"]
    recomputed = R.F(events_a) / R.F(resolved_a) - R.F(events_b) / R.F(resolved_b)
    assert recomputed == pooled_resolved
    # Full-denominator pooled contrast also uses pooled event totals and pooled W,
    # not an average of monthly full-denominator endpoints.
    known_full = R.F(events_a) / R.F(selected_a["n_eligible"]) - R.F(events_b) / R.F(
        selected_b["n_eligible"]
    )
    monthly_known = []
    for cell in cells:
        parsed = R.parse_pair_cell(cell)
        sel_a = R.derive_group(R.arm_selected(parsed["groups"], "A"))
        sel_b = R.derive_group(R.arm_selected(parsed["groups"], "B"))
        monthly_known.append(
            R.F(sel_a["n_events"]) / R.F(sel_a["n_eligible"])
            - R.F(sel_b["n_events"]) / R.F(sel_b["n_eligible"])
        )
    assert sum(monthly_known) / 2 != known_full


def test_case_10_uniform_assignment_misses_true_extremum():
    parsed = R.parse_pair_cell(fixtures.CASE_10_UNIFORM_MISSES)
    count_enum = R.enumerate_rate_extrema(R.expand_count_loans(parsed["groups"]), "count")
    upb_enum = R.enumerate_rate_extrema(R.expand_upb_loans(parsed["groups"]), "upb")
    value_enum = R.enumerate_value_extrema(
        R.expand_upb_loans(parsed["groups"]),
        parsed["gain_per_upb"],
        parsed["loss_per_upb"],
    )
    assert count_enum["uniform_zero"] != count_enum["lower"]
    assert count_enum["uniform_zero"] != count_enum["upper"]
    assert count_enum["uniform_one"] != count_enum["lower"]
    assert count_enum["uniform_one"] != count_enum["upper"]
    assert upb_enum["uniform_zero"] not in {upb_enum["lower"], upb_enum["upper"]}
    assert upb_enum["uniform_one"] not in {upb_enum["lower"], upb_enum["upper"]}
    assert value_enum["uniform_zero"] not in {value_enum["lower"], value_enum["upper"]}
    assert value_enum["uniform_one"] not in {value_enum["lower"], value_enum["upper"]}
    analytic = R.reconstruct_cell(fixtures.CASE_10_UNIFORM_MISSES)
    assert count_enum["lower"] == analytic["_rate_count"]["_lower"]
    assert count_enum["upper"] == analytic["_rate_count"]["_upper"]


def test_classification_uses_unrounded_endpoints():
    # 2e-12 is outside tolerance; rounding to 1e-12 would hide the sign.
    assert R.classify_interval(R.F("0.000000000002"), R.F("0.000000000003")) == "strictly_positive"
    assert R.classify_interval(R.F("-0.000000000003"), R.F("-0.000000000002")) == "strictly_negative"
    assert R.classify_interval(R.F("0"), R.F("0")) == "collapsed_zero"
    assert R.classify_interval(R.F("-0.2"), R.F("0")) == "touching_zero"
    assert R.classify_interval(R.F("-0.2"), R.F("0.2")) == "straddling_zero"
    assert R.classify_interval(None, R.F("0")) == "undefined"


def test_undefined_is_distinct_from_observed_zero():
    empty = R.reconstruct_cell(fixtures.CASE_06_EMPTY_SELECTED)
    identity = R.reconstruct_cell(fixtures.CASE_05_FC_QUOTA_IDENTITY)
    assert empty["rate_count_a_minus_b"]["resolved"] is None
    assert identity["rate_count_a_minus_b"]["resolved"] == "0"
    assert empty["value_b_minus_a"]["contrast_resolved"] == "0"


def test_missing_required_group_key_fails():
    cell = json.loads(json.dumps(fixtures.CASE_01_NO_UNRESOLVED))
    del cell["groups"]["both"]["n_events"]
    with pytest.raises(R.ReconstructionError):
        R.reconstruct_cell(cell)


def test_control_cells_are_rejected_from_maintenance_pools():
    cell = json.loads(json.dumps(fixtures.CASE_01_NO_UNRESOLVED))
    cell["control"] = True
    with pytest.raises(R.ReconstructionError):
        R.reconstruct_pool([cell])
