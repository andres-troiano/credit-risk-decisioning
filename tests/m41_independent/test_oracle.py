"""Self-checks for the independent M4.1 oracle. Production M4 code is banned."""

from __future__ import annotations

import ast
import json
import math
import sys
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fixtures  # noqa: E402
import oracle  # noqa: E402

TOL = 1e-12
FREEZE_PATH = HERE / "FREEZE.json"
BANNED_MODULES = (
    "credit_risk",
    "credit_risk.m41_contract",
    "credit_risk.m41_calendar",
    "credit_risk.m41_select",
    "credit_risk.m41_metrics",
    "credit_risk.m41_seal",
    "credit_risk.m41_eval",
    "credit_risk.m41_engine",
)
CHECKED_SOURCES = (
    HERE / "oracle.py",
    HERE / "fixtures.py",
    HERE / "test_oracle.py",
)


def _load_freeze() -> dict:
    return json.loads(FREEZE_PATH.read_text())


def _freeze_by_id() -> dict:
    return {row["case_id"]: row for row in _load_freeze()["cases"]}


def _close(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= TOL


def _assert_close_tree(actual, expected, path: str) -> None:
    if isinstance(expected, dict):
        assert isinstance(actual, dict), path
        for key, value in expected.items():
            assert key in actual, f"{path}.{key} missing"
            _assert_close_tree(actual[key], value, f"{path}.{key}")
        return
    if isinstance(expected, list):
        assert isinstance(actual, list), path
        assert len(actual) == len(expected), path
        for i, (left, right) in enumerate(zip(actual, expected)):
            _assert_close_tree(left, right, f"{path}[{i}]")
        return
    if isinstance(expected, float) or isinstance(actual, float):
        assert _close(actual, expected), f"{path}: {actual} != {expected}"
        return
    assert actual == expected, f"{path}: {actual!r} != {expected!r}"


def _imported_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            names.add(module)
            for alias in node.names:
                names.add(f"{module}.{alias.name}" if module else alias.name)
    return names


def test_sources_do_not_import_production_m4() -> None:
    for path in CHECKED_SOURCES:
        source = path.read_text()
        tree = ast.parse(source, filename=str(path))
        imported = _imported_names(tree)
        for banned in BANNED_MODULES:
            assert banned not in imported, f"{path.name} imports {banned}"
            assert not any(name == banned or name.startswith(banned + ".") for name in imported)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("credit_risk"), path.name
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("credit_risk"), path.name


def test_oracle_enumerates_completions_and_uses_decimal() -> None:
    source = (HERE / "oracle.py").read_text()
    assert "itertools.product" in source
    assert "Decimal" in source
    assert "from_float" in source
    assert "def enumerate_metric_extrema" in source
    assert "def evaluate_pool_on_assignment" in source
    tree = ast.parse(source)
    imported = _imported_names(tree)
    assert "itertools" in imported
    assert "decimal" in imported or "decimal.Decimal" in imported


def test_fixture_ids_match_freeze() -> None:
    freeze = _load_freeze()
    assert freeze["production_code_consulted"] is False
    assert freeze["method"].startswith("exhaustive shared-label enumeration")
    freeze_ids = [row["case_id"] for row in freeze["cases"]]
    assert freeze_ids == fixtures.case_ids()
    assert freeze["n_cases"] == len(freeze_ids)


def test_required_schema_coverage() -> None:
    covers = []
    for case in fixtures.all_cases():
        covers.extend(case.get("covers") or [])
    required = [
        "no unresolved loans",
        "all unresolved",
        "common unresolved selection with unequal selected denominators",
        "opposite switches",
        "unequal UPB at equal counts",
        "one empty portfolio",
        "both empty",
        "exact score ties",
        "exact probability ties",
        "reordered input",
        "cutoff equality (p == tau skips)",
        "fractional cents in payoffs",
        "qN near integers",
        "two months with different mix, pooled from totals",
        "overlapping launches sharing one outcome key",
        "F/C quota identity, including ties",
        "a completion where uniform all-zero and all-one miss at least one extremum",
        "malformed outcomes",
        "chronology",
        "duplicate keys",
        "incomplete keys",
        "each external pin failing separately",
    ]
    for item in required:
        assert item in covers, item


def test_metric_freeze_matches_enumeration() -> None:
    frozen = _freeze_by_id()
    for case in fixtures.METRIC_CASES:
        result = oracle.strip_runtime_fields(oracle.evaluate_metric_case(case))
        expected = frozen[case["case_id"]]
        assert result["n_completions"] == expected["n_completions"]
        loans = (
            oracle.flatten_metric_case_loans(case)
            if not case.get("overlapping_launches")
            else case["pools_by_launch"][case["primary_launch"]]
        )
        if case.get("overlapping_launches"):
            union = []
            for pool in case["pools_by_launch"].values():
                union.extend(pool)
            units = oracle.unresolved_units(union)
            assert expected["n_completions"] == 2 ** len(units)
        else:
            units = oracle.unresolved_units(oracle.flatten_metric_case_loans(case))
            assert expected["n_completions"] == 2 ** len(units)
        _assert_close_tree(result["value_B_minus_A"], expected["value_B_minus_A"], case["case_id"])
        for key in (
            "rate_count_A_minus_B",
            "rate_upb_A_minus_B",
            "rate_count_A",
            "rate_count_B",
            "rate_upb_A",
            "rate_upb_B",
            "uniform_all_zero",
            "uniform_all_one",
        ):
            _assert_close_tree(result[key], expected[key], f"{case['case_id']}.{key}")
        # Width of absolute value equals enumerated upper-lower.
        value = result["value_B_minus_A"]
        assert _close(value["width"], value["upper"] - value["lower"])
        del loans


def test_independent_direct_sums_for_uniform_miss_case() -> None:
    case = next(c for c in fixtures.METRIC_CASES if c["case_id"] == "MET_UNIFORM_MISS_EXTREMA")
    loans = case["loans"]
    unresolved = [loan for loan in loans if loan["state"] == "U"]
    assert len(unresolved) == 2
    values = []
    count_contrasts = []
    upb_contrasts = []
    for y0 in (0, 1):
        for y1 in (0, 1):
            labels = {unresolved[0]["key"]: y0, unresolved[1]["key"]: y1}
            contrast = Decimal("0")
            num_a = den_a = Decimal("0")
            num_b = den_b = Decimal("0")
            upb_num_a = upb_den_a = Decimal("0")
            upb_num_b = upb_den_b = Decimal("0")
            for loan in loans:
                y = labels[loan["key"]] if loan["state"] == "U" else int(loan["y"])
                payoff = Decimal(loan["G"]) if y == 0 else -Decimal(loan["L"])
                contrast += Decimal(loan["a_B"] - loan["a_A"]) * payoff
                if loan["a_A"]:
                    den_a += 1
                    num_a += y
                    upb_den_a += Decimal(loan["upb"])
                    upb_num_a += Decimal(loan["upb"]) * y
                if loan["a_B"]:
                    den_b += 1
                    num_b += y
                    upb_den_b += Decimal(loan["upb"])
                    upb_num_b += Decimal(loan["upb"]) * y
            values.append(contrast)
            count_contrasts.append(num_a / den_a - num_b / den_b)
            upb_contrasts.append(upb_num_a / upb_den_a - upb_num_b / upb_den_b)
    frozen = _freeze_by_id()["MET_UNIFORM_MISS_EXTREMA"]
    assert _close(min(values), frozen["value_B_minus_A"]["lower"])
    assert _close(max(values), frozen["value_B_minus_A"]["upper"])
    uniform_zero = values[0]
    uniform_one = values[-1]
    assert uniform_zero != min(values) or uniform_zero != max(values)
    assert uniform_one != min(values) or uniform_one != max(values)
    assert not (
        _close(uniform_zero, min(values)) and _close(uniform_one, max(values))
    ) or not (
        _close(uniform_zero, max(values)) and _close(uniform_one, min(values))
    )
    # Both extrema are mixed completions.
    assert min(values) not in (uniform_zero, uniform_one)
    assert max(values) not in (uniform_zero, uniform_one)
    assert _close(min(count_contrasts), frozen["rate_count_A_minus_B"]["lower"])
    assert _close(max(count_contrasts), frozen["rate_count_A_minus_B"]["upper"])
    assert min(count_contrasts) not in (count_contrasts[0], count_contrasts[-1])
    assert max(count_contrasts) not in (count_contrasts[0], count_contrasts[-1])
    assert _close(min(upb_contrasts), frozen["rate_upb_A_minus_B"]["lower"])
    assert _close(max(upb_contrasts), frozen["rate_upb_A_minus_B"]["upper"])


def test_uniform_assignments_recorded_and_miss_extrema() -> None:
    frozen = _freeze_by_id()["MET_UNIFORM_MISS_EXTREMA"]
    value = frozen["value_B_minus_A"]
    zero = frozen["uniform_all_zero"]["value_B_minus_A"]
    one = frozen["uniform_all_one"]["value_B_minus_A"]
    assert not _close(zero, value["lower"])
    assert not _close(zero, value["upper"])
    assert not _close(one, value["lower"])
    assert not _close(one, value["upper"])
    rate = frozen["rate_count_A_minus_B"]
    z = frozen["uniform_all_zero"]["rate_count_A_minus_B"]
    o = frozen["uniform_all_one"]["rate_count_A_minus_B"]
    assert not _close(z, rate["lower"])
    assert not _close(o, rate["upper"])


def test_no_unresolved_bounds_collapse() -> None:
    frozen = _freeze_by_id()["MET_NO_UNRESOLVED"]
    assert frozen["n_completions"] == 1
    value = frozen["value_B_minus_A"]
    assert _close(value["lower"], value["upper"])
    assert _close(value["resolved"], value["lower"])
    assert _close(value["width"], 0.0)


def test_all_unresolved_distinguishes_no_resolved_support() -> None:
    frozen = _freeze_by_id()["MET_ALL_UNRESOLVED"]
    assert frozen["n_completions"] == 8
    assert frozen["value_B_minus_A"]["resolved"] is None
    assert frozen["value_B_minus_A"]["no_resolved_support"] is True
    assert frozen["value_B_minus_A"]["normalized_resolved"] is None
    assert frozen["rate_count_A"]["resolved"] is None
    assert frozen["rate_count_A"]["resolved_reason"] == "no_resolved_support_A"


def test_empty_portfolios_have_zero_value_and_undefined_rates() -> None:
    empty_a = _freeze_by_id()["MET_EMPTY_A"]
    both = _freeze_by_id()["MET_BOTH_EMPTY"]
    assert empty_a["rate_count_A"]["defined"] is False
    assert empty_a["rate_count_A"]["reason"] == "empty_portfolio_A"
    assert empty_a["rate_count_B"]["defined"] is True
    assert both["value_B_minus_A"]["resolved"] == 0.0
    assert both["value_B_minus_A"]["lower"] == 0.0
    assert both["rate_count_A_minus_B"]["defined"] is False
    assert both["rate_upb_A_minus_B"]["defined"] is False


def test_pooled_months_recompute_from_totals() -> None:
    frozen = _freeze_by_id()["MET_TWO_MONTH_POOLED"]
    monthly = frozen["monthly_for_non_pooling_check"]
    # Pooled count-rate resolved contrast is not the arithmetic mean of monthly resolved contrasts.
    m1 = monthly["2009-03"]["rate_count_A_minus_B"]["resolved"]
    m2 = monthly["2009-04"]["rate_count_A_minus_B"]["resolved"]
    pooled = frozen["rate_count_A_minus_B"]["resolved"]
    assert m1 is not None and m2 is not None and pooled is not None
    assert not _close(pooled, (m1 + m2) / 2.0)


def test_selection_freeze_and_written_rules() -> None:
    frozen = _freeze_by_id()
    for case in fixtures.SELECTION_CASES:
        result = oracle.evaluate_selection_case(case)
        expected = frozen[case["case_id"]]
        assert result["selected"] == expected["selected"]
        assert result["membership"] == expected["membership"]
        assert result["n_selected"] == expected["n_selected"]

    cutoff = next(c for c in fixtures.SELECTION_CASES if c["case_id"] == "SEL_CUTOFF_EQUALITY")
    tau = cutoff["tau"]
    membership = oracle.select_absolute_risk_limit(cutoff["candidates"], tau)
    assert membership["SYN-CUT-EQ"] == 0
    assert membership["SYN-CUT-BELOW"] == 1
    assert membership["SYN-CUT-ABOVE"] == 0
    assert math.nextafter(tau, 0.0) < tau
    assert math.nextafter(tau, 1.0) > tau

    ties = next(c for c in fixtures.SELECTION_CASES if c["case_id"] == "SEL_MARGIN_TIES")
    share = oracle.select_fixed_share(ties["candidates"], ties["q"])
    assert share["quota"] == math.floor(ties["q"] * len(ties["candidates"]))
    assert share["ordered_keys"] == ["SYN-TIE-A", "SYN-TIE-B", "SYN-TIE-C", "SYN-TIE-D"]
    assert share["boundary_tie_keys"] == ["SYN-TIE-B", "SYN-TIE-C"]

    near = next(c for c in fixtures.SELECTION_CASES if c["case_id"] == "SEL_QN_NEAR_INTEGER")
    share_near = oracle.select_fixed_share(near["candidates"], near["q"])
    assert share_near["q_times_n"] < 1.0
    assert share_near["quota"] == 0

    fc = frozen["SEL_FC_QUOTA_IDENTITY"]
    assert fc["fc_quota_identity"] is True
    assert fc["by_strategy"]["F"]["selected"] == fc["by_strategy"]["C"]["selected"]
    assert fc["by_strategy"]["R"]["selected"] != fc["by_strategy"]["F"]["selected"]

    scenario = next(c for c in fixtures.SELECTION_CASES if c["case_id"] == "SEL_SCENARIO_VALUE_BOUNDARY")
    membership = oracle.select_scenario_value(scenario["candidates"], scenario["payoffs"], scenario["tau"])
    assert membership["SYN-SV-EQ"] == 0
    assert membership["SYN-SV-ZERO"] == 0
    assert membership["SYN-SV-BELOW"] == 1


def test_invalid_and_integrity_have_no_numeric_freeze() -> None:
    frozen = _freeze_by_id()
    for case in fixtures.INVALID_CASES:
        result = oracle.evaluate_invalid_case(case)
        expected = frozen[case["case_id"]]
        assert result["rejected"] is True
        assert expected["numeric_freeze"] is False
        assert expected["value_B_minus_A"] is None
        assert expected["defined"] is False
        assert result["reasons"] == expected["reasons"]
    pin_cases = [c for c in fixtures.INTEGRITY_CASES if c["case_id"].startswith("INT_PIN_")]
    assert len(pin_cases) == 4
    seen = []
    for case in fixtures.INTEGRITY_CASES:
        result = oracle.evaluate_integrity_case(case)
        expected = frozen[case["case_id"]]
        assert result["rejected"] is True
        assert result["outcome_calls_authorized"] is False
        assert expected["numeric_freeze"] is False
        assert result["pin_failures"] == expected["pin_failures"]
        if case["case_id"].startswith("INT_PIN_"):
            assert len(result["pin_failures"]) == 1
            seen.extend(result["pin_failures"])
    assert sorted(seen) == sorted(oracle.PIN_NAMES)
    lin = oracle.evaluate_integrity_case(
        next(c for c in fixtures.INTEGRITY_CASES if c["case_id"] == "INT_LIN01_CORRUPTION")
    )
    assert "prediction_seal" in lin["pin_failures"]
    assert "stage_bind" in lin["pin_failures"]


def test_valid_upstream_stage_accepts_independent_pins() -> None:
    stage, pins = fixtures.valid_upstream_stage_and_pins()
    verdict = oracle.verify_upstream_stage(stage, pins)
    assert verdict["ok"] is True
    assert len(verdict["primary_units_after_filter"]) == 12


def test_candidates_reject_outcome_fields() -> None:
    row = dict(fixtures.SELECTION_CASES[0]["candidates"][0])
    row["outcome_state"] = "E"
    reasons = oracle.validate_candidate(row)
    assert "forbidden_field:outcome_state" in reasons
