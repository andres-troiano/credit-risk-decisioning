"""Self-checks for the M4.1 numeric-semantics supplement.

These tests must not import credit_risk or credit_risk.m41_*.
Runtime independence is checked inside a fresh child interpreter so this
file remains composable with production tests in one pytest process.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

SUPPLEMENT_JSON = HERE / "SUPPLEMENT.json"
ORACLE_PATH = HERE / "supplement_oracle.py"
TEST_PATH = Path(__file__).resolve()

FORBIDDEN_IMPORT_PREFIXES = (
    "credit_risk",
    "credit_risk.m41",
)
FORBIDDEN_CALLS = {
    "from_float",
    "floor",
}


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def _assert_no_production_imports(path: Path) -> None:
    for name in _imported_modules(path):
        for prefix in FORBIDDEN_IMPORT_PREFIXES:
            assert name != prefix and not name.startswith(prefix + "."), (
                f"{path.name} imports forbidden module {name}"
            )


def _called_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                names.add(func.id)
            elif isinstance(func, ast.Attribute):
                names.add(func.attr)
    return names


def _load_supplement() -> dict:
    return json.loads(SUPPLEMENT_JSON.read_text(encoding="utf-8"))


def _child_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _isolation_child_source(*, prohibited_import: str | None = None) -> str:
    extra = ""
    if prohibited_import is not None:
        extra = f"import {prohibited_import}\n"
    return f"""
import sys
from decimal import Decimal
from pathlib import Path

HERE = Path({str(HERE)!r})
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
{extra}
from supplement_oracle import (
    absolute_limit_select,
    declared_decimal,
    floor_quota,
    h6_inside,
    scenario_value_select,
)

assert declared_decimal(0.015) == Decimal("0.015")
assert floor_quota("0.82", 150) == 123
assert absolute_limit_select(0.015, "0.015") is False
assert scenario_value_select(0.015, "150", "9850") is False
assert h6_inside("0.0108", "0.009") is True

loaded = [
    name
    for name in sys.modules
    if name == "credit_risk" or name.startswith("credit_risk.")
]
if loaded:
    raise SystemExit("child loaded production modules: " + ",".join(sorted(loaded)))
"""


def _run_isolation_child(*, prohibited_import: str | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", _isolation_child_source(prohibited_import=prohibited_import)],
        check=False,
        capture_output=True,
        text=True,
        env=_child_env(),
        cwd=str(HERE),
    )


def test_runtime_does_not_load_production_modules() -> None:
    result = _run_isolation_child()
    assert result.returncode == 0, result.stderr or result.stdout
    assert "production modules" not in (result.stderr + result.stdout)


def test_child_isolation_fails_on_prohibited_import() -> None:
    result = _run_isolation_child(prohibited_import="credit_risk")
    assert result.returncode != 0
    combined = result.stderr + result.stdout
    assert "production modules" in combined or "credit_risk" in combined


def test_supplement_sources_ban_production_imports() -> None:
    _assert_no_production_imports(ORACLE_PATH)
    _assert_no_production_imports(TEST_PATH)
    oracle_src = ORACLE_PATH.read_text(encoding="utf-8")
    called = _called_names(ORACLE_PATH)
    for name in FORBIDDEN_CALLS:
        assert name not in called, f"supplement oracle calls forbidden helper {name!r}"
    assert "credit_risk" not in oracle_src
    test_imports = _imported_modules(TEST_PATH)
    assert all(
        name != "credit_risk" and not name.startswith("credit_risk.")
        for name in test_imports
    )


def test_original_freeze_files_were_not_modified() -> None:
    payload = _load_supplement()
    assert payload["original_freeze_json_unmodified"] is True
    assert payload["original_freeze_unmodified"] is True
    for name, expected in payload["original_file_sha256"].items():
        digest = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        assert digest == expected, f"{name} hash changed"


def test_version_and_derivation_statement() -> None:
    payload = _load_supplement()
    assert payload["version"] == "m4.1-numeric-semantics-v2"
    assert payload["arithmetic"] == "integer_or_rational"
    assert payload["production_code_not_read"] is True
    text = (HERE / "SUPPLEMENT.md").read_text(encoding="utf-8")
    assert "m4.1-numeric-semantics-v2" in text
    assert "Original `FREEZE.json` was not modified." in text
    assert "integer or rational arithmetic" in text
    assert "not from production code" in text


def test_declared_decimal_uses_shortest_round_trip_not_from_float() -> None:
    from supplement_oracle import declared_decimal

    assert declared_decimal(0.015) == Decimal("0.015")
    assert declared_decimal(0.015) != Decimal.from_float(0.015)
    assert declared_decimal(0.009) == Decimal("0.009")
    assert declared_decimal(0.01) == Decimal("0.01")
    assert declared_decimal("0.82") == Decimal("0.82")
    assert declared_decimal(0.82) == Decimal("0.82")


def test_required_quota_table() -> None:
    from supplement_oracle import declared_ratio, floor_quota

    payload = _load_supplement()
    expected_rows = [
        ("0.82", 150, 123),
        ("0.82", 4800, 3936),
        ("0.29", 100, 29),
        ("0.3", 3, 0),
    ]
    frozen = {(row["q"], row["N"]): row for row in payload["required_quota_table"]}
    for q, n, k in expected_rows:
        numerator, denominator = Decimal(q).as_integer_ratio()
        derived = (numerator * n) // denominator
        assert derived == k
        assert floor_quota(q, n) == k
        assert floor_quota(float(q), n) == k
        assert frozen[(q, n)]["k"] == k
        assert list(declared_ratio(q)) == frozen[(q, n)]["q_integer_ratio"]
    assert math.floor(0.82 * 150) == 122
    assert math.floor(0.82 * 4800) == 3935
    assert math.floor(0.29 * 100) == 28
    assert math.floor(0.3 * 3) == 0
    assert payload["required_quota_table"][3]["discriminates_binary_floor"] is False


def test_quota_integer_boundary_neighbors() -> None:
    from supplement_oracle import floor_quota, quota_boundary_neighbors

    payload = _load_supplement()
    for row in payload["quota_integer_boundary_neighbors"]:
        q = row["q"]
        n_at = row["n_at"]
        derived = quota_boundary_neighbors(q, n_at)
        assert derived["k_below"] == row["k_below"] == floor_quota(q, n_at - 1)
        assert derived["k_at"] == row["k_at"] == floor_quota(q, n_at)
        assert derived["k_above"] == row["k_above"] == floor_quota(q, n_at + 1)
        numerator, denominator = Decimal(q).as_integer_ratio()
        assert (numerator * n_at) % denominator == 0
        assert row["k_at"] * denominator == numerator * n_at


def test_absolute_limit_and_scenario_adjacent_floats() -> None:
    from supplement_oracle import (
        absolute_limit_select,
        illustrative_payoffs,
        scenario_value_select,
    )

    payload = _load_supplement()
    for case in payload["threshold_and_scenario_cases"]:
        tau = case["tau"]
        gain, loss = illustrative_payoffs(tau, case["scale"], case["x"])
        assert str(gain) == case["G"]
        assert str(loss) == case["L"]
        center = float(tau)
        stored_values = [
            math.nextafter(center, 0.0),
            center,
            math.nextafter(center, 1.0),
        ]
        decisions = []
        for stored, frozen in zip(stored_values, case["adjacent_ascending"], strict=True):
            assert str(stored) == frozen["stored_p_str"]
            abs_label = "select" if absolute_limit_select(stored, tau) else "skip"
            scen_label = "select" if scenario_value_select(stored, gain, loss) else "skip"
            assert abs_label == frozen["absolute_limit"]
            assert scen_label == frozen["scenario_value"]
            decisions.append(abs_label)
            assert Decimal(str(stored)) < Decimal(tau) if abs_label == "select" else True
        assert decisions == ["select", "skip", "skip"]
        assert case["adjacent_decisions"] == ["select", "skip", "skip"]
        assert absolute_limit_select(center, tau) is False
        assert scenario_value_select(center, gain, loss) is False
        p = Decimal(str(center))
        assert p * (gain + loss) == gain


def test_worked_equality_case_payoffs() -> None:
    from supplement_oracle import illustrative_payoffs

    gain, loss = illustrative_payoffs("0.015", "0.10", "100000.00")
    assert gain == Decimal("150")
    assert loss == Decimal("9850")


def test_arbitrary_payoffs_and_zero_skip() -> None:
    from supplement_oracle import scenario_value_select

    payload = _load_supplement()
    for case in payload["arbitrary_payoff_cases"]:
        center = float(case["break_even"])
        stored_values = [
            math.nextafter(center, 0.0),
            center,
            math.nextafter(center, 1.0),
        ]
        labels = []
        for stored, frozen in zip(stored_values, case["adjacent_ascending"], strict=True):
            assert str(stored) == frozen["stored_p_str"]
            label = "select" if scenario_value_select(stored, case["G"], case["L"]) else "skip"
            assert label == frozen["scenario_value"]
            labels.append(label)
        assert labels == ["select", "skip", "skip"]
    zero = payload["zero_payoff_skip"]
    assert scenario_value_select(zero["p"], zero["G"], zero["L"]) is False


def test_h6_inclusive_edges_and_adjacent_outside() -> None:
    from supplement_oracle import h6_edges, h6_inside

    payload = _load_supplement()
    required = {("0.009", "0.0108"): True, ("0.025", "0.0200"): True}
    for case in payload["h6_cases"]:
        tau = case["tau"]
        low, high = h6_edges(tau)
        assert str(low) == case["band_low"]
        assert str(high) == case["band_high"]
        assert h6_inside(case["required_p"], tau) is True
        assert required[(tau, case["required_p"])] is True
        assert h6_inside(float(case["required_p"]), tau) is True
        for edge in case["edges"]:
            stored_edge = float(edge["declared_edge"])
            below = math.nextafter(stored_edge, 0.0)
            above = math.nextafter(stored_edge, 1.0)
            assert str(below) == edge["below"]["stored_p_str"]
            assert str(stored_edge) == edge["edge"]["stored_p_str"]
            assert str(above) == edge["above"]["stored_p_str"]
            assert h6_inside(below, tau) is edge["below"]["inside"]
            assert h6_inside(stored_edge, tau) is edge["edge"]["inside"] is True
            assert h6_inside(above, tau) is edge["above"]["inside"]
            if Decimal(edge["declared_edge"]) == low:
                assert edge["below"]["inside"] is False
            if Decimal(edge["declared_edge"]) == high:
                assert edge["above"]["inside"] is False
    assert 1.2 * 0.009 == 0.010799999999999999
    assert 0.8 * 0.025 == 0.020000000000000004
    assert Decimal.from_float(0.0108) > Decimal("0.0108")


def test_fc_quota_tie_at_boundary_membership() -> None:
    from supplement_oracle import fc_quota_membership, floor_quota

    payload = _load_supplement()
    fixture = payload["fc_quota_tie_at_boundary"]
    assert floor_quota(fixture["q"], fixture["N"]) == fixture["k"] == 2
    result = fc_quota_membership(
        fixture["f_candidates"],
        fixture["c_candidates"],
        fixture["q"],
    )
    assert result["identical"] is True
    assert result["f_keys"] == fixture["f_selected_keys"] == ["SYN-A", "SYN-B"]
    assert result["c_keys"] == fixture["c_selected_keys"] == ["SYN-A", "SYN-B"]
    margins = {
        row["loan_identifier"]: row["oriented_margin"] for row in fixture["f_candidates"]
    }
    assert margins["SYN-B"] == margins["SYN-C"] == 0.2
    assert "SYN-B" in result["f_keys"]
    assert "SYN-C" not in result["f_keys"]


def test_supplement_oracle_helpers_match_frozen_quota_rows() -> None:
    from supplement_oracle import VERSION, iter_required_quota_rows

    assert VERSION == "m4.1-numeric-semantics-v2"
    payload = _load_supplement()
    frozen = {(row["q"], row["N"]): row["k"] for row in payload["required_quota_table"]}
    for row in iter_required_quota_rows():
        assert row["k"] == row["expected_k"] == frozen[(row["q"], row["N"])]
