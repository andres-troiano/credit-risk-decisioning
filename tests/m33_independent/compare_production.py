"""Compare production M3.3 metrics to the independent enumerator.

Run as a script. Does not change the enumerator. Writes nothing; the caller
records results in OUTPUT_CHECK.md.
"""

from __future__ import annotations

import math
from typing import Any

from credit_risk.temporal_robustness.m33_metrics import (
    EvaluationError,
    evaluate_contrast,
    evaluate_pairs,
    pair_strategy_rows,
    rows_from_paired_fixture,
)

from tests.m33_independent.fixtures import (
    FIXTURES,
    HAND_CHECK_LOWER,
    HAND_CHECK_RECORDS,
    HAND_CHECK_UPPER,
    INVALID_PAIRED_FIXTURES,
    INVALID_STRATEGY_ROW_FIXTURES,
    LN4,
)
from tests.m33_independent.reference import ATOL, evaluate_grouped, evaluate_pair


COUNT_FIELDS = (
    "n_events",
    "n_negatives",
    "n_unresolved",
    "n_resolved",
    "n_eligible",
)


def _close(actual: float | None, expected: float | None, atol: float = ATOL) -> bool:
    if actual is None and expected is None:
        return True
    if actual is None or expected is None:
        return False
    return abs(float(actual) - float(expected)) <= atol


def _metric_value(payload: Any) -> float | None:
    if isinstance(payload, dict) and "available" in payload:
        return payload["value"] if payload["available"] else None
    return payload


def production_contrast(records: list[dict[str, Any]], pair: tuple[str, str]) -> dict[str, Any]:
    paired = pair_strategy_rows(rows_from_paired_fixture(records))
    return evaluate_contrast(paired, pair)


def compare_one(
    records: list[dict[str, Any]],
    pair: tuple[str, str],
    independent: dict[str, Any],
) -> list[str]:
    production = production_contrast(records, pair)
    mismatches: list[str] = []
    for name in COUNT_FIELDS:
        if production[name] != independent[name]:
            mismatches.append(
                f"{name}: production={production[name]!r} independent={independent[name]!r}"
            )
    prod_mean = _metric_value(production["resolved_mean"])
    for label, prod, indie in (
        ("resolved_mean", prod_mean, independent["resolved_mean"]),
        ("lower", production["lower"], independent["lower"]),
        ("upper", production["upper"], independent["upper"]),
        ("width", production["width"], independent["width"]),
        (
            "width_from_logits",
            production["width_from_logits"],
            independent["width_from_logits"],
        ),
        (
            "resolved_sum",
            production["resolved_sum"],
            independent["resolved_sum"],
        ),
    ):
        if not _close(prod, indie):
            mismatches.append(f"{label}: production={prod!r} independent={indie!r}")
    if production["interval_class"] != independent["interval_class"]:
        mismatches.append(
            "interval_class: "
            f"production={production['interval_class']!r} "
            f"independent={independent['interval_class']!r}"
        )
    return mismatches


def compare_valid_fixtures() -> dict[str, list[str]]:
    report: dict[str, list[str]] = {}
    for fixture_id, spec in FIXTURES.items():
        records = spec["records"]
        pair = spec["pair"]
        if spec.get("group"):
            grouped = evaluate_grouped(records)
            for (launch, specification), pairs in grouped.items():
                subset = [
                    row
                    for row in records
                    if int(row["launch"]) == launch
                    and row["specification"] == specification
                ]
                key = f"{fixture_id}[{launch},{specification}]"
                report[key] = compare_one(subset, pair, pairs[pair])
            continue
        independent = evaluate_pair(records, pair)
        report[fixture_id] = compare_one(records, pair, independent)
    return report


def probe_invalid() -> dict[str, dict[str, Any]]:
    findings: dict[str, dict[str, Any]] = {}
    for name, spec in INVALID_PAIRED_FIXTURES.items():
        records = spec["records"]
        finding: dict[str, Any] = {
            "independent_match": spec["match"],
            "expander": None,
            "pairing": None,
            "evaluation": None,
            "visible_to_production": True,
            "notes": [],
        }
        try:
            rows = rows_from_paired_fixture(records)
            finding["expander"] = "accepted"
        except Exception as exc:  # noqa: BLE001 — catalog every rejection path
            finding["expander"] = f"{type(exc).__name__}: {exc}"
            finding["notes"].append("rejected at compact expander")
            findings[name] = finding
            continue
        try:
            paired = pair_strategy_rows(rows)
            finding["pairing"] = "accepted"
        except Exception as exc:  # noqa: BLE001
            finding["pairing"] = f"{type(exc).__name__}: {exc}"
            finding["notes"].append("rejected at pair_strategy_rows")
            findings[name] = finding
            continue
        try:
            evaluate_contrast(paired, spec["pair"])
            finding["evaluation"] = "accepted"
            finding["visible_to_production"] = False
            finding["notes"].append(
                "compact expander and pairing accepted this invalid compact record"
            )
        except Exception as exc:  # noqa: BLE001
            finding["evaluation"] = f"{type(exc).__name__}: {exc}"
            finding["notes"].append("rejected at evaluate_contrast")
        findings[name] = finding

    for name, spec in INVALID_STRATEGY_ROW_FIXTURES.items():
        finding = {
            "independent_match": spec["match"],
            "expander": "not used (strategy rows)",
            "pairing": None,
            "evaluation": None,
            "visible_to_production": True,
            "notes": [],
        }
        try:
            pair_strategy_rows(spec["rows"])
            finding["pairing"] = "accepted"
            finding["visible_to_production"] = False
            finding["notes"].append("pair_strategy_rows accepted invalid strategy rows")
        except Exception as exc:  # noqa: BLE001
            finding["pairing"] = f"{type(exc).__name__}: {exc}"
            finding["notes"].append("rejected at pair_strategy_rows")
        findings[f"rows:{name}"] = finding

    # Extra compact strategy X is dropped unless injected as a strategy row.
    extra_records = INVALID_PAIRED_FIXTURES["extra_strategy_key"]["records"]
    rows = rows_from_paired_fixture(extra_records)
    strategies = sorted({row["strategy"] for row in rows})
    findings["extra_strategy_key"]["notes"].append(
        f"expander emitted strategies {strategies}; compact key X was not copied"
    )
    extra_row = dict(rows[0])
    extra_row["strategy"] = "X"
    try:
        pair_strategy_rows(rows + [extra_row])
        findings["extra_strategy_key_injected_row"] = {
            "independent_match": "extra strategy key",
            "expander": "accepted after injecting X",
            "pairing": "accepted",
            "visible_to_production": False,
            "notes": ["injected X row was not rejected"],
        }
    except Exception as exc:  # noqa: BLE001
        findings["extra_strategy_key_injected_row"] = {
            "independent_match": "extra strategy key",
            "expander": "accepted after injecting X",
            "pairing": f"{type(exc).__name__}: {exc}",
            "visible_to_production": True,
            "notes": ["production pairing rejects an explicit extra strategy row"],
        }
    return findings


def hand_check() -> dict[str, Any]:
    independent = evaluate_pair(HAND_CHECK_RECORDS, ("C", "R"))
    production = production_contrast(HAND_CHECK_RECORDS, ("C", "R"))
    expected_lower = -2.0 * LN4 / 3.0
    expected_upper = 2.0 * LN4 / 3.0
    return {
        "expected_lower": expected_lower,
        "expected_upper": expected_upper,
        "hand_check_constants": (HAND_CHECK_LOWER, HAND_CHECK_UPPER),
        "independent": (independent["lower"], independent["upper"]),
        "production": (production["lower"], production["upper"]),
        "independent_matches_formula": _close(independent["lower"], expected_lower)
        and _close(independent["upper"], expected_upper),
        "production_matches_formula": _close(production["lower"], expected_lower)
        and _close(production["upper"], expected_upper),
        "production_matches_independent": _close(production["lower"], independent["lower"])
        and _close(production["upper"], independent["upper"]),
        "interval_class": (production["interval_class"], independent["interval_class"]),
    }


def evaluate_pairs_hand_check() -> list[str]:
    mismatches: list[str] = []
    paired = pair_strategy_rows(rows_from_paired_fixture(HAND_CHECK_RECORDS))
    pool = evaluate_pairs(paired)
    for pair in (("C", "R"), ("F", "C"), ("F", "R")):
        independent = evaluate_pair(HAND_CHECK_RECORDS, pair)
        label = {"C": "C", "F": "F", "R": "R"}
        key = f"{pair[0]}_minus_{pair[1]}"
        production = pool[key]
        for field in ("lower", "upper", "width"):
            if not _close(production[field], independent[field]):
                mismatches.append(
                    f"evaluate_pairs {pair} {field}: "
                    f"production={production[field]!r} independent={independent[field]!r}"
                )
        prod_mean = _metric_value(production["resolved_mean"])
        if not _close(prod_mean, independent["resolved_mean"]):
            mismatches.append(
                f"evaluate_pairs {pair} resolved_mean: "
                f"production={prod_mean!r} independent={independent['resolved_mean']!r}"
            )
        _ = label
    return mismatches


def main() -> None:
    print("HAND CHECK")
    for key, value in hand_check().items():
        print(f"  {key}: {value}")
    print()
    print("VALID FIXTURES")
    report = compare_valid_fixtures()
    n_fail = 0
    for name, mismatches in report.items():
        status = "OK" if not mismatches else "DISAGREE"
        if mismatches:
            n_fail += 1
        print(f"  {status} {name}")
        for item in mismatches:
            print(f"    {item}")
    print()
    print("EVALUATE_PAIRS HAND CHECK")
    pair_mismatches = evaluate_pairs_hand_check()
    if pair_mismatches:
        n_fail += 1
        for item in pair_mismatches:
            print(f"  DISAGREE {item}")
    else:
        print("  OK")
    print()
    print("INVALID COVERAGE")
    for name, finding in probe_invalid().items():
        print(f"  {name}")
        for key, value in finding.items():
            print(f"    {key}: {value}")
    print()
    print(f"fixture disagreements: {n_fail}")
    print(f"ln4={LN4} half={2*LN4/3} math_check={math.log(4.0)}")


if __name__ == "__main__":
    main()
