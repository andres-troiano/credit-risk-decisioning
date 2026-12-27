"""Run frozen independent outcome cases through the actual classifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from credit_risk.analytical_dataset.m1_outcomes import classify_loan_outcome
from credit_risk.analytical_dataset.m12_contract import CLASSIFIER_RETURN_FIELDS, INTERFACE_VERSION

CASES_PATH = Path(__file__).resolve().parent / "m12_independent" / "cases.json"

# Frozen fixture uses JSON null and integer offsets. The interface stores empty
# strings and string offsets. Normalize only those representations.
_EMPTY_EVIDENCE_FIELDS = {
    "first_event_month",
    "first_event_offset",
    "first_event_status",
    "exit_month",
    "exit_offset",
    "exit_code",
    "exit_effective_date",
}
_OFFSET_FIELDS = {"first_event_offset", "exit_offset"}

# Known frozen disagreements. Each record is case-and-field specific.
# Frozen fixture expectations stay intact.
# SYN-IND-0017 exit fields now match the frozen empty tuple after the
# duplicate-exit storage rule. Only the primary-reason disagreement remains.
KNOWN_DISCREPANCIES: tuple[dict[str, Any], ...] = (
    {
        "case_id": "SYN-IND-0017",
        "field": "primary_reason",
        "frozen_expected": "conflicting_duplicates",
        "adjudicated_expected": "other_exit",
        "kind": "frozen_interface_precedence",
        "rationale": (
            "The frozen unresolved precedence ranks other_exit before "
            "conflicting_duplicates. Offset 4 has status 00 on both copies and "
            "exit code 09 on one copy. The reason is not changed to match the "
            "frozen expectation."
        ),
    },
)

_DISCREPANCY_INDEX = {
    (item["case_id"], item["field"]): item for item in KNOWN_DISCREPANCIES
}


def _load_cases() -> dict:
    payload = json.loads(CASES_PATH.read_text())
    assert payload.get("interface_version") == INTERFACE_VERSION
    assert payload.get("frozen") is True
    return payload


def _normalize_rows(rows: list[dict]) -> list[dict[str, str]]:
    """Documented input serialization only: JSON null -> empty string, ints -> str."""
    normalized = []
    for row in rows:
        copied = {key: "" if value is None else str(value) for key, value in row.items()}
        normalized.append(copied)
    return normalized


def _normalize_expected(field: str, value):
    """Documented comparison serialization. Never coerce a null label or missing offset."""
    if field == "binary_label":
        return value
    if field in _EMPTY_EVIDENCE_FIELDS and value is None:
        return ""
    if field in _OFFSET_FIELDS and value is not None:
        return str(value)
    return value


def _classify_case(case: dict) -> dict:
    return classify_loan_outcome(
        loan_identifier=case["loan_identifier"],
        decision_month=case["decision_month"],
        followup_rows=_normalize_rows(case["followup_rows"]),
    )


def _values_match(field: str, frozen_value, actual) -> bool:
    target = _normalize_expected(field, frozen_value)
    if field == "binary_label" and frozen_value is None:
        return actual is None
    return actual == target


def compare_decided_case(case: dict, observed: dict) -> list[str]:
    """Compare one decided case. Known discrepancies must be recorded by field."""
    failures: list[str] = []
    case_id = case["id"]
    expected = dict(case["expected"] or {})
    missing = [name for name in CLASSIFIER_RETURN_FIELDS if name not in observed]
    if missing:
        return [f"{case_id}: missing fields"]
    unused_adjudications = {
        field
        for rec_id, field in _DISCREPANCY_INDEX
        if rec_id == case_id
    }
    for field, value in expected.items():
        actual = observed.get(field)
        record = _DISCREPANCY_INDEX.get((case_id, field))
        if record is None:
            if not _values_match(field, value, actual):
                failures.append(f"{case_id}:{field}")
            continue
        unused_adjudications.discard(field)
        if value != record["frozen_expected"]:
            failures.append(f"{case_id}:{field}: frozen expectation changed")
            continue
        if _values_match(field, value, actual):
            failures.append(f"{case_id}:{field}: recorded discrepancy is no longer present")
            continue
        if "adjudicated_expected" in record:
            if actual != record["adjudicated_expected"]:
                failures.append(f"{case_id}:{field}: adjudicated value mismatch")
        elif actual in (None, "", 0, "0"):
            failures.append(f"{case_id}:{field}: unspecified exit evidence collapsed")
    if unused_adjudications:
        failures.append(
            f"{case_id}: adjudication without frozen field {sorted(unused_adjudications)}"
        )
    return failures


def test_independent_fixture_is_frozen_and_nonempty() -> None:
    payload = _load_cases()
    cases = payload["cases"]
    assert len(cases) >= 16
    ids = [case["id"] for case in cases]
    assert len(ids) == len(set(ids))
    blob = json.dumps(payload).lower()
    required_tokens = (
        "offset",
        "year",
        "unsorted",
        "cure",
        "gap",
        "payoff",
        "missing",
        "ra",
        "duplicate",
        "collision",
        "exit",
        "month",
        "mask",
        "availab",
        "adversar",
    )
    missing = [token for token in required_tokens if token not in blob]
    assert not missing, missing


def test_documented_normalization_keeps_null_label_and_missing_offset() -> None:
    assert _normalize_expected("binary_label", None) is None
    assert _normalize_expected("first_event_offset", None) == ""
    assert _normalize_expected("exit_offset", None) == ""
    assert _normalize_expected("exit_offset", None) != 0
    assert _normalize_expected("exit_offset", None) != "0"
    assert _normalize_expected("first_event_offset", 4) == "4"


def test_classifier_output_types_match_frozen_interface() -> None:
    unresolved = classify_loan_outcome(
        loan_identifier="SYN-TYPE-U",
        decision_month="2015-01",
        followup_rows=[],
    )
    periods = [
        "2015-02",
        "2015-03",
        "2015-04",
        "2015-05",
        "2015-06",
        "2015-07",
        "2015-08",
        "2015-09",
        "2015-10",
        "2015-11",
        "2015-12",
        "2016-01",
        "2016-02",
        "2016-03",
        "2016-04",
        "2016-05",
        "2016-06",
        "2016-07",
        "2016-08",
        "2016-09",
        "2016-10",
        "2016-11",
        "2016-12",
        "2017-01",
    ]
    negative = classify_loan_outcome(
        loan_identifier="SYN-TYPE-N",
        decision_month="2015-01",
        followup_rows=[
            {
                "index_version": "synthetic",
                "loan_identifier": "SYN-TYPE-N",
                "entry_month": "2015-01",
                "period": period,
                "months_since_entry": str(offset),
                "current_loan_delinquency_status": "00",
                "current_actual_upb": "100000.00",
                "zero_balance_code": "",
                "zero_balance_effective_date": "",
            }
            for offset, period in enumerate(periods, start=1)
        ],
    )
    positive = classify_loan_outcome(
        loan_identifier="SYN-TYPE-E",
        decision_month="2015-01",
        followup_rows=[
            {
                "index_version": "synthetic",
                "loan_identifier": "SYN-TYPE-E",
                "entry_month": "2015-01",
                "period": "2015-02",
                "months_since_entry": "1",
                "current_loan_delinquency_status": "03",
                "current_actual_upb": "100000.00",
                "zero_balance_code": "",
                "zero_balance_effective_date": "",
            }
        ],
    )
    assert tuple(unresolved) == CLASSIFIER_RETURN_FIELDS
    assert unresolved["binary_label"] is None
    assert unresolved["first_event_offset"] == ""
    assert unresolved["exit_offset"] == ""
    assert unresolved["first_event_offset"] != 0
    assert unresolved["exit_offset"] != "0"
    assert type(negative["binary_label"]) is int
    assert negative["binary_label"] == 0
    assert type(positive["binary_label"]) is int
    assert positive["binary_label"] == 1
    assert type(positive["first_event_offset"]) is str
    assert positive["first_event_offset"] == "1"
    for payload in (unresolved, negative, positive):
        assert payload["outcome_state"] in {"E", "N", "U"}
        assert payload["early_payoff"] in {"true", "false"}
        assert payload["onset_uncertain"] in {"true", "false"}
        assert payload["unresolved_collision"] in {"true", "false"}
        for name in CLASSIFIER_RETURN_FIELDS:
            if name.startswith("flag_"):
                assert payload[name] in {"true", "false"}


def test_independent_cases_against_classifier() -> None:
    payload = _load_cases()
    failures: list[str] = []
    undecided = 0
    decided = 0
    used_discrepancies: set[tuple[str, str]] = set()
    for case in payload["cases"]:
        if case.get("undecided"):
            undecided += 1
            assert case.get("expected") in (None, {})
            continue
        decided += 1
        observed = _classify_case(case)
        case_failures = compare_decided_case(case, observed)
        failures.extend(case_failures)
        for field in case.get("expected") or {}:
            if (case["id"], field) in _DISCREPANCY_INDEX:
                used_discrepancies.add((case["id"], field))
        if case["id"] == "SYN-IND-0017":
            assert case["expected"]["outcome_state"] == "U"
            assert case["expected"]["binary_label"] is None
            assert observed["outcome_state"] == "U"
            assert observed["binary_label"] is None
            assert observed["exit_month"] == ""
            assert observed["exit_offset"] == ""
            assert observed["exit_code"] == ""
            assert observed["exit_effective_date"] == ""
            assert observed["primary_reason"] == "other_exit"
    missing_records = set(_DISCREPANCY_INDEX) - used_discrepancies
    assert decided == 32
    assert undecided == 8
    assert not missing_records, missing_records
    assert not failures, failures


def test_runner_fails_on_incorrect_state_label_or_reason() -> None:
    payload = _load_cases()
    by_id = {case["id"]: case for case in payload["cases"]}
    negative = by_id["SYN-IND-0001"]
    unresolved = by_id["SYN-IND-0029"]
    observed_n = _classify_case(negative)
    observed_u = _classify_case(unresolved)
    observed_0017 = _classify_case(by_id["SYN-IND-0017"])

    mutated_state = dict(observed_n)
    mutated_state["outcome_state"] = "E"
    assert compare_decided_case(negative, mutated_state)

    mutated_label = dict(observed_u)
    mutated_label["binary_label"] = 0
    assert mutated_label["binary_label"] is not None
    assert compare_decided_case(unresolved, mutated_label)

    mutated_reason = dict(observed_n)
    mutated_reason["primary_reason"] = "other"
    assert compare_decided_case(negative, mutated_reason)

    mutated_0017_label = dict(observed_0017)
    mutated_0017_label["binary_label"] = 0
    assert compare_decided_case(by_id["SYN-IND-0017"], mutated_0017_label)

    mutated_0017_state = dict(observed_0017)
    mutated_0017_state["outcome_state"] = "N"
    assert compare_decided_case(by_id["SYN-IND-0017"], mutated_0017_state)


def test_syn_ind_0017_row_order_does_not_change_result() -> None:
    payload = _load_cases()
    case = next(item for item in payload["cases"] if item["id"] == "SYN-IND-0017")
    forward = _classify_case(case)
    reversed_case = dict(case)
    reversed_case["followup_rows"] = list(reversed(case["followup_rows"]))
    reverse = _classify_case(reversed_case)
    assert reverse == forward
    assert reverse["outcome_state"] == "U"
    assert reverse["binary_label"] is None
    assert reverse["unresolved_collision"] == "false"
    assert reverse["exit_month"] == ""
    assert reverse["exit_offset"] == ""
    assert reverse["exit_code"] == ""
    assert reverse["exit_effective_date"] == ""
    copies = [row for row in case["followup_rows"] if str(row["period"]) == "2015-05"]
    assert {str(row.get("zero_balance_code") or "") for row in copies} == {"", "09"}
    assert all(str(row.get("current_loan_delinquency_status")) == "00" for row in copies)
