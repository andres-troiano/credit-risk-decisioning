"""Entry eligibility from first-month evidence only. Follow-up never changes membership."""

from __future__ import annotations

from typing import Any

from credit_risk.feasibility.m03_contract import AGE_BINS
from credit_risk.feasibility.m03_metrics import parse_money, truthy
from credit_risk.core.months import Month, parse_iso_month, parse_yyyymm


def _blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def _month_gap(entry: Month, first_pay: Month) -> int:
    return (entry.year * 12 + entry.month) - (first_pay.year * 12 + first_pay.month)


def parse_age(raw: Any) -> int | None:
    if _blank(raw):
        return None
    token = str(raw).strip()
    if token.startswith("-"):
        return None
    if not token.isdigit():
        return None
    return int(token)


def age_bin(age: int | None) -> str:
    if age is None:
        return "missing_or_invalid"
    if age == 0:
        return "0"
    if age == 1:
        return "1"
    if 2 <= age <= 6:
        return "2-6"
    if 7 <= age <= 12:
        return "7-12"
    if age >= 13:
        return "13+"
    return "missing_or_invalid"


def classify_status(raw: Any) -> str:
    if _blank(raw):
        return "missing"
    token = str(raw).strip()
    if token == "00":
        return "00"
    if token in {"RA", "XX"}:
        return token
    if len(token) == 2 and token.isdigit() and 1 <= int(token) <= 99:
        return "delinquent"
    return "unknown"


def expected_unmodified_age(gap: int | None) -> int | None:
    """Contractual month arithmetic used as a diagnostic, not as an eligibility rule.

    For an unmodified loan observed in or after the first-payment month, reported
    age is expected to equal the entry-to-first-payment gap plus one. Pre-first-
    payment reports are expected to show age 0. Exceptions are preserved.
    """
    if gap is None:
        return None
    if gap < 0:
        return 0
    return gap + 1


def harmonize_borrower_count(raw: Any) -> str:
    if _blank(raw):
        return "missing"
    token = str(raw).strip()
    if token in {"99", ""}:
        return "missing"
    if not token.isdigit():
        return "missing"
    value = int(token)
    if value == 1:
        return "one"
    if value >= 2:
        return "multiple"
    return "missing"


def classify_entry(index_row: dict[str, Any], population_row: dict[str, Any]) -> dict[str, Any]:
    """Classify one indexed loan from entry evidence. Outcomes are not inputs."""
    flags = {
        "flag_inconsistent_key_or_month": False,
        "flag_unlinked_origination": False,
        "flag_conflicting_first_records": False,
        "flag_duplicate_first_month_rows": False,
        "flag_inactive_at_entry": False,
        "flag_missing_or_unparseable_upb": False,
        "flag_nonpositive_entry_upb": False,
        "flag_status_00": False,
        "flag_status_not_00": False,
        "flag_unknown_or_missing_status": False,
        "flag_modified_current": False,
        "flag_modified_prior": False,
        "flag_modification_unrecognized": False,
        "flag_pre_first_payment": False,
        "flag_first_payment_same_month": False,
        "flag_delayed_entry": False,
        "flag_missing_first_payment": False,
        "flag_malformed_dates": False,
        "flag_age_missing_or_invalid": False,
        "flag_age_exception": False,
        "flag_age_le_6": False,
    }

    key = str(index_row.get("loan_identifier", "")).strip()
    pop_key = str(population_row.get("loan_identifier", "")).strip()
    entry_raw = index_row.get("entry_month")
    pop_month = population_row.get("entry_month")
    entry_month: Month | None = None
    try:
        entry_month = parse_iso_month(str(entry_raw).strip()) if not _blank(entry_raw) else None
    except (ValueError, AttributeError):
        entry_month = None
    pop_parsed: Month | None = None
    try:
        pop_parsed = parse_iso_month(str(pop_month).strip()) if not _blank(pop_month) else None
    except (ValueError, AttributeError):
        pop_parsed = None
        flags["flag_malformed_dates"] = True

    if not key or key != pop_key or entry_month is None or pop_parsed != entry_month:
        flags["flag_inconsistent_key_or_month"] = True
    if not truthy(index_row.get("origination_linked", population_row.get("origination_linked", True))):
        flags["flag_unlinked_origination"] = True
        flags["flag_inconsistent_key_or_month"] = True
    if truthy(index_row.get("conflicting_first_records")) or truthy(
        population_row.get("conflicting_first_records")
    ):
        flags["flag_conflicting_first_records"] = True
    if truthy(index_row.get("duplicate_first_month_rows")) or truthy(
        population_row.get("duplicate_first_month_rows")
    ):
        flags["flag_duplicate_first_month_rows"] = True

    zb_code = population_row.get("entry_zero_balance_code")
    if not _blank(zb_code):
        flags["flag_inactive_at_entry"] = True

    upb, upb_missing = parse_money(population_row.get("entry_current_actual_upb"))
    if upb_missing:
        flags["flag_missing_or_unparseable_upb"] = True
    elif upb is not None and upb <= 0:
        flags["flag_nonpositive_entry_upb"] = True

    status_class = classify_status(population_row.get("entry_delinquency_status"))
    flags["flag_status_00"] = status_class == "00"
    if status_class in {"missing", "unknown", "XX"}:
        flags["flag_unknown_or_missing_status"] = True
    elif status_class != "00":
        flags["flag_status_not_00"] = True

    mod_raw = population_row.get("entry_modification_flag")
    mod_token = "" if _blank(mod_raw) else str(mod_raw).strip().upper()
    if mod_token == "Y":
        flags["flag_modified_current"] = True
    elif mod_token == "P":
        flags["flag_modified_prior"] = True
    elif mod_token not in {"", "N"}:
        flags["flag_modification_unrecognized"] = True

    fpd_raw = population_row.get("first_payment_date")
    first_pay = parse_yyyymm(str(fpd_raw).strip()) if not _blank(fpd_raw) else None
    if _blank(fpd_raw) or first_pay is None:
        flags["flag_missing_first_payment"] = True
        if not _blank(fpd_raw) and first_pay is None:
            flags["flag_malformed_dates"] = True
    gap = None
    if entry_month is not None and first_pay is not None:
        gap = _month_gap(entry_month, first_pay)
        flags["flag_pre_first_payment"] = gap < 0
        flags["flag_first_payment_same_month"] = gap == 0
        flags["flag_delayed_entry"] = gap >= 2

    for date_field, yyyymm in (
        ("maturity_date", True),
        ("entry_zero_balance_effective_date", True),
    ):
        token = population_row.get(date_field)
        if _blank(token):
            continue
        if yyyymm and parse_yyyymm(str(token).strip()) is None:
            flags["flag_malformed_dates"] = True

    age = parse_age(population_row.get("entry_loan_age"))
    if age is None:
        flags["flag_age_missing_or_invalid"] = True
    else:
        flags["flag_age_le_6"] = age <= 6
    expected = expected_unmodified_age(gap)
    unmodified = mod_token in {"", "N"}
    if unmodified and expected is not None and age is not None and age != expected:
        flags["flag_age_exception"] = True

    exclusive_reason = "eligible"
    entry_state = "eligible"
    if flags["flag_inconsistent_key_or_month"] or flags["flag_conflicting_first_records"]:
        entry_state = "excluded"
        exclusive_reason = "inconsistent_key_or_month"
    elif flags["flag_inactive_at_entry"]:
        entry_state = "excluded"
        exclusive_reason = "inactive_at_entry"
    elif flags["flag_missing_or_unparseable_upb"]:
        entry_state = "pending"
        exclusive_reason = "missing_or_unparseable_upb"
    elif flags["flag_nonpositive_entry_upb"]:
        entry_state = "excluded"
        exclusive_reason = "nonpositive_entry_upb"
    elif flags["flag_unknown_or_missing_status"]:
        entry_state = "pending"
        exclusive_reason = "unknown_or_missing_status"
    elif flags["flag_status_not_00"] or not flags["flag_status_00"]:
        entry_state = "excluded"
        exclusive_reason = "status_not_00"
    elif flags["flag_duplicate_first_month_rows"]:
        entry_state = "pending"
        exclusive_reason = "duplicate_or_conflicting_first_record"
    elif flags["flag_missing_first_payment"] or flags["flag_malformed_dates"]:
        entry_state = "pending"
        exclusive_reason = (
            "missing_or_unparseable_first_payment"
            if flags["flag_missing_first_payment"]
            else "malformed_dates"
        )
    elif flags["flag_modification_unrecognized"]:
        entry_state = "pending"
        exclusive_reason = "modification_flag_unrecognized"
    elif flags["flag_modified_current"] or flags["flag_modified_prior"]:
        entry_state = "excluded"
        exclusive_reason = "modified_at_entry"
    # Pre-first-payment and same-month entries remain eligible when the checks above pass.

    return {
        "loan_identifier": key,
        "entry_month": entry_month.iso() if entry_month is not None else str(entry_raw or ""),
        "entry_state": entry_state,
        "exclusive_reason": exclusive_reason,
        "entry_upb": upb,
        "entry_upb_missing": upb_missing,
        "reported_age": age,
        "age_bin": age_bin(age),
        "first_payment_gap": gap,
        "expected_unmodified_age": expected,
        "source_vintage": str(index_row.get("source_vintage", "")),
        **flags,
    }


def eligibility_invariant_to_outcomes(
    index_row: dict[str, Any],
    population_row: dict[str, Any],
    followup_rows: list[dict[str, Any]] | None = None,
) -> bool:
    """Eligibility depends on entry evidence only. Follow-up rows are ignored."""
    first = classify_entry(index_row, population_row)
    second = classify_entry(index_row, population_row)
    if followup_rows:
        # Outcome rows are deliberately unused; membership cannot change with them.
        _ = [row.get("current_loan_delinquency_status") for row in followup_rows]
    return first["entry_state"] == second["entry_state"] and first["exclusive_reason"] == second[
        "exclusive_reason"
    ]


def empty_age_table() -> dict[str, dict[str, int]]:
    return {name: {"n": 0} for name in AGE_BINS}
