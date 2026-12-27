"""M0.2 population and feature-availability audit (synthetic-safe).

Provisional entry state precedence (overlapping flags are retained on the row):
1. ``fails_basic_checks`` if any definite-failure flag is true.
2. Else ``needs_review`` if any review flag is true.
3. Else ``passes_basic_checks``.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from credit_risk.feasibility.m02_contract import (
    AUDIT_VERSION,
    POPULATION_EVIDENCE_FIELDS,
    POPULATION_STATES,
)
from credit_risk.core.months import Month, parse_iso_month, parse_yyyymm

# Definite-failure flags (any true => fails_basic_checks).
_FAIL_FLAGS: tuple[str, ...] = (
    "flag_unlinked_origination",
    "flag_conflicting_first_records",
    "flag_invalid_entry_month",
    "flag_index_month_mismatch",
    "flag_inactive_zero_balance_at_entry",
    "flag_nonpositive_entry_upb",
    "flag_entry_status_delinquent",
    "flag_entry_status_reo",
)

# Review flags (any true => needs_review when no fail flag is true).
# Seasoning and delayed-entry flags are emitted for waterfall/disputed treatments but
# are not state-driving diagnostics (see milestone 2.1).
_STATE_REVIEW_FLAGS: tuple[str, ...] = (
    "flag_duplicate_first_month_rows",
    "flag_missing_or_unparseable_entry_upb",
    "flag_unknown_or_missing_status",
    "flag_status_other",
    "flag_missing_or_unparseable_first_payment_date",
    "flag_pre_first_payment_entry",
    "flag_first_payment_same_month_as_entry",
    "flag_status_00_pre_first_payment",
    "flag_age_missing_or_unparseable",
    "flag_age_discrepancy",
    "flag_modified_current",
    "flag_modified_prior",
    "flag_modification_other",
    "flag_malformed_dates",
)

_DIAGNOSTIC_ONLY_FLAGS: tuple[str, ...] = (
    "flag_seasoned_age_gt_1",
    "flag_seasoned_age_gt_6",
    "flag_seasoned_age_gt_12",
    "flag_delayed_entry_after_first_payment",
)

_FEATURE_AVAILABILITY_DOCS: tuple[dict[str, Any], ...] = (
    {
        "feature": "origination_credit_score_classic_fico",
        "meaning": "Classic FICO credit score at origination (not VantageScore).",
        "source": "Origination file, field classic_fico.",
        "missing_codes": ("9999",),
        "plausible_range": "300-850",
        "timing": "Origination; static after funding.",
        "historical_notes": "Primary disclosed score for older vintages.",
        "possible_backfill": "Later releases may revise scores; treat as origination-time disclosure.",
        "recommendation": "retain",
        "predictor_notes": (
            "Exclude loan identifiers, later modifications, future payments, exits, and losses."
        ),
    },
    {
        "feature": "origination_credit_score_vantagescore_4_0",
        "meaning": "VantageScore 4.0 at origination; distinct from Classic FICO.",
        "source": "Origination file, field vantagescore_4_0.",
        "missing_codes": ("9999",),
        "plausible_range": "300-850",
        "timing": "Origination; added in a later release and may be backfilled.",
        "historical_notes": "Do not substitute for Classic FICO; coverage may be sparse early.",
        "possible_backfill": "May appear on older loans when files were refreshed.",
        "recommendation": "restrict",
        "predictor_notes": (
            "Document separately from Classic FICO; exclude identifiers and post-origination outcomes."
        ),
    },
    {
        "feature": "original_ltv",
        "meaning": "Original loan-to-value ratio at origination.",
        "source": "Origination file, field original_ltv.",
        "missing_codes": ("999",),
        "plausible_range": "2018Q1 and prior: 6-105; 2018Q2 and later: 1-998.",
        "timing": "Origination.",
        "historical_notes": "Definition and disclosed range shifted around 2018Q2.",
        "possible_backfill": "Possible on refreshed extracts.",
        "recommendation": "retain",
        "predictor_notes": "Not entry LTV; origination only.",
    },
    {
        "feature": "original_dti",
        "meaning": "Original debt-to-income ratio at origination.",
        "source": "Origination file, field original_dti.",
        "missing_codes": ("999",),
        "plausible_range": "0-65; ratios above 65 and HARP loans coded 999.",
        "timing": "Origination.",
        "historical_notes": "High-DTI and HARP often missing via 999.",
        "possible_backfill": "Possible on refreshed extracts.",
        "recommendation": "retain",
        "predictor_notes": "Origination only.",
    },
    {
        "feature": "original_principal",
        "meaning": "Original unpaid principal balance at origination.",
        "source": "Origination file, field original_upb.",
        "missing_codes": (),
        "plausible_range": "Positive dollars; rounded to nearest $1,000 in source.",
        "timing": "Origination.",
        "historical_notes": "Rounded disclosure; not the same as entry UPB.",
        "possible_backfill": "Unlikely to change after origination.",
        "recommendation": "retain",
        "predictor_notes": "Use origination UPB, not entry balance.",
    },
    {
        "feature": "contractual_rate",
        "meaning": "Original interest rate on the note.",
        "source": "Origination file, field original_interest_rate.",
        "missing_codes": (),
        "plausible_range": "Typical mortgage note rates for era.",
        "timing": "Origination.",
        "historical_notes": "Contractual; modifications after entry are out of scope for V1 predictors.",
        "possible_backfill": "Origination static.",
        "recommendation": "retain",
        "predictor_notes": "Exclude later modification terms.",
    },
    {
        "feature": "original_term",
        "meaning": "Original amortization term in months.",
        "source": "Origination file, field original_loan_term.",
        "missing_codes": (),
        "plausible_range": "Positive integer months.",
        "timing": "Origination.",
        "historical_notes": "Contractual term at funding.",
        "possible_backfill": "Origination static.",
        "recommendation": "retain",
        "predictor_notes": "Remaining maturity at entry is exposure/diagnostic only.",
    },
    {
        "feature": "loan_purpose",
        "meaning": "Purpose of loan (purchase, cash-out, etc.).",
        "source": "Origination file, field loan_purpose.",
        "missing_codes": ("9",),
        "plausible_range": "P/C/N/R per guide.",
        "timing": "Origination.",
        "historical_notes": "Code 9 = missing.",
        "possible_backfill": "Origination static.",
        "recommendation": "retain",
        "predictor_notes": "Categorical origination attribute.",
    },
    {
        "feature": "occupancy",
        "meaning": "Occupancy status (primary, investment, second home).",
        "source": "Origination file, field occupancy_status.",
        "missing_codes": ("9",),
        "plausible_range": "P/I/S per guide.",
        "timing": "Origination.",
        "historical_notes": "Code 9 = missing.",
        "possible_backfill": "Origination static.",
        "recommendation": "retain",
        "predictor_notes": "Origination only.",
    },
    {
        "feature": "borrower_count",
        "meaning": "Number of borrowers.",
        "source": "Origination file, field number_of_borrowers.",
        "missing_codes": ("99",),
        "plausible_range": "2018Q1 and prior: 1 or 2 (2 means >1); 2018Q2+ exact count.",
        "timing": "Origination.",
        "historical_notes": "Encoding rule change at 2018Q2.",
        "possible_backfill": "Origination static.",
        "recommendation": "restrict",
        "predictor_notes": "Harmonize pre/post 2018Q2 encoding before modeling.",
    },
    {
        "feature": "entry_current_actual_upb",
        "meaning": "Reported current UPB at the decision month (exposure accounting).",
        "source": "Population entry field entry_current_actual_upb.",
        "missing_codes": ("",),
        "plausible_range": "Positive dollars when active; rounded early per guide.",
        "timing": "Entry month only; not a section-3 predictor.",
        "historical_notes": (
            "Rounded to nearest $1,000 when loan age <= 6 months and UPB > $500; "
            "not rounded for modified loans."
        ),
        "possible_backfill": "N/A at entry.",
        "recommendation": "exclude",
        "predictor_notes": "Reserve for exposure weights; not proposed as a predictor.",
    },
)

# Present on population view but not proposed as section-3 predictors.
_AUXILIARY_FIELD_NOTES: tuple[dict[str, str], ...] = (
    {"field": "channel", "role": "present; not a default predictor"},
    {"field": "property_type", "role": "present; not a default predictor"},
    {"field": "number_of_units", "role": "present; not a default predictor"},
    {"field": "postal_code", "role": "present; identifier-related; exclude from predictors"},
    {"field": "original_cltv", "role": "present; not in initial predictor set"},
    {
        "field": "entry_remaining_months_to_legal_maturity",
        "role": "present; diagnostic/exposure context only",
    },
    {"field": "entry_loan_age", "role": "present; seasoning diagnostic; not a default predictor"},
    {
        "field": "entry_modification_flag",
        "role": "present; eligibility/diagnostic; post-origination",
    },
    {
        "field": "entry_delinquency_status",
        "role": "eligibility evidence at entry; not a section-3 predictor",
    },
)

_UNOBSERVABLE_AFTER_M01: tuple[str, ...] = (
    "later_performance_beyond_entry",
    "defect_settlement_date",
    "non_allowlisted_origination_fields",
)


def _bflag(value: bool) -> str:
    return "true" if value else "false"


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n", ""}:
            return False
    return bool(value)


def _is_blank(token: Any) -> bool:
    if token is None:
        return True
    return str(token).strip() == ""


def _month_gap(entry: Month, first_pay: Month) -> int:
    return (entry.year * 12 + entry.month) - (first_pay.year * 12 + first_pay.month)


def _parse_upb(raw: Any) -> tuple[str | None, float | None, bool]:
    if _is_blank(raw):
        return None, None, True
    raw_s = str(raw).strip()
    try:
        parsed = float(raw_s.replace(",", ""))
    except ValueError:
        return raw_s, None, True
    return raw_s, parsed, False


def _parse_age(raw: Any) -> int | None:
    if _is_blank(raw):
        return None
    try:
        return int(str(raw).strip())
    except ValueError:
        return None


def _classify_status(raw: Any) -> tuple[bool, bool, bool, bool, bool]:
    """Return is_00, delinquent, reo, unknown, other."""
    if _is_blank(raw):
        return False, False, False, True, False
    token = str(raw).strip()
    if token == "00":
        return True, False, False, False, False
    if token == "RA":
        return False, False, True, False, False
    if token == "XX":
        return False, False, False, True, False
    if len(token) == 2 and token.isdigit():
        n = int(token)
        if n == 0:
            return True, False, False, False, False
        if 1 <= n <= 99:
            return False, True, False, False, False
    return False, False, False, True, True


def _date_malformed(token: Any, *, yyyymm: bool) -> bool:
    if _is_blank(token):
        return False
    s = str(token).strip()
    if yyyymm:
        return parse_yyyymm(s) is None
    try:
        parse_iso_month(s)
        return False
    except (ValueError, AttributeError):
        return True


def _assign_provisional_state(flags: dict[str, str]) -> str:
    if any(flags[name] == "true" for name in _FAIL_FLAGS):
        return POPULATION_STATES[1]  # fails_basic_checks
    if any(flags[name] == "true" for name in _STATE_REVIEW_FLAGS):
        return POPULATION_STATES[2]  # needs_review
    return POPULATION_STATES[0]  # passes_basic_checks


def audit_population_loan(
    index_row: dict,
    population_row: dict,
    *,
    run_id: str,
) -> dict:
    flags: dict[str, str] = {name: "false" for name in POPULATION_EVIDENCE_FIELDS if name.startswith("flag_")}

    entry_month_raw = index_row.get("entry_month")
    entry_upb_raw, entry_upb_parsed, entry_upb_missing = _parse_upb(
        population_row.get("entry_current_actual_upb")
    )

    entry_month_parsed: Month | None = None
    invalid_entry_month = False
    if _is_blank(entry_month_raw):
        invalid_entry_month = True
    else:
        try:
            entry_month_parsed = parse_iso_month(str(entry_month_raw).strip())
        except (ValueError, AttributeError):
            invalid_entry_month = True

    pop_entry_month = population_row.get("entry_month")
    index_month_mismatch = False
    if not invalid_entry_month and population_row and not _is_blank(pop_entry_month):
        try:
            pop_m = parse_iso_month(str(pop_entry_month).strip())
            index_month_mismatch = pop_m != entry_month_parsed
        except (ValueError, AttributeError):
            index_month_mismatch = True

    unlinked = not _coerce_bool(index_row.get("origination_linked"))
    conflicting = _coerce_bool(index_row.get("conflicting_first_records")) or _coerce_bool(
        population_row.get("conflicting_first_records")
    )
    duplicate_first = _coerce_bool(index_row.get("duplicate_first_month_rows")) or _coerce_bool(
        population_row.get("duplicate_first_month_rows")
    )

    zb_code = population_row.get("entry_zero_balance_code")
    inactive = not _is_blank(zb_code)

    status_raw = population_row.get("entry_delinquency_status")
    is_00, delinquent, reo, status_unknown, status_other = _classify_status(status_raw)

    fpd_raw = population_row.get("first_payment_date")
    first_pay_month = parse_yyyymm(str(fpd_raw).strip()) if not _is_blank(fpd_raw) else None
    missing_fpd = _is_blank(fpd_raw) or first_pay_month is None

    pre_first = False
    same_month = False
    delayed_entry = False
    if entry_month_parsed is not None and first_pay_month is not None:
        gap = _month_gap(entry_month_parsed, first_pay_month)
        pre_first = gap < 0
        same_month = gap == 0
        delayed_entry = gap > 1

    mod_raw = population_row.get("entry_modification_flag")
    mod_token = "" if _is_blank(mod_raw) else str(mod_raw).strip().upper()
    modified_current = mod_token == "Y"
    modified_prior = mod_token == "P"
    modification_other = mod_token not in {"", "Y", "P"} and not _is_blank(mod_raw)

    age_val = _parse_age(population_row.get("entry_loan_age"))
    age_missing = age_val is None

    age_discrepancy = False
    apply_age_formula = (
        entry_month_parsed is not None
        and first_pay_month is not None
        and not missing_fpd
        and mod_token == ""
        and not pre_first
    )
    if apply_age_formula and age_val is not None:
        expected_age = _month_gap(entry_month_parsed, first_pay_month) + 1
        age_discrepancy = age_val != expected_age

    malformed = False
    malformed = malformed or _date_malformed(fpd_raw, yyyymm=True)
    malformed = malformed or _date_malformed(population_row.get("maturity_date"), yyyymm=True)
    malformed = malformed or _date_malformed(
        population_row.get("entry_zero_balance_effective_date"), yyyymm=True
    )
    malformed = malformed or _date_malformed(pop_entry_month, yyyymm=False)
    if not _is_blank(entry_month_raw):
        malformed = malformed or _date_malformed(entry_month_raw, yyyymm=False)

    nonpositive_upb = entry_upb_parsed is not None and entry_upb_parsed <= 0

    flags["flag_unlinked_origination"] = _bflag(unlinked)
    flags["flag_conflicting_first_records"] = _bflag(conflicting)
    flags["flag_duplicate_first_month_rows"] = _bflag(duplicate_first)
    flags["flag_invalid_entry_month"] = _bflag(invalid_entry_month)
    flags["flag_index_month_mismatch"] = _bflag(index_month_mismatch)
    flags["flag_inactive_zero_balance_at_entry"] = _bflag(inactive)
    flags["flag_missing_or_unparseable_entry_upb"] = _bflag(entry_upb_missing)
    flags["flag_nonpositive_entry_upb"] = _bflag(nonpositive_upb)
    flags["flag_unknown_or_missing_status"] = _bflag(status_unknown)
    flags["flag_entry_status_delinquent"] = _bflag(delinquent)
    flags["flag_entry_status_reo"] = _bflag(reo)
    flags["flag_status_other"] = _bflag(status_other)
    flags["flag_missing_or_unparseable_first_payment_date"] = _bflag(missing_fpd)
    flags["flag_pre_first_payment_entry"] = _bflag(pre_first)
    flags["flag_first_payment_same_month_as_entry"] = _bflag(same_month)
    flags["flag_status_00"] = _bflag(is_00)
    flags["flag_status_00_pre_first_payment"] = _bflag(is_00 and pre_first)
    flags["flag_age_missing_or_unparseable"] = _bflag(age_missing)
    flags["flag_age_discrepancy"] = _bflag(age_discrepancy)
    flags["flag_seasoned_age_gt_1"] = _bflag(age_val is not None and age_val > 1)
    flags["flag_seasoned_age_gt_6"] = _bflag(age_val is not None and age_val > 6)
    flags["flag_seasoned_age_gt_12"] = _bflag(age_val is not None and age_val > 12)
    flags["flag_delayed_entry_after_first_payment"] = _bflag(delayed_entry)
    flags["flag_modified_current"] = _bflag(modified_current)
    flags["flag_modified_prior"] = _bflag(modified_prior)
    flags["flag_modification_other"] = _bflag(modification_other)
    flags["flag_malformed_dates"] = _bflag(malformed)

    row: dict[str, Any] = {
        "index_version": index_row.get("index_version"),
        "run_id": run_id,
        "audit_version": AUDIT_VERSION,
        "loan_identifier": index_row.get("loan_identifier"),
        "entry_month": entry_month_raw,
        "provisional_state": _assign_provisional_state(flags),
        "entry_upb_raw": entry_upb_raw,
        "entry_upb_parsed": entry_upb_parsed,
        "entry_upb_missing": entry_upb_missing,
        **flags,
    }
    return {key: row[key] for key in POPULATION_EVIDENCE_FIELDS}


def _delayed_entry_signs_by_vintage(
    index_rows: list[dict],
    evidence_rows: list[dict],
) -> dict[str, dict[str, dict[str, int]]]:
    ev_by_key = {row["loan_identifier"]: row for row in evidence_rows}
    delayed_by_vintage_entry: dict[str, dict[str, dict[str, int]]] = {}
    for index_row in index_rows:
        key = index_row["loan_identifier"]
        ev = ev_by_key.get(key)
        if ev is None:
            continue
        vintage = str(index_row.get("source_vintage", "unknown"))
        entry_m = str(ev.get("entry_month"))
        outer = delayed_by_vintage_entry.setdefault(vintage, {})
        inner = outer.setdefault(entry_m, {"n": 0, "n_delayed_entry_flag": 0})
        inner["n"] += 1
        if ev["flag_delayed_entry_after_first_payment"] == "true":
            inner["n_delayed_entry_flag"] += 1
    return delayed_by_vintage_entry


def audit_population(
    index_rows: list[dict],
    population_rows: list[dict],
    *,
    run_id: str,
) -> tuple[list[dict], dict]:
    pop_by_key = {row["loan_identifier"]: row for row in population_rows}
    evidence_rows: list[dict] = []
    for index_row in index_rows:
        key = index_row["loan_identifier"]
        pop_row = pop_by_key.get(key, {})
        evidence_rows.append(audit_population_loan(index_row, pop_row, run_id=run_id))
    summary = summarize_population(evidence_rows, population_rows)
    summary["delayed_entry_signs_by_vintage_vs_entry_month"] = _delayed_entry_signs_by_vintage(
        index_rows, evidence_rows
    )
    return evidence_rows, summary


def _sum_known_upb(rows: list[dict]) -> float:
    total = 0.0
    for row in rows:
        parsed = row.get("entry_upb_parsed")
        missing = row.get("entry_upb_missing")
        if not missing and parsed is not None and parsed > 0:
            total += float(parsed)
    return total


def _filter_rows(
    evidence_rows: list[dict],
    *,
    exclude_fail: bool = False,
    predicate: Any = None,
) -> list[dict]:
    out: list[dict] = []
    for row in evidence_rows:
        if exclude_fail and row["provisional_state"] == "fails_basic_checks":
            continue
        if predicate is not None and not predicate(row):
            continue
        out.append(row)
    return out


def _state_bucket(rows: list[dict]) -> dict[str, dict[str, float | int]]:
    buckets: dict[str, dict[str, float | int]] = {}
    for state in POPULATION_STATES:
        subset = [r for r in rows if r["provisional_state"] == state]
        buckets[state] = {"n": len(subset), "sum_known_entry_upb": _sum_known_upb(subset)}
    return buckets


def _flag_predicate(flag: str, *, true_means_exclude: bool):
    def _inner(row: dict) -> bool:
        is_true = row.get(flag) == "true"
        if true_means_exclude:
            return not is_true
        return True

    return _inner


def _compute_feature_coverage(population_rows: list[dict]) -> list[dict]:
    if not population_rows:
        return [{**doc, "n_present": 0, "n_missing_code": 0, "n_in_range": 0, "n_rows": 0} for doc in _FEATURE_AVAILABILITY_DOCS]

    n_rows = len(population_rows)
    field_map = {
        "origination_credit_score_classic_fico": "classic_fico",
        "origination_credit_score_vantagescore_4_0": "vantagescore_4_0",
        "original_ltv": "original_ltv",
        "original_dti": "original_dti",
        "original_principal": "original_upb",
        "contractual_rate": "original_interest_rate",
        "original_term": "original_loan_term",
        "loan_purpose": "loan_purpose",
        "occupancy": "occupancy_status",
        "borrower_count": "number_of_borrowers",
        "entry_current_actual_upb": "entry_current_actual_upb",
    }

    coverage: list[dict] = []
    for doc in _FEATURE_AVAILABILITY_DOCS:
        field = field_map[doc["feature"]]
        missing_codes = {str(c) for c in doc["missing_codes"]}
        n_present = 0
        n_missing_code = 0
        n_in_range = 0
        for row in population_rows:
            raw = row.get(field)
            if _is_blank(raw):
                n_missing_code += 1
                continue
            token = str(raw).strip()
            if token in missing_codes:
                n_missing_code += 1
                continue
            n_present += 1
            if doc["feature"] in {
                "origination_credit_score_classic_fico",
                "origination_credit_score_vantagescore_4_0",
            }:
                try:
                    val = int(token)
                    if 300 <= val <= 850:
                        n_in_range += 1
                except ValueError:
                    pass
            elif doc["feature"] == "entry_current_actual_upb":
                try:
                    if float(token) > 0:
                        n_in_range += 1
                except ValueError:
                    pass
            else:
                n_in_range += 1
        coverage.append(
            {
                **doc,
                "n_rows": n_rows,
                "n_present": n_present,
                "n_missing_code": n_missing_code,
                "n_in_range": n_in_range,
            }
        )
    return coverage


def summarize_population(
    evidence_rows: list[dict],
    population_rows: list[dict] | None = None,
) -> dict:
    n = len(evidence_rows)
    n_missing_upb = sum(1 for r in evidence_rows if r["entry_upb_missing"])
    sum_known = _sum_known_upb(evidence_rows)

    flag_counts: dict[str, int] = {}
    flag_upb: dict[str, float] = {}
    for name in POPULATION_EVIDENCE_FIELDS:
        if not name.startswith("flag_"):
            continue
        flagged = [r for r in evidence_rows if r.get(name) == "true"]
        flag_counts[name] = len(flagged)
        flag_upb[name] = _sum_known_upb(flagged)

    def disputed(include_predicate, label: str) -> dict[str, dict[str, float | int]]:
        include_rows = [r for r in evidence_rows if include_predicate(r)]
        exclude_rows = [r for r in evidence_rows if not include_predicate(r)]
        return {
            label: {
                "include": {"n": len(include_rows), "sum_known_entry_upb": _sum_known_upb(include_rows)},
                "exclude": {"n": len(exclude_rows), "sum_known_entry_upb": _sum_known_upb(exclude_rows)},
            }
        }

    disputed_blocks: dict[str, Any] = {}
    disputed_blocks.update(
        disputed(
            lambda r: not (r["flag_pre_first_payment_entry"] == "true" and r["flag_status_00"] == "true"),
            "pre_first_payment_status_00",
        )
    )
    disputed_blocks.update(
        disputed(
            lambda r: r["flag_first_payment_same_month_as_entry"] != "true",
            "first_payment_same_month_as_entry",
        )
    )
    disputed_blocks.update(
        disputed(
            lambda r: not (
                r["flag_modified_current"] == "true" or r["flag_modified_prior"] == "true"
            ),
            "modified_at_entry",
        )
    )
    disputed_blocks.update(
        disputed(
            lambda r: r["flag_delayed_entry_after_first_payment"] != "true",
            "delayed_entry",
        )
    )
    for flag, label in (
        ("flag_seasoned_age_gt_1", "seasoned_age_gt_1"),
        ("flag_seasoned_age_gt_6", "seasoned_age_gt_6"),
        ("flag_seasoned_age_gt_12", "seasoned_age_gt_12"),
    ):
        disputed_blocks.update(
            disputed(lambda r, f=flag: r[f] != "true", label),
        )

    waterfall_steps: list[dict[str, Any]] = []
    remaining = list(evidence_rows)
    waterfall_steps.append(
        {"step": "all_index_keys", "n": len(remaining), "sum_known_entry_upb": _sum_known_upb(remaining)}
    )

    filters: tuple[tuple[str, Any], ...] = (
        ("exclude_state_fails_basic_checks", lambda r: r["provisional_state"] != "fails_basic_checks"),
        ("exclude_unlinked_origination", _flag_predicate("flag_unlinked_origination", true_means_exclude=True)),
        ("exclude_conflicting_first_records", _flag_predicate("flag_conflicting_first_records", true_means_exclude=True)),
        ("exclude_inactive_zero_balance", _flag_predicate("flag_inactive_zero_balance_at_entry", true_means_exclude=True)),
        ("exclude_nonpositive_upb", _flag_predicate("flag_nonpositive_entry_upb", true_means_exclude=True)),
        ("exclude_delinquent_or_reo_status", lambda r: r["flag_entry_status_delinquent"] != "true" and r["flag_entry_status_reo"] != "true"),
        ("exclude_unknown_status", _flag_predicate("flag_unknown_or_missing_status", true_means_exclude=True)),
        ("exclude_pre_first_payment", _flag_predicate("flag_pre_first_payment_entry", true_means_exclude=True)),
        ("exclude_first_payment_same_month", _flag_predicate("flag_first_payment_same_month_as_entry", true_means_exclude=True)),
        ("exclude_modified_at_entry", lambda r: r["flag_modified_current"] != "true" and r["flag_modified_prior"] != "true"),
        ("exclude_delayed_entry", _flag_predicate("flag_delayed_entry_after_first_payment", true_means_exclude=True)),
        ("require_status_00", lambda r: r["flag_status_00"] == "true"),
        ("require_parseable_positive_upb", lambda r: not r["entry_upb_missing"] and (r["entry_upb_parsed"] or 0) > 0),
    )

    for step_name, predicate in filters:
        remaining = [r for r in remaining if predicate(r)]
        waterfall_steps.append(
            {
                "step": step_name,
                "n": len(remaining),
                "sum_known_entry_upb": _sum_known_upb(remaining),
            }
        )

    by_month: dict[str, dict[str, Any]] = {}
    for row in evidence_rows:
        month = str(row.get("entry_month"))
        bucket = by_month.setdefault(
            month,
            {
                "n": 0,
                "n_missing_upb": 0,
                "sum_known_entry_upb": 0.0,
                "by_state": Counter(),
            },
        )
        bucket["n"] += 1
        if row["entry_upb_missing"]:
            bucket["n_missing_upb"] += 1
        elif row["entry_upb_parsed"] is not None and row["entry_upb_parsed"] > 0:
            bucket["sum_known_entry_upb"] += float(row["entry_upb_parsed"])
        bucket["by_state"][row["provisional_state"]] += 1

    by_year: dict[str, dict[str, Any]] = {}
    for row in evidence_rows:
        month = str(row.get("entry_month") or "")
        year = month[:4] if len(month) >= 4 else "unknown"
        bucket = by_year.setdefault(
            year,
            {
                "n": 0,
                "n_missing_upb": 0,
                "sum_known_entry_upb": 0.0,
                "by_state": Counter(),
            },
        )
        bucket["n"] += 1
        if row["entry_upb_missing"]:
            bucket["n_missing_upb"] += 1
        elif row["entry_upb_parsed"] is not None and row["entry_upb_parsed"] > 0:
            bucket["sum_known_entry_upb"] += float(row["entry_upb_parsed"])
        bucket["by_state"][row["provisional_state"]] += 1

    completeness_notes: list[str] = []
    jan_1999 = by_month.get("1999-01", {})
    if jan_1999.get("n", 0) <= 1:
        completeness_notes.append(
            "January 1999 entry_month is sparse on the M0.1 index (as low as one loan); "
            "treat early months as completeness diagnostics, not key drops."
        )

    feature_table = _compute_feature_coverage(population_rows or [])

    return {
        "n": n,
        "n_missing_upb": n_missing_upb,
        "sum_known_entry_upb": sum_known,
        "by_provisional_state": _state_bucket(evidence_rows),
        "overlapping_flag_counts": flag_counts,
        "overlapping_flag_known_upb": flag_upb,
        "count_balance_waterfall": waterfall_steps,
        "disputed_group_treatments": disputed_blocks,
        "cohort_by_entry_month": {
            k: {**v, "by_state": dict(v["by_state"])} for k, v in sorted(by_month.items())
        },
        "cohort_by_entry_year": {
            k: {**v, "by_state": dict(v["by_state"])} for k, v in sorted(by_year.items())
        },
        "completeness_notes": completeness_notes,
        "feature_availability": feature_table,
        "auxiliary_field_notes": list(_AUXILIARY_FIELD_NOTES),
        "unobservable_after_m01": list(_UNOBSERVABLE_AFTER_M01),
    }