"""Deterministic M1.1 feature normalization. No fitted preprocessing."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any

from credit_risk.feasibility.m03_eligibility import harmonize_borrower_count, parse_age
from credit_risk.analytical_dataset.m1_contract import ESTIMATOR_FIELDS, FORBIDDEN_ESTIMATOR_FIELDS
from credit_risk.core.months import Month, parse_yyyymm

DOCUMENTED_IDENTIFIER_RE = re.compile(r"^([FA])(\d{2})Q([1-4])(\d{7})$")

FEATURE_DICTIONARY: tuple[dict[str, Any], ...] = (
    {
        "name": "classic_fico",
        "source_position": "Origination field classic_fico",
        "source_name": "classic_fico",
        "units": "score points",
        "effective_timing": "origination",
        "assumed_availability": "available at selection; retrospective extract may be revised",
        "valid_codes": "300-850",
        "missing_codes": ("", "9999"),
        "normalization": "Blank and 9999 become missing. Leading zeros are stripped. Out-of-range values stay missing.",
        "caveats": "Classic FICO is distinct from VantageScore 4.0, which is excluded.",
    },
    {
        "name": "original_ltv",
        "source_position": "Origination field original_ltv",
        "source_name": "original_ltv",
        "units": "percent",
        "effective_timing": "origination",
        "assumed_availability": "available at selection",
        "valid_codes": "2018Q1 and prior general band 6-105; HARP 1-998; 2018Q2 and later 1-998",
        "missing_codes": ("", "999"),
        "normalization": "Blank and 999 become missing. Leading zeros are stripped. Numeric values inside 1-998 are retained. Pre-transition values outside 6-105 stay flagged.",
        "caveats": "Origination quarter is taken from the documented loan-identifier layout when format and source vintage agree. The Relief Refinance indicator is not on the approved view, so HARP membership is not inferred. Values are not clipped at 105.",
    },
    {
        "name": "original_dti",
        "source_position": "Origination field original_dti",
        "source_name": "original_dti",
        "units": "percent",
        "effective_timing": "origination",
        "assumed_availability": "available at selection when disclosed",
        "valid_codes": "typically 1-65; higher ratios are often coded missing",
        "missing_codes": ("", "999"),
        "normalization": "Blank and 999 become missing. Missing DTI is preserved. No imputation.",
        "caveats": "The guide codes DTI above 65 and all HARP loans as 999. Missing DTI alone does not establish HARP. DTI missingness concentrates in 2010-2013.",
    },
    {
        "name": "original_principal",
        "source_position": "Origination field original_upb",
        "source_name": "original_upb",
        "units": "USD, source disclosure rounded to the nearest 1,000",
        "effective_timing": "origination",
        "assumed_availability": "available at selection",
        "valid_codes": "positive amount",
        "missing_codes": ("",),
        "normalization": "Blank is missing. Source token is kept at reported precision. Distinct from entry UPB.",
        "caveats": "Original principal is not the decision-month unpaid balance used for exposure.",
    },
    {
        "name": "contractual_rate",
        "source_position": "Origination field original_interest_rate",
        "source_name": "original_interest_rate",
        "units": "percent",
        "effective_timing": "origination",
        "assumed_availability": "available at selection",
        "valid_codes": "positive note rate",
        "missing_codes": ("",),
        "normalization": "Blank is missing. Source precision is preserved.",
        "caveats": "Later modification rates are out of scope for V1 predictors.",
    },
    {
        "name": "original_term",
        "source_position": "Origination field original_loan_term",
        "source_name": "original_loan_term",
        "units": "months",
        "effective_timing": "origination",
        "assumed_availability": "available at selection",
        "valid_codes": "positive integer months",
        "missing_codes": ("",),
        "normalization": "Blank is missing. Leading zeros are stripped.",
        "caveats": "Remaining maturity at entry is diagnostic only.",
    },
    {
        "name": "loan_purpose",
        "source_position": "Origination field loan_purpose",
        "source_name": "loan_purpose",
        "units": "category",
        "effective_timing": "origination",
        "assumed_availability": "available at selection",
        "valid_codes": ("P", "C", "N", "R"),
        "missing_codes": ("", "9"),
        "normalization": "Blank and 9 become missing. Other codes are retained.",
        "caveats": "Categorical origination attribute.",
    },
    {
        "name": "occupancy_status",
        "source_position": "Origination field occupancy_status",
        "source_name": "occupancy_status",
        "units": "category",
        "effective_timing": "origination",
        "assumed_availability": "available at selection",
        "valid_codes": ("P", "I", "S"),
        "missing_codes": ("", "9"),
        "normalization": "Blank and 9 become missing. Other codes are retained.",
        "caveats": "Origination occupancy.",
    },
    {
        "name": "borrower_count",
        "source_position": "Origination field number_of_borrowers",
        "source_name": "number_of_borrowers",
        "units": "harmonized category",
        "effective_timing": "origination",
        "assumed_availability": "available at selection",
        "valid_codes": ("one", "multiple", "missing"),
        "missing_codes": ("", "99"),
        "normalization": "Harmonize to one, multiple or missing across the 2018Q2 encoding change.",
        "caveats": "Before 2018Q2, 1 means one borrower and 2 means more than one. From 2018Q2, 1-10 is the exact count. 99 is missing. Harmonized one/multiple/missing does not use the identifier as a predictor.",
    },
    {
        "name": "entry_age",
        "source_position": "Population entry field entry_loan_age",
        "source_name": "entry_loan_age",
        "units": "months",
        "effective_timing": "decision month",
        "assumed_availability": "available at selection",
        "valid_codes": "nonnegative integer",
        "missing_codes": ("",),
        "normalization": "Blank or non-digit tokens become missing. Leading zeros are stripped. No age cap.",
        "caveats": "Checked against contractual dates independently of the first-payment gap. Distinct from that gap.",
    },
)


class FeatureContractError(Exception):
    """Safe feature-contract failure. Messages never include row contents."""


def _blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def _token(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _canonical_int(token: str) -> str | None:
    if not token.isdigit():
        return None
    return str(int(token))


def _canonical_decimal(token: str) -> str | None:
    try:
        value = Decimal(token.replace(",", ""))
    except (InvalidOperation, ValueError):
        return None
    return format(value, "f")


def identifier_year(two_digit_year: str) -> int:
    value = int(two_digit_year)
    return 1900 + value if value >= 90 else 2000 + value


def parse_documented_identifier(raw: Any) -> dict[str, Any] | None:
    """Parse PYYQnXXXXXXX. Returns only product, year and quarter."""
    token = _token(raw)
    match = DOCUMENTED_IDENTIFIER_RE.match(token)
    if match is None:
        return None
    return {
        "product": match.group(1),
        "origination_year": identifier_year(match.group(2)),
        "origination_quarter": int(match.group(3)),
    }


def proxy_disclosure_regime(source_vintage: str, first_payment_date: str) -> str:
    """M1.1 baseline proxy. Not used as ground truth after the identifier review."""
    vintage = _token(source_vintage)
    if vintage.isdigit() and int(vintage) < 2018:
        return "pre_2018q2"
    if vintage.isdigit() and int(vintage) > 2018:
        return "from_2018q2"
    first_pay = parse_yyyymm(_token(first_payment_date))
    if first_pay is None:
        return "vintage_2018_unspecified"
    if first_pay >= Month(2018, 6):
        return "from_2018q2"
    return "vintage_2018_before_june_first_payment"


def disclosure_regime(loan_identifier: str, source_vintage: str) -> str:
    """Use documented origination quarter when the identifier and source vintage agree."""
    parts = parse_documented_identifier(loan_identifier)
    vintage = _token(source_vintage)
    if parts is None or not vintage.isdigit() or int(vintage) != parts["origination_year"]:
        return "unknown"
    if parts["origination_year"] < 2018 or (
        parts["origination_year"] == 2018 and parts["origination_quarter"] == 1
    ):
        return "pre_2018q2"
    return "from_2018q2"


def ltv_range_for_regime(regime: str) -> tuple[int, int] | None:
    if regime == "from_2018q2":
        return 1, 998
    if regime == "pre_2018q2":
        return 6, 105
    return None


def normalize_classic_fico(raw: Any) -> str | None:
    token = _token(raw)
    if token in {"", "9999"}:
        return None
    canonical = _canonical_int(token)
    if canonical is None:
        return None
    value = int(canonical)
    if value < 300 or value > 850:
        return None
    return canonical


def normalize_original_ltv(raw: Any) -> str | None:
    token = _token(raw)
    if token in {"", "999"}:
        return None
    return _canonical_int(token)


def normalize_original_dti(raw: Any) -> str | None:
    token = _token(raw)
    if token in {"", "999"}:
        return None
    return _canonical_int(token)


def normalize_original_principal(raw: Any) -> str | None:
    token = _token(raw)
    if token == "":
        return None
    return _canonical_decimal(token)


def normalize_contractual_rate(raw: Any) -> str | None:
    token = _token(raw)
    if token == "":
        return None
    return _canonical_decimal(token)


def normalize_original_term(raw: Any) -> str | None:
    token = _token(raw)
    if token == "":
        return None
    return _canonical_int(token)


def normalize_purpose(raw: Any) -> str | None:
    token = _token(raw).upper()
    if token in {"", "9"}:
        return None
    return token


def normalize_occupancy(raw: Any) -> str | None:
    token = _token(raw).upper()
    if token in {"", "9"}:
        return None
    return token


def normalize_entry_age(raw: Any) -> str | None:
    age = parse_age(raw)
    if age is None:
        return None
    return str(age)


def ltv_outside_vintage_range(normalized_ltv: str | None, regime: str) -> bool:
    if normalized_ltv is None:
        return False
    bounds = ltv_range_for_regime(regime)
    if bounds is None:
        return False
    try:
        value = int(normalized_ltv)
    except ValueError:
        return True
    low, high = bounds
    return value < low or value > high


def ltv_outside_documented_domain(normalized_ltv: str | None) -> bool:
    if normalized_ltv is None:
        return False
    try:
        value = int(normalized_ltv)
    except ValueError:
        return True
    return value < 1 or value > 998


def borrower_encoding_unexpected(raw: Any, regime: str) -> bool:
    token = _token(raw)
    if token in {"", "99"}:
        return False
    if not token.isdigit():
        return True
    value = int(token)
    if regime == "pre_2018q2":
        return value not in {1, 2}
    if regime == "from_2018q2":
        return value < 1 or value > 10
    return value < 1 or value > 10


def contractual_age_from_maturity(
    entry: Month | None,
    maturity_raw: Any,
    term_raw: Any,
) -> int | None:
    """Age from maturity and original term. Does not use the first-payment gap."""
    if entry is None:
        return None
    maturity = parse_yyyymm(_token(maturity_raw))
    term_token = _canonical_int(_token(term_raw))
    if maturity is None or term_token is None:
        return None
    term = int(term_token)
    if term <= 0:
        return None
    implied_first = maturity.add(-(term - 1))
    gap = (entry.year * 12 + entry.month) - (implied_first.year * 12 + implied_first.month)
    if gap < 0:
        return 0
    return gap + 1


def build_feature_values(
    population_row: dict[str, Any],
    source_vintage: str,
    loan_identifier: str | None = None,
) -> dict[str, Any]:
    identifier = loan_identifier if loan_identifier is not None else str(population_row.get("loan_identifier") or "")
    regime = disclosure_regime(identifier, source_vintage)
    ltv = normalize_original_ltv(population_row.get("original_ltv"))
    values = {
        "classic_fico": normalize_classic_fico(population_row.get("classic_fico")),
        "original_ltv": ltv,
        "original_dti": normalize_original_dti(population_row.get("original_dti")),
        "original_principal": normalize_original_principal(population_row.get("original_upb")),
        "contractual_rate": normalize_contractual_rate(population_row.get("original_interest_rate")),
        "original_term": normalize_original_term(population_row.get("original_loan_term")),
        "loan_purpose": normalize_purpose(population_row.get("loan_purpose")),
        "occupancy_status": normalize_occupancy(population_row.get("occupancy_status")),
        "borrower_count": harmonize_borrower_count(population_row.get("number_of_borrowers")),
        "entry_age": normalize_entry_age(population_row.get("entry_loan_age")),
        "disclosure_regime": regime,
        "flag_disclosure_regime_unknown": regime == "unknown",
        "flag_ltv_outside_vintage_range": ltv_outside_vintage_range(ltv, regime),
        "flag_ltv_outside_documented_domain": ltv_outside_documented_domain(ltv),
        "flag_borrower_count_unexpected_encoding": borrower_encoding_unexpected(
            population_row.get("number_of_borrowers"), regime
        ),
    }
    return values


def estimator_matrix(feature_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return only the ten allowlisted estimator fields. Reject unexpected predictor columns."""
    matrix: list[dict[str, Any]] = []
    allowed = set(ESTIMATOR_FIELDS)
    forbidden = set(FORBIDDEN_ESTIMATOR_FIELDS)
    for row in feature_rows:
        extra = [name for name in row if name not in allowed and name not in {
            "index_version",
            "run_id",
            "dataset_version",
            "loan_identifier",
            "decision_month",
        }]
        if extra:
            raise FeatureContractError("unexpected predictor columns")
        leaked = [name for name in row if name in forbidden and name in allowed]
        if leaked:
            raise FeatureContractError("forbidden predictor columns")
        matrix.append({name: row.get(name) for name in ESTIMATOR_FIELDS})
    if matrix and tuple(matrix[0].keys()) != ESTIMATOR_FIELDS:
        raise FeatureContractError("estimator matrix field order mismatch")
    return matrix


def reject_unexpected_predictor_columns(columns: list[str] | tuple[str, ...]) -> None:
    observed = tuple(columns)
    if observed != ESTIMATOR_FIELDS:
        raise FeatureContractError("unexpected predictor columns")
    if any(name in FORBIDDEN_ESTIMATOR_FIELDS for name in observed):
        raise FeatureContractError("forbidden predictor columns")


def feature_is_missing(name: str, value: Any) -> bool:
    if name == "borrower_count":
        return value in {None, "", "missing"}
    return value is None or str(value).strip() == ""
