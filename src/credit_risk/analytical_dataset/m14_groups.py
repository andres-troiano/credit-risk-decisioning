"""Frozen diagnostic groups for M1.4. No fitted bins or outcome-driven cuts."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any

from credit_risk.analytical_dataset.m14_contract import (
    AGE_BANDS,
    BORROWER_BANDS,
    DTI_BANDS,
    FICO_BANDS,
    LTV_BANDS,
    OCCUPANCY_BANDS,
    PRINCIPAL_BANDS,
    PURPOSE_BANDS,
    RATE_BANDS,
    TERM_BANDS,
)


def _blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def _int(value: Any) -> int | None:
    if _blank(value):
        return None
    token = str(value).strip()
    if token.startswith("-"):
        digits = token[1:]
        if not digits.isdigit():
            return None
        return -int(digits)
    if not token.isdigit():
        return None
    return int(token)


def _decimal(value: Any) -> Decimal | None:
    if _blank(value):
        return None
    try:
        return Decimal(str(value).strip().replace(",", ""))
    except (InvalidOperation, ValueError):
        return None


def fico_band(value: Any) -> str:
    number = _int(value)
    if number is None:
        return "missing"
    if number < 620:
        return "below_620"
    if number <= 659:
        return "620_659"
    if number <= 699:
        return "660_699"
    if number <= 739:
        return "700_739"
    if number <= 779:
        return "740_779"
    return "780_plus"


def ltv_band(value: Any) -> str:
    number = _int(value)
    if number is None:
        return "missing"
    if number <= 60:
        return "le_60"
    if number <= 80:
        return "61_80"
    if number <= 90:
        return "81_90"
    if number <= 95:
        return "91_95"
    if number <= 100:
        return "96_100"
    return "gt_100"


def dti_band(value: Any) -> str:
    number = _int(value)
    if number is None:
        return "missing"
    if number <= 20:
        return "le_20"
    if number <= 30:
        return "21_30"
    if number <= 40:
        return "31_40"
    if number <= 50:
        return "41_50"
    return "gt_50"


def principal_band(value: Any) -> str:
    amount = _decimal(value)
    if amount is None:
        return "missing"
    if amount <= Decimal("100000"):
        return "le_100k"
    if amount <= Decimal("200000"):
        return "100k_200k"
    if amount <= Decimal("300000"):
        return "200k_300k"
    if amount <= Decimal("500000"):
        return "300k_500k"
    return "gt_500k"


def rate_band(value: Any) -> str:
    amount = _decimal(value)
    if amount is None:
        return "missing"
    if amount <= Decimal("4"):
        return "le_4"
    if amount <= Decimal("5"):
        return "4_5"
    if amount <= Decimal("6"):
        return "5_6"
    if amount <= Decimal("7"):
        return "6_7"
    if amount <= Decimal("8"):
        return "7_8"
    return "gt_8"


def term_band(value: Any) -> str:
    number = _int(value)
    if number is None:
        return "missing"
    if number == 180:
        return "term_180"
    if number == 240:
        return "term_240"
    if number == 360:
        return "term_360"
    return "term_other"


def age_band(value: Any) -> str:
    number = _int(value)
    if number is None or number < 0:
        return "missing"
    if number == 0:
        return "0"
    if number == 1:
        return "1"
    if number <= 6:
        return "2_6"
    if number <= 12:
        return "7_12"
    return "13_plus"


def purpose_band(value: Any) -> str:
    if _blank(value):
        return "missing"
    token = str(value).strip().upper()
    if token in {"P", "C", "N", "R"}:
        return token
    return "other"


def occupancy_band(value: Any) -> str:
    if _blank(value):
        return "missing"
    token = str(value).strip().upper()
    if token in {"P", "I", "S"}:
        return token
    return "other"


def borrower_band(value: Any) -> str:
    if _blank(value) or str(value).strip() == "missing":
        return "missing"
    token = str(value).strip()
    if token in {"one", "multiple"}:
        return token
    return "missing"


GROUPERS = {
    "classic_fico": (fico_band, FICO_BANDS),
    "original_ltv": (ltv_band, LTV_BANDS),
    "original_dti": (dti_band, DTI_BANDS),
    "original_principal": (principal_band, PRINCIPAL_BANDS),
    "contractual_rate": (rate_band, RATE_BANDS),
    "original_term": (term_band, TERM_BANDS),
    "loan_purpose": (purpose_band, PURPOSE_BANDS),
    "occupancy_status": (occupancy_band, OCCUPANCY_BANDS),
    "borrower_count": (borrower_band, BORROWER_BANDS),
    "entry_age": (age_band, AGE_BANDS),
}


def assign_groups(feature_row: dict[str, Any]) -> dict[str, str]:
    return {name: grouper(feature_row.get(name)) for name, (grouper, _bands) in GROUPERS.items()}


def dti_availability(value: Any) -> str:
    return "missing" if dti_band(value) == "missing" else "available"
