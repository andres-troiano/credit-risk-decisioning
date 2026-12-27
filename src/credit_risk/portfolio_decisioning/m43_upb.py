"""Exact entry-UPB recovery from the outcome-free M1.3 scoring view."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from credit_risk.temporal_robustness.m31_access import AccessError, M31Access
from credit_risk.portfolio_decisioning.m41_contract import IntegrityError, format_decimal, parse_upb


class ExposureError(IntegrityError):
    """Exact exposure could not be recovered. Messages never include row contents."""


def require_source_balance(value: Any) -> tuple[str, Decimal]:
    """Accept only source text. Floats and inexact coercions are rejected."""
    if isinstance(value, float):
        raise ExposureError("entry UPB cannot be recovered through an inexact float")
    if not isinstance(value, str):
        raise ExposureError("scoring exposure must preserve the source balance text")
    text = value.strip()
    if not text:
        raise ExposureError("entry UPB is missing")
    amount = parse_upb(text)
    restored = format_decimal(amount)
    if Decimal(restored) != amount or parse_upb(text) != amount:
        raise ExposureError("entry UPB source text is not lossless")
    return text, amount


def recover_month_exposure(
    access: M31Access,
    month: str,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Return one exact positive balance per eligible loan and decision month."""
    try:
        batches = access.shared_month_agreement(month)
    except AccessError as exc:
        raise ExposureError(str(exc)) from exc
    if not batches:
        raise ExposureError("scoring view returned no eligible keys")
    recovered: dict[tuple[str, str], dict[str, Any]] = {}
    reference_keys = tuple((key.loan_identifier, key.decision_month) for key in batches[0].keys)
    for batch in batches:
        keys = tuple((key.loan_identifier, key.decision_month) for key in batch.keys)
        if keys != reference_keys:
            raise ExposureError("overlapping launches do not share identical eligible keys")
        if len(batch.exposure) != len(batch.keys):
            raise ExposureError("scoring exposure is not aligned with eligible keys")
        current: dict[tuple[str, str], dict[str, Any]] = {}
        for key_row, exposure in zip(batch.keys, batch.exposure, strict=True):
            pair = (key_row.loan_identifier, key_row.decision_month)
            if pair in current:
                raise ExposureError("eligible key is duplicated")
            if pair[1] != month:
                raise ExposureError("eligible key month does not match the partition")
            text, amount = require_source_balance(exposure.get("entry_upb"))
            current[pair] = {"source": text, "amount": amount}
        if recovered and current != recovered:
            raise ExposureError("overlapping launches do not share identical exact exposure")
        recovered = current
    if not recovered:
        raise ExposureError("month has no eligible scoring keys")
    return recovered


def assert_identical_unit_exposure(
    balances: dict[tuple[str, str], dict[str, Any]],
    keys: tuple[tuple[str, str], ...],
) -> None:
    if set(balances) != set(keys):
        raise ExposureError("exposure keys do not match the independent eligible key set")
    seen: dict[str, Decimal] = {}
    for loan_identifier, decision_month in keys:
        amount = balances[(loan_identifier, decision_month)]["amount"]
        previous = seen.get(loan_identifier)
        if previous is not None and previous != amount:
            raise ExposureError("loan has conflicting exposure inside the month")
        seen[loan_identifier] = amount
        if amount <= 0:
            raise ExposureError("entry UPB must be strictly positive")
