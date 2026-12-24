"""Safe aggregate helpers for M0.3. Zero denominators stay undefined."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any


ZERO = Decimal("0")
CENTS = Decimal("0.01")


def parse_money(raw: Any) -> tuple[Decimal | None, bool]:
    if raw is None:
        return None, True
    token = str(raw).strip()
    if token == "":
        return None, True
    try:
        return Decimal(token.replace(",", "")), False
    except (InvalidOperation, ValueError):
        return None, True


def money_str(value: Decimal | None) -> str | None:
    if value is None:
        return None
    return format(value.quantize(CENTS), "f")


def add_money(total: Decimal, amount: Decimal | None, missing: bool) -> tuple[Decimal, int]:
    if missing or amount is None:
        return total, 1
    return total + amount, 0


def rate(numerator: int | Decimal, denominator: int | Decimal) -> str | None:
    if denominator == 0:
        return None
    return format((Decimal(numerator) / Decimal(denominator)).quantize(Decimal("0.00000001")), "f")


def identification_bounds(
    events: int,
    negatives: int,
    unresolved: int,
) -> dict[str, Any]:
    resolved = events + negatives
    total = resolved + unresolved
    return {
        "E": events,
        "N": negatives,
        "U": unresolved,
        "D": total,
        "resolved_incidence": rate(events, resolved),
        "lower": rate(events, total),
        "upper": rate(events + unresolved, total),
    }


def money_bounds(
    event_upb: Decimal,
    negative_upb: Decimal,
    unresolved_upb: Decimal,
    *,
    missing_upb: int = 0,
) -> dict[str, Any]:
    resolved = event_upb + negative_upb
    total = resolved + unresolved_upb
    return {
        "event_upb": money_str(event_upb),
        "negative_upb": money_str(negative_upb),
        "unresolved_upb": money_str(unresolved_upb),
        "resolved_upb": money_str(resolved),
        "D_upb": money_str(total),
        "missing_upb": missing_upb,
        "resolved_incidence": rate(event_upb, resolved),
        "lower": rate(event_upb, total),
        "upper": rate(event_upb + unresolved_upb, total),
    }


def truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y"}
