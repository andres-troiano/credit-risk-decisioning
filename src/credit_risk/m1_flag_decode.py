"""Strict decoder for M1 lowercase wire flags.

The M1 serializer emits the canonical strings ``true`` and ``false``.
Consumers must not use Python truthiness on those strings. Native booleans
are rejected because the M1 outcome interface does not permit them.
Malformed or missing required values fail closed.
"""

from __future__ import annotations

from typing import Any, Mapping

M1_WIRE_FLAG_FIELDS: tuple[str, ...] = (
    "unresolved_collision",
    "flag_cure_after_event",
    "flag_missing_history",
    "flag_same_month_event_and_exit",
)


class M1FlagError(ValueError):
    """Malformed or missing M1 wire flag. Messages never include row contents."""


def decode_m1_wire_flag(value: Any, *, field: str) -> bool:
    """Decode one required M1 flag. Accept only the canonical lowercase strings."""
    if value is None:
        raise M1FlagError(f"{field} is missing")
    if value == "true":
        return True
    if value == "false":
        return False
    raise M1FlagError(f"{field} is not a canonical M1 flag")


def decode_m1_wire_flags(payload: Mapping[str, Any]) -> dict[str, bool]:
    """Decode the required M1 flag fields from one classified outcome."""
    decoded: dict[str, bool] = {}
    for field in M1_WIRE_FLAG_FIELDS:
        if field not in payload:
            raise M1FlagError(f"{field} is missing")
        decoded[field] = decode_m1_wire_flag(payload[field], field=field)
    return decoded
