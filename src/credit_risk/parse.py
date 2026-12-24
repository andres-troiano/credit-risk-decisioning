"""Headerless pipe-delimited parsing that preserves raw field text."""

from __future__ import annotations

from dataclasses import dataclass


class ParseError(Exception):
    """Safe parse failure. Messages never include row contents."""


@dataclass(frozen=True)
class ParsedLine:
    fields: tuple[str, ...]
    line_number: int


def decode_line(raw: bytes) -> str:
    if raw.endswith(b"\r\n"):
        raw = raw[:-2]
    elif raw.endswith(b"\n") or raw.endswith(b"\r"):
        raw = raw[:-1]
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def split_fields(line: str) -> tuple[str, ...]:
    """Split on pipes and keep empty fields, including a trailing empty last field."""
    return tuple(line.split("|"))


def parse_record(
    raw: bytes,
    *,
    expected_fields: int,
    line_number: int,
    file_role: str,
    vintage: int,
) -> ParsedLine:
    line = decode_line(raw)
    if line == "":
        raise ParseError(
            f"{file_role} vintage {vintage} line {line_number}: empty record"
        )
    fields = split_fields(line)
    if len(fields) != expected_fields:
        raise ParseError(
            f"{file_role} vintage {vintage} line {line_number}: "
            f"expected {expected_fields} fields, observed {len(fields)}"
        )
    return ParsedLine(fields=fields, line_number=line_number)
