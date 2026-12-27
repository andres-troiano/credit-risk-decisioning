"""Guarded M5.2 archive reader. Later outcome fields are never materialized."""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from credit_risk.m52_contract import (
    ENTRY_PROJECTION,
    FORBIDDEN_LATER_FIELDS,
    LOOKBACK_PROJECTION,
    ORIGINATION_PROJECTION,
    IntegrityFailure,
    PermissionDenied,
    orig_member,
    perf_member,
)
from credit_risk.m52_guard import M52Guard
from credit_risk.months import parse_yyyymm
from credit_risk.parse import ParseError, parse_record
from credit_risk.schema import (
    ORIGINATION_FIELD_COUNT,
    ORIGINATION_FIELDS,
    PERFORMANCE_FIELD_COUNT,
    PERFORMANCE_FIELDS,
)


FORBIDDEN_REAL_MARKERS = ("/data/", "/artifacts/", "freddie_mac", "CURRENT.json")


@dataclass
class KeyLookback:
    first_period: str
    periods: set[str] = field(default_factory=set)
    n_first_rows: int = 0
    first_evidence: tuple[str, ...] | None = None
    conflicting_first_records: bool = False
    duplicate_first_month_rows: bool = False
    source_vintages: set[int] = field(default_factory=set)
    origination: dict[str, str] | None = None
    entry: dict[str, str] | None = None


@dataclass
class StructuralScan:
    keys: dict[str, KeyLookback]
    periods_seen: set[str]
    n_rows_streamed: int
    peak_key_states: int
    resident_followup_rows: int
    opened: list[tuple[str, str]]
    later_outcome_fields_materialized: bool


def refuse_real_locator(path: Path) -> None:
    text = str(path)
    if any(marker in text for marker in FORBIDDEN_REAL_MARKERS):
        raise PermissionDenied("real source locator is not authorized")


def _project(record: dict[str, str], names: tuple[str, ...]) -> dict[str, str]:
    return {name: record[name] for name in names}


def _perf_map(fields: tuple[str, ...]) -> dict[str, str]:
    return dict(zip(PERFORMANCE_FIELDS, fields, strict=True))


def _orig_map(fields: tuple[str, ...]) -> dict[str, str]:
    return dict(zip(ORIGINATION_FIELDS, fields, strict=True))


class GuardedReader:
    def __init__(self, guard: M52Guard, source_root: Path) -> None:
        refuse_real_locator(source_root)
        self.guard = guard
        self.source_root = source_root
        self.opened: list[tuple[str, str]] = []

    def _open_member(self, source_name: str, member: str) -> Iterator[bytes]:
        self.guard.authorize_open(source_name, member)
        path = self.source_root / source_name
        refuse_real_locator(path)
        try:
            archive = zipfile.ZipFile(path, "r")
        except (OSError, zipfile.BadZipFile) as exc:
            raise IntegrityFailure("archive could not be opened") from exc
        try:
            names = set(archive.namelist())
            if member not in names:
                raise IntegrityFailure("authorized member is missing")
            unexpected = names - {orig_member(int(source_name[7:11])), perf_member(int(source_name[7:11]))}
            if unexpected:
                raise PermissionDenied("unexpected member")
            with archive.open(member, "r") as handle:
                self.opened.append((source_name, member))
                for raw in handle:
                    yield raw
        finally:
            archive.close()

    def scan(self, sources: tuple[str, ...]) -> StructuralScan:
        keys: dict[str, KeyLookback] = {}
        periods_seen: set[str] = set()
        n_rows = 0
        peak = 0
        for source_name in sources:
            year = int(source_name[7:11])
            member = perf_member(year)
            for line_number, raw in enumerate(self._open_member(source_name, member), start=1):
                try:
                    parsed = parse_record(
                        raw,
                        expected_fields=PERFORMANCE_FIELD_COUNT,
                        line_number=line_number,
                        file_role="performance",
                        vintage=year,
                    )
                except ParseError as exc:
                    raise IntegrityFailure("performance layout is incompatible") from exc
                record = _perf_map(parsed.fields)
                lookback = _project(record, LOOKBACK_PROJECTION)
                key = lookback["loan_identifier"].strip()
                period_raw = lookback["period"].strip()
                month = parse_yyyymm(period_raw)
                if not key or month is None:
                    raise IntegrityFailure("performance key or period is unusable")
                token = month.yyyymm()
                periods_seen.add(month.iso())
                n_rows += 1
                state = keys.get(key)
                if state is None:
                    keys[key] = KeyLookback(first_period=token, source_vintages={year}, periods={month.iso()})
                    state = keys[key]
                else:
                    state.source_vintages.add(year)
                    state.periods.add(month.iso())
                    if token < state.first_period:
                        state.first_period = token
                        state.n_first_rows = 0
                        state.first_evidence = None
                        state.entry = None
                        state.conflicting_first_records = False
                        state.duplicate_first_month_rows = False
                peak = max(peak, len(keys))
        for source_name in sources:
            year = int(source_name[7:11])
            member = perf_member(year)
            for line_number, raw in enumerate(self._open_member(source_name, member), start=1):
                parsed = parse_record(
                    raw,
                    expected_fields=PERFORMANCE_FIELD_COUNT,
                    line_number=line_number,
                    file_role="performance",
                    vintage=year,
                )
                record = _perf_map(parsed.fields)
                key = record["loan_identifier"].strip()
                month = parse_yyyymm(record["period"].strip())
                if month is None or key not in keys:
                    continue
                state = keys[key]
                if month.yyyymm() != state.first_period:
                    _ = record["period"]
                    continue
                evidence = tuple(record[name] for name in ENTRY_PROJECTION)
                projected = _project(record, ENTRY_PROJECTION)
                state.n_first_rows += 1
                if state.first_evidence is None:
                    state.first_evidence = evidence
                    state.entry = projected
                elif evidence != state.first_evidence:
                    state.conflicting_first_records = True
                    state.duplicate_first_month_rows = True
                else:
                    state.duplicate_first_month_rows = True
        for source_name in sources:
            year = int(source_name[7:11])
            member = orig_member(year)
            for line_number, raw in enumerate(self._open_member(source_name, member), start=1):
                try:
                    parsed = parse_record(
                        raw,
                        expected_fields=ORIGINATION_FIELD_COUNT,
                        line_number=line_number,
                        file_role="origination",
                        vintage=year,
                    )
                except ParseError as exc:
                    raise IntegrityFailure("origination layout is incompatible") from exc
                record = _orig_map(parsed.fields)
                projected = _project(record, ORIGINATION_PROJECTION)
                key = projected["loan_identifier"].strip()
                if key in keys and keys[key].origination is None:
                    projected["source_vintage"] = str(year)
                    keys[key].origination = projected
        return StructuralScan(
            keys=keys,
            periods_seen=periods_seen,
            n_rows_streamed=n_rows,
            peak_key_states=peak,
            resident_followup_rows=0,
            opened=list(self.opened),
            later_outcome_fields_materialized=False,
        )


def expose_later_outcomes(_scan: StructuralScan) -> dict[str, Any]:
    raise PermissionDenied("later outcome fields would be exposed")
