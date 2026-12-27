"""Guarded M5.2 archive reader. Later outcome fields are never materialized."""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from credit_risk.held_out_evaluation.m52_contract import (
    ENTRY_PROJECTION,
    FORBIDDEN_LATER_FIELDS,
    LOOKBACK_PROJECTION,
    ORIGINATION_PROJECTION,
    IntegrityFailure,
    PermissionDenied,
    StructuralStop,
    orig_member,
    perf_member,
)
from credit_risk.held_out_evaluation.m52_guard import M52Guard
from credit_risk.held_out_evaluation.m52_io import confine_path, sha256_file
from credit_risk.core.months import parse_yyyymm
from credit_risk.core.parse import ParseError, parse_record
from credit_risk.core.schema import (
    ORIGINATION_FIELD_COUNT,
    ORIGINATION_FIELDS,
    PERFORMANCE_FIELD_COUNT,
    PERFORMANCE_FIELDS,
    PERF_LOAN_ID_IDX,
    PERF_PERIOD_IDX,
)


FORBIDDEN_REAL_MARKERS = ("/data/", "/artifacts/", "freddie_mac", "CURRENT.json")
ENTRY_INDEX = {name: PERFORMANCE_FIELDS.index(name) for name in ENTRY_PROJECTION}
ORIG_INDEX = {name: ORIGINATION_FIELDS.index(name) for name in ORIGINATION_PROJECTION}


@dataclass
class KeyLookback:
    first_period: str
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
    hashed: dict[str, str]
    later_rows_projected: int


def refuse_real_locator(path: Path, *, allow_live: bool = False) -> None:
    if allow_live:
        return
    text = str(path)
    if any(marker in text for marker in FORBIDDEN_REAL_MARKERS):
        raise PermissionDenied("real source locator is not authorized")


def _project_indices(fields: tuple[str, ...], mapping: dict[str, int], names: tuple[str, ...]) -> dict[str, str]:
    return {name: fields[mapping[name]] for name in names}


def verify_archive_identities(
    guard: M52Guard,
    archive_dir: Path,
    pins: dict[str, str],
    *,
    allow_live: bool,
) -> dict[str, str]:
    observed: dict[str, str] = {}
    for source_name in pins:
        path = confine_path(archive_dir, source_name)
        refuse_real_locator(path, allow_live=allow_live)
        if not path.is_file():
            raise StructuralStop("a required archive is missing")
        guard.authorize_hash(source_name)
        digest = sha256_file(path)
        expected = pins[source_name]
        if digest != expected:
            raise IntegrityFailure("archive identity mismatch")
        observed[source_name] = digest
    guard.mark_pins_verified()
    return observed


class GuardedReader:
    def __init__(self, guard: M52Guard, source_root: Path, *, allow_live: bool = False) -> None:
        refuse_real_locator(source_root, allow_live=allow_live)
        self.guard = guard
        self.source_root = source_root
        self.allow_live = allow_live
        self.opened: list[tuple[str, str]] = []

    def _archive_path(self, source_name: str) -> Path:
        path = confine_path(self.source_root, source_name)
        refuse_real_locator(path, allow_live=self.allow_live)
        return path

    def inspect_members(self, source_name: str) -> set[str]:
        if not self.guard.pins_verified:
            raise PermissionDenied("member open attempted before pin verification")
        path = self._archive_path(source_name)
        self.guard.authorize_operation("open_authorized_archives")
        try:
            archive = zipfile.ZipFile(path, "r")
        except (OSError, zipfile.BadZipFile) as exc:
            raise IntegrityFailure("archive could not be opened") from exc
        try:
            names = set(archive.namelist())
        finally:
            archive.close()
        year = int(source_name[7:11])
        expected = {orig_member(year), perf_member(year)}
        unexpected = names - expected
        if unexpected:
            raise PermissionDenied("unexpected member")
        if expected - names:
            raise IntegrityFailure("authorized member is missing")
        return names

    def _open_member(self, source_name: str, member: str) -> Iterator[bytes]:
        self.guard.authorize_open(source_name, member)
        path = self._archive_path(source_name)
        try:
            archive = zipfile.ZipFile(path, "r")
        except (OSError, zipfile.BadZipFile) as exc:
            raise IntegrityFailure("archive could not be opened") from exc
        try:
            names = set(archive.namelist())
            year = int(source_name[7:11])
            expected = {orig_member(year), perf_member(year)}
            unexpected = names - expected
            if unexpected:
                raise PermissionDenied("unexpected member")
            if member not in names:
                raise IntegrityFailure("authorized member is missing")
            with archive.open(member, "r") as handle:
                self.opened.append((source_name, member))
                for raw in handle:
                    yield raw
        finally:
            archive.close()

    def scan(self, sources: tuple[str, ...]) -> StructuralScan:
        if not self.guard.pins_verified:
            raise PermissionDenied("member open attempted before pin verification")
        self.guard.authorize_operation("lookback_key_dates")
        keys: dict[str, KeyLookback] = {}
        periods_seen: set[str] = set()
        n_rows = 0
        peak = 0
        later_rows_projected = 0
        for source_name in sources:
            self.inspect_members(source_name)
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
                key = parsed.fields[PERF_LOAN_ID_IDX].strip()
                period_raw = parsed.fields[PERF_PERIOD_IDX].strip()
                month = parse_yyyymm(period_raw)
                if not key or month is None:
                    raise IntegrityFailure("performance key or period is unusable")
                token = month.yyyymm()
                periods_seen.add(month.iso())
                n_rows += 1
                state = keys.get(key)
                if state is None:
                    keys[key] = KeyLookback(first_period=token, source_vintages={year})
                else:
                    state.source_vintages.add(year)
                    if token < state.first_period:
                        state.first_period = token
                        state.n_first_rows = 0
                        state.first_evidence = None
                        state.entry = None
                        state.conflicting_first_records = False
                        state.duplicate_first_month_rows = False
                peak = max(peak, len(keys))
                _ = LOOKBACK_PROJECTION
        self.guard.authorize_operation("project_entry_fields")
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
                key = parsed.fields[PERF_LOAN_ID_IDX].strip()
                month = parse_yyyymm(parsed.fields[PERF_PERIOD_IDX].strip())
                if month is None or key not in keys:
                    continue
                state = keys[key]
                if month.yyyymm() != state.first_period:
                    later_rows_projected += 1
                    continue
                projected = _project_indices(parsed.fields, ENTRY_INDEX, ENTRY_PROJECTION)
                evidence = tuple(projected[name] for name in ENTRY_PROJECTION)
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
                projected = _project_indices(parsed.fields, ORIG_INDEX, ORIGINATION_PROJECTION)
                key = projected["loan_identifier"].strip()
                if key in keys and keys[key].origination is None:
                    projected["source_vintage"] = str(year)
                    keys[key].origination = projected
        _ = FORBIDDEN_LATER_FIELDS
        return StructuralScan(
            keys=keys,
            periods_seen=periods_seen,
            n_rows_streamed=n_rows,
            peak_key_states=peak,
            resident_followup_rows=0,
            opened=list(self.opened),
            later_outcome_fields_materialized=False,
            hashed={},
            later_rows_projected=later_rows_projected,
        )


def expose_later_outcomes(_scan: StructuralScan) -> dict[str, Any]:
    raise PermissionDenied("later outcome fields would be exposed")
