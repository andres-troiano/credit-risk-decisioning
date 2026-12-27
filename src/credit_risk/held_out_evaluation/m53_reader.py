"""Guarded M5.3 archive reader. Outcome fields are decoded only after filters."""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from credit_risk.held_out_evaluation.m52_contract import ORIGINATION_PROJECTION
from credit_risk.held_out_evaluation.m52_reader import ENTRY_INDEX, ORIG_INDEX, KeyLookback
from credit_risk.held_out_evaluation.m53_contract import (
    FOLLOWUP_FIELDS,
    IntegrityFailure,
    PermissionDenied,
    orig_member,
    perf_member,
)
from credit_risk.held_out_evaluation.m53_guard import M53Guard
from credit_risk.held_out_evaluation.m53_io import confine_path, refuse_real_locator, sha256_path
from credit_risk.core.months import parse_iso_month, parse_yyyymm
from credit_risk.core.parse import ParseError, decode_line, parse_record, split_fields as split_fields
from credit_risk.core.schema import (
    ORIGINATION_FIELD_COUNT,
    PERFORMANCE_FIELD_COUNT,
    PERFORMANCE_FIELDS,
    PERF_LOAN_ID_IDX,
    PERF_PERIOD_IDX,
)


# Local copies of the M5.2 projections so this reader does not import M5.2 contracts
# into a live fitting path beyond the verified layout.
ENTRY_PROJECTION = (
    "loan_identifier",
    "period",
    "current_actual_upb",
    "current_loan_delinquency_status",
    "loan_age",
    "remaining_months_to_legal_maturity",
    "modification_flag",
    "zero_balance_code",
    "zero_balance_effective_date",
)
FOLLOWUP_INDEX = {name: PERFORMANCE_FIELDS.index(name) for name in FOLLOWUP_FIELDS}


def _project_indices(fields: tuple[str, ...], mapping: dict[str, int], names: tuple[str, ...]) -> dict[str, str]:
    return {name: fields[mapping[name]] for name in names}


@dataclass
class AccessStats:
    physical_member_opens: int = 0
    physical_file_passes: int = 0
    lookback_rows: int = 0
    later_rows_skipped: int = 0
    followup_rows_decoded: int = 0
    unauthorized_outcome_decodes: int = 0
    peak_followup_rows: int = 0
    opened: list[tuple[str, str]] = field(default_factory=list)


class GuardedReplayReader:
    def __init__(
        self,
        guard: M53Guard,
        source_root: Path,
        *,
        allow_live: bool = False,
    ) -> None:
        refuse_real_locator(source_root, allow_live=allow_live)
        self.guard = guard
        self.source_root = source_root
        self.allow_live = allow_live
        self.stats = AccessStats()
        self.label_loads = 0
        self.assessment_callbacks = 0

    def _archive_path(self, source_name: str) -> Path:
        path = confine_path(self.source_root, source_name)
        refuse_real_locator(path, allow_live=self.allow_live)
        return path

    def hash_archives(self, pins: dict[str, str]) -> dict[str, str]:
        observed: dict[str, str] = {}
        for source_name, expected in pins.items():
            path = self._archive_path(source_name)
            if not path.is_file():
                raise IntegrityFailure("a required archive is missing")
            digest = sha256_path(path)
            if digest != expected:
                raise IntegrityFailure("archive identity mismatch")
            observed[source_name] = digest
        self.guard.mark_pins_verified()
        return observed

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
        if names - expected:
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
            if names - expected:
                raise PermissionDenied("unexpected member")
            if member not in names:
                raise IntegrityFailure("authorized member is missing")
            with archive.open(member, "r") as handle:
                self.stats.physical_member_opens += 1
                self.stats.physical_file_passes += 1
                self.stats.opened.append((source_name, member))
                for raw in handle:
                    yield raw
        finally:
            archive.close()

    def _key_and_period(self, raw: bytes) -> tuple[str, str] | None:
        """Read identity and reporting month without materializing later fields."""
        line = decode_line(raw)
        if line.count("|") + 1 != PERFORMANCE_FIELD_COUNT:
            raise IntegrityFailure("performance layout is incompatible")
        extracted: dict[int, str] = {}
        start = 0
        index = 0
        needed = {PERF_LOAN_ID_IDX, PERF_PERIOD_IDX}
        last_needed = max(needed)
        while index <= last_needed:
            nxt = line.find("|", start)
            field = line[start:] if nxt < 0 else line[start:nxt]
            if index in needed:
                extracted[index] = field
            if nxt < 0:
                break
            start = nxt + 1
            index += 1
        key = extracted.get(PERF_LOAN_ID_IDX, "").strip()
        period_raw = extracted.get(PERF_PERIOD_IDX, "").strip()
        month = parse_yyyymm(period_raw)
        if not key or month is None:
            raise IntegrityFailure("performance key or period is unusable")
        return key, month.iso()

    def scan_lookback_and_entry(self, sources: tuple[str, ...]) -> dict[str, KeyLookback]:
        if not self.guard.pins_verified:
            raise PermissionDenied("member open attempted before pin verification")
        self.guard.authorize_operation("lookback_key_dates")
        keys: dict[str, KeyLookback] = {}
        for source_name in sources:
            self.inspect_members(source_name)
            year = int(source_name[7:11])
            member = perf_member(year)
            for raw in self._open_member(source_name, member):
                parsed_id = self._key_and_period(raw)
                if parsed_id is None:
                    continue
                key, month_iso = parsed_id
                token = month_iso.replace("-", "")
                self.stats.lookback_rows += 1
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
        if len(keys) > 2_000_000:
            raise IntegrityFailure("key-state capacity exceeded")
        self.guard.authorize_operation("project_entry_fields")
        for source_name in sources:
            year = int(source_name[7:11])
            member = perf_member(year)
            for line_number, raw in enumerate(self._open_member(source_name, member), start=1):
                key, month_iso = self._key_and_period(raw) or ("", "")
                if key not in keys:
                    continue
                state = keys[key]
                if month_iso.replace("-", "") != state.first_period:
                    self.stats.later_rows_skipped += 1
                    continue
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
        return keys

    def collect_fitting_followup(
        self,
        sources: tuple[str, ...],
        *,
        authorized: dict[str, str],
        cutoff: str,
    ) -> dict[str, list[dict[str, str]]]:
        """Collect minimum M1 follow-up for authorized fitting keys only."""
        if not authorized:
            raise IntegrityFailure("fitting follow-up requires a validated candidate set")
        followup: dict[str, list[dict[str, str]]] = {key: [] for key in authorized}
        resident = 0
        cutoff_month = parse_iso_month(cutoff)
        for source_name in sources:
            year = int(source_name[7:11])
            member = perf_member(year)
            for raw in self._open_member(source_name, member):
                key, month_iso = self._key_and_period(raw) or ("", "")
                decision = authorized.get(key)
                if decision is None:
                    continue
                observed = parse_iso_month(month_iso)
                entry = parse_iso_month(decision)
                offset = (observed.year - entry.year) * 12 + (observed.month - entry.month)
                if offset < 1 or offset > 24:
                    continue
                if observed > cutoff_month:
                    continue
                line = decode_line(raw)
                fields = split_fields(line)
                decoded = {name: fields[FOLLOWUP_INDEX[name]] for name in FOLLOWUP_FIELDS}
                followup[key].append(
                    {
                        "index_version": "m5.3-eligible-index-v1",
                        "loan_identifier": key,
                        "entry_month": decision,
                        "period": month_iso,
                        "months_since_entry": str(offset),
                        "current_loan_delinquency_status": decoded["current_loan_delinquency_status"],
                        "current_actual_upb": decoded["current_actual_upb"],
                        "zero_balance_code": decoded["zero_balance_code"],
                        "zero_balance_effective_date": decoded["zero_balance_effective_date"],
                    }
                )
                resident += 1
                self.stats.followup_rows_decoded += 1
        self.stats.peak_followup_rows = max(self.stats.peak_followup_rows, resident)
        if resident > 8_000_000:
            raise IntegrityFailure("follow-up workspace exceeded the resource bound")
        self.label_loads += 1
        return followup

    def attempt_assessment(self) -> None:
        self.assessment_callbacks += 1
        raise PermissionDenied("assessment is closed in M5.3")

    def attempt_generic_label_table(self) -> None:
        raise PermissionDenied("generic label tables are not authorized")


