"""Guarded M5.4 archive reader. Outcome fields are decoded only after filters."""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from credit_risk.held_out_evaluation.m54_contract import (
    FOLLOWUP_FIELDS,
    FOLLOWUP_REQUIRED_THROUGH,
    HORIZON_MONTHS,
    IntegrityFailure,
    PermissionDenied,
    RESOURCE_LIMITS,
)
from credit_risk.held_out_evaluation.m54_guard import M54Guard
from credit_risk.held_out_evaluation.m54_io import confine_path, refuse_real_locator, sha256_path
from credit_risk.held_out_evaluation.m52_contract import orig_member, perf_member
from credit_risk.core.months import parse_iso_month, parse_yyyymm
from credit_risk.core.parse import decode_line, split_fields
from credit_risk.core.schema import (
    PERFORMANCE_FIELD_COUNT,
    PERFORMANCE_FIELDS,
    PERF_LOAN_ID_IDX,
    PERF_PERIOD_IDX,
)


FOLLOWUP_INDEX = {name: PERFORMANCE_FIELDS.index(name) for name in FOLLOWUP_FIELDS}


@dataclass
class AccessStats:
    physical_member_opens: int = 0
    physical_file_passes: int = 0
    later_rows_skipped: int = 0
    followup_rows_decoded: int = 0
    unauthorized_outcome_decodes: int = 0
    peak_followup_rows: int = 0
    opened: list[tuple[str, str]] = field(default_factory=list)
    archives_streamed: list[str] = field(default_factory=list)


class GuardedEvaluationReader:
    def __init__(
        self,
        guard: M54Guard,
        source_root: Path,
        *,
        allow_live: bool = False,
    ) -> None:
        refuse_real_locator(source_root, allow_live=allow_live)
        self.guard = guard
        self.source_root = source_root
        self.allow_live = allow_live
        self.stats = AccessStats()
        self.followup_loads = 0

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

    def collect_reserved_followup(
        self,
        sources: tuple[str, ...],
        *,
        authorized: dict[str, str],
        cutoff: str,
    ) -> dict[str, list[dict[str, str]]]:
        """Collect minimum M1 follow-up for authorized reserved keys only."""
        if not self.guard.opening_recorded:
            raise PermissionDenied("follow-up load attempted before the irreversible opening")
        if not authorized:
            raise IntegrityFailure("reserved follow-up requires a validated key set")
        if cutoff != FOLLOWUP_REQUIRED_THROUGH and cutoff < FOLLOWUP_REQUIRED_THROUGH:
            # Follow-up rows may be observed through December 2025. Assessment cutoff is later.
            pass
        followup: dict[str, list[dict[str, str]]] = {key: [] for key in authorized}
        resident = 0
        followup_end = parse_iso_month(FOLLOWUP_REQUIRED_THROUGH)
        seen_archives: set[str] = set()
        for source_name in sources:
            if source_name in seen_archives:
                raise PermissionDenied("archive reuse in the same evaluation is rejected")
            seen_archives.add(source_name)
            self.inspect_members(source_name)
            year = int(source_name[7:11])
            member = perf_member(year)
            self.stats.archives_streamed.append(source_name)
            for raw in self._open_member(source_name, member):
                parsed_id = self._key_and_period(raw)
                if parsed_id is None:
                    continue
                key, month_iso = parsed_id
                decision = authorized.get(key)
                if decision is None:
                    self.stats.later_rows_skipped += 1
                    continue
                observed = parse_iso_month(month_iso)
                entry = parse_iso_month(decision)
                offset = (observed.year - entry.year) * 12 + (observed.month - entry.month)
                if offset < 1 or offset > HORIZON_MONTHS:
                    self.stats.later_rows_skipped += 1
                    continue
                if observed > followup_end:
                    self.stats.later_rows_skipped += 1
                    continue
                self.guard.note_outcome_decode()
                line = decode_line(raw)
                fields = split_fields(line)
                decoded = {name: fields[FOLLOWUP_INDEX[name]] for name in FOLLOWUP_FIELDS}
                followup[key].append(
                    {
                        "index_version": "m5.4-reserved-evaluation-v1",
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
        if resident > int(RESOURCE_LIMITS["max_resident_followup_rows"]):
            raise IntegrityFailure("follow-up workspace exceeded the resource bound")
        if len(authorized) > int(RESOURCE_LIMITS["max_reserved_loans"]):
            raise IntegrityFailure("reserved loan capacity exceeded")
        self.followup_loads += 1
        _ = cutoff
        return followup

    def attempt_generic_label_table(self) -> None:
        raise PermissionDenied("generic label tables are not authorized")

    def attempt_preload(self) -> None:
        self.stats.unauthorized_outcome_decodes += 1
        raise PermissionDenied("eager outcome preload is rejected")
