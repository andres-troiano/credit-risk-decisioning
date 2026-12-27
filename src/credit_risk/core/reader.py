"""Deterministic development reader with cutoff enforcement."""

from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from credit_risk.core.access import (
    INDEX_VERSION,
    AccessConfig,
    classify_entry_month,
    is_followup_month,
)
from credit_risk.core.isolation import ArchiveGate
from credit_risk.core.months import Month, parse_yyyymm
from credit_risk.core.parse import ParseError, parse_record
from credit_risk.core.schema import (
    ENTRY_INDEX_FIELDS,
    FIRST_RECORD_EVIDENCE_FIELDS,
    FOLLOWUP_VIEW_FIELDS,
    ORIG_LOAN_ID_IDX,
    ORIGINATION_FIELD_COUNT,
    ORIGINATION_FIELDS,
    PERF_LOAN_ID_IDX,
    PERF_PERIOD_IDX,
    PERFORMANCE_FIELD_COUNT,
    PERFORMANCE_FIELDS,
    POPULATION_ENTRY_ALLOWLIST,
    POPULATION_ORIGINATION_ALLOWLIST,
    POPULATION_VIEW_FIELDS,
)


@dataclass
class KeyState:
    first_period: str
    n_rows: int = 0
    source_vintages: set[int] = field(default_factory=set)
    n_first_rows: int = 0
    first_evidence: tuple[str, ...] | None = None
    conflicting_first_records: bool = False
    origination_linked: bool = False
    origination_fields: dict[str, str] | None = None
    entry_fields: dict[str, str] | None = None


@dataclass
class BuildResult:
    index_rows: list[dict[str, str]]
    population_rows: list[dict[str, str]]
    followup_rows: list[dict[str, str]]
    coverage_rows: list[dict[str, str]]
    exceptions: dict[str, int]
    coverage_min_period: str | None
    coverage_max_period: str | None
    opened_members: list[tuple[int, str]]
    parse_ok: bool
    followup_period_counts: dict[str, int]
    n_followup: int


def _perf_map(fields: tuple[str, ...]) -> dict[str, str]:
    return dict(zip(PERFORMANCE_FIELDS, fields, strict=True))


def _orig_map(fields: tuple[str, ...]) -> dict[str, str]:
    return dict(zip(ORIGINATION_FIELDS, fields, strict=True))


def _first_evidence(record: dict[str, str]) -> tuple[str, ...]:
    return tuple(record[name] for name in FIRST_RECORD_EVIDENCE_FIELDS)


def _months_between(entry: Month, period: Month) -> int:
    return (period.year - entry.year) * 12 + (period.month - entry.month)


def mask_future_effective_date(raw: str, reporting_month: Month) -> tuple[str, bool]:
    """Blank a parseable YYYYMM that is later than the row reporting month."""
    if raw == "":
        return raw, False
    parsed = parse_yyyymm(raw)
    if parsed is None:
        return raw, False
    if parsed > reporting_month:
        return "", True
    return raw, False


def development_archive_paths(sample_dir: Path, years: Iterable[int]) -> list[tuple[int, Path]]:
    paths = []
    for year in years:
        path = sample_dir / f"sample_{year}.zip"
        if path.exists():
            paths.append((year, path))
    return paths


def scan_coverage_periods(
    sample_dir: Path,
    gate: ArchiveGate,
    years: Iterable[int],
) -> tuple[str | None, str | None, dict[str, int]]:
    """Read only key and period fields from development performance members."""
    min_period = None
    max_period = None
    exceptions = {"malformed_period": 0, "missing_key": 0, "parse_errors": 0}
    for year, path in development_archive_paths(sample_dir, years):
        member = f"sample_perf_{year}.txt"
        with gate.open_member(path, member) as handle:
            for line_number, raw in enumerate(handle, start=1):
                try:
                    parsed = parse_record(
                        raw,
                        expected_fields=PERFORMANCE_FIELD_COUNT,
                        line_number=line_number,
                        file_role="performance",
                        vintage=year,
                    )
                except ParseError:
                    exceptions["parse_errors"] += 1
                    raise
                key = parsed.fields[PERF_LOAN_ID_IDX]
                period = parsed.fields[PERF_PERIOD_IDX]
                if key == "":
                    exceptions["missing_key"] += 1
                    continue
                month = parse_yyyymm(period)
                if month is None:
                    exceptions["malformed_period"] += 1
                    continue
                token = month.yyyymm()
                if min_period is None or token < min_period:
                    min_period = token
                if max_period is None or token > max_period:
                    max_period = token
    return min_period, max_period, exceptions


def build_views(
    sample_dir: Path,
    gate: ArchiveGate,
    config: AccessConfig,
    years: Iterable[int],
    followup_path: Path | None = None,
) -> BuildResult:
    latest = config.latest_decision_month
    years = list(years)
    exceptions: dict[str, int] = defaultdict(int)
    states: dict[str, KeyState] = {}
    coverage_min = None
    coverage_max = None

    # Pass 1: keys and periods only, to establish the earliest report.
    for year, path in development_archive_paths(sample_dir, years):
        member = f"sample_perf_{year}.txt"
        with gate.open_member(path, member) as handle:
            for line_number, raw in enumerate(handle, start=1):
                parsed = parse_record(
                    raw,
                    expected_fields=PERFORMANCE_FIELD_COUNT,
                    line_number=line_number,
                    file_role="performance",
                    vintage=year,
                )
                key = parsed.fields[PERF_LOAN_ID_IDX]
                period = parsed.fields[PERF_PERIOD_IDX]
                if key == "":
                    exceptions["performance_missing_key"] += 1
                    continue
                month = parse_yyyymm(period)
                if month is None:
                    exceptions["performance_malformed_period"] += 1
                    continue
                token = month.yyyymm()
                if coverage_min is None or token < coverage_min:
                    coverage_min = token
                if coverage_max is None or token > coverage_max:
                    coverage_max = token
                state = states.get(key)
                if state is None:
                    states[key] = KeyState(first_period=token, n_rows=1, source_vintages={year})
                else:
                    state.n_rows += 1
                    state.source_vintages.add(year)
                    if token < state.first_period:
                        state.first_period = token

    classifications: dict[str, str] = {}
    in_scope: dict[str, KeyState] = {}
    for key, state in states.items():
        entry = parse_yyyymm(state.first_period)
        assert entry is not None
        klass = classify_entry_month(entry, latest)
        classifications[key] = klass
        if klass == "in_scope":
            in_scope[key] = state
        else:
            exceptions[f"excluded_{klass}"] += 1

    followup_rows: list[dict[str, str]] = []
    followup_counts: dict[str, int] = defaultdict(int)
    followup_period_counts: dict[str, int] = defaultdict(int)
    followup_handle = None
    followup_writer = None
    if followup_path is not None:
        followup_path.parent.mkdir(parents=True, exist_ok=True)
        followup_handle = gzip.open(followup_path, "wt", encoding="utf-8", newline="")
        followup_writer = csv.DictWriter(
            followup_handle, fieldnames=list(FOLLOWUP_VIEW_FIELDS), extrasaction="raise"
        )
        followup_writer.writeheader()

    try:
        # Pass 2: project entry evidence and authorized follow-up only for in-scope keys.
        for year, path in development_archive_paths(sample_dir, years):
            member = f"sample_perf_{year}.txt"
            with gate.open_member(path, member) as handle:
                for line_number, raw in enumerate(handle, start=1):
                    parsed = parse_record(
                        raw,
                        expected_fields=PERFORMANCE_FIELD_COUNT,
                        line_number=line_number,
                        file_role="performance",
                        vintage=year,
                    )
                    key = parsed.fields[PERF_LOAN_ID_IDX]
                    if key not in in_scope:
                        continue
                    record = _perf_map(parsed.fields)
                    period = parse_yyyymm(record["period"])
                    if period is None:
                        continue
                    state = in_scope[key]
                    entry = parse_yyyymm(state.first_period)
                    assert entry is not None
                    if record["period"] == state.first_period:
                        evidence = _first_evidence(record)
                        state.n_first_rows += 1
                        if state.first_evidence is None:
                            state.first_evidence = evidence
                            masked_entry_zb, entry_masked = mask_future_effective_date(
                                record["zero_balance_effective_date"], entry
                            )
                            if entry_masked:
                                exceptions["masked_future_entry_zero_balance_effective_date"] += 1
                            state.entry_fields = {
                                "entry_month": entry.iso(),
                                "entry_current_actual_upb": record["current_actual_upb"],
                                "entry_delinquency_status": record["current_loan_delinquency_status"],
                                "entry_loan_age": record["loan_age"],
                                "entry_remaining_months_to_legal_maturity": record[
                                    "remaining_months_to_legal_maturity"
                                ],
                                "entry_modification_flag": record["modification_flag"],
                                "entry_zero_balance_code": record["zero_balance_code"],
                                "entry_zero_balance_effective_date": masked_entry_zb,
                            }
                        elif evidence != state.first_evidence:
                            state.conflicting_first_records = True
                    if is_followup_month(entry, period, config.horizon_months):
                        followup_counts[key] += 1
                        masked_zb, zb_masked = mask_future_effective_date(
                            record["zero_balance_effective_date"], period
                        )
                        if zb_masked:
                            exceptions["masked_future_followup_zero_balance_effective_date"] += 1
                        row = {
                            "index_version": INDEX_VERSION,
                            "loan_identifier": key,
                            "entry_month": entry.iso(),
                            "period": period.iso(),
                            "months_since_entry": str(_months_between(entry, period)),
                            "current_loan_delinquency_status": record[
                                "current_loan_delinquency_status"
                            ],
                            "current_actual_upb": record["current_actual_upb"],
                            "zero_balance_code": record["zero_balance_code"],
                            "zero_balance_effective_date": masked_zb,
                        }
                        followup_period_counts[period.iso()] += 1
                        if followup_writer is not None:
                            followup_writer.writerow(row)
                        else:
                            followup_rows.append(row)
    finally:
        if followup_handle is not None:
            followup_handle.close()

    origination_keys_seen: set[str] = set()
    # Pass 3: origination rows filtered by permitted keys before any summary.
    for year, path in development_archive_paths(sample_dir, years):
        member = f"sample_orig_{year}.txt"
        with gate.open_member(path, member) as handle:
            for line_number, raw in enumerate(handle, start=1):
                parsed = parse_record(
                    raw,
                    expected_fields=ORIGINATION_FIELD_COUNT,
                    line_number=line_number,
                    file_role="origination",
                    vintage=year,
                )
                key = parsed.fields[ORIG_LOAN_ID_IDX]
                if key == "":
                    exceptions["origination_missing_key"] += 1
                    continue
                origination_keys_seen.add(key)
                if key in in_scope:
                    record = _orig_map(parsed.fields)
                    state = in_scope[key]
                    if state.origination_linked:
                        exceptions["duplicate_origination_for_in_scope_key"] += 1
                    state.origination_linked = True
                    state.origination_fields = {
                        name: record[name] for name in POPULATION_ORIGINATION_ALLOWLIST
                    }
                elif key in classifications:
                    exceptions["origination_excluded_cohort"] += 1
                else:
                    exceptions["origination_unmatched_to_performance"] += 1

    for key, state in in_scope.items():
        if not state.origination_linked:
            exceptions["in_scope_unmatched_origination"] += 1

    index_rows = []
    population_rows = []
    coverage_rows = []
    for key in sorted(in_scope):
        state = in_scope[key]
        entry = parse_yyyymm(state.first_period)
        assert entry is not None
        source_vintage = min(state.source_vintages) if state.source_vintages else ""
        index_rows.append(
            {
                "index_version": INDEX_VERSION,
                "loan_identifier": key,
                "entry_month": entry.iso(),
                "source_vintage": str(source_vintage),
                "n_performance_rows": str(state.n_rows),
                "n_entry_month_rows": str(state.n_first_rows),
                "conflicting_first_records": str(state.conflicting_first_records).lower(),
                "duplicate_first_month_rows": str(state.n_first_rows > 1).lower(),
                "cross_file_duplicate": str(len(state.source_vintages) > 1).lower(),
                "origination_linked": str(state.origination_linked).lower(),
            }
        )
        orig = state.origination_fields or {name: "" for name in POPULATION_ORIGINATION_ALLOWLIST}
        entry_fields = state.entry_fields or {name: "" for name in POPULATION_ENTRY_ALLOWLIST}
        population_rows.append(
            {
                "index_version": INDEX_VERSION,
                **{name: orig.get(name, "") for name in POPULATION_ORIGINATION_ALLOWLIST},
                **{name: entry_fields.get(name, "") for name in POPULATION_ENTRY_ALLOWLIST},
                "origination_linked": str(state.origination_linked).lower(),
                "entry_row_count": str(state.n_first_rows),
                "conflicting_first_records": str(state.conflicting_first_records).lower(),
                "duplicate_first_month_rows": str(state.n_first_rows > 1).lower(),
            }
        )
        coverage_rows.append(
            {
                "index_version": INDEX_VERSION,
                "loan_identifier": key,
                "entry_month": entry.iso(),
                "n_followup_rows": str(followup_counts.get(key, 0)),
            }
        )

    if gate.reserved_members_opened():
        raise RuntimeError("reserved archive members were opened")

    return BuildResult(
        index_rows=index_rows,
        population_rows=population_rows,
        followup_rows=followup_rows,
        coverage_rows=coverage_rows,
        exceptions=dict(exceptions),
        coverage_min_period=coverage_min,
        coverage_max_period=coverage_max,
        opened_members=list(gate.opened_members),
        parse_ok=True,
        followup_period_counts=dict(followup_period_counts),
        n_followup=sum(followup_counts.values()),
    )


def write_csv_gz(path: Path, fieldnames: tuple[str, ...] | list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def analytical_summary(result: BuildResult) -> dict[str, Any]:
    """Safe aggregate used by leakage tests. Contains no keys."""
    entry_months: dict[str, int] = defaultdict(int)
    for row in result.index_rows:
        entry_months[row["entry_month"]] += 1
    return {
        "n_index": len(result.index_rows),
        "n_population": len(result.population_rows),
        "n_followup": result.n_followup,
        "n_coverage": len(result.coverage_rows),
        "entry_month_counts": dict(sorted(entry_months.items())),
        "followup_period_counts": dict(sorted(result.followup_period_counts.items())),
        "exceptions": dict(sorted(result.exceptions.items())),
        "population_fields": list(POPULATION_VIEW_FIELDS),
        "followup_fields": list(FOLLOWUP_VIEW_FIELDS),
        "index_fields": list(ENTRY_INDEX_FIELDS),
    }


def validate_views(result: BuildResult, config: AccessConfig) -> dict[str, Any]:
    latest = config.latest_decision_month
    issues: list[str] = []
    keys = [row["loan_identifier"] for row in result.index_rows]
    if len(keys) != len(set(keys)):
        issues.append("index_keys_not_unique")
    if [row["loan_identifier"] for row in result.population_rows] != keys:
        issues.append("population_keys_do_not_match_index")
    if [row["loan_identifier"] for row in result.coverage_rows] != keys:
        issues.append("coverage_keys_do_not_match_index")
    if result.population_rows and tuple(result.population_rows[0].keys()) != POPULATION_VIEW_FIELDS:
        issues.append("population_field_list_mismatch")
    if result.followup_rows and tuple(result.followup_rows[0].keys()) != FOLLOWUP_VIEW_FIELDS:
        issues.append("followup_field_list_mismatch")
    if result.index_rows and tuple(result.index_rows[0].keys()) != ENTRY_INDEX_FIELDS:
        issues.append("index_field_list_mismatch")
    coverage_followup = sum(int(row["n_followup_rows"]) for row in result.coverage_rows)
    if coverage_followup != result.n_followup:
        issues.append("followup_count_does_not_match_coverage")
    if result.followup_rows:
        followup_keys = {row["loan_identifier"] for row in result.followup_rows}
        if not followup_keys.issubset(set(keys)):
            issues.append("followup_keys_outside_index")
        for row in result.followup_rows:
            entry = parse_iso_from_view(row["entry_month"])
            period = parse_iso_from_view(row["period"])
            if entry is None or period is None or not is_followup_month(entry, period, config.horizon_months):
                issues.append("followup_period_outside_window")
                break
            if int(row["months_since_entry"]) < 1 or int(row["months_since_entry"]) > config.horizon_months:
                issues.append("followup_offset_outside_window")
                break
    for row in result.index_rows:
        entry = parse_iso_from_view(row["entry_month"])
        if entry is None or entry > latest or entry.year >= 2019:
            issues.append("index_contains_out_of_scope_entry")
            break
    predictor_leak = set(POPULATION_ORIGINATION_ALLOWLIST) & set(FOLLOWUP_VIEW_FIELDS)
    predictor_leak.discard("loan_identifier")
    if predictor_leak:
        issues.append("predictors_present_in_followup_allowlist")
    later_perf = {
        "current_loan_delinquency_status",
        "zero_balance_code",
        "period",
    }
    if later_perf & set(POPULATION_VIEW_FIELDS):
        issues.append("later_performance_fields_in_population_allowlist")
    if "defect_settlement_date" in FOLLOWUP_VIEW_FIELDS or "defect_settlement_date" in POPULATION_VIEW_FIELDS:
        issues.append("defect_settlement_date_exposed")
    if result.followup_rows and any("defect_settlement_date" in row for row in result.followup_rows):
        issues.append("defect_settlement_date_present_in_followup_rows")
    if result.followup_rows:
        for row in result.followup_rows:
            period = parse_iso_from_view(row["period"])
            zb = row.get("zero_balance_effective_date", "")
            parsed = parse_yyyymm(zb) if zb else None
            if period is not None and parsed is not None and parsed > period:
                issues.append("future_zero_balance_effective_date_unmasked")
                break
    if result.population_rows:
        for row in result.population_rows:
            entry = parse_iso_from_view(row["entry_month"])
            zb = row.get("entry_zero_balance_effective_date", "")
            parsed = parse_yyyymm(zb) if zb else None
            if entry is not None and parsed is not None and parsed > entry:
                issues.append("future_entry_zero_balance_effective_date_unmasked")
                break
    return {
        "ok": not issues,
        "issues": issues,
        "n_index": len(result.index_rows),
        "n_population": len(result.population_rows),
        "n_followup": result.n_followup,
        "n_coverage": len(result.coverage_rows),
    }


def parse_iso_from_view(value: str) -> Month | None:
    if len(value) != 7 or value[4] != "-":
        return None
    return parse_yyyymm(value[:4] + value[5:])


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
