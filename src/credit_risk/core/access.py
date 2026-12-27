"""Frozen M0.1 access configuration and shared cutoff arithmetic."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from credit_risk.core.months import Month, min_month, parse_iso_month

CONFIG_VERSION = "m0.1-access-v1"
INDEX_VERSION = "m0.1-entry-v2"
MANIFEST_VERSION = "m0.1-manifest-v1"
HORIZON_MONTHS = 24
PRETEST_CUTOFF = parse_iso_month("2020-12")
DESIGN_LATEST_DECISION = parse_iso_month("2018-12")
RESERVED_ENTRY_START = parse_iso_month("2019-01")
PROVISIONAL_EXTRACTION_ALLOWANCE = 3
DEVELOPMENT_ARCHIVE_MAX_YEAR = 2018
RESERVED_ARCHIVE_MIN_YEAR = 2019
FIRST_SAMPLE_YEAR = 1999
LAST_SAMPLE_YEAR = 2026


@dataclass(frozen=True)
class AccessConfig:
    config_version: str
    index_version: str
    entry_rule: str
    horizon_months: int
    pretest_information_cutoff: str
    extraction_allowance_months: int
    extraction_allowance_role: str
    performance_coverage_end: str | None
    performance_coverage_basis: str
    latest_allowed_decision: str | None
    followup_start_offset: int
    followup_end_offset: int
    development_archive_years: tuple[int, ...]
    reserved_archive_years: tuple[int, ...]
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["development_archive_years"] = list(self.development_archive_years)
        payload["reserved_archive_years"] = list(self.reserved_archive_years)
        payload["notes"] = list(self.notes)
        return payload

    @property
    def latest_decision_month(self) -> Month:
        if not self.latest_allowed_decision:
            raise ValueError("latest allowed decision is unset")
        return parse_iso_month(self.latest_allowed_decision)

    @property
    def coverage_end_month(self) -> Month:
        if not self.performance_coverage_end:
            raise ValueError("performance coverage is unset")
        return parse_iso_month(self.performance_coverage_end)


def latest_allowed_decision(
    *,
    coverage_end: Month,
    horizon_months: int = HORIZON_MONTHS,
    pretest_cutoff: Month = PRETEST_CUTOFF,
    allowance_months: int = PROVISIONAL_EXTRACTION_ALLOWANCE,
    design_latest: Month = DESIGN_LATEST_DECISION,
) -> Month:
    """Latest development decision: min(2018-12, P-H, pretest-(H+allowance))."""
    coverage_bound = coverage_end.add(-horizon_months)
    pretest_bound = pretest_cutoff.add(-(horizon_months + allowance_months))
    return min_month(design_latest, coverage_bound, pretest_bound)


def followup_window(entry: Month, horizon_months: int = HORIZON_MONTHS) -> tuple[Month, Month]:
    return entry.add(1), entry.add(horizon_months)


def is_followup_month(entry: Month, period: Month, horizon_months: int = HORIZON_MONTHS) -> bool:
    start, end = followup_window(entry, horizon_months)
    return start <= period <= end


def classify_entry_month(entry: Month, latest_decision: Month) -> str:
    if entry >= RESERVED_ENTRY_START:
        return "reserved_run_in_or_later"
    if entry > latest_decision:
        return "immature_development"
    return "in_scope"


def freeze_access_config(
    *,
    coverage_end: Month | None,
    coverage_basis: str,
    allowance_months: int = PROVISIONAL_EXTRACTION_ALLOWANCE,
) -> AccessConfig:
    latest = None
    coverage_iso = None
    if coverage_end is not None:
        latest = latest_allowed_decision(
            coverage_end=coverage_end, allowance_months=allowance_months
        ).iso()
        coverage_iso = coverage_end.iso()
    notes = (
        "Entry month t is the earliest observed performance period across permitted files.",
        "Each loan enters once. A later current status cannot replace an ineligible first report.",
        "Follow-up is t+1 through t+24. Month 0 and month 25 are excluded.",
        "The extraction allowance is a provisional access bound, not the scientific reporting lag.",
        "Zero-lag arithmetic is reserved for synthetic tests.",
        "Do not expand access automatically.",
        "Pre-2007 fitting history remains permitted when present in development archives.",
    )
    return AccessConfig(
        config_version=CONFIG_VERSION,
        index_version=INDEX_VERSION,
        entry_rule="earliest_observed_monthly_report",
        horizon_months=HORIZON_MONTHS,
        pretest_information_cutoff=PRETEST_CUTOFF.iso(),
        extraction_allowance_months=allowance_months,
        extraction_allowance_role="provisional_extraction_allowance",
        performance_coverage_end=coverage_iso,
        performance_coverage_basis=coverage_basis,
        latest_allowed_decision=latest,
        followup_start_offset=1,
        followup_end_offset=HORIZON_MONTHS,
        development_archive_years=tuple(range(FIRST_SAMPLE_YEAR, DEVELOPMENT_ARCHIVE_MAX_YEAR + 1)),
        reserved_archive_years=tuple(range(RESERVED_ARCHIVE_MIN_YEAR, LAST_SAMPLE_YEAR + 1)),
        notes=notes,
    )
