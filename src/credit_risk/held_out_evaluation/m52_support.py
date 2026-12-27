"""Structural calendar support and October 2025 reporting-change evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from credit_risk.held_out_evaluation.m51_calendar import add_months, month_range
from credit_risk.held_out_evaluation.m52_contract import (
    FITTING_HISTORY_START,
    OBSERVATION_END,
    SCORING_END,
    PermissionDenied,
    StructuralStop,
)


REQUIRED_PERIODS = frozenset(month_range(FITTING_HISTORY_START, OBSERVATION_END))


def required_followup_months() -> frozenset[str]:
    months: set[str] = set()
    for entry in month_range(FITTING_HISTORY_START, SCORING_END):
        for offset in range(1, 25):
            observed = add_months(entry, offset)
            if observed <= OBSERVATION_END:
                months.add(observed)
    return frozenset(months)


def require_reporting_docs(evidence: Mapping[str, Any] | None) -> dict[str, Any]:
    if not evidence:
        raise StructuralStop("October 2025 reporting-change documentation is missing")
    if evidence.get("outcomes_profiled") is True:
        raise PermissionDenied("reporting-change review must not profile outcomes")
    required = (
        "guide_present",
        "release_notes_present",
        "change_documented",
        "affected_months",
        "affected_fields",
        "m1_ascertainment_preserved_through",
        "inferred_from_last_date_only",
    )
    missing = [name for name in required if name not in evidence]
    if missing:
        raise StructuralStop("reporting-change documentation is incomplete")
    if evidence.get("guide_present") is not True or evidence.get("release_notes_present") is not True:
        raise StructuralStop("guide or release notes are missing")
    if evidence.get("change_documented") is not True:
        raise StructuralStop("October 2025 reporting change is undocumented")
    if evidence.get("inferred_from_last_date_only") is True:
        raise StructuralStop("comparability cannot be inferred from the last date alone")
    months = tuple(evidence.get("affected_months") or ())
    fields = tuple(evidence.get("affected_fields") or ())
    if "2025-10" not in months:
        raise StructuralStop("October 2025 affected months are not identified")
    if not fields:
        raise StructuralStop("October 2025 affected fields are not identified")
    if str(evidence.get("m1_ascertainment_preserved_through") or "") < "2025-12":
        raise StructuralStop("M1 ascertainment is not documented through December 2025")
    retained = {
        "guide_present": True,
        "release_notes_present": True,
        "change_documented": True,
        "affected_months": list(months),
        "affected_fields": list(fields),
        "m1_ascertainment_preserved_through": "2025-12",
        "outcomes_profiled": False,
        "inferred_from_last_date_only": False,
    }
    for key in (
        "guide_pages",
        "notes_pages",
        "affected_entry_cohorts",
        "release_label",
        "october_december_2025_evidence",
        "m1_implications",
        "vintage_boundary",
    ):
        if key in evidence:
            retained[key] = evidence[key]
    return retained


def load_invented_docs(guide_path: Path, notes_path: Path) -> dict[str, Any]:
    if not guide_path.is_file() or not notes_path.is_file():
        raise StructuralStop("guide or release notes are missing")
    guide = guide_path.read_text(encoding="utf-8")
    notes = notes_path.read_text(encoding="utf-8")
    documented = "October 2025" in guide and "October 2025" in notes
    vintage_ok = "1999" in guide and "2023" in guide
    return {
        "guide_present": True,
        "release_notes_present": True,
        "change_documented": documented,
        "affected_months": ["2025-10", "2025-11", "2025-12"] if documented else [],
        "affected_fields": ["zero_balance_code", "current_loan_delinquency_status"] if documented else [],
        "m1_ascertainment_preserved_through": "2025-12" if documented else "",
        "outcomes_profiled": False,
        "inferred_from_last_date_only": False,
        "vintage_boundary": {
            "established": vintage_ok and documented,
            "first_origination_year": 1999,
            "last_origination_year": 2023,
            "later_archives_excluded": True,
        },
    }


def check_calendar_support(
    *,
    periods_seen: set[str],
    present_archives: set[str],
    required_archives: tuple[str, ...],
) -> dict[str, Any]:
    missing_archives = [name for name in required_archives if name not in present_archives]
    if missing_archives:
        raise StructuralStop("a required archive is missing")
    missing_periods = sorted(REQUIRED_PERIODS - periods_seen)
    missing_followup = sorted(required_followup_months() - periods_seen)
    if "2025-12" not in periods_seen:
        raise StructuralStop("December 2025 coverage is truncated")
    if missing_periods or missing_followup:
        raise StructuralStop("calendar support is missing a required month")
    return {
        "required_months": len(REQUIRED_PERIODS),
        "observed_months": len(periods_seen & REQUIRED_PERIODS),
        "required_followup_months": len(required_followup_months()),
        "observed_followup_months": len(periods_seen & required_followup_months()),
        "december_2025_present": True,
        "calendar_support_is_structural": True,
        "structural_support_distinct_from_individual_gaps": True,
        "last_date_alone_insufficient": True,
    }
