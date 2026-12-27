"""M5.2 structural-validation contracts. Live binding stays disabled."""

from __future__ import annotations

import hashlib
import json
from typing import Any

CONTRACT_VERSION = "m5.2-structural-validation-v1"
PROTOCOL_VERSION = "m5-final-evaluation-v1.0"
PROTOCOL_SHA256 = "67adbffaea1168dcdda758e913870f3614a1367e5b45e4303feadd62313f3328"
PROTOCOL_PATH = "internal/milestones/m5_final_evaluation_plan.md"
GUARD_VERSION = "m5.2-structural-guard-v1"
INDEX_VERSION = "m5.2-structural-index-v1"

LIVE_STRUCTURAL_ENABLED = False
AUTHORIZED_RUN_ID = "M52-STRUCT-01"
AUTHORIZED_DESTINATION = "artifacts/m5_2/M52-STRUCT-01"
AUTHORIZED_REPORT = "internal/reports/m5_2_input_validation_internal_report.md"
PURPOSE = "structural_validation"
OPERATIONS: tuple[str, ...] = (
    "authorize",
    "read_manifest",
    "hash_archives_opaque",
    "read_reference_docs",
    "check_layout",
    "open_authorized_archives",
    "lookback_key_dates",
    "project_entry_fields",
    "build_eligible_index",
    "check_calendar_support",
    "check_reporting_change_docs",
    "derive_inert_plans",
    "write_restricted_outputs",
)

FITTING_HISTORY_START = "2010-10"
FITTING_HISTORY_END = "2020-09"
SCORING_START = "2019-01"
SCORING_END = "2023-12"
OBSERVATION_END = "2025-12"
MATURITY_BOUNDARY = "2026-03"
LOOKBACK_START_YEAR = 1999
LAST_ORIGINATION_YEAR = 2023
REQUIRED_SAMPLE_YEARS: tuple[int, ...] = tuple(range(LOOKBACK_START_YEAR, LAST_ORIGINATION_YEAR + 1))

DOCUMENTED_SAMPLE_LOCATOR = "data/raw/freddie_mac/sample"
DOCUMENTED_MANIFEST = "artifacts/m0_1/manifest.json"
DOCUMENTED_GUIDE = "data/raw/freddie_mac/reference/user_guide.pdf"
DOCUMENTED_NOTES = "data/raw/freddie_mac/reference/release_notes.pdf"
DOCUMENTED_LAYOUT = "data/raw/freddie_mac/reference/file_layout_july_2026.xlsx"
DOCUMENTED_HEADERS = "data/raw/freddie_mac/reference/file_headers_july_2026.zip"
APPROVED_OUTPUT_REPORT = "internal/reports/m5_2_input_validation_internal_report.md"

ENTRY_PROJECTION: tuple[str, ...] = (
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
LOOKBACK_PROJECTION: tuple[str, ...] = ("loan_identifier", "period")
LATER_DATE_PROJECTION: tuple[str, ...] = ("loan_identifier", "period")
FORBIDDEN_LATER_FIELDS: tuple[str, ...] = (
    "current_actual_upb",
    "current_loan_delinquency_status",
    "zero_balance_code",
    "zero_balance_effective_date",
    "actual_loss",
    "net_sales_proceeds",
    "modification_flag",
)
ORIGINATION_PROJECTION: tuple[str, ...] = (
    "loan_identifier",
    "classic_fico",
    "first_payment_date",
    "maturity_date",
    "occupancy_status",
    "original_dti",
    "original_ltv",
    "original_interest_rate",
    "loan_purpose",
    "original_loan_term",
    "number_of_borrowers",
    "original_upb",
)

RESOURCE_LIMITS = {
    "max_open_archives": 32,
    "max_key_states": 2_000_000,
    "max_resident_followup_rows": 0,
    "max_resident_partition_payloads": 0,
    "index_storage": "disk_jsonl",
    "stream_archives": True,
}

FORBIDDEN_CAPABILITIES: tuple[str, ...] = (
    "training",
    "calibration",
    "scoring",
    "assessment",
    "label_derivation",
    "fitting",
    "live_m51_reader",
)


class M52Error(Exception):
    """Safe M5.2 failure. Messages never include row contents or identifiers."""


class PermissionDenied(M52Error):
    """Authorization, permit or output-scope failure."""


class IntegrityFailure(M52Error):
    """Read-time archive, layout or digest failure."""


class StructuralStop(M52Error):
    """Coverage, reporting-change or eligibility stop."""


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def digest_payload(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def archive_name(year: int) -> str:
    return f"sample_{year}.zip"


def orig_member(year: int) -> str:
    return f"sample_orig_{year}.txt"


def perf_member(year: int) -> str:
    return f"sample_perf_{year}.txt"


def required_sources() -> tuple[str, ...]:
    return tuple(archive_name(year) for year in REQUIRED_SAMPLE_YEARS)


def required_members() -> tuple[str, ...]:
    members: list[str] = []
    for year in REQUIRED_SAMPLE_YEARS:
        members.append(orig_member(year))
        members.append(perf_member(year))
    return tuple(members)


def locked_dates() -> dict[str, str]:
    return {
        "fitting_history_start": FITTING_HISTORY_START,
        "fitting_history_end": FITTING_HISTORY_END,
        "scoring_start": SCORING_START,
        "scoring_end": SCORING_END,
        "observation_end": OBSERVATION_END,
        "maturity_boundary": MATURITY_BOUNDARY,
    }
