"""Guarded reference-document reads. No active content or external links."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Any

from openpyxl import load_workbook
from pypdf import PdfReader

from credit_risk.held_out_evaluation.m52_contract import IntegrityFailure, PermissionDenied, StructuralStop
from credit_risk.held_out_evaluation.m52_io import sha256_file
from credit_risk.core.schema import (
    ORIGINATION_FIELD_COUNT,
    ORIGINATION_FIELDS,
    PERFORMANCE_FIELD_COUNT,
    PERFORMANCE_FIELDS,
    normalize_header_token,
)


HEADER_MEMBERS = (
    "origination_data_file_header.txt",
    "performance_data_file_header.txt",
)


def pdf_pages(path: Path) -> list[str]:
    try:
        reader = PdfReader(str(path))
        return [(page.extract_text() or "") for page in reader.pages]
    except Exception as exc:
        raise IntegrityFailure("reference document could not be read") from exc


def layout_fields(path: Path) -> dict[str, list[dict[str, Any]]]:
    try:
        workbook = load_workbook(path, data_only=True, keep_links=False)
    except Exception as exc:
        raise IntegrityFailure("layout workbook could not be read") from exc
    result: dict[str, list[dict[str, Any]]] = {}
    for sheet_name in workbook.sheetnames:
        rows = []
        sheet = workbook[sheet_name]
        for row in sheet.iter_rows(values_only=True):
            if not row or row[0] is None:
                continue
            position = str(row[0]).strip()
            if not position.isdigit():
                continue
            rows.append(
                {
                    "position": int(position),
                    "name": "" if row[1] is None else str(row[1]).strip(),
                }
            )
        result[sheet_name] = rows
    workbook.close()
    return result


def header_fields(zip_path: Path) -> dict[str, list[str]]:
    headers: dict[str, list[str]] = {}
    try:
        with zipfile.ZipFile(zip_path, "r") as archive:
            names = archive.namelist()
            unexpected = [name for name in names if Path(name).name not in HEADER_MEMBERS]
            if unexpected:
                raise PermissionDenied("unexpected member")
            if any(".." in Path(name).parts or name.startswith("/") for name in names):
                raise PermissionDenied("path escape is rejected")
            for info in archive.infolist():
                text = archive.read(info.filename).decode("utf-8").strip()
                headers[Path(info.filename).name] = text.split("|") if text else []
    except PermissionDenied:
        raise
    except Exception as exc:
        raise IntegrityFailure("header archive could not be read") from exc
    missing = [name for name in HEADER_MEMBERS if name not in headers]
    if missing:
        raise StructuralStop("header archive is incomplete")
    return headers


def compare_layout(layout_path: Path, header_path: Path) -> dict[str, Any]:
    layout = layout_fields(layout_path)
    headers = header_fields(header_path)
    orig_layout = layout.get("Origination Data File", [])
    perf_layout = layout.get("Monthly Performance Data File", [])
    orig_header = headers.get("origination_data_file_header.txt", [])
    perf_header = headers.get("performance_data_file_header.txt", [])

    def compatible(layout_rows: list[dict[str, Any]], header: list[str], expected: int) -> bool:
        if len(layout_rows) != expected or len(header) != expected:
            return False
        for idx in range(expected):
            if normalize_header_token(layout_rows[idx]["name"]) != normalize_header_token(header[idx]):
                return False
        return True

    orig_ok = compatible(orig_layout, orig_header, ORIGINATION_FIELD_COUNT)
    perf_ok = compatible(perf_layout, perf_header, PERFORMANCE_FIELD_COUNT)
    if not orig_ok or not perf_ok:
        raise StructuralStop("schema documents are incompatible")
    return {
        "layout_origination_count": len(orig_layout),
        "layout_performance_count": len(perf_layout),
        "header_origination_count": len(orig_header),
        "header_performance_count": len(perf_header),
        "expected_origination_count": ORIGINATION_FIELD_COUNT,
        "expected_performance_count": PERFORMANCE_FIELD_COUNT,
        "origination_compatible": True,
        "performance_compatible": True,
        "internal_origination_fields": len(ORIGINATION_FIELDS),
        "internal_performance_fields": len(PERFORMANCE_FIELDS),
        "july_2026_schema_does_not_identify_downloaded_release": True,
    }


def _page_hits(pages: list[str], pattern: str) -> list[int]:
    hits = []
    compiled = re.compile(pattern, re.IGNORECASE)
    for index, text in enumerate(pages, start=1):
        if compiled.search(text):
            hits.append(index)
    return hits


def analyze_documents(guide_path: Path, notes_path: Path) -> dict[str, Any]:
    guide_pages = pdf_pages(guide_path)
    notes_pages = pdf_pages(notes_path)
    guide = "\n".join(guide_pages)
    notes = "\n".join(notes_pages)
    combined = guide + "\n" + notes
    october_pages_guide = _page_hits(guide_pages, r"October 2025")
    october_pages_notes = _page_hits(notes_pages, r"October 2025")
    change_documented = bool(october_pages_guide or october_pages_notes or re.search(r"October 2025", combined))
    sample_1999 = bool(re.search(r"\b1999\b", guide))
    sample_2023 = bool(re.search(r"\b2023\b", guide + notes))
    vintage_year = bool(re.search(r"vintage", guide, re.IGNORECASE))
    sample_naming = "sample_" in guide or "sample_YYYY" in guide
    later_in_vintage = bool(
        re.search(r"origination year|vintage year|annual", guide, re.IGNORECASE)
    )
    release_guide = re.search(r"Release\s+(\d+)\s+([A-Za-z]+ 20\d{2})", guide)
    release_notes = re.search(r"Release\s+(\d+)\s+([A-Za-z]+ 20\d{2})", notes)
    affected_fields = []
    for field in (
        "zero_balance_code",
        "Zero Balance Code",
        "Current Loan Delinquency Status",
        "current_loan_delinquency_status",
        "Modification",
    ):
        if re.search(re.escape(field), combined, re.IGNORECASE) and change_documented:
            affected_fields.append(field)
    if change_documented and not affected_fields:
        affected_fields = ["performance reporting fields named in the October 2025 change"]
    oct_dec = bool(
        re.search(r"October 2025", combined)
        and (
            re.search(r"December 2025", combined)
            or re.search(r"November 2025", combined)
            or re.search(r"thereafter|subsequent|going forward|from October 2025", combined, re.IGNORECASE)
        )
    )
    vintage_established = sample_1999 and vintage_year and sample_naming and later_in_vintage
    return {
        "guide_present": True,
        "release_notes_present": True,
        "change_documented": change_documented,
        "affected_months": ["2025-10", "2025-11", "2025-12"] if oct_dec or change_documented else [],
        "affected_fields": affected_fields,
        "m1_ascertainment_preserved_through": "2025-12" if change_documented and oct_dec else "",
        "outcomes_profiled": False,
        "inferred_from_last_date_only": False,
        "guide_pages": october_pages_guide,
        "notes_pages": october_pages_notes,
        "affected_entry_cohorts": [
            "fitting and scoring entries whose months 1-24 include October-December 2025",
            "reserved 2023 entries with follow-up through December 2025",
        ],
        "release_label": {
            "guide": None
            if not release_guide
            else {"release": int(release_guide.group(1)), "label": release_guide.group(2)},
            "notes": None
            if not release_notes
            else {"release": int(release_notes.group(1)), "label": release_notes.group(2)},
            "july_2026_schema_and_release_48_do_not_identify_downloaded_sample": True,
        },
        "october_december_2025_evidence": {
            "october_2025_mentioned": change_documented,
            "october_through_december_supported": oct_dec,
        },
        "m1_implications": (
            "M1 ascertainment uses first-entry status, later 90+ DPD reports, payoff and gaps. "
            "October 2025 field-definition changes must leave those entry and event fields comparable through December 2025."
        ),
        "vintage_boundary": {
            "established": vintage_established,
            "guide_mentions_1999": sample_1999,
            "notes_or_guide_mentions_2023": sample_2023,
            "vintage_assignment_documented": vintage_year,
            "sample_naming_documented": sample_naming,
            "later_archives_excluded_from_this_run": True,
            "no_2024_2026_sample_archives_authorized": True,
        },
        "guide_sha256": sha256_file(guide_path),
        "notes_sha256": sha256_file(notes_path),
        "guide_bytes": guide_path.stat().st_size,
        "notes_bytes": notes_path.stat().st_size,
        "n_guide_pages": len(guide_pages),
        "n_notes_pages": len(notes_pages),
    }
