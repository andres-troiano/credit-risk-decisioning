"""Local inventory and reference-document comparison. No loan-row output."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Any

from openpyxl import load_workbook
from pypdf import PdfReader

from credit_risk.core.access import (
    DEVELOPMENT_ARCHIVE_MAX_YEAR,
    FIRST_SAMPLE_YEAR,
    LAST_SAMPLE_YEAR,
    MANIFEST_VERSION,
    RESERVED_ARCHIVE_MIN_YEAR,
)
from credit_risk.core.isolation import ArchiveGate
from credit_risk.core.schema import (
    ORIGINATION_FIELD_COUNT,
    ORIGINATION_FIELDS,
    PERFORMANCE_FIELD_COUNT,
    PERFORMANCE_FIELDS,
    normalize_header_token,
)

SAMPLE_NAME_RE = re.compile(r"^sample_(\d{4})\.zip$")
EXPECTED_REFERENCE = (
    "file_layout_july_2026.xlsx",
    "file_headers_july_2026.zip",
    "release_notes.pdf",
    "user_guide.pdf",
)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _zip_members_metadata(zf: zipfile.ZipFile) -> list[dict[str, Any]]:
    members = []
    for info in zf.infolist():
        members.append(
            {
                "name": info.filename,
                "compress_size": info.compress_size,
                "file_size": info.file_size,
                "compress_type": info.compress_type,
                "crc32": info.CRC,
                "date_time": list(info.date_time),
                "flag_bits": info.flag_bits,
            }
        )
    return members


def inventory_samples(sample_dir: Path, gate: ArchiveGate) -> dict[str, Any]:
    found: dict[int, Path] = {}
    unexpected = []
    if sample_dir.exists():
        for path in sorted(sample_dir.iterdir()):
            if path.name.startswith("."):
                continue
            match = SAMPLE_NAME_RE.match(path.name)
            if not match:
                unexpected.append(path.name)
                continue
            year = int(match.group(1))
            if year in found:
                unexpected.append(f"duplicate:{path.name}")
            found[year] = path

    expected_years = list(range(FIRST_SAMPLE_YEAR, LAST_SAMPLE_YEAR + 1))
    missing = [year for year in expected_years if year not in found]
    extra = [year for year in sorted(found) if year not in expected_years]
    archives = []
    for year in sorted(found):
        path = found[year]
        with gate.inspect_metadata(path) as zf:
            members = _zip_members_metadata(zf)
            comment = zf.comment.decode("utf-8", "replace") if zf.comment else ""
        expected_members = [f"sample_orig_{year}.txt", f"sample_perf_{year}.txt"]
        member_names = [item["name"] for item in members]
        archives.append(
            {
                "year": year,
                "relative_path": f"data/raw/freddie_mac/sample/{path.name}",
                "archive_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "zip_comment": comment,
                "members": members,
                "expected_member_names": expected_members,
                "member_names_match_expected": member_names == expected_members,
                "access_class": (
                    "development_records_permitted_after_boundary_checks"
                    if year <= DEVELOPMENT_ARCHIVE_MAX_YEAR
                    else "reserved_metadata_only"
                ),
            }
        )
    orig_sizes = [
        next(m["file_size"] for m in item["members"] if m["name"].startswith("sample_orig_"))
        for item in archives
        if item["members"]
    ]
    typical_orig = sorted(orig_sizes)[len(orig_sizes) // 2] if orig_sizes else 0
    partial_vintages = []
    for item in archives:
        orig_member = next(
            (m for m in item["members"] if m["name"].startswith("sample_orig_")),
            None,
        )
        if orig_member and typical_orig and orig_member["file_size"] < 0.75 * typical_orig:
            partial_vintages.append(
                {
                    "year": item["year"],
                    "basis": "origination_expanded_size_below_typical_full_year",
                    "origination_expanded_bytes": orig_member["file_size"],
                    "typical_origination_expanded_bytes": typical_orig,
                }
            )
    return {
        "sample_dir": "data/raw/freddie_mac/sample",
        "archives": archives,
        "missing_years": missing,
        "duplicate_or_unexpected_names": unexpected,
        "extra_years": extra,
        "partial_vintages_from_archive_size": partial_vintages,
        "reserved_years_metadata_only": [
            year for year in sorted(found) if year >= RESERVED_ARCHIVE_MIN_YEAR
        ],
    }


def _layout_fields(path: Path) -> dict[str, list[dict[str, Any]]]:
    workbook = load_workbook(path, data_only=True)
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
                    "type": "" if len(row) < 3 or row[2] is None else str(row[2]).strip(),
                    "max_length": "" if len(row) < 4 or row[3] is None else str(row[3]).strip(),
                }
            )
        result[sheet_name] = rows
    return result


def _header_fields(zip_path: Path) -> dict[str, list[str]]:
    headers: dict[str, list[str]] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            text = zf.read(info.filename).decode("utf-8").strip()
            headers[Path(info.filename).name] = text.split("|") if text else []
    return headers


def _pdf_text(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def compare_schema_documents(reference_dir: Path) -> dict[str, Any]:
    layout_path = reference_dir / "file_layout_july_2026.xlsx"
    header_path = reference_dir / "file_headers_july_2026.zip"
    layout = _layout_fields(layout_path)
    headers = _header_fields(header_path)
    orig_layout = layout.get("Origination Data File", [])
    perf_layout = layout.get("Monthly Performance Data File", [])
    orig_header = headers.get("origination_data_file_header.txt", [])
    perf_header = headers.get("performance_data_file_header.txt", [])

    def positional(layout_rows: list[dict[str, Any]], header: list[str]) -> list[dict[str, Any]]:
        rows = []
        n = max(len(layout_rows), len(header))
        for idx in range(n):
            layout_name = layout_rows[idx]["name"] if idx < len(layout_rows) else None
            header_name = header[idx] if idx < len(header) else None
            match = (
                layout_name is not None
                and header_name is not None
                and normalize_header_token(layout_name) == normalize_header_token(header_name)
            )
            rows.append(
                {
                    "position": idx + 1,
                    "layout_name": layout_name,
                    "header_name": header_name,
                    "normalized_match": match,
                }
            )
        return rows

    orig_cmp = positional(orig_layout, orig_header)
    perf_cmp = positional(perf_layout, perf_header)
    return {
        "layout_origination_count": len(orig_layout),
        "layout_performance_count": len(perf_layout),
        "header_origination_count": len(orig_header),
        "header_performance_count": len(perf_header),
        "expected_origination_count": ORIGINATION_FIELD_COUNT,
        "expected_performance_count": PERFORMANCE_FIELD_COUNT,
        "origination_positional": orig_cmp,
        "performance_positional": perf_cmp,
        "origination_names_compatible": all(item["normalized_match"] for item in orig_cmp)
        and len(orig_cmp) == ORIGINATION_FIELD_COUNT,
        "performance_names_compatible": all(item["normalized_match"] for item in perf_cmp)
        and len(perf_cmp) == PERFORMANCE_FIELD_COUNT,
        "internal_field_keys": {
            "origination": list(ORIGINATION_FIELDS),
            "performance": list(PERFORMANCE_FIELDS),
        },
    }


def extract_release_evidence(reference_dir: Path) -> dict[str, Any]:
    guide_text = _pdf_text(reference_dir / "user_guide.pdf")
    notes_text = _pdf_text(reference_dir / "release_notes.pdf")
    guide_release = re.search(r"Release\s+(\d+)\s+([A-Za-z]+ 20\d{2})", guide_text)
    notes_release = re.search(r"Release\s+(\d+)\s+([A-Za-z]+ 20\d{2})", notes_text)
    full_volume_cutoffs = []
    for match in re.finditer(
        r"\b(4[0-8]|[1-3]?\d)\s+(\d{1,2}/\d{1,2}/20\d{2})\s+(\d{2}/\d{2}/20\d{2})\s+(\d{2}/\d{2}/20\d{2})",
        notes_text,
    ):
        full_volume_cutoffs.append(
            {
                "release": int(match.group(1)),
                "release_date": match.group(2),
                "origination_cutoff": match.group(3),
                "performance_cutoff": match.group(4),
            }
        )
    return {
        "user_guide_release_label": None
        if not guide_release
        else {"release": int(guide_release.group(1)), "label": guide_release.group(2)},
        "release_notes_release_label": None
        if not notes_release
        else {"release": int(notes_release.group(1)), "label": notes_release.group(2)},
        "user_guide_mentions_sample_naming": "sample_YYYY.zip" in guide_text
        or "sample_YYYY" in guide_text,
        "user_guide_sample_size_statement": (
            "simple random sample of 50,000 loans selected from each full vintage year"
            in guide_text
        ),
        "notes_release_48_change_summary_present": "Release 48" in notes_text,
        "notes_release_47_schema_change_present": "VantageScore" in notes_text
        or "VantageScore4" in notes_text,
        "full_volume_cutoff_rows_parsed": full_volume_cutoffs[:5],
        "full_volume_cutoffs_are_not_local_sample_coverage": True,
        "guide_states_terms_apply": "Terms and Conditions" in guide_text,
        "local_terms_document_present": False,
    }


def inventory_reference(reference_dir: Path) -> dict[str, Any]:
    files = []
    missing = []
    for name in EXPECTED_REFERENCE:
        path = reference_dir / name
        if not path.exists():
            missing.append(name)
            continue
        item: dict[str, Any] = {
            "name": name,
            "relative_path": f"data/raw/freddie_mac/reference/{name}",
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path, "r") as zf:
                item["members"] = _zip_members_metadata(zf)
        files.append(item)
    return {"files": files, "missing": missing}


def structural_field_counts(
    sample_dir: Path,
    gate: ArchiveGate,
    years: list[int],
) -> dict[str, Any]:
    """Count fields on permitted development archives. Never returns row text."""
    summaries = []
    compatible = True
    for year in years:
        path = sample_dir / f"sample_{year}.zip"
        year_summary: dict[str, Any] = {"year": year}
        for role, expected in (
            ("orig", ORIGINATION_FIELD_COUNT),
            ("perf", PERFORMANCE_FIELD_COUNT),
        ):
            member = f"sample_{role}_{year}.txt"
            hist: dict[str, int] = {}
            rows = 0
            with gate.open_member(path, member) as handle:
                for raw in handle:
                    rows += 1
                    line = raw[:-1] if raw.endswith(b"\n") else raw
                    if line.endswith(b"\r"):
                        line = line[:-1]
                    count = 0 if line == b"" else line.count(b"|") + 1
                    key = str(count)
                    hist[key] = hist.get(key, 0) + 1
            unexpected = {k: v for k, v in hist.items() if k != str(expected)}
            if unexpected:
                compatible = False
            year_summary[role] = {
                "rows": rows,
                "expected_fields": expected,
                "field_count_histogram": hist,
                "compatible": not unexpected,
            }
        summaries.append(year_summary)
    return {"compatible": compatible, "vintages": summaries}


def build_manifest(root: Path, gate: ArchiveGate) -> dict[str, Any]:
    sample_dir = root / "data/raw/freddie_mac/sample"
    reference_dir = root / "data/raw/freddie_mac/reference"
    samples = inventory_samples(sample_dir, gate)
    reference = inventory_reference(reference_dir)
    schema = None
    release = None
    if not reference["missing"]:
        schema = compare_schema_documents(reference_dir)
        release = extract_release_evidence(reference_dir)
    return {
        "manifest_version": MANIFEST_VERSION,
        "samples": samples,
        "reference": reference,
        "schema_document_comparison": schema,
        "release_evidence": release,
        "usage_restrictions": {
            "source": (
                "Local user guide states that use is subject to Dataset Terms and Conditions. "
                "The terms PDF is not among the local reference files. Public Freddie Mac terms "
                "effective November 2025 were consulted for publication limits."
            ),
            "internal_research_use": True,
            "no_reidentification": True,
            "no_redistribution_of_raw_or_reconstructable_derivatives": True,
            "public_research_results_allowed_if_noncommercial_and_not_reconstructable": True,
            "raw_files_keys_and_row_level_derivatives_remain_local": True,
        },
        "uncertainties": [
            "Local sample archives do not embed a release number.",
            "July 2026 layout and header filenames differ in date from the October 2026 Release 48 guide and notes.",
            "Full-volume cutoff dates in the release notes are not evidence of local sample performance coverage.",
            "Reserved 2019-2026 archives were inventoried from ZIP metadata only.",
        ],
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
