"""Invented M5.2 archives and permits. No real locators."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from openpyxl import Workbook

from credit_risk.held_out_evaluation.m51_calendar import month_range
from credit_risk.held_out_evaluation.m52_contract import (
    AUTHORIZED_DESTINATION,
    AUTHORIZED_RUN_ID,
    DOCUMENTED_GUIDE,
    DOCUMENTED_HEADERS,
    DOCUMENTED_LAYOUT,
    DOCUMENTED_MANIFEST,
    DOCUMENTED_NOTES,
    DOCUMENTED_SAMPLE_LOCATOR,
    LOOKBACK_START_YEAR,
    LAST_ORIGINATION_YEAR,
    ORIGINATION_PROJECTION,
    required_sources,
)
from credit_risk.held_out_evaluation.m52_guard import StructuralPermit, expected_permit
from credit_risk.held_out_evaluation.m52_io import sha256_file
from credit_risk.held_out_evaluation.m52_run import DEFAULT_PROJECTION
from credit_risk.core.schema import ORIGINATION_FIELDS, PERFORMANCE_FIELDS
from credit_risk.core.synthetic import write_sample_zip


AUTH = "m52-synthetic-auth-1"


def _blank_orig() -> list[str]:
    return [""] * len(ORIGINATION_FIELDS)


def _blank_perf() -> list[str]:
    return [""] * len(PERFORMANCE_FIELDS)


def orig_row(
    loan_id: str,
    *,
    first_payment: str = "201502",
    borrowers: str = "01",
    vintage_year: int | None = None,
) -> list[str]:
    row = _blank_orig()
    values = {
        "classic_fico": "0700",
        "first_payment_date": first_payment,
        "maturity_date": "204501",
        "occupancy_status": "P",
        "original_dti": "35",
        "original_upb": "200000",
        "original_ltv": "80",
        "original_interest_rate": "4.500",
        "loan_identifier": loan_id,
        "loan_purpose": "P",
        "original_loan_term": "360",
        "number_of_borrowers": borrowers,
    }
    for name, value in values.items():
        row[ORIGINATION_FIELDS.index(name)] = value
    _ = vintage_year
    _ = ORIGINATION_PROJECTION
    return row


def perf_row(
    loan_id: str,
    period: str,
    *,
    upb: str = "199000.00",
    status: str = "00",
    age: str = "001",
    modification: str = "",
    zb: str = "",
    zb_date: str = "",
    loss: str = "",
) -> list[str]:
    row = _blank_perf()
    values = {
        "loan_identifier": loan_id,
        "period": period,
        "current_actual_upb": upb,
        "current_loan_delinquency_status": status,
        "loan_age": age,
        "remaining_months_to_legal_maturity": "359",
        "modification_flag": modification,
        "zero_balance_code": zb,
        "zero_balance_effective_date": zb_date,
        "actual_loss": loss,
    }
    for name, value in values.items():
        row[PERFORMANCE_FIELDS.index(name)] = value
    return row


def yyyymm(month: str) -> str:
    return month.replace("-", "")


def write_docs(root: Path, *, documented: bool = True) -> tuple[Path, Path]:
    guide = root / "guide.md"
    notes = root / "release_notes.md"
    if documented:
        guide.write_text(
            "Invented guide. October 2025 reporting notes included. Sample vintages 1999 through 2023.\n",
            encoding="utf-8",
        )
        notes.write_text("Invented release notes. October 2025 fields reviewed.\n", encoding="utf-8")
    else:
        guide.write_text("Invented guide without the change note.\n", encoding="utf-8")
        notes.write_text("Invented notes without the change note.\n", encoding="utf-8")
    return guide, notes


def coverage_rows(loan_id: str = "F09Q10000999", *, last_month: str = "2025-12") -> list[list[str]]:
    rows = []
    for month in month_range("2010-10", last_month):
        rows.append(perf_row(loan_id, yyyymm(month), upb="100000.00", age="012"))
    return rows


def write_invented_archives(
    root: Path,
    *,
    extra_perf: dict[int, list[list[str]]] | None = None,
    extra_orig: dict[int, list[list[str]]] | None = None,
    last_coverage_month: str = "2025-12",
    omit_year: int | None = None,
    extra_member_year: int | None = None,
    truncate_year: int | None = None,
) -> None:
    extra_perf = extra_perf or {}
    extra_orig = extra_orig or {}
    coverage_id = "F09Q10000999"
    for year in range(LOOKBACK_START_YEAR, LAST_ORIGINATION_YEAR + 1):
        if omit_year == year:
            continue
        orig_rows: list[list[str]] = []
        perf_rows: list[list[str]] = []
        if year == 2009:
            orig_rows.append(orig_row(coverage_id, first_payment="200902", vintage_year=2009))
            perf_rows.extend(coverage_rows(coverage_id, last_month=last_coverage_month))
        orig_rows.extend(extra_orig.get(year, []))
        perf_rows.extend(extra_perf.get(year, []))
        path = root / f"sample_{year}.zip"
        if truncate_year == year:
            path.write_bytes(b"not-a-zip")
            continue
        write_sample_zip(path, year, orig_rows, perf_rows)
        if extra_member_year == year:
            with zipfile.ZipFile(path, "a") as archive:
                archive.writestr("unexpected.txt", "nope\n")


def pin_archives(source: Path) -> dict[str, str]:
    pins: dict[str, str] = {}
    for name in required_sources():
        path = source / name
        if path.is_file():
            pins[name] = sha256_file(path)
    return pins


def make_permit(dest_path: Path, source_root: Path | None = None, **overrides) -> StructuralPermit:
    pins = pin_archives(source_root) if source_root is not None else {}
    permit = expected_permit(
        authorization_identity=AUTH,
        destination=str(dest_path),
        field_projection=DEFAULT_PROJECTION,
        archive_pins=pins,
    )
    if not overrides:
        return permit
    payload = permit.__dict__.copy()
    payload.update(overrides)
    return StructuralPermit(**payload)


def source_names() -> tuple[str, ...]:
    return required_sources()


def write_text_pdf(path: Path, text: str) -> None:
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1", "replace")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{index} 0 obj\n".encode("ascii"))
        out.extend(obj)
        out.extend(b"\nendobj\n")
    xref = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        out.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(bytes(out))


def write_layout_and_headers(layout_path: Path, headers_path: Path) -> None:
    workbook = Workbook()
    orig = workbook.active
    orig.title = "Origination Data File"
    orig.append(["POSITION", "FIELD NAME"])
    for index, name in enumerate(ORIGINATION_FIELDS, start=1):
        orig.append([index, name])
    perf = workbook.create_sheet("Monthly Performance Data File")
    perf.append(["POSITION", "FIELD NAME"])
    for index, name in enumerate(PERFORMANCE_FIELDS, start=1):
        perf.append([index, name])
    layout_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(layout_path)
    with zipfile.ZipFile(headers_path, "w") as archive:
        archive.writestr("origination_data_file_header.txt", "|".join(ORIGINATION_FIELDS))
        archive.writestr("performance_data_file_header.txt", "|".join(PERFORMANCE_FIELDS))


def write_authorized_tree(root: Path, **archive_kwargs) -> dict[str, Path]:
    sample = root / DOCUMENTED_SAMPLE_LOCATOR
    sample.mkdir(parents=True, exist_ok=True)
    write_invented_archives(sample, **archive_kwargs)
    reference = root / "data/raw/freddie_mac/reference"
    reference.mkdir(parents=True, exist_ok=True)
    guide = root / DOCUMENTED_GUIDE
    notes = root / DOCUMENTED_NOTES
    write_text_pdf(
        guide,
        "Invented user guide Release 1 January 2020. October 2025 reporting change. "
        "December 2025 remains comparable. Vintage year sample_YYYY annual origination 1999.",
    )
    write_text_pdf(
        notes,
        "Invented release notes. October 2025 Zero Balance Code and Current Loan Delinquency Status. "
        "November 2025 and December 2025 continue the change.",
    )
    layout = root / DOCUMENTED_LAYOUT
    headers = root / DOCUMENTED_HEADERS
    write_layout_and_headers(layout, headers)
    archives = []
    for name, digest in pin_archives(sample).items():
        year = int(name[7:11])
        archives.append(
            {
                "year": year,
                "relative_path": f"embedded/should/not/be/followed/{name}",
                "sha256": digest,
            }
        )
    manifest = root / DOCUMENTED_MANIFEST
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"samples": {"archives": archives}}, indent=2) + "\n", encoding="utf-8")
    protocol_src = Path("internal/milestones/m5_final_evaluation_plan.md")
    protocol_dst = root / "internal/milestones/m5_final_evaluation_plan.md"
    protocol_dst.parent.mkdir(parents=True, exist_ok=True)
    protocol_dst.write_bytes(protocol_src.read_bytes())
    dest = root / AUTHORIZED_DESTINATION
    return {
        "sample": sample,
        "guide": guide,
        "notes": notes,
        "layout": layout,
        "headers": headers,
        "manifest": manifest,
        "destination": dest,
    }


def make_live_permit(root: Path, **overrides) -> StructuralPermit:
    dest = root / AUTHORIZED_DESTINATION
    permit = expected_permit(
        authorization_identity=AUTHORIZED_RUN_ID,
        destination=str(dest),
        field_projection=DEFAULT_PROJECTION,
        live=True,
        archive_pins={},
    )
    if not overrides:
        return permit
    payload = permit.__dict__.copy()
    payload.update(overrides)
    return StructuralPermit(**payload)
