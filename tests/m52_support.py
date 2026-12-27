"""Invented M5.2 archives and permits. No real locators."""

from __future__ import annotations

import zipfile
from pathlib import Path

from credit_risk.m51_calendar import month_range
from credit_risk.m52_contract import (
    LOOKBACK_START_YEAR,
    LAST_ORIGINATION_YEAR,
    ORIGINATION_PROJECTION,
    required_sources,
)
from credit_risk.m52_guard import StructuralPermit, expected_permit
from credit_risk.m52_run import DEFAULT_PROJECTION
from credit_risk.schema import ORIGINATION_FIELDS, PERFORMANCE_FIELDS
from credit_risk.synthetic import write_sample_zip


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
        guide.write_text("Invented guide. October 2025 reporting notes included.\n", encoding="utf-8")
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
        orig_rows = [orig_row(coverage_id, first_payment="200902", vintage_year=2009)]
        perf_rows: list[list[str]] = []
        if year == 2009:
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


def make_permit(dest_path: Path, **overrides) -> StructuralPermit:
    permit = expected_permit(
        authorization_identity=AUTH,
        destination=str(dest_path),
        field_projection=DEFAULT_PROJECTION,
    )
    if not overrides:
        return permit
    payload = permit.__dict__.copy()
    payload.update(overrides)
    return StructuralPermit(**payload)


def source_names() -> tuple[str, ...]:
    return required_sources()
