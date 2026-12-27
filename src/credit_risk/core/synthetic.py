"""Synthetic Freddie-like archives for boundary tests."""

from __future__ import annotations

import zipfile
from pathlib import Path

from credit_risk.core.schema import ORIGINATION_FIELD_COUNT, PERFORMANCE_FIELD_COUNT


def origination_fields(**overrides: str) -> list[str]:
    fields = [""] * ORIGINATION_FIELD_COUNT
    defaults = {
        0: "0700",
        1: "201502",
        7: "P",
        9: "",
        10: "200000",
        11: "080",
        12: "4.500",
        18: "021",
        19: "SYN000000001",
        20: "P",
        21: "360",
        22: "02",
    }
    for idx, value in defaults.items():
        fields[idx] = value
    mapping = {
        "classic_fico": 0,
        "first_payment_date": 1,
        "maturity_date": 3,
        "original_dti": 9,
        "original_ltv": 11,
        "postal_code": 18,
        "loan_identifier": 19,
        "vantagescore_4_0": 30,
    }
    for name, value in overrides.items():
        fields[mapping[name]] = value
    return fields


def performance_fields(**overrides: str) -> list[str]:
    fields = [""] * PERFORMANCE_FIELD_COUNT
    defaults = {
        0: "SYN000000001",
        1: "201501",
        2: "199000.00",
        3: "00",
        4: "001",
        5: "359",
        7: "",
        8: "",
        9: "",
    }
    for idx, value in defaults.items():
        fields[idx] = value
    mapping = {
        "loan_identifier": 0,
        "period": 1,
        "current_actual_upb": 2,
        "current_loan_delinquency_status": 3,
        "loan_age": 4,
        "zero_balance_code": 8,
        "zero_balance_effective_date": 9,
        "defect_settlement_date": 6,
        "modification_flag": 7,
    }
    for name, value in overrides.items():
        fields[mapping[name]] = value
    return fields


def write_sample_zip(
    path: Path,
    year: int,
    orig_rows: list[list[str]],
    perf_rows: list[list[str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        orig_text = "".join("|".join(row) + "\n" for row in orig_rows)
        perf_text = "".join("|".join(row) + "\n" for row in perf_rows)
        zf.writestr(f"sample_orig_{year}.txt", orig_text)
        zf.writestr(f"sample_perf_{year}.txt", perf_text)
