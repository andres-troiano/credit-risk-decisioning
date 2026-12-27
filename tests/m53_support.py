"""Invented M5.3 archives, manifests and permits. No real locators."""

from __future__ import annotations

import json
from pathlib import Path

from credit_risk.held_out_evaluation.m51_calendar import add_months, month_range
from credit_risk.held_out_evaluation.m52_io import sha256_file
from credit_risk.held_out_evaluation.m53_contract import AMENDMENT_SHA256, required_sources
from credit_risk.held_out_evaluation.m53_guard import expected_permit
from credit_risk.core.schema import ORIGINATION_FIELDS, PERFORMANCE_FIELDS
from credit_risk.core.synthetic import write_sample_zip


AUTH = "m53-synthetic-auth-1"
LOANS_PER_MONTH = 24
REPO_ROOT = Path(__file__).resolve().parents[1]


def _blank_orig() -> list[str]:
    return [""] * len(ORIGINATION_FIELDS)


def _blank_perf() -> list[str]:
    return [""] * len(PERFORMANCE_FIELDS)


def loan_id(year: int, month: int, serial: int) -> str:
    quarter = (month - 1) // 3 + 1
    return f"F{year % 100:02d}Q{quarter}{serial:07d}"


def orig_row(loan_identifier: str, *, year: int, month: int, index: int) -> list[str]:
    row = _blank_orig()
    fico = 640 + (index * 7 + month * 3) % 180
    dti = "" if index % 9 == 0 else str(20 + (index % 25))
    values = {
        "classic_fico": f"{fico:04d}",
        "first_payment_date": f"{year:04d}{month:02d}",
        "maturity_date": f"{year + 30:04d}{month:02d}",
        "occupancy_status": "P",
        "original_dti": dti,
        "original_upb": str(150000 + index * 1000),
        "original_ltv": str(70 + (index % 20)),
        "original_interest_rate": f"{3.5 + (index % 10) * 0.125:.3f}",
        "loan_identifier": loan_identifier,
        "loan_purpose": "P" if index % 2 == 0 else "C",
        "original_loan_term": "360",
        "number_of_borrowers": "01" if index % 3 else "02",
    }
    for name, value in values.items():
        row[ORIGINATION_FIELDS.index(name)] = value
    return row


def perf_row(
    loan_identifier: str,
    period: str,
    *,
    upb: str,
    status: str = "00",
    age: str = "001",
    zb: str = "",
    zb_date: str = "",
    loss: str = "",
) -> list[str]:
    row = _blank_perf()
    values = {
        "loan_identifier": loan_identifier,
        "period": period,
        "current_actual_upb": upb,
        "current_loan_delinquency_status": status,
        "loan_age": age,
        "remaining_months_to_legal_maturity": "359",
        "zero_balance_code": zb,
        "zero_balance_effective_date": zb_date,
        "actual_loss": loss,
    }
    for name, value in values.items():
        row[PERFORMANCE_FIELDS.index(name)] = value
    return row


def yyyymm(month: str) -> str:
    return month.replace("-", "")


def write_synthetic_tree(
    root: Path,
    *,
    loans_per_month: int = LOANS_PER_MONTH,
    unsorted_year: int | None = 2014,
    perturb_future: bool = False,
    perturb_later_fitting: bool = False,
) -> dict[str, Path]:
    sample = root
    sample.mkdir(parents=True, exist_ok=True)
    by_year_orig: dict[int, list[list[str]]] = {year: [] for year in range(1999, 2024)}
    by_year_perf: dict[int, list[list[str]]] = {year: [] for year in range(1999, 2024)}

    lookback_id = "F05Q10000001"
    by_year_orig[2005].append(orig_row(lookback_id, year=2005, month=1, index=1))
    by_year_perf[2005].append(
        perf_row(lookback_id, "200501", upb="120000.00", status="00", age="001")
    )

    serial = 10
    for month in month_range("2010-10", "2023-12"):
        year = int(month[:4])
        mon = int(month[5:7])
        for index in range(loans_per_month):
            serial += 1
            ident = loan_id(year, mon, serial)
            upb = f"{180000 + index * 250:.2f}"
            by_year_orig[year].append(orig_row(ident, year=year, month=mon, index=index + 1))
            entry = perf_row(ident, yyyymm(month), upb=upb, status="00", age="001")
            follow = []
            if month <= "2020-09":
                for offset in range(1, 25):
                    observed = add_months(month, offset)
                    status = "00"
                    zb = ""
                    zb_date = ""
                    event_mod = 7 if year < 2018 else 4
                    event = index % event_mod == 0
                    if perturb_later_fitting and year >= 2019:
                        event = not event
                    if event and offset == 6:
                        status = "03"
                    if index % 11 == 0 and offset == 12:
                        continue
                    follow.append(
                        perf_row(
                            ident,
                            yyyymm(observed),
                            upb=upb,
                            status=status,
                            age=f"{offset:03d}",
                            zb=zb,
                            zb_date=zb_date,
                            loss="111.11" if perturb_future else ("999999.99" if status == "03" else ""),
                        )
                    )
                follow.append(
                    perf_row(
                        ident,
                        yyyymm(add_months(month, 25)),
                        upb=upb,
                        status="05" if perturb_future else "00",
                        age="025",
                        loss="222.22" if perturb_future else "",
                    )
                )
            elif perturb_future:
                follow.append(
                    perf_row(
                        ident,
                        yyyymm(add_months(month, 1)),
                        upb=upb,
                        status="07",
                        age="002",
                        loss="333.33",
                    )
                )
            rows = follow + [entry] if unsorted_year == year else [entry] + follow
            by_year_perf[year].extend(rows)

    for year in range(1999, 2024):
        write_sample_zip(
            sample / f"sample_{year}.zip",
            year,
            by_year_orig[year],
            by_year_perf[year],
        )

    archives = []
    pins = {}
    for name in required_sources():
        digest = sha256_file(sample / name)
        pins[name] = digest
        archives.append({"year": int(name[7:11]), "sha256": digest, "relative_path": f"ignored/{name}"})
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"samples": {"archives": archives}}, indent=2) + "\n", encoding="utf-8")
    return {"sample": sample, "manifest": manifest, "pins": pins}


def make_permit(destination: Path, *, live: bool = False, identity: str = AUTH):
    return expected_permit(
        authorization_identity=identity,
        destination=str(destination),
        amendment_sha256=AMENDMENT_SHA256,
        live=live,
    )
