"""Rebuild canonical eligible keys and M1 predictors from M5.2 rules."""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from credit_risk.analytical_dataset.m1_features import build_feature_values
from credit_risk.held_out_evaluation.m51_calendar import month_range
from credit_risk.held_out_evaluation.m52_entries import _population_row, build_structural_index, exact_upb_from_text
from credit_risk.held_out_evaluation.m52_reader import KeyLookback
from credit_risk.held_out_evaluation.m53_contract import (
    INDEX_VERSION,
    M52_FINGERPRINT,
    PREDICTOR_FIELDS,
    RECONCILIATION_TARGETS,
    IntegrityFailure,
    ScientificStop,
    digest_payload,
)
from credit_risk.analytical_dataset.m13_contract import PREDICTOR_FIELDS as M1_PREDICTOR_FIELDS


RUN_IN_MONTHS = frozenset(month_range("2019-01", "2020-12"))
RESERVED_MONTHS = frozenset(month_range("2021-01", "2023-12"))
FIRST33_MONTHS = frozenset(month_range("2021-01", "2023-09"))
QUARTER_MONTHS = frozenset(month_range("2023-10", "2023-12"))
SCORING_MONTHS = frozenset(month_range("2019-01", "2023-12"))
FITTING_MONTHS = frozenset(month_range("2010-10", "2020-09"))


@dataclass(frozen=True)
class EligibleLoan:
    loan_identifier: str
    decision_month: str
    entry_upb: str
    uses: str
    predictors: dict[str, str]
    entry_age: str
    dti_missing: bool
    source_vintage: str


def _predictor_token(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def build_eligible_population(keys: dict[str, KeyLookback]) -> dict[str, Any]:
    index = build_structural_index(keys)
    fingerprint = digest_payload(
        {
            "n_eligible": index["n_eligible"],
            "monthly": index["monthly"],
            "borrower_regimes": index["borrower_regimes"],
        }
    )
    loans: list[EligibleLoan] = []
    by_key: dict[str, EligibleLoan] = {}
    for row in index["eligible"]:
        key = row["loan_identifier"]
        state = keys[key]
        population = _population_row(key, state)
        features = build_feature_values(population, population.get("source_vintage", ""), key)
        predictors = {name: _predictor_token(features.get(name)) for name in PREDICTOR_FIELDS}
        if tuple(predictors) != PREDICTOR_FIELDS or PREDICTOR_FIELDS != M1_PREDICTOR_FIELDS:
            raise IntegrityFailure("predictor schema is not the authoritative M1 schema")
        loan = EligibleLoan(
            loan_identifier=key,
            decision_month=row["decision_month"],
            entry_upb=exact_upb_from_text(row["entry_upb"]),
            uses=row["uses"],
            predictors=predictors,
            entry_age=predictors["entry_age"],
            dti_missing=predictors["original_dti"] == "",
            source_vintage=population.get("source_vintage", ""),
        )
        loans.append(loan)
        if key in by_key:
            raise IntegrityFailure("eligible key is duplicated")
        by_key[key] = loan
    monthly_keys: dict[str, list[str]] = {}
    for loan in loans:
        monthly_keys.setdefault(loan.decision_month, []).append(loan.loan_identifier)
    for month in monthly_keys:
        monthly_keys[month] = sorted(monthly_keys[month])
    return {
        "index": index,
        "fingerprint": fingerprint,
        "loans": loans,
        "by_key": by_key,
        "monthly_keys": monthly_keys,
    }


def role_totals(loans: list[EligibleLoan]) -> dict[str, dict[str, str | int]]:
    def _sum(rows: list[EligibleLoan]) -> dict[str, str | int]:
        total = sum((Decimal(item.entry_upb) for item in rows), Decimal("0"))
        return {"n": len(rows), "upb": format(total, "f")}

    fitting = [row for row in loans if "fitting_history" in row.uses]
    scoring = [row for row in loans if row.decision_month in SCORING_MONTHS]
    run_in = [row for row in loans if row.decision_month in RUN_IN_MONTHS]
    reserved = [row for row in loans if row.decision_month in RESERVED_MONTHS]
    first33 = [row for row in loans if row.decision_month in FIRST33_MONTHS]
    quarter = [row for row in loans if row.decision_month in QUARTER_MONTHS]
    overlap = [row for row in loans if "fitting_history" in row.uses and "scoring_eligibility" in row.uses]
    return {
        "eligible_union": _sum(loans),
        "fitting_history": _sum(fitting),
        "scoring": _sum(scoring),
        "run_in": _sum(run_in),
        "reserved": _sum(reserved),
        "first_33": _sum(first33),
        "final_quarter": _sum(quarter),
        "overlap": {"n": len(overlap)},
    }


def reconcile_live_targets(totals: dict[str, dict[str, str | int]], fingerprint: str) -> None:
    if fingerprint != M52_FINGERPRINT:
        raise IntegrityFailure("eligible fingerprint does not match the M5.2 pin")
    for name, expected in RECONCILIATION_TARGETS.items():
        observed = totals[name]
        if int(observed["n"]) != int(expected["n"]):
            raise IntegrityFailure("eligible count does not match the reconciliation target")
        if "upb" in expected and str(observed.get("upb")) != expected["upb"]:
            raise IntegrityFailure("eligible UPB does not match the reconciliation target")


def write_private_inventory(path: Path, loans: list[EligibleLoan]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest_rows = []
    with path.open("w", encoding="utf-8") as handle:
        for loan in sorted(loans, key=lambda item: (item.decision_month, item.loan_identifier)):
            payload = {
                "loan_identifier": loan.loan_identifier,
                "decision_month": loan.decision_month,
                "entry_upb": loan.entry_upb,
                "uses": loan.uses,
                "entry_age": loan.entry_age,
                "dti_missing": loan.dti_missing,
                "predictors": loan.predictors,
            }
            handle.write(json.dumps(payload, sort_keys=True) + "\n")
            digest_rows.append(
                {
                    "k": loan.loan_identifier,
                    "m": loan.decision_month,
                    "u": loan.entry_upb,
                }
            )
    return digest_payload(digest_rows)


def load_m52_identifier_free_index(path: Path) -> dict[str, dict[str, str | int]]:
    monthly: dict[str, dict[str, Any]] = {}
    n = 0
    total = Decimal("0")
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if "loan_identifier" in row:
                raise IntegrityFailure("M5.2 eligible index is not identifier-free")
            month = str(row["decision_month"])
            upb = Decimal(str(row["entry_upb"]))
            block = monthly.setdefault(month, {"n": 0, "upb": Decimal("0")})
            block["n"] += 1
            block["upb"] += upb
            n += 1
            total += upb
    return {
        "n": n,
        "upb": format(total, "f"),
        "monthly": {
            month: {"n": block["n"], "upb": format(block["upb"], "f")}
            for month, block in sorted(monthly.items())
        },
    }


def reconcile_identifier_free_index(
    rebuilt: dict[str, Any],
    identifier_free: dict[str, Any],
) -> None:
    if int(identifier_free["n"]) != int(rebuilt["index"]["n_eligible"]):
        raise IntegrityFailure("identifier-free index count does not match reconstruction")
    monthly = rebuilt["index"]["monthly"]
    for month, block in identifier_free["monthly"].items():
        expected = monthly.get(month)
        if expected is None:
            raise IntegrityFailure("identifier-free month is missing from reconstruction")
        if int(block["n"]) != int(expected["eligible_n"]):
            raise IntegrityFailure("identifier-free monthly count does not match reconstruction")
        if str(block["upb"]) != str(expected["eligible_upb"]):
            raise IntegrityFailure("identifier-free monthly UPB does not match reconstruction")


_ = INDEX_VERSION
_ = FITTING_MONTHS
_ = ScientificStop
