"""Invented M5.4 fixtures. No real locators."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from credit_risk.held_out_evaluation.m51_calendar import RESERVED_MONTHS, SCORING_MONTHS
from credit_risk.held_out_evaluation.m52_contract import REQUIRED_SAMPLE_YEARS, archive_name
from credit_risk.held_out_evaluation.m53_seal import build_partition, finalize_inventory, publish_partition, SealStore
from credit_risk.held_out_evaluation.m54_contract import PRIMARY_ALIASES, digest_payload
from credit_risk.held_out_evaluation.m54_io import sha256_path
from credit_risk.core.schema import ORIGINATION_FIELDS, PERFORMANCE_FIELDS
from credit_risk.core.synthetic import write_sample_zip
from m51_support import followup_rows


AUTH = "M54-SYNTHETIC-01"


def loan_id(serial: int) -> str:
    return f"SYN-M54-{serial:04d}"


def build_month_partition(
    *,
    month: str,
    recipe: str,
    n: int = 5,
    serial_start: int = 1,
) -> dict:
    keys = [loan_id(serial_start + i) for i in range(n)]
    scores = {"F": [], "C": [], "R": []}
    exposure = []
    for i, key in enumerate(keys):
        # Spread probabilities around the limit so H6 has near and far sides.
        p_f = 0.006 + 0.0012 * i
        p_c = p_f
        p_r = 0.012 if i % 2 == 0 else 0.004
        margin_f = -5.0 + 0.1 * i
        margin_c = margin_f
        margin_r = -4.4 if i % 2 == 0 else -5.6
        if month < "2020-01":
            p_r = p_f
            margin_r = margin_f
        scores["F"].append((margin_f, p_f))
        scores["C"].append((margin_c, p_c))
        scores["R"].append((margin_r, p_r))
        exposure.append(
            {
                "entry_upb": f"{200000 + 1000 * i:.2f}",
                "entry_age": "3" if i < 3 else "12",
                "dti_missing": i == 0,
            }
        )
        _ = key
    partition = build_partition(
        month=month,
        recipe=recipe,
        keys=keys,
        scores=scores,
        exposure=exposure,
        state_digest="synthetic-state",
        update_year=int(month[:4]),
    )
    return partition


def write_seal(root: Path, months: list[str], *, n: int = 5) -> dict[str, str]:
    store = SealStore(root=root)
    serial = 1
    keys_by_month = {}
    for month in months:
        keys_by_month[month] = [loan_id(serial + i) for i in range(n)]
        for recipe in PRIMARY_ALIASES:
            partition = build_month_partition(month=month, recipe=recipe, n=n, serial_start=serial)
            publish_partition(store, partition)
        serial += n
    return keys_by_month


def _blank_orig() -> list[str]:
    return [""] * len(ORIGINATION_FIELDS)


def _blank_perf() -> list[str]:
    return [""] * len(PERFORMANCE_FIELDS)


def write_followup_zip(
    source_root: Path,
    reserved: dict[str, str],
    *,
    year: int = 2021,
    pattern: str = "mixed",
) -> Path:
    orig_rows = []
    perf_rows = []
    for index, (loan, month) in enumerate(sorted(reserved.items(), key=lambda item: (item[1], item[0]))):
        orig = _blank_orig()
        orig[ORIGINATION_FIELDS.index("loan_identifier")] = loan
        orig_rows.append(orig)
        kind = index % 6
        kwargs = {}
        if pattern == "mixed":
            if kind == 0:
                kwargs = {"event_offset": 4, "cure_after_event": True}
            elif kind == 1:
                kwargs = {"payoff_offset": 8}
            elif kind == 2:
                kwargs = {"collision_offset": 6}
            elif kind == 3:
                kwargs = {"gap_offset": 5}
            elif kind == 4:
                kwargs = {"event_offset": 24}
            else:
                kwargs = {}
        rows = followup_rows(loan, month, **kwargs)
        # entry month row is not follow-up; reader filters offsets 1-24
        for row in rows:
            perf = _blank_perf()
            perf[PERFORMANCE_FIELDS.index("loan_identifier")] = loan
            perf[PERFORMANCE_FIELDS.index("period")] = row["period"].replace("-", "")
            perf[PERFORMANCE_FIELDS.index("current_actual_upb")] = row["current_actual_upb"]
            perf[PERFORMANCE_FIELDS.index("current_loan_delinquency_status")] = row["current_loan_delinquency_status"]
            perf[PERFORMANCE_FIELDS.index("zero_balance_code")] = row["zero_balance_code"]
            perf[PERFORMANCE_FIELDS.index("zero_balance_effective_date")] = row["zero_balance_effective_date"]
            perf_rows.append(perf)
        # offset 0 and 25 should be ignored
        extra0 = _blank_perf()
        extra0[PERFORMANCE_FIELDS.index("loan_identifier")] = loan
        extra0[PERFORMANCE_FIELDS.index("period")] = month.replace("-", "")
        extra0[PERFORMANCE_FIELDS.index("current_loan_delinquency_status")] = "03"
        perf_rows.append(extra0)
    source_root.mkdir(parents=True, exist_ok=True)
    path = source_root / f"sample_{year}.zip"
    write_sample_zip(path, year, orig_rows, perf_rows)
    return path


def outcomes_for_keys(keys: list[str], month: str) -> dict[str, dict]:
    out = {}
    for i, key in enumerate(keys):
        if i % 5 == 0:
            state, label, collision = "E", 1, False
        elif i % 5 == 1:
            state, label, collision = "N", 0, False
        elif i % 5 == 2:
            state, label, collision = "U", None, True
        elif i % 5 == 3:
            state, label, collision = "U", None, False
        else:
            state, label, collision = "N", 0, False
        out[key] = {
            "outcome_state": state,
            "binary_label": label,
            "unresolved_collision": collision,
            "decision_month": month,
        }
    return out


def _perf_row(loan: str, period_yyyymm: str, *, status: str = "00", zb: str = "", zb_date: str = "") -> list[str]:
    perf = _blank_perf()
    perf[PERFORMANCE_FIELDS.index("loan_identifier")] = loan
    perf[PERFORMANCE_FIELDS.index("period")] = period_yyyymm
    perf[PERFORMANCE_FIELDS.index("current_actual_upb")] = "100.00"
    perf[PERFORMANCE_FIELDS.index("current_loan_delinquency_status")] = status
    perf[PERFORMANCE_FIELDS.index("zero_balance_code")] = zb
    perf[PERFORMANCE_FIELDS.index("zero_balance_effective_date")] = zb_date
    return perf


def write_invented_complete_snapshot(
    m53_destination: Path,
    m53_retained: Path,
    *,
    n: int = 5,
) -> dict[str, Any]:
    """Invented 60-month seal, eligible inventory and retained pins. No outcomes."""
    store = SealStore(root=m53_destination / "seal")
    serial = 1
    keys_by_month: dict[str, list[str]] = {}
    digest_rows = []
    inventory_lines = []
    for month in SCORING_MONTHS:
        keys = [loan_id(serial + i) for i in range(n)]
        keys_by_month[month] = keys
        for recipe in PRIMARY_ALIASES:
            partition = build_month_partition(month=month, recipe=recipe, n=n, serial_start=serial)
            publish_partition(store, partition)
        for i, key in enumerate(keys):
            upb = f"{200000 + 1000 * i:.2f}"
            digest_rows.append({"k": key, "m": month, "u": upb})
            inventory_lines.append(
                {
                    "loan_identifier": key,
                    "decision_month": month,
                    "entry_upb": upb,
                    "uses": ["scoring"],
                    "entry_age": "3" if i < 3 else "12",
                    "dti_missing": i == 0,
                    "predictors": {},
                }
            )
        serial += n
    inventory = finalize_inventory(
        store,
        {
            "launch": 2019,
            "outcomes_included": False,
            "assessment_dispatches": 0,
        },
    )
    key_path = m53_destination / "eligible_keys.jsonl"
    key_path.parent.mkdir(parents=True, exist_ok=True)
    with key_path.open("w", encoding="utf-8") as handle:
        for row in inventory_lines:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    ledger_bytes = b'{"record_kind":"synthetic_m53_ledger"}\n'
    (m53_destination / "ledger.jsonl").write_bytes(ledger_bytes)
    (m53_destination / "ledger_sealed.jsonl").write_bytes(ledger_bytes)
    ledger_digest = sha256_path(m53_destination / "ledger_sealed.jsonl")
    partition_digests = {key: meta["digest"] for key, meta in store.partitions.items()}
    state_digests = {f"{recipe}|{year}": "synthetic-state" for recipe in PRIMARY_ALIASES for year in range(2019, 2024)}
    m53_retained.mkdir(parents=True, exist_ok=True)
    (m53_retained / "external_pins.json").write_text(
        json.dumps(
            {
                "inventory_digest": inventory["digest"],
                "ledger_sealed_sha256": ledger_digest,
                "partition_digests": partition_digests,
                "state_digests": state_digests,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (m53_retained / "independent_verification.json").write_text(
        json.dumps({"verified": {"verified": True}}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    reserved = {key: month for month, keys in keys_by_month.items() if month in RESERVED_MONTHS for key in keys}
    monthly_reserved = {month: tuple(keys_by_month[month]) for month in RESERVED_MONTHS}
    reserved_n = len(reserved)
    first33_n = sum(len(keys_by_month[month]) for month in RESERVED_MONTHS if month <= "2023-09")
    quarter_n = sum(len(keys_by_month[month]) for month in RESERVED_MONTHS if month >= "2023-10")
    n_partitions = 60 * 3
    n_rows = 60 * n * 3
    return {
        "keys_by_month": keys_by_month,
        "reserved": reserved,
        "monthly_reserved": monthly_reserved,
        "inventory_digest": inventory["digest"],
        "key_inventory_digest": digest_payload(digest_rows),
        "ledger_sha256": ledger_digest,
        "support": {
            "n_scoring_keys": 60 * n,
            "n_reserved_loans": reserved_n,
            "n_first33_loans": first33_n,
            "n_quarter_loans": quarter_n,
            "n_partitions": n_partitions,
            "n_partition_rows": n_rows,
            "n_arm_predictions": n_rows * 3,
            "n_policy_decisions": n_rows * 6,
            "n_reserved_loan_recipe_rows": reserved_n * 3,
            "n_reserved_predictions": reserved_n * 9,
            "n_reserved_decisions": reserved_n * 18,
            "reserved_upb": None,
        },
    }


def write_twenty_five_archives(
    source_root: Path,
    reserved: dict[str, str],
    *,
    manifest_path: Path,
    drop: str | None = None,
    mutate_pin: str | None = None,
) -> dict[str, str]:
    """Write all 25 sample vintages and a complete synthetic manifest."""
    source_root.mkdir(parents=True, exist_ok=True)
    by_year: dict[int, dict[str, str]] = {year: {} for year in REQUIRED_SAMPLE_YEARS}
    for loan, month in reserved.items():
        by_year[int(month[:4])][loan] = month
    archives = []
    observed = {}
    for year in REQUIRED_SAMPLE_YEARS:
        orig_rows = []
        perf_rows = []
        for index, (loan, month) in enumerate(sorted(by_year[year].items(), key=lambda item: (item[1], item[0]))):
            orig = _blank_orig()
            orig[ORIGINATION_FIELDS.index("loan_identifier")] = loan
            orig_rows.append(orig)
            kind = index % 6
            kwargs = {}
            if kind == 0:
                kwargs = {"event_offset": 4, "cure_after_event": True}
            elif kind == 1:
                kwargs = {"payoff_offset": 8}
            elif kind == 2:
                kwargs = {"collision_offset": 6}
            elif kind == 3:
                kwargs = {"gap_offset": 5}
            elif kind == 4:
                kwargs = {"event_offset": 24}
            for row in followup_rows(loan, month, **kwargs):
                perf_rows.append(
                    _perf_row(
                        loan,
                        row["period"].replace("-", ""),
                        status=row["current_loan_delinquency_status"],
                        zb=row["zero_balance_code"],
                        zb_date=row["zero_balance_effective_date"],
                    )
                )
            perf_rows.append(_perf_row(loan, month.replace("-", ""), status="03"))
        path = source_root / archive_name(year)
        write_sample_zip(path, year, orig_rows, perf_rows)
        digest = sha256_path(path)
        observed[path.name] = digest
        pin = "0" * 64 if mutate_pin == path.name else digest
        archives.append({"year": year, "sha256": pin})
    if drop is not None:
        archives = [item for item in archives if archive_name(int(item["year"])) != drop]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"samples": {"archives": archives}}, indent=2) + "\n", encoding="utf-8")
    return observed
