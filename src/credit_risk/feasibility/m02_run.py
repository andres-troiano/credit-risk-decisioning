"""Orchestrator runners for M0.2. Real views stay inside local routines."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from credit_risk.feasibility.m02_contract import (
    AUDIT_VERSION,
    FOLLOWUP_EVIDENCE_FIELDS,
    INTEGRATED_EVIDENCE_FIELDS,
    POPULATION_EVIDENCE_FIELDS,
)
from credit_risk.feasibility.m02_followup import classify_followup_loan, summarize_followup
from credit_risk.feasibility.m02_integrate import integrate_audits
from credit_risk.feasibility.m02_io import (
    M02IOError,
    accepted_paths,
    followup_index_view,
    group_followup_to_sqlite,
    iter_followup_histories,
    load_coverage,
    load_index,
    load_population,
    output_root,
    recheck_pointer,
    write_csv_gz,
    write_json,
)
from credit_risk.feasibility.m02_population import audit_population, summarize_population
from credit_risk.feasibility.m02_preflight import run_preflight


def _require_preflight(root: Path, expected_run_id: str | None = None) -> dict[str, Any]:
    report = run_preflight(root, expected_run_id=expected_run_id)
    if not report["ok"]:
        failed = [item["id"] for item in report["checks"] if not item["passed"]]
        raise M02IOError("preflight failed: " + ",".join(failed))
    return report


def _pinned_from_preflight(preflight: dict[str, Any]) -> dict[str, Any]:
    pinned = preflight.get("pinned")
    if not pinned:
        raise M02IOError("preflight did not pin an accepted run")
    return pinned


def run_population_audit(root: Path, expected_run_id: str | None = None) -> dict[str, Any]:
    preflight = _require_preflight(root, expected_run_id)
    pinned = _pinned_from_preflight(preflight)
    index_rows = load_index(root, pinned)
    population_rows = load_population(root, pinned)
    started = time.perf_counter()
    evidence, summary = audit_population(index_rows, population_rows, run_id=pinned["run_id"])
    elapsed = time.perf_counter() - started
    out = output_root(root, pinned["run_id"]) / "population"
    write_csv_gz(out / "evidence.csv.gz", POPULATION_EVIDENCE_FIELDS, evidence)
    payload = {
        "audit_version": AUDIT_VERSION,
        "run_id": pinned["run_id"],
        "index_version": pinned["index_version"],
        "elapsed_seconds": round(elapsed, 3),
        "n_evidence": len(evidence),
        "summary": summary,
        "preflight_ok": preflight["ok"],
    }
    write_json(out / "summary.json", payload)
    write_json(out / "feature_coverage_by_vintage.json", _feature_coverage_by_vintage(index_rows, population_rows))
    recheck_pointer(root, pinned)
    return payload


def _feature_coverage_by_vintage(
    index_rows: list[dict[str, str]],
    population_rows: list[dict[str, str]],
) -> dict[str, Any]:
    vintage_by_key = {row["loan_identifier"]: row.get("source_vintage", "") for row in index_rows}
    fields = {
        "classic_fico": ("9999", lambda token: token.isdigit() and 300 <= int(token) <= 850),
        "vantagescore_4_0": ("9999", lambda token: token.isdigit() and 300 <= int(token) <= 850),
        "original_ltv": ("999", lambda token: token.isdigit() and 1 <= int(token) <= 998),
        "original_dti": ("999", lambda token: token.isdigit() and 0 <= int(token) <= 65),
        "original_upb": ("", lambda token: _positive_number(token)),
        "original_interest_rate": ("", lambda token: _positive_number(token)),
        "original_loan_term": ("", lambda token: token.isdigit() and int(token) > 0),
        "loan_purpose": ("9", lambda token: token in {"P", "C", "N", "R"}),
        "occupancy_status": ("9", lambda token: token in {"P", "I", "S"}),
        "number_of_borrowers": ("99", lambda token: token.isdigit() and 1 <= int(token) <= 10),
    }
    by_vintage: dict[str, dict[str, dict[str, int]]] = {}
    for row in population_rows:
        vintage = vintage_by_key.get(row["loan_identifier"], "unknown")
        bucket = by_vintage.setdefault(
            vintage,
            {name: {"n": 0, "n_missing": 0, "n_in_range": 0} for name in fields},
        )
        for name, (missing_code, in_range) in fields.items():
            stats = bucket[name]
            stats["n"] += 1
            token = (row.get(name) or "").strip()
            if token == "" or (missing_code and token == missing_code):
                stats["n_missing"] += 1
                continue
            try:
                if in_range(token):
                    stats["n_in_range"] += 1
            except ValueError:
                continue
    return {"by_source_vintage": {key: by_vintage[key] for key in sorted(by_vintage)}}


def _positive_number(token: str) -> bool:
    try:
        return float(token) > 0
    except ValueError:
        return False


def run_followup_audit(root: Path, expected_run_id: str | None = None) -> dict[str, Any]:
    preflight = _require_preflight(root, expected_run_id)
    pinned = _pinned_from_preflight(preflight)
    index_rows = followup_index_view(load_index(root, pinned))
    coverage_rows = load_coverage(root, pinned)
    coverage_by_key = {row["loan_identifier"]: int(row["n_followup_rows"]) for row in coverage_rows}
    work = output_root(root, pinned["run_id"]) / "follow_up" / "_work"
    sqlite_path = work / "followup.sqlite"
    started = time.perf_counter()
    n_loaded = group_followup_to_sqlite(accepted_paths(root, pinned)["followup"], sqlite_path)
    evidence: list[dict[str, str]] = []
    may2019_period_counts: dict[str, int] = {}
    for index_row, rows in iter_followup_histories(sqlite_path, index_rows):
        for row in rows:
            period = row["period"]
            if period in {"2019-03", "2019-04", "2019-05", "2019-06", "2019-07"}:
                may2019_period_counts[period] = may2019_period_counts.get(period, 0) + 1
        evidence.append(
            classify_followup_loan(
                loan_identifier=index_row["loan_identifier"],
                entry_month=index_row["entry_month"],
                index_version=index_row["index_version"],
                run_id=pinned["run_id"],
                rows=rows,
                n_coverage=coverage_by_key.get(index_row["loan_identifier"]),
            )
        )
    summary = summarize_followup(evidence, None)
    summary["may2019_followup_period_counts"] = dict(sorted(may2019_period_counts.items()))
    summary["n_followup_rows_loaded"] = n_loaded
    elapsed = time.perf_counter() - started
    out = output_root(root, pinned["run_id"]) / "follow_up"
    write_csv_gz(out / "evidence.csv.gz", FOLLOWUP_EVIDENCE_FIELDS, evidence)
    payload = {
        "audit_version": AUDIT_VERSION,
        "run_id": pinned["run_id"],
        "index_version": pinned["index_version"],
        "elapsed_seconds": round(elapsed, 3),
        "n_evidence": len(evidence),
        "summary": summary,
        "preflight_ok": preflight["ok"],
    }
    write_json(out / "summary.json", payload)
    recheck_pointer(root, pinned)
    if sqlite_path.exists():
        sqlite_path.unlink()
    return payload


def run_integration(root: Path, expected_run_id: str | None = None) -> dict[str, Any]:
    preflight = _require_preflight(root, expected_run_id)
    pinned = _pinned_from_preflight(preflight)
    index_rows = load_index(root, pinned)
    population_view = load_population(root, pinned)
    pop_path = output_root(root, pinned["run_id"]) / "population" / "evidence.csv.gz"
    fu_path = output_root(root, pinned["run_id"]) / "follow_up" / "evidence.csv.gz"
    from credit_risk.feasibility.m02_io import read_csv_gz

    population_results = read_csv_gz(pop_path, POPULATION_EVIDENCE_FIELDS)
    followup_results = read_csv_gz(fu_path, FOLLOWUP_EVIDENCE_FIELDS)
    started = time.perf_counter()
    integrated, summary = integrate_audits(
        index_rows=index_rows,
        population_view=population_view,
        population_results=population_results,
        followup_results=followup_results,
        run_id=pinned["run_id"],
        index_version=pinned["index_version"],
    )
    elapsed = time.perf_counter() - started
    out = output_root(root, pinned["run_id"]) / "integrated"
    write_csv_gz(out / "evidence.csv.gz", INTEGRATED_EVIDENCE_FIELDS, integrated)
    # Keep the monthly cross-tab local; the public report uses the overall table.
    monthly = summary.pop("crosstab_by_entry_month")
    write_json(out / "monthly_crosstab.json", {"crosstab_by_entry_month": monthly})
    payload = {
        "audit_version": AUDIT_VERSION,
        "run_id": pinned["run_id"],
        "index_version": pinned["index_version"],
        "elapsed_seconds": round(elapsed, 3),
        "summary": summary,
    }
    write_json(out / "summary.json", payload)
    recheck_pointer(root, pinned)
    return payload
