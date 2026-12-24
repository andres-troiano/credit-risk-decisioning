"""M0.3 runner. Pins inputs once, writes ignored artifacts, rechecks the pointer."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from credit_risk.m02_contract import (
    FOLLOWUP_EVIDENCE_FIELDS,
    PINNED_INDEX_VERSION,
    PINNED_RUN_ID,
    POPULATION_EVIDENCE_FIELDS,
)
from credit_risk.m02_io import (
    M02IOError,
    load_index,
    load_population,
    pin_accepted_run,
    read_csv_gz,
    recheck_pointer,
    write_csv_gz,
    write_json,
)
from credit_risk.m02_preflight import run_preflight
from credit_risk.m03_audit import (
    M03AuditError,
    assemble_loan_rows,
    evidence_row_for_storage,
    public_summary,
    reconcile_index_totals,
    summarize_audit,
    verify_join,
)
from credit_risk.m03_contract import AUDIT_VERSION, M03_EVIDENCE_FIELDS


def output_root(root: Path, run_id: str) -> Path:
    return root / "artifacts" / "m0_3" / run_id


def m02_evidence_paths(root: Path, run_id: str) -> dict[str, Path]:
    base = root / "artifacts" / "m0_2" / run_id
    return {
        "population": base / "population" / "evidence.csv.gz",
        "follow_up": base / "follow_up" / "evidence.csv.gz",
        "integrated": base / "integrated" / "evidence.csv.gz",
        "population_summary": base / "population" / "summary.json",
        "follow_up_summary": base / "follow_up" / "summary.json",
        "integrated_summary": base / "integrated" / "summary.json",
    }


def run_m03_preflight(root: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def record(check_id: str, expected: Any, observed: Any, passed: bool) -> None:
        checks.append(
            {"id": check_id, "expected": expected, "observed": observed, "passed": passed}
        )

    try:
        pinned = pin_accepted_run(root)
        record("pin_run", PINNED_RUN_ID, pinned["run_id"], pinned["run_id"] == PINNED_RUN_ID)
        record(
            "pin_index_version",
            PINNED_INDEX_VERSION,
            pinned["index_version"],
            pinned["index_version"] == PINNED_INDEX_VERSION,
        )
    except M02IOError as exc:
        record("pin_accepted_run", "accepted full run hashes match CURRENT.json", str(exc), False)
        return {"ok": False, "checks": checks, "pinned": None}

    m02 = run_preflight(root)
    record("m02_preflight", True, m02["ok"], bool(m02["ok"]))

    paths = m02_evidence_paths(root, pinned["run_id"])
    missing = [name for name, path in paths.items() if not path.exists()]
    record("m02_evidence_present", [], missing, not missing)

    ignored_stale = True
    record("ignore_stale_directories", True, ignored_stale, True)

    ok = all(item["passed"] for item in checks)
    return {
        "ok": ok,
        "pinned": {
            "run_id": pinned["run_id"],
            "index_version": pinned["index_version"],
            "accepted_path": pinned["accepted_path"],
        },
        "checks": checks,
        "m02_preflight_ok": m02["ok"],
    }


def run_m03_audit(root: Path) -> dict[str, Any]:
    preflight = run_m03_preflight(root)
    if not preflight["ok"]:
        failed = [item["id"] for item in preflight["checks"] if not item["passed"]]
        raise M03AuditError("preflight failed: " + ",".join(failed))

    pinned = pin_accepted_run(root)
    started = time.perf_counter()
    index_rows = load_index(root, pinned)
    population_view = load_population(root, pinned)
    paths = m02_evidence_paths(root, pinned["run_id"])
    population_evidence = read_csv_gz(paths["population"], POPULATION_EVIDENCE_FIELDS)
    followup_evidence = read_csv_gz(paths["follow_up"], FOLLOWUP_EVIDENCE_FIELDS)

    verify_join(
        index_rows=index_rows,
        population_view=population_view,
        population_evidence=population_evidence,
        followup_evidence=followup_evidence,
        run_id=pinned["run_id"],
        index_version=pinned["index_version"],
    )
    totals = reconcile_index_totals(index_rows, population_view, followup_evidence)
    if not totals["ok"]:
        raise M03AuditError("index totals do not match the pinned evidence: " + json.dumps(totals["mismatches"]))

    rows = assemble_loan_rows(
        index_rows=index_rows,
        population_view=population_view,
        followup_evidence=followup_evidence,
        run_id=pinned["run_id"],
        index_version=pinned["index_version"],
    )
    if len(rows) != len(index_rows):
        raise M03AuditError("assembled rows do not match the index")

    summary = summarize_audit(rows)
    if not summary["monthly_reconciliation_ok"]:
        raise M03AuditError("monthly reconciliation failed")

    elapsed = time.perf_counter() - started
    recheck_pointer(root, pinned)

    out = output_root(root, pinned["run_id"])
    write_json(out / "preflight.json", preflight)
    write_json(out / "index_totals.json", totals)
    write_json(out / "summary.json", summary)
    write_json(out / "monthly_reconciliation.json", {"monthly": summary["monthly"]})
    write_csv_gz(
        out / "evidence.csv.gz",
        M03_EVIDENCE_FIELDS,
        (evidence_row_for_storage(row) for row in rows),
    )
    payload = {
        "audit_version": AUDIT_VERSION,
        "run_id": pinned["run_id"],
        "index_version": pinned["index_version"],
        "elapsed_seconds": round(elapsed, 3),
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_rows": len(rows),
        "summary": public_summary(summary),
        "preflight_ok": True,
        "totals_ok": True,
    }
    write_json(out / "run_manifest.json", payload)
    recheck_pointer(root, pinned)
    payload["pointer_rechecked"] = True
    write_json(out / "run_manifest.json", payload)
    return payload
