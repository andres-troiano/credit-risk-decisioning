"""M0.3 runner. Pins inputs once, writes ignored artifacts, rechecks the pointer."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from credit_risk.feasibility.m02_contract import (
    FOLLOWUP_EVIDENCE_FIELDS,
    PINNED_INDEX_VERSION,
    POPULATION_EVIDENCE_FIELDS,
)
from credit_risk.feasibility.m02_io import (
    M02IOError,
    load_index,
    load_population,
    pin_accepted_run,
    read_csv_gz,
    recheck_pointer,
    resolve_expected_run_id,
    write_csv_gz,
    write_json,
)
from credit_risk.feasibility.m02_preflight import run_preflight
from credit_risk.feasibility.m03_audit import (
    M03AuditError,
    assemble_loan_rows,
    evidence_row_for_storage,
    public_summary,
    reconcile_index_totals,
    summarize_audit,
    verify_join,
)
from credit_risk.feasibility.m03_contract import AUDIT_VERSION, M03_EVIDENCE_FIELDS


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


def _evidence_identity_ok(root: Path, run_id: str, index_version: str) -> tuple[bool, dict[str, Any]]:
    paths = m02_evidence_paths(root, run_id)
    observed: dict[str, Any] = {}
    ok = True
    for name in ("population_summary", "follow_up_summary", "integrated_summary"):
        path = paths[name]
        if not path.exists():
            observed[name] = "missing"
            ok = False
            continue
        payload = json.loads(path.read_text())
        observed[name] = {
            "run_id": payload.get("run_id"),
            "index_version": payload.get("index_version"),
        }
        if payload.get("run_id") != run_id or payload.get("index_version") != index_version:
            ok = False
    return ok, observed


def run_m03_preflight(root: Path, expected_run_id: str | None = None) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def record(check_id: str, expected: Any, observed: Any, passed: bool) -> None:
        checks.append(
            {"id": check_id, "expected": expected, "observed": observed, "passed": passed}
        )

    try:
        expected = resolve_expected_run_id(expected_run_id)
        pinned = pin_accepted_run(root, expected)
        record("pin_run", expected, pinned["run_id"], pinned["run_id"] == expected)
        record(
            "pin_index_version",
            PINNED_INDEX_VERSION,
            pinned["index_version"],
            pinned["index_version"] == PINNED_INDEX_VERSION,
        )
        record("full_run_label", "full", pinned.get("manifest_label"), pinned.get("manifest_label") == "full")
    except M02IOError as exc:
        record("pin_accepted_run", "accepted full run hashes match CURRENT.json", str(exc), False)
        return {"ok": False, "checks": checks, "pinned": None}

    m02 = run_preflight(root, expected_run_id=expected, pinned=pinned)
    record("m02_preflight", True, m02["ok"], bool(m02["ok"]))

    paths = m02_evidence_paths(root, pinned["run_id"])
    missing = [name for name, path in paths.items() if not path.exists()]
    record("m02_evidence_present", [], missing, not missing)
    identity_ok, identity_observed = _evidence_identity_ok(root, pinned["run_id"], pinned["index_version"])
    record("m02_evidence_identity", pinned["run_id"], identity_observed, identity_ok)

    selected = str(paths["population"].relative_to(root))
    record(
        "evidence_paths_use_pinned_run",
        f"artifacts/m0_2/{pinned['run_id']}/",
        selected,
        selected.startswith(f"artifacts/m0_2/{pinned['run_id']}/"),
    )

    ok = all(item["passed"] for item in checks)
    return {
        "ok": ok,
        "pinned": {
            "run_id": pinned["run_id"],
            "index_version": pinned["index_version"],
            "accepted_path": pinned["accepted_path"],
            "accepted_dir": pinned.get("accepted_dir"),
            "files": dict(pinned.get("files") or {}),
            "expected_run_id": pinned.get("expected_run_id", pinned["run_id"]),
            "manifest_label": pinned.get("manifest_label"),
        },
        "checks": checks,
        "m02_preflight_ok": m02["ok"],
    }


def run_m03_audit(root: Path, expected_run_id: str | None = None) -> dict[str, Any]:
    preflight = run_m03_preflight(root, expected_run_id=expected_run_id)
    if not preflight["ok"]:
        failed = [item["id"] for item in preflight["checks"] if not item["passed"]]
        raise M03AuditError("preflight failed: " + ",".join(failed))

    pinned = preflight["pinned"]
    if not pinned:
        raise M03AuditError("preflight did not pin an accepted run")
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
