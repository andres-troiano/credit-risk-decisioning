"""M5.2 structural entry point. Synthetic invented archives only while live binding is off."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from credit_risk.m51_contract import LIVE_BINDING_ENABLED
from credit_risk.m52_contract import (
    CONTRACT_VERSION,
    DOCUMENTED_SAMPLE_LOCATOR,
    INDEX_VERSION,
    LIVE_STRUCTURAL_ENABLED,
    PROTOCOL_SHA256,
    RESOURCE_LIMITS,
    IntegrityFailure,
    M52Error,
    PermissionDenied,
    StructuralStop,
    digest_payload,
    required_sources,
)
from credit_risk.m52_entries import build_structural_index
from credit_risk.m52_guard import FileLock, Ledger, M52Guard, StructuralPermit, expected_permit
from credit_risk.m52_plans import derive_inert_plans
from credit_risk.m52_reader import ENTRY_PROJECTION, GuardedReader, refuse_real_locator
from credit_risk.m52_support import check_calendar_support, load_invented_docs, require_reporting_docs
from credit_risk.m52_contract import ORIGINATION_PROJECTION


DEFAULT_PROJECTION = tuple(ENTRY_PROJECTION + ORIGINATION_PROJECTION + ("loan_identifier", "period"))


def _quarantine(destination: Path, reason: str) -> None:
    quarantine = destination / "quarantine"
    quarantine.mkdir(parents=True, exist_ok=True)
    payload = {"complete": False, "reason": reason, "contract": CONTRACT_VERSION}
    (quarantine / "incomplete.json").write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    for name in ("eligible_index.jsonl", "structural_summary.json"):
        current = destination / name
        if current.exists():
            current.replace(quarantine / name)


def run_structural_validation(
    *,
    permit: StructuralPermit | None,
    authorization_identity: str,
    source_root: Path,
    destination: Path,
    guide_path: Path,
    notes_path: Path,
    reporting_evidence: Mapping[str, Any] | None = None,
    ledger_fail_writes: bool = False,
) -> dict[str, Any]:
    if LIVE_STRUCTURAL_ENABLED or LIVE_BINDING_ENABLED:
        raise PermissionDenied("live binding is disabled")
    refuse_real_locator(source_root)
    refuse_real_locator(destination)
    destination.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(path=destination / "ledger.jsonl", fail_writes=ledger_fail_writes)
    lock = FileLock(destination / "session.lock")
    guard = M52Guard(ledger=ledger, lock=lock, destination=destination)
    expected = expected_permit(
        authorization_identity=authorization_identity,
        destination=str(destination),
        field_projection=DEFAULT_PROJECTION,
    )
    try:
        guard.authorize(permit, expected)
        reader = GuardedReader(guard, source_root)
        present = set()
        for source_name in required_sources():
            path = source_root / source_name
            refuse_real_locator(path)
            if path.is_file():
                present.add(source_name)
        if present != set(required_sources()):
            raise StructuralStop("a required archive is missing")
        scan = reader.scan(required_sources())
        index = build_structural_index(scan.keys)
        individual_missing = 0
        for row in index["eligible"]:
            state = scan.keys[row["loan_identifier"]]
            for month in scan.periods_seen:
                if row["decision_month"] < month <= "2025-12" and month not in state.periods:
                    individual_missing += 1
                    break
        docs = reporting_evidence if reporting_evidence is not None else load_invented_docs(guide_path, notes_path)
        reporting = require_reporting_docs(docs)
        support = check_calendar_support(
            periods_seen=scan.periods_seen,
            present_archives=present,
            required_archives=required_sources(),
            individual_missing_months=individual_missing,
        )
        plans = derive_inert_plans()
        index_path = destination / "eligible_index.jsonl"
        with index_path.open("w", encoding="utf-8") as handle:
            for row in index["eligible"]:
                handle.write(json.dumps({"decision_month": row["decision_month"], "entry_upb": row["entry_upb"], "uses": row["uses"]}) + "\n")
        public_index = {
            "n_eligible": index["n_eligible"],
            "n_keys_seen": index["n_keys_seen"],
            "n_excluded_early": index["n_excluded_early"],
            "n_excluded_other": index["n_excluded_other"],
            "n_pending": index["n_pending"],
            "n_lookback_only": index["n_lookback_only"],
            "n_overlap_fitting_and_scoring": index["n_overlap_fitting_and_scoring"],
            "borrower_regimes": index["borrower_regimes"],
            "monthly": index["monthly"],
            "one_entry_per_key": True,
            "development_cutoff_lifted": False,
        }
        result = {
            "contract": CONTRACT_VERSION,
            "protocol_sha256": PROTOCOL_SHA256,
            "index_version": INDEX_VERSION,
            "purpose": "structural_validation",
            "live_structural_enabled": LIVE_STRUCTURAL_ENABLED,
            "m51_live_binding": LIVE_BINDING_ENABLED,
            "documented_sample_locator": DOCUMENTED_SAMPLE_LOCATOR,
            "opens": guard.opens,
            "opened_members": len(scan.opened),
            "index": public_index,
            "support": support,
            "reporting": reporting,
            "plans": plans,
            "invoked": plans["invoked"],
            "memory": {
                "peak_key_states": scan.peak_key_states,
                "n_rows_streamed": scan.n_rows_streamed,
                "resident_followup_rows": scan.resident_followup_rows,
                "resident_partition_payloads": 0,
                "index_storage": "disk_jsonl",
                "limits": dict(RESOURCE_LIMITS),
            },
            "later_outcome_fields_materialized": scan.later_outcome_fields_materialized,
            "eligible_fingerprint": digest_payload(
                {
                    "n_eligible": index["n_eligible"],
                    "monthly": index["monthly"],
                    "borrower_regimes": index["borrower_regimes"],
                }
            ),
        }
        (destination / "structural_summary.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        blob = (destination / "ledger.jsonl").read_text(encoding="utf-8")
        if "loan_identifier" in blob or "F18Q" in blob:
            raise PermissionDenied("ledger record is identifying")
        guard.complete()
        result["complete"] = True
        return result
    except PermissionDenied as exc:
        try:
            guard.fail(str(exc), integrity=False)
        except PermissionDenied:
            pass
        _quarantine(destination, "permission")
        raise
    except IntegrityFailure as exc:
        try:
            guard.fail(str(exc), integrity=True)
        except PermissionDenied:
            pass
        _quarantine(destination, "integrity")
        raise
    except (StructuralStop, M52Error) as exc:
        try:
            guard.fail(str(exc), integrity=False)
        except PermissionDenied:
            pass
        _quarantine(destination, "structural")
        raise
    except Exception as exc:
        try:
            guard.fail("structural validation failed", integrity=True)
        except PermissionDenied:
            pass
        _quarantine(destination, "integrity")
        raise IntegrityFailure("structural validation failed") from exc
