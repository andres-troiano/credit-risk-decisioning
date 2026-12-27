"""M5.2 structural entry point. Live binding stays default-denied."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from credit_risk.held_out_evaluation.m51_contract import LIVE_BINDING_ENABLED
from credit_risk.held_out_evaluation.m52_contract import (
    AUTHORIZED_DESTINATION,
    AUTHORIZED_REPORT,
    AUTHORIZED_RUN_ID,
    CONTRACT_VERSION,
    DOCUMENTED_GUIDE,
    DOCUMENTED_HEADERS,
    DOCUMENTED_LAYOUT,
    DOCUMENTED_MANIFEST,
    DOCUMENTED_NOTES,
    DOCUMENTED_SAMPLE_LOCATOR,
    INDEX_VERSION,
    LIVE_STRUCTURAL_ENABLED,
    PROTOCOL_PATH,
    PROTOCOL_SHA256,
    RESOURCE_LIMITS,
    IntegrityFailure,
    M52Error,
    PermissionDenied,
    StructuralStop,
    digest_payload,
    required_sources,
)
from credit_risk.held_out_evaluation.m52_entries import build_structural_index
from credit_risk.held_out_evaluation.m52_guard import FileLock, Ledger, M52Guard, StructuralPermit, expected_permit
from credit_risk.held_out_evaluation.m52_io import confine_path, extract_manifest_pins, load_json_object, sha256_file
from credit_risk.held_out_evaluation.m52_plan import structural_plan, verify_permit_against_plan
from credit_risk.held_out_evaluation.m52_plans import derive_inert_plans
from credit_risk.held_out_evaluation.m52_reader import (
    ENTRY_PROJECTION,
    GuardedReader,
    refuse_real_locator,
    verify_archive_identities,
)
from credit_risk.held_out_evaluation.m52_refs import analyze_documents, compare_layout
from credit_risk.held_out_evaluation.m52_support import check_calendar_support, load_invented_docs, require_reporting_docs
from credit_risk.held_out_evaluation.m52_contract import ORIGINATION_PROJECTION


DEFAULT_PROJECTION = tuple(ENTRY_PROJECTION + ORIGINATION_PROJECTION + ("loan_identifier", "period"))


def _quarantine(destination: Path, reason: str) -> None:
    quarantine = destination / "quarantine"
    quarantine.mkdir(parents=True, exist_ok=True)
    payload = {"complete": False, "reason": reason, "contract": CONTRACT_VERSION}
    (quarantine / "incomplete.json").write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    for name in ("eligible_index.jsonl", "structural_summary.json", "request_plans.json"):
        current = destination / name
        if current.exists():
            current.replace(quarantine / name)


def _protocol_digest(repo_root: Path | None) -> str:
    if repo_root is None:
        return PROTOCOL_SHA256
    path = repo_root / PROTOCOL_PATH
    return sha256_file(path)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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
    live_root: Path | None = None,
    layout_path: Path | None = None,
    headers_path: Path | None = None,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    if LIVE_STRUCTURAL_ENABLED or LIVE_BINDING_ENABLED:
        raise PermissionDenied("live binding is disabled")
    live = bool(permit is not None and permit.live)
    allow_live = live and live_root is not None
    if not live:
        refuse_real_locator(source_root)
        refuse_real_locator(destination)
        refuse_real_locator(guide_path)
        refuse_real_locator(notes_path)
    destination.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(path=destination / "ledger.jsonl", fail_writes=ledger_fail_writes)
    lock = FileLock(destination / "session.lock")
    guard = M52Guard(
        ledger=ledger,
        lock=lock,
        destination=destination,
        allow_live_binding=allow_live,
    )
    plan = structural_plan(destination=str(destination), live=live)
    pins = {} if permit is None else permit.pin_map()
    expected = expected_permit(
        authorization_identity=authorization_identity,
        destination=str(destination),
        field_projection=DEFAULT_PROJECTION,
        live=live,
        archive_pins=pins,
    )
    archive_dir = source_root
    try:
        if live and not allow_live:
            raise PermissionDenied("live structural access is disabled")
        try:
            verify_permit_against_plan(permit, plan, destination=str(destination))
        except PermissionDenied as exc:
            guard._deny(str(exc))
            raise
        guard.authorize(permit, expected)
        if live:
            if live_root is None:
                raise PermissionDenied("live structural access is disabled")
            if _protocol_digest(live_root) != PROTOCOL_SHA256:
                raise PermissionDenied("protocol identity does not match the accepted digest")
            archive_dir = confine_path(live_root, DOCUMENTED_SAMPLE_LOCATOR)
            guard.authorize_operation("read_manifest")
            manifest_file = confine_path(live_root, DOCUMENTED_MANIFEST)
            if manifest_path is not None:
                manifest_file = manifest_path
            observed_manifest = sha256_file(manifest_file)
            payload = load_json_object(manifest_file)
            pins = extract_manifest_pins(payload)
            if permit is not None and permit.archive_pins and permit.pin_map() != pins:
                raise IntegrityFailure("archive identity mismatch")
        else:
            if not pins:
                raise IntegrityFailure("required archive pin is missing")
        present: set[str] = set()
        for source_name in required_sources():
            path = confine_path(archive_dir, source_name)
            refuse_real_locator(path, allow_live=allow_live)
            if path.is_file():
                present.add(source_name)
        if present != set(required_sources()):
            raise StructuralStop("a required archive is missing")
        hashed = verify_archive_identities(guard, archive_dir, pins, allow_live=allow_live)
        docs: Mapping[str, Any]
        layout_summary: dict[str, Any] | None = None
        reference_digests: dict[str, Any] = {}
        if live:
            guard.authorize_operation("read_reference_docs")
            root = live_root if live_root is not None else source_root
            guide = confine_path(root, DOCUMENTED_GUIDE) if guide_path is None else guide_path
            notes = confine_path(root, DOCUMENTED_NOTES) if notes_path is None else notes_path
            docs = analyze_documents(guide, notes)
            vintage = docs.get("vintage_boundary") or {}
            if vintage.get("established") is not True:
                raise StructuralStop("vintage boundary cannot be established from the guide")
            if layout_path is None:
                layout_path = confine_path(root, DOCUMENTED_LAYOUT)
            if headers_path is None:
                headers_path = confine_path(root, DOCUMENTED_HEADERS)
            guard.authorize_operation("check_layout")
            layout_summary = compare_layout(layout_path, headers_path)
            reference_digests = {
                "user_guide": {"sha256": docs["guide_sha256"], "observation": "first"},
                "release_notes": {"sha256": docs["notes_sha256"], "observation": "first"},
                "file_layout": {"sha256": sha256_file(layout_path), "observation": "first"},
                "file_headers": {"sha256": sha256_file(headers_path), "observation": "first"},
                "manifest": {
                    "sha256": observed_manifest,
                    "observation": "observed_now",
                    "independent_pin": False,
                },
            }
        else:
            guard.authorize_operation("read_reference_docs")
            docs = reporting_evidence if reporting_evidence is not None else load_invented_docs(guide_path, notes_path)
            if layout_path is not None and headers_path is not None:
                guard.authorize_operation("check_layout")
                layout_summary = compare_layout(layout_path, headers_path)
        reader = GuardedReader(guard, archive_dir, allow_live=allow_live)
        scan = reader.scan(required_sources())
        index = build_structural_index(scan.keys)
        reporting = require_reporting_docs(docs)
        guard.authorize_operation("check_calendar_support")
        support = check_calendar_support(
            periods_seen=scan.periods_seen,
            present_archives=present,
            required_archives=required_sources(),
        )
        guard.authorize_operation("derive_inert_plans")
        plans = derive_inert_plans()
        if any(plans["invoked"].values()):
            raise PermissionDenied("forbidden capability requested")
        guard.authorize_operation("write_restricted_outputs")
        index_path = destination / "eligible_index.jsonl"
        with index_path.open("w", encoding="utf-8") as handle:
            for row in index["eligible"]:
                handle.write(
                    json.dumps(
                        {
                            "decision_month": row["decision_month"],
                            "entry_upb": row["entry_upb"],
                            "uses": row["uses"],
                        }
                    )
                    + "\n"
                )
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
            "authorization_identity": authorization_identity,
            "live_structural_enabled": LIVE_STRUCTURAL_ENABLED,
            "m51_live_binding": LIVE_BINDING_ENABLED,
            "documented_sample_locator": DOCUMENTED_SAMPLE_LOCATOR,
            "opens": guard.opens,
            "opened_members": len(scan.opened),
            "hashed_archives": len(hashed),
            "index": public_index,
            "support": support,
            "reporting": reporting,
            "layout": layout_summary,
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
            "later_rows_projected": scan.later_rows_projected,
            "guard_to_reader_call_chain": list(guard.call_chain),
            "eligible_fingerprint": digest_payload(
                {
                    "n_eligible": index["n_eligible"],
                    "monthly": index["monthly"],
                    "borrower_regimes": index["borrower_regimes"],
                }
            ),
            "reference_digests": reference_digests,
            "archive_digests_matched": True,
        }
        _write_json(destination / "structural_summary.json", result)
        _write_json(destination / "request_plans.json", plans)
        _write_json(
            destination / "integrity.json",
            {
                "n_archives_hashed": len(hashed),
                "pins_matched": True,
                "opened_members": len(scan.opened),
            },
        )
        blob = (destination / "ledger.jsonl").read_text(encoding="utf-8")
        if "loan_identifier" in blob or "F18Q" in blob or "F09Q" in blob:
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


def run_authorized_structural_validation(*, repo_root: Path, permit: StructuralPermit) -> dict[str, Any]:
    destination = repo_root / AUTHORIZED_DESTINATION
    if destination.exists() and (destination / "ledger.jsonl").exists():
        raise PermissionDenied("permit restart is rejected")
    return run_structural_validation(
        permit=permit,
        authorization_identity=AUTHORIZED_RUN_ID,
        source_root=repo_root,
        destination=destination,
        guide_path=repo_root / DOCUMENTED_GUIDE,
        notes_path=repo_root / DOCUMENTED_NOTES,
        live_root=repo_root,
        layout_path=repo_root / DOCUMENTED_LAYOUT,
        headers_path=repo_root / DOCUMENTED_HEADERS,
        manifest_path=repo_root / DOCUMENTED_MANIFEST,
    )
