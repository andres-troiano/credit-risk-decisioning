"""M5.3 generation and sealing. Assessment stays closed."""

from __future__ import annotations

import json
import os
import pickle
import platform
import resource
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from credit_risk.analytical_dataset.m13_access import KeyRow
from credit_risk.held_out_evaluation.m51_calendar import SCORING_MONTHS, assert_plan_table, update_schedule
from credit_risk.held_out_evaluation.m51_contract import IntegrityError, PolicySettings
from credit_risk.held_out_evaluation.m52_io import extract_manifest_pins
from credit_risk.held_out_evaluation.m53_contract import (
    AMENDMENT_SHA256,
    AUTHORIZATION_ID,
    AUTHORIZATION_RECORD,
    AUTHORIZED_DESTINATION,
    CODE_FILES,
    CONTRACT_VERSION,
    DOCUMENTED_MANIFEST,
    DOCUMENTED_SAMPLE_LOCATOR,
    HANDOFF_DIGEST,
    HANDOFF_PATH,
    HANDOFF_SIDECAR,
    INDEX_VERSION,
    LIVE_REPLAY_ENABLED,
    M2_RUN_ID,
    M52_DESTINATION,
    M52_EVIDENCE_FILES,
    M52_FINGERPRINT,
    MANIFEST_M2_DIGEST,
    MANIFEST_M2_PATH,
    MANIFEST_SHA256,
    N_EVALUATION_REQUESTS,
    OPERATIONS,
    PAYOFF_SCHEDULES,
    PRIMARY_ALIASES,
    PRIOR_KEY_INVENTORY_DIGEST,
    PROTOCOL_SHA256,
    RESOURCE_LIMITS,
    RETAINED_DIR,
    SEED,
    UPDATE_YEARS,
    IntegrityFailure,
    PermissionDenied,
    ScientificStop,
    digest_payload,
    payoff_fingerprint,
    required_sources,
)
from credit_risk.held_out_evaluation.m53_entries import (
    build_eligible_population,
    load_m52_identifier_free_index,
    reconcile_identifier_free_index,
    reconcile_live_targets,
    role_totals,
    write_private_inventory,
)
from credit_risk.held_out_evaluation.m53_fit import lineage_for, load_and_validate_handoff
from credit_risk.held_out_evaluation.m53_guard import (
    Ledger,
    M53Guard,
    expected_permit,
    inert_assessment_plan,
    permitted_requests,
)
from credit_risk.held_out_evaluation.m53_io import append_journal, load_json, sha256_path, verify_protocol_pins, write_json
from credit_risk.held_out_evaluation.m53_labels import (
    candidate_keys_for_window,
    classify_fitting_candidates,
    validate_candidate_window,
)
from credit_risk.held_out_evaluation.m53_reader import GuardedReplayReader
from credit_risk.held_out_evaluation.m53_seal import SealStore, build_partition, finalize_inventory, publish_partition
from credit_risk.held_out_evaluation.m53_state import (
    apply_update,
    freeze_state,
    initial_state,
    launch_equality,
    require_year_state,
    score_arms,
    state_commitment,
    state_digest,
)
from credit_risk.held_out_evaluation.m53_verify import verify_snapshot
from credit_risk.held_out_evaluation.m52_contract import archive_name


def _rss_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _code_identity(repo_root: Path) -> str:
    files = {}
    for relative in CODE_FILES:
        path = repo_root / relative
        files[relative] = sha256_path(path)
    return digest_payload(files)


def _environment_identity() -> dict[str, str]:
    import lightgbm
    import numpy
    import scipy

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "lightgbm": lightgbm.__version__,
    }


def check_capacity(path: Path) -> dict[str, int]:
    usage = shutil.disk_usage(path)
    if usage.free < int(RESOURCE_LIMITS["min_free_disk_bytes"]):
        raise IntegrityFailure("free disk is below the resource limit")
    return {"free_disk_bytes": int(usage.free), "total_disk_bytes": int(usage.total)}


def _quarantine(destination: Path, reason: str) -> None:
    quarantine = destination / "quarantine"
    quarantine.mkdir(parents=True, exist_ok=True)
    write_json(quarantine / "incomplete.json", {"complete": False, "reason": reason, "contract": CONTRACT_VERSION})


def _require_authorization(repo_root: Path) -> dict[str, Any]:
    path = repo_root / AUTHORIZATION_RECORD
    if not path.is_file():
        raise PermissionDenied("authorization record is missing")
    record = load_json(path)
    if record.get("authorization_id") != AUTHORIZATION_ID:
        raise PermissionDenied("authorization identity mismatch")
    docs = {item["path"]: item for item in record.get("bound_documents") or []}
    if docs.get("internal/milestones/m5_final_evaluation_plan.md", {}).get("sha256") != PROTOCOL_SHA256:
        raise PermissionDenied("authorization is not bound to the protocol pin")
    if docs.get("internal/milestones/m5_reporting_change_amendment.md", {}).get("sha256") != AMENDMENT_SHA256:
        raise PermissionDenied("authorization is not bound to the amendment pin")
    return record


def _read_m52_evidence(repo_root: Path) -> dict[str, Any]:
    root = repo_root / M52_DESTINATION
    missing = [name for name in M52_EVIDENCE_FILES if not (root / name).is_file()]
    if missing:
        raise IntegrityFailure("M5.2 structural evidence is incomplete")
    summary = load_json(root / "structural_summary.json")
    plans = load_json(root / "request_plans.json")
    integrity = load_json(root / "integrity.json")
    if summary.get("eligible_fingerprint") != M52_FINGERPRINT:
        raise IntegrityFailure("M5.2 fingerprint does not match the pin")
    if int(plans.get("n_evaluation_requests") or 0) != N_EVALUATION_REQUESTS:
        raise IntegrityFailure("M5.2 inert evaluation plan is not 108 requests")
    if any(int(value) != 0 for value in (plans.get("invoked") or {}).values()):
        raise IntegrityFailure("M5.2 plans were not left inert")
    identifier_free = load_m52_identifier_free_index(root / "eligible_index.jsonl")
    ledger_text = (root / "ledger.jsonl").read_text(encoding="utf-8")
    if "loan_identifier" in ledger_text:
        raise IntegrityFailure("M5.2 ledger contains identifiers")
    return {
        "summary": summary,
        "plans": plans,
        "integrity": integrity,
        "identifier_free": identifier_free,
        "fingerprint_commits_to": ["n_eligible", "monthly", "borrower_regimes"],
    }


def _persist_state(path: Path, state: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
    path.write_bytes(blob)
    return sha256_path(path)


def _load_verified_state(path: Path, *, file_digest: str, expected_state_digest: str) -> Any:
    observed_file = sha256_path(path)
    if observed_file != file_digest:
        raise IntegrityFailure("retained annual snapshot digest does not match")
    state = pickle.loads(path.read_bytes())
    if state_digest(state) != expected_state_digest:
        raise IntegrityFailure("reloaded annual state does not match the January record")
    return state


def _key_commitment(keys: Any) -> str:
    rows = [(item.loan_identifier, item.decision_month) for item in keys]
    return digest_payload(rows)


def _candidate_commitment(loans: Any) -> str:
    rows = [(loan.loan_identifier, loan.decision_month) for loan in loans]
    return digest_payload(rows)


def _safe_error(exc: BaseException) -> str:
    text = str(exc) or type(exc).__name__
    if any(marker in text for marker in ("loan_identifier", "F18Q", "F09Q", "SYN-", "F15Q")):
        return type(exc).__name__
    return text


class RunJournal:
    def __init__(self, destination: Path, started: float) -> None:
        self.destination = destination
        self.path = destination / "progress.jsonl"
        self.started = started
        self.peak_rss_bytes = 0
        self.peak_disk_bytes = 0

    def record(self, event: str, **payload: Any) -> None:
        rss = _rss_bytes()
        disk = _dir_bytes(self.destination)
        self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
        self.peak_disk_bytes = max(self.peak_disk_bytes, disk)
        append_journal(
            self.path,
            {
                "event": event,
                "elapsed_seconds": time.time() - self.started,
                "peak_rss_bytes": self.peak_rss_bytes,
                "peak_disk_bytes": self.peak_disk_bytes,
                **payload,
            },
        )


def run_replay(
    *,
    repo_root: Path,
    source_root: Path,
    destination: Path,
    retained_dir: Path,
    authorization_identity: str,
    live: bool,
    expected_manifest_sha256: str | None = None,
    expected_fingerprint: str | None = None,
    reconcile_live: bool = False,
    pins: dict[str, str] | None = None,
    handoff_paths: dict[str, Path] | None = None,
    synthetic_handoff: bool = False,
    inject_scoring_failure: bool = False,
) -> dict[str, Any]:
    if LIVE_REPLAY_ENABLED:
        raise PermissionDenied("global live replay flag must remain disabled")
    started = time.time()
    assert_plan_table()
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "ledger.jsonl").exists():
        raise PermissionDenied("permit restart is rejected")
    capacity = check_capacity(destination)
    pins_docs = verify_protocol_pins(repo_root)
    code_identity = _code_identity(repo_root)
    environment = _environment_identity()
    retained_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        retained_dir / "code_identity.json",
        {"code_identity": code_identity, "environment": environment, "captured_before_live_inputs": True},
    )
    journal = RunJournal(destination, started)
    journal.record("identity_captured", code_identity=code_identity, live=live)
    ledger = Ledger(path=destination / "ledger.jsonl")
    guard = M53Guard(
        run_id=authorization_identity,
        destination=destination,
        ledger=ledger,
        allow_live=live,
    )
    permit = expected_permit(
        authorization_identity=authorization_identity,
        destination=str(destination),
        amendment_sha256=AMENDMENT_SHA256,
        live=live,
    )
    guard.authorize(permit)
    frozen_operations = list(OPERATIONS)
    write_json(destination / "frozen_operations.json", {"operations": frozen_operations})
    reader: GuardedReplayReader | None = None
    primary_error: BaseException | None = None
    try:
        if live:
            _require_authorization(repo_root)
            guard.authorize_operation("read_authorization_record")
        guard.authorize_operation("verify_protocol_pins")
        identity_plan = permitted_requests("identity", run_id=authorization_identity)
        identity_token = guard.open_plan("identity", identity_plan)
        guard.consume_request(identity_plan[0], identity_token)

        m52 = None
        if live:
            guard.authorize_operation("read_m52_structural_evidence")
            m52 = _read_m52_evidence(repo_root)

        guard.authorize_operation("read_manifest")
        manifest_path = (repo_root / DOCUMENTED_MANIFEST) if live else (source_root / "manifest.json")
        if not live and not manifest_path.is_file() and (source_root.parent / "manifest.json").is_file():
            manifest_path = source_root.parent / "manifest.json"
        if live:
            observed_manifest = sha256_path(repo_root / DOCUMENTED_MANIFEST)
            if observed_manifest != (expected_manifest_sha256 or MANIFEST_SHA256):
                raise IntegrityFailure("manifest digest does not match the pin")
            manifest = load_json(repo_root / DOCUMENTED_MANIFEST)
            archive_pins = extract_manifest_pins(manifest)
            sample_root = repo_root / DOCUMENTED_SAMPLE_LOCATOR
        else:
            manifest = load_json(manifest_path)
            archive_pins = pins or extract_manifest_pins(manifest)
            sample_root = source_root
        reader = GuardedReplayReader(guard, sample_root, allow_live=live)
        guard.authorize_operation("hash_archives_opaque")
        hashed = reader.hash_archives(archive_pins)

        guard.authorize_operation("read_recipe_handoff")
        if synthetic_handoff:
            handoff_info = {"handoff_digest": "synthetic", "recipes": list(PRIMARY_ALIASES)}
        else:
            paths = handoff_paths or {
                "handoff": repo_root / HANDOFF_PATH,
                "sidecar": repo_root / HANDOFF_SIDECAR,
                "manifest": repo_root / MANIFEST_M2_PATH,
            }
            handoff_info = load_and_validate_handoff(
                handoff_path=paths["handoff"],
                sidecar_path=paths["sidecar"],
                manifest_path=paths["manifest"],
                expected_handoff=HANDOFF_DIGEST,
                expected_manifest=MANIFEST_M2_DIGEST,
            )
        guard.complete_purpose("identity")
        journal.record(
            "identity_complete",
            logical_requests=guard.logical_requests,
            physical_opens=guard.physical_opens,
            physical_file_passes=reader.stats.physical_file_passes,
        )

        rebuild_plan = permitted_requests("eligibility_rebuild", run_id=authorization_identity)
        rebuild_token = guard.open_plan("eligibility_rebuild", rebuild_plan)
        guard.consume_request(rebuild_plan[0], rebuild_token)
        guard.authorize_operation("rebuild_eligible_keys")
        sources = required_sources()
        key_states = reader.scan_lookback_and_entry(sources)
        population = build_eligible_population(key_states)
        del key_states
        totals = role_totals(population["loans"])
        if live or reconcile_live:
            reconcile_live_targets(totals, population["fingerprint"])
            if expected_fingerprint and population["fingerprint"] != expected_fingerprint:
                raise IntegrityFailure("eligible fingerprint does not match the pin")
        if m52 is not None:
            reconcile_identifier_free_index(population, m52["identifier_free"])
        inventory_digest = write_private_inventory(destination / "eligible_keys.jsonl", population["loans"])
        if live:
            if inventory_digest != PRIOR_KEY_INVENTORY_DIGEST:
                raise IntegrityFailure("fresh key inventory digest does not match the prior reported digest")
        write_json(
            destination / "eligible_aggregates.json",
            {
                "fingerprint": population["fingerprint"],
                "fingerprint_definition": {
                    "algorithm": "sha256_canonical_json",
                    "commits_to": ["n_eligible", "monthly", "borrower_regimes"],
                    "excludes": ["loan_identifier", "disk_index_rows"],
                },
                "totals": totals,
                "index": {
                    "n_eligible": population["index"]["n_eligible"],
                    "n_overlap_fitting_and_scoring": population["index"]["n_overlap_fitting_and_scoring"],
                    "borrower_regimes": population["index"]["borrower_regimes"],
                    "monthly": population["index"]["monthly"],
                },
                "inventory_digest": inventory_digest,
            },
        )
        guard.complete_purpose("eligibility_rebuild")
        journal.record(
            "eligibility_complete",
            fingerprint=population["fingerprint"],
            inventory_digest=inventory_digest,
            n_eligible=int(totals["eligible_union"]["n"]),
            logical_requests=guard.logical_requests,
            physical_file_passes=reader.stats.physical_file_passes,
        )

        lineage = lineage_for(authorization_identity)
        loans = population["loans"]
        by_month = population["monthly_keys"]
        train_plan = permitted_requests("training", run_id=authorization_identity)
        cal_plan = permitted_requests("calibration", run_id=authorization_identity)
        score_plan = permitted_requests("scoring", run_id=authorization_identity)
        train_token = guard.open_plan("training", train_plan)
        cal_token = guard.open_plan("calibration", cal_plan)
        score_token = guard.open_plan("scoring", score_plan)
        score_lookup = {(item.month, item.recipe): item for item in score_plan}
        latest: dict[str, Any] = {}
        fitting_support: list[dict[str, Any]] = []
        update_failures: list[dict[str, Any]] = []
        state_file_digests: dict[str, str] = {}
        state_digests: dict[str, str] = {}
        january_records: dict[str, Any] = {}
        store = SealStore(root=destination / "seal")
        partition_digests: dict[str, str] = {}
        peak_partition_rows = 0
        n_arm_predictions = 0
        n_policy_decisions = 0
        n_scored = 0

        train_by_year = {int(item.update_year or 0): item for item in train_plan}
        cal_by_year = {int(item.update_year or 0): item for item in cal_plan}

        for year in UPDATE_YEARS:
            train_req = train_by_year[year]
            cal_req = cal_by_year[year]
            schedule = update_schedule(year)
            guard.consume_request(train_req, train_token)
            guard.authorize_operation("training")
            train_candidates = candidate_keys_for_window(
                loans, start=schedule.train_start, end=schedule.train_end
            )
            validate_candidate_window(
                train_candidates,
                start=schedule.train_start,
                end=schedule.train_end,
                cutoff=schedule.T,
                update_year=year,
            )
            guard.consume_request(cal_req, cal_token)
            guard.authorize_operation("calibration")
            cal_candidates = candidate_keys_for_window(
                loans, start=schedule.cal_start, end=schedule.cal_end
            )
            validate_candidate_window(
                cal_candidates,
                start=schedule.cal_start,
                end=schedule.cal_end,
                cutoff=schedule.T,
                update_year=year,
            )
            authorized = {
                loan.loan_identifier: loan.decision_month
                for loan in (*train_candidates, *cal_candidates)
            }
            followup = reader.collect_fitting_followup(
                sources,
                authorized=authorized,
                cutoff=schedule.T,
            )
            train_resolved = classify_fitting_candidates(
                train_candidates, followup, cutoff=schedule.T
            )
            cal_resolved = classify_fitting_candidates(cal_candidates, followup, cutoff=schedule.T)
            del followup
            if train_resolved["class_support"] != "both_classes" and year == 2019:
                raise ScientificStop("unsupported launch leaves a declared gap")
            support_row = {
                "update_year": year,
                "T": schedule.T,
                "train_candidates": train_resolved["n_candidates"],
                "train_resolved": train_resolved["n_resolved"],
                "train_events": train_resolved["n_events"],
                "train_negatives": train_resolved["n_negatives"],
                "train_unresolved": train_resolved["n_unresolved"],
                "train_class_support": train_resolved["class_support"],
                "cal_candidates": cal_resolved["n_candidates"],
                "cal_resolved": cal_resolved["n_resolved"],
                "cal_events": cal_resolved["n_events"],
                "cal_negatives": cal_resolved["n_negatives"],
                "cal_unresolved": cal_resolved["n_unresolved"],
                "cal_class_support": cal_resolved["class_support"],
                "train_candidate_commitment": _candidate_commitment(train_candidates),
                "cal_candidate_commitment": _candidate_commitment(cal_candidates),
                "train_resolved_commitment": _key_commitment(train_resolved["keys"]),
                "cal_resolved_commitment": _key_commitment(cal_resolved["keys"]),
                "shared_train_keys": True,
                "shared_cal_keys": True,
            }
            fitting_support.append(support_row)
            write_json(destination / "fitting_support.json", {"windows": fitting_support})
            journal.record("fitting_window", **support_row)
            for recipe in PRIMARY_ALIASES:
                if year == 2019:
                    latest[recipe] = initial_state(
                        recipe,
                        lineage=lineage,
                        train_keys=train_resolved["keys"],
                        train_predictors=train_resolved["predictors"],
                        train_labels=train_resolved["labels"],
                        cal_keys=cal_resolved["keys"],
                        cal_predictors=cal_resolved["predictors"],
                        cal_labels=cal_resolved["labels"],
                    )
                else:
                    before = latest[recipe].last_valid_update
                    latest[recipe] = apply_update(
                        latest[recipe],
                        lineage=lineage,
                        update_year=year,
                        train_keys=train_resolved["keys"],
                        train_predictors=train_resolved["predictors"],
                        train_labels=train_resolved["labels"],
                        cal_keys_c=cal_resolved["keys"],
                        cal_keys_r=cal_resolved["keys"],
                        cal_predictors=cal_resolved["predictors"],
                        cal_labels=cal_resolved["labels"],
                    )
                    if latest[recipe].gaps and latest[recipe].last_valid_update == before:
                        update_failures.append({"recipe": recipe, **latest[recipe].gaps[-1]})
                snapshot = freeze_state(latest[recipe])
                path = destination / "states" / f"{recipe}_{year}.pkl"
                file_digest = _persist_state(path, snapshot)
                annual_digest = state_digest(snapshot)
                key = f"{recipe}|{year}"
                state_file_digests[key] = file_digest
                state_digests[key] = annual_digest
                january_records[key] = {
                    "recipe": recipe,
                    "year": year,
                    "file_digest": file_digest,
                    "state_digest": annual_digest,
                    "commitment": state_commitment(snapshot),
                    "last_valid_update": snapshot.last_valid_update,
                    "n_gaps": len(snapshot.gaps),
                }
                write_json(destination / "january_records.json", january_records)
                journal.record(
                    "accepted_state",
                    recipe=recipe,
                    year=year,
                    state_digest=annual_digest,
                    file_digest=file_digest,
                    last_valid_update=snapshot.last_valid_update,
                    n_gaps=len(snapshot.gaps),
                )

            year_months = [month for month in SCORING_MONTHS if month.startswith(str(year))]
            for month in year_months:
                for recipe in PRIMARY_ALIASES:
                    request = score_lookup[(month, recipe)]
                    guard.consume_request(request, score_token)
                    guard.authorize_operation("scoring")
                    if inject_scoring_failure and n_scored == 0:
                        raise IntegrityFailure("injected scoring failure")
                    keys = list(by_month.get(month) or [])
                    if request.keys is not None and tuple(request.keys) != tuple(keys):
                        raise IntegrityFailure("scoring keys do not match the independent inventory")
                    month_loans = [population["by_key"][key] for key in keys]
                    key_rows = tuple(KeyRow(loan.loan_identifier, loan.decision_month) for loan in month_loans)
                    predictors = tuple(dict(loan.predictors) for loan in month_loans)
                    record = january_records[f"{recipe}|{year}"]
                    scoring_state = _load_verified_state(
                        destination / "states" / f"{recipe}_{year}.pkl",
                        file_digest=record["file_digest"],
                        expected_state_digest=record["state_digest"],
                    )
                    require_year_state(scoring_state, recipe=recipe, year=year)
                    scored_raw = score_arms(scoring_state, key_rows, predictors)
                    scored = {arm: scored_raw[arm] for arm in ("F", "C", "R")}
                    if month < "2020-01":
                        launch_equality(scored)
                    exposure = [
                        {
                            "entry_upb": loan.entry_upb,
                            "entry_age": loan.entry_age,
                            "dti_missing": loan.dti_missing,
                        }
                        for loan in month_loans
                    ]
                    peak_partition_rows = max(peak_partition_rows, len(keys))
                    partition = build_partition(
                        month=month,
                        recipe=recipe,
                        keys=keys,
                        scores=scored,
                        exposure=exposure,
                        state_digest=record["state_digest"],
                        update_year=year,
                    )
                    digest = publish_partition(store, partition)
                    partition_digests[f"{month}|{recipe}"] = digest
                    n_arm_predictions += len(keys) * 3
                    n_policy_decisions += len(keys) * 3 * 2
                    n_scored += 1
                    del partition
                    del scoring_state
                    journal.record(
                        "partition_published",
                        month=month,
                        recipe=recipe,
                        n=len(keys),
                        n_scored=n_scored,
                        state_digest=record["state_digest"],
                        peak_partition_rows=peak_partition_rows,
                    )
        if n_scored != 180:
            raise IntegrityFailure("scoring did not publish 180 partitions")
        guard.complete_purpose("training")
        guard.complete_purpose("calibration")
        guard.complete_purpose("scoring")

        assessment = inert_assessment_plan(run_id=authorization_identity)
        write_json(
            destination / "inert_assessment_plan.json",
            {"n": len(assessment), "invoked": 0, "requests": list(assessment)},
        )
        ledger_bytes = (destination / "ledger.jsonl").read_bytes()
        (destination / "ledger_sealed.jsonl").write_bytes(ledger_bytes)
        ledger_sealed_sha256 = sha256_path(destination / "ledger_sealed.jsonl")
        journal.record("ledger_frozen", ledger_sealed_sha256=ledger_sealed_sha256)
        bindings = {
            "authorization_identity": authorization_identity,
            "protocol_sha256": pins_docs["protocol_sha256"],
            "amendment_sha256": pins_docs["amendment_sha256"],
            "input_identity": digest_payload({"archives": hashed, "manifest": expected_manifest_sha256 or MANIFEST_SHA256}),
            "code_identity": code_identity,
            "environment": environment,
            "eligible_fingerprint": population["fingerprint"],
            "inventory_digest": inventory_digest,
            "recipe_fingerprint": digest_payload(handoff_info),
            "settings_fingerprint": PolicySettings().fingerprint(),
            "calendar_fingerprint": digest_payload(update_schedule(2019).to_dict()),
            "seed": SEED,
            "policy_fingerprint": PolicySettings().fingerprint(),
            "payoffs_fingerprint": payoff_fingerprint(),
            "payoff_schedules": PAYOFF_SCHEDULES,
            "state_digests": state_digests,
            "state_file_digests": state_file_digests,
            "fitting_support": fitting_support,
            "update_failures": update_failures,
            "request_plan_digest": digest_payload([item.coarse() for item in score_plan]),
            "inert_assessment_requests": N_EVALUATION_REQUESTS,
            "ledger_sealed_sha256": ledger_sealed_sha256,
        }
        inventory = finalize_inventory(store, bindings)
        guard.authorize_operation("seal")

        verification_ledger = Ledger(path=destination / "ledger_verification.jsonl")
        verify_plan = permitted_requests("seal_verification", run_id=authorization_identity)
        verification_ledger.append(
            purpose="seal_verification",
            authorization_reference=authorization_identity,
            status="plan_accepted",
            reason="verification_recorded_separately",
            n_requests=1,
        )
        verified = verify_snapshot(
            seal_root=store.root,
            monthly_keys=by_month,
            external_inventory_digest=inventory["digest"],
            external_partition_digests=partition_digests,
            external_state_digests=state_digests,
        )
        verification_ledger.append(
            purpose="seal_verification",
            authorization_reference=authorization_identity,
            status="completed",
            reason="snapshot_verified",
        )
        if sha256_path(destination / "ledger.jsonl") != ledger_sealed_sha256:
            raise IntegrityFailure("sealed ledger bytes changed after the freeze boundary")
        if sha256_path(destination / "ledger_sealed.jsonl") != ledger_sealed_sha256:
            raise IntegrityFailure("frozen ledger copy does not match the sealed digest")

        external = {
            "authorization_identity": authorization_identity,
            "inventory_digest": inventory["digest"],
            "partition_digests": partition_digests,
            "state_digests": state_digests,
            "state_file_digests": state_file_digests,
            "eligible_fingerprint": population["fingerprint"],
            "inventory_keys_digest": inventory_digest,
            "code_identity": code_identity,
            "protocol_sha256": PROTOCOL_SHA256,
            "amendment_sha256": AMENDMENT_SHA256,
            "handoff_digest": HANDOFF_DIGEST if not synthetic_handoff else "synthetic",
            "manifest_m2_digest": MANIFEST_M2_DIGEST if not synthetic_handoff else "synthetic",
            "ledger_sealed_sha256": ledger_sealed_sha256,
            "assessment_dispatches": 0,
        }
        write_json(retained_dir / "external_pins.json", external)
        elapsed = time.time() - started
        result = {
            "complete": True,
            "contract": CONTRACT_VERSION,
            "authorization_identity": authorization_identity,
            "live": live,
            "totals": totals,
            "fingerprint": population["fingerprint"],
            "n_partitions": verified["n_partitions"],
            "n_arm_predictions": n_arm_predictions,
            "n_policy_decisions": n_policy_decisions,
            "assessment_dispatches": 0,
            "inert_assessment_requests": N_EVALUATION_REQUESTS,
            "fitting_support": fitting_support,
            "update_failures": update_failures,
            "logical_requests": guard.logical_requests,
            "physical_opens": guard.physical_opens,
            "physical_file_passes": reader.stats.physical_file_passes,
            "label_loads": reader.label_loads,
            "assessment_callbacks": reader.assessment_callbacks,
            "peak_partition_rows": peak_partition_rows,
            "peak_followup_rows": reader.stats.peak_followup_rows,
            "peak_rss_bytes": max(journal.peak_rss_bytes, _rss_bytes()),
            "peak_disk_bytes": max(journal.peak_disk_bytes, _dir_bytes(destination)),
            "elapsed_seconds": elapsed,
            "capacity": capacity,
            "inventory_digest": inventory["digest"],
            "external_pins": str(retained_dir / "external_pins.json"),
            "verified": verified,
            "call_chain": list(guard.call_chain),
            "operations_frozen": frozen_operations,
            "m2_run_id": M2_RUN_ID,
            "index_version": INDEX_VERSION,
            "code_identity": code_identity,
            "ledger_sealed_sha256": ledger_sealed_sha256,
        }
        write_json(destination / "run_summary.json", {k: v for k, v in result.items() if k != "call_chain"})
        blob = (destination / "ledger.jsonl").read_text(encoding="utf-8")
        if any(marker in blob for marker in ("loan_identifier", "F18Q", "F09Q", "SYN-")):
            raise PermissionDenied("ledger record is identifying")
        verification_ledger.append(
            purpose="identity",
            authorization_reference=authorization_identity,
            status="completed",
            reason="replay_finished",
            n_logical=guard.logical_requests,
            n_physical=guard.physical_opens,
        )
        guard.release()
        if sha256_path(destination / "ledger.jsonl") != ledger_sealed_sha256:
            raise IntegrityFailure("sealed ledger bytes changed after the freeze boundary")
        return result
    except (PermissionDenied, IntegrityFailure, ScientificStop, IntegrityError) as exc:
        primary_error = exc
        try:
            journal.record(
                "failed",
                error_type=type(exc).__name__,
                error=_safe_error(exc),
                logical_requests=guard.logical_requests,
                physical_opens=guard.physical_opens,
                physical_file_passes=0 if reader is None else reader.stats.physical_file_passes,
                label_loads=0 if reader is None else reader.label_loads,
            )
            write_json(
                destination / "failure.json",
                {
                    "complete": False,
                    "error_type": type(exc).__name__,
                    "error": _safe_error(exc),
                    "peak_rss_bytes": journal.peak_rss_bytes,
                    "peak_disk_bytes": journal.peak_disk_bytes,
                    "elapsed_seconds": time.time() - started,
                },
            )
            guard.fail(_safe_error(exc), integrity=not isinstance(exc, PermissionDenied))
            _quarantine(destination, type(exc).__name__)
        except Exception:
            pass
        raise primary_error
    except Exception as exc:  # noqa: BLE001
        primary_error = exc
        try:
            journal.record(
                "failed",
                error_type=type(exc).__name__,
                error="replay failed",
                logical_requests=guard.logical_requests,
                physical_opens=guard.physical_opens,
                physical_file_passes=0 if reader is None else reader.stats.physical_file_passes,
            )
            write_json(
                destination / "failure.json",
                {
                    "complete": False,
                    "error_type": type(exc).__name__,
                    "error": "replay failed",
                    "peak_rss_bytes": journal.peak_rss_bytes,
                    "peak_disk_bytes": journal.peak_disk_bytes,
                    "elapsed_seconds": time.time() - started,
                },
            )
            guard.fail("replay failed", integrity=True)
            _quarantine(destination, "integrity")
        except Exception:
            pass
        raise IntegrityFailure("replay failed") from primary_error


def run_authorized_replay(*, repo_root: Path) -> dict[str, Any]:
    destination = repo_root / AUTHORIZED_DESTINATION
    if destination.exists() and (destination / "ledger.jsonl").exists():
        raise PermissionDenied("permit restart is rejected")
    return run_replay(
        repo_root=repo_root,
        source_root=repo_root / DOCUMENTED_SAMPLE_LOCATOR,
        destination=destination,
        retained_dir=repo_root / RETAINED_DIR,
        authorization_identity=AUTHORIZATION_ID,
        live=True,
        expected_manifest_sha256=MANIFEST_SHA256,
        expected_fingerprint=M52_FINGERPRINT,
        reconcile_live=True,
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    summary = run_authorized_replay(repo_root=root)
    print(json.dumps({k: summary[k] for k in ("complete", "inventory_digest", "n_partitions", "assessment_dispatches")}, indent=2))


_ = archive_name
_ = os
