"""M5.4 reserved evaluation. One authorized assessment, then aggregate reconstruction."""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import resource
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from credit_risk.held_out_evaluation.m51_calendar import RESERVED_MONTHS, assert_plan_table
from credit_risk.held_out_evaluation.m51_contract import PolicySettings
from credit_risk.held_out_evaluation.m52_io import extract_manifest_pins
from credit_risk.held_out_evaluation.m54_contract import (
    AMENDMENT_SHA256,
    AUTHORIZATION_ID,
    AUTHORIZED_DESTINATION,
    AUTHORIZED_REPORT,
    CODE_FILES,
    CONTRACT_VERSION,
    DOCUMENTED_MANIFEST,
    DOCUMENTED_SAMPLE_LOCATOR,
    ELIGIBLE_KEY_INVENTORY,
    EVALUATOR_SETTINGS,
    FIRST33_UPB,
    FOLLOWUP_REQUIRED_THROUGH,
    HANDOFF_DIGEST,
    LIVE_EVALUATION_ENABLED,
    LOGICAL_PLAN_RUN_ID,
    M53_AUTHORIZATION_ID,
    M53_CODE_IDENTITY,
    M53_DESTINATION,
    M53_INVENTORY_DIGEST,
    M53_LEDGER_SHA256,
    M53_RETAINED_DIR,
    MANIFEST_SHA256,
    N_EVALUATION_REQUESTS,
    PRIOR_DESTINATION,
    PRIOR_RETAINED_DIR,
    N_FIRST33_LOANS,
    N_QUARTER_LOANS,
    N_RESERVED_LOANS,
    OPERATIONS,
    PROTOCOL_SHA256,
    QUARTER_UPB,
    REQUIRED_LOGICAL_PLAN_DIGEST,
    RESERVED_UPB,
    RESOURCE_LIMITS,
    RETAINED_DIR,
    IntegrityFailure,
    PermissionDenied,
    ScientificStop,
    digest_payload,
    required_sources,
    settings_fingerprint,
)
from credit_risk.held_out_evaluation.m54_eval import evaluate_month_recipe, load_verified_partition, write_jsonl
from credit_risk.held_out_evaluation.m54_guard import (
    Ledger,
    M54Guard,
    assessment_plan,
    expected_permit,
    request_plan_digest,
    validate_assessment_plan,
)
from credit_risk.held_out_evaluation.m54_io import (
    append_journal,
    load_json,
    sha256_path,
    verify_protocol_pins,
    write_json,
)
from credit_risk.held_out_evaluation.m54_labels import classify_reserved_population
from credit_risk.held_out_evaluation.m54_reader import GuardedEvaluationReader
from credit_risk.held_out_evaluation.m54_verify import verify_m53_code_identity, verify_m53_snapshot
from credit_risk.held_out_evaluation.m53_seal import SealStore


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
    files = {relative: sha256_path(repo_root / relative) for relative in CODE_FILES}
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


def resolve_archive_pins(
    *,
    live: bool,
    source_root: Path,
    repo_root: Path,
    manifest_path: Path | None,
    require_manifest_digest: bool,
    require_complete: bool,
) -> dict[str, str]:
    if live or require_complete:
        manifest_file = manifest_path or (repo_root / DOCUMENTED_MANIFEST)
        manifest = load_json(manifest_file)
        if require_manifest_digest and sha256_path(manifest_file) != MANIFEST_SHA256:
            raise IntegrityFailure("M0.1 manifest digest does not match the pin")
        pins = extract_manifest_pins(manifest)
    else:
        # Reduced synthetic trees remain available only for reserved-key override tests.
        pins = {name: sha256_path(source_root / name) for name in required_sources() if (source_root / name).is_file()}
        if not pins:
            pins = {
                path.name: sha256_path(path)
                for path in sorted(source_root.glob("sample_*.zip"))
            }
        if not pins:
            raise IntegrityFailure("no archives available for pin verification")
    if require_complete and set(pins) != set(required_sources()):
        raise IntegrityFailure("required archive pin is missing")
    if not pins:
        raise IntegrityFailure("required archive pin is missing")
    return dict(pins)


def bind_followup_reader_arguments(
    *,
    pins: dict[str, str],
    reserved: dict[str, str],
    cutoff: str,
    require_complete: bool,
) -> tuple[tuple[str, ...], dict[str, str], str]:
    if not pins:
        raise IntegrityFailure("required archive pin is missing")
    sources = tuple(sorted(pins))
    if require_complete and set(sources) != set(required_sources()):
        raise IntegrityFailure("follow-up sources are not the complete pinned archive set")
    if not reserved:
        raise IntegrityFailure("reserved follow-up requires a validated key set")
    if cutoff != FOLLOWUP_REQUIRED_THROUGH:
        raise IntegrityFailure("follow-up cutoff is not the locked reporting bound")
    return sources, dict(reserved), cutoff


def diagnostic_support_before_opening(destination: Path) -> dict[str, Any]:
    """Identify unsupported auxiliary diagnostics while still blind."""
    retained_bins = destination / "launch_reference_bins.json"
    feature_bins_supported = retained_bins.is_file()
    return {
        "feature_psi_vs_launch_bins": {
            "supported": feature_bins_supported,
            "reason": None
            if feature_bins_supported
            else "launch_reference_bins_not_retained_and_earlier_histories_closed",
        },
        "score_psi_vs_launch_bins": {
            "supported": feature_bins_supported,
            "reason": None
            if feature_bins_supported
            else "launch_reference_bins_not_retained",
        },
        "saved_feature_missingness": {
            "supported": True,
            "fields": ["entry_age", "dti_missing"],
            "source": "sealed_partitions_and_eligible_inventory",
        },
        "ten_predictor_entry_projection_required": False,
        "age_sensitivity": {"supported": True, "source": "sealed_entry_age"},
        "h6": {"supported": True, "source": "sealed_A_based_groups"},
        "mandatory_contrasts": {"supported": True},
    }


def _prelabel_controls(m53_destination: Path, monthly_keys: dict[str, tuple[str, ...]]) -> dict[str, Any]:
    store = SealStore(root=m53_destination / "seal")
    n_reserved = 0
    months = []
    for month in RESERVED_MONTHS:
        path = store.partition_path(month, "RCS-01")
        payload = json.loads(path.read_text(encoding="utf-8"))
        keys = monthly_keys[month]
        if list(payload["keys"]) != list(keys):
            raise IntegrityFailure("prelabel keys do not match the eligible inventory")
        n_reserved += len(keys)
        selected = {
            policy: {
                arm: sum(1 for item in payload["decisions"][policy][arm] if item["selected"])
                for arm in ("F", "C", "R")
            }
            for policy in ("absolute_risk_limit", "fixed_share")
        }
        months.append({"month": month, "n": len(keys), "selected": selected})
        del payload
    return {
        "n_reserved": n_reserved,
        "n_months": len(RESERVED_MONTHS),
        "upb_reserved": RESERVED_UPB,
        "upb_first_33": FIRST33_UPB,
        "upb_final_quarter": QUARTER_UPB,
        "n_first_33": N_FIRST33_LOANS,
        "n_final_quarter": N_QUARTER_LOANS,
        "months": months,
        "outcomes_included": False,
    }


def _load_independent(repo_root: Path):
    path = repo_root / "tests/m54_independent/reconstruct.py"
    spec = importlib.util.spec_from_file_location("m54_independent_reconstruct", path)
    if spec is None or spec.loader is None:
        raise IntegrityFailure("independent reconstructor could not be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = path.read_text(encoding="utf-8")
    if "\nimport credit_risk" in source or "\nfrom credit_risk" in source:
        raise IntegrityFailure("independent reconstructor imports production helpers")
    return module


def run_evaluation(
    *,
    repo_root: Path,
    live: bool,
    source_root: Path | None = None,
    m53_destination: Path | None = None,
    m53_retained: Path | None = None,
    destination: Path | None = None,
    retained_dir: Path | None = None,
    authorization_id: str = AUTHORIZATION_ID,
    expected_inventory: str = M53_INVENTORY_DIGEST,
    expected_key_inventory: str = ELIGIBLE_KEY_INVENTORY,
    reserved_override: dict[str, str] | None = None,
    monthly_keys_override: dict[str, tuple[str, ...]] | None = None,
    skip_live_counts: bool = False,
    manifest_path: Path | None = None,
    require_manifest_digest: bool = True,
    expected_ledger_sha256: str = M53_LEDGER_SHA256,
    synthetic_support: dict[str, Any] | None = None,
) -> dict[str, Any]:
    started = time.time()
    assert_plan_table()
    if LIVE_EVALUATION_ENABLED:
        raise PermissionDenied("global live evaluation flag must remain disabled")
    destination = destination or (repo_root / AUTHORIZED_DESTINATION)
    retained_dir = retained_dir or (repo_root / RETAINED_DIR)
    m53_destination = m53_destination or (repo_root / M53_DESTINATION)
    m53_retained = m53_retained or (repo_root / M53_RETAINED_DIR)
    source_root = source_root or (repo_root / DOCUMENTED_SAMPLE_LOCATOR)
    if live and require_manifest_digest:
        if reserved_override is not None or synthetic_support is not None or skip_live_counts:
            raise PermissionDenied("live evaluation cannot weaken snapshot or inventory checks")
        if destination.resolve() == (repo_root / PRIOR_DESTINATION).resolve():
            raise PermissionDenied("prior evaluation destination cannot be reused")
        if retained_dir.resolve() == (repo_root / PRIOR_RETAINED_DIR).resolve():
            raise PermissionDenied("prior retained evaluation path cannot be reused")
    if destination.exists():
        raise PermissionDenied("evaluation destination is not fresh")
    destination.mkdir(parents=True, exist_ok=False)
    retained_dir.mkdir(parents=True, exist_ok=True)
    journal_path = destination / "progress.jsonl"
    ledger = Ledger(path=destination / "ledger.jsonl")
    guard = M54Guard(run_id=authorization_id, destination=destination, ledger=ledger, allow_live=live)
    peak_rss = _rss_bytes()
    exposure = {"opening_recorded": False, "followup_loads": 0, "outcome_decodes": 0}

    def journal(event: str, **payload: Any) -> None:
        append_journal(journal_path, {"event": event, **payload})

    try:
        pins_docs = verify_protocol_pins(repo_root)
        journal("pins_verified", **pins_docs)
        m53_identity = verify_m53_code_identity(repo_root)
        journal("m53_code_identity", code_identity=m53_identity)
        code_identity = _code_identity(repo_root)
        environment = _environment_identity()
        write_json(
            retained_dir / "code_identity.json",
            {
                "code_identity": code_identity,
                "m53_code_identity": m53_identity,
                "environment": environment,
                "settings_fingerprint": settings_fingerprint(),
                "captured_before_live_inputs": True,
            },
        )
        write_json(retained_dir / "evaluator_settings.json", EVALUATOR_SETTINGS)
        write_json(
            retained_dir / "frozen_operations.json",
            {"operations": list(OPERATIONS), "purposes": ["identity", "outcome_free_verification", "assessment", "aggregate_reconstruction"]},
        )
        capacity = check_capacity(repo_root)
        journal("capacity", **capacity)
        logical_plan = assessment_plan(run_id=LOGICAL_PLAN_RUN_ID)
        logical_digest = request_plan_digest(logical_plan)
        if logical_digest != REQUIRED_LOGICAL_PLAN_DIGEST:
            raise IntegrityFailure("logical 108-request plan digest does not match the original canonicalization")
        plan = assessment_plan(run_id=authorization_id)
        plan_digest = request_plan_digest(plan)
        write_json(
            retained_dir / "inert_assessment_plan.json",
            {
                "n": len(plan),
                "digest": plan_digest,
                "logical_digest": logical_digest,
                "logical_run_id": LOGICAL_PLAN_RUN_ID,
                "requests": [item.coarse() for item in plan],
            },
        )
        permit = expected_permit(
            run_id=authorization_id,
            destination=destination,
            inventory_digest=expected_inventory,
            request_plan_digest=plan_digest,
            amendment_sha256=AMENDMENT_SHA256,
            live=live,
        )
        guard.authorize(permit)
        guard.authorize_operation("verify_protocol_pins")

        reader = GuardedEvaluationReader(guard, source_root, allow_live=live)
        require_complete_pins = live or reserved_override is None
        pins = resolve_archive_pins(
            live=live,
            source_root=source_root,
            repo_root=repo_root,
            manifest_path=manifest_path,
            require_manifest_digest=require_manifest_digest,
            require_complete=require_complete_pins,
        )
        if live:
            archive_pins = pins
            pins = dict(archive_pins)
        reader.hash_archives(pins)

        if reserved_override is None:
            verified = verify_m53_snapshot(
                repo_root=repo_root,
                destination=m53_destination,
                retained=m53_retained,
                expected_inventory=expected_inventory,
                expected_ledger_sha256=expected_ledger_sha256,
                expected_key_inventory=expected_key_inventory,
                synthetic_support=synthetic_support,
            )
            from credit_risk.held_out_evaluation.m54_verify import stream_key_inventory

            inventory = stream_key_inventory(
                m53_destination / "eligible_keys.jsonl",
                expected_digest=expected_key_inventory,
                expected_scoring_n=None
                if synthetic_support is None
                else int(synthetic_support["n_scoring_keys"]),
            )
            monthly_keys = {month: inventory["scoring_keys"][month] for month in RESERVED_MONTHS}
            reserved = inventory["reserved"]
            journal("m53_verified", n_partitions=verified["n_partitions"], outcome_decodes=0)
        else:
            reserved = reserved_override
            monthly_keys = monthly_keys_override or {}
            verified = {"verified": True, "outcome_decodes": 0}
            inventory = {"reserved_n": len(reserved), "digest": expected_key_inventory}

        monthly_key_tuples = {month: tuple(monthly_keys[month]) for month in monthly_keys}
        plan_with_keys = []
        for item in plan:
            keys = monthly_key_tuples.get(str(item.month), ())
            plan_with_keys.append(
                type(item)(
                    purpose=item.purpose,
                    run_id=item.run_id,
                    launch=item.launch,
                    month=item.month,
                    recipe=item.recipe,
                    cutoff=item.cutoff,
                    arms=item.arms,
                    keys=keys,
                )
            )
        checked_digest = validate_assessment_plan(
            plan_with_keys, run_id=authorization_id, monthly_keys=monthly_key_tuples
        )
        if checked_digest != plan_digest:
            raise IntegrityFailure("checked request-plan digest changed")
        write_json(
            retained_dir / "checked_request_plan.json",
            {
                "digest": checked_digest,
                "logical_digest": logical_digest,
                "n": N_EVALUATION_REQUESTS,
                "inventory": expected_inventory,
            },
        )
        support = diagnostic_support_before_opening(m53_retained)
        write_json(destination / "diagnostic_support.json", support)
        if not support["mandatory_contrasts"]["supported"] or not support["age_sensitivity"]["supported"] or not support["h6"]["supported"]:
            raise ScientificStop("a mandatory contrast or support check cannot be supported")
        if reserved_override is None:
            prelabel = _prelabel_controls(m53_destination, monthly_key_tuples)
            if not skip_live_counts and prelabel["n_reserved"] != N_RESERVED_LOANS:
                raise IntegrityFailure("prelabel reserved count does not match")
        else:
            prelabel = {
                "n_reserved": len(reserved),
                "upb_reserved": "synthetic",
                "outcomes_included": False,
            }
        write_json(destination / "prelabel_controls.json", prelabel)
        journal("prelabel_complete", n_reserved=prelabel["n_reserved"], outcome_decodes=guard.outcome_decodes)
        if guard.outcome_decodes != 0:
            raise IntegrityFailure("outcome fields were decoded before opening")
        sources, followup_authorized, followup_cutoff = bind_followup_reader_arguments(
            pins=pins,
            reserved=reserved,
            cutoff=EVALUATION_CUTOFF_FOLLOWUP(),
            require_complete=require_complete_pins,
        )
        if reader.stats.physical_member_opens or reader.followup_loads or guard.outcome_decodes:
            raise IntegrityFailure("a follow-up stream was opened before the irreversible opening")
        journal("reader_arguments_bound", n_sources=len(sources), n_loans=len(followup_authorized), outcome_decodes=0)

        guard.record_opening()
        exposure["opening_recorded"] = True
        journal("opening_recorded", irreversible=True)
        followup = reader.collect_reserved_followup(
            sources,
            authorized=followup_authorized,
            cutoff=followup_cutoff,
        )
        exposure["followup_loads"] = reader.followup_loads
        exposure["outcome_decodes"] = guard.outcome_decodes
        journal(
            "followup_complete",
            physical_passes=reader.stats.physical_file_passes,
            followup_rows=reader.stats.followup_rows_decoded,
            n_loans=len(reserved),
        )
        outcomes = classify_reserved_population(reserved, followup)
        del followup
        n_e = sum(1 for item in outcomes.values() if item["outcome_state"] == "E")
        n_n = sum(1 for item in outcomes.values() if item["outcome_state"] == "N")
        n_u = sum(1 for item in outcomes.values() if item["outcome_state"] == "U")
        n_collision = sum(1 for item in outcomes.values() if item.get("unresolved_collision"))
        write_json(
            destination / "outcome_support.json",
            {
                "n_loans": len(outcomes),
                "n_event": n_e,
                "n_negative": n_n,
                "n_unresolved": n_u,
                "n_collision": n_collision,
                "classified_once": True,
            },
        )

        store = SealStore(root=m53_destination / "seal")
        pins_m53 = load_json(m53_retained / "external_pins.json") if reserved_override is None else None
        monthly_predictive = []
        monthly_decision = []
        monthly_h6 = []
        monthly_age = []
        monthly_collision_pred = []
        monthly_collision_dec = []
        monthly_diagnostics = []
        token = guard.open_plan("assessment", plan)
        consumed = 0
        for item in plan:
            guard.consume_request(item, token)
            consumed += 1
            month = str(item.month)
            recipe = str(item.recipe)
            if reserved_override is None:
                digest = pins_m53["partition_digests"][f"{month}|{recipe}"]
                partition = load_verified_partition(
                    store,
                    month=month,
                    recipe=recipe,
                    expected_digest=digest,
                    expected_keys=monthly_key_tuples[month],
                )
            else:
                path = store.partition_path(month, recipe)
                partition = json.loads(path.read_text(encoding="utf-8"))
            month_outcomes = {key: outcomes[key] for key in partition["keys"]}
            accumulated = evaluate_month_recipe(partition, month_outcomes)
            monthly_predictive.extend(accumulated["predictive"])
            monthly_decision.extend(accumulated["decision"])
            monthly_h6.extend(accumulated["h6"])
            monthly_age.extend(accumulated["age_predictive"])
            monthly_collision_pred.extend(accumulated["collision_predictive"])
            monthly_collision_dec.extend(accumulated["collision_decision"])
            monthly_diagnostics.append(
                {"month": month, "recipe": recipe, "diagnostics": accumulated["diagnostics"]}
            )
            del partition
            peak_rss = max(peak_rss, _rss_bytes())
            journal("month_recipe_complete", month=month, recipe=recipe, n_logical=consumed)
        guard.complete_purpose("assessment")

        aggregates = destination / "aggregates"
        aggregates.mkdir(parents=True, exist_ok=True)
        write_jsonl(aggregates / "monthly_predictive.jsonl", monthly_predictive)
        write_jsonl(aggregates / "monthly_decision.jsonl", monthly_decision)
        write_jsonl(aggregates / "monthly_h6.jsonl", monthly_h6)
        write_jsonl(aggregates / "monthly_age_predictive.jsonl", monthly_age)
        write_jsonl(aggregates / "monthly_collision_predictive.jsonl", monthly_collision_pred)
        write_jsonl(aggregates / "monthly_collision_decision.jsonl", monthly_collision_dec)
        write_json(aggregates / "monthly_diagnostics.json", {"rows": monthly_diagnostics})
        write_json(aggregates / "prelabel_controls.json", prelabel)
        digest_map = {
            name: sha256_path(aggregates / name)
            for name in (
                "monthly_predictive.jsonl",
                "monthly_decision.jsonl",
                "monthly_h6.jsonl",
                "monthly_age_predictive.jsonl",
                "monthly_collision_predictive.jsonl",
                "monthly_collision_decision.jsonl",
                "monthly_diagnostics.json",
                "prelabel_controls.json",
            )
        }
        write_json(destination / "aggregate_seal.json", {"digests": digest_map, "sealed_before_reconstruction": True})
        journal("aggregates_sealed", n_files=len(digest_map))

        independent = _load_independent(repo_root)
        reconstruction = independent.reconstruct_run(aggregates)
        write_json(destination / "independent_reconstruction.json", reconstruction)
        write_json(retained_dir / "independent_reconstruction.json", {"verified": reconstruction.get("verified"), "labels_reopened": False})

        ledger_bytes = (destination / "ledger.jsonl").read_bytes()
        (destination / "ledger_sealed.jsonl").write_bytes(ledger_bytes)
        elapsed = time.time() - started
        summary = {
            "complete": True,
            "contract": CONTRACT_VERSION,
            "authorization_identity": authorization_id,
            "live": live,
            "code_identity": code_identity,
            "m53_code_identity": m53_identity,
            "environment": environment,
            "inventory_digest": expected_inventory,
            "request_plan_digest": checked_digest,
            "logical_plan_digest": logical_digest,
            "n_logical_requests": consumed,
            "n_unique_loans": len(reserved),
            "physical_file_passes": reader.stats.physical_file_passes,
            "physical_opens": reader.stats.physical_member_opens,
            "followup_loads": reader.followup_loads,
            "outcome_decodes": guard.outcome_decodes,
            "n_event": n_e,
            "n_negative": n_n,
            "n_unresolved": n_u,
            "n_collision": n_collision,
            "elapsed_seconds": elapsed,
            "peak_rss_bytes": peak_rss,
            "peak_disk_bytes": _dir_bytes(destination),
            "capacity": capacity,
            "aggregate_digests": digest_map,
            "reconstruction_verified": bool(reconstruction.get("verified")),
            "protocol_sha256": PROTOCOL_SHA256,
            "amendment_sha256": AMENDMENT_SHA256,
            "m53_authorization": M53_AUTHORIZATION_ID,
            "m53_ledger": M53_LEDGER_SHA256,
            "handoff_digest": HANDOFF_DIGEST,
            "policy_fingerprint": PolicySettings().fingerprint(),
        }
        write_json(destination / "run_summary.json", summary)
        write_json(retained_dir / "run_summary.json", {k: v for k, v in summary.items() if k != "environment" or True})
        guard.complete()
        journal("complete", elapsed_seconds=elapsed)
        return summary
    except Exception as exc:
        exposure["outcome_decodes"] = guard.outcome_decodes
        write_json(
            destination / "quarantine.json",
            {
                "failed": True,
                "reason": type(exc).__name__,
                "message": str(exc),
                "exposure": exposure,
                "opening_recorded": guard.opening_recorded,
            },
        )
        journal("failed", reason=type(exc).__name__, opening_recorded=guard.opening_recorded)
        try:
            guard.fail(type(exc).__name__, integrity=isinstance(exc, IntegrityFailure))
        except Exception:
            guard.release()
        raise


def EVALUATION_CUTOFF_FOLLOWUP() -> str:
    return FOLLOWUP_REQUIRED_THROUGH


def run_authorized_evaluation(*, repo_root: Path) -> dict[str, Any]:
    return run_evaluation(repo_root=repo_root, live=True)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    result = run_authorized_evaluation(repo_root=root)
    print(json.dumps({k: result[k] for k in ("complete", "n_logical_requests", "reconstruction_verified")}, indent=2))
    _ = (os, AUTHORIZED_REPORT, _utc_now)
