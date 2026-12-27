"""Separate M3.6 prepare, delayed stage and outcome-free verification."""

from __future__ import annotations

import json
import resource
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from credit_risk.core.inventory import sha256_file
from credit_risk.feasibility.m02_io import write_json
from credit_risk.analytical_dataset.m13_calendar import launch_month_mapping, launch_spec
from credit_risk.temporal_robustness.m36_calendar import launch_period_months
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.predictive_benchmark.m25_manifest import lockfile_fingerprint
from credit_risk.temporal_robustness.m31_access import M31Access, is_control_month
from credit_risk.temporal_robustness.m31_seal import AssessmentSpy, SealIntegrityError, verify_and_release
from credit_risk.temporal_robustness.m34_access import open_pinned_session
from credit_risk.temporal_robustness.m36_contract import (
    ADAPTER_VERSION,
    BIND_FILENAME,
    CONFIG_FILENAME,
    CONFLICT_NOTES,
    CONTRACT_VERSION,
    DECLARED_LAUNCHES,
    DELAYED_LAG_MONTHS,
    DEVELOPMENT_DELAYED_CR_ROWS,
    DEVELOPMENT_LAUNCH_SLOTS,
    DEVELOPMENT_MAINTENANCE_CALENDAR_MONTHS,
    DEVELOPMENT_MAINTENANCE_LAUNCH_MONTHS,
    DEVELOPMENT_ORIGINAL_PARTITIONS,
    DEVELOPMENT_ORIGINAL_ROWS,
    DEVELOPMENT_ORIGINAL_UNITS,
    DEVELOPMENT_SHARED_MAINTENANCE_MONTHS,
    DEVELOPMENT_UPDATE_SLOTS,
    LIVE_LAUNCH_MEMBERSHIPS,
    EXTENSION_CODE_FILES,
    FAILURE_RULES,
    FIT_INDEX_FILENAME,
    PREPARE_SUMMARY_FILENAME,
    PREPARE_VERSION,
    PRIMARY_ALIASES,
    PRIMARY_CODE_FILES,
    RESOURCE_POLICY,
    SEED,
    SOURCE_LIVE,
    SOURCE_SYNTHETIC,
    STAGE_SUMMARY_FILENAME,
    STAGE_VERSION,
    VERIFY_SUMMARY_FILENAME,
    VERIFY_VERSION,
)
from credit_risk.temporal_robustness.m36_engine import DelayEngineStop, DelayedReplayEngine
from credit_risk.temporal_robustness.m36_eval import evaluate_verified_delay
from credit_risk.temporal_robustness.m36_identity import (
    DelayIdentityError,
    count_verified_baseline_rows,
    reconcile_launch_state,
    reconcile_scored_month,
)
from credit_risk.temporal_robustness.m36_seal import (
    DelaySealError,
    DelaySealIntegrityError,
    IncrementalDelayedSeal,
    consume_delayed_partition,
    verify_delayed_seal,
)
from credit_risk.temporal_robustness.m36_state import delayed_recipe_key


class DelayRunnerError(Exception):
    """Safe delayed-runner failure. Messages never include row contents."""


class DelayRunnerStop(DelayRunnerError):
    """Integrity, chronology or unclassified failure. Fail closed."""


def detect_code_root() -> Path:
    return Path(__file__).resolve().parents[3]


def peak_rss_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(usage)
    return int(usage) * 1024


def directory_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _require_digest(value: Any, label: str) -> str:
    token = str(value or "").strip().lower()
    if len(token) != 64 or any(char not in "0123456789abcdef" for char in token):
        raise DelayRunnerError(f"{label} is missing or malformed")
    return token


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise DelayRunnerError(f"{label} is missing")
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as extra:
        raise DelayRunnerError(f"{label} is not valid JSON") from extra
    if not isinstance(payload, dict):
        raise DelayRunnerError(f"{label} must be a JSON object")
    return payload


def _fingerprints(code_root: Path, files: tuple[str, ...]) -> dict[str, str]:
    observed = {}
    for relative in files:
        path = code_root / relative
        if not path.is_file():
            raise DelayRunnerError(f"implementation file is missing: {relative}")
        observed[relative] = sha256_file(path)
    return observed


def execution_fingerprints(code_root: Path | None = None) -> dict[str, Any]:
    root = detect_code_root() if code_root is None else Path(code_root).resolve()
    return {
        "primary_code_fingerprints": _fingerprints(root, PRIMARY_CODE_FILES),
        "extension_code_fingerprints": _fingerprints(root, EXTENSION_CODE_FILES),
        "lockfile_fingerprint": lockfile_fingerprint(root),
    }


def _require_fresh_path(path: Path, label: str) -> Path:
    output = Path(path)
    if output.exists():
        raise DelayRunnerError(f"{label} already exists")
    return output


def _require_live_baseline_links(
    *,
    kind: str,
    prepared: Mapping[str, Any] | None,
    fingerprints: Mapping[str, Any],
    expected_handoff_digest: str | None,
    expected_lockfile_digest: str | None,
    session_identity: Mapping[str, Any] | None = None,
) -> None:
    if kind != SOURCE_LIVE:
        return
    if expected_handoff_digest is None or expected_lockfile_digest is None:
        raise DelayRunnerError("live delayed execution requires independent handoff and lockfile pins")
    if not isinstance(prepared, dict):
        raise DelayRunnerStop("live delayed execution requires the retained baseline prepared configuration")
    if prepared.get("handoff_digest") != _require_digest(expected_handoff_digest, "expected M2.6 handoff digest"):
        raise DelayRunnerStop("baseline prepared configuration is not bound to the independent handoff pin")
    lockfile = _require_digest(expected_lockfile_digest, "expected lockfile digest")
    if fingerprints["lockfile_fingerprint"] != lockfile or prepared.get("lockfile_fingerprint") != lockfile:
        raise DelayRunnerStop("lockfile fingerprint does not match the independent pin")
    identity = prepared.get("input_identity") or {}
    if identity.get("run_id") and identity.get("run_id") != prepared.get("run_id"):
        raise DelayRunnerStop("baseline prepared configuration input identity is inconsistent")
    if session_identity is not None:
        for field in ("run_id", "candidate_sha256", "feature_sha256", "outcome_sha256", "identity_digest"):
            if identity.get(field) and identity.get(field) != session_identity.get(field):
                raise DelayRunnerStop("baseline prepared configuration input identity does not match the pinned reader")


def _require_source(source_kind: str, *, allow_live: bool) -> str:
    kind = str(source_kind or "").strip()
    if kind not in {SOURCE_SYNTHETIC, SOURCE_LIVE}:
        raise DelayRunnerError("source kind must be declared explicitly")
    if kind == SOURCE_LIVE and not allow_live:
        raise DelayRunnerError("live source is not authorized in this execution")
    return kind


def _verify_baseline_bind(run_dir: Path, expected_digest: str | None) -> dict[str, Any] | None:
    path = Path(run_dir) / "stage_bind.json"
    if expected_digest is None and not path.is_file():
        return None
    payload = _read_json(path, "baseline stage bind")
    observed = digest_payload({key: value for key, value in payload.items() if key != "digest"})
    if payload.get("digest") != observed:
        raise DelayRunnerStop("baseline stage bind digest does not match the bind body")
    if expected_digest is not None and observed != _require_digest(expected_digest, "expected baseline bind digest"):
        raise DelayRunnerStop("baseline stage bind digest does not match the independent pin")
    return payload


def verify_baseline(
    *,
    run_dir: Path,
    reader,
    expected_config_digest: str,
    expected_seal_digest: str,
    expected_bind_digest: str | None = None,
    expected_prepared_config_digest: str | None = None,
    prepared_config_path: Path | None = None,
    require_live_completeness: bool = False,
) -> Any:
    access = M31Access(reader)
    try:
        verified = verify_and_release(
            out_dir=Path(run_dir),
            access=access,
            expected_config_digest=expected_config_digest,
            expected_seal_digest=expected_seal_digest,
        )
    except SealIntegrityError as exc:
        raise DelayRunnerStop(str(exc)) from exc
    if verified.n_unit_records != 129 or verified.n_payload_files != 129:
        raise DelayRunnerStop("baseline verifier did not cover the original schedule")
    seal = _read_json(Path(run_dir) / "replay_seal.json", "baseline seal")
    units = {(int(item["launch"]), str(item["recipe"])) for item in seal.get("expected_units") or []}
    if len(units) != DEVELOPMENT_ORIGINAL_UNITS or not any(recipe == "LIN-01" for _launch, recipe in units):
        raise DelayRunnerStop("baseline verifier did not cover the original 16 units")
    bind = _verify_baseline_bind(Path(run_dir), expected_bind_digest)
    if bind is not None:
        if bind.get("seal_digest") != verified.seal_digest or bind.get("config_digest") != verified.config_digest:
            raise DelayRunnerStop("baseline stage bind is not linked to the verified seal")
        if expected_prepared_config_digest is not None and bind.get("prepared_config_digest") != _require_digest(
            expected_prepared_config_digest, "expected baseline prepared configuration digest"
        ):
            raise DelayRunnerStop("baseline stage bind is not linked to the prepared configuration pin")
    prepared = None
    if prepared_config_path is not None:
        prepared = _read_json(Path(prepared_config_path), "baseline prepared configuration")
        observed = digest_payload({key: value for key, value in prepared.items() if key != "content_digest"})
        expected_prepared = _require_digest(
            expected_prepared_config_digest, "expected baseline prepared configuration digest"
        )
        if prepared.get("content_digest") != observed or observed != expected_prepared:
            raise DelayRunnerStop("baseline prepared configuration digest does not match the independent pin")
    if require_live_completeness:
        n_rows = count_verified_baseline_rows(verified)
        if n_rows != DEVELOPMENT_ORIGINAL_ROWS:
            raise DelayRunnerStop("baseline sealed row count does not match the original completeness pin")
        if verified.n_payload_files != DEVELOPMENT_ORIGINAL_PARTITIONS:
            raise DelayRunnerStop("baseline partition count does not match the original completeness pin")
    return verified, prepared


def verify_synthetic_baseline(
    *,
    run_dir: Path,
    reader,
    expected_config_digest: str,
    expected_seal_digest: str,
) -> Any:
    verified, _prepared = verify_baseline(
        run_dir=run_dir,
        reader=reader,
        expected_config_digest=expected_config_digest,
        expected_seal_digest=expected_seal_digest,
    )
    return verified


def prepare_delayed(
    *,
    root: Path,
    expected_run_id: str,
    source_kind: str,
    baseline_run_dir: Path,
    expected_baseline_config_digest: str,
    expected_baseline_seal_digest: str,
    config_out: Path,
    allow_live: bool = False,
    expected_baseline_prepared_config_digest: str | None = None,
    expected_baseline_bind_digest: str | None = None,
    baseline_prepared_config_path: Path | None = None,
    expected_handoff_digest: str | None = None,
    expected_lockfile_digest: str | None = None,
    code_root: Path | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    kind = _require_source(source_kind, allow_live=allow_live)
    output = _require_fresh_path(config_out, "delayed configuration output")
    session = open_pinned_session(
        root,
        expected_run_id=expected_run_id,
        source_kind=kind,
        include_outcomes=False,
        allow_live=allow_live,
    )
    assessment_calls = 0
    original = session.reader.later_assessment

    def _blocked(request):
        nonlocal assessment_calls
        assessment_calls += 1
        raise DelayRunnerStop("delayed preparation must not call retrospective assessment")

    session.reader.later_assessment = _blocked  # type: ignore[method-assign]
    try:
        baseline, prepared = verify_baseline(
            run_dir=baseline_run_dir,
            reader=session.reader,
            expected_config_digest=expected_baseline_config_digest,
            expected_seal_digest=expected_baseline_seal_digest,
            expected_bind_digest=expected_baseline_bind_digest,
            expected_prepared_config_digest=expected_baseline_prepared_config_digest,
            prepared_config_path=baseline_prepared_config_path,
            require_live_completeness=kind == SOURCE_LIVE,
        )
        fingerprints = execution_fingerprints(code_root)
        _require_live_baseline_links(
            kind=kind,
            prepared=prepared,
            fingerprints=fingerprints,
            expected_handoff_digest=expected_handoff_digest,
            expected_lockfile_digest=expected_lockfile_digest,
            session_identity=session.identity,
        )
        config = {
            "contract_version": CONTRACT_VERSION,
            "prepare_version": PREPARE_VERSION,
            "adapter_version": ADAPTER_VERSION,
            "run_id": expected_run_id,
            "source_kind": kind,
            "recipes": list(PRIMARY_ALIASES),
            "launches": list(DECLARED_LAUNCHES),
            "seed": SEED,
            "delayed_lag_months": DELAYED_LAG_MONTHS,
            "failure_rules": FAILURE_RULES,
            "resource_policy": RESOURCE_POLICY,
            "baseline_seal_digest": baseline.seal_digest,
            "baseline_config_digest": baseline.config_digest,
            "baseline_prepared_config_digest": expected_baseline_prepared_config_digest,
            "baseline_bind_digest": expected_baseline_bind_digest,
            "baseline_handoff_digest": expected_handoff_digest,
            "baseline_lockfile_digest": expected_lockfile_digest,
            "input_identity": session.identity,
            "conflict_notes": list(CONFLICT_NOTES),
            "assessment_authorized": False,
            **fingerprints,
        }
        config["content_digest"] = digest_payload({key: value for key, value in config.items() if key != "content_digest"})
        output.parent.mkdir(parents=True, exist_ok=True)
        write_json(output, config)
        summary = {
            "status": "PREPARED",
            "prepare_version": PREPARE_VERSION,
            "config_digest": config["content_digest"],
            "baseline_seal_digest": baseline.seal_digest,
            "recipes_selected_after_baseline_verification": list(PRIMARY_ALIASES),
            "assessment_called": False,
            "elapsed_seconds": time.perf_counter() - started,
            "peak_rss_bytes": peak_rss_bytes(),
        }
        write_json(output.parent / PREPARE_SUMMARY_FILENAME, summary)
        session.recheck()
    finally:
        session.reader.later_assessment = original  # type: ignore[method-assign]
    if assessment_calls:
        raise DelayRunnerStop("delayed preparation called retrospective assessment")
    return {"config": config, "summary": summary, "baseline": baseline}


def stage_delayed(
    *,
    root: Path,
    expected_run_id: str,
    source_kind: str,
    config_path: Path,
    expected_config_digest: str,
    baseline_run_dir: Path,
    expected_baseline_config_digest: str,
    expected_baseline_seal_digest: str,
    out_dir: Path,
    allow_live: bool = False,
    expected_baseline_prepared_config_digest: str | None = None,
    expected_baseline_bind_digest: str | None = None,
    baseline_prepared_config_path: Path | None = None,
    expected_handoff_digest: str | None = None,
    expected_lockfile_digest: str | None = None,
    interrupt_after_months: int | None = None,
    code_root: Path | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    kind = _require_source(source_kind, allow_live=allow_live)
    config = _read_json(Path(config_path), "delayed configuration")
    observed = digest_payload({key: value for key, value in config.items() if key != "content_digest"})
    if config.get("content_digest") != observed or observed != _require_digest(
        expected_config_digest, "expected delayed configuration digest"
    ):
        raise DelayRunnerStop("delayed configuration digest does not match the independent pin")
    if config.get("run_id") != expected_run_id or config.get("source_kind") != kind:
        raise DelayRunnerStop("delayed configuration does not match the requested run")
    if list(config.get("recipes") or []) != list(PRIMARY_ALIASES):
        raise DelayRunnerStop("delayed configuration recipes are outside the extension")
    if int(config.get("delayed_lag_months") or 0) != DELAYED_LAG_MONTHS:
        raise DelayRunnerStop("delayed configuration lag is not the declared extension lag")
    fingerprints = execution_fingerprints(code_root)
    if config.get("extension_code_fingerprints") != fingerprints["extension_code_fingerprints"]:
        raise DelayRunnerStop("delayed configuration extension fingerprints are stale")
    if config.get("primary_code_fingerprints") != fingerprints["primary_code_fingerprints"]:
        raise DelayRunnerStop("delayed configuration primary fingerprints are stale")
    if config.get("lockfile_fingerprint") != fingerprints["lockfile_fingerprint"]:
        raise DelayRunnerStop("delayed configuration lockfile fingerprint is stale")
    if kind == SOURCE_LIVE:
        if config.get("baseline_handoff_digest") != _require_digest(
            expected_handoff_digest, "expected M2.6 handoff digest"
        ):
            raise DelayRunnerStop("delayed configuration is not bound to the independent handoff pin")
        if config.get("baseline_lockfile_digest") != _require_digest(
            expected_lockfile_digest, "expected lockfile digest"
        ):
            raise DelayRunnerStop("delayed configuration is not bound to the independent lockfile pin")
    session = open_pinned_session(
        root,
        expected_run_id=expected_run_id,
        source_kind=kind,
        include_outcomes=True,
        allow_live=allow_live,
    )
    baseline, prepared = verify_baseline(
        run_dir=baseline_run_dir,
        reader=session.reader,
        expected_config_digest=expected_baseline_config_digest,
        expected_seal_digest=expected_baseline_seal_digest,
        expected_bind_digest=expected_baseline_bind_digest,
        expected_prepared_config_digest=expected_baseline_prepared_config_digest,
        prepared_config_path=baseline_prepared_config_path,
        require_live_completeness=kind == SOURCE_LIVE,
    )
    _require_live_baseline_links(
        kind=kind,
        prepared=prepared,
        fingerprints=fingerprints,
        expected_handoff_digest=expected_handoff_digest,
        expected_lockfile_digest=expected_lockfile_digest,
        session_identity=session.identity,
    )
    if baseline.seal_digest != config.get("baseline_seal_digest"):
        raise DelayRunnerStop("prepared delayed configuration is not bound to the verified baseline")
    output = Path(out_dir)
    access = M31Access(session.reader)
    writer = IncrementalDelayedSeal(
        out_dir=output,
        access=access,
        config={key: value for key, value in config.items() if key != "content_digest"},
        baseline=baseline,
        baseline_seal_digest=baseline.seal_digest,
    )
    engine = DelayedReplayEngine(session.reader, expected_run_id=expected_run_id)
    assessment_calls = 0
    original = session.reader.later_assessment

    def _blocked(request):
        nonlocal assessment_calls
        assessment_calls += 1
        raise DelayRunnerStop("delayed staging must not call retrospective assessment")

    session.reader.later_assessment = _blocked  # type: ignore[method-assign]
    fit_index = []
    identity_months = []
    state_checks = []
    n_skips = 0
    n_gaps = 0
    try:
        last_year = None
        months = []
        seen: set[str] = set()
        for row in launch_month_mapping():
            month = str(row["scoring_month"])
            if month not in seen:
                seen.add(month)
                months.append(month)
        for index, month in enumerate(months):
            year = int(month[:4])
            if last_year != year:
                for launch in DECLARED_LAUNCHES:
                    if year not in launch_spec(launch).updates:
                        continue
                    for recipe in PRIMARY_ALIASES:
                        if year == launch:
                            engine.launch_unit(launch=launch, recipe=recipe)
                        else:
                            key = delayed_recipe_key(launch, recipe)
                            if key in engine.book.units and engine.book.unit(key).supported:
                                engine.update_unit(launch=launch, recipe=recipe, scheduled_year=year)
                        state = engine.book.unit(delayed_recipe_key(launch, recipe))
                        if not state.supported and year == launch:
                            n_gaps += 1
                        if state.supported and year != launch and state.history and not state.history[-1].accepted:
                            n_skips += 1
                        state_checks.append(
                            reconcile_launch_state(
                                book=engine.book,
                                baseline=baseline,
                                launch=launch,
                                recipe=recipe,
                                scheduled_year=year,
                            )
                        )
                        fit_index.append(
                            {
                                "launch": launch,
                                "recipe": recipe,
                                "scheduled_year": year,
                                "supported": state.supported,
                                "window_year": year if year == launch else year - 1,
                            }
                        )
                engine.release_superseded_fits()
                last_year = year
            rows = []
            launches = sorted({int(item["launch"]) for item in launch_month_mapping() if item["scoring_month"] == month})
            for launch in launches:
                if is_control_month(launch, month):
                    continue
                pool = engine.current_pool(launch=launch, scoring_month=month)
                for recipe in PRIMARY_ALIASES:
                    key = delayed_recipe_key(launch, recipe)
                    if key not in engine.book.units:
                        raise DelayRunnerStop("scoring month is missing a delayed unit")
                    rows.extend(
                        engine.score_month(
                            launch=launch,
                            recipe=recipe,
                            scoring_month=month,
                            pool_identity=pool,
                        )
                    )
            identity_months.append(
                reconcile_scored_month(
                    baseline=baseline,
                    access=access,
                    month=month,
                    delayed_rows=rows,
                    book=engine.book,
                )
            )
            writer.write_month(month=month, rows=rows, book=engine.book)
            engine.release_superseded_fits()
            if interrupt_after_months is not None and index + 1 >= interrupt_after_months:
                raise DelayRunnerStop("injected delayed staging interruption")
        session.recheck()
        if n_gaps or n_skips:
            raise DelayRunnerStop("unexpected delayed skip or gap requires investigation before sealing")
        fit_path = output / FIT_INDEX_FILENAME
        write_json(
            fit_path,
            {
                "units": fit_index,
                "traces": engine.traces,
                "reconstruction": engine.reconstruction_path,
                "state_checks": state_checks,
                "identity_months": identity_months,
            },
        )
        seal = writer.finalize(engine.book)
        memberships = {
            launch: {"months_13_24": 0, "months_25_onward": 0, "total": 0, "delayed_rows": 0}
            for launch in DECLARED_LAUNCHES
        }
        maintenance_launch_months = 0
        maintenance_calendar_months = 0
        shared_maintenance_months = 0
        for item in identity_months:
            month_memberships = item.get("memberships") or {}
            if month_memberships:
                maintenance_calendar_months += 1
                maintenance_launch_months += len(month_memberships)
                if len(month_memberships) > 1:
                    shared_maintenance_months += 1
            for launch_text, count in month_memberships.items():
                launch = int(launch_text)
                periods = launch_period_months(launch)
                memberships[launch]["total"] += int(count)
                if item["decision_month"] in periods["months_13_24"]:
                    memberships[launch]["months_13_24"] += int(count)
                else:
                    memberships[launch]["months_25_onward"] += int(count)
        for launch in DECLARED_LAUNCHES:
            memberships[launch]["delayed_rows"] = (
                memberships[launch]["total"] * len(PRIMARY_ALIASES) * 2
            )
        n_launch_slots = sum(1 for item in engine.traces if item.get("event") == "shared_launch")
        n_update_slots = sum(1 for item in engine.traces if item.get("event") == "accepted_update")
        if kind == SOURCE_LIVE:
            if int(seal["n_logical_maintenance_rows"]) != DEVELOPMENT_DELAYED_CR_ROWS:
                raise DelayRunnerStop("delayed sealed row count does not match the development completeness pin")
            if n_launch_slots != DEVELOPMENT_LAUNCH_SLOTS or n_update_slots != DEVELOPMENT_UPDATE_SLOTS:
                raise DelayRunnerStop("delayed reconstruction slot count does not match the development completeness pin")
            if (
                maintenance_launch_months != DEVELOPMENT_MAINTENANCE_LAUNCH_MONTHS
                or maintenance_calendar_months != DEVELOPMENT_MAINTENANCE_CALENDAR_MONTHS
                or shared_maintenance_months != DEVELOPMENT_SHARED_MAINTENANCE_MONTHS
            ):
                raise DelayRunnerStop("delayed maintenance month counts do not match the development completeness pin")
            for launch, expected in LIVE_LAUNCH_MEMBERSHIPS.items():
                observed = memberships[launch]
                if any(observed[key] != expected[key] for key in expected):
                    raise DelayRunnerStop("delayed launch memberships do not match the development completeness pin")
    except (DelayEngineStop, DelaySealError, DelaySealIntegrityError, DelayIdentityError, DelayRunnerStop) as exc:
        writer.abort()
        raise DelayRunnerStop(str(exc)) from exc
    except Exception:
        writer.abort()
        raise
    finally:
        session.reader.later_assessment = original  # type: ignore[method-assign]
    if assessment_calls:
        writer.abort()
        raise DelayRunnerStop("delayed staging called retrospective assessment")
    bind = {
        "stage_version": STAGE_VERSION,
        "config_digest": seal["config_digest"],
        "seal_digest": seal["digest"],
        "baseline_seal_digest": baseline.seal_digest,
        "fit_index_sha256": sha256_file(output / FIT_INDEX_FILENAME),
        "assessment_authorized": False,
        "n_logical_maintenance_rows": seal["n_logical_maintenance_rows"],
        "extension_code_fingerprints": fingerprints["extension_code_fingerprints"],
    }
    bind["digest"] = digest_payload({key: value for key, value in bind.items() if key != "digest"})
    write_json(output / BIND_FILENAME, bind)
    traces = engine.traces
    summary = {
        "status": "SEALED FOR DELAYED ASSESSMENT REVIEW",
        "seal_digest": seal["digest"],
        "config_digest": seal["config_digest"],
        "stage_bind_digest": bind["digest"],
        "baseline_seal_digest": baseline.seal_digest,
        "n_logical_maintenance_rows": seal["n_logical_maintenance_rows"],
        "assessment_called": False,
        "reconstruction_path": engine.reconstruction_path,
        "memory": engine.memory.snapshot(),
        "n_launch_slots": n_launch_slots,
        "n_update_slots": n_update_slots,
        "n_logical_reconstruction_requests": n_launch_slots + n_update_slots,
        "n_observed_reconstructions": engine.memory.reconstructed_fits,
        "memberships": {str(launch): values for launch, values in memberships.items()},
        "maintenance_launch_months": maintenance_launch_months,
        "maintenance_calendar_months": maintenance_calendar_months,
        "shared_maintenance_months": shared_maintenance_months,
        "n_skips": n_skips,
        "n_gaps": n_gaps,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_rss_bytes": peak_rss_bytes(),
        "disk_bytes": directory_bytes(output),
    }
    write_json(output / STAGE_SUMMARY_FILENAME, summary)
    return {"seal": seal, "summary": summary, "bind": bind, "baseline": baseline}


def verify_delayed_stage(
    *,
    root: Path,
    expected_run_id: str,
    source_kind: str,
    delayed_config_path: Path,
    expected_delayed_config_digest: str,
    delayed_run_dir: Path,
    expected_delayed_seal_digest: str,
    expected_delayed_bind_digest: str,
    baseline_run_dir: Path,
    expected_baseline_config_digest: str,
    expected_baseline_seal_digest: str,
    allow_live: bool = False,
    expected_baseline_prepared_config_digest: str | None = None,
    expected_baseline_bind_digest: str | None = None,
    baseline_prepared_config_path: Path | None = None,
    expected_handoff_digest: str | None = None,
    expected_lockfile_digest: str | None = None,
    verify_out: Path | None = None,
    code_root: Path | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    kind = _require_source(source_kind, allow_live=allow_live)
    if verify_out is not None:
        _require_fresh_path(verify_out, "delayed verification output")
    session = open_pinned_session(
        root,
        expected_run_id=expected_run_id,
        source_kind=kind,
        include_outcomes=False,
        allow_live=allow_live,
    )
    assessment_calls = 0
    original = session.reader.later_assessment

    def _blocked(request):
        nonlocal assessment_calls
        assessment_calls += 1
        raise DelayRunnerStop("outcome-free verification must not call retrospective assessment")

    session.reader.later_assessment = _blocked  # type: ignore[method-assign]
    try:
        fingerprints = execution_fingerprints(code_root)
        access = M31Access(session.reader)
        baseline, prepared = verify_baseline(
            run_dir=baseline_run_dir,
            reader=session.reader,
            expected_config_digest=expected_baseline_config_digest,
            expected_seal_digest=expected_baseline_seal_digest,
            expected_bind_digest=expected_baseline_bind_digest,
            expected_prepared_config_digest=expected_baseline_prepared_config_digest,
            prepared_config_path=baseline_prepared_config_path,
            require_live_completeness=kind == SOURCE_LIVE,
        )
        _require_live_baseline_links(
            kind=kind,
            prepared=prepared,
            fingerprints=fingerprints,
            expected_handoff_digest=expected_handoff_digest,
            expected_lockfile_digest=expected_lockfile_digest,
            session_identity=session.identity,
        )
        delayed = verify_delayed_seal(
            out_dir=Path(delayed_run_dir),
            access=access,
            expected_config_digest=expected_delayed_config_digest,
            expected_seal_digest=expected_delayed_seal_digest,
            expected_baseline_seal_digest=expected_baseline_seal_digest,
            baseline=baseline,
        )
        bind = _read_json(Path(delayed_run_dir) / BIND_FILENAME, "delayed stage bind")
        observed_bind = digest_payload({key: value for key, value in bind.items() if key != "digest"})
        if bind.get("digest") != observed_bind or observed_bind != _require_digest(
            expected_delayed_bind_digest, "expected delayed bind digest"
        ):
            raise DelayRunnerStop("delayed stage bind digest does not match the independent pin")
        if bind.get("seal_digest") != delayed.seal_digest or bind.get("config_digest") != delayed.config_digest:
            raise DelayRunnerStop("delayed stage bind is not linked to the verified seal")
        if bind.get("baseline_seal_digest") != baseline.seal_digest:
            raise DelayRunnerStop("delayed stage bind is not linked to the original seal identity")
        config = _read_json(Path(delayed_config_path), "delayed configuration")
        observed_config = digest_payload({key: value for key, value in config.items() if key != "content_digest"})
        if config.get("content_digest") != observed_config or observed_config != _require_digest(
            expected_delayed_config_digest, "expected delayed configuration digest"
        ):
            raise DelayRunnerStop("delayed configuration digest does not match the independent pin")
        if config.get("run_id") != expected_run_id or config.get("source_kind") != kind:
            raise DelayRunnerStop("delayed configuration does not match the requested run")
        if list(config.get("recipes") or []) != list(PRIMARY_ALIASES):
            raise DelayRunnerStop("delayed configuration recipes are outside the extension")
        if int(config.get("delayed_lag_months") or 0) != DELAYED_LAG_MONTHS:
            raise DelayRunnerStop("delayed configuration lag is not the declared extension lag")
        if config.get("extension_code_fingerprints") != fingerprints["extension_code_fingerprints"]:
            raise DelayRunnerStop("delayed configuration extension fingerprints are stale")
        if config.get("primary_code_fingerprints") != fingerprints["primary_code_fingerprints"]:
            raise DelayRunnerStop("delayed configuration primary fingerprints are stale")
        if config.get("lockfile_fingerprint") != fingerprints["lockfile_fingerprint"]:
            raise DelayRunnerStop("delayed configuration lockfile fingerprint is stale")
        if config.get("baseline_seal_digest") != baseline.seal_digest:
            raise DelayRunnerStop("delayed configuration is not bound to the original seal identity")
        first_month = next(
            str(row["scoring_month"])
            for row in launch_month_mapping()
            if not is_control_month(int(row["launch"]), str(row["scoring_month"]))
        )
        delayed_rows = consume_delayed_partition(delayed, first_month)
        baseline_rows = consume_verified_partition_safe(baseline, first_month)
        if kind == SOURCE_LIVE and delayed.n_logical_maintenance_rows != DEVELOPMENT_DELAYED_CR_ROWS:
            raise DelayRunnerStop("delayed sealed row count does not match the development completeness pin")
        session.recheck()
    finally:
        session.reader.later_assessment = original  # type: ignore[method-assign]
    if assessment_calls:
        raise DelayRunnerStop("outcome-free verification called retrospective assessment")
    summary = {
        "status": "VERIFIED FOR DELAYED ASSESSMENT REVIEW",
        "verify_version": VERIFY_VERSION,
        "baseline_seal_digest": baseline.seal_digest,
        "delayed_seal_digest": delayed.seal_digest,
        "delayed_config_digest": delayed.config_digest,
        "delayed_bind_digest": observed_bind,
        "n_logical_maintenance_rows": delayed.n_logical_maintenance_rows,
        "consumed_delayed_rows": len(delayed_rows),
        "consumed_baseline_rows": len(baseline_rows),
        "assessment_called": False,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_rss_bytes": peak_rss_bytes(),
    }
    if verify_out is not None:
        Path(verify_out).parent.mkdir(parents=True, exist_ok=True)
        write_json(Path(verify_out), summary)
    return {"summary": summary, "baseline": baseline, "delayed": delayed}


def consume_verified_partition_safe(baseline, month: str):
    from credit_risk.temporal_robustness.m31_seal import consume_verified_partition

    return consume_verified_partition(baseline, month)


def verify_and_assess_delayed(
    *,
    root: Path,
    expected_run_id: str,
    source_kind: str,
    delayed_config_path: Path,
    expected_delayed_config_digest: str,
    delayed_run_dir: Path,
    expected_delayed_seal_digest: str,
    expected_delayed_bind_digest: str,
    baseline_run_dir: Path,
    expected_baseline_config_digest: str,
    expected_baseline_seal_digest: str,
    assess_out: Path,
) -> dict[str, Any]:
    if source_kind != SOURCE_SYNTHETIC:
        raise DelayRunnerError("live assessment is not authorized in this execution")
    session = open_pinned_session(
        root,
        expected_run_id=expected_run_id,
        source_kind=source_kind,
        include_outcomes=True,
        allow_live=False,
    )
    access = M31Access(session.reader)
    baseline = verify_synthetic_baseline(
        run_dir=baseline_run_dir,
        reader=session.reader,
        expected_config_digest=expected_baseline_config_digest,
        expected_seal_digest=expected_baseline_seal_digest,
    )
    delayed = verify_delayed_seal(
        out_dir=Path(delayed_run_dir),
        access=access,
        expected_config_digest=expected_delayed_config_digest,
        expected_seal_digest=expected_delayed_seal_digest,
        expected_baseline_seal_digest=expected_baseline_seal_digest,
        baseline=baseline,
    )
    bind = _read_json(Path(delayed_run_dir) / BIND_FILENAME, "delayed stage bind")
    observed_bind = digest_payload({key: value for key, value in bind.items() if key != "digest"})
    if bind.get("digest") != observed_bind or observed_bind != _require_digest(
        expected_delayed_bind_digest, "expected delayed bind digest"
    ):
        raise DelayRunnerStop("delayed stage bind digest does not match the independent pin")
    output = Path(assess_out)
    if output.exists() and any(output.iterdir()):
        raise DelayRunnerError("assessment output directory already exists")
    output.mkdir(parents=True, exist_ok=True)
    spy = AssessmentSpy(session.reader)
    evaluation = evaluate_verified_delay(baseline=baseline, delayed=delayed, reader=session.reader, spy=spy)
    session.recheck()
    write_json(output / "evaluation.json", evaluation)
    summary = {
        "status": "ASSESSED",
        "assessment_calls": spy.calls,
        "n_units": evaluation["n_units"],
        "rescored": False,
        "refitted": False,
        "baseline_seal_digest": baseline.seal_digest,
        "delayed_seal_digest": delayed.seal_digest,
    }
    write_json(output / "assessment_summary.json", summary)
    return {"evaluation": evaluation, "summary": summary, "baseline": baseline, "delayed": delayed}
