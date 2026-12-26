"""Separate M3.6a prepare, delayed stage and delayed assessment operations."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from credit_risk.inventory import sha256_file
from credit_risk.m02_io import write_json
from credit_risk.m13_calendar import launch_month_mapping, launch_spec, update_year_for_scoring_month
from credit_risk.m21_identity import digest_payload
from credit_risk.m31_access import M31Access, is_control_month
from credit_risk.m31_seal import AssessmentSpy, verify_and_release
from credit_risk.m34_access import open_pinned_session
from credit_risk.m36_contract import (
    ASSESS_SUMMARY_FILENAME,
    ASSESS_VERSION,
    BIND_FILENAME,
    CONFIG_FILENAME,
    CONFLICT_NOTES,
    CONTRACT_VERSION,
    DECLARED_LAUNCHES,
    FAILURE_RULES,
    FIT_INDEX_FILENAME,
    PREPARE_SUMMARY_FILENAME,
    PREPARE_VERSION,
    PRIMARY_ALIASES,
    RESOURCE_POLICY,
    SEED,
    STAGE_SUMMARY_FILENAME,
    STAGE_VERSION,
)
from credit_risk.m36_engine import DelayEngineStop, DelayedReplayEngine
from credit_risk.m36_eval import evaluate_verified_delay
from credit_risk.m36_seal import (
    DelaySealError,
    DelaySealIntegrityError,
    IncrementalDelayedSeal,
    verify_delayed_seal,
)
from credit_risk.m36_state import delayed_recipe_key


class DelayRunnerError(Exception):
    """Safe delayed-runner failure. Messages never include row contents."""


class DelayRunnerStop(DelayRunnerError):
    """Integrity, chronology or unclassified failure. Fail closed."""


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


def verify_synthetic_baseline(
    *,
    run_dir: Path,
    reader,
    expected_config_digest: str,
    expected_seal_digest: str,
) -> Any:
    access = M31Access(reader)
    verified = verify_and_release(
        out_dir=Path(run_dir),
        access=access,
        expected_config_digest=expected_config_digest,
        expected_seal_digest=expected_seal_digest,
    )
    if verified.n_unit_records != 129:
        raise DelayRunnerStop("baseline verifier did not cover the original schedule")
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
) -> dict[str, Any]:
    if source_kind != "synthetic":
        raise DelayRunnerError("live source is not authorized in this execution")
    session = open_pinned_session(
        root,
        expected_run_id=expected_run_id,
        source_kind=source_kind,
        include_outcomes=False,
        allow_live=False,
    )
    baseline = verify_synthetic_baseline(
        run_dir=baseline_run_dir,
        reader=session.reader,
        expected_config_digest=expected_baseline_config_digest,
        expected_seal_digest=expected_baseline_seal_digest,
    )
    config = {
        "contract_version": CONTRACT_VERSION,
        "prepare_version": PREPARE_VERSION,
        "run_id": expected_run_id,
        "source_kind": source_kind,
        "recipes": list(PRIMARY_ALIASES),
        "launches": list(DECLARED_LAUNCHES),
        "seed": SEED,
        "failure_rules": FAILURE_RULES,
        "resource_policy": RESOURCE_POLICY,
        "baseline_seal_digest": baseline.seal_digest,
        "baseline_config_digest": baseline.config_digest,
        "input_identity": session.identity,
        "conflict_notes": list(CONFLICT_NOTES),
        "assessment_authorized": False,
    }
    config["content_digest"] = digest_payload({key: value for key, value in config.items() if key != "content_digest"})
    Path(config_out).parent.mkdir(parents=True, exist_ok=True)
    write_json(Path(config_out), config)
    summary = {
        "status": "PREPARED",
        "prepare_version": PREPARE_VERSION,
        "config_digest": config["content_digest"],
        "baseline_seal_digest": baseline.seal_digest,
        "recipes_selected_after_baseline_verification": list(PRIMARY_ALIASES),
        "assessment_called": False,
    }
    write_json(Path(config_out).parent / PREPARE_SUMMARY_FILENAME, summary)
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
) -> dict[str, Any]:
    if source_kind != "synthetic":
        raise DelayRunnerError("live source is not authorized in this execution")
    config = _read_json(Path(config_path), "delayed configuration")
    observed = digest_payload({key: value for key, value in config.items() if key != "content_digest"})
    if config.get("content_digest") != observed or observed != _require_digest(expected_config_digest, "expected delayed configuration digest"):
        raise DelayRunnerStop("delayed configuration digest does not match the independent pin")
    if config.get("run_id") != expected_run_id or config.get("source_kind") != source_kind:
        raise DelayRunnerStop("delayed configuration does not match the requested run")
    if list(config.get("recipes") or []) != list(PRIMARY_ALIASES):
        raise DelayRunnerStop("delayed configuration recipes are outside the extension")
    session = open_pinned_session(
        root,
        expected_run_id=expected_run_id,
        source_kind=source_kind,
        include_outcomes=True,
        allow_live=False,
    )
    baseline = verify_synthetic_baseline(
        run_dir=baseline_run_dir,
        reader=session.reader,
        expected_config_digest=expected_baseline_config_digest,
        expected_seal_digest=expected_baseline_seal_digest,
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
    try:
        last_year = None
        months = []
        seen: set[str] = set()
        for row in launch_month_mapping():
            month = str(row["scoring_month"])
            if month not in seen:
                seen.add(month)
                months.append(month)
        for month in months:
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
            writer.write_month(month=month, rows=rows, book=engine.book)
            engine.release_superseded_fits()
        session.recheck()
        fit_path = output / FIT_INDEX_FILENAME
        write_json(fit_path, {"units": fit_index, "traces": engine.traces, "reconstruction": engine.reconstruction_path})
        seal = writer.finalize(engine.book)
    except (DelayEngineStop, DelaySealError, DelaySealIntegrityError) as exc:
        raise DelayRunnerStop(str(exc)) from exc
    finally:
        session.reader.later_assessment = original  # type: ignore[method-assign]
    if assessment_calls:
        raise DelayRunnerStop("delayed staging called retrospective assessment")
    bind = {
        "stage_version": STAGE_VERSION,
        "config_digest": seal["config_digest"],
        "seal_digest": seal["digest"],
        "baseline_seal_digest": baseline.seal_digest,
        "fit_index_sha256": sha256_file(output / FIT_INDEX_FILENAME),
        "assessment_authorized": False,
        "n_logical_maintenance_rows": seal["n_logical_maintenance_rows"],
    }
    bind["digest"] = digest_payload({key: value for key, value in bind.items() if key != "digest"})
    write_json(output / BIND_FILENAME, bind)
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
    }
    write_json(output / STAGE_SUMMARY_FILENAME, summary)
    return {"seal": seal, "summary": summary, "bind": bind, "baseline": baseline}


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
    if source_kind != "synthetic":
        raise DelayRunnerError("live source is not authorized in this execution")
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
    if bind.get("digest") != observed_bind or observed_bind != _require_digest(expected_delayed_bind_digest, "expected delayed bind digest"):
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
        "assess_version": ASSESS_VERSION,
        "assessment_calls": spy.calls,
        "n_units": evaluation["n_units"],
        "rescored": False,
        "refitted": False,
        "baseline_seal_digest": baseline.seal_digest,
        "delayed_seal_digest": delayed.seal_digest,
    }
    write_json(output / ASSESS_SUMMARY_FILENAME, summary)
    return {"evaluation": evaluation, "summary": summary, "baseline": baseline, "delayed": delayed}
