"""M3.4 development replay runner. Prepare, stage and assess stay separate."""

from __future__ import annotations

import json
import platform
import resource
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from credit_risk.core.inventory import sha256_file
from credit_risk.feasibility.m02_io import write_json
from credit_risk.analytical_dataset.m13_calendar import launch_month_mapping, launch_scoring_months, launch_spec, update_year_for_scoring_month
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.predictive_benchmark.m25_manifest import environment_versions, lockfile_fingerprint
from credit_risk.temporal_robustness.m31_access import M31Access
from credit_risk.temporal_robustness.m31_contract import ALIAS_FAMILY, ALIAS_SPECIFICATION, REPLAY_ALIASES
from credit_risk.temporal_robustness.m31_identity import (
    HandoffExpectations,
    IdentityError,
    IntegrityError,
    RecipeExpectation,
    handoff_digest,
    validate_handoff,
)
from credit_risk.temporal_robustness.m31_seal import (
    AssessmentSpy,
    IncrementalReplaySeal,
    SealError,
    SealIntegrityError,
    consume_verified_partition,
    verify_and_release,
)
from credit_risk.temporal_robustness.m31_state import recipe_key
from credit_risk.temporal_robustness.m32_engine import EngineStop, ReplayEngine
from credit_risk.temporal_robustness.m32_recipes import source_recipe
from credit_risk.temporal_robustness.m33_diagnostics import decision_time_summary, freeze_reference_bins
from credit_risk.temporal_robustness.m33_eval import evaluate_verified_replay
from credit_risk.temporal_robustness.m33_metrics import EvaluationError
from credit_risk.temporal_robustness.m34_access import AccessError, PinnedSession, open_pinned_session
from credit_risk.temporal_robustness.m34_contract import (
    ALIAS_ROLES,
    ASSESS_SUMMARY_FILENAME,
    ASSESS_VERSION,
    CALIBRATION_MONTHS,
    CODE_FILES,
    CONFIG_FILENAME,
    CONFIG_VERSION,
    DECLARED_LAUNCHES,
    ENGINE_VERSION,
    EVALUATION_SETTINGS,
    EVALUATION_VERSION,
    FAILURE_RULES,
    FIT_INDEX_FILENAME,
    HANDOFF_FILENAME,
    HANDOFF_SIDECAR_FILENAME,
    HANDOFF_VERSION,
    MAPPING_SETTINGS_VERSION,
    MAPPING_SOLVER,
    MATURITY_DELAY_MONTHS,
    N_DECLARED_UNITS,
    N_DISTINCT_MONTHS,
    N_INITIAL_SLOTS,
    N_LAUNCH_MONTHS,
    N_LAUNCH_YEAR_SLOTS,
    N_POST_CONTROL_DISTINCT_MONTHS,
    N_POST_CONTROL_SLOTS,
    N_SCHEDULED_SLOTS,
    N_SUBSEQUENT_SLOTS,
    OUTER_ASSESSMENT_CUTOFF,
    PREPARE_SUMMARY_FILENAME,
    PREPARE_VERSION,
    PRIMARY_ALIASES,
    RESOURCE_POLICY,
    RUNNER_VERSION,
    SAFEGUARD_EPS,
    SAFEGUARD_VERSION,
    SEED,
    SENSITIVITY_ALIASES,
    SOURCE_LIVE,
    SOURCE_SYNTHETIC,
    STAGE_SUMMARY_FILENAME,
    STAGE_VERSION,
    TRAIN_MONTHS,
)


class RunnerError(Exception):
    """Safe runner failure. Messages never include row contents."""


class RunnerStop(RunnerError):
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
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def _require_digest(value: Any, label: str) -> str:
    token = str(value or "").strip().lower()
    if len(token) != 64 or any(char not in "0123456789abcdef" for char in token):
        raise RunnerError(f"{label} is missing or malformed")
    return token


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise RunnerError(f"{label} is missing")
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise RunnerError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise RunnerError(f"{label} must be a JSON object")
    return payload


def _code_fingerprints(code_root: Path) -> dict[str, str]:
    fingerprints = {}
    for relative in CODE_FILES:
        path = code_root / relative
        if not path.is_file():
            raise RunnerError(f"implementation file is missing: {relative}")
        fingerprints[relative] = sha256_file(path)
    return fingerprints


def _recipe_expectations_from_handoff_pins(
    pins: Mapping[str, Mapping[str, str]],
) -> tuple[RecipeExpectation, ...]:
    rows = []
    for alias in REPLAY_ALIASES:
        pin = pins.get(alias) or {}
        recipe = source_recipe(alias)
        candidate_id = _require_digest(pin.get("candidate_id"), f"{alias} candidate identity")
        settings_digest = _require_digest(pin.get("settings_digest"), f"{alias} settings digest")
        if settings_digest != str(recipe["settings_digest"]):
            raise RunnerStop("independent recipe settings do not match the frozen source recipe")
        rows.append(
            RecipeExpectation(
                alias=alias,
                role=ALIAS_ROLES[alias],
                family=ALIAS_FAMILY[alias],
                specification=ALIAS_SPECIFICATION[alias],
                candidate_id=candidate_id,
                settings_digest=settings_digest,
            )
        )
    return tuple(rows)


def _unique_scoring_months() -> list[str]:
    months: list[str] = []
    seen: set[str] = set()
    for row in launch_month_mapping():
        month = str(row["scoring_month"])
        if month not in seen:
            seen.add(month)
            months.append(month)
    return sorted(months)


def _active_launches(month: str) -> list[int]:
    return sorted({int(item["launch"]) for item in launch_month_mapping() if item["scoring_month"] == month})


def prepare_replay(
    *,
    root: Path,
    expected_run_id: str,
    source_kind: str,
    handoff_path: Path,
    expected_handoff_digest: str,
    expected_manifest_digest: str,
    expected_ranking_digest: str,
    expected_m2_seal_digest: str,
    recipe_pins: Mapping[str, Mapping[str, str]],
    config_out: Path,
    code_root: Path | None = None,
    allow_live: bool = False,
) -> dict[str, Any]:
    """Validate identity and freeze an M3 configuration. Does not fit or score."""
    started = time.perf_counter()
    if source_kind == SOURCE_LIVE and not allow_live:
        raise RunnerError("live source is not authorized in this execution")
    session = open_pinned_session(
        root,
        expected_run_id=expected_run_id,
        source_kind=source_kind,
        include_outcomes=False,
        allow_live=allow_live,
    )
    code = detect_code_root() if code_root is None else Path(code_root).resolve()
    handoff_file = Path(handoff_path)
    if not handoff_file.is_absolute():
        handoff_file = (Path(root).resolve() / handoff_file).resolve()
    sidecar_path = handoff_file.with_name(HANDOFF_SIDECAR_FILENAME)
    if handoff_file.name != HANDOFF_FILENAME:
        sidecar_path = handoff_file.parent / HANDOFF_SIDECAR_FILENAME
    payload = _read_json(handoff_file, "recipe handoff")
    if not sidecar_path.is_file():
        raise RunnerError("handoff sidecar is missing")
    sidecar = sidecar_path.read_text().strip()
    expected_handoff = _require_digest(expected_handoff_digest, "expected handoff digest")
    recomputed = handoff_digest(payload)
    if recomputed != expected_handoff:
        raise RunnerStop("handoff digest does not match the independent pin")
    expectations = HandoffExpectations(
        run_id=expected_run_id,
        handoff_version=HANDOFF_VERSION,
        expected_digest=expected_handoff,
        manifest_digest=_require_digest(expected_manifest_digest, "expected manifest digest"),
        ranking_digest=_require_digest(expected_ranking_digest, "expected ranking digest"),
        recipes=_recipe_expectations_from_handoff_pins(recipe_pins),
    )
    try:
        validated = validate_handoff(payload, sidecar=sidecar, expectations=expectations)
    except (IdentityError, IntegrityError) as exc:
        raise RunnerStop(str(exc)) from exc
    provenance = payload.get("provenance") or {}
    recorded_seal = str(provenance.get("corrected_seal_digest") or provenance.get("prediction_seal_digest") or "")
    expected_seal = _require_digest(expected_m2_seal_digest, "expected M2 seal digest")
    if not recorded_seal:
        raise RunnerStop("handoff is missing the recorded M2 seal identity")
    if _require_digest(recorded_seal, "handoff M2 seal digest") != expected_seal:
        raise RunnerStop("handoff seal identity does not match the independent pin")
    session.recheck()
    recipes = []
    for item in validated.recipes:
        source = source_recipe(item.alias)
        recipes.append(
            {
                "alias": item.alias,
                "role": item.role,
                "family": item.family,
                "specification": item.specification,
                "candidate_id": item.candidate_id,
                "settings_digest": item.settings_digest,
                "source_settings_digest": source["settings_digest"],
            }
        )
    config = {
        "config_version": CONFIG_VERSION,
        "runner_version": RUNNER_VERSION,
        "prepare_version": PREPARE_VERSION,
        "engine_version": ENGINE_VERSION,
        "evaluation_version": EVALUATION_VERSION,
        "source_kind": source_kind,
        "run_id": expected_run_id,
        "input_identity": dict(session.identity),
        "handoff_digest": validated.digest,
        "m2_manifest_digest": expectations.manifest_digest,
        "m2_ranking_digest": expectations.ranking_digest,
        "m2_seal_digest": expected_seal,
        "m2_seal_payload_verified": False,
        "m2_identity_metadata_only": True,
        "reuse_historical_fits": False,
        "recipe_records": recipes,
        "primary_recipes": list(PRIMARY_ALIASES),
        "sensitivity_recipes": list(SENSITIVITY_ALIASES),
        "declared_launches": list(DECLARED_LAUNCHES),
        "mapping": {
            "settings_version": MAPPING_SETTINGS_VERSION,
            "solver": MAPPING_SOLVER,
            "safeguard_version": SAFEGUARD_VERSION,
            "safeguard_eps": SAFEGUARD_EPS,
            "positive_slope": True,
        },
        "calendar": {
            "train_months": TRAIN_MONTHS,
            "calibration_months": CALIBRATION_MONTHS,
            "maturity_delay_months": MATURITY_DELAY_MONTHS,
            "development_scoring_end": "2018-09",
            "followup_end": "2020-09",
            "outer_assessment_cutoff": OUTER_ASSESSMENT_CUTOFF,
        },
        "failure_rules": dict(FAILURE_RULES),
        "evaluation_settings": {
            **dict(EVALUATION_SETTINGS),
            "rolling_block_lengths": list(EVALUATION_SETTINGS["rolling_block_lengths"]),
        },
        "resource_policy": dict(RESOURCE_POLICY),
        "seed": SEED,
        "schedule_support": {
            "n_declared_units": N_DECLARED_UNITS,
            "n_launch_year_slots_per_recipe": N_LAUNCH_YEAR_SLOTS,
            "n_scheduled_slots": N_SCHEDULED_SLOTS,
            "n_initial_slots": N_INITIAL_SLOTS,
            "n_subsequent_slots": N_SUBSEQUENT_SLOTS,
            "n_launch_months": N_LAUNCH_MONTHS,
            "n_distinct_months": N_DISTINCT_MONTHS,
            "n_post_control_slots": N_POST_CONTROL_SLOTS,
            "n_post_control_distinct_months": N_POST_CONTROL_DISTINCT_MONTHS,
        },
        "code_fingerprints": _code_fingerprints(code),
        "environment": environment_versions(),
        "platform": platform.platform(),
        "lockfile_fingerprint": lockfile_fingerprint(code),
        "fitting_called": False,
        "assessment_called": False,
    }
    normalized = json.loads(json.dumps(config, sort_keys=True))
    config_digest = digest_payload(normalized)
    config = dict(normalized)
    config["content_digest"] = config_digest
    config_path = Path(config_out)
    summary_path = config_path.with_name(PREPARE_SUMMARY_FILENAME)
    if config_path.exists() or summary_path.exists():
        raise RunnerError("configuration output already exists")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(config_path, config)
    summary = {
        "status": "PREPARED",
        "config_path": str(config_path),
        "config_digest": config_digest,
        "retain_config_digest_outside_output_tree": True,
        "fitting_called": False,
        "scoring_called": False,
        "assessment_called": False,
        "elapsed_seconds": round(time.perf_counter() - started, 6),
        "peak_rss_bytes": peak_rss_bytes(),
        "peak_rss_scope": "process_lifetime_including_prior_phases",
        "disk_bytes": config_path.stat().st_size,
        "disk_scope": "prepared_configuration_file",
    }
    write_json(summary_path, summary)
    return {"config": config, "summary": summary, "session_identity": session.identity}


def _load_prepared_config(config_path: Path, expected_digest: str) -> dict[str, Any]:
    config = _read_json(config_path, "M3 configuration")
    observed = digest_payload({key: value for key, value in config.items() if key != "content_digest"})
    expected = _require_digest(expected_digest, "expected configuration digest")
    if config.get("content_digest") != observed or observed != expected:
        raise RunnerStop("configuration digest does not match the independent pin")
    if config.get("reuse_historical_fits") is not False:
        raise RunnerStop("historical fit reuse is not authorized")
    return config


def _assert_prepared_identity(config: Mapping[str, Any], session: PinnedSession) -> None:
    recorded = dict(config.get("input_identity") or {})
    current = dict(session.identity)
    for field in (
        "run_id",
        "source_kind",
        "index_version",
        "m11_dataset_version",
        "m12_dataset_version",
        "m12_interface_version",
        "candidate_sha256",
        "feature_sha256",
        "outcome_sha256",
        "identity_digest",
    ):
        if recorded.get(field) in {None, ""} or recorded.get(field) != current.get(field):
            raise RunnerStop("pinned input identity does not match the prepared configuration")
    if session.source_kind == SOURCE_LIVE:
        for field in ("access_version", "calendar_version"):
            if recorded.get(field) in {None, ""} or recorded.get(field) != current.get(field):
                raise RunnerStop("pinned live calendar identity does not match the prepared configuration")


def _assert_code_identity(config: Mapping[str, Any], code_root: Path | None) -> None:
    code = detect_code_root() if code_root is None else Path(code_root).resolve()
    if _code_fingerprints(code) != dict(config.get("code_fingerprints") or {}):
        raise RunnerStop("code identity does not match the prepared configuration")
    if lockfile_fingerprint(code) != config.get("lockfile_fingerprint"):
        raise RunnerStop("lockfile identity does not match the prepared configuration")


def _score_month(engine: ReplayEngine, month: str) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    launches = _active_launches(month)
    shared = None
    if len(launches) > 1:
        shared = engine.access.shared_month_agreement(month)
    decision_units = []
    for launch in launches:
        pool = engine.current_pool(launch=launch, scoring_month=month)
        if shared is not None:
            reference = shared[0]
            batch = engine.access.monthly_scoring(launch=launch, scoring_month=month)
            if batch.keys != reference.keys or batch.predictors != reference.predictors:
                raise RunnerStop("shared scoring months must return identical keys and predictors")
            if batch.exposure != reference.exposure:
                raise RunnerStop("shared scoring months must return identical balances")
        for recipe in REPLAY_ALIASES:
            key = recipe_key(launch, recipe)
            if key not in engine.book.units:
                raise RunnerStop("scoring month is missing a declared unit")
            scored = engine.score_month(
                launch=launch,
                recipe=recipe,
                scoring_month=month,
                pool_identity=pool,
            )
            rows.extend(scored)
            f_rows = [row for row in scored if row["strategy"] == "F"]
            if f_rows:
                batch = engine.access.monthly_scoring(launch=launch, scoring_month=month)
                decision_rows = [
                    {"predictors": predictors, "frozen_score": row["raw_margin"]}
                    for predictors, row in zip(batch.predictors, f_rows, strict=True)
                ]
                decision_units.append(
                    {
                        "launch": launch,
                        "recipe": recipe,
                        "rows": decision_rows,
                    }
                )
    return {"decision_month": month, "rows": rows, "decision_units": decision_units}


def _advance_january(engine: ReplayEngine, year: int, fit_index: list[dict[str, Any]]) -> None:
    for launch in DECLARED_LAUNCHES:
        updates = launch_spec(launch).updates
        if year not in updates:
            continue
        for recipe in REPLAY_ALIASES:
            if year == launch:
                engine.launch_unit(launch=launch, recipe=recipe)
            else:
                key = recipe_key(launch, recipe)
                current = engine.book.unit(key)
                if not current.supported:
                    continue
                engine.update_unit(launch=launch, recipe=recipe, update_year=year)
            state = engine.book.unit(recipe_key(launch, recipe))
            fit_index.append(
                {
                    "launch": launch,
                    "recipe": recipe,
                    "update_year": year,
                    "supported": state.supported,
                    "gap_reason": state.gap_reason,
                    "preprocessing_ref": None if state.frozen is None else state.frozen.preprocessing_ref,
                    "frozen_base_ref": None if state.frozen is None else state.frozen.base_ref,
                    "retrained_base_ref": None if state.retrained is None else state.retrained.base_ref,
                    "c_mapping_ref": None if state.recalibrated is None else state.recalibrated.mapping_ref,
                    "r_mapping_ref": None if state.retrained is None else state.retrained.mapping_ref,
                    "c_intercept": None if state.recalibrated is None else state.recalibrated.intercept,
                    "c_slope": None if state.recalibrated is None else state.recalibrated.slope,
                    "r_intercept": None if state.retrained is None else state.retrained.intercept,
                    "r_slope": None if state.retrained is None else state.retrained.slope,
                    "history": [
                        {
                            "scheduled_update": item.scheduled_update,
                            "strategy": item.strategy,
                            "accepted": item.accepted,
                            "reason": item.reason,
                        }
                        for item in state.history
                    ],
                }
            )
    engine.release_superseded_fits()


def _release_fits_after_month(engine: ReplayEngine, month: str) -> None:
    """Drop heavy fits after their last scoring use. Keep immutable book history."""
    needed: set[str] = set()
    for key, state in engine.book.units.items():
        last_month = launch_scoring_months(key.launch)[-1]
        if month >= last_month:
            continue
        if not state.supported:
            continue
        if state.frozen is not None:
            needed.add(state.frozen.base_ref)
        if state.retrained is not None:
            needed.add(state.retrained.base_ref)
    for base_ref in list(engine.fitted):
        if base_ref not in needed:
            del engine.fitted[base_ref]
    engine.memory.note_fitted(len(engine.fitted))


def stage_replay(
    *,
    root: Path,
    expected_run_id: str,
    source_kind: str,
    config_path: Path,
    expected_config_digest: str,
    out_dir: Path,
    code_root: Path | None = None,
    allow_live: bool = False,
    interrupt_after_months: int | None = None,
) -> dict[str, Any]:
    """Fit, score and seal. Does not assess outcomes."""
    started = time.perf_counter()
    if source_kind == SOURCE_LIVE and not allow_live:
        raise RunnerError("live source is not authorized in this execution")
    config = _load_prepared_config(Path(config_path), expected_config_digest)
    if config.get("run_id") != expected_run_id or config.get("source_kind") != source_kind:
        raise RunnerStop("prepared configuration does not match the requested run")
    _assert_code_identity(config, code_root)
    session = open_pinned_session(
        root,
        expected_run_id=expected_run_id,
        source_kind=source_kind,
        include_outcomes=True,
        allow_live=allow_live,
    )
    _assert_prepared_identity(config, session)
    output = Path(out_dir)
    if output.exists() and any(output.iterdir()):
        raise RunnerError("stage output directory already exists")
    engine = ReplayEngine(session.reader, expected_run_id=expected_run_id)
    access = M31Access(session.reader)
    seal_config = {key: value for key, value in config.items() if key != "content_digest"}
    writer = IncrementalReplaySeal(out_dir=output, access=access, config=seal_config)
    fit_index: list[dict[str, Any]] = []
    decision_inventory: list[dict[str, Any]] = []
    references: dict[tuple[int, str], dict[str, Any]] = {}
    fit_counts: list[dict[str, Any]] = []
    n_base_fits = 0
    n_mapping_attempts = 0
    n_skips = 0
    n_gaps = 0
    months = _unique_scoring_months()
    last_year = None
    assessment_calls = 0
    original_assessment = session.reader.later_assessment

    def _blocked_assessment(request):
        nonlocal assessment_calls
        assessment_calls += 1
        raise RunnerStop("staging must not call retrospective assessment")

    session.reader.later_assessment = _blocked_assessment  # type: ignore[method-assign]
    try:
        for index, month in enumerate(months):
            year = int(month[:4])
            if last_year != year:
                _advance_january(engine, year, fit_index)
                if year > min(DECLARED_LAUNCHES):
                    _release_fits_after_month(engine, f"{year - 1}-12")
                last_year = year
                fit_counts.append(
                    {
                        "year": year,
                        "when": "after_january_release",
                        "active_fitted_objects": len(engine.fitted),
                        "peak_fitted_objects": engine.memory.peak_fitted_objects,
                    }
                )
            scored = _score_month(engine, month)
            writer.write_partition({"decision_month": month, "rows": scored["rows"]}, engine.book)
            before_release = len(engine.fitted)
            _release_fits_after_month(engine, month)
            if len(engine.fitted) != before_release:
                fit_counts.append(
                    {
                        "year": year,
                        "when": f"after_scoring_{month}",
                        "active_fitted_objects": len(engine.fitted),
                        "peak_fitted_objects": engine.memory.peak_fitted_objects,
                    }
                )
            month_decision = {"decision_month": month, "units": []}
            for unit in scored["decision_units"]:
                key = (int(unit["launch"]), str(unit["recipe"]))
                if month == f"{unit['launch']:04d}-01":
                    references[key] = freeze_reference_bins(
                        unit["rows"],
                        launch=int(unit["launch"]),
                        specification=ALIAS_SPECIFICATION[str(unit["recipe"])],
                        recipe=str(unit["recipe"]),
                    )
                reference = references.get(key)
                summary = None if reference is None else decision_time_summary(unit["rows"], reference)
                month_decision["units"].append(
                    {
                        "launch": unit["launch"],
                        "recipe": unit["recipe"],
                        "reference_month": None if reference is None else reference.get("reference_month")
                        or f"{unit['launch']:04d}-01",
                        "summary": summary,
                    }
                )
            decision_path = output / "decision_time" / f"{month}.json"
            write_json(decision_path, month_decision)
            decision_inventory.append({"path": f"decision_time/{month}.json", "sha256": sha256_file(decision_path)})
            if interrupt_after_months is not None and index + 1 >= interrupt_after_months:
                raise RunnerStop("injected staging interruption")
        session.recheck()
        n_base_fits = sum(
            1
            for item in engine.traces
            if item.get("event")
            in {
                "shared_launch",
                "accepted_update",
                "paired_calibration_carry_forward",
                "paired_base_carry_forward",
                "unsupported_launch",
            }
        )
        n_mapping_attempts = 0
        for item in engine.traces:
            event = item.get("event")
            if event == "shared_launch":
                n_mapping_attempts += 1
            elif event in {"accepted_update", "paired_calibration_carry_forward"}:
                n_mapping_attempts += 2
        n_skips = sum(
            1
            for item in engine.traces
            if item.get("event") in {"paired_calibration_carry_forward", "paired_base_carry_forward"}
        )
        n_gaps = sum(1 for item in engine.traces if item.get("event") == "unsupported_launch")
        fit_payload = {
            "units": fit_index,
            "traces": engine.traces,
            "n_base_fits_attempted": n_base_fits,
            "reuse_historical_fits": False,
        }
        fit_path = output / FIT_INDEX_FILENAME
        write_json(fit_path, fit_payload)
        seal = writer.finalize(engine.book)
    except (EngineStop, SealError, SealIntegrityError, AccessError) as exc:
        raise RunnerStop(str(exc)) from exc
    finally:
        session.reader.later_assessment = original_assessment  # type: ignore[method-assign]
    if assessment_calls:
        raise RunnerStop("staging called retrospective assessment")
    extra = {
        "stage_version": STAGE_VERSION,
        "prepared_config_digest": expected_config_digest,
        "config_digest": seal["config_digest"],
        "seal_digest": seal["digest"],
        "fit_index_sha256": sha256_file(output / FIT_INDEX_FILENAME),
        "decision_time_inventory": decision_inventory,
        "assessment_authorized": False,
        "assessment_called": False,
        "later_assessment_called": False,
    }
    extra["digest"] = digest_payload({key: value for key, value in extra.items() if key != "digest"})
    write_json(output / "stage_bind.json", extra)
    summary = {
        "status": "SEALED FOR ASSESSMENT REVIEW",
        "output_dir": str(output),
        "prepared_config_digest": expected_config_digest,
        "config_digest": seal["config_digest"],
        "seal_digest": seal["digest"],
        "stage_bind_digest": extra["digest"],
        "retain_seal_digest_outside_output_tree": True,
        "assessment_called": False,
        "n_declared_units": N_DECLARED_UNITS,
        "n_scheduled_slots": N_SCHEDULED_SLOTS,
        "n_base_fits_attempted": n_base_fits,
        "n_mapping_attempts": n_mapping_attempts,
        "n_skips": n_skips,
        "n_gaps": n_gaps,
        "active_fit_counts": fit_counts,
        "peak_fitted_objects": engine.memory.peak_fitted_objects,
        "elapsed_seconds": round(time.perf_counter() - started, 6),
        "peak_rss_bytes": peak_rss_bytes(),
        "peak_rss_scope": "process_lifetime_including_prior_phases",
        "disk_bytes": directory_bytes(output),
        "disk_scope": "stage_output_directory",
        "n_months_written": len(months),
    }
    write_json(output / STAGE_SUMMARY_FILENAME, summary)
    return {"seal": seal, "summary": summary, "bind": extra}


def _verify_stage_bind(out_dir: Path, expected_digest: str | None) -> dict[str, Any]:
    payload = _read_json(out_dir / "stage_bind.json", "stage bind")
    observed = digest_payload({key: value for key, value in payload.items() if key != "digest"})
    if payload.get("digest") != observed:
        raise RunnerStop("stage bind digest does not match the bind body")
    if expected_digest is not None and observed != _require_digest(expected_digest, "expected stage bind digest"):
        raise RunnerStop("stage bind digest does not match the independent pin")
    if sha256_file(out_dir / FIT_INDEX_FILENAME) != payload.get("fit_index_sha256"):
        raise RunnerStop("fit index bytes do not match the stage bind")
    for item in payload.get("decision_time_inventory") or []:
        path = out_dir / str(item["path"])
        if sha256_file(path) != item.get("sha256"):
            raise RunnerStop("decision-time diagnostic bytes do not match the stage bind")
    return payload


def verify_and_assess(
    *,
    root: Path,
    expected_run_id: str,
    source_kind: str,
    config_path: Path,
    expected_prepared_config_digest: str,
    run_dir: Path,
    expected_config_digest: str,
    expected_seal_digest: str,
    expected_stage_bind_digest: str,
    assess_out: Path,
    code_root: Path | None = None,
    allow_live: bool = False,
) -> dict[str, Any]:
    """Verify the sealed run, then assess. Does not fit or rescore."""
    started = time.perf_counter()
    if source_kind == SOURCE_LIVE and not allow_live:
        raise RunnerError("live source is not authorized in this execution")
    _require_digest(expected_stage_bind_digest, "expected stage bind digest")
    config = _load_prepared_config(Path(config_path), expected_prepared_config_digest)
    if config.get("run_id") != expected_run_id or config.get("source_kind") != source_kind:
        raise RunnerStop("prepared configuration does not match the requested run")
    _assert_code_identity(config, code_root)
    session = open_pinned_session(
        root,
        expected_run_id=expected_run_id,
        source_kind=source_kind,
        include_outcomes=True,
        allow_live=allow_live,
    )
    _assert_prepared_identity(config, session)
    output = Path(assess_out)
    if output.exists() and any(output.iterdir()):
        raise RunnerError("assessment output directory already exists")
    output.mkdir(parents=True, exist_ok=True)
    access = M31Access(session.reader)
    spy = AssessmentSpy(session.reader)
    try:
        verified = verify_and_release(
            out_dir=Path(run_dir),
            access=access,
            expected_config_digest=expected_config_digest,
            expected_seal_digest=expected_seal_digest,
        )
        bind = _verify_stage_bind(Path(run_dir), expected_stage_bind_digest)
        if bind.get("seal_digest") != verified.seal_digest or bind.get("config_digest") != verified.config_digest:
            raise RunnerStop("stage bind is not linked to the verified seal")
        if bind.get("prepared_config_digest") != _require_digest(
            expected_prepared_config_digest, "expected prepared configuration digest"
        ):
            raise RunnerStop("stage bind is not linked to the prepared configuration pin")
        first_month = _unique_scoring_months()[0]
        consume_verified_partition(verified, first_month)
        evaluation = evaluate_verified_replay(verified, reader=session.reader, spy=spy)
        session.recheck()
    except (SealError, SealIntegrityError, AccessError, EvaluationError) as exc:
        raise RunnerStop(str(exc)) from exc
    if evaluation.get("rescored") is not False:
        raise RunnerStop("assessment rescored sealed predictions")
    write_json(output / "evaluation.json", evaluation)
    summary = {
        "status": "ASSESSED",
        "assess_version": ASSESS_VERSION,
        "source_seal_digest": verified.seal_digest,
        "source_config_digest": verified.config_digest,
        "assessment_calls": spy.calls,
        "rescored": False,
        "refitted": False,
        "n_units": len(evaluation.get("units") or []),
        "elapsed_seconds": round(time.perf_counter() - started, 6),
        "peak_rss_bytes": peak_rss_bytes(),
        "peak_rss_scope": "process_lifetime_including_prior_phases",
        "disk_bytes": directory_bytes(output),
        "disk_scope": "assessment_output_directory",
        "evaluation_sha256": sha256_file(output / "evaluation.json"),
    }
    write_json(output / ASSESS_SUMMARY_FILENAME, summary)
    return {"evaluation": evaluation, "summary": summary, "verified": verified}
