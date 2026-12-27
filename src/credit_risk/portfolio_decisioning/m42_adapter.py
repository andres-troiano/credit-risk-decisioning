"""Connect verified M3.4b output to the outcome-free control-year profiler.

The adapter reuses verify_and_release with outcome rows disabled. It never
assesses, refits, rescores or reconstructs probabilities from margins.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any

from credit_risk.core.inventory import sha256_file
from credit_risk.analytical_dataset.m13_calendar import launch_month_mapping
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.temporal_robustness.m31_access import M31Access, scoring_keys_for_month
from credit_risk.temporal_robustness.m31_seal import (
    SealIntegrityError,
    consume_verified_partition,
    verify_and_release,
)
from credit_risk.temporal_robustness.m34_access import AccessError, PinnedSession, open_pinned_session
from credit_risk.temporal_robustness.m34_contract import SOURCE_LIVE, SOURCE_SYNTHETIC
from credit_risk.temporal_robustness.m34_runner import RunnerStop, _assert_code_identity, _verify_stage_bind, peak_rss_bytes
from credit_risk.portfolio_decisioning.m41_calendar import calendar_support
from credit_risk.portfolio_decisioning.m41_contract import ContractError
from credit_risk.portfolio_decisioning.m42_contract import NUMERIC_SEMANTICS_VERSION, ProfileConfig, ProfileError
from credit_risk.portfolio_decisioning.m42_profile import (
    ProfileMemory,
    _accumulate_cell_diagnostics,
    _empty_diagnostics,
    _finalize_result,
    _month_has_control,
    _proposal_from_means,
    _require_complete_support,
    _sorted_probabilities,
    extract_control_cells_from_verified_predictions,
    parse_verified_prediction,
    reject_profile_request,
    selection_count,
)


ADAPTER_VERSION = "m4.2-m34b-profile-adapter-v1"
CODE_FILES: tuple[str, ...] = (
    "src/credit_risk/portfolio_decisioning/m42_contract.py",
    "src/credit_risk/portfolio_decisioning/m42_profile.py",
    "src/credit_risk/portfolio_decisioning/m42_adapter.py",
    "src/credit_risk/portfolio_decisioning/m42_engine.py",
    "src/credit_risk/temporal_robustness/m31_seal.py",
    "src/credit_risk/temporal_robustness/m34_access.py",
    "src/credit_risk/temporal_robustness/m34_runner.py",
)


class AdapterError(ProfileError):
    """Safe adapter failure. Messages never include row contents."""


def code_identity(root: Path) -> dict[str, str]:
    identity = {}
    for relative in CODE_FILES:
        path = root / relative
        if not path.is_file():
            raise AdapterError("code identity file is missing")
        identity[relative] = sha256_file(path)
    return identity


def hash_compressed_identity_file(path: Path) -> str:
    """Hash compressed bytes only. Does not decompress or parse rows."""
    if not path.is_file():
        raise AdapterError("identity file is missing")
    return sha256_file(path)


def refuse_outcome_row_access(*, include_outcomes: bool) -> None:
    if include_outcomes:
        raise AdapterError("outcome-row access is not authorized for the control profile")


def _block_assessment(reader: Any) -> dict[str, int]:
    calls = {"assessment": 0}
    original = reader.later_assessment

    def _blocked(request):
        calls["assessment"] += 1
        raise AdapterError("control profile must not call retrospective assessment")

    reader.later_assessment = _blocked  # type: ignore[method-assign]
    reader._m42_original_assessment = original
    return calls


def _restore_assessment(reader: Any) -> None:
    original = getattr(reader, "_m42_original_assessment", None)
    if original is not None:
        reader.later_assessment = original


def _require_four_pins(pins: Mapping[str, str]) -> dict[str, str]:
    required = ("prepared_config", "seal_config", "prediction_seal", "stage_bind")
    missing = [role for role in required if role not in pins]
    if missing:
        raise AdapterError("control profile requires four independent pins")
    normalized = {}
    for role in required:
        token = str(pins[role] or "").strip().lower()
        if len(token) != 64 or any(char not in "0123456789abcdef" for char in token):
            raise AdapterError(f"{role} pin is missing or malformed")
        normalized[role] = token
    return normalized


def _assert_bind_links(
    bind: Mapping[str, Any],
    *,
    pins: Mapping[str, str],
    verified_seal: str,
    verified_config: str,
) -> None:
    if bind.get("seal_digest") != verified_seal or bind.get("seal_digest") != pins["prediction_seal"]:
        raise AdapterError("stage bind is not linked to the verified seal")
    if bind.get("config_digest") != verified_config or bind.get("config_digest") != pins["seal_config"]:
        raise AdapterError("stage bind is not linked to the verified configuration")
    if bind.get("prepared_config_digest") != pins["prepared_config"]:
        raise AdapterError("stage bind is not linked to the prepared configuration pin")
    if bind.get("assessment_called") is True or bind.get("later_assessment_called") is True:
        raise AdapterError("stage bind records an assessment call")


def _load_prepared_config(path: Path, expected_digest: str) -> dict[str, Any]:
    if not path.is_file():
        raise AdapterError("prepared configuration is missing")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AdapterError("prepared configuration is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise AdapterError("prepared configuration must be a JSON object")
    observed = digest_payload({key: value for key, value in payload.items() if key != "content_digest"})
    if payload.get("content_digest") != observed or observed != expected_digest:
        raise AdapterError("prepared configuration digest does not match the independent pin")
    return payload


def _assert_prepared_identity(config: Mapping[str, Any], session: PinnedSession) -> None:
    recorded = dict(config.get("input_identity") or {})
    if not recorded:
        if session.source_kind == SOURCE_LIVE:
            raise AdapterError("live prepared configuration is missing input identity")
        return
    current = dict(session.identity)
    fields = (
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
    )
    for field in fields:
        if recorded.get(field) in {None, ""} or recorded.get(field) != current.get(field):
            raise AdapterError("pinned input identity does not match the prepared configuration")
    if session.source_kind == SOURCE_LIVE:
        for field in ("access_version", "calendar_version"):
            if recorded.get(field) in {None, ""} or recorded.get(field) != current.get(field):
                raise AdapterError("pinned live calendar identity does not match the prepared configuration")


def _require_sixteen_units(stage_dir: Path) -> None:
    seal_path = Path(stage_dir) / "replay_seal.json"
    if not seal_path.is_file():
        raise AdapterError("replay seal is missing")
    try:
        payload = json.loads(seal_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AdapterError("replay seal is not valid JSON") from exc
    units = payload.get("expected_units") or []
    keys = {(int(item["launch"]), str(item["recipe"])) for item in units}
    if len(units) != 16 or len(keys) != 16:
        raise AdapterError("verified stage does not declare all 16 launch/recipe units")


def _calendar_counts() -> dict[str, int]:
    mapping = launch_month_mapping()
    months = []
    seen: set[str] = set()
    for row in mapping:
        month = str(row["scoring_month"])
        if month not in seen:
            seen.add(month)
            months.append(month)
    support = calendar_support()
    return {
        "n_launch_months": len(mapping),
        "n_distinct_months": len(months),
        "n_maintenance_launch_months": support["n_maintenance_launch_months"],
        "n_maintenance_distinct_months": support["n_maintenance_distinct_months"],
    }


def profile_verified_m34b_stage(
    *,
    root: Path,
    expected_run_id: str,
    source_kind: str,
    stage_dir: Path,
    expected_pins: Mapping[str, str],
    config: ProfileConfig | None = None,
    allow_live: bool = False,
    include_outcomes: bool = False,
    expected_unique_scoring_loans: int | None = None,
    outcome_identity_path: Path | None = None,
    prepared_config_path: Path | None = None,
) -> dict[str, Any]:
    """Verify the complete M3.4b stage, then profile control-year probabilities."""
    started = time.perf_counter()
    reject_profile_request()
    refuse_outcome_row_access(include_outcomes=include_outcomes)
    pins = _require_four_pins(expected_pins)
    kind = str(source_kind or "").strip()
    if kind not in {SOURCE_SYNTHETIC, SOURCE_LIVE}:
        raise AdapterError("source kind must be declared explicitly")
    if kind == SOURCE_LIVE and not allow_live:
        raise AdapterError("live source is not authorized in this execution")
    chosen = ProfileConfig() if config is None else config
    session = open_pinned_session(
        Path(root),
        expected_run_id=expected_run_id,
        source_kind=kind,
        include_outcomes=False,
        allow_live=allow_live,
    )
    if session.include_outcomes:
        raise AdapterError("pinned session loaded outcome rows")
    assessment_calls = _block_assessment(session.reader)
    reads = {
        "include_outcomes": False,
        "outcome_rows_loaded": session.reader.tables.outcomes is not None,
        "assessment_calls": 0,
        "identity_outcome_hash": None,
        "months_consumed": 0,
        "verify_and_release": True,
        "verify_and_assess": False,
        "refitted": False,
        "rescored": False,
    }
    if reads["outcome_rows_loaded"]:
        raise AdapterError("outcome rows were loaded")
    try:
        if outcome_identity_path is not None:
            reads["identity_outcome_hash"] = hash_compressed_identity_file(outcome_identity_path)
        if prepared_config_path is not None:
            prepared = _load_prepared_config(Path(prepared_config_path), pins["prepared_config"])
            if prepared.get("run_id") != expected_run_id or prepared.get("source_kind") != kind:
                raise AdapterError("prepared configuration does not match the requested run")
            _assert_prepared_identity(prepared, session)
            if kind == SOURCE_LIVE:
                try:
                    _assert_code_identity(prepared, Path(root))
                except RunnerStop as exc:
                    raise AdapterError(str(exc)) from exc
        elif kind == SOURCE_LIVE:
            raise AdapterError("live control profile requires the pinned prepared configuration")
        access = M31Access(session.reader)
        verified = verify_and_release(
            out_dir=Path(stage_dir),
            access=access,
            expected_config_digest=pins["seal_config"],
            expected_seal_digest=pins["prediction_seal"],
        )
        bind = _verify_stage_bind(Path(stage_dir), pins["stage_bind"])
        _assert_bind_links(
            bind,
            pins=pins,
            verified_seal=verified.seal_digest,
            verified_config=verified.config_digest,
        )
        _require_sixteen_units(Path(stage_dir))
        calendar = _calendar_counts()
        if calendar["n_launch_months"] != 213 or calendar["n_distinct_months"] != 129:
            raise AdapterError("verified calendar support does not match 213/129")
        unique_loans: set[str] = set()
        memory = ProfileMemory()
        grid = chosen.grid_points()
        fraction_sums = [Fraction(0) for _ in grid]
        observed_keys: set[tuple[int, str, str]] = set()
        unique_loan_months = 0
        recipe_observations = 0
        arm_rows = 0
        support_months: list[str] = []
        months = []
        seen_months: set[str] = set()
        for row in launch_month_mapping():
            month = str(row["scoring_month"])
            if month not in seen_months:
                seen_months.add(month)
                months.append(month)
        for month in months:
            if month >= "2018-10":
                raise AdapterError("decision month is outside the development scoring boundary")
            raw_rows = consume_verified_partition(verified, month)
            reads["months_consumed"] += 1
            memory.observe_month(len(raw_rows))
            parsed = [parse_verified_prediction(row) for row in raw_rows]
            launches_present = {row.launch for row in parsed}
            month_keys = scoring_keys_for_month(access, month)
            for loan_identifier, _decision_month in month_keys:
                unique_loans.add(loan_identifier)
            control_here = _month_has_control(month, chosen, launches_present)
            if not control_here:
                del raw_rows
                del parsed
                continue
            if len(control_here) != 1:
                raise AdapterError("a calendar month cannot be a control month for two launches")
            launch = control_here[0]
            if month not in support_months:
                support_months.append(month)
            cells = extract_control_cells_from_verified_predictions(
                raw_rows,
                month=month,
                config=chosen,
                eligible_keys=month_keys,
            )
            unique_loan_months += len(month_keys)
            arm_rows += sum(1 for row in parsed if row.launch == launch and row.recipe in chosen.recipes)
            for cell in cells:
                key = (cell.launch, cell.decision_month, cell.recipe)
                if key in observed_keys:
                    raise AdapterError("control cell is duplicated")
                observed_keys.add(key)
                recipe_observations += cell.n_eligible
                memory.observe_cell(cell.n_eligible, chosen.n_grid())
                sorted_p = _sorted_probabilities(cell)
                for index, tau in enumerate(grid):
                    selected = selection_count(sorted_p, tau)
                    fraction_sums[index] += Fraction(selected, cell.n_eligible)
                del sorted_p
            del cells
            del raw_rows
            del parsed
        if expected_unique_scoring_loans is not None and len(unique_loans) != expected_unique_scoring_loans:
            raise AdapterError("unique eligible scoring-loan count does not match the independent expectation")
        _require_complete_support(observed_keys, chosen)
        n_cells = len(observed_keys)
        mean_reach = tuple(total / n_cells for total in fraction_sums)
        tau, q, achieved = _proposal_from_means(mean_reach, grid, chosen)
        diagnostics = _empty_diagnostics(chosen)
        for month in support_months:
            raw_rows = consume_verified_partition(verified, month)
            month_keys = scoring_keys_for_month(access, month)
            cells = extract_control_cells_from_verified_predictions(
                raw_rows,
                month=month,
                config=chosen,
                eligible_keys=month_keys,
            )
            for cell in cells:
                memory.peak_cells_resident = max(memory.peak_cells_resident, 1)
                _accumulate_cell_diagnostics(diagnostics, cell, tau=tau, q=q)
            del cells
            del raw_rows
        session.recheck()
    except AdapterError:
        raise
    except (SealIntegrityError, AccessError, RunnerStop, ProfileError, ContractError, OSError, ValueError) as exc:
        raise AdapterError(str(exc) or "verified stage failed the control-profile contract") from exc
    finally:
        reads["assessment_calls"] = assessment_calls["assessment"]
        _restore_assessment(session.reader)
    if assessment_calls["assessment"]:
        raise AdapterError("control profile called retrospective assessment")
    result = _finalize_result(
        config=chosen,
        memory=memory,
        unique_keys={(f"count-{index}", "control") for index in range(unique_loan_months)},
        recipe_observations=recipe_observations,
        arm_rows=arm_rows,
        support_months=support_months,
        grid=grid,
        mean_reach=mean_reach,
        tau=tau,
        q=q,
        achieved=achieved,
        diagnostics=diagnostics,
        n_cells=n_cells,
    )
    result["support"]["n_unique_loan_months"] = unique_loan_months
    result["support"]["n_unique_scoring_loans"] = len(unique_loans)
    result["adapter_version"] = ADAPTER_VERSION
    result["numeric_semantics_version"] = NUMERIC_SEMANTICS_VERSION
    result["upstream_pins"] = dict(pins)
    result["upstream_run_id"] = expected_run_id
    result["filtered_after_verification"] = True
    result["n_upstream_units_verified"] = 16
    result["calendar"] = calendar
    result["reads"] = reads
    result["elapsed_seconds"] = round(time.perf_counter() - started, 6)
    result["peak_rss_bytes"] = peak_rss_bytes()
    result["frozen"] = False
    # unique_loans is an integrity counter only; membership is not released.
    del unique_loans
    return result
