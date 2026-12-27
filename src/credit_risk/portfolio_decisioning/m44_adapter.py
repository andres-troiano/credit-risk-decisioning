"""Connect a verified M4.3 membership stage to delayed M1.3 assessment.

Outcome rows stay closed until the membership seal, provenance and pre-outcome
reconciliation succeed. Labels are shared. Selection is not recomputed.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

from credit_risk.core.inventory import sha256_file
from credit_risk.analytical_dataset.m13_access import AssessmentRequest, TemporalAccessError
from credit_risk.analytical_dataset.m13_calendar import launch_month_mapping
from credit_risk.analytical_dataset.m13_contract import OUTER_ASSESSMENT_CUTOFF
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.temporal_robustness.m31_access import M31Access, is_control_month, scoring_keys_for_month
from credit_risk.temporal_robustness.m31_contract import ALIAS_FAMILY, STRATEGIES
from credit_risk.temporal_robustness.m34_access import AccessError, open_pinned_session
from credit_risk.temporal_robustness.m34_contract import SOURCE_LIVE, SOURCE_SYNTHETIC
from credit_risk.temporal_robustness.m34_runner import directory_bytes, peak_rss_bytes
from credit_risk.portfolio_decisioning.m41_contract import ContractError
from credit_risk.portfolio_decisioning.m42_adapter import hash_compressed_identity_file
from credit_risk.portfolio_decisioning.m43_seal import SealError
from credit_risk.portfolio_decisioning.m44_cells import cells_from_pooled_rows, pair_cell_from_metrics
from credit_risk.portfolio_decisioning.m44_contract import (
    ADAPTER_VERSION,
    LIVE_EXPECTED_JOINS,
    RESOURCE_LIMITS,
    assessment_identity,
)
from credit_risk.portfolio_decisioning.m44_eval import EvaluationError, OutcomeSpy, evaluate_or_withhold, evaluate_verified_membership
from credit_risk.portfolio_decisioning.m44_membership import MembershipEvalError, reconcile_pre_outcome
from credit_risk.portfolio_decisioning.m44_verify import consume_verified_partition, verify_membership_stage


class AssessmentError(ContractError):
    """Safe assessment failure. Messages never include row contents."""


def _json_default(value: Any) -> Any:
    if isinstance(value, Decimal):
        return format(value, "f")
    raise TypeError(f"unsupported JSON type: {type(value)!r}")


def _write_json(path: Path, payload: Any) -> str:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default) + "\n", encoding="utf-8")
    return sha256_file(path)


def _m13_outcomes(
    session,
    *,
    launch: int,
    month: str,
    recipe: str,
    predictions: tuple | list,
) -> list[dict[str, Any]]:
    request = AssessmentRequest(
        launch=launch,
        scoring_month=month,
        family=ALIAS_FAMILY[recipe],
        strategies=STRATEGIES,
        assessment_cutoff=OUTER_ASSESSMENT_CUTOFF,
        predictions=tuple(predictions),
    )
    try:
        batch = session.reader.later_assessment(request)
    except TemporalAccessError as exc:
        raise AssessmentError(str(exc)) from exc
    records = []
    for row in batch.outcomes:
        label = row.get("binary_label")
        records.append(
            {
                "loan_identifier": row["loan_identifier"],
                "decision_month": row["decision_month"],
                "outcome_state": row["outcome_state"],
                "binary_label": None if label in {None, "", "null"} else int(label),
                "mature": True,
            }
        )
    return records


def _check_m42_refs(
    *,
    rule_path: Path | None,
    profile_path: Path | None,
    expected_rule_digest: str | None,
    expected_profile_digest: str | None,
    required: bool,
) -> dict[str, str]:
    if not required and rule_path is None and profile_path is None:
        return {}
    if rule_path is None or profile_path is None or not expected_rule_digest or not expected_profile_digest:
        raise AssessmentError("assessment requires the retained M4.2 rule and profile pins")
    if not rule_path.is_file() or not profile_path.is_file():
        raise AssessmentError("retained M4.2 reference is missing")
    try:
        rule = json.loads(rule_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AssessmentError("retained M4.2 rule is not valid JSON") from exc
    observed_rule = digest_payload({key: value for key, value in rule.items() if key != "content_digest"})
    if rule.get("content_digest") != observed_rule or observed_rule != expected_rule_digest:
        raise AssessmentError("retained M4.2 rule digest does not match the independent pin")
    observed_profile = sha256_file(profile_path)
    if observed_profile != expected_profile_digest:
        raise AssessmentError("retained M4.2 profile digest does not match the independent pin")
    try:
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AssessmentError("retained M4.2 profile is not valid JSON") from exc
    proposal = dict(profile.get("proposal") or {})
    if str(proposal.get("tau_decimal")) != "0.0093" or str(proposal.get("q_decimal")) != "0.80":
        raise AssessmentError("retained M4.2 profile does not carry the frozen pair")
    return {"rule_digest": observed_rule, "profile_digest": observed_profile}


def _calendar_months() -> list[str]:
    months: list[str] = []
    seen: set[str] = set()
    for row in launch_month_mapping():
        month = str(row["scoring_month"])
        if month not in seen:
            seen.add(month)
            months.append(month)
    return months


def preflight_verified_stage(
    *,
    root: Path,
    expected_run_id: str,
    source_kind: str,
    stage_dir: Path,
    expected_config_digest: str,
    expected_seal_digest: str,
    expected_inventory_digest: str,
    expected_summary_digest: str,
    expected_upstream_pins: Mapping[str, str],
    allow_live: bool = False,
    expected_policy_digest: str | None = None,
    policy_path: Path | None = None,
    outcome_identity_path: Path | None = None,
    expected_outcome_digest: str | None = None,
    require_live_pins: bool = False,
    rule_path: Path | None = None,
    profile_path: Path | None = None,
    expected_rule_digest: str | None = None,
    expected_profile_digest: str | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify the sealed stage and reconcile membership without opening outcomes."""
    started = time.perf_counter()
    kind = str(source_kind or "").strip()
    if kind not in {SOURCE_SYNTHETIC, SOURCE_LIVE}:
        raise AssessmentError("source kind must be declared explicitly")
    if kind == SOURCE_LIVE and not allow_live:
        raise AssessmentError("live source is not authorized in this execution")
    if out_dir is not None and Path(out_dir).exists() and any(Path(out_dir).iterdir()):
        raise AssessmentError("assessment output directory already exists")

    closed = open_pinned_session(
        Path(root),
        expected_run_id=expected_run_id,
        source_kind=kind,
        include_outcomes=False,
        allow_live=allow_live,
    )
    if closed.include_outcomes or closed.reader.tables.outcomes is not None:
        raise AssessmentError("pre-outcome session loaded outcome rows")
    reads = {
        "include_outcomes_before_verification": False,
        "outcome_rows_loaded_before_verification": False,
        "identity_outcome_hash": None,
        "assessment_calls": 0,
        "rescored": False,
        "reselected": False,
        "refitted": False,
    }
    if outcome_identity_path is not None:
        observed = hash_compressed_identity_file(Path(outcome_identity_path))
        reads["identity_outcome_hash"] = observed
        if expected_outcome_digest is not None and observed != expected_outcome_digest:
            raise AssessmentError("compressed outcome identity does not match the independent pin")
    m42 = _check_m42_refs(
        rule_path=rule_path,
        profile_path=profile_path,
        expected_rule_digest=expected_rule_digest,
        expected_profile_digest=expected_profile_digest,
        required=kind == SOURCE_LIVE or require_live_pins,
    )
    try:
        verified = verify_membership_stage(
            out_dir=Path(stage_dir),
            expected_config_digest=expected_config_digest,
            expected_seal_digest=expected_seal_digest,
            expected_inventory_digest=expected_inventory_digest,
            expected_summary_digest=expected_summary_digest,
            expected_upstream_pins=dict(expected_upstream_pins),
            expected_policy_digest=expected_policy_digest,
            policy_path=policy_path,
        )
    except SealError as exc:
        raise AssessmentError(str(exc)) from exc

    def _pre_months():
        for month in _calendar_months():
            yield month, consume_verified_partition(verified, month)

    try:
        pre_outcome = reconcile_pre_outcome(_pre_months(), require_live_pins=require_live_pins or kind == SOURCE_LIVE)
    except (SealError, MembershipEvalError) as exc:
        raise AssessmentError(str(exc)) from exc

    access = M31Access(closed.reader)
    expected_keys_by_month = {}
    for month in _calendar_months():
        expected_keys = scoring_keys_for_month(access, month)
        expected_keys_by_month[month] = expected_keys
        observed = {
            (str(row["loan_identifier"]), str(row["decision_month"]))
            for row in consume_verified_partition(verified, month)
        }
        if observed != {(loan, decision) for loan, decision in expected_keys}:
            raise AssessmentError("sealed membership coverage does not match the independent eligible keys")
    closed.recheck()
    if policy_path is not None and expected_policy_digest is not None:
        policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
        observed_policy = digest_payload({key: value for key, value in policy.items() if key != "content_digest"})
        if observed_policy != expected_policy_digest:
            raise AssessmentError("retained policy digest changed during preflight")
    payload = {
        "adapter_version": ADAPTER_VERSION,
        "assessment_identity": assessment_identity(),
        "reads": reads,
        "pre_outcome": pre_outcome,
        "m42_pins": m42,
        "identities": {
            "config_digest": verified.config_digest,
            "seal_digest": verified.seal_digest,
            "inventory_digest": verified.inventory_digest,
            "summary_digest": verified.summary_digest,
        },
        "elapsed_seconds": round(time.perf_counter() - started, 6),
        "peak_rss_bytes": peak_rss_bytes(),
        "expected_keys_by_month": expected_keys_by_month,
    }
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        digest = _write_json(
            Path(out_dir) / "preflight.json",
            {
                "pre_outcome": pre_outcome,
                "reads": reads,
                "m42_pins": m42,
                "identities": payload["identities"],
                "outcome_calls": 0,
            },
        )
        payload["preflight_digest"] = digest
        payload["disk_bytes"] = directory_bytes(Path(out_dir))
    return payload


def _monthly_cells(monthly: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cells = []
    for month_report in monthly:
        month = str(month_report["decision_month"])
        for unit in month_report["units"]:
            control = is_control_month(int(unit["launch"]), month)
            for pair, payload in unit["pairs"].items():
                cells.append(
                    pair_cell_from_metrics(
                        launch=int(unit["launch"]),
                        recipe=str(unit["recipe"]),
                        policy_id=str(unit["policy_id"]),
                        pair=str(pair),
                        scenario_id=str(unit["scenario_id"]),
                        metrics=payload["pair"],
                        decision_month=month,
                        calendar_year=int(month[:4]),
                        control=control,
                    )
                )
    return cells


def assess_verified_stage(
    *,
    root: Path,
    expected_run_id: str,
    source_kind: str,
    stage_dir: Path,
    expected_config_digest: str,
    expected_seal_digest: str,
    expected_inventory_digest: str,
    expected_summary_digest: str,
    expected_upstream_pins: Mapping[str, str],
    allow_live: bool = False,
    authorize_assessment: bool = False,
    expected_policy_digest: str | None = None,
    policy_path: Path | None = None,
    outcome_identity_path: Path | None = None,
    expected_outcome_digest: str | None = None,
    expected_joins: int | None = None,
    require_live_pins: bool = False,
    rule_path: Path | None = None,
    profile_path: Path | None = None,
    expected_rule_digest: str | None = None,
    expected_profile_digest: str | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    kind = str(source_kind or "").strip()
    if kind not in {SOURCE_SYNTHETIC, SOURCE_LIVE}:
        raise AssessmentError("source kind must be declared explicitly")
    if kind == SOURCE_LIVE and not allow_live:
        raise AssessmentError("live source is not authorized in this execution")
    if not authorize_assessment:
        raise AssessmentError("assessment is not authorized in this execution")
    if out_dir is not None and Path(out_dir).exists() and any(Path(out_dir).iterdir()):
        raise AssessmentError("assessment output directory already exists")

    preflight = preflight_verified_stage(
        root=root,
        expected_run_id=expected_run_id,
        source_kind=kind,
        stage_dir=stage_dir,
        expected_config_digest=expected_config_digest,
        expected_seal_digest=expected_seal_digest,
        expected_inventory_digest=expected_inventory_digest,
        expected_summary_digest=expected_summary_digest,
        expected_upstream_pins=expected_upstream_pins,
        allow_live=allow_live,
        expected_policy_digest=expected_policy_digest,
        policy_path=policy_path,
        outcome_identity_path=outcome_identity_path,
        expected_outcome_digest=expected_outcome_digest,
        require_live_pins=require_live_pins or kind == SOURCE_LIVE,
        rule_path=rule_path,
        profile_path=profile_path,
        expected_rule_digest=expected_rule_digest,
        expected_profile_digest=expected_profile_digest,
        out_dir=None,
    )
    expected_keys_by_month = preflight["expected_keys_by_month"]
    reads = dict(preflight["reads"])

    opened = open_pinned_session(
        Path(root),
        expected_run_id=expected_run_id,
        source_kind=kind,
        include_outcomes=True,
        allow_live=allow_live,
    )
    if not opened.include_outcomes or opened.reader.tables.outcomes is None:
        raise AssessmentError("authorized assessment session did not load outcome rows")

    def _callback(launch: int, month: str, recipe: str, predictions):
        return _m13_outcomes(opened, launch=launch, month=month, recipe=recipe, predictions=predictions)

    spy = OutcomeSpy(_callback)
    joins = expected_joins
    if joins is None and (require_live_pins or kind == SOURCE_LIVE):
        joins = LIVE_EXPECTED_JOINS
    try:
        result = evaluate_verified_membership(
            stage_dir=Path(stage_dir),
            expected_config_digest=expected_config_digest,
            expected_seal_digest=expected_seal_digest,
            expected_inventory_digest=expected_inventory_digest,
            expected_summary_digest=expected_summary_digest,
            expected_upstream_pins=expected_upstream_pins,
            outcomes=spy,
            expected_policy_digest=expected_policy_digest,
            policy_path=policy_path,
            require_live_pins=require_live_pins or kind == SOURCE_LIVE,
            expected_joins=joins,
            expected_keys_by_month=expected_keys_by_month,
        )
    except (SealError, EvaluationError, MembershipEvalError, AssessmentError, AccessError) as exc:
        raise AssessmentError(str(exc)) from exc
    opened.recheck()
    if policy_path is not None and expected_policy_digest is not None:
        policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
        observed_policy = digest_payload({key: value for key, value in policy.items() if key != "content_digest"})
        if observed_policy != expected_policy_digest:
            raise AssessmentError("retained policy digest changed before result release")
    if rule_path is not None and profile_path is not None:
        _check_m42_refs(
            rule_path=rule_path,
            profile_path=profile_path,
            expected_rule_digest=expected_rule_digest,
            expected_profile_digest=expected_profile_digest,
            required=True,
        )
    reads["assessment_calls"] = spy.calls
    reads["include_outcomes_after_verification"] = True
    rss = peak_rss_bytes()
    if rss > int(RESOURCE_LIMITS["peak_rss_bytes_budget"]):
        raise AssessmentError("assessment exceeded the memory budget")
    monthly_cells = _monthly_cells(result["monthly"])
    pooled_cells = cells_from_pooled_rows(result["maintenance"], control=False)
    control_cells = cells_from_pooled_rows(result["controls"], control=True)
    year_cells = cells_from_pooled_rows(result["calendar_year"], control=False)
    payload = {
        "adapter_version": ADAPTER_VERSION,
        "assessment_identity": assessment_identity(),
        "reads": reads,
        "result": result,
        "elapsed_seconds": round(time.perf_counter() - started, 6),
        "peak_rss_bytes": rss,
        "disk_bytes": 0 if out_dir is None else directory_bytes(Path(out_dir)),
        "preflight": {
            "pre_outcome": preflight["pre_outcome"],
            "identities": preflight["identities"],
            "m42_pins": preflight["m42_pins"],
        },
    }
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        digests = {
            "assessment_summary.json": _write_json(
                Path(out_dir) / "assessment_summary.json",
                {
                    "evaluation_version": result["evaluation_version"],
                    "outcome_calls": result["outcome_calls"],
                    "pre_outcome_support": result["pre_outcome"]["support"],
                    "unique_maintenance": result["unique_maintenance"],
                    "launch_maintenance_support": result["launch_maintenance_support"],
                    "memory": result["memory"],
                    "identities": result["identities"],
                    "rescored": False,
                    "reselected": False,
                },
            ),
            "assessment_aggregates.json": _write_json(
                Path(out_dir) / "assessment_aggregates.json",
                {
                    "pre_outcome": result["pre_outcome"],
                    "maintenance": result["maintenance"],
                    "controls": result["controls"],
                    "calendar_year": result["calendar_year"],
                    "h6": result["h6"],
                    "launch_maintenance_support": result["launch_maintenance_support"],
                    "unique_maintenance": result["unique_maintenance"],
                    "identities": result["identities"],
                    "reads": reads,
                },
            ),
            "assessment_monthly.json": _write_json(Path(out_dir) / "assessment_monthly.json", result["monthly"]),
            "assessment_cells.json": _write_json(
                Path(out_dir) / "assessment_cells.json",
                {
                    "monthly": monthly_cells,
                    "maintenance": pooled_cells,
                    "controls": control_cells,
                    "calendar_year": year_cells,
                },
            ),
        }
        payload["disk_bytes"] = directory_bytes(Path(out_dir))
        if payload["disk_bytes"] > int(RESOURCE_LIMITS["evaluation_disk_bytes_budget"]):
            raise AssessmentError("assessment exceeded the disk budget")
        payload["output_digests"] = digests
        payload["summary_digest"] = digests["assessment_summary.json"]
    _ = (evaluate_or_withhold,)
    return payload
