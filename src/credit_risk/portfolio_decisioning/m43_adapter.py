"""Stage sealed portfolio membership from a verified M3.4b replay.

The adapter reuses outcome-free verification, recovers exact entry UPB from
the pinned M1.3 scoring view and writes compact membership. It never assesses,
refits, rescores, reprofiles or loads outcome rows.
"""

from __future__ import annotations

import json
import shutil
import time
from collections import defaultdict
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

from credit_risk.core.inventory import sha256_file
from credit_risk.analytical_dataset.m13_calendar import launch_month_mapping
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.predictive_benchmark.m25_manifest import environment_versions, lockfile_fingerprint
from credit_risk.temporal_robustness.m31_access import M31Access, is_control_month
from credit_risk.temporal_robustness.m31_contract import PRIMARY_ALIASES, STRATEGIES
from credit_risk.temporal_robustness.m31_seal import SealIntegrityError, consume_verified_partition, verify_and_release
from credit_risk.temporal_robustness.m34_access import AccessError, open_pinned_session
from credit_risk.temporal_robustness.m34_contract import SOURCE_LIVE, SOURCE_SYNTHETIC
from credit_risk.temporal_robustness.m34_runner import (
    RunnerStop,
    _assert_code_identity,
    _verify_stage_bind,
    directory_bytes,
    peak_rss_bytes,
)
from credit_risk.portfolio_decisioning.m41_calendar import calendar_support
from credit_risk.portfolio_decisioning.m41_contract import ORDERED_PAIRS, ContractError, format_decimal, parse_upb
from credit_risk.portfolio_decisioning.m42_adapter import (
    AdapterError as ProfileAdapterError,
    _assert_bind_links,
    _assert_prepared_identity,
    _block_assessment,
    _load_prepared_config,
    _require_four_pins,
    _require_sixteen_units,
    _restore_assessment,
    hash_compressed_identity_file,
    refuse_outcome_row_access,
)
from credit_risk.portfolio_decisioning.m43_contract import (
    ADAPTER_VERSION,
    CONTRACT_VERSION,
    MEMORY_BOUND,
    LIVE_EXPECTED_SUPPORT,
    RESOURCE_LIMITS,
    SCHEMA_VERSION,
    SEAL_VERSION,
    TAU_DECLARED,
    Q_DECLARED,
    frozen_policy,
    frozen_policy_identity,
    policy_payload,
)
from credit_risk.portfolio_decisioning.m43_membership import (
    accumulate_pair_switches,
    control_cell_reach,
    empty_switch_bucket,
    parse_flag,
    serialize_bucket,
    stage_month_membership,
)
from credit_risk.portfolio_decisioning.m43_seal import (
    SealError,
    code_identity,
    membership_bytes,
    publish_seal,
    sha256_bytes,
    verify_membership_seal,
    write_failed_status,
    write_json,
)
from credit_risk.portfolio_decisioning.m43_upb import recover_month_exposure


class MembershipError(ContractError):
    """Safe membership failure. Messages never include row contents."""


def _months() -> list[str]:
    months: list[str] = []
    seen: set[str] = set()
    for row in launch_month_mapping():
        month = str(row["scoring_month"])
        if month not in seen:
            seen.add(month)
            months.append(month)
    return months


def _active_launches(month: str) -> tuple[int, ...]:
    return tuple(
        sorted({int(row["launch"]) for row in launch_month_mapping() if str(row["scoring_month"]) == month})
    )


def _require_policy(policy_tau: Any, policy_q: Any) -> None:
    if str(policy_tau) != str(TAU_DECLARED) or str(policy_q) not in {str(Q_DECLARED), "0.8", "0.80"}:
        raise MembershipError("membership policy does not match the frozen M4.2 pair")


def _check_profile_refs(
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
        raise MembershipError("membership staging requires the retained M4.2 rule and profile pins")
    if not rule_path.is_file() or not profile_path.is_file():
        raise MembershipError("retained M4.2 reference is missing")
    try:
        rule = json.loads(rule_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise MembershipError("retained M4.2 rule is not valid JSON") from exc
    observed_rule = digest_payload({key: value for key, value in rule.items() if key != "content_digest"})
    if rule.get("content_digest") != observed_rule or observed_rule != expected_rule_digest:
        raise MembershipError("retained M4.2 rule digest does not match the independent pin")
    observed_profile = sha256_file(profile_path)
    if observed_profile != expected_profile_digest:
        raise MembershipError("retained M4.2 profile digest does not match the independent pin")
    try:
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise MembershipError("retained M4.2 profile is not valid JSON") from exc
    proposal = dict(profile.get("proposal") or {})
    if str(proposal.get("tau_decimal")) != "0.0093" or str(proposal.get("q_decimal")) != "0.80":
        raise MembershipError("retained M4.2 profile does not carry the frozen pair")
    return {
        "rule_digest": observed_rule,
        "profile_digest": observed_profile,
    }


def stage_verified_membership(
    *,
    root: Path,
    expected_run_id: str,
    source_kind: str,
    stage_dir: Path,
    expected_pins: Mapping[str, str],
    out_dir: Path,
    code_root: Path,
    allow_live: bool = False,
    include_outcomes: bool = False,
    prepared_config_path: Path | None = None,
    outcome_identity_path: Path | None = None,
    expected_unique_scoring_loans: int | None = None,
    expected_support: Mapping[str, Any] | None = None,
    policy_tau: Any = TAU_DECLARED,
    policy_q: Any = Q_DECLARED,
    rule_path: Path | None = None,
    profile_path: Path | None = None,
    expected_rule_digest: str | None = None,
    expected_profile_digest: str | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        refuse_outcome_row_access(include_outcomes=include_outcomes)
    except ProfileAdapterError as exc:
        raise MembershipError("outcome-row access is not authorized for membership staging") from exc
    _require_policy(policy_tau, policy_q)
    try:
        pins = _require_four_pins(expected_pins)
    except ProfileAdapterError as exc:
        raise MembershipError(str(exc)) from exc
    kind = str(source_kind or "").strip()
    if kind not in {SOURCE_SYNTHETIC, SOURCE_LIVE}:
        raise MembershipError("source kind must be declared explicitly")
    if kind == SOURCE_LIVE and not allow_live:
        raise MembershipError("live source is not authorized in this execution")
    if Path(out_dir).exists() and any(Path(out_dir).iterdir()):
        raise MembershipError("membership output directory already exists")
    profile_refs = _check_profile_refs(
        rule_path=rule_path,
        profile_path=profile_path,
        expected_rule_digest=expected_rule_digest,
        expected_profile_digest=expected_profile_digest,
        required=(kind == SOURCE_LIVE),
    )
    session = open_pinned_session(
        Path(root),
        expected_run_id=expected_run_id,
        source_kind=kind,
        include_outcomes=False,
        allow_live=allow_live,
    )
    if session.include_outcomes or session.reader.tables.outcomes is not None:
        raise MembershipError("pinned session loaded outcome rows")
    assessment_calls = _block_assessment(session.reader)
    reads = {
        "include_outcomes": False,
        "outcome_rows_loaded": False,
        "assessment_calls": 0,
        "identity_outcome_hash": None,
        "months_consumed": 0,
        "verify_and_release": True,
        "verify_and_assess": False,
        "refitted": False,
        "rescored": False,
        "reprofiled": False,
        "scoring_exposure": True,
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    failed = False
    try:
        if outcome_identity_path is not None:
            reads["identity_outcome_hash"] = hash_compressed_identity_file(outcome_identity_path)
        if prepared_config_path is not None:
            prepared = _load_prepared_config(Path(prepared_config_path), pins["prepared_config"])
            if prepared.get("run_id") != expected_run_id or prepared.get("source_kind") != kind:
                raise MembershipError("prepared configuration does not match the requested run")
            _assert_prepared_identity(prepared, session)
            if kind == SOURCE_LIVE:
                try:
                    _assert_code_identity(prepared, Path(root))
                except RunnerStop as exc:
                    raise MembershipError(str(exc)) from exc
        elif kind == SOURCE_LIVE:
            raise MembershipError("live membership staging requires the pinned prepared configuration")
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
        calendar = calendar_support()
        if calendar["n_launch_months"] != 213 or calendar["n_distinct_months"] != 129:
            raise MembershipError("verified calendar support does not match 213/129")
        policy = frozen_policy()
        inventory = []
        unique_loans: set[str] = set()
        unique_control_loans: set[str] = set()
        unique_maintenance_loans: set[str] = set()
        peak_upstream_rows = 0
        peak_membership_rows = 0
        n_physical = 0
        n_control_pairs = 0
        n_maintenance_pairs = 0
        n_control_launch_months = 0
        n_maintenance_launch_months = 0
        maintenance_pairs_by_launch = {launch: 0 for launch in (2008, 2010, 2013, 2016)}
        control_months: set[str] = set()
        maintenance_months: set[str] = set()
        upb_sum = Decimal("0")
        switches: dict[str, dict[str, Any]] = {}
        control_cells: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
        months = _months()
        for month in months:
            if month >= "2018-10":
                raise MembershipError("decision month is outside the development scoring boundary")
            raw_rows = consume_verified_partition(verified, month)
            reads["months_consumed"] += 1
            peak_upstream_rows = max(peak_upstream_rows, len(raw_rows))
            exposure = recover_month_exposure(access, month)
            eligible_keys = tuple(exposure)
            for loan_identifier, _decision_month in eligible_keys:
                unique_loans.add(loan_identifier)
            membership = stage_month_membership(
                raw_rows,
                month=month,
                eligible_keys=eligible_keys,
                exposure=exposure,
                policy=policy,
            )
            payload = membership_bytes(membership)
            relative = f"partitions/{month}.csv.gz"
            path = Path(out_dir) / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            peak_membership_rows = max(peak_membership_rows, len(membership))
            n_physical += len(membership)
            inventory.append(
                {
                    "path": relative,
                    "sha256": sha256_bytes(payload),
                    "n_rows": len(membership),
                    "decision_month": month,
                }
            )
            n_keys = len(eligible_keys)
            month_upb = sum((item["amount"] for item in exposure.values()), Decimal("0"))
            upb_sum += month_upb
            for launch in _active_launches(month):
                if is_control_month(launch, month):
                    n_control_pairs += n_keys
                    n_control_launch_months += 1
                    control_months.add(month)
                    unique_control_loans.update(loan for loan, _ in eligible_keys)
                else:
                    n_maintenance_pairs += n_keys
                    n_maintenance_launch_months += 1
                    maintenance_months.add(month)
                    maintenance_pairs_by_launch[launch] += n_keys
                    unique_maintenance_loans.update(loan for loan, _ in eligible_keys)
            by_unit: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
            for row in membership:
                by_unit[(int(row["launch"]), str(row["recipe"]), str(row["strategy"]))].append(row)
            for launch in _active_launches(month):
                for recipe in PRIMARY_ALIASES:
                    for strategy in STRATEGIES:
                        unit_rows = by_unit[(launch, recipe, strategy)]
                        if is_control_month(launch, month) and strategy == "F":
                            control_cells[(launch, month, recipe)] = list(unit_rows)
                    if not is_control_month(launch, month):
                        indexed = {
                            strategy: {
                                row["loan_identifier"]: row
                                for row in by_unit[(launch, recipe, strategy)]
                            }
                            for strategy in STRATEGIES
                        }
                        for policy_id, flag in (
                            ("absolute_risk_limit", "selected_absolute"),
                            ("fixed_share", "selected_fixed_share"),
                        ):
                            for left, right in ORDERED_PAIRS:
                                key = f"{launch}|{recipe}|{policy_id}|{left}->{right}"
                                bucket = switches.setdefault(key, empty_switch_bucket())
                                for loan_identifier, row_a in indexed[left].items():
                                    row_b = indexed[right][loan_identifier]
                                    accumulate_pair_switches(
                                        bucket,
                                        selected_a=parse_flag(row_a[flag]),
                                        selected_b=parse_flag(row_b[flag]),
                                        upb=parse_upb(row_a["entry_upb"]),
                                        near=parse_flag(row_a["near_band"]),
                                    )
                        f_quota = tuple(
                            sorted(
                                loan
                                for loan, row in indexed["F"].items()
                                if parse_flag(row["selected_fixed_share"])
                            )
                        )
                        c_quota = tuple(
                            sorted(
                                loan
                                for loan, row in indexed["C"].items()
                                if parse_flag(row["selected_fixed_share"])
                            )
                        )
                        if f_quota != c_quota:
                            raise MembershipError("F and C fixed-share membership must match exactly")
            del raw_rows
            del membership
            del exposure
        if expected_unique_scoring_loans is not None and len(unique_loans) != expected_unique_scoring_loans:
            raise MembershipError("unique eligible scoring-loan count does not match the independent expectation")
        n_cells = 0
        abs_sum = Decimal("0")
        quota_sum = Decimal("0")
        for cell_rows in control_cells.values():
            stats = control_cell_reach(cell_rows, policy=policy)
            n_cells += 1
            abs_sum += Decimal(stats["n_absolute"]) / Decimal(stats["n_eligible"])
            quota_sum += Decimal(stats["n_quota"]) / Decimal(stats["n_eligible"])
        if n_cells != 144:
            raise MembershipError("control-year support is incomplete")
        mean_abs = abs_sum / Decimal(n_cells)
        mean_quota = quota_sum / Decimal(n_cells)
        if kind == SOURCE_LIVE:
            reported_abs = format(mean_abs, ".16f")
            reported_quota = format(mean_quota, ".16f")
            if reported_abs != "0.7996019814524445" or reported_quota != "0.7999023147109229":
                raise MembershipError("control reach does not match the retained M4.2 aggregates")
        support = {
            "n_unique_scoring_loans": len(unique_loans),
            "n_control_launch_months": n_control_launch_months,
            "n_control_pairs": n_control_pairs,
            "n_control_months": len(control_months),
            "n_maintenance_launch_months": n_maintenance_launch_months,
            "n_maintenance_pairs": n_maintenance_pairs,
            "n_maintenance_months": len(maintenance_months),
            "n_unique_maintenance_loans": len(unique_maintenance_loans),
            "maintenance_pairs_by_launch": maintenance_pairs_by_launch,
            "n_total_pairs": n_control_pairs + n_maintenance_pairs,
            "n_physical_rows": n_physical,
            "n_loan_launch_recipe_arm": n_physical,
            "n_logical_policy_decisions": n_physical * 2,
            "n_control_cells": n_cells,
            "control_equal_cell_threshold_reach": format(mean_abs, "f"),
            "control_equal_cell_quota_reach": format(mean_quota, "f"),
            "eligible_upb_sum_over_months": format_decimal(upb_sum),
        }
        required_support = dict(expected_support or {})
        if kind == SOURCE_LIVE and not required_support:
            required_support = dict(LIVE_EXPECTED_SUPPORT)
        if required_support:
            for key, expected in required_support.items():
                observed = support.get(key)
                if key == "maintenance_pairs_by_launch":
                    if {str(k): int(v) for k, v in dict(observed).items()} != {
                        str(k): int(v) for k, v in dict(expected).items()
                    }:
                        raise MembershipError("maintenance pair counts do not match the independent expectation")
                elif observed != expected:
                    raise MembershipError("staged support does not match the independent expectation")
        session.recheck()
        consume_verified_partition(verified, months[0])
        config = {
            "adapter_version": ADAPTER_VERSION,
            "contract_version": CONTRACT_VERSION,
            "seal_version": SEAL_VERSION,
            "schema_version": SCHEMA_VERSION,
            "run_id": expected_run_id,
            "source_kind": kind,
            "upstream_pins": dict(pins),
            "profile_refs": profile_refs,
            "policy": policy_payload(),
            "policy_identity": frozen_policy_identity(),
            "calendar": {
                "n_launch_months": 213,
                "n_distinct_months": 129,
                "n_maintenance_launch_months": 165,
                "n_maintenance_distinct_months": 117,
            },
            "code_identity": code_identity(code_root),
            "environment": environment_versions(),
            "lockfile_fingerprint": lockfile_fingerprint(code_root),
            "memory_bound": MEMORY_BOUND,
            "resource_limits": dict(RESOURCE_LIMITS),
            "exposure": "exact_positive_entry_upb_from_m13_scoring_view",
            "ranking": "unrounded_oriented_raw_margin_then_canonical_loan_key",
        }
        summary = {
            "support": support,
            "switches": {key: serialize_bucket(bucket) for key, bucket in sorted(switches.items())},
            "reads": reads,
            "frozen_pair": True,
            "evaluation_authorized": False,
        }
        session.recheck()
        external = publish_seal(out_dir=Path(out_dir), config=config, inventory=inventory, summary=summary)
        verified_seal = verify_membership_seal(
            out_dir=Path(out_dir),
            expected_config_digest=external["config_digest"],
            expected_seal_digest=external["seal_digest"],
            expected_inventory_digest=external["inventory_digest"],
            expected_upstream_pins=pins,
        )
    except (
        MembershipError,
        SealError,
        SealIntegrityError,
        AccessError,
        RunnerStop,
        ProfileAdapterError,
        ContractError,
        OSError,
        ValueError,
    ) as exc:
        failed = True
        write_failed_status(Path(out_dir), str(exc) or "membership staging failed")
        raise MembershipError(str(exc) or "membership staging failed") from exc
    finally:
        reads["assessment_calls"] = assessment_calls["assessment"]
        _restore_assessment(session.reader)
    if assessment_calls["assessment"]:
        raise MembershipError("membership staging called retrospective assessment")
    disk = directory_bytes(Path(out_dir))
    if disk > int(RESOURCE_LIMITS["disk_bytes_budget"]):
        raise MembershipError("membership stage exceeded the disk budget")
    rss = peak_rss_bytes()
    if rss > int(RESOURCE_LIMITS["peak_rss_bytes_budget"]):
        raise MembershipError("membership stage exceeded the memory budget")
    del unique_loans
    del unique_control_loans
    del unique_maintenance_loans
    _ = (json, shutil)
    return {
        "external_digests": {
            "config_digest": external["config_digest"],
            "seal_digest": external["seal_digest"],
            "inventory_digest": external["inventory_digest"],
            "summary_digest": external["summary_digest"],
            "upstream_pins": dict(pins),
        },
        "support": support,
        "switches": summary["switches"],
        "reads": reads,
        "memory": {
            "peak_upstream_rows": peak_upstream_rows,
            "peak_membership_rows": peak_membership_rows,
            "months_written": len(inventory),
            "bound": MEMORY_BOUND,
        },
        "elapsed_seconds": round(time.perf_counter() - started, 6),
        "peak_rss_bytes": rss,
        "disk_bytes": disk,
        "n_physical_rows_verified": verified_seal["n_physical_rows"],
        "failed": failed,
        "evaluation_authorized": False,
    }
