"""Streaming verification of a sealed M4.3 membership stage.

Verification completes before any outcome callback. Partition bytes are
consumed one month at a time and rehashed on every later use.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from credit_risk.core.inventory import sha256_file
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.temporal_robustness.m31_contract import PRIMARY_ALIASES, STRATEGIES
from credit_risk.portfolio_decisioning.m41_calendar import authorized_launch_months, reject_decision_month_before_read
from credit_risk.portfolio_decisioning.m41_contract import IntegrityError, parse_upb
from credit_risk.portfolio_decisioning.m43_contract import (
    GAIN_PER_UPB,
    LOSS_BASE,
    LOSS_DOUBLE,
    LOSS_HALF,
    MEMBERSHIP_FIELDS,
    Q_DECLARED,
    TAU_DECLARED,
)
from credit_risk.portfolio_decisioning.m43_membership import parse_flag
from credit_risk.portfolio_decisioning.m43_seal import (
    CONFIG_FILENAME,
    INVENTORY_FILENAME,
    SEAL_FILENAME,
    STATUS_FILENAME,
    SUMMARY_FILENAME,
    SealError,
    iter_membership_bytes,
    read_json,
    require_digest,
    sha256_bytes,
)
from credit_risk.analytical_dataset.m13_calendar import launch_month_mapping


@dataclass
class VerifiedMembership:
    out_dir: Path
    config: dict[str, Any]
    seal: dict[str, Any]
    summary: dict[str, Any]
    inventory: tuple[dict[str, Any], ...]
    inventory_by_month: dict[str, dict[str, Any]]
    config_digest: str
    seal_digest: str
    inventory_digest: str
    summary_digest: str
    n_physical_rows: int
    upstream_pins: dict[str, str]


def _active_launches(month: str) -> tuple[int, ...]:
    return tuple(
        sorted({int(row["launch"]) for row in launch_month_mapping() if str(row["scoring_month"]) == month})
    )


def assert_complete_month(rows: tuple[dict[str, Any], ...], *, month: str) -> dict[str, Any]:
    reject_decision_month_before_read(month)
    if not rows:
        raise SealError("membership partition is empty")
    seen: set[tuple[Any, ...]] = set()
    units: dict[tuple[int, str, str], set[str]] = {}
    exposure: dict[str, Any] = {}
    n_skips = 0
    for row in rows:
        missing = [name for name in MEMBERSHIP_FIELDS if name not in row]
        if missing:
            raise SealError("membership partition schema mismatch")
        if str(row["decision_month"]) != month:
            raise SealError("membership row month does not match the partition")
        if str(row["recipe"]) not in PRIMARY_ALIASES:
            raise SealError("membership partition contains a discarded recipe")
        if str(row["strategy"]) not in STRATEGIES:
            raise SealError("membership strategy is not declared")
        if row.get("predicted_probability") in {None, ""}:
            raise SealError("sealed membership is missing a stored probability")
        key = (
            str(row["loan_identifier"]),
            str(row["decision_month"]),
            int(row["launch"]),
            str(row["recipe"]),
            str(row["strategy"]),
        )
        if key in seen:
            raise SealError("membership key is duplicated")
        seen.add(key)
        selected_abs = parse_flag(row["selected_absolute"])
        selected_quota = parse_flag(row["selected_fixed_share"])
        if (not selected_abs) or (not selected_quota):
            n_skips += 1
        upb = parse_upb(row["entry_upb"])
        loan_id = str(row["loan_identifier"])
        previous = exposure.get(loan_id)
        if previous is None:
            exposure[loan_id] = upb
        elif previous != upb:
            raise SealError("membership exposure is not identical across units")
        units.setdefault((int(row["launch"]), str(row["recipe"]), str(row["strategy"])), set()).add(loan_id)
    expected_units = {
        (launch, recipe, strategy)
        for launch in _active_launches(month)
        for recipe in PRIMARY_ALIASES
        for strategy in STRATEGIES
    }
    if set(units) != expected_units:
        raise SealError("sealed partition coverage is incomplete")
    loan_ids = set(exposure)
    for observed in units.values():
        if observed != loan_ids:
            raise SealError("sealed unit coverage does not match the monthly eligible keys")
    if n_skips == 0 and loan_ids:
        # A complete month always retains skips unless every loan is selected
        # under both policies. Zero skip flags is allowed only when every row
        # is selected under both policies.
        both_selected = all(
            parse_flag(row["selected_absolute"]) and parse_flag(row["selected_fixed_share"]) for row in rows
        )
        if not both_selected:
            raise SealError("membership partition omitted skipped decisions")
    return {"n_loans": len(loan_ids), "n_rows": len(rows), "n_skip_flags": n_skips}


def _assert_frozen_economics(config: dict[str, Any]) -> None:
    policy = dict(config.get("policy") or {})
    if str(policy.get("tau_declared")) != str(TAU_DECLARED) or str(policy.get("q_declared")) != str(Q_DECLARED):
        raise SealError("sealed policy does not match the frozen pair")
    if str(policy.get("gain_per_upb")) != str(GAIN_PER_UPB):
        raise SealError("sealed gain coefficient does not match the frozen economics")
    if str(policy.get("loss_base")) != str(LOSS_BASE):
        raise SealError("sealed base loss coefficient does not match the frozen economics")
    if str(policy.get("loss_half")) != str(LOSS_HALF):
        raise SealError("sealed half-loss coefficient does not match the frozen economics")
    if str(policy.get("loss_double")) != str(LOSS_DOUBLE):
        raise SealError("sealed double-loss coefficient does not match the frozen economics")
    schedules = {item["scenario_id"]: item for item in policy.get("schedules") or []}
    expected = {
        "half_loss": (str(GAIN_PER_UPB), str(LOSS_HALF)),
        "base": (str(GAIN_PER_UPB), str(LOSS_BASE)),
        "double_loss": (str(GAIN_PER_UPB), str(LOSS_DOUBLE)),
    }
    if set(schedules) != set(expected):
        raise SealError("sealed payoff schedules do not match the frozen economics")
    for scenario_id, (gain, loss) in expected.items():
        item = schedules[scenario_id]
        if str(item.get("gain_per_upb")) != gain or str(item.get("loss_per_upb")) != loss:
            raise SealError("sealed payoff schedule does not match the frozen economics")


def verify_membership_stage(
    *,
    out_dir: Path,
    expected_config_digest: str,
    expected_seal_digest: str,
    expected_inventory_digest: str,
    expected_summary_digest: str,
    expected_upstream_pins: dict[str, str],
    expected_policy_digest: str | None = None,
    policy_path: Path | None = None,
) -> VerifiedMembership:
    status = read_json(out_dir / STATUS_FILENAME, "stage status")
    if status.get("status") != "SEALED" or status.get("complete") is not True:
        raise SealError("incomplete or failed stage cannot authorize evaluation")
    config_digest = require_digest(expected_config_digest, "expected configuration digest")
    seal_digest = require_digest(expected_seal_digest, "expected seal digest")
    inventory_digest = require_digest(expected_inventory_digest, "expected inventory digest")
    summary_digest = require_digest(expected_summary_digest, "expected summary digest")
    if sha256_file(out_dir / CONFIG_FILENAME) != config_digest:
        raise SealError("membership configuration does not match the independent pin")
    if sha256_file(out_dir / SEAL_FILENAME) != seal_digest:
        raise SealError("membership seal does not match the independent pin")
    if sha256_file(out_dir / INVENTORY_FILENAME) != inventory_digest:
        raise SealError("partition inventory does not match the independent pin")
    if sha256_file(out_dir / SUMMARY_FILENAME) != summary_digest:
        raise SealError("membership summary does not match the independent pin")
    config = read_json(out_dir / CONFIG_FILENAME, "membership configuration")
    seal = read_json(out_dir / SEAL_FILENAME, "membership seal")
    summary = read_json(out_dir / SUMMARY_FILENAME, "membership summary")
    inventory_payload = read_json(out_dir / INVENTORY_FILENAME, "partition inventory")
    if seal.get("complete") is not True or seal.get("status") != "SEALED":
        raise SealError("incomplete or failed stage cannot authorize evaluation")
    seal_body = {key: value for key, value in seal.items() if key != "digest"}
    if seal.get("digest") != digest_payload(seal_body):
        raise SealError("membership seal digest does not match the seal body")
    if seal.get("config_digest") != config_digest:
        raise SealError("membership seal is not linked to the configuration pin")
    if seal.get("summary_digest") != summary_digest:
        raise SealError("membership seal is not linked to the summary pin")
    _assert_frozen_economics(config)
    if expected_policy_digest is not None:
        token = require_digest(expected_policy_digest, "expected policy digest")
        if policy_path is None or not policy_path.is_file():
            raise SealError("retained policy configuration is missing")
        policy = read_json(policy_path, "retained policy configuration")
        observed = digest_payload({key: value for key, value in policy.items() if key != "content_digest"})
        if policy.get("content_digest") != observed or observed != token:
            raise SealError("retained policy digest does not match the independent pin")
    pins = {}
    for role, expected in expected_upstream_pins.items():
        token = require_digest(expected, f"expected {role} digest")
        if str((seal.get("upstream_pins") or {}).get(role)) != token:
            raise SealError("membership seal upstream pin does not match the independent expectation")
        if str((config.get("upstream_pins") or {}).get(role)) != token:
            raise SealError("membership configuration upstream pin does not match the independent expectation")
        pins[role] = token
    partitions = tuple(dict(item) for item in inventory_payload.get("partitions") or [])
    if not partitions or inventory_payload.get("complete") is not True:
        raise SealError("partition inventory is incomplete")
    if seal.get("inventory_digest") != digest_payload(list(partitions)):
        raise SealError("seal inventory digest does not match the partition inventory")
    calendar_months = []
    seen_months: set[str] = set()
    for row in authorized_launch_months():
        month = str(row["scoring_month"])
        if month not in seen_months:
            seen_months.add(month)
            calendar_months.append(month)
    observed_months = [str(item["decision_month"]) for item in partitions]
    if observed_months != calendar_months:
        raise SealError("partition inventory does not cover the frozen calendar")
    n_rows = 0
    inventory_by_month: dict[str, dict[str, Any]] = {}
    for item in partitions:
        month = str(item["decision_month"])
        path = out_dir / str(item["path"])
        data = path.read_bytes()
        if sha256_bytes(data) != item.get("sha256"):
            raise SealError("partition bytes do not match the sealed inventory")
        rows = iter_membership_bytes(data)
        if len(rows) != int(item["n_rows"]):
            raise SealError("partition row count does not match the sealed inventory")
        assert_complete_month(rows, month=month)
        n_rows += len(rows)
        inventory_by_month[month] = dict(item)
        del rows
        del data
    return VerifiedMembership(
        out_dir=out_dir,
        config=config,
        seal=seal,
        summary=summary,
        inventory=partitions,
        inventory_by_month=inventory_by_month,
        config_digest=config_digest,
        seal_digest=seal_digest,
        inventory_digest=inventory_digest,
        summary_digest=summary_digest,
        n_physical_rows=n_rows,
        upstream_pins=pins,
    )


def consume_verified_partition(verified: VerifiedMembership, month: str) -> tuple[dict[str, Any], ...]:
    item = verified.inventory_by_month.get(month)
    if item is None:
        raise SealError("requested month is outside the verified inventory")
    path = verified.out_dir / str(item["path"])
    data = path.read_bytes()
    if sha256_bytes(data) != item.get("sha256"):
        raise SealError("partition bytes changed after verification")
    rows = iter_membership_bytes(data)
    if len(rows) != int(item["n_rows"]):
        raise SealError("partition row count changed after verification")
    assert_complete_month(rows, month=month)
    return rows


def recheck_membership_stage(verified: VerifiedMembership) -> None:
    if sha256_file(verified.out_dir / CONFIG_FILENAME) != verified.config_digest:
        raise SealError("membership configuration changed after verification")
    if sha256_file(verified.out_dir / SEAL_FILENAME) != verified.seal_digest:
        raise SealError("membership seal changed after verification")
    if sha256_file(verified.out_dir / INVENTORY_FILENAME) != verified.inventory_digest:
        raise SealError("partition inventory changed after verification")
    if sha256_file(verified.out_dir / SUMMARY_FILENAME) != verified.summary_digest:
        raise SealError("membership summary changed after verification")
    for item in verified.inventory:
        path = verified.out_dir / str(item["path"])
        if sha256_file(path) != item.get("sha256"):
            raise SealError("partition bytes changed after verification")


_ = IntegrityError
