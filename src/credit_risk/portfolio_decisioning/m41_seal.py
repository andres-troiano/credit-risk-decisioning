"""M4.1 synthetic upstream verification and immutable decision seal.

Staging never receives an outcome handle. Incomplete or failed stages cannot
authorize evaluation. External digests are supplied by the caller.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.portfolio_decisioning.m41_calendar import (
    authorized_launch_months,
    calendar_support,
    reject_decision_month_before_read,
    reject_launch_month_before_read,
)
from credit_risk.portfolio_decisioning.m41_contract import (
    CODE_FILES,
    CONTRACT_VERSION,
    DECISION_FIELDS,
    DECLARED_LAUNCHES,
    MEMORY_BOUND,
    POLICIES,
    PRIMARY_ALIASES,
    REPLAY_ALIASES,
    NUMERIC_SEMANTICS,
    NUMERIC_SEMANTICS_VERSION,
    SCHEMA_VERSION,
    SEAL_VERSION,
    STRATEGIES,
    UPSTREAM_PIN_ROLES,
    IntegrityError,
    PolicyConfig,
    format_decimal,
)
from credit_risk.portfolio_decisioning.m41_select import (
    assert_fc_quota_identity,
    assert_strategy_invariants,
    parse_candidate,
    select_pool,
    validate_candidate_coverage,
)


class SealError(IntegrityError):
    """Safe seal failure. Messages never include row contents."""


SEAL_FILENAME = "decision_seal.json"
CONFIG_FILENAME = "decision_config.json"
INVENTORY_FILENAME = "partition_inventory.json"
UPSTREAM_PREPARED = "prepared_config.json"
UPSTREAM_SEAL_CONFIG = "seal_config.json"
UPSTREAM_PREDICTION_SEAL = "prediction_seal.json"
UPSTREAM_BIND = "stage_bind.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def require_digest(value: Any, label: str) -> str:
    token = str(value or "").strip().lower()
    if len(token) != 64 or any(char not in "0123456789abcdef" for char in token):
        raise SealError(f"{label} is missing or malformed")
    return token


def canonical_json(payload: Any) -> bytes:
    return (json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode(
        "utf-8"
    )


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n")


def read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise SealError(f"{label} is missing")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SealError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise SealError(f"{label} must be a JSON object")
    return payload


def code_identity(root: Path) -> dict[str, str]:
    identity = {}
    for relative in CODE_FILES:
        path = root / relative
        if not path.is_file():
            raise SealError("code identity file is missing")
        identity[relative] = sha256_file(path)
    return identity


def write_synthetic_upstream(
    *,
    out_dir: Path,
    months: Mapping[str, Sequence[Mapping[str, Any]]],
    run_id: str = "synthetic-m3-upstream",
    corrupt_lin01: bool = False,
) -> dict[str, str]:
    """Write a 16-unit synthetic M3-equivalent stage and return the four pins."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SealError("upstream output directory already exists")
    out_dir.mkdir(parents=True, exist_ok=True)
    expected_months = []
    seen: set[str] = set()
    for row in authorized_launch_months():
        month = str(row["scoring_month"])
        if month not in seen:
            seen.add(month)
            expected_months.append(month)
    if set(months) != set(expected_months):
        raise SealError("upstream months do not match the authorized calendar")
    prepared = {
        "run_id": run_id,
        "source_kind": "synthetic",
        "launches": list(DECLARED_LAUNCHES),
        "recipes": list(REPLAY_ALIASES),
        "strategies": list(STRATEGIES),
        "n_units": len(DECLARED_LAUNCHES) * len(REPLAY_ALIASES),
    }
    write_json(out_dir / UPSTREAM_PREPARED, prepared)
    seal_config = {
        "run_id": run_id,
        "contract": "synthetic-m3-equivalent",
        "recipes": list(REPLAY_ALIASES),
        "filter_after_verification": list(PRIMARY_ALIASES),
    }
    write_json(out_dir / UPSTREAM_SEAL_CONFIG, seal_config)
    inventory = []
    for month in expected_months:
        rows = [dict(item) for item in months[month]]
        if corrupt_lin01:
            for row in rows:
                if str(row.get("recipe")) == "LIN-01":
                    row["predicted_probability"] = float("nan")
                    break
        _assert_sixteen_units(rows, month)
        relative = f"predictions/{month}.json"
        path = out_dir / relative
        write_json(path, {"decision_month": month, "rows": rows})
        inventory.append({"path": relative, "sha256": sha256_file(path), "n_rows": len(rows)})
    prediction_seal = {
        "run_id": run_id,
        "n_units": 16,
        "recipes": list(REPLAY_ALIASES),
        "inventory": inventory,
    }
    write_json(out_dir / UPSTREAM_PREDICTION_SEAL, prediction_seal)
    bind_body = {
        "run_id": run_id,
        "prepared_config_sha256": sha256_file(out_dir / UPSTREAM_PREPARED),
        "seal_config_sha256": sha256_file(out_dir / UPSTREAM_SEAL_CONFIG),
        "prediction_seal_sha256": sha256_file(out_dir / UPSTREAM_PREDICTION_SEAL),
        "n_units": 16,
    }
    bind = dict(bind_body)
    bind["digest"] = digest_payload(bind_body)
    write_json(out_dir / UPSTREAM_BIND, bind)
    return {
        "prepared_config": sha256_file(out_dir / UPSTREAM_PREPARED),
        "seal_config": sha256_file(out_dir / UPSTREAM_SEAL_CONFIG),
        "prediction_seal": sha256_file(out_dir / UPSTREAM_PREDICTION_SEAL),
        "stage_bind": sha256_file(out_dir / UPSTREAM_BIND),
    }


def _assert_sixteen_units(rows: Sequence[Mapping[str, Any]], month: str) -> None:
    units = {(int(row["launch"]), str(row["recipe"])) for row in rows}
    expected = set()
    for item in authorized_launch_months():
        if str(item["scoring_month"]) == month:
            for recipe in REPLAY_ALIASES:
                expected.add((int(item["launch"]), recipe))
    if units != expected:
        raise SealError("upstream month is missing a declared launch/recipe unit")
    strategies = {(int(row["launch"]), str(row["recipe"]), str(row["strategy"])) for row in rows}
    for launch, recipe in expected:
        for strategy in STRATEGIES:
            if (launch, recipe, strategy) not in strategies:
                raise SealError("upstream unit is missing a required strategy")


@dataclass(frozen=True)
class VerifiedUpstream:
    pins: dict[str, str]
    run_id: str
    months: tuple[str, ...]
    inventory: tuple[dict[str, Any], ...]
    stage_dir: Path


def verify_upstream(
    *,
    stage_dir: Path,
    expected_pins: Mapping[str, str],
) -> VerifiedUpstream:
    """Verify all four independent pins and every unit, including LIN-01, before filtering."""
    missing = [role for role in UPSTREAM_PIN_ROLES if role not in expected_pins]
    if missing:
        raise SealError("upstream verification requires four independent pins")
    pins = {role: require_digest(expected_pins[role], f"expected {role} digest") for role in UPSTREAM_PIN_ROLES}
    files = {
        "prepared_config": stage_dir / UPSTREAM_PREPARED,
        "seal_config": stage_dir / UPSTREAM_SEAL_CONFIG,
        "prediction_seal": stage_dir / UPSTREAM_PREDICTION_SEAL,
        "stage_bind": stage_dir / UPSTREAM_BIND,
    }
    observed = {}
    for role, path in files.items():
        if not path.is_file():
            raise SealError(f"{role} is missing")
        observed[role] = sha256_file(path)
        if observed[role] != pins[role]:
            raise SealError(f"{role} does not match the independent pin")
    prepared = read_json(files["prepared_config"], "prepared configuration")
    seal_config = read_json(files["seal_config"], "seal configuration")
    prediction_seal = read_json(files["prediction_seal"], "prediction seal")
    bind = read_json(files["stage_bind"], "stage bind")
    if prepared.get("n_units") != 16 or prediction_seal.get("n_units") != 16 or bind.get("n_units") != 16:
        raise SealError("upstream stage does not declare 16 launch/recipe units")
    if list(prepared.get("recipes") or []) != list(REPLAY_ALIASES):
        raise SealError("upstream recipes are not the complete M3 set")
    bind_body = {key: value for key, value in bind.items() if key != "digest"}
    if bind.get("digest") != digest_payload(bind_body):
        raise SealError("stage bind digest does not match the bind body")
    if bind.get("prepared_config_sha256") != pins["prepared_config"]:
        raise SealError("stage bind is not linked to the prepared configuration pin")
    if bind.get("seal_config_sha256") != pins["seal_config"]:
        raise SealError("stage bind is not linked to the seal configuration pin")
    if bind.get("prediction_seal_sha256") != pins["prediction_seal"]:
        raise SealError("stage bind is not linked to the prediction seal pin")
    if seal_config.get("run_id") != prepared.get("run_id"):
        raise SealError("upstream configuration identities do not match")
    inventory: list[dict[str, Any]] = []
    months: list[str] = []
    for item in prediction_seal.get("inventory") or []:
        relative = str(item["path"])
        path = stage_dir / relative
        data = path.read_bytes()
        if sha256_bytes(data) != item.get("sha256"):
            raise SealError("upstream prediction bytes do not match the sealed inventory")
        payload = json.loads(data.decode("utf-8"))
        month = reject_decision_month_before_read(str(payload["decision_month"]))
        rows = tuple(dict(row) for row in payload["rows"])
        _assert_sixteen_units(rows, month)
        for row in rows:
            parse_candidate(row)
        inventory.append(dict(item))
        months.append(month)
        del rows
        del payload
        del data
    expected_months = []
    seen: set[str] = set()
    for row in authorized_launch_months():
        month = str(row["scoring_month"])
        if month not in seen:
            seen.add(month)
            expected_months.append(month)
    if months != expected_months:
        raise SealError("upstream inventory does not cover the authorized calendar")
    return VerifiedUpstream(
        pins=pins,
        run_id=str(prepared["run_id"]),
        months=tuple(months),
        inventory=tuple(inventory),
        stage_dir=stage_dir,
    )


def read_verified_upstream_month(verified: VerifiedUpstream, month: str) -> tuple[dict[str, Any], ...]:
    gated = reject_decision_month_before_read(month)
    item = next((entry for entry in verified.inventory if str(entry["path"]).endswith(f"{gated}.json")), None)
    if item is None:
        raise SealError("verified upstream inventory is missing the requested month")
    path = verified.stage_dir / str(item["path"])
    data = path.read_bytes()
    if sha256_bytes(data) != item.get("sha256"):
        raise SealError("upstream prediction bytes changed after verification")
    payload = json.loads(data.decode("utf-8"))
    return tuple(dict(row) for row in payload["rows"])


def filter_primary_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    return tuple(dict(row) for row in rows if str(row.get("recipe")) in PRIMARY_ALIASES)


class MockMonthReader:
    """Synthetic candidate reader. Out-of-range requests must fail before read()."""

    def __init__(self, months: Mapping[str, Sequence[Mapping[str, Any]]]) -> None:
        self._months = {month: tuple(dict(row) for row in rows) for month, rows in months.items()}
        self.calls: list[str] = []

    def read_month(self, month: str) -> tuple[dict[str, Any], ...]:
        gated = reject_decision_month_before_read(month)
        self.calls.append(gated)
        if gated not in self._months:
            raise SealError("synthetic reader has no partition for the requested month")
        return self._months[gated]


def gated_read(reader: MockMonthReader, month: str, launch: int | None = None) -> tuple[dict[str, Any], ...]:
    if launch is None:
        reject_decision_month_before_read(month)
    else:
        reject_launch_month_before_read(launch, month)
    return reader.read_month(month)


@dataclass
class StageMemory:
    peak_partition_rows: int = 0
    peak_live_keys: int = 0
    months_written: int = 0

    def observe(self, n_rows: int, n_keys: int) -> None:
        self.peak_partition_rows = max(self.peak_partition_rows, n_rows)
        self.peak_live_keys = max(self.peak_live_keys, n_keys)
        self.months_written += 1


def _decision_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    ordered = sorted(
        rows,
        key=lambda row: (
            str(row["decision_month"]),
            int(row["launch"]),
            str(row["recipe"]),
            str(row["strategy"]),
            str(row["policy_id"]),
            str(row["loan_identifier"]),
        ),
    )
    payload = [{name: row[name] for name in DECISION_FIELDS} for row in ordered]
    return canonical_json(payload)


def stage_decisions(
    *,
    out_dir: Path,
    reader: MockMonthReader,
    eligible_keys_by_month: Mapping[str, Sequence[tuple[str, str]]],
    policy: PolicyConfig,
    upstream_pins: Mapping[str, str],
    upstream_dir: Path,
    code_root: Path,
    run_id: str = "synthetic-m41",
) -> dict[str, Any]:
    """Stage sealed decisions without an outcome handle."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SealError("decision output directory already exists")
    verified = verify_upstream(stage_dir=upstream_dir, expected_pins=upstream_pins)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "run_id": run_id,
        "contract_version": CONTRACT_VERSION,
        "seal_version": SEAL_VERSION,
        "schema_version": SCHEMA_VERSION,
        "numeric_semantics_version": NUMERIC_SEMANTICS_VERSION,
        "numeric_semantics": dict(NUMERIC_SEMANTICS),
        "source_kind": "synthetic",
        "upstream_run_id": verified.run_id,
        "upstream_pins": dict(verified.pins),
        "recipes": list(PRIMARY_ALIASES),
        "strategies": list(STRATEGIES),
        "policies": list(POLICIES),
        "policy": policy.to_dict(),
        "calendar": calendar_support(),
        "code_identity": code_identity(code_root),
        "tie_rule": "oriented_margin_then_canonical_loan_key",
        "exposure": "exact_positive_entry_upb_outside_ranking",
        "memory_bound": MEMORY_BOUND,
    }
    write_json(out_dir / CONFIG_FILENAME, config)
    config_digest = sha256_file(out_dir / CONFIG_FILENAME)
    memory = StageMemory()
    inventory = []
    failed = False
    failure_reason = None
    try:
        for month in verified.months:
            raw_rows = gated_read(reader, month)
            upstream_rows = read_verified_upstream_month(verified, month)
            left_parsed = sorted((parse_candidate(row) for row in raw_rows), key=lambda row: row.coverage_key())
            right_parsed = sorted((parse_candidate(row) for row in upstream_rows), key=lambda row: row.coverage_key())
            if len(left_parsed) != len(right_parsed):
                raise SealError("reader partition does not match the verified upstream bytes")
            for left, right in zip(left_parsed, right_parsed, strict=True):
                if (
                    left.coverage_key() != right.coverage_key()
                    or left.predicted_probability != right.predicted_probability
                    or left.oriented_margin != right.oriented_margin
                    or left.entry_upb != right.entry_upb
                ):
                    raise SealError("reader partition does not match the verified upstream bytes")
            primary = filter_primary_rows(raw_rows)
            eligible = tuple(eligible_keys_by_month[month])
            month_decisions = _stage_month(
                month=month,
                rows=primary,
                eligible_keys=eligible,
                policy=policy,
            )
            payload = _decision_bytes(month_decisions)
            relative = f"partitions/{month}.json"
            path = out_dir / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            n_keys = len({(row["loan_identifier"], row["decision_month"]) for row in month_decisions})
            memory.observe(len(month_decisions), n_keys)
            inventory.append(
                {
                    "path": relative,
                    "sha256": sha256_bytes(payload),
                    "n_rows": len(month_decisions),
                    "decision_month": month,
                }
            )
            del month_decisions
            del primary
            del raw_rows
    except Exception as exc:
        failed = True
        failure_reason = str(exc)
        write_json(
            out_dir / "stage_status.json",
            {"status": "FAILED", "reason": failure_reason, "complete": False},
        )
        raise
    write_json(out_dir / INVENTORY_FILENAME, {"partitions": inventory, "complete": True})
    seal_body = {
        "seal_version": SEAL_VERSION,
        "contract_version": CONTRACT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "config_digest": config_digest,
        "upstream_pins": dict(verified.pins),
        "inventory_digest": digest_payload(inventory),
        "n_partitions": len(inventory),
        "complete": True,
        "status": "SEALED",
        "calendar": {
            "n_launch_months": config["calendar"]["n_launch_months"],
            "n_distinct_months": config["calendar"]["n_distinct_months"],
        },
        "policies": list(POLICIES),
        "recipes": list(PRIMARY_ALIASES),
    }
    seal = dict(seal_body)
    seal["digest"] = digest_payload(seal_body)
    write_json(out_dir / SEAL_FILENAME, seal)
    write_json(out_dir / "stage_status.json", {"status": "SEALED", "complete": True})
    external = {
        "config_digest": config_digest,
        "seal_digest": sha256_file(out_dir / SEAL_FILENAME),
        "inventory_digest": sha256_file(out_dir / INVENTORY_FILENAME),
        "upstream_pins": dict(verified.pins),
    }
    return {
        "seal": seal,
        "external_digests": external,
        "memory": {
            "peak_partition_rows": memory.peak_partition_rows,
            "peak_live_keys": memory.peak_live_keys,
            "months_written": memory.months_written,
            "bound": MEMORY_BOUND,
        },
        "failed": failed,
    }


def _stage_month(
    *,
    month: str,
    rows: Sequence[Mapping[str, Any]],
    eligible_keys: Sequence[tuple[str, str]],
    policy: PolicyConfig,
) -> list[dict[str, Any]]:
    parsed = [parse_candidate(row) for row in rows]
    launches = sorted({row.launch for row in parsed})
    decisions: list[dict[str, Any]] = []
    month_keys_seen: dict[str, str] = {}
    for loan_identifier, decision_month in eligible_keys:
        previous = month_keys_seen.get(loan_identifier)
        if previous is not None and previous != decision_month:
            raise SealError("loan appears at more than one decision month")
        month_keys_seen[loan_identifier] = decision_month
        if decision_month != month:
            raise SealError("eligible key month does not match the partition")
    for launch in launches:
        reject_launch_month_before_read(launch, month)
        launch_year = month[:4] == str(launch)
        for recipe in PRIMARY_ALIASES:
            by_strategy: dict[str, tuple] = {}
            for strategy in STRATEGIES:
                unit_rows = [
                    row
                    for row in parsed
                    if row.launch == launch and row.recipe == recipe and row.strategy == strategy
                ]
                covered = validate_candidate_coverage(
                    unit_rows,
                    eligible_keys=eligible_keys,
                    month=month,
                    launch=launch,
                    recipe=recipe,
                    strategy=strategy,
                )
                by_strategy[strategy] = covered
            assert_strategy_invariants(by_strategy, launch_year=launch_year)
            selected_fc = {}
            for strategy in STRATEGIES:
                pool = by_strategy[strategy]
                for policy_id in POLICIES:
                    chosen = select_pool(pool, policy=policy, policy_id=policy_id)
                    if len(chosen) != len(pool):
                        raise SealError("decision membership omitted a skip or selection")
                    if policy_id == "fixed_share":
                        selected_fc[strategy] = chosen
                    decisions.extend(item.to_row() for item in chosen)
            assert_fc_quota_identity(selected_fc["F"], selected_fc["C"])
    extra = [
        row
        for row in parsed
        if row.recipe not in PRIMARY_ALIASES
    ]
    if extra:
        raise SealError("filtered partition still contains a discarded recipe")
    return decisions


@dataclass(frozen=True)
class VerifiedDecisions:
    out_dir: Path
    config: dict[str, Any]
    seal: dict[str, Any]
    inventory: tuple[dict[str, Any], ...]
    config_digest: str
    seal_digest: str
    partition_bytes: dict[str, bytes]


def verify_decision_seal(
    *,
    out_dir: Path,
    expected_config_digest: str,
    expected_seal_digest: str,
    expected_inventory_digest: str,
    expected_upstream_pins: Mapping[str, str],
) -> VerifiedDecisions:
    status_path = out_dir / "stage_status.json"
    if not status_path.is_file():
        raise SealError("stage status is missing")
    status = read_json(status_path, "stage status")
    if status.get("status") != "SEALED" or status.get("complete") is not True:
        raise SealError("incomplete or failed stage cannot authorize evaluation")
    config_digest = require_digest(expected_config_digest, "expected configuration digest")
    seal_digest = require_digest(expected_seal_digest, "expected seal digest")
    inventory_digest = require_digest(expected_inventory_digest, "expected inventory digest")
    config_path = out_dir / CONFIG_FILENAME
    seal_path = out_dir / SEAL_FILENAME
    inventory_path = out_dir / INVENTORY_FILENAME
    if sha256_file(config_path) != config_digest:
        raise SealError("decision configuration does not match the independent pin")
    if sha256_file(seal_path) != seal_digest:
        raise SealError("decision seal does not match the independent pin")
    if sha256_file(inventory_path) != inventory_digest:
        raise SealError("partition inventory does not match the independent pin")
    config = read_json(config_path, "decision configuration")
    seal = read_json(seal_path, "decision seal")
    inventory_payload = read_json(inventory_path, "partition inventory")
    if seal.get("complete") is not True or seal.get("status") != "SEALED":
        raise SealError("incomplete or failed stage cannot authorize evaluation")
    seal_body = {key: value for key, value in seal.items() if key != "digest"}
    if seal.get("digest") != digest_payload(seal_body):
        raise SealError("decision seal digest does not match the seal body")
    if seal.get("config_digest") != config_digest:
        raise SealError("decision seal is not linked to the configuration pin")
    for role in UPSTREAM_PIN_ROLES:
        expected = require_digest(expected_upstream_pins[role], f"expected {role} digest")
        if str((seal.get("upstream_pins") or {}).get(role)) != expected:
            raise SealError("decision seal upstream pin does not match the independent expectation")
        if str((config.get("upstream_pins") or {}).get(role)) != expected:
            raise SealError("decision configuration upstream pin does not match the independent expectation")
    partitions = tuple(dict(item) for item in inventory_payload.get("partitions") or [])
    if not partitions or inventory_payload.get("complete") is not True:
        raise SealError("partition inventory is incomplete")
    if seal.get("inventory_digest") != digest_payload(list(partitions)):
        raise SealError("seal inventory digest does not match the partition inventory")
    loaded: dict[str, bytes] = {}
    for item in partitions:
        path = out_dir / str(item["path"])
        data = path.read_bytes()
        if sha256_bytes(data) != item.get("sha256"):
            raise SealError("partition bytes do not match the sealed inventory")
        loaded[str(item["decision_month"])] = data
    return VerifiedDecisions(
        out_dir=out_dir,
        config=config,
        seal=seal,
        inventory=partitions,
        config_digest=config_digest,
        seal_digest=seal_digest,
        partition_bytes=loaded,
    )


def recheck_decision_seal(verified: VerifiedDecisions) -> None:
    if sha256_file(verified.out_dir / CONFIG_FILENAME) != verified.config_digest:
        raise SealError("decision configuration changed after verification")
    if sha256_file(verified.out_dir / SEAL_FILENAME) != verified.seal_digest:
        raise SealError("decision seal changed after verification")
    for item in verified.inventory:
        data = (verified.out_dir / str(item["path"])).read_bytes()
        if sha256_bytes(data) != item.get("sha256"):
            raise SealError("partition bytes changed after verification")
        if data != verified.partition_bytes[str(item["decision_month"])]:
            raise SealError("consumed partition bytes no longer match the verified copy")


_ = (Callable, Iterable, format_decimal)
