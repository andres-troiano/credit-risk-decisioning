"""Immutable M4.3 membership seal. Staging never receives an outcome handle."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from credit_risk.core.inventory import sha256_file
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.portfolio_decisioning.m41_contract import IntegrityError, PRIMARY_ALIASES, STRATEGIES
from credit_risk.portfolio_decisioning.m43_contract import (
    CODE_FILES,
    CONTRACT_VERSION,
    MEMBERSHIP_FIELDS,
    SCHEMA_VERSION,
    SEAL_VERSION,
)
from credit_risk.portfolio_decisioning.m43_membership import parse_flag

SEAL_FILENAME = "membership_seal.json"
CONFIG_FILENAME = "membership_config.json"
INVENTORY_FILENAME = "partition_inventory.json"
STATUS_FILENAME = "stage_status.json"
SUMMARY_FILENAME = "membership_summary.json"


class SealError(IntegrityError):
    """Safe seal failure. Messages never include row contents."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require_digest(value: Any, label: str) -> str:
    token = str(value or "").strip().lower()
    if len(token) != 64 or any(char not in "0123456789abcdef" for char in token):
        raise SealError(f"{label} is missing or malformed")
    return token


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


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


def membership_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    ordered = sorted(
        rows,
        key=lambda row: (
            str(row["decision_month"]),
            int(row["launch"]),
            str(row["recipe"]),
            str(row["strategy"]),
            str(row["loan_identifier"]),
        ),
    )
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0) as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(MEMBERSHIP_FIELDS))
            writer.writeheader()
            for row in ordered:
                writer.writerow({name: row[name] for name in MEMBERSHIP_FIELDS})
    return buffer.getvalue()


def iter_membership_bytes(data: bytes) -> tuple[dict[str, Any], ...]:
    rows: list[dict[str, Any]] = []
    with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as compressed:
        with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != MEMBERSHIP_FIELDS:
                raise SealError("membership partition schema mismatch")
            for raw in reader:
                rows.append(dict(raw))
    return tuple(rows)


def write_failed_status(out_dir: Path, reason: str) -> None:
    write_json(out_dir / STATUS_FILENAME, {"status": "FAILED", "reason": reason, "complete": False})


def publish_seal(
    *,
    out_dir: Path,
    config: Mapping[str, Any],
    inventory: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
) -> dict[str, Any]:
    write_json(out_dir / CONFIG_FILENAME, config)
    config_digest = sha256_file(out_dir / CONFIG_FILENAME)
    write_json(out_dir / INVENTORY_FILENAME, {"partitions": list(inventory), "complete": True})
    inventory_digest = sha256_file(out_dir / INVENTORY_FILENAME)
    write_json(out_dir / SUMMARY_FILENAME, summary)
    summary_digest = sha256_file(out_dir / SUMMARY_FILENAME)
    seal_body = {
        "seal_version": SEAL_VERSION,
        "contract_version": CONTRACT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "config_digest": config_digest,
        "inventory_digest": digest_payload(list(inventory)),
        "summary_digest": summary_digest,
        "n_partitions": len(inventory),
        "complete": True,
        "status": "SEALED",
        "recipes": list(PRIMARY_ALIASES),
        "strategies": list(STRATEGIES),
        "upstream_pins": dict(config.get("upstream_pins") or {}),
        "policy_tau": config.get("policy", {}).get("tau_declared"),
        "policy_q": config.get("policy", {}).get("q_declared"),
    }
    seal = dict(seal_body)
    seal["digest"] = digest_payload(seal_body)
    write_json(out_dir / SEAL_FILENAME, seal)
    write_json(out_dir / STATUS_FILENAME, {"status": "SEALED", "complete": True})
    return {
        "config_digest": config_digest,
        "seal_digest": sha256_file(out_dir / SEAL_FILENAME),
        "inventory_digest": inventory_digest,
        "summary_digest": summary_digest,
        "seal": seal,
    }


def verify_membership_seal(
    *,
    out_dir: Path,
    expected_config_digest: str,
    expected_seal_digest: str,
    expected_inventory_digest: str,
    expected_upstream_pins: Mapping[str, str],
) -> dict[str, Any]:
    status = read_json(out_dir / STATUS_FILENAME, "stage status")
    if status.get("status") != "SEALED" or status.get("complete") is not True:
        raise SealError("incomplete or failed stage cannot authorize evaluation")
    config_digest = require_digest(expected_config_digest, "expected configuration digest")
    seal_digest = require_digest(expected_seal_digest, "expected seal digest")
    inventory_digest = require_digest(expected_inventory_digest, "expected inventory digest")
    if sha256_file(out_dir / CONFIG_FILENAME) != config_digest:
        raise SealError("membership configuration does not match the independent pin")
    if sha256_file(out_dir / SEAL_FILENAME) != seal_digest:
        raise SealError("membership seal does not match the independent pin")
    if sha256_file(out_dir / INVENTORY_FILENAME) != inventory_digest:
        raise SealError("partition inventory does not match the independent pin")
    config = read_json(out_dir / CONFIG_FILENAME, "membership configuration")
    seal = read_json(out_dir / SEAL_FILENAME, "membership seal")
    inventory_payload = read_json(out_dir / INVENTORY_FILENAME, "partition inventory")
    if seal.get("complete") is not True or seal.get("status") != "SEALED":
        raise SealError("incomplete or failed stage cannot authorize evaluation")
    seal_body = {key: value for key, value in seal.items() if key != "digest"}
    if seal.get("digest") != digest_payload(seal_body):
        raise SealError("membership seal digest does not match the seal body")
    if seal.get("config_digest") != config_digest:
        raise SealError("membership seal is not linked to the configuration pin")
    for role, expected in expected_upstream_pins.items():
        token = require_digest(expected, f"expected {role} digest")
        if str((seal.get("upstream_pins") or {}).get(role)) != token:
            raise SealError("membership seal upstream pin does not match the independent expectation")
        if str((config.get("upstream_pins") or {}).get(role)) != token:
            raise SealError("membership configuration upstream pin does not match the independent expectation")
    partitions = tuple(dict(item) for item in inventory_payload.get("partitions") or [])
    if not partitions or inventory_payload.get("complete") is not True:
        raise SealError("partition inventory is incomplete")
    if seal.get("inventory_digest") != digest_payload(list(partitions)):
        raise SealError("seal inventory digest does not match the partition inventory")
    loaded = {}
    n_rows = 0
    for item in partitions:
        path = out_dir / str(item["path"])
        data = path.read_bytes()
        if sha256_bytes(data) != item.get("sha256"):
            raise SealError("partition bytes do not match the sealed inventory")
        rows = iter_membership_bytes(data)
        if len(rows) != int(item["n_rows"]):
            raise SealError("partition row count does not match the sealed inventory")
        _assert_complete_month(rows, month=str(item["decision_month"]))
        loaded[str(item["decision_month"])] = data
        n_rows += len(rows)
        del rows
    return {
        "config": config,
        "seal": seal,
        "inventory": partitions,
        "partition_bytes": loaded,
        "n_physical_rows": n_rows,
        "config_digest": config_digest,
        "seal_digest": seal_digest,
    }


def _assert_complete_month(rows: Sequence[Mapping[str, Any]], *, month: str) -> None:
    if not rows:
        raise SealError("membership partition is empty")
    seen: set[tuple[Any, ...]] = set()
    units: dict[tuple[int, str, str], set[str]] = {}
    for row in rows:
        if str(row["decision_month"]) != month:
            raise SealError("membership row month does not match the partition")
        if str(row["recipe"]) not in PRIMARY_ALIASES:
            raise SealError("membership partition contains a discarded recipe")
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
        parse_flag(row["selected_absolute"])
        parse_flag(row["selected_fixed_share"])
        units.setdefault((int(row["launch"]), str(row["recipe"]), str(row["strategy"])), set()).add(
            str(row["loan_identifier"])
        )
        if str(row.get("entry_upb") or "") == "":
            raise SealError("membership row is missing exact exposure")
    for unit, loans in units.items():
        if not loans:
            raise SealError("membership unit is empty")
        _ = unit
