"""M5.4 evaluation after seal verification. Consumes verified bytes only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from credit_risk.held_out_evaluation.m53_seal import SealStore
from credit_risk.held_out_evaluation.m53_verify import verify_partition_payload
from credit_risk.held_out_evaluation.m54_contract import (
    IntegrityFailure,
    PermissionDenied,
    digest_bytes,
)
from credit_risk.held_out_evaluation.m54_metrics import accumulate_partition


def load_verified_partition(
    store: SealStore,
    *,
    month: str,
    recipe: str,
    expected_digest: str,
    expected_keys: list[str] | tuple[str, ...],
) -> dict[str, Any]:
    path = store.partition_path(month, recipe)
    blob = path.read_bytes()
    digest = digest_bytes(blob)
    if digest != expected_digest:
        raise IntegrityFailure("verified partition digest does not match")
    payload = json.loads(blob.decode("utf-8"))
    if payload.get("month") != month or payload.get("recipe") != recipe:
        raise IntegrityFailure("verified partition identity changed")
    verify_partition_payload(payload, expected_keys=expected_keys)
    payload["_verified_digest"] = digest
    return payload


def evaluate_month_recipe(
    partition: Mapping[str, Any],
    outcomes: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    missing = [key for key in partition["keys"] if key not in outcomes]
    if missing:
        raise IntegrityFailure("outcome coverage is incomplete")
    extra_states = [outcomes[key]["outcome_state"] for key in partition["keys"]]
    if any(state not in {"E", "N", "U"} for state in extra_states):
        raise IntegrityFailure("outcome state is not declared")
    result = accumulate_partition(partition, outcomes)
    result["from_verified_bytes"] = True
    return result


def write_jsonl(path: Path, rows: list[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def assert_audit_isolated(module_file: Path) -> None:
    text = module_file.read_text(encoding="utf-8")
    forbidden = (
        "m54_reader",
        "collect_reserved_followup",
        "classify_loan_outcome",
        "note_outcome_decode",
    )
    for token in forbidden:
        if token in text:
            raise PermissionDenied("audit path can reach the outcome reader")
