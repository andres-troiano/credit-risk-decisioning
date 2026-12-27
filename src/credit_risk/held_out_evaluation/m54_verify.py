"""Outcome-free M5.4 verification of the sealed M5.3 snapshot."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping

from credit_risk.held_out_evaluation.m51_calendar import RESERVED_MONTHS, is_mature_at
from credit_risk.held_out_evaluation.m51_contract import parse_upb
from credit_risk.held_out_evaluation.m53_seal import SealStore
from credit_risk.held_out_evaluation.m53_verify import verify_partition_payload, verify_snapshot
from credit_risk.held_out_evaluation.m54_contract import (
    A1_FIRST33_END,
    A1_FIRST33_START,
    A1_QUARTER_END,
    A1_QUARTER_START,
    ELIGIBLE_KEY_INVENTORY,
    EVALUATION_CUTOFF,
    FIRST33_UPB,
    IntegrityFailure,
    M53_CODE_FILES,
    M53_CODE_IDENTITY,
    M53_INVENTORY_DIGEST,
    M53_LEDGER_SHA256,
    N_ARM_PREDICTIONS,
    N_PARTITION_ROWS,
    N_PARTITIONS,
    N_POLICY_DECISIONS,
    N_QUARTER_LOANS,
    N_RESERVED_DECISIONS,
    N_RESERVED_LOAN_RECIPE_ROWS,
    N_RESERVED_LOANS,
    N_RESERVED_PREDICTIONS,
    N_SCORING_KEYS,
    PRIMARY_ALIASES,
    QUARTER_UPB,
    RESERVED_UPB,
    digest_payload,
)
from credit_risk.held_out_evaluation.m54_io import sha256_path


def m53_code_identity(repo_root: Path) -> str:
    files = {}
    for relative in M53_CODE_FILES:
        files[relative] = sha256_path(repo_root / relative)
    return digest_payload(files)


def verify_m53_code_identity(repo_root: Path) -> str:
    observed = m53_code_identity(repo_root)
    if observed != M53_CODE_IDENTITY:
        raise IntegrityFailure("M5.3 code identity does not match the pinned digest")
    return observed


def stream_key_inventory(
    path: Path,
    *,
    expected_digest: str | None = ELIGIBLE_KEY_INVENTORY,
    expected_scoring_n: int | None = N_SCORING_KEYS,
) -> dict[str, Any]:
    digest_rows = []
    scoring_keys: dict[str, list[str]] = {}
    reserved: dict[str, str] = {}
    reserved_upb = Decimal("0")
    first33_n = 0
    first33_upb = Decimal("0")
    quarter_n = 0
    quarter_upb = Decimal("0")
    scoring_n = 0
    scoring_upb = Decimal("0")
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if any(name in row for name in ("outcome_state", "binary_label", "followup")):
                raise IntegrityFailure("eligible inventory contains outcome fields")
            loan_id = str(row["loan_identifier"])
            month = str(row["decision_month"])
            upb = str(row["entry_upb"])
            digest_rows.append({"k": loan_id, "m": month, "u": upb})
            if "2019-01" <= month <= "2023-12":
                scoring_keys.setdefault(month, []).append(loan_id)
                scoring_n += 1
                scoring_upb += parse_upb(upb)
            if "2021-01" <= month <= "2023-12":
                if loan_id in reserved:
                    raise IntegrityFailure("reserved key is duplicated")
                reserved[loan_id] = month
                reserved_upb += parse_upb(upb)
                if A1_FIRST33_START <= month <= A1_FIRST33_END:
                    first33_n += 1
                    first33_upb += parse_upb(upb)
                if A1_QUARTER_START <= month <= A1_QUARTER_END:
                    quarter_n += 1
                    quarter_upb += parse_upb(upb)
    digest = digest_payload(digest_rows)
    if expected_digest is not None and digest != expected_digest:
        raise IntegrityFailure("eligible key inventory does not match the pin")
    for month, keys in list(scoring_keys.items()):
        if len(keys) != len(set(keys)):
            raise IntegrityFailure("monthly scoring keys are not unique")
        scoring_keys[month] = sorted(keys)
    if expected_scoring_n is not None and scoring_n != expected_scoring_n:
        raise IntegrityFailure("scoring key count does not reconcile")
    return {
        "digest": digest,
        "n_inventory": len(digest_rows),
        "scoring_keys": {month: tuple(keys) for month, keys in scoring_keys.items()},
        "reserved": reserved,
        "reserved_n": len(reserved),
        "reserved_upb": format(reserved_upb, "f"),
        "first33_n": first33_n,
        "first33_upb": format(first33_upb, "f"),
        "quarter_n": quarter_n,
        "quarter_upb": format(quarter_upb, "f"),
        "scoring_n": scoring_n,
        "scoring_upb": format(scoring_upb, "f"),
    }


def verify_reserved_support(
    inventory: Mapping[str, Any],
    *,
    expected_reserved_n: int = N_RESERVED_LOANS,
    expected_reserved_upb: str | None = RESERVED_UPB,
    expected_first33_n: int = 137_671,
    expected_first33_upb: str | None = FIRST33_UPB,
    expected_quarter_n: int = N_QUARTER_LOANS,
    expected_quarter_upb: str | None = QUARTER_UPB,
) -> None:
    if int(inventory["reserved_n"]) != expected_reserved_n:
        raise IntegrityFailure("reserved loan count does not match the protocol")
    if expected_reserved_upb is not None and str(inventory["reserved_upb"]) != expected_reserved_upb:
        raise IntegrityFailure("reserved UPB does not match the protocol")
    if int(inventory["first33_n"]) != expected_first33_n or (
        expected_first33_upb is not None and str(inventory["first33_upb"]) != expected_first33_upb
    ):
        raise IntegrityFailure("first-33 support does not match A1")
    if int(inventory["quarter_n"]) != expected_quarter_n or (
        expected_quarter_upb is not None and str(inventory["quarter_upb"]) != expected_quarter_upb
    ):
        raise IntegrityFailure("final-quarter support does not match A1")
    for month in RESERVED_MONTHS:
        if not is_mature_at(month, EVALUATION_CUTOFF):
            raise IntegrityFailure("a reserved month is immature at the assessment cutoff")
        keys = inventory["scoring_keys"].get(month)
        if not keys:
            raise IntegrityFailure("a reserved month is missing from the eligible inventory")


def verify_m53_snapshot(
    *,
    repo_root: Path,
    destination: Path,
    retained: Path,
    expected_inventory: str = M53_INVENTORY_DIGEST,
    expected_ledger_sha256: str = M53_LEDGER_SHA256,
    expected_key_inventory: str | None = ELIGIBLE_KEY_INVENTORY,
    synthetic_support: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    pins = json.loads((retained / "external_pins.json").read_text(encoding="utf-8"))
    verification = json.loads((retained / "independent_verification.json").read_text(encoding="utf-8"))
    if pins.get("inventory_digest") != expected_inventory:
        raise IntegrityFailure("external inventory pin does not match")
    if pins.get("ledger_sealed_sha256") != expected_ledger_sha256:
        raise IntegrityFailure("sealed ledger pin does not match")
    ledger_path = destination / "ledger_sealed.jsonl"
    if sha256_path(ledger_path) != expected_ledger_sha256:
        raise IntegrityFailure("sealed ledger bytes do not match the pin")
    if sha256_path(destination / "ledger.jsonl") != expected_ledger_sha256:
        raise IntegrityFailure("live ledger bytes changed after the M5.3 freeze")
    support = dict(synthetic_support or {})
    inventory = stream_key_inventory(
        destination / "eligible_keys.jsonl",
        expected_digest=expected_key_inventory,
        expected_scoring_n=int(support["n_scoring_keys"]) if support else N_SCORING_KEYS,
    )
    _ = repo_root
    if support:
        verify_reserved_support(
            inventory,
            expected_reserved_n=int(support["n_reserved_loans"]),
            expected_reserved_upb=support.get("reserved_upb"),
            expected_first33_n=int(support["n_first33_loans"]),
            expected_first33_upb=support.get("first33_upb"),
            expected_quarter_n=int(support["n_quarter_loans"]),
            expected_quarter_upb=support.get("quarter_upb"),
        )
    else:
        verify_reserved_support(inventory)
    monthly_keys = {
        month: keys
        for month, keys in inventory["scoring_keys"].items()
        if "2019-01" <= month <= "2023-12"
    }
    if len(monthly_keys) != 60:
        raise IntegrityFailure("scoring month coverage is incomplete")
    verified = verify_snapshot(
        seal_root=destination / "seal",
        monthly_keys=monthly_keys,
        external_inventory_digest=expected_inventory,
        external_partition_digests=pins["partition_digests"],
        external_state_digests=pins["state_digests"],
    )
    n_partitions = int(support["n_partitions"]) if support else N_PARTITIONS
    n_partition_rows = int(support["n_partition_rows"]) if support else N_PARTITION_ROWS
    n_arm_predictions = int(support["n_arm_predictions"]) if support else N_ARM_PREDICTIONS
    n_policy_decisions = int(support["n_policy_decisions"]) if support else N_POLICY_DECISIONS
    if verified["n_partitions"] != n_partitions:
        raise IntegrityFailure("partition count is not 180")
    if verified["n_partition_rows"] != n_partition_rows:
        raise IntegrityFailure("partition rows do not reconcile")
    if verified["n_arm_predictions"] != n_arm_predictions:
        raise IntegrityFailure("arm predictions do not reconcile")
    if verified["n_policy_decisions"] != n_policy_decisions:
        raise IntegrityFailure("policy decisions do not reconcile")
    if verification.get("verified", {}).get("verified") is not True:
        raise IntegrityFailure("prior independent verification is not recorded as verified")
    reserved_rows = 0
    reserved_predictions = 0
    reserved_decisions = 0
    store = SealStore(root=destination / "seal")
    for month in RESERVED_MONTHS:
        expected_keys = monthly_keys[month]
        months_seen = []
        for recipe in PRIMARY_ALIASES:
            path = store.partition_path(month, recipe)
            blob = path.read_bytes()
            payload = json.loads(blob.decode("utf-8"))
            checked = verify_partition_payload(payload, expected_keys=expected_keys)
            reserved_rows += checked["n"]
            reserved_predictions += checked["n_arm_predictions"]
            reserved_decisions += checked["n_decisions"]
            months_seen.append(tuple(payload["keys"]))
            del payload
            del blob
        if len(set(months_seen)) != 1:
            raise IntegrityFailure("reserved recipe key sets are not identical")
    reserved_row_target = int(support["n_reserved_loan_recipe_rows"]) if support else N_RESERVED_LOAN_RECIPE_ROWS
    reserved_pred_target = int(support["n_reserved_predictions"]) if support else N_RESERVED_PREDICTIONS
    reserved_dec_target = int(support["n_reserved_decisions"]) if support else N_RESERVED_DECISIONS
    if reserved_rows != reserved_row_target:
        raise IntegrityFailure("reserved loan-recipe rows do not reconcile")
    if reserved_predictions != reserved_pred_target:
        raise IntegrityFailure("reserved predictions do not reconcile")
    if reserved_decisions != reserved_dec_target:
        raise IntegrityFailure("reserved decisions do not reconcile")
    return {
        "verified": True,
        "n_partitions": verified["n_partitions"],
        "n_partition_rows": verified["n_partition_rows"],
        "n_arm_predictions": verified["n_arm_predictions"],
        "n_policy_decisions": verified["n_policy_decisions"],
        "reserved_rows": reserved_rows,
        "reserved_predictions": reserved_predictions,
        "reserved_decisions": reserved_decisions,
        "reserved_n": inventory["reserved_n"],
        "inventory_digest": inventory["digest"],
        "outcome_decodes": 0,
        "code_identity_m53": M53_CODE_IDENTITY,
        "repo_checked": str(repo_root),
    }
