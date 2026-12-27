"""Independent snapshot verification. No refit, rescore, outcomes or label joins."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from credit_risk.held_out_evaluation.m51_select import h6_band, select_pool
from credit_risk.held_out_evaluation.m53_contract import (
    FORBIDDEN_SCORING_FIELDS,
    ORDERED_PAIRS,
    POLICIES,
    STRATEGIES,
    IntegrityFailure,
    a1_period_flags,
    digest_bytes,
    digest_payload,
)
from credit_risk.held_out_evaluation.m53_seal import SealStore


FORBIDDEN_OUTCOME_KEYS = {
    "outcome_state",
    "binary_label",
    "resolution",
    "label",
    "event",
    "followup",
    "y",
}


def _reject_outcomes(payload: Any) -> None:
    if isinstance(payload, Mapping):
        lowered = {str(key).strip().lower() for key in payload}
        if lowered & FORBIDDEN_OUTCOME_KEYS:
            raise IntegrityFailure("sealed payload contains outcome fields")
        if payload.get("outcomes_included"):
            raise IntegrityFailure("sealed partition contains outcomes")
        for value in payload.values():
            _reject_outcomes(value)
    elif isinstance(payload, list):
        for item in payload:
            _reject_outcomes(item)


def verify_partition_payload(
    payload: Mapping[str, Any],
    *,
    expected_keys: Sequence[str] | tuple[str, ...] | list[str],
) -> dict[str, Any]:
    _reject_outcomes(payload)
    keys = list(payload.get("keys") or [])
    if keys != list(expected_keys):
        raise IntegrityFailure("partition keys do not match the independent inventory")
    if len(keys) != len(set(keys)):
        raise IntegrityFailure("partition multiplicity is not one")
    if payload.get("n") != len(keys):
        raise IntegrityFailure("partition count does not match keys")
    month = str(payload.get("month"))
    if not payload.get("state_digest"):
        raise IntegrityFailure("partition is missing the annual state digest")
    if int(payload.get("update_year") or 0) != int(month[:4]):
        raise IntegrityFailure("partition update year does not match the decision month")
    if payload.get("a1_periods") != a1_period_flags(month):
        raise IntegrityFailure("A1 period flags do not match the decision month")
    rows = list(payload.get("rows") or [])
    if [row["loan_identifier"] for row in rows] != keys:
        raise IntegrityFailure("partition rows are not aligned with keys")
    scores = {arm: [] for arm in STRATEGIES}
    exposure = []
    for row in rows:
        exposure.append(
            {
                "entry_upb": row["entry_upb"],
                "entry_age": row.get("entry_age"),
                "dti_missing": row.get("dti_missing"),
            }
        )
        for arm in STRATEGIES:
            scores[arm].append(
                (row["arms"][arm]["oriented_margin"], row["arms"][arm]["predicted_probability"])
            )
        if row["arms"]["F"]["oriented_margin"] != row["arms"]["C"]["oriented_margin"]:
            raise IntegrityFailure("F and C margins must remain identical")
    if month < "2020-01":
        for i in range(len(keys)):
            if not (scores["F"][i] == scores["C"][i] == scores["R"][i]):
                raise IntegrityFailure("launch-year F/C/R predictions must be identical")
    n_decisions = 0
    n_predictions = 0
    for policy in POLICIES:
        selected_quota = {}
        for arm in STRATEGIES:
            pool = [
                {
                    "loan_identifier": keys[i],
                    "oriented_margin": scores[arm][i][0],
                    "predicted_probability": scores[arm][i][1],
                    "entry_upb": exposure[i]["entry_upb"],
                }
                for i in range(len(keys))
            ]
            chosen = select_pool(pool, policy_id=policy)
            recorded = payload["decisions"][policy][arm]
            if len(recorded) != len(chosen):
                raise IntegrityFailure("decision coverage is incomplete")
            by_key = {item["loan_identifier"]: item for item in recorded}
            for item in chosen:
                got = by_key[item["loan_identifier"]]
                if "skipped" not in got or "selected" not in got:
                    raise IntegrityFailure("sealed decisions are missing skips")
                if bool(got["selected"]) != bool(item["selected"]) or bool(got["skipped"]) != bool(item["skipped"]):
                    raise IntegrityFailure("sealed decision does not match stored predictions")
                n_decisions += 1
            if policy == "fixed_share":
                selected_quota[arm] = tuple(item["loan_identifier"] for item in chosen if item["selected"])
            n_predictions += len(keys) if policy == POLICIES[0] else 0
        if policy == "fixed_share" and selected_quota["F"] != selected_quota["C"]:
            raise IntegrityFailure("F and C quota keys must match exactly")
        for pair in ORDERED_PAIRS:
            a, b = pair
            assignments = payload["h6"][policy][f"{a}_{b}"]
            if len(assignments) != len(keys):
                raise IntegrityFailure("H6 coverage is incomplete")
            recorded_a = {item["loan_identifier"]: item for item in payload["decisions"][policy][a]}
            recorded_b = {item["loan_identifier"]: item for item in payload["decisions"][policy][b]}
            for assignment, key, i in zip(assignments, keys, range(len(keys)), strict=True):
                p_a = scores[a][i][1]
                if assignment["loan_identifier"] != key:
                    raise IntegrityFailure("H6 keys do not match the partition")
                if assignment["band"] != h6_band(p_a):
                    raise IntegrityFailure("H6 band does not match A's stored probability")
                selected_a = bool(recorded_a[key]["selected"])
                selected_b = bool(recorded_b[key]["selected"])
                joint = (
                    "both"
                    if selected_a and selected_b
                    else "added"
                    if (not selected_a) and selected_b
                    else "dropped"
                    if selected_a and (not selected_b)
                    else "neither"
                )
                if assignment["joint"] != joint:
                    raise IntegrityFailure("H6 joint decision does not match sealed selections")
    _ = FORBIDDEN_SCORING_FIELDS
    return {"n": len(keys), "n_decisions": n_decisions, "n_arm_predictions": len(keys) * 3}


def verify_snapshot(
    *,
    seal_root: Path,
    monthly_keys: Mapping[str, Sequence[str] | list[str]],
    external_inventory_digest: str,
    external_partition_digests: Mapping[str, str],
    external_state_digests: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    inventory_path = seal_root / "inventory.json"
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    recomputed = digest_payload({k: v for k, v in inventory.items() if k != "digest"})
    if recomputed != inventory.get("digest") or inventory.get("digest") != external_inventory_digest:
        raise IntegrityFailure("external inventory pin does not match")
    if inventory.get("outcomes_included"):
        raise IntegrityFailure("inventory records outcomes")
    if int(inventory.get("assessment_dispatches") or 0) != 0:
        raise IntegrityFailure("assessment dispatches are not zero")
    partitions = inventory.get("partitions") or {}
    if set(partitions) != set(external_partition_digests):
        raise IntegrityFailure("inventory partition set does not match external pins")
    n_rows = 0
    n_decisions = 0
    n_predictions = 0
    store = SealStore(root=seal_root)
    for key, meta in partitions.items():
        path = store.partition_path(meta["month"], meta["recipe"])
        blob = path.read_bytes()
        digest = digest_bytes(blob)
        if digest != meta["digest"] or digest != external_partition_digests[key]:
            raise IntegrityFailure("partition digest does not match the external pin")
        payload = json.loads(blob.decode("utf-8"))
        expected = monthly_keys[str(meta["month"])]
        if external_state_digests is not None:
            year = str(meta["month"])[:4]
            expected_state = external_state_digests.get(f"{meta['recipe']}|{year}")
            if payload.get("state_digest") != expected_state:
                raise IntegrityFailure("partition state digest does not match the January record")
        checked = verify_partition_payload(payload, expected_keys=expected)
        n_rows += checked["n"]
        n_decisions += checked["n_decisions"]
        n_predictions += checked["n_arm_predictions"]
        del payload
        del blob
    return {
        "n_partitions": len(partitions),
        "n_partition_rows": n_rows,
        "n_policy_decisions": n_decisions,
        "n_arm_predictions": n_predictions,
        "verified": True,
    }
