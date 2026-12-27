"""Monthly synthetic seal. Verification never receives labels."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from credit_risk.held_out_evaluation.m51_contract import (
    CONTRACT_VERSION,
    NUMERIC_SEMANTICS_VERSION,
    POLICIES,
    SEAL_VERSION,
    STRATEGIES,
    SealError,
    canonical_json,
    digest_bytes,
    digest_payload,
    format_decimal,
)
from credit_risk.held_out_evaluation.m51_select import h6_band, select_pool


@dataclass
class SealStore:
    root: Path
    partitions: dict[str, dict[str, Any]] = field(default_factory=dict)
    inventory: dict[str, Any] | None = None
    published: bool = False
    verified_bytes: dict[str, bytes] = field(default_factory=dict)

    def partition_path(self, month: str, recipe: str) -> Path:
        return self.root / "partitions" / f"{month}_{recipe}.json"


def build_partition(
    *,
    month: str,
    recipe: str,
    launch: int,
    keys: Sequence[str],
    scores: Mapping[str, Sequence[tuple[float, float]]],
    exposure: Sequence[Mapping[str, Any]],
    skip_flags: bool = False,
) -> dict[str, Any]:
    if skip_flags:
        raise SealError("selection flags are missing")
    if not (len(keys) == len(exposure) == len(scores["F"]) == len(scores["C"]) == len(scores["R"])):
        raise SealError("partition coverage is incomplete")
    rows = []
    for index, key in enumerate(keys):
        upb = exposure[index]["entry_upb"]
        arm_rows = {}
        for arm in STRATEGIES:
            margin, probability = scores[arm][index]
            arm_rows[arm] = {
                "oriented_margin": margin,
                "predicted_probability": probability,
                "entry_upb": upb,
                "loan_identifier": key,
            }
        decisions = {}
        h6 = {}
        for policy in POLICIES:
            decisions[policy] = {}
            selected_by_arm = {}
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
                selected_by_arm[arm] = {item["loan_identifier"]: item for item in chosen}
                decisions[policy][arm] = [
                    {
                        "loan_identifier": item["loan_identifier"],
                        "selected": item["selected"],
                        "skipped": item["skipped"],
                    }
                    for item in chosen
                ]
            h6[policy] = {}
            for pair in (("C", "R"), ("F", "C"), ("F", "R")):
                a, b = pair
                assignments = []
                for loan_id in keys:
                    p_a = selected_by_arm[a][loan_id]["predicted_probability"]
                    assignments.append(
                        {
                            "band": h6_band(p_a),
                            "joint": (
                                "both"
                                if selected_by_arm[a][loan_id]["selected"] and selected_by_arm[b][loan_id]["selected"]
                                else "added"
                                if (not selected_by_arm[a][loan_id]["selected"]) and selected_by_arm[b][loan_id]["selected"]
                                else "dropped"
                                if selected_by_arm[a][loan_id]["selected"] and (not selected_by_arm[b][loan_id]["selected"])
                                else "neither"
                            ),
                        }
                    )
                h6[policy][f"{a}_{b}"] = assignments
        rows.append(
            {
                "loan_identifier": key,
                "entry_upb": upb,
                "entry_age": exposure[index].get("entry_age"),
                "arms": arm_rows,
            }
        )
    payload = {
        "seal_version": SEAL_VERSION,
        "contract_version": CONTRACT_VERSION,
        "numeric_version": NUMERIC_SEMANTICS_VERSION,
        "launch": launch,
        "month": month,
        "recipe": recipe,
        "n": len(keys),
        "keys": list(keys),
        "rows": rows,
        "decisions": decisions,
        "h6": h6,
        "outcomes_included": False,
    }
    payload["digest"] = digest_payload({k: v for k, v in payload.items() if k != "digest"})
    return payload


def publish_partition(store: SealStore, partition: Mapping[str, Any]) -> str:
    month = str(partition["month"])
    recipe = str(partition["recipe"])
    path = store.partition_path(month, recipe)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = canonical_json(partition).encode("utf-8")
    path.write_bytes(blob)
    digest = digest_bytes(blob)
    store.partitions[f"{month}|{recipe}"] = {
        "month": month,
        "recipe": recipe,
        "n": partition["n"],
        "digest": digest,
        "path": str(path.name),
    }
    return digest


def finalize_inventory(
    store: SealStore,
    *,
    input_identity: str,
    code_identity: str,
    recipe_fingerprint: str,
    settings_fingerprint: str,
    calendar_fingerprint: str,
    seed: int,
    request_plan_digest: str,
    policy_fingerprint: str,
    payoffs_fingerprint: str,
) -> dict[str, Any]:
    inventory = {
        "seal_version": SEAL_VERSION,
        "input_identity": input_identity,
        "code_identity": code_identity,
        "recipe_fingerprint": recipe_fingerprint,
        "settings_fingerprint": settings_fingerprint,
        "calendar_fingerprint": calendar_fingerprint,
        "seed": seed,
        "request_plan_digest": request_plan_digest,
        "policy_fingerprint": policy_fingerprint,
        "numeric_version": NUMERIC_SEMANTICS_VERSION,
        "payoffs_fingerprint": payoffs_fingerprint,
        "partitions": dict(sorted(store.partitions.items())),
        "n_partitions": len(store.partitions),
        "complete": True,
    }
    inventory["digest"] = digest_payload({k: v for k, v in inventory.items() if k != "digest"})
    path = store.root / "inventory.json"
    path.write_text(canonical_json(inventory), encoding="utf-8")
    store.inventory = inventory
    store.published = True
    return inventory


def verify_seal(
    store: SealStore,
    *,
    external_inventory_digest: str,
    external_partition_digests: Mapping[str, str],
    expected_config_digest: str,
    observed_config_digest: str,
) -> dict[str, bytes]:
    if not store.published or store.inventory is None:
        raise SealError("seal publication is incomplete")
    if observed_config_digest != expected_config_digest:
        raise SealError("stale configuration digest")
    inventory_path = store.root / "inventory.json"
    inventory_bytes = inventory_path.read_bytes()
    if digest_bytes(canonical_json(store.inventory).encode("utf-8")) != digest_bytes(
        canonical_json({k: v for k, v in store.inventory.items()}).encode("utf-8")
    ):
        raise SealError("inventory bytes are inconsistent")
    recomputed = digest_payload({k: v for k, v in store.inventory.items() if k != "digest"})
    if recomputed != store.inventory["digest"]:
        raise SealError("forged internal resealing detected")
    if store.inventory["digest"] != external_inventory_digest:
        raise SealError("external inventory pin does not match")
    verified: dict[str, bytes] = {}
    if set(store.partitions) != set(external_partition_digests):
        raise SealError("inventory partition set does not match external pins")
    for key, meta in store.partitions.items():
        path = store.partition_path(meta["month"], meta["recipe"])
        blob = path.read_bytes()
        digest = digest_bytes(blob)
        if digest != meta["digest"] or digest != external_partition_digests[key]:
            raise SealError("partition digest does not match the external pin")
        payload = __import__("json").loads(blob.decode("utf-8"))
        if payload.get("outcomes_included"):
            raise SealError("sealed partition contains outcomes")
        if "h6" not in payload or "decisions" not in payload:
            raise SealError("sealed partition is missing decisions or H6 assignments")
        for policy, arms in payload["decisions"].items():
            for arm, rows in arms.items():
                if any("skipped" not in row or "selected" not in row for row in rows):
                    raise SealError("sealed decisions are missing skips")
        verified[key] = blob
    # Matching row count alone is not authorization.
    store.verified_bytes = verified
    return verified


def consume_verified(store: SealStore, key: str, expected_digest: str) -> bytes:
    if key not in store.verified_bytes:
        raise SealError("verified bytes are not available")
    blob = store.verified_bytes[key]
    if digest_bytes(blob) != expected_digest:
        raise SealError("verified bytes mutated after the check")
    path_month, path_recipe = key.split("|")
    current = store.partition_path(path_month, path_recipe).read_bytes()
    if current != blob:
        raise SealError("published bytes mutated after verification")
    return blob
