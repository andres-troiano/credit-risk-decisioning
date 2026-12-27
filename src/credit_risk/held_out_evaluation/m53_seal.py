"""M5.3 monthly seal. Predictions, skips and H6 groups; no outcomes."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Mapping, Sequence

from credit_risk.held_out_evaluation.m51_contract import format_decimal, parse_upb
from credit_risk.held_out_evaluation.m51_select import assert_fc_quota_identity, h6_band, select_pool
from credit_risk.held_out_evaluation.m53_contract import (
    CONTRACT_VERSION,
    NUMERIC_SEMANTICS_VERSION,
    ORDERED_PAIRS,
    POLICIES,
    SEAL_VERSION,
    STRATEGIES,
    IntegrityFailure,
    a1_period_flags,
    canonical_json,
    digest_bytes,
    digest_payload,
)


def _upb_text(value: Any) -> str:
    return format_decimal(parse_upb(value))


@dataclass
class SealStore:
    root: Path
    partitions: dict[str, dict[str, Any]] = field(default_factory=dict)
    inventory: dict[str, Any] | None = None
    published: bool = False

    def partition_path(self, month: str, recipe: str) -> Path:
        return self.root / "partitions" / f"{month}_{recipe}.json"


def build_partition(
    *,
    month: str,
    recipe: str,
    keys: Sequence[str],
    scores: Mapping[str, Sequence[tuple[float, float]]],
    exposure: Sequence[Mapping[str, Any]],
    state_digest: str,
    update_year: int,
) -> dict[str, Any]:
    if not state_digest:
        raise IntegrityFailure("partition is missing the annual state digest")
    if not (len(keys) == len(exposure) == len(scores["F"]) == len(scores["C"]) == len(scores["R"])):
        raise IntegrityFailure("partition coverage is incomplete")
    if len(set(keys)) != len(keys):
        raise IntegrityFailure("partition keys are not unique")
    flags = a1_period_flags(month)
    rows = []
    for index, key in enumerate(keys):
        upb = _upb_text(exposure[index]["entry_upb"])
        arm_rows = {}
        for arm in STRATEGIES:
            margin, probability = scores[arm][index]
            arm_rows[arm] = {
                "oriented_margin": margin,
                "predicted_probability": probability,
            }
        rows.append(
            {
                "loan_identifier": key,
                "entry_upb": upb,
                "entry_age": exposure[index].get("entry_age"),
                "dti_missing": bool(exposure[index].get("dti_missing")),
                "a1_periods": flags,
                "arms": arm_rows,
            }
        )
    decisions: dict[str, Any] = {}
    h6_assign: dict[str, Any] = {}
    h6_sums: dict[str, Any] = {}
    selected_quota: dict[str, tuple[str, ...]] = {}
    for policy in POLICIES:
        decisions[policy] = {}
        selected_by_arm: dict[str, dict[str, Any]] = {}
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
            if any("skipped" not in row or "selected" not in row for row in decisions[policy][arm]):
                raise IntegrityFailure("sealed decisions are missing skips")
            if policy == "fixed_share":
                selected_quota[arm] = tuple(
                    item["loan_identifier"] for item in chosen if item["selected"]
                )
        if policy == "fixed_share":
            assert_fc_quota_identity(
                [{"loan_identifier": key, "selected": key in set(selected_quota["F"])} for key in selected_quota["F"]],
                [{"loan_identifier": key, "selected": key in set(selected_quota["C"])} for key in selected_quota["C"]],
            )
            if selected_quota["F"] != selected_quota["C"]:
                raise IntegrityFailure("F and C fixed-share membership must match exactly")
        h6_assign[policy] = {}
        h6_sums[policy] = {}
        for pair in ORDERED_PAIRS:
            a, b = pair
            assignments = []
            buckets: dict[str, dict[str, Any]] = {}
            for loan_id, exp in zip(keys, exposure, strict=True):
                p_a = selected_by_arm[a][loan_id]["predicted_probability"]
                p_b = selected_by_arm[b][loan_id]["predicted_probability"]
                band = h6_band(p_a)
                joint = (
                    "both"
                    if selected_by_arm[a][loan_id]["selected"] and selected_by_arm[b][loan_id]["selected"]
                    else "added"
                    if (not selected_by_arm[a][loan_id]["selected"]) and selected_by_arm[b][loan_id]["selected"]
                    else "dropped"
                    if selected_by_arm[a][loan_id]["selected"] and (not selected_by_arm[b][loan_id]["selected"])
                    else "neither"
                )
                assignments.append({"loan_identifier": loan_id, "band": band, "joint": joint})
                upb = parse_upb(exp["entry_upb"])
                key_bucket = f"{band}|{joint}"
                bucket = buckets.setdefault(
                    key_bucket,
                    {
                        "band": band,
                        "joint": joint,
                        "n": 0,
                        "upb": Decimal("0"),
                        "sum_p_a": Decimal("0"),
                        "sum_p_b": Decimal("0"),
                        "sum_abs_diff": Decimal("0"),
                        "sum_upb_p_a": Decimal("0"),
                        "sum_upb_p_b": Decimal("0"),
                        "sum_upb_abs_diff": Decimal("0"),
                    },
                )
                pa = Decimal(str(p_a))
                pb = Decimal(str(p_b))
                diff = abs(pb - pa)
                bucket["n"] += 1
                bucket["upb"] += upb
                bucket["sum_p_a"] += pa
                bucket["sum_p_b"] += pb
                bucket["sum_abs_diff"] += diff
                bucket["sum_upb_p_a"] += upb * pa
                bucket["sum_upb_p_b"] += upb * pb
                bucket["sum_upb_abs_diff"] += upb * diff
            h6_assign[policy][f"{a}_{b}"] = assignments
            h6_sums[policy][f"{a}_{b}"] = [
                {
                    **{k: (format_decimal(v) if isinstance(v, Decimal) else v) for k, v in bucket.items()}
                }
                for _, bucket in sorted(buckets.items())
            ]
    payload = {
        "seal_version": SEAL_VERSION,
        "contract_version": CONTRACT_VERSION,
        "numeric_version": NUMERIC_SEMANTICS_VERSION,
        "launch": 2019,
        "month": month,
        "recipe": recipe,
        "update_year": int(update_year),
        "state_digest": str(state_digest),
        "n": len(keys),
        "keys": list(keys),
        "rows": rows,
        "decisions": decisions,
        "h6": h6_assign,
        "h6_sums": h6_sums,
        "a1_periods": flags,
        "outcomes_included": False,
    }
    payload["digest"] = digest_payload({k: v for k, v in payload.items() if k != "digest"})
    return payload


def publish_partition(store: SealStore, partition: Mapping[str, Any]) -> str:
    path = store.partition_path(str(partition["month"]), str(partition["recipe"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = canonical_json(partition).encode("utf-8")
    path.write_bytes(blob)
    digest = digest_bytes(blob)
    store.partitions[f"{partition['month']}|{partition['recipe']}"] = {
        "month": partition["month"],
        "recipe": partition["recipe"],
        "n": partition["n"],
        "digest": digest,
        "path": path.name,
    }
    return digest


def finalize_inventory(store: SealStore, bindings: Mapping[str, Any]) -> dict[str, Any]:
    inventory = {
        "seal_version": SEAL_VERSION,
        "contract_version": CONTRACT_VERSION,
        **dict(bindings),
        "partitions": dict(sorted(store.partitions.items())),
        "n_partitions": len(store.partitions),
        "complete": True,
        "outcomes_included": False,
        "assessment_dispatches": 0,
    }
    inventory["digest"] = digest_payload({k: v for k, v in inventory.items() if k != "digest"})
    path = store.root / "inventory.json"
    path.write_text(canonical_json(inventory), encoding="utf-8")
    store.inventory = inventory
    store.published = True
    return inventory
