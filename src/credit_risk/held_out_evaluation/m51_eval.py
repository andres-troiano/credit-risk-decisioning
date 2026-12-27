"""Synthetic evaluation after seal verification. Consumes verified bytes only."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from credit_risk.held_out_evaluation.m51_contract import (
    EVALUATION_CUTOFF,
    ORDERED_PAIRS,
    POLICIES,
    SCENARIOS,
    EvaluationError,
    SealError,
)
from credit_risk.held_out_evaluation.m51_metrics import (
    brier_score,
    collision_as_event_rows,
    evaluate_pool,
    observed_expected,
    reconstruct_from_aggregates,
    reconstruct_h6,
    reliability_table,
    stub_calibration_diagnostic,
    within_month_margin_auc,
)
from credit_risk.held_out_evaluation.m51_seal import SealStore, consume_verified


def evaluate_verified_request(
    store: SealStore,
    *,
    month: str,
    recipe: str,
    outcomes: Sequence[Mapping[str, Any]],
    keys: Sequence[str],
    partition_digest: str,
) -> dict[str, Any]:
    key = f"{month}|{recipe}"
    blob = consume_verified(store, key, partition_digest)
    partition = json.loads(blob.decode("utf-8"))
    if partition["month"] != month or partition["recipe"] != recipe:
        raise EvaluationError("verified partition identity changed")
    if list(partition["keys"]) != list(keys) and set(partition["keys"]) != set(keys):
        raise SealError("evaluation keys do not match the sealed inventory")
    if len(outcomes) != len(partition["keys"]):
        raise EvaluationError("outcome coverage is incomplete")
    results = []
    sealed_rows = {row["loan_identifier"]: row for row in partition["rows"]}
    if len(outcomes) == len(keys) and keys:
        outcome_by_key = {loan_id: outcome for loan_id, outcome in zip(keys, outcomes, strict=True)}
    else:
        raise EvaluationError("outcome coverage is incomplete")
    if set(outcome_by_key) != set(partition["keys"]):
        raise EvaluationError("outcome keys do not match the sealed partition")
    for policy in POLICIES:
        for scenario in SCENARIOS:
            for arm_a, arm_b in ORDERED_PAIRS:
                pool = []
                decisions_a = {
                    item["loan_identifier"]: item
                    for item in partition["decisions"][policy][arm_a]
                }
                decisions_b = {
                    item["loan_identifier"]: item
                    for item in partition["decisions"][policy][arm_b]
                }
                for loan_id in partition["keys"]:
                    sealed = sealed_rows[loan_id]
                    outcome = outcome_by_key[loan_id]
                    pool.append(
                        {
                            "loan_identifier": loan_id,
                            "entry_upb": sealed["entry_upb"],
                            "p_A": sealed["arms"][arm_a]["predicted_probability"],
                            "p_B": sealed["arms"][arm_b]["predicted_probability"],
                            "a_A": decisions_a[loan_id]["selected"],
                            "a_B": decisions_b[loan_id]["selected"],
                            "outcome_state": outcome["outcome_state"],
                            "binary_label": outcome["binary_label"],
                            "unresolved_collision": outcome.get("unresolved_collision", False),
                            "entry_age": sealed.get("entry_age"),
                            "margin_A": sealed["arms"][arm_a]["oriented_margin"],
                            "margin_B": sealed["arms"][arm_b]["oriented_margin"],
                        }
                    )
                metrics = evaluate_pool(pool, scenario=scenario)
                age_metrics = None
                if all(row.get("entry_age") not in {None, ""} for row in pool):
                    age_rows = [row for row in pool if int(row["entry_age"]) <= 6]
                    if age_rows:
                        age_metrics = evaluate_pool(age_rows, scenario=scenario)
                collision_metrics = evaluate_pool(collision_as_event_rows(pool), scenario=scenario)
                results.append(
                    {
                        "policy": policy,
                        "scenario": scenario,
                        "pair": [arm_a, arm_b],
                        "metrics": metrics,
                        "age_le_6": age_metrics,
                        "collision_as_e": collision_metrics,
                    }
                )
    diagnostics = {}
    labels = [outcome_by_key[loan_id]["binary_label"] for loan_id in partition["keys"]]
    states = [outcome_by_key[loan_id]["outcome_state"] for loan_id in partition["keys"]]
    resolved_labels = [1 if state == "E" else 0 if state == "N" else None for state in states]
    for arm in ("F", "C", "R"):
        margins = [sealed_rows[loan_id]["arms"][arm]["oriented_margin"] for loan_id in partition["keys"]]
        probabilities = [
            sealed_rows[loan_id]["arms"][arm]["predicted_probability"] for loan_id in partition["keys"]
        ]
        diagnostics[arm] = {
            "auc": within_month_margin_auc(margins, resolved_labels),
            "brier": brier_score(probabilities, resolved_labels),
            "oe": observed_expected(probabilities, resolved_labels),
            "reliability": reliability_table(probabilities, resolved_labels),
            "calibration": stub_calibration_diagnostic(
                status="unavailable",
                reason="synthetic_stub_no_solver",
            ),
        }
    diagnostics["fc_margin_auc_equal"] = diagnostics["F"]["auc"]["auc"] == diagnostics["C"]["auc"]["auc"]
    diagnostics["fc_margins_identical"] = all(
        sealed_rows[loan_id]["arms"]["F"]["oriented_margin"]
        == sealed_rows[loan_id]["arms"]["C"]["oriented_margin"]
        for loan_id in partition["keys"]
    )
    _ = labels
    return {
        "month": month,
        "recipe": recipe,
        "cutoff": EVALUATION_CUTOFF,
        "n": len(partition["keys"]),
        "results": results,
        "diagnostics": diagnostics,
        "from_verified_bytes": True,
    }


def reconstruct_evaluation(monthly_cells: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    pooled = reconstruct_from_aggregates(monthly_cells)
    h6 = reconstruct_h6(monthly_cells)
    return {"pooled": pooled, "h6": h6, "labels_reopened": False}
