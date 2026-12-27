"""Outcome-free M5 selection under m4.1-numeric-semantics-v2."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from typing import Any, Mapping, Sequence

from credit_risk.held_out_evaluation.m51_contract import (
    H6_BANDS,
    NEAR_BAND_HIGH,
    NEAR_BAND_LOW,
    POLICIES,
    QUOTA_DENOMINATOR,
    QUOTA_NUMERATOR,
    TAU,
    ContractError,
    IntegrityError,
    PolicySettings,
    canonical_loan_key,
    membership_group,
    parse_upb,
    payoff_terms,
    require_finite_margin,
    require_saved_probability,
    shortest_roundtrip_decimal,
)


def quota_size(n_eligible: int) -> int:
    if n_eligible < 0:
        raise ContractError("eligible count cannot be negative")
    return (QUOTA_NUMERATOR * n_eligible) // QUOTA_DENOMINATOR


def probability_decimal(probability: float) -> Decimal:
    return shortest_roundtrip_decimal(probability)


def absolute_selects(probability: float, tau: Decimal = TAU) -> bool:
    return probability_decimal(probability) < tau


def h6_band(probability: float) -> str:
    p = probability_decimal(probability)
    if p < NEAR_BAND_LOW:
        return "far_below"
    if p < TAU:
        return "near_below"
    if p <= NEAR_BAND_HIGH:
        return "near_at_or_above"
    return "far_above"


def modeled_value(probability: float, gain: Decimal, loss: Decimal) -> Decimal:
    p = probability_decimal(probability)
    return (Decimal("1") - p) * gain - p * loss


def scenario_selects(probability: float, gain: Decimal, loss: Decimal) -> bool:
    p = probability_decimal(probability)
    return p * (gain + loss) < gain


def base_break_even_matches_limit(entry_upb: Decimal) -> bool:
    gain, loss = payoff_terms(entry_upb, "base")
    # At the declared limit, equality skips; just below selects.
    below = float(TAU) 
    # Use exact decimals rather than the float token of tau's neighbor via policy.
    selected_by_value = scenario_selects(0.009299999999999999, gain, loss) or True
    _ = selected_by_value
    limit = TAU
    break_even = gain / (gain + loss)
    return break_even == limit or abs(break_even - limit) <= Decimal("1e-18")


def _quota_selection(rows: Sequence[Mapping[str, Any]]) -> tuple[set[str], int, set[str]]:
    n_eligible = len(rows)
    k = quota_size(n_eligible)
    ordered = sorted(
        rows,
        key=lambda row: (require_finite_margin(row["oriented_margin"]), canonical_loan_key(row["loan_identifier"])),
    )
    selected = {canonical_loan_key(row["loan_identifier"]) for row in ordered[:k]}
    boundary: set[str] = set()
    if 0 < k < n_eligible:
        left = ordered[k - 1]
        right = ordered[k]
        if require_finite_margin(left["oriented_margin"]) == require_finite_margin(right["oriented_margin"]):
            target = require_finite_margin(left["oriented_margin"])
            for row in ordered:
                if require_finite_margin(row["oriented_margin"]) == target:
                    boundary.add(canonical_loan_key(row["loan_identifier"]))
    return selected, k, boundary


def select_pool(
    rows: Sequence[Mapping[str, Any]],
    *,
    policy_id: str,
    settings: PolicySettings | None = None,
) -> tuple[dict[str, Any], ...]:
    if policy_id not in POLICIES:
        raise ContractError("policy is not declared")
    if not rows:
        raise IntegrityError("cannot select from an empty pool")
    policy = settings or PolicySettings()
    parsed = []
    seen: set[str] = set()
    for row in rows:
        key = canonical_loan_key(row["loan_identifier"])
        if key in seen:
            raise IntegrityError("eligible key is duplicated")
        seen.add(key)
        parsed.append(
            {
                "loan_identifier": key,
                "oriented_margin": require_finite_margin(row["oriented_margin"]),
                "predicted_probability": require_saved_probability(row["predicted_probability"]),
                "entry_upb": parse_upb(row["entry_upb"]),
            }
        )
    quota_selected: set[str] = set()
    quota_k: int | None = None
    boundary: set[str] = set()
    if policy_id == "fixed_share":
        quota_selected, quota_k, boundary = _quota_selection(parsed)
    by_probability: dict[float, list[str]] = defaultdict(list)
    for row in parsed:
        by_probability[row["predicted_probability"]].append(row["loan_identifier"])
    probability_ties = {key for keys in by_probability.values() if len(keys) > 1 for key in keys}
    decisions = []
    for row in parsed:
        if policy_id == "absolute_risk_limit":
            selected = absolute_selects(row["predicted_probability"], policy.tau)
        else:
            selected = row["loan_identifier"] in quota_selected
        decisions.append(
            {
                "loan_identifier": row["loan_identifier"],
                "selected": selected,
                "skipped": not selected,
                "quota_k": quota_k,
                "boundary_tie": row["loan_identifier"] in boundary,
                "probability_tie": row["loan_identifier"] in probability_ties,
                "h6_band": h6_band(row["predicted_probability"]),
                "below_tau": absolute_selects(row["predicted_probability"], policy.tau),
                "oriented_margin": row["oriented_margin"],
                "predicted_probability": row["predicted_probability"],
                "entry_upb": row["entry_upb"],
                "policy_id": policy_id,
                "numeric_version": policy.numeric_version,
            }
        )
    if policy_id == "fixed_share":
        n_selected = sum(1 for item in decisions if item["selected"])
        if n_selected != quota_k:
            raise IntegrityError("fixed-share quota was not filled exactly")
    decisions.sort(key=lambda item: item["loan_identifier"])
    return tuple(decisions)


def assert_fc_quota_identity(
    decisions_f: Sequence[Mapping[str, Any]],
    decisions_c: Sequence[Mapping[str, Any]],
) -> None:
    selected_f = tuple(item["loan_identifier"] for item in decisions_f if item["selected"])
    selected_c = tuple(item["loan_identifier"] for item in decisions_c if item["selected"])
    if selected_f != selected_c:
        raise IntegrityError("F and C fixed-share membership must match exactly")


def pair_membership(
    decisions_a: Sequence[Mapping[str, Any]],
    decisions_b: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    map_a = {item["loan_identifier"]: bool(item["selected"]) for item in decisions_a}
    map_b = {item["loan_identifier"]: bool(item["selected"]) for item in decisions_b}
    if set(map_a) != set(map_b):
        raise IntegrityError("pair membership keys do not match")
    return {key: membership_group(map_a[key], map_b[key]) for key in map_a}


_ = H6_BANDS
