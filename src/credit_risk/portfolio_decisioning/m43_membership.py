"""Compact outcome-free membership from verified predictions and exact UPB."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

from credit_risk.temporal_robustness.m31_access import is_control_month
from credit_risk.temporal_robustness.m31_contract import ALIAS_FAMILY, ALIAS_SPECIFICATION, PRIMARY_ALIASES, REPLAY_ALIASES, STRATEGIES
from credit_risk.portfolio_decisioning.m41_calendar import reject_launch_month_before_read
from credit_risk.portfolio_decisioning.m41_contract import (
    CandidateRecord,
    IntegrityError,
    PolicyConfig,
    canonical_loan_key,
    format_decimal,
    membership_group,
    require_finite_margin,
)
from credit_risk.portfolio_decisioning.m41_select import (
    absolute_selects,
    assert_fc_quota_identity,
    assert_strategy_invariants,
    near_band_flag,
    quota_size,
    scenario_selects,
    select_pool,
    validate_candidate_coverage,
)
from credit_risk.portfolio_decisioning.m42_profile import parse_verified_prediction
from credit_risk.portfolio_decisioning.m43_contract import GAIN_PER_UPB, LOSS_BASE, MEMBERSHIP_FIELDS, frozen_policy
from credit_risk.portfolio_decisioning.m43_upb import ExposureError, assert_identical_unit_exposure


def _bool_text(value: bool) -> str:
    return "true" if value else "false"


def parse_flag(value: Any) -> bool:
    token = str(value).strip().lower()
    if token in {"true", "1"}:
        return True
    if token in {"false", "0"}:
        return False
    raise IntegrityError("membership flag is malformed")


def candidate_from_verified(
    row: Mapping[str, Any],
    *,
    entry_upb: Decimal,
) -> CandidateRecord:
    parsed = parse_verified_prediction(row)
    return CandidateRecord(
        loan_identifier=parsed.loan_identifier,
        decision_month=parsed.decision_month,
        launch=parsed.launch,
        family=str(row["family"]),
        specification=str(row["specification"]),
        recipe=parsed.recipe,
        strategy=parsed.strategy,
        scheduled_update=int(row["scheduled_update"]),
        effective_base_update=int(row["effective_base_update"]),
        effective_mapping_update=int(row["effective_mapping_update"]),
        oriented_margin=require_finite_margin(parsed.raw_margin),
        predicted_probability=parsed.predicted_probability,
        entry_upb=entry_upb,
        safeguard_version=str(row["safeguard_version"]),
    )


def _require_base_scenario_matches_absolute(
    rows: Sequence[CandidateRecord],
    policy: PolicyConfig,
) -> None:
    schedule = policy.schedule("base")
    if schedule.gain_per_upb != GAIN_PER_UPB or schedule.loss_per_upb != LOSS_BASE:
        raise IntegrityError("base payoff coefficients do not match the frozen contract")
    for row in rows:
        gain, loss = schedule.terms(row.entry_upb)
        absolute = absolute_selects(row.predicted_probability, policy.tau_declared)
        modeled = scenario_selects(row.predicted_probability, gain, loss)
        if absolute != modeled:
            raise IntegrityError("base modeled-value decision does not match absolute selection")


def compact_unit_membership(
    rows: Sequence[CandidateRecord],
    *,
    policy: PolicyConfig,
    eligible_keys: Sequence[tuple[str, str]],
    month: str,
    launch: int,
    recipe: str,
    strategy: str,
) -> tuple[dict[str, Any], ...]:
    covered = validate_candidate_coverage(
        rows,
        eligible_keys=eligible_keys,
        month=month,
        launch=launch,
        recipe=recipe,
        strategy=strategy,
    )
    _require_base_scenario_matches_absolute(covered, policy)
    absolute = select_pool(covered, policy=policy, policy_id="absolute_risk_limit")
    quota = select_pool(covered, policy=policy, policy_id="fixed_share")
    if len(absolute) != len(covered) or len(quota) != len(covered):
        raise IntegrityError("membership omitted a skip or selection")
    by_loan_abs = {item.candidate.loan_identifier: item for item in absolute}
    by_loan_quota = {item.candidate.loan_identifier: item for item in quota}
    compact = []
    for row in covered:
        abs_row = by_loan_abs[row.loan_identifier]
        quota_row = by_loan_quota[row.loan_identifier]
        if abs_row.below_tau != abs_row.selected:
            raise IntegrityError("absolute membership does not match the stored threshold flag")
        compact.append(
            {
                "loan_identifier": row.loan_identifier,
                "decision_month": row.decision_month,
                "launch": row.launch,
                "family": row.family,
                "specification": row.specification,
                "recipe": row.recipe,
                "strategy": row.strategy,
                "scheduled_update": row.scheduled_update,
                "effective_base_update": row.effective_base_update,
                "effective_mapping_update": row.effective_mapping_update,
                "raw_margin": row.oriented_margin,
                "predicted_probability": row.predicted_probability,
                "entry_upb": format_decimal(row.entry_upb),
                "safeguard_version": row.safeguard_version,
                "selected_absolute": _bool_text(abs_row.selected),
                "selected_fixed_share": _bool_text(quota_row.selected),
                "quota_k": quota_row.quota_k,
                "boundary_tie": _bool_text(quota_row.boundary_tie),
                "safeguard_probability_tie": _bool_text(abs_row.safeguard_probability_tie),
                "near_band": _bool_text(
                    near_band_flag(
                        row.predicted_probability,
                        policy.tau_declared,
                        policy.near_band_low,
                        policy.near_band_high,
                    )
                ),
                "below_tau": _bool_text(abs_row.below_tau),
                "control_month": _bool_text(is_control_month(launch, month)),
                "carry_forward": _bool_text(abs_row.carry_forward),
                "maintenance_month": _bool_text(not is_control_month(launch, month)),
            }
        )
    compact.sort(key=lambda item: item["loan_identifier"])
    return tuple(compact)


def stage_month_membership(
    raw_rows: Sequence[Mapping[str, Any]],
    *,
    month: str,
    eligible_keys: Sequence[tuple[str, str]],
    exposure: Mapping[tuple[str, str], Mapping[str, Any]],
    policy: PolicyConfig | None = None,
) -> tuple[dict[str, Any], ...]:
    chosen = frozen_policy() if policy is None else policy
    keys = tuple((canonical_loan_key(loan), str(decision_month)) for loan, decision_month in eligible_keys)
    if not keys:
        raise IntegrityError("eligible key set is empty")
    assert_identical_unit_exposure(dict(exposure), keys)
    parsed_verified = [parse_verified_prediction(row) for row in raw_rows]
    units = {(row.launch, row.recipe) for row in parsed_verified}
    launches = sorted({row.launch for row in parsed_verified})
    expected_units = {(launch, recipe) for launch in launches for recipe in REPLAY_ALIASES}
    if units != expected_units:
        raise IntegrityError("verified month is missing a declared launch/recipe unit")
    expected_keys = set(keys)
    for launch in launches:
        for recipe in REPLAY_ALIASES:
            for strategy in STRATEGIES:
                observed = {
                    row.key()
                    for row in parsed_verified
                    if row.launch == launch and row.recipe == recipe and row.strategy == strategy
                }
                if observed != expected_keys:
                    raise IntegrityError("verified unit coverage does not match the independent eligible key set")
                if sum(
                    1
                    for row in parsed_verified
                    if row.launch == launch and row.recipe == recipe and row.strategy == strategy
                ) != len(expected_keys):
                    raise IntegrityError("verified unit coverage is duplicated")
    primary_rows = []
    for raw, parsed in zip(raw_rows, parsed_verified, strict=True):
        key = parsed.key()
        if key not in exposure:
            raise IntegrityError("prediction key is outside the eligible scoring view")
        if parsed.recipe not in PRIMARY_ALIASES:
            continue
        source_upb = exposure[key]["source"]
        candidate = candidate_from_verified(raw, entry_upb=exposure[key]["amount"])
        if format_decimal(candidate.entry_upb) != format_decimal(exposure[key]["amount"]):
            raise ExposureError("sealed balance does not match recovered source exposure")
        if candidate.entry_upb != exposure[key]["amount"]:
            raise ExposureError("sealed balance does not match recovered source exposure")
        _ = source_upb
        primary_rows.append(candidate)
    extra_keys = {row.key() for row in parsed_verified} - set(keys)
    missing_keys = set(keys) - {row.key() for row in parsed_verified}
    if extra_keys or missing_keys:
        raise IntegrityError("verified prediction keys do not match the independent eligible key set")
    membership: list[dict[str, Any]] = []
    for launch in launches:
        reject_launch_month_before_read(launch, month)
        launch_year = month[:4] == str(launch)
        launch_primary = [row for row in primary_rows if row.launch == launch]
        for recipe in PRIMARY_ALIASES:
            by_strategy: dict[str, tuple[CandidateRecord, ...]] = {}
            for strategy in STRATEGIES:
                unit_rows = [
                    row
                    for row in launch_primary
                    if row.recipe == recipe and row.strategy == strategy
                ]
                by_strategy[strategy] = validate_candidate_coverage(
                    unit_rows,
                    eligible_keys=keys,
                    month=month,
                    launch=launch,
                    recipe=recipe,
                    strategy=strategy,
                )
                for row in by_strategy[strategy]:
                    if row.entry_upb != exposure[row.key()]["amount"]:
                        raise ExposureError("unit exposure does not match the recovered balance")
            assert_strategy_invariants(by_strategy, launch_year=launch_year)
            quota_decisions = {}
            for strategy in STRATEGIES:
                compact = compact_unit_membership(
                    by_strategy[strategy],
                    policy=chosen,
                    eligible_keys=keys,
                    month=month,
                    launch=launch,
                    recipe=recipe,
                    strategy=strategy,
                )
                membership.extend(compact)
                quota_decisions[strategy] = select_pool(
                    by_strategy[strategy],
                    policy=chosen,
                    policy_id="fixed_share",
                )
            assert_fc_quota_identity(quota_decisions["F"], quota_decisions["C"])
            f_keys = tuple(row["loan_identifier"] for row in membership if row["launch"] == launch and row["recipe"] == recipe and row["strategy"] == "F" and parse_flag(row["selected_fixed_share"]))
            c_keys = tuple(row["loan_identifier"] for row in membership if row["launch"] == launch and row["recipe"] == recipe and row["strategy"] == "C" and parse_flag(row["selected_fixed_share"]))
            if f_keys != c_keys:
                raise IntegrityError("F and C fixed-share membership must match exactly")
    if any(name not in membership[0] for name in MEMBERSHIP_FIELDS):
        raise IntegrityError("compact membership is missing required fields")
    return tuple(membership)


def empty_switch_bucket() -> dict[str, Any]:
    return {
        "eligible": 0,
        "selected_a": 0,
        "selected_b": 0,
        "both": 0,
        "added": 0,
        "dropped": 0,
        "neither": 0,
        "eligible_upb": Decimal("0"),
        "selected_a_upb": Decimal("0"),
        "selected_b_upb": Decimal("0"),
        "both_upb": Decimal("0"),
        "added_upb": Decimal("0"),
        "dropped_upb": Decimal("0"),
        "neither_upb": Decimal("0"),
        "near": 0,
        "near_upb": Decimal("0"),
        "near_switched": 0,
        "near_switched_upb": Decimal("0"),
    }


def accumulate_pair_switches(
    bucket: dict[str, Any],
    *,
    selected_a: bool,
    selected_b: bool,
    upb: Decimal,
    near: bool,
) -> None:
    group = membership_group(selected_a, selected_b)
    bucket["eligible"] += 1
    bucket["eligible_upb"] += upb
    if selected_a:
        bucket["selected_a"] += 1
        bucket["selected_a_upb"] += upb
    if selected_b:
        bucket["selected_b"] += 1
        bucket["selected_b_upb"] += upb
    bucket[group] += 1
    bucket[f"{group}_upb"] += upb
    if near:
        bucket["near"] += 1
        bucket["near_upb"] += upb
        if selected_a != selected_b:
            bucket["near_switched"] += 1
            bucket["near_switched_upb"] += upb


def serialize_bucket(bucket: Mapping[str, Any]) -> dict[str, Any]:
    payload = {}
    for key, value in bucket.items():
        payload[key] = format_decimal(value) if isinstance(value, Decimal) else value
    selected_a = int(bucket["selected_a"])
    selected_b = int(bucket["selected_b"])
    payload["gross_switches"] = int(bucket["added"]) + int(bucket["dropped"])
    payload["net_count"] = selected_b - selected_a
    payload["net_upb"] = format_decimal(bucket["selected_b_upb"] - bucket["selected_a_upb"])
    return payload


def control_cell_reach(rows: Sequence[Mapping[str, Any]], *, policy: PolicyConfig | None = None) -> dict[str, Any]:
    chosen = frozen_policy() if policy is None else policy
    if not rows:
        raise IntegrityError("control cell has incomplete support")
    n_eligible = len(rows)
    n_absolute = sum(1 for row in rows if parse_flag(row["selected_absolute"]))
    n_quota = sum(1 for row in rows if parse_flag(row["selected_fixed_share"]))
    expected_k = quota_size(chosen.q_declared, n_eligible)
    if n_quota != expected_k:
        raise IntegrityError("control quota count does not match the frozen share")
    counted = sum(
        1
        for row in rows
        if absolute_selects(float(row["predicted_probability"]), chosen.tau_declared)
    )
    if counted != n_absolute:
        raise IntegrityError("control absolute flags do not match the frozen threshold")
    return {
        "n_eligible": n_eligible,
        "n_absolute": n_absolute,
        "n_quota": n_quota,
        "absolute_reach": (n_absolute, n_eligible),
        "quota_reach": (n_quota, n_eligible),
    }


_ = (ALIAS_FAMILY, ALIAS_SPECIFICATION, defaultdict)
