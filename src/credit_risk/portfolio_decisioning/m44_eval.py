"""M4.4 delayed evaluation of a verified membership seal.

The evaluator verifies sealed content and pre-outcome membership before the
first outcome callback, consumes verified bytes, shares labels, and withholds
results on failure. Selection flags are consumed as sealed. No policy is
recomputed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from typing import Any

from credit_risk.temporal_robustness.m31_access import is_control_month
from credit_risk.temporal_robustness.m31_contract import ALIAS_FAMILY, PRIMARY_ALIASES, STRATEGIES
from credit_risk.portfolio_decisioning.m41_contract import (
    ORDERED_PAIRS,
    IntegrityError,
    OutcomeRecord,
    format_decimal,
)
from credit_risk.portfolio_decisioning.m41_metrics import (
    EvaluationError,
    accumulate_month,
    bind_outcomes,
    finalize_arm,
    finalize_pair,
    pool_pair_months,
)
from credit_risk.portfolio_decisioning.m43_seal import SealError
from credit_risk.portfolio_decisioning.m44_contract import (
    EVALUATION_VERSION,
    LOGICAL_POLICIES,
    MEMORY_BOUND,
    NEAR_BAND_HIGH,
    NEAR_BAND_LOW,
    POLICY_FLAGS,
    PRIMARY_SCENARIO_ID,
    SCENARIO_IDS,
    TAU_DECLARED,
    PAYOFF_SCALE,
)
from credit_risk.portfolio_decisioning.m44_membership import (
    MembershipEvalError,
    assessment_predictions,
    decision_from_compact,
    index_month,
    parse_compact_row,
    reconcile_pre_outcome,
)
from credit_risk.portfolio_decisioning.m44_verify import (
    VerifiedMembership,
    consume_verified_partition,
    recheck_membership_stage,
    verify_membership_stage,
)
from credit_risk.analytical_dataset.m13_calendar import launch_month_mapping


AssessmentCallback = Callable[[int, str, str, Sequence[Mapping[str, Any]]], Sequence[Mapping[str, Any]]]


class OutcomeSpy:
    def __init__(self, callback: AssessmentCallback) -> None:
        self.callback = callback
        self.calls = 0
        self.requests: list[tuple[int, str, str]] = []

    def __call__(
        self,
        launch: int,
        month: str,
        recipe: str,
        predictions: Sequence[Mapping[str, Any]],
    ) -> Sequence[Mapping[str, Any]]:
        self.calls += 1
        self.requests.append((launch, month, recipe))
        return self.callback(launch, month, recipe, predictions)


def _calendar_months() -> list[str]:
    months: list[str] = []
    seen: set[str] = set()
    for row in launch_month_mapping():
        month = str(row["scoring_month"])
        if month not in seen:
            seen.add(month)
            months.append(month)
    return months


def _active_launches(month: str) -> tuple[int, ...]:
    return tuple(
        sorted({int(row["launch"]) for row in launch_month_mapping() if str(row["scoring_month"]) == month})
    )


def _bps(value: Decimal, denominator: Decimal) -> float | None:
    if denominator == 0:
        return None
    return float((value / denominator) * Decimal("10000"))


def _attach_value_bps(metrics: dict[str, Any], eligible: Mapping[str, Any]) -> dict[str, Any]:
    value = dict(metrics["value_b_minus_a"])
    resolved_upb = Decimal(str(eligible["upb_resolved"]))
    full_upb = Decimal(str(eligible["upb_eligible"]))
    value["bps_resolved"] = _bps(Decimal(str(value["contrast_resolved"])), resolved_upb)
    value["bps_lower"] = _bps(Decimal(str(value["contrast_lower"])), full_upb)
    value["bps_upper"] = _bps(Decimal(str(value["contrast_upper"])), full_upb)
    metrics = dict(metrics)
    metrics["value_b_minus_a"] = value
    added_n = int(metrics["groups"]["added"]["n_eligible"])
    dropped_n = int(metrics["groups"]["dropped"]["n_eligible"])
    metrics["mean_added_upb"] = None if added_n == 0 else format_decimal(
        Decimal(str(metrics["added_upb"])) / Decimal(added_n)
    )
    metrics["mean_dropped_upb"] = None if dropped_n == 0 else format_decimal(
        Decimal(str(metrics["dropped_upb"])) / Decimal(dropped_n)
    )
    return metrics


def _empty_h6() -> dict[str, Any]:
    return {
        "near_n": 0,
        "far_n": 0,
        "near_upb": Decimal("0"),
        "far_upb": Decimal("0"),
        "near_switch_n": 0,
        "far_switch_n": 0,
        "near_switch_upb": Decimal("0"),
        "far_switch_upb": Decimal("0"),
        "near_below_n": 0,
        "near_above_n": 0,
        "near_below_events": 0,
        "near_above_events": 0,
        "near_below_resolved": 0,
        "near_above_resolved": 0,
        "near_unresolved": 0,
        "p_sum_a": 0.0,
        "p_sum_b": 0.0,
        "p_upb_a": Decimal("0"),
        "p_upb_b": Decimal("0"),
        "resolved_n": 0,
        "resolved_upb": Decimal("0"),
        "event_n": 0,
        "event_upb": Decimal("0"),
        "unresolved_n": 0,
        "unresolved_upb": Decimal("0"),
        "abs_p_move_sum": 0.0,
        "n_compared": 0,
    }


def _accumulate_h6(
    bucket: dict[str, Any],
    *,
    left_rows: Mapping[str, Mapping[str, Any]],
    right_rows: Mapping[str, Mapping[str, Any]],
    policy_id: str,
    outcomes: Mapping[tuple[str, str], OutcomeRecord],
    month: str,
) -> None:
    flag = POLICY_FLAGS[policy_id]
    for loan_id, row_a in left_rows.items():
        row_b = right_rows[loan_id]
        upb = row_a["entry_upb"]
        p_a = float(row_a["predicted_probability"])
        near = NEAR_BAND_LOW <= Decimal(str(p_a)) <= NEAR_BAND_HIGH
        switched = bool(row_a[flag]) != bool(row_b[flag])
        outcome = outcomes[(loan_id, month)]
        bucket["n_compared"] += 1
        bucket["abs_p_move_sum"] += abs(float(row_b["predicted_probability"]) - p_a)
        if near:
            bucket["near_n"] += 1
            bucket["near_upb"] += upb
            if switched:
                bucket["near_switch_n"] += 1
                bucket["near_switch_upb"] += upb
            if outcome.outcome_state == "U":
                bucket["near_unresolved"] += 1
            elif p_a < float(TAU_DECLARED):
                bucket["near_below_n"] += 1
                bucket["near_below_resolved"] += 1
                if outcome.outcome_state == "E":
                    bucket["near_below_events"] += 1
            else:
                bucket["near_above_n"] += 1
                bucket["near_above_resolved"] += 1
                if outcome.outcome_state == "E":
                    bucket["near_above_events"] += 1
        else:
            bucket["far_n"] += 1
            bucket["far_upb"] += upb
            if switched:
                bucket["far_switch_n"] += 1
                bucket["far_switch_upb"] += upb
        if outcome.outcome_state == "U":
            bucket["unresolved_n"] += 1
            bucket["unresolved_upb"] += upb
        else:
            bucket["resolved_n"] += 1
            bucket["resolved_upb"] += upb
            bucket["p_sum_a"] += p_a
            bucket["p_sum_b"] += float(row_b["predicted_probability"])
            bucket["p_upb_a"] += Decimal(str(p_a)) * upb
            bucket["p_upb_b"] += Decimal(str(row_b["predicted_probability"])) * upb
            if outcome.outcome_state == "E":
                bucket["event_n"] += 1
                bucket["event_upb"] += upb


def _merge_h6(target: dict[str, Any], source: Mapping[str, Any]) -> None:
    for key, value in source.items():
        target[key] += value


def _finalize_h6(bucket: Mapping[str, Any]) -> dict[str, Any]:
    switched_upb = bucket["near_switch_upb"] + bucket["far_switch_upb"]
    return {
        "near_n": bucket["near_n"],
        "far_n": bucket["far_n"],
        "near_upb": format_decimal(bucket["near_upb"]),
        "far_upb": format_decimal(bucket["far_upb"]),
        "near_switch_n": bucket["near_switch_n"],
        "far_switch_n": bucket["far_switch_n"],
        "near_switch_upb": format_decimal(bucket["near_switch_upb"]),
        "far_switch_upb": format_decimal(bucket["far_switch_upb"]),
        "near_switch_rate": None if bucket["near_n"] == 0 else bucket["near_switch_n"] / bucket["near_n"],
        "far_switch_rate": None if bucket["far_n"] == 0 else bucket["far_switch_n"] / bucket["far_n"],
        "near_share_of_switched_upb": None if switched_upb == 0 else float(bucket["near_switch_upb"] / switched_upb),
        "near_below_resolved": bucket["near_below_resolved"],
        "near_above_resolved": bucket["near_above_resolved"],
        "near_below_events": bucket["near_below_events"],
        "near_above_events": bucket["near_above_events"],
        "near_unresolved": bucket["near_unresolved"],
        "common_resolved_mean_p_a": None if bucket["resolved_n"] == 0 else bucket["p_sum_a"] / bucket["resolved_n"],
        "common_resolved_mean_p_b": None if bucket["resolved_n"] == 0 else bucket["p_sum_b"] / bucket["resolved_n"],
        "common_resolved_mean_p_upb_a": None
        if bucket["resolved_upb"] == 0
        else float(bucket["p_upb_a"] / bucket["resolved_upb"]),
        "common_resolved_mean_p_upb_b": None
        if bucket["resolved_upb"] == 0
        else float(bucket["p_upb_b"] / bucket["resolved_upb"]),
        "common_resolved_incidence_count": None
        if bucket["resolved_n"] == 0
        else bucket["event_n"] / bucket["resolved_n"],
        "common_resolved_incidence_upb": None
        if bucket["resolved_upb"] == 0
        else float(bucket["event_upb"] / bucket["resolved_upb"]),
        "unresolved_n": bucket["unresolved_n"],
        "unresolved_upb": format_decimal(bucket["unresolved_upb"]),
        "abs_probability_movement_mean": None
        if bucket["n_compared"] == 0
        else bucket["abs_p_move_sum"] / bucket["n_compared"],
    }


def _base_decomposition(metrics: Mapping[str, Any]) -> dict[str, Any]:
    groups = metrics["groups"]
    added_resolved = Decimal(str(groups["added"]["upb_events"])) + Decimal(str(groups["added"]["upb_negatives"]))
    dropped_resolved = Decimal(str(groups["dropped"]["upb_events"])) + Decimal(str(groups["dropped"]["upb_negatives"]))
    net_resolved = added_resolved - dropped_resolved
    net_event = Decimal(str(groups["added"]["upb_events"])) - Decimal(str(groups["dropped"]["upb_events"]))
    reconstructed = PAYOFF_SCALE * (TAU_DECLARED * net_resolved - net_event)
    observed = Decimal(str(metrics["value_b_minus_a"]["contrast_resolved"]))
    return {
        "net_resolved_upb": format_decimal(net_resolved),
        "net_event_upb": format_decimal(net_event),
        "reconstructed": format_decimal(reconstructed),
        "observed": format_decimal(observed),
        "identity_holds": reconstructed == observed,
    }


def evaluate_verified_membership(
    *,
    stage_dir,
    expected_config_digest: str,
    expected_seal_digest: str,
    expected_inventory_digest: str,
    expected_summary_digest: str,
    expected_upstream_pins: Mapping[str, str],
    outcomes: AssessmentCallback,
    expected_policy_digest: str | None = None,
    policy_path=None,
    require_live_pins: bool = False,
    expected_joins: int | None = None,
    expected_keys_by_month: Mapping[str, Sequence[tuple[str, str]]] | None = None,
) -> dict[str, Any]:
    spy = outcomes if isinstance(outcomes, OutcomeSpy) else OutcomeSpy(outcomes)
    try:
        verified = verify_membership_stage(
            out_dir=stage_dir,
            expected_config_digest=expected_config_digest,
            expected_seal_digest=expected_seal_digest,
            expected_inventory_digest=expected_inventory_digest,
            expected_summary_digest=expected_summary_digest,
            expected_upstream_pins=dict(expected_upstream_pins),
            expected_policy_digest=expected_policy_digest,
            policy_path=policy_path,
        )
        def _pre_months():
            for month in _calendar_months():
                rows = consume_verified_partition(verified, month)
                if expected_keys_by_month is not None:
                    expected = {(loan, decision) for loan, decision in expected_keys_by_month[month]}
                    observed = {(str(row["loan_identifier"]), str(row["decision_month"])) for row in rows}
                    if observed != expected:
                        raise SealError("sealed membership coverage does not match the independent eligible keys")
                yield month, rows

        pre_outcome = reconcile_pre_outcome(_pre_months(), require_live_pins=require_live_pins)
    except (SealError, IntegrityError, EvaluationError, MembershipEvalError):
        if spy.calls != 0:
            raise EvaluationError("outcome callback ran before verification completed")
        raise
    return _evaluate_after_verification(
        verified,
        spy,
        pre_outcome=pre_outcome,
        expected_joins=expected_joins,
        require_live_pins=require_live_pins,
    )


def _share_outcomes(
    shared: dict[tuple[str, str], OutcomeRecord],
    records: Sequence[Mapping[str, Any] | OutcomeRecord],
    expected_keys: Sequence[tuple[str, str]],
) -> dict[tuple[str, str], OutcomeRecord]:
    bound = bind_outcomes(expected_keys, records)
    for key, record in bound.items():
        previous = shared.get(key)
        if previous is None:
            shared[key] = record
        elif (
            previous.outcome_state != record.outcome_state
            or previous.binary_label != record.binary_label
        ):
            raise EvaluationError("shared outcome label changed across overlapping uses")
    return {key: shared[key] for key in expected_keys}


def _evaluate_after_verification(
    verified: VerifiedMembership,
    spy: OutcomeSpy,
    *,
    pre_outcome: dict[str, Any],
    expected_joins: int | None,
    require_live_pins: bool,
) -> dict[str, Any]:
    if spy.calls != 0:
        raise EvaluationError("outcome callback ran before verification completed")
    if pre_outcome.get("outcome_calls") != 0:
        raise EvaluationError("pre-outcome reconciliation opened outcomes")
    control_store: dict[tuple[Any, ...], list] = {}
    maintenance_store: dict[tuple[Any, ...], list] = {}
    year_store: dict[tuple[Any, ...], list] = {}
    h6_store: dict[tuple[Any, ...], dict[str, Any]] = {}
    monthly_reports: list[dict[str, Any]] = []
    peak_partition_rows = 0
    peak_outcome_rows = 0
    peak_live_keys = 0
    months_consumed = 0
    launch_support: dict[int, dict[str, int]] = {
        launch: {"eligible": 0, "events": 0, "negatives": 0, "unresolved": 0} for launch in (2008, 2010, 2013, 2016)
    }
    unique_maintenance: dict[str, str] = {}
    for month in _calendar_months():
        rows = consume_verified_partition(verified, month)
        parsed_rows = tuple(parse_compact_row(row) for row in rows)
        indexed = index_month(parsed_rows)
        peak_partition_rows = max(peak_partition_rows, len(parsed_rows))
        month_shared: dict[tuple[str, str], OutcomeRecord] = {}
        month_report: dict[str, Any] = {"decision_month": month, "units": []}
        for launch in _active_launches(month):
            bucket = maintenance_store if not is_control_month(launch, month) else control_store
            for recipe in PRIMARY_ALIASES:
                predictions = assessment_predictions(rows, launch=launch, recipe=recipe)
                raw_outcomes = spy(launch, month, recipe, predictions)
                keys = tuple(
                    (loan_id, month)
                    for loan_id in indexed[(launch, recipe, "F")]
                )
                bound = _share_outcomes(month_shared, raw_outcomes, keys)
                peak_outcome_rows = max(peak_outcome_rows, len(bound))
                peak_live_keys = max(peak_live_keys, len(keys))
                if not is_control_month(launch, month) and recipe == PRIMARY_ALIASES[0]:
                    for loan_id, _ in keys:
                        state = bound[(loan_id, month)].outcome_state
                        launch_support[launch]["eligible"] += 1
                        if state == "E":
                            launch_support[launch]["events"] += 1
                        elif state == "N":
                            launch_support[launch]["negatives"] += 1
                        else:
                            launch_support[launch]["unresolved"] += 1
                        previous = unique_maintenance.get(loan_id)
                        if previous is None:
                            unique_maintenance[loan_id] = state
                        elif previous != state:
                            raise EvaluationError("maintenance label changed across overlapping launches")
                for policy_id in LOGICAL_POLICIES:
                    for scenario_id in SCENARIO_IDS:
                        arms: dict[str, tuple] = {}
                        for strategy in STRATEGIES:
                            arms[strategy] = tuple(
                                decision_from_compact(indexed[(launch, recipe, strategy)][loan_id], policy_id=policy_id, scenario_id=scenario_id)
                                for loan_id in indexed[(launch, recipe, strategy)]
                            )
                        unit = {
                            "launch": launch,
                            "recipe": recipe,
                            "policy_id": policy_id,
                            "scenario_id": scenario_id,
                            "pairs": {},
                        }
                        for pair in ORDERED_PAIRS:
                            left, right = pair
                            if scenario_id == PRIMARY_SCENARIO_ID and not is_control_month(launch, month):
                                h6_key = (launch, recipe, policy_id, pair)
                                month_h6 = _empty_h6()
                                _accumulate_h6(
                                    month_h6,
                                    left_rows=indexed[(launch, recipe, left)],
                                    right_rows=indexed[(launch, recipe, right)],
                                    policy_id=policy_id,
                                    outcomes=bound,
                                    month=month,
                                )
                                target = h6_store.setdefault(h6_key, _empty_h6())
                                _merge_h6(target, month_h6)
                            stats = accumulate_month(
                                decisions_a=arms[left],
                                decisions_b=arms[right],
                                outcomes=bound,
                            )
                            key = (launch, recipe, policy_id, pair, scenario_id)
                            bucket.setdefault(key, []).append(stats)
                            if not is_control_month(launch, month):
                                year_store.setdefault(key + (int(month[:4]),), []).append(stats)
                            pair_metrics = _attach_value_bps(
                                finalize_pair(stats[2], stats[0], stats[1]),
                                stats[3].to_dict(),
                            )
                            if scenario_id == PRIMARY_SCENARIO_ID:
                                pair_metrics["base_decomposition"] = _base_decomposition(pair_metrics)
                                if not pair_metrics["base_decomposition"]["identity_holds"]:
                                    raise EvaluationError("base value decomposition identity failed")
                            unit["pairs"][f"{left}_{right}"] = {
                                "arm_a": finalize_arm(stats[0], stats[3]),
                                "arm_b": finalize_arm(stats[1], stats[3]),
                                "pair": pair_metrics,
                            }
                        month_report["units"].append(unit)
                del bound
                del raw_outcomes
        monthly_reports.append(month_report)
        months_consumed += 1
        del parsed_rows
        del indexed
        del rows
        del month_shared
    recheck_membership_stage(verified)
    if expected_joins is not None and spy.calls != expected_joins:
        raise EvaluationError("delayed assessment call count does not match the authorized join count")
    if require_live_pins:
        _assert_live_maintenance(launch_support, unique_maintenance)
    return {
        "evaluation_version": EVALUATION_VERSION,
        "rescored": False,
        "reselected": False,
        "refitted": False,
        "outcome_calls": spy.calls,
        "pre_outcome": pre_outcome,
        "monthly": monthly_reports,
        "maintenance": _finalize_stores(maintenance_store),
        "controls": _finalize_stores(control_store),
        "calendar_year": _finalize_year_stores(year_store),
        "h6": [
            {
                "launch": launch,
                "recipe": recipe,
                "policy_id": policy_id,
                "pair": f"{pair[0]}_{pair[1]}",
                **_finalize_h6(bucket),
            }
            for (launch, recipe, policy_id, pair), bucket in sorted(h6_store.items())
        ],
        "launch_maintenance_support": {
            str(launch): {
                **counts,
                "resolved": counts["events"] + counts["negatives"],
            }
            for launch, counts in launch_support.items()
        },
        "unique_maintenance": {
            "n_loans": len(unique_maintenance),
            "n_events": sum(1 for state in unique_maintenance.values() if state == "E"),
            "n_negatives": sum(1 for state in unique_maintenance.values() if state == "N"),
            "n_unresolved": sum(1 for state in unique_maintenance.values() if state == "U"),
        },
        "memory": {
            "peak_partition_rows": peak_partition_rows,
            "peak_outcome_rows": peak_outcome_rows,
            "peak_live_keys": peak_live_keys,
            "months_consumed": months_consumed,
            "bound": MEMORY_BOUND,
        },
        "identities": {
            "config_digest": verified.config_digest,
            "seal_digest": verified.seal_digest,
            "inventory_digest": verified.inventory_digest,
            "summary_digest": verified.summary_digest,
        },
    }


def _assert_live_maintenance(launch_support: Mapping[int, Mapping[str, int]], unique_maintenance: Mapping[str, str]) -> None:
    from credit_risk.portfolio_decisioning.m44_contract import LIVE_EXPECTED_MAINTENANCE, LIVE_M3_MAINTENANCE_SUPPORT

    for launch, expected in LIVE_M3_MAINTENANCE_SUPPORT.items():
        observed = launch_support[launch]
        resolved = observed["events"] + observed["negatives"]
        if (
            observed["eligible"] != expected["eligible"]
            or resolved != expected["resolved"]
            or observed["events"] != expected["events"]
            or observed["unresolved"] != expected["unresolved"]
        ):
            raise EvaluationError("launch maintenance support does not match M3 public v0.2")
    if len(unique_maintenance) != LIVE_EXPECTED_MAINTENANCE["n_unique_maintenance_loans"]:
        raise EvaluationError("unique maintenance loan count does not match the independent expectation")
    n_e = sum(1 for state in unique_maintenance.values() if state == "E")
    n_n = sum(1 for state in unique_maintenance.values() if state == "N")
    n_u = sum(1 for state in unique_maintenance.values() if state == "U")
    if (
        n_e != LIVE_EXPECTED_MAINTENANCE["n_events"]
        or n_n != LIVE_EXPECTED_MAINTENANCE["n_negatives"]
        or n_u != LIVE_EXPECTED_MAINTENANCE["n_unresolved"]
    ):
        raise EvaluationError("unique maintenance label counts do not match the independent expectation")


def _finalize_stores(store: Mapping[tuple[Any, ...], list]) -> list[dict[str, Any]]:
    rows = []
    for key, months in store.items():
        launch, recipe, policy_id, pair, scenario_id = key
        pooled = pool_pair_months(months)
        metrics = _attach_value_bps(finalize_pair(pooled[2], pooled[0], pooled[1]), pooled[3].to_dict())
        if scenario_id == PRIMARY_SCENARIO_ID:
            metrics["base_decomposition"] = _base_decomposition(metrics)
        rows.append(
            {
                "launch": launch,
                "recipe": recipe,
                "policy_id": policy_id,
                "pair": f"{pair[0]}_{pair[1]}",
                "scenario_id": scenario_id,
                "n_months": len(months),
                "arm_a": finalize_arm(pooled[0], pooled[3]),
                "arm_b": finalize_arm(pooled[1], pooled[3]),
                "metrics": metrics,
                "eligible_cell": pooled[3].to_dict(),
                "group_cells": {name: pooled[2].groups[name].to_dict() for name in pooled[2].groups},
            }
        )
    rows.sort(key=lambda item: (item["launch"], item["recipe"], item["policy_id"], item["pair"], item["scenario_id"]))
    return rows


def _finalize_year_stores(store: Mapping[tuple[Any, ...], list]) -> list[dict[str, Any]]:
    rows = []
    for key, months in store.items():
        launch, recipe, policy_id, pair, scenario_id, year = key
        pooled = pool_pair_months(months)
        metrics = _attach_value_bps(finalize_pair(pooled[2], pooled[0], pooled[1]), pooled[3].to_dict())
        rows.append(
            {
                "launch": launch,
                "recipe": recipe,
                "policy_id": policy_id,
                "pair": f"{pair[0]}_{pair[1]}",
                "scenario_id": scenario_id,
                "calendar_year": year,
                "n_months": len(months),
                "metrics": metrics,
            }
        )
    rows.sort(
        key=lambda item: (
            item["launch"],
            item["recipe"],
            item["policy_id"],
            item["pair"],
            item["scenario_id"],
            item["calendar_year"],
        )
    )
    return rows


def evaluate_or_withhold(**kwargs: Any) -> dict[str, Any]:
    spy = kwargs.get("outcomes")
    calls_before = spy.calls if isinstance(spy, OutcomeSpy) else 0
    try:
        return evaluate_verified_membership(**kwargs)
    except (SealError, EvaluationError, IntegrityError, MembershipEvalError) as exc:
        calls = spy.calls if isinstance(spy, OutcomeSpy) else None
        if calls_before == 0 and isinstance(spy, OutcomeSpy) and spy.calls != 0:
            return {"status": "WITHHELD", "reason": "outcome callback ran before verification completed", "results": None, "outcome_calls": spy.calls}
        return {"status": "WITHHELD", "reason": str(exc), "results": None, "outcome_calls": calls}


_ = (ALIAS_FAMILY,)
