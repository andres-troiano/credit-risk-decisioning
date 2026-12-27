"""M4.1 delayed evaluation of a verified decision seal.

The evaluator verifies sealed content and coverage before the first outcome
callback, consumes verified bytes, and withholds results on failure.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from credit_risk.portfolio_decisioning.m41_calendar import is_maintenance_month
from credit_risk.portfolio_decisioning.m41_contract import (
    EVALUATION_VERSION,
    MEMORY_BOUND,
    ORDERED_PAIRS,
    POLICIES,
    PRIMARY_ALIASES,
    STRATEGIES,
    DecisionRecord,
    IntegrityError,
    OutcomeRecord,
)
from credit_risk.portfolio_decisioning.m41_metrics import (
    ArmStats,
    EvaluationError,
    GroupStats,
    PairMonthStats,
    accumulate_month,
    bind_outcomes,
    finalize_arm,
    finalize_pair,
    pool_pair_months,
    revalue_selection,
)
from credit_risk.portfolio_decisioning.m41_seal import (
    SealError,
    VerifiedDecisions,
    recheck_decision_seal,
    verify_decision_seal,
)
from credit_risk.portfolio_decisioning.m41_select import parse_candidate
from credit_risk.portfolio_decisioning.m41_contract import parse_payoff, parse_upb


OutcomeCallback = Callable[[str], Sequence[Mapping[str, Any] | OutcomeRecord]]


class OutcomeSpy:
    def __init__(self, callback: OutcomeCallback) -> None:
        self.callback = callback
        self.calls = 0
        self.months: list[str] = []

    def __call__(self, month: str) -> Sequence[Mapping[str, Any] | OutcomeRecord]:
        self.calls += 1
        self.months.append(month)
        return self.callback(month)


def _decision_from_row(row: Mapping[str, Any]) -> DecisionRecord:
    candidate = parse_candidate(row)
    return DecisionRecord(
        candidate=candidate,
        policy_id=str(row["policy_id"]),
        selected=bool(row["selected"]) if not isinstance(row["selected"], str) else str(row["selected"]).lower() == "true",
        quota_k=None if row.get("quota_k") in {None, ""} else int(row["quota_k"]),
        boundary_tie=bool(row["boundary_tie"])
        if not isinstance(row["boundary_tie"], str)
        else str(row["boundary_tie"]).lower() == "true",
        safeguard_probability_tie=bool(row["safeguard_probability_tie"])
        if not isinstance(row["safeguard_probability_tie"], str)
        else str(row["safeguard_probability_tie"]).lower() == "true",
        scenario_id=str(row["scenario_id"]),
        gain=parse_payoff(row["gain"], "gain"),
        loss=parse_payoff(row["loss"], "loss"),
        near_band=bool(row["near_band"]) if not isinstance(row["near_band"], str) else str(row["near_band"]).lower() == "true",
        below_tau=bool(row["below_tau"]) if not isinstance(row["below_tau"], str) else str(row["below_tau"]).lower() == "true",
        control_month=bool(row["control_month"])
        if not isinstance(row["control_month"], str)
        else str(row["control_month"]).lower() == "true",
        carry_forward=bool(row["carry_forward"])
        if not isinstance(row["carry_forward"], str)
        else str(row["carry_forward"]).lower() == "true",
        contract_version=str(row["contract_version"]),
        policy_tau=float(row["policy_tau"]),
        policy_q=float(row["policy_q"]),
    )


def _parse_partition(data: bytes) -> tuple[DecisionRecord, ...]:
    try:
        payload = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvaluationError("verified partition is not valid JSON") from exc
    if not isinstance(payload, list):
        raise EvaluationError("verified partition must be a list of decision rows")
    return tuple(_decision_from_row(row) for row in payload)


def _coverage_keys(decisions: Sequence[DecisionRecord], month: str) -> tuple[tuple[str, str], ...]:
    keys: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    units: dict[tuple[Any, ...], set[str]] = {}
    seen_unit_keys: set[tuple[Any, ...]] = set()
    for item in decisions:
        if item.candidate.decision_month != month:
            raise EvaluationError("sealed decision month does not match the partition")
        key = item.candidate.key()
        if key not in seen:
            seen.add(key)
            keys.append(key)
        unit = (
            item.candidate.launch,
            item.candidate.recipe,
            item.candidate.strategy,
            item.policy_id,
        )
        unit_key = unit + (item.candidate.loan_identifier,)
        if unit_key in seen_unit_keys:
            raise EvaluationError("sealed decision key is duplicated")
        seen_unit_keys.add(unit_key)
        units.setdefault(unit, set()).add(item.candidate.loan_identifier)
    expected_units = set()
    launches = sorted({item.candidate.launch for item in decisions})
    for launch in launches:
        for recipe in PRIMARY_ALIASES:
            for strategy in STRATEGIES:
                for policy in POLICIES:
                    expected_units.add((launch, recipe, strategy, policy))
    if set(units) != expected_units:
        raise EvaluationError("sealed partition coverage is incomplete")
    loan_ids = {key[0] for key in keys}
    for unit, observed in units.items():
        if observed != loan_ids:
            raise EvaluationError("sealed unit coverage does not match the monthly eligible keys")
    return tuple(keys)


class EvalMemory:
    def __init__(self) -> None:
        self.peak_partition_rows = 0
        self.peak_outcome_rows = 0
        self.peak_live_keys = 0
        self.months_consumed = 0

    def observe(self, n_decisions: int, n_outcomes: int, n_keys: int) -> None:
        self.peak_partition_rows = max(self.peak_partition_rows, n_decisions)
        self.peak_outcome_rows = max(self.peak_outcome_rows, n_outcomes)
        self.peak_live_keys = max(self.peak_live_keys, n_keys)
        self.months_consumed += 1


def evaluate_verified_decisions(
    *,
    out_dir: Path,
    expected_config_digest: str,
    expected_seal_digest: str,
    expected_inventory_digest: str,
    expected_upstream_pins: Mapping[str, str],
    outcomes: OutcomeCallback,
) -> dict[str, Any]:
    spy = outcomes if isinstance(outcomes, OutcomeSpy) else OutcomeSpy(outcomes)
    try:
        verified = verify_decision_seal(
            out_dir=out_dir,
            expected_config_digest=expected_config_digest,
            expected_seal_digest=expected_seal_digest,
            expected_inventory_digest=expected_inventory_digest,
            expected_upstream_pins=expected_upstream_pins,
        )
    except (SealError, IntegrityError, EvaluationError):
        if spy.calls != 0:
            raise EvaluationError("outcome callback ran before verification completed")
        raise
    return _evaluate_after_verification(verified, spy)


def _evaluate_after_verification(verified: VerifiedDecisions, spy: OutcomeSpy) -> dict[str, Any]:
    if spy.calls != 0:
        raise EvaluationError("outcome callback ran before verification completed")
    memory = EvalMemory()
    control_store: dict[tuple[Any, ...], list] = {}
    maintenance_store: dict[tuple[Any, ...], list] = {}
    monthly_reports: list[dict[str, Any]] = []
    for item in verified.inventory:
        month = str(item["decision_month"])
        data = verified.partition_bytes[month]
        decisions = _parse_partition(data)
        keys = _coverage_keys(decisions, month)
        raw_outcomes = spy(month)
        bound = bind_outcomes(keys, raw_outcomes)
        memory.observe(len(decisions), len(bound), len(keys))
        month_report = _evaluate_month(month, decisions, bound, control_store, maintenance_store)
        monthly_reports.append(month_report)
        del decisions
        del bound
        del raw_outcomes
        del data
    recheck_decision_seal(verified)
    pooled = _finalize_stores(maintenance_store)
    controls = _finalize_stores(control_store)
    return {
        "evaluation_version": EVALUATION_VERSION,
        "rescored": False,
        "reselected": False,
        "outcome_calls": spy.calls,
        "monthly": monthly_reports,
        "maintenance": pooled,
        "controls": controls,
        "memory": {
            "peak_partition_rows": memory.peak_partition_rows,
            "peak_outcome_rows": memory.peak_outcome_rows,
            "peak_live_keys": memory.peak_live_keys,
            "months_consumed": memory.months_consumed,
            "bound": MEMORY_BOUND,
        },
    }


def _evaluate_month(
    month: str,
    decisions: Sequence[DecisionRecord],
    outcomes: Mapping[tuple[str, str], OutcomeRecord],
    control_store: dict[tuple[Any, ...], list],
    maintenance_store: dict[tuple[Any, ...], list],
) -> dict[str, Any]:
    report: dict[str, Any] = {"decision_month": month, "units": []}
    launches = sorted({item.candidate.launch for item in decisions})
    for launch in launches:
        bucket = maintenance_store if is_maintenance_month(launch, month) else control_store
        for recipe in PRIMARY_ALIASES:
            for policy_id in POLICIES:
                arms: dict[str, tuple[DecisionRecord, ...]] = {}
                for strategy in STRATEGIES:
                    arms[strategy] = tuple(
                        item
                        for item in decisions
                        if item.candidate.launch == launch
                        and item.candidate.recipe == recipe
                        and item.candidate.strategy == strategy
                        and item.policy_id == policy_id
                    )
                unit = {"launch": launch, "recipe": recipe, "policy_id": policy_id, "pairs": {}}
                pair_stats = {}
                for pair in ORDERED_PAIRS:
                    left, right = pair
                    stats = accumulate_month(
                        decisions_a=arms[left],
                        decisions_b=arms[right],
                        outcomes=outcomes,
                    )
                    pair_stats[pair] = stats
                    key = (launch, recipe, policy_id, pair)
                    bucket.setdefault(key, []).append(stats)
                    unit["pairs"][f"{left}_{right}"] = {
                        "arm_a": finalize_arm(stats[0], stats[3]),
                        "arm_b": finalize_arm(stats[1], stats[3]),
                        "pair": finalize_pair(stats[2], stats[0], stats[1]),
                    }
                report["units"].append(unit)
                del pair_stats
    return report


def _finalize_stores(store: Mapping[tuple[Any, ...], list]) -> list[dict[str, Any]]:
    rows = []
    for key, months in store.items():
        launch, recipe, policy_id, pair = key
        pooled = pool_pair_months(months)
        rows.append(
            {
                "launch": launch,
                "recipe": recipe,
                "policy_id": policy_id,
                "pair": f"{pair[0]}_{pair[1]}",
                "n_months": len(months),
                "arm_a": finalize_arm(pooled[0], pooled[3]),
                "arm_b": finalize_arm(pooled[1], pooled[3]),
                "metrics": finalize_pair(pooled[2], pooled[0], pooled[1]),
            }
        )
    rows.sort(key=lambda item: (item["launch"], item["recipe"], item["policy_id"], item["pair"]))
    return rows


def evaluate_or_withhold(**kwargs: Any) -> dict[str, Any]:
    try:
        return evaluate_verified_decisions(**kwargs)
    except (SealError, EvaluationError, IntegrityError) as exc:
        return {"status": "WITHHELD", "reason": str(exc), "results": None}


_ = (ArmStats, GroupStats, PairMonthStats, parse_upb, revalue_selection)
