"""Outcome-free membership consumption and pre-outcome reconciliation.

Policy flags and exact UPB are read from the sealed compact rows. This module
does not recompute selection.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any

from credit_risk.temporal_robustness.m31_access import is_control_month
from credit_risk.temporal_robustness.m31_contract import ALIAS_FAMILY, PRIMARY_ALIASES, STRATEGIES
from credit_risk.portfolio_decisioning.m41_contract import (
    CONTRACT_VERSION as M41_CONTRACT_VERSION,
    CandidateRecord,
    DecisionRecord,
    IntegrityError,
    canonical_loan_key,
    format_decimal,
    membership_group,
    parse_upb,
    require_finite_margin,
    require_saved_probability,
)
from credit_risk.portfolio_decisioning.m43_membership import control_cell_reach, parse_flag, serialize_bucket, empty_switch_bucket, accumulate_pair_switches
from credit_risk.portfolio_decisioning.m43_contract import frozen_policy
from credit_risk.portfolio_decisioning.m44_contract import LOGICAL_POLICIES, POLICY_FLAGS, SCENARIO_COEFFICIENTS
from credit_risk.analytical_dataset.m13_calendar import launch_month_mapping


class MembershipEvalError(IntegrityError):
    """Safe membership-evaluation failure. Messages never include row contents."""


def _active_launches(month: str) -> tuple[int, ...]:
    return tuple(
        sorted({int(row["launch"]) for row in launch_month_mapping() if str(row["scoring_month"]) == month})
    )


def parse_compact_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "loan_identifier": canonical_loan_key(row["loan_identifier"]),
        "decision_month": str(row["decision_month"]),
        "launch": int(row["launch"]),
        "family": str(row["family"]),
        "specification": str(row["specification"]),
        "recipe": str(row["recipe"]),
        "strategy": str(row["strategy"]),
        "scheduled_update": int(row["scheduled_update"]),
        "effective_base_update": int(row["effective_base_update"]),
        "effective_mapping_update": int(row["effective_mapping_update"]),
        "raw_margin": require_finite_margin(row["raw_margin"]),
        "predicted_probability": require_saved_probability(row["predicted_probability"]),
        "entry_upb": parse_upb(row["entry_upb"]),
        "safeguard_version": str(row["safeguard_version"]),
        "selected_absolute": parse_flag(row["selected_absolute"]),
        "selected_fixed_share": parse_flag(row["selected_fixed_share"]),
        "quota_k": None if row.get("quota_k") in {None, ""} else int(row["quota_k"]),
        "boundary_tie": parse_flag(row["boundary_tie"]),
        "safeguard_probability_tie": parse_flag(row["safeguard_probability_tie"]),
        "near_band": parse_flag(row["near_band"]),
        "below_tau": parse_flag(row["below_tau"]),
        "control_month": parse_flag(row["control_month"]),
        "carry_forward": parse_flag(row["carry_forward"]),
        "maintenance_month": parse_flag(row["maintenance_month"]),
    }


def decision_from_compact(row: Mapping[str, Any], *, policy_id: str, scenario_id: str) -> DecisionRecord:
    parsed = row if "entry_upb" in row and not isinstance(row.get("entry_upb"), str) else parse_compact_row(row)
    if policy_id not in POLICY_FLAGS:
        raise MembershipEvalError("policy is not declared")
    if scenario_id not in SCENARIO_COEFFICIENTS:
        raise MembershipEvalError("payoff scenario is not declared")
    gain_per_upb, loss_per_upb = SCENARIO_COEFFICIENTS[scenario_id]
    upb = parsed["entry_upb"]
    candidate = CandidateRecord(
        loan_identifier=parsed["loan_identifier"],
        decision_month=parsed["decision_month"],
        launch=parsed["launch"],
        family=parsed["family"],
        specification=parsed["specification"],
        recipe=parsed["recipe"],
        strategy=parsed["strategy"],
        scheduled_update=parsed["scheduled_update"],
        effective_base_update=parsed["effective_base_update"],
        effective_mapping_update=parsed["effective_mapping_update"],
        oriented_margin=parsed["raw_margin"],
        predicted_probability=parsed["predicted_probability"],
        entry_upb=upb,
        safeguard_version=parsed["safeguard_version"],
    )
    selected = bool(parsed[POLICY_FLAGS[policy_id]])
    return DecisionRecord(
        candidate=candidate,
        policy_id=policy_id,
        selected=selected,
        quota_k=parsed["quota_k"],
        boundary_tie=parsed["boundary_tie"],
        safeguard_probability_tie=parsed["safeguard_probability_tie"],
        scenario_id=scenario_id,
        gain=gain_per_upb * upb,
        loss=loss_per_upb * upb,
        near_band=parsed["near_band"],
        below_tau=parsed["below_tau"],
        control_month=parsed["control_month"],
        carry_forward=parsed["carry_forward"],
        contract_version=M41_CONTRACT_VERSION,
        policy_tau=0.0093,
        policy_q=0.80,
    )


def assessment_predictions(rows: Sequence[Mapping[str, Any]], *, launch: int, recipe: str) -> tuple[dict[str, Any], ...]:
    selected = [
        row
        for row in rows
        if int(row["launch"]) == launch and str(row["recipe"]) == recipe
    ]
    if not selected:
        raise MembershipEvalError("verified membership is missing the requested unit")
    family = ALIAS_FAMILY[recipe]
    if {str(row["family"]) for row in selected} != {family}:
        raise MembershipEvalError("membership family does not match the recipe")
    if {str(row["strategy"]) for row in selected} != set(STRATEGIES):
        raise MembershipEvalError("membership is missing a declared strategy")
    return tuple(
        {
            "loan_identifier": str(row["loan_identifier"]),
            "decision_month": str(row["decision_month"]),
            "launch": int(row["launch"]),
            "scoring_month": str(row["decision_month"]),
            "family": family,
            "strategy": str(row["strategy"]),
            "predicted_probability": row["predicted_probability"],
        }
        for row in selected
    )


def index_month(rows: Sequence[Mapping[str, Any]]) -> dict[tuple[int, str, str], dict[str, dict[str, Any]]]:
    indexed: dict[tuple[int, str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    for raw in rows:
        parsed = parse_compact_row(raw)
        indexed[(parsed["launch"], parsed["recipe"], parsed["strategy"])][parsed["loan_identifier"]] = parsed
    return indexed


def reconcile_pre_outcome(
    months: Sequence[tuple[str, Sequence[Mapping[str, Any]]]],
    *,
    require_live_pins: bool = False,
) -> dict[str, Any]:
    switches: dict[str, dict[str, Any]] = {}
    control_cells: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
    unique_loans: set[str] = set()
    unique_maintenance: set[str] = set()
    n_physical = 0
    n_control_pairs = 0
    n_maintenance_pairs = 0
    n_control_launch_months = 0
    n_maintenance_launch_months = 0
    maintenance_pairs_by_launch = {launch: 0 for launch in (2008, 2010, 2013, 2016)}
    control_months: set[str] = set()
    maintenance_months: set[str] = set()
    upb_sum = Decimal("0")
    fc_quota_ok = True
    control_equal = True
    carry_forward_included = False
    n_launch_months = 0
    n_partitions = 0
    for month, raw_rows in months:
        n_partitions += 1
        indexed = index_month(raw_rows)
        n_physical += len(raw_rows)
        month_loans = {str(row["loan_identifier"]) for row in raw_rows}
        unique_loans.update(month_loans)
        n_keys = len(month_loans)
        month_upb = Decimal("0")
        seen_loans: set[str] = set()
        for raw in raw_rows:
            loan_id = str(raw["loan_identifier"])
            if loan_id in seen_loans:
                continue
            seen_loans.add(loan_id)
            month_upb += parse_upb(raw["entry_upb"])
        upb_sum += month_upb
        for launch in _active_launches(month):
            n_launch_months += 1
            if is_control_month(launch, month):
                n_control_pairs += n_keys
                n_control_launch_months += 1
                control_months.add(month)
            else:
                n_maintenance_pairs += n_keys
                n_maintenance_launch_months += 1
                maintenance_months.add(month)
                maintenance_pairs_by_launch[launch] += n_keys
                unique_maintenance.update(month_loans)
            for recipe in PRIMARY_ALIASES:
                f_rows = indexed[(launch, recipe, "F")]
                c_rows = indexed[(launch, recipe, "C")]
                r_rows = indexed[(launch, recipe, "R")]
                if is_control_month(launch, month):
                    control_cells[(launch, month, recipe)] = list(f_rows.values())
                    for loan_id, f_row in f_rows.items():
                        c_row = c_rows[loan_id]
                        r_row = r_rows[loan_id]
                        if not (
                            f_row["predicted_probability"]
                            == c_row["predicted_probability"]
                            == r_row["predicted_probability"]
                        ):
                            control_equal = False
                        if not (
                            f_row["selected_absolute"] == c_row["selected_absolute"] == r_row["selected_absolute"]
                            and f_row["selected_fixed_share"]
                            == c_row["selected_fixed_share"]
                            == r_row["selected_fixed_share"]
                        ):
                            control_equal = False
                else:
                    if any(
                        row["carry_forward"]
                        for rows in (f_rows, c_rows, r_rows)
                        for row in rows.values()
                    ):
                        carry_forward_included = True
                    for policy_id, flag in POLICY_FLAGS.items():
                        for left, right in (("C", "R"), ("F", "C"), ("F", "R")):
                            key = f"{launch}|{recipe}|{policy_id}|{left}->{right}"
                            bucket = switches.setdefault(key, empty_switch_bucket())
                            left_rows = indexed[(launch, recipe, left)]
                            right_rows = indexed[(launch, recipe, right)]
                            for loan_id, row_a in left_rows.items():
                                row_b = right_rows[loan_id]
                                accumulate_pair_switches(
                                    bucket,
                                    selected_a=bool(row_a[flag]),
                                    selected_b=bool(row_b[flag]),
                                    upb=row_a["entry_upb"],
                                    near=bool(row_a["near_band"]),
                                )
                f_quota = tuple(sorted(loan for loan, row in f_rows.items() if row["selected_fixed_share"]))
                c_quota = tuple(sorted(loan for loan, row in c_rows.items() if row["selected_fixed_share"]))
                if f_quota != c_quota:
                    fc_quota_ok = False
    if not fc_quota_ok:
        raise MembershipEvalError("F and C fixed-share membership must match exactly")
    if not control_equal:
        raise MembershipEvalError("control months require exact F/C/R equality")
    n_cells = 0
    abs_sum = Decimal("0")
    quota_sum = Decimal("0")
    policy = frozen_policy()
    for cell_rows in control_cells.values():
        stats = control_cell_reach(
            [
                {
                    "selected_absolute": "true" if row["selected_absolute"] else "false",
                    "selected_fixed_share": "true" if row["selected_fixed_share"] else "false",
                    "predicted_probability": row["predicted_probability"],
                }
                for row in cell_rows
            ],
            policy=policy,
        )
        n_cells += 1
        abs_sum += Decimal(stats["n_absolute"]) / Decimal(stats["n_eligible"])
        quota_sum += Decimal(stats["n_quota"]) / Decimal(stats["n_eligible"])
    mean_abs = None if n_cells == 0 else abs_sum / Decimal(n_cells)
    mean_quota = None if n_cells == 0 else quota_sum / Decimal(n_cells)
    serialized = {}
    cr_rows = []
    for key, bucket in sorted(switches.items()):
        payload = serialize_bucket(bucket)
        added_n = int(bucket["added"])
        dropped_n = int(bucket["dropped"])
        payload["mean_added_upb"] = None if added_n == 0 else format_decimal(bucket["added_upb"] / Decimal(added_n))
        payload["mean_dropped_upb"] = None if dropped_n == 0 else format_decimal(bucket["dropped_upb"] / Decimal(dropped_n))
        serialized[key] = payload
        launch, recipe, policy_id, pair = key.split("|")
        if pair == "C->R":
            cr_rows.append(
                {
                    "launch": int(launch),
                    "recipe": recipe,
                    "policy_id": policy_id,
                    "both": payload["both"],
                    "added": payload["added"],
                    "dropped": payload["dropped"],
                    "neither": payload["neither"],
                    "both_upb": payload["both_upb"],
                    "added_upb": payload["added_upb"],
                    "dropped_upb": payload["dropped_upb"],
                    "neither_upb": payload["neither_upb"],
                    "gross_switches": payload["gross_switches"],
                    "net_count": payload["net_count"],
                    "net_upb": payload["net_upb"],
                    "mean_added_upb": payload["mean_added_upb"],
                    "mean_dropped_upb": payload["mean_dropped_upb"],
                    "directions": {"added": "C_skip_R_select", "dropped": "C_select_R_skip"},
                }
            )
    cr_rows.sort(key=lambda item: (item["launch"], item["recipe"], item["policy_id"]))
    if len(cr_rows) != 24:
        raise MembershipEvalError("pre-outcome C to R reconciliation did not recover 24 rows")
    support = {
        "n_partitions": n_partitions,
        "n_launch_months": n_launch_months,
        "n_unique_scoring_loans": len(unique_loans),
        "n_control_launch_months": n_control_launch_months,
        "n_control_pairs": n_control_pairs,
        "n_maintenance_launch_months": n_maintenance_launch_months,
        "n_maintenance_pairs": n_maintenance_pairs,
        "n_maintenance_months": len(maintenance_months),
        "n_unique_maintenance_loans": len(unique_maintenance),
        "maintenance_pairs_by_launch": maintenance_pairs_by_launch,
        "n_total_pairs": n_control_pairs + n_maintenance_pairs,
        "n_physical_rows": n_physical,
        "n_logical_policy_decisions": n_physical * 2,
        "n_control_cells": n_cells,
        "control_equal_cell_threshold_reach": None if mean_abs is None else format(mean_abs, ".16f"),
        "control_equal_cell_quota_reach": None if mean_quota is None else format(mean_quota, ".16f"),
        "eligible_upb_sum_over_months": format_decimal(upb_sum),
        "fc_quota_identity": True,
        "control_equality": True,
        "carry_forward_included": carry_forward_included,
    }
    if require_live_pins:
        from credit_risk.portfolio_decisioning.m43_contract import LIVE_EXPECTED_SUPPORT
        from credit_risk.portfolio_decisioning.m44_contract import LIVE_CONTROL_REACH, LIVE_UNIQUE_SCORING_UPB

        if support["n_partitions"] != 129:
            raise MembershipEvalError("partition count does not match the independent expectation")
        for key, expected in LIVE_EXPECTED_SUPPORT.items():
            observed = support.get(key)
            if key == "maintenance_pairs_by_launch":
                if {str(k): int(v) for k, v in dict(observed).items()} != {
                    str(k): int(v) for k, v in dict(expected).items()
                }:
                    raise MembershipEvalError("maintenance pair counts do not match the independent expectation")
            elif key == "n_logical_policy_decisions":
                if int(observed) != int(expected):
                    raise MembershipEvalError("logical decision count does not match the independent expectation")
            elif observed != expected and key in support:
                if key in {
                    "n_unique_scoring_loans",
                    "n_control_launch_months",
                    "n_control_pairs",
                    "n_maintenance_launch_months",
                    "n_maintenance_pairs",
                    "n_maintenance_months",
                    "n_unique_maintenance_loans",
                    "n_total_pairs",
                    "n_physical_rows",
                    "n_control_cells",
                } and observed != expected:
                    raise MembershipEvalError("staged support does not match the independent expectation")
        if support["control_equal_cell_threshold_reach"] != LIVE_CONTROL_REACH["threshold"]:
            raise MembershipEvalError("control threshold reach does not match the retained aggregate")
        if support["control_equal_cell_quota_reach"] != LIVE_CONTROL_REACH["quota"]:
            raise MembershipEvalError("control quota reach does not match the retained aggregate")
        if Decimal(support["eligible_upb_sum_over_months"]) != LIVE_UNIQUE_SCORING_UPB:
            raise MembershipEvalError("unique scoring UPB does not match the independent expectation")
        if support["n_launch_months"] != 213:
            raise MembershipEvalError("launch-month count does not match the independent expectation")
        if not carry_forward_included:
            raise MembershipEvalError("sealed membership omitted carry-forward decisions")
        from credit_risk.portfolio_decisioning.m44_contract import LIVE_CR_ROWS

        expected_by_key = {
            (item["launch"], item["recipe"], item["policy_id"]): item for item in LIVE_CR_ROWS
        }
        if len(cr_rows) != len(expected_by_key):
            raise MembershipEvalError("pre-outcome C to R rows do not match the sealed M4.3 handoff")
        for observed_row in cr_rows:
            expected_row = expected_by_key.get(
                (int(observed_row["launch"]), observed_row["recipe"], observed_row["policy_id"])
            )
            if expected_row is None or (
                int(observed_row["both"]) != expected_row["both"]
                or int(observed_row["added"]) != expected_row["added"]
                or int(observed_row["dropped"]) != expected_row["dropped"]
                or int(observed_row["neither"]) != expected_row["neither"]
                or int(observed_row["gross_switches"]) != expected_row["gross"]
                or int(observed_row["net_count"]) != expected_row["net_count"]
                or Decimal(str(observed_row["net_upb"])) != Decimal(expected_row["net_upb"])
            ):
                raise MembershipEvalError("pre-outcome C to R rows do not match the sealed M4.3 handoff")
    return {
        "support": support,
        "switches": serialized,
        "cr_rows": cr_rows,
        "outcome_calls": 0,
    }


_ = (LOGICAL_POLICIES, membership_group)
