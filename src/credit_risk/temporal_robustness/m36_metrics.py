"""Joint delayed-reporting contrasts. Stored probabilities only."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from credit_risk.temporal_robustness.m33_metrics import (
    EvaluationError,
    accurate_sum,
    classify_interval,
    logit_probability,
    natural_log_loss,
    require_safeguarded_probability,
)
from credit_risk.temporal_robustness.m36_contract import IDENTITY_ATOL, JOINT_ARMS, MEAN_LOSS_ATOL, WIDTH_ATOL


class DelayEvaluationError(Exception):
    """Safe delayed-evaluation failure. Messages never include row contents."""


CONTRASTS: tuple[str, ...] = ("G3", "G15", "D_C", "D_R", "H")


def _label(row: Mapping[str, Any]) -> tuple[str, int | None]:
    state = str(row.get("outcome_state") or "")
    raw = row.get("binary_label")
    if state == "U":
        if raw is not None and str(raw).strip() != "":
            raise DelayEvaluationError("unresolved evaluation row must keep a null label")
        return state, None
    if state == "E":
        if raw not in {1, "1"}:
            raise DelayEvaluationError("resolved event label is missing")
        return state, 1
    if state == "N":
        if raw not in {0, "0"}:
            raise DelayEvaluationError("resolved negative label is missing")
        return state, 0
    if raw is None and state == "":
        raise DelayEvaluationError("absent outcome is distinct from an unresolved label")
    raise DelayEvaluationError("outcome state is not declared")


def require_joint_row(row: Mapping[str, Any]) -> dict[str, Any]:
    missing = [name for name in ("loan_identifier", "decision_month", "launch", "recipe") if name not in row]
    if missing:
        raise DelayEvaluationError("joint evaluation row is missing required fields")
    probs = {}
    for arm in JOINT_ARMS:
        if arm not in row:
            raise DelayEvaluationError("joint evaluation row is missing a required arm")
        try:
            probs[arm] = require_safeguarded_probability(row[arm])
        except EvaluationError as exc:
            raise DelayEvaluationError(str(exc)) from exc
    state, label = _label(row)
    return {
        "loan_identifier": str(row["loan_identifier"]),
        "decision_month": str(row["decision_month"]),
        "launch": int(row["launch"]),
        "recipe": str(row["recipe"]),
        "outcome_state": state,
        "binary_label": label,
        **probs,
    }


def loan_contrast(row: Mapping[str, Any], name: str, label: int) -> float:
    if name == "G3":
        return natural_log_loss(row["C3"], label) - natural_log_loss(row["R3"], label)
    if name == "G15":
        return natural_log_loss(row["C15"], label) - natural_log_loss(row["R15"], label)
    if name == "D_C":
        return natural_log_loss(row["C15"], label) - natural_log_loss(row["C3"], label)
    if name == "D_R":
        return natural_log_loss(row["R15"], label) - natural_log_loss(row["R3"], label)
    if name == "H":
        g15 = loan_contrast(row, "G15", label)
        g3 = loan_contrast(row, "G3", label)
        dc = loan_contrast(row, "D_C", label)
        dr = loan_contrast(row, "D_R", label)
        left = g15 - g3
        right = dc - dr
        if abs(left - right) > IDENTITY_ATOL:
            raise DelayEvaluationError("H decompositions disagree")
        return left
    raise DelayEvaluationError("contrast is not declared")


def h_width_from_logits(row: Mapping[str, Any]) -> float:
    delayed = logit_probability(row["R15"]) - logit_probability(row["C15"])
    primary = logit_probability(row["R3"]) - logit_probability(row["C3"])
    return abs(delayed - primary)


def _bound_contrast(rows: Sequence[Mapping[str, Any]], name: str) -> dict[str, Any]:
    resolved = [row for row in rows if row["outcome_state"] in {"E", "N"}]
    unresolved = [row for row in rows if row["outcome_state"] == "U"]
    n_resolved = len(resolved)
    n_eligible = len(rows)
    if n_eligible == 0:
        return {
            "contrast": name,
            "n_resolved": 0,
            "n_eligible": 0,
            "n_unresolved": 0,
            "resolved_sum": None,
            "resolved_mean": None,
            "lower": None,
            "upper": None,
            "width": None,
            "width_from_logits": None,
            "interval_class": "undefined",
            "undefined_reason": "no_eligible_rows",
        }
    resolved_sum = accurate_sum(loan_contrast(row, name, int(row["binary_label"])) for row in resolved)
    min_sum = accurate_sum(min(loan_contrast(row, name, 0), loan_contrast(row, name, 1)) for row in unresolved)
    max_sum = accurate_sum(max(loan_contrast(row, name, 0), loan_contrast(row, name, 1)) for row in unresolved)
    lower = (resolved_sum + min_sum) / n_eligible
    upper = (resolved_sum + max_sum) / n_eligible
    width = upper - lower
    if name == "H":
        width_logits = accurate_sum(h_width_from_logits(row) for row in unresolved) / n_eligible
    elif name in {"G3", "G15"}:
        left, right = ("C3", "R3") if name == "G3" else ("C15", "R15")
        width_logits = accurate_sum(
            abs(logit_probability(row[right]) - logit_probability(row[left])) for row in unresolved
        ) / n_eligible
    elif name == "D_C":
        width_logits = accurate_sum(
            abs(logit_probability(row["C3"]) - logit_probability(row["C15"])) for row in unresolved
        ) / n_eligible
    else:
        width_logits = accurate_sum(
            abs(logit_probability(row["R3"]) - logit_probability(row["R15"])) for row in unresolved
        ) / n_eligible
    if abs(width - width_logits) > WIDTH_ATOL:
        raise DelayEvaluationError("contrast width does not match the logit identity")
    return {
        "contrast": name,
        "n_resolved": n_resolved,
        "n_eligible": n_eligible,
        "n_unresolved": len(unresolved),
        "resolved_sum": resolved_sum,
        "unresolved_min_sum": min_sum,
        "unresolved_max_sum": max_sum,
        "resolved_mean": None if n_resolved == 0 else resolved_sum / n_resolved,
        "lower": lower,
        "upper": upper,
        "width": width,
        "width_from_logits": width_logits,
        "interval_class": classify_interval(lower, upper),
        "undefined_reason": None if n_resolved else "no_resolved_rows",
    }


def empty_accumulator() -> dict[str, Any]:
    return {
        name: {
            "n_resolved": 0,
            "n_eligible": 0,
            "n_unresolved": 0,
            "resolved_sum": 0.0,
            "unresolved_min_sum": 0.0,
            "unresolved_max_sum": 0.0,
            "logit_width_sum": 0.0,
            "resolved_month_means": [],
            "endpoint_month_lowers": [],
            "endpoint_month_uppers": [],
            "resolved_months": [],
            "endpoint_months": [],
        }
        for name in CONTRASTS
    }


def accumulate_month(accumulator: dict[str, Any], month_rows: Sequence[Mapping[str, Any]], month: str) -> None:
    summary = evaluate_joint_contrasts(month_rows)
    for name in CONTRASTS:
        item = summary["contrasts"][name]
        slot = accumulator[name]
        slot["n_resolved"] += item["n_resolved"]
        slot["n_eligible"] += item["n_eligible"]
        slot["n_unresolved"] += item["n_unresolved"]
        slot["resolved_sum"] += float(item["resolved_sum"] or 0.0)
        slot["unresolved_min_sum"] += float(item["unresolved_min_sum"] or 0.0)
        slot["unresolved_max_sum"] += float(item["unresolved_max_sum"] or 0.0)
        slot["logit_width_sum"] += float(item["width_from_logits"] or 0.0) * float(item["n_eligible"] or 0.0)
        if item["resolved_mean"] is not None:
            slot["resolved_month_means"].append(item["resolved_mean"])
            slot["resolved_months"].append(month)
        if item["lower"] is not None:
            slot["endpoint_month_lowers"].append(item["lower"])
            slot["endpoint_month_uppers"].append(item["upper"])
            slot["endpoint_months"].append(month)


def finalize_accumulator(accumulator: dict[str, Any]) -> dict[str, Any]:
    payload = {}
    equal_month = {}
    for name in CONTRASTS:
        slot = accumulator[name]
        n_eligible = slot["n_eligible"]
        n_resolved = slot["n_resolved"]
        if n_eligible == 0:
            payload[name] = {
                "contrast": name,
                "n_resolved": 0,
                "n_eligible": 0,
                "resolved_mean": None,
                "lower": None,
                "upper": None,
                "width": None,
                "interval_class": "undefined",
            }
        else:
            lower = (slot["resolved_sum"] + slot["unresolved_min_sum"]) / n_eligible
            upper = (slot["resolved_sum"] + slot["unresolved_max_sum"]) / n_eligible
            payload[name] = {
                "contrast": name,
                "n_resolved": n_resolved,
                "n_eligible": n_eligible,
                "n_unresolved": slot["n_unresolved"],
                "resolved_sum": slot["resolved_sum"],
                "resolved_mean": None if n_resolved == 0 else slot["resolved_sum"] / n_resolved,
                "lower": lower,
                "upper": upper,
                "width": upper - lower,
                "width_from_logits": slot["logit_width_sum"] / n_eligible,
                "interval_class": classify_interval(lower, upper),
            }
        equal_month[name] = {
            "resolved_mean": None
            if not slot["resolved_month_means"]
            else accurate_sum(slot["resolved_month_means"]) / len(slot["resolved_month_means"]),
            "lower": None
            if not slot["endpoint_month_lowers"]
            else accurate_sum(slot["endpoint_month_lowers"]) / len(slot["endpoint_month_lowers"]),
            "upper": None
            if not slot["endpoint_month_uppers"]
            else accurate_sum(slot["endpoint_month_uppers"]) / len(slot["endpoint_month_uppers"]),
            "resolved_months": list(slot["resolved_months"]),
            "endpoint_months": list(slot["endpoint_months"]),
        }
    h = payload.get("H") or {}
    g15 = payload.get("G15") or {}
    g3 = payload.get("G3") or {}
    dc = payload.get("D_C") or {}
    dr = payload.get("D_R") or {}
    if None not in {h.get("resolved_sum"), g15.get("resolved_sum"), g3.get("resolved_sum"), dc.get("resolved_sum"), dr.get("resolved_sum")}:
        if abs((g15["resolved_sum"] - g3["resolved_sum"]) - h["resolved_sum"]) > MEAN_LOSS_ATOL:
            raise DelayEvaluationError("resolved H identities failed")
        if abs((dc["resolved_sum"] - dr["resolved_sum"]) - h["resolved_sum"]) > MEAN_LOSS_ATOL:
            raise DelayEvaluationError("resolved H identities failed")
    return {"contrasts": payload, "equal_month": equal_month, "n_loans": accumulator["H"]["n_eligible"]}


def evaluate_joint_contrasts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    parsed = [require_joint_row(row) for row in rows]
    seen: set[tuple[str, str, int, str]] = set()
    for row in parsed:
        key = (row["loan_identifier"], row["decision_month"], row["launch"], row["recipe"])
        if key in seen:
            raise DelayEvaluationError("duplicate joint evaluation key")
        seen.add(key)
    payload = {name: _bound_contrast(parsed, name) for name in CONTRASTS}
    g15 = payload["G15"]["resolved_sum"]
    g3 = payload["G3"]["resolved_sum"]
    h = payload["H"]["resolved_sum"]
    dc = payload["D_C"]["resolved_sum"]
    dr = payload["D_R"]["resolved_sum"]
    if None not in {g15, g3, h, dc, dr}:
        if abs((g15 - g3) - h) > MEAN_LOSS_ATOL or abs((dc - dr) - h) > MEAN_LOSS_ATOL:
            raise DelayEvaluationError("resolved H identities failed")
    months: dict[str, list[dict[str, Any]]] = {}
    for row in parsed:
        months.setdefault(row["decision_month"], []).append(row)
    monthly = []
    for month in sorted(months):
        item = {name: _bound_contrast(months[month], name) for name in CONTRASTS}
        item["decision_month"] = month
        monthly.append(item)
    equal_month = {}
    for name in CONTRASTS:
        resolved_vals = [
            item[name]["resolved_mean"]
            for item in monthly
            if item[name]["resolved_mean"] is not None
        ]
        lower_vals = [item[name]["lower"] for item in monthly if item[name]["lower"] is not None]
        upper_vals = [item[name]["upper"] for item in monthly if item[name]["upper"] is not None]
        equal_month[name] = {
            "resolved_mean": None if not resolved_vals else accurate_sum(resolved_vals) / len(resolved_vals),
            "lower": None if not lower_vals else accurate_sum(lower_vals) / len(lower_vals),
            "upper": None if not upper_vals else accurate_sum(upper_vals) / len(upper_vals),
            "resolved_months": [
                item["decision_month"] for item in monthly if item[name]["resolved_mean"] is not None
            ],
            "endpoint_months": [
                item["decision_month"] for item in monthly if item[name]["lower"] is not None
            ],
        }
    return {
        "contrasts": payload,
        "monthly": monthly,
        "equal_month": equal_month,
        "n_loans": len(parsed),
    }


def first_post_launch_identity(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    parsed = [require_joint_row(row) for row in rows]
    for row in parsed:
        if abs(row["C15"] - row["F"]) > IDENTITY_ATOL or abs(row["R15"] - row["F"]) > IDENTITY_ATOL:
            raise DelayEvaluationError("first post-launch delayed arms must equal F")
        for label in (0, 1) if row["outcome_state"] == "U" else (int(row["binary_label"]),):
            h = loan_contrast(row, "H", label)
            g3 = loan_contrast(row, "G3", label)
            if abs(h + g3) > IDENTITY_ATOL:
                raise DelayEvaluationError("first post-launch H must equal -G3")
    summary = evaluate_joint_contrasts(parsed)
    g3 = summary["contrasts"]["G3"]
    h = summary["contrasts"]["H"]
    if g3["lower"] is not None and h["lower"] is not None:
        if abs(h["lower"] + g3["upper"]) > IDENTITY_ATOL or abs(h["upper"] + g3["lower"]) > IDENTITY_ATOL:
            raise DelayEvaluationError("first post-launch H bounds must equal [-upper(G3), -lower(G3)]")
    return summary


def spurious_g_interval_difference(g15: Mapping[str, Any], g3: Mapping[str, Any]) -> tuple[float, float]:
    if None in {g15.get("lower"), g15.get("upper"), g3.get("lower"), g3.get("upper")}:
        raise DelayEvaluationError("cannot subtract undefined G intervals")
    return float(g15["lower"]) - float(g3["upper"]), float(g15["upper"]) - float(g3["lower"])
