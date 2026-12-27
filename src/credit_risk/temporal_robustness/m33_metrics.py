"""M3.3 paired predictive metrics and unresolved-label bounds.

Evaluate stored safeguarded probabilities only. Do not refit, rescore or
reclip. Positive differences favor the second strategy in an ordered pair.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from credit_risk.predictive_benchmark.m24_calibration import SAFEGUARD_LOWER, SAFEGUARD_UPPER
from credit_risk.temporal_robustness.m33_contract import (
    AGE_GROUPS,
    CONTRAST_OUTPUT_FIELDS,
    DTI_GROUPS,
    ENDPOINT_ZERO_ATOL,
    EVALUATION_VERSION,
    MEAN_LOSS_ATOL,
    ORDERED_PAIRS,
    OUTCOME_STATES,
    PAIR_INPUT_FIELDS,
    PAIR_LABELS,
    RECONCILE_ATOL,
    STRATEGIES,
    WIDTH_ATOL,
)


class EvaluationError(Exception):
    """Safe evaluation failure. Messages never include row contents."""


@dataclass(frozen=True)
class MetricResult:
    value: float | None
    available: bool
    reason: str | None
    numerator: float | None = None
    denominator: float | None = None


def unavailable(reason: str, *, denominator: float | None = None) -> MetricResult:
    return MetricResult(None, False, reason, None, denominator)


def available(value: float, *, numerator: float | None = None, denominator: float | None = None) -> MetricResult:
    if not math.isfinite(value):
        raise EvaluationError("available metric is not finite")
    return MetricResult(float(value), True, None, numerator, denominator)


def _metric_dict(metric: MetricResult) -> dict[str, Any]:
    return {
        "value": metric.value,
        "available": metric.available,
        "reason": metric.reason,
        "numerator": metric.numerator,
        "denominator": metric.denominator,
    }


def require_safeguarded_probability(value: Any) -> float:
    try:
        probability = float(value)
    except (TypeError, ValueError) as exc:
        raise EvaluationError("probability is not numeric") from exc
    if not math.isfinite(probability):
        raise EvaluationError("probability is not finite")
    if probability < SAFEGUARD_LOWER or probability > SAFEGUARD_UPPER:
        raise EvaluationError("evaluation requires the stored safeguarded probability")
    return probability


def natural_log_loss(probability: float, label: int) -> float:
    p = require_safeguarded_probability(probability)
    if label == 1:
        return -math.log(p)
    if label == 0:
        return -math.log1p(-p)
    raise EvaluationError("log loss requires a binary resolved label")


def logit_probability(probability: float) -> float:
    p = require_safeguarded_probability(probability)
    return math.log(p) - math.log1p(-p)


def accurate_sum(values: Iterable[float]) -> float:
    return float(math.fsum(values))


def parse_upb(value: Any) -> Decimal:
    text = str(value if value is not None else "").strip()
    if not text:
        raise EvaluationError("entry UPB is missing")
    try:
        amount = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise EvaluationError("entry UPB is not an exact decimal") from exc
    if not amount.is_finite():
        raise EvaluationError("entry UPB is not finite")
    return amount


def _truthy_age(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    token = str(value).strip().lower()
    if token in {"true", "1", "yes"}:
        return True
    if token in {"false", "0", "no"}:
        return False
    raise EvaluationError("age_at_most_six is not a declared boolean")


def _truthy_missing(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    token = str(value).strip().lower()
    if token in {"true", "1", "yes"}:
        return True
    if token in {"false", "0", "no", ""}:
        return False
    raise EvaluationError("dti_missing is not a declared boolean")


def classify_interval(lower: float | None, upper: float | None, *, atol: float = ENDPOINT_ZERO_ATOL) -> str:
    if lower is None or upper is None:
        return "undefined"
    if abs(lower) <= atol and abs(upper) <= atol:
        return "collapsed_zero"
    if lower > atol:
        return "strictly_positive"
    if upper < -atol:
        return "strictly_negative"
    if abs(lower) <= atol or abs(upper) <= atol:
        return "touching_zero"
    if lower < -atol and upper > atol:
        return "straddling_zero"
    raise EvaluationError("interval endpoints could not be classified")


def loss_difference(prob_a: float, prob_b: float, label: int) -> float:
    return natural_log_loss(prob_a, label) - natural_log_loss(prob_b, label)


def unresolved_extrema(prob_a: float, prob_b: float) -> tuple[float, float, float]:
    d0 = loss_difference(prob_a, prob_b, 0)
    d1 = loss_difference(prob_a, prob_b, 1)
    width = abs(logit_probability(prob_b) - logit_probability(prob_a))
    return min(d0, d1), max(d0, d1), width


@dataclass(frozen=True)
class PairedLoan:
    loan_identifier: str
    decision_month: str
    launch: int
    specification: str
    recipe: str
    probabilities: dict[str, float]
    margins: dict[str, float]
    outcome_state: str
    binary_label: int | None
    entry_upb: Decimal
    age_at_most_six: bool
    dti_missing: bool


def _require_mature(row: Mapping[str, Any]) -> None:
    mature = row.get("mature", True)
    if mature is False or str(mature).strip().lower() in {"false", "0", "no"}:
        raise EvaluationError("immature record cannot enter evaluation")


def pair_strategy_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[PairedLoan, ...]:
    grouped: dict[tuple[Any, ...], dict[str, Mapping[str, Any]]] = {}
    seen_strategy_keys: set[tuple[Any, ...]] = set()
    for raw in rows:
        missing = [name for name in PAIR_INPUT_FIELDS if name not in raw]
        if missing:
            raise EvaluationError("paired evaluation row is missing required fields")
        _require_mature(raw)
        strategy = str(raw["strategy"])
        if strategy not in STRATEGIES:
            raise EvaluationError("paired evaluation strategy is not declared")
        key = (
            str(raw["loan_identifier"]),
            str(raw["decision_month"]),
            int(raw["launch"]),
            str(raw["specification"]),
            str(raw["recipe"]),
        )
        strategy_key = key + (strategy,)
        if strategy_key in seen_strategy_keys:
            raise EvaluationError("duplicate paired evaluation key")
        seen_strategy_keys.add(strategy_key)
        grouped.setdefault(key, {})[strategy] = raw

    paired: list[PairedLoan] = []
    for key, by_strategy in grouped.items():
        if set(by_strategy) != set(STRATEGIES):
            raise EvaluationError("paired evaluation is missing a required strategy")
        reference = by_strategy["F"]
        state = str(reference["outcome_state"])
        if state not in OUTCOME_STATES:
            raise EvaluationError("outcome state is not declared")
        label = reference["binary_label"]
        if state == "U":
            if label is not None:
                raise EvaluationError("unresolved evaluation row must keep a null label")
            binary = None
        else:
            if label not in {0, 1, "0", "1"}:
                raise EvaluationError("resolved evaluation row is missing a binary label")
            binary = int(label)
            expected = 1 if state == "E" else 0
            if binary != expected:
                raise EvaluationError("resolved label does not match the outcome state")
        upb = parse_upb(reference["entry_upb"])
        age = _truthy_age(reference["age_at_most_six"])
        dti_missing = _truthy_missing(reference["dti_missing"])
        probabilities: dict[str, float] = {}
        margins: dict[str, float] = {}
        for strategy, row in by_strategy.items():
            if str(row["outcome_state"]) != state:
                raise EvaluationError("paired strategies have inconsistent outcomes")
            other_label = row["binary_label"]
            if state == "U":
                if other_label is not None:
                    raise EvaluationError("unresolved evaluation row must keep a null label")
            elif int(other_label) != binary:
                raise EvaluationError("paired strategies have inconsistent labels")
            if parse_upb(row["entry_upb"]) != upb:
                raise EvaluationError("paired strategies have inconsistent exposure")
            if _truthy_age(row["age_at_most_six"]) != age:
                raise EvaluationError("paired strategies have inconsistent age flags")
            if _truthy_missing(row["dti_missing"]) != dti_missing:
                raise EvaluationError("paired strategies have inconsistent DTI missingness")
            probabilities[strategy] = require_safeguarded_probability(row["predicted_probability"])
            try:
                margin = float(row["raw_margin"])
            except (TypeError, ValueError) as exc:
                raise EvaluationError("raw margin is not numeric") from exc
            if not math.isfinite(margin):
                raise EvaluationError("raw margin is not finite")
            margins[strategy] = margin
        paired.append(
            PairedLoan(
                loan_identifier=key[0],
                decision_month=key[1],
                launch=key[2],
                specification=key[3],
                recipe=key[4],
                probabilities=probabilities,
                margins=margins,
                outcome_state=state,
                binary_label=binary,
                entry_upb=upb,
                age_at_most_six=age,
                dti_missing=dti_missing,
            )
        )
    paired.sort(key=lambda item: (item.decision_month, item.loan_identifier, item.launch, item.recipe))
    return tuple(paired)


def support_counts(loans: Sequence[PairedLoan]) -> dict[str, Any]:
    n_events = sum(1 for loan in loans if loan.outcome_state == "E")
    n_negatives = sum(1 for loan in loans if loan.outcome_state == "N")
    n_unresolved = sum(1 for loan in loans if loan.outcome_state == "U")
    upb_events = sum((loan.entry_upb for loan in loans if loan.outcome_state == "E"), Decimal("0"))
    upb_negatives = sum((loan.entry_upb for loan in loans if loan.outcome_state == "N"), Decimal("0"))
    upb_unresolved = sum((loan.entry_upb for loan in loans if loan.outcome_state == "U"), Decimal("0"))
    n_resolved = n_events + n_negatives
    n_eligible = n_resolved + n_unresolved
    if n_eligible != len(loans):
        raise EvaluationError("support counts do not cover every paired loan")
    return {
        "n_events": n_events,
        "n_negatives": n_negatives,
        "n_unresolved": n_unresolved,
        "n_resolved": n_resolved,
        "n_eligible": n_eligible,
        "upb_events": format(upb_events, "f"),
        "upb_negatives": format(upb_negatives, "f"),
        "upb_unresolved": format(upb_unresolved, "f"),
        "upb_resolved": format(upb_events + upb_negatives, "f"),
        "upb_eligible": format(upb_events + upb_negatives + upb_unresolved, "f"),
    }


def _group_name_age(loan: PairedLoan) -> str:
    return "age_le_6" if loan.age_at_most_six else "age_gt_6"


def _group_name_dti(loan: PairedLoan) -> str:
    return "dti_missing" if loan.dti_missing else "dti_observed"


def _contrast_on_loans(
    loans: Sequence[PairedLoan],
    pair: tuple[str, str],
    *,
    denominator_resolved: int | None = None,
    denominator_eligible: int | None = None,
) -> dict[str, Any]:
    left, right = pair
    support = support_counts(loans)
    resolved = [loan for loan in loans if loan.outcome_state in {"E", "N"}]
    unresolved = [loan for loan in loans if loan.outcome_state == "U"]
    differences = [
        loss_difference(loan.probabilities[left], loan.probabilities[right], int(loan.binary_label))
        for loan in resolved
    ]
    resolved_sum = accurate_sum(differences)
    o_local = support["n_resolved"]
    d_local = support["n_eligible"]
    o_den = o_local if denominator_resolved is None else denominator_resolved
    d_den = d_local if denominator_eligible is None else denominator_eligible
    if denominator_resolved is None:
        resolved_mean = (
            available(resolved_sum / o_local, numerator=resolved_sum, denominator=float(o_local))
            if o_local > 0
            else unavailable("no_resolved_rows", denominator=0.0)
        )
    elif o_den > 0:
        resolved_mean = available(resolved_sum / o_den, numerator=resolved_sum, denominator=float(o_den))
    else:
        resolved_mean = unavailable("no_resolved_rows", denominator=0.0)
    min_sum = accurate_sum(unresolved_extrema(loan.probabilities[left], loan.probabilities[right])[0] for loan in unresolved)
    max_sum = accurate_sum(unresolved_extrema(loan.probabilities[left], loan.probabilities[right])[1] for loan in unresolved)
    width_logit = accurate_sum(
        unresolved_extrema(loan.probabilities[left], loan.probabilities[right])[2] for loan in unresolved
    )
    if d_den > 0:
        lower = (resolved_sum + min_sum) / d_den
        upper = (resolved_sum + max_sum) / d_den
        width = upper - lower
        width_from_logits = width_logit / d_den
        if abs(width - width_from_logits) > WIDTH_ATOL:
            raise EvaluationError("paired bound width does not match the logit identity")
        interval = classify_interval(lower, upper)
        undefined_reason = None
    else:
        lower = None
        upper = None
        width = None
        width_from_logits = None
        interval = "undefined"
        undefined_reason = "no_eligible_rows"
    if o_local > 0:
        mean_a = accurate_sum(natural_log_loss(loan.probabilities[left], int(loan.binary_label)) for loan in resolved) / o_local
        mean_b = accurate_sum(natural_log_loss(loan.probabilities[right], int(loan.binary_label)) for loan in resolved) / o_local
        if abs((mean_a - mean_b) - (resolved_sum / o_local)) > MEAN_LOSS_ATOL:
            raise EvaluationError("resolved additivity check failed")
    return {
        "support": support,
        "resolved_sum": resolved_sum,
        "resolved_mean": _metric_dict(resolved_mean),
        "unresolved_min_sum": min_sum,
        "unresolved_max_sum": max_sum,
        "lower": lower,
        "upper": upper,
        "width": width,
        "width_from_logits": width_from_logits,
        "interval_class": interval,
        "undefined_reason": undefined_reason,
        "group_resolved_contribution": None
        if denominator_resolved is None or denominator_resolved == 0
        else resolved_sum / denominator_resolved,
        "group_lower_numerator": resolved_sum + min_sum,
        "group_upper_numerator": resolved_sum + max_sum,
    }


def monthly_contrasts(loans: Sequence[PairedLoan], pair: tuple[str, str]) -> tuple[dict[str, Any], ...]:
    by_month: dict[str, list[PairedLoan]] = {}
    for loan in loans:
        by_month.setdefault(loan.decision_month, []).append(loan)
    rows = []
    for month in sorted(by_month):
        payload = _contrast_on_loans(by_month[month], pair)
        payload["decision_month"] = month
        rows.append(payload)
    return tuple(rows)


def _equal_month(values: Sequence[tuple[float, str]], *, empty_reason: str) -> MetricResult:
    if not values:
        return unavailable(empty_reason, denominator=0.0)
    total = accurate_sum(item[0] for item in values)
    n = float(len(values))
    return available(total / n, numerator=total, denominator=n)


def evaluate_contrast(loans: Sequence[PairedLoan], pair: tuple[str, str]) -> dict[str, Any]:
    if pair not in ORDERED_PAIRS:
        raise EvaluationError("ordered pair is not declared")
    aggregate = _contrast_on_loans(loans, pair)
    months = monthly_contrasts(loans, pair)
    resolved_months = [
        row["decision_month"] for row in months if row["support"]["n_resolved"] > 0
    ]
    endpoint_months = [
        row["decision_month"] for row in months if row["support"]["n_eligible"] > 0
    ]
    equal_resolved = _equal_month(
        [
            (float(row["resolved_mean"]["value"]), row["decision_month"])
            for row in months
            if row["resolved_mean"]["available"]
        ],
        empty_reason="no_resolved_months",
    )
    equal_lower = _equal_month(
        [(float(row["lower"]), row["decision_month"]) for row in months if row["lower"] is not None],
        empty_reason="no_endpoint_months",
    )
    equal_upper = _equal_month(
        [(float(row["upper"]), row["decision_month"]) for row in months if row["upper"] is not None],
        empty_reason="no_endpoint_months",
    )
    if equal_lower.available and equal_upper.available:
        month_width = float(equal_upper.value) - float(equal_lower.value)
        expected_width = accurate_sum(
            float(row["width"]) for row in months if row["width"] is not None
        ) / float(len(endpoint_months))
        if abs(month_width - expected_width) > WIDTH_ATOL:
            raise EvaluationError("equal-month width does not match the monthly widths")
    support = aggregate["support"]
    result = {
        "evaluation_version": EVALUATION_VERSION,
        "pair": pair,
        "pair_label": PAIR_LABELS[pair],
        **support,
        "resolved_sum": aggregate["resolved_sum"],
        "resolved_mean": aggregate["resolved_mean"],
        "lower": aggregate["lower"],
        "upper": aggregate["upper"],
        "width": aggregate["width"],
        "width_from_logits": aggregate["width_from_logits"],
        "interval_class": aggregate["interval_class"],
        "undefined_reason": aggregate["undefined_reason"],
        "equal_month_resolved_mean": _metric_dict(equal_resolved),
        "equal_month_lower": _metric_dict(equal_lower),
        "equal_month_upper": _metric_dict(equal_upper),
        "resolved_months": tuple(resolved_months),
        "endpoint_months": tuple(endpoint_months),
        "n_resolved_months": len(resolved_months),
        "n_endpoint_months": len(endpoint_months),
        "monthly": months,
        "age_partition": partition_contrast(loans, pair, kind="age"),
        "dti_partition": partition_contrast(loans, pair, kind="dti"),
        "age_le_6_sensitivity": age_sensitivity(loans, pair),
    }
    missing = [name for name in CONTRAST_OUTPUT_FIELDS if name not in result]
    if missing:
        raise EvaluationError("contrast output is missing frozen fields")
    return result


def partition_contrast(loans: Sequence[PairedLoan], pair: tuple[str, str], *, kind: str) -> dict[str, Any]:
    if kind == "age":
        names = AGE_GROUPS
        group_of = _group_name_age
    elif kind == "dti":
        names = DTI_GROUPS
        group_of = _group_name_dti
    else:
        raise EvaluationError("partition kind is not declared")
    overall = support_counts(loans)
    groups = {name: [loan for loan in loans if group_of(loan) == name] for name in names}
    payload = {"kind": kind, "groups": {}}
    resolved_contrib = []
    lower_num = []
    upper_num = []
    for name in names:
        group_loans = groups[name]
        contrast = _contrast_on_loans(
            group_loans,
            pair,
            denominator_resolved=overall["n_resolved"],
            denominator_eligible=overall["n_eligible"],
        )
        within = _contrast_on_loans(group_loans, pair)
        payload["groups"][name] = {
            "within_group": {
                "support": within["support"],
                "resolved_mean": within["resolved_mean"],
                "lower": within["lower"],
                "upper": within["upper"],
                "interval_class": within["interval_class"],
            },
            "contribution_resolved_mean": (
                None if overall["n_resolved"] == 0 else contrast["resolved_sum"] / overall["n_resolved"]
            ),
            "contribution_lower": (
                None
                if overall["n_eligible"] == 0
                else contrast["group_lower_numerator"] / overall["n_eligible"]
            ),
            "contribution_upper": (
                None
                if overall["n_eligible"] == 0
                else contrast["group_upper_numerator"] / overall["n_eligible"]
            ),
            "support": contrast["support"],
        }
        resolved_contrib.append(contrast["resolved_sum"])
        lower_num.append(contrast["group_lower_numerator"])
        upper_num.append(contrast["group_upper_numerator"])
    whole = _contrast_on_loans(loans, pair)
    if overall["n_resolved"] > 0:
        if abs(accurate_sum(resolved_contrib) / overall["n_resolved"] - whole["resolved_sum"] / overall["n_resolved"]) > RECONCILE_ATOL:
            raise EvaluationError("partition resolved contributions do not reconcile")
    if overall["n_eligible"] > 0:
        if abs(accurate_sum(lower_num) / overall["n_eligible"] - float(whole["lower"])) > RECONCILE_ATOL:
            raise EvaluationError("partition lower endpoints do not reconcile")
        if abs(accurate_sum(upper_num) / overall["n_eligible"] - float(whole["upper"])) > RECONCILE_ATOL:
            raise EvaluationError("partition upper endpoints do not reconcile")
    payload["reconciled"] = True
    return payload


def age_sensitivity(loans: Sequence[PairedLoan], pair: tuple[str, str]) -> dict[str, Any]:
    restricted = [loan for loan in loans if loan.age_at_most_six]
    contrast = _contrast_on_loans(restricted, pair)
    return {
        "restriction": "age_at_most_six",
        "predictions_unchanged": True,
        "support": contrast["support"],
        "resolved_mean": contrast["resolved_mean"],
        "lower": contrast["lower"],
        "upper": contrast["upper"],
        "interval_class": contrast["interval_class"],
        "undefined_reason": contrast["undefined_reason"],
    }


def evaluate_pairs(loans: Sequence[PairedLoan]) -> dict[str, Any]:
    results = {PAIR_LABELS[pair]: evaluate_contrast(loans, pair) for pair in ORDERED_PAIRS}
    if loans:
        left = results["F_minus_C"]["resolved_mean"]
        mid = results["C_minus_R"]["resolved_mean"]
        total = results["F_minus_R"]["resolved_mean"]
        if left["available"] and mid["available"] and total["available"]:
            if abs((float(left["value"]) + float(mid["value"])) - float(total["value"])) > MEAN_LOSS_ATOL:
                raise EvaluationError("resolved maintenance contrasts are not additive")
    return results


def rows_from_paired_fixture(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Expand compact fixture records into strategy rows for pair_strategy_rows."""
    rows: list[dict[str, Any]] = []
    for record in records:
        for strategy in STRATEGIES:
            rows.append(
                {
                    "loan_identifier": record["loan_identifier"],
                    "decision_month": record["decision_month"],
                    "launch": record["launch"],
                    "specification": record["specification"],
                    "recipe": record["recipe"],
                    "strategy": strategy,
                    "predicted_probability": record["strategy_probs"][strategy],
                    "raw_margin": record["strategy_margins"][strategy],
                    "outcome_state": record["outcome_state"],
                    "binary_label": record["binary_label"],
                    "entry_upb": record["entry_upb"],
                    "age_at_most_six": record["age_at_most_six"],
                    "dti_missing": record["dti_missing"],
                    "mature": record.get("mature", True),
                }
            )
    return rows
