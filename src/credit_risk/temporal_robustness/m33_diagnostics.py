"""M3.3 decision-time and retrospective diagnostics. No policy cutoffs."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from credit_risk.predictive_benchmark.m24_metrics import (
    _fit_intercept_slope,
    _fit_offset,
    brier_score,
    ordering_report,
    within_month_auc,
)
from credit_risk.temporal_robustness.m33_metrics import (
    EvaluationError,
    accurate_sum,
    available,
    logit_probability,
    natural_log_loss,
    unavailable,
)
from credit_risk.temporal_robustness.m33_contract import (
    DECISION_REFERENCE,
    FICO_BIN_QUANTILES,
    MISSING_CATEGORY,
    OVERFLOW_HIGH,
    OVERFLOW_LOW,
    PREDICTOR_FIELDS,
    RELIABILITY_EDGES,
    SCORE_BIN_QUANTILES,
)

CONTINUOUS_FIELDS: tuple[str, ...] = (
    "classic_fico",
    "original_ltv",
    "original_dti",
    "original_principal",
    "contractual_rate",
    "entry_age",
)


def _parse_optional_float(value: Any) -> float | None:
    text = str(value if value is not None else "").strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError as exc:
        raise EvaluationError("predictor value is not numeric") from exc
    if not math.isfinite(number):
        raise EvaluationError("predictor value is not finite")
    return number


def freeze_reference_bins(
    rows: Sequence[Mapping[str, Any]],
    *,
    launch: int,
    specification: str,
    recipe: str,
) -> dict[str, Any]:
    """Fix bins from the launch-January scoring pool. Outcomes are forbidden."""
    if not rows:
        raise EvaluationError("launch reference pool is empty")
    for row in rows:
        leaked = [name for name in row if name in {"outcome_state", "binary_label", "resolution"}]
        if leaked:
            raise EvaluationError("decision-time reference cannot include outcomes")
    edges: dict[str, list[float]] = {}
    for field, quantiles in (("classic_fico", FICO_BIN_QUANTILES),):
        values = sorted(
            parsed
            for parsed in (_parse_optional_float(row.get("predictors", {}).get(field)) for row in rows)
            if parsed is not None
        )
        if not values:
            edges[field] = []
            continue
        edges[field] = [_quantile(values, q) for q in quantiles]
    score_values = sorted(float(row["frozen_score"]) for row in rows)
    score_edges = [_quantile(score_values, q) for q in SCORE_BIN_QUANTILES]
    return {
        "reference": DECISION_REFERENCE,
        "launch": launch,
        "specification": specification,
        "recipe": recipe,
        "n_reference": len(rows),
        "predictor_fields": PREDICTOR_FIELDS,
        "continuous_edges": edges,
        "score_edges": score_edges,
        "missing_category": MISSING_CATEGORY,
        "overflow_low": OVERFLOW_LOW,
        "overflow_high": OVERFLOW_HIGH,
    }


def _quantile(values: Sequence[float], q: float) -> float:
    if not values:
        raise EvaluationError("quantile requested on an empty sample")
    if q <= 0:
        return float(values[0])
    if q >= 1:
        return float(values[-1])
    pos = q * (len(values) - 1)
    left = int(math.floor(pos))
    right = int(math.ceil(pos))
    if left == right:
        return float(values[left])
    weight = pos - left
    return float(values[left]) * (1.0 - weight) + float(values[right]) * weight


def assign_bin(value: float | None, edges: Sequence[float]) -> str:
    if value is None:
        return MISSING_CATEGORY
    if not edges:
        return MISSING_CATEGORY
    if value < edges[0]:
        return OVERFLOW_LOW
    if value > edges[-1]:
        return OVERFLOW_HIGH
    for index in range(len(edges) - 1):
        left = edges[index]
        right = edges[index + 1]
        if index == len(edges) - 2:
            if left <= value <= right:
                return f"bin_{index}"
        elif left <= value < right:
            return f"bin_{index}"
    return OVERFLOW_HIGH


def decision_time_summary(
    rows: Sequence[Mapping[str, Any]],
    reference: Mapping[str, Any],
) -> dict[str, Any]:
    for row in rows:
        leaked = [name for name in row if name in {"outcome_state", "binary_label", "resolution"}]
        if leaked:
            raise EvaluationError("decision-time summary cannot include outcomes")
    n = len(rows)
    missingness = {}
    for field in PREDICTOR_FIELDS:
        missing = sum(1 for row in rows if str((row.get("predictors") or {}).get(field) or "").strip() == "")
        missingness[field] = {"n_missing": missing, "n": n, "rate": None if n == 0 else missing / n}
    fico_bins: dict[str, int] = {}
    score_bins: dict[str, int] = {}
    edges = (reference.get("continuous_edges") or {}).get("classic_fico") or []
    score_edges = reference.get("score_edges") or []
    for row in rows:
        fico = _parse_optional_float((row.get("predictors") or {}).get("classic_fico"))
        fico_bins[assign_bin(fico, edges)] = fico_bins.get(assign_bin(fico, edges), 0) + 1
        score_bins[assign_bin(float(row["frozen_score"]), score_edges)] = (
            score_bins.get(assign_bin(float(row["frozen_score"]), score_edges), 0) + 1
        )
    scores = [float(row["frozen_score"]) for row in rows]
    return {
        "n": n,
        "reference": reference["reference"],
        "missingness": missingness,
        "fico_bins": fico_bins,
        "score_bins": score_bins,
        "mean_frozen_score": None if not scores else accurate_sum(scores) / len(scores),
        "uses_outcomes": False,
    }


def _reliability(probabilities: Sequence[float], labels: Sequence[int]) -> list[dict[str, Any]]:
    bands = []
    for left, right in zip(RELIABILITY_EDGES, RELIABILITY_EDGES[1:]):
        selected = [
            (p, y)
            for p, y in zip(probabilities, labels, strict=True)
            if (p > left or (left == 0.0 and p >= left)) and (p <= right)
        ]
        n = len(selected)
        bands.append(
            {
                "left": left,
                "right": right,
                "n": n,
                "observed": None if n == 0 else sum(y for _, y in selected) / n,
                "predicted": None if n == 0 else accurate_sum(p for p, _ in selected) / n,
            }
        )
    return bands


def retrospective_month(
    *,
    probabilities: Sequence[float],
    margins: Sequence[float],
    labels: Sequence[int],
    states: Sequence[str],
) -> dict[str, Any]:
    if not (len(probabilities) == len(margins) == len(labels) == len(states)):
        raise EvaluationError("retrospective diagnostic inputs are not aligned")
    resolved_idx = [i for i, state in enumerate(states) if state in {"E", "N"}]
    n_events = sum(1 for i in resolved_idx if labels[i] == 1)
    n_negatives = sum(1 for i in resolved_idx if labels[i] == 0)
    n_unresolved = sum(1 for state in states if state == "U")
    n_resolved = len(resolved_idx)
    resolved_p = [probabilities[i] for i in resolved_idx]
    resolved_m = [margins[i] for i in resolved_idx]
    resolved_y = [int(labels[i]) for i in resolved_idx]
    attempted = 1
    if n_resolved == 0:
        empty = unavailable("no_resolved_rows", denominator=0.0)
        diagnostic = {
            "available": False,
            "reason": "no_resolved_rows",
            "intercept": None,
            "slope": None,
        }
        return {
            "n_eligible": len(states),
            "n_events": n_events,
            "n_negatives": n_negatives,
            "n_unresolved": n_unresolved,
            "n_resolved": n_resolved,
            "log_loss": empty.__dict__,
            "brier": empty.__dict__,
            "observed_rate": empty.__dict__,
            "predicted_rate": empty.__dict__,
            "observed_expected": empty.__dict__,
            "auc": empty.__dict__,
            "single_class": False,
            "reliability": _reliability(resolved_p, resolved_y),
            "calibration_in_the_large": diagnostic,
            "calibration_intercept_slope": diagnostic,
            "attempted_calibration_fits": attempted * 2,
            "valid_calibration_fits": 0,
            "undefined_calibration_fits": 2,
            "ordering": ordering_report(list(margins), list(probabilities)).__dict__,
        }
    losses = [natural_log_loss(p, y) for p, y in zip(resolved_p, resolved_y, strict=True)]
    briers = [brier_score(p, y) for p, y in zip(resolved_p, resolved_y, strict=True)]
    observed_num = float(sum(resolved_y))
    predicted_num = accurate_sum(resolved_p)
    log_loss = available(accurate_sum(losses) / n_resolved, numerator=accurate_sum(losses), denominator=float(n_resolved))
    brier = available(accurate_sum(briers) / n_resolved, numerator=accurate_sum(briers), denominator=float(n_resolved))
    observed = available(observed_num / n_resolved, numerator=observed_num, denominator=float(n_resolved))
    predicted = available(predicted_num / n_resolved, numerator=predicted_num, denominator=float(n_resolved))
    if predicted_num == 0.0:
        ratio = unavailable("zero_expected_events", denominator=0.0)
    else:
        ratio = available(observed_num / predicted_num, numerator=observed_num, denominator=predicted_num)
    auc_metric = within_month_auc(resolved_m, resolved_y)
    single_class = n_events == 0 or n_negatives == 0
    logits = np.array([logit_probability(p) for p in resolved_p], dtype=np.float64)
    label_array = np.array(resolved_y, dtype=np.float64)
    large = _fit_offset(logits, label_array)
    slope = _fit_intercept_slope(logits, label_array)
    valid = int(large.available) + int(slope.available)
    undefined = int(not large.available) + int(not slope.available)
    return {
        "n_eligible": len(states),
        "n_events": n_events,
        "n_negatives": n_negatives,
        "n_unresolved": n_unresolved,
        "n_resolved": n_resolved,
        "log_loss": log_loss.__dict__,
        "brier": brier.__dict__,
        "observed_rate": observed.__dict__,
        "predicted_rate": predicted.__dict__,
        "observed_expected": ratio.__dict__,
        "auc": {
            "value": auc_metric.value,
            "available": auc_metric.available,
            "reason": auc_metric.reason,
            "numerator": auc_metric.numerator,
            "denominator": auc_metric.denominator,
        },
        "single_class": single_class,
        "reliability": _reliability(resolved_p, resolved_y),
        "calibration_in_the_large": {
            "available": large.available,
            "reason": large.reason,
            "intercept": large.intercept,
            "slope": large.slope,
            "n_resolved": large.n_resolved,
            "n_events": large.n_events,
        },
        "calibration_intercept_slope": {
            "available": slope.available,
            "reason": slope.reason,
            "intercept": slope.intercept,
            "slope": slope.slope,
            "n_resolved": slope.n_resolved,
            "n_events": slope.n_events,
        },
        "attempted_calibration_fits": 2,
        "valid_calibration_fits": valid,
        "undefined_calibration_fits": undefined,
        "ordering": ordering_report(list(margins), list(probabilities)).__dict__,
        "note": "undefined_fit is a solver status, not a diagnosed cause",
    }


def ranking_agreement(
    margins_f: Sequence[float],
    margins_c: Sequence[float],
    probabilities_f: Sequence[float],
    probabilities_c: Sequence[float],
    labels: Sequence[int],
) -> dict[str, Any]:
    if list(margins_f) != list(margins_c):
        raise EvaluationError("F and C margins must agree after launch")
    auc_f = within_month_auc(margins_f, labels)
    auc_c = within_month_auc(margins_c, labels)
    if auc_f.available and auc_c.available and auc_f.value != auc_c.value:
        raise EvaluationError("valid F and C AUC values must agree")
    order_f = ordering_report(margins_f, probabilities_f)
    order_c = ordering_report(margins_c, probabilities_c)
    return {
        "margins_equal": True,
        "auc_equal_when_valid": (not auc_f.available) or auc_f.value == auc_c.value,
        "f_induced_ties": order_f.n_induced_probability_ties,
        "c_induced_ties": order_c.n_induced_probability_ties,
        "auc_f": auc_f.value,
        "auc_c": auc_c.value,
        "auc_available": auc_f.available,
        "auc_reason": auc_f.reason,
    }


def annual_sparse_calibration(monthly: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_year: dict[str, list[Mapping[str, Any]]] = {}
    for row in monthly:
        year = str(row["decision_month"])[:4]
        by_year.setdefault(year, []).append(row)
    payload = {}
    for year, rows in sorted(by_year.items()):
        attempted = sum(int(row.get("attempted_calibration_fits") or 0) for row in rows)
        valid = sum(int(row.get("valid_calibration_fits") or 0) for row in rows)
        undefined = sum(int(row.get("undefined_calibration_fits") or 0) for row in rows)
        payload[year] = {
            "n_months": len(rows),
            "n_resolved": sum(int(row.get("n_resolved") or 0) for row in rows),
            "attempted_calibration_fits": attempted,
            "valid_calibration_fits": valid,
            "undefined_calibration_fits": undefined,
            "support_note": "annual aggregation of sparse monthly calibration diagnostics",
        }
    return payload


def rolling_blocks(
    monthly: Sequence[Mapping[str, Any]],
    *,
    length: int,
    value_key: str,
) -> dict[str, Any]:
    ordered = sorted(monthly, key=lambda row: str(row["decision_month"]))
    blocks = []
    for start in range(0, len(ordered) - length + 1):
        window = ordered[start : start + length]
        months = [str(row["decision_month"]) for row in window]
        if not _contiguous(months):
            continue
        values = [row.get(value_key) for row in window]
        if any(value is None for value in values):
            continue
        mean = accurate_sum(float(value) for value in values) / float(length)
        blocks.append({"months": tuple(months), "mean": mean})
    means = [block["mean"] for block in blocks]
    return {
        "length": length,
        "n_valid_blocks": len(blocks),
        "range": None if not means else (min(means), max(means)),
        "blocks": blocks,
        "overlapping_blocks_are_dependent": True,
        "bridged_gaps": False,
    }


def _contiguous(months: Sequence[str]) -> bool:
    if not months:
        return False
    def key(month: str) -> int:
        return int(month[:4]) * 12 + int(month[5:7])
    values = [key(month) for month in months]
    return values == list(range(values[0], values[0] + len(values)))
