"""Independent paired log-loss bound enumerator for M3.3.

This module is a test-only scientific reference. It does not import production
evaluation helpers. Losses are computed from completed binary labels using the
natural logarithm of stored safeguarded probabilities, with no re-clipping.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from itertools import product
from typing import Any, Mapping, Sequence


ATOL = 1e-12
MAX_ENUMERATION_U = 12

STRATEGIES: tuple[str, ...] = ("F", "C", "R")
ORDERED_PAIRS: tuple[tuple[str, str], ...] = (("C", "R"), ("F", "C"), ("F", "R"))
PAIR_LABELS: dict[tuple[str, str], str] = {
    ("C", "R"): "C_minus_R",
    ("F", "C"): "F_minus_C",
    ("F", "R"): "F_minus_R",
}

PAIRED_RECORD_FIELDS: tuple[str, ...] = (
    "loan_identifier",
    "decision_month",
    "launch",
    "specification",
    "recipe",
    "strategy_probs",
    "strategy_margins",
    "outcome_state",
    "binary_label",
    "entry_upb",
    "age_at_most_six",
    "dti_missing",
    "mature",
)

STRATEGY_ROW_FIELDS: tuple[str, ...] = (
    "loan_identifier",
    "decision_month",
    "launch",
    "specification",
    "recipe",
    "strategy",
    "predicted_probability",
    "raw_margin",
    "outcome_state",
    "binary_label",
    "entry_upb",
    "age_at_most_six",
    "dti_missing",
    "mature",
)

JOIN_KEY_FIELDS: tuple[str, ...] = (
    "loan_identifier",
    "decision_month",
    "launch",
    "specification",
    "recipe",
)

OUTCOME_STATES: tuple[str, ...] = ("E", "N", "U")
RESOLVED_STATES: tuple[str, ...] = ("E", "N")
INTERVAL_CLASSES: tuple[str, ...] = (
    "strictly_positive",
    "strictly_negative",
    "touching_zero",
    "straddling_zero",
    "collapsed_zero",
    "undefined",
)
AGE_GROUPS: tuple[str, ...] = ("age_le_6", "age_gt_6")
DTI_GROUPS: tuple[str, ...] = ("dti_observed", "dti_missing")

_MONTH_RE = re.compile(r"^\d{4}-\d{2}$")


def log_loss(probability: float, label: int) -> float:
    """Natural-log binary log loss on a stored probability in (0, 1)."""
    _require_open_unit_interval(probability, "probability")
    if label == 1:
        return -math.log(probability)
    if label == 0:
        return -math.log1p(-probability)
    raise ValueError("inconsistent binary label")


def paired_diff(probability_a: float, probability_b: float, label: int) -> float:
    """d(y) = loss(A, y) - loss(B, y). Positive favors B."""
    if label == 1:
        return math.log(probability_b) - math.log(probability_a)
    if label == 0:
        return math.log1p(-probability_b) - math.log1p(-probability_a)
    raise ValueError("inconsistent binary label")


def logit(probability: float) -> float:
    """logit(p) = ln(p) - ln(1-p), using log1p for the second term."""
    _require_open_unit_interval(probability, "probability")
    return math.log(probability) - math.log1p(-probability)


def interval_class(
    lower: float | None,
    upper: float | None,
    *,
    atol: float = ATOL,
) -> str:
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
    raise ValueError("inconsistent interval endpoints")


def validate_paired_record(
    record: Mapping[str, Any],
    *,
    required_strategies: Sequence[str] = STRATEGIES,
) -> None:
    extra = set(record) - set(PAIRED_RECORD_FIELDS)
    missing = set(PAIRED_RECORD_FIELDS) - set(record)
    if extra:
        raise ValueError(f"extra record key {sorted(extra)}")
    if missing:
        raise ValueError(f"missing record key {sorted(missing)}")
    if not isinstance(record["loan_identifier"], str) or not record["loan_identifier"]:
        raise ValueError("inconsistent loan_identifier")
    if not isinstance(record["decision_month"], str) or not _MONTH_RE.match(
        record["decision_month"]
    ):
        raise ValueError("inconsistent decision_month")
    if type(record["launch"]) is not int:
        raise ValueError("inconsistent launch")
    if not isinstance(record["specification"], str) or not record["specification"]:
        raise ValueError("inconsistent specification")
    if not isinstance(record["recipe"], str) or not record["recipe"]:
        raise ValueError("inconsistent recipe")
    if record["mature"] is not True:
        raise ValueError("immature month")
    if record["outcome_state"] not in OUTCOME_STATES:
        raise ValueError("inconsistent outcome_state")
    label = record["binary_label"]
    state = record["outcome_state"]
    if state == "U":
        if label is not None:
            raise ValueError("inconsistent outcome")
    elif state == "E":
        if label != 1 or type(label) is not int:
            raise ValueError("inconsistent outcome")
    elif state == "N":
        if label != 0 or type(label) is not int:
            raise ValueError("inconsistent outcome")
    if type(record["age_at_most_six"]) is not bool:
        raise ValueError("inconsistent age_at_most_six")
    if type(record["dti_missing"]) is not bool:
        raise ValueError("inconsistent dti_missing")
    if not isinstance(record["entry_upb"], str) or not record["entry_upb"]:
        raise ValueError("inconsistent entry_upb")
    _validate_strategy_map(
        record["strategy_probs"],
        record["strategy_margins"],
        required_strategies=required_strategies,
    )


def join_strategy_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    required_strategies: Sequence[str] = STRATEGIES,
) -> list[dict[str, Any]]:
    """Join one-row-per-strategy records into paired loan dicts.

    Duplicate strategy keys, extra strategy names, missing required strategies,
    and inconsistent outcomes across strategies raise ValueError.
    """
    groups: dict[tuple[Any, ...], dict[str, Mapping[str, Any]]] = {}
    for row in rows:
        extra = set(row) - set(STRATEGY_ROW_FIELDS)
        missing = set(STRATEGY_ROW_FIELDS) - set(row)
        if extra:
            raise ValueError(f"extra record key {sorted(extra)}")
        if missing:
            raise ValueError(f"missing record key {sorted(missing)}")
        strategy = row["strategy"]
        if strategy not in STRATEGIES:
            raise ValueError(f"extra strategy key {strategy!r}")
        key = tuple(row[name] for name in JOIN_KEY_FIELDS)
        by_strategy = groups.setdefault(key, {})
        if strategy in by_strategy:
            raise ValueError(f"duplicate strategy key {strategy!r}")
        by_strategy[strategy] = row

    paired: list[dict[str, Any]] = []
    required = tuple(required_strategies)
    for key, by_strategy in groups.items():
        missing_strategies = [name for name in required if name not in by_strategy]
        if missing_strategies:
            raise ValueError(f"missing strategy key {missing_strategies}")
        template = next(iter(by_strategy.values()))
        for other in by_strategy.values():
            if other["outcome_state"] != template["outcome_state"]:
                raise ValueError("inconsistent outcome")
            if other["binary_label"] != template["binary_label"]:
                raise ValueError("inconsistent outcome")
            if other["mature"] != template["mature"]:
                raise ValueError("inconsistent outcome")
        paired.append(
            {
                "loan_identifier": template["loan_identifier"],
                "decision_month": template["decision_month"],
                "launch": template["launch"],
                "specification": template["specification"],
                "recipe": template["recipe"],
                "strategy_probs": {
                    name: by_strategy[name]["predicted_probability"]
                    for name in by_strategy
                },
                "strategy_margins": {
                    name: by_strategy[name]["raw_margin"] for name in by_strategy
                },
                "outcome_state": template["outcome_state"],
                "binary_label": template["binary_label"],
                "entry_upb": template["entry_upb"],
                "age_at_most_six": template["age_at_most_six"],
                "dti_missing": template["dti_missing"],
                "mature": template["mature"],
            }
        )
    for record in paired:
        validate_paired_record(record, required_strategies=required)
    return paired


def evaluate_pair(
    records: Sequence[Mapping[str, Any]],
    pair: tuple[str, str],
    *,
    atol: float = ATOL,
) -> dict[str, Any]:
    """Enumerate full-pool mean-difference bounds for one ordered pair (A, B)."""
    strategy_a, strategy_b = pair
    pool = [dict(record) for record in records]
    if pool:
        _require_homogeneous(pool)
        _reject_duplicate_loans(pool)
        for record in pool:
            validate_paired_record(
                record, required_strategies=(strategy_a, strategy_b)
            )

    counts = _counts(pool)
    resolved_sum = _resolved_sum(pool, pair)
    closed = _closed_form_bounds(pool, pair, resolved_sum=resolved_sum)
    n_eligible = counts["n_eligible"]
    n_resolved = counts["n_resolved"]
    n_unresolved = counts["n_unresolved"]

    completions: list[dict[str, Any]] | None = None
    if n_eligible == 0:
        lower = None
        upper = None
        width = None
        width_from_logits = None
        resolved_mean = None
        undefined_reason = "no_eligible_loans"
    else:
        resolved_mean = resolved_sum / n_resolved if n_resolved > 0 else None
        width_from_logits = closed["logit_width_numerator"] / n_eligible
        if n_unresolved <= MAX_ENUMERATION_U:
            completions = _enumerate_completions(pool, pair)
            means = [item["mean"] for item in completions]
            lower = min(means)
            upper = max(means)
        else:
            lower = closed["lower"]
            upper = closed["upper"]
        width = upper - lower
        undefined_reason = None

    equal_month = _equal_month_summaries(pool, pair)
    result = {
        "pair": pair,
        "pair_label": PAIR_LABELS[pair],
        "n_events": counts["n_events"],
        "n_negatives": counts["n_negatives"],
        "n_unresolved": n_unresolved,
        "n_resolved": n_resolved,
        "n_eligible": n_eligible,
        "resolved_sum": resolved_sum,
        "resolved_mean": resolved_mean,
        "lower": lower,
        "upper": upper,
        "width": width,
        "width_from_logits": width_from_logits,
        "interval_class": interval_class(lower, upper, atol=atol),
        "undefined_reason": undefined_reason,
        "equal_month_resolved_mean": equal_month["equal_month_resolved_mean"],
        "equal_month_lower": equal_month["equal_month_lower"],
        "equal_month_upper": equal_month["equal_month_upper"],
        "resolved_months": equal_month["resolved_months"],
        "endpoint_months": equal_month["endpoint_months"],
        "n_resolved_months": len(equal_month["resolved_months"]),
        "n_endpoint_months": len(equal_month["endpoint_months"]),
        "completions": completions,
        "closed_form": closed,
        "age_groups": {
            name: _group_contribution(
                pool,
                pair,
                resolved_sum_group=_resolved_sum(
                    _age_subset(pool, name), pair
                ),
                subset=_age_subset(pool, name),
                overall_resolved=n_resolved,
                overall_eligible=n_eligible,
            )
            for name in AGE_GROUPS
        },
        "dti_groups": {
            name: _group_contribution(
                pool,
                pair,
                resolved_sum_group=_resolved_sum(
                    _dti_subset(pool, name), pair
                ),
                subset=_dti_subset(pool, name),
                overall_resolved=n_resolved,
                overall_eligible=n_eligible,
            )
            for name in DTI_GROUPS
        },
    }
    return result


def evaluate_pool(
    records: Sequence[Mapping[str, Any]],
    *,
    atol: float = ATOL,
) -> dict[tuple[str, str], dict[str, Any]]:
    pool = [dict(record) for record in records]
    if pool:
        _require_homogeneous(pool)
        _reject_duplicate_loans(pool)
        for record in pool:
            validate_paired_record(record, required_strategies=STRATEGIES)
    return {pair: evaluate_pair(pool, pair, atol=atol) for pair in ORDERED_PAIRS}


def evaluate_grouped(
    records: Sequence[Mapping[str, Any]],
    *,
    atol: float = ATOL,
) -> dict[tuple[int, str], dict[tuple[str, str], dict[str, Any]]]:
    """Evaluate each (launch, specification) pool separately. Never pool launches."""
    groups: dict[tuple[int, str], list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        validate_paired_record(record, required_strategies=STRATEGIES)
        groups[(record["launch"], record["specification"])].append(record)
    return {
        key: evaluate_pool(group_records, atol=atol)
        for key, group_records in sorted(groups.items())
    }


def closed_form_bounds(
    records: Sequence[Mapping[str, Any]],
    pair: tuple[str, str],
) -> dict[str, float | None]:
    pool = list(records)
    return _closed_form_bounds(pool, pair, resolved_sum=_resolved_sum(pool, pair))


def _require_open_unit_interval(value: float, name: str) -> None:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise ValueError(f"inconsistent {name}")
    if not 0.0 < float(value) < 1.0:
        raise ValueError(f"inconsistent {name} outside (0, 1)")


def _validate_strategy_map(
    probs: Any,
    margins: Any,
    *,
    required_strategies: Sequence[str],
) -> None:
    if not isinstance(probs, dict) or not isinstance(margins, dict):
        raise ValueError("inconsistent strategy maps")
    extra = set(probs) - set(STRATEGIES)
    if extra:
        raise ValueError(f"extra strategy key {sorted(extra)}")
    extra_margins = set(margins) - set(STRATEGIES)
    if extra_margins:
        raise ValueError(f"extra strategy key {sorted(extra_margins)}")
    if set(probs) != set(margins):
        raise ValueError("inconsistent strategy maps")
    missing = [name for name in required_strategies if name not in probs]
    if missing:
        raise ValueError(f"missing strategy key {missing}")
    for name, probability in probs.items():
        _require_open_unit_interval(probability, f"strategy_probs[{name}]")
    for name, margin in margins.items():
        if type(margin) is bool or not isinstance(margin, (int, float)):
            raise ValueError(f"inconsistent strategy_margins[{name}]")


def _require_homogeneous(records: Sequence[Mapping[str, Any]]) -> None:
    launches = {record["launch"] for record in records}
    specifications = {record["specification"] for record in records}
    if len(launches) > 1 or len(specifications) > 1:
        raise ValueError("mixed launch or specification")


def _reject_duplicate_loans(records: Sequence[Mapping[str, Any]]) -> None:
    seen: set[tuple[Any, ...]] = set()
    for record in records:
        key = (
            record["loan_identifier"],
            record["decision_month"],
            record["launch"],
            record["specification"],
        )
        if key in seen:
            raise ValueError("duplicate loan key")
        seen.add(key)


def _counts(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    n_events = sum(1 for record in records if record["outcome_state"] == "E")
    n_negatives = sum(1 for record in records if record["outcome_state"] == "N")
    n_unresolved = sum(1 for record in records if record["outcome_state"] == "U")
    return {
        "n_events": n_events,
        "n_negatives": n_negatives,
        "n_unresolved": n_unresolved,
        "n_resolved": n_events + n_negatives,
        "n_eligible": n_events + n_negatives + n_unresolved,
    }


def _resolved_sum(records: Sequence[Mapping[str, Any]], pair: tuple[str, str]) -> float:
    strategy_a, strategy_b = pair
    total = 0.0
    for record in records:
        if record["outcome_state"] not in RESOLVED_STATES:
            continue
        total += paired_diff(
            record["strategy_probs"][strategy_a],
            record["strategy_probs"][strategy_b],
            record["binary_label"],
        )
    return total


def _closed_form_bounds(
    records: Sequence[Mapping[str, Any]],
    pair: tuple[str, str],
    *,
    resolved_sum: float,
) -> dict[str, float | None]:
    strategy_a, strategy_b = pair
    n_eligible = len(records)
    sum_min = 0.0
    sum_max = 0.0
    logit_width_numerator = 0.0
    for record in records:
        if record["outcome_state"] != "U":
            continue
        probability_a = record["strategy_probs"][strategy_a]
        probability_b = record["strategy_probs"][strategy_b]
        d0 = paired_diff(probability_a, probability_b, 0)
        d1 = paired_diff(probability_a, probability_b, 1)
        sum_min += min(d0, d1)
        sum_max += max(d0, d1)
        logit_width_numerator += abs(logit(probability_b) - logit(probability_a))
    if n_eligible == 0:
        return {
            "lower": None,
            "upper": None,
            "sum_min": 0.0,
            "sum_max": 0.0,
            "logit_width_numerator": 0.0,
        }
    return {
        "lower": (resolved_sum + sum_min) / n_eligible,
        "upper": (resolved_sum + sum_max) / n_eligible,
        "sum_min": sum_min,
        "sum_max": sum_max,
        "logit_width_numerator": logit_width_numerator,
    }


def _unresolved_records(
    records: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    return sorted(
        [record for record in records if record["outcome_state"] == "U"],
        key=lambda record: (record["decision_month"], record["loan_identifier"]),
    )


def _enumerate_completions(
    records: Sequence[Mapping[str, Any]],
    pair: tuple[str, str],
) -> list[dict[str, Any]]:
    """Recompute the full-pool mean difference for every binary completion of U."""
    unresolved = _unresolved_records(records)
    strategy_a, strategy_b = pair
    resolved_part = _resolved_sum(records, pair)
    n_eligible = len(records)
    completions: list[dict[str, Any]] = []
    if n_eligible == 0:
        return completions
    bit_rows = list(product((0, 1), repeat=len(unresolved))) or [()]
    for bits in bit_rows:
        assigned: dict[str, int] = {}
        total = resolved_part
        for bit, record in zip(bits, unresolved, strict=True):
            assigned[record["loan_identifier"]] = bit
            total += paired_diff(
                record["strategy_probs"][strategy_a],
                record["strategy_probs"][strategy_b],
                bit,
            )
        for record in records:
            if record["outcome_state"] in RESOLVED_STATES:
                assigned[record["loan_identifier"]] = record["binary_label"]
        mean = total / n_eligible
        completions.append(
            {
                "bits": bits,
                "labels": assigned,
                "mean": mean,
                "equal_month_mean": _equal_month_mean_from_labels(
                    records, pair, assigned
                ),
            }
        )
    return completions


def _equal_month_mean_from_labels(
    records: Sequence[Mapping[str, Any]],
    pair: tuple[str, str],
    labels: Mapping[str, int],
) -> float | None:
    by_month: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        by_month[record["decision_month"]].append(record)
    month_means: list[float] = []
    strategy_a, strategy_b = pair
    for month in sorted(by_month):
        month_records = by_month[month]
        if not month_records:
            continue
        total = 0.0
        for record in month_records:
            total += paired_diff(
                record["strategy_probs"][strategy_a],
                record["strategy_probs"][strategy_b],
                labels[record["loan_identifier"]],
            )
        month_means.append(total / len(month_records))
    if not month_means:
        return None
    return sum(month_means) / len(month_means)


def _equal_month_summaries(
    records: Sequence[Mapping[str, Any]],
    pair: tuple[str, str],
) -> dict[str, Any]:
    by_month: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        by_month[record["decision_month"]].append(record)

    resolved_months: list[str] = []
    endpoint_months: list[str] = []
    resolved_means: list[float] = []
    lowers: list[float] = []
    uppers: list[float] = []
    for month in sorted(by_month):
        month_records = by_month[month]
        counts = _counts(month_records)
        if counts["n_resolved"] > 0:
            resolved_months.append(month)
            resolved_means.append(
                _resolved_sum(month_records, pair) / counts["n_resolved"]
            )
        if counts["n_eligible"] > 0:
            endpoint_months.append(month)
            month_result = _month_endpoints(month_records, pair)
            lowers.append(month_result["lower"])
            uppers.append(month_result["upper"])

    return {
        "resolved_months": tuple(resolved_months),
        "endpoint_months": tuple(endpoint_months),
        "equal_month_resolved_mean": (
            sum(resolved_means) / len(resolved_means) if resolved_means else None
        ),
        "equal_month_lower": sum(lowers) / len(lowers) if lowers else None,
        "equal_month_upper": sum(uppers) / len(uppers) if uppers else None,
    }


def _month_endpoints(
    records: Sequence[Mapping[str, Any]],
    pair: tuple[str, str],
) -> dict[str, float]:
    """Enumerate completions inside one month, then take that month's extrema."""
    n_eligible = len(records)
    n_unresolved = sum(1 for record in records if record["outcome_state"] == "U")
    if n_eligible == 0:
        raise ValueError("empty denominators")
    if n_unresolved <= MAX_ENUMERATION_U:
        completions = _enumerate_completions(records, pair)
        means = [item["mean"] for item in completions]
        return {"lower": min(means), "upper": max(means)}
    closed = _closed_form_bounds(
        records, pair, resolved_sum=_resolved_sum(records, pair)
    )
    assert closed["lower"] is not None and closed["upper"] is not None
    return {"lower": closed["lower"], "upper": closed["upper"]}


def _age_subset(
    records: Sequence[Mapping[str, Any]], name: str
) -> list[Mapping[str, Any]]:
    want_le_six = name == "age_le_6"
    return [
        record
        for record in records
        if record["age_at_most_six"] is want_le_six
    ]


def _dti_subset(
    records: Sequence[Mapping[str, Any]], name: str
) -> list[Mapping[str, Any]]:
    want_missing = name == "dti_missing"
    return [
        record
        for record in records
        if record["dti_missing"] is want_missing
    ]


def _group_contribution(
    records: Sequence[Mapping[str, Any]],
    pair: tuple[str, str],
    *,
    resolved_sum_group: float,
    subset: Sequence[Mapping[str, Any]],
    overall_resolved: int,
    overall_eligible: int,
) -> dict[str, Any]:
    counts = _counts(subset)
    closed = _closed_form_bounds(
        subset, pair, resolved_sum=resolved_sum_group
    )
    if overall_resolved > 0:
        resolved_mean_share = resolved_sum_group / overall_resolved
    else:
        resolved_mean_share = None
    if overall_eligible > 0:
        numerator_lower = resolved_sum_group + closed["sum_min"]
        numerator_upper = resolved_sum_group + closed["sum_max"]
        lower = numerator_lower / overall_eligible
        upper = numerator_upper / overall_eligible
        width = (numerator_upper - numerator_lower) / overall_eligible
    else:
        numerator_lower = 0.0
        numerator_upper = 0.0
        lower = None
        upper = None
        width = None
    return {
        "n_events": counts["n_events"],
        "n_negatives": counts["n_negatives"],
        "n_unresolved": counts["n_unresolved"],
        "n_resolved": counts["n_resolved"],
        "n_eligible": counts["n_eligible"],
        "resolved_sum": resolved_sum_group,
        "resolved_mean_share": resolved_mean_share,
        "lower": lower,
        "upper": upper,
        "width": width,
        "numerator_lower": numerator_lower,
        "numerator_upper": numerator_upper,
    }


