"""Adversarial synthetic fixtures for the independent M3.3 enumerator.

Every numeric expectation is a hand formula on stored probabilities. Nothing
here calls production evaluation modules or the enumerator itself.
"""

from __future__ import annotations

import math
from typing import Any


LN2 = math.log(2.0)
LN4 = math.log(4.0)
LN9 = math.log(9.0)

# Hand check: one resolved loan with identical C and R, plus opposite U loans.
# Attainable full-pool interval is [-2*ln(4)/3, +2*ln(4)/3].
HAND_CHECK_LOWER = -2.0 * LN4 / 3.0
HAND_CHECK_UPPER = 2.0 * LN4 / 3.0

NEAR_LOW = 1e-12
NEAR_HIGH = 1.0 - 1e-12
NEAR_D1 = math.log(NEAR_HIGH) - math.log(NEAR_LOW)
NEAR_D0 = math.log1p(-NEAR_HIGH) - math.log1p(-NEAR_LOW)


def loan(
    loan_id: str,
    month: str,
    *,
    launch: int = 2010,
    specification: str = "primary",
    recipe: str = "refit",
    probs: dict[str, float],
    margins: dict[str, float] | None = None,
    outcome_state: str = "N",
    entry_upb: str = "100000.00",
    age_at_most_six: bool = True,
    dti_missing: bool = False,
    mature: bool = True,
) -> dict[str, Any]:
    if margins is None:
        margins = {name: 0.0 for name in probs}
    binary_label = {"E": 1, "N": 0, "U": None}[outcome_state]
    return {
        "loan_identifier": loan_id,
        "decision_month": month,
        "launch": launch,
        "specification": specification,
        "recipe": recipe,
        "strategy_probs": dict(probs),
        "strategy_margins": dict(margins),
        "outcome_state": outcome_state,
        "binary_label": binary_label,
        "entry_upb": entry_upb,
        "age_at_most_six": age_at_most_six,
        "dti_missing": dti_missing,
        "mature": mature,
    }


def strategy_row(
    loan_id: str,
    month: str,
    strategy: str,
    probability: float,
    *,
    launch: int = 2010,
    specification: str = "primary",
    recipe: str = "refit",
    outcome_state: str = "N",
    raw_margin: float = 0.0,
    entry_upb: str = "100000.00",
    age_at_most_six: bool = True,
    dti_missing: bool = False,
    mature: bool = True,
) -> dict[str, Any]:
    binary_label = {"E": 1, "N": 0, "U": None}[outcome_state]
    return {
        "loan_identifier": loan_id,
        "decision_month": month,
        "launch": launch,
        "specification": specification,
        "recipe": recipe,
        "strategy": strategy,
        "predicted_probability": probability,
        "raw_margin": raw_margin,
        "outcome_state": outcome_state,
        "binary_label": binary_label,
        "entry_upb": entry_upb,
        "age_at_most_six": age_at_most_six,
        "dti_missing": dti_missing,
        "mature": mature,
    }


def _fcr(p_f: float, p_c: float, p_r: float) -> dict[str, float]:
    return {"F": p_f, "C": p_c, "R": p_r}


# ---------------------------------------------------------------------------
# Valid pools. F is arbitrary whenever the named contrast does not use it.
# ---------------------------------------------------------------------------

HAND_CHECK_RECORDS = [
    loan("resolved-tie", "2010-02", probs=_fcr(0.41, 0.5, 0.5), outcome_state="N"),
    loan("u-low-high", "2010-02", probs=_fcr(0.33, 0.2, 0.8), outcome_state="U"),
    loan("u-high-low", "2010-02", probs=_fcr(0.27, 0.8, 0.2), outcome_state="U"),
]

NO_UNRESOLVED_RECORDS = [
    loan("e-cr", "2010-02", probs=_fcr(0.35, 0.3, 0.6), outcome_state="E"),
    loan("n-cr", "2010-02", probs=_fcr(0.45, 0.4, 0.2), outcome_state="N"),
]

ONLY_UNRESOLVED_RECORDS = [
    loan("u-low-high", "2010-02", probs=_fcr(0.33, 0.2, 0.8), outcome_state="U"),
    loan("u-high-low", "2010-02", probs=_fcr(0.27, 0.8, 0.2), outcome_state="U"),
]

EXACT_TIES_RECORDS = [
    loan("tie-e", "2010-02", probs=_fcr(0.4, 0.4, 0.4), outcome_state="E"),
    loan("tie-n", "2010-02", probs=_fcr(0.4, 0.4, 0.4), outcome_state="N"),
    loan("tie-u", "2010-02", probs=_fcr(0.4, 0.4, 0.4), outcome_state="U"),
]

AGREEMENT_ONLY_ON_U_RECORDS = [
    loan("resolved-disagree", "2010-02", probs=_fcr(0.5, 0.2, 0.4), outcome_state="E"),
    loan("u-agree-a", "2010-02", probs=_fcr(0.5, 0.5, 0.5), outcome_state="U"),
    loan("u-agree-b", "2010-02", probs=_fcr(0.5, 0.5, 0.5), outcome_state="U"),
]

UNEQUAL_MONTH_RECORDS = [
    loan("m1-only", "2010-02", probs=_fcr(0.5, 0.5, 0.5), outcome_state="E"),
    loan("m2-a", "2010-03", probs=_fcr(0.4, 0.25, 0.5), outcome_state="E"),
    loan("m2-b", "2010-03", probs=_fcr(0.4, 0.25, 0.5), outcome_state="E"),
    loan("m2-c", "2010-03", probs=_fcr(0.4, 0.25, 0.5), outcome_state="E"),
]

SINGLE_CLASS_MONTH_RECORDS = [
    loan("jan-e1", "2010-02", probs=_fcr(0.3, 0.3, 0.6), outcome_state="E"),
    loan("jan-e2", "2010-02", probs=_fcr(0.3, 0.3, 0.6), outcome_state="E"),
    loan("feb-n1", "2010-03", probs=_fcr(0.4, 0.4, 0.2), outcome_state="N"),
    loan("feb-n2", "2010-03", probs=_fcr(0.4, 0.4, 0.2), outcome_state="N"),
]

NEAR_SAFEGUARD_RECORDS = [
    loan(
        "resolved-near",
        "2010-02",
        probs=_fcr(0.5, NEAR_LOW, NEAR_HIGH),
        outcome_state="E",
    ),
    loan(
        "unresolved-near",
        "2010-02",
        probs=_fcr(0.5, NEAR_HIGH, NEAR_LOW),
        outcome_state="U",
    ),
]

COMPONENT_NONADDITIVE_RECORDS = [
    loan("resolved-tie", "2010-02", probs=_fcr(0.5, 0.5, 0.5), outcome_state="N"),
    loan("u-swap", "2010-02", probs=_fcr(0.2, 0.8, 0.2), outcome_state="U"),
]

PARTITION_RECORDS = [
    loan(
        "le6-obs-e",
        "2010-02",
        probs=_fcr(0.2, 0.3, 0.6),
        outcome_state="E",
        age_at_most_six=True,
        dti_missing=False,
    ),
    loan(
        "gt6-obs-n",
        "2010-02",
        probs=_fcr(0.4, 0.4, 0.4),
        outcome_state="N",
        age_at_most_six=False,
        dti_missing=False,
    ),
    loan(
        "le6-miss-u",
        "2010-02",
        probs=_fcr(0.3, 0.2, 0.8),
        outcome_state="U",
        age_at_most_six=True,
        dti_missing=True,
    ),
    loan(
        "gt6-miss-u",
        "2010-02",
        probs=_fcr(0.5, 0.5, 0.5),
        outcome_state="U",
        age_at_most_six=False,
        dti_missing=True,
    ),
]

OVERLAP_CONTROL_MAINTENANCE_RECORDS = [
    loan(
        "launch-2008-maintenance",
        "2010-01",
        launch=2008,
        recipe="maintenance",
        probs=_fcr(0.3, 0.25, 0.5),
        outcome_state="E",
        age_at_most_six=False,
    ),
    loan(
        "launch-2010-control",
        "2010-01",
        launch=2010,
        recipe="control",
        probs=_fcr(0.6, 0.4, 0.2),
        outcome_state="N",
        age_at_most_six=True,
    ),
]

SKIPPED_UPDATE_RECORDS = [
    loan(
        "refit-before",
        "2010-02",
        recipe="refit",
        probs=_fcr(0.5, 0.5, 0.5),
        outcome_state="E",
    ),
    loan(
        "carry-forward",
        "2010-03",
        recipe="carry_forward",
        probs=_fcr(0.4, 0.25, 0.5),
        outcome_state="E",
    ),
    loan(
        "refit-after",
        "2010-04",
        recipe="refit",
        probs=_fcr(0.5, 0.5, 0.5),
        outcome_state="E",
    ),
]

TOUCHING_ZERO_RECORDS = [
    loan("resolved-pos", "2010-02", probs=_fcr(0.5, 0.2, 0.8), outcome_state="E"),
    loan("unresolved-opp", "2010-02", probs=_fcr(0.5, 0.8, 0.2), outcome_state="U"),
]

# Extra numeric cases beyond the hand example.
EXTRA_RESOLVED_AND_UNRESOLVED_RECORDS = [
    loan("resolved-e", "2010-02", probs=_fcr(0.4, 0.25, 0.5), outcome_state="E"),
    loan("unresolved", "2010-02", probs=_fcr(0.2, 0.1, 0.9), outcome_state="U"),
]

EXTRA_THREE_UNRESOLVED_RECORDS = [
    loan("u1", "2010-02", probs=_fcr(0.2, 0.3, 0.6), outcome_state="U"),
    loan("u2", "2010-02", probs=_fcr(0.2, 0.3, 0.6), outcome_state="U"),
    loan("u3", "2010-02", probs=_fcr(0.2, 0.3, 0.6), outcome_state="U"),
]


def _pair_expected(
    *,
    n_events: int,
    n_negatives: int,
    n_unresolved: int,
    resolved_sum: float,
    lower: float | None,
    upper: float | None,
    interval_class: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    n_resolved = n_events + n_negatives
    n_eligible = n_resolved + n_unresolved
    resolved_mean = resolved_sum / n_resolved if n_resolved else None
    if lower is None or upper is None:
        width = None
    else:
        width = upper - lower
    payload = {
        "n_events": n_events,
        "n_negatives": n_negatives,
        "n_unresolved": n_unresolved,
        "n_resolved": n_resolved,
        "n_eligible": n_eligible,
        "resolved_sum": resolved_sum,
        "resolved_mean": resolved_mean,
        "lower": lower,
        "upper": upper,
        "width": width,
        "interval_class": interval_class,
    }
    if extra:
        payload.update(extra)
    return payload


FIXTURES: dict[str, dict[str, Any]] = {
    "hand_check_opposite_unresolved": {
        "records": HAND_CHECK_RECORDS,
        "pair": ("C", "R"),
        "notes": (
            "One resolved loan with identical C and R probabilities plus two "
            "unresolved loans with swapped (0.2, 0.8) and (0.8, 0.2). Uniform "
            "completions both give zero."
        ),
        "expected": _pair_expected(
            n_events=0,
            n_negatives=1,
            n_unresolved=2,
            resolved_sum=0.0,
            lower=HAND_CHECK_LOWER,
            upper=HAND_CHECK_UPPER,
            interval_class="straddling_zero",
            extra={
                "uniform_completion_means": (0.0, 0.0),
                "width": 4.0 * LN4 / 3.0,
            },
        ),
    },
    "no_unresolved": {
        "records": NO_UNRESOLVED_RECORDS,
        "pair": ("C", "R"),
        "expected": _pair_expected(
            n_events=1,
            n_negatives=1,
            n_unresolved=0,
            # d(1)=ln(0.6/0.3)=ln(2); d(0)=ln(0.8/0.6)=ln(4/3); S=ln(8/3)
            resolved_sum=math.log(8.0 / 3.0),
            lower=math.log(8.0 / 3.0) / 2.0,
            upper=math.log(8.0 / 3.0) / 2.0,
            interval_class="strictly_positive",
            extra={"width": 0.0, "width_from_logits": 0.0},
        ),
    },
    "only_unresolved": {
        "records": ONLY_UNRESOLVED_RECORDS,
        "pair": ("C", "R"),
        "expected": _pair_expected(
            n_events=0,
            n_negatives=0,
            n_unresolved=2,
            resolved_sum=0.0,
            lower=-LN4,
            upper=LN4,
            interval_class="straddling_zero",
        ),
    },
    "empty_pool": {
        "records": [],
        "pair": ("C", "R"),
        "expected": _pair_expected(
            n_events=0,
            n_negatives=0,
            n_unresolved=0,
            resolved_sum=0.0,
            lower=None,
            upper=None,
            interval_class="undefined",
            extra={
                "resolved_mean": None,
                "width": None,
                "width_from_logits": None,
                "equal_month_resolved_mean": None,
                "equal_month_lower": None,
                "equal_month_upper": None,
                "undefined_reason": "no_eligible_loans",
            },
        ),
    },
    "exact_ties": {
        "records": EXACT_TIES_RECORDS,
        "pair": ("C", "R"),
        "expected": _pair_expected(
            n_events=1,
            n_negatives=1,
            n_unresolved=1,
            resolved_sum=0.0,
            lower=0.0,
            upper=0.0,
            interval_class="collapsed_zero",
            extra={"width": 0.0, "width_from_logits": 0.0},
        ),
    },
    "agreement_only_on_u": {
        "records": AGREEMENT_ONLY_ON_U_RECORDS,
        "pair": ("C", "R"),
        "expected": _pair_expected(
            n_events=1,
            n_negatives=0,
            n_unresolved=2,
            # Resolved d(1)=ln(0.4/0.2)=ln(2); U loans identical so d=0.
            resolved_sum=LN2,
            lower=LN2 / 3.0,
            upper=LN2 / 3.0,
            interval_class="strictly_positive",
            extra={"width": 0.0, "width_from_logits": 0.0},
        ),
    },
    "opposite_disagreements": {
        "records": HAND_CHECK_RECORDS,
        "pair": ("C", "R"),
        "expected": _pair_expected(
            n_events=0,
            n_negatives=1,
            n_unresolved=2,
            resolved_sum=0.0,
            lower=HAND_CHECK_LOWER,
            upper=HAND_CHECK_UPPER,
            interval_class="straddling_zero",
        ),
    },
    "unequal_month_sizes": {
        "records": UNEQUAL_MONTH_RECORDS,
        "pair": ("C", "R"),
        "expected": _pair_expected(
            n_events=4,
            n_negatives=0,
            n_unresolved=0,
            # Month 2010-02: d=0. Month 2010-03: three copies of ln(2).
            resolved_sum=3.0 * LN2,
            lower=3.0 * LN2 / 4.0,
            upper=3.0 * LN2 / 4.0,
            interval_class="strictly_positive",
            extra={
                "equal_month_resolved_mean": LN2 / 2.0,
                "equal_month_lower": LN2 / 2.0,
                "equal_month_upper": LN2 / 2.0,
                "n_resolved_months": 2,
                "n_endpoint_months": 2,
            },
        ),
    },
    "single_class_months": {
        "records": SINGLE_CLASS_MONTH_RECORDS,
        "pair": ("C", "R"),
        "expected": _pair_expected(
            n_events=2,
            n_negatives=2,
            n_unresolved=0,
            # Two E with d=ln(0.6/0.3)=ln(2) and two N with
            # d=ln(0.8/0.6)=ln(4/3). S=2*ln(8/3).
            resolved_sum=2.0 * math.log(8.0 / 3.0),
            lower=0.5 * math.log(8.0 / 3.0),
            upper=0.5 * math.log(8.0 / 3.0),
            interval_class="strictly_positive",
            extra={
                "equal_month_resolved_mean": 0.5 * (LN2 + math.log(4.0 / 3.0)),
                "n_resolved_months": 2,
            },
        ),
    },
    "near_safeguard": {
        "records": NEAR_SAFEGUARD_RECORDS,
        "pair": ("C", "R"),
        "expected": _pair_expected(
            n_events=1,
            n_negatives=0,
            n_unresolved=1,
            resolved_sum=NEAR_D1,
            # Unresolved swap: d(1)=-NEAR_D1, d(0)=-NEAR_D0. min=-NEAR_D1,
            # max=-NEAR_D0. D=2 so lower=0 and upper=(NEAR_D1 - NEAR_D0)/2.
            lower=0.0,
            upper=0.5 * (NEAR_D1 - NEAR_D0),
            interval_class="touching_zero",
        ),
    },
    "component_endpoints_do_not_add": {
        "records": COMPONENT_NONADDITIVE_RECORDS,
        "pair": ("F", "R"),
        "expected": _pair_expected(
            n_events=0,
            n_negatives=1,
            n_unresolved=1,
            resolved_sum=0.0,
            lower=0.0,
            upper=0.0,
            interval_class="collapsed_zero",
        ),
        "component_expected": {
            ("F", "C"): {
                "lower": -LN4 / 2.0,
                "upper": LN4 / 2.0,
            },
            ("C", "R"): {
                "lower": -LN4 / 2.0,
                "upper": LN4 / 2.0,
            },
            ("F", "R"): {
                "lower": 0.0,
                "upper": 0.0,
            },
        },
    },
    "missingness_and_age_partitions": {
        "records": PARTITION_RECORDS,
        "pair": ("C", "R"),
        "expected": _pair_expected(
            n_events=1,
            n_negatives=1,
            n_unresolved=2,
            resolved_sum=LN2,
            lower=(LN2 - LN4) / 4.0,
            upper=(LN2 + LN4) / 4.0,
            interval_class="straddling_zero",
            extra={
                "age_groups": {
                    "age_le_6": {
                        "n_events": 1,
                        "n_negatives": 0,
                        "n_unresolved": 1,
                        "resolved_sum": LN2,
                        "resolved_mean_share": LN2 / 2.0,
                        "lower": (LN2 - LN4) / 4.0,
                        "upper": (LN2 + LN4) / 4.0,
                    },
                    "age_gt_6": {
                        "n_events": 0,
                        "n_negatives": 1,
                        "n_unresolved": 1,
                        "resolved_sum": 0.0,
                        "resolved_mean_share": 0.0,
                        "lower": 0.0,
                        "upper": 0.0,
                    },
                },
                "dti_groups": {
                    "dti_observed": {
                        "n_events": 1,
                        "n_negatives": 1,
                        "n_unresolved": 0,
                        "resolved_sum": LN2,
                        "resolved_mean_share": LN2 / 2.0,
                        "lower": LN2 / 4.0,
                        "upper": LN2 / 4.0,
                    },
                    "dti_missing": {
                        "n_events": 0,
                        "n_negatives": 0,
                        "n_unresolved": 2,
                        "resolved_sum": 0.0,
                        "resolved_mean_share": 0.0,
                        "lower": -LN4 / 4.0,
                        "upper": LN4 / 4.0,
                    },
                },
            },
        ),
    },
    "overlapping_control_maintenance_month": {
        "records": OVERLAP_CONTROL_MAINTENANCE_RECORDS,
        "pair": ("C", "R"),
        "group": True,
        "expected_groups": {
            (2008, "primary"): _pair_expected(
                n_events=1,
                n_negatives=0,
                n_unresolved=0,
                resolved_sum=LN2,
                lower=LN2,
                upper=LN2,
                interval_class="strictly_positive",
                extra={"n_eligible": 1},
            ),
            (2010, "primary"): _pair_expected(
                n_events=0,
                n_negatives=1,
                n_unresolved=0,
                # d(0)=ln((1-0.2)/(1-0.4))=ln(0.8/0.6)=ln(4/3)
                resolved_sum=math.log(4.0 / 3.0),
                lower=math.log(4.0 / 3.0),
                upper=math.log(4.0 / 3.0),
                interval_class="strictly_positive",
                extra={"n_eligible": 1},
            ),
        },
    },
    "skipped_update_carry_forward": {
        "records": SKIPPED_UPDATE_RECORDS,
        "pair": ("C", "R"),
        "expected": _pair_expected(
            n_events=3,
            n_negatives=0,
            n_unresolved=0,
            resolved_sum=LN2,
            lower=LN2 / 3.0,
            upper=LN2 / 3.0,
            interval_class="strictly_positive",
            extra={
                "n_endpoint_months": 3,
                "endpoint_months": ("2010-02", "2010-03", "2010-04"),
                "recipes": ("refit", "carry_forward", "refit"),
            },
        ),
    },
    "touching_zero": {
        "records": TOUCHING_ZERO_RECORDS,
        "pair": ("C", "R"),
        "expected": _pair_expected(
            n_events=1,
            n_negatives=0,
            n_unresolved=1,
            resolved_sum=LN4,
            lower=0.0,
            upper=LN4,
            interval_class="touching_zero",
        ),
    },
    "extra_resolved_and_unresolved": {
        "records": EXTRA_RESOLVED_AND_UNRESOLVED_RECORDS,
        "pair": ("C", "R"),
        "expected": _pair_expected(
            n_events=1,
            n_negatives=0,
            n_unresolved=1,
            # S=ln(0.5/0.25)=ln(2); U: min=-ln(9), max=ln(9); D=2
            resolved_sum=LN2,
            lower=0.5 * (LN2 - LN9),
            upper=0.5 * (LN2 + LN9),
            interval_class="straddling_zero",
        ),
    },
    "extra_three_unresolved_same_direction": {
        "records": EXTRA_THREE_UNRESOLVED_RECORDS,
        "pair": ("C", "R"),
        "expected": _pair_expected(
            n_events=0,
            n_negatives=0,
            n_unresolved=3,
            resolved_sum=0.0,
            # Each U: d(1)=ln(2), d(0)=ln(0.4/0.7)=ln(4/7)
            lower=math.log(4.0 / 7.0),
            upper=LN2,
            interval_class="straddling_zero",
        ),
    },
}


INVALID_PAIRED_FIXTURES: dict[str, dict[str, Any]] = {
    "missing_R": {
        "records": [
            loan(
                "missing-r",
                "2010-02",
                probs={"F": 0.2, "C": 0.3},
                outcome_state="E",
            )
        ],
        "pair": ("C", "R"),
        "match": "missing strategy key",
    },
    "extra_strategy_key": {
        "records": [
            loan(
                "extra-x",
                "2010-02",
                probs={"F": 0.2, "C": 0.3, "R": 0.4, "X": 0.5},
                outcome_state="E",
            )
        ],
        "pair": ("C", "R"),
        "match": "extra strategy key",
    },
    "immature_month": {
        "records": [
            loan(
                "immature",
                "2010-02",
                probs=_fcr(0.2, 0.3, 0.4),
                outcome_state="E",
                mature=False,
            )
        ],
        "pair": ("C", "R"),
        "match": "immature month",
    },
    "extra_record_key": {
        "records": [
            {
                **loan("extra-field", "2010-02", probs=_fcr(0.2, 0.3, 0.4)),
                "unexpected": True,
            }
        ],
        "pair": ("C", "R"),
        "match": "extra record key",
    },
    "inconsistent_outcome": {
        "records": [
            {
                **loan("bad-label", "2010-02", probs=_fcr(0.2, 0.3, 0.4), outcome_state="U"),
                "binary_label": 1,
            }
        ],
        "pair": ("C", "R"),
        "match": "inconsistent outcome",
    },
}


INVALID_STRATEGY_ROW_FIXTURES: dict[str, dict[str, Any]] = {
    "duplicate_key": {
        "rows": [
            strategy_row("dup", "2010-02", "F", 0.2, outcome_state="E"),
            strategy_row("dup", "2010-02", "C", 0.3, outcome_state="E"),
            strategy_row("dup", "2010-02", "R", 0.4, outcome_state="E"),
            strategy_row("dup", "2010-02", "C", 0.35, outcome_state="E"),
        ],
        "match": "duplicate strategy key",
    },
    "missing_R_rows": {
        "rows": [
            strategy_row("miss", "2010-02", "F", 0.2, outcome_state="N"),
            strategy_row("miss", "2010-02", "C", 0.3, outcome_state="N"),
        ],
        "match": "missing strategy key",
    },
    "extra_strategy_rows": {
        "rows": [
            strategy_row("extra", "2010-02", "F", 0.2),
            strategy_row("extra", "2010-02", "C", 0.3),
            strategy_row("extra", "2010-02", "R", 0.4),
            {**strategy_row("extra", "2010-02", "R", 0.4), "strategy": "X"},
        ],
        "match": "extra strategy key",
    },
}
