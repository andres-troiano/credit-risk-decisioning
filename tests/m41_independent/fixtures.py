"""Invented tiny M4.1 fixtures. Synthetic keys, months, balances and payoffs only."""

from __future__ import annotations

import copy
import math
from typing import Any

try:
    from .oracle import (
        ALL_RECIPES,
        LAUNCHES,
        compute_pins_from_stage,
        sha256_hex,
    )
except ImportError:
    from oracle import (
        ALL_RECIPES,
        LAUNCHES,
        compute_pins_from_stage,
        sha256_hex,
    )

SYN_MONTH = "2009-03"
SYN_LAUNCH = 2008


def _loan(
    key: str,
    upb: str,
    a_A: int,
    a_B: int,
    G: str,
    L: str,
    state: str,
    y: int | None,
    decision_month: str = SYN_MONTH,
    launch: int | None = None,
) -> dict[str, Any]:
    row = {
        "key": key,
        "upb": upb,
        "a_A": a_A,
        "a_B": a_B,
        "G": G,
        "L": L,
        "state": state,
        "y": y,
        "decision_month": decision_month,
    }
    if launch is not None:
        row["launch"] = launch
    return row


def _candidate(
    key: str,
    margin: float,
    probability: float,
    upb: str,
    *,
    strategy: str = "F",
    month: str = SYN_MONTH,
    launch: int = SYN_LAUNCH,
    recipe: str = "RCS-01",
) -> dict[str, Any]:
    return {
        "loan_identifier": key,
        "decision_month": month,
        "launch": launch,
        "recipe": recipe,
        "strategy": strategy,
        "oriented_margin": margin,
        "predicted_probability": probability,
        "entry_upb": upb,
    }


def _outcome(key: str, state: str, month: str = SYN_MONTH) -> dict[str, Any]:
    label: int | None
    if state == "E":
        label = 1
    elif state == "N":
        label = 0
    else:
        label = None
    return {
        "loan_identifier": key,
        "decision_month": month,
        "outcome_state": state,
        "binary_label": label,
        "mature": True,
    }


def _base_stage() -> dict[str, Any]:
    predictions = []
    for launch in LAUNCHES:
        for recipe in ALL_RECIPES:
            predictions.append(
                {
                    "launch": launch,
                    "recipe": recipe,
                    "n_rows": 3,
                    "fingerprint": f"SYN-{launch}-{recipe}",
                    "prob_sample": "0.17",
                }
            )
    return {
        "outcome_handle": None,
        "upstream_identity": "synthetic-upstream-m41-v1",
        "code_schema_versions": {
            "contract": "m4.1-portfolio-decisioning-v1",
            "seal": "m4.1-decision-seal-v1",
        },
        "calendar": {
            "entry_max": "2018-09",
            "followup_limit": "2020-09",
            "eval_cutoff": "2020-12",
        },
        "exposure": {"weightings": ["count", "upb"]},
        "policies": ["absolute_risk_limit", "fixed_share", "scenario_value"],
        "tie_rules": {"fixed_share": "margin_then_canonical_key"},
        "scenarios": {"illustrative_scale": "0.10"},
        "partition_inventory": ["2009-03", "2009-04"],
        "canonical_decision_bytes": "SYN-DECISION-BYTES-v1",
        "prepared_configuration": {
            "source": "synthetic-prepared",
            "recipes": list(ALL_RECIPES),
        },
        "seal_configuration": {
            "source": "synthetic-seal",
            "bind": "independent",
        },
        "predictions": predictions,
    }


def _integrity_case(case_id: str, mutator) -> dict[str, Any]:
    stage = _base_stage()
    expected = compute_pins_from_stage(stage)
    mutator(stage, expected)
    covers = (
        ["each external pin failing separately"]
        if case_id.startswith("INT_PIN_")
        else ["LIN-01 corruption fails before filter"]
    )
    return {
        "case_id": case_id,
        "kind": "integrity",
        "covers": covers,
        "stage": stage,
        "expected_pins": expected,
    }


def _fail_prepared(stage, expected) -> None:
    expected["prepared_configuration"] = "0" * 64


def _fail_seal(stage, expected) -> None:
    expected["seal_configuration"] = "1" * 64


def _fail_prediction(stage, expected) -> None:
    expected["prediction_seal"] = "2" * 64


def _fail_bind(stage, expected) -> None:
    expected["stage_bind"] = "3" * 64


def _corrupt_lin01(stage, expected) -> None:
    for row in stage["predictions"]:
        if row["recipe"] == "LIN-01" and row["launch"] == 2008:
            row["prob_sample"] = "0.99"
            row["fingerprint"] = "SYN-CORRUPT-LIN-01"
            break
    # Expected pins stay at the uncorrupted independently supplied values.


METRIC_CASES: list[dict[str, Any]] = [
    {
        "case_id": "MET_NO_UNRESOLVED",
        "kind": "metric",
        "covers": ["no unresolved loans"],
        "loans": [
            _loan("SYN-N01", "100.00", 1, 1, "1.00", "9.00", "N", 0),
            _loan("SYN-N02", "250.50", 1, 0, "2.505", "22.545", "E", 1),
            _loan("SYN-N03", "80.25", 0, 1, "0.8025", "7.2225", "N", 0),
            _loan("SYN-N04", "40.00", 0, 0, "0.40", "3.60", "E", 1),
        ],
    },
    {
        "case_id": "MET_ALL_UNRESOLVED",
        "kind": "metric",
        "covers": ["all unresolved"],
        "loans": [
            _loan("SYN-U01", "110.00", 1, 1, "1.10", "9.90", "U", None),
            _loan("SYN-U02", "90.00", 1, 0, "0.90", "8.10", "U", None),
            _loan("SYN-U03", "70.00", 0, 1, "0.70", "6.30", "U", None),
        ],
    },
    {
        "case_id": "MET_COMMON_U_UNEQUAL_DENOM",
        "kind": "metric",
        "covers": ["common unresolved selection with unequal selected denominators"],
        "loans": [
            _loan("SYN-C01", "100.00", 1, 1, "1.00", "9.00", "U", None),
            _loan("SYN-C02", "100.00", 1, 0, "1.00", "9.00", "E", 1),
            _loan("SYN-C03", "100.00", 1, 0, "1.00", "9.00", "N", 0),
            _loan("SYN-C04", "100.00", 0, 1, "1.00", "9.00", "N", 0),
            _loan("SYN-C05", "100.00", 0, 0, "1.00", "9.00", "E", 1),
        ],
    },
    {
        "case_id": "MET_OPPOSITE_SWITCHES",
        "kind": "metric",
        "covers": ["opposite switches"],
        "loans": [
            _loan("SYN-O01", "120.00", 1, 0, "1.20", "10.80", "E", 1),
            _loan("SYN-O02", "130.00", 0, 1, "1.30", "11.70", "N", 0),
            _loan("SYN-O03", "140.00", 1, 1, "1.40", "12.60", "N", 0),
            _loan("SYN-O04", "150.00", 1, 0, "1.50", "13.50", "U", None),
            _loan("SYN-O05", "160.00", 0, 1, "1.60", "14.40", "U", None),
        ],
    },
    {
        "case_id": "MET_UNEQUAL_UPB_EQUAL_COUNTS",
        "kind": "metric",
        "covers": ["unequal UPB at equal counts"],
        "loans": [
            _loan("SYN-W01", "10.00", 1, 0, "0.10", "0.90", "E", 1),
            _loan("SYN-W02", "400.00", 0, 1, "4.00", "36.00", "E", 1),
            _loan("SYN-W03", "25.00", 1, 0, "0.25", "2.25", "N", 0),
            _loan("SYN-W04", "15.00", 0, 1, "0.15", "1.35", "N", 0),
            _loan("SYN-W05", "50.00", 1, 1, "0.50", "4.50", "U", None),
        ],
    },
    {
        "case_id": "MET_EMPTY_A",
        "kind": "metric",
        "covers": ["one empty portfolio"],
        "loans": [
            _loan("SYN-EA1", "75.00", 0, 1, "0.75", "6.75", "E", 1),
            _loan("SYN-EA2", "85.00", 0, 1, "0.85", "7.65", "N", 0),
            _loan("SYN-EA3", "95.00", 0, 0, "0.95", "8.55", "U", None),
        ],
    },
    {
        "case_id": "MET_BOTH_EMPTY",
        "kind": "metric",
        "covers": ["both empty"],
        "loans": [
            _loan("SYN-BE1", "60.00", 0, 0, "0.60", "5.40", "E", 1),
            _loan("SYN-BE2", "70.00", 0, 0, "0.70", "6.30", "N", 0),
            _loan("SYN-BE3", "80.00", 0, 0, "0.80", "7.20", "U", None),
        ],
    },
    {
        "case_id": "MET_FRACTIONAL_CENTS",
        "kind": "metric",
        "covers": ["fractional cents in payoffs"],
        "loans": [
            _loan("SYN-F01", "100.01", 1, 0, "1.0001", "9.0009", "N", 0),
            _loan("SYN-F02", "200.02", 0, 1, "2.0002", "18.0018", "E", 1),
            _loan("SYN-F03", "33.33", 1, 1, "0.3333", "2.9997", "U", None),
            _loan("SYN-F04", "10.005", 0, 1, "0.10005", "0.90045", "U", None),
        ],
    },
    {
        "case_id": "MET_TWO_MONTH_POOLED",
        "kind": "metric",
        "covers": ["two months with different mix, pooled from totals"],
        "pool_from_totals": True,
        "months": [
            {
                "decision_month": "2009-03",
                "loans": [
                    _loan("SYN-M1A", "100.00", 1, 1, "1.00", "9.00", "E", 1, "2009-03"),
                    _loan("SYN-M1B", "100.00", 1, 0, "1.00", "9.00", "N", 0, "2009-03"),
                    _loan("SYN-M1C", "50.00", 0, 1, "0.50", "4.50", "U", None, "2009-03"),
                ],
            },
            {
                "decision_month": "2009-04",
                "loans": [
                    _loan("SYN-M2A", "300.00", 1, 0, "3.00", "27.00", "E", 1, "2009-04"),
                    _loan("SYN-M2B", "20.00", 0, 1, "0.20", "1.80", "N", 0, "2009-04"),
                    _loan("SYN-M2C", "20.00", 0, 1, "0.20", "1.80", "N", 0, "2009-04"),
                    _loan("SYN-M2D", "80.00", 1, 1, "0.80", "7.20", "U", None, "2009-04"),
                ],
            },
        ],
    },
    {
        "case_id": "MET_OVERLAPPING_LAUNCHES",
        "kind": "metric",
        "covers": ["overlapping launches sharing one outcome key"],
        "overlapping_launches": True,
        "primary_launch": 2008,
        "pools_by_launch": {
            2008: [
                _loan("SYN-SHARE", "125.00", 1, 0, "1.25", "11.25", "U", None, "2011-06", 2008),
                _loan("SYN-L08A", "90.00", 1, 1, "0.90", "8.10", "N", 0, "2011-06", 2008),
                _loan("SYN-L08B", "60.00", 0, 1, "0.60", "5.40", "E", 1, "2011-06", 2008),
            ],
            2010: [
                _loan("SYN-SHARE", "125.00", 0, 1, "1.25", "11.25", "U", None, "2011-06", 2010),
                _loan("SYN-L10A", "40.00", 1, 1, "0.40", "3.60", "E", 1, "2011-06", 2010),
                _loan("SYN-L10B", "70.00", 1, 0, "0.70", "6.30", "N", 0, "2011-06", 2010),
            ],
        },
    },
    {
        "case_id": "MET_UNIFORM_MISS_EXTREMA",
        "kind": "metric",
        "covers": [
            "a completion where uniform all-zero and all-one miss at least one extremum"
        ],
        "loans": [
            _loan("SYN-X01", "100.00", 0, 1, "5.00", "20.00", "U", None),
            _loan("SYN-X02", "100.00", 1, 0, "4.00", "18.00", "U", None),
            _loan("SYN-X03", "100.00", 1, 1, "1.00", "9.00", "N", 0),
            _loan("SYN-X04", "50.00", 1, 0, "0.50", "4.50", "E", 1),
            _loan("SYN-X05", "80.00", 0, 1, "0.80", "7.20", "N", 0),
        ],
    },
]


TAU_CUTOFF = 0.20
P_BELOW = math.nextafter(TAU_CUTOFF, 0.0)
P_ABOVE = math.nextafter(TAU_CUTOFF, 1.0)

SELECTION_CASES: list[dict[str, Any]] = [
    {
        "case_id": "SEL_MARGIN_TIES",
        "kind": "selection",
        "covers": ["exact score ties"],
        "policy": "fixed_share",
        "tau": None,
        "q": 0.5,
        "candidates": [
            _candidate("SYN-TIE-C", 0.20, 0.31, "100.00"),
            _candidate("SYN-TIE-A", 0.10, 0.22, "110.00"),
            _candidate("SYN-TIE-B", 0.20, 0.18, "90.00"),
            _candidate("SYN-TIE-D", 0.40, 0.44, "80.00"),
        ],
    },
    {
        "case_id": "SEL_PROB_TIES",
        "kind": "selection",
        "covers": ["exact probability ties"],
        "policy": "absolute_risk_limit",
        "tau": 0.25,
        "q": None,
        "candidates": [
            _candidate("SYN-P1", 0.11, 0.25, "100.00"),
            _candidate("SYN-P2", 0.19, 0.25, "120.00"),
            _candidate("SYN-P3", 0.07, 0.24999999999999997, "130.00"),
            _candidate("SYN-P4", 0.30, 0.25000000000000006, "140.00"),
        ],
    },
    {
        "case_id": "SEL_REORDERED_INPUT",
        "kind": "selection",
        "covers": ["reordered input"],
        "policy": "fixed_share",
        "tau": None,
        "q": 0.5,
        "candidate_orders": {
            "original": [
                _candidate("SYN-R1", 0.05, 0.12, "50.00"),
                _candidate("SYN-R2", 0.15, 0.22, "60.00"),
                _candidate("SYN-R3", 0.15, 0.19, "70.00"),
                _candidate("SYN-R4", 0.40, 0.41, "80.00"),
            ],
            "reversed": [
                _candidate("SYN-R4", 0.40, 0.41, "80.00"),
                _candidate("SYN-R3", 0.15, 0.19, "70.00"),
                _candidate("SYN-R2", 0.15, 0.22, "60.00"),
                _candidate("SYN-R1", 0.05, 0.12, "50.00"),
            ],
            "rotated": [
                _candidate("SYN-R3", 0.15, 0.19, "70.00"),
                _candidate("SYN-R1", 0.05, 0.12, "50.00"),
                _candidate("SYN-R4", 0.40, 0.41, "80.00"),
                _candidate("SYN-R2", 0.15, 0.22, "60.00"),
            ],
        },
        "candidates": [
            _candidate("SYN-R1", 0.05, 0.12, "50.00"),
            _candidate("SYN-R2", 0.15, 0.22, "60.00"),
            _candidate("SYN-R3", 0.15, 0.19, "70.00"),
            _candidate("SYN-R4", 0.40, 0.41, "80.00"),
        ],
    },
    {
        "case_id": "SEL_CUTOFF_EQUALITY",
        "kind": "selection",
        "covers": ["cutoff equality (p == tau skips)"],
        "policy": "absolute_risk_limit",
        "tau": TAU_CUTOFF,
        "q": None,
        "candidates": [
            _candidate("SYN-CUT-EQ", 0.20, TAU_CUTOFF, "100.00"),
            _candidate("SYN-CUT-BELOW", 0.19, P_BELOW, "100.00"),
            _candidate("SYN-CUT-ABOVE", 0.21, P_ABOVE, "100.00"),
            _candidate("SYN-CUT-LOW", 0.05, 0.01, "100.00"),
        ],
    },
    {
        "case_id": "SEL_QN_NEAR_INTEGER",
        "kind": "selection",
        "covers": ["qN near integers"],
        "policy": "fixed_share",
        "tau": None,
        "q": 0.3,
        "candidates": [
            _candidate("SYN-Q1", 0.01, 0.11, "10.00"),
            _candidate("SYN-Q2", 0.02, 0.12, "20.00"),
            _candidate("SYN-Q3", 0.03, 0.13, "30.00"),
        ],
        "notes": [
            "N=3, q=0.3, qN=0.8999999999999999, floor(qN)=0, just below the integer 1"
        ],
    },
    {
        "case_id": "SEL_QN_NEAR_INTEGER_ABOVE",
        "kind": "selection",
        "covers": ["qN near integers"],
        "policy": "fixed_share",
        "tau": None,
        "q": 0.34,
        "candidates": [
            _candidate("SYN-Q1", 0.01, 0.11, "10.00"),
            _candidate("SYN-Q2", 0.02, 0.12, "20.00"),
            _candidate("SYN-Q3", 0.03, 0.13, "30.00"),
        ],
        "notes": ["N=3, q=0.34, qN just above 1, floor(qN)=1"],
    },
    {
        "case_id": "SEL_FC_QUOTA_IDENTITY",
        "kind": "selection",
        "covers": ["F/C quota identity, including ties"],
        "policy": "fixed_share",
        "tau": None,
        "q": 0.5,
        "primary_strategy": "F",
        "strategies": {
            "F": [
                _candidate("SYN-FC-A", 0.10, 0.18, "100.00", strategy="F"),
                _candidate("SYN-FC-B", 0.20, 0.28, "110.00", strategy="F"),
                _candidate("SYN-FC-C", 0.20, 0.27, "90.00", strategy="F"),
                _candidate("SYN-FC-D", 0.35, 0.40, "80.00", strategy="F"),
            ],
            "C": [
                _candidate("SYN-FC-A", 0.10, 0.21, "100.00", strategy="C"),
                _candidate("SYN-FC-B", 0.20, 0.33, "110.00", strategy="C"),
                _candidate("SYN-FC-C", 0.20, 0.19, "90.00", strategy="C"),
                _candidate("SYN-FC-D", 0.35, 0.45, "80.00", strategy="C"),
            ],
            "R": [
                _candidate("SYN-FC-A", 0.22, 0.24, "100.00", strategy="R"),
                _candidate("SYN-FC-B", 0.08, 0.16, "110.00", strategy="R"),
                _candidate("SYN-FC-C", 0.31, 0.29, "90.00", strategy="R"),
                _candidate("SYN-FC-D", 0.12, 0.20, "80.00", strategy="R"),
            ],
        },
        "candidates": [
            _candidate("SYN-FC-A", 0.10, 0.18, "100.00", strategy="F"),
            _candidate("SYN-FC-B", 0.20, 0.28, "110.00", strategy="F"),
            _candidate("SYN-FC-C", 0.20, 0.27, "90.00", strategy="F"),
            _candidate("SYN-FC-D", 0.35, 0.40, "80.00", strategy="F"),
        ],
    },
    {
        "case_id": "SEL_SCENARIO_VALUE_BOUNDARY",
        "kind": "selection",
        "covers": ["scenario_value equality skips", "G=L=0 skips"],
        "policy": "scenario_value",
        "tau": 0.20,
        "q": None,
        "candidates": [
            _candidate("SYN-SV-BELOW", 0.10, P_BELOW, "100.00"),
            _candidate("SYN-SV-EQ", 0.20, TAU_CUTOFF, "100.00"),
            _candidate("SYN-SV-ABOVE", 0.21, P_ABOVE, "100.00"),
            _candidate("SYN-SV-ZERO", 0.05, 0.01, "100.00"),
            _candidate("SYN-SV-VARUPB", 0.11, 0.10, "250.50"),
        ],
        "payoffs": {
            "SYN-SV-BELOW": {"G": "2.00", "L": "8.00"},
            "SYN-SV-EQ": {"G": "2.00", "L": "8.00"},
            "SYN-SV-ABOVE": {"G": "2.00", "L": "8.00"},
            "SYN-SV-ZERO": {"G": "0", "L": "0"},
            "SYN-SV-VARUPB": {"G": "5.01", "L": "20.04"},
        },
    },
    {
        "case_id": "SEL_FIXED_SHARE_BASIC",
        "kind": "selection",
        "covers": ["fixed_share"],
        "policy": "fixed_share",
        "tau": None,
        "q": 0.4,
        "candidates": [
            _candidate("SYN-FS-D", 0.40, 0.41, "40.00"),
            _candidate("SYN-FS-A", 0.05, 0.33, "10.00"),
            _candidate("SYN-FS-C", 0.20, 0.12, "30.00"),
            _candidate("SYN-FS-B", 0.10, 0.22, "20.00"),
            _candidate("SYN-FS-E", 0.50, 0.51, "50.00"),
        ],
    },
]


INVALID_CASES: list[dict[str, Any]] = [
    {
        "case_id": "INV_MALFORMED_OUTCOME_EVENT_LABEL",
        "kind": "invalid",
        "covers": ["malformed outcomes"],
        "invalid_kind": "malformed_outcomes",
        "outcomes": [
            {
                "loan_identifier": "SYN-BAD-E",
                "decision_month": SYN_MONTH,
                "outcome_state": "E",
                "binary_label": 0,
                "mature": True,
            }
        ],
    },
    {
        "case_id": "INV_MALFORMED_OUTCOME_U_LABEL",
        "kind": "invalid",
        "covers": ["malformed outcomes"],
        "invalid_kind": "malformed_outcomes",
        "outcomes": [
            {
                "loan_identifier": "SYN-BAD-U",
                "decision_month": SYN_MONTH,
                "outcome_state": "U",
                "binary_label": 0,
                "mature": True,
            }
        ],
    },
    {
        "case_id": "INV_CHRONOLOGY_AFTER_ENTRY_MAX",
        "kind": "invalid",
        "covers": ["chronology"],
        "invalid_kind": "chronology",
        "decision_months": ["2018-10", "2019-01"],
        "followup_month": "2020-10",
        "cutoff_confusion": "2020-12",
    },
    {
        "case_id": "INV_DUPLICATE_KEYS",
        "kind": "invalid",
        "covers": ["duplicate keys"],
        "invalid_kind": "duplicate_keys",
        "candidates": [
            _candidate("SYN-DUP", 0.10, 0.15, "100.00"),
            _candidate("SYN-DUP", 0.11, 0.16, "100.00"),
        ],
        "outcomes": [
            _outcome("SYN-DUP", "N"),
        ],
    },
    {
        "case_id": "INV_INCOMPLETE_KEYS",
        "kind": "invalid",
        "covers": ["incomplete keys"],
        "invalid_kind": "incomplete_keys",
        "candidates": [
            _candidate("SYN-INC-1", 0.10, 0.15, "100.00"),
            _candidate("SYN-INC-2", 0.20, 0.18, "110.00"),
        ],
        "outcomes": [
            _outcome("SYN-INC-1", "E"),
        ],
    },
]


INTEGRITY_CASES: list[dict[str, Any]] = [
    _integrity_case("INT_PIN_PREPARED_CONFIGURATION", _fail_prepared),
    _integrity_case("INT_PIN_SEAL_CONFIGURATION", _fail_seal),
    _integrity_case("INT_PIN_PREDICTION_SEAL", _fail_prediction),
    _integrity_case("INT_PIN_STAGE_BIND", _fail_bind),
    _integrity_case("INT_LIN01_CORRUPTION", _corrupt_lin01),
]


def all_cases() -> list[dict[str, Any]]:
    return METRIC_CASES + SELECTION_CASES + INVALID_CASES + INTEGRITY_CASES


def case_ids() -> list[str]:
    return [case["case_id"] for case in all_cases()]


def valid_upstream_stage_and_pins() -> tuple[dict[str, Any], dict[str, str]]:
    stage = _base_stage()
    return stage, compute_pins_from_stage(copy.deepcopy(stage))


# Silence unused import warning if a checker inspects names; sha256_hex is used by tests.
_ = sha256_hex
