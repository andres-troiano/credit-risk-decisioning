"""M4.3 frozen membership contracts.

Policy numbers are the approved M4.2 pair. Scenario coefficients are exact.
No outcome access, evaluation or membership retuning.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from credit_risk.temporal_robustness.m31_contract import PREDICTION_FIELDS, PRIMARY_ALIASES, STRATEGIES
from credit_risk.portfolio_decisioning.m41_contract import (
    CONTRACT_VERSION as M41_CONTRACT_VERSION,
    DECLARED_LAUNCHES,
    NUMERIC_SEMANTICS,
    NUMERIC_SEMANTICS_VERSION,
    ORDERED_PAIRS,
    PayoffSchedule,
    PolicyConfig,
    format_decimal,
)

CONTRACT_VERSION = "m4.3-membership-v1"
SEAL_VERSION = "m4.3-membership-seal-v1"
SCHEMA_VERSION = "m4.3-membership-schema-v1"
ADAPTER_VERSION = "m4.3-membership-adapter-v1"

TAU_DECLARED = Decimal("0.0093")
Q_DECLARED = Decimal("0.80")
NEAR_BAND_LOW = Decimal("0.00744")
NEAR_BAND_HIGH = Decimal("0.01116")
GAIN_PER_UPB = Decimal("0.00093")
LOSS_HALF = Decimal("0.049535")
LOSS_BASE = Decimal("0.09907")
LOSS_DOUBLE = Decimal("0.19814")
PAYOFF_SCALE = Decimal("0.10")

PRIMARY_SCENARIO_ID = "base"
SCENARIO_IDS: tuple[str, ...] = ("half_loss", "base", "double_loss")

MEMBERSHIP_FIELDS: tuple[str, ...] = (
    "loan_identifier",
    "decision_month",
    "launch",
    "family",
    "specification",
    "recipe",
    "strategy",
    "scheduled_update",
    "effective_base_update",
    "effective_mapping_update",
    "raw_margin",
    "predicted_probability",
    "entry_upb",
    "safeguard_version",
    "selected_absolute",
    "selected_fixed_share",
    "quota_k",
    "boundary_tie",
    "safeguard_probability_tie",
    "near_band",
    "below_tau",
    "control_month",
    "carry_forward",
    "maintenance_month",
)

LOGICAL_POLICIES: tuple[str, ...] = ("absolute_risk_limit", "fixed_share")

CODE_FILES: tuple[str, ...] = (
    "src/credit_risk/portfolio_decisioning/m41_contract.py",
    "src/credit_risk/portfolio_decisioning/m41_select.py",
    "src/credit_risk/portfolio_decisioning/m41_calendar.py",
    "src/credit_risk/portfolio_decisioning/m42_adapter.py",
    "src/credit_risk/portfolio_decisioning/m42_profile.py",
    "src/credit_risk/temporal_robustness/m31_seal.py",
    "src/credit_risk/temporal_robustness/m34_access.py",
    "src/credit_risk/temporal_robustness/m34_runner.py",
    "src/credit_risk/portfolio_decisioning/m43_contract.py",
    "src/credit_risk/portfolio_decisioning/m43_upb.py",
    "src/credit_risk/portfolio_decisioning/m43_membership.py",
    "src/credit_risk/portfolio_decisioning/m43_seal.py",
    "src/credit_risk/portfolio_decisioning/m43_adapter.py",
    "src/credit_risk/portfolio_decisioning/m43_entry.py",
)

MEMORY_BOUND = (
    "One verified monthly prediction partition, current scoring exposure, one "
    "launch/recipe/arm selection buffer and compact monthly membership bytes. "
    "No full-history membership list, scenario-multiplied rows or outcome join."
)

LIVE_EXPECTED_SUPPORT = {
    "n_unique_scoring_loans": 537_925,
    "n_control_launch_months": 48,
    "n_control_pairs": 199_972,
    "n_maintenance_launch_months": 165,
    "n_maintenance_pairs": 684_982,
    "n_maintenance_months": 117,
    "n_unique_maintenance_loans": 486_012,
    "maintenance_pairs_by_launch": {2008: 199_676, 2010: 196_582, 2013: 200_912, 2016: 87_812},
    "n_total_pairs": 884_954,
    "n_physical_rows": 7_964_586,
    "n_loan_launch_recipe_arm": 7_964_586,
    "n_logical_policy_decisions": 15_929_172,
    "n_control_cells": 144,
}

RESOURCE_LIMITS = {
    "peak_rss_bytes_budget": 8_000_000_000,
    "disk_bytes_budget": 8_000_000_000,
    "reference_peak_upstream_rows": 124_104,
    "m42_peak_rss_bytes": 3_476_832_256,
}


def frozen_schedules() -> tuple[PayoffSchedule, ...]:
    return (
        PayoffSchedule("half_loss", GAIN_PER_UPB, LOSS_HALF),
        PayoffSchedule("base", GAIN_PER_UPB, LOSS_BASE),
        PayoffSchedule("double_loss", GAIN_PER_UPB, LOSS_DOUBLE),
    )


def frozen_policy() -> PolicyConfig:
    return PolicyConfig(
        tau=float(TAU_DECLARED),
        q=float(Q_DECLARED),
        schedules=frozen_schedules(),
        primary_scenario_id=PRIMARY_SCENARIO_ID,
        near_band_low=0.8,
        near_band_high=1.2,
        tau_declared=TAU_DECLARED,
        q_declared=Q_DECLARED,
    )


def policy_payload() -> dict[str, Any]:
    policy = frozen_policy()
    payload = policy.to_dict()
    payload.update(
        {
            "tau_declared": format_decimal(TAU_DECLARED),
            "q_declared": format_decimal(Q_DECLARED),
            "near_band_low_declared": format_decimal(NEAR_BAND_LOW),
            "near_band_high_declared": format_decimal(NEAR_BAND_HIGH),
            "near_band_rule": "inclusive_starting_arm_probability",
            "quota_rule": "ascending_unrounded_oriented_raw_margin_then_canonical_loan_key",
            "threshold_rule": "strict_decimal_probability_less_than_tau",
            "payoff_scale": format_decimal(PAYOFF_SCALE),
            "gain_per_upb": format_decimal(GAIN_PER_UPB),
            "loss_half": format_decimal(LOSS_HALF),
            "loss_base": format_decimal(LOSS_BASE),
            "loss_double": format_decimal(LOSS_DOUBLE),
            "third_portfolio": False,
            "stresses_revalue_same_selections": True,
            "participation_target": "hypothetical_operational_assumption",
        }
    )
    return payload


def frozen_policy_identity() -> dict[str, Any]:
    return {
        "contract_version": CONTRACT_VERSION,
        "m41_contract_version": M41_CONTRACT_VERSION,
        "numeric_semantics_version": NUMERIC_SEMANTICS_VERSION,
        "numeric_semantics": dict(NUMERIC_SEMANTICS),
        "launches": list(DECLARED_LAUNCHES),
        "recipes": list(PRIMARY_ALIASES),
        "strategies": list(STRATEGIES),
        "logical_policies": list(LOGICAL_POLICIES),
        "ordered_pairs": [list(pair) for pair in ORDERED_PAIRS],
        "prediction_fields": list(PREDICTION_FIELDS),
        "membership_fields": list(MEMBERSHIP_FIELDS),
        "policy": policy_payload(),
        "memory_bound": MEMORY_BOUND,
        "resource_limits": dict(RESOURCE_LIMITS),
    }
