"""M4.4 frozen portfolio-assessment contracts.

Membership is already sealed. This module records estimands, pins, resource
limits and evaluation constants. It does not choose a policy or open outcomes.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from credit_risk.temporal_robustness.m31_contract import ALIAS_FAMILY, ALIAS_SPECIFICATION, PRIMARY_ALIASES, STRATEGIES
from credit_risk.portfolio_decisioning.m41_contract import (
    COMPARE_ATOL,
    DECLARED_LAUNCHES,
    ENDPOINT_ZERO_ATOL,
    MEMBERSHIP_GROUPS,
    ORDERED_PAIRS,
)
from credit_risk.portfolio_decisioning.m43_contract import (
    CONTRACT_VERSION as M43_CONTRACT_VERSION,
    GAIN_PER_UPB,
    LIVE_EXPECTED_SUPPORT,
    LOSS_BASE,
    LOSS_DOUBLE,
    LOSS_HALF,
    MEMBERSHIP_FIELDS,
    NEAR_BAND_HIGH,
    NEAR_BAND_LOW,
    PAYOFF_SCALE,
    PRIMARY_SCENARIO_ID,
    Q_DECLARED,
    SCENARIO_IDS,
    TAU_DECLARED,
    frozen_policy,
    policy_payload,
)

CONTRACT_VERSION = "m4.4-portfolio-assessment-v1"
EVALUATION_VERSION = "m4.4-delayed-portfolio-evaluation-v1"
SCHEMA_VERSION = "m4.4-assessment-schema-v1"
ADAPTER_VERSION = "m4.4-assessment-adapter-v1"

LOGICAL_POLICIES: tuple[str, ...] = ("absolute_risk_limit", "fixed_share")
POLICY_FLAGS = {
    "absolute_risk_limit": "selected_absolute",
    "fixed_share": "selected_fixed_share",
}

CODE_FILES: tuple[str, ...] = (
    "src/credit_risk/portfolio_decisioning/m41_calendar.py",
    "src/credit_risk/portfolio_decisioning/m41_contract.py",
    "src/credit_risk/portfolio_decisioning/m41_metrics.py",
    "src/credit_risk/portfolio_decisioning/m41_select.py",
    "src/credit_risk/portfolio_decisioning/m43_contract.py",
    "src/credit_risk/portfolio_decisioning/m43_membership.py",
    "src/credit_risk/portfolio_decisioning/m43_seal.py",
    "src/credit_risk/analytical_dataset/m13_access.py",
    "src/credit_risk/temporal_robustness/m34_access.py",
    "src/credit_risk/portfolio_decisioning/m44_contract.py",
    "src/credit_risk/portfolio_decisioning/m44_verify.py",
    "src/credit_risk/portfolio_decisioning/m44_membership.py",
    "src/credit_risk/portfolio_decisioning/m44_eval.py",
    "src/credit_risk/portfolio_decisioning/m44_adapter.py",
    "src/credit_risk/portfolio_decisioning/m44_entry.py",
    "src/credit_risk/portfolio_decisioning/m44_cells.py",
)

MEMORY_BOUND = (
    "One verified monthly membership partition, one delayed-assessment batch, "
    "current launch/recipe/policy/scenario accumulators and pooled sufficient "
    "statistics. No full-history membership list, scenario-multiplied stored "
    "rows or second outcome pass."
)

LIVE_EXPECTED_JOINS = 639  # 213 launch-months × 3 primary recipes
LIVE_EXPECTED_MAINTENANCE = {
    "n_maintenance_launch_months": 165,
    "n_maintenance_months": 117,
    "n_maintenance_pairs": 684_982,
    "n_unique_maintenance_loans": 486_012,
    "n_events": 3_429,
    "n_negatives": 481_846,
    "n_unresolved": 737,
}
LIVE_M3_MAINTENANCE_SUPPORT = {
    2008: {"eligible": 199_676, "resolved": 199_327, "events": 1_340, "unresolved": 349},
    2010: {"eligible": 196_582, "resolved": 196_249, "events": 1_058, "unresolved": 333},
    2013: {"eligible": 200_912, "resolved": 200_645, "events": 1_206, "unresolved": 267},
    2016: {"eligible": 87_812, "resolved": 87_665, "events": 1_055, "unresolved": 147},
}
LIVE_CONTROL_REACH = {
    "threshold": "0.7996019814524445",
    "quota": "0.7999023147109229",
}
LIVE_UNIQUE_SCORING_UPB = Decimal("114703105536.15")
LIVE_CR_ROWS: tuple[dict[str, Any], ...] = (
    {"launch": 2008, "recipe": "RCS-01", "policy_id": "absolute_risk_limit", "both": 136399, "added": 29578, "dropped": 606, "neither": 33093, "gross": 30184, "net_count": 28972, "net_upb": "4759652589.39"},
    {"launch": 2008, "recipe": "RCS-01", "policy_id": "fixed_share", "both": 154538, "added": 5183, "dropped": 5183, "neither": 34772, "gross": 10366, "net_count": 0, "net_upb": "-1124311983.36"},
    {"launch": 2008, "recipe": "WOE-01", "policy_id": "absolute_risk_limit", "both": 124318, "added": 35787, "dropped": 2661, "neither": 36910, "gross": 38448, "net_count": 33126, "net_upb": "5299183193.63"},
    {"launch": 2008, "recipe": "WOE-01", "policy_id": "fixed_share", "both": 150365, "added": 9356, "dropped": 9356, "neither": 30599, "gross": 18712, "net_count": 0, "net_upb": "-1197197959.77"},
    {"launch": 2008, "recipe": "LGB-04", "policy_id": "absolute_risk_limit", "both": 111691, "added": 39066, "dropped": 2043, "neither": 46876, "gross": 41109, "net_count": 37023, "net_upb": "6123949811.07"},
    {"launch": 2008, "recipe": "LGB-04", "policy_id": "fixed_share", "both": 152678, "added": 7043, "dropped": 7043, "neither": 32912, "gross": 14086, "net_count": 0, "net_upb": "-996087418.56"},
    {"launch": 2010, "recipe": "RCS-01", "policy_id": "absolute_risk_limit", "both": 145978, "added": 20371, "dropped": 1665, "neither": 28568, "gross": 22036, "net_count": 18706, "net_upb": "2875666490.94"},
    {"launch": 2010, "recipe": "RCS-01", "policy_id": "fixed_share", "both": 150438, "added": 6807, "dropped": 6807, "neither": 32530, "gross": 13614, "net_count": 0, "net_upb": "-1298131435.01"},
    {"launch": 2010, "recipe": "WOE-01", "policy_id": "absolute_risk_limit", "both": 127978, "added": 24783, "dropped": 5479, "neither": 38342, "gross": 30262, "net_count": 19304, "net_upb": "2264833937.58"},
    {"launch": 2010, "recipe": "WOE-01", "policy_id": "fixed_share", "both": 148453, "added": 8792, "dropped": 8792, "neither": 30545, "gross": 17584, "net_count": 0, "net_upb": "-1637744670.51"},
    {"launch": 2010, "recipe": "LGB-04", "policy_id": "absolute_risk_limit", "both": 125656, "added": 26537, "dropped": 3946, "neither": 40443, "gross": 30483, "net_count": 22591, "net_upb": "3224557850.89"},
    {"launch": 2010, "recipe": "LGB-04", "policy_id": "fixed_share", "both": 148554, "added": 8691, "dropped": 8691, "neither": 30646, "gross": 17382, "net_count": 0, "net_upb": "-927750622.75"},
    {"launch": 2013, "recipe": "RCS-01", "policy_id": "absolute_risk_limit", "both": 175236, "added": 3254, "dropped": 2298, "neither": 20124, "gross": 5552, "net_count": 956, "net_upb": "776155101.51"},
    {"launch": 2013, "recipe": "RCS-01", "policy_id": "fixed_share", "both": 156751, "added": 3963, "dropped": 3963, "neither": 36235, "gross": 7926, "net_count": 0, "net_upb": "777889367.89"},
    {"launch": 2013, "recipe": "WOE-01", "policy_id": "absolute_risk_limit", "both": 148392, "added": 15383, "dropped": 6378, "neither": 30759, "gross": 21761, "net_count": 9005, "net_upb": "2990725967.02"},
    {"launch": 2013, "recipe": "WOE-01", "policy_id": "fixed_share", "both": 151162, "added": 9552, "dropped": 9552, "neither": 30646, "gross": 19104, "net_count": 0, "net_upb": "893765852.25"},
    {"launch": 2013, "recipe": "LGB-04", "policy_id": "absolute_risk_limit", "both": 169891, "added": 11155, "dropped": 2329, "neither": 17537, "gross": 13484, "net_count": 8826, "net_upb": "2462537566.28"},
    {"launch": 2013, "recipe": "LGB-04", "policy_id": "fixed_share", "both": 153524, "added": 7190, "dropped": 7190, "neither": 33008, "gross": 14380, "net_count": 0, "net_upb": "662287421.83"},
    {"launch": 2016, "recipe": "RCS-01", "policy_id": "absolute_risk_limit", "both": 73140, "added": 3711, "dropped": 766, "neither": 10195, "gross": 4477, "net_count": 2945, "net_upb": "1171219851.18"},
    {"launch": 2016, "recipe": "RCS-01", "policy_id": "fixed_share", "both": 67861, "added": 2380, "dropped": 2380, "neither": 15191, "gross": 4760, "net_count": 0, "net_upb": "578614607.94"},
    {"launch": 2016, "recipe": "WOE-01", "policy_id": "absolute_risk_limit", "both": 68656, "added": 6342, "dropped": 1632, "neither": 11182, "gross": 7974, "net_count": 4710, "net_upb": "1464133262.01"},
    {"launch": 2016, "recipe": "WOE-01", "policy_id": "fixed_share", "both": 66617, "added": 3624, "dropped": 3624, "neither": 13947, "gross": 7248, "net_count": 0, "net_upb": "381658073.92"},
    {"launch": 2016, "recipe": "LGB-04", "policy_id": "absolute_risk_limit", "both": 74462, "added": 2401, "dropped": 1544, "neither": 9405, "gross": 3945, "net_count": 857, "net_upb": "401491777.56"},
    {"launch": 2016, "recipe": "LGB-04", "policy_id": "fixed_share", "both": 67428, "added": 2813, "dropped": 2813, "neither": 14758, "gross": 5626, "net_count": 0, "net_upb": "278981007.52"},
)
LIVE_STAGE_DISK_BYTES = 215_238_659
RESOURCE_LIMITS = {
    "peak_rss_bytes_budget": 8_000_000_000,
    "disk_bytes_budget": 8_000_000_000,
    "reference_peak_membership_rows": 93_078,
    "measured_varied_partition_bytes": 876_842,
    "measured_varied_partition_rss_bytes": 498_270_208,
    "m43_stage_disk_bytes": LIVE_STAGE_DISK_BYTES,
    "m43_peak_rss_bytes": 3_449_356_288,
    "evaluation_disk_bytes_budget": 8_000_000_000,
}

M3_PRIMARY_LOSS_CONTRASTS = {
    # Public M3 v0.2. Loss A − B × 1000. Positive favors B.
    (2008, "RCS-01"): {"C_R": 3.276, "F_C": -2.689, "F_R": 0.587, "C_R_bounds": (1.899, 3.313)},
    (2008, "WOE-01"): {"C_R": 3.144, "F_C": -2.429, "F_R": 0.715, "C_R_bounds": (2.171, 3.289)},
    (2008, "LGB-04"): {"C_R": 3.995, "F_C": -4.083, "F_R": -0.089, "C_R_bounds": (3.095, 4.082)},
    (2010, "RCS-01"): {"C_R": 1.158, "F_C": -0.501, "F_R": 0.657, "C_R_bounds": (0.035, 1.233)},
    (2010, "WOE-01"): {"C_R": 1.389, "F_C": -0.334, "F_R": 1.055, "C_R_bounds": (0.524, 1.532)},
    (2010, "LGB-04"): {"C_R": 2.621, "F_C": 0.137, "F_R": 2.758, "C_R_bounds": (1.805, 2.754)},
    (2013, "RCS-01"): {"C_R": 0.047, "F_C": -0.032, "F_R": 0.016, "C_R_bounds": (-0.113, 0.124)},
    (2013, "WOE-01"): {"C_R": 0.112, "F_C": -0.228, "F_R": -0.115, "C_R_bounds": (-0.308, 0.278)},
    (2013, "LGB-04"): {"C_R": -0.204, "F_C": -0.351, "F_R": -0.556, "C_R_bounds": (-0.598, -0.107)},
    (2016, "RCS-01"): {"C_R": -1.366, "F_C": -0.322, "F_R": -1.688, "C_R_bounds": (-1.745, -1.272)},
    (2016, "WOE-01"): {"C_R": -1.005, "F_C": -1.492, "F_R": -2.497, "C_R_bounds": (-1.468, -0.825)},
    (2016, "LGB-04"): {"C_R": -0.865, "F_C": 1.105, "F_R": 0.240, "C_R_bounds": (-1.299, -0.729)},
}

SCENARIO_COEFFICIENTS = {
    "half_loss": (GAIN_PER_UPB, LOSS_HALF),
    "base": (GAIN_PER_UPB, LOSS_BASE),
    "double_loss": (GAIN_PER_UPB, LOSS_DOUBLE),
}

NUMERIC_TOLERANCES = {
    "compare_atol": COMPARE_ATOL,
    "endpoint_zero_atol": ENDPOINT_ZERO_ATOL,
    "upb_identity": "0",
    "base_decomposition_atol": "0",
}


def assessment_identity() -> dict[str, Any]:
    return {
        "contract_version": CONTRACT_VERSION,
        "evaluation_version": EVALUATION_VERSION,
        "schema_version": SCHEMA_VERSION,
        "m43_contract_version": M43_CONTRACT_VERSION,
        "launches": list(DECLARED_LAUNCHES),
        "recipes": list(PRIMARY_ALIASES),
        "strategies": list(STRATEGIES),
        "logical_policies": list(LOGICAL_POLICIES),
        "ordered_pairs": [list(pair) for pair in ORDERED_PAIRS],
        "membership_groups": list(MEMBERSHIP_GROUPS),
        "scenario_ids": list(SCENARIO_IDS),
        "primary_scenario_id": PRIMARY_SCENARIO_ID,
        "membership_fields": list(MEMBERSHIP_FIELDS),
        "policy": policy_payload(),
        "near_band_low_declared": str(NEAR_BAND_LOW),
        "near_band_high_declared": str(NEAR_BAND_HIGH),
        "tau_declared": str(TAU_DECLARED),
        "q_declared": str(Q_DECLARED),
        "payoff_scale": str(PAYOFF_SCALE),
        "numeric_tolerances": dict(NUMERIC_TOLERANCES),
        "memory_bound": MEMORY_BOUND,
        "resource_limits": dict(RESOURCE_LIMITS),
        "expected_joins": LIVE_EXPECTED_JOINS,
        "join_justification": (
            "M1.3 later_assessment verifies complete F/C/R coverage for one "
            "launch, month and family before attaching outcomes. Primary M4 "
            "support is 213 launch-months and three recipes, so 639 authorized "
            "joins. Labels are shared across strategies, policies, scenarios "
            "and overlapping uses of the same loan-month key."
        ),
        "alias_family": dict(ALIAS_FAMILY),
        "alias_specification": dict(ALIAS_SPECIFICATION),
        "live_expected_support": dict(LIVE_EXPECTED_SUPPORT),
        "live_expected_maintenance": dict(LIVE_EXPECTED_MAINTENANCE),
        "live_control_reach": dict(LIVE_CONTROL_REACH),
        "controls_excluded_from_maintenance": True,
        "no_pooled_effect_across_launches": True,
        "reselection": False,
        "rescoring": False,
        "refitting": False,
    }


_ = (frozen_policy, LIVE_UNIQUE_SCORING_UPB)
