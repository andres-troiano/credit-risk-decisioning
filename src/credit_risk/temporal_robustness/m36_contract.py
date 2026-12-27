"""M3.6a delayed-reporting contracts. Synthetic execution only."""

from __future__ import annotations

from credit_risk.analytical_dataset.m13_contract import (
    CALIBRATION_MONTHS,
    DEVELOPMENT_SCORING_END,
    DEVELOPMENT_SCORING_START,
    HORIZON_MONTHS,
    OUTER_ASSESSMENT_CUTOFF,
    PREDICTOR_FIELDS,
    TRAIN_MONTHS,
)
from credit_risk.predictive_benchmark.m24_calibration import SAFEGUARD_EPS, SAFEGUARD_VERSION
from credit_risk.predictive_benchmark.m26_calibration import MAPPING_SETTINGS_VERSION, SOLVER_NAME
from credit_risk.temporal_robustness.m31_contract import (
    ALIAS_FAMILY,
    ALIAS_SPECIFICATION,
    CONTROL_MONTHS,
    DECLARED_LAUNCHES,
    PREDICTION_FIELDS,
    PRIMARY_ALIASES,
)

CONTRACT_VERSION = "m3.6a-reporting-delay-v1"
SEAL_VERSION = "m3.6a-delayed-seal-v1"
PREPARE_VERSION = "m3.6a-prepare-v1"
STAGE_VERSION = "m3.6a-stage-v1"
ASSESS_VERSION = "m3.6a-assess-v1"
CALENDAR_VERSION = "m3.6a-delayed-calendar-v1"
ADAPTER_VERSION = "m3.6b-development-adapter-v1"
VERIFY_VERSION = "m3.6b-outcome-free-verify-v1"
SOURCE_SYNTHETIC = "synthetic"
SOURCE_LIVE = "live"

PRIMARY_LAG_MONTHS = 3
DELAYED_LAG_MONTHS = 15
PRIMARY_MATURITY_OFFSET = HORIZON_MONTHS + PRIMARY_LAG_MONTHS
DELAYED_MATURITY_OFFSET = HORIZON_MONTHS + DELAYED_LAG_MONTHS
TRAIN_MONTHS = TRAIN_MONTHS
CALIBRATION_MONTHS = CALIBRATION_MONTHS
CONTROL_MONTHS = CONTROL_MONTHS
FIRST_POST_LAUNCH_MONTHS = 12

PRIMARY_ALIASES = PRIMARY_ALIASES
DECLARED_LAUNCHES = DECLARED_LAUNCHES
ALIAS_FAMILY = ALIAS_FAMILY
ALIAS_SPECIFICATION = ALIAS_SPECIFICATION
PREDICTOR_FIELDS = PREDICTOR_FIELDS
PREDICTION_FIELDS = PREDICTION_FIELDS
DEVELOPMENT_SCORING_START = DEVELOPMENT_SCORING_START
DEVELOPMENT_SCORING_END = DEVELOPMENT_SCORING_END
OUTER_ASSESSMENT_CUTOFF = OUTER_ASSESSMENT_CUTOFF
MAPPING_SETTINGS_VERSION = MAPPING_SETTINGS_VERSION
MAPPING_SOLVER = SOLVER_NAME
SAFEGUARD_VERSION = SAFEGUARD_VERSION
SAFEGUARD_EPS = SAFEGUARD_EPS

DELAYED_STRATEGIES: tuple[str, ...] = ("C", "R")
JOINT_ARMS: tuple[str, ...] = ("F", "C3", "R3", "C15", "R15")
N_DECLARED_DELAYED_UNITS = len(DECLARED_LAUNCHES) * len(PRIMARY_ALIASES)
DEVELOPMENT_MAINTENANCE_MEMBERSHIPS = 684_982
DEVELOPMENT_DELAYED_CR_ROWS = DEVELOPMENT_MAINTENANCE_MEMBERSHIPS * len(PRIMARY_ALIASES) * len(
    DELAYED_STRATEGIES
)
DEVELOPMENT_ORIGINAL_UNITS = 16
DEVELOPMENT_ORIGINAL_PARTITIONS = 129
DEVELOPMENT_ORIGINAL_ROWS = 10_619_448
DEVELOPMENT_DELAYED_UNITS = len(DECLARED_LAUNCHES) * len(PRIMARY_ALIASES)
DEVELOPMENT_LAUNCH_SLOTS = DEVELOPMENT_DELAYED_UNITS
DEVELOPMENT_UPDATE_SLOTS = 42
DEVELOPMENT_MAINTENANCE_LAUNCH_MONTHS = 165
DEVELOPMENT_MAINTENANCE_CALENDAR_MONTHS = 117
DEVELOPMENT_SHARED_MAINTENANCE_MONTHS = 48
LIVE_LAUNCH_MEMBERSHIPS = {
    2008: {"months_13_24": 51_491, "months_25_onward": 148_185, "total": 199_676, "delayed_rows": 1_198_056},
    2010: {"months_13_24": 49_141, "months_25_onward": 147_441, "total": 196_582, "delayed_rows": 1_179_492},
    2013: {"months_13_24": 49_647, "months_25_onward": 151_265, "total": 200_912, "delayed_rows": 1_205_472},
    2016: {"months_13_24": 51_223, "months_25_onward": 36_589, "total": 87_812, "delayed_rows": 526_872},
}

MEAN_LOSS_ATOL = 1e-12
WIDTH_ATOL = 1e-12
IDENTITY_ATOL = 1e-12
MARGIN_ATOL = 1e-12

SEED = 42
FAILURE_RULES = {
    "paired_statistical_calibration_skip": True,
    "post_launch_r_base_single_class_carry_forward": True,
    "unclassified_failure": "stop",
    "unsupported_launch": "declare_gap_no_restart",
    "reuse_historical_fits": False,
    "reconstruct_from_authorized_windows": True,
}
RESOURCE_POLICY = {
    "forward_release_superseded_fits": True,
    "retain_launch_and_current_states": True,
    "no_replay_wide_loan_rows": True,
    "fresh_output_location": True,
    "no_overwrite": True,
}

CONFLICT_NOTES = (
    "M1.3 accepts only canonical primary schedules and rejects a later cutoff "
    "or a widened window. Delayed windows are therefore derived independently "
    "from T-39 and fetched through the canonical M1.3 request for year y-1.",
    "ReplayBook.apply_update binds calibration pairs to the primary schedule of "
    "the scheduled year. Delayed updates use a companion state book.",
    "The original replay seal requires 16 units, LIN-01 and strategies F/C/R. "
    "The delayed companion inventory stores only delayed C/R maintenance rows "
    "and references immutable baseline F and control months.",
    "Completed primary staging releases superseded heavyweight fits. Delayed "
    "staging reconstructs required states from the prior authorized windows "
    "with the frozen M2.6 recipe and seed.",
)

MEMORY_BOUND = (
    "Launch and current delayed fitted objects, one monthly scoring partition "
    "and small history metadata. No replay-wide loan rows."
)

CONFIG_FILENAME = "m36_config.json"
PREPARE_SUMMARY_FILENAME = "prepare_summary.json"
STAGE_SUMMARY_FILENAME = "stage_summary.json"
ASSESS_SUMMARY_FILENAME = "assessment_summary.json"
SEAL_FILENAME = "delayed_seal.json"
SIDECAR_FILENAME = "delayed_seal.sha256"
BIND_FILENAME = "stage_bind.json"
FIT_INDEX_FILENAME = "fits/index.json"
VERIFY_SUMMARY_FILENAME = "verify_summary.json"

PRIMARY_CODE_FILES: tuple[str, ...] = (
    "src/credit_risk/analytical_dataset/m13_access.py",
    "src/credit_risk/analytical_dataset/m13_calendar.py",
    "src/credit_risk/analytical_dataset/m13_contract.py",
    "src/credit_risk/predictive_benchmark/m21_identity.py",
    "src/credit_risk/predictive_benchmark/m25_manifest.py",
    "src/credit_risk/temporal_robustness/m31_access.py",
    "src/credit_risk/temporal_robustness/m31_contract.py",
    "src/credit_risk/temporal_robustness/m31_identity.py",
    "src/credit_risk/temporal_robustness/m31_seal.py",
    "src/credit_risk/temporal_robustness/m31_state.py",
    "src/credit_risk/temporal_robustness/m32_contract.py",
    "src/credit_risk/temporal_robustness/m32_engine.py",
    "src/credit_risk/temporal_robustness/m32_fit.py",
    "src/credit_risk/temporal_robustness/m32_recipes.py",
    "src/credit_risk/temporal_robustness/m33_contract.py",
    "src/credit_risk/temporal_robustness/m33_eval.py",
    "src/credit_risk/temporal_robustness/m33_metrics.py",
    "src/credit_risk/temporal_robustness/m33_diagnostics.py",
    "src/credit_risk/temporal_robustness/m34_contract.py",
    "src/credit_risk/temporal_robustness/m34_access.py",
    "src/credit_risk/temporal_robustness/m34_runner.py",
    "src/credit_risk/temporal_robustness/m34.py",
    "src/credit_risk/temporal_robustness/m34_dev.py",
)
EXTENSION_CODE_FILES: tuple[str, ...] = (
    "src/credit_risk/temporal_robustness/m36_contract.py",
    "src/credit_risk/temporal_robustness/m36_calendar.py",
    "src/credit_risk/temporal_robustness/m36_access.py",
    "src/credit_risk/temporal_robustness/m36_state.py",
    "src/credit_risk/temporal_robustness/m36_engine.py",
    "src/credit_risk/temporal_robustness/m36_identity.py",
    "src/credit_risk/temporal_robustness/m36_seal.py",
    "src/credit_risk/temporal_robustness/m36_eval.py",
    "src/credit_risk/temporal_robustness/m36_metrics.py",
    "src/credit_risk/temporal_robustness/m36_runner.py",
    "src/credit_risk/temporal_robustness/m36_dev.py",
)
