"""M3.4 development-replay runner contracts. Synthetic execution in this phase."""

from __future__ import annotations

from credit_risk.analytical_dataset.m13_contract import (
    ACCESS_VERSION,
    CALENDAR_VERSION,
    DEVELOPMENT_SCORING_END,
    DEVELOPMENT_SCORING_START,
    OUTER_ASSESSMENT_CUTOFF,
    PREDICTOR_FIELDS,
    REQUIRED_INDEX_VERSION,
    REQUIRED_M11_DATASET_VERSION,
    REQUIRED_M12_DATASET_VERSION,
    REQUIRED_M12_INTERFACE_VERSION,
)
from credit_risk.predictive_benchmark.m24_calibration import SAFEGUARD_EPS, SAFEGUARD_VERSION
from credit_risk.predictive_benchmark.m26_calibration import MAPPING_SETTINGS_VERSION, SOLVER_NAME
from credit_risk.temporal_robustness.m31_contract import (
    ALIAS_FAMILY,
    ALIAS_ROLES,
    ALIAS_SPECIFICATION,
    CONTRACT_VERSION,
    DECLARED_LAUNCHES,
    HANDOFF_VERSION,
    N_DISTINCT_MONTHS,
    N_JANUARY_UPDATES,
    N_LAUNCH_MONTHS,
    N_LAUNCH_YEAR_SLOTS,
    N_POST_CONTROL_DISTINCT_MONTHS,
    N_POST_CONTROL_SLOTS,
    PRIMARY_ALIASES,
    REPLAY_ALIASES,
    SENSITIVITY_ALIASES,
    STRATEGIES,
)
from credit_risk.temporal_robustness.m32_contract import ENGINE_VERSION
from credit_risk.temporal_robustness.m33_contract import EVALUATION_VERSION, REPORTING_CONTRACT_VERSION

RUNNER_VERSION = "m3.4-development-replay-runner-v1"
CONFIG_VERSION = "m3.4-replay-config-v1"
PREPARE_VERSION = "m3.4-prepare-v1"
STAGE_VERSION = "m3.4-stage-v1"
ASSESS_VERSION = "m3.4-assess-v1"
SOURCE_SYNTHETIC = "synthetic"
SOURCE_LIVE = "live"

CONTRACT_VERSION = CONTRACT_VERSION
ENGINE_VERSION = ENGINE_VERSION
EVALUATION_VERSION = EVALUATION_VERSION
REPORTING_CONTRACT_VERSION = REPORTING_CONTRACT_VERSION
HANDOFF_VERSION = HANDOFF_VERSION
MAPPING_SETTINGS_VERSION = MAPPING_SETTINGS_VERSION
MAPPING_SOLVER = SOLVER_NAME
SAFEGUARD_VERSION = SAFEGUARD_VERSION
SAFEGUARD_EPS = SAFEGUARD_EPS
ACCESS_VERSION = ACCESS_VERSION
CALENDAR_VERSION = CALENDAR_VERSION
REQUIRED_INDEX_VERSION = REQUIRED_INDEX_VERSION
REQUIRED_M11_DATASET_VERSION = REQUIRED_M11_DATASET_VERSION
REQUIRED_M12_DATASET_VERSION = REQUIRED_M12_DATASET_VERSION
REQUIRED_M12_INTERFACE_VERSION = REQUIRED_M12_INTERFACE_VERSION
DEVELOPMENT_SCORING_START = DEVELOPMENT_SCORING_START
DEVELOPMENT_SCORING_END = DEVELOPMENT_SCORING_END
OUTER_ASSESSMENT_CUTOFF = OUTER_ASSESSMENT_CUTOFF
PREDICTOR_FIELDS = PREDICTOR_FIELDS
PRIMARY_ALIASES = PRIMARY_ALIASES
SENSITIVITY_ALIASES = SENSITIVITY_ALIASES
REPLAY_ALIASES = REPLAY_ALIASES
ALIAS_FAMILY = ALIAS_FAMILY
ALIAS_SPECIFICATION = ALIAS_SPECIFICATION
ALIAS_ROLES = ALIAS_ROLES
DECLARED_LAUNCHES = DECLARED_LAUNCHES
STRATEGIES = STRATEGIES

N_DECLARED_UNITS = len(DECLARED_LAUNCHES) * len(REPLAY_ALIASES)
N_SCHEDULED_SLOTS = N_LAUNCH_YEAR_SLOTS * len(REPLAY_ALIASES)
N_INITIAL_SLOTS = N_DECLARED_UNITS
N_SUBSEQUENT_SLOTS = N_SCHEDULED_SLOTS - N_INITIAL_SLOTS

SEED = 42
TRAIN_MONTHS = 60
CALIBRATION_MONTHS = 12
MATURITY_DELAY_MONTHS = 27
FAILURE_RULES = {
    "paired_statistical_calibration_skip": True,
    "post_launch_r_base_single_class_carry_forward": True,
    "unclassified_failure": "stop",
    "unsupported_launch": "declare_gap_no_restart",
    "reuse_historical_fits": False,
}
RESOURCE_POLICY = {
    "forward_release_superseded_fits": True,
    "retain_launch_and_current_states": True,
    "no_replay_wide_loan_rows": True,
    "fresh_output_location": True,
    "no_overwrite": True,
}
EVALUATION_SETTINGS = {
    "assessment_cutoff": OUTER_ASSESSMENT_CUTOFF,
    "exclude_control_year_from_maintenance": True,
    "no_pooling_across_launches": True,
    "loan_weighted_and_equal_month": True,
    "rolling_block_lengths": (6, 12),
    "no_m4_policy": True,
}

CODE_FILES: tuple[str, ...] = (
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

SYNTHETIC_FIXTURE_DIRNAME = "synthetic_m1"
HANDOFF_FILENAME = "handoff.json"
HANDOFF_SIDECAR_FILENAME = "digest.sha256"
PROVENANCE_FILENAME = "m2_provenance.json"
CONFIG_FILENAME = "m3_config.json"
PREPARE_SUMMARY_FILENAME = "prepare_summary.json"
STAGE_SUMMARY_FILENAME = "stage_summary.json"
ASSESS_SUMMARY_FILENAME = "assessment_summary.json"
FIT_INDEX_FILENAME = "fits/index.json"
