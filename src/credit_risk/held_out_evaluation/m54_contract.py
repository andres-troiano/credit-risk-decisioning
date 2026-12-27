"""M5.4 reserved evaluation contracts. Live binding is permit-gated and default-denied."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from credit_risk.held_out_evaluation.m51_contract import (
    COMPARE_ATOL,
    ENDPOINT_ZERO_ATOL,
    EVALUATION_CUTOFF,
    FOLLOWUP_REQUIRED_THROUGH,
    GAIN_PER_UPB,
    H6_BANDS,
    HORIZON_MONTHS,
    LAUNCH,
    LOSS_PER_UPB,
    MEMBERSHIP_GROUPS,
    N_EVALUATION_REQUESTS,
    N_RESERVED_MONTHS,
    NEAR_BAND_HIGH,
    NEAR_BAND_LOW,
    NUMERIC_SEMANTICS_VERSION,
    ORDERED_PAIRS,
    POLICIES,
    PREDICTOR_FIELDS,
    PRIMARY_ALIASES,
    RESERVED_END,
    RESERVED_START,
    SCENARIOS,
    STRATEGIES,
    TAU,
)
from credit_risk.held_out_evaluation.m53_contract import (
    A1_FIRST33_END,
    A1_FIRST33_START,
    A1_PRIMARY_END,
    A1_PRIMARY_START,
    A1_QUARTER_END,
    A1_QUARTER_START,
    AMENDMENT_BYTES,
    AMENDMENT_PATH,
    AMENDMENT_SHA256,
    AUTHORIZED_DESTINATION as M53_DESTINATION,
    CODE_FILES as M53_CODE_FILES,
    HANDOFF_DIGEST,
    HANDOFF_PATH,
    HANDOFF_SIDECAR,
    M52_DESTINATION,
    M52_EVIDENCE_FILES,
    M52_FINGERPRINT,
    MANIFEST_M2_DIGEST,
    MANIFEST_M2_PATH,
    MANIFEST_SHA256,
    PAYOFF_SCHEDULES,
    PRIOR_KEY_INVENTORY_DIGEST,
    PROTOCOL_BYTES,
    PROTOCOL_PATH,
    PROTOCOL_SHA256,
    RECONCILIATION_TARGETS,
    RETAINED_DIR as M53_RETAINED_DIR,
    a1_period_flags,
    required_sources,
)

CONTRACT_VERSION = "m5.4-reserved-evaluation-v1"
GUARD_VERSION = "m5.4-evaluation-guard-v1"
AGGREGATE_SCHEMA_VERSION = "m5.4-aggregate-schema-v1"
EVALUATOR_SETTINGS_VERSION = "m5.4-evaluator-settings-v1"
INDEPENDENT_RECONSTRUCTOR_VERSION = "m5.4-independent-reconstruct-v1"
PROTOCOL_VERSION = "m5-final-evaluation-v1.0"
AUTHORIZATION_ID = "M54-EVAL-02"
PRIOR_AUTHORIZATION_ID = "M54-EVAL-01"
LOGICAL_PLAN_RUN_ID = "M54-EVAL-01"
REQUIRED_LOGICAL_PLAN_DIGEST = "b88b39638ed3968d27a8f0e1ba4d82d85b138c7a56562a790d5a567ef630e654"
M53_AUTHORIZATION_ID = "M53-REPLAY-02"
M53_INVENTORY_DIGEST = "9f3321482ec0117956ce7e81cc5567de5ab123409e85dc6b64b04cdf3100a66a"
M53_CODE_IDENTITY = "cdae9031e0d54bce77189819c34ecaa1634195df73aafcedd8f596dddfdc1538"
M53_LEDGER_SHA256 = "cc07eab73261e471ec2abd926f15587c8e57c0296f6f83aaa33e7ced30d40e56"
ELIGIBLE_KEY_INVENTORY = "9fa6eb2d017333000e48823f44e749002b906a5b24ae72fb90e7907ff35ebba3"
AUTHORIZED_DESTINATION = "artifacts/m5_4/M54-EVAL-02"
RETAINED_DIR = "internal/m5_4_evaluation/retained/M54-EVAL-02"
AUTHORIZED_REPORT = "internal/reports/m5_4_reserved_evaluation_02_internal_report.md"
PRIOR_DESTINATION = "artifacts/m5_4/M54-EVAL-01"
PRIOR_RETAINED_DIR = "internal/m5_4_evaluation/retained/M54-EVAL-01"
PRIOR_REPORT = "internal/reports/m5_4_reserved_evaluation_internal_report.md"
AUTHORIZATION_RECORD = f"{RETAINED_DIR}/authorization.json"
M53_SEAL_ROOT = f"{M53_DESTINATION}/seal"
M53_EXTERNAL_PINS = f"{M53_RETAINED_DIR}/external_pins.json"
M53_INDEPENDENT_VERIFICATION = f"{M53_RETAINED_DIR}/independent_verification.json"
DOCUMENTED_MANIFEST = "artifacts/m0_1/manifest.json"
DOCUMENTED_SAMPLE_LOCATOR = "data/raw/freddie_mac/sample"
M52_REPORT = "internal/reports/m5_2_input_validation_internal_report.md"
M53_REPORT = "internal/reports/m5_3_replay_02_internal_report.md"
M53_FAILED_REPORT = "internal/reports/m5_3_replay_internal_report.md"

LIVE_EVALUATION_ENABLED = False
LAUNCH = LAUNCH
PRIMARY_ALIASES = PRIMARY_ALIASES
STRATEGIES = STRATEGIES
POLICIES = POLICIES
ORDERED_PAIRS = ORDERED_PAIRS
SCENARIOS = SCENARIOS
PREDICTOR_FIELDS = PREDICTOR_FIELDS
H6_BANDS = H6_BANDS
MEMBERSHIP_GROUPS = MEMBERSHIP_GROUPS
NUMERIC_SEMANTICS_VERSION = NUMERIC_SEMANTICS_VERSION
EVALUATION_CUTOFF = EVALUATION_CUTOFF
FOLLOWUP_REQUIRED_THROUGH = FOLLOWUP_REQUIRED_THROUGH
HORIZON_MONTHS = HORIZON_MONTHS
N_RESERVED_MONTHS = N_RESERVED_MONTHS
N_EVALUATION_REQUESTS = N_EVALUATION_REQUESTS
RESERVED_START = RESERVED_START
RESERVED_END = RESERVED_END
TAU = TAU
NEAR_BAND_LOW = NEAR_BAND_LOW
NEAR_BAND_HIGH = NEAR_BAND_HIGH
GAIN_PER_UPB = GAIN_PER_UPB
LOSS_PER_UPB = LOSS_PER_UPB
COMPARE_ATOL = COMPARE_ATOL
ENDPOINT_ZERO_ATOL = ENDPOINT_ZERO_ATOL
PAYOFF_SCHEDULES = PAYOFF_SCHEDULES
PROTOCOL_SHA256 = PROTOCOL_SHA256
PROTOCOL_BYTES = PROTOCOL_BYTES
PROTOCOL_PATH = PROTOCOL_PATH
AMENDMENT_SHA256 = AMENDMENT_SHA256
AMENDMENT_BYTES = AMENDMENT_BYTES
AMENDMENT_PATH = AMENDMENT_PATH
MANIFEST_SHA256 = MANIFEST_SHA256
HANDOFF_DIGEST = HANDOFF_DIGEST
HANDOFF_PATH = HANDOFF_PATH
HANDOFF_SIDECAR = HANDOFF_SIDECAR
MANIFEST_M2_PATH = MANIFEST_M2_PATH
MANIFEST_M2_DIGEST = MANIFEST_M2_DIGEST
M52_DESTINATION = M52_DESTINATION
M52_FINGERPRINT = M52_FINGERPRINT
M52_EVIDENCE_FILES = M52_EVIDENCE_FILES
M53_DESTINATION = M53_DESTINATION
M53_RETAINED_DIR = M53_RETAINED_DIR
M53_CODE_FILES = M53_CODE_FILES
PRIOR_KEY_INVENTORY_DIGEST = PRIOR_KEY_INVENTORY_DIGEST
RECONCILIATION_TARGETS = RECONCILIATION_TARGETS
A1_PRIMARY_START = A1_PRIMARY_START
A1_PRIMARY_END = A1_PRIMARY_END
A1_FIRST33_START = A1_FIRST33_START
A1_FIRST33_END = A1_FIRST33_END
A1_QUARTER_START = A1_QUARTER_START
A1_QUARTER_END = A1_QUARTER_END
a1_period_flags = a1_period_flags
required_sources = required_sources

N_RESERVED_LOANS = 150_354
N_FIRST33_LOANS = 137_671
N_QUARTER_LOANS = 12_683
RESERVED_UPB = "44891259909.60"
FIRST33_UPB = "41009604909.60"
QUARTER_UPB = "3881655000.00"
N_RESERVED_LOAN_RECIPE_ROWS = 451_062
N_RESERVED_PREDICTIONS = 1_353_186
N_RESERVED_DECISIONS = 2_706_372
N_SCORING_KEYS = 253_044
N_PARTITION_ROWS = 759_132
N_ARM_PREDICTIONS = 2_277_396
N_POLICY_DECISIONS = 4_554_792
N_PARTITIONS = 180
N_POOLED_PREDICTIVE = 9
N_POLICY_COMPARISONS = 18
N_VALUE_COMPARISONS = 54
AGE_MAX = 6
PERIODS: tuple[str, ...] = ("primary", "first_33", "final_quarter")
PERIOD_BOUNDS = {
    "primary": (A1_PRIMARY_START, A1_PRIMARY_END),
    "first_33": (A1_FIRST33_START, A1_FIRST33_END),
    "final_quarter": (A1_QUARTER_START, A1_QUARTER_END),
}

FOLLOWUP_FIELDS: tuple[str, ...] = (
    "current_loan_delinquency_status",
    "current_actual_upb",
    "zero_balance_code",
    "zero_balance_effective_date",
)
ENTRY_PROJECTION_FIELDS: tuple[str, ...] = PREDICTOR_FIELDS
FORBIDDEN_AUDIT_MODULES: tuple[str, ...] = (
    "credit_risk.held_out_evaluation.m54_reader",
    "credit_risk.held_out_evaluation.m54_labels",
    "credit_risk.held_out_evaluation.m54_run",
    "credit_risk.analytical_dataset.m1_outcomes",
)
FORBIDDEN_REAL_MARKERS: tuple[str, ...] = ("/data/", "/artifacts/m5_3/", "freddie_mac", "CURRENT.json")
FAILED_ATTEMPT_MARKERS: tuple[str, ...] = ("M53-REPLAY-01", "artifacts/m5_3/M53-REPLAY-01")
IDENTIFYING_MARKERS: tuple[str, ...] = ("loan_identifier", "F18Q", "F09Q", "F21Q", "F22Q", "F23Q", "SYN-")

PURPOSES: tuple[str, ...] = (
    "identity",
    "outcome_free_verification",
    "assessment",
    "aggregate_reconstruction",
)
FORBIDDEN_PURPOSES: tuple[str, ...] = (
    "training",
    "calibration",
    "scoring",
    "refit",
    "rescore",
    "generic_live",
    "label_table",
    "run_in_assessment",
)
OPERATIONS: tuple[str, ...] = (
    "authorize",
    "verify_protocol_pins",
    "read_authorization_record",
    "verify_m53_code_identity",
    "read_m53_external_pins",
    "read_manifest",
    "hash_archives_opaque",
    "verify_partitions_outcome_free",
    "derive_assessment_plan",
    "prelabel_controls",
    "record_opening",
    "assessment_followup",
    "classify_reserved",
    "accumulate_aggregates",
    "seal_aggregates",
    "independent_reconstruction",
)
ALLOWED_PATHS: tuple[str, ...] = (
    PROTOCOL_PATH,
    AMENDMENT_PATH,
    M53_DESTINATION,
    M53_RETAINED_DIR,
    M53_EXTERNAL_PINS,
    M53_INDEPENDENT_VERIFICATION,
    DOCUMENTED_MANIFEST,
    DOCUMENTED_SAMPLE_LOCATOR,
    M52_DESTINATION,
    HANDOFF_PATH,
    HANDOFF_SIDECAR,
    MANIFEST_M2_PATH,
    AUTHORIZED_DESTINATION,
    RETAINED_DIR,
    AUTHORIZED_REPORT,
)
RESOURCE_LIMITS = {
    "max_open_archives": 32,
    "max_reserved_loans": 200_000,
    "max_resident_followup_rows": 8_000_000,
    "max_resident_partition_payloads": 1,
    "index_storage": "disk_jsonl",
    "stream_archives": True,
    "min_free_disk_bytes": 20 * 1024 * 1024 * 1024,
}

CODE_FILES: tuple[str, ...] = (
    "src/credit_risk/held_out_evaluation/m54_contract.py",
    "src/credit_risk/held_out_evaluation/m54_io.py",
    "src/credit_risk/held_out_evaluation/m54_guard.py",
    "src/credit_risk/held_out_evaluation/m54_reader.py",
    "src/credit_risk/held_out_evaluation/m54_labels.py",
    "src/credit_risk/held_out_evaluation/m54_metrics.py",
    "src/credit_risk/held_out_evaluation/m54_eval.py",
    "src/credit_risk/held_out_evaluation/m54_verify.py",
    "src/credit_risk/held_out_evaluation/m54_run.py",
    "src/credit_risk/held_out_evaluation/m51_calendar.py",
    "src/credit_risk/held_out_evaluation/m51_contract.py",
    "src/credit_risk/held_out_evaluation/m51_select.py",
    "src/credit_risk/held_out_evaluation/m51_metrics.py",
    "src/credit_risk/held_out_evaluation/m53_verify.py",
    "src/credit_risk/held_out_evaluation/m53_seal.py",
    "src/credit_risk/analytical_dataset/m1_outcomes.py",
    "src/credit_risk/predictive_benchmark/m24_metrics.py",
    "src/credit_risk/temporal_robustness/m33_diagnostics.py",
    "src/credit_risk/temporal_robustness/m33_contract.py",
)

EVALUATOR_SETTINGS = {
    "version": EVALUATOR_SETTINGS_VERSION,
    "cutoff": EVALUATION_CUTOFF,
    "followup_through": FOLLOWUP_REQUIRED_THROUGH,
    "horizon_months": HORIZON_MONTHS,
    "launch": LAUNCH,
    "recipes": list(PRIMARY_ALIASES),
    "pairs": [list(pair) for pair in ORDERED_PAIRS],
    "policies": list(POLICIES),
    "scenarios": list(SCENARIOS),
    "age_max": AGE_MAX,
    "collision_sensitivity": "collisions_as_E_other_U_unknown_decisions_fixed",
    "a1_periods": list(PERIODS),
    "numeric_version": NUMERIC_SEMANTICS_VERSION,
    "compare_atol": COMPARE_ATOL,
    "endpoint_zero_atol": ENDPOINT_ZERO_ATOL,
    "no_refit": True,
    "no_rescore": True,
    "no_reselection": True,
}


class M54Error(Exception):
    """Safe M5.4 failure. Messages never include row contents or identifiers."""


class PermissionDenied(M54Error):
    """Authorization, permit or output-scope failure."""


class IntegrityFailure(M54Error):
    """Digest, chronology, identity or tamper failure."""


class ScientificStop(M54Error):
    """Support, chronology or scientific-rule stop."""


class EvaluationError(M54Error):
    """Safe evaluation failure."""


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def digest_payload(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def settings_fingerprint() -> str:
    return digest_payload(EVALUATOR_SETTINGS)


def pair_token(arm_a: str, arm_b: str) -> str:
    return f"{arm_a}_{arm_b}"
