"""M5.3 generation-and-sealing contracts for the locked 2019 replay.

Scientific rules reuse M1, corrected M2.6, M3 joint transitions, M4 numeric
semantics and the M5 calendar. Live binding is permit-gated and default-denied.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from credit_risk.held_out_evaluation.m51_contract import (
    FORBIDDEN_SCORING_FIELDS,
    GAIN_PER_UPB,
    H6_BANDS,
    HORIZON_MONTHS,
    LABEL_LAG_MONTHS,
    LAST_FITTING_COHORT,
    LAUNCH,
    LOSS_PER_UPB,
    MAPPING_SETTINGS_VERSION,
    MAPPING_SOLVER,
    MATURITY_OFFSET,
    N_EVALUATION_REQUESTS,
    N_RESERVED_MONTHS,
    N_RUN_IN_MONTHS,
    N_SCORING_MONTHS,
    NEAR_BAND_HIGH,
    NEAR_BAND_LOW,
    NUMERIC_SEMANTICS_VERSION,
    ORDERED_PAIRS,
    POLICIES,
    PREDICTOR_FIELDS,
    PRIMARY_ALIASES,
    QUOTA_DENOMINATOR,
    QUOTA_NUMERATOR,
    RECIPE_HANDOFF_VERSION,
    SAFEGUARD_EPS,
    SAFEGUARD_VERSION,
    SEED,
    STRATEGIES,
    TAU,
    UPDATE_YEARS,
)
from credit_risk.held_out_evaluation.m52_contract import (
    DOCUMENTED_MANIFEST,
    DOCUMENTED_SAMPLE_LOCATOR,
    LAST_ORIGINATION_YEAR,
    LOOKBACK_START_YEAR,
    REQUIRED_SAMPLE_YEARS,
    archive_name as archive_name,
    orig_member as orig_member,
    perf_member as perf_member,
    required_members as required_members,
    required_sources as required_sources,
)

CONTRACT_VERSION = "m5.3-generation-seal-v1"
GUARD_VERSION = "m5.3-replay-guard-v1"
SEAL_VERSION = "m5.3-replay-seal-v1"
INDEX_VERSION = "m5.3-eligible-index-v1"
PROTOCOL_VERSION = "m5-final-evaluation-v1.0"
PROTOCOL_SHA256 = "67adbffaea1168dcdda758e913870f3614a1367e5b45e4303feadd62313f3328"
PROTOCOL_BYTES = 14679
PROTOCOL_PATH = "internal/milestones/m5_final_evaluation_plan.md"
AMENDMENT_VERSION = "A1"
AMENDMENT_SHA256 = "fdc28dc34499f96b88568f5aa08379992fe67dd5e70a1e70470d3d8540e6f4e0"
AMENDMENT_BYTES = 3872
AMENDMENT_PATH = "internal/milestones/m5_reporting_change_amendment.md"
AUTHORIZATION_ID = "M53-REPLAY-02"
AUTHORIZATION_RECORD = "internal/m5_3_replay/retained/M53-REPLAY-02/authorization.json"
RETAINED_DIR = "internal/m5_3_replay/retained/M53-REPLAY-02"
AUTHORIZED_DESTINATION = "artifacts/m5_3/M53-REPLAY-02"
AUTHORIZED_REPORT = "internal/reports/m5_3_replay_02_internal_report.md"
PRIOR_ATTEMPT_ID = "M53-REPLAY-01"
PRIOR_KEY_INVENTORY_DIGEST = "9fa6eb2d017333000e48823f44e749002b906a5b24ae72fb90e7907ff35ebba3"
M52_DESTINATION = "artifacts/m5_2/M52-STRUCT-01"
M52_FINGERPRINT = "e94ad633e407e78fa93101bdd311daa4f2152dd0660aef304fc5d26ed75e3026"
MANIFEST_SHA256 = "886e350f3a651c1cd356c0eadde380341222001cae2bafff653db78134e081b5"
HANDOFF_PATH = (
    "artifacts/m2_6/20261224T165250Z_full/recipe_handoff_20261226T002332Z/handoff.json"
)
HANDOFF_SIDECAR = (
    "artifacts/m2_6/20261224T165250Z_full/recipe_handoff_20261226T002332Z/digest.sha256"
)
HANDOFF_DIGEST = "632f04f6dd91d1bb994cf87a95816583ead298b15d593f32d7e39ca6c0df2e9a"
MANIFEST_M2_PATH = (
    "artifacts/m2_6/20261224T165250Z_full/manifest_20261225T212658Z/manifest.json"
)
MANIFEST_M2_DIGEST = "0e75b3e153b4540f3d45071bd59bb5e1300a1b9322288325cd0ec9d68f0b7695"
M2_RUN_ID = "20261224T165250Z_full"
M2_RANKING_DIGEST = "1375cdcb5506c56751e2191b5caba7fc4c2a577f065d30cf5bb72055734fe145"

LIVE_REPLAY_ENABLED = False
SEED = SEED
LAUNCH = LAUNCH
UPDATE_YEARS = UPDATE_YEARS
PRIMARY_ALIASES = PRIMARY_ALIASES
STRATEGIES = STRATEGIES
POLICIES = POLICIES
ORDERED_PAIRS = ORDERED_PAIRS
PREDICTOR_FIELDS = PREDICTOR_FIELDS
FORBIDDEN_SCORING_FIELDS = FORBIDDEN_SCORING_FIELDS
NUMERIC_SEMANTICS_VERSION = NUMERIC_SEMANTICS_VERSION
MAPPING_SOLVER = MAPPING_SOLVER
MAPPING_SETTINGS_VERSION = MAPPING_SETTINGS_VERSION
SAFEGUARD_VERSION = SAFEGUARD_VERSION
SAFEGUARD_EPS = SAFEGUARD_EPS
RECIPE_HANDOFF_VERSION = RECIPE_HANDOFF_VERSION
HORIZON_MONTHS = HORIZON_MONTHS
LABEL_LAG_MONTHS = LABEL_LAG_MONTHS
MATURITY_OFFSET = MATURITY_OFFSET
LAST_FITTING_COHORT = LAST_FITTING_COHORT
LAST_FITTING_OBSERVATION = "2022-09"
N_SCORING_MONTHS = N_SCORING_MONTHS
N_RUN_IN_MONTHS = N_RUN_IN_MONTHS
N_RESERVED_MONTHS = N_RESERVED_MONTHS
N_EVALUATION_REQUESTS = N_EVALUATION_REQUESTS
N_MONTH_RECIPE_PARTITIONS = 180
N_LOGICAL_ARM_PREDICTIONS = 2_277_396
N_POLICY_DECISIONS = 4_554_792
TAU = TAU
QUOTA_NUMERATOR = QUOTA_NUMERATOR
QUOTA_DENOMINATOR = QUOTA_DENOMINATOR
NEAR_BAND_LOW = NEAR_BAND_LOW
NEAR_BAND_HIGH = NEAR_BAND_HIGH
GAIN_PER_UPB = GAIN_PER_UPB
LOSS_PER_UPB = LOSS_PER_UPB
H6_BANDS = H6_BANDS
LOOKBACK_START_YEAR = LOOKBACK_START_YEAR
LAST_ORIGINATION_YEAR = LAST_ORIGINATION_YEAR
REQUIRED_SAMPLE_YEARS = REQUIRED_SAMPLE_YEARS
DOCUMENTED_SAMPLE_LOCATOR = DOCUMENTED_SAMPLE_LOCATOR
DOCUMENTED_MANIFEST = DOCUMENTED_MANIFEST

PURPOSES: tuple[str, ...] = (
    "identity",
    "eligibility_rebuild",
    "training",
    "calibration",
    "scoring",
    "seal_verification",
)
FORBIDDEN_PURPOSES: tuple[str, ...] = (
    "assessment",
    "evaluation",
    "generic_live",
    "label_table",
)
OPERATIONS: tuple[str, ...] = (
    "authorize",
    "verify_protocol_pins",
    "read_authorization_record",
    "read_m52_structural_evidence",
    "read_manifest",
    "hash_archives_opaque",
    "read_recipe_handoff",
    "rebuild_eligible_keys",
    "training",
    "calibration",
    "scoring",
    "seal",
    "seal_verification",
)
M52_EVIDENCE_FILES: tuple[str, ...] = (
    "structural_summary.json",
    "ledger.jsonl",
    "request_plans.json",
    "eligible_index.jsonl",
    "integrity.json",
)
FOLLOWUP_FIELDS: tuple[str, ...] = (
    "current_loan_delinquency_status",
    "current_actual_upb",
    "zero_balance_code",
    "zero_balance_effective_date",
)
RESOURCE_LIMITS = {
    "max_open_archives": 32,
    "max_key_states": 2_000_000,
    "max_resident_followup_rows": 8_000_000,
    "max_resident_partition_payloads": 1,
    "max_fit_rows": 600_000,
    "index_storage": "disk_jsonl",
    "stream_archives": True,
    "min_free_disk_bytes": 20 * 1024 * 1024 * 1024,
}
RECONCILIATION_TARGETS = {
    "eligible_union": {"n": 663_808, "upb": "161136937578.17"},
    "fitting_history": {"n": 500_679, "upb": "112409703079.23"},
    "scoring": {"n": 253_044, "upb": "72375267673.47"},
    "run_in": {"n": 102_690, "upb": "27484007763.87"},
    "reserved": {"n": 150_354, "upb": "44891259909.60"},
    "first_33": {"n": 137_671, "upb": "41009604909.60"},
    "final_quarter": {"n": 12_683, "upb": "3881655000.00"},
    "overlap": {"n": 89_915},
}
A1_PRIMARY_START = "2021-01"
A1_PRIMARY_END = "2023-12"
A1_FIRST33_START = "2021-01"
A1_FIRST33_END = "2023-09"
A1_QUARTER_START = "2023-10"
A1_QUARTER_END = "2023-12"
PAYOFF_SCHEDULES = {
    "gain_per_upb": "0.00093",
    "half_loss": "0.049535",
    "base": "0.09907",
    "double_loss": "0.19814",
    "reselection": False,
}

CODE_FILES: tuple[str, ...] = (
    "src/credit_risk/held_out_evaluation/m53_contract.py",
    "src/credit_risk/held_out_evaluation/m53_io.py",
    "src/credit_risk/held_out_evaluation/m53_guard.py",
    "src/credit_risk/held_out_evaluation/m53_reader.py",
    "src/credit_risk/held_out_evaluation/m53_entries.py",
    "src/credit_risk/held_out_evaluation/m53_labels.py",
    "src/credit_risk/held_out_evaluation/m53_fit.py",
    "src/credit_risk/held_out_evaluation/m53_state.py",
    "src/credit_risk/held_out_evaluation/m53_seal.py",
    "src/credit_risk/held_out_evaluation/m53_verify.py",
    "src/credit_risk/held_out_evaluation/m53_run.py",
    "src/credit_risk/held_out_evaluation/m51_calendar.py",
    "src/credit_risk/held_out_evaluation/m51_contract.py",
    "src/credit_risk/held_out_evaluation/m51_select.py",
    "src/credit_risk/held_out_evaluation/m52_entries.py",
    "src/credit_risk/analytical_dataset/m1_features.py",
    "src/credit_risk/analytical_dataset/m1_outcomes.py",
    "src/credit_risk/feasibility/m03_eligibility.py",
    "src/credit_risk/predictive_benchmark/m25_fitted.py",
    "src/credit_risk/predictive_benchmark/m26_calibration_fit.py",
    "src/credit_risk/temporal_robustness/m32_fit.py",
    "src/credit_risk/predictive_benchmark/m24_calibration.py",
)


class M53Error(Exception):
    """Safe M5.3 failure. Messages never include row contents or identifiers."""


class PermissionDenied(M53Error):
    """Authorization, permit or output-scope failure."""


class IntegrityFailure(M53Error):
    """Digest, chronology, identity or tamper failure."""


class ScientificStop(M53Error):
    """Support, launch or scientific-rule stop."""


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def digest_payload(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def a1_period_flags(decision_month: str) -> dict[str, bool]:
    month = str(decision_month)
    return {
        "run_in": "2019-01" <= month <= "2020-12",
        "reserved_primary": A1_PRIMARY_START <= month <= A1_PRIMARY_END,
        "reserved_first_33": A1_FIRST33_START <= month <= A1_FIRST33_END,
        "reserved_final_quarter": A1_QUARTER_START <= month <= A1_QUARTER_END,
    }


def payoff_fingerprint() -> str:
    return digest_payload(PAYOFF_SCHEDULES)
