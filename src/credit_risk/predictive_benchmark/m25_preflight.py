"""M2.5 development preflight. Validation and training-only support. No fitting."""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from credit_risk.feasibility.m02_io import write_json
from credit_risk.analytical_dataset.m13_access import FittingBatch, KeyRow, SensitivityBatch, TemporalAccess, TemporalAccessError
from credit_risk.analytical_dataset.m13_calendar import authorized_update_schedule, is_mature_at
from credit_risk.analytical_dataset.m13_contract import (
    ACCESS_VERSION,
    CALENDAR_VERSION,
    DEVELOPMENT_ENTRY_MAX,
    DEVELOPMENT_SCORING_END,
    PREDICTOR_FIELDS,
    REQUIRED_INDEX_VERSION,
    REQUIRED_M11_DATASET_VERSION,
    REQUIRED_M12_DATASET_VERSION,
)
from credit_risk.analytical_dataset.m14_contract import (
    RECONCILIATION_VERSION,
    REFERENCE_2018_TRAIN_E,
    REFERENCE_2018_TRAIN_RESOLVED,
    REFERENCE_SCORING_ELIGIBLE,
)
from credit_risk.analytical_dataset.m14_dates import independent_update_windows
from credit_risk.predictive_benchmark.m21_access import BenchmarkAccess, BenchmarkAccessError
from credit_risk.predictive_benchmark.m21_contract import (
    CONTRACT_VERSION,
    FAMILY_SPECIFICATIONS,
    HISTORICAL_RUN_ID,
    N_DEVELOPMENT_UPDATES,
    N_LAUNCH_MONTH_MEMBERSHIPS,
    N_SHARED_MONTHS,
    N_UNIQUE_SCORING_MONTHS,
)
from credit_risk.predictive_benchmark.m21_estimator import EstimatorContractError, validate_estimator_matrix
from credit_risk.predictive_benchmark.m21_schedule import (
    ScheduleError,
    annual_scoring_requests,
    development_updates,
    launch_month_memberships,
    shared_scoring_months,
    unique_scoring_months,
)
from credit_risk.predictive_benchmark.m22_logistic import LogisticContractError, age_band, parse_predictor_row as parse_logistic
from credit_risk.predictive_benchmark.m22_scorecard import ScorecardError, parse_predictor_row as parse_scorecard
from credit_risk.predictive_benchmark.m23_lightgbm_features import LightGBMContractError, parse_predictor_row as parse_lightgbm

PREFLIGHT_VERSION = "m2.5-development-preflight-v1"
REQUIRED_DEVELOPMENT_RUN_ID = HISTORICAL_RUN_ID
CORE_TERM_PRODUCTS: tuple[int, ...] = (180, 240, 360)
EXPANDED_TERM_PRODUCTS: tuple[int, ...] = (120, 180, 240, 300, 360)
TERM_SUPPORT_KEYS: tuple[str, ...] = (
    "120",
    "180",
    "240",
    "300",
    "360",
    "other_valid",
    "missing",
)
AGE_BANDS: tuple[str, ...] = ("0", "1", "2-6", "7-12", "13+", "missing")
PURPOSE_LEVELS: tuple[str, ...] = ("P", "C", "N", "R", "missing")
OCCUPANCY_LEVELS: tuple[str, ...] = ("P", "I", "S", "missing")
BORROWER_LEVELS: tuple[str, ...] = ("one", "multiple", "missing")
NUMERIC_FIELDS: tuple[str, ...] = (
    "classic_fico",
    "original_ltv",
    "original_dti",
    "original_principal",
    "contractual_rate",
    "entry_age",
)
SPECIFICATION_PARSERS: tuple[tuple[str, str, Any], ...] = (
    ("logistic", "linear", parse_logistic),
    ("logistic", "spline", parse_logistic),
    ("scorecard", "scorecard", parse_scorecard),
    ("lightgbm", "lightgbm", parse_lightgbm),
)
FIELD_HINTS: tuple[tuple[str, str], ...] = (
    ("FICO", "classic_fico"),
    ("LTV", "original_ltv"),
    ("DTI", "original_dti"),
    ("principal", "original_principal"),
    ("rate", "contractual_rate"),
    ("term", "original_term"),
    ("purpose", "loan_purpose"),
    ("occupancy", "occupancy_status"),
    ("borrower", "borrower_count"),
    ("age", "entry_age"),
    ("field", "schema"),
    ("schema", "schema"),
    ("order", "schema"),
)
M1_CALIBRATION_REFERENCE: dict[int, dict[str, int]] = {
    2008: {"eligible": 50018, "E": 427, "U": 65, "resolved": 49953, "collisions": 41},
    2009: {"eligible": 48124, "E": 723, "U": 49, "resolved": 48075, "collisions": 29},
    2010: {"eligible": 49472, "E": 1683, "U": 62, "resolved": 49410, "collisions": 26},
    2011: {"eligible": 53412, "E": 2798, "U": 84, "resolved": 53328, "collisions": 23},
    2012: {"eligible": 51164, "E": 720, "U": 79, "resolved": 51085, "collisions": 13},
    2013: {"eligible": 48649, "E": 367, "U": 76, "resolved": 48573, "collisions": 5},
    2014: {"eligible": 49279, "E": 336, "U": 84, "resolved": 49195, "collisions": 8},
    2015: {"eligible": 49267, "E": 266, "U": 111, "resolved": 49156, "collisions": 5},
    2016: {"eligible": 50438, "E": 210, "U": 65, "resolved": 50373, "collisions": 5},
    2017: {"eligible": 48669, "E": 272, "U": 76, "resolved": 48593, "collisions": 5},
    2018: {"eligible": 50875, "E": 210, "U": 51, "resolved": 50824, "collisions": 9},
}
JANUARY_2015_SCENARIO_REFERENCE = {
    "denominator": 49267,
    "resolved_only": {"included": 49156, "omitted": 111, "positive": 266},
    "collisions_as_positive": {"included": 49161, "omitted": 106, "positive": 271},
    "unresolved_as_negative": {"included": 49267, "omitted": 0, "positive": 266},
    "unresolved_as_positive": {"included": 49267, "omitted": 0, "positive": 377},
}
ROLES: tuple[str, ...] = (
    "training",
    "primary_calibration",
    "calibration_sensitivity",
    "monthly_scoring",
)


class PreflightError(Exception):
    """Safe preflight failure. Messages never include row contents."""


def require_development_run_id(expected_run_id: str | None) -> str:
    token = "" if expected_run_id is None else str(expected_run_id).strip()
    if not token:
        raise PreflightError("expected run id is required")
    if any(marker in token for marker in ("/", "\\", "..")):
        raise PreflightError("expected run id must not be a path")
    if token != REQUIRED_DEVELOPMENT_RUN_ID:
        raise PreflightError("expected run id does not match the authorized development run")
    return token


def artifact_root(root: Path, run_id: str) -> Path:
    return root / "artifacts" / "m2_5" / run_id


def fresh_output_dir(root: Path, run_id: str, *, stamp: str | None = None) -> Path:
    token = stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = artifact_root(root, run_id) / f"preflight_{token}"
    if path.exists():
        raise PreflightError("preflight output path already exists")
    path.mkdir(parents=True, exist_ok=False)
    return path


def inspect_m14_identity(root: Path, run_id: str) -> dict[str, Any]:
    manifest_path = root / "artifacts" / "m1_4" / run_id / "run_manifest.json"
    if not manifest_path.exists():
        raise PreflightError("M1.4 reconciliation evidence is missing")
    try:
        payload = json.loads(manifest_path.read_text())
    except json.JSONDecodeError as exc:
        raise PreflightError("M1.4 reconciliation evidence is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise PreflightError("M1.4 reconciliation evidence must be a JSON object")
    if payload.get("run_id") != run_id:
        raise PreflightError("M1.4 reconciliation run identity mismatch")
    if payload.get("reconciliation_version") != RECONCILIATION_VERSION:
        raise PreflightError("M1.4 reconciliation version mismatch")
    if payload.get("ok") is not True:
        raise PreflightError("M1.4 reconciliation evidence is not accepted")
    return {
        "reconciliation_version": payload.get("reconciliation_version"),
        "profile_version": payload.get("profile_version"),
        "ok": True,
        "run_id": run_id,
    }


def calibration_reference_matches(observed: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    """Compare declared calibration fields only. Extra observed keys are ignored."""
    return all(observed.get(field) == expected[field] for field in expected)


def request_local_primary_counts(primary: FittingBatch) -> dict[str, Any]:
    included = len(primary.keys)
    positive = sum(1 for label in primary.labels if label == 1)
    return {
        "denominator_kind": "request_local_resolved_only",
        "included": included,
        "omitted": 0,
        "positive": positive,
        "negative": included - positive,
        "note": (
            "Zero omitted counts exclusions inside an already filtered resolved-only "
            "request. It is not the complete mature calibration pool."
        ),
    }


def _aligned_side(sensitivity: SensitivityBatch) -> list[tuple[KeyRow, Mapping[str, Any]]]:
    if len(sensitivity.keys) != len(sensitivity.side):
        raise PreflightError("sensitivity keys and side information are not aligned")
    rows: list[tuple[KeyRow, Mapping[str, Any]]] = []
    for key, side in zip(sensitivity.keys, sensitivity.side, strict=True):
        if side.get("loan_identifier") != key.loan_identifier or side.get("decision_month") != key.decision_month:
            raise PreflightError("sensitivity side information is not aligned with keys")
        rows.append((key, side))
    return rows


def verify_primary_matches_resolved_sensitivity(
    primary: FittingBatch,
    sensitivity: SensitivityBatch,
) -> None:
    resolved_pairs: list[tuple[str, str, int]] = []
    for key, side in _aligned_side(sensitivity):
        state = side.get("outcome_state")
        label = side.get("binary_label")
        if state in {"E", "N"}:
            if label not in {0, 1}:
                raise PreflightError("resolved sensitivity label is invalid")
            resolved_pairs.append((key.loan_identifier, key.decision_month, int(label)))
        elif state == "U":
            if label is not None:
                raise PreflightError("unresolved sensitivity label must remain null")
        else:
            raise PreflightError("sensitivity outcome state is invalid")
    primary_pairs = [
        (key.loan_identifier, key.decision_month, int(label))
        for key, label in zip(primary.keys, primary.labels, strict=True)
    ]
    if resolved_pairs != primary_pairs:
        raise PreflightError("primary calibration does not match the resolved sensitivity subset")


def comparable_scenario_support(
    primary: FittingBatch,
    sensitivity: SensitivityBatch,
) -> dict[str, Any]:
    """Count scenario support on the complete mature calibration pool. No fitting."""
    verify_primary_matches_resolved_sensitivity(primary, sensitivity)
    denominator = len(sensitivity.keys)
    counts = {
        "resolved_only": {"included": 0, "omitted": 0, "positive": 0, "negative": 0},
        "collisions_as_positive": {"included": 0, "omitted": 0, "positive": 0, "negative": 0},
        "unresolved_as_negative": {"included": 0, "omitted": 0, "positive": 0, "negative": 0},
        "unresolved_as_positive": {"included": 0, "omitted": 0, "positive": 0, "negative": 0},
    }
    n_unresolved = 0
    n_collisions = 0
    n_events = 0
    n_negatives = 0
    for _key, side in _aligned_side(sensitivity):
        state = side.get("outcome_state")
        collision = bool(side.get("unresolved_collision"))
        if state == "E":
            n_events += 1
            for scenario in counts.values():
                scenario["included"] += 1
                scenario["positive"] += 1
            continue
        if state == "N":
            n_negatives += 1
            for scenario in counts.values():
                scenario["included"] += 1
                scenario["negative"] += 1
            continue
        if state != "U":
            raise PreflightError("sensitivity outcome state is invalid")
        n_unresolved += 1
        if collision:
            n_collisions += 1
        counts["resolved_only"]["omitted"] += 1
        if collision:
            counts["collisions_as_positive"]["included"] += 1
            counts["collisions_as_positive"]["positive"] += 1
        else:
            counts["collisions_as_positive"]["omitted"] += 1
        counts["unresolved_as_negative"]["included"] += 1
        counts["unresolved_as_negative"]["negative"] += 1
        counts["unresolved_as_positive"]["included"] += 1
        counts["unresolved_as_positive"]["positive"] += 1
    for scenario, row in counts.items():
        if row["included"] + row["omitted"] != denominator:
            raise PreflightError("scenario counts do not reconcile to the complete calibration pool")
        if row["positive"] + row["negative"] != row["included"]:
            raise PreflightError("scenario class counts do not reconcile to included rows")
        row["denominator"] = denominator
        row["denominator_kind"] = "complete_mature_calibration_pool"
        row["scenario"] = scenario
    return {
        "denominator": denominator,
        "denominator_kind": "complete_mature_calibration_pool",
        "n_events": n_events,
        "n_negatives": n_negatives,
        "n_unresolved": n_unresolved,
        "n_collisions": n_collisions,
        "n_resolved": n_events + n_negatives,
        "request_local_primary": request_local_primary_counts(primary),
        "scenarios": counts,
    }


def _field_from_error(exc: BaseException) -> str:
    if isinstance(exc, (KeyError, EstimatorContractError)):
        return "schema"
    message = str(exc)
    for hint, field in FIELD_HINTS:
        if hint.lower() in message.lower():
            return field
    return "schema"


def _blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def validate_specification_domains(
    keys: Sequence[KeyRow],
    predictors: Sequence[Mapping[str, Any]],
    *,
    role: str,
    update_year: int | None,
    exposure: Sequence[Mapping[str, Any]] | None = None,
    labels: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Pure domain validation. Returns safe counts only."""
    try:
        validated_keys, validated_predictors = validate_estimator_matrix(
            keys, predictors, labels=labels, exposure=exposure
        )
    except EstimatorContractError as exc:
        return {
            "ok": False,
            "role": role,
            "update_year": update_year,
            "denominator": len(keys),
            "n_keys": len(keys),
            "n_invalid_occurrences": len(keys) or 1,
            "n_invalid_unique_loans": 0,
            "violations": [
                {
                    "specification": "schema",
                    "family": "schema",
                    "field": _field_from_error(exc),
                    "role": role,
                    "update_year": update_year,
                    "n_occurrences": len(keys) or 1,
                    "n_unique_loans": 0,
                    "denominator": len(keys),
                }
            ],
        }
    if len(validated_keys) != len(validated_predictors):
        raise PreflightError("validated keys and predictors are not aligned")
    violations: dict[tuple[str, str, str], dict[str, Any]] = {}
    invalid_keys: set[str] = set()
    invalid_occurrences = 0
    for key, row in zip(validated_keys, validated_predictors, strict=True):
        row_invalid = False
        for family, specification, parser in SPECIFICATION_PARSERS:
            try:
                parser(row)
            except (
                LogisticContractError,
                ScorecardError,
                LightGBMContractError,
                KeyError,
                TypeError,
                ValueError,
            ) as exc:
                row_invalid = True
                field = _field_from_error(exc)
                slot = violations.setdefault(
                    (family, specification, field),
                    {
                        "family": family,
                        "specification": specification,
                        "field": field,
                        "role": role,
                        "update_year": update_year,
                        "n_occurrences": 0,
                        "unique_loans": set(),
                        "denominator": len(validated_keys),
                    },
                )
                slot["n_occurrences"] += 1
                slot["unique_loans"].add(key.loan_identifier)
        if row_invalid:
            invalid_occurrences += 1
            invalid_keys.add(key.loan_identifier)
    safe_violations = []
    for slot in violations.values():
        unique_loans = slot.pop("unique_loans")
        slot["n_unique_loans"] = len(unique_loans)
        safe_violations.append(slot)
    safe_violations.sort(key=lambda item: (item["family"], item["specification"], item["field"]))
    return {
        "ok": not safe_violations,
        "role": role,
        "update_year": update_year,
        "denominator": len(validated_keys),
        "n_keys": len(validated_keys),
        "n_invalid_occurrences": invalid_occurrences,
        "n_invalid_unique_loans": len(invalid_keys),
        "violations": safe_violations,
    }


def _term_bucket(token: str) -> str:
    if token == "":
        return "missing"
    if not token.isdigit():
        return "invalid"
    value = int(token)
    if value <= 0:
        return "invalid"
    if value in EXPANDED_TERM_PRODUCTS:
        return str(value)
    return "other_valid"


def _age_bucket(token: str) -> str:
    if token == "":
        return "missing"
    if not token.isdigit() and not (token.startswith("-") and token[1:].isdigit()):
        return "invalid"
    value = int(token)
    if value < 0:
        return "invalid"
    return age_band(value)


def empty_training_support() -> dict[str, Any]:
    return {
        "n_resolved": 0,
        "n_events": 0,
        "terms": {name: 0 for name in TERM_SUPPORT_KEYS},
        "term_months": {name: set() for name in ("120", "300")},
        "missingness": {name: 0 for name in PREDICTOR_FIELDS},
        "observed_numeric": {name: set() for name in NUMERIC_FIELDS},
        "purpose": Counter(),
        "occupancy": Counter(),
        "borrower": Counter(),
        "age_bands": Counter(),
        "unique_loans": set(),
    }


def accumulate_training_support(
    support: dict[str, Any],
    keys: Sequence[KeyRow],
    predictors: Sequence[Mapping[str, str]],
    labels: Sequence[int],
) -> None:
    if not (len(keys) == len(predictors) == len(labels)):
        raise PreflightError("training support inputs are not aligned")
    for key, row, label in zip(keys, predictors, labels, strict=True):
        support["n_resolved"] += 1
        support["n_events"] += int(label)
        support["unique_loans"].add(key.loan_identifier)
        term = _term_bucket(str(row.get("original_term") or "").strip())
        if term in support["terms"]:
            support["terms"][term] += 1
        if term in support["term_months"]:
            support["term_months"][term].add(key.decision_month)
        for field in PREDICTOR_FIELDS:
            token = str(row.get(field) or "").strip()
            if token == "":
                support["missingness"][field] += 1
            elif field in support["observed_numeric"]:
                support["observed_numeric"][field].add(token)
        purpose = str(row.get("loan_purpose") or "").strip() or "missing"
        occupancy = str(row.get("occupancy_status") or "").strip() or "missing"
        borrower = str(row.get("borrower_count") or "").strip() or "missing"
        support["purpose"][purpose] += 1
        support["occupancy"][occupancy] += 1
        support["borrower"][borrower] += 1
        support["age_bands"][_age_bucket(str(row.get("entry_age") or "").strip())] += 1


def freeze_training_support(support: dict[str, Any], *, train_months: Sequence[str]) -> dict[str, Any]:
    n = int(support["n_resolved"])
    terms = {}
    for name in TERM_SUPPORT_KEYS:
        count = int(support["terms"][name])
        terms[name] = {"count": count, "share": None if n == 0 else count / n}
    missingness = {}
    absent_or_constant = []
    for field in PREDICTOR_FIELDS:
        missing = int(support["missingness"][field])
        missingness[field] = {"missing": missing, "share": None if n == 0 else missing / n}
        observed_n = n - missing
        if observed_n == 0:
            absent_or_constant.append({"field": field, "status": "absent"})
        elif field in support["observed_numeric"] and len(support["observed_numeric"][field]) == 1:
            absent_or_constant.append({"field": field, "status": "constant"})
    unsupported = {
        "loan_purpose": [level for level in PURPOSE_LEVELS if support["purpose"][level] == 0],
        "occupancy_status": [level for level in OCCUPANCY_LEVELS if support["occupancy"][level] == 0],
        "borrower_count": [level for level in BORROWER_LEVELS if support["borrower"][level] == 0],
        "entry_age": [level for level in AGE_BANDS if support["age_bands"][level] == 0],
        "original_term_expanded": [
            name for name in ("120", "180", "240", "300", "360") if support["terms"][name] == 0
        ],
    }
    month_support = {}
    for term in ("120", "300"):
        present = support["term_months"][term]
        month_support[term] = {
            "count": int(support["terms"][term]),
            "n_months_present": len(present),
            "n_training_months": len(train_months),
            "absent_window": int(support["terms"][term]) == 0,
        }
    return {
        "n_resolved": n,
        "n_events": int(support["n_events"]),
        "n_unique_loans": len(support["unique_loans"]),
        "terms": terms,
        "term_window_support": month_support,
        "missingness": missingness,
        "absent_or_constant_inputs": absent_or_constant,
        "age_bands": {name: int(support["age_bands"][name]) for name in AGE_BANDS},
        "unsupported_or_absent_levels": unsupported,
        "purpose": {name: int(support["purpose"][name]) for name in PURPOSE_LEVELS},
        "occupancy": {name: int(support["occupancy"][name]) for name in OCCUPANCY_LEVELS},
        "borrower_count": {name: int(support["borrower"][name]) for name in BORROWER_LEVELS},
    }


def recommend_term_vocabulary(update_support: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    min_120 = None
    min_300 = None
    absent_120: list[int] = []
    absent_300: list[int] = []
    for row in update_support:
        year = int(row["update_year"])
        count_120 = int(row["terms"]["120"]["count"])
        count_300 = int(row["terms"]["300"]["count"])
        min_120 = count_120 if min_120 is None else min(min_120, count_120)
        min_300 = count_300 if min_300 is None else min(min_300, count_300)
        if count_120 == 0:
            absent_120.append(year)
        if count_300 == 0:
            absent_300.append(year)
    expanded_supported = not absent_120 and not absent_300
    recommendation = "expanded" if expanded_supported else "core"
    return {
        "recommended_vocabulary": recommendation,
        "core_products": list(CORE_TERM_PRODUCTS),
        "expanded_products": list(EXPANDED_TERM_PRODUCTS),
        "minimum_support": {"120": min_120, "300": min_300},
        "absent_windows": {"120": absent_120, "300": absent_300},
        "decision": "left_for_review",
        "evidence_scope": "resolved_training_requests_only",
        "remaining_uncertainty": (
            "Support is descriptive. Rare added products can remain in an expanded "
            "vocabulary under regularization, but an absent training window would "
            "leave that product unsupported for the affected update. Scoring and "
            "calibration distributions were not used."
        ),
    }


def _window_maturity_ok(months: Sequence[str], cutoff: str) -> bool:
    return all(is_mature_at(month, cutoff) for month in months)


def _keys_in_window(keys: Sequence[KeyRow], start: str, end: str) -> bool:
    return all(start <= key.decision_month <= end for key in keys)


def _month_set(keys: Sequence[KeyRow]) -> set[str]:
    return {key.loan_identifier for key in keys}


def calendar_contract_summary() -> dict[str, Any]:
    updates = development_updates()
    memberships = launch_month_memberships()
    shared = shared_scoring_months()
    unique = unique_scoring_months()
    requests = annual_scoring_requests()
    windows = []
    for year in updates:
        schedule = authorized_update_schedule(year)
        independent = independent_update_windows(year)
        windows.append(
            {
                "update_year": year,
                "T": schedule.T,
                "m": schedule.m,
                "train_start": schedule.train_start,
                "train_end": schedule.train_end,
                "cal_start": schedule.cal_start,
                "cal_end": schedule.cal_end,
                "n_train_months": len(schedule.train_months),
                "n_cal_months": len(schedule.cal_months),
                "independent_match": (
                    schedule.train_start == independent["train_start"]
                    and schedule.train_end == independent["train_end"]
                    and schedule.cal_start == independent["cal_start"]
                    and schedule.cal_end == independent["cal_end"]
                    and schedule.T == independent["T"]
                ),
            }
        )
    return {
        "n_updates": len(updates),
        "updates": list(updates),
        "n_launch_month_memberships": len(memberships),
        "n_shared_months": len(shared),
        "n_unique_scoring_months": len(unique),
        "n_scoring_requests": len(requests),
        "scoring_start": unique[0],
        "scoring_end": unique[-1],
        "windows": windows,
        "ok": (
            len(updates) == N_DEVELOPMENT_UPDATES
            and len(memberships) == N_LAUNCH_MONTH_MEMBERSHIPS
            and len(shared) == N_SHARED_MONTHS
            and len(unique) == N_UNIQUE_SCORING_MONTHS
            and len(requests) == N_UNIQUE_SCORING_MONTHS
            and unique[-1] == DEVELOPMENT_SCORING_END
            and all(row["independent_match"] and row["n_train_months"] == 60 and row["n_cal_months"] == 12 for row in windows)
        ),
    }


def _safe_record(checks: list[dict[str, Any]], check_id: str, expected: Any, observed: Any, passed: bool) -> None:
    checks.append({"id": check_id, "expected": expected, "observed": observed, "passed": passed})


def _merge_domain(target: dict[str, Any], result: Mapping[str, Any]) -> None:
    target["n_batches"] += 1
    target["n_occurrences"] += int(result["n_keys"])
    if not result["ok"]:
        target["ok"] = False
        target["blocked_paths"].append(
            {
                "role": result["role"],
                "update_year": result["update_year"],
                "denominator": result["denominator"],
                "n_invalid_occurrences": result["n_invalid_occurrences"],
                "n_invalid_unique_loans": result["n_invalid_unique_loans"],
            }
        )
        target["violations"].extend(result["violations"])


def run_preflight_on_access(
    access: BenchmarkAccess,
    *,
    require_real_references: bool = False,
) -> dict[str, Any]:
    if not isinstance(access, BenchmarkAccess):
        raise PreflightError("preflight requires the M2 access adapter")
    started = time.perf_counter()
    checks: list[dict[str, Any]] = []
    calendar = calendar_contract_summary()
    _safe_record(checks, "calendar_contract", True, calendar["ok"], calendar["ok"] is True)
    if not calendar["ok"]:
        return {
            "ok": False,
            "status": "BLOCKED",
            "cause": "calendar contract failed",
            "checks": checks,
            "calendar": calendar,
        }

    updates_payload: list[dict[str, Any]] = []
    training_support_rows: list[dict[str, Any]] = []
    domain = {
        "ok": True,
        "n_batches": 0,
        "n_occurrences": 0,
        "blocked_paths": [],
        "violations": [],
        "specifications": [
            {"family": family, "specification": specification}
            for family, specs in FAMILY_SPECIFICATIONS.items()
            for specification in specs
        ],
    }
    scoring_keys: set[str] = set()
    scoring_occurrences = 0
    scoring_months_requested: list[str] = []

    try:
        for year in development_updates():
            schedule = authorized_update_schedule(year)
            train = access.training(year)
            primary = access.primary_calibration(year)
            sensitivity = access.calibration_sensitivity(year)
            train_ids = _month_set(train.keys)
            cal_ids = _month_set(primary.keys)
            windows_ok = (
                train.window_start == schedule.train_start
                and train.window_end == schedule.train_end
                and primary.window_start == schedule.cal_start
                and primary.window_end == schedule.cal_end
                and sensitivity.window_start == schedule.cal_start
                and sensitivity.window_end == schedule.cal_end
                and train.T == schedule.T
                and primary.T == schedule.T
                and sensitivity.T == schedule.T
            )
            membership_ok = (
                _keys_in_window(train.keys, schedule.train_start, schedule.train_end)
                and _keys_in_window(primary.keys, schedule.cal_start, schedule.cal_end)
                and _keys_in_window(sensitivity.keys, schedule.cal_start, schedule.cal_end)
                and _window_maturity_ok(schedule.train_months, schedule.T)
                and _window_maturity_ok(schedule.cal_months, schedule.T)
                and train_ids.isdisjoint(cal_ids)
            )
            support = comparable_scenario_support(primary, sensitivity)
            cal_counts = {
                "eligible": support["denominator"],
                "E": support["n_events"],
                "N": support["n_negatives"],
                "U": support["n_unresolved"],
                "resolved": support["n_resolved"],
                "collisions": support["n_collisions"],
            }
            train_resolved = len(train.keys)
            train_events = sum(1 for label in train.labels if label == 1)
            if any(key.decision_month > DEVELOPMENT_ENTRY_MAX for key in train.keys + primary.keys + sensitivity.keys):
                raise PreflightError("fitting request returned a protected decision month")
            if not windows_ok or not membership_ok:
                raise PreflightError(f"update {year} failed calendar or membership checks")
            reference_ok = True
            if require_real_references:
                expected = M1_CALIBRATION_REFERENCE[year]
                reference_ok = calibration_reference_matches(cal_counts, expected)
                if year == 2018:
                    reference_ok = (
                        reference_ok
                        and train_resolved == REFERENCE_2018_TRAIN_RESOLVED
                        and train_events == REFERENCE_2018_TRAIN_E
                    )
                if year == 2015:
                    for scenario, expected_row in JANUARY_2015_SCENARIO_REFERENCE.items():
                        if scenario == "denominator":
                            reference_ok = reference_ok and support["denominator"] == expected_row
                        else:
                            observed = support["scenarios"][scenario]
                            reference_ok = reference_ok and all(
                                observed[field] == expected_row[field]
                                for field in ("included", "omitted", "positive")
                            )
            update_ok = windows_ok and membership_ok and reference_ok
            train_domain = validate_specification_domains(
                train.keys,
                train.predictors,
                role="training",
                update_year=year,
                exposure=train.exposure,
                labels=train.labels,
            )
            cal_domain = validate_specification_domains(
                primary.keys,
                primary.predictors,
                role="primary_calibration",
                update_year=year,
                exposure=primary.exposure,
                labels=primary.labels,
            )
            sens_domain = validate_specification_domains(
                sensitivity.keys,
                sensitivity.predictors,
                role="calibration_sensitivity",
                update_year=year,
                exposure=sensitivity.exposure,
            )
            _merge_domain(domain, train_domain)
            _merge_domain(domain, cal_domain)
            _merge_domain(domain, sens_domain)
            raw_support = empty_training_support()
            accumulate_training_support(raw_support, train.keys, train.predictors, train.labels)
            frozen_support = freeze_training_support(raw_support, train_months=schedule.train_months)
            frozen_support["update_year"] = year
            training_support_rows.append(frozen_support)
            updates_payload.append(
                {
                    "update_year": year,
                    "T": schedule.T,
                    "train_window": [schedule.train_start, schedule.train_end],
                    "cal_window": [schedule.cal_start, schedule.cal_end],
                    "n_train_months": 60,
                    "n_cal_months": 12,
                    "training_resolved": train_resolved,
                    "training_events": train_events,
                    "training_unique_loans": len(train_ids),
                    "calibration": cal_counts,
                    "primary_equals_resolved_sensitivity": True,
                    "training_calibration_disjoint": train_ids.isdisjoint(cal_ids),
                    "full_maturity": membership_ok,
                    "windows_ok": windows_ok,
                    "reference_ok": reference_ok,
                    "scenario_support": support,
                    "ok": update_ok,
                }
            )
            _safe_record(checks, f"update_{year}_membership", True, update_ok, update_ok)

        for request in annual_scoring_requests():
            month = str(request["scoring_month"])
            if month > DEVELOPMENT_SCORING_END or month > DEVELOPMENT_ENTRY_MAX:
                raise PreflightError("scoring request is outside the development boundary")
            scored = access.monthly_scoring(month)
            if scored.scoring_month != month:
                raise PreflightError("scoring month mismatch")
            if any(key.decision_month != month for key in scored.keys):
                raise PreflightError("scoring batch contains a key outside the requested month")
            scoring_months_requested.append(month)
            scoring_occurrences += len(scored.keys)
            before = len(scoring_keys)
            scoring_keys.update(key.loan_identifier for key in scored.keys)
            if len(scoring_keys) != before + len(scored.keys):
                raise PreflightError("scoring keys are not unique across months")
            score_domain = validate_specification_domains(
                scored.keys,
                scored.predictors,
                role="monthly_scoring",
                update_year=int(request["update_year"]),
                exposure=scored.exposure,
            )
            _merge_domain(domain, score_domain)
    except (BenchmarkAccessError, PreflightError, ScheduleError, TemporalAccessError) as exc:
        return {
            "ok": False,
            "status": "BLOCKED",
            "cause": str(exc),
            "checks": checks,
            "calendar": calendar,
            "updates": updates_payload,
            "training_support": training_support_rows,
            "domain": _public_domain(domain),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "fitting_called": False,
            "prediction_called": False,
            "later_assessment_called": False,
        }

    scoring_ok = (
        len(scoring_months_requested) == N_UNIQUE_SCORING_MONTHS
        and scoring_months_requested == list(unique_scoring_months())
    )
    if require_real_references:
        scoring_ok = scoring_ok and len(scoring_keys) == REFERENCE_SCORING_ELIGIBLE
    _safe_record(
        checks,
        "unique_scoring_keys",
        REFERENCE_SCORING_ELIGIBLE if require_real_references else "unique development keys",
        len(scoring_keys),
        scoring_ok,
    )
    _safe_record(checks, "domain_validation", True, domain["ok"], domain["ok"] is True)
    vocabulary = recommend_term_vocabulary(training_support_rows)
    min_support = {
        "120": min(row["terms"]["120"]["count"] for row in training_support_rows) if training_support_rows else None,
        "300": min(row["terms"]["300"]["count"] for row in training_support_rows) if training_support_rows else None,
    }
    ok = all(item["passed"] for item in checks) and domain["ok"] and scoring_ok
    status = "READY FOR PILOT REVIEW" if ok else "BLOCKED"
    cause = None
    if not domain["ok"]:
        cause = "feature-domain violation on an assigned input path"
    elif not ok:
        cause = "one or more preflight checks failed"
    return {
        "ok": ok,
        "status": status,
        "cause": cause,
        "preflight_version": PREFLIGHT_VERSION,
        "contract_version": CONTRACT_VERSION,
        "checks": checks,
        "calendar": calendar,
        "updates": updates_payload,
        "scoring": {
            "n_unique_months": len(scoring_months_requested),
            "n_distinct_eligible_keys": len(scoring_keys),
            "n_window_occurrences": scoring_occurrences,
            "outcomes_consulted": False,
            "requested_once_per_month": True,
        },
        "domain": _public_domain(domain),
        "training_support": training_support_rows,
        "term_vocabulary": vocabulary,
        "minimum_term_support": min_support,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "fitting_called": False,
        "prediction_called": False,
        "later_assessment_called": False,
        "scoring_outcomes_consulted": False,
        "reserved_data_accessed": False,
        "archives_opened": False,
        "git_writes": False,
    }


def _public_domain(domain: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "ok": domain["ok"],
        "n_batches": domain["n_batches"],
        "n_occurrences": domain["n_occurrences"],
        "blocked_paths": domain["blocked_paths"],
        "violations": domain["violations"],
        "specifications": domain["specifications"],
    }


def open_bulk_session(root: Path, expected_run_id: str) -> tuple[TemporalAccess, BenchmarkAccess, dict[str, Any]]:
    run_id = require_development_run_id(expected_run_id)
    try:
        session = TemporalAccess(root, expected_run_id=run_id, include_outcomes=True)
        session.recheck()
    except TemporalAccessError as exc:
        raise PreflightError(str(exc)) from exc
    m14 = inspect_m14_identity(root, session.pinned_m0["run_id"])
    identity = {
        "run_id": session.pinned_m0["run_id"],
        "index_version": session.pinned_m0["index_version"],
        "m11_dataset_version": session.identity["m11_dataset_version"],
        "m12_dataset_version": session.identity["m12_dataset_version"],
        "access_version": session.access_version,
        "calendar_version": CALENDAR_VERSION,
        "reconciliation_version": m14["reconciliation_version"],
        "expected_run_id": run_id,
    }
    expected_identity = {
        "run_id": REQUIRED_DEVELOPMENT_RUN_ID,
        "index_version": REQUIRED_INDEX_VERSION,
        "m11_dataset_version": REQUIRED_M11_DATASET_VERSION,
        "m12_dataset_version": REQUIRED_M12_DATASET_VERSION,
        "access_version": ACCESS_VERSION,
        "calendar_version": CALENDAR_VERSION,
        "reconciliation_version": RECONCILIATION_VERSION,
    }
    for field, expected in expected_identity.items():
        if identity[field] != expected:
            raise PreflightError(f"{field} does not match the approved identity")
    access = BenchmarkAccess(session.reader)
    return session, access, identity


def run_m25_preflight(root: Path, expected_run_id: str | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        run_id = require_development_run_id(expected_run_id)
        session, access, identity = open_bulk_session(root, run_id)
    except PreflightError as exc:
        return {
            "ok": False,
            "status": "BLOCKED",
            "cause": str(exc),
            "fitting_called": False,
            "prediction_called": False,
            "later_assessment_called": False,
            "reserved_data_accessed": False,
            "git_writes": False,
        }
    payload = run_preflight_on_access(access, require_real_references=True)
    try:
        session.recheck()
        identity_end = inspect_m14_identity(root, session.pinned_m0["run_id"])
        if identity_end["reconciliation_version"] != identity["reconciliation_version"]:
            raise PreflightError("M1.4 reconciliation identity changed after pin")
        payload["identity_rechecked"] = True
    except (TemporalAccessError, PreflightError) as exc:
        payload["ok"] = False
        payload["status"] = "BLOCKED"
        payload["cause"] = str(exc)
        payload["identity_rechecked"] = False
    payload["identity"] = identity
    payload["integrity_policy"] = {
        "session": "TemporalAccess",
        "adapter": "BenchmarkAccess",
        "requests": "M1.3 public request objects on the validated reader",
        "per_request_recheck": False,
        "recheck_at_start_and_end": True,
        "request_level_calendar_and_visibility": True,
    }
    payload["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    payload["output_kind"] = "development_preflight"
    return payload


def persist_preflight(root: Path, payload: Mapping[str, Any]) -> Path:
    run_id = str((payload.get("identity") or {}).get("run_id") or "unpinned")
    out_dir = fresh_output_dir(root, run_id)
    write_json(out_dir / "preflight.json", dict(payload))
    support = {
        "training_support": payload.get("training_support"),
        "term_vocabulary": payload.get("term_vocabulary"),
        "minimum_term_support": payload.get("minimum_term_support"),
    }
    write_json(out_dir / "training_support.json", support)
    write_json(out_dir / "domain.json", dict(payload.get("domain") or {}))
    return out_dir
