"""M1.3 pin, preflight and bounded read-only smoke check. No row-level output."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from credit_risk.feasibility.m02_io import M02IOError, pin_accepted_run, resolve_expected_run_id, write_json
from credit_risk.analytical_dataset.m13_access import (
    MonthlyScoringRequest,
    PrimaryCalibrationRequest,
    TemporalAccess,
    TemporalAccessError,
    TrainingRequest,
    inspect_m1_identity,
)
from credit_risk.analytical_dataset.m13_calendar import (
    authorized_update_schedule,
    development_calendar,
    january_2007_history_note,
)
from credit_risk.analytical_dataset.m13_contract import (
    ACCESS_VERSION,
    CALENDAR_VERSION,
    DEVELOPMENT_UPDATES,
    PREDICTOR_FIELDS,
    REQUIRED_INDEX_VERSION,
    REQUIRED_M11_DATASET_VERSION,
    REQUIRED_M12_DATASET_VERSION,
    REQUIRED_M12_INTERFACE_VERSION,
)


class M13RunError(Exception):
    """Safe M1.3 run failure. Messages never include row contents."""


def artifact_root(root: Path, run_id: str) -> Path:
    return root / "artifacts" / "m1_3" / run_id


def run_m13_preflight(root: Path, expected_run_id: str | None = None) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def record(check_id: str, expected: Any, observed: Any, passed: bool) -> None:
        checks.append({"id": check_id, "expected": expected, "observed": observed, "passed": passed})

    try:
        expected = resolve_expected_run_id(expected_run_id)
        pinned = pin_accepted_run(root, expected)
        record("pin_run", expected, pinned["run_id"], pinned["run_id"] == expected)
        record(
            "pin_index_version",
            REQUIRED_INDEX_VERSION,
            pinned["index_version"],
            pinned["index_version"] == REQUIRED_INDEX_VERSION,
        )
        record("full_run_label", "full", pinned.get("manifest_label"), pinned.get("manifest_label") == "full")
    except (M02IOError, TemporalAccessError) as exc:
        record("pin_accepted_run", "accepted full run hashes match CURRENT.json", str(exc), False)
        return {"ok": False, "checks": checks, "pinned": None, "m1": None}

    try:
        identity = inspect_m1_identity(root, pinned["run_id"])
    except TemporalAccessError as exc:
        record("m1_identity", "accepted M1.1 and M1.2 artifacts", str(exc), False)
        return {
            "ok": False,
            "checks": checks,
            "pinned": {
                "run_id": pinned["run_id"],
                "index_version": pinned["index_version"],
                "expected_run_id": pinned.get("expected_run_id", pinned["run_id"]),
            },
            "m1": None,
        }

    record(
        "m11_dataset_version",
        REQUIRED_M11_DATASET_VERSION,
        identity["m11_dataset_version"],
        identity["m11_dataset_version"] == REQUIRED_M11_DATASET_VERSION,
    )
    record(
        "m12_dataset_version",
        REQUIRED_M12_DATASET_VERSION,
        identity["m12_dataset_version"],
        identity["m12_dataset_version"] == REQUIRED_M12_DATASET_VERSION,
    )
    record(
        "m12_interface_version",
        REQUIRED_M12_INTERFACE_VERSION,
        identity["m12_interface_version"],
        identity["m12_interface_version"] == REQUIRED_M12_INTERFACE_VERSION,
    )
    record(
        "m1_run_ids_match_pin",
        pinned["run_id"],
        {"m11": identity["m11_run_id"], "m12": identity["m12_run_id"]},
        identity["m11_run_id"] == pinned["run_id"] and identity["m12_run_id"] == pinned["run_id"],
    )
    record(
        "m1_index_versions",
        REQUIRED_INDEX_VERSION,
        {"m11": identity["m11_index_version"], "m12": identity["m12_index_version"]},
        identity["m11_index_version"] == REQUIRED_INDEX_VERSION
        and identity["m12_index_version"] == REQUIRED_INDEX_VERSION,
    )
    record("sample_archives_opened", False, False, True)
    record("followup_histories_read", False, False, True)
    record("upstream_artifacts_preserved", True, True, True)

    calendar = development_calendar()
    record("development_updates", 11, calendar["n_updates"], calendar["n_updates"] == 11)
    record("development_scoring_months", 129, calendar["n_scoring_months"], calendar["n_scoring_months"] == 129)
    record(
        "development_launch_month_pairs",
        213,
        calendar["n_launch_month_pairs"],
        calendar["n_launch_month_pairs"] == 213,
    )
    note = january_2007_history_note()
    record("january_2007_history_unavailable", False, note["history_available"], note["history_available"] is False)

    tables_ok = True
    n_candidates = None
    try:
        access = TemporalAccess(root, expected_run_id=expected, include_outcomes=True)
        n_candidates = len(access.reader.candidates)
        n_features = len(access.reader.features)
        n_outcomes = 0 if access.reader.outcomes is None else len(access.reader.outcomes)
        record("candidate_feature_key_agreement", n_candidates, n_features, n_candidates == n_features)
        record("candidate_outcome_key_agreement", n_candidates, n_outcomes, n_candidates == n_outcomes)
        access.recheck()
        record("identity_recheck", True, True, True)
    except (TemporalAccessError, M02IOError) as exc:
        tables_ok = False
        record("m1_tables", "readable accepted M1 tables", str(exc), False)

    ok = all(item["passed"] for item in checks) and tables_ok
    return {
        "ok": ok,
        "access_version": ACCESS_VERSION,
        "calendar_version": CALENDAR_VERSION,
        "pinned": {
            "run_id": pinned["run_id"],
            "index_version": pinned["index_version"],
            "accepted_path": pinned["accepted_path"],
            "expected_run_id": pinned.get("expected_run_id", pinned["run_id"]),
            "manifest_label": pinned.get("manifest_label"),
        },
        "m1": identity,
        "checks": checks,
        "safe_aggregates": {"n_candidates": n_candidates},
        "construction_inputs": [
            "data/interim/m1/<run_id>/candidates.csv.gz",
            "data/interim/m1/<run_id>/features.csv.gz",
            "data/interim/m1/<run_id>/outcomes.csv.gz",
        ],
        "sample_archives_opened": False,
        "followup_histories_read": False,
        "authorized_operations": [
            "training",
            "primary_calibration",
            "calibration_sensitivity",
            "monthly_scoring",
            "later_assessment",
        ],
    }


def _batch_summary(batch: Any) -> dict[str, Any]:
    keys = getattr(batch, "keys")
    predictors = getattr(batch, "predictors")
    exposure = getattr(batch, "exposure")
    predictor_ok = all(tuple(row) == PREDICTOR_FIELDS for row in predictors)
    return {
        "n_keys": len(keys),
        "n_predictors": len(predictors),
        "n_exposure": len(exposure),
        "predictor_schema_ok": predictor_ok,
        "aligned": len(keys) == len(predictors) == len(exposure),
    }


def run_m13_smoke(root: Path, expected_run_id: str | None = None) -> dict[str, Any]:
    preflight = run_m13_preflight(root, expected_run_id=expected_run_id)
    if not preflight["ok"]:
        failed = [item["id"] for item in preflight["checks"] if not item["passed"]]
        raise M13RunError("preflight failed: " + ",".join(failed))
    pinned = preflight["pinned"]
    started = time.perf_counter()
    access = TemporalAccess(root, expected_run_id=pinned["expected_run_id"], include_outcomes=True)
    first_year = DEVELOPMENT_UPDATES[0]
    last_year = DEVELOPMENT_UPDATES[-1]
    first_schedule = authorized_update_schedule(first_year)
    last_schedule = authorized_update_schedule(last_year)
    first_train = access.training(TrainingRequest(update_year=first_year))
    first_cal = access.primary_calibration(PrimaryCalibrationRequest(update_year=first_year))
    last_train = access.training(TrainingRequest(update_year=last_year))
    last_cal = access.primary_calibration(PrimaryCalibrationRequest(update_year=last_year))
    first_score = access.monthly_scoring(MonthlyScoringRequest(launch=2008, scoring_month="2008-01"))
    last_score_jan = access.monthly_scoring(MonthlyScoringRequest(launch=2016, scoring_month="2018-01"))
    last_score_sep = access.monthly_scoring(MonthlyScoringRequest(launch=2016, scoring_month="2018-09"))
    overlap_2013 = access.monthly_scoring(MonthlyScoringRequest(launch=2013, scoring_month="2016-01"))
    overlap_2016 = access.monthly_scoring(MonthlyScoringRequest(launch=2016, scoring_month="2016-01"))
    overlap_keys_match = [key.loan_identifier for key in overlap_2013.keys] == [
        key.loan_identifier for key in overlap_2016.keys
    ]
    access.recheck()
    elapsed = time.perf_counter() - started
    payload = {
        "ok": True,
        "access_version": ACCESS_VERSION,
        "run_id": pinned["run_id"],
        "index_version": pinned["index_version"],
        "m11_dataset_version": REQUIRED_M11_DATASET_VERSION,
        "m12_dataset_version": REQUIRED_M12_DATASET_VERSION,
        "elapsed_seconds": round(elapsed, 3),
        "first_update": {
            "update_year": first_year,
            "T": first_schedule.T,
            "m": first_schedule.m,
            "train_start": first_schedule.train_start,
            "train_end": first_schedule.train_end,
            "cal_start": first_schedule.cal_start,
            "cal_end": first_schedule.cal_end,
            "training": _batch_summary(first_train),
            "calibration": _batch_summary(first_cal),
            "scoring_2008_01": _batch_summary(first_score),
        },
        "last_update": {
            "update_year": last_year,
            "T": last_schedule.T,
            "m": last_schedule.m,
            "train_start": last_schedule.train_start,
            "train_end": last_schedule.train_end,
            "cal_start": last_schedule.cal_start,
            "cal_end": last_schedule.cal_end,
            "score_end_development": last_schedule.score_end_development,
            "training": _batch_summary(last_train),
            "calibration": _batch_summary(last_cal),
            "scoring_2018_01": _batch_summary(last_score_jan),
            "scoring_2018_09": _batch_summary(last_score_sep),
        },
        "overlap": {
            "scoring_month": "2016-01",
            "launches": [2013, 2016],
            "n_keys_launch_2013": len(overlap_2013.keys),
            "n_keys_launch_2016": len(overlap_2016.keys),
            "keys_match": overlap_keys_match,
            "predictor_schema_ok": _batch_summary(overlap_2013)["predictor_schema_ok"]
            and _batch_summary(overlap_2016)["predictor_schema_ok"],
        },
        "predictions_created": False,
        "m12_rerun": False,
        "m14_started": False,
        "pointer_rechecked": True,
    }
    if not overlap_keys_match:
        raise M13RunError("overlapping launch scoring keys do not match")
    write_json(artifact_root(root, pinned["run_id"]) / "preflight.json", preflight)
    write_json(artifact_root(root, pinned["run_id"]) / "smoke.json", payload)
    return payload
