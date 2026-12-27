"""Synthetic M2.6 prediction-seal tests. No private files or real tables."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import pytest

from credit_risk.core.inventory import sha256_file
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.predictive_benchmark.m26_seal import (
    HISTORICAL_SEAL_FILENAME,
    PREDICTION_FIELDS,
    RAW_SIDE_FIELDS,
    SEAL_FILENAME,
    SealError,
    SealIntegrityError,
    authorize_assessment_join,
    synthetic_schedule,
    verify_seal_for_assessment,
    write_prediction_seal,
)

ROOT = Path(__file__).resolve().parents[1]
RUN = "synthetic-m26-seal"
MANIFEST_DIGEST = "a" * 64
MONTHS = ("2018-01", "2018-02")
KEYS = {
    "2018-01": (("S1", "2018-01"), ("S2", "2018-01"), ("S3", "2018-01")),
    "2018-02": (("S4", "2018-02"), ("S5", "2018-02")),
}
CANDIDATES = (
    {"alias": "SYN-A", "candidate_id": "cand-a", "family": "logistic", "specification": "linear"},
    {"alias": "SYN-B", "candidate_id": "cand-b", "family": "logistic", "specification": "spline"},
    {"alias": "SYN-C", "candidate_id": "cand-c", "family": "scorecard", "specification": "scorecard"},
)
# Independent expected values for this miniature schedule.
N_KEYS_UPDATE = 5
EXPECTED_RAW = 15
EXPECTED_INTERCEPT = 10
EXPECTED_PRIMARY = 10
EXPECTED_LOGICAL = 35


def _write_csv_gz(path: Path, fields: tuple[str, ...], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def _rows(
    *,
    month: str,
    variant: str,
    candidate_id: str,
    base_ref: str,
    mapping_ref: str,
    probability: str = "0.2",
) -> list[dict[str, str]]:
    rows = []
    for loan, decision_month in KEYS[month]:
        row = {
            "loan_identifier": loan,
            "decision_month": decision_month,
            "raw_margin": "-1.5",
            "predicted_probability": probability,
            "mapping_variant": variant,
            "calibration_scenario": "resolved_only",
            "candidate_id": candidate_id,
            "base_ref": base_ref,
            "mapping_ref": mapping_ref,
        }
        if variant == "raw":
            row["safeguard_version"] = "m2.4-probability-safeguard-v1"
        rows.append(row)
    return rows


def _membership() -> dict:
    by_month = {month: [list(pair) for pair in KEYS[month]] for month in MONTHS}
    return {
        "n_eligible": 5,
        "n_unique_scoring_months": 2,
        "by_month": by_month,
        "by_update": {"2018": [list(pair) for month in MONTHS for pair in KEYS[month]]},
        "source_launches": {month: 2016 for month in MONTHS},
    }


def _schedule():
    return synthetic_schedule(
        run_id=RUN,
        manifest_digest=MANIFEST_DIGEST,
        candidates=CANDIDATES,
        updates=(2018,),
        months_by_update={2018: MONTHS},
    )


def _write_unit(
    out_dir: Path,
    *,
    alias: str,
    candidate_id: str,
    family: str,
    specification: str,
    primary_success: bool,
    intercept_success: bool,
    reason: str | None = None,
) -> None:
    unit_dir = out_dir / "units" / alias / "2018"
    unit_dir.mkdir(parents=True, exist_ok=True)
    base_ref = f"base-{alias}"
    intercept_ref = f"map-i-{alias}"
    primary_ref = f"map-p-{alias}"
    files: dict[str, str] = {}

    def persist(relative: str, writer) -> None:
        path = unit_dir / relative
        writer(path)
        files[relative] = sha256_file(path)

    persist("fitted.pkl", lambda path: path.write_bytes(b"synthetic-fitted"))
    persist(
        "fitted.json",
        lambda path: path.write_text(
            json.dumps(
                {
                    "alias": alias,
                    "family": family,
                    "specification": specification,
                    "candidate_id": candidate_id,
                    "update_year": 2018,
                    "base_token": base_ref,
                    "preprocessing_token": f"prep-{alias}",
                    "fit_token": f"fit-{alias}",
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        ),
    )
    persist("diagnostics.json", lambda path: path.write_text("{}\n"))
    persist("calibration_margins.csv.gz", lambda path: _write_csv_gz(
        path,
        ("loan_identifier", "decision_month", "raw_margin"),
        [{"loan_identifier": "C1", "decision_month": "2015-01", "raw_margin": "-1.0"}],
    ))
    mappings = {
        "intercept_only": {
            "mapping_variant": "intercept_only",
            "calibration_scenario": "resolved_only",
            "success": intercept_success,
            "reason": None if intercept_success else "nonconvergence",
            "mapping_ref": intercept_ref if intercept_success else None,
        },
        "primary_logistic": {
            "mapping_variant": "primary_logistic",
            "calibration_scenario": "resolved_only",
            "success": primary_success,
            "reason": None if primary_success else (reason or "nonconvergence"),
            "mapping_ref": primary_ref if primary_success else None,
        },
    }
    persist("mappings.json", lambda path: path.write_text(json.dumps(mappings, indent=2, sort_keys=True) + "\n"))
    month_rows = []
    for month in MONTHS:
        persist(
            f"predictions/{month}/raw.csv.gz",
            lambda path, month=month: _write_csv_gz(
                path,
                RAW_SIDE_FIELDS,
                _rows(month=month, variant="raw", candidate_id=candidate_id, base_ref=base_ref, mapping_ref=""),
            ),
        )
        if intercept_success:
            persist(
                f"predictions/{month}/intercept_only.csv.gz",
                lambda path, month=month: _write_csv_gz(
                    path,
                    PREDICTION_FIELDS,
                    _rows(
                        month=month,
                        variant="intercept_only",
                        candidate_id=candidate_id,
                        base_ref=base_ref,
                        mapping_ref=intercept_ref,
                    ),
                ),
            )
        if primary_success:
            persist(
                f"predictions/{month}/primary_logistic.csv.gz",
                lambda path, month=month: _write_csv_gz(
                    path,
                    PREDICTION_FIELDS,
                    _rows(
                        month=month,
                        variant="primary_logistic",
                        candidate_id=candidate_id,
                        base_ref=base_ref,
                        mapping_ref=primary_ref,
                    ),
                ),
            )
        month_rows.append(
            {
                "month": month,
                "n_keys": len(KEYS[month]),
                "source_launch": 2016,
                "variants": {
                    "raw": True,
                    "intercept_only": intercept_success,
                    "primary_logistic": primary_success,
                },
            }
        )
    payload = {
        "alias": alias,
        "candidate_id": candidate_id,
        "family": family,
        "specification": specification,
        "update_year": 2018,
        "base_success": True,
        "primary_success": primary_success,
        "intercept_success": intercept_success,
        "status": "complete" if primary_success else "statistical_failure",
        "failure_stage": None if primary_success else "mapping",
        "reason": None if primary_success else (reason or "nonconvergence"),
        "scoring_months": list(MONTHS),
        "n_logical_predictions": N_KEYS_UPDATE * (1 + int(intercept_success) + int(primary_success)),
        "preprocessing_token": f"prep-{alias}",
        "base_token": base_ref,
        "fit_token": f"fit-{alias}",
        "months": month_rows,
        "files": files,
    }
    if not intercept_success:
        payload["diagnostic_failure"] = "nonconvergence"
    (unit_dir / "unit.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _refresh_unit_file_hash(unit_dir: Path, relative: str) -> None:
    unit_path = unit_dir / "unit.json"
    unit = json.loads(unit_path.read_text())
    unit["files"][relative] = sha256_file(unit_dir / relative)
    unit_path.write_text(json.dumps(unit, indent=2, sort_keys=True) + "\n")


@pytest.fixture
def staged_run(tmp_path: Path) -> dict:
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    membership = _membership()
    (out_dir / "membership_private.json").write_text(json.dumps(membership, indent=2, sort_keys=True) + "\n")
    _write_unit(
        out_dir,
        alias="SYN-A",
        candidate_id="cand-a",
        family="logistic",
        specification="linear",
        primary_success=True,
        intercept_success=True,
    )
    _write_unit(
        out_dir,
        alias="SYN-B",
        candidate_id="cand-b",
        family="logistic",
        specification="spline",
        primary_success=False,
        intercept_success=True,
    )
    _write_unit(
        out_dir,
        alias="SYN-C",
        candidate_id="cand-c",
        family="scorecard",
        specification="scorecard",
        primary_success=True,
        intercept_success=False,
    )
    return {"out_dir": out_dir, "membership": membership, "schedule": _schedule()}


def _seal(staged: dict) -> dict:
    return write_prediction_seal(
        out_dir=staged["out_dir"],
        schedule=staged["schedule"],
        membership=staged["membership"],
        source_root=ROOT,
        expected_manifest_digest=MANIFEST_DIGEST,
    )


def _verify(staged: dict, digest: str, *, resume: bool = False):
    return verify_seal_for_assessment(
        out_dir=staged["out_dir"],
        schedule=staged["schedule"],
        membership=staged["membership"],
        source_root=ROOT,
        expected_manifest_digest=MANIFEST_DIGEST,
        expected_seal_digest=digest,
        resume=resume,
    )


def test_seal_counts_cover_failed_primary_and_failed_diagnostic(staged_run: dict) -> None:
    seal = _seal(staged_run)
    assert seal["counts"]["persisted_by_variant"]["raw"] == EXPECTED_RAW
    assert seal["counts"]["persisted_by_variant"]["intercept_only"] == EXPECTED_INTERCEPT
    assert seal["counts"]["persisted_by_variant"]["primary_logistic"] == EXPECTED_PRIMARY
    assert seal["counts"]["n_logical_predictions"] == EXPECTED_LOGICAL
    assert seal["counts"]["absent_by_variant"]["primary_logistic"] == N_KEYS_UPDATE
    assert seal["counts"]["absent_by_variant"]["intercept_only"] == N_KEYS_UPDATE
    by_alias = {unit["alias"]: unit for unit in seal["units"]}
    assert by_alias["SYN-A"]["coverage"]["primary_logistic"]["persisted"] == N_KEYS_UPDATE
    assert by_alias["SYN-B"]["coverage"]["raw"]["persisted"] == N_KEYS_UPDATE
    assert by_alias["SYN-B"]["coverage"]["intercept_only"]["persisted"] == N_KEYS_UPDATE
    assert by_alias["SYN-B"]["coverage"]["primary_logistic"]["absence_reason"] == "primary_mapping_failure"
    assert by_alias["SYN-B"]["complete_primary"] is False
    assert by_alias["SYN-C"]["coverage"]["primary_logistic"]["available"] is True
    assert by_alias["SYN-C"]["coverage"]["intercept_only"]["absence_reason"] == "diagnostic_mapping_failure"
    eligibility = {row["alias"]: row for row in seal["candidate_eligibility"]}
    assert eligibility["SYN-A"]["complete_primary"] is True
    assert eligibility["SYN-B"]["complete_primary"] is False
    assert eligibility["SYN-B"]["diagnostic_intercept_available"] is True
    assert eligibility["SYN-C"]["complete_primary"] is True
    assert eligibility["SYN-C"]["diagnostic_intercept_available"] is False
    assert not (staged_run["out_dir"] / HISTORICAL_SEAL_FILENAME).exists()
    assert (staged_run["out_dir"] / SEAL_FILENAME).is_file()


def test_assessment_gate_accepts_independent_expected_digest(staged_run: dict) -> None:
    seal = _seal(staged_run)
    verified = _verify(staged_run, seal["digest"])
    path = verified.prediction_path(staged_run["out_dir"], "SYN-B", 2018, "2018-01", "raw")
    assert path.is_file()
    joined = {"called": False}

    def join(inventory):
        joined["called"] = True
        return inventory.digest

    assert authorize_assessment_join(verified, join) == seal["digest"]
    assert joined["called"] is True


def test_altered_prediction_bytes_with_unchanged_counts_fail_closed(staged_run: dict) -> None:
    seal = _seal(staged_run)
    path = staged_run["out_dir"] / "units" / "SYN-B" / "2018" / "predictions" / "2018-01" / "raw.csv.gz"
    _write_csv_gz(
        path,
        RAW_SIDE_FIELDS,
        _rows(
            month="2018-01",
            variant="raw",
            candidate_id="cand-b",
            base_ref="base-SYN-B",
            mapping_ref="",
            probability="0.3",
        ),
    )
    joined = {"called": False}

    def join(_inventory):
        joined["called"] = True

    with pytest.raises(SealIntegrityError, match="digest"):
        authorize_assessment_join(_verify(staged_run, seal["digest"]), join)
    assert joined["called"] is False


def test_changed_file_plus_updated_unit_hash_fails_against_staging_digest(staged_run: dict) -> None:
    seal = _seal(staged_run)
    unit_dir = staged_run["out_dir"] / "units" / "SYN-A" / "2018"
    path = unit_dir / "predictions" / "2018-02" / "primary_logistic.csv.gz"
    _write_csv_gz(
        path,
        PREDICTION_FIELDS,
        _rows(
            month="2018-02",
            variant="primary_logistic",
            candidate_id="cand-a",
            base_ref="base-SYN-A",
            mapping_ref="map-p-SYN-A",
            probability="0.4",
        ),
    )
    _refresh_unit_file_hash(unit_dir, "predictions/2018-02/primary_logistic.csv.gz")
    with pytest.raises(SealIntegrityError, match="expected staging digest"):
        _verify(staged_run, seal["digest"])


def test_changed_membership_fails_closed(staged_run: dict) -> None:
    seal = _seal(staged_run)
    membership = json.loads(json.dumps(staged_run["membership"]))
    membership["by_month"]["2018-01"] = membership["by_month"]["2018-01"][:-1]
    membership["n_eligible"] = 4
    with pytest.raises(SealIntegrityError):
        verify_seal_for_assessment(
            out_dir=staged_run["out_dir"],
            schedule=staged_run["schedule"],
            membership=membership,
            source_root=ROOT,
            expected_manifest_digest=MANIFEST_DIGEST,
            expected_seal_digest=seal["digest"],
        )


def test_modified_failure_scope_fails_closed(staged_run: dict) -> None:
    seal = _seal(staged_run)
    unit_path = staged_run["out_dir"] / "units" / "SYN-B" / "2018" / "unit.json"
    unit = json.loads(unit_path.read_text())
    unit["primary_success"] = True
    unit["status"] = "complete"
    unit_path.write_text(json.dumps(unit, indent=2, sort_keys=True) + "\n")
    with pytest.raises(SealIntegrityError):
        _verify(staged_run, seal["digest"])


def test_altered_seal_body_with_recomputed_sidecar_is_rejected(staged_run: dict) -> None:
    seal = _seal(staged_run)
    seal_path = staged_run["out_dir"] / SEAL_FILENAME
    payload = json.loads(seal_path.read_text())
    payload["counts"]["n_logical_predictions"] = 999
    payload["digest"] = digest_payload({key: value for key, value in payload.items() if key != "digest"})
    seal_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    (staged_run["out_dir"] / "predictions_seal_v1.sha256").write_text(payload["digest"] + "\n")
    with pytest.raises(SealIntegrityError, match="expected staging digest"):
        _verify(staged_run, seal["digest"])


def test_unlisted_prediction_file_is_rejected(staged_run: dict) -> None:
    extra = staged_run["out_dir"] / "units" / "SYN-A" / "2018" / "predictions" / "2018-01" / "extra.csv.gz"
    extra.write_bytes(b"unexpected")
    with pytest.raises(SealIntegrityError, match="unexpected or unlisted"):
        _seal(staged_run)


def test_scope_mismatch_is_rejected(staged_run: dict) -> None:
    unit_dir = staged_run["out_dir"] / "units" / "SYN-A" / "2018"
    path = unit_dir / "predictions" / "2018-01" / "raw.csv.gz"
    rows = _rows(
        month="2018-01",
        variant="raw",
        candidate_id="cand-b",
        base_ref="base-SYN-A",
        mapping_ref="",
    )
    _write_csv_gz(path, RAW_SIDE_FIELDS, rows)
    _refresh_unit_file_hash(unit_dir, "predictions/2018-01/raw.csv.gz")
    with pytest.raises(SealIntegrityError, match="candidate"):
        _seal(staged_run)


def test_incomplete_staging_cannot_seal(tmp_path: Path) -> None:
    out_dir = tmp_path / "partial"
    out_dir.mkdir()
    membership = _membership()
    (out_dir / "membership_private.json").write_text(json.dumps(membership) + "\n")
    _write_unit(
        out_dir,
        alias="SYN-A",
        candidate_id="cand-a",
        family="logistic",
        specification="linear",
        primary_success=True,
        intercept_success=True,
    )
    with pytest.raises(SealIntegrityError, match="missing"):
        write_prediction_seal(
            out_dir=out_dir,
            schedule=_schedule(),
            membership=membership,
            source_root=ROOT,
            expected_manifest_digest=MANIFEST_DIGEST,
        )


def test_valid_resume_requires_independent_digest(staged_run: dict) -> None:
    seal = _seal(staged_run)
    verified = _verify(staged_run, seal["digest"], resume=True)
    assert verified.digest == seal["digest"]
    with pytest.raises(SealIntegrityError, match="expected seal digest"):
        _verify(staged_run, "not-a-digest", resume=True)
    with pytest.raises(SealError, match="already exists"):
        _seal(staged_run)


def test_historical_boolean_seal_does_not_authorize_assessment(staged_run: dict) -> None:
    (staged_run["out_dir"] / HISTORICAL_SEAL_FILENAME).write_text(
        json.dumps({"sealed": True, "assessment_authorized": False}) + "\n"
    )
    joined = {"called": False}

    def join(_inventory):
        joined["called"] = True

    with pytest.raises(SealIntegrityError, match="versioned prediction seal"):
        authorize_assessment_join(_verify(staged_run, "b" * 64), join)
    assert joined["called"] is False


def test_deserialization_rehashes_listed_artifact(staged_run: dict) -> None:
    seal = _seal(staged_run)
    verified = _verify(staged_run, seal["digest"])
    path = verified.require_artifact_before_deserialization(
        staged_run["out_dir"], "SYN-A", 2018, "fitted.pkl"
    )
    assert path.is_file()
    path.write_bytes(b"tampered-after-gate")
    with pytest.raises(SealIntegrityError, match="changed after seal verification"):
        verified.require_artifact_before_deserialization(
            staged_run["out_dir"], "SYN-A", 2018, "fitted.pkl"
        )


def test_bad_artifact_path_is_rejected(staged_run: dict) -> None:
    unit_path = staged_run["out_dir"] / "units" / "SYN-A" / "2018" / "unit.json"
    unit = json.loads(unit_path.read_text())
    unit["files"]["../escape.json"] = "c" * 64
    unit_path.write_text(json.dumps(unit, indent=2, sort_keys=True) + "\n")
    with pytest.raises(SealIntegrityError, match="safe relative path"):
        _seal(staged_run)


def test_unexpected_unit_is_rejected(staged_run: dict) -> None:
    extra = staged_run["out_dir"] / "units" / "SYN-Z" / "2018"
    extra.mkdir(parents=True)
    (extra / "unit.json").write_text("{}\n")
    with pytest.raises(SealIntegrityError, match="unexpected"):
        _seal(staged_run)


def test_cross_scope_prediction_substitution_is_rejected(staged_run: dict) -> None:
    source = staged_run["out_dir"] / "units" / "SYN-A" / "2018" / "predictions" / "2018-01" / "raw.csv.gz"
    dest_dir = staged_run["out_dir"] / "units" / "SYN-B" / "2018"
    dest = dest_dir / "predictions" / "2018-01" / "raw.csv.gz"
    dest.write_bytes(source.read_bytes())
    _refresh_unit_file_hash(dest_dir, "predictions/2018-01/raw.csv.gz")
    with pytest.raises(SealIntegrityError, match="candidate|base"):
        _seal(staged_run)


def test_incomplete_coverage_declared_complete_is_rejected(staged_run: dict) -> None:
    unit_dir = staged_run["out_dir"] / "units" / "SYN-C" / "2018"
    unit_path = unit_dir / "unit.json"
    unit = json.loads(unit_path.read_text())
    missing = "predictions/2018-02/primary_logistic.csv.gz"
    (unit_dir / missing).unlink()
    unit["files"].pop(missing)
    unit["status"] = "complete"
    unit["primary_success"] = True
    unit_path.write_text(json.dumps(unit, indent=2, sort_keys=True) + "\n")
    with pytest.raises(SealIntegrityError):
        _seal(staged_run)


def test_changed_source_launch_membership_fails_closed(staged_run: dict) -> None:
    seal = _seal(staged_run)
    membership = json.loads(json.dumps(staged_run["membership"]))
    membership["source_launches"]["2018-01"] = 2010
    with pytest.raises(SealIntegrityError):
        verify_seal_for_assessment(
            out_dir=staged_run["out_dir"],
            schedule=staged_run["schedule"],
            membership=membership,
            source_root=ROOT,
            expected_manifest_digest=MANIFEST_DIGEST,
            expected_seal_digest=seal["digest"],
        )
