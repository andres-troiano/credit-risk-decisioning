"""Pinned M3.4 sessions. Synthetic fixtures never fall through to live roots."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from credit_risk.core.inventory import sha256_file
from credit_risk.feasibility.m02_io import iter_csv_gz, write_csv_gz, write_json
from credit_risk.analytical_dataset.m13_access import (
    AssessmentRequest,
    MonthlyScoringRequest,
    PrimaryCalibrationRequest,
    TemporalAccess,
    TemporalAccessError,
    TemporalReader,
    TemporalTables,
    TrainingRequest,
)
from credit_risk.analytical_dataset.m13_contract import (
    ACCESS_VERSION,
    CALENDAR_VERSION,
    CANDIDATE_TABLE_FIELDS,
    DEVELOPMENT_ENTRY_MAX,
    DEVELOPMENT_ENTRY_MIN,
    FEATURE_TABLE_FIELDS,
    OUTCOME_TABLE_FIELDS,
)
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.temporal_robustness.m34_contract import (
    REQUIRED_INDEX_VERSION,
    REQUIRED_M11_DATASET_VERSION,
    REQUIRED_M12_DATASET_VERSION,
    REQUIRED_M12_INTERFACE_VERSION,
    SOURCE_LIVE,
    SOURCE_SYNTHETIC,
    SYNTHETIC_FIXTURE_DIRNAME,
)


class AccessError(Exception):
    """Safe M3.4 access failure. Messages never include row contents."""


class RecheckingReader(TemporalReader):
    """M1.3 reader that rechecks pinned identity at each request boundary."""

    def __init__(self, tables: TemporalTables, session: "PinnedSession") -> None:
        super().__init__(tables, development=True)
        self._session = session

    def training(self, request: TrainingRequest):
        self._session.recheck()
        return super().training(request)

    def primary_calibration(self, request: PrimaryCalibrationRequest):
        self._session.recheck()
        return super().primary_calibration(request)

    def monthly_scoring(self, request: MonthlyScoringRequest):
        self._session.recheck()
        return super().monthly_scoring(request)

    def later_assessment(self, request: AssessmentRequest):
        self._session.recheck()
        return super().later_assessment(request)


def _require_explicit_root(root: Path) -> Path:
    if root is None:
        raise AccessError("caller-supplied root is required")
    resolved = Path(root).resolve()
    if not resolved.exists():
        raise AccessError("caller-supplied root is missing")
    return resolved


def _require_run_id(expected_run_id: str | None) -> str:
    token = str(expected_run_id or "").strip()
    if not token:
        raise AccessError("independent expected run identity is required")
    return token


def _file_digest(path: Path, label: str) -> str:
    if not path.is_file():
        raise AccessError(f"{label} is missing")
    return sha256_file(path)


def write_synthetic_fixture(fixture_dir: Path, tables: TemporalTables) -> dict[str, Any]:
    """Persist invented M1 tables. Does not read or write live artifacts."""
    fixture_dir.mkdir(parents=True, exist_ok=True)
    write_csv_gz(fixture_dir / "candidates.csv.gz", CANDIDATE_TABLE_FIELDS, tables.candidates)
    write_csv_gz(fixture_dir / "features.csv.gz", FEATURE_TABLE_FIELDS, tables.features)
    if tables.outcomes is None:
        raise AccessError("synthetic fixture requires outcome rows")
    write_csv_gz(fixture_dir / "outcomes.csv.gz", OUTCOME_TABLE_FIELDS, tables.outcomes)
    identity = {
        "run_id": tables.run_id,
        "index_version": tables.index_version,
        "m11_dataset_version": tables.m11_dataset_version,
        "m12_dataset_version": tables.m12_dataset_version,
        "m12_interface_version": REQUIRED_M12_INTERFACE_VERSION,
        "candidate_sha256": sha256_file(fixture_dir / "candidates.csv.gz"),
        "feature_sha256": sha256_file(fixture_dir / "features.csv.gz"),
        "outcome_sha256": sha256_file(fixture_dir / "outcomes.csv.gz"),
        "source_kind": SOURCE_SYNTHETIC,
        "development_entry_min": DEVELOPMENT_ENTRY_MIN,
        "development_entry_max": DEVELOPMENT_ENTRY_MAX,
    }
    identity["identity_digest"] = digest_payload(
        {key: value for key, value in identity.items() if key != "identity_digest"}
    )
    write_json(fixture_dir / "identity.json", identity)
    return identity


def load_synthetic_tables(fixture_dir: Path, *, include_outcomes: bool) -> TemporalTables:
    candidates = list(iter_csv_gz(fixture_dir / "candidates.csv.gz", CANDIDATE_TABLE_FIELDS))
    features = list(iter_csv_gz(fixture_dir / "features.csv.gz", FEATURE_TABLE_FIELDS))
    outcomes = None
    if include_outcomes:
        outcomes = list(iter_csv_gz(fixture_dir / "outcomes.csv.gz", OUTCOME_TABLE_FIELDS))
    if not candidates:
        raise AccessError("synthetic candidate table is empty")
    run_ids = {row.get("run_id") for row in candidates}
    if len(run_ids) != 1:
        raise AccessError("synthetic tables contain mixed run identifiers")
    return TemporalTables(
        candidates=candidates,
        features=features,
        outcomes=outcomes,
        run_id=str(next(iter(run_ids))),
        index_version=str(candidates[0].get("index_version") or REQUIRED_INDEX_VERSION),
        m11_dataset_version=str(candidates[0].get("dataset_version") or ""),
        m12_dataset_version=""
        if outcomes is None
        else str(outcomes[0].get("dataset_version") or ""),
    )


@dataclass
class PinnedSession:
    root: Path
    source_kind: str
    expected_run_id: str
    include_outcomes: bool
    identity: dict[str, Any]
    reader: TemporalReader
    live_access: TemporalAccess | None = None

    def recheck(self) -> None:
        if self.source_kind == SOURCE_SYNTHETIC:
            current = inspect_synthetic_identity(self.root, include_outcomes=self.include_outcomes)
            for field in ("run_id", "candidate_sha256", "feature_sha256", "identity_digest"):
                if current.get(field) != self.identity.get(field):
                    raise AccessError("synthetic input identity changed after pin")
            if self.include_outcomes and current.get("outcome_sha256") != self.identity.get("outcome_sha256"):
                raise AccessError("synthetic outcome identity changed after pin")
            return
        if self.live_access is None:
            raise AccessError("live session is missing the approved reader")
        try:
            self.live_access.recheck()
        except TemporalAccessError as exc:
            raise AccessError(str(exc)) from exc


def inspect_synthetic_identity(root: Path, *, include_outcomes: bool) -> dict[str, Any]:
    fixture_dir = root / SYNTHETIC_FIXTURE_DIRNAME
    identity_path = fixture_dir / "identity.json"
    if not identity_path.is_file():
        raise AccessError("synthetic identity record is missing")
    try:
        recorded = json.loads(identity_path.read_text())
    except json.JSONDecodeError as exc:
        raise AccessError("synthetic identity record is not valid JSON") from exc
    if not isinstance(recorded, dict):
        raise AccessError("synthetic identity record must be a JSON object")
    observed = {
        "run_id": recorded.get("run_id"),
        "index_version": recorded.get("index_version"),
        "m11_dataset_version": recorded.get("m11_dataset_version"),
        "m12_dataset_version": recorded.get("m12_dataset_version"),
        "m12_interface_version": recorded.get("m12_interface_version"),
        "candidate_sha256": _file_digest(fixture_dir / "candidates.csv.gz", "synthetic candidates"),
        "feature_sha256": _file_digest(fixture_dir / "features.csv.gz", "synthetic features"),
        "source_kind": SOURCE_SYNTHETIC,
        "development_entry_min": DEVELOPMENT_ENTRY_MIN,
        "development_entry_max": DEVELOPMENT_ENTRY_MAX,
    }
    if include_outcomes:
        observed["outcome_sha256"] = _file_digest(fixture_dir / "outcomes.csv.gz", "synthetic outcomes")
    elif recorded.get("outcome_sha256"):
        observed["outcome_sha256"] = recorded.get("outcome_sha256")
    digest_body = {key: value for key, value in recorded.items() if key != "identity_digest"}
    if recorded.get("identity_digest") != digest_payload(digest_body):
        raise AccessError("synthetic identity digest does not match the recorded body")
    for field in ("candidate_sha256", "feature_sha256"):
        if recorded.get(field) != observed[field]:
            raise AccessError("synthetic table bytes do not match the identity record")
    if include_outcomes and recorded.get("outcome_sha256") != observed.get("outcome_sha256"):
        raise AccessError("synthetic outcome bytes do not match the identity record")
    observed["identity_digest"] = recorded["identity_digest"]
    return observed


def _assert_versions(identity: Mapping[str, Any], *, include_outcomes: bool) -> None:
    if identity.get("index_version") != REQUIRED_INDEX_VERSION:
        raise AccessError("index version mismatch")
    if identity.get("m11_dataset_version") != REQUIRED_M11_DATASET_VERSION:
        raise AccessError("M1.1 dataset version mismatch")
    if include_outcomes:
        if identity.get("m12_dataset_version") != REQUIRED_M12_DATASET_VERSION:
            raise AccessError("M1.2 dataset version mismatch")
        if identity.get("m12_interface_version") != REQUIRED_M12_INTERFACE_VERSION:
            raise AccessError("M1.2 interface version mismatch")


def open_pinned_session(
    root: Path,
    *,
    expected_run_id: str,
    source_kind: str,
    include_outcomes: bool,
    allow_live: bool = False,
) -> PinnedSession:
    resolved = _require_explicit_root(root)
    run_id = _require_run_id(expected_run_id)
    kind = str(source_kind or "").strip()
    if kind not in {SOURCE_SYNTHETIC, SOURCE_LIVE}:
        raise AccessError("source kind must be declared explicitly")
    if kind == SOURCE_LIVE:
        if not allow_live:
            raise AccessError("live source is not authorized in this execution")
        try:
            access = TemporalAccess(resolved, expected_run_id=run_id, include_outcomes=include_outcomes)
        except TemporalAccessError as exc:
            raise AccessError(str(exc)) from exc
        identity = {
            "run_id": access.pinned_m0["run_id"],
            "index_version": access.identity.get("m11_index_version"),
            "m11_dataset_version": access.identity.get("m11_dataset_version"),
            "m12_dataset_version": access.identity.get("m12_dataset_version"),
            "m12_interface_version": access.identity.get("m12_interface_version"),
            "candidate_sha256": access.identity.get("candidate_sha256"),
            "feature_sha256": access.identity.get("feature_sha256"),
            "outcome_sha256": access.identity.get("outcome_sha256"),
            "source_kind": SOURCE_LIVE,
            "access_version": ACCESS_VERSION,
            "calendar_version": CALENDAR_VERSION,
            "development_entry_min": DEVELOPMENT_ENTRY_MIN,
            "development_entry_max": DEVELOPMENT_ENTRY_MAX,
        }
        identity["identity_digest"] = digest_payload(
            {key: value for key, value in identity.items() if key != "identity_digest"}
        )
        if identity["run_id"] != run_id:
            raise AccessError("live run identity does not match the independent pin")
        _assert_versions(identity, include_outcomes=True)
        session = PinnedSession(
            root=resolved,
            source_kind=SOURCE_LIVE,
            expected_run_id=run_id,
            include_outcomes=include_outcomes,
            identity=identity,
            reader=access.reader,
            live_access=access,
        )
        session.reader = RecheckingReader(access.reader.tables, session)
        session.recheck()
        return session

    fixture_dir = resolved / SYNTHETIC_FIXTURE_DIRNAME
    if not fixture_dir.is_dir():
        raise AccessError("synthetic fixture is missing; live inputs are not used as a fallback")
    identity = inspect_synthetic_identity(resolved, include_outcomes=include_outcomes)
    if identity.get("run_id") != run_id:
        raise AccessError("synthetic run identity does not match the independent pin")
    _assert_versions(identity, include_outcomes=include_outcomes)
    tables = load_synthetic_tables(fixture_dir, include_outcomes=include_outcomes)
    if tables.run_id != run_id:
        raise AccessError("synthetic table run identity does not match the independent pin")
    session = PinnedSession(
        root=resolved,
        source_kind=SOURCE_SYNTHETIC,
        expected_run_id=run_id,
        include_outcomes=include_outcomes,
        identity=identity,
        reader=TemporalReader(tables, development=True),
    )
    session.reader = RecheckingReader(tables, session)
    session.recheck()
    return session
