"""Separate temporal access paths for training, calibration, scoring and assessment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from credit_risk.feasibility.m02_io import (
    M02IOError,
    iter_csv_gz,
    pin_accepted_run,
    recheck_pointer,
    resolve_expected_run_id,
)
from credit_risk.analytical_dataset.m13_calendar import (
    CalendarError,
    UpdateSchedule,
    assert_canonical_schedule,
    assert_launch_month_pair,
    authorized_update_schedule,
    availability_month,
    followup_end_month,
    is_mature_at,
    require_iso_month,
)
from credit_risk.analytical_dataset.m13_contract import (
    ACCESS_VERSION,
    ASSESSMENT_OUTCOME_FIELDS,
    BASELINE_PATH_MARKERS,
    CANDIDATE_TABLE_FIELDS,
    DEVELOPMENT_ENTRY_MAX,
    DEVELOPMENT_ENTRY_MIN,
    DEVELOPMENT_SCORING_END,
    EXPOSURE_FIELDS,
    FAMILIES,
    FEATURE_TABLE_FIELDS,
    FITTING_LABEL_FIELDS,
    FORBIDDEN_PREDICTOR_FIELDS,
    KEY_FIELDS,
    M11_REQUIRED_FILES,
    M12_REQUIRED_FILES,
    OUTER_ASSESSMENT_CUTOFF,
    OUTCOME_STATE_SET,
    OUTCOME_TABLE_FIELDS,
    PREDICTION_FIELDS,
    PREDICTOR_FIELDS,
    REQUIRED_INDEX_VERSION,
    REQUIRED_M11_DATASET_VERSION,
    REQUIRED_M12_DATASET_VERSION,
    REQUIRED_M12_INTERFACE_VERSION,
    SENSITIVITY_SIDE_FIELDS,
    STRATEGIES,
)
from credit_risk.core.inventory import sha256_file


class TemporalAccessError(Exception):
    """Safe temporal-access failure. Messages never include row contents."""


@dataclass(frozen=True)
class TrainingRequest:
    update_year: int
    schedule: UpdateSchedule | None = None
    cutoff: str | None = None


@dataclass(frozen=True)
class PrimaryCalibrationRequest:
    update_year: int
    schedule: UpdateSchedule | None = None
    cutoff: str | None = None


@dataclass(frozen=True)
class CalibrationSensitivityRequest:
    update_year: int
    schedule: UpdateSchedule | None = None
    cutoff: str | None = None


@dataclass(frozen=True)
class MonthlyScoringRequest:
    launch: int
    scoring_month: str


@dataclass(frozen=True)
class AssessmentRequest:
    launch: int
    scoring_month: str
    family: str
    strategies: tuple[str, ...]
    assessment_cutoff: str
    predictions: tuple[Mapping[str, Any], ...]
    comparison_scope: str = "declared_strategies"


@dataclass(frozen=True)
class KeyRow:
    loan_identifier: str
    decision_month: str


@dataclass(frozen=True)
class FittingBatch:
    operation: str
    update_year: int
    T: str
    window_start: str
    window_end: str
    keys: tuple[KeyRow, ...]
    predictors: tuple[dict[str, str], ...]
    labels: tuple[int, ...]
    exposure: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class SensitivityBatch:
    operation: str
    update_year: int
    T: str
    window_start: str
    window_end: str
    keys: tuple[KeyRow, ...]
    predictors: tuple[dict[str, str], ...]
    side: tuple[dict[str, Any], ...]
    exposure: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class ScoringBatch:
    operation: str
    launch: int
    scoring_month: str
    update_year: int
    keys: tuple[KeyRow, ...]
    predictors: tuple[dict[str, str], ...]
    exposure: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class AssessmentBatch:
    operation: str
    launch: int
    scoring_month: str
    family: str
    strategies: tuple[str, ...]
    assessment_cutoff: str
    keys: tuple[KeyRow, ...]
    predictions: tuple[dict[str, Any], ...]
    outcomes: tuple[dict[str, Any], ...]
    exposure: tuple[dict[str, str], ...]


@dataclass
class TemporalTables:
    candidates: list[dict[str, str]]
    features: list[dict[str, str]]
    outcomes: list[dict[str, str]] | None = None
    run_id: str = "synthetic"
    index_version: str = REQUIRED_INDEX_VERSION
    m11_dataset_version: str = REQUIRED_M11_DATASET_VERSION
    m12_dataset_version: str = REQUIRED_M12_DATASET_VERSION


def _blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def _key(row: Mapping[str, Any]) -> str:
    return str(row.get("loan_identifier") or "").strip()


def _month(row: Mapping[str, Any], field: str = "decision_month") -> str:
    return str(row.get(field) or "").strip()


def _unique_rows(rows: Sequence[Mapping[str, Any]], label: str) -> dict[str, dict[str, str]]:
    mapped: dict[str, dict[str, str]] = {}
    for row in rows:
        key = _key(row)
        if not key:
            raise TemporalAccessError(f"{label} contains a blank key")
        if key in mapped:
            raise TemporalAccessError(f"{label} contains duplicate keys")
        mapped[key] = {name: "" if value is None else str(value) for name, value in row.items()}
    return mapped


def _require_schema(row: Mapping[str, Any], fields: tuple[str, ...], label: str) -> None:
    missing = [name for name in fields if name not in row]
    if missing:
        raise TemporalAccessError(f"{label} is missing required fields")


def _parse_label(state: str, raw: Any) -> int | None:
    token = "" if raw is None else str(raw).strip()
    if state == "E":
        if token != "1":
            raise TemporalAccessError("outcome state and label contradict")
        return 1
    if state == "N":
        if token != "0":
            raise TemporalAccessError("outcome state and label contradict")
        return 0
    if state == "U":
        if token != "":
            raise TemporalAccessError("outcome state and label contradict")
        return None
    raise TemporalAccessError("outcome state is invalid")


def verify_outcome_row(row: Mapping[str, Any], *, candidate_month: str) -> dict[str, Any]:
    _require_schema(row, ("loan_identifier", "decision_month", "horizon_end_month", "availability_month", "outcome_state", "binary_label"), "outcome")
    key = _key(row)
    month = _month(row)
    if month != candidate_month:
        raise TemporalAccessError("outcome decision month does not match the candidate")
    try:
        require_iso_month(month, "decision month")
        stored_horizon = require_iso_month(str(row.get("horizon_end_month") or ""), "horizon end").iso()
        stored_availability = require_iso_month(str(row.get("availability_month") or ""), "availability").iso()
    except CalendarError as exc:
        raise TemporalAccessError(str(exc)) from exc
    if stored_horizon != followup_end_month(month):
        raise TemporalAccessError("stored horizon contradicts the decision month")
    if stored_availability != availability_month(month):
        raise TemporalAccessError("stored availability contradicts the decision month")
    state = str(row.get("outcome_state") or "")
    if state not in OUTCOME_STATE_SET:
        raise TemporalAccessError("outcome state is invalid")
    label = _parse_label(state, row.get("binary_label"))
    collision = str(row.get("unresolved_collision") or "").strip().lower()
    if collision not in {"", "true", "false"}:
        raise TemporalAccessError("unresolved collision flag is invalid")
    return {
        "loan_identifier": key,
        "decision_month": month,
        "horizon_end_month": stored_horizon,
        "availability_month": stored_availability,
        "outcome_state": state,
        "binary_label": label,
        "unresolved_collision": collision == "true",
    }


def _predictor_row(feature: Mapping[str, str]) -> dict[str, str]:
    extra = [name for name in feature if name not in FEATURE_TABLE_FIELDS]
    if extra:
        raise TemporalAccessError("feature row contains unexpected fields")
    missing = [name for name in PREDICTOR_FIELDS if name not in feature]
    if missing:
        raise TemporalAccessError("feature row is missing approved predictors")
    leaked = [name for name in feature if name in FORBIDDEN_PREDICTOR_FIELDS and name in PREDICTOR_FIELDS]
    if leaked:
        raise TemporalAccessError("predictor matrix contains forbidden fields")
    predictors = {name: str(feature.get(name) or "") for name in PREDICTOR_FIELDS}
    if tuple(predictors) != PREDICTOR_FIELDS:
        raise TemporalAccessError("predictor field order mismatch")
    return predictors


def _exposure_row(candidate: Mapping[str, str]) -> dict[str, str]:
    return {name: str(candidate.get(name) or "") for name in EXPOSURE_FIELDS}


def _sorted_keys(keys: Sequence[str], months: Mapping[str, str]) -> list[str]:
    return sorted(keys, key=lambda key: (months[key], key))


class TemporalReader:
    """In-memory reader. Independently recomputes calendar bounds for every request."""

    def __init__(self, tables: TemporalTables, *, development: bool = True) -> None:
        self.development = development
        self.tables = tables
        self.candidates = _unique_rows(tables.candidates, "candidates")
        self.features = _unique_rows(tables.features, "features")
        if set(self.candidates) != set(self.features):
            raise TemporalAccessError("candidate and feature keys do not match")
        for key, candidate in self.candidates.items():
            _require_schema(candidate, CANDIDATE_TABLE_FIELDS, "candidate")
            feature = self.features[key]
            _require_schema(feature, FEATURE_TABLE_FIELDS, "feature")
            if _month(candidate) != _month(feature):
                raise TemporalAccessError("candidate and feature decision months do not match")
            month = _month(candidate)
            try:
                require_iso_month(month, "decision month")
            except CalendarError as exc:
                raise TemporalAccessError(str(exc)) from exc
            if development and (month < DEVELOPMENT_ENTRY_MIN or month > DEVELOPMENT_ENTRY_MAX):
                raise TemporalAccessError("candidate decision month is outside the development boundary")
            if candidate.get("dataset_version") not in {"", REQUIRED_M11_DATASET_VERSION}:
                raise TemporalAccessError("candidate dataset version mismatch")
            if feature.get("dataset_version") not in {"", REQUIRED_M11_DATASET_VERSION}:
                raise TemporalAccessError("feature dataset version mismatch")
            _predictor_row(feature)
        self.outcomes: dict[str, dict[str, str]] | None = None
        self._verified_outcomes: dict[str, dict[str, Any]] | None = None
        if tables.outcomes is not None:
            self._load_outcomes(tables.outcomes)

    def _load_outcomes(self, rows: Sequence[Mapping[str, Any]]) -> None:
        mapped = _unique_rows(rows, "outcomes")
        if set(mapped) != set(self.candidates):
            missing = set(self.candidates) - set(mapped)
            extra = set(mapped) - set(self.candidates)
            if missing:
                raise TemporalAccessError("outcome table is missing a candidate key")
            if extra:
                raise TemporalAccessError("outcome table contains a key absent from candidates")
        verified: dict[str, dict[str, Any]] = {}
        for key, row in mapped.items():
            _require_schema(row, OUTCOME_TABLE_FIELDS, "outcome")
            verified[key] = verify_outcome_row(row, candidate_month=_month(self.candidates[key]))
        self.outcomes = mapped
        self._verified_outcomes = verified

    def require_outcomes(self) -> dict[str, dict[str, Any]]:
        if self._verified_outcomes is None:
            raise TemporalAccessError("label-bearing request requires the outcome table")
        return self._verified_outcomes

    def _canonical_update(self, update_year: int, schedule: UpdateSchedule | None, cutoff: str | None) -> UpdateSchedule:
        try:
            canonical = authorized_update_schedule(update_year)
        except CalendarError as exc:
            raise TemporalAccessError(str(exc)) from exc
        if schedule is not None:
            try:
                assert_canonical_schedule(schedule, update_year)
            except CalendarError as exc:
                raise TemporalAccessError(str(exc)) from exc
        if cutoff is not None and cutoff != canonical.T:
            raise TemporalAccessError("caller-supplied cutoff cannot expand or replace the update cutoff")
        return canonical

    def _window_keys(self, start: str, end: str) -> list[str]:
        months = {row_key: _month(row) for row_key, row in self.candidates.items()}
        selected = [key for key, month in months.items() if start <= month <= end]
        return _sorted_keys(selected, months)

    def _assert_mature_window(self, months: Sequence[str], cutoff: str) -> None:
        for month in months:
            if not is_mature_at(month, cutoff):
                raise TemporalAccessError("fitting window contains an immature cohort")

    def _fitting_batch(
        self,
        *,
        operation: str,
        schedule: UpdateSchedule,
        start: str,
        end: str,
        months: Sequence[str],
    ) -> FittingBatch:
        outcomes = self.require_outcomes()
        self._assert_mature_window(months, schedule.T)
        keys: list[KeyRow] = []
        predictors: list[dict[str, str]] = []
        labels: list[int] = []
        exposure: list[dict[str, str]] = []
        for key in self._window_keys(start, end):
            candidate = self.candidates[key]
            month = _month(candidate)
            verified = outcomes[key]
            if verified["availability_month"] > schedule.T:
                continue
            if not is_mature_at(month, schedule.T):
                raise TemporalAccessError("immature cohort reached a fitting path")
            if verified["outcome_state"] == "U":
                continue
            label = verified["binary_label"]
            if label not in {0, 1}:
                raise TemporalAccessError("resolved fitting row is missing a binary label")
            keys.append(KeyRow(key, month))
            predictors.append(_predictor_row(self.features[key]))
            labels.append(int(label))
            exposure.append(_exposure_row(candidate))
        if not (len(keys) == len(predictors) == len(labels) == len(exposure)):
            raise TemporalAccessError("fitting keys, predictors and labels are not aligned")
        return FittingBatch(
            operation=operation,
            update_year=schedule.update_year,
            T=schedule.T,
            window_start=start,
            window_end=end,
            keys=tuple(keys),
            predictors=tuple(predictors),
            labels=tuple(labels),
            exposure=tuple(exposure),
        )

    def training(self, request: TrainingRequest) -> FittingBatch:
        schedule = self._canonical_update(request.update_year, request.schedule, request.cutoff)
        batch = self._fitting_batch(
            operation="training",
            schedule=schedule,
            start=schedule.train_start,
            end=schedule.train_end,
            months=schedule.train_months,
        )
        cal_keys = {
            key.loan_identifier
            for key in self._calibration_keys(schedule)
        }
        if {key.loan_identifier for key in batch.keys} & cal_keys:
            raise TemporalAccessError("training and calibration keys overlap")
        return batch

    def _calibration_keys(self, schedule: UpdateSchedule) -> list[KeyRow]:
        months = {key: _month(row) for key, row in self.candidates.items()}
        selected = [
            key
            for key, month in months.items()
            if schedule.cal_start <= month <= schedule.cal_end
        ]
        return [KeyRow(key, months[key]) for key in _sorted_keys(selected, months)]

    def primary_calibration(self, request: PrimaryCalibrationRequest) -> FittingBatch:
        schedule = self._canonical_update(request.update_year, request.schedule, request.cutoff)
        train_ids = {
            key.loan_identifier
            for key in self.training(TrainingRequest(update_year=request.update_year)).keys
        }
        batch = self._fitting_batch(
            operation="primary_calibration",
            schedule=schedule,
            start=schedule.cal_start,
            end=schedule.cal_end,
            months=schedule.cal_months,
        )
        if {key.loan_identifier for key in batch.keys} & train_ids:
            raise TemporalAccessError("training and calibration keys overlap")
        return batch

    def calibration_sensitivity(self, request: CalibrationSensitivityRequest) -> SensitivityBatch:
        schedule = self._canonical_update(request.update_year, request.schedule, request.cutoff)
        outcomes = self.require_outcomes()
        self._assert_mature_window(schedule.cal_months, schedule.T)
        train_months = set(schedule.train_months)
        keys: list[KeyRow] = []
        predictors: list[dict[str, str]] = []
        side: list[dict[str, Any]] = []
        exposure: list[dict[str, str]] = []
        for key in self._window_keys(schedule.cal_start, schedule.cal_end):
            candidate = self.candidates[key]
            month = _month(candidate)
            if month in train_months:
                raise TemporalAccessError("sensitivity access returned a training cohort")
            if month < schedule.cal_start or month > schedule.cal_end:
                raise TemporalAccessError("sensitivity access returned a month outside calibration")
            verified = outcomes[key]
            if not is_mature_at(month, schedule.T):
                raise TemporalAccessError("sensitivity access returned an immature cohort")
            keys.append(KeyRow(key, month))
            predictors.append(_predictor_row(self.features[key]))
            side.append(
                {
                    "loan_identifier": key,
                    "decision_month": month,
                    "outcome_state": verified["outcome_state"],
                    "binary_label": verified["binary_label"],
                    "unresolved_collision": verified["unresolved_collision"],
                }
            )
            exposure.append(_exposure_row(candidate))
        if tuple(side[0].keys()) != SENSITIVITY_SIDE_FIELDS if side else False:
            raise TemporalAccessError("sensitivity side-information schema mismatch")
        for row in predictors:
            if any(name in row for name in ("outcome_state", "binary_label", "unresolved_collision")):
                raise TemporalAccessError("sensitivity fields leaked into predictors")
        return SensitivityBatch(
            operation="calibration_sensitivity",
            update_year=schedule.update_year,
            T=schedule.T,
            window_start=schedule.cal_start,
            window_end=schedule.cal_end,
            keys=tuple(keys),
            predictors=tuple(predictors),
            side=tuple(side),
            exposure=tuple(exposure),
        )

    def monthly_scoring(self, request: MonthlyScoringRequest) -> ScoringBatch:
        try:
            pair = assert_launch_month_pair(request.launch, request.scoring_month)
        except CalendarError as exc:
            raise TemporalAccessError(str(exc)) from exc
        month = pair["scoring_month"]
        months = {key: _month(row) for key, row in self.candidates.items()}
        selected = [key for key, value in months.items() if value == month]
        keys: list[KeyRow] = []
        predictors: list[dict[str, str]] = []
        exposure: list[dict[str, str]] = []
        for key in _sorted_keys(selected, months):
            candidate = self.candidates[key]
            feature = self.features[key]
            predictor = _predictor_row(feature)
            leaked = [name for name in list(predictor) + list(candidate) if name in {
                "outcome_state",
                "binary_label",
                "unresolved_collision",
                "availability_month",
                "early_payoff",
                "exit_month",
            }]
            if leaked:
                raise TemporalAccessError("scoring output contains outcome or resolution fields")
            keys.append(KeyRow(key, month))
            predictors.append(predictor)
            exposure.append(_exposure_row(candidate))
        return ScoringBatch(
            operation="monthly_scoring",
            launch=request.launch,
            scoring_month=month,
            update_year=int(pair["update_year"]),
            keys=tuple(keys),
            predictors=tuple(predictors),
            exposure=tuple(exposure),
        )

    def later_assessment(self, request: AssessmentRequest) -> AssessmentBatch:
        try:
            pair = assert_launch_month_pair(request.launch, request.scoring_month)
            cutoff = require_iso_month(request.assessment_cutoff, "assessment cutoff").iso()
        except CalendarError as exc:
            raise TemporalAccessError(str(exc)) from exc
        if request.family not in FAMILIES:
            raise TemporalAccessError("family is not declared")
        if not request.strategies:
            raise TemporalAccessError("assessment requires at least one strategy")
        if len(set(request.strategies)) != len(request.strategies):
            raise TemporalAccessError("assessment strategies contain duplicates")
        for strategy in request.strategies:
            if strategy not in STRATEGIES:
                raise TemporalAccessError("strategy is not declared")
        if request.comparison_scope not in {"declared_strategies", "paired"}:
            raise TemporalAccessError("comparison scope is not declared")
        if cutoff > OUTER_ASSESSMENT_CUTOFF:
            raise TemporalAccessError("assessment cutoff exceeds the outer development cutoff")
        month = pair["scoring_month"]
        if not is_mature_at(month, cutoff):
            raise TemporalAccessError("requested assessment cohort is immature at the cutoff")
        scoring = self.monthly_scoring(
            MonthlyScoringRequest(launch=request.launch, scoring_month=month)
        )
        expected = {(key.loan_identifier, key.decision_month) for key in scoring.keys}
        grouped: dict[str, set[tuple[str, str]]] = {strategy: set() for strategy in request.strategies}
        seen_rows: set[tuple[str, str, str]] = set()
        normalized: list[dict[str, Any]] = []
        for raw in request.predictions:
            missing = [name for name in PREDICTION_FIELDS if name not in raw]
            if missing:
                raise TemporalAccessError("prediction row is missing required fields")
            key = str(raw.get("loan_identifier") or "").strip()
            decision = str(raw.get("decision_month") or "").strip()
            try:
                launch = int(raw.get("launch"))
            except (TypeError, ValueError) as exc:
                raise TemporalAccessError("prediction launch is invalid") from exc
            scoring_month = str(raw.get("scoring_month") or "").strip()
            family = str(raw.get("family") or "")
            strategy = str(raw.get("strategy") or "")
            if launch != request.launch or scoring_month != month or family != request.family:
                raise TemporalAccessError("prediction scope does not match the assessment request")
            if strategy not in grouped:
                raise TemporalAccessError("prediction strategy is outside the declared comparison scope")
            if decision != month:
                raise TemporalAccessError("prediction decision month does not match the scoring month")
            row_id = (key, decision, strategy)
            if row_id in seen_rows:
                raise TemporalAccessError("duplicate prediction key")
            seen_rows.add(row_id)
            pair_key = (key, decision)
            if pair_key not in expected:
                raise TemporalAccessError("prediction contains an extra key")
            grouped[strategy].add(pair_key)
            normalized.append(
                {
                    "loan_identifier": key,
                    "decision_month": decision,
                    "launch": launch,
                    "scoring_month": scoring_month,
                    "family": family,
                    "strategy": strategy,
                    "predicted_probability": raw.get("predicted_probability"),
                }
            )
        for strategy, observed in grouped.items():
            if observed != expected:
                raise TemporalAccessError("prediction coverage is incomplete for a declared strategy")
        outcomes = self.require_outcomes()
        outcome_rows: list[dict[str, Any]] = []
        for key_row, exposure in zip(scoring.keys, scoring.exposure, strict=True):
            verified = outcomes.get(key_row.loan_identifier)
            if verified is None:
                raise TemporalAccessError("assessment is missing an outcome record")
            if not is_mature_at(key_row.decision_month, cutoff):
                raise TemporalAccessError("assessment attached an immature cohort")
            outcome_rows.append(
                {
                    "loan_identifier": key_row.loan_identifier,
                    "decision_month": key_row.decision_month,
                    "outcome_state": verified["outcome_state"],
                    "binary_label": verified["binary_label"],
                    "availability_month": verified["availability_month"],
                    "horizon_end_month": verified["horizon_end_month"],
                }
            )
        if tuple(outcome_rows[0].keys()) != ASSESSMENT_OUTCOME_FIELDS if outcome_rows else False:
            raise TemporalAccessError("assessment outcome schema mismatch")
        if [row["entry_upb"] for row in scoring.exposure] != [row["entry_upb"] for row in scoring.exposure]:
            raise TemporalAccessError("assessment balances changed")
        return AssessmentBatch(
            operation="later_assessment",
            launch=request.launch,
            scoring_month=month,
            family=request.family,
            strategies=request.strategies,
            assessment_cutoff=cutoff,
            keys=scoring.keys,
            predictions=tuple(normalized),
            outcomes=tuple(outcome_rows),
            exposure=scoring.exposure,
        )


def _path_is_baseline(path: Path) -> bool:
    text = str(path)
    return any(marker in text for marker in BASELINE_PATH_MARKERS)


def _load_json(path: Path, label: str) -> dict[str, Any]:
    import json

    if not path.exists():
        raise TemporalAccessError(f"{label} is missing")
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise TemporalAccessError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise TemporalAccessError(f"{label} must be a JSON object")
    return payload


def inspect_m1_identity(root: Path, run_id: str) -> dict[str, Any]:
    interim = root / "data" / "interim" / "m1" / run_id
    if _path_is_baseline(interim):
        raise TemporalAccessError("refusing baseline M1 copies")
    for name in M11_REQUIRED_FILES + M12_REQUIRED_FILES:
        if not (interim / name).exists():
            raise TemporalAccessError(f"required M1 file is missing: {name}")
    m11 = _load_json(interim / "run_manifest.json", "M1.1 run manifest")
    m12 = _load_json(interim / "outcomes_manifest.json", "M1.2 outcome manifest")
    artifact_m11 = root / "artifacts" / "m1_1" / run_id / "run_manifest.json"
    artifact_m12 = root / "artifacts" / "m1_2" / run_id / "run_manifest.json"
    if artifact_m11.exists() and _path_is_baseline(artifact_m11):
        raise TemporalAccessError("refusing baseline M1.1 artifacts")
    candidate_sha = sha256_file(interim / "candidates.csv.gz")
    feature_sha = sha256_file(interim / "features.csv.gz")
    outcome_sha = sha256_file(interim / "outcomes.csv.gz")
    recorded_candidates = ((m12.get("files") or {}).get("m11_candidates_sha256"))
    recorded_features = ((m12.get("files") or {}).get("m11_features_sha256"))
    if recorded_candidates and recorded_candidates != candidate_sha:
        raise TemporalAccessError("M1.1 candidate identity does not match the M1.2 manifest")
    if recorded_features and recorded_features != feature_sha:
        raise TemporalAccessError("M1.1 feature identity does not match the M1.2 manifest")
    return {
        "interim_path": str(interim.relative_to(root)),
        "m11_dataset_version": m11.get("dataset_version"),
        "m12_dataset_version": m12.get("dataset_version"),
        "m12_interface_version": m12.get("interface_version"),
        "m12_m11_dataset_version": m12.get("m11_dataset_version"),
        "m11_run_id": m11.get("run_id"),
        "m12_run_id": m12.get("run_id"),
        "m11_index_version": m11.get("index_version"),
        "m12_index_version": m12.get("index_version"),
        "candidate_sha256": candidate_sha,
        "feature_sha256": feature_sha,
        "outcome_sha256": outcome_sha,
        "artifact_m11_present": artifact_m11.exists(),
        "artifact_m12_present": artifact_m12.exists(),
    }


def load_tables_from_disk(root: Path, run_id: str, *, include_outcomes: bool = True) -> TemporalTables:
    interim = root / "data" / "interim" / "m1" / run_id
    candidates = list(iter_csv_gz(interim / "candidates.csv.gz", CANDIDATE_TABLE_FIELDS))
    features = list(iter_csv_gz(interim / "features.csv.gz", FEATURE_TABLE_FIELDS))
    outcomes = None
    if include_outcomes:
        outcomes = list(iter_csv_gz(interim / "outcomes.csv.gz", OUTCOME_TABLE_FIELDS))
    identity = inspect_m1_identity(root, run_id)
    return TemporalTables(
        candidates=candidates,
        features=features,
        outcomes=outcomes,
        run_id=run_id,
        index_version=str(identity["m11_index_version"] or REQUIRED_INDEX_VERSION),
        m11_dataset_version=str(identity["m11_dataset_version"] or ""),
        m12_dataset_version=str(identity["m12_dataset_version"] or ""),
    )


class TemporalAccess:
    """Pinned development reader over accepted M1 artifacts."""

    def __init__(
        self,
        root: Path,
        *,
        expected_run_id: str | None = None,
        include_outcomes: bool = True,
    ) -> None:
        self.root = root
        try:
            expected = resolve_expected_run_id(expected_run_id)
            self.pinned_m0 = pin_accepted_run(root, expected)
        except M02IOError as exc:
            raise TemporalAccessError(str(exc)) from exc
        self.identity = inspect_m1_identity(root, self.pinned_m0["run_id"])
        self._assert_identity()
        self.include_outcomes = include_outcomes
        tables = load_tables_from_disk(
            root, self.pinned_m0["run_id"], include_outcomes=include_outcomes
        )
        if tables.m11_dataset_version != REQUIRED_M11_DATASET_VERSION:
            raise TemporalAccessError("M1.1 dataset version mismatch")
        if include_outcomes and tables.m12_dataset_version != REQUIRED_M12_DATASET_VERSION:
            raise TemporalAccessError("M1.2 dataset version mismatch")
        mixed = {
            row.get("run_id")
            for row in tables.candidates + tables.features + (tables.outcomes or [])
        }
        if mixed != {self.pinned_m0["run_id"]}:
            raise TemporalAccessError("mixed run identifiers in M1 tables")
        versions = {row.get("index_version") for row in tables.candidates + tables.features}
        if tables.outcomes is not None:
            versions |= {row.get("index_version") for row in tables.outcomes}
            interfaces = {row.get("interface_version") for row in tables.outcomes}
            datasets = {row.get("dataset_version") for row in tables.outcomes}
            if interfaces != {REQUIRED_M12_INTERFACE_VERSION}:
                raise TemporalAccessError("outcome interface version mismatch")
            if datasets != {REQUIRED_M12_DATASET_VERSION}:
                raise TemporalAccessError("outcome dataset version mismatch")
        if versions != {REQUIRED_INDEX_VERSION}:
            raise TemporalAccessError("index version mismatch in M1 tables")
        self.reader = TemporalReader(tables, development=True)
        self.access_version = ACCESS_VERSION

    def _assert_identity(self) -> None:
        identity = self.identity
        run_id = self.pinned_m0["run_id"]
        if identity["m11_run_id"] != run_id or identity["m12_run_id"] != run_id:
            raise TemporalAccessError("M1 manifests do not match the pinned run")
        if identity["m11_dataset_version"] != REQUIRED_M11_DATASET_VERSION:
            raise TemporalAccessError("M1.1 dataset version mismatch")
        if identity["m12_dataset_version"] != REQUIRED_M12_DATASET_VERSION:
            raise TemporalAccessError("M1.2 dataset version mismatch")
        if identity["m12_m11_dataset_version"] != REQUIRED_M11_DATASET_VERSION:
            raise TemporalAccessError("M1.2 manifest does not pin the accepted M1.1 dataset")
        if identity["m11_index_version"] != REQUIRED_INDEX_VERSION:
            raise TemporalAccessError("M1.1 index version mismatch")
        if identity["m12_index_version"] != REQUIRED_INDEX_VERSION:
            raise TemporalAccessError("M1.2 index version mismatch")
        if identity["m12_interface_version"] != REQUIRED_M12_INTERFACE_VERSION:
            raise TemporalAccessError("M1.2 interface version mismatch")

    def recheck(self) -> None:
        try:
            recheck_pointer(self.root, self.pinned_m0)
        except M02IOError as exc:
            raise TemporalAccessError(str(exc)) from exc
        current = inspect_m1_identity(self.root, self.pinned_m0["run_id"])
        for field in ("candidate_sha256", "feature_sha256", "outcome_sha256"):
            if current[field] != self.identity[field]:
                raise TemporalAccessError("M1 artifact identity changed after pin")
        self._assert_identity()

    def training(self, request: TrainingRequest) -> FittingBatch:
        batch = self.reader.training(request)
        self.recheck()
        return batch

    def primary_calibration(self, request: PrimaryCalibrationRequest) -> FittingBatch:
        batch = self.reader.primary_calibration(request)
        self.recheck()
        return batch

    def calibration_sensitivity(self, request: CalibrationSensitivityRequest) -> SensitivityBatch:
        batch = self.reader.calibration_sensitivity(request)
        self.recheck()
        return batch

    def monthly_scoring(self, request: MonthlyScoringRequest) -> ScoringBatch:
        batch = self.reader.monthly_scoring(request)
        self.recheck()
        return batch

    def later_assessment(self, request: AssessmentRequest) -> AssessmentBatch:
        batch = self.reader.later_assessment(request)
        self.recheck()
        return batch
