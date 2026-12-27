"""Bind fit and scoring evidence to the authoritative synthetic M1.3 reader."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from credit_risk.analytical_dataset.m13_access import FittingBatch, KeyRow, ScoringBatch, TemporalReader
from credit_risk.analytical_dataset.m13_calendar import authorized_update_schedule
from credit_risk.predictive_benchmark.m21_estimator import validate_estimator_matrix
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.predictive_benchmark.m25_preflight import validate_specification_domains
from credit_risk.temporal_robustness.m31_access import assert_fitting_disjoint


class EvidenceError(Exception):
    """Safe evidence or authorization failure. Messages never include row contents."""


@dataclass(frozen=True)
class FrozenFittingInputs:
    keys: tuple[KeyRow, ...]
    predictors: tuple[dict[str, str], ...]
    labels: tuple[int, ...]
    exposure: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class FitEvidence:
    run_id: str
    operation: str
    update_year: int
    cutoff: str
    window_start: str
    window_end: str
    membership_digest: str
    features_digest: str
    labels_digest: str
    alignment_digest: str
    n_rows: int
    n_events: int
    n_negatives: int

    def digest(self) -> str:
        return digest_payload(
            {
                "run_id": self.run_id,
                "operation": self.operation,
                "update_year": self.update_year,
                "cutoff": self.cutoff,
                "window_start": self.window_start,
                "window_end": self.window_end,
                "membership_digest": self.membership_digest,
                "features_digest": self.features_digest,
                "labels_digest": self.labels_digest,
                "alignment_digest": self.alignment_digest,
                "n_rows": self.n_rows,
            }
        )


@dataclass(frozen=True)
class PoolIdentity:
    launch: int
    scoring_month: str
    update_year: int
    digest: str
    n_keys: int


def reader_run_id(reader: TemporalReader) -> str:
    return str(reader.tables.run_id)


def freeze_fitting_inputs(batch: FittingBatch) -> FrozenFittingInputs:
    return FrozenFittingInputs(
        keys=tuple(batch.keys),
        predictors=tuple(dict(row) for row in batch.predictors),
        labels=tuple(int(label) for label in batch.labels),
        exposure=tuple(dict(row) for row in batch.exposure),
    )


def capture_fit_evidence(reader: TemporalReader, batch: FittingBatch) -> FitEvidence:
    schedule = authorized_update_schedule(batch.update_year)
    if batch.T != schedule.T:
        raise EvidenceError("fitting cutoff does not match the authorized update")
    if batch.operation == "training":
        if batch.window_start != schedule.train_start or batch.window_end != schedule.train_end:
            raise EvidenceError("training window does not match the authorized schedule")
    elif batch.operation == "primary_calibration":
        if batch.window_start != schedule.cal_start or batch.window_end != schedule.cal_end:
            raise EvidenceError("calibration window does not match the authorized schedule")
    else:
        raise EvidenceError("fitting operation is not authorized")
    if not (len(batch.keys) == len(batch.predictors) == len(batch.labels) == len(batch.exposure)):
        raise EvidenceError("fitting keys, predictors, labels and exposure are not aligned")
    validate_estimator_matrix(
        batch.keys, batch.predictors, labels=batch.labels, exposure=batch.exposure
    )
    domain = validate_specification_domains(
        batch.keys,
        batch.predictors,
        role=batch.operation,
        update_year=batch.update_year,
        exposure=batch.exposure,
        labels=batch.labels,
    )
    if not domain["ok"]:
        raise EvidenceError("feature-domain violation on a fitting input")
    pairs = [
        (key.loan_identifier, key.decision_month, int(label))
        for key, label in zip(batch.keys, batch.labels, strict=True)
    ]
    n_events = sum(1 for label in batch.labels if label == 1)
    return FitEvidence(
        run_id=reader_run_id(reader),
        operation=batch.operation,
        update_year=batch.update_year,
        cutoff=batch.T,
        window_start=batch.window_start,
        window_end=batch.window_end,
        membership_digest=digest_payload([(key.loan_identifier, key.decision_month) for key in batch.keys]),
        features_digest=digest_payload([dict(row) for row in batch.predictors]),
        labels_digest=digest_payload(list(batch.labels)),
        alignment_digest=digest_payload(pairs),
        n_rows=len(batch.keys),
        n_events=n_events,
        n_negatives=len(batch.labels) - n_events,
    )


def recapture_and_match(reader: TemporalReader, batch: FittingBatch, expected: FitEvidence) -> FitEvidence:
    observed = capture_fit_evidence(reader, batch)
    if observed != expected:
        raise EvidenceError("fit evidence does not match the authoritative reader")
    if observed.run_id != reader_run_id(reader):
        raise EvidenceError("fit evidence run identity does not match the reader")
    return observed


def key_label_pairs(keys: Sequence[KeyRow], labels: Sequence[int]) -> tuple[tuple[str, str, int], ...]:
    if len(keys) != len(labels):
        raise EvidenceError("calibration keys and labels are not aligned")
    return tuple(
        (key.loan_identifier, key.decision_month, int(label))
        for key, label in zip(keys, labels, strict=True)
    )


def authorize_calibration_inputs(
    *,
    reader_batch: FittingBatch,
    reader_evidence: FitEvidence,
    c_keys: Sequence[KeyRow],
    c_labels: Sequence[int],
    r_keys: Sequence[KeyRow],
    r_labels: Sequence[int],
    c_margins: Sequence[float] | None = None,
    r_margins: Sequence[float] | None = None,
    caller_pairs: Sequence[tuple[str, str, int]] | None = None,
) -> tuple[tuple[str, str, int], ...]:
    if reader_evidence.operation != "primary_calibration":
        raise EvidenceError("calibration authorization requires the primary calibration operation")
    expected = key_label_pairs(reader_batch.keys, reader_batch.labels)
    c_pairs = key_label_pairs(c_keys, c_labels)
    r_pairs = key_label_pairs(r_keys, r_labels)
    if c_pairs != expected or r_pairs != expected:
        raise EvidenceError("calibration inputs do not match the authoritative reader")
    if caller_pairs is not None and tuple(caller_pairs) != expected:
        raise EvidenceError("caller calibration metadata does not match the authoritative reader")
    if c_margins is not None and len(c_margins) != len(expected):
        raise EvidenceError("C calibration margins are not aligned with authorized keys")
    if r_margins is not None and len(r_margins) != len(expected):
        raise EvidenceError("R calibration margins are not aligned with authorized keys")
    return expected


def scoring_pool_identity(batch: ScoringBatch) -> PoolIdentity:
    payload = {
        "operation": batch.operation,
        "launch": batch.launch,
        "scoring_month": batch.scoring_month,
        "update_year": batch.update_year,
        "keys": [(key.loan_identifier, key.decision_month) for key in batch.keys],
        "predictors": [dict(row) for row in batch.predictors],
        "exposure": [dict(row) for row in batch.exposure],
    }
    return PoolIdentity(
        launch=batch.launch,
        scoring_month=batch.scoring_month,
        update_year=batch.update_year,
        digest=digest_payload(payload),
        n_keys=len(batch.keys),
    )


def require_pool_identity(batch: ScoringBatch, provided: PoolIdentity | Mapping[str, Any] | None) -> PoolIdentity:
    expected = scoring_pool_identity(batch)
    if provided is None:
        raise EvidenceError("scoring pool identity is required")
    if isinstance(provided, PoolIdentity):
        observed = provided
    else:
        observed = PoolIdentity(
            launch=int(provided.get("launch")),
            scoring_month=str(provided.get("scoring_month")),
            update_year=int(provided.get("update_year")),
            digest=str(provided.get("digest") or ""),
            n_keys=int(provided.get("n_keys")),
        )
    if observed != expected:
        raise EvidenceError("scoring pool identity does not match the current M1.3 request")
    return expected


def class_support_evidence(evidence: FitEvidence) -> tuple[tuple[str, str], ...]:
    if evidence.n_events == 0 or evidence.n_negatives == 0:
        support = "single_class"
    else:
        support = "both_classes"
    return (
        ("window_validated", "true"),
        ("class_support", support),
        ("n_events", str(evidence.n_events)),
        ("n_negatives", str(evidence.n_negatives)),
        ("n_rows", str(evidence.n_rows)),
        ("cutoff", evidence.cutoff),
        ("window_start", evidence.window_start),
        ("window_end", evidence.window_end),
    )


def mutable_fit_copy(frozen: FrozenFittingInputs) -> tuple[list[KeyRow], list[dict[str, str]], list[int]]:
    return (
        [KeyRow(key.loan_identifier, key.decision_month) for key in frozen.keys],
        [deepcopy(row) for row in frozen.predictors],
        [int(label) for label in frozen.labels],
    )


def assert_windows_disjoint(train: FittingBatch, cal: FittingBatch) -> None:
    try:
        assert_fitting_disjoint(train, cal)
    except Exception as exc:
        raise EvidenceError(str(exc)) from exc
