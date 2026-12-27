"""Estimator boundary for the ten approved M1 predictors. No fitted models."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from credit_risk.analytical_dataset.m1_contract import ESTIMATOR_FIELDS, FORBIDDEN_ESTIMATOR_FIELDS
from credit_risk.analytical_dataset.m13_access import KeyRow
from credit_risk.analytical_dataset.m13_contract import EXPOSURE_FIELDS, FORBIDDEN_PREDICTOR_FIELDS, PREDICTOR_FIELDS
from credit_risk.predictive_benchmark.m21_contract import PREDICTOR_FIELDS as M21_PREDICTOR_FIELDS
from credit_risk.predictive_benchmark.m21_identity import CandidateIdentity, UpdateFitRef


class EstimatorContractError(Exception):
    """Safe estimator-boundary failure. Messages never include row contents."""


class FittedBase(Protocol):
    """Future fitted pipeline. Emits one finite risk-oriented margin per requested loan."""

    def predict_margins(
        self,
        keys: Sequence[KeyRow],
        predictors: Sequence[Mapping[str, str]],
    ) -> Sequence[float]:
        ...


def _as_token(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


def validate_predictor_row(row: Mapping[str, Any]) -> dict[str, str]:
    extra = [name for name in row if name not in PREDICTOR_FIELDS]
    if extra:
        raise EstimatorContractError("unexpected predictor fields")
    missing = [name for name in PREDICTOR_FIELDS if name not in row]
    if missing:
        raise EstimatorContractError("predictor row is missing approved fields")
    leaked = [
        name
        for name in row
        if name in FORBIDDEN_PREDICTOR_FIELDS or name in FORBIDDEN_ESTIMATOR_FIELDS
    ]
    if leaked:
        raise EstimatorContractError("predictor matrix contains forbidden fields")
    if tuple(row) != PREDICTOR_FIELDS:
        raise EstimatorContractError("predictor field order mismatch")
    if PREDICTOR_FIELDS != ESTIMATOR_FIELDS or PREDICTOR_FIELDS != M21_PREDICTOR_FIELDS:
        raise EstimatorContractError("predictor schema is not the authoritative M1 schema")
    preserved = {name: _as_token(row.get(name)) for name in PREDICTOR_FIELDS}
    if tuple(preserved) != PREDICTOR_FIELDS:
        raise EstimatorContractError("predictor field order mismatch")
    return preserved


def validate_estimator_matrix(
    keys: Sequence[KeyRow],
    predictors: Sequence[Mapping[str, Any]],
    *,
    labels: Sequence[int] | None = None,
    exposure: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[tuple[KeyRow, ...], tuple[dict[str, str], ...]]:
    if len(keys) != len(predictors):
        raise EstimatorContractError("estimator keys and predictors are not aligned")
    if labels is not None and len(labels) != len(keys):
        raise EstimatorContractError("fitting labels are not aligned with keys")
    if exposure is not None and len(exposure) != len(keys):
        raise EstimatorContractError("exposure rows are not aligned with keys")
    seen: set[tuple[str, str]] = set()
    validated_keys: list[KeyRow] = []
    validated_predictors: list[dict[str, str]] = []
    for index, key in enumerate(keys):
        if not isinstance(key, KeyRow):
            raise EstimatorContractError("estimator keys must use the M1 key type")
        pair = (key.loan_identifier, key.decision_month)
        if not key.loan_identifier or not key.decision_month:
            raise EstimatorContractError("estimator key is blank")
        if pair in seen:
            raise EstimatorContractError("estimator keys contain duplicates")
        seen.add(pair)
        validated_keys.append(key)
        validated_predictors.append(validate_predictor_row(predictors[index]))
        if labels is not None and labels[index] not in {0, 1}:
            raise EstimatorContractError("fitting target must be a resolved binary label")
        if exposure is not None:
            extra_exposure = [name for name in exposure[index] if name not in EXPOSURE_FIELDS]
            if extra_exposure:
                raise EstimatorContractError("exposure row contains unexpected fields")
            if any(name in validated_predictors[-1] for name in exposure[index]):
                raise EstimatorContractError("exposure leaked into the estimator matrix")
    return tuple(validated_keys), tuple(validated_predictors)


def require_aligned_keys(observed: Sequence[KeyRow], expected: Sequence[KeyRow]) -> None:
    if len(observed) != len(expected):
        raise EstimatorContractError("requested loan keys are not aligned")
    for left, right in zip(observed, expected, strict=True):
        if left.loan_identifier != right.loan_identifier or left.decision_month != right.decision_month:
            raise EstimatorContractError("requested loan keys do not match the scoring batch")


def validate_margins(margins: Sequence[Any], n_expected: int) -> tuple[float, ...]:
    if len(margins) != n_expected:
        raise EstimatorContractError("fitted base did not emit one margin per requested loan")
    values: list[float] = []
    for raw in margins:
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise EstimatorContractError("margin is not numeric") from exc
        if not math.isfinite(value):
            raise EstimatorContractError("margin is not finite")
        values.append(value)
    return tuple(values)


def fitted_candidate_identity(fitted: Any) -> CandidateIdentity:
    """Read the candidate identity from any accepted M2 fitted base."""
    identity = getattr(fitted, "identity", None)
    if isinstance(identity, CandidateIdentity):
        return identity
    candidate = getattr(fitted, "candidate", None)
    if isinstance(candidate, CandidateIdentity):
        return candidate
    raise EstimatorContractError("fitted base is missing candidate identity")


def fitted_raw_fit_ref(fitted: Any) -> UpdateFitRef:
    """Read the raw fit reference from any accepted M2 fitted base."""
    fit_ref = getattr(fitted, "fit_ref", None)
    if isinstance(fit_ref, UpdateFitRef):
        return fit_ref
    raw = getattr(fitted, "raw_fit_ref", None)
    if callable(raw):
        resolved = raw()
        if isinstance(resolved, UpdateFitRef):
            return resolved
    raise EstimatorContractError("fitted base is missing a raw fit reference")


def emit_margins(
    fitted: FittedBase,
    keys: Sequence[KeyRow],
    predictors: Sequence[Mapping[str, Any]],
    *,
    expected_keys: Sequence[KeyRow] | None = None,
) -> tuple[float, ...]:
    validated_keys, validated_predictors = validate_estimator_matrix(keys, predictors)
    if expected_keys is not None:
        require_aligned_keys(validated_keys, expected_keys)
    return validate_margins(
        fitted.predict_margins(validated_keys, validated_predictors),
        len(validated_keys),
    )
