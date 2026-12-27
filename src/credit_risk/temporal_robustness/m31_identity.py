"""Injectable M3.1 identity checks for recipe handoff and fitted-state reuse."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.temporal_robustness.m31_contract import (
    ALIAS_FAMILY,
    ALIAS_ROLES,
    ALIAS_SPECIFICATION,
    HANDOFF_DIGEST_EXCLUSIONS,
    HANDOFF_ROLE_KEYS,
    HANDOFF_VERSION,
    MAPPING_SETTINGS_VERSION,
    MAPPING_SOLVER,
    SAFEGUARD_EPS,
    SAFEGUARD_VERSION,
)


class IdentityError(Exception):
    """Safe identity or reuse failure. Messages never include row contents."""


class IntegrityError(IdentityError):
    """Digest, byte or reference mismatch. Fail closed."""


def _require_digest(value: Any, label: str) -> str:
    token = str(value or "").strip().lower()
    if len(token) != 64 or any(char not in "0123456789abcdef" for char in token):
        raise IdentityError(f"{label} is missing or malformed")
    return token


def _require_token(value: Any, label: str) -> str:
    token = str(value or "").strip()
    if not token:
        raise IdentityError(f"{label} is missing")
    return token


def substantive_handoff(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key not in HANDOFF_DIGEST_EXCLUSIONS}


def handoff_digest(payload: Mapping[str, Any]) -> str:
    return digest_payload(substantive_handoff(payload))


def _finite_number(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise IdentityError(f"{label} is not numeric") from exc
    if not math.isfinite(number):
        raise IdentityError(f"{label} is not finite")
    return number


@dataclass(frozen=True)
class RecipeExpectation:
    alias: str
    role: str
    family: str
    specification: str
    candidate_id: str
    settings_digest: str


@dataclass(frozen=True)
class HandoffExpectations:
    """Independently supplied pins. Never discovered from a directory listing."""

    run_id: str
    handoff_version: str
    expected_digest: str
    manifest_digest: str
    ranking_digest: str
    recipes: tuple[RecipeExpectation, ...]
    mapping_settings_version: str = MAPPING_SETTINGS_VERSION
    mapping_solver: str = MAPPING_SOLVER
    safeguard_version: str = SAFEGUARD_VERSION
    safeguard_eps: float = SAFEGUARD_EPS


@dataclass(frozen=True)
class ValidatedHandoff:
    digest: str
    run_id: str
    version: str
    recipes: tuple[RecipeExpectation, ...]
    mapping_settings_version: str
    mapping_solver: str
    safeguard_version: str
    safeguard_eps: float
    freezes_fitted_objects: bool


def validate_mapping_parameters(*, intercept: Any, slope: Any) -> tuple[float, float]:
    offset = _finite_number(intercept, "mapping intercept")
    scale = _finite_number(slope, "mapping slope")
    if scale <= 0.0:
        raise IdentityError("mapping slope is not strictly positive")
    return offset, scale


def validate_safeguard_application(*, applied_count: int, version: str, eps: Any) -> None:
    if version != SAFEGUARD_VERSION:
        raise IdentityError("probability safeguard version mismatch")
    if float(eps) != SAFEGUARD_EPS:
        raise IdentityError("probability safeguard epsilon mismatch")
    if applied_count != 1:
        raise IdentityError("probability safeguard must be applied once")


def validate_handoff(
    payload: Mapping[str, Any],
    *,
    sidecar: str,
    expectations: HandoffExpectations,
) -> ValidatedHandoff:
    """Validate an injected handoff against independently supplied pins.

    This function does not open paths, discover the latest run or trust a
    self-reported digest.
    """
    if not isinstance(payload, Mapping):
        raise IdentityError("handoff payload must be a mapping")
    expected = _require_digest(expectations.expected_digest, "expected handoff digest")
    sidecar_digest = _require_digest(sidecar, "handoff sidecar")
    observed = handoff_digest(payload)
    recorded = str(payload.get("content_digest") or "").strip().lower()
    if observed != expected or recorded != expected or sidecar_digest != expected:
        raise IntegrityError("handoff digest does not match the independent pin")
    version = _require_token(payload.get("handoff_version"), "handoff version")
    if version != expectations.handoff_version or version != HANDOFF_VERSION:
        raise IdentityError("handoff version mismatch")
    provenance = payload.get("provenance") or {}
    if not isinstance(provenance, Mapping):
        raise IdentityError("handoff provenance is missing")
    run_id = _require_token(provenance.get("run_id"), "handoff run")
    if run_id != expectations.run_id:
        raise IdentityError("handoff run identity mismatch")
    if _require_digest(provenance.get("corrected_manifest_digest"), "manifest digest") != _require_digest(
        expectations.manifest_digest, "expected manifest digest"
    ):
        raise IntegrityError("handoff manifest reference mismatch")
    if _require_digest(provenance.get("corrected_ranking_digest"), "ranking digest") != _require_digest(
        expectations.ranking_digest, "expected ranking digest"
    ):
        raise IntegrityError("handoff ranking reference mismatch")
    roles = payload.get("roles") or {}
    selected = payload.get("selected") or {}
    if not isinstance(roles, Mapping) or not isinstance(selected, Mapping):
        raise IdentityError("handoff roles or selected recipes are missing")
    expected_by_alias = {item.alias: item for item in expectations.recipes}
    if set(expected_by_alias) != set(ALIAS_ROLES):
        raise IdentityError("independent recipe pins are incomplete")
    observed_aliases: set[str] = set()
    logistic_specs: set[str] = set()
    for role_key, alias in HANDOFF_ROLE_KEYS.items():
        role_row = roles.get(role_key) or {}
        selected_row = selected.get(role_key) or {}
        if not isinstance(role_row, Mapping) or not isinstance(selected_row, Mapping):
            raise IdentityError("handoff recipe role is missing")
        pin = expected_by_alias[alias]
        if str(role_row.get("alias") or "") != alias or str(selected_row.get("alias") or "") != alias:
            raise IdentityError("handoff recipe alias mismatch")
        if str(role_row.get("role") or "") != pin.role or str(selected_row.get("role") or "") != pin.role:
            raise IdentityError("handoff recipe role mismatch")
        if pin.role != ALIAS_ROLES[alias]:
            raise IdentityError("independent recipe role does not match the frozen contract")
        specification = str(role_row.get("specification") or selected_row.get("specification") or "")
        if specification != pin.specification or specification != ALIAS_SPECIFICATION[alias]:
            raise IdentityError("handoff specification mismatch")
        if pin.family != ALIAS_FAMILY[alias]:
            raise IdentityError("independent family pin does not match the frozen contract")
        candidate_id = _require_digest(selected_row.get("candidate_id"), "candidate identity")
        if candidate_id != _require_digest(pin.candidate_id, "expected candidate identity"):
            raise IntegrityError("handoff candidate identity mismatch")
        recipe = selected_row.get("recipe") or {}
        if not isinstance(recipe, Mapping):
            raise IdentityError("handoff recipe payload is missing")
        if str(recipe.get("alias") or "") != alias:
            raise IdentityError("embedded recipe alias mismatch")
        if str(recipe.get("candidate_id") or "") != candidate_id:
            raise IntegrityError("embedded recipe identity mismatch")
        settings_digest = _require_digest(recipe.get("settings_digest"), "settings digest")
        if settings_digest != _require_digest(pin.settings_digest, "expected settings digest"):
            raise IntegrityError("handoff recipe settings mismatch")
        if "fitted_state" in selected_row or "mapping_parameters" in selected_row:
            raise IdentityError("handoff must not freeze update-specific fitted state")
        observed_aliases.add(alias)
        if pin.family == "logistic":
            logistic_specs.add(specification)
    if observed_aliases != set(ALIAS_ROLES):
        raise IdentityError("handoff recipes are incomplete")
    if logistic_specs != {"spline", "linear"}:
        raise IdentityError("logistic specifications must remain distinct")
    shared = payload.get("shared_settings") or {}
    if not isinstance(shared, Mapping):
        raise IdentityError("handoff shared settings are missing")
    mapping = shared.get("mapping") or {}
    if not isinstance(mapping, Mapping):
        raise IdentityError("handoff mapping settings are missing")
    if str(mapping.get("settings_version") or "") != expectations.mapping_settings_version:
        raise IdentityError("mapping settings version mismatch")
    if str(mapping.get("solver") or "") != expectations.mapping_solver:
        raise IdentityError("mapping solver mismatch")
    if str(mapping.get("safeguard_version") or "") != expectations.safeguard_version:
        raise IdentityError("probability safeguard version mismatch")
    if float(mapping.get("safeguard_eps")) != float(expectations.safeguard_eps):
        raise IdentityError("probability safeguard epsilon mismatch")
    if mapping.get("solver") == "newton_irls":
        raise IdentityError("historical mapping solver cannot authorize M3")
    return ValidatedHandoff(
        digest=expected,
        run_id=run_id,
        version=version,
        recipes=tuple(expected_by_alias[alias] for alias in ALIAS_ROLES),
        mapping_settings_version=expectations.mapping_settings_version,
        mapping_solver=expectations.mapping_solver,
        safeguard_version=expectations.safeguard_version,
        safeguard_eps=float(expectations.safeguard_eps),
        freezes_fitted_objects=False,
    )


@dataclass(frozen=True)
class FitReuseEvidence:
    features_digest: str | None = None
    labels_digest: str | None = None
    membership_digest: str | None = None
    train_start: str | None = None
    train_end: str | None = None
    cutoff: str | None = None
    config_digest: str | None = None
    seed: int | None = None
    preprocessing_token: str | None = None
    fit_identity: str | None = None
    artifact_bytes_digest: str | None = None
    artifact_bytes_verified: bool = False


@dataclass(frozen=True)
class MappingReuseEvidence:
    base_ref: str | None = None
    calibration_inputs_digest: str | None = None
    solver_settings_digest: str | None = None
    intercept: float | None = None
    slope: float | None = None
    artifact_bytes_digest: str | None = None
    artifact_bytes_verified: bool = False


@dataclass(frozen=True)
class ReuseRequest:
    requested: bool = False
    fit: FitReuseEvidence | None = None
    mapping: MappingReuseEvidence | None = None
    expected_fit: FitReuseEvidence | None = None
    expected_mapping: MappingReuseEvidence | None = None


def _complete_fit(evidence: FitReuseEvidence) -> bool:
    required = (
        evidence.features_digest,
        evidence.labels_digest,
        evidence.membership_digest,
        evidence.train_start,
        evidence.train_end,
        evidence.cutoff,
        evidence.config_digest,
        evidence.preprocessing_token,
        evidence.fit_identity,
        evidence.artifact_bytes_digest,
    )
    return all(item not in {None, ""} for item in required) and isinstance(evidence.seed, int) and evidence.artifact_bytes_verified


def _complete_mapping(evidence: MappingReuseEvidence) -> bool:
    required = (
        evidence.base_ref,
        evidence.calibration_inputs_digest,
        evidence.solver_settings_digest,
        evidence.artifact_bytes_digest,
    )
    if not all(item not in {None, ""} for item in required) or not evidence.artifact_bytes_verified:
        return False
    if evidence.intercept is None or evidence.slope is None:
        return False
    validate_mapping_parameters(intercept=evidence.intercept, slope=evidence.slope)
    return True


def evaluate_reuse(request: ReuseRequest) -> dict[str, Any]:
    """Default to no reuse. Incomplete or mismatched evidence fails closed."""
    if not request.requested:
        return {"reuse": False, "reason": "default_no_reuse"}
    if request.fit is None or request.expected_fit is None:
        raise IdentityError("reuse evidence is incomplete")
    if not _complete_fit(request.fit) or not _complete_fit(request.expected_fit):
        raise IdentityError("reuse evidence is incomplete")
    if request.fit != request.expected_fit:
        raise IntegrityError("fitted-state reuse evidence does not match")
    if request.mapping is not None or request.expected_mapping is not None:
        if request.mapping is None or request.expected_mapping is None:
            raise IdentityError("mapping reuse evidence is incomplete")
        if not _complete_mapping(request.mapping) or not _complete_mapping(request.expected_mapping):
            raise IdentityError("mapping reuse evidence is incomplete")
        if request.mapping != request.expected_mapping:
            raise IntegrityError("mapping reuse evidence does not match")
    return {"reuse": True, "reason": "matching_verified_evidence"}
