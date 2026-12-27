"""Immutable M2 candidate identity, lineage and fitted-artifact references."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from credit_risk.predictive_benchmark.m21_contract import (
    CALIBRATION_SCENARIOS,
    CONTRACT_VERSION,
    DIAGNOSTIC_MAPPING_VARIANTS,
    FAMILY_SPECIFICATIONS,
    HISTORICAL_RUN_ID,
    MAPPING_VARIANTS,
    PRIMARY_CALIBRATION_SCENARIO,
    PRIMARY_MAPPING_VARIANT,
    REQUIRED_ACCESS_VERSION,
    REQUIRED_CALENDAR_VERSION,
    REQUIRED_INDEX_VERSION,
    REQUIRED_M11_DATASET_VERSION,
    REQUIRED_M12_DATASET_VERSION,
    RESERVED_STRATEGIES,
    SENSITIVITY_CALIBRATION_SCENARIOS,
)


class IdentityError(Exception):
    """Safe identity or configuration failure. Messages never include row contents."""


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def digest_payload(payload: Any) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _require_token(value: Any, label: str) -> str:
    token = str(value or "").strip()
    if not token:
        raise IdentityError(f"{label} is missing")
    if token in RESERVED_STRATEGIES:
        raise IdentityError("F/C/R are reserved for M3 maintenance replay")
    return token


@dataclass(frozen=True)
class DataLineage:
    run_id: str
    index_version: str = REQUIRED_INDEX_VERSION
    m11_dataset_version: str = REQUIRED_M11_DATASET_VERSION
    m12_dataset_version: str = REQUIRED_M12_DATASET_VERSION
    access_version: str = REQUIRED_ACCESS_VERSION
    calendar_version: str = REQUIRED_CALENDAR_VERSION
    contract_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        _require_token(self.run_id, "run identity")
        if self.index_version != REQUIRED_INDEX_VERSION:
            raise IdentityError("index version mismatch")
        if self.m11_dataset_version != REQUIRED_M11_DATASET_VERSION:
            raise IdentityError("M1.1 dataset version mismatch")
        if self.m12_dataset_version != REQUIRED_M12_DATASET_VERSION:
            raise IdentityError("M1.2 dataset version mismatch")
        if self.access_version != REQUIRED_ACCESS_VERSION:
            raise IdentityError("access version mismatch")
        if self.calendar_version != REQUIRED_CALENDAR_VERSION:
            raise IdentityError("calendar version mismatch")
        if self.contract_version != CONTRACT_VERSION:
            raise IdentityError("contract version mismatch")

    def as_key(self) -> tuple[str, ...]:
        return (
            self.run_id,
            self.index_version,
            self.m11_dataset_version,
            self.m12_dataset_version,
            self.access_version,
            self.calendar_version,
            self.contract_version,
        )


def expected_historical_lineage() -> DataLineage:
    """Contract expectation only. Does not open a local run."""
    return DataLineage(run_id=HISTORICAL_RUN_ID)


@dataclass(frozen=True)
class VersionedSettings:
    settings_version: str
    values: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        _require_token(self.settings_version, "settings version")
        names = [name for name, _value in self.values]
        if len(names) != len(set(names)):
            raise IdentityError("settings contain duplicate keys")
        if names != sorted(names):
            raise IdentityError("settings keys must be stored in sorted order")

    @classmethod
    def from_mapping(cls, settings_version: str, values: Mapping[str, Any]) -> VersionedSettings:
        items = tuple(sorted((str(name), str(values[name])) for name in values))
        return cls(settings_version=settings_version, values=items)

    def digest(self) -> str:
        return digest_payload(
            {"settings_version": self.settings_version, "values": list(self.values)}
        )


def validate_family_specification(family: str, specification: str) -> tuple[str, str]:
    family_token = _require_token(family, "family")
    specification_token = _require_token(specification, "specification")
    allowed = FAMILY_SPECIFICATIONS.get(family_token)
    if allowed is None:
        raise IdentityError("family is not declared")
    if specification_token not in allowed:
        raise IdentityError("specification is not valid for the declared family")
    return family_token, specification_token


@dataclass(frozen=True)
class CandidateIdentity:
    family: str
    specification: str
    settings: VersionedSettings
    seed: int
    lineage: DataLineage

    def __post_init__(self) -> None:
        validate_family_specification(self.family, self.specification)
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise IdentityError("seed must be an integer")

    @property
    def settings_digest(self) -> str:
        return self.settings.digest()

    @property
    def candidate_id(self) -> str:
        return digest_payload(
            {
                "family": self.family,
                "specification": self.specification,
                "settings_version": self.settings.settings_version,
                "settings_digest": self.settings_digest,
                "seed": self.seed,
                "lineage": self.lineage.as_key(),
            }
        )


def validate_mapping_request(mapping_variant: str, calibration_scenario: str) -> tuple[str, str]:
    variant = _require_token(mapping_variant, "mapping variant")
    scenario = _require_token(calibration_scenario, "calibration scenario")
    if variant not in MAPPING_VARIANTS:
        raise IdentityError("mapping variant is not declared")
    if scenario not in CALIBRATION_SCENARIOS:
        raise IdentityError("calibration scenario is not declared")
    if variant in DIAGNOSTIC_MAPPING_VARIANTS and scenario != PRIMARY_CALIBRATION_SCENARIO:
        raise IdentityError("diagnostic mapping variants use resolved-only labels")
    if variant == PRIMARY_MAPPING_VARIANT:
        return variant, scenario
    if scenario in SENSITIVITY_CALIBRATION_SCENARIOS:
        raise IdentityError("sensitivity scenarios apply only to the primary mapping")
    return variant, scenario


@dataclass(frozen=True)
class ArtifactRef:
    kind: str
    token: str

    def __post_init__(self) -> None:
        if self.kind not in {"preprocessing", "base", "mapping"}:
            raise IdentityError("artifact kind is not declared")
        _require_token(self.token, "artifact reference")


@dataclass(frozen=True)
class UpdateFitRef:
    lineage: DataLineage
    candidate: CandidateIdentity
    update_year: int
    preprocessing: ArtifactRef
    base: ArtifactRef
    mapping_variant: str
    calibration_scenario: str
    mapping: ArtifactRef | None = None

    def __post_init__(self) -> None:
        if self.candidate.lineage != self.lineage:
            raise IdentityError("candidate lineage does not match the update lineage")
        if not isinstance(self.update_year, int):
            raise IdentityError("update year is invalid")
        if self.preprocessing.kind != "preprocessing" or self.base.kind != "base":
            raise IdentityError("fitted preprocessing and base references are required")
        validate_mapping_request(self.mapping_variant, self.calibration_scenario)
        if self.mapping_variant == "raw":
            if self.mapping is not None:
                raise IdentityError("raw scores do not attach a mapping artifact")
        elif self.mapping is None or self.mapping.kind != "mapping":
            raise IdentityError("mapped variants require a mapping artifact")

    @property
    def fit_token(self) -> str:
        return digest_payload(
            {
                "lineage": self.lineage.as_key(),
                "candidate_id": self.candidate.candidate_id,
                "update_year": self.update_year,
                "preprocessing": self.preprocessing.token,
                "base": self.base.token,
                "mapping_variant": self.mapping_variant,
                "calibration_scenario": self.calibration_scenario,
                "mapping": None if self.mapping is None else self.mapping.token,
            }
        )


def make_artifact_ref(kind: str, *parts: Any) -> ArtifactRef:
    return ArtifactRef(kind=kind, token=digest_payload({"kind": kind, "parts": list(parts)}))
