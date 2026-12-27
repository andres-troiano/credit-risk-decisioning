"""Synthetic M3.1 identity and reuse tests. Pins are invented."""

from __future__ import annotations

import pytest

from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.temporal_robustness.m31_contract import (
    ALIAS_FAMILY,
    ALIAS_ROLES,
    ALIAS_SPECIFICATION,
    HANDOFF_ROLE_KEYS,
    HANDOFF_VERSION,
    MAPPING_SETTINGS_VERSION,
    MAPPING_SOLVER,
    SAFEGUARD_EPS,
    SAFEGUARD_VERSION,
)
from credit_risk.temporal_robustness.m31_identity import (
    FitReuseEvidence,
    HandoffExpectations,
    IdentityError,
    IntegrityError,
    MappingReuseEvidence,
    RecipeExpectation,
    ReuseRequest,
    evaluate_reuse,
    handoff_digest,
    validate_handoff,
    validate_mapping_parameters,
    validate_safeguard_application,
)


def _hex(label: str) -> str:
    return digest_payload({"synthetic": label})


def _recipes() -> tuple[RecipeExpectation, ...]:
    return tuple(
        RecipeExpectation(
            alias=alias,
            role=ALIAS_ROLES[alias],
            family=ALIAS_FAMILY[alias],
            specification=ALIAS_SPECIFICATION[alias],
            candidate_id=_hex(f"candidate-{alias}"),
            settings_digest=_hex(f"settings-{alias}"),
        )
        for alias in ALIAS_ROLES
    )


def _payload() -> dict:
    recipes = {item.alias: item for item in _recipes()}
    selected = {}
    roles = {}
    for role_key, alias in HANDOFF_ROLE_KEYS.items():
        pin = recipes[alias]
        roles[role_key] = {"alias": alias, "role": pin.role, "specification": pin.specification}
        selected[role_key] = {
            "alias": alias,
            "role": pin.role,
            "specification": pin.specification,
            "candidate_id": pin.candidate_id,
            "recipe": {
                "alias": alias,
                "candidate_id": pin.candidate_id,
                "settings_digest": pin.settings_digest,
            },
        }
    payload = {
        "handoff_version": HANDOFF_VERSION,
        "roles": roles,
        "selected": selected,
        "shared_settings": {
            "mapping": {
                "settings_version": MAPPING_SETTINGS_VERSION,
                "solver": MAPPING_SOLVER,
                "safeguard_version": SAFEGUARD_VERSION,
                "safeguard_eps": SAFEGUARD_EPS,
            }
        },
        "provenance": {
            "run_id": "synthetic-m31-run",
            "corrected_manifest_digest": _hex("manifest"),
            "corrected_ranking_digest": _hex("ranking"),
        },
        "output_dir": "/tmp/synthetic-handoff",
        "frozen_at": "20990101T000000Z",
    }
    payload["content_digest"] = handoff_digest(payload)
    return payload


def _expectations(payload: dict) -> HandoffExpectations:
    return HandoffExpectations(
        run_id="synthetic-m31-run",
        handoff_version=HANDOFF_VERSION,
        expected_digest=payload["content_digest"],
        manifest_digest=_hex("manifest"),
        ranking_digest=_hex("ranking"),
        recipes=_recipes(),
    )


def test_injected_handoff_matches_independent_pins() -> None:
    payload = _payload()
    validated = validate_handoff(payload, sidecar=payload["content_digest"], expectations=_expectations(payload))
    assert validated.digest == payload["content_digest"]
    assert validated.freezes_fitted_objects is False
    assert {item.alias for item in validated.recipes} == {"RCS-01", "WOE-01", "LGB-04", "LIN-01"}
    logistic = {item.specification for item in validated.recipes if item.family == "logistic"}
    assert logistic == {"spline", "linear"}


def test_self_reported_or_sidecar_digest_is_not_trusted() -> None:
    payload = _payload()
    expectations = _expectations(payload)
    forged = dict(payload)
    forged["content_digest"] = _hex("forged")
    with pytest.raises(IntegrityError, match="independent pin"):
        validate_handoff(forged, sidecar=payload["content_digest"], expectations=expectations)
    with pytest.raises(IntegrityError, match="independent pin"):
        validate_handoff(payload, sidecar=_hex("other-sidecar"), expectations=expectations)
    wrong_pin = HandoffExpectations(
        run_id=expectations.run_id,
        handoff_version=expectations.handoff_version,
        expected_digest=_hex("wrong-pin"),
        manifest_digest=expectations.manifest_digest,
        ranking_digest=expectations.ranking_digest,
        recipes=expectations.recipes,
    )
    with pytest.raises(IntegrityError, match="independent pin"):
        validate_handoff(payload, sidecar=payload["content_digest"], expectations=wrong_pin)


def test_run_version_and_reference_mismatches_fail() -> None:
    payload = _payload()
    expectations = _expectations(payload)
    payload["provenance"]["run_id"] = "other-run"
    payload["content_digest"] = handoff_digest(payload)
    with pytest.raises(IdentityError, match="run identity"):
        validate_handoff(
            payload,
            sidecar=payload["content_digest"],
            expectations=HandoffExpectations(
                run_id="synthetic-m31-run",
                handoff_version=HANDOFF_VERSION,
                expected_digest=payload["content_digest"],
                manifest_digest=_hex("manifest"),
                ranking_digest=_hex("ranking"),
                recipes=_recipes(),
            ),
        )
    payload = _payload()
    payload["handoff_version"] = "other-version"
    payload["content_digest"] = handoff_digest(payload)
    with pytest.raises(IdentityError, match="version"):
        validate_handoff(
            payload,
            sidecar=payload["content_digest"],
            expectations=HandoffExpectations(
                run_id="synthetic-m31-run",
                handoff_version=HANDOFF_VERSION,
                expected_digest=payload["content_digest"],
                manifest_digest=_hex("manifest"),
                ranking_digest=_hex("ranking"),
                recipes=_recipes(),
            ),
        )


def test_logistic_roles_and_mapping_settings_are_checked() -> None:
    payload = _payload()
    payload["roles"]["linear_control"]["role"] = "primary"
    payload["selected"]["linear_control"]["role"] = "primary"
    payload["content_digest"] = handoff_digest(payload)
    with pytest.raises(IdentityError, match="role"):
        validate_handoff(
            payload,
            sidecar=payload["content_digest"],
            expectations=HandoffExpectations(
                run_id="synthetic-m31-run",
                handoff_version=HANDOFF_VERSION,
                expected_digest=payload["content_digest"],
                manifest_digest=_hex("manifest"),
                ranking_digest=_hex("ranking"),
                recipes=_recipes(),
            ),
        )
    payload = _payload()
    payload["shared_settings"]["mapping"]["solver"] = "newton_irls"
    payload["content_digest"] = handoff_digest(payload)
    with pytest.raises(IdentityError, match="solver"):
        validate_handoff(
            payload,
            sidecar=payload["content_digest"],
            expectations=HandoffExpectations(
                run_id="synthetic-m31-run",
                handoff_version=HANDOFF_VERSION,
                expected_digest=payload["content_digest"],
                manifest_digest=_hex("manifest"),
                ranking_digest=_hex("ranking"),
                recipes=_recipes(),
            ),
        )


def test_mapping_parameters_and_single_safeguard() -> None:
    assert validate_mapping_parameters(intercept=0.2, slope=1.1) == (0.2, 1.1)
    with pytest.raises(IdentityError, match="positive"):
        validate_mapping_parameters(intercept=0.0, slope=0.0)
    with pytest.raises(IdentityError, match="finite"):
        validate_mapping_parameters(intercept=float("nan"), slope=1.0)
    validate_safeguard_application(applied_count=1, version=SAFEGUARD_VERSION, eps=SAFEGUARD_EPS)
    with pytest.raises(IdentityError, match="once"):
        validate_safeguard_application(applied_count=2, version=SAFEGUARD_VERSION, eps=SAFEGUARD_EPS)


def _fit(**overrides) -> FitReuseEvidence:
    payload = dict(
        features_digest=_hex("features"),
        labels_digest=_hex("labels"),
        membership_digest=_hex("membership"),
        train_start="1999-10",
        train_end="2004-09",
        cutoff="2007-12",
        config_digest=_hex("config"),
        seed=42,
        preprocessing_token=_hex("prep"),
        fit_identity=_hex("fit"),
        artifact_bytes_digest=_hex("bytes"),
        artifact_bytes_verified=True,
    )
    payload.update(overrides)
    return FitReuseEvidence(**payload)


def _mapping(**overrides) -> MappingReuseEvidence:
    payload = dict(
        base_ref=_hex("base"),
        calibration_inputs_digest=_hex("cal"),
        solver_settings_digest=_hex("solver"),
        intercept=0.1,
        slope=1.2,
        artifact_bytes_digest=_hex("map-bytes"),
        artifact_bytes_verified=True,
    )
    payload.update(overrides)
    return MappingReuseEvidence(**payload)


def test_reuse_defaults_to_deny_and_requires_complete_matching_evidence() -> None:
    assert evaluate_reuse(ReuseRequest()) == {"reuse": False, "reason": "default_no_reuse"}
    fit = _fit()
    mapping = _mapping()
    assert evaluate_reuse(
        ReuseRequest(
            requested=True,
            fit=fit,
            mapping=mapping,
            expected_fit=fit,
            expected_mapping=mapping,
        )
    )["reuse"] is True
    with pytest.raises(IdentityError, match="incomplete"):
        evaluate_reuse(ReuseRequest(requested=True, fit=_fit(labels_digest=None), expected_fit=fit))
    with pytest.raises(IntegrityError, match="does not match"):
        evaluate_reuse(
            ReuseRequest(requested=True, fit=_fit(seed=7), expected_fit=fit, mapping=mapping, expected_mapping=mapping)
        )
    with pytest.raises(IdentityError, match="incomplete"):
        evaluate_reuse(
            ReuseRequest(
                requested=True,
                fit=fit,
                expected_fit=fit,
                mapping=_mapping(base_ref=None),
                expected_mapping=mapping,
            )
        )
    with pytest.raises(IntegrityError, match="does not match"):
        evaluate_reuse(
            ReuseRequest(
                requested=True,
                fit=fit,
                expected_fit=fit,
                mapping=_mapping(slope=1.3),
                expected_mapping=mapping,
            )
        )
    with pytest.raises(IdentityError, match="incomplete"):
        evaluate_reuse(
            ReuseRequest(
                requested=True,
                fit=_fit(artifact_bytes_verified=False),
                expected_fit=fit,
            )
        )
