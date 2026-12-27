"""Bind frozen M2 recipe settings from source. Does not open a live handoff."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from credit_risk.predictive_benchmark.m21_identity import CandidateIdentity, DataLineage
from credit_risk.predictive_benchmark.m25_fitted import consume_recipe_settings
from credit_risk.predictive_benchmark.m25_manifest import build_candidate_grid
from credit_risk.temporal_robustness.m31_identity import (
    HandoffExpectations,
    RecipeExpectation,
    ValidatedHandoff,
    handoff_digest,
    validate_handoff,
)
from credit_risk.temporal_robustness.m32_contract import (
    ALIAS_FAMILY,
    ALIAS_ROLES,
    ALIAS_SPECIFICATION,
    HANDOFF_VERSION,
    MAPPING_SETTINGS_VERSION,
    MAPPING_SOLVER,
    REPLAY_ALIASES,
    SAFEGUARD_EPS,
    SAFEGUARD_VERSION,
)


class RecipeError(Exception):
    """Safe recipe-binding failure. Messages never include row contents."""


def source_recipe(alias: str) -> dict[str, Any]:
    if alias not in REPLAY_ALIASES:
        raise RecipeError("recipe is not declared for the M3 replay")
    grid = build_candidate_grid()
    for rows in grid.values():
        for recipe in rows:
            if recipe.get("alias") == alias:
                consume_recipe_settings(recipe)
                return dict(recipe)
    raise RecipeError("declared recipe is missing from the source grid")


def bind_recipe_to_lineage(recipe: Mapping[str, Any], lineage: DataLineage) -> dict[str, Any]:
    """Keep source settings. Candidate identity follows the synthetic reader lineage."""
    consumed = consume_recipe_settings(recipe)
    settings = consumed["settings"]
    versioned = settings if hasattr(settings, "settings_version") else settings.versioned()
    identity = CandidateIdentity(
        family=str(recipe["family"]),
        specification=str(recipe["specification"]),
        settings=versioned,
        seed=int(recipe["seed"]),
        lineage=lineage,
    )
    if identity.settings_digest != recipe.get("settings_digest"):
        raise RecipeError("bound settings digest does not match the source recipe")
    bound = dict(recipe)
    bound["candidate_id"] = identity.candidate_id
    bound["lineage_run_id"] = lineage.run_id
    return bound


def recipe_expectations() -> tuple[RecipeExpectation, ...]:
    rows = []
    for alias in ALIAS_ROLES:
        recipe = source_recipe(alias)
        rows.append(
            RecipeExpectation(
                alias=alias,
                role=ALIAS_ROLES[alias],
                family=ALIAS_FAMILY[alias],
                specification=ALIAS_SPECIFICATION[alias],
                candidate_id=str(recipe["candidate_id"]),
                settings_digest=str(recipe["settings_digest"]),
            )
        )
    return tuple(rows)


def synthetic_handoff_payload(
    *,
    run_id: str,
    manifest_digest: str,
    ranking_digest: str,
) -> dict[str, Any]:
    """Invented handoff using source settings. Not a live artifact."""
    selected: dict[str, Any] = {}
    roles: dict[str, Any] = {}
    role_keys = {
        "RCS-01": "primary_spline",
        "WOE-01": "primary_scorecard",
        "LGB-04": "primary_lightgbm",
        "LIN-01": "linear_control",
    }
    for alias, role_key in role_keys.items():
        recipe = source_recipe(alias)
        roles[role_key] = {
            "alias": alias,
            "role": ALIAS_ROLES[alias],
            "specification": ALIAS_SPECIFICATION[alias],
        }
        selected[role_key] = {
            "alias": alias,
            "role": ALIAS_ROLES[alias],
            "specification": ALIAS_SPECIFICATION[alias],
            "candidate_id": recipe["candidate_id"],
            "recipe": {
                "alias": alias,
                "candidate_id": recipe["candidate_id"],
                "settings_digest": recipe["settings_digest"],
            },
        }
    payload = {
        "handoff_version": HANDOFF_VERSION,
        "provenance": {
            "run_id": run_id,
            "corrected_manifest_digest": manifest_digest,
            "corrected_ranking_digest": ranking_digest,
        },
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
    }
    payload["content_digest"] = handoff_digest(payload)
    return payload


def validate_synthetic_handoff(
    payload: Mapping[str, Any],
    *,
    sidecar: str,
    expectations: HandoffExpectations,
) -> ValidatedHandoff:
    return validate_handoff(payload, sidecar=sidecar, expectations=expectations)
