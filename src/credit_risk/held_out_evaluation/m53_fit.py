"""Production M2.6 fitting and mapping adapters for M5.3."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from credit_risk.analytical_dataset.m13_access import KeyRow
from credit_risk.predictive_benchmark.m21_estimator import emit_margins
from credit_risk.predictive_benchmark.m21_identity import DataLineage
from credit_risk.predictive_benchmark.m25_fitted import consume_recipe_settings, fit_recipe
from credit_risk.predictive_benchmark.m26_calibration_fit import MappingSolveError, fit_primary_logistic
from credit_risk.predictive_benchmark.m26_manifest import ManifestIntegrityError, validate_corrected_manifest
from credit_risk.temporal_robustness.m31_contract import STATISTICAL_CALIBRATION_FAILURES
from credit_risk.temporal_robustness.m31_identity import (
    HandoffExpectations,
    IdentityError,
    IntegrityError,
    validate_handoff,
)
from credit_risk.temporal_robustness.m32_fit import StatisticalFitError, fit_authorized_mapping, mapped_probability
from credit_risk.temporal_robustness.m32_recipes import bind_recipe_to_lineage, recipe_expectations, source_recipe
from credit_risk.predictive_benchmark.m24_calibration import CalibrationFitError
from credit_risk.held_out_evaluation.m53_contract import (
    HANDOFF_DIGEST,
    M2_RANKING_DIGEST,
    M2_RUN_ID,
    MANIFEST_M2_DIGEST,
    PRIMARY_ALIASES,
    RECIPE_HANDOFF_VERSION,
    SEED,
    IntegrityFailure,
    ScientificStop,
)
from credit_risk.held_out_evaluation.m53_io import load_json, sha256_path


def load_and_validate_handoff(
    *,
    handoff_path: Path,
    sidecar_path: Path,
    manifest_path: Path,
    expected_handoff: str = HANDOFF_DIGEST,
    expected_manifest: str = MANIFEST_M2_DIGEST,
) -> dict[str, Any]:
    handoff = load_json(handoff_path)
    sidecar = sidecar_path.read_text(encoding="utf-8").strip()
    manifest = load_json(manifest_path)
    try:
        validate_corrected_manifest(manifest, expected_digest=expected_manifest)
    except ManifestIntegrityError as exc:
        raise IntegrityFailure("corrected M2 manifest failed digest validation") from exc
    ranking = str((handoff.get("provenance") or {}).get("corrected_ranking_digest") or "")
    if ranking != M2_RANKING_DIGEST:
        raise IntegrityFailure("handoff ranking digest does not match the pin")
    expectations = HandoffExpectations(
        run_id=M2_RUN_ID,
        handoff_version=RECIPE_HANDOFF_VERSION,
        expected_digest=expected_handoff,
        manifest_digest=expected_manifest,
        ranking_digest=M2_RANKING_DIGEST,
        recipes=recipe_expectations(),
    )
    try:
        validated = validate_handoff(handoff, sidecar=sidecar, expectations=expectations)
    except (IdentityError, IntegrityError) as exc:
        raise IntegrityFailure("recipe handoff failed digest validation") from exc
    selected = {}
    for alias in PRIMARY_ALIASES:
        recipe = source_recipe(alias)
        consume_recipe_settings(recipe)
        selected[alias] = {
            "alias": alias,
            "settings_digest": recipe["settings_digest"],
            "family": recipe["family"],
            "specification": recipe["specification"],
            "seed": recipe["seed"],
        }
        if int(recipe["seed"]) != SEED:
            raise IntegrityFailure("recipe seed does not match the frozen seed")
    if validated.mapping_solver != "profiled_scalar_root":
        raise IntegrityFailure("mapping solver is not the frozen M2.6 root")
    return {
        "handoff_digest": validated.digest,
        "manifest_digest": expected_manifest,
        "recipes": selected,
        "shared_settings": handoff.get("shared_settings"),
        "file_sha256": sha256_path(handoff_path),
    }


def lineage_for(run_id: str) -> DataLineage:
    return DataLineage(run_id=run_id)


def fit_base(
    *,
    alias: str,
    lineage: DataLineage,
    update_year: int,
    keys: Sequence[KeyRow],
    predictors: Sequence[Mapping[str, str]],
    labels: Sequence[int],
) -> Any:
    if alias not in PRIMARY_ALIASES:
        raise IntegrityFailure("recipe is not a locked primary alias")
    if len(set(labels)) < 2:
        raise StatisticalFitError(
            "one_class",
            (
                ("window_validated", "true"),
                ("class_support", "single_class"),
                ("n_events", str(sum(labels))),
                ("n_negatives", str(len(labels) - sum(labels))),
            ),
        )
    recipe = bind_recipe_to_lineage(source_recipe(alias), lineage)
    try:
        fitted = fit_recipe(
            recipe,
            keys,
            predictors,
            labels,
            lineage=lineage,
            update_year=update_year,
        )
    except StatisticalFitError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ScientificStop("base fit failed") from exc
    return fitted


def score_base(fitted: Any, keys: Sequence[KeyRow], predictors: Sequence[Mapping[str, str]]) -> tuple[float, ...]:
    return emit_margins(fitted, keys, predictors, expected_keys=keys)


def fit_mapping(margins: Sequence[float], labels: Sequence[int], *, base_ref: str, role: str) -> dict[str, Any]:
    try:
        result = fit_authorized_mapping(
            base_ref=base_ref,
            margins=margins,
            labels=labels,
            window_digest=role,
            role=role,
        )
    except StatisticalFitError:
        raise
    except (MappingSolveError, CalibrationFitError) as exc:
        reason = getattr(exc, "reason", "unclassified_mapping_failure")
        if reason in STATISTICAL_CALIBRATION_FAILURES:
            raise StatisticalFitError(reason, (("mapping_reason", reason),)) from exc
        raise ScientificStop("mapping fit failed") from exc
    return {
        "intercept": result.intercept,
        "slope": result.slope,
        "mapping_ref": result.mapping_ref,
        "solver": result.solver,
    }


def apply_mapping(margin: float, intercept: float, slope: float) -> float:
    return mapped_probability(margin, intercept, slope)


def base_ref_of(fitted: Any) -> str:
    from credit_risk.predictive_benchmark.m21_estimator import fitted_raw_fit_ref

    return fitted_raw_fit_ref(fitted).base.token


_ = json
_ = fit_primary_logistic
