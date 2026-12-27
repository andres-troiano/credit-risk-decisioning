"""Stubbed M5 maintenance state. Mapping and fitting stay synthetic."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from credit_risk.held_out_evaluation.m51_contract import (
    ALIAS_FAMILY,
    ALIAS_SPECIFICATION,
    MAPPING_SETTINGS_VERSION,
    MAPPING_SOLVER,
    PRIMARY_ALIASES,
    SAFEGUARD_VERSION,
    SEED,
    STRATEGIES,
    StateError,
    digest_payload,
    require_finite_margin,
    require_saved_probability,
    safeguard_probability,
)


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


@dataclass(frozen=True)
class StubMapping:
    intercept: float
    slope: float
    fingerprint: str
    score_fingerprint: str
    settings_version: str = MAPPING_SETTINGS_VERSION
    solver: str = MAPPING_SOLVER

    def apply(self, margin: float) -> float:
        if self.slope <= 0:
            raise StateError("mapping slope is not positive")
        return safeguard_probability(_sigmoid(self.intercept + self.slope * margin))


@dataclass(frozen=True)
class StubPipeline:
    recipe: str
    update_year: int
    fingerprint: str
    frozen: bool

    def margin(self, predictors: Mapping[str, Any], recipe: str) -> float:
        fico = float(predictors.get("classic_fico") or 700)
        rate = float(predictors.get("contractual_rate") or 4)
        raw = (720.0 - fico) / 80.0 + (rate - 4.0) / 3.0
        if recipe == "WOE-01":
            raw = raw * 0.9
        if recipe == "LGB-04":
            raw = raw * 1.1
        if not self.frozen:
            raw = raw + 0.01 * (self.update_year - 2019)
        return require_finite_margin(raw)


@dataclass
class ArmState:
    strategy: str
    pipeline: StubPipeline
    mapping: StubMapping
    effective_update: int

    def score(self, predictors: Mapping[str, Any]) -> tuple[float, float]:
        if self.strategy == "C" and self.pipeline.fingerprint != self.mapping.score_fingerprint:
            raise StateError("C mapping is not bound to the original margin")
        if self.strategy == "R" and self.pipeline.fingerprint != self.mapping.score_fingerprint:
            raise StateError("stale mapping cannot score a new retrained margin")
        if self.strategy == "F" and not self.pipeline.frozen:
            raise StateError("frozen pipeline is not immutable")
        margin = self.pipeline.margin(predictors, self.pipeline.recipe)
        probability = require_saved_probability(self.mapping.apply(margin))
        return margin, probability


@dataclass
class RecipeState:
    recipe: str
    launch_pipeline: StubPipeline
    launch_mapping: StubMapping
    frozen: ArmState
    recalibrated: ArmState
    retrained: ArmState
    last_valid_update: int
    gaps: list[str] = field(default_factory=list)
    carry_forwards: list[dict[str, Any]] = field(default_factory=list)


def _fit_mapping(
    margins: Sequence[float],
    labels: Sequence[int],
    *,
    score_fingerprint: str,
    fail: bool = False,
) -> StubMapping:
    if fail:
        raise StateError("recognized statistical calibration failure")
    if len(margins) != len(labels) or not margins:
        raise StateError("calibration inputs are incomplete")
    if len(set(labels)) < 2:
        raise StateError("recognized statistical calibration failure")
    # Deterministic stub: intercept from prevalence, positive slope.
    prevalence = sum(labels) / len(labels)
    prevalence = min(max(prevalence, 1e-6), 1 - 1e-6)
    intercept = math.log(prevalence / (1.0 - prevalence))
    slope = 1.0
    fingerprint = digest_payload(
        {
            "intercept": intercept,
            "slope": slope,
            "score": score_fingerprint,
            "settings": MAPPING_SETTINGS_VERSION,
            "solver": MAPPING_SOLVER,
            "seed": SEED,
        }
    )
    return StubMapping(
        intercept=intercept,
        slope=slope,
        fingerprint=fingerprint,
        score_fingerprint=score_fingerprint,
    )


def _pipeline(recipe: str, update_year: int, *, frozen: bool) -> StubPipeline:
    fingerprint = digest_payload(
        {
            "recipe": recipe,
            "update_year": 2019 if frozen else update_year,
            "seed": SEED,
            "frozen": frozen,
            "family": ALIAS_FAMILY[recipe],
            "specification": ALIAS_SPECIFICATION[recipe],
        }
    )
    return StubPipeline(
        recipe=recipe,
        update_year=2019 if frozen else update_year,
        fingerprint=fingerprint,
        frozen=frozen,
    )


def initial_state(
    recipe: str,
    *,
    launch_margins: Sequence[float],
    launch_labels: Sequence[int],
    fail_launch: bool = False,
) -> RecipeState:
    if recipe not in PRIMARY_ALIASES:
        raise StateError("recipe is not a locked primary alias")
    if fail_launch:
        raise StateError("unsupported launch leaves a declared gap")
    pipeline = _pipeline(recipe, 2019, frozen=True)
    mapping = _fit_mapping(
        launch_margins, launch_labels, score_fingerprint=pipeline.fingerprint
    )
    arm = ArmState(strategy="F", pipeline=pipeline, mapping=mapping, effective_update=2019)
    return RecipeState(
        recipe=recipe,
        launch_pipeline=pipeline,
        launch_mapping=mapping,
        frozen=arm,
        recalibrated=ArmState(
            strategy="C", pipeline=pipeline, mapping=mapping, effective_update=2019
        ),
        retrained=ArmState(
            strategy="R", pipeline=pipeline, mapping=mapping, effective_update=2019
        ),
        last_valid_update=2019,
    )


def _single_class(labels: Sequence[int]) -> bool:
    return bool(labels) and len(set(labels)) < 2


def apply_update(
    state: RecipeState,
    *,
    update_year: int,
    train_labels: Sequence[int],
    cal_margins_original: Sequence[float],
    cal_margins_retrained: Sequence[float],
    cal_labels: Sequence[int],
    cal_keys_c: Sequence[str],
    cal_keys_r: Sequence[str],
    fail_c: bool = False,
    fail_r: bool = False,
    incomplete_evidence: bool = False,
    base_failure: bool = False,
    chronology_failure: bool = False,
    resource_failure: bool = False,
    unknown_failure: bool = False,
) -> RecipeState:
    if update_year == 2019:
        raise StateError("launch is not a post-launch update")
    if incomplete_evidence:
        raise StateError("incomplete evidence fails closed")
    if chronology_failure:
        raise StateError("chronology failure fails closed")
    if resource_failure:
        raise StateError("resource failure fails closed")
    if unknown_failure:
        raise StateError("unknown failure fails closed")
    if base_failure:
        raise StateError("base fit failure fails closed")
    if tuple(cal_keys_c) != tuple(cal_keys_r):
        raise StateError("C and R calibration keys must be identical")
    if len(cal_labels) != len(cal_margins_original) or len(cal_labels) != len(cal_margins_retrained):
        raise StateError("calibration labels do not match margins")

    recognized = False
    cause = ""
    if _single_class(train_labels):
        recognized = True
        cause = "proven_single_class_R_training"
    try:
        new_c_mapping = None if recognized else _fit_mapping(
            cal_margins_original,
            cal_labels,
            score_fingerprint=state.launch_pipeline.fingerprint,
            fail=fail_c,
        )
        retrained_pipeline = _pipeline(state.recipe, update_year, frozen=False)
        new_r_mapping = None if recognized else _fit_mapping(
            cal_margins_retrained,
            cal_labels,
            score_fingerprint=retrained_pipeline.fingerprint,
            fail=fail_r,
        )
    except StateError as exc:
        if "recognized statistical calibration failure" in str(exc) or fail_c or fail_r:
            recognized = True
            cause = cause or "recognized_calibration_failure"
            new_c_mapping = None
            new_r_mapping = None
            retrained_pipeline = state.retrained.pipeline
        else:
            raise

    if recognized:
        carried = RecipeState(
            recipe=state.recipe,
            launch_pipeline=state.launch_pipeline,
            launch_mapping=state.launch_mapping,
            frozen=state.frozen,
            recalibrated=state.recalibrated,
            retrained=state.retrained,
            last_valid_update=state.last_valid_update,
            gaps=list(state.gaps),
            carry_forwards=list(state.carry_forwards)
            + [{"update_year": update_year, "cause": cause, "retry": "next_january"}],
        )
        return carried

    assert new_c_mapping is not None and new_r_mapping is not None
    return RecipeState(
        recipe=state.recipe,
        launch_pipeline=state.launch_pipeline,
        launch_mapping=state.launch_mapping,
        frozen=state.frozen,
        recalibrated=ArmState(
            strategy="C",
            pipeline=state.launch_pipeline,
            mapping=new_c_mapping,
            effective_update=update_year,
        ),
        retrained=ArmState(
            strategy="R",
            pipeline=retrained_pipeline,
            mapping=new_r_mapping,
            effective_update=update_year,
        ),
        last_valid_update=update_year,
        gaps=list(state.gaps),
        carry_forwards=list(state.carry_forwards),
    )


def score_arms(
    state: RecipeState,
    predictors: Sequence[Mapping[str, Any]],
) -> dict[str, list[tuple[float, float]]]:
    scored: dict[str, list[tuple[float, float]]] = {arm: [] for arm in STRATEGIES}
    arms = {"F": state.frozen, "C": state.recalibrated, "R": state.retrained}
    for row in predictors:
        for name, arm in arms.items():
            scored[name].append(arm.score(row))
    return scored


def launch_equality(scored: Mapping[str, Sequence[tuple[float, float]]]) -> None:
    if not (scored["F"] == scored["C"] == scored["R"]):
        raise StateError("launch-year F/C/R predictions must be identical")


def diagnostic_unavailable_does_not_change_prediction(
    probability: float,
    diagnostic_available: bool,
) -> float:
    _ = diagnostic_available
    return require_saved_probability(probability)
