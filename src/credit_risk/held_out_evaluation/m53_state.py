"""Real F/C/R maintenance state using M2.6 fits and M3 joint transitions."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from credit_risk.analytical_dataset.m13_access import KeyRow
from credit_risk.predictive_benchmark.m21_estimator import fitted_raw_fit_ref
from credit_risk.predictive_benchmark.m21_identity import DataLineage
from credit_risk.temporal_robustness.m32_fit import StatisticalFitError
from credit_risk.held_out_evaluation.m51_contract import IntegrityError, require_finite_margin, require_saved_probability
from credit_risk.held_out_evaluation.m53_contract import PRIMARY_ALIASES, IntegrityFailure, ScientificStop, digest_payload
from credit_risk.held_out_evaluation.m53_fit import apply_mapping, base_ref_of, fit_base, fit_mapping, score_base


@dataclass
class ArmState:
    strategy: str
    fitted: Any
    intercept: float
    slope: float
    mapping_ref: str
    base_ref: str
    effective_update: int
    frozen: bool

    def score(self, keys: Sequence[KeyRow], predictors: Sequence[Mapping[str, str]]) -> tuple[tuple[float, float], ...]:
        margins = score_base(self.fitted, keys, predictors)
        scored = []
        for margin in margins:
            probability = apply_mapping(margin, self.intercept, self.slope)
            scored.append((require_finite_margin(margin), require_saved_probability(probability)))
        return tuple(scored)


@dataclass
class RecipeState:
    recipe: str
    launch_arm: ArmState
    frozen: ArmState
    recalibrated: ArmState
    retrained: ArmState
    last_valid_update: int
    gaps: list[dict[str, Any]] = field(default_factory=list)


def _arm_commitment(arm: ArmState) -> dict[str, Any]:
    fit_ref = fitted_raw_fit_ref(arm.fitted)
    return {
        "strategy": arm.strategy,
        "intercept": arm.intercept,
        "slope": arm.slope,
        "mapping_ref": arm.mapping_ref,
        "base_ref": arm.base_ref,
        "preprocessing_ref": fit_ref.preprocessing.token,
        "base_token": fit_ref.base.token,
        "fit_update_year": fit_ref.update_year,
        "effective_update": arm.effective_update,
        "frozen": arm.frozen,
        "mapping_variant": fit_ref.mapping_variant,
        "calibration_scenario": fit_ref.calibration_scenario,
    }


def state_commitment(state: RecipeState) -> dict[str, Any]:
    return {
        "recipe": state.recipe,
        "last_valid_update": state.last_valid_update,
        "gaps": list(state.gaps),
        "launch": _arm_commitment(state.launch_arm),
        "F": _arm_commitment(state.frozen),
        "C": _arm_commitment(state.recalibrated),
        "R": _arm_commitment(state.retrained),
    }


def state_digest(state: RecipeState) -> str:
    return digest_payload(state_commitment(state))


def freeze_state(state: RecipeState) -> RecipeState:
    return deepcopy(state)


def _arm(strategy: str, fitted: Any, mapping: Mapping[str, Any], *, update_year: int, frozen: bool) -> ArmState:
    return ArmState(
        strategy=strategy,
        fitted=fitted,
        intercept=float(mapping["intercept"]),
        slope=float(mapping["slope"]),
        mapping_ref=str(mapping["mapping_ref"]),
        base_ref=base_ref_of(fitted),
        effective_update=update_year,
        frozen=frozen,
    )


def initial_state(
    recipe: str,
    *,
    lineage: DataLineage,
    train_keys: Sequence[KeyRow],
    train_predictors: Sequence[Mapping[str, str]],
    train_labels: Sequence[int],
    cal_keys: Sequence[KeyRow],
    cal_predictors: Sequence[Mapping[str, str]],
    cal_labels: Sequence[int],
) -> RecipeState:
    if recipe not in PRIMARY_ALIASES:
        raise ScientificStop("recipe is not a locked primary alias")
    try:
        fitted = fit_base(
            alias=recipe,
            lineage=lineage,
            update_year=2019,
            keys=train_keys,
            predictors=train_predictors,
            labels=train_labels,
        )
        margins = score_base(fitted, cal_keys, cal_predictors)
        mapping = fit_mapping(margins, cal_labels, base_ref=base_ref_of(fitted), role=f"{recipe}-launch")
    except StatisticalFitError as exc:
        raise ScientificStop("unsupported launch leaves a declared gap") from exc
    arm_f = _arm("F", fitted, mapping, update_year=2019, frozen=True)
    arm_c = _arm("C", fitted, mapping, update_year=2019, frozen=True)
    arm_r = _arm("R", fitted, mapping, update_year=2019, frozen=True)
    return RecipeState(
        recipe=recipe,
        launch_arm=arm_f,
        frozen=arm_f,
        recalibrated=arm_c,
        retrained=arm_r,
        last_valid_update=2019,
    )


def apply_update(
    state: RecipeState,
    *,
    lineage: DataLineage,
    update_year: int,
    train_keys: Sequence[KeyRow],
    train_predictors: Sequence[Mapping[str, str]],
    train_labels: Sequence[int],
    cal_keys_c: Sequence[KeyRow],
    cal_keys_r: Sequence[KeyRow],
    cal_predictors: Sequence[Mapping[str, str]],
    cal_labels: Sequence[int],
    mapping_fitter=None,
    base_fitter=None,
) -> RecipeState:
    state = freeze_state(state)
    if update_year <= 2019:
        raise IntegrityError("launch year is not an update")
    if tuple((k.loan_identifier, k.decision_month) for k in cal_keys_c) != tuple(
        (k.loan_identifier, k.decision_month) for k in cal_keys_r
    ):
        raise IntegrityError("C and R calibration keys must be identical")
    if len(set(train_labels)) < 2:
        state.gaps.append(
            {
                "update_year": update_year,
                "cause": "proven_single_class_R_training",
                "retry": "next_january",
            }
        )
        return state
    try:
        if base_fitter is None:
            retrained = fit_base(
                alias=state.recipe,
                lineage=lineage,
                update_year=update_year,
                keys=train_keys,
                predictors=train_predictors,
                labels=train_labels,
            )
        else:
            retrained = base_fitter(
                alias=state.recipe,
                lineage=lineage,
                update_year=update_year,
                keys=train_keys,
                predictors=train_predictors,
                labels=train_labels,
            )
        original_margins = score_base(state.launch_arm.fitted, cal_keys_c, cal_predictors)
        retrained_margins = score_base(retrained, cal_keys_r, cal_predictors)
        if mapping_fitter is None:
            mapping_c = fit_mapping(
                original_margins,
                cal_labels,
                base_ref=state.launch_arm.base_ref,
                role=f"{state.recipe}-C-{update_year}",
            )
            mapping_r = fit_mapping(
                retrained_margins,
                cal_labels,
                base_ref=base_ref_of(retrained),
                role=f"{state.recipe}-R-{update_year}",
            )
        else:
            mapping_c = mapping_fitter(original_margins, cal_labels, role="C")
            mapping_r = mapping_fitter(retrained_margins, cal_labels, role="R")
    except StatisticalFitError as exc:
        if exc.reason == "one_class":
            cause = "proven_single_class_R_training"
        else:
            cause = "recognized_calibration_failure"
        state.gaps.append({"update_year": update_year, "cause": cause, "retry": "next_january"})
        return state
    state.recalibrated = _arm("C", state.launch_arm.fitted, mapping_c, update_year=update_year, frozen=True)
    state.retrained = _arm("R", retrained, mapping_r, update_year=update_year, frozen=False)
    state.frozen = state.launch_arm
    state.last_valid_update = update_year
    return state


def score_arms(state: RecipeState, keys: Sequence[KeyRow], predictors: Sequence[Mapping[str, str]]) -> dict[str, tuple[tuple[float, float], ...]]:
    scored = {
        "F": state.frozen.score(keys, predictors),
        "C": state.recalibrated.score(keys, predictors),
        "R": state.retrained.score(keys, predictors),
    }
    if any(margin_f != margin_c for (margin_f, _), (margin_c, _) in zip(scored["F"], scored["C"], strict=True)):
        raise IntegrityError("F and C margins must remain identical")
    return scored


def launch_equality(scored: Mapping[str, Sequence[tuple[float, float]]]) -> None:
    if not (scored["F"] == scored["C"] == scored["R"]):
        raise IntegrityError("launch-year F/C/R predictions must be identical")


def require_year_state(state: RecipeState, *, recipe: str, year: int) -> None:
    if state.recipe != recipe:
        raise IntegrityFailure("scoring state recipe does not match the request")
    if year == 2019:
        if state.last_valid_update != 2019:
            raise IntegrityFailure("launch-year scoring requires the 2019 accepted state")
        return
    if state.last_valid_update > year:
        raise IntegrityFailure("scoring state is later than the requested year")
    if state.frozen.effective_update != 2019:
        raise IntegrityFailure("frozen arm is not the launch state")
    if state.recalibrated.effective_update != state.last_valid_update:
        raise IntegrityFailure("recalibrated arm does not match the accepted update")
    if state.retrained.effective_update != state.last_valid_update:
        raise IntegrityFailure("retrained arm does not match the accepted update")
    if state.last_valid_update < year and not any(
        int(gap.get("update_year") or 0) == year for gap in state.gaps
    ):
        raise IntegrityFailure("wrong-year state assigned after launch")
