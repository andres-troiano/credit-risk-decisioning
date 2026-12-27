"""Fit frozen M2 recipes and the corrected primary mapping on authorized inputs."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from credit_risk.analytical_dataset.m13_access import KeyRow
from credit_risk.predictive_benchmark.m21_estimator import emit_margins, fitted_raw_fit_ref
from credit_risk.predictive_benchmark.m21_identity import DataLineage, digest_payload
from credit_risk.predictive_benchmark.m24_calibration import CalibrationFitError, apply_primary_mapping
from credit_risk.predictive_benchmark.m24_calibration_fit import MappingFit
from credit_risk.predictive_benchmark.m25_fitted import FittedStateError, fit_recipe
from credit_risk.predictive_benchmark.m25_benchmark import INTEGRITY_FIT_ERRORS, STATISTICAL_FIT_ERRORS
from credit_risk.predictive_benchmark.m26_calibration_fit import MappingSolveError, fit_primary_logistic
from credit_risk.temporal_robustness.m31_contract import STATISTICAL_CALIBRATION_FAILURES
from credit_risk.temporal_robustness.m32_evidence import FrozenFittingInputs, mutable_fit_copy
from credit_risk.temporal_robustness.m32_recipes import RecipeError, bind_recipe_to_lineage, source_recipe


class FitError(Exception):
    """Safe fitting failure. Messages never include row contents."""


class IntegrityFitError(FitError):
    """Invalid inputs, identity or chronology. Fail closed."""


class StatisticalFitError(FitError):
    """Recognized statistical support failure with positive evidence."""

    def __init__(self, reason: str, evidence: tuple[tuple[str, str], ...]) -> None:
        self.reason = reason
        self.evidence = evidence
        super().__init__(reason)


class UnclassifiedFitError(FitError):
    """Generic or unclassified base-fit failure. Fail closed."""


BaseFitter = Callable[..., Any]
MappingFitter = Callable[..., MappingFit]


@dataclass(frozen=True)
class FittedBaseResult:
    fitted: Any
    preprocessing_ref: str
    base_ref: str
    fit_token: str
    recipe: dict[str, Any]


@dataclass(frozen=True)
class FittedMappingResult:
    intercept: float
    slope: float
    mapping_ref: str
    solver: str


def _refs_from_fitted(fitted: Any) -> tuple[str, str, str]:
    fit_ref = fitted_raw_fit_ref(fitted)
    return fit_ref.preprocessing.token, fit_ref.base.token, fit_ref.fit_token


def fit_authorized_base(
    *,
    alias: str,
    lineage: DataLineage,
    update_year: int,
    frozen: FrozenFittingInputs,
    support_evidence: tuple[tuple[str, str], ...],
    fitter: BaseFitter | None = None,
) -> FittedBaseResult:
    evidence = dict(support_evidence)
    if evidence.get("window_validated") != "true":
        raise IntegrityFitError("base fit requires a validated training window")
    if evidence.get("class_support") == "single_class":
        raise StatisticalFitError("one_class", support_evidence)
    recipe = bind_recipe_to_lineage(source_recipe(alias), lineage)
    keys, predictors, labels = mutable_fit_copy(frozen)
    try:
        if fitter is None:
            fitted = fit_recipe(
                recipe,
                keys,
                predictors,
                labels,
                lineage=lineage,
                update_year=update_year,
            )
        else:
            fitted = fitter(
                recipe,
                keys,
                predictors,
                labels,
                lineage=lineage,
                update_year=update_year,
            )
    except StatisticalFitError:
        raise
    except INTEGRITY_FIT_ERRORS as exc:
        raise IntegrityFitError(str(exc)) from exc
    except STATISTICAL_FIT_ERRORS as exc:
        raise UnclassifiedFitError(str(exc)) from exc
    except (RecipeError, FittedStateError) as exc:
        raise IntegrityFitError(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise UnclassifiedFitError(str(exc)) from exc
    preprocessing_ref, base_ref, fit_token = _refs_from_fitted(fitted)
    return FittedBaseResult(
        fitted=fitted,
        preprocessing_ref=preprocessing_ref,
        base_ref=base_ref,
        fit_token=fit_token,
        recipe=recipe,
    )


def score_margins(fitted: Any, keys: Sequence[KeyRow], predictors: Sequence[Mapping[str, str]]) -> tuple[float, ...]:
    return emit_margins(fitted, keys, predictors, expected_keys=keys)


def fit_authorized_mapping(
    *,
    base_ref: str,
    margins: Sequence[float],
    labels: Sequence[int],
    window_digest: str,
    role: str,
    mapper: MappingFitter | None = None,
) -> FittedMappingResult:
    try:
        fitted = fit_primary_logistic(margins, labels) if mapper is None else mapper(margins, labels)
    except MappingSolveError as exc:
        raise StatisticalFitError(exc.reason, (("mapping_reason", exc.reason),)) from exc
    except CalibrationFitError as exc:
        reason = getattr(exc, "reason", "unclassified_mapping_failure")
        if reason in STATISTICAL_CALIBRATION_FAILURES:
            raise StatisticalFitError(reason, (("mapping_reason", reason),)) from exc
        raise UnclassifiedFitError(str(exc)) from exc
    if fitted.slope <= 0.0:
        raise StatisticalFitError("nonpositive_slope", (("mapping_reason", "nonpositive_slope"),))
    mapping_ref = digest_payload(
        {
            "role": role,
            "base": base_ref,
            "window": window_digest,
            "intercept": fitted.intercept,
            "slope": fitted.slope,
            "solver": "profiled_scalar_root",
        }
    )
    return FittedMappingResult(
        intercept=float(fitted.intercept),
        slope=float(fitted.slope),
        mapping_ref=mapping_ref,
        solver="profiled_scalar_root",
    )


def mapped_probability(raw_margin: float, intercept: float, slope: float) -> float:
    return apply_primary_mapping(raw_margin, intercept, slope).predicted_probability


def direct_fresh_fit(
    *,
    alias: str,
    lineage: DataLineage,
    update_year: int,
    train: FrozenFittingInputs,
    cal_keys: Sequence[KeyRow],
    cal_predictors: Sequence[Mapping[str, str]],
    cal_labels: Sequence[int],
) -> dict[str, Any]:
    """Independent M2 fresh fit that bypasses M3 update logic."""
    support = (
        ("window_validated", "true"),
        ("class_support", "both_classes" if len(set(train.labels)) == 2 else "single_class"),
        ("n_events", str(sum(train.labels))),
        ("n_negatives", str(len(train.labels) - sum(train.labels))),
    )
    base = fit_authorized_base(
        alias=alias,
        lineage=lineage,
        update_year=update_year,
        frozen=train,
        support_evidence=support,
    )
    margins = score_margins(base.fitted, cal_keys, cal_predictors)
    mapping = fit_authorized_mapping(
        base_ref=base.base_ref,
        margins=margins,
        labels=cal_labels,
        window_digest="direct",
        role="direct",
    )
    return {"base": base, "margins": margins, "mapping": mapping}
