"""LightGBM base model for the ten M1 predictors. Training-only fit, raw margins."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np

from credit_risk.analytical_dataset.m13_access import FittingBatch, KeyRow
from credit_risk.analytical_dataset.m13_contract import PREDICTOR_FIELDS
from credit_risk.predictive_benchmark.m21_access import BenchmarkAccess, fitting_target
from credit_risk.predictive_benchmark.m21_estimator import (
    EstimatorContractError,
    validate_estimator_matrix,
    validate_margins,
)
from credit_risk.predictive_benchmark.m21_identity import (
    CandidateIdentity,
    DataLineage,
    UpdateFitRef,
    VersionedSettings,
    make_artifact_ref,
    validate_family_specification,
)
from credit_risk.predictive_benchmark.m23_lightgbm_features import (
    DISABLED_RULE,
    MEDIAN_FALLBACK_RULE,
    NATIVE_MISSING_RULE,
    NO_CLIP_RULE,
    ONE_HOT_RULE,
    LightGBMContractError,
    PreprocessingState,
    fit_preprocessing,
    parse_validated_rows,
    preprocessing_payload,
    resolve_term_products,
    training_design,
    transform_parsed_rows,
)

PIPELINE_VERSION = "m2.3-lightgbm-v1"
SETTINGS_VERSION = "m2.3-lightgbm-settings-v1"
FAMILY = "lightgbm"
SPECIFICATION = "lightgbm"
OBJECTIVE = "binary"
BOOSTING = "gbdt"
SIGMOID = 1.0
NUM_THREADS = 1
DEVICE_TYPE = "cpu"
BAGGING_FRACTION = 1.0
BAGGING_FREQ = 0
FEATURE_FRACTION = 1.0
MAX_BIN = 255
DETERMINISTIC = True
FORCE_COL_WISE = True
ZERO_AS_MISSING = False
USE_MISSING = True
FEATURE_PRE_FILTER = False
IS_UNBALANCE = False
SCALE_POS_WEIGHT = 1.0
METRIC = "None"
PACKAGE_NAME = "lightgbm"


class LightGBMFitError(RuntimeError):
    """Failed LightGBM fit after valid inputs. Messages never include row contents."""


class LightGBMDependencyError(RuntimeError):
    """Native LightGBM import or runtime failure."""


def lightgbm_version() -> str:
    version = getattr(lgb, "__version__", "")
    if not str(version).strip():
        raise LightGBMDependencyError("LightGBM package version is unavailable")
    return str(version)


@dataclass(frozen=True)
class LightGBMSettings:
    num_leaves: int
    max_depth: int
    min_data_in_leaf: int
    lambda_l2: float
    num_boost_round: int
    learning_rate: float
    seed: int
    term_vocabulary: str | tuple[int, ...] | Sequence[int]

    def __post_init__(self) -> None:
        if not isinstance(self.num_leaves, int) or isinstance(self.num_leaves, bool) or self.num_leaves < 2:
            raise LightGBMContractError("num_leaves must be an integer of at least 2")
        if not isinstance(self.max_depth, int) or isinstance(self.max_depth, bool) or self.max_depth < 1:
            raise LightGBMContractError("max_depth must be a positive integer")
        if self.num_leaves > 2 ** self.max_depth:
            raise LightGBMContractError("num_leaves exceeds the declared depth budget")
        if (
            not isinstance(self.min_data_in_leaf, int)
            or isinstance(self.min_data_in_leaf, bool)
            or self.min_data_in_leaf < 1
        ):
            raise LightGBMContractError("min_data_in_leaf must be a positive integer")
        if not math.isfinite(float(self.lambda_l2)) or float(self.lambda_l2) < 0.0:
            raise LightGBMContractError("lambda_l2 must be finite and nonnegative")
        if (
            not isinstance(self.num_boost_round, int)
            or isinstance(self.num_boost_round, bool)
            or self.num_boost_round < 1
        ):
            raise LightGBMContractError("num_boost_round must be a positive integer")
        if not math.isfinite(float(self.learning_rate)) or float(self.learning_rate) <= 0.0:
            raise LightGBMContractError("learning_rate must be positive and finite")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise LightGBMContractError("seed must be an integer")
        products = resolve_term_products(self.term_vocabulary)
        object.__setattr__(self, "lambda_l2", float(self.lambda_l2))
        object.__setattr__(self, "learning_rate", float(self.learning_rate))
        object.__setattr__(self, "term_vocabulary", products)

    def as_mapping(self) -> dict[str, str]:
        products = resolve_term_products(self.term_vocabulary)
        return {
            "bagging_fraction": repr(BAGGING_FRACTION),
            "bagging_freq": str(BAGGING_FREQ),
            "boosting": BOOSTING,
            "clip_rule": NO_CLIP_RULE,
            "deterministic": "true" if DETERMINISTIC else "false",
            "device_type": DEVICE_TYPE,
            "disabled_rule": DISABLED_RULE,
            "early_stopping": "none",
            "feature_fraction": repr(FEATURE_FRACTION),
            "feature_pre_filter": "false" if not FEATURE_PRE_FILTER else "true",
            "force_col_wise": "true" if FORCE_COL_WISE else "false",
            "is_unbalance": "false" if not IS_UNBALANCE else "true",
            "lambda_l2": repr(float(self.lambda_l2)),
            "learning_rate": repr(float(self.learning_rate)),
            "max_bin": str(MAX_BIN),
            "max_depth": str(self.max_depth),
            "median_fallback_rule": MEDIAN_FALLBACK_RULE,
            "metric": METRIC,
            "min_data_in_leaf": str(self.min_data_in_leaf),
            "native_missing_rule": NATIVE_MISSING_RULE,
            "num_boost_round": str(self.num_boost_round),
            "num_leaves": str(self.num_leaves),
            "num_threads": str(NUM_THREADS),
            "objective": OBJECTIVE,
            "one_hot_rule": ONE_HOT_RULE,
            "pipeline_version": PIPELINE_VERSION,
            "scale_pos_weight": repr(SCALE_POS_WEIGHT),
            "seed": str(self.seed),
            "sigmoid": repr(SIGMOID),
            "term_products": ",".join(str(item) for item in products),
            "use_missing": "true" if USE_MISSING else "false",
            "weights": "none",
            "zero_as_missing": "false" if not ZERO_AS_MISSING else "true",
        }

    def versioned(self) -> VersionedSettings:
        return VersionedSettings.from_mapping(SETTINGS_VERSION, self.as_mapping())

    def booster_params(self) -> dict[str, Any]:
        return {
            "objective": OBJECTIVE,
            "metric": METRIC,
            "boosting": BOOSTING,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_data_in_leaf": self.min_data_in_leaf,
            "lambda_l2": float(self.lambda_l2),
            "learning_rate": float(self.learning_rate),
            "seed": self.seed,
            "feature_fraction_seed": self.seed,
            "bagging_seed": self.seed,
            "data_random_seed": self.seed,
            "deterministic": DETERMINISTIC,
            "force_col_wise": FORCE_COL_WISE,
            "num_threads": NUM_THREADS,
            "device_type": DEVICE_TYPE,
            "bagging_fraction": BAGGING_FRACTION,
            "bagging_freq": BAGGING_FREQ,
            "feature_fraction": FEATURE_FRACTION,
            "max_bin": MAX_BIN,
            "verbosity": -1,
            "sigmoid": SIGMOID,
            "is_unbalance": IS_UNBALANCE,
            "scale_pos_weight": SCALE_POS_WEIGHT,
            "feature_pre_filter": FEATURE_PRE_FILTER,
            "zero_as_missing": ZERO_AS_MISSING,
            "use_missing": USE_MISSING,
        }


def _require_target(target: Sequence[Any], n_rows: int) -> tuple[int, ...]:
    if target is None:
        raise LightGBMContractError("fitting target is missing")
    if len(target) != n_rows:
        raise LightGBMContractError("fitting target is not aligned with keys")
    labels: list[int] = []
    for item in target:
        if item not in {0, 1}:
            raise LightGBMContractError("fitting target must be a resolved binary label")
        labels.append(int(item))
    if not labels:
        raise LightGBMContractError("fitting target is empty")
    if set(labels) != {0, 1}:
        raise LightGBMContractError("fitting target does not contain both classes")
    return tuple(labels)


def _train_booster(
    design: np.ndarray,
    labels: Sequence[int],
    settings: LightGBMSettings,
    feature_names: Sequence[str],
) -> tuple[lgb.Booster, dict[str, Any]]:
    params = settings.booster_params()
    dataset_params = {
        "verbosity": -1,
        "feature_pre_filter": FEATURE_PRE_FILTER,
        "max_bin": MAX_BIN,
        "min_data_in_leaf": settings.min_data_in_leaf,
        "data_random_seed": settings.seed,
        "feature_pre_filter_seed": settings.seed,
    }
    try:
        train_set = lgb.Dataset(
            np.array(design, dtype=np.float64, copy=True),
            label=np.asarray(labels, dtype=np.float64),
            feature_name=list(feature_names),
            params=dataset_params,
            free_raw_data=False,
        )
        booster = lgb.train(
            params,
            train_set,
            num_boost_round=settings.num_boost_round,
        )
    except LightGBMContractError:
        raise
    except Exception as exc:
        raise LightGBMFitError("LightGBM training failed") from exc
    requested = int(settings.num_boost_round)
    actual = int(booster.current_iteration())
    trees = int(booster.num_trees())
    if actual < 1 or trees < 1:
        raise LightGBMFitError("LightGBM training produced no fitted iterations")
    early_end = actual < requested
    diagnostics = {
        "requested_rounds": requested,
        "actual_iterations": actual,
        "num_trees": trees,
        "early_end": early_end,
        "early_end_reason": "exhausted_splits" if early_end else None,
        "training_failure": False,
        "effective_params": dict(booster.params),
        "package_name": PACKAGE_NAME,
        "package_version": lightgbm_version(),
    }
    return booster, diagnostics


class FittedLightGBM:
    """Immutable fitted LightGBM pipeline compatible with FittedBase."""

    def __init__(
        self,
        *,
        identity: CandidateIdentity,
        fit_ref: UpdateFitRef,
        preprocessing: PreprocessingState,
        booster: lgb.Booster,
        settings: LightGBMSettings,
        diagnostics: Mapping[str, Any],
        model_string: str,
    ) -> None:
        self._identity = identity
        self._fit_ref = fit_ref
        self._preprocessing = preprocessing
        self._booster = booster
        self._settings = settings
        self._diagnostics = dict(diagnostics)
        self._model_string = model_string
        self._learned_fingerprint = (
            self._identity.candidate_id,
            self._fit_ref.fit_token,
            self._model_string,
            tuple(self._preprocessing.column_names),
            tuple(self._preprocessing.training_column_names),
        )

    @property
    def identity(self) -> CandidateIdentity:
        return self._identity

    @property
    def fit_ref(self) -> UpdateFitRef:
        return self._fit_ref

    @property
    def preprocessing(self) -> PreprocessingState:
        return self._preprocessing

    @property
    def settings(self) -> LightGBMSettings:
        return self._settings

    @property
    def booster(self) -> lgb.Booster:
        return self._booster

    @property
    def column_names(self) -> tuple[str, ...]:
        return self._preprocessing.column_names

    @property
    def diagnostics(self) -> dict[str, Any]:
        return dict(self._diagnostics)

    def learned_fingerprint(self) -> tuple[Any, ...]:
        return self._learned_fingerprint

    def _validated_parsed(
        self,
        keys: Sequence[KeyRow],
        predictors: Sequence[Mapping[str, Any]],
    ) -> tuple[tuple[KeyRow, ...], tuple[dict[str, Any], ...]]:
        try:
            validated_keys, validated_predictors = validate_estimator_matrix(keys, predictors)
        except EstimatorContractError:
            raise
        return validated_keys, parse_validated_rows(validated_predictors)

    def transformed_design(
        self,
        keys: Sequence[KeyRow],
        predictors: Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        _keys, parsed = self._validated_parsed(keys, predictors)
        design, _diagnostics = transform_parsed_rows(parsed, self._preprocessing)
        return design

    def support_report(
        self,
        keys: Sequence[KeyRow],
        predictors: Sequence[Mapping[str, Any]],
    ) -> tuple[dict[str, Any], ...]:
        validated_keys, parsed = self._validated_parsed(keys, predictors)
        _design, diagnostics = transform_parsed_rows(parsed, self._preprocessing)
        report = []
        for key, item in zip(validated_keys, diagnostics, strict=True):
            report.append(
                {
                    "loan_identifier": key.loan_identifier,
                    "decision_month": key.decision_month,
                    "missing": dict(item["missing"]),
                    "support_excursion": dict(item["support_excursion"]),
                    "fallback": dict(item["fallback"]),
                }
            )
        return tuple(report)

    def raw_booster_scores(
        self,
        keys: Sequence[KeyRow],
        predictors: Sequence[Mapping[str, Any]],
    ) -> tuple[float, ...]:
        design = self.transformed_design(keys, predictors)
        model_design = training_design(design, self._preprocessing)
        raw = self._booster.predict(model_design, raw_score=True)
        values = np.asarray(raw, dtype=np.float64).reshape(-1)
        return tuple(float(value) for value in values)

    def predict_event_probabilities(
        self,
        keys: Sequence[KeyRow],
        predictors: Sequence[Mapping[str, Any]],
    ) -> tuple[float, ...]:
        design = self.transformed_design(keys, predictors)
        model_design = training_design(design, self._preprocessing)
        raw = self._booster.predict(model_design, raw_score=False)
        values = np.asarray(raw, dtype=np.float64).reshape(-1)
        return tuple(float(value) for value in values)

    def predict_margins(
        self,
        keys: Sequence[KeyRow],
        predictors: Sequence[Mapping[str, Any]],
    ) -> tuple[float, ...]:
        margins = self.raw_booster_scores(keys, predictors)
        try:
            validated = validate_margins(margins, len(keys))
        except EstimatorContractError as exc:
            raise LightGBMFitError(str(exc)) from exc
        if self._booster.model_to_string() != self._model_string:
            raise LightGBMFitError("scoring mutated the fitted LightGBM object")
        if self.learned_fingerprint() != self._learned_fingerprint:
            raise LightGBMFitError("scoring mutated the fitted LightGBM object")
        return validated


def fit_lightgbm(
    keys: Sequence[KeyRow],
    predictors: Sequence[Mapping[str, Any]],
    target: Sequence[Any],
    *,
    settings: LightGBMSettings,
    lineage: DataLineage,
    update_year: int,
) -> FittedLightGBM:
    family, spec = validate_family_specification(FAMILY, SPECIFICATION)
    if not isinstance(settings, LightGBMSettings):
        raise LightGBMContractError("LightGBM settings are required")
    try:
        validated_keys, validated_predictors = validate_estimator_matrix(
            keys, predictors, labels=list(target) if target is not None else None
        )
    except EstimatorContractError as exc:
        raise LightGBMContractError(str(exc)) from exc
    labels = _require_target(target, len(validated_keys))
    parsed = parse_validated_rows(validated_predictors)
    products = resolve_term_products(settings.term_vocabulary)
    identity = CandidateIdentity(
        family=family,
        specification=spec,
        settings=settings.versioned(),
        seed=settings.seed,
        lineage=lineage,
    )
    preprocessing = fit_preprocessing(parsed, term_products=products)
    design, _diagnostics = transform_parsed_rows(parsed, preprocessing)
    model_design = training_design(design, preprocessing)
    booster, train_diagnostics = _train_booster(
        model_design,
        labels,
        settings,
        preprocessing.training_column_names,
    )
    payload = preprocessing_payload(preprocessing)
    model_string = booster.model_to_string()
    preprocessing_ref = make_artifact_ref(
        "preprocessing",
        identity.candidate_id,
        update_year,
        payload,
    )
    base_ref = make_artifact_ref(
        "base",
        identity.candidate_id,
        update_year,
        model_string,
        list(preprocessing.training_column_names),
        train_diagnostics["actual_iterations"],
        lightgbm_version(),
    )
    fit_ref = UpdateFitRef(
        lineage=lineage,
        candidate=identity,
        update_year=update_year,
        preprocessing=preprocessing_ref,
        base=base_ref,
        mapping_variant="raw",
        calibration_scenario="resolved_only",
        mapping=None,
    )
    diagnostics = {
        "pipeline_version": PIPELINE_VERSION,
        "n_training_rows": len(validated_keys),
        "event_count": int(sum(labels)),
        "prevalence": float(sum(labels) / len(labels)),
        "column_names": list(preprocessing.column_names),
        "training_column_names": list(preprocessing.training_column_names),
        "preprocessing": payload,
        "predictor_fields": list(PREDICTOR_FIELDS),
        "settings": settings.as_mapping(),
        "update_year": update_year,
        "lineage": identity.lineage.as_key(),
        **train_diagnostics,
    }
    return FittedLightGBM(
        identity=identity,
        fit_ref=fit_ref,
        preprocessing=preprocessing,
        booster=booster,
        settings=settings,
        diagnostics=diagnostics,
        model_string=model_string,
    )


def fit_lightgbm_from_training(
    access: BenchmarkAccess,
    update_year: int,
    *,
    settings: LightGBMSettings,
) -> FittedLightGBM:
    if not isinstance(access, BenchmarkAccess):
        raise LightGBMContractError("LightGBM fitting requires M2 benchmark access")
    batch = access.training(update_year)
    if not isinstance(batch, FittingBatch) or batch.operation != "training":
        raise LightGBMContractError("LightGBM fitting requires the training route")
    target = fitting_target(batch)
    return fit_lightgbm(
        batch.keys,
        batch.predictors,
        target,
        settings=settings,
        lineage=access.lineage,
        update_year=update_year,
    )
