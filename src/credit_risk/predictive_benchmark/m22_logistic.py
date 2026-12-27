"""Linear and spline logistic pipelines for the ten M1 predictors."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

import numpy as np

from credit_risk.analytical_dataset.m13_access import KeyRow
from credit_risk.analytical_dataset.m13_contract import PREDICTOR_FIELDS
from credit_risk.predictive_benchmark.m21_estimator import EstimatorContractError, validate_estimator_matrix
from credit_risk.predictive_benchmark.m21_identity import (
    CandidateIdentity,
    DataLineage,
    UpdateFitRef,
    VersionedSettings,
    make_artifact_ref,
    validate_family_specification,
)
from credit_risk.predictive_benchmark.m22_logit import (
    DEFAULT_MAX_ITER,
    DEFAULT_TOL,
    HELPER_VERSION,
    PENALTY_CONVENTION,
    SOLVER_NAME,
    LogitFit,
    LogitInputError,
    LogitOptimizationError,
    fit_logit,
)

PIPELINE_VERSION = "m2.2-logistic-v1"
SETTINGS_VERSION = "m2.2-logistic-settings-v1"
FAMILY = "logistic"
SPECIFICATIONS: tuple[str, ...] = ("linear", "spline")
DEFAULT_L2 = 1.0
QUANTILE_METHOD = "linear"
KNOT_QUANTILES: tuple[float, ...] = (0.05, 0.275, 0.50, 0.725, 0.95)
CONTINUOUS_FIELDS: tuple[str, ...] = (
    "classic_fico",
    "original_ltv",
    "original_dti",
    "log_original_principal",
    "contractual_rate",
)
CONTINUOUS_SOURCE_FIELDS: dict[str, str] = {
    "classic_fico": "classic_fico",
    "original_ltv": "original_ltv",
    "original_dti": "original_dti",
    "log_original_principal": "original_principal",
    "contractual_rate": "contractual_rate",
}
TERM_PRODUCTS_EXPANDED: tuple[int, ...] = (120, 180, 240, 300, 360)
TERM_PRODUCTS_CORE: tuple[int, ...] = (180, 240, 360)
PURPOSE_LEVELS: tuple[str, ...] = ("P", "C", "N", "R", "missing")
OCCUPANCY_LEVELS: tuple[str, ...] = ("P", "I", "S", "missing")
BORROWER_LEVELS: tuple[str, ...] = ("one", "multiple", "missing")
AGE_BANDS: tuple[str, ...] = ("0", "1", "2-6", "7-12", "13+", "missing")
SCALE_RULE = "population_std_ddof0_of_centered_observed_training_basis"
CENTER_RULE = "basis_value_at_observed_training_median"
CLIP_RULE = "clip_valid_continuous_term_to_observed_training_range_before_basis"
MISSING_RULE = "zero_continuous_contribution_plus_unscaled_missing_indicator"
UNSUPPORTED_RULE = "unsupported_columns_forced_to_zero_coefficient"
KNOT_REDUCTION_RULE = (
    "unique_observed_lt_3_or_unique_quantiles_lt_3_reduce_to_linear_or_constant"
)
RCS_NORMALIZATION = "harrell_divided_by_outer_knot_span_squared"
ZERO_SCALE_RULE = "zero_scale_emits_zero_column"


class LogisticContractError(ValueError):
    """Safe logistic-pipeline failure. Messages never include row contents."""


class LogisticFitError(RuntimeError):
    """Failed logistic fit after valid inputs. Messages never include row contents."""


def _blank(value: Any) -> bool:
    return value is None or str(value).strip() == ""


def _token(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _parse_int_token(token: str) -> int | None:
    if token.startswith("-"):
        digits = token[1:]
        if digits.isdigit():
            return -int(digits)
        return None
    if token.isdigit():
        return int(token)
    return None


def _parse_decimal_token(token: str) -> float | None:
    try:
        value = Decimal(token.replace(",", ""))
    except (InvalidOperation, ValueError):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def age_band(age: int) -> str:
    if age == 0:
        return "0"
    if age == 1:
        return "1"
    if 2 <= age <= 6:
        return "2-6"
    if 7 <= age <= 12:
        return "7-12"
    if age >= 13:
        return "13+"
    raise LogisticContractError("entry age is outside the valid domain")


def resolve_term_products(term_vocabulary: str | Sequence[int]) -> tuple[int, ...]:
    if term_vocabulary == "expanded":
        return TERM_PRODUCTS_EXPANDED
    if term_vocabulary == "core":
        return TERM_PRODUCTS_CORE
    try:
        products = tuple(int(item) for item in term_vocabulary)
    except (TypeError, ValueError) as exc:
        raise LogisticContractError("term vocabulary is invalid") from exc
    if not products or any(item <= 0 for item in products):
        raise LogisticContractError("term vocabulary is invalid")
    if len(set(products)) != len(products):
        raise LogisticContractError("term vocabulary contains duplicates")
    allowed = set(TERM_PRODUCTS_EXPANDED)
    if any(item not in allowed for item in products):
        raise LogisticContractError("term vocabulary contains an unsupported product")
    return tuple(sorted(products))


def term_levels(products: Sequence[int]) -> tuple[str, ...]:
    return tuple(str(item) for item in products) + ("other", "missing")


def parse_predictor_row(row: Mapping[str, str]) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    fico = _token(row["classic_fico"])
    if fico == "":
        parsed["classic_fico"] = None
    else:
        value = _parse_int_token(fico)
        if value is None or value < 300 or value > 850:
            raise LogisticContractError("classic FICO is outside the valid domain")
        parsed["classic_fico"] = float(value)

    ltv = _token(row["original_ltv"])
    if ltv == "":
        parsed["original_ltv"] = None
    else:
        value = _parse_int_token(ltv)
        if value is None or value < 1 or value > 998:
            raise LogisticContractError("original LTV is outside the valid domain")
        parsed["original_ltv"] = float(value)

    dti = _token(row["original_dti"])
    if dti == "":
        parsed["original_dti"] = None
    else:
        value = _parse_int_token(dti)
        # M1 maps the source sentinel 999 to missing. Canonical missing is blank.
        if value is None or value < 0 or value == 999:
            raise LogisticContractError("original DTI is outside the valid domain")
        parsed["original_dti"] = float(value)

    principal = _token(row["original_principal"])
    if principal == "":
        parsed["original_principal"] = None
        parsed["log_original_principal"] = None
    else:
        value = _parse_decimal_token(principal)
        if value is None or value <= 0.0:
            raise LogisticContractError("original principal is outside the valid domain")
        parsed["original_principal"] = value
        parsed["log_original_principal"] = math.log(value)

    rate = _token(row["contractual_rate"])
    if rate == "":
        parsed["contractual_rate"] = None
    else:
        value = _parse_decimal_token(rate)
        if value is None or value <= 0.0:
            raise LogisticContractError("contractual rate is outside the valid domain")
        parsed["contractual_rate"] = value

    term = _token(row["original_term"])
    if term == "":
        parsed["original_term"] = None
    else:
        value = _parse_int_token(term)
        if value is None or value <= 0:
            raise LogisticContractError("original term is outside the valid domain")
        parsed["original_term"] = value

    purpose = _token(row["loan_purpose"]).upper() if not _blank(row["loan_purpose"]) else ""
    if _blank(row["loan_purpose"]):
        parsed["loan_purpose"] = "missing"
    elif purpose in {"P", "C", "N", "R"} and _token(row["loan_purpose"]) == purpose:
        parsed["loan_purpose"] = purpose
    else:
        raise LogisticContractError("loan purpose is an undocumented code")

    occupancy = _token(row["occupancy_status"])
    if occupancy == "":
        parsed["occupancy_status"] = "missing"
    elif occupancy in {"P", "I", "S"}:
        parsed["occupancy_status"] = occupancy
    else:
        raise LogisticContractError("occupancy status is an undocumented code")

    borrower = _token(row["borrower_count"])
    if borrower in {"", "missing"}:
        parsed["borrower_count"] = "missing"
    elif borrower in {"one", "multiple"}:
        parsed["borrower_count"] = borrower
    else:
        raise LogisticContractError("borrower count is an undocumented code")

    age = _token(row["entry_age"])
    if age == "":
        parsed["entry_age"] = None
        parsed["age_band"] = "missing"
    else:
        value = _parse_int_token(age)
        if value is None or value < 0:
            raise LogisticContractError("entry age is outside the valid domain")
        parsed["entry_age"] = value
        parsed["age_band"] = age_band(value)
    return parsed


def _unique_sorted(values: Sequence[float]) -> tuple[float, ...]:
    unique: list[float] = []
    for value in sorted(float(item) for item in values):
        if not unique or value != unique[-1]:
            unique.append(value)
    return tuple(unique)


def restricted_cubic_nonlinear(x: np.ndarray, knots: Sequence[float]) -> np.ndarray:
    """Harrell restricted cubic nonlinear columns with linear tails."""
    values = np.asarray(x, dtype=np.float64)
    t = np.asarray(knots, dtype=np.float64)
    if t.size < 3:
        return np.zeros((values.size, 0), dtype=np.float64)
    span = float(t[-1] - t[0])
    if span <= 0.0:
        return np.zeros((values.size, 0), dtype=np.float64)
    scale = span * span
    last = float(t[-1])
    penultimate = float(t[-2])
    denom = last - penultimate
    columns = []
    for knot in t[:-2]:
        nonlinear = (
            np.maximum(values - knot, 0.0) ** 3
            - np.maximum(values - penultimate, 0.0) ** 3 * (last - knot) / denom
            + np.maximum(values - last, 0.0) ** 3 * (penultimate - knot) / denom
        )
        columns.append(nonlinear / scale)
    return np.column_stack(columns) if columns else np.zeros((values.size, 0), dtype=np.float64)


def restricted_cubic_basis(x: np.ndarray, knots: Sequence[float]) -> np.ndarray:
    linear = np.asarray(x, dtype=np.float64).reshape(-1, 1)
    nonlinear = restricted_cubic_nonlinear(x, knots)
    if nonlinear.shape[1] == 0:
        return linear
    return np.concatenate([linear, nonlinear], axis=1)


def _choose_knots(observed: np.ndarray) -> tuple[tuple[float, ...], str]:
    unique_values = np.unique(observed)
    if unique_values.size == 0:
        return (), "no_observed_training_values"
    if unique_values.size == 1:
        return (float(unique_values[0]),), "constant_observed_training_values"
    raw = np.quantile(observed, KNOT_QUANTILES, method=QUANTILE_METHOD)
    knots = _unique_sorted(raw.tolist())
    if unique_values.size < 3 or len(knots) < 3:
        return knots, "reduced_to_linear"
    return knots, "restricted_cubic_spline"


@dataclass(frozen=True)
class ContinuousTermState:
    name: str
    source_field: str
    enabled: bool
    disabled_reason: str | None
    train_min: float | None
    train_max: float | None
    median: float | None
    knots: tuple[float, ...]
    basis_kind: str
    centers: tuple[float, ...]
    scales: tuple[float, ...]
    zero_scale: tuple[bool, ...]
    column_names: tuple[str, ...]
    missing_supported: bool


@dataclass(frozen=True)
class CategoricalTermState:
    name: str
    levels: tuple[str, ...]
    supported: tuple[bool, ...]
    column_names: tuple[str, ...]


@dataclass(frozen=True)
class PreprocessingState:
    specification: str
    term_products: tuple[int, ...]
    continuous: tuple[ContinuousTermState, ...]
    categorical: tuple[CategoricalTermState, ...]
    column_names: tuple[str, ...]
    supported_mask: tuple[bool, ...]


def _basis_matrix(values: np.ndarray, state: ContinuousTermState, specification: str) -> np.ndarray:
    if not state.enabled:
        return np.zeros((values.size, 0), dtype=np.float64)
    if specification == "linear" or state.basis_kind != "restricted_cubic_spline":
        raw = values.reshape(-1, 1)
    else:
        raw = restricted_cubic_basis(values, state.knots)
    centered = raw - np.asarray(state.centers, dtype=np.float64)
    scales = np.asarray(state.scales, dtype=np.float64)
    scaled = np.zeros_like(centered)
    for index, scale in enumerate(scales):
        if scale > 0.0:
            scaled[:, index] = centered[:, index] / scale
    return scaled


def _fit_continuous_term(
    name: str,
    observed_values: list[float],
    missing_supported: bool,
    specification: str,
) -> ContinuousTermState:
    source_field = CONTINUOUS_SOURCE_FIELDS[name]
    missing_column = f"{name}.missing"
    if not observed_values:
        return ContinuousTermState(
            name=name,
            source_field=source_field,
            enabled=False,
            disabled_reason="no_observed_training_values",
            train_min=None,
            train_max=None,
            median=None,
            knots=(),
            basis_kind="disabled",
            centers=(),
            scales=(),
            zero_scale=(),
            column_names=(missing_column,),
            missing_supported=missing_supported,
        )
    observed = np.asarray(observed_values, dtype=np.float64)
    train_min = float(np.min(observed))
    train_max = float(np.max(observed))
    median = float(np.median(observed))
    if train_min == train_max:
        return ContinuousTermState(
            name=name,
            source_field=source_field,
            enabled=False,
            disabled_reason="constant_observed_training_values",
            train_min=train_min,
            train_max=train_max,
            median=median,
            knots=(median,),
            basis_kind="disabled",
            centers=(),
            scales=(),
            zero_scale=(),
            column_names=(missing_column,),
            missing_supported=missing_supported,
        )
    knots, basis_kind = _choose_knots(observed)
    if specification == "linear":
        basis_kind = "linear"
        raw_at_obs = observed.reshape(-1, 1)
        raw_at_median = np.asarray([[median]], dtype=np.float64)
        column_names = (f"{name}.linear", missing_column)
    elif basis_kind == "restricted_cubic_spline":
        raw_at_obs = restricted_cubic_basis(observed, knots)
        raw_at_median = restricted_cubic_basis(np.asarray([median], dtype=np.float64), knots)
        column_names = (f"{name}.linear",) + tuple(
            f"{name}.rcs{index}" for index in range(1, raw_at_obs.shape[1])
        ) + (missing_column,)
    else:
        raw_at_obs = observed.reshape(-1, 1)
        raw_at_median = np.asarray([[median]], dtype=np.float64)
        column_names = (f"{name}.linear", missing_column)
        basis_kind = "linear"
    centers = tuple(float(value) for value in raw_at_median.reshape(-1))
    centered = raw_at_obs - raw_at_median.reshape(1, -1)
    scales: list[float] = []
    zero_scale: list[bool] = []
    for index in range(centered.shape[1]):
        scale = float(np.std(centered[:, index], ddof=0))
        scales.append(scale)
        zero_scale.append(scale <= 0.0)
    return ContinuousTermState(
        name=name,
        source_field=source_field,
        enabled=True,
        disabled_reason=None,
        train_min=train_min,
        train_max=train_max,
        median=median,
        knots=knots,
        basis_kind=basis_kind,
        centers=centers,
        scales=tuple(scales),
        zero_scale=tuple(zero_scale),
        column_names=column_names,
        missing_supported=missing_supported,
    )


def _category_value(parsed: Mapping[str, Any], field: str, products: Sequence[int]) -> str:
    if field == "original_term":
        term = parsed["original_term"]
        if term is None:
            return "missing"
        if term in products:
            return str(term)
        return "other"
    if field == "entry_age":
        return str(parsed["age_band"])
    return str(parsed[field])


def fit_preprocessing(
    parsed_rows: Sequence[Mapping[str, Any]],
    *,
    specification: str,
    term_products: Sequence[int],
) -> PreprocessingState:
    continuous_states: list[ContinuousTermState] = []
    for name in CONTINUOUS_FIELDS:
        observed = [float(row[name]) for row in parsed_rows if row[name] is not None]
        missing_supported = any(row[name] is None for row in parsed_rows)
        continuous_states.append(
            _fit_continuous_term(name, observed, missing_supported, specification)
        )
    categorical_specs = (
        ("original_term", term_levels(term_products)),
        ("loan_purpose", PURPOSE_LEVELS),
        ("occupancy_status", OCCUPANCY_LEVELS),
        ("borrower_count", BORROWER_LEVELS),
        ("entry_age", AGE_BANDS),
    )
    categorical_states: list[CategoricalTermState] = []
    for field, levels in categorical_specs:
        observed_levels = {_category_value(row, field, term_products) for row in parsed_rows}
        supported = tuple(level in observed_levels for level in levels)
        categorical_states.append(
            CategoricalTermState(
                name=field,
                levels=tuple(levels),
                supported=supported,
                column_names=tuple(f"{field}.{level}" for level in levels),
            )
        )
    column_names: list[str] = []
    supported_mask: list[bool] = []
    for state in continuous_states:
        for column in state.column_names:
            column_names.append(column)
            if column.endswith(".missing"):
                supported_mask.append(state.missing_supported)
            else:
                supported_mask.append(state.enabled)
    for state in categorical_states:
        column_names.extend(state.column_names)
        supported_mask.extend(state.supported)
    return PreprocessingState(
        specification=specification,
        term_products=tuple(term_products),
        continuous=tuple(continuous_states),
        categorical=tuple(categorical_states),
        column_names=tuple(column_names),
        supported_mask=tuple(supported_mask),
    )


def transform_parsed_rows(
    parsed_rows: Sequence[Mapping[str, Any]],
    preprocessing: PreprocessingState,
) -> tuple[np.ndarray, tuple[dict[str, Any], ...]]:
    n_rows = len(parsed_rows)
    columns: list[np.ndarray] = []
    diagnostics: list[dict[str, Any]] = [
        {
            "missing": {},
            "support_excursion": {},
            "clipped": {},
        }
        for _ in parsed_rows
    ]
    for state in preprocessing.continuous:
        values = np.zeros(n_rows, dtype=np.float64)
        missing = np.zeros(n_rows, dtype=np.float64)
        observed_index: list[int] = []
        observed_values: list[float] = []
        for index, row in enumerate(parsed_rows):
            raw = row[state.name]
            diagnostics[index]["missing"][state.source_field] = raw is None
            if raw is None:
                missing[index] = 1.0
                diagnostics[index]["support_excursion"][state.source_field] = (
                    not state.missing_supported
                )
                diagnostics[index]["clipped"][state.source_field] = False
                continue
            value = float(raw)
            excursion = False
            clipped = False
            if state.train_min is None or state.train_max is None:
                excursion = True
            elif value < state.train_min or value > state.train_max:
                excursion = True
                value = min(max(value, state.train_min), state.train_max)
                clipped = True
            diagnostics[index]["support_excursion"][state.source_field] = excursion
            diagnostics[index]["clipped"][state.source_field] = clipped
            observed_index.append(index)
            observed_values.append(value)
        if state.enabled and observed_index:
            basis = _basis_matrix(
                np.asarray(observed_values, dtype=np.float64),
                state,
                preprocessing.specification,
            )
            for column in range(basis.shape[1]):
                vector = np.zeros(n_rows, dtype=np.float64)
                vector[np.asarray(observed_index, dtype=int)] = basis[:, column]
                columns.append(vector)
        elif state.enabled:
            width = len(state.column_names) - 1
            for _ in range(width):
                columns.append(np.zeros(n_rows, dtype=np.float64))
        columns.append(missing)
    for state in preprocessing.categorical:
        indicators = {
            level: np.zeros(n_rows, dtype=np.float64) for level in state.levels
        }
        for index, row in enumerate(parsed_rows):
            level = _category_value(row, state.name, preprocessing.term_products)
            diagnostics[index]["missing"][state.name] = level == "missing"
            if level not in indicators:
                raise LogisticContractError("categorical level is outside the frozen vocabulary")
            indicators[level][index] = 1.0
            diagnostics[index]["support_excursion"][state.name] = not state.supported[
                state.levels.index(level)
            ]
        for level in state.levels:
            columns.append(indicators[level])
    design = np.column_stack(columns) if columns else np.zeros((n_rows, 0), dtype=np.float64)
    if design.shape[1] != len(preprocessing.column_names):
        raise LogisticFitError("transformed design does not match recorded columns")
    return design, tuple(diagnostics)


def logistic_settings(
    *,
    specification: str,
    l2: float,
    term_vocabulary: str | Sequence[int] = "expanded",
    max_iter: int = DEFAULT_MAX_ITER,
    tol: float = DEFAULT_TOL,
) -> VersionedSettings:
    family, spec = validate_family_specification(FAMILY, specification)
    products = resolve_term_products(term_vocabulary)
    if not math.isfinite(float(l2)) or float(l2) <= 0.0:
        raise LogisticContractError("l2 must be positive and finite")
    values = {
        "age_bands": ",".join(AGE_BANDS),
        "basis_center_rule": CENTER_RULE,
        "basis_scale_rule": SCALE_RULE,
        "borrower_levels": ",".join(BORROWER_LEVELS),
        "clip_rule": CLIP_RULE,
        "continuous_fields": ",".join(CONTINUOUS_FIELDS),
        "dtype": "float64",
        "family": family,
        "first_order_check": "projected_gradient_inf",
        "helper_version": HELPER_VERSION,
        "initialization": "zeros",
        "intercept": "unpenalized",
        "knot_quantiles": ",".join(str(item) for item in KNOT_QUANTILES),
        "knot_reduction_rule": KNOT_REDUCTION_RULE,
        "l2": repr(float(l2)),
        "max_iter": str(int(max_iter)),
        "missing_rule": MISSING_RULE,
        "nonnegative_slopes": "",
        "occupancy_levels": ",".join(OCCUPANCY_LEVELS),
        "penalty_convention": PENALTY_CONVENTION,
        "pipeline_version": PIPELINE_VERSION,
        "purpose_levels": ",".join(PURPOSE_LEVELS),
        "quantile_method": QUANTILE_METHOD,
        "rcs_normalization": RCS_NORMALIZATION,
        "sign_constraints": "none",
        "solver": SOLVER_NAME,
        "solver_ftol": "0.0",
        "solver_gtol": "tol",
        "specification": spec,
        "term_products": ",".join(str(item) for item in products),
        "tol": repr(float(tol)),
        "unsupported_rule": UNSUPPORTED_RULE,
        "weights": "none",
        "zero_scale_rule": ZERO_SCALE_RULE,
    }
    return VersionedSettings.from_mapping(SETTINGS_VERSION, values)


def _require_target(target: Sequence[Any], n_rows: int) -> tuple[int, ...]:
    if target is None:
        raise LogisticContractError("fitting target is missing")
    if len(target) != n_rows:
        raise LogisticContractError("fitting target is not aligned with keys")
    labels: list[int] = []
    for item in target:
        if item not in {0, 1}:
            raise LogisticContractError("fitting target must be a resolved binary label")
        labels.append(int(item))
    if set(labels) != {0, 1}:
        raise LogisticContractError("fitting target does not contain both classes")
    return tuple(labels)


def _parse_validated_rows(predictors: Sequence[Mapping[str, str]]) -> tuple[dict[str, Any], ...]:
    return tuple(parse_predictor_row(row) for row in predictors)


def _expand_coefficients(
    fitted_coef: np.ndarray,
    supported_mask: Sequence[bool],
) -> np.ndarray:
    full = np.zeros(len(supported_mask), dtype=np.float64)
    cursor = 0
    for index, supported in enumerate(supported_mask):
        if supported:
            full[index] = float(fitted_coef[cursor])
            cursor += 1
    if cursor != fitted_coef.size:
        raise LogisticFitError("fitted coefficients do not match supported columns")
    full.setflags(write=False)
    return full


def _preprocessing_payload(preprocessing: PreprocessingState) -> dict[str, Any]:
    return {
        "specification": preprocessing.specification,
        "term_products": list(preprocessing.term_products),
        "column_names": list(preprocessing.column_names),
        "supported_mask": list(preprocessing.supported_mask),
        "continuous": [
            {
                "name": state.name,
                "enabled": state.enabled,
                "disabled_reason": state.disabled_reason,
                "train_min": state.train_min,
                "train_max": state.train_max,
                "median": state.median,
                "knots": list(state.knots),
                "basis_kind": state.basis_kind,
                "centers": list(state.centers),
                "scales": list(state.scales),
                "zero_scale": list(state.zero_scale),
                "column_names": list(state.column_names),
                "missing_supported": state.missing_supported,
            }
            for state in preprocessing.continuous
        ],
        "categorical": [
            {
                "name": state.name,
                "levels": list(state.levels),
                "supported": list(state.supported),
                "column_names": list(state.column_names),
            }
            for state in preprocessing.categorical
        ],
    }


class FittedLogistic:
    """Immutable fitted logistic pipeline compatible with FittedBase."""

    def __init__(
        self,
        *,
        identity: CandidateIdentity,
        fit_ref: UpdateFitRef,
        preprocessing: PreprocessingState,
        intercept: float,
        coefficients: np.ndarray,
        diagnostics: Mapping[str, Any],
    ) -> None:
        self._identity = identity
        self._fit_ref = fit_ref
        self._preprocessing = preprocessing
        self._intercept = float(intercept)
        coef = np.array(coefficients, dtype=np.float64, copy=True)
        coef.setflags(write=False)
        self._coefficients = coef
        self._diagnostics = dict(diagnostics)
        self._learned_fingerprint = (
            self._identity.candidate_id,
            self._fit_ref.fit_token,
            self._intercept,
            tuple(float(value) for value in self._coefficients),
            tuple(self._preprocessing.column_names),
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
    def intercept(self) -> float:
        return self._intercept

    @property
    def coefficients(self) -> np.ndarray:
        return self._coefficients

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
        return validated_keys, _parse_validated_rows(validated_predictors)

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
                    "clipped": dict(item["clipped"]),
                }
            )
        return tuple(report)

    def predict_margins(
        self,
        keys: Sequence[KeyRow],
        predictors: Sequence[Mapping[str, Any]],
    ) -> tuple[float, ...]:
        design = self.transformed_design(keys, predictors)
        linear = self._intercept + design @ self._coefficients
        if not np.isfinite(linear).all():
            raise LogisticFitError("fitted logistic emitted a non-finite margin")
        if self.learned_fingerprint() != self._learned_fingerprint:
            raise LogisticFitError("scoring mutated the fitted logistic object")
        return tuple(float(value) for value in linear)


def fit_logistic(
    keys: Sequence[KeyRow],
    predictors: Sequence[Mapping[str, Any]],
    target: Sequence[Any],
    *,
    specification: str,
    l2: float = DEFAULT_L2,
    lineage: DataLineage,
    update_year: int,
    seed: int = 0,
    term_vocabulary: str | Sequence[int] = "expanded",
    max_iter: int = DEFAULT_MAX_ITER,
    tol: float = DEFAULT_TOL,
) -> FittedLogistic:
    family, spec = validate_family_specification(FAMILY, specification)
    if spec not in SPECIFICATIONS:
        raise LogisticContractError("specification is not a logistic pipeline")
    try:
        validated_keys, validated_predictors = validate_estimator_matrix(
            keys, predictors, labels=list(target) if target is not None else None
        )
    except EstimatorContractError as exc:
        raise LogisticContractError(str(exc)) from exc
    labels = _require_target(target, len(validated_keys))
    parsed = _parse_validated_rows(validated_predictors)
    products = resolve_term_products(term_vocabulary)
    settings = logistic_settings(
        specification=spec,
        l2=l2,
        term_vocabulary=products,
        max_iter=max_iter,
        tol=tol,
    )
    identity = CandidateIdentity(
        family=family,
        specification=spec,
        settings=settings,
        seed=seed,
        lineage=lineage,
    )
    preprocessing = fit_preprocessing(parsed, specification=spec, term_products=products)
    design, _diagnostics = transform_parsed_rows(parsed, preprocessing)
    supported = np.asarray(preprocessing.supported_mask, dtype=bool)
    reduced = design[:, supported] if design.size else design
    try:
        fitted_helper: LogitFit = fit_logit(
            reduced,
            np.asarray(labels, dtype=np.float64),
            l2=float(l2),
            nonnegative=(),
            max_iter=max_iter,
            tol=tol,
        )
    except LogitInputError as exc:
        raise LogisticContractError(str(exc)) from exc
    except LogitOptimizationError as exc:
        raise LogisticFitError(str(exc)) from exc
    coefficients = _expand_coefficients(fitted_helper.coef, preprocessing.supported_mask)
    payload = _preprocessing_payload(preprocessing)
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
        fitted_helper.intercept,
        [float(value) for value in coefficients],
        list(preprocessing.column_names),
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
        "helper": dict(fitted_helper.diagnostics),
        "n_training_rows": len(validated_keys),
        "event_count": int(sum(labels)),
        "prevalence": float(sum(labels) / len(labels)),
        "column_names": list(preprocessing.column_names),
        "supported_mask": list(preprocessing.supported_mask),
        "preprocessing": payload,
        "coefficients": {
            name: float(value)
            for name, value in zip(preprocessing.column_names, coefficients, strict=True)
        },
        "intercept": float(fitted_helper.intercept),
        "predictor_fields": list(PREDICTOR_FIELDS),
    }
    return FittedLogistic(
        identity=identity,
        fit_ref=fit_ref,
        preprocessing=preprocessing,
        intercept=fitted_helper.intercept,
        coefficients=coefficients,
        diagnostics=diagnostics,
    )
