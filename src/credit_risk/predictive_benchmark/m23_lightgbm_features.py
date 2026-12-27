"""Training-only LightGBM representation for the ten M1 predictors."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

import numpy as np

from credit_risk.analytical_dataset.m13_contract import PREDICTOR_FIELDS

TERM_PRODUCTS_EXPANDED: tuple[int, ...] = (120, 180, 240, 300, 360)
TERM_PRODUCTS_CORE: tuple[int, ...] = (180, 240, 360)
PURPOSE_LEVELS: tuple[str, ...] = ("P", "C", "N", "R", "missing")
OCCUPANCY_LEVELS: tuple[str, ...] = ("P", "I", "S", "missing")
BORROWER_LEVELS: tuple[str, ...] = ("one", "multiple", "missing")
NUMERIC_FIELDS: tuple[str, ...] = (
    "classic_fico",
    "original_ltv",
    "original_dti",
    "original_principal",
    "contractual_rate",
    "entry_age",
)
CATEGORICAL_FIELDS: tuple[str, ...] = (
    "original_term",
    "loan_purpose",
    "occupancy_status",
    "borrower_count",
)
MISSING_TOKEN = "missing"
OTHER_TERM_TOKEN = "other"
DISABLED_FILL = 0.0
NATIVE_MISSING_RULE = "preserve_native_nan_when_training_saw_missing"
MEDIAN_FALLBACK_RULE = "frozen_training_median_when_training_complete"
DISABLED_RULE = "deterministic_constant_when_training_entirely_missing"
ONE_HOT_RULE = "fixed_full_one_hot_preserve_missing_and_unseen_valid_levels"
NO_CLIP_RULE = "trees_keep_valid_extremes_without_clipping"


class LightGBMContractError(ValueError):
    """Safe LightGBM contract failure. Messages never include row contents."""


def _token(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _canonical_int_token(token: str) -> int | None:
    if token == "" or token[0] == "+" or token.startswith("-"):
        if token.startswith("-") and token[1:].isdigit() and token == str(int(token)):
            return int(token)
        return None
    if not token.isdigit() or token != str(int(token)):
        return None
    return int(token)


def _canonical_decimal_token(token: str) -> float | None:
    if token == "" or "e" in token.lower() or "," in token:
        return None
    try:
        value = Decimal(token)
    except (InvalidOperation, ValueError):
        return None
    if not value.is_finite():
        return None
    return float(value)


def resolve_term_products(term_vocabulary: str | Sequence[int]) -> tuple[int, ...]:
    if term_vocabulary == "expanded":
        return TERM_PRODUCTS_EXPANDED
    if term_vocabulary == "core":
        return TERM_PRODUCTS_CORE
    if isinstance(term_vocabulary, str):
        raise LightGBMContractError("term vocabulary is invalid")
    try:
        products = tuple(int(item) for item in term_vocabulary)
    except (TypeError, ValueError) as exc:
        raise LightGBMContractError("term vocabulary is invalid") from exc
    if not products or any(item <= 0 for item in products):
        raise LightGBMContractError("term vocabulary is invalid")
    if len(set(products)) != len(products):
        raise LightGBMContractError("term vocabulary contains duplicates")
    allowed = set(TERM_PRODUCTS_EXPANDED)
    if any(item not in allowed for item in products):
        raise LightGBMContractError("term vocabulary contains an unsupported product")
    return tuple(sorted(products))


def term_levels(products: Sequence[int]) -> tuple[str, ...]:
    return tuple(str(item) for item in products) + (OTHER_TERM_TOKEN, MISSING_TOKEN)


def parse_predictor_row(row: Mapping[str, Any]) -> dict[str, Any]:
    extra = [name for name in row if name not in PREDICTOR_FIELDS]
    if extra:
        raise LightGBMContractError("unexpected predictor fields")
    missing = [name for name in PREDICTOR_FIELDS if name not in row]
    if missing:
        raise LightGBMContractError("predictor row is missing approved fields")
    if tuple(row) != PREDICTOR_FIELDS:
        raise LightGBMContractError("predictor field order mismatch")

    parsed: dict[str, Any] = {}
    fico = _token(row["classic_fico"])
    if fico == "":
        parsed["classic_fico"] = None
    else:
        value = _canonical_int_token(fico)
        if value is None or value < 300 or value > 850:
            raise LightGBMContractError("classic FICO is outside the valid domain")
        parsed["classic_fico"] = float(value)

    ltv = _token(row["original_ltv"])
    if ltv == "":
        parsed["original_ltv"] = None
    else:
        value = _canonical_int_token(ltv)
        if value is None or value < 1 or value > 998:
            raise LightGBMContractError("original LTV is outside the valid domain")
        parsed["original_ltv"] = float(value)

    dti = _token(row["original_dti"])
    if dti == "":
        parsed["original_dti"] = None
    else:
        value = _canonical_int_token(dti)
        # M1 maps the source sentinel 999 to missing. Canonical missing is blank.
        if value is None or value < 0 or value == 999:
            raise LightGBMContractError("original DTI is outside the valid domain")
        parsed["original_dti"] = float(value)

    principal = _token(row["original_principal"])
    if principal == "":
        parsed["original_principal"] = None
    else:
        value = _canonical_decimal_token(principal)
        if value is None or value <= 0.0:
            raise LightGBMContractError("original principal is outside the valid domain")
        parsed["original_principal"] = value

    rate = _token(row["contractual_rate"])
    if rate == "":
        parsed["contractual_rate"] = None
    else:
        value = _canonical_decimal_token(rate)
        if value is None or value <= 0.0:
            raise LightGBMContractError("contractual rate is outside the valid domain")
        parsed["contractual_rate"] = value

    term = _token(row["original_term"])
    if term == "":
        parsed["original_term"] = None
    else:
        value = _canonical_int_token(term)
        if value is None or value <= 0:
            raise LightGBMContractError("original term is outside the valid domain")
        parsed["original_term"] = value

    purpose = _token(row["loan_purpose"])
    if purpose == "":
        parsed["loan_purpose"] = MISSING_TOKEN
    elif purpose in {"P", "C", "N", "R"}:
        parsed["loan_purpose"] = purpose
    else:
        raise LightGBMContractError("loan purpose is an undocumented code")

    occupancy = _token(row["occupancy_status"])
    if occupancy == "":
        parsed["occupancy_status"] = MISSING_TOKEN
    elif occupancy in {"P", "I", "S"}:
        parsed["occupancy_status"] = occupancy
    else:
        raise LightGBMContractError("occupancy status is an undocumented code")

    borrower = _token(row["borrower_count"])
    if borrower in {"", MISSING_TOKEN}:
        parsed["borrower_count"] = MISSING_TOKEN
    elif borrower in {"one", "multiple"}:
        parsed["borrower_count"] = borrower
    else:
        raise LightGBMContractError("borrower count is an undocumented code")

    age = _token(row["entry_age"])
    if age == "":
        parsed["entry_age"] = None
    else:
        value = _canonical_int_token(age)
        if value is None or value < 0:
            raise LightGBMContractError("entry age is outside the valid domain")
        parsed["entry_age"] = float(value)
    return parsed


def parse_validated_rows(predictors: Sequence[Mapping[str, str]]) -> tuple[dict[str, Any], ...]:
    return tuple(parse_predictor_row(row) for row in predictors)


def _category_value(parsed: Mapping[str, Any], field: str, products: Sequence[int]) -> str:
    if field == "original_term":
        term = parsed["original_term"]
        if term is None:
            return MISSING_TOKEN
        if term in products:
            return str(term)
        return OTHER_TERM_TOKEN
    return str(parsed[field])


@dataclass(frozen=True)
class NumericTermState:
    name: str
    enabled: bool
    path: str
    train_min: float | None
    train_max: float | None
    median: float | None
    n_observed: int
    n_missing: int
    fill_value: float | None


@dataclass(frozen=True)
class CategoricalTermState:
    name: str
    levels: tuple[str, ...]
    supported: tuple[bool, ...]
    column_names: tuple[str, ...]


@dataclass(frozen=True)
class PreprocessingState:
    term_products: tuple[int, ...]
    numeric: tuple[NumericTermState, ...]
    categorical: tuple[CategoricalTermState, ...]
    column_names: tuple[str, ...]
    training_column_names: tuple[str, ...]


def feature_column_names(term_products: Sequence[int]) -> tuple[str, ...]:
    names: list[str] = [
        "classic_fico",
        "original_ltv",
        "original_dti",
        "original_principal",
        "contractual_rate",
    ]
    names.extend(f"original_term.{level}" for level in term_levels(term_products))
    names.extend(f"loan_purpose.{level}" for level in PURPOSE_LEVELS)
    names.extend(f"occupancy_status.{level}" for level in OCCUPANCY_LEVELS)
    names.extend(f"borrower_count.{level}" for level in BORROWER_LEVELS)
    names.append("entry_age")
    return tuple(names)


def _numeric_state(name: str, values: Sequence[float | None]) -> NumericTermState:
    observed = [float(value) for value in values if value is not None]
    n_missing = sum(value is None for value in values)
    if not observed:
        return NumericTermState(
            name=name,
            enabled=False,
            path="disabled_constant",
            train_min=None,
            train_max=None,
            median=None,
            n_observed=0,
            n_missing=n_missing,
            fill_value=DISABLED_FILL,
        )
    train_min = min(observed)
    train_max = max(observed)
    median = float(np.median(np.asarray(observed, dtype=np.float64)))
    if n_missing:
        return NumericTermState(
            name=name,
            enabled=True,
            path="native_missing",
            train_min=train_min,
            train_max=train_max,
            median=median,
            n_observed=len(observed),
            n_missing=n_missing,
            fill_value=None,
        )
    return NumericTermState(
        name=name,
        enabled=True,
        path="complete_training",
        train_min=train_min,
        train_max=train_max,
        median=median,
        n_observed=len(observed),
        n_missing=0,
        fill_value=median,
    )


def fit_preprocessing(
    parsed_rows: Sequence[Mapping[str, Any]],
    *,
    term_products: Sequence[int],
) -> PreprocessingState:
    if not parsed_rows:
        raise LightGBMContractError("training representation requires resolved rows")
    numeric = tuple(
        _numeric_state(name, [row[name] for row in parsed_rows]) for name in NUMERIC_FIELDS
    )
    categorical_specs = (
        ("original_term", term_levels(term_products)),
        ("loan_purpose", PURPOSE_LEVELS),
        ("occupancy_status", OCCUPANCY_LEVELS),
        ("borrower_count", BORROWER_LEVELS),
    )
    categorical: list[CategoricalTermState] = []
    for field, levels in categorical_specs:
        observed_levels = {_category_value(row, field, term_products) for row in parsed_rows}
        categorical.append(
            CategoricalTermState(
                name=field,
                levels=tuple(levels),
                supported=tuple(level in observed_levels for level in levels),
                column_names=tuple(f"{field}.{level}" for level in levels),
            )
        )
    column_names = feature_column_names(term_products)
    training_column_names = tuple(
        name
        for name, keep in zip(
            column_names,
            _enabled_mask(column_names, numeric),
            strict=True,
        )
        if keep
    )
    if not training_column_names:
        raise LightGBMContractError("training representation has no enabled features")
    state = PreprocessingState(
        term_products=tuple(term_products),
        numeric=numeric,
        categorical=tuple(categorical),
        column_names=column_names,
        training_column_names=training_column_names,
    )
    if column_names != feature_column_names(term_products):
        raise LightGBMContractError("feature order is not the frozen LightGBM order")
    return state


def _enabled_mask(
    column_names: Sequence[str],
    numeric: Sequence[NumericTermState],
) -> tuple[bool, ...]:
    disabled = {state.name for state in numeric if not state.enabled}
    return tuple(name not in disabled for name in column_names)


def _numeric_model_value(raw: float | None, state: NumericTermState) -> float:
    if not state.enabled:
        return DISABLED_FILL
    if raw is None:
        if state.path == "native_missing":
            return math.nan
        if state.median is None:
            raise LightGBMContractError("complete training field is missing a frozen median")
        return float(state.median)
    return float(raw)


def transform_parsed_rows(
    parsed_rows: Sequence[Mapping[str, Any]],
    preprocessing: PreprocessingState,
) -> tuple[np.ndarray, tuple[dict[str, Any], ...]]:
    n_rows = len(parsed_rows)
    n_cols = len(preprocessing.column_names)
    design = np.zeros((n_rows, n_cols), dtype=np.float64)
    column_index = {name: index for index, name in enumerate(preprocessing.column_names)}
    numeric_by_name = {state.name: state for state in preprocessing.numeric}
    diagnostics: list[dict[str, Any]] = []
    for row_index, row in enumerate(parsed_rows):
        missing: dict[str, bool] = {}
        excursion: dict[str, bool] = {}
        fallback: dict[str, str | None] = {}
        for name in NUMERIC_FIELDS:
            state = numeric_by_name[name]
            raw = row[name]
            missing[name] = raw is None
            model_value = _numeric_model_value(raw, state)
            design[row_index, column_index[name]] = model_value
            if raw is None:
                excursion[name] = state.path == "complete_training" or not state.enabled
                fallback[name] = (
                    "native_missing"
                    if state.path == "native_missing"
                    else "training_median"
                    if state.path == "complete_training"
                    else "disabled_constant"
                )
            else:
                value = float(raw)
                out_of_range = (
                    state.train_min is None
                    or state.train_max is None
                    or value < state.train_min
                    or value > state.train_max
                )
                excursion[name] = out_of_range
                fallback[name] = "disabled_constant" if not state.enabled else None
        for state in preprocessing.categorical:
            level = _category_value(row, state.name, preprocessing.term_products)
            missing[state.name] = level == MISSING_TOKEN
            if level not in state.levels:
                raise LightGBMContractError("categorical level is outside the frozen vocabulary")
            supported = state.supported[state.levels.index(level)]
            excursion[state.name] = not supported
            fallback[state.name] = None
            for item in state.levels:
                design[row_index, column_index[f"{state.name}.{item}"]] = (
                    1.0 if item == level else 0.0
                )
        diagnostics.append(
            {
                "missing": missing,
                "support_excursion": excursion,
                "fallback": fallback,
            }
        )
    return design, tuple(diagnostics)


def training_design(design: np.ndarray, preprocessing: PreprocessingState) -> np.ndarray:
    index = {name: position for position, name in enumerate(preprocessing.column_names)}
    columns = [index[name] for name in preprocessing.training_column_names]
    selected = np.array(design[:, columns], dtype=np.float64, copy=True)
    selected.setflags(write=False)
    return selected


def preprocessing_payload(preprocessing: PreprocessingState) -> dict[str, Any]:
    return {
        "term_products": list(preprocessing.term_products),
        "column_names": list(preprocessing.column_names),
        "training_column_names": list(preprocessing.training_column_names),
        "numeric": [
            {
                "name": state.name,
                "enabled": state.enabled,
                "path": state.path,
                "train_min": state.train_min,
                "train_max": state.train_max,
                "median": state.median,
                "n_observed": state.n_observed,
                "n_missing": state.n_missing,
                "fill_value": state.fill_value,
            }
            for state in preprocessing.numeric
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
        "native_missing_rule": NATIVE_MISSING_RULE,
        "median_fallback_rule": MEDIAN_FALLBACK_RULE,
        "disabled_rule": DISABLED_RULE,
        "one_hot_rule": ONE_HOT_RULE,
        "clip_rule": NO_CLIP_RULE,
    }
