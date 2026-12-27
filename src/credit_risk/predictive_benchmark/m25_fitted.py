"""Persist and reload frozen M2.5 fitted bases without refitting.

Private local artifacts only. Reconstruction verifies candidate identity and
fitted-artifact tokens before any later diagnostic scoring.
"""

from __future__ import annotations

import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from credit_risk.core.inventory import sha256_file
from credit_risk.feasibility.m02_io import write_json
from credit_risk.predictive_benchmark.m21_estimator import fitted_candidate_identity, fitted_raw_fit_ref
from credit_risk.predictive_benchmark.m21_identity import CandidateIdentity, DataLineage
from credit_risk.predictive_benchmark.m22_logistic import (
    FittedLogistic,
    fit_logistic,
    logistic_settings,
)
from credit_risk.predictive_benchmark.m22_logit import DEFAULT_TOL, PENALTY_CONVENTION
from credit_risk.predictive_benchmark.m22_scorecard import (
    FittedScorecard,
    ScorecardSettings,
    fit_scorecard,
)
from credit_risk.predictive_benchmark.m23_lightgbm import FittedLightGBM, LightGBMSettings, fit_lightgbm
from credit_risk.predictive_benchmark.m24_calibration import SAFEGUARD_EPS, SAFEGUARD_VERSION
from credit_risk.predictive_benchmark.m25_manifest import (
    ADDITIVE_MAX_ITER,
    BENCHMARK_SEED,
    lightgbm_settings_for,
    scorecard_settings_for,
)
from credit_risk.predictive_benchmark.m25_preflight import EXPANDED_TERM_PRODUCTS

FITTED_STATE_VERSION = "m2.5-fitted-state-v1"


class FittedStateError(Exception):
    """Safe fitted-artifact failure. Messages never include row contents."""


def consume_recipe_settings(recipe: Mapping[str, Any]) -> dict[str, Any]:
    """Build factory settings from a frozen recipe. Defaults are not used."""
    family = str(recipe.get("family") or "")
    specification = str(recipe.get("specification") or "")
    seed = int(recipe.get("seed"))
    if seed != BENCHMARK_SEED:
        raise FittedStateError("recipe seed does not match the frozen benchmark seed")
    if family == "logistic":
        if int(recipe.get("max_iter")) != ADDITIVE_MAX_ITER:
            raise FittedStateError("logistic recipe iteration budget mismatch")
        if str(recipe.get("term_vocabulary")) != "expanded":
            raise FittedStateError("logistic recipe term vocabulary mismatch")
        settings = logistic_settings(
            specification=specification,
            l2=float(recipe["l2"]),
            term_vocabulary="expanded",
            max_iter=ADDITIVE_MAX_ITER,
            tol=DEFAULT_TOL,
        )
        recorded = dict(settings.values)
        if recorded.get("max_iter") != str(ADDITIVE_MAX_ITER):
            raise FittedStateError("logistic factory did not receive the declared iteration budget")
        if recorded.get("l2") != repr(float(recipe["l2"])):
            raise FittedStateError("logistic factory did not receive the declared penalty")
        if recorded.get("penalty_convention") != PENALTY_CONVENTION:
            raise FittedStateError("logistic penalty convention mismatch")
        if settings.digest() != recipe.get("settings_digest"):
            raise FittedStateError("logistic settings digest does not match the freeze")
        return {
            "family": family,
            "specification": specification,
            "l2": float(recipe["l2"]),
            "max_iter": ADDITIVE_MAX_ITER,
            "tol": DEFAULT_TOL,
            "seed": seed,
            "term_vocabulary": "expanded",
            "settings": settings,
        }
    if family == "scorecard":
        settings = scorecard_settings_for(str(recipe["profile"]), float(recipe["l2"]))
        if settings.max_iter != ADDITIVE_MAX_ITER:
            raise FittedStateError("scorecard factory did not receive the declared iteration budget")
        if settings.seed != BENCHMARK_SEED:
            raise FittedStateError("scorecard factory did not receive the frozen seed")
        if tuple(settings.term_vocabulary) != EXPANDED_TERM_PRODUCTS:
            raise FittedStateError("scorecard term vocabulary mismatch")
        if settings.versioned().digest() != recipe.get("settings_digest"):
            raise FittedStateError("scorecard settings digest does not match the freeze")
        return {
            "family": family,
            "specification": specification,
            "settings": settings,
            "seed": seed,
        }
    if family == "lightgbm":
        leaves, depth = recipe["coupled_leaves_depth"]
        min_data, lambda_l2 = recipe["coupled_min_data_lambda"]
        settings = lightgbm_settings_for(
            int(leaves),
            int(depth),
            int(min_data),
            float(lambda_l2),
            int(recipe["num_boost_round"]),
        )
        if settings.seed != BENCHMARK_SEED:
            raise FittedStateError("LightGBM factory did not receive the frozen seed")
        if settings.learning_rate != 0.05:
            raise FittedStateError("LightGBM learning rate mismatch")
        if settings.versioned().digest() != recipe.get("settings_digest"):
            raise FittedStateError("LightGBM settings digest does not match the freeze")
        if settings.num_boost_round != int(recipe["num_boost_round"]):
            raise FittedStateError("LightGBM requested rounds do not match the freeze")
        params = settings.booster_params()
        expected = recipe.get("booster_params") or {}
        for key in (
            "num_leaves",
            "max_depth",
            "min_data_in_leaf",
            "lambda_l2",
            "learning_rate",
        ):
            if str(params.get(key)) != str(expected.get(key)) and params.get(key) != expected.get(key):
                try:
                    if float(params.get(key)) != float(expected.get(key)):
                        raise FittedStateError("LightGBM booster parameters do not match the freeze")
                except (TypeError, ValueError) as exc:
                    raise FittedStateError("LightGBM booster parameters do not match the freeze") from exc
        return {
            "family": family,
            "specification": specification,
            "settings": settings,
            "seed": seed,
        }
    raise FittedStateError("recipe family is not declared")


def fit_recipe(
    recipe: Mapping[str, Any],
    keys: Any,
    predictors: Any,
    target: Any,
    *,
    lineage: DataLineage,
    update_year: int,
) -> Any:
    consumed = consume_recipe_settings(recipe)
    family = consumed["family"]
    if family == "logistic":
        fitted = fit_logistic(
            keys,
            predictors,
            target,
            specification=consumed["specification"],
            l2=consumed["l2"],
            lineage=lineage,
            update_year=update_year,
            seed=consumed["seed"],
            term_vocabulary=consumed["term_vocabulary"],
            max_iter=consumed["max_iter"],
            tol=consumed["tol"],
        )
    elif family == "scorecard":
        fitted = fit_scorecard(
            keys,
            predictors,
            target,
            lineage=lineage,
            update_year=update_year,
            settings=consumed["settings"],
        )
    else:
        fitted = fit_lightgbm(
            keys,
            predictors,
            target,
            settings=consumed["settings"],
            lineage=lineage,
            update_year=update_year,
        )
    identity = fitted_candidate_identity(fitted)
    if identity.candidate_id != recipe.get("candidate_id"):
        raise FittedStateError("fitted candidate identity does not match the frozen recipe")
    if identity.settings_digest != recipe.get("settings_digest"):
        raise FittedStateError("fitted settings digest does not match the frozen recipe")
    if identity.seed != BENCHMARK_SEED:
        raise FittedStateError("fitted seed does not match the frozen seed")
    helper = {}
    diagnostics = getattr(fitted, "diagnostics", None) or getattr(fitted, "fit_diagnostics", None) or {}
    if isinstance(diagnostics, Mapping):
        helper = dict(diagnostics.get("helper") or {})
    if family in {"logistic", "scorecard"}:
        declared = helper.get("max_iter")
        if declared is not None and int(declared) != ADDITIVE_MAX_ITER:
            raise FittedStateError("solver did not receive the declared additive iteration budget")
    return fitted


def persist_fitted(path: Path, fitted: Any, *, recipe: Mapping[str, Any], update_year: int) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    identity = fitted_candidate_identity(fitted)
    fit_ref = fitted_raw_fit_ref(fitted)
    payload = {
        "state_version": FITTED_STATE_VERSION,
        "alias": recipe.get("alias"),
        "family": identity.family,
        "specification": identity.specification,
        "candidate_id": identity.candidate_id,
        "settings_digest": identity.settings_digest,
        "seed": identity.seed,
        "update_year": int(update_year),
        "preprocessing_token": fit_ref.preprocessing.token,
        "base_token": fit_ref.base.token,
        "fit_token": fit_ref.fit_token,
        "safeguard_version": SAFEGUARD_VERSION,
        "safeguard_eps": SAFEGUARD_EPS,
    }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(pickle.dumps(fitted, protocol=pickle.HIGHEST_PROTOCOL))
    tmp.replace(path)
    sidecar = path.with_suffix(".json")
    write_json(sidecar, payload)
    payload["sha256"] = sha256_file(path)
    payload["sidecar_sha256"] = sha256_file(sidecar)
    write_json(sidecar, payload)
    return payload


def load_fitted(
    path: Path,
    *,
    recipe: Mapping[str, Any],
    update_year: int,
    expected_sha256: str | None = None,
) -> Any:
    if not path.is_file():
        raise FittedStateError("fitted artifact is missing")
    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise FittedStateError("fitted artifact digest mismatch")
    sidecar_path = path.with_suffix(".json")
    if not sidecar_path.is_file():
        raise FittedStateError("fitted artifact sidecar is missing")
    import json

    sidecar = json.loads(sidecar_path.read_text())
    if sidecar.get("state_version") != FITTED_STATE_VERSION:
        raise FittedStateError("fitted artifact version mismatch")
    if sidecar.get("candidate_id") != recipe.get("candidate_id"):
        raise FittedStateError("fitted artifact candidate mismatch")
    if int(sidecar.get("update_year")) != int(update_year):
        raise FittedStateError("fitted artifact update mismatch")
    try:
        fitted = pickle.loads(path.read_bytes())
    except Exception as exc:  # noqa: BLE001
        raise FittedStateError("fitted artifact could not be reloaded") from exc
    if not isinstance(fitted, (FittedLogistic, FittedScorecard, FittedLightGBM)):
        raise FittedStateError("reloaded object is not a fitted base")
    identity = fitted_candidate_identity(fitted)
    fit_ref = fitted_raw_fit_ref(fitted)
    if identity.candidate_id != recipe.get("candidate_id"):
        raise FittedStateError("reloaded candidate identity does not match the frozen recipe")
    if identity.settings_digest != recipe.get("settings_digest"):
        raise FittedStateError("reloaded settings digest does not match the frozen recipe")
    if fit_ref.preprocessing.token != sidecar.get("preprocessing_token"):
        raise FittedStateError("reloaded preprocessing token mismatch")
    if fit_ref.base.token != sidecar.get("base_token"):
        raise FittedStateError("reloaded base token mismatch")
    if fit_ref.update_year != int(update_year):
        raise FittedStateError("reloaded update year mismatch")
    if isinstance(fitted, FittedLogistic):
        if not np.isfinite(fitted.intercept) or not np.isfinite(fitted.coefficients).all():
            raise FittedStateError("reloaded logistic coefficients are not finite")
    return fitted


def identity_from_recipe(recipe: Mapping[str, Any], lineage: DataLineage) -> CandidateIdentity:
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
    if identity.candidate_id != recipe.get("candidate_id"):
        raise FittedStateError("reconstructed candidate identity does not match the freeze")
    return identity
