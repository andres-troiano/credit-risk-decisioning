"""Synthetic M2.2 integration across logistic and scorecard families."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from credit_risk.analytical_dataset.m13_access import TemporalReader, TemporalTables
from credit_risk.analytical_dataset.m13_contract import FEATURE_TABLE_FIELDS, OUTCOME_TABLE_FIELDS, PREDICTOR_FIELDS
from credit_risk.predictive_benchmark.m21_access import BenchmarkAccess, fitting_target
from credit_risk.predictive_benchmark.m21_estimator import emit_margins
from credit_risk.predictive_benchmark.m22_logistic import age_band as logistic_age_band
from credit_risk.predictive_benchmark.m22_logistic import fit_logistic
from credit_risk.predictive_benchmark.m22_logistic import parse_predictor_row as parse_logistic
from credit_risk.predictive_benchmark.m22_scorecard import (
    PROFILE_CONSERVATIVE,
    ScorecardSettings,
    age_band as scorecard_age_band,
    fit_scorecard_from_training,
    parse_predictor_row as parse_scorecard,
)

INDEX = "m0.1-entry-v2"
RUN = "synthetic-m22-integration"
DATASET = "m1.1-entries-v1.1"
RECONSTRUCTION_TOLERANCE = 1e-10


def _add_months(month: str, delta: int) -> str:
    year = int(month[:4])
    mon = int(month[5:7])
    total = year * 12 + (mon - 1) + delta
    year, mon0 = divmod(total, 12)
    return f"{year:04d}-{mon0 + 1:02d}"


def _candidate(loan_id: str, month: str) -> dict[str, str]:
    return {
        "index_version": INDEX,
        "run_id": RUN,
        "dataset_version": DATASET,
        "loan_identifier": loan_id,
        "decision_month": month,
        "entry_upb": "100000.00",
        "age_at_most_six": "true",
    }


def _feature(loan_id: str, month: str, **overrides: str) -> dict[str, str]:
    row = {
        "index_version": INDEX,
        "run_id": RUN,
        "dataset_version": DATASET,
        "loan_identifier": loan_id,
        "decision_month": month,
        "classic_fico": "720",
        "original_ltv": "80",
        "original_dti": "35",
        "original_principal": "200000",
        "contractual_rate": "4.25",
        "original_term": "360",
        "loan_purpose": "P",
        "occupancy_status": "P",
        "borrower_count": "one",
        "entry_age": "2",
    }
    row.update(overrides)
    return {name: row[name] for name in FEATURE_TABLE_FIELDS}


def _outcome(loan_id: str, month: str, state: str) -> dict[str, str]:
    row = {name: "" for name in OUTCOME_TABLE_FIELDS}
    row.update(
        {
            "index_version": INDEX,
            "run_id": RUN,
            "dataset_version": "m1.2-outcomes-v1",
            "interface_version": "m1.2-outcome-fn-v1",
            "loan_identifier": loan_id,
            "decision_month": month,
            "horizon_end_month": _add_months(month, 24),
            "availability_month": _add_months(month, 27),
            "outcome_state": state,
            "binary_label": {"E": "1", "N": "0", "U": ""}[state],
            "primary_reason": {
                "E": "confirmed_event",
                "N": "complete_event_free_horizon",
                "U": "missing_history",
            }[state],
            "early_payoff": "false",
            "onset_uncertain": "false",
            "unresolved_collision": "false",
        }
    )
    for name in OUTCOME_TABLE_FIELDS:
        if name.startswith("flag_") and row[name] == "":
            row[name] = "false"
    return row


def _training_profile(index: int) -> tuple[dict[str, str], str]:
    fico_level = index % 8
    events_by_level = (5, 4, 3, 3, 2, 2, 2, 2)
    event = (index // 8) < events_by_level[fico_level]
    return (
        {
            "classic_fico": str(640 + fico_level * 20),
            "original_ltv": str(70 + (index % 5) * 5),
            "original_dti": "" if index % 11 == 0 else str(index % 40),
            "original_principal": str(120000 + (index % 7) * 10000),
            "contractual_rate": f"{3.5 + (index % 6) * 0.25:.2f}",
            "original_term": ("120", "180", "240", "300", "360", "200")[index % 6],
            "loan_purpose": ("P", "C", "N", "R")[index % 4],
            "occupancy_status": ("P", "I", "S")[index % 3],
            "borrower_count": ("one", "multiple")[index % 2],
            "entry_age": str((0, 1, 2, 6, 7, 12, 13)[index % 7]),
        },
        "E" if event else "N",
    )


def _tables(*, mutate_future: bool = False, extra_score: bool = False) -> TemporalTables:
    candidates = []
    features = []
    outcomes = []
    for index in range(64):
        loan_id = f"TR{index:03d}"
        month = "2007-01" if index < 32 else "2010-06"
        overrides, state = _training_profile(index)
        candidates.append(_candidate(loan_id, month))
        features.append(_feature(loan_id, month, **overrides))
        outcomes.append(_outcome(loan_id, month, state))
    for loan_id, month, state, fico in (
        ("CAL-N", "2011-11", "N", "710"),
        ("CAL-E", "2012-08", "E", "650"),
        ("SCORE-N", "2015-01", "N", "740"),
        ("SCORE-U", "2015-01", "U", "630"),
        ("SCORE-ZERO", "2015-01", "N", "700"),
    ):
        overrides = {"classic_fico": fico}
        if loan_id == "SCORE-ZERO":
            overrides.update({"original_dti": "0", "entry_age": "0"})
        if loan_id == "SCORE-N":
            overrides.update({"original_dti": "", "loan_purpose": "C"})
        if mutate_future and loan_id.startswith("CAL"):
            state = "E" if state == "N" else "N"
            overrides["classic_fico"] = "800"
        if mutate_future and loan_id == "SCORE-N":
            overrides["classic_fico"] = "610"
        candidates.append(_candidate(loan_id, month))
        features.append(_feature(loan_id, month, **overrides))
        outcomes.append(_outcome(loan_id, month, state))
    if extra_score:
        candidates.append(_candidate("SCORE-EXTRA", "2015-01"))
        features.append(_feature("SCORE-EXTRA", "2015-01", classic_fico="810", original_term="300"))
        outcomes.append(_outcome("SCORE-EXTRA", "2015-01", "N"))
    return TemporalTables(
        candidates=candidates,
        features=features,
        outcomes=outcomes,
        run_id=RUN,
        index_version=INDEX,
    )


def _scorecard_settings() -> ScorecardSettings:
    return ScorecardSettings(
        profile=PROFILE_CONSERVATIVE,
        min_share=0.05,
        min_events=2,
        min_negatives=2,
        max_ordinary_bins=5,
        l2=1.0,
    )


def _fit_all(access: BenchmarkAccess):
    train = access.training(2015)
    target = fitting_target(train)
    linear = fit_logistic(
        train.keys,
        train.predictors,
        target,
        specification="linear",
        l2=1.0,
        lineage=access.lineage,
        update_year=2015,
        seed=5,
        term_vocabulary="expanded",
    )
    spline = fit_logistic(
        train.keys,
        train.predictors,
        target,
        specification="spline",
        l2=1.0,
        lineage=access.lineage,
        update_year=2015,
        seed=5,
        term_vocabulary="expanded",
    )
    scorecard = fit_scorecard_from_training(access, 2015, settings=_scorecard_settings())
    return train, target, linear, spline, scorecard


def test_canonical_levels_match_across_families() -> None:
    ages = (0, 1, 2, 6, 7, 12, 13)
    assert [logistic_age_band(age) for age in ages] == [scorecard_age_band(age) for age in ages]
    row = {name: "1" for name in PREDICTOR_FIELDS}
    row.update(
        {
            "classic_fico": "720",
            "original_ltv": "80",
            "original_dti": "0",
            "original_principal": "200000",
            "contractual_rate": "4.25",
            "original_term": "120",
            "loan_purpose": "P",
            "occupancy_status": "S",
            "borrower_count": "multiple",
            "entry_age": "6",
        }
    )
    logistic = parse_logistic(row)
    scorecard = parse_scorecard(row)
    assert logistic["original_dti"] == 0.0
    assert scorecard.numeric["original_dti"] == 0.0
    assert logistic["original_term"] == 120
    assert scorecard.categorical["original_term"] == "120"
    compact = parse_scorecard(row, term_vocabulary=(180, 240, 360))
    assert compact.categorical["original_term"] == "other"
    assert logistic["loan_purpose"] == scorecard.categorical["loan_purpose"] == "P"
    assert logistic["occupancy_status"] == scorecard.categorical["occupancy_status"] == "S"
    assert logistic["borrower_count"] == scorecard.categorical["borrower_count"] == "multiple"
    assert logistic["age_band"] == scorecard.categorical["entry_age"] == "2-6"


def test_three_models_share_training_score_and_reconstruct() -> None:
    access = BenchmarkAccess(TemporalReader(_tables()))
    train, target, linear, spline, scorecard = _fit_all(access)
    scored = access.monthly_scoring("2015-01")
    assert {key.loan_identifier for key in scored.keys} == {"SCORE-N", "SCORE-U", "SCORE-ZERO"}
    assert "SCORE-U" in {key.loan_identifier for key in scored.keys}
    assert train.keys
    assert set(target) == {0, 1}
    identities = {
        linear.identity.candidate_id,
        spline.identity.candidate_id,
        scorecard.candidate.candidate_id,
    }
    assert len(identities) == 3
    assert linear.identity.family == spline.identity.family == "logistic"
    assert scorecard.candidate.family == "scorecard"
    assert linear.fit_ref.mapping_variant == spline.fit_ref.mapping_variant == "raw"
    assert scorecard.raw_fit_ref().mapping_variant == "raw"
    models = {
        "linear": linear,
        "spline": spline,
        "scorecard": scorecard,
    }
    fingerprints = {
        "linear": linear.learned_fingerprint(),
        "spline": spline.learned_fingerprint(),
        "scorecard": (scorecard.representation, scorecard.intercept, scorecard.coef),
    }
    baseline = {}
    for name, model in models.items():
        margins = emit_margins(model, scored.keys, scored.predictors, expected_keys=scored.keys)
        assert len(margins) == len(scored.keys)
        assert all(np.isfinite(margins))
        reconstructed = []
        if name == "scorecard":
            reconstructed = [model.reconstruct_margin(row) for row in scored.predictors]
        else:
            design = model.transformed_design(scored.keys, scored.predictors)
            reconstructed = list(model.intercept + design @ model.coefficients)
        errors = [abs(left - right) for left, right in zip(margins, reconstructed, strict=True)]
        assert max(errors) <= RECONSTRUCTION_TOLERANCE
        baseline[name] = {
            key.loan_identifier: margin
            for key, margin in zip(scored.keys, margins, strict=True)
        }

    reordered_keys = tuple(reversed(scored.keys))
    reordered_predictors = tuple(reversed(scored.predictors))
    for name, model in models.items():
        reordered = {
            key.loan_identifier: margin
            for key, margin in zip(
                reordered_keys,
                emit_margins(model, reordered_keys, reordered_predictors),
                strict=True,
            )
        }
        assert reordered == pytest.approx(baseline[name])

    extra = BenchmarkAccess(TemporalReader(_tables(extra_score=True))).monthly_scoring("2015-01")
    for name, model in models.items():
        extra_map = {
            key.loan_identifier: margin
            for key, margin in zip(
                extra.keys,
                emit_margins(model, extra.keys, extra.predictors),
                strict=True,
            )
        }
        assert extra_map["SCORE-ZERO"] == pytest.approx(baseline[name]["SCORE-ZERO"])
        assert extra_map["SCORE-U"] == pytest.approx(baseline[name]["SCORE-U"])

    mutated = BenchmarkAccess(TemporalReader(_tables(mutate_future=True)))
    _train_after, _target_after, linear_after, spline_after, scorecard_after = _fit_all(mutated)
    scored_after = mutated.monthly_scoring("2015-01")
    after_models = {"linear": linear_after, "spline": spline_after, "scorecard": scorecard_after}
    for name, model in after_models.items():
        after_map = {
            key.loan_identifier: margin
            for key, margin in zip(
                scored_after.keys,
                emit_margins(model, scored_after.keys, scored_after.predictors),
                strict=True,
            )
        }
        assert after_map["SCORE-U"] == pytest.approx(baseline[name]["SCORE-U"])
        assert after_map["SCORE-ZERO"] == pytest.approx(baseline[name]["SCORE-ZERO"])
        assert after_map["SCORE-N"] != pytest.approx(baseline[name]["SCORE-N"])

    changed = deepcopy(list(scored.predictors))
    for row in changed:
        if row["classic_fico"] == "630":
            row["classic_fico"] = "800"
    for name, model in models.items():
        changed_map = {
            key.loan_identifier: margin
            for key, margin in zip(
                scored.keys,
                emit_margins(model, scored.keys, tuple(changed)),
                strict=True,
            )
        }
        assert changed_map["SCORE-N"] == pytest.approx(baseline[name]["SCORE-N"])
        assert changed_map["SCORE-ZERO"] == pytest.approx(baseline[name]["SCORE-ZERO"])

    assert linear.learned_fingerprint() == fingerprints["linear"]
    assert spline.learned_fingerprint() == fingerprints["spline"]
    assert (scorecard.representation, scorecard.intercept, scorecard.coef) == fingerprints["scorecard"]
    assert all("binary_label" not in row and "entry_upb" not in row for row in scored.predictors)
    assert PREDICTOR_FIELDS == tuple(scored.predictors[0])
