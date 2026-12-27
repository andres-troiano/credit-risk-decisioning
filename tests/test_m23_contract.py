"""Independent synthetic contract checks for the four M2.3 fitted bases.

Expectations in this module were written from the research design, M1 schema,
M2.1 public interfaces and the M2 plan before inspecting any M2.3
implementation. Synthetic inputs only.
"""

from __future__ import annotations

import math
import statistics
from copy import deepcopy
from typing import Any

import pytest

from credit_risk.analytical_dataset.m1_features import (
    normalize_occupancy,
    normalize_original_dti,
    normalize_original_term,
    normalize_purpose,
)
from credit_risk.analytical_dataset.m13_access import KeyRow, TemporalReader, TemporalTables
from credit_risk.analytical_dataset.m13_contract import FEATURE_TABLE_FIELDS, OUTCOME_TABLE_FIELDS, PREDICTOR_FIELDS
from credit_risk.predictive_benchmark.m21_access import BenchmarkAccess, fitting_target
from credit_risk.predictive_benchmark.m21_estimator import EstimatorContractError, emit_margins
from credit_risk.predictive_benchmark.m21_predictions import records_from_margins, validate_complete_coverage
from credit_risk.predictive_benchmark.m22_logistic import fit_logistic
from credit_risk.predictive_benchmark.m22_scorecard import (
    COMPACT_TERM_VOCABULARY,
    DEFAULT_TERM_VOCABULARY,
    PROFILE_CONSERVATIVE,
    ScorecardSettings,
    fit_scorecard_from_training,
    parse_predictor_row as parse_scorecard,
    support_report as scorecard_support_report,
)

INDEX = "m0.1-entry-v2"
RUN = "synthetic-m23-contract"
DATASET = "m1.1-entries-v1.1"
UPDATE_YEAR = 2015
SCORING_MONTH = "2015-01"
TRAIN_START = "2006-10"
TRAIN_END = "2011-09"
CAL_START = "2011-10"
CAL_END = "2012-09"
MARGIN_TOLERANCE = 1e-9
MATCHED_L2 = 1.0
SEED = 42
ADDITIVE_SPECS = ("linear", "spline", "scorecard")
ALL_SPECS = ADDITIVE_SPECS + ("lightgbm",)

# Independent January 2015 membership from the M2 plan calendar table.
# Training Oct 2006–Sep 2011, calibration Oct 2011–Sep 2012, scoring Jan 2015.
EXPECTED_TRAINING_KEYS: tuple[tuple[str, str, int], ...] = (
    ("TR-E01", "2006-10", 1),
    ("TR-N01", "2006-11", 0),
    ("TR-E02", "2007-03", 1),
    ("TR-N02", "2007-05", 0),
    ("TR-E03", "2007-08", 1),
    ("TR-E08", "2007-11", 1),
    ("TR-N03", "2008-01", 0),
    ("TR-E04", "2008-02", 1),
    ("TR-N10", "2008-06", 0),
    ("TR-N04", "2008-09", 0),
    ("TR-E05", "2008-11", 1),
    ("TR-E06", "2009-04", 1),
    ("TR-N05", "2009-08", 0),
    ("TR-E09", "2009-12", 1),
    ("TR-N06", "2010-02", 0),
    ("TR-E07", "2010-06", 1),
    ("TR-N11", "2010-09", 0),
    ("TR-N09", "2010-11", 0),
    ("TR-N07", "2011-03", 0),
    ("TR-N08", "2011-09", 0),
)
# Hand-computed from the declared resolved training FICO values:
# 620,630,640,645,650,655,660,670,680,700,710,720,745,750,760,770,780,790,800,810
# n=20, middle pair 700 and 710, median 705.
EXPECTED_TRAINING_FICO_MEDIAN = 705.0
EXPECTED_SCORING_IDS: tuple[str, ...] = (
    "S-AGE2",
    "S-AGE6",
    "S-DTI0",
    "S-DTIM",
    "S-HIGH",
    "S-LOW",
    "S-TERM120",
    "S-TWIN",
    "S-UNRES",
    "S-UNSEEN",
)
EXPECTED_AGE_BANDS: tuple[tuple[int, str], ...] = (
    (0, "0"),
    (1, "1"),
    (2, "2-6"),
    (6, "2-6"),
    (7, "7-12"),
    (12, "7-12"),
    (13, "13+"),
)


def _add_months(month: str, delta: int) -> str:
    year = int(month[:4])
    mon = int(month[5:7])
    total = year * 12 + (mon - 1) + delta
    year, mon0 = divmod(total, 12)
    return f"{year:04d}-{mon0 + 1:02d}"


def _candidate(loan_id: str, month: str, upb: str = "100000.00") -> dict[str, str]:
    return {
        "index_version": INDEX,
        "run_id": RUN,
        "dataset_version": DATASET,
        "loan_identifier": loan_id,
        "decision_month": month,
        "entry_upb": upb,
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


def _predictor(**overrides: str) -> dict[str, str]:
    row = {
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
    return {name: row[name] for name in PREDICTOR_FIELDS}


# Training profiles: FICO is a known-direction signal with class overlap so
# scorecard ordinary bins can contain both events and negatives. Occupancy S
# is withheld. Training FICO is complete so a later missing FICO is unseen.
_TRAINING_LOANS: tuple[tuple[str, str, str, dict[str, str]], ...] = (
    ("TR-E01", "2006-10", "E", {"classic_fico": "620", "original_dti": "0", "entry_age": "0"}),
    ("TR-N01", "2006-11", "N", {"classic_fico": "640", "original_dti": "30", "entry_age": "2"}),
    (
        "TR-E02",
        "2007-03",
        "E",
        {
            "classic_fico": "650",
            "original_dti": "22",
            "original_term": "180",
            "loan_purpose": "C",
            "borrower_count": "multiple",
            "entry_age": "1",
        },
    ),
    (
        "TR-N02",
        "2007-05",
        "N",
        {"classic_fico": "750", "original_dti": "0", "original_term": "180", "loan_purpose": "C"},
    ),
    (
        "TR-E03",
        "2007-08",
        "E",
        {
            "classic_fico": "660",
            "original_dti": "",
            "original_term": "120",
            "occupancy_status": "I",
        },
    ),
    ("TR-E08", "2007-11", "E", {"classic_fico": "700", "original_dti": "33", "entry_age": "3"}),
    (
        "TR-N03",
        "2008-01",
        "N",
        {
            "classic_fico": "760",
            "original_dti": "",
            "original_term": "240",
            "occupancy_status": "I",
            "borrower_count": "multiple",
            "entry_age": "4",
        },
    ),
    (
        "TR-E04",
        "2008-02",
        "E",
        {
            "classic_fico": "780",
            "original_term": "240",
            "loan_purpose": "N",
            "entry_age": "6",
        },
    ),
    ("TR-N10", "2008-06", "N", {"classic_fico": "710", "original_dti": "27", "entry_age": "4"}),
    (
        "TR-N04",
        "2008-09",
        "N",
        {
            "classic_fico": "670",
            "original_term": "300",
            "loan_purpose": "N",
            "entry_age": "8",
        },
    ),
    (
        "TR-E05",
        "2008-11",
        "E",
        {
            "classic_fico": "630",
            "original_dti": "40",
            "original_term": "300",
            "borrower_count": "multiple",
            "entry_age": "7",
        },
    ),
    (
        "TR-E06",
        "2009-04",
        "E",
        {
            "classic_fico": "645",
            "original_dti": "28",
            "loan_purpose": "R",
            "occupancy_status": "I",
            "entry_age": "12",
        },
    ),
    ("TR-N05", "2009-08", "N", {"classic_fico": "790", "original_term": "120", "entry_age": "9"}),
    ("TR-E09", "2009-12", "E", {"classic_fico": "680", "original_dti": "31", "entry_age": "11"}),
    (
        "TR-N06",
        "2010-02",
        "N",
        {
            "classic_fico": "800",
            "original_dti": "25",
            "loan_purpose": "C",
            "occupancy_status": "I",
            "borrower_count": "multiple",
            "entry_age": "1",
        },
    ),
    (
        "TR-E07",
        "2010-06",
        "E",
        {"classic_fico": "655", "original_dti": "18", "original_term": "200", "entry_age": "13"},
    ),
    ("TR-N11", "2010-09", "N", {"classic_fico": "770", "original_dti": "24", "entry_age": "10"}),
    (
        "TR-N09",
        "2010-11",
        "N",
        {
            "classic_fico": "745",
            "original_dti": "42",
            "original_term": "240",
            "loan_purpose": "R",
            "borrower_count": "multiple",
            "entry_age": "14",
        },
    ),
    (
        "TR-N07",
        "2011-03",
        "N",
        {"classic_fico": "810", "original_dti": "20", "original_term": "480", "entry_age": "0"},
    ),
    ("TR-N08", "2011-09", "N", {"classic_fico": "720", "original_dti": "15", "entry_age": "5"}),
)

_SCORING_LOANS: tuple[tuple[str, str, dict[str, str]], ...] = (
    ("S-LOW", "N", {"classic_fico": "630"}),
    ("S-HIGH", "E", {"classic_fico": "790"}),
    ("S-TWIN", "N", {"classic_fico": "630"}),
    ("S-UNRES", "U", {"classic_fico": "700"}),
    ("S-DTI0", "N", {"classic_fico": "720", "original_dti": "0", "entry_age": "0"}),
    ("S-DTIM", "N", {"classic_fico": "720", "original_dti": ""}),
    ("S-AGE2", "N", {"classic_fico": "720", "entry_age": "2"}),
    ("S-AGE6", "N", {"classic_fico": "720", "entry_age": "6"}),
    ("S-UNSEEN", "N", {"classic_fico": "720", "occupancy_status": "S"}),
    ("S-TERM120", "N", {"classic_fico": "720", "original_term": "120"}),
)


def _tables(
    *,
    future_labels: bool = False,
    mutate_calibration: bool = False,
    extra_score: bool = False,
    drop_twin: bool = False,
    perturb_unrelated: bool = False,
    alter_exposure: bool = False,
) -> TemporalTables:
    candidates: list[dict[str, str]] = []
    features: list[dict[str, str]] = []
    outcomes: list[dict[str, str]] = []

    def add(loan_id: str, month: str, state: str, overrides: dict[str, str], upb: str) -> None:
        candidates.append(_candidate(loan_id, month, upb))
        features.append(_feature(loan_id, month, **overrides))
        outcomes.append(_outcome(loan_id, month, state))

    for loan_id, month, state, overrides in _TRAINING_LOANS:
        add(loan_id, month, state, overrides, "110000.00")
    add("TR-U", "2009-06", "U", {"classic_fico": "500"}, "111000.00")
    add("TR-BEFORE", "2006-09", "N", {"classic_fico": "500"}, "112000.00")
    add("CAL-N", "2011-10", "N", {"classic_fico": "710"}, "113000.00")
    add("CAL-E", "2012-09", "E", {"classic_fico": "650"}, "114000.00")
    add("CAL-U", "2012-09", "U", {"classic_fico": "640"}, "115000.00")
    add("GAP-E", "2012-10", "E", {"classic_fico": "610"}, "116000.00")
    for loan_id, state, overrides in _SCORING_LOANS:
        if drop_twin and loan_id == "S-TWIN":
            continue
        upb = "250000.00" if alter_exposure and loan_id == "S-LOW" else "120000.00"
        local_state = state
        local_overrides = dict(overrides)
        if future_labels and loan_id == "S-LOW":
            local_state = "E"
        if future_labels and loan_id == "S-UNRES":
            local_state = "N"
        if perturb_unrelated and loan_id == "S-UNSEEN":
            local_overrides["classic_fico"] = "500"
            local_overrides["original_dti"] = "60"
        add(loan_id, SCORING_MONTH, local_state, local_overrides, upb)
    if extra_score:
        add("S-EXTRA", SCORING_MONTH, "N", {"classic_fico": "505", "original_term": "300"}, "130000.00")
    add("FUTURE", "2016-01", "N", {"classic_fico": "705"}, "140000.00")

    tables = TemporalTables(
        candidates=candidates,
        features=features,
        outcomes=outcomes,
        run_id=RUN,
        index_version=INDEX,
    )
    if mutate_calibration:
        mutated_features = deepcopy(tables.features)
        mutated_outcomes = deepcopy(tables.outcomes or [])
        for row in mutated_features:
            if row["loan_identifier"] in {"CAL-N", "CAL-E", "CAL-U"}:
                row["classic_fico"] = "800"
                row["original_dti"] = "10"
        for row in mutated_outcomes:
            if row["loan_identifier"] == "CAL-N":
                row["outcome_state"] = "E"
                row["binary_label"] = "1"
            elif row["loan_identifier"] == "CAL-E":
                row["outcome_state"] = "N"
                row["binary_label"] = "0"
        tables = TemporalTables(
            candidates=tables.candidates,
            features=mutated_features,
            outcomes=mutated_outcomes,
            run_id=RUN,
            index_version=INDEX,
        )
    return tables


def _access(**table_kwargs: Any) -> BenchmarkAccess:
    return BenchmarkAccess(TemporalReader(_tables(**table_kwargs)))


def _scorecard_settings(*, term_vocabulary: str = "expanded") -> ScorecardSettings:
    vocabulary = DEFAULT_TERM_VOCABULARY if term_vocabulary == "expanded" else COMPACT_TERM_VOCABULARY
    return ScorecardSettings(
        profile=PROFILE_CONSERVATIVE,
        min_share=0.05,
        min_events=1,
        min_negatives=1,
        max_ordinary_bins=5,
        l2=MATCHED_L2,
        h=20.0,
        seed=SEED,
        term_vocabulary=vocabulary,
    )


def _lightgbm_settings(*, term_vocabulary: str = "expanded"):
    from credit_risk.predictive_benchmark.m23_lightgbm import LightGBMSettings

    return LightGBMSettings(
        num_leaves=7,
        max_depth=3,
        min_data_in_leaf=4,
        lambda_l2=1.0,
        num_boost_round=12,
        learning_rate=0.1,
        seed=SEED,
        term_vocabulary=term_vocabulary,
    )


def _fit(spec: str, access: BenchmarkAccess, *, term_vocabulary: str = "expanded"):
    if spec in {"linear", "spline"}:
        train = access.training(UPDATE_YEAR)
        return fit_logistic(
            train.keys,
            train.predictors,
            fitting_target(train),
            specification=spec,
            l2=MATCHED_L2,
            lineage=access.lineage,
            update_year=UPDATE_YEAR,
            seed=SEED,
            term_vocabulary=term_vocabulary,
        )
    if spec == "scorecard":
        return fit_scorecard_from_training(
            access,
            UPDATE_YEAR,
            settings=_scorecard_settings(term_vocabulary=term_vocabulary),
        )
    if spec == "lightgbm":
        from credit_risk.predictive_benchmark.m23_lightgbm import fit_lightgbm_from_training

        return fit_lightgbm_from_training(
            access,
            UPDATE_YEAR,
            settings=_lightgbm_settings(term_vocabulary=term_vocabulary),
        )
    raise AssertionError(f"unknown specification {spec}")


def _identity(model: Any, spec: str):
    if spec == "scorecard":
        return model.candidate
    return model.identity


def _fit_ref(model: Any, spec: str):
    if spec == "scorecard":
        return model.raw_fit_ref()
    return model.fit_ref


def _state_token(model: Any, spec: str) -> tuple[Any, ...]:
    identity = _identity(model, spec)
    fit_ref = _fit_ref(model, spec)
    extra: tuple[Any, ...]
    if spec in {"linear", "spline"}:
        extra = model.learned_fingerprint()
    elif spec == "scorecard":
        extra = (model.intercept, model.coef, model.representation)
    else:
        extra = model.learned_fingerprint()
    return (identity.candidate_id, fit_ref.fit_token, extra)


def _margins_by_id(keys, margins) -> dict[str, float]:
    return {key.loan_identifier: float(margin) for key, margin in zip(keys, margins, strict=True)}


def _independent_age_band(age: int) -> str:
    for boundary, band in EXPECTED_AGE_BANDS:
        if age == boundary:
            return band
    if 2 <= age <= 6:
        return "2-6"
    if 7 <= age <= 12:
        return "7-12"
    if age >= 13:
        return "13+"
    raise AssertionError("age is outside the documented domain")


def _training_fico_median() -> float:
    values = [float(overrides.get("classic_fico", "720")) for _id, _month, _state, overrides in _TRAINING_LOANS]
    median = float(statistics.median(values))
    assert median == EXPECTED_TRAINING_FICO_MEDIAN
    return median


def test_source_normalization_is_distinct_from_canonical_tokens() -> None:
    assert normalize_original_dti("") is None
    assert normalize_original_dti("0") == "0"
    assert normalize_original_dti("999") is None
    assert normalize_purpose("p") == "P"
    assert normalize_purpose("9") is None
    assert normalize_occupancy("i") == "I"
    assert normalize_occupancy("9") is None
    assert normalize_original_term("0") == "0"
    assert normalize_original_term("") is None


def test_independent_membership_and_fitting_target() -> None:
    access = _access()
    train = access.training(UPDATE_YEAR)
    cal = access.primary_calibration(UPDATE_YEAR)
    scored = access.monthly_scoring(SCORING_MONTH)
    assert train.window_start == TRAIN_START
    assert train.window_end == TRAIN_END
    assert cal.window_start == CAL_START
    assert cal.window_end == CAL_END
    observed_train = tuple(
        (key.loan_identifier, key.decision_month, label)
        for key, label in zip(train.keys, train.labels, strict=True)
    )
    assert observed_train == EXPECTED_TRAINING_KEYS
    assert fitting_target(train) == tuple(label for _id, _month, label in EXPECTED_TRAINING_KEYS)
    assert set(fitting_target(train)) == {0, 1}
    train_ids = {key.loan_identifier for key in train.keys}
    assert "TR-U" not in train_ids
    assert "TR-BEFORE" not in train_ids
    assert "CAL-N" not in train_ids
    assert "GAP-E" not in train_ids
    assert tuple(key.loan_identifier for key in scored.keys) == EXPECTED_SCORING_IDS
    assert "S-UNRES" in {key.loan_identifier for key in scored.keys}
    assert tuple(scored.predictors[0]) == PREDICTOR_FIELDS
    assert "entry_upb" not in scored.predictors[0]
    assert "binary_label" not in scored.predictors[0]
    dti_by_id = {
        key.loan_identifier: predictor["original_dti"]
        for key, predictor in zip(scored.keys, scored.predictors, strict=True)
    }
    assert dti_by_id["S-DTI0"] == "0"
    assert dti_by_id["S-DTIM"] == ""


@pytest.mark.parametrize("spec", ALL_SPECS)
def test_common_fit_and_score_contract(spec: str) -> None:
    access = _access()
    train = access.training(UPDATE_YEAR)
    scored = access.monthly_scoring(SCORING_MONTH)
    model = _fit(spec, access)
    identity = _identity(model, spec)
    fit_ref = _fit_ref(model, spec)
    expected_family = "logistic" if spec in {"linear", "spline"} else spec
    assert identity.family == expected_family
    assert identity.specification == spec if spec != "scorecard" else identity.specification == "scorecard"
    assert identity.lineage == access.lineage
    assert fit_ref.lineage == access.lineage
    assert fit_ref.update_year == UPDATE_YEAR
    assert fit_ref.mapping_variant == "raw"
    assert fit_ref.calibration_scenario == "resolved_only"
    assert fit_ref.mapping is None
    margins = emit_margins(model, scored.keys, scored.predictors)
    assert len(margins) == len(EXPECTED_SCORING_IDS)
    by_id = _margins_by_id(scored.keys, margins)
    assert set(by_id) == set(EXPECTED_SCORING_IDS)
    assert all(math.isfinite(value) for value in margins)
    assert "S-UNRES" in by_id
    # Held-out pair that differs only by the known-direction FICO signal.
    assert by_id["S-LOW"] > by_id["S-HIGH"]
    records = records_from_margins(fit_ref, scored.keys, margins)
    validate_complete_coverage(
        records,
        scored.keys,
        lineage=access.lineage,
        candidate=identity,
        update_year=UPDATE_YEAR,
        scoring_month=SCORING_MONTH,
        mapping_variant="raw",
        calibration_scenario="resolved_only",
        source_launch=scored.source_launch,
        fit=fit_ref,
    )
    assert {key.loan_identifier for key in train.keys} == {item[0] for item in EXPECTED_TRAINING_KEYS}


def test_specification_identities_are_distinct() -> None:
    access = _access()
    identities = []
    for spec in ADDITIVE_SPECS:
        model = _fit(spec, access)
        identities.append(_identity(model, spec).candidate_id)
    assert len(set(identities)) == len(ADDITIVE_SPECS)


@pytest.mark.parametrize("spec", ALL_SPECS)
def test_scoring_pool_invariance_and_metadata_isolation(spec: str) -> None:
    access = _access()
    model = _fit(spec, access)
    before_state = _state_token(model, spec)
    scored = access.monthly_scoring(SCORING_MONTH)
    baseline = _margins_by_id(scored.keys, emit_margins(model, scored.keys, scored.predictors))

    reversed_keys = tuple(reversed(scored.keys))
    reversed_predictors = tuple(reversed(scored.predictors))
    permuted = _margins_by_id(
        reversed_keys,
        emit_margins(model, reversed_keys, reversed_predictors),
    )
    assert permuted["S-LOW"] == pytest.approx(baseline["S-LOW"], abs=MARGIN_TOLERANCE)

    target_index = [key.loan_identifier for key in scored.keys].index("S-LOW")
    alone = emit_margins(
        model,
        (scored.keys[target_index],),
        (scored.predictors[target_index],),
    )
    assert alone[0] == pytest.approx(baseline["S-LOW"], abs=MARGIN_TOLERANCE)

    for kwargs in (
        {"extra_score": True},
        {"drop_twin": True},
        {"perturb_unrelated": True},
        {"alter_exposure": True},
    ):
        altered = _access(**kwargs).monthly_scoring(SCORING_MONTH)
        altered_margins = _margins_by_id(
            altered.keys,
            emit_margins(model, altered.keys, altered.predictors),
        )
        assert altered_margins["S-LOW"] == pytest.approx(baseline["S-LOW"], abs=MARGIN_TOLERANCE)

    twin_keys = (
        KeyRow("S-LOW", SCORING_MONTH),
        KeyRow("ALT-KEY", SCORING_MONTH),
    )
    twin_predictors = (scored.predictors[target_index], scored.predictors[target_index])
    twin_margins = emit_margins(model, twin_keys, twin_predictors)
    assert twin_margins[0] == pytest.approx(twin_margins[1], abs=MARGIN_TOLERANCE)
    assert twin_margins[0] == pytest.approx(baseline["S-LOW"], abs=MARGIN_TOLERANCE)
    assert _state_token(model, spec) == before_state


@pytest.mark.parametrize("spec", ALL_SPECS)
def test_later_labels_and_calibration_do_not_change_earlier_fit(spec: str) -> None:
    original = _access()
    model = _fit(spec, original)
    train_before = original.training(UPDATE_YEAR)
    scored_before = original.monthly_scoring(SCORING_MONTH)
    margins_before = _margins_by_id(
        scored_before.keys,
        emit_margins(model, scored_before.keys, scored_before.predictors),
    )

    perturbed = _access(future_labels=True, mutate_calibration=True)
    train_after = perturbed.training(UPDATE_YEAR)
    scored_after = perturbed.monthly_scoring(SCORING_MONTH)
    assert train_after.keys == train_before.keys
    assert train_after.predictors == train_before.predictors
    assert fitting_target(train_after) == fitting_target(train_before)
    assert scored_after.keys == scored_before.keys
    assert scored_after.predictors == scored_before.predictors

    refit = _fit(spec, perturbed)
    margins_after = _margins_by_id(
        scored_after.keys,
        emit_margins(refit, scored_after.keys, scored_after.predictors),
    )
    for loan_id in EXPECTED_SCORING_IDS:
        assert margins_after[loan_id] == pytest.approx(margins_before[loan_id], abs=MARGIN_TOLERANCE)
    assert math.isfinite(margins_after["S-UNRES"])


@pytest.mark.parametrize("spec", ALL_SPECS)
def test_estimator_rejects_leaks_misalignment_and_invalid_canonical_rows(spec: str) -> None:
    access = _access()
    model = _fit(spec, access)
    scored = access.monthly_scoring(SCORING_MONTH)
    key = (scored.keys[0],)
    good = dict(scored.predictors[0])

    leaked = dict(good)
    leaked["binary_label"] = "1"
    with pytest.raises((EstimatorContractError, ValueError, RuntimeError)):
        emit_margins(model, key, (leaked,))

    with pytest.raises((EstimatorContractError, ValueError, RuntimeError)):
        emit_margins(model, scored.keys, scored.predictors[:-1])

    swapped_keys = (scored.keys[1], scored.keys[0], *scored.keys[2:])
    with pytest.raises((EstimatorContractError, ValueError, RuntimeError)):
        emit_margins(
            model,
            scored.keys,
            scored.predictors,
            expected_keys=swapped_keys,
        )

    for overrides in (
        {"original_dti": "999"},
        {"loan_purpose": "p"},
        {"occupancy_status": "p"},
        {"original_term": "0"},
    ):
        bad = dict(good)
        bad.update(overrides)
        with pytest.raises((EstimatorContractError, ValueError, RuntimeError)):
            emit_margins(model, key, (bad,))


@pytest.mark.parametrize("spec", ALL_SPECS)
def test_blank_dti_zero_dti_and_unseen_level_are_scored(spec: str) -> None:
    access = _access()
    model = _fit(spec, access)
    scored = access.monthly_scoring(SCORING_MONTH)
    by_id = {
        key.loan_identifier: predictor
        for key, predictor in zip(scored.keys, scored.predictors, strict=True)
    }
    margins = _margins_by_id(scored.keys, emit_margins(model, scored.keys, scored.predictors))
    assert by_id["S-DTI0"]["original_dti"] == "0"
    assert by_id["S-DTIM"]["original_dti"] == ""
    assert math.isfinite(margins["S-DTI0"])
    assert math.isfinite(margins["S-DTIM"])
    assert math.isfinite(margins["S-UNSEEN"])
    if spec in {"linear", "spline", "lightgbm"}:
        report = model.support_report(scored.keys, scored.predictors)
        missing = {row["loan_identifier"]: row["missing"]["original_dti"] for row in report}
        assert missing["S-DTI0"] is False
        assert missing["S-DTIM"] is True
        if spec == "lightgbm":
            design = model.transformed_design(scored.keys, scored.predictors)
            dti_index = model.column_names.index("original_dti")
            ids = [key.loan_identifier for key in scored.keys]
            assert design[ids.index("S-DTI0"), dti_index] == 0.0
            assert math.isnan(design[ids.index("S-DTIM"), dti_index])
    elif spec == "scorecard":
        parsed_zero = parse_scorecard(by_id["S-DTI0"])
        parsed_blank = parse_scorecard(by_id["S-DTIM"])
        assert parsed_zero.numeric["original_dti"] == 0.0
        assert parsed_blank.numeric["original_dti"] is None
        report = scorecard_support_report(model.representation, scored.predictors)
        assert report["fields"]["original_dti"]["missing"] >= 1
        assert report["fields"]["occupancy_status"]["unseen_valid"] >= 1


@pytest.mark.parametrize("spec", ADDITIVE_SPECS)
def test_additive_age_is_banded(spec: str) -> None:
    access = _access()
    model = _fit(spec, access)
    scored = access.monthly_scoring(SCORING_MONTH)
    by_id = _margins_by_id(scored.keys, emit_margins(model, scored.keys, scored.predictors))
    assert by_id["S-AGE2"] == pytest.approx(by_id["S-AGE6"], abs=MARGIN_TOLERANCE)
    rows = {
        key.loan_identifier: predictor
        for key, predictor in zip(scored.keys, scored.predictors, strict=True)
    }
    if spec in {"linear", "spline"}:
        design = model.transformed_design(scored.keys, scored.predictors)
        band_index = model.column_names.index("entry_age.2-6")
        ids = [key.loan_identifier for key in scored.keys]
        assert design[ids.index("S-AGE2"), band_index] == 1.0
        assert design[ids.index("S-AGE6"), band_index] == 1.0
        for age, band in EXPECTED_AGE_BANDS:
            parsed_age = _predictor(entry_age=str(age))
            from credit_risk.predictive_benchmark.m22_logistic import parse_predictor_row

            assert parse_predictor_row(parsed_age)["age_band"] == band
            assert _independent_age_band(age) == band
    else:
        assert parse_scorecard(rows["S-AGE2"]).categorical["entry_age"] == "2-6"
        assert parse_scorecard(rows["S-AGE6"]).categorical["entry_age"] == "2-6"
        for age, band in EXPECTED_AGE_BANDS:
            assert parse_scorecard(_predictor(entry_age=str(age))).categorical["entry_age"] == band


def test_additive_term_vocabularies_use_direct_encoding_evidence() -> None:
    access = _access()
    expanded = _fit("linear", access, term_vocabulary="expanded")
    core = _fit("linear", access, term_vocabulary="core")
    assert "original_term.120" in expanded.column_names
    assert "original_term.120" not in core.column_names
    assert "original_term.other" in core.column_names
    row_120 = _predictor(original_term="120")
    key = (KeyRow("TERM120", "2010-01"),)
    expanded_design = expanded.transformed_design(key, (row_120,))
    core_design = core.transformed_design(key, (row_120,))
    assert expanded_design[0, expanded.column_names.index("original_term.120")] == 1.0
    assert core_design[0, core.column_names.index("original_term.other")] == 1.0

    score_expanded = parse_scorecard(row_120, term_vocabulary=DEFAULT_TERM_VOCABULARY)
    score_core = parse_scorecard(row_120, term_vocabulary=COMPACT_TERM_VOCABULARY)
    assert score_expanded.categorical["original_term"] == "120"
    assert score_core.categorical["original_term"] == "other"
    other_row = _predictor(original_term="480")
    assert parse_scorecard(other_row, term_vocabulary=DEFAULT_TERM_VOCABULARY).categorical[
        "original_term"
    ] == "other"


def test_four_specification_identities_are_distinct() -> None:
    access = _access()
    identities = [_identity(_fit(spec, access), spec).candidate_id for spec in ALL_SPECS]
    assert len(set(identities)) == len(ALL_SPECS)


def test_lightgbm_age_is_exact() -> None:
    access = _access()
    model = _fit("lightgbm", access)
    scored = access.monthly_scoring(SCORING_MONTH)
    rows = {
        key.loan_identifier: predictor
        for key, predictor in zip(scored.keys, scored.predictors, strict=True)
    }
    assert rows["S-AGE2"]["entry_age"] == "2"
    assert rows["S-AGE6"]["entry_age"] == "6"
    assert _independent_age_band(2) == _independent_age_band(6) == "2-6"
    margins = _margins_by_id(scored.keys, emit_margins(model, scored.keys, scored.predictors))
    assert math.isfinite(margins["S-AGE2"])
    assert math.isfinite(margins["S-AGE6"])
    design = model.transformed_design(scored.keys, scored.predictors)
    assert "entry_age" in model.column_names
    assert "entry_age.2-6" not in model.column_names
    age_index = model.column_names.index("entry_age")
    ids = [key.loan_identifier for key in scored.keys]
    assert float(design[ids.index("S-AGE2"), age_index]) == 2.0
    assert float(design[ids.index("S-AGE6"), age_index]) == 6.0
    for age, _band in EXPECTED_AGE_BANDS:
        probe = emit_margins(
            model,
            (KeyRow(f"AGE-{age}", SCORING_MONTH),),
            (_predictor(entry_age=str(age)),),
        )
        encoded = model.transformed_design(
            (KeyRow(f"AGE-{age}", SCORING_MONTH),),
            (_predictor(entry_age=str(age)),),
        )
        assert math.isfinite(probe[0])
        assert float(encoded[0, age_index]) == float(age)


def test_lightgbm_unseen_numeric_missing_uses_training_median() -> None:
    access = _access()
    train = access.training(UPDATE_YEAR)
    assert all(row["classic_fico"] != "" for row in train.predictors)
    training_median = _training_fico_median()
    assert training_median == EXPECTED_TRAINING_FICO_MEDIAN
    model = _fit("lightgbm", access)
    missing_row = _predictor(classic_fico="")
    median_row = _predictor(classic_fico="705")
    pool_row = _predictor(classic_fico="800")
    keys = (
        KeyRow("MISS", SCORING_MONTH),
        KeyRow("MEDIAN", SCORING_MONTH),
        KeyRow("POOL-A", SCORING_MONTH),
        KeyRow("POOL-B", SCORING_MONTH),
        KeyRow("POOL-C", SCORING_MONTH),
    )
    predictors = (missing_row, median_row, pool_row, pool_row, pool_row)
    margins = emit_margins(model, keys, predictors)
    assert margins[0] == pytest.approx(margins[1], abs=MARGIN_TOLERANCE)
    shifted_pool = (
        missing_row,
        median_row,
        _predictor(classic_fico="610"),
        _predictor(classic_fico="615"),
        _predictor(classic_fico="620"),
    )
    shifted = emit_margins(model, keys, shifted_pool)
    assert shifted[0] == pytest.approx(margins[0], abs=MARGIN_TOLERANCE)
    scoring_median = statistics.median([610.0, 615.0, 620.0])
    assert scoring_median != training_median
    design = model.transformed_design(keys[:1], (missing_row,))
    fico_index = model.column_names.index("classic_fico")
    assert float(design[0, fico_index]) == EXPECTED_TRAINING_FICO_MEDIAN
    report = model.support_report(keys[:1], (missing_row,))
    assert report[0]["missing"]["classic_fico"] is True
    assert report[0]["fallback"]["classic_fico"] == "training_median"
    fico_state = next(state for state in model.preprocessing.numeric if state.name == "classic_fico")
    assert fico_state.median == EXPECTED_TRAINING_FICO_MEDIAN
    assert fico_state.path == "complete_training"


def test_lightgbm_term_vocabularies_use_direct_encoding_evidence() -> None:
    access = _access()
    expanded = _fit("lightgbm", access, term_vocabulary="expanded")
    core = _fit("lightgbm", access, term_vocabulary="core")
    row_120 = _predictor(original_term="120")
    keys = (KeyRow("TERM120", SCORING_MONTH),)
    expanded_margin = emit_margins(expanded, keys, (row_120,))[0]
    core_margin = emit_margins(core, keys, (row_120,))[0]
    assert math.isfinite(expanded_margin)
    assert math.isfinite(core_margin)

    expanded_design = expanded.transformed_design(keys, (row_120,))
    core_design = core.transformed_design(keys, (row_120,))
    assert "original_term.120" in expanded.column_names
    assert "original_term.120" not in core.column_names
    assert expanded_design[0, expanded.column_names.index("original_term.120")] == 1.0
    assert core_design[0, core.column_names.index("original_term.other")] == 1.0
