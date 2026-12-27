"""M2.3 integration checks for the four fitted bases. Synthetic inputs only."""

from __future__ import annotations

import math

import pytest

from credit_risk.feasibility.m03_eligibility import classify_entry
from credit_risk.analytical_dataset.m1_features import build_feature_values, normalize_original_term
from credit_risk.analytical_dataset.m13_access import KeyRow, TemporalReader, TemporalTables
from credit_risk.analytical_dataset.m13_contract import FEATURE_TABLE_FIELDS, OUTCOME_TABLE_FIELDS, PREDICTOR_FIELDS
from credit_risk.predictive_benchmark.m21_access import BenchmarkAccess, fitting_target
from credit_risk.predictive_benchmark.m21_estimator import (
    emit_margins,
    fitted_candidate_identity,
    fitted_raw_fit_ref,
    validate_estimator_matrix,
)
from credit_risk.predictive_benchmark.m21_predictions import records_from_margins, validate_complete_coverage
from credit_risk.predictive_benchmark.m22_logistic import LogisticContractError, fit_logistic, parse_predictor_row as parse_logistic
from credit_risk.predictive_benchmark.m22_scorecard import (
    PROFILE_CONSERVATIVE,
    ScorecardError,
    ScorecardSettings,
    fit_scorecard_from_training,
    parse_predictor_row as parse_scorecard,
)
from credit_risk.predictive_benchmark.m23_lightgbm import (
    LightGBMContractError,
    LightGBMSettings,
    fit_lightgbm_from_training,
)
from credit_risk.predictive_benchmark.m23_lightgbm_features import parse_predictor_row as parse_lightgbm
from credit_risk.predictive_benchmark.m23_lightgbm_features import training_design

INDEX = "m0.1-entry-v2"
RUN = "synthetic-m23-integration"
DATASET = "m1.1-entries-v1.1"
UPDATE_YEAR = 2015
SCORING_MONTH = "2015-01"
ALL_SPECS = ("linear", "spline", "scorecard", "lightgbm")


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


def _predictor(**overrides: str) -> dict[str, str]:
    row = _feature("X", "2007-01", **overrides)
    return {name: row[name] for name in PREDICTOR_FIELDS}


def _index(loan_id: str, entry_month: str = "2010-06") -> dict[str, str]:
    return {
        "index_version": INDEX,
        "loan_identifier": loan_id,
        "entry_month": entry_month,
        "source_vintage": entry_month[:4],
        "n_performance_rows": "24",
        "n_entry_month_rows": "1",
        "conflicting_first_records": "false",
        "duplicate_first_month_rows": "false",
        "cross_file_duplicate": "false",
        "origination_linked": "true",
    }


def _population(loan_id: str, **overrides: str) -> dict[str, str]:
    row = {
        "index_version": INDEX,
        "loan_identifier": loan_id,
        "classic_fico": "720",
        "first_payment_date": "201005",
        "maturity_date": "204005",
        "occupancy_status": "P",
        "original_dti": "35",
        "original_upb": "200000",
        "original_ltv": "80",
        "original_interest_rate": "4.25",
        "loan_purpose": "P",
        "original_loan_term": "360",
        "number_of_borrowers": "1",
        "entry_month": "2010-06",
        "entry_current_actual_upb": "199000.25",
        "entry_delinquency_status": "00",
        "entry_loan_age": "2",
        "entry_modification_flag": "",
        "origination_linked": "true",
        "entry_row_count": "1",
        "conflicting_first_records": "false",
        "duplicate_first_month_rows": "false",
    }
    row.update(overrides)
    return row


_TRAINING = (
    ("TR-E01", "2006-10", "E", {"classic_fico": "620", "original_dti": "0", "entry_age": "0"}),
    ("TR-N01", "2006-11", "N", {"classic_fico": "640", "original_dti": "30", "entry_age": "2"}),
    ("TR-E02", "2007-03", "E", {"classic_fico": "650", "original_term": "180", "loan_purpose": "C"}),
    ("TR-N02", "2007-05", "N", {"classic_fico": "750", "original_dti": "0", "original_term": "180"}),
    ("TR-E03", "2007-08", "E", {"classic_fico": "660", "original_dti": "", "original_term": "120"}),
    ("TR-N03", "2008-01", "N", {"classic_fico": "760", "original_dti": "", "original_term": "240"}),
    ("TR-E04", "2008-02", "E", {"classic_fico": "700", "original_term": "240", "loan_purpose": "N"}),
    ("TR-N04", "2008-09", "N", {"classic_fico": "670", "original_term": "300"}),
    ("TR-E05", "2008-11", "E", {"classic_fico": "630", "original_dti": "40", "original_term": "300"}),
    ("TR-N05", "2009-08", "N", {"classic_fico": "790", "original_term": "120", "entry_age": "9"}),
    ("TR-E06", "2009-12", "E", {"classic_fico": "680", "original_dti": "31", "entry_age": "11"}),
    ("TR-N06", "2010-02", "N", {"classic_fico": "800", "loan_purpose": "C", "entry_age": "1"}),
    ("TR-E07", "2010-06", "E", {"classic_fico": "655", "original_term": "200", "entry_age": "13"}),
    ("TR-N07", "2010-09", "N", {"classic_fico": "770", "original_dti": "24", "entry_age": "10"}),
    ("TR-E08", "2010-11", "E", {"classic_fico": "645", "loan_purpose": "R", "entry_age": "6"}),
    ("TR-N08", "2011-03", "N", {"classic_fico": "810", "original_term": "480", "entry_age": "0"}),
    ("TR-E09", "2011-06", "E", {"classic_fico": "635", "original_dti": "18"}),
    ("TR-N09", "2011-09", "N", {"classic_fico": "720", "original_dti": "15", "entry_age": "5"}),
)


def _tables(
    *,
    extra_term: str | None = None,
    train_term: str | None = None,
    blank_training_dti: bool = False,
) -> TemporalTables:
    candidates: list[dict[str, str]] = []
    features: list[dict[str, str]] = []
    outcomes: list[dict[str, str]] = []

    def add(loan_id: str, month: str, state: str, overrides: dict[str, str]) -> None:
        local = dict(overrides)
        if blank_training_dti and month <= "2011-09":
            local["original_dti"] = ""
        if train_term is not None and loan_id == "TR-N01":
            local["original_term"] = train_term
        candidates.append(_candidate(loan_id, month))
        features.append(_feature(loan_id, month, **local))
        outcomes.append(_outcome(loan_id, month, state))

    for loan_id, month, state, overrides in _TRAINING:
        add(loan_id, month, state, overrides)
    add("CAL-N", "2011-10", "N", {"classic_fico": "710"})
    add("CAL-E", "2012-09", "E", {"classic_fico": "650"})
    add("S-LOW", SCORING_MONTH, "N", {"classic_fico": "630"})
    add("S-HIGH", SCORING_MONTH, "E", {"classic_fico": "790"})
    add("S-UNRES", SCORING_MONTH, "U", {"classic_fico": "700"})
    add("S-MISS-TERM", SCORING_MONTH, "N", {"original_term": ""})
    add("S-OTHER-TERM", SCORING_MONTH, "N", {"original_term": "480"})
    if extra_term is not None:
        add("S-TERM", SCORING_MONTH, "N", {"original_term": extra_term, "classic_fico": "715"})
    return TemporalTables(
        candidates=candidates,
        features=features,
        outcomes=outcomes,
        run_id=RUN,
        index_version=INDEX,
    )


def _access(**kwargs) -> BenchmarkAccess:
    return BenchmarkAccess(TemporalReader(_tables(**kwargs)))


def _scorecard_settings() -> ScorecardSettings:
    return ScorecardSettings(
        profile=PROFILE_CONSERVATIVE,
        min_share=0.05,
        min_events=1,
        min_negatives=1,
        max_ordinary_bins=5,
        l2=1.0,
        h=20.0,
        seed=42,
    )


def _lightgbm_settings() -> LightGBMSettings:
    return LightGBMSettings(
        num_leaves=7,
        max_depth=3,
        min_data_in_leaf=4,
        lambda_l2=1.0,
        num_boost_round=12,
        learning_rate=0.1,
        seed=42,
        term_vocabulary="expanded",
    )


def _fit(spec: str, access: BenchmarkAccess):
    if spec in {"linear", "spline"}:
        train = access.training(UPDATE_YEAR)
        return fit_logistic(
            train.keys,
            train.predictors,
            fitting_target(train),
            specification=spec,
            l2=1.0,
            lineage=access.lineage,
            update_year=UPDATE_YEAR,
            seed=42,
            term_vocabulary="expanded",
        )
    if spec == "scorecard":
        return fit_scorecard_from_training(access, UPDATE_YEAR, settings=_scorecard_settings())
    return fit_lightgbm_from_training(access, UPDATE_YEAR, settings=_lightgbm_settings())


def test_zero_term_is_normalized_and_reaches_m2_before_estimator_rejection() -> None:
    assert normalize_original_term("0") == "0"
    assert normalize_original_term("") is None
    classified = classify_entry(_index("ELIG-0"), _population("ELIG-0", original_loan_term="0"))
    assert classified["entry_state"] == "eligible"
    features = build_feature_values(_population("ELIG-0", original_loan_term="0"), "2010", "ELIG-0")
    assert features["original_term"] == "0"
    missing_features = build_feature_values(
        _population("ELIG-M", original_loan_term=""),
        "2010",
        "ELIG-M",
    )
    other_features = build_feature_values(
        _population("ELIG-O", original_loan_term="480"),
        "2010",
        "ELIG-O",
    )
    assert missing_features["original_term"] is None
    assert other_features["original_term"] == "480"

    access = _access(extra_term="0")
    train = access.training(UPDATE_YEAR)
    scored = access.monthly_scoring(SCORING_MONTH)
    scored_terms = {
        key.loan_identifier: predictor["original_term"]
        for key, predictor in zip(scored.keys, scored.predictors, strict=True)
    }
    assert scored_terms["S-TERM"] == "0"
    assert scored_terms["S-MISS-TERM"] == ""
    assert scored_terms["S-OTHER-TERM"] == "480"
    validated_keys, validated_predictors = validate_estimator_matrix(scored.keys, scored.predictors)
    assert len(validated_keys) == len(scored.keys)
    zero_row = next(
        row for key, row in zip(validated_keys, validated_predictors, strict=True) if key.loan_identifier == "S-TERM"
    )
    assert zero_row["original_term"] == "0"
    assert all(row["original_term"] != "0" for row in train.predictors)

    train_zero = _access(train_term="0").training(UPDATE_YEAR)
    assert any(row["original_term"] == "0" for row in train_zero.predictors)
    validate_estimator_matrix(train_zero.keys, train_zero.predictors, labels=list(train_zero.labels))

    parse_logistic(_predictor(original_term=""))
    parse_logistic(_predictor(original_term="480"))
    parse_scorecard(_predictor(original_term=""))
    parse_scorecard(_predictor(original_term="480"))
    parse_lightgbm(_predictor(original_term=""))
    parse_lightgbm(_predictor(original_term="480"))
    with pytest.raises(LogisticContractError, match="term"):
        parse_logistic(_predictor(original_term="0"))
    with pytest.raises(ScorecardError, match="term"):
        parse_scorecard(_predictor(original_term="0"))
    with pytest.raises(LightGBMContractError, match="term"):
        parse_lightgbm(_predictor(original_term="0"))

    fitted_access = _access()
    for spec in ALL_SPECS:
        model = _fit(spec, fitted_access)
        scored_ok = fitted_access.monthly_scoring(SCORING_MONTH)
        margins = emit_margins(model, scored_ok.keys, scored_ok.predictors)
        assert len(margins) == len(scored_ok.keys)
        zero_keys = (KeyRow("S-TERM", SCORING_MONTH),)
        with pytest.raises((LogisticContractError, ScorecardError, LightGBMContractError)):
            emit_margins(model, zero_keys, (_predictor(original_term="0"),))
        missing_margin = emit_margins(model, (KeyRow("S-MISS-TERM", SCORING_MONTH),), (_predictor(original_term=""),))
        other_margin = emit_margins(model, (KeyRow("S-OTHER-TERM", SCORING_MONTH),), (_predictor(original_term="480"),))
        assert math.isfinite(missing_margin[0])
        assert math.isfinite(other_margin[0])
        with pytest.raises((LogisticContractError, ScorecardError, LightGBMContractError)):
            _fit(spec, _access(train_term="0"))


@pytest.mark.parametrize("spec", ALL_SPECS)
def test_common_raw_margin_handoff_uses_identity_and_fit_ref(spec: str) -> None:
    access = _access()
    scored = access.monthly_scoring(SCORING_MONTH)
    model = _fit(spec, access)
    identity = fitted_candidate_identity(model)
    fit_ref = fitted_raw_fit_ref(model)
    assert identity is model.identity
    assert fit_ref.candidate == identity
    assert fit_ref.lineage == access.lineage
    assert fit_ref.update_year == UPDATE_YEAR
    assert fit_ref.mapping_variant == "raw"
    assert fit_ref.calibration_scenario == "resolved_only"
    assert fit_ref.mapping is None
    if spec == "scorecard":
        assert model.candidate is identity
        assert model.raw_fit_ref().fit_token == fit_ref.fit_token
    margins = emit_margins(model, scored.keys, scored.predictors, expected_keys=scored.keys)
    records = records_from_margins(fit_ref, scored.keys, margins)
    validated = validate_complete_coverage(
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
    assert len(validated) == len(scored.keys)
    assert {key.loan_identifier for key in scored.keys} >= {"S-LOW", "S-HIGH", "S-UNRES"}
    by_id = {
        key.loan_identifier: margin
        for key, margin in zip(scored.keys, margins, strict=True)
    }
    assert by_id["S-LOW"] > by_id["S-HIGH"]
    repeat = emit_margins(model, scored.keys, scored.predictors)
    assert repeat == pytest.approx(margins, abs=1e-12)


def test_tree_representation_native_scores_and_boosting_budget() -> None:
    access = _access()
    train = access.training(UPDATE_YEAR)
    scored = access.monthly_scoring(SCORING_MONTH)
    model = fit_lightgbm_from_training(access, UPDATE_YEAR, settings=_lightgbm_settings())
    train_design = model.transformed_design(train.keys, train.predictors)
    score_design = model.transformed_design(scored.keys, scored.predictors)
    assert train_design.shape[1] == score_design.shape[1] == len(model.column_names)
    assert "entry_age" in model.column_names
    assert "original_principal" in model.column_names
    booster_train = training_design(train_design, model.preprocessing)
    booster_score = training_design(score_design, model.preprocessing)
    assert booster_train.shape[1] == booster_score.shape[1] == len(model.preprocessing.training_column_names)
    assert list(model.booster.feature_name()) == list(model.preprocessing.training_column_names)
    ids = [key.loan_identifier for key in scored.keys]
    age_index = model.column_names.index("entry_age")
    principal_index = model.column_names.index("original_principal")
    dti_index = model.column_names.index("original_dti")
    rows = {
        key.loan_identifier: predictor
        for key, predictor in zip(scored.keys, scored.predictors, strict=True)
    }
    assert float(score_design[ids.index("S-LOW"), age_index]) == float(rows["S-LOW"]["entry_age"])
    assert float(score_design[ids.index("S-LOW"), principal_index]) == 200000.0
    dti_state = next(state for state in model.preprocessing.numeric if state.name == "original_dti")
    assert dti_state.path == "native_missing"
    miss_index = next(
        index
        for index, predictor in enumerate(train.predictors)
        if predictor["original_dti"] == ""
    )
    assert math.isnan(train_design[miss_index, dti_index])
    margins = emit_margins(model, scored.keys, scored.predictors)
    native = model.raw_booster_scores(scored.keys, scored.predictors)
    probabilities = model.predict_event_probabilities(scored.keys, scored.predictors)
    assert margins == pytest.approx(native, abs=1e-12)
    sigmoid = tuple(1.0 / (1.0 + math.exp(-value)) for value in margins)
    assert probabilities == pytest.approx(sigmoid, abs=1e-12)
    assert model.diagnostics["requested_rounds"] == 12
    assert model.diagnostics["actual_iterations"] == 12
    assert model.diagnostics["early_end"] is False
    assert model.diagnostics["early_end_reason"] is None
    assert model.diagnostics["training_failure"] is False
    assert model.settings.booster_params()["device_type"] == "cpu"
    assert model.settings.booster_params()["num_threads"] == 1
    assert model.settings.booster_params()["deterministic"] is True


def test_tree_complete_and_all_missing_numeric_paths() -> None:
    complete_rows = []
    complete_labels = []
    complete_keys = []
    for index in range(16):
        complete_keys.append(KeyRow(f"C{index:02d}", "2007-01"))
        complete_rows.append(
            _predictor(
                classic_fico=str(640 + index * 8),
                original_dti=str(20 + (index % 5) * 4),
                original_principal=str(150000 + index * 5000),
            )
        )
        complete_labels.append(1 if index < 8 else 0)
    from credit_risk.predictive_benchmark.m21_identity import DataLineage
    from credit_risk.predictive_benchmark.m23_lightgbm import fit_lightgbm

    lineage = DataLineage(run_id=RUN, index_version=INDEX)
    complete = fit_lightgbm(
        tuple(complete_keys),
        complete_rows,
        complete_labels,
        settings=_lightgbm_settings(),
        lineage=lineage,
        update_year=UPDATE_YEAR,
    )
    fico_state = next(state for state in complete.preprocessing.numeric if state.name == "classic_fico")
    dti_state = next(state for state in complete.preprocessing.numeric if state.name == "original_dti")
    assert fico_state.path == "complete_training"
    missing_row = _predictor(classic_fico="", original_dti="")
    median_row = _predictor(classic_fico=str(int(fico_state.median)), original_dti=str(int(dti_state.median)))
    keys = (KeyRow("MISS", SCORING_MONTH), KeyRow("MED", SCORING_MONTH), KeyRow("POOL", SCORING_MONTH))
    pool = (
        missing_row,
        median_row,
        _predictor(classic_fico="800", original_dti="50"),
    )
    design = complete.transformed_design(keys, pool)
    assert design[0, complete.column_names.index("classic_fico")] == pytest.approx(fico_state.median)
    assert design[0, complete.column_names.index("original_dti")] == pytest.approx(dti_state.median)
    report = complete.support_report(keys[:1], (missing_row,))
    assert report[0]["fallback"]["classic_fico"] == "training_median"
    margins = emit_margins(complete, keys, pool)
    assert margins[0] == pytest.approx(margins[1], abs=1e-12)

    missing_train = [_predictor(original_dti="", classic_fico=str(640 + index * 8)) for index in range(16)]
    missing_model = fit_lightgbm(
        tuple(complete_keys),
        missing_train,
        complete_labels,
        settings=_lightgbm_settings(),
        lineage=lineage,
        update_year=UPDATE_YEAR,
    )
    dti_missing = next(state for state in missing_model.preprocessing.numeric if state.name == "original_dti")
    assert dti_missing.path == "disabled_constant"
    later = (_predictor(original_dti="40"), _predictor(original_dti="10"))
    later_keys = (KeyRow("L1", SCORING_MONTH), KeyRow("L2", SCORING_MONTH))
    later_design = missing_model.transformed_design(later_keys, later)
    assert list(later_design[:, missing_model.column_names.index("original_dti")]) == [0.0, 0.0]
    assert "original_dti" not in missing_model.preprocessing.training_column_names
    later_margins = emit_margins(missing_model, later_keys, later)
    changed = (_predictor(original_dti="55"), _predictor(original_dti="10"))
    assert emit_margins(missing_model, later_keys, changed)[0] == pytest.approx(later_margins[0], abs=1e-12)


def test_additive_and_tree_age_and_missingness_remain_intentionally_different() -> None:
    access = _access()
    scored = access.monthly_scoring(SCORING_MONTH)
    linear = _fit("linear", access)
    tree = _fit("lightgbm", access)
    age_keys = (KeyRow("AGE2", SCORING_MONTH), KeyRow("AGE6", SCORING_MONTH))
    age_rows = (_predictor(entry_age="2"), _predictor(entry_age="6"))
    linear_margins = emit_margins(linear, age_keys, age_rows)
    assert linear_margins[0] == pytest.approx(linear_margins[1], abs=1e-12)
    linear_design = linear.transformed_design(age_keys, age_rows)
    band = linear.column_names.index("entry_age.2-6")
    assert linear_design[0, band] == 1.0
    assert linear_design[1, band] == 1.0
    tree_design = tree.transformed_design(age_keys, age_rows)
    age_index = tree.column_names.index("entry_age")
    assert tree_design[0, age_index] == 2.0
    assert tree_design[1, age_index] == 6.0
    tree_margins = emit_margins(tree, age_keys, age_rows)
    assert all(math.isfinite(value) for value in tree_margins)
