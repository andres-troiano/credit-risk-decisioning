"""Synthetic LightGBM fit, representation and M2.1 scoring checks."""

from __future__ import annotations

import math
from copy import deepcopy

import numpy as np
import pytest

from credit_risk.analytical_dataset.m13_access import KeyRow, TemporalReader, TemporalTables
from credit_risk.analytical_dataset.m13_contract import FEATURE_TABLE_FIELDS, OUTCOME_TABLE_FIELDS, PREDICTOR_FIELDS
from credit_risk.predictive_benchmark.m21_access import BenchmarkAccess, fitting_target
from credit_risk.predictive_benchmark.m21_estimator import EstimatorContractError, emit_margins
from credit_risk.predictive_benchmark.m21_identity import DataLineage
from credit_risk.predictive_benchmark.m23_lightgbm import (
    FAMILY,
    SPECIFICATION,
    FittedLightGBM,
    LightGBMContractError,
    LightGBMSettings,
    fit_lightgbm,
    fit_lightgbm_from_training,
    lightgbm_version,
)
from credit_risk.predictive_benchmark.m23_lightgbm_features import (
    feature_column_names,
    parse_predictor_row,
    resolve_term_products,
)

INDEX = "m0.1-entry-v2"
RUN = "synthetic-m23-lightgbm"
DATASET = "m1.1-entries-v1.1"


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


def _row(**overrides: str) -> dict[str, str]:
    row = _feature("X", "2007-01", **overrides)
    return {name: row[name] for name in PREDICTOR_FIELDS}


def _keys(n: int, month: str = "2007-01") -> tuple[KeyRow, ...]:
    return tuple(KeyRow(f"L{index:03d}", month) for index in range(n))


def _settings(**overrides: object) -> LightGBMSettings:
    values: dict[str, object] = {
        "num_leaves": 7,
        "max_depth": 3,
        "min_data_in_leaf": 4,
        "lambda_l2": 1.0,
        "num_boost_round": 12,
        "learning_rate": 0.1,
        "seed": 42,
        "term_vocabulary": "expanded",
    }
    values.update(overrides)
    return LightGBMSettings(**values)  # type: ignore[arg-type]


def _lineage() -> DataLineage:
    return DataLineage(run_id=RUN, index_version=INDEX)


def _signal_training(
    *,
    dti_mode: str = "mixed",
    n: int = 64,
) -> tuple[tuple[KeyRow, ...], list[dict[str, str]], list[int]]:
    rows: list[dict[str, str]] = []
    labels: list[int] = []
    for index in range(n):
        low_fico = index < n // 2
        fico = 640 + (index % 4) * 5 if low_fico else 760 + (index % 4) * 5
        dti = ""
        if dti_mode == "complete":
            dti = str(20 + (index % 5) * 5)
        elif dti_mode == "missing":
            dti = ""
        elif index % 7 == 0:
            dti = ""
        elif index == 3:
            dti = "0"
        else:
            dti = str(25 + (index % 6) * 4)
        rows.append(
            _row(
                classic_fico=str(fico),
                original_ltv=str(70 + (index % 5) * 5),
                original_dti=dti,
                original_principal=str(120000 + (index % 7) * 15000),
                contractual_rate=f"{3.5 + (index % 6) * 0.25:.2f}",
                original_term=("120", "180", "240", "300", "360", "200")[index % 6],
                loan_purpose=("P", "C", "N", "R")[index % 4],
                occupancy_status=("P", "I", "S")[index % 3],
                borrower_count=("one", "multiple", "missing")[index % 3],
                entry_age=str((0, 1, 2, 6, 7, 12, 18)[index % 7]),
            )
        )
        labels.append(1 if low_fico else 0)
    return _keys(n), rows, labels


def _fit_rows(
    rows: list[dict[str, str]],
    labels: list[int],
    *,
    settings: LightGBMSettings | None = None,
    keys: tuple[KeyRow, ...] | None = None,
) -> FittedLightGBM:
    used_keys = keys if keys is not None else _keys(len(rows))
    return fit_lightgbm(
        used_keys,
        rows,
        labels,
        settings=_settings() if settings is None else settings,
        lineage=_lineage(),
        update_year=2015,
    )


def _tables(*, mutate_future: bool = False, extra_score: bool = False) -> TemporalTables:
    candidates = []
    features = []
    outcomes = []
    keys, rows, labels = _signal_training(dti_mode="mixed", n=64)
    del keys
    for index, (row, label) in enumerate(zip(rows, labels, strict=True)):
        loan_id = f"TR{index:03d}"
        month = "2007-01" if index < 32 else "2010-06"
        candidates.append(_candidate(loan_id, month))
        features.append(_feature(loan_id, month, **row))
        outcomes.append(_outcome(loan_id, month, "E" if label == 1 else "N"))
    candidates.append(_candidate("TR-U", "2008-03"))
    features.append(_feature("TR-U", "2008-03", classic_fico="610"))
    outcomes.append(_outcome("TR-U", "2008-03", "U"))
    scoring = (
        ("CAL-N", "2011-11", "N", {"classic_fico": "710"}),
        ("CAL-E", "2012-08", "E", {"classic_fico": "650"}),
        ("SCORE-LOW", "2015-01", "N", {"classic_fico": "645", "original_dti": "0", "entry_age": "0"}),
        ("SCORE-HIGH", "2015-01", "U", {"classic_fico": "775", "original_principal": "275000"}),
        ("SCORE-MISS", "2015-01", "N", {"classic_fico": "700", "original_dti": "", "loan_purpose": "C"}),
    )
    for loan_id, month, state, overrides in scoring:
        used_state = state
        used_overrides = dict(overrides)
        if mutate_future and loan_id.startswith("CAL"):
            used_state = "E" if state == "N" else "N"
            used_overrides["classic_fico"] = "800"
        if mutate_future and loan_id == "SCORE-LOW":
            used_overrides["classic_fico"] = "610"
        candidates.append(_candidate(loan_id, month))
        features.append(_feature(loan_id, month, **used_overrides))
        outcomes.append(_outcome(loan_id, month, used_state))
    if extra_score:
        candidates.append(_candidate("SCORE-EXTRA", "2015-01"))
        features.append(_feature("SCORE-EXTRA", "2015-01", classic_fico="810", original_term="480"))
        outcomes.append(_outcome("SCORE-EXTRA", "2015-01", "N"))
    return TemporalTables(
        candidates=candidates,
        features=features,
        outcomes=outcomes,
        run_id=RUN,
        index_version=INDEX,
    )


def test_native_lightgbm_import_and_settings_contract() -> None:
    assert lightgbm_version()
    settings = _settings()
    assert settings.term_vocabulary == (120, 180, 240, 300, 360)
    core = _settings(term_vocabulary="core")
    assert core.term_vocabulary == (180, 240, 360)
    assert FAMILY == "lightgbm"
    assert SPECIFICATION == "lightgbm"
    with pytest.raises(LightGBMContractError):
        _settings(num_leaves=1)
    with pytest.raises(LightGBMContractError):
        _settings(learning_rate=0.0)
    with pytest.raises(LightGBMContractError):
        _settings(lambda_l2=-0.1)
    with pytest.raises(LightGBMContractError):
        _settings(term_vocabulary="wide")
    with pytest.raises(LightGBMContractError):
        _settings(num_boost_round=0)


def test_domain_rejects_sentinel_noncanonical_and_zero_term() -> None:
    parse_predictor_row(_row(original_dti="0", entry_age="0", classic_fico="300", original_ltv="998"))
    with pytest.raises(LightGBMContractError, match="DTI"):
        parse_predictor_row(_row(original_dti="999"))
    with pytest.raises(LightGBMContractError, match="purpose"):
        parse_predictor_row(_row(loan_purpose="p"))
    with pytest.raises(LightGBMContractError, match="occupancy"):
        parse_predictor_row(_row(occupancy_status="Q"))
    with pytest.raises(LightGBMContractError, match="term"):
        parse_predictor_row(_row(original_term="0"))
    with pytest.raises(LightGBMContractError, match="FICO"):
        parse_predictor_row(_row(classic_fico="0720"))
    with pytest.raises(LightGBMContractError, match="principal"):
        parse_predictor_row(_row(original_principal="2e5"))


def test_transformed_matrix_ages_principal_one_hot_zero_and_missing_paths() -> None:
    keys, rows, labels = _signal_training(dti_mode="mixed")
    model = _fit_rows(rows, labels, keys=keys)
    expected_columns = feature_column_names(resolve_term_products("expanded"))
    assert model.column_names == expected_columns
    inspect_rows = [
        _row(entry_age="18", original_principal="275000", original_dti="0", original_term="200"),
        _row(entry_age="0", original_dti="", classic_fico="300", original_ltv="1"),
        _row(loan_purpose="", occupancy_status="", borrower_count="missing", original_term=""),
        _row(original_term="480", loan_purpose="R", occupancy_status="I", classic_fico="850", original_ltv="998"),
    ]
    inspect_keys = _keys(len(inspect_rows), "2015-01")
    design = model.transformed_design(inspect_keys, inspect_rows)
    index = {name: position for position, name in enumerate(model.column_names)}
    assert design[0, index["entry_age"]] == 18.0
    assert design[1, index["entry_age"]] == 0.0
    assert design[0, index["original_principal"]] == 275000.0
    assert design[0, index["original_dti"]] == 0.0
    assert math.isnan(design[1, index["original_dti"]])
    assert design[0, index["original_term.other"]] == 1.0
    assert design[1, index["classic_fico"]] == 300.0
    assert design[1, index["original_ltv"]] == 1.0
    assert design[3, index["classic_fico"]] == 850.0
    assert design[3, index["original_ltv"]] == 998.0
    assert design[2, index["loan_purpose.missing"]] == 1.0
    assert design[2, index["occupancy_status.missing"]] == 1.0
    assert design[2, index["borrower_count.missing"]] == 1.0
    assert design[2, index["original_term.missing"]] == 1.0
    report = model.support_report(inspect_keys, inspect_rows)
    assert report[1]["missing"]["original_dti"] is True
    assert report[1]["fallback"]["original_dti"] == "native_missing"
    assert report[1]["support_excursion"]["classic_fico"] is True
    unseen_train_rows = []
    unseen_labels = []
    for index_row, (row, label) in enumerate(zip(rows, labels, strict=True)):
        restricted = dict(row)
        restricted["occupancy_status"] = "P" if index_row % 2 == 0 else "S"
        unseen_train_rows.append(restricted)
        unseen_labels.append(label)
    unseen_model = _fit_rows(unseen_train_rows, unseen_labels, keys=keys)
    unseen_score = [_row(occupancy_status="I")]
    unseen_keys = _keys(1, "2015-01")
    unseen_design = unseen_model.transformed_design(unseen_keys, unseen_score)
    unseen_index = {name: position for position, name in enumerate(unseen_model.column_names)}
    assert unseen_design[0, unseen_index["occupancy_status.I"]] == 1.0
    occupancy_state = next(
        state for state in unseen_model.preprocessing.categorical if state.name == "occupancy_status"
    )
    assert occupancy_state.supported[occupancy_state.levels.index("I")] is False
    unseen_report = unseen_model.support_report(unseen_keys, unseen_score)
    assert unseen_report[0]["support_excursion"]["occupancy_status"] is True
    dti_state = next(state for state in model.preprocessing.numeric if state.name == "original_dti")
    assert dti_state.path == "native_missing"
    assert dti_state.n_missing > 0


def test_unseen_missing_uses_training_median_not_scoring_median() -> None:
    keys, rows, labels = _signal_training(dti_mode="complete")
    model = _fit_rows(rows, labels, keys=keys)
    dti_state = next(state for state in model.preprocessing.numeric if state.name == "original_dti")
    assert dti_state.path == "complete_training"
    training_median = dti_state.median
    assert training_median is not None
    scoring_rows = [
        _row(original_dti=""),
        _row(original_dti="10"),
        _row(original_dti="50"),
        _row(original_dti="50"),
    ]
    scoring_median = float(np.median([10.0, 50.0, 50.0]))
    assert scoring_median != training_median
    scoring_keys = _keys(len(scoring_rows), "2015-01")
    design = model.transformed_design(scoring_keys, scoring_rows)
    dti_index = model.column_names.index("original_dti")
    assert design[0, dti_index] == pytest.approx(training_median)
    assert design[0, dti_index] != pytest.approx(scoring_median)
    report = model.support_report(scoring_keys, scoring_rows)
    assert report[0]["missing"]["original_dti"] is True
    assert report[0]["fallback"]["original_dti"] == "training_median"
    assert report[0]["support_excursion"]["original_dti"] is True


def test_entirely_missing_training_field_ignores_later_observations() -> None:
    keys, rows, labels = _signal_training(dti_mode="missing")
    model = _fit_rows(rows, labels, keys=keys)
    dti_state = next(state for state in model.preprocessing.numeric if state.name == "original_dti")
    assert dti_state.path == "disabled_constant"
    assert dti_state.enabled is False
    assert "original_dti" not in model.preprocessing.training_column_names
    scoring_rows = [_row(original_dti="40"), _row(original_dti="10"), _row(original_dti="")]
    scoring_keys = _keys(3, "2015-01")
    design = model.transformed_design(scoring_keys, scoring_rows)
    dti_index = model.column_names.index("original_dti")
    assert list(design[:, dti_index]) == [0.0, 0.0, 0.0]
    report = model.support_report(scoring_keys, scoring_rows)
    assert report[0]["support_excursion"]["original_dti"] is True
    assert report[0]["fallback"]["original_dti"] == "disabled_constant"
    margins = emit_margins(model, scoring_keys, scoring_rows)
    changed = deepcopy(scoring_rows)
    changed[0]["original_dti"] = "55"
    assert emit_margins(model, scoring_keys, changed) == pytest.approx(margins)


def test_core_vocabulary_maps_extra_products_to_other() -> None:
    keys, rows, labels = _signal_training()
    model = _fit_rows(rows, labels, keys=keys, settings=_settings(term_vocabulary="core"))
    assert "original_term.120" not in model.column_names
    assert "original_term.180" in model.column_names
    inspect = [_row(original_term="120"), _row(original_term="180")]
    design = model.transformed_design(_keys(2), inspect)
    index = {name: position for position, name in enumerate(model.column_names)}
    assert design[0, index["original_term.other"]] == 1.0
    assert design[1, index["original_term.180"]] == 1.0


def test_real_booster_margins_sigmoid_orientation_and_repeat_fit() -> None:
    keys, rows, labels = _signal_training(dti_mode="mixed")
    model = _fit_rows(rows, labels, keys=keys)
    scoring_rows = [
        _row(classic_fico="640", original_dti="0", entry_age="4"),
        _row(classic_fico="780", original_dti="32", entry_age="4"),
        _row(classic_fico="700", original_dti="", entry_age="11"),
    ]
    scoring_keys = _keys(3, "2015-01")
    margins = emit_margins(model, scoring_keys, scoring_rows)
    booster_raw = model.raw_booster_scores(scoring_keys, scoring_rows)
    booster_prob = model.predict_event_probabilities(scoring_keys, scoring_rows)
    assert margins == pytest.approx(booster_raw, abs=1e-12)
    sigmoid = tuple(1.0 / (1.0 + math.exp(-value)) for value in margins)
    assert booster_prob == pytest.approx(sigmoid, abs=1e-12)
    assert all(0.05 < probability < 0.95 for probability in booster_prob)
    assert margins[0] > margins[1]
    assert model.diagnostics["requested_rounds"] == 12
    assert model.diagnostics["actual_iterations"] >= 1
    assert model.diagnostics["package_version"] == lightgbm_version()
    assert model.identity.family == "lightgbm"
    assert model.identity.specification == "lightgbm"
    assert model.fit_ref.mapping_variant == "raw"
    fingerprint = model.learned_fingerprint()
    repeat = _fit_rows(rows, labels, keys=keys)
    assert emit_margins(repeat, scoring_keys, scoring_rows) == pytest.approx(margins, abs=1e-12)
    again = emit_margins(model, scoring_keys, scoring_rows)
    assert again == pytest.approx(margins, abs=1e-12)
    assert model.learned_fingerprint() == fingerprint


def test_alignment_failures_and_single_class_do_not_substitute() -> None:
    keys, rows, labels = _signal_training()
    model = _fit_rows(rows, labels, keys=keys)
    with pytest.raises((EstimatorContractError, LightGBMContractError)):
        emit_margins(model, keys[:2], rows[:1])
    with pytest.raises(EstimatorContractError):
        emit_margins(model, tuple(reversed(keys[:3])), rows[:3], expected_keys=keys[:3])
    broken = dict(rows[0])
    broken["entry_upb"] = "1.00"
    with pytest.raises(EstimatorContractError):
        model.predict_margins(keys[:1], [broken])
    with pytest.raises(LightGBMContractError, match="aligned"):
        fit_lightgbm(
            keys,
            rows,
            labels[:-1],
            settings=_settings(),
            lineage=_lineage(),
            update_year=2015,
        )
    with pytest.raises(LightGBMContractError, match="both classes"):
        fit_lightgbm(
            keys,
            rows,
            [0] * len(rows),
            settings=_settings(),
            lineage=_lineage(),
            update_year=2015,
        )


def test_exhausted_splits_are_recorded_separately_from_training_failure() -> None:
    rows = [_row() for _ in range(16)]
    labels = [0] * 8 + [1] * 8
    model = _fit_rows(rows, labels, keys=_keys(16))
    assert model.diagnostics["training_failure"] is False
    assert model.diagnostics["requested_rounds"] == 12
    assert model.diagnostics["actual_iterations"] < 12
    assert model.diagnostics["early_end"] is True
    assert model.diagnostics["early_end_reason"] == "exhausted_splits"
    margins = emit_margins(model, _keys(2, "2015-01"), [_row(), _row(classic_fico="640")])
    assert len(margins) == 2
    assert all(math.isfinite(value) for value in margins)


def test_m21_path_coverage_pool_independence_and_later_label_invariance() -> None:
    access = BenchmarkAccess(TemporalReader(_tables()))
    train = access.training(2015)
    assert "TR-U" not in [key.loan_identifier for key in train.keys]
    target = fitting_target(train)
    assert set(target) == {0, 1}
    settings = _settings()
    model = fit_lightgbm_from_training(access, 2015, settings=settings)
    scored = access.monthly_scoring("2015-01")
    assert {key.loan_identifier for key in scored.keys} == {"SCORE-LOW", "SCORE-HIGH", "SCORE-MISS"}
    margins = emit_margins(model, scored.keys, scored.predictors, expected_keys=scored.keys)
    assert len(margins) == len(scored.keys)
    by_id = {
        key.loan_identifier: margin
        for key, margin in zip(scored.keys, margins, strict=True)
    }
    assert by_id["SCORE-LOW"] > by_id["SCORE-HIGH"]
    fingerprint = model.learned_fingerprint()

    extra = BenchmarkAccess(TemporalReader(_tables(extra_score=True))).monthly_scoring("2015-01")
    extra_margins = {
        key.loan_identifier: margin
        for key, margin in zip(
            extra.keys,
            emit_margins(model, extra.keys, extra.predictors),
            strict=True,
        )
    }
    assert extra_margins["SCORE-LOW"] == pytest.approx(by_id["SCORE-LOW"])
    reordered_keys = tuple(reversed(scored.keys))
    reordered_predictors = tuple(reversed(scored.predictors))
    reordered = {
        key.loan_identifier: margin
        for key, margin in zip(
            reordered_keys,
            emit_margins(model, reordered_keys, reordered_predictors),
            strict=True,
        )
    }
    assert reordered == pytest.approx(by_id)

    mutated = fit_lightgbm_from_training(
        BenchmarkAccess(TemporalReader(_tables(mutate_future=True))),
        2015,
        settings=settings,
    )
    mutated_scored = BenchmarkAccess(TemporalReader(_tables())).monthly_scoring("2015-01")
    mutated_map = {
        key.loan_identifier: margin
        for key, margin in zip(
            mutated_scored.keys,
            emit_margins(mutated, mutated_scored.keys, mutated_scored.predictors),
            strict=True,
        )
    }
    original_on_unmutated_score = {
        key.loan_identifier: margin
        for key, margin in zip(
            mutated_scored.keys,
            emit_margins(model, mutated_scored.keys, mutated_scored.predictors),
            strict=True,
        )
    }
    assert mutated_map["SCORE-HIGH"] == pytest.approx(original_on_unmutated_score["SCORE-HIGH"])
    after_labels = BenchmarkAccess(
        TemporalReader(
            TemporalTables(
                candidates=_tables().candidates,
                features=_tables().features,
                outcomes=[
                    {
                        **row,
                        "outcome_state": "E",
                        "binary_label": "1",
                    }
                    if row["decision_month"] >= "2011-10"
                    else row
                    for row in (_tables().outcomes or [])
                ],
                run_id=RUN,
                index_version=INDEX,
            )
        )
    )
    train_after = after_labels.training(2015)
    assert fitting_target(train_after) == target
    scored_after = after_labels.monthly_scoring("2015-01")
    after_map = {
        key.loan_identifier: margin
        for key, margin in zip(
            scored_after.keys,
            emit_margins(model, scored_after.keys, scored_after.predictors),
            strict=True,
        )
    }
    assert after_map["SCORE-HIGH"] == pytest.approx(by_id["SCORE-HIGH"])
    assert after_map["SCORE-MISS"] == pytest.approx(by_id["SCORE-MISS"])
    assert model.learned_fingerprint() == fingerprint
    cal = access.primary_calibration(2015)
    assert cal.keys
    assert all("binary_label" not in row for row in scored.predictors)
    with pytest.raises(LightGBMContractError):
        fit_lightgbm_from_training(access, 2015, settings=_settings(max_depth=0))
