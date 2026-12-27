"""Synthetic tests for linear and spline logistic pipelines."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from credit_risk.analytical_dataset.m13_access import KeyRow, TemporalReader, TemporalTables
from credit_risk.analytical_dataset.m13_contract import PREDICTOR_FIELDS
from credit_risk.predictive_benchmark.m21_access import BenchmarkAccess, fitting_target
from credit_risk.predictive_benchmark.m21_estimator import EstimatorContractError, emit_margins
from credit_risk.predictive_benchmark.m21_identity import DataLineage
from credit_risk.predictive_benchmark.m22_logistic import (
    FittedLogistic,
    LogisticContractError,
    fit_logistic,
    parse_predictor_row,
    restricted_cubic_basis,
    restricted_cubic_nonlinear,
)
from test_m13_access import INDEX, RUN, _tables


def _lineage() -> DataLineage:
    return DataLineage(run_id=RUN, index_version=INDEX)


def _row(**overrides: str) -> dict[str, str]:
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
    return row


def _keys(n: int, month: str = "2010-01") -> tuple[KeyRow, ...]:
    return tuple(KeyRow(f"L{index:03d}", month) for index in range(n))


def _fit(
    predictors: list[dict[str, str]],
    labels: list[int],
    *,
    specification: str,
    l2: float = 0.5,
    keys: tuple[KeyRow, ...] | None = None,
) -> FittedLogistic:
    used_keys = keys if keys is not None else _keys(len(predictors))
    return fit_logistic(
        used_keys,
        predictors,
        labels,
        specification=specification,
        l2=l2,
        lineage=_lineage(),
        update_year=2015,
        seed=3,
        term_vocabulary="expanded",
    )


def _rich_training() -> tuple[list[dict[str, str]], list[int]]:
    ficos = [620, 640, 660, 680, 700, 720, 740, 760, 780, 800, 630, 790]
    ltvs = [60, 70, 75, 80, 85, 90, 95, 70, 80, 85, 65, 92]
    dtis = [20, 25, 30, 35, 40, 45, 28, 33, 38, 42, 22, 48]
    principals = [120000, 150000, 180000, 200000, 220000, 250000, 160000, 210000, 190000, 240000, 130000, 260000]
    rates = [3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 3.6, 4.1, 4.4, 5.2, 3.9]
    terms = ["120", "180", "240", "300", "360", "360", "180", "240", "480", "360", "120", "300"]
    purposes = ["P", "C", "N", "R", "P", "C", "N", "P", "R", "C", "P", "N"]
    occupancies = ["P", "P", "S", "I", "P", "S", "P", "I", "P", "S", "P", "I"]
    borrowers = ["one", "multiple", "one", "multiple", "one", "one", "multiple", "one", "multiple", "one", "missing", "one"]
    ages = ["0", "1", "2", "6", "7", "12", "13", "4", "8", "0", "15", "1"]
    labels = [0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0]
    rows = []
    for index in range(len(ficos)):
        rows.append(
            _row(
                classic_fico=str(ficos[index]),
                original_ltv=str(ltvs[index]),
                original_dti=str(dtis[index]),
                original_principal=str(principals[index]),
                contractual_rate=str(rates[index]),
                original_term=terms[index],
                loan_purpose=purposes[index],
                occupancy_status=occupancies[index],
                borrower_count=borrowers[index],
                entry_age=ages[index],
            )
        )
    rows[3]["original_dti"] = ""
    rows[8]["classic_fico"] = "650"
    return rows, labels


def _reduced_training() -> tuple[list[dict[str, str]], list[int]]:
    rows = []
    labels = []
    for index in range(10):
        rows.append(
            _row(
                classic_fico="700" if index < 5 else "740",
                original_ltv="80",
                original_dti="30" if index < 5 else "40",
                original_principal="200000",
                contractual_rate="4.0" if index < 5 else "5.0",
                original_term="360" if index % 2 == 0 else "180",
                loan_purpose="P" if index < 6 else "C",
                occupancy_status="P",
                borrower_count="one" if index < 7 else "multiple",
                entry_age="0" if index < 4 else "8",
            )
        )
        labels.append(0 if index < 6 else 1)
    return rows, labels


def test_linear_columns_and_indicators_match_across_specifications() -> None:
    rows, labels = _rich_training()
    linear = _fit(rows, labels, specification="linear", l2=0.8)
    spline = _fit(rows, labels, specification="spline", l2=0.8)
    keys = _keys(len(rows))
    linear_design = linear.transformed_design(keys, rows)
    spline_design = spline.transformed_design(keys, rows)
    linear_index = {name: i for i, name in enumerate(linear.column_names)}
    spline_index = {name: i for i, name in enumerate(spline.column_names)}
    continuous = {
        "classic_fico",
        "original_ltv",
        "original_dti",
        "log_original_principal",
        "contractual_rate",
    }
    shared = [
        name
        for name in linear.column_names
        if name in spline_index
        and (
            name.endswith(".linear")
            or name.endswith(".missing")
            or name.split(".")[0] not in continuous
        )
    ]
    assert shared
    for name in shared:
        assert linear_design[:, linear_index[name]] == pytest.approx(
            spline_design[:, spline_index[name]], abs=0.0
        )
    assert any(name.endswith(".rcs1") for name in spline.column_names)
    margins_linear = emit_margins(linear, keys, rows)
    margins_spline = emit_margins(spline, keys, rows)
    assert margins_linear != margins_spline


def test_reduced_smooth_terms_make_specifications_agree() -> None:
    rows, labels = _reduced_training()
    linear = _fit(rows, labels, specification="linear", l2=0.4)
    spline = _fit(rows, labels, specification="spline", l2=0.4)
    keys = _keys(len(rows))
    for state in spline.preprocessing.continuous:
        assert state.basis_kind in {"linear", "disabled"}
    assert emit_margins(linear, keys, rows) == pytest.approx(
        emit_margins(spline, keys, rows), abs=1e-8
    )


def test_restricted_cubic_formula_matches_independent_harrell_columns() -> None:
    knots = (1.0, 2.0, 4.0, 7.0, 11.0)
    values = np.array([0.5, 1.0, 2.5, 4.0, 8.0, 11.0, 13.0], dtype=np.float64)
    observed = restricted_cubic_nonlinear(values, knots)
    span2 = (knots[-1] - knots[0]) ** 2
    expected = []
    last = knots[-1]
    penultimate = knots[-2]
    denom = last - penultimate
    for knot in knots[:-2]:
        column = (
            np.maximum(values - knot, 0.0) ** 3
            - np.maximum(values - penultimate, 0.0) ** 3 * (last - knot) / denom
            + np.maximum(values - last, 0.0) ** 3 * (penultimate - knot) / denom
        ) / span2
        expected.append(column)
    assert observed == pytest.approx(np.column_stack(expected), abs=1e-12)
    # Centering uses the basis at the observed median, then the training scale.
    median = 4.0
    raw = restricted_cubic_basis(values, knots)
    raw_median = restricted_cubic_basis(np.array([median]), knots)
    centered = raw - raw_median
    assert centered[3] == pytest.approx(np.zeros(raw.shape[1]), abs=1e-12)


def test_unclipped_spline_basis_is_nonlinear_continuous_and_linear_tailed() -> None:
    knots = (0.05, 0.275, 0.50, 0.725, 0.95)
    grid = np.linspace(-0.4, 1.4, 181)
    basis = restricted_cubic_basis(grid, knots)
    nonlinear = restricted_cubic_nonlinear(grid, knots)
    assert nonlinear.shape[1] == 3
    second = np.diff(basis[:, 0], n=2)
    assert np.allclose(second, 0.0, atol=1e-12)
    left = grid < knots[0]
    right = grid > knots[-1]
    assert np.allclose(nonlinear[left], 0.0, atol=1e-12)
    right_slopes = np.diff(nonlinear[right], axis=0)
    assert np.allclose(right_slopes, right_slopes[0], atol=1e-8)
    interior = (grid > knots[0] + 0.05) & (grid < knots[-1] - 0.05)
    assert np.max(np.abs(np.diff(nonlinear[interior], n=2, axis=0))) > 1e-6
    for knot in knots:
        left_x = np.array([knot - 1e-8])
        right_x = np.array([knot + 1e-8])
        assert restricted_cubic_basis(left_x, knots) == pytest.approx(
            restricted_cubic_basis(right_x, knots), abs=1e-6
        )


def test_edge_cases_reconstruction_and_support_reporting() -> None:
    rows = [
        _row(classic_fico="700", original_dti="0", entry_age="0", original_term="360"),
        _row(classic_fico="700", original_dti="0", entry_age="1", original_term="180"),
        _row(classic_fico="700", original_dti="", entry_age="2", original_term="240"),
        _row(classic_fico="700", original_dti="35", entry_age="6", original_term="300"),
        _row(classic_fico="700", original_dti="35", entry_age="7", original_term="120"),
        _row(classic_fico="700", original_dti="35", entry_age="12", original_term="480"),
        _row(classic_fico="700", original_dti="35", entry_age="13", original_term=""),
        _row(classic_fico="700", original_dti="35", entry_age="20", occupancy_status="P"),
        _row(classic_fico="700", original_dti="35", original_ltv="", loan_purpose=""),
        _row(classic_fico="", original_dti="35", borrower_count="missing"),
    ]
    labels = [0, 0, 1, 0, 1, 0, 1, 1, 0, 1]
    fitted = _fit(rows, labels, specification="spline", l2=0.6)
    fico_state = next(state for state in fitted.preprocessing.continuous if state.name == "classic_fico")
    dti_state = next(state for state in fitted.preprocessing.continuous if state.name == "original_dti")
    ltv_state = next(state for state in fitted.preprocessing.continuous if state.name == "original_ltv")
    assert fico_state.disabled_reason == "constant_observed_training_values"
    assert dti_state.missing_supported is True
    assert "original_dti.missing" in fitted.column_names
    occupancy = next(state for state in fitted.preprocessing.categorical if state.name == "occupancy_status")
    assert occupancy.supported[occupancy.levels.index("S")] is False
    s_index = fitted.column_names.index("occupancy_status.S")
    assert fitted.coefficients[s_index] == 0.0
    scoring = [
        _row(classic_fico="700", original_dti="0", entry_age="0"),
        _row(classic_fico="700", original_dti="", entry_age="1"),
        _row(classic_fico="850", original_dti="35", occupancy_status="S", entry_age="13"),
        _row(classic_fico="300", original_ltv="1", original_principal="90000", contractual_rate="9.5"),
        _row(classic_fico="700", original_dti="35", original_term="240", loan_purpose="R"),
    ]
    keys = _keys(len(scoring), month="2015-01")
    design = fitted.transformed_design(keys, scoring)
    reconstructed = fitted.intercept + design @ fitted.coefficients
    margins = emit_margins(fitted, keys, scoring)
    assert margins == pytest.approx(tuple(float(value) for value in reconstructed), abs=1e-12)
    assert all(np.isfinite(margins))
    report = fitted.support_report(keys, scoring)
    assert report[0]["missing"]["original_dti"] is False
    assert report[1]["missing"]["original_dti"] is True
    assert report[2]["support_excursion"]["classic_fico"] is True
    assert report[2]["clipped"]["classic_fico"] is True
    assert report[2]["support_excursion"]["occupancy_status"] is True
    zero_design = fitted.transformed_design(keys[:1], scoring[:1])
    missing_design = fitted.transformed_design(keys[1:2], scoring[1:2])
    dti_missing_col = fitted.column_names.index("original_dti.missing")
    assert zero_design[0, dti_missing_col] == 0.0
    assert missing_design[0, dti_missing_col] == 1.0
    assert ltv_state.missing_supported is True
    with pytest.raises(LogisticContractError, match="FICO"):
        fitted.predict_margins(keys[:1], [_row(classic_fico="200")])
    with pytest.raises(LogisticContractError, match="purpose"):
        fitted.predict_margins(keys[:1], [_row(loan_purpose="X")])
    with pytest.raises(LogisticContractError, match="principal"):
        fitted.predict_margins(keys[:1], [_row(original_principal="0")])
    with pytest.raises(LogisticContractError, match="DTI"):
        fitted.predict_margins(keys[:1], [_row(original_dti="999")])
    zero = parse_predictor_row(_row(original_dti="0"))
    missing = parse_predictor_row(_row(original_dti=""))
    assert zero["original_dti"] == 0.0
    assert missing["original_dti"] is None


def test_tied_knots_constant_and_entirely_missing_columns() -> None:
    rows = [_row(classic_fico="710", original_dti="", original_ltv="80") for _ in range(8)]
    for index, row in enumerate(rows):
        row["loan_purpose"] = "P" if index < 4 else "C"
        row["entry_age"] = str(index)
    labels = [0, 0, 0, 0, 1, 1, 1, 1]
    fitted = _fit(rows, labels, specification="spline", l2=0.5)
    dti = next(state for state in fitted.preprocessing.continuous if state.name == "original_dti")
    fico = next(state for state in fitted.preprocessing.continuous if state.name == "classic_fico")
    ltv = next(state for state in fitted.preprocessing.continuous if state.name == "original_ltv")
    assert dti.disabled_reason == "no_observed_training_values"
    assert fico.disabled_reason == "constant_observed_training_values"
    assert ltv.disabled_reason == "constant_observed_training_values"
    assert dti.missing_supported is True
    never_missing = _fit(
        [_row(original_dti="30" if i < 4 else "40", loan_purpose="P" if i < 4 else "N") for i in range(8)],
        labels,
        specification="linear",
        l2=0.5,
    )
    dti_state = next(state for state in never_missing.preprocessing.continuous if state.name == "original_dti")
    assert dti_state.missing_supported is False
    miss_index = never_missing.column_names.index("original_dti.missing")
    assert never_missing.coefficients[miss_index] == 0.0
    scored = never_missing.predict_margins(_keys(1), [_row(original_dti="")])
    assert np.isfinite(scored[0])
    tied_rows = []
    tied_labels = []
    for index, fico_value in enumerate([640, 640, 640, 700, 700, 700, 760, 760]):
        tied_rows.append(_row(classic_fico=str(fico_value), original_dti=str(20 + index)))
        tied_labels.append(0 if index < 4 else 1)
    tied = _fit(tied_rows, tied_labels, specification="spline", l2=0.3)
    tied_state = next(state for state in tied.preprocessing.continuous if state.name == "classic_fico")
    assert tied_state.basis_kind in {"linear", "restricted_cubic_spline"}
    assert len(tied_state.knots) == len(set(tied_state.knots))


def _boundary_training_tables() -> TemporalTables:
    loans = []
    months = [
        "2006-10",
        "2007-03",
        "2007-09",
        "2008-04",
        "2008-11",
        "2009-06",
        "2010-01",
        "2010-08",
        "2011-02",
        "2011-09",
        "2011-10",
        "2012-03",
        "2012-09",
        "2015-01",
        "2015-01",
        "2015-01",
    ]
    states = ["N", "E", "N", "E", "N", "N", "E", "N", "E", "N", "N", "E", "U", "N", "U", "N"]
    for index, (month, state) in enumerate(zip(months, states, strict=True)):
        loans.append((f"M{index:02d}", month, state, f"{20 + index}.00"))
    tables = _tables(loans)
    ficos = ["640", "660", "680", "700", "720", "740", "760", "780", "650", "710", "690", "730", "750", "705", "715", "725"]
    dtis = ["25", "28", "30", "32", "35", "38", "40", "42", "22", "36", "33", "37", "39", "0", "", "34"]
    ages = ["0", "1", "2", "3", "4", "6", "7", "8", "12", "13", "5", "9", "1", "0", "2", "4"]
    for index, feature in enumerate(tables.features):
        feature["classic_fico"] = ficos[index]
        feature["original_dti"] = dtis[index]
        feature["entry_age"] = ages[index]
        feature["original_ltv"] = str(70 + (index % 5) * 5)
        feature["original_principal"] = str(150000 + index * 5000)
        feature["contractual_rate"] = f"{3.5 + 0.1 * index:.2f}"
        feature["original_term"] = ["360", "180", "240", "300", "120"][index % 5]
        feature["loan_purpose"] = ["P", "C", "N", "R"][index % 4]
        feature["occupancy_status"] = ["P", "S", "I"][index % 3]
        feature["borrower_count"] = "one" if index % 2 == 0 else "multiple"
    return tables


def test_m21_synthetic_path_invariance_and_repeat_fits() -> None:
    tables = _boundary_training_tables()
    access = BenchmarkAccess(TemporalReader(tables))
    train = access.training(2015)
    target = fitting_target(train)
    linear = fit_logistic(
        train.keys,
        train.predictors,
        target,
        specification="linear",
        l2=0.7,
        lineage=access.lineage,
        update_year=2015,
        seed=11,
    )
    spline = fit_logistic(
        train.keys,
        train.predictors,
        target,
        specification="spline",
        l2=0.7,
        lineage=access.lineage,
        update_year=2015,
        seed=11,
    )
    scored = access.monthly_scoring("2015-01")
    assert {key.loan_identifier for key in scored.keys} == {"M13", "M14", "M15"}
    unresolved = next(key for key in scored.keys if key.loan_identifier == "M14")
    assert unresolved.decision_month == "2015-01"
    linear_margins = emit_margins(linear, scored.keys, scored.predictors)
    spline_margins = emit_margins(spline, scored.keys, scored.predictors)
    assert len(linear_margins) == len(scored.keys)
    fingerprint = (linear.learned_fingerprint(), spline.learned_fingerprint())
    mutated_outcomes = deepcopy(tables.outcomes or [])
    for row in mutated_outcomes:
        if row["decision_month"] >= "2011-10":
            row["outcome_state"] = "E"
            row["binary_label"] = "1"
    mutated_features = deepcopy(tables.features)
    for feature in mutated_features:
        if feature["loan_identifier"] in {"M10", "M11", "M12"}:
            feature["classic_fico"] = "610"
        if feature["loan_identifier"] == "M15":
            feature["original_ltv"] = "95"
    mutated_features = list(reversed(mutated_features))
    after = BenchmarkAccess(
        TemporalReader(
            TemporalTables(
                candidates=list(reversed(tables.candidates)),
                features=mutated_features,
                outcomes=mutated_outcomes,
                run_id=RUN,
            )
        )
    )
    train_after = after.training(2015)
    assert fitting_target(train_after) == target
    assert train_after.predictors == train.predictors
    scored_after = after.monthly_scoring("2015-01")
    after_linear = dict(
        zip(
            [key.loan_identifier for key in scored_after.keys],
            emit_margins(linear, scored_after.keys, scored_after.predictors),
            strict=True,
        )
    )
    before_linear = dict(
        zip(
            [key.loan_identifier for key in scored.keys],
            linear_margins,
            strict=True,
        )
    )
    assert after_linear["M13"] == before_linear["M13"]
    assert after_linear["M14"] == before_linear["M14"]
    assert after_linear["M15"] != before_linear["M15"]
    reordered_keys = tuple(reversed(scored.keys))
    reordered_predictors = tuple(reversed(scored.predictors))
    reordered = dict(
        zip(
            [key.loan_identifier for key in reordered_keys],
            emit_margins(spline, reordered_keys, reordered_predictors),
            strict=True,
        )
    )
    original_spline = dict(
        zip(
            [key.loan_identifier for key in scored.keys],
            spline_margins,
            strict=True,
        )
    )
    assert reordered == original_spline
    assert (linear.learned_fingerprint(), spline.learned_fingerprint()) == fingerprint
    repeat = fit_logistic(
        train.keys,
        train.predictors,
        target,
        specification="spline",
        l2=0.7,
        lineage=access.lineage,
        update_year=2015,
        seed=11,
    )
    assert emit_margins(repeat, scored.keys, scored.predictors) == pytest.approx(
        spline_margins, abs=1e-10
    )
    with pytest.raises((EstimatorContractError, LogisticContractError)):
        emit_margins(linear, tuple(reversed(scored.keys)), scored.predictors, expected_keys=scored.keys)
    broken = dict(scored.predictors[0])
    broken["entry_upb"] = "1.00"
    with pytest.raises(EstimatorContractError):
        linear.predict_margins(scored.keys[:1], [broken])
    cal = access.primary_calibration(2015)
    with pytest.raises(LogisticContractError, match="aligned"):
        fit_logistic(
            train.keys,
            train.predictors,
            target[:-1],
            specification="linear",
            l2=0.7,
            lineage=access.lineage,
            update_year=2015,
        )
    assert all("binary_label" not in row for row in scored.predictors)
    assert cal.keys
    assert PREDICTOR_FIELDS[0] == "classic_fico"
    assert linear.identity.family == "logistic"
    assert linear.fit_ref.mapping_variant == "raw"
    assert linear.diagnostics["helper"]["solver"] == "L-BFGS-B"
