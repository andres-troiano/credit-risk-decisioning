"""Independent synthetic checks of the RCS transform and M2.6 mapping path."""

from __future__ import annotations

import math

import numpy as np
import pytest

from credit_risk.analytical_dataset.m13_access import KeyRow
from credit_risk.analytical_dataset.m13_contract import PREDICTOR_FIELDS
from credit_risk.predictive_benchmark.m21_identity import DataLineage
from credit_risk.predictive_benchmark.m22_logistic import fit_logistic, parse_predictor_row
from credit_risk.predictive_benchmark.m24_calibration import apply_primary_mapping
from credit_risk.temporal_robustness.m32_fit import mapped_probability
from credit_risk.held_out_evaluation.m53_fit import apply_mapping, lineage_for
from credit_risk.held_out_evaluation.m53_state import apply_update, freeze_state, initial_state, require_year_state, score_arms


KNOT_QUANTILES = (0.05, 0.275, 0.50, 0.725, 0.95)
CONTINUOUS = (
    ("classic_fico", "classic_fico"),
    ("original_ltv", "original_ltv"),
    ("original_dti", "original_dti"),
    ("log_original_principal", "original_principal"),
    ("contractual_rate", "contractual_rate"),
)
TERM_LEVELS = ("120", "180", "240", "300", "360", "other", "missing")
PURPOSE_LEVELS = ("P", "C", "N", "R", "missing")
OCCUPANCY_LEVELS = ("P", "I", "S", "missing")
BORROWER_LEVELS = ("one", "multiple", "missing")
AGE_BANDS = ("0", "1", "2-6", "7-12", "13+", "missing")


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
    assert tuple(row) == PREDICTOR_FIELDS
    return row


def _training() -> tuple[list[dict[str, str]], list[int]]:
    ficos = [620, 640, 660, 680, 700, 720, 740, 760, 780, 800, 630, 790]
    ltvs = [60, 70, 75, 80, 85, 90, 95, 70, 80, 85, 65, 92]
    dtis = [20, 25, 30, 35, 40, 45, 28, 33, 38, 42, 22, 48]
    principals = [120000, 150000, 180000, 200000, 220000, 250000, 160000, 210000, 190000, 240000, 130000, 260000]
    rates = [3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 3.6, 4.1, 4.4, 5.2, 3.9]
    terms = ["120", "180", "240", "300", "360", "360", "180", "240", "480", "360", "120", "300"]
    purposes = ["P", "C", "N", "R", "P", "C", "N", "P", "R", "C", "P", "N"]
    occupancy = ["P", "I", "S", "P", "I", "P", "S", "P", "I", "P", "S", "P"]
    borrowers = ["one", "multiple", "one", "multiple", "one", "missing", "one", "multiple", "one", "multiple", "one", "multiple"]
    ages = ["0", "1", "2", "6", "7", "12", "13", "3", "8", "20", "1", "4"]
    rows = []
    labels = []
    for index in range(12):
        rows.append(
            _row(
                classic_fico=str(ficos[index]),
                original_ltv=str(ltvs[index]),
                original_dti="" if index == 5 else str(dtis[index]),
                original_principal=str(principals[index]),
                contractual_rate=str(rates[index]),
                original_term=terms[index],
                loan_purpose=purposes[index],
                occupancy_status=occupancy[index],
                borrower_count=borrowers[index],
                entry_age=ages[index],
            )
        )
        labels.append(1 if index % 3 == 0 else 0)
    return rows, labels


def _keys(n: int, month: str = "2015-01") -> tuple[KeyRow, ...]:
    return tuple(KeyRow(f"SYN{index:03d}", month) for index in range(n))


def _parsed_continuous(row: dict[str, str], name: str, source: str) -> float | None:
    parsed = parse_predictor_row(row)
    if name == "log_original_principal":
        return parsed["log_original_principal"]
    return parsed[name]


def _age_band(age_token: str) -> str:
    if age_token == "":
        return "missing"
    age = int(age_token)
    if age == 0:
        return "0"
    if age == 1:
        return "1"
    if 2 <= age <= 6:
        return "2-6"
    if 7 <= age <= 12:
        return "7-12"
    return "13+"


def _independent_knots(observed: np.ndarray) -> tuple[float, ...]:
    raw = np.quantile(observed, KNOT_QUANTILES, method="linear")
    unique: list[float] = []
    for value in sorted(float(item) for item in raw.tolist()):
        if not unique or value != unique[-1]:
            unique.append(value)
    return tuple(unique)


def _independent_nonlinear(values: np.ndarray, knots: tuple[float, ...]) -> np.ndarray:
    span = knots[-1] - knots[0]
    scale = span * span
    last = knots[-1]
    penultimate = knots[-2]
    denom = last - penultimate
    columns = []
    for knot in knots[:-2]:
        nonlinear = (
            np.maximum(values - knot, 0.0) ** 3
            - np.maximum(values - penultimate, 0.0) ** 3 * (last - knot) / denom
            + np.maximum(values - last, 0.0) ** 3 * (penultimate - knot) / denom
        )
        columns.append(nonlinear / scale)
    return np.column_stack(columns)


def _independent_basis(values: np.ndarray, knots: tuple[float, ...]) -> np.ndarray:
    linear = values.reshape(-1, 1)
    return np.concatenate([linear, _independent_nonlinear(values, knots)], axis=1)


def _fit_independent_state(train_rows: list[dict[str, str]]) -> dict[str, dict]:
    state = {}
    for name, source in CONTINUOUS:
        observed = []
        missing = False
        for row in train_rows:
            value = _parsed_continuous(row, name, source)
            if value is None:
                missing = True
            else:
                observed.append(float(value))
        array = np.asarray(observed, dtype=np.float64)
        knots = _independent_knots(array)
        median = float(np.median(array))
        raw = _independent_basis(array, knots)
        raw_median = _independent_basis(np.asarray([median], dtype=np.float64), knots)
        centers = raw_median.reshape(-1)
        centered = raw - raw_median.reshape(1, -1)
        scales = tuple(float(np.std(centered[:, index], ddof=0)) for index in range(centered.shape[1]))
        state[name] = {
            "train_min": float(np.min(array)),
            "train_max": float(np.max(array)),
            "median": median,
            "knots": knots,
            "centers": tuple(float(item) for item in centers),
            "scales": scales,
            "missing_supported": missing,
        }
    return state


def _category(row: dict[str, str], field: str) -> str:
    if field == "original_term":
        token = row["original_term"]
        if token == "":
            return "missing"
        if token in {"120", "180", "240", "300", "360"}:
            return token
        return "other"
    if field == "entry_age":
        return _age_band(row["entry_age"])
    if field == "loan_purpose":
        return "missing" if row["loan_purpose"] == "" else row["loan_purpose"]
    if field == "occupancy_status":
        return "missing" if row["occupancy_status"] == "" else row["occupancy_status"]
    if field == "borrower_count":
        return "missing" if row["borrower_count"] in {"", "missing"} else row["borrower_count"]
    raise AssertionError(field)


def _independent_design(row: dict[str, str], state: dict[str, dict]) -> np.ndarray:
    columns: list[float] = []
    clipped_flags = {}
    for name, source in CONTINUOUS:
        raw = _parsed_continuous(row, name, source)
        term = state[name]
        if raw is None:
            width = 1 + (len(term["knots"]) - 2)
            columns.extend([0.0] * width)
            columns.append(1.0)
            clipped_flags[source] = False
            continue
        value = float(raw)
        clipped = False
        if value < term["train_min"] or value > term["train_max"]:
            value = min(max(value, term["train_min"]), term["train_max"])
            clipped = True
        basis = _independent_basis(np.asarray([value], dtype=np.float64), term["knots"]).reshape(-1)
        for index, raw_value in enumerate(basis):
            scale = term["scales"][index]
            centered = float(raw_value) - term["centers"][index]
            columns.append(0.0 if scale <= 0.0 else centered / scale)
        columns.append(0.0)
        clipped_flags[source] = clipped
    for field, levels in (
        ("original_term", TERM_LEVELS),
        ("loan_purpose", PURPOSE_LEVELS),
        ("occupancy_status", OCCUPANCY_LEVELS),
        ("borrower_count", BORROWER_LEVELS),
        ("entry_age", AGE_BANDS),
    ):
        chosen = _category(row, field)
        for level in levels:
            columns.append(1.0 if chosen == level else 0.0)
    return np.asarray(columns, dtype=np.float64), clipped_flags


def _independent_sigmoid(linear: float) -> float:
    if linear >= 0.0:
        return 1.0 / (1.0 + math.exp(-linear))
    exp_value = math.exp(linear)
    return exp_value / (1.0 + exp_value)


def test_independent_rcs_transform_matches_range_edges_tails_missingness_and_batch() -> None:
    train_rows, labels = _training()
    fitted = fit_logistic(
        _keys(len(train_rows)),
        train_rows,
        labels,
        specification="spline",
        l2=1e-4,
        lineage=DataLineage(run_id="m5-rcs-review"),
        update_year=2019,
        seed=42,
        term_vocabulary="expanded",
    )
    independent = _fit_independent_state(train_rows)
    fico = next(item for item in fitted.preprocessing.continuous if item.name == "classic_fico")
    assert fico.knots == pytest.approx(independent["classic_fico"]["knots"])
    assert fico.train_min == independent["classic_fico"]["train_min"]
    assert fico.train_max == independent["classic_fico"]["train_max"]
    assert parse_predictor_row(_row(original_principal="200000"))["log_original_principal"] == pytest.approx(
        math.log(200000.0)
    )
    last_knot = independent["classic_fico"]["knots"][-1]
    scoring = [
        _row(classic_fico=str(int(independent["classic_fico"]["train_min"]))),
        _row(classic_fico=str(int(independent["classic_fico"]["train_max"]))),
        _row(classic_fico="850"),
        _row(classic_fico=str(int(round((last_knot + independent["classic_fico"]["train_max"]) / 2.0)))),
        _row(classic_fico="710", original_dti=""),
        _row(classic_fico="690", contractual_rate="4.125"),
    ]
    keys = _keys(len(scoring), month="2021-01")
    batch = fitted.predict_margins(keys, scoring)
    report = fitted.support_report(keys, scoring)
    reconstructed = []
    for index, row in enumerate(scoring):
        design, clipped = _independent_design(row, independent)
        assert design.shape[0] == fitted.coefficients.shape[0]
        margin = float(fitted.intercept + design @ fitted.coefficients)
        reconstructed.append(margin)
        single = fitted.predict_margins(keys[index : index + 1], scoring[index : index + 1])
        assert single[0] == pytest.approx(batch[index], abs=1e-12)
        assert batch[index] == pytest.approx(margin, abs=1e-10)
        if index == 2:
            assert clipped["classic_fico"] is True
            assert report[index]["clipped"]["classic_fico"] is True
            clipped_row = dict(row)
            clipped_row["classic_fico"] = str(int(independent["classic_fico"]["train_max"]))
            clipped_design, _ = _independent_design(clipped_row, independent)
            assert margin == pytest.approx(float(fitted.intercept + clipped_design @ fitted.coefficients), abs=1e-10)
        if index == 3:
            assert clipped["classic_fico"] is False
            assert float(row["classic_fico"]) > last_knot
            unclipped = float(row["classic_fico"])
            assert unclipped != independent["classic_fico"]["train_max"]
        if index == 4:
            missing_col = list(fitted.column_names).index("original_dti.missing")
            design_row = fitted.transformed_design(keys[index : index + 1], scoring[index : index + 1])
            assert design_row[0, missing_col] == 1.0
            dti_linear = list(fitted.column_names).index("original_dti.linear")
            assert design_row[0, dti_linear] == 0.0
    assert reconstructed == pytest.approx(list(batch), abs=1e-10)


def test_mapping_uses_raw_margin_one_sigmoid_and_one_safeguard() -> None:
    intercept = -2.35
    slope = 1.65
    margins = (-8.0, -1.25, 0.0, 0.4, 3.5, 40.0, -40.0)
    for margin in margins:
        independent = _independent_sigmoid(intercept + slope * margin)
        independent = min(max(independent, 1e-12), 1.0 - 1e-12)
        mapped = mapped_probability(margin, intercept, slope)
        applied = apply_mapping(margin, intercept, slope)
        direct = apply_primary_mapping(margin, intercept, slope).predicted_probability
        assert mapped == pytest.approx(independent, abs=1e-15)
        assert applied == mapped
        assert direct == mapped
        assert 1e-12 <= mapped <= 1.0 - 1e-12
    with pytest.raises(Exception):
        apply_primary_mapping(0.0, intercept, 0.0)
    raw_then_map = mapped_probability(0.4, intercept, slope)
    already_probability = 1.0 / (1.0 + math.exp(-0.4))
    remapped = mapped_probability(already_probability, intercept, slope)
    assert raw_then_map != pytest.approx(remapped, abs=1e-6)


def test_year_isolation_keeps_distinguishable_january_states() -> None:
    train_rows, train_y = _training()
    train_keys = _keys(len(train_rows), month="2015-06")
    cal_rows = [_row(classic_fico=str(650 + 10 * index), original_dti="" if index == 2 else "33") for index in range(8)]
    cal_y = [1 if index % 4 == 0 else 0 for index in range(8)]
    cal_keys = _keys(8, month="2016-06")
    lineage = lineage_for("m5-rcs-year-isolation")
    launch = initial_state(
        "RCS-01",
        lineage=lineage,
        train_keys=train_keys,
        train_predictors=train_rows,
        train_labels=train_y,
        cal_keys=cal_keys,
        cal_predictors=cal_rows,
        cal_labels=cal_y,
    )
    snapshot_2019 = freeze_state(launch)
    later_labels = [1 if index % 2 == 0 else 0 for index in range(len(train_y))]
    updated = apply_update(
        launch,
        lineage=lineage,
        update_year=2020,
        train_keys=train_keys,
        train_predictors=train_rows,
        train_labels=later_labels,
        cal_keys_c=cal_keys,
        cal_keys_r=cal_keys,
        cal_predictors=cal_rows,
        cal_labels=[1 if index % 3 == 0 else 0 for index in range(8)],
    )
    snapshot_2020 = freeze_state(updated)
    require_year_state(snapshot_2019, recipe="RCS-01", year=2019)
    require_year_state(snapshot_2020, recipe="RCS-01", year=2020)
    with pytest.raises(Exception, match="wrong-year state assigned after launch"):
        require_year_state(snapshot_2019, recipe="RCS-01", year=2020)
    scored_2019 = score_arms(snapshot_2019, cal_keys[:4], cal_rows[:4])
    scored_2020 = score_arms(snapshot_2020, cal_keys[:4], cal_rows[:4])
    assert scored_2019["F"] == scored_2020["F"]
    assert scored_2019["C"] != scored_2020["C"]
    assert scored_2019["R"] != scored_2020["R"]
    assert all(left[0] == right[0] for left, right in zip(scored_2020["F"], scored_2020["C"], strict=True))
    assert snapshot_2020.recalibrated.fitted is snapshot_2020.launch_arm.fitted
    assert snapshot_2020.retrained.fitted is not snapshot_2020.launch_arm.fitted
    r_margin = snapshot_2020.retrained.fitted.predict_margins(cal_keys[:1], cal_rows[:1])[0]
    f_margin = snapshot_2020.frozen.fitted.predict_margins(cal_keys[:1], cal_rows[:1])[0]
    assert r_margin != pytest.approx(f_margin)
    mapped_c = mapped_probability(
        scored_2020["C"][0][0],
        snapshot_2020.recalibrated.intercept,
        snapshot_2020.recalibrated.slope,
    )
    assert mapped_c == pytest.approx(scored_2020["C"][0][1], abs=1e-15)
    mapped_r = mapped_probability(
        r_margin,
        snapshot_2020.retrained.intercept,
        snapshot_2020.retrained.slope,
    )
    assert mapped_r == pytest.approx(scored_2020["R"][0][1], abs=1e-15)
    stale = mapped_probability(
        r_margin,
        snapshot_2020.recalibrated.intercept,
        snapshot_2020.recalibrated.slope,
    )
    assert stale != pytest.approx(mapped_r, abs=1e-8)
