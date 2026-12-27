"""Connected fitted M3.2 predictions through seal, assessment and M3.3 evaluation."""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from credit_risk.analytical_dataset.m13_access import TemporalReader
from credit_risk.analytical_dataset.m13_calendar import launch_month_mapping, launch_spec, update_year_for_scoring_month
from credit_risk.temporal_robustness.m31_access import M31Access
from credit_risk.temporal_robustness.m31_contract import REPLAY_ALIASES, SAFEGUARD_VERSION, STRATEGIES
from credit_risk.temporal_robustness.m31_replay import apply_successful_synthetic_update
from credit_risk.temporal_robustness.m31_seal import AssessmentSpy, consume_verified_partition, stage_and_seal, verify_and_release
from credit_risk.temporal_robustness.m31_state import fake_probability, fake_raw_margin, recipe_key
from credit_risk.temporal_robustness.m32_engine import ReplayEngine
from credit_risk.temporal_robustness.m33_eval import evaluate_verified_replay
from credit_risk.temporal_robustness.m33_metrics import loss_difference
from m32_fixtures import RUN
from m33_fixtures import mixed_calendar_tables


CONFIG = {"run_id": RUN, "purpose": "m3.3-connected-mixed-coverage"}
FITTED = (2008, "RCS-01")


def _complete_lightweight_units(engine: ReplayEngine) -> None:
    for launch in (2008, 2010, 2013, 2016):
        for recipe in REPLAY_ALIASES:
            if (launch, recipe) == FITTED:
                continue
            key = recipe_key(launch, recipe)
            if key not in engine.book.units:
                engine.book.launch(launch=launch, recipe=recipe, supported=True)
            for year in launch_spec(launch).updates:
                if year == launch:
                    continue
                apply_successful_synthetic_update(engine.book, launch=launch, recipe=recipe, update_year=year)


def _fake_rows(engine: ReplayEngine, *, launch: int, recipe: str, month: str) -> list[dict]:
    access = engine.access
    batch = access.monthly_scoring(launch=launch, scoring_month=month)
    key = recipe_key(launch, recipe)
    update_year = update_year_for_scoring_month(month)
    state = engine.book.unit_at(key, update_year)
    rows = []
    if not state.supported:
        return rows
    for strategy in STRATEGIES:
        pipeline = engine.book.strategy_pipeline(key, strategy, update_year)
        score_pipeline = engine.book.strategy_pipeline(key, "F", update_year) if strategy in {"F", "C"} else pipeline
        for key_row, predictors in zip(batch.keys, batch.predictors, strict=True):
            margin = fake_raw_margin(score_pipeline, predictors)
            rows.append(
                {
                    "loan_identifier": key_row.loan_identifier,
                    "decision_month": key_row.decision_month,
                    "launch": launch,
                    "family": key.family,
                    "specification": key.specification,
                    "recipe": recipe,
                    "strategy": strategy,
                    "scheduled_update": pipeline.scheduled_update,
                    "effective_base_update": pipeline.effective_base_update,
                    "effective_mapping_update": pipeline.effective_mapping_update,
                    "preprocessing_ref": pipeline.preprocessing_ref,
                    "base_ref": pipeline.base_ref,
                    "mapping_ref": pipeline.mapping_ref,
                    "raw_margin": margin,
                    "predicted_probability": fake_probability(pipeline, margin),
                    "safeguard_version": SAFEGUARD_VERSION,
                }
            )
    return rows


def _mixed_partitions(engine: ReplayEngine):
    months = []
    seen = set()
    for row in launch_month_mapping():
        month = str(row["scoring_month"])
        if month not in seen:
            seen.add(month)
            months.append(month)
    for month in months:
        rows = []
        launches = sorted({int(item["launch"]) for item in launch_month_mapping() if item["scoring_month"] == month})
        for launch in launches:
            pool = engine.current_pool(launch=launch, scoring_month=month)
            for recipe in REPLAY_ALIASES:
                if (launch, recipe) == FITTED:
                    rows.extend(
                        engine.score_month(
                            launch=launch,
                            recipe=recipe,
                            scoring_month=month,
                            pool_identity=pool,
                        )
                    )
                else:
                    rows.extend(_fake_rows(engine, launch=launch, recipe=recipe, month=month))
        yield {"decision_month": month, "rows": rows}


def test_connected_fitted_path_through_seal_assessment_and_evaluation(tmp_path: Path) -> None:
    reader = TemporalReader(mixed_calendar_tables())
    engine = ReplayEngine(reader, expected_run_id=RUN)
    engine.launch_unit(launch=2008, recipe="RCS-01")
    for year in (2009, 2010, 2011, 2012):
        engine.update_unit(launch=2008, recipe="RCS-01", update_year=year)
    _complete_lightweight_units(engine)

    expected_rows = engine.score_month(
        launch=2008,
        recipe="RCS-01",
        scoring_month="2009-01",
        pool_identity=engine.current_pool(launch=2008, scoring_month="2009-01"),
    )
    f_probs = [row["predicted_probability"] for row in expected_rows if row["strategy"] == "F"]
    c_probs = [row["predicted_probability"] for row in expected_rows if row["strategy"] == "C"]
    r_probs = [row["predicted_probability"] for row in expected_rows if row["strategy"] == "R"]
    assert c_probs != r_probs
    assert [row["raw_margin"] for row in expected_rows if row["strategy"] == "F"] == [
        row["raw_margin"] for row in expected_rows if row["strategy"] == "C"
    ]

    out_dir = tmp_path / "replay"
    seal = stage_and_seal(
        out_dir=out_dir,
        access=M31Access(reader),
        book=engine.book,
        partitions=_mixed_partitions(engine),
        config=CONFIG,
    )
    assert seal["assessment_authorized"] is False
    verified = verify_and_release(
        out_dir=out_dir,
        access=M31Access(reader),
        expected_config_digest=seal["config_digest"],
        expected_seal_digest=seal["digest"],
    )
    sealed = [
        row
        for row in consume_verified_partition(verified, "2009-01")
        if int(row["launch"]) == 2008 and row["recipe"] == "RCS-01"
    ]
    expected_by_key = {
        (row["loan_identifier"], row["strategy"]): row for row in expected_rows
    }
    for row in sealed:
        match = expected_by_key[(row["loan_identifier"], row["strategy"])]
        assert row["raw_margin"] == match["raw_margin"]
        assert row["predicted_probability"] == match["predicted_probability"]
        assert row["base_ref"] == match["base_ref"]
        assert row["mapping_ref"] == match["mapping_ref"]
        assert row["effective_mapping_update"] == match["effective_mapping_update"]

    spy = AssessmentSpy(reader)
    report = evaluate_verified_replay(verified, reader=reader, spy=spy)
    assert report["rescored"] is False
    assert spy.calls > 0
    unit = next(item for item in report["units"] if item["launch"] == 2008 and item["recipe"] == "RCS-01")
    assert unit["supported"] is True
    assert unit["role"] == "primary"
    month = next(item for item in unit["maintenance_months"] if item["decision_month"] == "2009-01")
    assert month["C_minus_R"]["n_unresolved"] >= 1

    assessed_outcomes = {
        row["loan_identifier"]: row
        for row in spy.reader.later_assessment(
            __import__("credit_risk.analytical_dataset.m13_access", fromlist=["AssessmentRequest"]).AssessmentRequest(
                launch=2008,
                scoring_month="2009-01",
                family="logistic",
                strategies=STRATEGIES,
                assessment_cutoff="2020-12",
                predictions=tuple(
                    {
                        "loan_identifier": row["loan_identifier"],
                        "decision_month": row["decision_month"],
                        "launch": 2008,
                        "scoring_month": "2009-01",
                        "family": "logistic",
                        "strategy": row["strategy"],
                        "predicted_probability": row["predicted_probability"],
                    }
                    for row in sealed
                ),
            )
        ).outcomes
    }
    resolved_diffs = []
    unresolved = 0
    for loan_id, outcome in assessed_outcomes.items():
        c_row = expected_by_key[(loan_id, "C")]
        r_row = expected_by_key[(loan_id, "R")]
        if outcome["outcome_state"] == "U":
            assert outcome["binary_label"] is None
            unresolved += 1
            continue
        resolved_diffs.append(
            loss_difference(
                float(c_row["predicted_probability"]),
                float(r_row["predicted_probability"]),
                int(outcome["binary_label"]),
            )
        )
    assert unresolved >= 1
    independent_mean = math.fsum(resolved_diffs) / len(resolved_diffs)
    assert abs(float(month["C_minus_R"]["resolved_mean"]["value"]) - independent_mean) <= 1e-12
    assert report["calendar"]["n_launch_months"] == 213
    lin = next(item for item in report["units"] if item["recipe"] == "LIN-01" and item["launch"] == 2008)
    assert lin["role"] == "m3_sensitivity_only"
