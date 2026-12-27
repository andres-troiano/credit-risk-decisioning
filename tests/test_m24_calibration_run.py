"""Synthetic M2.4 calibration staging and sensitivity tests."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import pytest

from credit_risk.analytical_dataset.m13_access import TemporalReader, TemporalTables
from credit_risk.predictive_benchmark.m21_access import BenchmarkAccess
from credit_risk.predictive_benchmark.m21_identity import (
    CandidateIdentity,
    DataLineage,
    UpdateFitRef,
    VersionedSettings,
    make_artifact_ref,
)
from credit_risk.predictive_benchmark.m21_predictions import FailureRecord, PredictionStore
from credit_risk.predictive_benchmark.m24_calibration import (
    CalibrationIntegrityError,
    CalibrationRequestError,
    require_m24_probability,
)
from credit_risk.predictive_benchmark.m24_calibration_run import (
    consume_frozen_base,
    pair_staged_with_assessment,
    run_calibration_update,
)
from test_m13_access import INDEX, RUN, _candidate, _feature, _outcome


CAL_MONTHS = (
    "2011-10",
    "2011-11",
    "2011-12",
    "2012-01",
    "2012-02",
    "2012-03",
    "2012-04",
    "2012-05",
    "2012-06",
    "2012-07",
    "2012-08",
    "2012-09",
)


@dataclass
class SyntheticFrozenBase:
    identity: CandidateIdentity
    fit_ref: UpdateFitRef
    margins: dict[str, float]

    def predict_margins(self, keys, predictors):
        del predictors
        return [self.margins[key.loan_identifier] for key in keys]


def _lineage() -> DataLineage:
    return DataLineage(run_id=RUN, index_version=INDEX)


def _candidate_id() -> CandidateIdentity:
    return CandidateIdentity(
        family="logistic",
        specification="spline",
        settings=VersionedSettings.from_mapping("m2.4-synthetic-settings-v0", {"recipe": "mapping"}),
        seed=11,
        lineage=_lineage(),
    )


def _raw_fit(candidate: CandidateIdentity, update_year: int = 2015) -> UpdateFitRef:
    return UpdateFitRef(
        lineage=candidate.lineage,
        candidate=candidate,
        update_year=update_year,
        preprocessing=make_artifact_ref("preprocessing", candidate.candidate_id, update_year),
        base=make_artifact_ref("base", candidate.candidate_id, update_year),
        mapping_variant="raw",
        calibration_scenario="resolved_only",
        mapping=None,
    )


def _tables(*, include_unresolved: bool = True) -> tuple[TemporalTables, dict[str, float]]:
    loans: list[tuple[str, str, str, str]] = [
        ("TR-START", "2006-10", "N", "11.00"),
        ("TR-END", "2011-09", "E", "12.00"),
    ]
    margins = {"TR-START": -0.4, "TR-END": 0.8}
    # Overlapping calibration scores with both classes, ties and mixed months.
    pattern = (
        (-1.4, "N"),
        (-0.6, "N"),
        (-0.6, "E"),
        (0.2, "N"),
        (0.2, "E"),
        (1.1, "E"),
    )
    for index, month in enumerate(CAL_MONTHS):
        score, state = pattern[index % len(pattern)]
        loan_id = f"CAL-{index:02d}"
        loans.append((loan_id, month, state, "20.00"))
        margins[loan_id] = score
        extra_id = f"CALX-{index:02d}"
        extra_state = "E" if state == "N" else "N"
        extra_score = score + 0.15
        loans.append((extra_id, month, extra_state, "21.00"))
        margins[extra_id] = extra_score
    if include_unresolved:
        loans.append(("CAL-COL", "2012-03", "U", "22.00"))
        loans.append(("CAL-U", "2012-08", "U", "23.00"))
        margins["CAL-COL"] = 0.05
        margins["CAL-U"] = -0.25
    loans.extend(
        [
            ("SCORE-N", "2015-01", "N", "31.00"),
            ("SCORE-E", "2015-01", "E", "32.00"),
            ("SCORE-U", "2015-01", "U", "33.00"),
            ("SCORE-TIE", "2015-01", "N", "34.00"),
        ]
    )
    margins["SCORE-N"] = -0.6
    margins["SCORE-E"] = 1.1
    margins["SCORE-U"] = 0.2
    margins["SCORE-TIE"] = -0.6
    candidates = [_candidate(loan_id, month, upb) for loan_id, month, _state, upb in loans]
    features = [_feature(loan_id, month) for loan_id, month, _state, _upb in loans]
    outcomes = [_outcome(loan_id, month, state=state) for loan_id, month, state, _upb in loans]
    for row in outcomes:
        if row["loan_identifier"] == "CAL-COL":
            row["unresolved_collision"] = "true"
            row["primary_reason"] = "same_month_event_exit"
    tables = TemporalTables(
        candidates=candidates,
        features=features,
        outcomes=outcomes,
        run_id=RUN,
        index_version=INDEX,
    )
    return tables, margins


def _fitted(margins: dict[str, float], *, update_year: int = 2015) -> SyntheticFrozenBase:
    candidate = _candidate_id()
    return SyntheticFrozenBase(
        identity=candidate,
        fit_ref=_raw_fit(candidate, update_year),
        margins=margins,
    )


def test_synthetic_staging_path_sensitivity_and_delayed_assessment() -> None:
    tables, margins = _tables()
    access = BenchmarkAccess(TemporalReader(tables))
    fitted = _fitted(margins)
    store = PredictionStore()
    result = run_calibration_update(
        access,
        fitted,
        update_year=2015,
        scoring_months=("2015-01",),
        store=store,
        include_sensitivity=True,
        include_lomo=True,
    )
    primary = result.mappings[("primary_logistic", "resolved_only")]
    intercept = result.mappings[("intercept_only", "resolved_only")]
    assert primary.success is True
    assert intercept.success is True
    assert primary.slope > 0.0
    assert intercept.slope == 1.0
    assert result.monthly_support
    assert len(result.lomo) == 12
    collision = result.mappings[("primary_logistic", "collisions_as_positive")]
    all_neg = result.mappings[("primary_logistic", "unresolved_as_negative")]
    all_pos = result.mappings[("primary_logistic", "unresolved_as_positive")]
    assert collision.included_count == primary.included_count + 1
    assert collision.omitted_count == 1
    assert collision.event_count == primary.event_count + 1
    assert all_neg.included_count == primary.included_count + 2
    assert all_pos.event_count == primary.event_count + 2
    assessed = access.later_assessment(
        store,
        candidate=fitted.identity,
        scoring_month="2015-01",
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
        assessment_cutoff="2017-04",
        fit=primary.fit,
    )
    assert {row["loan_identifier"] for row in assessed.outcomes} == {
        "SCORE-N",
        "SCORE-E",
        "SCORE-U",
        "SCORE-TIE",
    }
    unresolved = next(row for row in assessed.outcomes if row["loan_identifier"] == "SCORE-U")
    assert unresolved["binary_label"] is None
    paired = pair_staged_with_assessment(store, assessed, fit=primary.fit)
    assert len(paired) == 4
    for row in paired:
        require_m24_probability(row["predicted_probability"])
    staged_before = {
        row["loan_identifier"]: row["predicted_probability"]
        for row in assessed.predictions
    }
    mutated = deepcopy(tables.outcomes or [])
    for row in mutated:
        if row["loan_identifier"] in {"SCORE-N", "SCORE-E", "SCORE-TIE"}:
            row["outcome_state"] = "E" if row["outcome_state"] == "N" else "N"
            row["binary_label"] = "1" if row["outcome_state"] == "E" else "0"
            row["primary_reason"] = (
                "confirmed_event" if row["outcome_state"] == "E" else "complete_event_free_horizon"
            )
    later = BenchmarkAccess(
        TemporalReader(
            TemporalTables(
                candidates=tables.candidates,
                features=tables.features,
                outcomes=mutated,
                run_id=RUN,
                index_version=INDEX,
            )
        )
    )
    reassessed = later.later_assessment(
        store,
        candidate=fitted.identity,
        scoring_month="2015-01",
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
        assessment_cutoff="2017-04",
        fit=primary.fit,
    )
    staged_after = {
        row["loan_identifier"]: row["predicted_probability"]
        for row in reassessed.predictions
    }
    assert staged_after == staged_before
    labels_before = {row["loan_identifier"]: row["binary_label"] for row in assessed.outcomes}
    labels_after = {row["loan_identifier"]: row["binary_label"] for row in reassessed.outcomes}
    assert labels_before["SCORE-N"] != labels_after["SCORE-N"]
    sensitivity_only = deepcopy(tables.outcomes or [])
    for row in sensitivity_only:
        if row["loan_identifier"] == "CAL-U":
            row["unresolved_collision"] = "true"
    alt = BenchmarkAccess(
        TemporalReader(
            TemporalTables(
                candidates=tables.candidates,
                features=tables.features,
                outcomes=sensitivity_only,
                run_id=RUN,
                index_version=INDEX,
            )
        )
    )
    alt_store = PredictionStore()
    alt_result = run_calibration_update(
        alt,
        fitted,
        update_year=2015,
        scoring_months=("2015-01",),
        store=alt_store,
        include_sensitivity=True,
    )
    alt_primary = alt_result.mappings[("primary_logistic", "resolved_only")]
    assert alt_primary.intercept == primary.intercept
    assert alt_primary.slope == primary.slope
    original_primary_probs = [
        row.predicted_probability for row in result.mapped_rows[("2015-01", "primary_logistic", "resolved_only")]
    ]
    alt_primary_probs = [
        row.predicted_probability
        for row in alt_result.mapped_rows[("2015-01", "primary_logistic", "resolved_only")]
    ]
    assert alt_primary_probs == original_primary_probs


def test_no_unresolved_scenarios_reproduce_primary_with_separate_identities() -> None:
    tables, margins = _tables(include_unresolved=False)
    access = BenchmarkAccess(TemporalReader(tables))
    fitted = _fitted(margins)
    store = PredictionStore()
    result = run_calibration_update(
        access,
        fitted,
        update_year=2015,
        scoring_months=("2015-01",),
        store=store,
        include_sensitivity=True,
    )
    primary = result.mappings[("primary_logistic", "resolved_only")]
    assert primary.success is True
    primary_probs = [
        row.predicted_probability
        for row in result.mapped_rows[("2015-01", "primary_logistic", "resolved_only")]
    ]
    tokens = {primary.mapping_ref.token}
    for scenario in (
        "collisions_as_positive",
        "unresolved_as_negative",
        "unresolved_as_positive",
    ):
        mapping = result.mappings[("primary_logistic", scenario)]
        assert mapping.success is True
        assert mapping.intercept == pytest.approx(primary.intercept, abs=1e-12)
        assert mapping.slope == pytest.approx(primary.slope, abs=1e-12)
        assert mapping.mapping_ref.token != primary.mapping_ref.token
        tokens.add(mapping.mapping_ref.token)
        scenario_probs = [
            row.predicted_probability
            for row in result.mapped_rows[("2015-01", "primary_logistic", scenario)]
        ]
        assert scenario_probs == primary_probs
        assessed = access.later_assessment(
            store,
            candidate=fitted.identity,
            scoring_month="2015-01",
            mapping_variant="primary_logistic",
            calibration_scenario=scenario,
            assessment_cutoff="2017-04",
            fit=mapping.fit,
        )
        assert assessed.calibration_scenario == scenario
    assert len(tokens) == 4


def test_failed_diagnostic_does_not_overwrite_successful_primary() -> None:
    tables, margins = _tables()
    access = BenchmarkAccess(TemporalReader(tables))
    fitted = _fitted(margins)
    store = PredictionStore()
    result = run_calibration_update(
        access,
        fitted,
        update_year=2015,
        scoring_months=("2015-01",),
        store=store,
        include_sensitivity=False,
    )
    primary = result.mappings[("primary_logistic", "resolved_only")]
    assessed = access.later_assessment(
        store,
        candidate=fitted.identity,
        scoring_month="2015-01",
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
        assessment_cutoff="2017-04",
        fit=primary.fit,
    )
    store.record_failure(
        FailureRecord(
            lineage=access.lineage,
            candidate=fitted.identity,
            update_year=2015,
            mapping_variant="intercept_only",
            calibration_scenario="resolved_only",
            stage="diagnostic_mapping",
            reason="synthetic diagnostic failure",
        )
    )
    still = access.later_assessment(
        store,
        candidate=fitted.identity,
        scoring_month="2015-01",
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
        assessment_cutoff="2017-04",
        fit=primary.fit,
    )
    assert still.predictions == assessed.predictions
    assert any(item.mapping_variant == "intercept_only" for item in store.failures())


def test_mismatched_reference_and_malformed_batches_stop_the_path() -> None:
    tables, margins = _tables()
    access = BenchmarkAccess(TemporalReader(tables))
    fitted = _fitted(margins)
    with pytest.raises(CalibrationIntegrityError, match="update year"):
        consume_frozen_base(fitted, update_year=2014, lineage=access.lineage)
    other_lineage = DataLineage(run_id="20261224T190000Z_full", index_version=INDEX)
    mismatched = SyntheticFrozenBase(
        identity=CandidateIdentity(
            family="logistic",
            specification="spline",
            settings=fitted.identity.settings,
            seed=11,
            lineage=other_lineage,
        ),
        fit_ref=UpdateFitRef(
            lineage=other_lineage,
            candidate=CandidateIdentity(
                family="logistic",
                specification="spline",
                settings=fitted.identity.settings,
                seed=11,
                lineage=other_lineage,
            ),
            update_year=2015,
            preprocessing=fitted.fit_ref.preprocessing,
            base=make_artifact_ref("base", "other-base"),
            mapping_variant="raw",
            calibration_scenario="resolved_only",
            mapping=None,
        ),
        margins=margins,
    )
    store = PredictionStore()
    scoring = access.monthly_scoring("2015-01")
    with pytest.raises(CalibrationRequestError, match="fitting batch"):
        run_calibration_update(
            access,
            fitted,
            update_year=2015,
            scoring_months=("2015-01",),
            store=store,
            primary_batch=scoring,  # type: ignore[arg-type]
        )
    with pytest.raises(CalibrationIntegrityError, match="lineage"):
        run_calibration_update(
            access,
            mismatched,
            update_year=2015,
            scoring_months=("2015-01",),
            store=PredictionStore(),
        )
    result = run_calibration_update(
        access,
        fitted,
        update_year=2015,
        scoring_months=("2015-01",),
        store=store,
        include_sensitivity=False,
    )
    primary_fit = result.mappings[("primary_logistic", "resolved_only")].fit
    stale_fit = UpdateFitRef(
        lineage=primary_fit.lineage,
        candidate=primary_fit.candidate,
        update_year=primary_fit.update_year,
        preprocessing=primary_fit.preprocessing,
        base=make_artifact_ref("base", "stale-base"),
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
        mapping=primary_fit.mapping,
    )
    assessed = access.later_assessment(
        store,
        candidate=fitted.identity,
        scoring_month="2015-01",
        mapping_variant="primary_logistic",
        calibration_scenario="resolved_only",
        assessment_cutoff="2017-04",
        fit=primary_fit,
    )
    with pytest.raises(CalibrationIntegrityError):
        pair_staged_with_assessment(store, assessed, fit=stale_fit)
    with pytest.raises(CalibrationRequestError, match="scoring month"):
        run_calibration_update(
            access,
            fitted,
            update_year=2015,
            scoring_months=(),
            store=PredictionStore(),
        )
