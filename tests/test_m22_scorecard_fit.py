"""Synthetic scorecard fit and M2.1 scoring path. Uses the shared logit helper."""

from __future__ import annotations

from copy import deepcopy

import pytest

from credit_risk.analytical_dataset.m13_access import KeyRow, TemporalReader, TemporalTables
from credit_risk.analytical_dataset.m13_contract import FEATURE_TABLE_FIELDS, OUTCOME_TABLE_FIELDS, PREDICTOR_FIELDS
from credit_risk.predictive_benchmark.m21_access import BenchmarkAccess, fitting_target
from credit_risk.predictive_benchmark.m21_estimator import emit_margins
from credit_risk.predictive_benchmark.m22_scorecard import (
    FICO_INDEX,
    PROFILE_CONSERVATIVE,
    ScorecardError,
    ScorecardSettings,
    encode_evidence_matrix,
    fit_scorecard,
    fit_scorecard_from_training,
    fit_scorecard_representation,
)

INDEX = "m0.1-entry-v2"
RUN = "synthetic-m22-scorecard"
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


def _predictor(**overrides: str) -> dict[str, str]:
    row = _feature("X", "2007-01", **overrides)
    return {name: row[name] for name in PREDICTOR_FIELDS}


def _training_profile(index: int) -> tuple[dict[str, str], str]:
    fico_level = index % 8
    fico = str(640 + fico_level * 20)
    ltv = str(70 + (index % 5) * 5)
    dti = "" if index % 11 == 0 else str(index % 40)
    principal = str(120000 + (index % 7) * 10000)
    rate = f"{3.5 + (index % 6) * 0.25:.2f}"
    term = ("120", "180", "240", "300", "360", "200")[index % 6]
    purpose = ("P", "C", "N", "R")[index % 4]
    occupancy = ("P", "I", "S")[index % 3]
    borrower = ("one", "multiple")[index % 2]
    age = str((0, 1, 2, 6, 7, 12, 13)[index % 7])
    # Eight loans per FICO level. Keep both classes inside the low-score pre-bin
    # and let the event rate decline with FICO.
    events_by_level = (5, 4, 3, 3, 2, 2, 2, 2)
    event = (index // 8) < events_by_level[fico_level]
    return (
        {
            "classic_fico": fico,
            "original_ltv": ltv,
            "original_dti": dti,
            "original_principal": principal,
            "contractual_rate": rate,
            "original_term": term,
            "loan_purpose": purpose,
            "occupancy_status": occupancy,
            "borrower_count": borrower,
            "entry_age": age,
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
    candidates.append(_candidate("TR-U", "2008-03"))
    features.append(_feature("TR-U", "2008-03", classic_fico="610"))
    outcomes.append(_outcome("TR-U", "2008-03", "U"))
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


def _settings() -> ScorecardSettings:
    return ScorecardSettings(
        profile=PROFILE_CONSERVATIVE,
        min_share=0.05,
        min_events=2,
        min_negatives=2,
        max_ordinary_bins=5,
        l2=1.0,
    )


def test_full_synthetic_fit_score_and_margin_reconstruction() -> None:
    access = BenchmarkAccess(TemporalReader(_tables()))
    train = access.training(2015)
    assert "TR-U" not in [key.loan_identifier for key in train.keys]
    target = fitting_target(train)
    assert set(target) == {0, 1}
    model = fit_scorecard_from_training(access, 2015, settings=_settings())
    assert model.candidate.family == "scorecard"
    assert model.candidate.specification == "scorecard"
    assert model.coef[FICO_INDEX] >= 0.0
    scored = access.monthly_scoring("2015-01")
    margins = emit_margins(model, scored.keys, scored.predictors, expected_keys=scored.keys)
    assert len(margins) == len(scored.keys) == 3
    assert "SCORE-U" in [key.loan_identifier for key in scored.keys]
    for key, row, margin in zip(scored.keys, scored.predictors, margins, strict=True):
        del key
        reconstructed = model.reconstruct_margin(row)
        assert reconstructed == pytest.approx(margin)
        assert reconstructed == pytest.approx(model.intercept + sum(model.signed_contributions(row)))
    fico = model.representation.field("classic_fico")
    assert fico.fallback_reason is None
    assert len(fico.bins) >= 2
    assert fico.empirical_rates_nonincreasing is True
    assert fico.smoothed_evidence_nonincreasing is True
    signed = [value for _label, value in model.fico_signed_contributions()]
    assert all(left >= right for left, right in zip(signed, signed[1:], strict=False))
    rates = [item.event_rate for item in fico.bins]
    assert rates[0] is not None and rates[-1] is not None
    assert rates[0] > rates[-1]
    frozen = (
        model.representation,
        model.intercept,
        model.coef,
        dict(model.fit_diagnostics),
    )
    again = emit_margins(model, scored.keys, scored.predictors)
    assert again == margins
    assert (
        model.representation,
        model.intercept,
        model.coef,
        dict(model.fit_diagnostics),
    ) == frozen


def test_future_labels_calibration_and_pool_changes_do_not_refit() -> None:
    first = fit_scorecard_from_training(
        BenchmarkAccess(TemporalReader(_tables())),
        2015,
        settings=_settings(),
    )
    mutated = fit_scorecard_from_training(
        BenchmarkAccess(TemporalReader(_tables(mutate_future=True))),
        2015,
        settings=_settings(),
    )
    assert first.representation.field("classic_fico").final_cuts == mutated.representation.field(
        "classic_fico"
    ).final_cuts
    assert first.representation.field("loan_purpose").bins == mutated.representation.field(
        "loan_purpose"
    ).bins
    assert first.intercept == pytest.approx(mutated.intercept)
    assert first.coef == pytest.approx(mutated.coef)

    access = BenchmarkAccess(TemporalReader(_tables()))
    scored = access.monthly_scoring("2015-01")
    baseline = {
        key.loan_identifier: margin
        for key, margin in zip(
            scored.keys,
            emit_margins(first, scored.keys, scored.predictors),
            strict=True,
        )
    }
    reordered_keys = tuple(reversed(scored.keys))
    reordered_predictors = tuple(reversed(scored.predictors))
    reordered = {
        key.loan_identifier: margin
        for key, margin in zip(
            reordered_keys,
            emit_margins(first, reordered_keys, reordered_predictors),
            strict=True,
        )
    }
    assert reordered["SCORE-N"] == pytest.approx(baseline["SCORE-N"])
    extra = BenchmarkAccess(TemporalReader(_tables(extra_score=True))).monthly_scoring("2015-01")
    extra_map = {
        key.loan_identifier: margin
        for key, margin in zip(
            extra.keys,
            emit_margins(first, extra.keys, extra.predictors),
            strict=True,
        )
    }
    assert extra_map["SCORE-ZERO"] == pytest.approx(baseline["SCORE-ZERO"])
    changed_other = deepcopy(list(scored.predictors))
    for row in changed_other:
        if row["classic_fico"] == "630":
            row["classic_fico"] = "800"
    changed_margins = emit_margins(first, scored.keys, tuple(changed_other))
    changed_map = {
        key.loan_identifier: margin
        for key, margin in zip(scored.keys, changed_margins, strict=True)
    }
    assert changed_map["SCORE-N"] == pytest.approx(baseline["SCORE-N"])


def test_repeatability_neutral_fallback_and_failure_propagation() -> None:
    rows = []
    labels = []
    keys = []
    for index in range(24):
        keys.append(KeyRow(f"R{index:03d}", "2007-01"))
        rows.append(_predictor(classic_fico=str(660 + index), original_dti=""))
        labels.append(1 if index < 4 else 0)
    settings = ScorecardSettings(
        min_share=0.05,
        min_events=2,
        min_negatives=2,
        max_ordinary_bins=4,
        l2=1.0,
    )
    from credit_risk.predictive_benchmark.m21_identity import DataLineage

    lineage = DataLineage(run_id=RUN)
    first = fit_scorecard(keys, rows, labels, lineage=lineage, update_year=2015, settings=settings)
    second = fit_scorecard(keys, rows, labels, lineage=lineage, update_year=2015, settings=settings)
    assert first.intercept == second.intercept
    assert first.coef == second.coef
    dti = first.representation.field("original_dti")
    assert dti.fallback_reason == "no_observed_training_values"
    evidence = encode_evidence_matrix(first.representation, rows)
    assert all(len(row) == 10 for row in evidence)
    with pytest.raises(ScorecardError, match="both classes"):
        fit_scorecard(
            keys,
            rows,
            [0] * len(rows),
            lineage=lineage,
            update_year=2015,
            settings=settings,
        )
    with pytest.raises(ScorecardError, match="classic FICO"):
        first.predict_margins(keys[:1], [_predictor(classic_fico="200")])
    with pytest.raises(ScorecardError, match="not aligned"):
        first.predict_margins(keys[:1], rows)


def test_representation_does_not_need_scoring_pool() -> None:
    access = BenchmarkAccess(TemporalReader(_tables()))
    train = access.training(2015)
    representation = fit_scorecard_representation(
        train.keys,
        train.predictors,
        fitting_target(train),
        _settings(),
    )
    assert representation.n_rows == len(train.keys)
    cal = access.primary_calibration(2015)
    # Calibration rows are not part of the fitted representation counts.
    assert representation.n_rows == 64
    assert representation.field("classic_fico").observed_n + representation.field(
        "classic_fico"
    ).n_missing == 64
    del cal
