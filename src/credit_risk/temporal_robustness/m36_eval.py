"""Delayed assessment after both seals are verified. One outcome join per unit-month."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from credit_risk.analytical_dataset.m13_access import AssessmentRequest, TemporalAccessError, TemporalReader
from credit_risk.analytical_dataset.m13_calendar import is_mature_at, launch_month_mapping, launch_scoring_months
from credit_risk.temporal_robustness.m31_access import M31Access, is_control_month
from credit_risk.temporal_robustness.m31_contract import ALIAS_FAMILY, OUTER_ASSESSMENT_CUTOFF
from credit_risk.temporal_robustness.m31_seal import AssessmentSpy, VerifiedReplay
from credit_risk.temporal_robustness.m36_calendar import launch_period_months
from credit_risk.temporal_robustness.m36_contract import PRIMARY_ALIASES
from credit_risk.temporal_robustness.m36_metrics import (
    DelayEvaluationError,
    accumulate_month,
    empty_accumulator,
    evaluate_joint_contrasts,
    finalize_accumulator,
    first_post_launch_identity,
)
from credit_risk.temporal_robustness.m36_seal import (
    DelaySealIntegrityError,
    VerifiedDelayedSeal,
    consume_delayed_partition,
    referenced_baseline_rows,
)


def _months_since_launch(launch: int, scoring_month: str) -> int:
    months = launch_scoring_months(launch)
    return months.index(scoring_month) + 1


def _index_strategy(rows: tuple[Mapping[str, Any], ...], *, launch: int, recipe: str, strategy: str) -> dict[tuple[str, str], Mapping[str, Any]]:
    selected = {}
    for row in rows:
        if int(row["launch"]) == launch and row["recipe"] == recipe and row["strategy"] == strategy:
            selected[(row["loan_identifier"], row["decision_month"])] = row
    return selected


def assess_delayed_unit_month(
    *,
    baseline: VerifiedReplay,
    delayed: VerifiedDelayedSeal,
    reader: TemporalReader,
    spy: AssessmentSpy,
    launch: int,
    recipe: str,
    scoring_month: str,
    assessment_cutoff: str = OUTER_ASSESSMENT_CUTOFF,
) -> dict[str, Any]:
    if not isinstance(baseline, VerifiedReplay) or not isinstance(delayed, VerifiedDelayedSeal):
        raise DelaySealIntegrityError("assessment requires both verified seals")
    if recipe not in PRIMARY_ALIASES:
        raise DelayEvaluationError("delayed assessment accepts only the three primary recipes")
    if not is_mature_at(scoring_month, assessment_cutoff):
        raise DelayEvaluationError("requested assessment cohort is immature at the original cutoff")
    if scoring_month[:4] > "2018" or scoring_month > "2018-09":
        raise DelayEvaluationError("assessment month is outside the development scoring boundary")
    baseline_rows = referenced_baseline_rows(baseline, scoring_month)
    delayed_rows = consume_delayed_partition(delayed, scoring_month)
    f_rows = _index_strategy(baseline_rows, launch=launch, recipe=recipe, strategy="F")
    c3_rows = _index_strategy(baseline_rows, launch=launch, recipe=recipe, strategy="C")
    r3_rows = _index_strategy(baseline_rows, launch=launch, recipe=recipe, strategy="R")
    if is_control_month(launch, scoring_month):
        c15_rows = f_rows
        r15_rows = f_rows
    else:
        c15_rows = _index_strategy(delayed_rows, launch=launch, recipe=recipe, strategy="C")
        r15_rows = _index_strategy(delayed_rows, launch=launch, recipe=recipe, strategy="R")
    access = M31Access(reader)
    scoring = access.monthly_scoring(launch=launch, scoring_month=scoring_month)
    expected = {(key.loan_identifier, key.decision_month) for key in scoring.keys}
    for mapping in (f_rows, c3_rows, r3_rows, c15_rows, r15_rows):
        if set(mapping) != expected:
            raise DelayEvaluationError("joint arms do not share exact scoring keys")
    predictions = []
    for key in scoring.keys:
        pair = (key.loan_identifier, key.decision_month)
        predictions.extend(
            [
                {
                    "loan_identifier": key.loan_identifier,
                    "decision_month": key.decision_month,
                    "launch": launch,
                    "scoring_month": scoring_month,
                    "family": ALIAS_FAMILY[recipe],
                    "strategy": "F",
                    "predicted_probability": f_rows[pair]["predicted_probability"],
                },
                {
                    "loan_identifier": key.loan_identifier,
                    "decision_month": key.decision_month,
                    "launch": launch,
                    "scoring_month": scoring_month,
                    "family": ALIAS_FAMILY[recipe],
                    "strategy": "C",
                    "predicted_probability": c15_rows[pair]["predicted_probability"],
                },
                {
                    "loan_identifier": key.loan_identifier,
                    "decision_month": key.decision_month,
                    "launch": launch,
                    "scoring_month": scoring_month,
                    "family": ALIAS_FAMILY[recipe],
                    "strategy": "R",
                    "predicted_probability": r15_rows[pair]["predicted_probability"],
                },
            ]
        )
    request = AssessmentRequest(
        launch=launch,
        scoring_month=scoring_month,
        family=ALIAS_FAMILY[recipe],
        strategies=("F", "C", "R"),
        assessment_cutoff=assessment_cutoff,
        predictions=tuple(predictions),
    )
    try:
        assessed = spy.later_assessment(request)
    except TemporalAccessError as exc:
        raise DelayEvaluationError(str(exc)) from exc
    outcomes = {(row["loan_identifier"], row["decision_month"]): row for row in assessed.outcomes}
    exposure = {
        (key.loan_identifier, key.decision_month): item
        for key, item in zip(assessed.keys, assessed.exposure, strict=True)
    }
    scoring_exposure = {
        (key.loan_identifier, key.decision_month): item
        for key, item in zip(scoring.keys, scoring.exposure, strict=True)
    }
    joint = []
    for key in scoring.keys:
        pair = (key.loan_identifier, key.decision_month)
        outcome = outcomes.get(pair)
        if outcome is None:
            raise DelayEvaluationError("assessment is missing an outcome record")
        if exposure[pair] != scoring_exposure[pair]:
            raise DelayEvaluationError("assessment exposure does not match the scoring pool")
        joint.append(
            {
                "loan_identifier": key.loan_identifier,
                "decision_month": key.decision_month,
                "launch": launch,
                "recipe": recipe,
                "F": f_rows[pair]["predicted_probability"],
                "C3": c3_rows[pair]["predicted_probability"],
                "R3": r3_rows[pair]["predicted_probability"],
                "C15": c15_rows[pair]["predicted_probability"],
                "R15": r15_rows[pair]["predicted_probability"],
                "outcome_state": outcome["outcome_state"],
                "binary_label": outcome["binary_label"],
                "entry_upb": exposure[pair]["entry_upb"],
                "availability_month": outcome["availability_month"],
            }
        )
        if outcome["outcome_state"] == "U" and outcome["binary_label"] is not None:
            raise DelayEvaluationError("unresolved outcome must keep a null label")
    return {
        "launch": launch,
        "recipe": recipe,
        "scoring_month": scoring_month,
        "control": is_control_month(launch, scoring_month),
        "months_since_launch": _months_since_launch(launch, scoring_month),
        "calendar_year": int(scoring_month[:4]),
        "n_keys": len(joint),
        "rows": joint,
    }


def evaluate_verified_delay(
    *,
    baseline: VerifiedReplay,
    delayed: VerifiedDelayedSeal,
    reader: TemporalReader,
    spy: AssessmentSpy | None = None,
) -> dict[str, Any]:
    if not isinstance(baseline, VerifiedReplay) or not isinstance(delayed, VerifiedDelayedSeal):
        raise DelaySealIntegrityError("evaluation requires both verified seals")
    assessment = spy if spy is not None else AssessmentSpy(reader)
    units: dict[tuple[int, str], dict[str, Any]] = {}
    assessment_calls_before = assessment.calls
    for month_row in launch_month_mapping():
        launch = int(month_row["launch"])
        month = str(month_row["scoring_month"])
        for recipe in PRIMARY_ALIASES:
            assessed = assess_delayed_unit_month(
                baseline=baseline,
                delayed=delayed,
                reader=reader,
                spy=assessment,
                launch=launch,
                recipe=recipe,
                scoring_month=month,
            )
            slot = units.setdefault(
                (launch, recipe),
                {
                    "launch": launch,
                    "recipe": recipe,
                    "maintenance": empty_accumulator(),
                    "first_post": empty_accumulator(),
                    "later": empty_accumulator(),
                    "control_equal": True,
                    "first_post_identity": True,
                    "support": {"n_eligible": 0, "n_events": 0, "n_negatives": 0, "n_unresolved": 0},
                },
            )
            periods = launch_period_months(launch)
            if assessed["control"]:
                for row in assessed["rows"]:
                    if row["F"] != row["C3"] or row["F"] != row["R3"] or row["F"] != row["C15"] or row["F"] != row["R15"]:
                        slot["control_equal"] = False
                        raise DelayEvaluationError("control-year F/C/R and delayed references must be identical")
                continue
            month_summary = evaluate_joint_contrasts(assessed["rows"])
            accumulate_month(slot["maintenance"], assessed["rows"], month)
            if month in periods["months_13_24"]:
                first_post_launch_identity(assessed["rows"])
                accumulate_month(slot["first_post"], assessed["rows"], month)
            if month in periods["months_25_onward"]:
                accumulate_month(slot["later"], assessed["rows"], month)
            for row in assessed["rows"]:
                slot["support"]["n_eligible"] += 1
                if row["outcome_state"] == "E":
                    slot["support"]["n_events"] += 1
                elif row["outcome_state"] == "N":
                    slot["support"]["n_negatives"] += 1
                elif row["outcome_state"] == "U":
                    slot["support"]["n_unresolved"] += 1
            del assessed
            del month_summary
    summaries = []
    for launch, recipe in ((launch, recipe) for launch in (2008, 2010, 2013, 2016) for recipe in PRIMARY_ALIASES):
        slot = units[(launch, recipe)]
        maintenance = finalize_accumulator(slot["maintenance"])
        first_post = finalize_accumulator(slot["first_post"])
        later = finalize_accumulator(slot["later"])
        summaries.append(
            {
                "launch": launch,
                "recipe": recipe,
                "support": slot["support"],
                "control_equal": slot["control_equal"],
                "maintenance": maintenance,
                "months_13_24": first_post,
                "months_25_onward": later,
            }
        )
    return {
        "assessment_calls": assessment.calls - assessment_calls_before,
        "units": summaries,
        "rescored": False,
        "refitted": False,
        "n_units": len(summaries),
    }
