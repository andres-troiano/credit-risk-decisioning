"""M3.3 delayed evaluation of a verified M3 replay seal.

Assessment stays closed until the seal is verified. Evaluation consumes the
same verified bytes and never rescores fitted models.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from credit_risk.analytical_dataset.m13_access import TemporalReader
from credit_risk.analytical_dataset.m13_calendar import (
    is_mature_at,
    launch_month_mapping,
    launch_scoring_months,
    update_year_for_scoring_month,
)
from credit_risk.temporal_robustness.m31_access import M31Access, is_control_month
from credit_risk.temporal_robustness.m31_contract import (
    ALIAS_FAMILY,
    ALIAS_SPECIFICATION,
    OUTER_ASSESSMENT_CUTOFF,
    PRIMARY_ALIASES,
    REPLAY_ALIASES,
    SENSITIVITY_ALIASES,
)
from credit_risk.temporal_robustness.m31_seal import (
    AssessmentSpy,
    SealIntegrityError,
    VerifiedReplay,
    assess_verified_unit,
    consume_verified_partition,
    verify_and_release,
)
from credit_risk.temporal_robustness.m33_contract import (
    ALIAS_ROLES,
    CONTROL_MONTHS,
    EVALUATION_VERSION,
    MAINTENANCE_EXCLUSION_NOTE,
    MEMORY_BOUND,
    N_DISTINCT_MONTHS,
    N_LAUNCH_MONTHS,
    N_POST_CONTROL_DISTINCT_MONTHS,
    N_POST_CONTROL_SLOTS,
    NO_EQUIVALENCE_NOTE,
    NO_POOLING_NOTE,
    ORDERED_PAIRS,
    PAIR_LABELS,
    REPORTING_CONTRACT_VERSION,
    ROLLING_BLOCK_LENGTHS,
)
from credit_risk.temporal_robustness.m33_diagnostics import (
    annual_sparse_calibration,
    decision_time_summary,
    freeze_reference_bins,
    ranking_agreement,
    retrospective_month,
    rolling_blocks,
)
from credit_risk.temporal_robustness.m33_metrics import (
    EvaluationError,
    accurate_sum,
    classify_interval,
    evaluate_pairs,
    pair_strategy_rows,
    support_counts,
)


def calendar_support() -> dict[str, Any]:
    mapping = launch_month_mapping()
    months = []
    seen: set[str] = set()
    for row in mapping:
        month = str(row["scoring_month"])
        if month not in seen:
            seen.add(month)
            months.append(month)
    post = [
        row
        for row in mapping
        if not is_control_month(int(row["launch"]), str(row["scoring_month"]))
    ]
    post_months = []
    post_seen: set[str] = set()
    for row in post:
        month = str(row["scoring_month"])
        if month not in post_seen:
            post_seen.add(month)
            post_months.append(month)
    if len(mapping) != N_LAUNCH_MONTHS or len(months) != N_DISTINCT_MONTHS:
        raise EvaluationError("canonical launch-month support does not match the frozen calendar")
    if len(post) != N_POST_CONTROL_SLOTS or len(post_months) != N_POST_CONTROL_DISTINCT_MONTHS:
        raise EvaluationError("canonical post-control support does not match the frozen calendar")
    return {
        "n_launch_months": len(mapping),
        "n_distinct_months": len(months),
        "n_post_control_slots": len(post),
        "n_post_control_distinct_months": len(post_months),
        "launch_months": tuple((int(row["launch"]), str(row["scoring_month"])) for row in mapping),
        "note": "synthetic calendar membership only; loan counts come from the fixture",
    }


def _dti_missing(predictors: Mapping[str, Any]) -> bool:
    return str(predictors.get("original_dti") or "").strip() == ""


def _join_month_unit(
    *,
    sealed_rows: Sequence[Mapping[str, Any]],
    assessed: Any,
    scoring_predictors: Sequence[Mapping[str, str]],
    scoring_keys: Sequence[Any],
    launch: int,
    recipe: str,
) -> list[dict[str, Any]]:
    specification = ALIAS_SPECIFICATION[recipe]
    family = ALIAS_FAMILY[recipe]
    selected = [
        row
        for row in sealed_rows
        if int(row["launch"]) == launch and row["recipe"] == recipe
    ]
    if not selected:
        return []
    outcomes = {
        (row["loan_identifier"], row["decision_month"]): row for row in assessed.outcomes
    }
    exposure = {
        (key.loan_identifier, key.decision_month): item
        for key, item in zip(assessed.keys, assessed.exposure, strict=True)
    }
    predictors = {
        (key.loan_identifier, key.decision_month): item
        for key, item in zip(scoring_keys, scoring_predictors, strict=True)
    }
    expected_keys = {(key.loan_identifier, key.decision_month) for key in scoring_keys}
    observed_keys = {(row["loan_identifier"], row["decision_month"]) for row in selected}
    if observed_keys != expected_keys:
        raise EvaluationError("sealed coverage does not match the scoring pool")
    joined = []
    for row in selected:
        key = (row["loan_identifier"], row["decision_month"])
        outcome = outcomes.get(key)
        expo = exposure.get(key)
        pred = predictors.get(key)
        if outcome is None or expo is None or pred is None:
            raise EvaluationError("assessment join is missing a sealed key")
        if row["family"] != family or row["specification"] != specification:
            raise EvaluationError("sealed row identity does not match the requested unit")
        joined.append(
            {
                "loan_identifier": row["loan_identifier"],
                "decision_month": row["decision_month"],
                "launch": launch,
                "specification": specification,
                "recipe": recipe,
                "strategy": row["strategy"],
                "predicted_probability": row["predicted_probability"],
                "raw_margin": row["raw_margin"],
                "outcome_state": outcome["outcome_state"],
                "binary_label": outcome["binary_label"],
                "entry_upb": expo["entry_upb"],
                "age_at_most_six": expo["age_at_most_six"],
                "dti_missing": _dti_missing(pred),
                "mature": True,
                "effective_base_update": row["effective_base_update"],
                "effective_mapping_update": row["effective_mapping_update"],
                "preprocessing_ref": row["preprocessing_ref"],
                "base_ref": row["base_ref"],
                "mapping_ref": row["mapping_ref"],
                "predictors": dict(pred),
            }
        )
    return joined


def evaluate_verified_replay(
    verified: VerifiedReplay,
    *,
    reader: TemporalReader,
    spy: AssessmentSpy | None = None,
    assessment_cutoff: str = OUTER_ASSESSMENT_CUTOFF,
) -> dict[str, Any]:
    if not isinstance(verified, VerifiedReplay):
        raise SealIntegrityError("evaluation requires a verified seal")
    access = M31Access(reader)
    assessment = spy if spy is not None else AssessmentSpy(reader)
    support = calendar_support()
    months = []
    seen: set[str] = set()
    for row in launch_month_mapping():
        month = str(row["scoring_month"])
        if month not in seen:
            seen.add(month)
            months.append(month)

    units: dict[tuple[int, str], dict[str, Any]] = {}
    retained_month_rows = 0
    peak_month_rows = 0
    consumed_months = 0

    for month in months:
        sealed_rows = consume_verified_partition(verified, month)
        consumed_months += 1
        peak_month_rows = max(peak_month_rows, len(sealed_rows))
        retained_month_rows = len(sealed_rows)
        launches = sorted({int(item["launch"]) for item in launch_month_mapping() if item["scoring_month"] == month})
        for launch in launches:
            scoring = access.monthly_scoring(launch=launch, scoring_month=month)
            for recipe in REPLAY_ALIASES:
                unit_rows = [
                    row
                    for row in sealed_rows
                    if int(row["launch"]) == launch and row["recipe"] == recipe
                ]
                key = (launch, recipe)
                slot = units.setdefault(
                    key,
                    {
                        "launch": launch,
                        "recipe": recipe,
                        "specification": ALIAS_SPECIFICATION[recipe],
                        "family": ALIAS_FAMILY[recipe],
                        "role": ALIAS_ROLES[recipe],
                        "supported": bool(unit_rows),
                        "gap_reason": None if unit_rows else "unsupported_or_absent_in_month",
                        "control_months": [],
                        "maintenance_months": [],
                        "decision_reference": None,
                        "decision_time": [],
                        "control_equal": True,
                    },
                )
                if not unit_rows:
                    continue
                slot["supported"] = True
                slot["gap_reason"] = None
                if not is_mature_at(month, assessment_cutoff):
                    raise EvaluationError("evaluation month is immature at the cutoff")
                assessed = assess_verified_unit(
                    verified,
                    assessment,
                    launch=launch,
                    scoring_month=month,
                    family=ALIAS_FAMILY[recipe],
                    specification=ALIAS_SPECIFICATION[recipe],
                    recipe=recipe,
                    assessment_cutoff=assessment_cutoff,
                )
                joined = _join_month_unit(
                    sealed_rows=sealed_rows,
                    assessed=assessed,
                    scoring_predictors=scoring.predictors,
                    scoring_keys=scoring.keys,
                    launch=launch,
                    recipe=recipe,
                )
                paired = pair_strategy_rows(joined)
                month_payload = {
                    "decision_month": month,
                    "update_year": update_year_for_scoring_month(month),
                    "months_since_launch": _months_since_launch(launch, month),
                    "control": is_control_month(launch, month),
                    "n_loans": len(paired),
                    "contrasts": evaluate_pairs(paired),
                    "strategies": {},
                }
                by_strategy = {strategy: [row for row in joined if row["strategy"] == strategy] for strategy in ("F", "C", "R")}
                if month_payload["control"]:
                    f_probs = [row["predicted_probability"] for row in by_strategy["F"]]
                    c_probs = [row["predicted_probability"] for row in by_strategy["C"]]
                    r_probs = [row["predicted_probability"] for row in by_strategy["R"]]
                    if not (f_probs == c_probs == r_probs):
                        raise EvaluationError("control months require exact F/C/R equality")
                    slot["control_equal"] = slot["control_equal"] and True
                decision_rows = [
                    {
                        "predictors": row["predictors"],
                        "frozen_score": row["raw_margin"],
                    }
                    for row in by_strategy["F"]
                ]
                if month == f"{launch:04d}-01":
                    slot["decision_reference"] = freeze_reference_bins(
                        decision_rows,
                        launch=launch,
                        specification=ALIAS_SPECIFICATION[recipe],
                        recipe=recipe,
                    )
                if slot["decision_reference"] is not None:
                    slot["decision_time"].append(
                        {
                            "decision_month": month,
                            "summary": decision_time_summary(decision_rows, slot["decision_reference"]),
                        }
                    )
                for strategy, rows in by_strategy.items():
                    labels = []
                    for item in rows:
                        labels.append(0 if item["binary_label"] is None else int(item["binary_label"]))
                    retro = retrospective_month(
                        probabilities=[float(item["predicted_probability"]) for item in rows],
                        margins=[float(item["raw_margin"]) for item in rows],
                        labels=labels,
                        states=[str(item["outcome_state"]) for item in rows],
                    )
                    retro["decision_month"] = month
                    month_payload["strategies"][strategy] = retro
                resolved_labels = [
                    int(item["binary_label"])
                    for item in by_strategy["F"]
                    if item["outcome_state"] in {"E", "N"}
                ]
                if resolved_labels:
                    month_payload["fc_ranking"] = ranking_agreement(
                        [float(item["raw_margin"]) for item in by_strategy["F"] if item["outcome_state"] in {"E", "N"}],
                        [float(item["raw_margin"]) for item in by_strategy["C"] if item["outcome_state"] in {"E", "N"}],
                        [float(item["predicted_probability"]) for item in by_strategy["F"] if item["outcome_state"] in {"E", "N"}],
                        [float(item["predicted_probability"]) for item in by_strategy["C"] if item["outcome_state"] in {"E", "N"}],
                        resolved_labels,
                    )
                month_payload["age_partition"] = month_payload["contrasts"]["C_minus_R"]["age_partition"]
                month_payload["dti_partition"] = month_payload["contrasts"]["C_minus_R"]["dti_partition"]
                if month_payload["control"]:
                    slot["control_months"].append(month_payload)
                else:
                    slot["maintenance_months"].append(month_payload)
        retained_month_rows = 0
        del sealed_rows

    reports = []
    for launch, recipe in ((launch, recipe) for launch in (2008, 2010, 2013, 2016) for recipe in REPLAY_ALIASES):
        slot = units.get((launch, recipe))
        if slot is None:
            reports.append(
                {
                    "launch": launch,
                    "recipe": recipe,
                    "specification": ALIAS_SPECIFICATION[recipe],
                    "role": ALIAS_ROLES[recipe],
                    "supported": False,
                    "gap_reason": "unit_absent",
                }
            )
            continue
        reports.append(_finalize_unit(slot))

    return {
        "evaluation_version": EVALUATION_VERSION,
        "reporting_contract_version": REPORTING_CONTRACT_VERSION,
        "calendar": support,
        "primary_recipes": PRIMARY_ALIASES,
        "sensitivity_recipes": SENSITIVITY_ALIASES,
        "maintenance_exclusion": MAINTENANCE_EXCLUSION_NOTE,
        "pooling": NO_POOLING_NOTE,
        "equivalence": NO_EQUIVALENCE_NOTE,
        "memory_bound": MEMORY_BOUND,
        "assessment_calls": assessment.calls,
        "consumed_months": consumed_months,
        "peak_month_rows": peak_month_rows,
        "retained_month_rows": retained_month_rows,
        "units": reports,
        "rescored": False,
    }


def evaluate_after_verification(
    *,
    out_dir: Path,
    reader: TemporalReader,
    expected_config_digest: str,
    expected_seal_digest: str,
    spy: AssessmentSpy | None = None,
) -> dict[str, Any]:
    access = M31Access(reader)
    assessment = spy if spy is not None else AssessmentSpy(reader)
    verified = verify_and_release(
        out_dir=out_dir,
        access=access,
        expected_config_digest=expected_config_digest,
        expected_seal_digest=expected_seal_digest,
    )
    return evaluate_verified_replay(verified, reader=reader, spy=assessment)


def _months_since_launch(launch: int, month: str) -> int:
    start = launch * 12 + 1
    current = int(month[:4]) * 12 + int(month[5:7])
    return current - start


def _pool_maintenance(months: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    loans_note = "monthly maintenance payloads already contain paired loan metrics"
    resolved_means = {label: [] for label in ("C_minus_R", "F_minus_C", "F_minus_R")}
    lowers = {label: [] for label in resolved_means}
    uppers = {label: [] for label in resolved_means}
    resolved_months = {label: [] for label in resolved_means}
    endpoint_months = {label: [] for label in resolved_means}
    for month in months:
        for label in resolved_means:
            contrast = month["contrasts"][label]
            if contrast["resolved_mean"]["available"]:
                resolved_means[label].append(float(contrast["resolved_mean"]["value"]))
                resolved_months[label].append(month["decision_month"])
            if contrast["lower"] is not None:
                lowers[label].append(float(contrast["lower"]))
                uppers[label].append(float(contrast["upper"]))
                endpoint_months[label].append(month["decision_month"])
    summary = {"note": loans_note, "pairs": {}}
    for label in resolved_means:
        summary["pairs"][label] = {
            "equal_month_resolved_mean": None
            if not resolved_means[label]
            else accurate_sum(resolved_means[label]) / len(resolved_means[label]),
            "equal_month_lower": None
            if not lowers[label]
            else accurate_sum(lowers[label]) / len(lowers[label]),
            "equal_month_upper": None
            if not uppers[label]
            else accurate_sum(uppers[label]) / len(uppers[label]),
            "resolved_months": tuple(resolved_months[label]),
            "endpoint_months": tuple(endpoint_months[label]),
            "n_resolved_months": len(resolved_months[label]),
            "n_endpoint_months": len(endpoint_months[label]),
        }
    return summary


def _pool_support(months: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    if not months:
        return None
    n_events = sum(int(month["contrasts"]["C_minus_R"]["n_events"]) for month in months)
    n_negatives = sum(int(month["contrasts"]["C_minus_R"]["n_negatives"]) for month in months)
    n_unresolved = sum(int(month["contrasts"]["C_minus_R"]["n_unresolved"]) for month in months)
    return {
        "n_events": n_events,
        "n_negatives": n_negatives,
        "n_unresolved": n_unresolved,
        "n_resolved": n_events + n_negatives,
        "n_eligible": n_events + n_negatives + n_unresolved,
        "n_months": len(months),
    }


def _pool_loan_weighted(months: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    if not months:
        return None
    payload = {}
    for pair in ORDERED_PAIRS:
        label = PAIR_LABELS[pair]
        resolved_sum = accurate_sum(float(month["contrasts"][label]["resolved_sum"]) for month in months)
        n_resolved = sum(int(month["contrasts"][label]["n_resolved"]) for month in months)
        n_eligible = sum(int(month["contrasts"][label]["n_eligible"]) for month in months)
        lower_num = accurate_sum(
            float(month["contrasts"][label]["lower"]) * int(month["contrasts"][label]["n_eligible"])
            for month in months
            if month["contrasts"][label]["lower"] is not None
        )
        upper_num = accurate_sum(
            float(month["contrasts"][label]["upper"]) * int(month["contrasts"][label]["n_eligible"])
            for month in months
            if month["contrasts"][label]["upper"] is not None
        )
        lower = None if n_eligible == 0 else lower_num / n_eligible
        upper = None if n_eligible == 0 else upper_num / n_eligible
        payload[label] = {
            "resolved_sum": resolved_sum,
            "resolved_mean": None if n_resolved == 0 else resolved_sum / n_resolved,
            "n_resolved": n_resolved,
            "n_eligible": n_eligible,
            "lower": lower,
            "upper": upper,
            "width": None if lower is None or upper is None else upper - lower,
            "interval_class": classify_interval(lower, upper),
        }
    return payload


def _finalize_unit(slot: Mapping[str, Any]) -> dict[str, Any]:
    maintenance = list(slot["maintenance_months"])
    control = list(slot["control_months"])
    monthly_for_blocks = []
    for month in maintenance:
        contrast = month["contrasts"]["C_minus_R"]
        monthly_for_blocks.append(
            {
                "decision_month": month["decision_month"],
                "resolved_mean": contrast["resolved_mean"]["value"]
                if contrast["resolved_mean"]["available"]
                else None,
            }
        )
    blocks = {
        str(length): rolling_blocks(monthly_for_blocks, length=length, value_key="resolved_mean")
        for length in ROLLING_BLOCK_LENGTHS
    }
    annual = {}
    for strategy in ("F", "C", "R"):
        annual[strategy] = annual_sparse_calibration(
            [
                {**month["strategies"][strategy], "decision_month": month["decision_month"]}
                for month in list(control) + maintenance
            ]
        )
    expected_control = launch_scoring_months(int(slot["launch"]))[:CONTROL_MONTHS]
    return {
        "launch": slot["launch"],
        "recipe": slot["recipe"],
        "specification": slot["specification"],
        "family": slot["family"],
        "role": slot["role"],
        "supported": slot["supported"],
        "gap_reason": slot["gap_reason"],
        "control_equal": slot["control_equal"],
        "n_control_months": len(control),
        "n_maintenance_months": len(maintenance),
        "expected_control_months": expected_control,
        "control": [
            {
                "decision_month": month["decision_month"],
                "contrasts": {
                    label: {
                        "resolved_mean": month["contrasts"][label]["resolved_mean"],
                        "interval_class": month["contrasts"][label]["interval_class"],
                    }
                    for label in month["contrasts"]
                },
                "fc_ranking": month.get("fc_ranking"),
                "diagnostics": _month_diagnostics(month),
            }
            for month in control
        ],
        "maintenance_equal_month": _pool_maintenance(maintenance),
        "maintenance_loan_weighted": _pool_loan_weighted(maintenance),
        "maintenance_support": _pool_support(maintenance),
        "maintenance_age_partition": _pool_partition(maintenance, "age_partition"),
        "maintenance_dti_partition": _pool_partition(maintenance, "dti_partition"),
        "maintenance_months": [
            {
                "decision_month": month["decision_month"],
                "months_since_launch": month["months_since_launch"],
                "n_loans": month["n_loans"],
                "C_minus_R": {
                    "resolved_mean": month["contrasts"]["C_minus_R"]["resolved_mean"],
                    "lower": month["contrasts"]["C_minus_R"]["lower"],
                    "upper": month["contrasts"]["C_minus_R"]["upper"],
                    "width": month["contrasts"]["C_minus_R"]["width"],
                    "interval_class": month["contrasts"]["C_minus_R"]["interval_class"],
                    "n_resolved": month["contrasts"]["C_minus_R"]["n_resolved"],
                    "n_eligible": month["contrasts"]["C_minus_R"]["n_eligible"],
                    "n_unresolved": month["contrasts"]["C_minus_R"]["n_unresolved"],
                    "undefined_reason": month["contrasts"]["C_minus_R"]["undefined_reason"],
                },
                "F_minus_C": {
                    "resolved_mean": month["contrasts"]["F_minus_C"]["resolved_mean"],
                    "interval_class": month["contrasts"]["F_minus_C"]["interval_class"],
                },
                "F_minus_R": {
                    "resolved_mean": month["contrasts"]["F_minus_R"]["resolved_mean"],
                    "interval_class": month["contrasts"]["F_minus_R"]["interval_class"],
                },
                "age_partition": month["contrasts"]["C_minus_R"]["age_partition"],
                "dti_partition": month["contrasts"]["C_minus_R"]["dti_partition"],
                "age_le_6_sensitivity": month["contrasts"]["C_minus_R"]["age_le_6_sensitivity"],
                "fc_ranking": month.get("fc_ranking"),
                "diagnostics": _month_diagnostics(month),
            }
            for month in maintenance
        ],
        "rolling_blocks": blocks,
        "annual_calibration_support": annual,
        "decision_reference": slot["decision_reference"],
        "decision_time": slot["decision_time"],
        "n_decision_time_months": len(slot["decision_time"]),
        "first_maintenance_month": None if not maintenance else maintenance[0]["decision_month"],
        "calendar_years": _calendar_year_summary(list(control) + maintenance),
        "model_age": _model_age_summary(list(control) + maintenance),
        "undefined_diagnostics": _undefined_diagnostics(list(control) + maintenance),
    }


def _month_diagnostics(month: Mapping[str, Any]) -> dict[str, Any]:
    payload = {}
    for strategy, retro in (month.get("strategies") or {}).items():
        payload[strategy] = {
            "auc": retro.get("auc"),
            "single_class": retro.get("single_class"),
            "log_loss": retro.get("log_loss"),
            "calibration_in_the_large": retro.get("calibration_in_the_large"),
            "calibration_intercept_slope": retro.get("calibration_intercept_slope"),
            "n_resolved": retro.get("n_resolved"),
            "n_unresolved": retro.get("n_unresolved"),
        }
    return payload


def _pool_partition(months: Sequence[Mapping[str, Any]], field: str) -> dict[str, Any] | None:
    if not months:
        return None
    kind = "age" if field == "age_partition" else "dti"
    names = ("age_le_6", "age_gt_6") if kind == "age" else ("dti_observed", "dti_missing")
    resolved_sums = {name: 0.0 for name in names}
    lower_nums = {name: 0.0 for name in names}
    upper_nums = {name: 0.0 for name in names}
    n_resolved = 0
    n_eligible = 0
    for month in months:
        contrast = month["contrasts"]["C_minus_R"]
        n_resolved += int(contrast["n_resolved"])
        n_eligible += int(contrast["n_eligible"])
        partition = contrast[field]
        month_resolved = int(contrast["n_resolved"])
        month_eligible = int(contrast["n_eligible"])
        for name in names:
            group = partition["groups"][name]
            share = group["contribution_resolved_mean"]
            if share is not None and month_resolved:
                resolved_sums[name] += float(share) * month_resolved
            if group["contribution_lower"] is not None and month_eligible:
                lower_nums[name] += float(group["contribution_lower"]) * month_eligible
            if group["contribution_upper"] is not None and month_eligible:
                upper_nums[name] += float(group["contribution_upper"]) * month_eligible
    groups = {}
    for name in names:
        groups[name] = {
            "contribution_resolved_mean": None if n_resolved == 0 else resolved_sums[name] / n_resolved,
            "contribution_lower": None if n_eligible == 0 else lower_nums[name] / n_eligible,
            "contribution_upper": None if n_eligible == 0 else upper_nums[name] / n_eligible,
        }
    whole = _pool_loan_weighted(months)
    reconciled = True
    if whole is not None and n_resolved:
        contrib = accurate_sum(resolved_sums[name] for name in names) / n_resolved
        if abs(contrib - float(whole["C_minus_R"]["resolved_mean"])) > 1e-12:
            reconciled = False
    return {"kind": kind, "groups": groups, "reconciled": reconciled, "n_resolved": n_resolved, "n_eligible": n_eligible}


def _calendar_year_summary(months: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for month in months:
        grouped.setdefault(str(month["decision_month"])[:4], []).append(month)
    payload = {}
    for year, rows in grouped.items():
        payload[year] = {
            "n_months": len(rows),
            "control_months": sum(1 for row in rows if row["control"]),
            "maintenance_months": sum(1 for row in rows if not row["control"]),
            "C_minus_R_equal_month": _pool_maintenance([row for row in rows if not row["control"]])["pairs"]["C_minus_R"]
            if any(not row["control"] for row in rows)
            else None,
        }
    return payload


def _model_age_summary(months: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "decision_month": month["decision_month"],
            "months_since_launch": month["months_since_launch"],
            "control": month["control"],
            "C_minus_R": None
            if month["control"]
            else month["contrasts"]["C_minus_R"]["resolved_mean"],
        }
        for month in months
    ]


def _undefined_diagnostics(months: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for month in months:
        ranking = month.get("fc_ranking") or {}
        auc = (ranking.get("auc_f") or ranking.get("F") or {})
        for strategy, retro in (month.get("strategies") or {}).items():
            auc_row = retro.get("auc") or {}
            if isinstance(auc_row, dict) and auc_row.get("available") is False:
                rows.append(
                    {
                        "decision_month": month["decision_month"],
                        "strategy": strategy,
                        "metric": "auc",
                        "reason": auc_row.get("reason"),
                    }
                )
            for metric in ("calibration_in_the_large", "calibration_intercept_slope"):
                item = retro.get(metric) or {}
                if isinstance(item, dict) and item.get("available") is False:
                    rows.append(
                        {
                            "decision_month": month["decision_month"],
                            "strategy": strategy,
                            "metric": metric,
                            "reason": item.get("reason"),
                        }
                    )
        contrast = month["contrasts"]["C_minus_R"]["resolved_mean"]
        if isinstance(contrast, dict) and contrast.get("available") is False:
            rows.append(
                {
                    "decision_month": month["decision_month"],
                    "strategy": None,
                    "metric": "C_minus_R",
                    "reason": contrast.get("reason"),
                }
            )
        del auc
    return rows
