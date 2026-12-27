"""Delayed-versus-baseline identity checks. Scoring keys and sealed predictions only."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from credit_risk.analytical_dataset.m13_calendar import launch_month_mapping, update_year_for_scoring_month
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.temporal_robustness.m31_access import M31Access, is_control_month
from credit_risk.temporal_robustness.m31_seal import VerifiedReplay, canonical_prediction_row, consume_verified_partition
from credit_risk.temporal_robustness.m36_calendar import launch_period_months
from credit_risk.temporal_robustness.m36_contract import MARGIN_ATOL, PRIMARY_ALIASES
from credit_risk.temporal_robustness.m36_seal import DelaySealIntegrityError, referenced_baseline_rows
from credit_risk.temporal_robustness.m36_state import DelayedReplayBook, delayed_recipe_key


class DelayIdentityError(Exception):
    """Safe delayed-identity failure. Messages never include row contents."""


def _index_rows(
    rows: Sequence[Mapping[str, Any]], *, launch: int, recipe: str, strategy: str
) -> dict[tuple[str, str], Mapping[str, Any]]:
    selected = {}
    for row in rows:
        if int(row["launch"]) == launch and row["recipe"] == recipe and row["strategy"] == strategy:
            selected[(str(row["loan_identifier"]), str(row["decision_month"]))] = row
    return selected


def _max_abs(left: Sequence[float], right: Sequence[float]) -> float:
    peak = 0.0
    for first, second in zip(left, right, strict=True):
        peak = max(peak, abs(float(first) - float(second)))
    return peak


def read_baseline_unit_record(baseline: VerifiedReplay, month: str) -> dict[str, Any]:
    match = next((item for item in baseline.record_pins if item.path == f"units/{month}.json"), None)
    if match is None:
        raise DelayIdentityError("verified baseline inventory is missing the requested unit record")
    path = Path(baseline.out_dir) / match.path
    data = path.read_bytes()
    from hashlib import sha256

    if sha256(data).hexdigest() != match.sha256:
        raise DelayIdentityError("verified baseline unit-record bytes changed")
    payload = json.loads(data)
    if not isinstance(payload, dict):
        raise DelayIdentityError("baseline unit record must be a JSON object")
    return payload


def reconcile_launch_state(
    *,
    book: DelayedReplayBook,
    baseline: VerifiedReplay,
    launch: int,
    recipe: str,
    scheduled_year: int,
) -> dict[str, Any]:
    month = f"{scheduled_year:04d}-01"
    record = read_baseline_unit_record(baseline, month)
    units = {(int(item["launch"]), str(item["recipe"])): item for item in record.get("units") or []}
    baseline_unit = units.get((launch, recipe))
    if baseline_unit is None:
        raise DelayIdentityError("baseline unit record is missing the corresponding launch state")
    delayed = book.unit_at(delayed_recipe_key(launch, recipe), scheduled_year)
    if not delayed.supported:
        return {
            "launch": launch,
            "recipe": recipe,
            "scheduled_year": scheduled_year,
            "supported": False,
            "gap_reason": delayed.gap_reason,
        }
    if scheduled_year == launch:
        primary = (baseline_unit.get("strategies") or {}).get("F") or {}
        observed = delayed.frozen
        compared_year = launch
    else:
        compared_year = scheduled_year - 1
        prior_month = f"{compared_year:04d}-01"
        prior = read_baseline_unit_record(baseline, prior_month)
        prior_units = {(int(item["launch"]), str(item["recipe"])): item for item in prior.get("units") or []}
        primary_unit = prior_units.get((launch, recipe))
        if primary_unit is None:
            raise DelayIdentityError("baseline unit record is missing the earlier primary state")
        primary = (primary_unit.get("strategies") or {}).get("R") or {}
        observed = delayed.retrained
    if observed is None:
        raise DelayIdentityError("delayed state is missing a fitted pipeline")
    base_match = str(observed.base_ref) == str(primary.get("base_ref") or "")
    preprocessing_match = str(observed.preprocessing_ref) == str(primary.get("preprocessing_ref") or "")
    mapping_ref_match = str(observed.mapping_ref) == str(primary.get("mapping_ref") or "")
    if not base_match or not preprocessing_match:
        raise DelayIdentityError("reconstructed delayed state does not match the earlier primary content identity")
    return {
        "launch": launch,
        "recipe": recipe,
        "scheduled_year": scheduled_year,
        "compared_primary_year": compared_year,
        "base_ref_match": base_match,
        "preprocessing_ref_match": preprocessing_match,
        "mapping_ref_match": mapping_ref_match,
        "mapping_ref_difference": None
        if mapping_ref_match
        else "mapping_ref encodes role and delayed window digest; intercept and slope are not stored on the baseline seal",
        "supported": True,
    }


def reconcile_scored_month(
    *,
    baseline: VerifiedReplay,
    access: M31Access,
    month: str,
    delayed_rows: Sequence[Mapping[str, Any]],
    book: DelayedReplayBook,
) -> dict[str, Any]:
    baseline_rows = referenced_baseline_rows(baseline, month)
    delayed_rows = [canonical_prediction_row(row) for row in delayed_rows]
    scoring_keys = {}
    exposures = {}
    predictor_counts = {}
    for launch in sorted({int(item["launch"]) for item in launch_month_mapping() if item["scoring_month"] == month}):
        batch = access.monthly_scoring(launch=launch, scoring_month=month)
        scoring_keys[launch] = {(key.loan_identifier, key.decision_month) for key in batch.keys}
        exposures[launch] = [item.get("entry_upb") for item in batch.exposure]
        predictor_counts[launch] = len(batch.predictors)
        if len(batch.keys) != len(batch.predictors) or len(batch.keys) != len(batch.exposure):
            raise DelayIdentityError("scoring keys, predictors and exposure are not aligned")
    identity = {
        "decision_month": month,
        "c_margin_checks": 0,
        "first_year_checks": 0,
        "shared_r_checks": 0,
        "max_c_margin_abs": 0.0,
        "max_first_year_probability_abs": 0.0,
        "max_shared_r_margin_abs": 0.0,
        "max_shared_r_probability_abs": 0.0,
    }
    delayed_index: dict[tuple[int, str, str], dict[tuple[str, str], Mapping[str, Any]]] = {}
    for launch in scoring_keys:
        if is_control_month(launch, month):
            continue
        periods = launch_period_months(launch)
        for recipe in PRIMARY_ALIASES:
            f_rows = _index_rows(baseline_rows, launch=launch, recipe=recipe, strategy="F")
            c_rows = _index_rows(delayed_rows, launch=launch, recipe=recipe, strategy="C")
            r_rows = _index_rows(delayed_rows, launch=launch, recipe=recipe, strategy="R")
            if set(f_rows) != scoring_keys[launch] or set(c_rows) != scoring_keys[launch] or set(r_rows) != scoring_keys[launch]:
                raise DelayIdentityError("delayed and baseline scoring keys do not match")
            delayed_index[(launch, recipe, "C")] = c_rows
            delayed_index[(launch, recipe, "R")] = r_rows
            for key in scoring_keys[launch]:
                c_margin = float(c_rows[key]["raw_margin"])
                f_margin = float(f_rows[key]["raw_margin"])
                identity["c_margin_checks"] += 1
                identity["max_c_margin_abs"] = max(identity["max_c_margin_abs"], abs(c_margin - f_margin))
                if c_margin != f_margin:
                    raise DelayIdentityError("delayed C margin does not match baseline F on a maintenance loan")
                if month in periods["months_13_24"]:
                    identity["first_year_checks"] += 1
                    for strategy_rows in (c_rows, r_rows):
                        prob_diff = abs(float(strategy_rows[key]["predicted_probability"]) - float(f_rows[key]["predicted_probability"]))
                        identity["max_first_year_probability_abs"] = max(
                            identity["max_first_year_probability_abs"], prob_diff
                        )
                        if float(strategy_rows[key]["raw_margin"]) != f_margin:
                            raise DelayIdentityError("first post-launch delayed margins must equal baseline F")
                        if float(strategy_rows[key]["predicted_probability"]) != float(f_rows[key]["predicted_probability"]):
                            raise DelayIdentityError("first post-launch delayed probabilities must equal baseline F")
    maintenance_launches = sorted(launch for launch in scoring_keys if not is_control_month(launch, month))
    year = update_year_for_scoring_month(month)
    for left_index, older in enumerate(maintenance_launches):
        for newer in maintenance_launches[left_index + 1 :]:
            for recipe in PRIMARY_ALIASES:
                older_state = book.unit_at(delayed_recipe_key(older, recipe), year)
                newer_state = book.unit_at(delayed_recipe_key(newer, recipe), year)
                if not older_state.supported or not newer_state.supported:
                    continue
                older_accepted = older_state.history[-1].accepted if older_state.history else False
                newer_accepted = newer_state.history[-1].accepted if newer_state.history else False
                if not (older_accepted and newer_accepted):
                    continue
                if older_state.retrained is None or newer_state.retrained is None:
                    continue
                if older_state.retrained.base_ref != newer_state.retrained.base_ref:
                    continue
                older_r = delayed_index[(older, recipe, "R")]
                newer_r = delayed_index[(newer, recipe, "R")]
                shared = set(older_r) & set(newer_r)
                if shared != scoring_keys[older] or shared != scoring_keys[newer]:
                    raise DelayIdentityError("overlapping maintenance launches do not share scoring keys")
                for key in shared:
                    identity["shared_r_checks"] += 1
                    margin_diff = abs(float(older_r[key]["raw_margin"]) - float(newer_r[key]["raw_margin"]))
                    prob_diff = abs(
                        float(older_r[key]["predicted_probability"]) - float(newer_r[key]["predicted_probability"])
                    )
                    identity["max_shared_r_margin_abs"] = max(identity["max_shared_r_margin_abs"], margin_diff)
                    identity["max_shared_r_probability_abs"] = max(identity["max_shared_r_probability_abs"], prob_diff)
                    if float(older_r[key]["raw_margin"]) != float(newer_r[key]["raw_margin"]):
                        raise DelayIdentityError("shared delayed R margins do not agree")
                    if float(older_r[key]["predicted_probability"]) != float(newer_r[key]["predicted_probability"]):
                        raise DelayIdentityError("shared delayed R probabilities do not agree")
    identity["memberships"] = {
        str(launch): len(scoring_keys[launch])
        for launch in maintenance_launches
    }
    if identity["max_c_margin_abs"] > MARGIN_ATOL:
        raise DelayIdentityError("delayed C margin reconstruction exceeded the identity tolerance")
    identity["predictor_counts"] = predictor_counts
    identity["exposure_digest"] = digest_payload({str(launch): values for launch, values in exposures.items()})
    return identity


def count_verified_baseline_rows(baseline: VerifiedReplay) -> int:
    total = 0
    months = []
    seen: set[str] = set()
    for row in launch_month_mapping():
        month = str(row["scoring_month"])
        if month not in seen:
            seen.add(month)
            months.append(month)
    for month in months:
        try:
            rows = consume_verified_partition(baseline, month)
        except Exception as exc:
            raise DelaySealIntegrityError(str(exc)) from exc
        total += len(rows)
        if any(str(item.get("decision_month") or "") >= "2018-10" for item in rows):
            raise DelayIdentityError("baseline partition contains a reserved decision month")
        if any("outcome_state" in item or "binary_label" in item for item in rows):
            raise DelayIdentityError("baseline partition contains outcome fields")
    return total
