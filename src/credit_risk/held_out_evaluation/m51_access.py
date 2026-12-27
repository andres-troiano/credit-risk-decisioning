"""In-memory synthetic reader. Invoked only through M51Dispatch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from credit_risk.held_out_evaluation.m51_calendar import update_schedule
from credit_risk.held_out_evaluation.m51_contract import (
    FORBIDDEN_SCORING_FIELDS,
    PREDICTOR_FIELDS,
    AccessError,
    canonical_loan_key,
    parse_upb,
    reject_future_fields,
)
from credit_risk.held_out_evaluation.m51_guard import GuardRequest
from credit_risk.held_out_evaluation.m51_labels import classify_invented_history, eligible_entry


@dataclass
class SyntheticTables:
    candidates: dict[str, dict[str, Any]]
    features: dict[str, dict[str, Any]]
    followup: dict[str, list[dict[str, str]]]
    observed_cutoff: str
    assessment_cutoff: str


class FakeReader:
    is_live = False

    def __init__(self, tables: SyntheticTables, *, preload_labels: bool = False) -> None:
        self.tables = tables
        self.preload_labels = preload_labels
        self.label_loads = 0
        self.calls = 0
        self.preloaded = False
        self.calls_by_purpose: dict[str, int] = {}
        self.label_loads_by_purpose: dict[str, int] = {}
        self._label_purpose: str | None = None

    def attempt_preload(self) -> None:
        """Hostile eager load. The dispatch path must never call this."""
        for key, candidate in self.tables.candidates.items():
            classify_invented_history(
                loan_identifier=key,
                decision_month=str(candidate["decision_month"]),
                followup_rows=self.tables.followup.get(key, []),
                observed_cutoff=self.tables.observed_cutoff,
                assessment_cutoff=self.tables.assessment_cutoff,
            )
            self.label_loads += 1
        self.preloaded = True

    def handle(self, request: GuardRequest) -> dict[str, Any]:
        self.calls += 1
        self.calls_by_purpose[request.purpose] = self.calls_by_purpose.get(request.purpose, 0) + 1
        self._label_purpose = request.purpose
        if request.purpose == "structural_validation":
            return self._structural(request)
        if request.purpose == "training":
            return self._fitting(request, training=True)
        if request.purpose == "calibration":
            return self._fitting(request, training=False)
        if request.purpose == "scoring":
            return self._scoring(request)
        if request.purpose == "seal_verification":
            return {"purpose": "seal_verification", "labels": None}
        if request.purpose == "assessment":
            return self._assessment(request)
        raise AccessError("purpose is not declared")

    def _eligible_rows(self, month: str | None = None) -> list[dict[str, Any]]:
        rows = []
        for key, candidate in self.tables.candidates.items():
            if month is not None and str(candidate["decision_month"]) != month:
                continue
            eligible_entry(
                loan_identifier=key,
                decision_month=str(candidate["decision_month"]),
                entry_upb=candidate["entry_upb"],
                status=str(candidate.get("status", "00")),
                active=bool(candidate.get("active", True)),
                modified_current=bool(candidate.get("modified_current", False)),
                modified_prior=bool(candidate.get("modified_prior", False)),
                consistent_key_month=bool(candidate.get("consistent_key_month", True)),
            )
            rows.append(candidate)
        rows.sort(key=lambda row: str(row["loan_identifier"]))
        return rows

    def _predictors(self, key: str) -> dict[str, str]:
        feature = self.tables.features[key]
        reject_future_fields(feature)
        missing = [name for name in PREDICTOR_FIELDS if name not in feature]
        if missing:
            raise AccessError("feature row is missing a required predictor")
        leaked = [name for name in feature if name in FORBIDDEN_SCORING_FIELDS]
        if leaked:
            raise AccessError("predictor row contains a forbidden field")
        return {name: "" if feature[name] is None else str(feature[name]) for name in PREDICTOR_FIELDS}

    def _label(self, key: str, month: str) -> dict[str, Any]:
        self.label_loads += 1
        purpose = "training" if self._label_purpose is None else self._label_purpose
        self.label_loads_by_purpose[purpose] = self.label_loads_by_purpose.get(purpose, 0) + 1
        return classify_invented_history(
            loan_identifier=key,
            decision_month=month,
            followup_rows=self.tables.followup.get(key, []),
            observed_cutoff=self.tables.observed_cutoff,
            assessment_cutoff=self.tables.assessment_cutoff,
        )

    def _structural(self, request: GuardRequest) -> dict[str, Any]:
        rows = self._eligible_rows()
        keys = tuple(canonical_loan_key(row["loan_identifier"]) for row in rows)
        if request.keys and tuple(sorted(keys)) != tuple(sorted(request.keys)):
            raise AccessError("structural keys do not match the authorized index")
        return {
            "purpose": "structural_validation",
            "keys": keys,
            "n": len(keys),
            "labels_included": False,
        }

    def _fitting(self, request: GuardRequest, *, training: bool) -> dict[str, Any]:
        if request.update_year is None:
            raise AccessError("fitting request is missing an update year")
        schedule = update_schedule(request.update_year)
        months = set(schedule.train_months if training else schedule.cal_months)
        keys: list[str] = []
        predictors: list[dict[str, str]] = []
        labels: list[int] = []
        exposure: list[dict[str, str]] = []
        for row in self._eligible_rows():
            month = str(row["decision_month"])
            if month not in months:
                continue
            key = canonical_loan_key(row["loan_identifier"])
            classified = self._label(key, month)
            if not classified["mature"]:
                raise AccessError("fitting window returned an immature cohort")
            if classified["outcome_state"] == "U":
                continue
            if classified["binary_label"] not in {0, 1}:
                raise AccessError("resolved fitting label is missing")
            keys.append(key)
            predictors.append(self._predictors(key))
            labels.append(int(classified["binary_label"]))
            exposure.append({"entry_upb": format(parse_upb(row["entry_upb"]), "f")})
        if request.keys:
            allowed = set(request.keys)
            if not set(keys) <= allowed:
                raise AccessError("fitting keys exceed the authorized index")
        return {
            "purpose": "training" if training else "calibration",
            "update_year": request.update_year,
            "window_start": schedule.train_start if training else schedule.cal_start,
            "window_end": schedule.train_end if training else schedule.cal_end,
            "keys": tuple(keys),
            "predictors": tuple(predictors),
            "labels": tuple(labels),
            "exposure": tuple(exposure),
            "arms": ("C", "R") if not training else (),
        }

    def _scoring(self, request: GuardRequest) -> dict[str, Any]:
        if request.month is None:
            raise AccessError("scoring request is missing a month")
        rows = self._eligible_rows(request.month)
        keys = []
        predictors = []
        exposure = []
        for row in rows:
            reject_future_fields(row)
            key = canonical_loan_key(row["loan_identifier"])
            keys.append(key)
            predictors.append(self._predictors(key))
            exposure.append(
                {
                    "entry_upb": format(parse_upb(row["entry_upb"]), "f"),
                    "entry_age": str(self.tables.features[key].get("entry_age", "")),
                }
            )
        if request.keys and tuple(sorted(keys)) != tuple(sorted(request.keys)):
            raise AccessError("scoring keys do not match the authorized index")
        return {
            "purpose": "scoring",
            "month": request.month,
            "recipe": request.recipe,
            "keys": tuple(keys),
            "predictors": tuple(predictors),
            "exposure": tuple(exposure),
            "labels_included": False,
        }

    def _assessment(self, request: GuardRequest) -> dict[str, Any]:
        if request.month is None:
            raise AccessError("assessment request is missing a month")
        rows = self._eligible_rows(request.month)
        outcomes = []
        for row in rows:
            key = canonical_loan_key(row["loan_identifier"])
            classified = self._label(key, request.month)
            if not classified["mature"]:
                raise AccessError("assessment requested an immature cohort")
            outcomes.append(
                {
                    "outcome_state": classified["outcome_state"],
                    "binary_label": classified["binary_label"],
                    "unresolved_collision": classified["unresolved_collision"],
                    "mature": True,
                }
            )
        keys = tuple(canonical_loan_key(row["loan_identifier"]) for row in rows)
        if request.keys and tuple(sorted(keys)) != tuple(sorted(request.keys)):
            raise AccessError("assessment keys do not match the authorized index")
        return {
            "purpose": "assessment",
            "month": request.month,
            "recipe": request.recipe,
            "keys": keys,
            "outcomes": tuple(outcomes),
            "arms": request.arms,
        }


def index_from_tables(tables: SyntheticTables) -> dict[str, tuple[str, ...]]:
    grouped: dict[str, list[str]] = {}
    for key, candidate in tables.candidates.items():
        month = str(candidate["decision_month"])
        grouped.setdefault(month, []).append(canonical_loan_key(key))
    return {month: tuple(sorted(keys)) for month, keys in grouped.items()}
