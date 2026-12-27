"""Delayed replay engine. Reconstructs states from authorized prior windows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from credit_risk.analytical_dataset.m13_access import TemporalReader
from credit_risk.analytical_dataset.m13_calendar import launch_spec, update_year_for_scoring_month
from credit_risk.predictive_benchmark.m21_access import lineage_from_source
from credit_risk.predictive_benchmark.m24_calibration import apply_primary_mapping
from credit_risk.temporal_robustness.m31_access import is_control_month
from credit_risk.temporal_robustness.m31_contract import SAFEGUARD_VERSION
from credit_risk.temporal_robustness.m31_state import (
    BaseProposal,
    FakePipeline,
    MappingProposal,
    failed_mapping_proposal,
    successful_mapping_proposal,
)
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.temporal_robustness.m32_evidence import (
    EvidenceError,
    class_support_evidence,
    freeze_fitting_inputs,
    key_label_pairs,
    recapture_and_match,
    require_pool_identity,
    scoring_pool_identity,
)
from credit_risk.temporal_robustness.m32_fit import (
    IntegrityFitError,
    StatisticalFitError,
    UnclassifiedFitError,
    fit_authorized_base,
    fit_authorized_mapping,
    score_margins,
)
from credit_risk.temporal_robustness.m36_access import DelayAccessError, DelayedAccess
from credit_risk.temporal_robustness.m36_calendar import DelayedSchedule
from credit_risk.temporal_robustness.m36_contract import (
    DELAYED_STRATEGIES,
    MARGIN_ATOL,
    MEMORY_BOUND,
    PRIMARY_ALIASES,
)
from credit_risk.temporal_robustness.m36_state import (
    DelayReplayStop,
    DelayStateError,
    DelayedReplayBook,
    delayed_recipe_key,
    delayed_window_from_pairs,
)


def train_evidence_digest(frozen_train) -> str:
    return digest_payload(
        {
            "keys": [(key.loan_identifier, key.decision_month) for key in frozen_train.keys],
            "labels": list(frozen_train.labels),
        }
    )


class DelayEngineError(Exception):
    """Safe delayed-engine failure. Messages never include row contents."""


class DelayEngineStop(DelayEngineError):
    """Integrity, chronology or unclassified failure. Fail closed."""


@dataclass
class DelayMemoryProbe:
    peak_fitted_objects: int = 0
    peak_scoring_rows: int = 0
    reconstructed_fits: int = 0
    reused_verified_fits: int = 0
    history_records: int = 0

    def note_fitted(self, n_objects: int) -> None:
        self.peak_fitted_objects = max(self.peak_fitted_objects, n_objects)

    def snapshot(self) -> dict[str, Any]:
        return {
            "bound": MEMORY_BOUND,
            "peak_fitted_objects": self.peak_fitted_objects,
            "peak_scoring_rows": self.peak_scoring_rows,
            "reconstructed_fits": self.reconstructed_fits,
            "reused_verified_fits": self.reused_verified_fits,
            "history_records": self.history_records,
        }


@dataclass
class DelayedReplayEngine:
    reader: TemporalReader
    expected_run_id: str
    book: DelayedReplayBook = field(default_factory=DelayedReplayBook)
    memory: DelayMemoryProbe = field(default_factory=DelayMemoryProbe)
    fitted: dict[str, Any] = field(default_factory=dict)
    traces: list[dict[str, Any]] = field(default_factory=list)
    reconstruction_path: str = "reconstruct_from_authorized_windows"

    def __post_init__(self) -> None:
        if not isinstance(self.reader, TemporalReader):
            raise DelayEngineError("engine requires an M1.3 reader")
        if str(self.reader.tables.run_id) != str(self.expected_run_id):
            raise DelayEngineStop("reader run identity does not match the independent pin")
        self.access = DelayedAccess(self.reader)
        self.lineage = lineage_from_source(self.reader)

    def _store_fitted(self, base_ref: str, fitted: Any) -> None:
        self.fitted[base_ref] = fitted
        self.memory.note_fitted(len(self.fitted))

    def release_superseded_fits(self) -> None:
        needed: set[str] = set()
        for state in self.book.units.values():
            if not state.supported:
                continue
            if state.frozen is not None:
                needed.add(state.frozen.base_ref)
            if state.retrained is not None:
                needed.add(state.retrained.base_ref)
        for base_ref in list(self.fitted):
            if base_ref not in needed:
                del self.fitted[base_ref]
        self.memory.note_fitted(len(self.fitted))
        self.memory.history_records = sum(len(state.history) for state in self.book.units.values())

    def launch_unit(self, *, launch: int, recipe: str, base_fitter=None, mapping_fitter=None) -> None:
        self.access.reject_recipe(recipe)
        train, cal = self.access.fitting_pair(launch=launch, scheduled_year=launch)
        frozen_train = freeze_fitting_inputs(train.batch)
        support = class_support_evidence(train.evidence)
        try:
            base = fit_authorized_base(
                alias=recipe,
                lineage=self.lineage,
                update_year=launch,
                frozen=frozen_train,
                support_evidence=support,
                fitter=base_fitter,
            )
        except StatisticalFitError as exc:
            self.book.launch_gap(launch=launch, recipe=recipe, reason=exc.reason)
            self.traces.append(
                {"launch": launch, "recipe": recipe, "update": launch, "event": "unsupported_launch", "reason": exc.reason}
            )
            return
        except (IntegrityFitError, UnclassifiedFitError) as exc:
            raise DelayEngineStop(str(exc)) from exc
        recapture_and_match(self.reader, train.batch, train.evidence)
        cal_margins = score_margins(base.fitted, cal.batch.keys, cal.batch.predictors)
        pairs = key_label_pairs(cal.batch.keys, cal.batch.labels)
        window = delayed_window_from_pairs(train.schedule, pairs)
        try:
            mapping = fit_authorized_mapping(
                base_ref=base.base_ref,
                margins=cal_margins,
                labels=cal.batch.labels,
                window_digest=window.digest,
                role="launch",
                mapper=mapping_fitter,
            )
        except StatisticalFitError as exc:
            self.book.launch_gap(launch=launch, recipe=recipe, reason=exc.reason)
            self.traces.append(
                {"launch": launch, "recipe": recipe, "update": launch, "event": "unsupported_launch", "reason": exc.reason}
            )
            return
        except UnclassifiedFitError as exc:
            raise DelayEngineStop(str(exc)) from exc
        recapture_and_match(self.reader, cal.batch, cal.evidence)
        pipeline = FakePipeline(
            preprocessing_ref=base.preprocessing_ref,
            base_ref=base.base_ref,
            mapping_ref=mapping.mapping_ref,
            intercept=mapping.intercept,
            slope=mapping.slope,
            scheduled_update=launch,
            effective_base_update=launch,
            effective_mapping_update=launch,
            score_seed=base.fit_token,
        )
        self.book.launch_accepted(launch=launch, recipe=recipe, pipeline=pipeline)
        self._store_fitted(base.base_ref, base.fitted)
        self.memory.reconstructed_fits += 1
        self.traces.append(
            {
                "launch": launch,
                "recipe": recipe,
                "update": launch,
                "event": "shared_launch",
                "base_ref": base.base_ref,
                "mapping_ref": mapping.mapping_ref,
                "delayed_cutoff": train.delayed_cutoff,
                "window_year": launch,
            }
        )

    def _reuse_or_reconstruct(
        self,
        *,
        recipe: str,
        schedule: DelayedSchedule,
        frozen_train,
        support,
        verified_prior: Mapping[str, Any] | None,
        base_fitter=None,
    ):
        if verified_prior is not None:
            required = (
                "fitted",
                "base_ref",
                "preprocessing_ref",
                "fit_token",
                "input_digest",
                "cutoff",
                "settings_digest",
                "mapping_ref",
                "window_year",
            )
            if any(name not in verified_prior or verified_prior[name] in {None, ""} for name in required):
                raise DelayEngineStop("verified prior-year state is incomplete")
            if verified_prior.get("prediction_only") or verified_prior.get("hash_only"):
                raise DelayEngineStop("a hash or a prediction cannot substitute for a fitted object")
            if int(verified_prior["window_year"]) != schedule.window_year:
                raise DelayEngineStop("verified prior-year window identity mismatch")
            if str(verified_prior["cutoff"]) != schedule.m13_request_cutoff:
                raise DelayEngineStop("verified prior-year cutoff identity mismatch")
            if str(verified_prior["input_digest"]) != train_evidence_digest(frozen_train):
                raise DelayEngineStop("verified prior-year input identity mismatch")
            self.memory.reused_verified_fits += 1
            return verified_prior
        try:
            fitted = fit_authorized_base(
                alias=recipe,
                lineage=self.lineage,
                update_year=schedule.window_year,
                frozen=frozen_train,
                support_evidence=support,
                fitter=base_fitter,
            )
        except StatisticalFitError:
            raise
        except (IntegrityFitError, UnclassifiedFitError) as exc:
            raise DelayEngineStop(str(exc)) from exc
        self.memory.reconstructed_fits += 1
        return fitted

    def update_unit(
        self,
        *,
        launch: int,
        recipe: str,
        scheduled_year: int,
        verified_prior: Mapping[str, Any] | None = None,
        base_fitter=None,
        mapping_fitter=None,
        c_override: Mapping[str, Any] | None = None,
        r_override: Mapping[str, Any] | None = None,
    ) -> None:
        self.access.reject_recipe(recipe)
        key = delayed_recipe_key(launch, recipe)
        current = self.book.unit(key)
        if not current.supported:
            raise DelayEngineStop("unsupported launch cannot receive a later update")
        train, cal = self.access.fitting_pair(launch=launch, scheduled_year=scheduled_year)
        schedule = train.schedule
        if schedule.scheduled_year != scheduled_year:
            raise DelayEngineStop("delayed schedule year mismatch")
        frozen_train = freeze_fitting_inputs(train.batch)
        c_keys = tuple(c_override["keys"]) if c_override and "keys" in c_override else cal.batch.keys
        c_labels = tuple(c_override["labels"]) if c_override and "labels" in c_override else cal.batch.labels
        r_keys = tuple(r_override["keys"]) if r_override and "keys" in r_override else cal.batch.keys
        r_labels = tuple(r_override["labels"]) if r_override and "labels" in r_override else cal.batch.labels
        expected_pairs = key_label_pairs(cal.batch.keys, cal.batch.labels)
        if key_label_pairs(c_keys, c_labels) != expected_pairs or key_label_pairs(r_keys, r_labels) != expected_pairs:
            raise DelayEngineStop("calibration inputs do not match the authoritative delayed reader")
        if c_override and "pairs" in c_override and tuple(c_override["pairs"]) != expected_pairs:
            raise DelayEngineStop("caller calibration metadata does not match the authoritative delayed reader")
        frozen_base = self.fitted.get(current.frozen.base_ref)
        if frozen_base is None:
            raise DelayEngineStop("frozen base is missing from active fitted state")
        support = class_support_evidence(train.evidence)
        r_base_failed: StatisticalFitError | None = None
        r_fitted = None
        try:
            r_fitted = self._reuse_or_reconstruct(
                recipe=recipe,
                schedule=schedule,
                frozen_train=frozen_train,
                support=support,
                verified_prior=verified_prior,
                base_fitter=base_fitter,
            )
        except StatisticalFitError as exc:
            r_base_failed = exc
        recapture_and_match(self.reader, train.batch, train.evidence)
        try:
            c_margins = score_margins(frozen_base, cal.batch.keys, cal.batch.predictors)
        except Exception as exc:
            raise DelayEngineStop("C calibration scoring failed") from exc
        r_object = None if r_fitted is None else getattr(r_fitted, "fitted", r_fitted.get("fitted") if isinstance(r_fitted, dict) else None)
        r_base_ref = None if r_fitted is None else getattr(r_fitted, "base_ref", r_fitted.get("base_ref") if isinstance(r_fitted, dict) else None)
        r_pre_ref = None if r_fitted is None else getattr(r_fitted, "preprocessing_ref", r_fitted.get("preprocessing_ref") if isinstance(r_fitted, dict) else None)
        r_token = None if r_fitted is None else getattr(r_fitted, "fit_token", r_fitted.get("fit_token") if isinstance(r_fitted, dict) else None)
        r_margins = (
            score_margins(r_object, cal.batch.keys, cal.batch.predictors)
            if r_object is not None
            else c_margins
        )
        recapture_and_match(self.reader, cal.batch, cal.evidence)
        window = delayed_window_from_pairs(schedule, expected_pairs)
        if r_base_failed is not None:
            r_base = BaseProposal(
                success=False,
                reason=r_base_failed.reason,
                preprocessing_ref=None,
                base_ref=None,
                score_seed=None,
                statistical=True,
                support_evidence=r_base_failed.evidence,
            )
            dummy_c = failed_mapping_proposal(
                base_ref=current.frozen.base_ref, window=window, reason="unattempted_due_to_r_base_failure"
            )
            dummy_r = failed_mapping_proposal(
                base_ref=current.retrained.base_ref, window=window, reason=r_base_failed.reason
            )
            try:
                self.book.apply_update(
                    launch=launch,
                    recipe=recipe,
                    schedule=schedule,
                    calibration_pairs=expected_pairs,
                    c_proposal=dummy_c,
                    r_base=r_base,
                    r_proposal=dummy_r,
                )
            except (DelayReplayStop, DelayStateError) as exc:
                raise DelayEngineStop(str(exc)) from exc
            self.traces.append(
                {
                    "launch": launch,
                    "recipe": recipe,
                    "update": scheduled_year,
                    "event": "paired_base_carry_forward",
                    "reason": r_base_failed.reason,
                    "window_year": schedule.window_year,
                    "delayed_cutoff": schedule.T,
                }
            )
            return
        c_success = True
        c_reason = "accepted"
        c_map = None
        try:
            c_map = fit_authorized_mapping(
                base_ref=current.frozen.base_ref,
                margins=c_margins,
                labels=c_labels,
                window_digest=window.digest,
                role="C15",
                mapper=mapping_fitter,
            )
        except StatisticalFitError as exc:
            c_success = False
            c_reason = exc.reason
        except UnclassifiedFitError as exc:
            raise DelayEngineStop(str(exc)) from exc
        r_success = True
        r_reason = "accepted"
        r_map = None
        try:
            r_map = fit_authorized_mapping(
                base_ref=str(r_base_ref),
                margins=r_margins,
                labels=r_labels,
                window_digest=window.digest,
                role="R15",
                mapper=mapping_fitter,
            )
        except StatisticalFitError as exc:
            r_success = False
            r_reason = exc.reason
        except UnclassifiedFitError as exc:
            raise DelayEngineStop(str(exc)) from exc
        c_proposal = (
            successful_mapping_proposal(
                base_ref=current.frozen.base_ref,
                window=window,
                intercept=float(c_map.intercept),
                slope=float(c_map.slope),
                role="engine",
            )
            if c_success
            else MappingProposal(
                success=False,
                reason=c_reason,
                intercept=None,
                slope=None,
                mapping_ref=None,
                base_ref=current.frozen.base_ref,
                window=window,
                statistical=True,
                integrity_ok=True,
            )
        )
        r_proposal = (
            successful_mapping_proposal(
                base_ref=str(r_base_ref),
                window=window,
                intercept=float(r_map.intercept),
                slope=float(r_map.slope),
                role="engine",
            )
            if r_success
            else MappingProposal(
                success=False,
                reason=r_reason,
                intercept=None,
                slope=None,
                mapping_ref=None,
                base_ref=str(r_base_ref),
                window=window,
                statistical=True,
                integrity_ok=True,
            )
        )
        r_base = BaseProposal(
            success=True,
            reason="accepted",
            preprocessing_ref=str(r_pre_ref),
            base_ref=str(r_base_ref),
            score_seed=str(r_token),
        )
        try:
            accepted = self.book.apply_update(
                launch=launch,
                recipe=recipe,
                schedule=schedule,
                calibration_pairs=expected_pairs,
                c_proposal=c_proposal,
                r_base=r_base,
                r_proposal=r_proposal,
            )
        except (DelayReplayStop, DelayStateError) as exc:
            raise DelayEngineStop(str(exc)) from exc
        if accepted.retrained is not None and accepted.retrained.base_ref == r_base_ref:
            self._store_fitted(str(r_base_ref), r_object)
        self.release_superseded_fits()
        self.traces.append(
            {
                "launch": launch,
                "recipe": recipe,
                "update": scheduled_year,
                "event": "accepted_update" if c_success and r_success else "paired_calibration_carry_forward",
                "c_reason": c_reason,
                "r_reason": r_reason,
                "window_year": schedule.window_year,
                "delayed_cutoff": schedule.T,
                "m13_request_cutoff": schedule.m13_request_cutoff,
                "effective_c_mapping": None if accepted.recalibrated is None else accepted.recalibrated.effective_mapping_update,
                "effective_r_base": None if accepted.retrained is None else accepted.retrained.effective_base_update,
                "reconstruction": self.reconstruction_path,
            }
        )

    def score_month(
        self,
        *,
        launch: int,
        recipe: str,
        scoring_month: str,
        pool_identity=None,
    ) -> list[dict[str, Any]]:
        self.access.reject_recipe(recipe)
        batch = self.access.monthly_scoring(launch=launch, scoring_month=scoring_month)
        if pool_identity is not None:
            try:
                require_pool_identity(batch, pool_identity)
            except EvidenceError as exc:
                raise DelayEngineStop(str(exc)) from exc
        self.memory.peak_scoring_rows = max(self.memory.peak_scoring_rows, len(batch.keys))
        key = delayed_recipe_key(launch, recipe)
        update_year = update_year_for_scoring_month(scoring_month)
        state = self.book.unit_at(key, update_year)
        if not state.supported:
            return []
        frozen_fitted = self.fitted.get(state.frozen.base_ref)
        r_fitted = self.fitted.get(state.retrained.base_ref)
        if frozen_fitted is None or r_fitted is None:
            raise DelayEngineStop("scoring requires the accepted fitted pipelines")
        f_margins = score_margins(frozen_fitted, batch.keys, batch.predictors)
        r_margins = (
            f_margins
            if state.retrained.base_ref == state.frozen.base_ref
            else score_margins(r_fitted, batch.keys, batch.predictors)
        )
        rows: list[dict[str, Any]] = []
        for index, key_row in enumerate(batch.keys):
            for strategy in DELAYED_STRATEGIES:
                pipeline = self.book.strategy_pipeline(key, strategy, update_year)
                margin = f_margins[index] if strategy == "C" else r_margins[index]
                mapped = apply_primary_mapping(margin, pipeline.intercept, pipeline.slope)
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
                        "predicted_probability": mapped.predicted_probability,
                        "safeguard_version": SAFEGUARD_VERSION,
                    }
                )
        if is_control_month(launch, scoring_month) or (
            update_year == launch + 1 and not is_control_month(launch, scoring_month)
        ):
            c_rows = [row for row in rows if row["strategy"] == "C"]
            r_rows = [row for row in rows if row["strategy"] == "R"]
            if update_year == launch:
                for c_row, r_row, margin in zip(c_rows, r_rows, f_margins, strict=True):
                    if c_row["raw_margin"] != margin or r_row["raw_margin"] != margin:
                        raise DelayEngineStop("launch-year delayed margins must equal the frozen score")
        return rows

    def current_pool(self, *, launch: int, scoring_month: str):
        batch = self.access.monthly_scoring(launch=launch, scoring_month=scoring_month)
        return scoring_pool_identity(batch)

    def compare_direct_fit(
        self,
        *,
        launch: int,
        recipe: str,
        scheduled_year: int,
        scoring_month: str,
    ) -> dict[str, Any]:
        """Score current features with the accepted delayed state and a direct cutoff-corrected fit."""
        if scheduled_year <= launch:
            raise DelayEngineError("direct comparison is defined for later years")
        train, cal = self.access.fitting_pair(launch=launch, scheduled_year=scheduled_year)
        frozen_train = freeze_fitting_inputs(train.batch)
        support = class_support_evidence(train.evidence)
        direct = fit_authorized_base(
            alias=recipe,
            lineage=self.lineage,
            update_year=train.schedule.window_year,
            frozen=frozen_train,
            support_evidence=support,
        )
        batch = self.access.monthly_scoring(launch=launch, scoring_month=scoring_month)
        key = delayed_recipe_key(launch, recipe)
        state = self.book.unit_at(key, scheduled_year)
        accepted = self.fitted.get(state.retrained.base_ref)
        if accepted is None:
            raise DelayEngineStop("accepted delayed R state is missing")
        accepted_margins = score_margins(accepted, batch.keys, batch.predictors)
        direct_margins = score_margins(direct.fitted, batch.keys, batch.predictors)
        max_abs = 0.0
        for left, right in zip(accepted_margins, direct_margins, strict=True):
            max_abs = max(max_abs, abs(left - right))
        if max_abs > MARGIN_ATOL:
            raise DelayEngineStop("accepted delayed state does not match the direct cutoff-corrected fit")
        return {
            "launch": launch,
            "recipe": recipe,
            "scheduled_year": scheduled_year,
            "scoring_month": scoring_month,
            "window_year": train.schedule.window_year,
            "max_abs_margin": max_abs,
            "n_keys": len(batch.keys),
        }
