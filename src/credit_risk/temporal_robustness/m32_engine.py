"""M3.2 temporal replay engine. Synthetic readers and frozen M2 estimators."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from credit_risk.analytical_dataset.m13_access import (
    PrimaryCalibrationRequest,
    TemporalReader,
    TrainingRequest,
)
from credit_risk.analytical_dataset.m13_calendar import launch_month_mapping, launch_spec, update_year_for_scoring_month
from credit_risk.predictive_benchmark.m21_access import lineage_from_source
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.predictive_benchmark.m24_calibration import apply_primary_mapping
from credit_risk.temporal_robustness.m31_access import M31Access, is_control_month
from credit_risk.temporal_robustness.m31_contract import REPLAY_ALIASES, SAFEGUARD_VERSION, STRATEGIES
from credit_risk.temporal_robustness.m31_identity import ReuseRequest, evaluate_reuse
from credit_risk.temporal_robustness.m31_seal import stage_and_seal
from credit_risk.temporal_robustness.m31_state import (
    BaseProposal,
    FakePipeline,
    MappingProposal,
    ReplayBook,
    ReplayStop,
    StateError,
    calibration_window_from_pairs,
    failed_mapping_proposal,
    recipe_key,
    successful_mapping_proposal,
)
from credit_risk.temporal_robustness.m32_contract import ENGINE_VERSION, MEMORY_BOUND
from credit_risk.temporal_robustness.m32_evidence import (
    EvidenceError,
    FitEvidence,
    PoolIdentity,
    assert_windows_disjoint,
    authorize_calibration_inputs,
    capture_fit_evidence,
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
    mapped_probability,
    score_margins,
)


class EngineError(Exception):
    """Safe engine failure. Messages never include row contents."""


class EngineStop(EngineError):
    """Integrity, chronology or unclassified failure. Fail closed."""


@dataclass
class MemoryProbe:
    active_fit_rows: int = 0
    peak_fit_rows: int = 0
    active_scoring_rows: int = 0
    peak_scoring_rows: int = 0
    retained_loan_rows: int = 0
    active_fitted_objects: int = 0
    peak_fitted_objects: int = 0
    history_records: int = 0

    def hold_fit(self, n_rows: int) -> None:
        self.active_fit_rows += n_rows
        self.peak_fit_rows = max(self.peak_fit_rows, self.active_fit_rows)

    def release_fit(self, n_rows: int) -> None:
        self.active_fit_rows = max(0, self.active_fit_rows - n_rows)

    def hold_score(self, n_rows: int) -> None:
        self.active_scoring_rows = n_rows
        self.peak_scoring_rows = max(self.peak_scoring_rows, n_rows)
        self.retained_loan_rows = n_rows

    def release_score(self) -> None:
        self.active_scoring_rows = 0
        self.retained_loan_rows = 0

    def note_fitted(self, n_objects: int) -> None:
        self.active_fitted_objects = n_objects
        self.peak_fitted_objects = max(self.peak_fitted_objects, n_objects)

    def snapshot(self) -> dict[str, Any]:
        return {
            "bound": MEMORY_BOUND,
            "peak_fit_rows": self.peak_fit_rows,
            "peak_scoring_rows": self.peak_scoring_rows,
            "retained_loan_rows": self.retained_loan_rows,
            "peak_fitted_objects": self.peak_fitted_objects,
            "history_records": self.history_records,
            "active_fit_rows": self.active_fit_rows,
            "active_scoring_rows": self.active_scoring_rows,
        }


@dataclass
class ReplayEngine:
    reader: TemporalReader
    expected_run_id: str
    book: ReplayBook = field(default_factory=ReplayBook)
    memory: MemoryProbe = field(default_factory=MemoryProbe)
    fitted: dict[str, Any] = field(default_factory=dict)
    train_evidence: dict[tuple[str, int], FitEvidence] = field(default_factory=dict)
    cal_evidence: dict[tuple[str, int], FitEvidence] = field(default_factory=dict)
    traces: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.reader, TemporalReader):
            raise EngineError("engine requires an M1.3 reader")
        if str(self.reader.tables.run_id) != str(self.expected_run_id):
            raise EngineStop("reader run identity does not match the independent pin")
        self.access = M31Access(self.reader)
        self.lineage = lineage_from_source(self.reader)

    def _require_fresh_or_reuse(self, reuse: ReuseRequest | None) -> None:
        request = ReuseRequest() if reuse is None else reuse
        try:
            decision = evaluate_reuse(request)
        except Exception as exc:
            raise EngineStop(str(exc)) from exc
        if decision.get("reuse"):
            return
        if request.requested:
            raise EngineStop("requested reuse was not authorized")

    def _training_batch(self, update_year: int):
        batch = self.access.training(TrainingRequest(update_year=update_year))
        evidence = capture_fit_evidence(self.reader, batch)
        recapture_and_match(self.reader, batch, evidence)
        return batch, evidence

    def _calibration_batch(self, update_year: int):
        batch = self.access.primary_calibration(PrimaryCalibrationRequest(update_year=update_year))
        evidence = capture_fit_evidence(self.reader, batch)
        recapture_and_match(self.reader, batch, evidence)
        return batch, evidence

    def _store_fitted(self, base_ref: str, fitted: Any) -> None:
        self.fitted[base_ref] = fitted
        self.memory.note_fitted(len(self.fitted))

    def _drop_inactive_fits(self) -> None:
        """Rescore path: keep every snapshot still needed to score a past month."""
        needed: set[str] = set()
        for years in self.book.snapshots.values():
            for state in years.values():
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

    def release_superseded_fits(self) -> None:
        """Forward path: keep launch models, current retrained states and carry-forward."""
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

    def launch_unit(
        self,
        *,
        launch: int,
        recipe: str,
        reuse: ReuseRequest | None = None,
        base_fitter=None,
        mapping_fitter=None,
    ) -> None:
        self._require_fresh_or_reuse(reuse)
        key = recipe_key(launch, recipe)
        train, train_ev = self._training_batch(launch)
        cal, cal_ev = self._calibration_batch(launch)
        assert_windows_disjoint(train, cal)
        self.train_evidence[(recipe, launch)] = train_ev
        self.cal_evidence[(recipe, launch)] = cal_ev
        frozen_train = freeze_fitting_inputs(train)
        self.memory.hold_fit(train_ev.n_rows + cal_ev.n_rows)
        try:
            support = class_support_evidence(train_ev)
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
                self.book.launch(launch=launch, recipe=recipe, supported=False, gap_reason=exc.reason)
                self.traces.append(
                    {
                        "launch": launch,
                        "recipe": recipe,
                        "update": launch,
                        "event": "unsupported_launch",
                        "reason": exc.reason,
                    }
                )
                return
            except (IntegrityFitError, UnclassifiedFitError) as exc:
                raise EngineStop(str(exc)) from exc
            recapture_and_match(self.reader, train, train_ev)
            cal_margins = score_margins(base.fitted, cal.keys, cal.predictors)
            pairs = authorize_calibration_inputs(
                reader_batch=cal,
                reader_evidence=cal_ev,
                c_keys=cal.keys,
                c_labels=cal.labels,
                r_keys=cal.keys,
                r_labels=cal.labels,
                c_margins=cal_margins,
                r_margins=cal_margins,
            )
            window = calibration_window_from_pairs(launch, pairs)
            try:
                mapping = fit_authorized_mapping(
                    base_ref=base.base_ref,
                    margins=cal_margins,
                    labels=cal.labels,
                    window_digest=window.digest,
                    role="launch",
                    mapper=mapping_fitter,
                )
            except StatisticalFitError as exc:
                self.book.launch(launch=launch, recipe=recipe, supported=False, gap_reason=exc.reason)
                self.traces.append(
                    {
                        "launch": launch,
                        "recipe": recipe,
                        "update": launch,
                        "event": "unsupported_launch",
                        "reason": exc.reason,
                    }
                )
                return
            except UnclassifiedFitError as exc:
                raise EngineStop(str(exc)) from exc
            recapture_and_match(self.reader, cal, cal_ev)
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
            self.traces.append(
                {
                    "launch": launch,
                    "recipe": recipe,
                    "update": launch,
                    "event": "shared_launch",
                    "base_ref": base.base_ref,
                    "mapping_ref": mapping.mapping_ref,
                    "intercept": mapping.intercept,
                    "slope": mapping.slope,
                }
            )
        finally:
            self.memory.release_fit(train_ev.n_rows + cal_ev.n_rows)
            self.memory.history_records = sum(len(state.history) for state in self.book.units.values())

    def _mapping_proposal_from_result(
        self,
        *,
        success: bool,
        reason: str,
        intercept: float | None,
        slope: float | None,
        mapping_ref: str | None,
        base_ref: str,
        window,
        statistical: bool,
        integrity_ok: bool = True,
    ) -> MappingProposal:
        if success:
            return successful_mapping_proposal(
                base_ref=base_ref,
                window=window,
                intercept=float(intercept),
                slope=float(slope),
                role="engine",
            )
        proposal = failed_mapping_proposal(base_ref=base_ref, window=window, reason=reason)
        return MappingProposal(
            success=False,
            reason=reason,
            intercept=None,
            slope=None,
            mapping_ref=None,
            base_ref=base_ref,
            window=window,
            statistical=statistical,
            integrity_ok=integrity_ok,
        )

    def update_unit(
        self,
        *,
        launch: int,
        recipe: str,
        update_year: int,
        reuse: ReuseRequest | None = None,
        base_fitter=None,
        mapping_fitter=None,
        c_override: Mapping[str, Any] | None = None,
        r_override: Mapping[str, Any] | None = None,
    ) -> None:
        self._require_fresh_or_reuse(reuse)
        key = recipe_key(launch, recipe)
        current = self.book.unit(key)
        if not current.supported:
            raise EngineStop("unsupported launch cannot receive a later update")
        train, train_ev = self._training_batch(update_year)
        cal, cal_ev = self._calibration_batch(update_year)
        assert_windows_disjoint(train, cal)
        self.train_evidence[(recipe, update_year)] = train_ev
        self.cal_evidence[(recipe, update_year)] = cal_ev
        frozen_train = freeze_fitting_inputs(train)
        self.memory.hold_fit(train_ev.n_rows + cal_ev.n_rows)
        c_keys = tuple(c_override["keys"]) if c_override and "keys" in c_override else cal.keys
        c_labels = tuple(c_override["labels"]) if c_override and "labels" in c_override else cal.labels
        r_keys = tuple(r_override["keys"]) if r_override and "keys" in r_override else cal.keys
        r_labels = tuple(r_override["labels"]) if r_override and "labels" in r_override else cal.labels
        caller_pairs = None
        if c_override and "pairs" in c_override:
            caller_pairs = tuple(c_override["pairs"])
        try:
            frozen_base = self.fitted.get(current.frozen.base_ref)
            if frozen_base is None:
                raise EngineStop("frozen base is missing from active fitted state")
            try:
                authorize_calibration_inputs(
                    reader_batch=cal,
                    reader_evidence=cal_ev,
                    c_keys=c_keys,
                    c_labels=c_labels,
                    r_keys=r_keys,
                    r_labels=r_labels,
                    caller_pairs=caller_pairs,
                )
            except EvidenceError as exc:
                raise EngineStop(str(exc)) from exc
            support = class_support_evidence(train_ev)
            r_base_failed: StatisticalFitError | None = None
            r_fitted = None
            try:
                r_fitted = fit_authorized_base(
                    alias=recipe,
                    lineage=self.lineage,
                    update_year=update_year,
                    frozen=frozen_train,
                    support_evidence=support,
                    fitter=base_fitter,
                )
            except StatisticalFitError as exc:
                r_base_failed = exc
            except (IntegrityFitError, UnclassifiedFitError) as exc:
                raise EngineStop(str(exc)) from exc
            recapture_and_match(self.reader, train, train_ev)
            try:
                c_margins = score_margins(frozen_base, cal.keys, cal.predictors)
            except Exception as exc:
                raise EngineStop("C calibration scoring failed") from exc
            if r_fitted is not None:
                try:
                    r_margins = score_margins(r_fitted.fitted, cal.keys, cal.predictors)
                except Exception as exc:
                    raise EngineStop("R calibration scoring failed") from exc
            else:
                r_margins = c_margins
            try:
                pairs = authorize_calibration_inputs(
                    reader_batch=cal,
                    reader_evidence=cal_ev,
                    c_keys=c_keys,
                    c_labels=c_labels,
                    r_keys=r_keys,
                    r_labels=r_labels,
                    c_margins=c_margins,
                    r_margins=r_margins,
                    caller_pairs=caller_pairs,
                )
            except EvidenceError as exc:
                raise EngineStop(str(exc)) from exc
            window = calibration_window_from_pairs(update_year, pairs)
            reader_pairs = key_label_pairs(cal.keys, cal.labels)
            if pairs != reader_pairs:
                raise EngineStop("authorized calibration pairs drifted from the reader")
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
                        update_year=update_year,
                        calibration_pairs=pairs,
                        c_proposal=dummy_c,
                        r_base=r_base,
                        r_proposal=dummy_r,
                    )
                except (ReplayStop, StateError) as exc:
                    raise EngineStop(str(exc)) from exc
                self.traces.append(
                    {
                        "launch": launch,
                        "recipe": recipe,
                        "update": update_year,
                        "event": "paired_base_carry_forward",
                        "reason": r_base_failed.reason,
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
                    role="C",
                    mapper=mapping_fitter,
                )
            except StatisticalFitError as exc:
                c_success = False
                c_reason = exc.reason
            except UnclassifiedFitError as exc:
                raise EngineStop(str(exc)) from exc
            r_success = True
            r_reason = "accepted"
            r_map = None
            try:
                r_map = fit_authorized_mapping(
                    base_ref=r_fitted.base_ref,
                    margins=r_margins,
                    labels=r_labels,
                    window_digest=window.digest,
                    role="R",
                    mapper=mapping_fitter,
                )
            except StatisticalFitError as exc:
                r_success = False
                r_reason = exc.reason
            except UnclassifiedFitError as exc:
                raise EngineStop(str(exc)) from exc
            recapture_and_match(self.reader, cal, cal_ev)
            c_proposal = self._mapping_proposal_from_result(
                success=c_success,
                reason=c_reason,
                intercept=None if c_map is None else c_map.intercept,
                slope=None if c_map is None else c_map.slope,
                mapping_ref=None if c_map is None else c_map.mapping_ref,
                base_ref=current.frozen.base_ref,
                window=window,
                statistical=not c_success,
            )
            r_proposal = self._mapping_proposal_from_result(
                success=r_success,
                reason=r_reason,
                intercept=None if r_map is None else r_map.intercept,
                slope=None if r_map is None else r_map.slope,
                mapping_ref=None if r_map is None else r_map.mapping_ref,
                base_ref=r_fitted.base_ref,
                window=window,
                statistical=not r_success,
            )
            r_base = BaseProposal(
                success=True,
                reason="accepted",
                preprocessing_ref=r_fitted.preprocessing_ref,
                base_ref=r_fitted.base_ref,
                score_seed=r_fitted.fit_token,
            )
            try:
                accepted = self.book.apply_update(
                    launch=launch,
                    recipe=recipe,
                    update_year=update_year,
                    calibration_pairs=pairs,
                    c_proposal=c_proposal,
                    r_base=r_base,
                    r_proposal=r_proposal,
                )
            except (ReplayStop, StateError) as exc:
                raise EngineStop(str(exc)) from exc
            if accepted.retrained is not None and accepted.retrained.base_ref == r_fitted.base_ref:
                self._store_fitted(r_fitted.base_ref, r_fitted.fitted)
            self._drop_inactive_fits()
            self.traces.append(
                {
                    "launch": launch,
                    "recipe": recipe,
                    "update": update_year,
                    "event": "accepted_update" if c_success and r_success else "paired_calibration_carry_forward",
                    "c_reason": c_reason,
                    "r_reason": r_reason,
                    "c_base": accepted.recalibrated.base_ref if accepted.recalibrated else None,
                    "r_base": accepted.retrained.base_ref if accepted.retrained else None,
                    "scheduled": update_year,
                    "effective_c_mapping": accepted.recalibrated.effective_mapping_update if accepted.recalibrated else None,
                    "effective_r_base": accepted.retrained.effective_base_update if accepted.retrained else None,
                }
            )
        finally:
            self.memory.release_fit(train_ev.n_rows + cal_ev.n_rows)
            self.memory.history_records = sum(len(state.history) for state in self.book.units.values())

    def score_month(
        self,
        *,
        launch: int,
        recipe: str,
        scoring_month: str,
        pool_identity: PoolIdentity | Mapping[str, Any] | None,
    ) -> list[dict[str, Any]]:
        batch = self.access.monthly_scoring(launch=launch, scoring_month=scoring_month)
        try:
            require_pool_identity(batch, pool_identity)
        except EvidenceError as exc:
            raise EngineStop(str(exc)) from exc
        self.memory.hold_score(len(batch.keys))
        try:
            key = recipe_key(launch, recipe)
            update_year = update_year_for_scoring_month(scoring_month)
            state = self.book.unit_at(key, update_year)
            if not state.supported:
                return []
            rows: list[dict[str, Any]] = []
            frozen_fitted = self.fitted.get(state.frozen.base_ref)
            r_fitted = self.fitted.get(state.retrained.base_ref)
            if frozen_fitted is None or r_fitted is None:
                raise EngineStop("scoring requires the accepted fitted pipelines")
            f_margins = score_margins(frozen_fitted, batch.keys, batch.predictors)
            r_margins = (
                f_margins
                if state.retrained.base_ref == state.frozen.base_ref
                else score_margins(r_fitted, batch.keys, batch.predictors)
            )
            for index, key_row in enumerate(batch.keys):
                for strategy in STRATEGIES:
                    pipeline = self.book.strategy_pipeline(key, strategy, update_year)
                    margin = f_margins[index] if strategy in {"F", "C"} else r_margins[index]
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
            if is_control_month(launch, scoring_month):
                by_strategy = {strategy: [row for row in rows if row["strategy"] == strategy] for strategy in STRATEGIES}
                for f_row, c_row, r_row in zip(by_strategy["F"], by_strategy["C"], by_strategy["R"], strict=True):
                    if not (
                        f_row["raw_margin"] == c_row["raw_margin"] == r_row["raw_margin"]
                        and f_row["predicted_probability"] == c_row["predicted_probability"] == r_row["predicted_probability"]
                        and f_row["base_ref"] == c_row["base_ref"] == r_row["base_ref"]
                    ):
                        raise EngineStop("control-month F/C/R predictions must be identical")
            return rows
        finally:
            self.memory.release_score()

    def current_pool(self, *, launch: int, scoring_month: str) -> PoolIdentity:
        batch = self.access.monthly_scoring(launch=launch, scoring_month=scoring_month)
        return scoring_pool_identity(batch)

    def declare_unsupported_remaining(self) -> None:
        for launch in (2008, 2010, 2013, 2016):
            for recipe in REPLAY_ALIASES:
                key = recipe_key(launch, recipe)
                if key not in self.book.units:
                    self.book.launch(
                        launch=launch,
                        recipe=recipe,
                        supported=False,
                        gap_reason="not_run_in_this_synthetic_scope",
                    )

    def iter_partitions(self, months: Sequence[str] | None = None) -> Iterator[dict[str, Any]]:
        wanted = list(months) if months is not None else []
        if months is None:
            seen: set[str] = set()
            for row in launch_month_mapping():
                month = str(row["scoring_month"])
                if month not in seen:
                    seen.add(month)
                    wanted.append(month)
        for month in wanted:
            rows: list[dict[str, Any]] = []
            launches = sorted(
                {int(item["launch"]) for item in launch_month_mapping() if item["scoring_month"] == month}
            )
            shared = None
            if len(launches) > 1:
                shared = self.access.shared_month_agreement(month)
            for launch in launches:
                pool = self.current_pool(launch=launch, scoring_month=month)
                if shared is not None:
                    reference = shared[0]
                    batch = self.access.monthly_scoring(launch=launch, scoring_month=month)
                    if batch.keys != reference.keys or batch.predictors != reference.predictors:
                        raise EngineStop("shared scoring months must return identical keys and predictors")
                    if batch.exposure != reference.exposure:
                        raise EngineStop("shared scoring months must return identical balances")
                for recipe in REPLAY_ALIASES:
                    key = recipe_key(launch, recipe)
                    if key not in self.book.units:
                        continue
                    update_year = update_year_for_scoring_month(month)
                    state = self.book.unit_at(key, update_year)
                    if not state.supported:
                        continue
                    rows.extend(
                        self.score_month(
                            launch=launch,
                            recipe=recipe,
                            scoring_month=month,
                            pool_identity=pool,
                        )
                    )
            yield {"decision_month": month, "rows": rows}

    def stage(
        self,
        *,
        out_dir: Path,
        config: Mapping[str, Any],
        months: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        return stage_and_seal(
            out_dir=out_dir,
            access=self.access,
            book=self.book,
            partitions=self.iter_partitions(months),
            config=config,
        )


def engine_config(*, run_id: str) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "purpose": "m3.2-synthetic-replay",
        "engine_version": ENGINE_VERSION,
        "reader_authenticated_by": "independent_run_pin_and_m1.3_reader",
    }
