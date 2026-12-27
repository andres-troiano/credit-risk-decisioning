"""M3.1 atomic F/C/R state transitions with deterministic fake fitted states."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from credit_risk.analytical_dataset.m13_calendar import authorized_update_schedule, launch_spec
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.predictive_benchmark.m24_calibration import apply_primary_mapping
from credit_risk.temporal_robustness.m31_contract import (
    ALIAS_FAMILY,
    ALIAS_SPECIFICATION,
    REPLAY_ALIASES,
    SAFEGUARD_VERSION,
    STATISTICAL_CALIBRATION_FAILURES,
    STRATEGIES,
)
from credit_risk.temporal_robustness.m31_identity import IdentityError, validate_mapping_parameters


class StateError(Exception):
    """Safe state-transition failure. Messages never include row contents."""


class ReplayStop(StateError):
    """Integrity, chronology, unclassified or pending-policy stop."""


@dataclass(frozen=True)
class StateKey:
    launch: int
    family: str
    specification: str
    recipe: str

    def __post_init__(self) -> None:
        if self.recipe not in REPLAY_ALIASES:
            raise StateError("recipe is not declared for the M3 replay")
        if self.family != ALIAS_FAMILY[self.recipe]:
            raise StateError("family does not match the recipe")
        if self.specification != ALIAS_SPECIFICATION[self.recipe]:
            raise StateError("specification does not match the recipe")

    def as_tuple(self) -> tuple[Any, ...]:
        return (self.launch, self.family, self.specification, self.recipe)


@dataclass(frozen=True)
class FakePipeline:
    preprocessing_ref: str
    base_ref: str
    mapping_ref: str
    intercept: float
    slope: float
    scheduled_update: int
    effective_base_update: int
    effective_mapping_update: int
    score_seed: str

    def __post_init__(self) -> None:
        try:
            validate_mapping_parameters(intercept=self.intercept, slope=self.slope)
        except IdentityError as exc:
            raise StateError(str(exc)) from exc
        if self.mapping_ref == "" or self.base_ref == "" or self.preprocessing_ref == "":
            raise StateError("pipeline references are required")


@dataclass(frozen=True)
class AttemptRecord:
    key: StateKey
    scheduled_update: int
    strategy: str
    accepted: bool
    reason: str
    support: str
    affected_period: str
    provenance: str
    preprocessing_ref: str | None
    base_ref: str | None
    mapping_ref: str | None


@dataclass(frozen=True)
class UnitState:
    key: StateKey
    supported: bool
    gap_reason: str | None
    frozen: FakePipeline | None
    recalibrated: FakePipeline | None
    retrained: FakePipeline | None
    history: tuple[AttemptRecord, ...]


@dataclass(frozen=True)
class CalibrationWindow:
    update_year: int
    cutoff: str
    start: str
    end: str
    key_label_pairs: tuple[tuple[str, str, int], ...]

    @property
    def digest(self) -> str:
        return digest_payload(
            {
                "update_year": self.update_year,
                "cutoff": self.cutoff,
                "start": self.start,
                "end": self.end,
                "pairs": [list(item) for item in self.key_label_pairs],
            }
        )


@dataclass(frozen=True)
class MappingProposal:
    success: bool
    reason: str
    intercept: float | None
    slope: float | None
    mapping_ref: str | None
    base_ref: str
    window: CalibrationWindow
    statistical: bool = True
    integrity_ok: bool = True


STATISTICAL_BASE_FIT_FAILURES: tuple[str, ...] = (
    "one_class",
    "insufficient_statistical_support",
)


@dataclass(frozen=True)
class BaseProposal:
    success: bool
    reason: str
    preprocessing_ref: str | None
    base_ref: str | None
    score_seed: str | None
    integrity_ok: bool = True
    unclassified: bool = False
    statistical: bool = False
    support_evidence: tuple[tuple[str, str], ...] = ()


def recipe_key(launch: int, recipe: str) -> StateKey:
    return StateKey(
        launch=launch,
        family=ALIAS_FAMILY[recipe],
        specification=ALIAS_SPECIFICATION[recipe],
        recipe=recipe,
    )


def fake_pipeline(
    *,
    key: StateKey,
    scheduled_update: int,
    effective_base_update: int,
    effective_mapping_update: int,
    intercept: float,
    slope: float,
    role: str,
) -> FakePipeline:
    preprocessing_ref = digest_payload(
        {"kind": "preprocessing", "key": key.as_tuple(), "update": effective_base_update, "role": role}
    )
    base_ref = digest_payload(
        {"kind": "base", "key": key.as_tuple(), "update": effective_base_update, "role": role}
    )
    mapping_ref = digest_payload(
        {
            "kind": "mapping",
            "key": key.as_tuple(),
            "base": base_ref,
            "update": effective_mapping_update,
            "role": role,
            "intercept": intercept,
            "slope": slope,
        }
    )
    return FakePipeline(
        preprocessing_ref=preprocessing_ref,
        base_ref=base_ref,
        mapping_ref=mapping_ref,
        intercept=intercept,
        slope=slope,
        scheduled_update=scheduled_update,
        effective_base_update=effective_base_update,
        effective_mapping_update=effective_mapping_update,
        score_seed=digest_payload({"seed": key.as_tuple(), "base": base_ref, "role": role}),
    )


def fake_raw_margin(pipeline: FakePipeline, predictors: Mapping[str, str]) -> float:
    token = digest_payload({"seed": pipeline.score_seed, "predictors": dict(predictors)})
    unit = int(token[:12], 16) / float(16**12)
    margin = (unit - 0.5) * 6.0
    if not math.isfinite(margin):
        raise StateError("fake margin is not finite")
    return margin


def fake_probability(pipeline: FakePipeline, raw_margin: float) -> float:
    mapped = apply_primary_mapping(raw_margin, pipeline.intercept, pipeline.slope)
    return mapped.predicted_probability


def _window_for(update_year: int, pairs: Sequence[tuple[str, str, int]]) -> CalibrationWindow:
    schedule = authorized_update_schedule(update_year)
    return CalibrationWindow(
        update_year=update_year,
        cutoff=schedule.T,
        start=schedule.cal_start,
        end=schedule.cal_end,
        key_label_pairs=tuple(pairs),
    )


class ReplayBook:
    """In-memory launch book. State is never shared across launches or recipes."""

    def __init__(self) -> None:
        self.units: dict[StateKey, UnitState] = {}
        self.snapshots: dict[StateKey, dict[int, UnitState]] = {}

    def unit(self, key: StateKey) -> UnitState:
        state = self.units.get(key)
        if state is None:
            raise StateError("replay unit has not been launched")
        return state

    def unit_at(self, key: StateKey, update_year: int) -> UnitState:
        years = self.snapshots.get(key) or {}
        state = years.get(update_year)
        if state is None:
            raise StateError("replay unit has no snapshot for the requested update")
        return state

    def _store(self, state: UnitState, update_year: int) -> None:
        self.units[state.key] = state
        self.snapshots.setdefault(state.key, {})[update_year] = state

    def launch(
        self,
        *,
        launch: int,
        recipe: str,
        supported: bool = True,
        gap_reason: str | None = None,
        intercept: float = 0.0,
        slope: float = 1.0,
    ) -> UnitState:
        key = recipe_key(launch, recipe)
        if key in self.units:
            raise ReplayStop("launch state already exists")
        if not supported:
            record = AttemptRecord(
                key=key,
                scheduled_update=launch,
                strategy="launch",
                accepted=False,
                reason=gap_reason or "unsupported_launch",
                support="none",
                affected_period=str(launch),
                provenance="launch_gap",
                preprocessing_ref=None,
                base_ref=None,
                mapping_ref=None,
            )
            state = UnitState(
                key=key,
                supported=False,
                gap_reason=record.reason,
                frozen=None,
                recalibrated=None,
                retrained=None,
                history=(record,),
            )
            self._store(state, launch)
            for year in launch_spec(launch).updates:
                if year != launch:
                    self._store(state, year)
            return state
        pipeline = fake_pipeline(
            key=key,
            scheduled_update=launch,
            effective_base_update=launch,
            effective_mapping_update=launch,
            intercept=intercept,
            slope=slope,
            role="launch",
        )
        record = AttemptRecord(
            key=key,
            scheduled_update=launch,
            strategy="launch",
            accepted=True,
            reason="shared_launch_pipeline",
            support="both_classes",
            affected_period=str(launch),
            provenance="synthetic_launch",
            preprocessing_ref=pipeline.preprocessing_ref,
            base_ref=pipeline.base_ref,
            mapping_ref=pipeline.mapping_ref,
        )
        state = UnitState(
            key=key,
            supported=True,
            gap_reason=None,
            frozen=pipeline,
            recalibrated=pipeline,
            retrained=pipeline,
            history=(record,),
        )
        self._store(state, launch)
        return state

    def launch_accepted(
        self,
        *,
        launch: int,
        recipe: str,
        pipeline: FakePipeline,
        support: str = "both_classes",
        provenance: str = "fitted_launch",
    ) -> UnitState:
        key = recipe_key(launch, recipe)
        if key in self.units:
            raise ReplayStop("launch state already exists")
        record = AttemptRecord(
            key=key,
            scheduled_update=launch,
            strategy="launch",
            accepted=True,
            reason="shared_launch_pipeline",
            support=support,
            affected_period=str(launch),
            provenance=provenance,
            preprocessing_ref=pipeline.preprocessing_ref,
            base_ref=pipeline.base_ref,
            mapping_ref=pipeline.mapping_ref,
        )
        state = UnitState(
            key=key,
            supported=True,
            gap_reason=None,
            frozen=pipeline,
            recalibrated=pipeline,
            retrained=pipeline,
            history=(record,),
        )
        self._store(state, launch)
        return state

    def apply_update(
        self,
        *,
        launch: int,
        recipe: str,
        update_year: int,
        calibration_pairs: Sequence[tuple[str, str, int]],
        c_proposal: MappingProposal,
        r_base: BaseProposal,
        r_proposal: MappingProposal,
        scoring_keys_f: Sequence[tuple[str, str]] | None = None,
        scoring_keys_c: Sequence[tuple[str, str]] | None = None,
        scoring_keys_r: Sequence[tuple[str, str]] | None = None,
    ) -> UnitState:
        key = recipe_key(launch, recipe)
        current = self.unit(key)
        if update_year <= launch:
            raise ReplayStop("later updates must follow the launch year")
        if not current.supported:
            raise StateError("unsupported launch cannot receive a later update")
        years = self.snapshots.get(key) or {}
        if update_year in years:
            raise ReplayStop("duplicate scheduled update")
        last_year = max(years)
        if update_year != last_year + 1:
            raise ReplayStop("scheduled updates must be contiguous annual transitions")
        if update_year not in launch_spec(launch).updates:
            raise ReplayStop("update year is outside the launch schedule")
        if current.frozen is None or current.recalibrated is None or current.retrained is None:
            raise ReplayStop("supported launch is missing an accepted pipeline")
        expected_window = _window_for(update_year, calibration_pairs)
        if c_proposal.window.digest != expected_window.digest or r_proposal.window.digest != expected_window.digest:
            raise ReplayStop("C and R calibration windows or labels do not match the prescribed update")
        if c_proposal.window.key_label_pairs != r_proposal.window.key_label_pairs:
            raise ReplayStop("C and R calibration key-to-label pairs must be identical")
        if scoring_keys_f is not None and (
            tuple(scoring_keys_c or ()) != tuple(scoring_keys_f) or tuple(scoring_keys_r or ()) != tuple(scoring_keys_f)
        ):
            raise ReplayStop("F, C and R scoring pools must be identical")
        if not c_proposal.integrity_ok or not r_proposal.integrity_ok or not r_base.integrity_ok:
            raise ReplayStop("integrity failure stops the affected path")
        if r_base.unclassified:
            raise ReplayStop("unclassified update error stops the affected path")
        if not r_base.success:
            if not _classified_statistical_base_failure(r_base):
                raise ReplayStop("post-launch R base-fit failure is pending a policy decision")
            attempts = list(current.history)
            attempts.append(
                AttemptRecord(
                    key=key,
                    scheduled_update=update_year,
                    strategy="C",
                    accepted=False,
                    reason="unattempted_due_to_r_base_failure",
                    support=r_base.reason,
                    affected_period=str(update_year),
                    provenance="synthetic_update",
                    preprocessing_ref=current.frozen.preprocessing_ref,
                    base_ref=current.frozen.base_ref,
                    mapping_ref=None,
                )
            )
            attempts.append(
                AttemptRecord(
                    key=key,
                    scheduled_update=update_year,
                    strategy="R",
                    accepted=False,
                    reason=r_base.reason,
                    support=r_base.reason,
                    affected_period=str(update_year),
                    provenance="synthetic_update",
                    preprocessing_ref=current.retrained.preprocessing_ref,
                    base_ref=current.retrained.base_ref,
                    mapping_ref=current.retrained.mapping_ref,
                )
            )
            updated = UnitState(
                key=key,
                supported=True,
                gap_reason=None,
                frozen=replace(current.frozen, scheduled_update=update_year),
                recalibrated=replace(current.recalibrated, scheduled_update=update_year),
                retrained=replace(current.retrained, scheduled_update=update_year),
                history=tuple(attempts),
            )
            self._store(updated, update_year)
            return updated
        if r_proposal.base_ref != r_base.base_ref:
            raise ReplayStop("R mapping is not paired with the proposed R base")
        if c_proposal.base_ref != current.frozen.base_ref:
            raise ReplayStop("C mapping must attach to the original frozen base")
        attempts = list(current.history)
        c_ok = _mapping_accepted(c_proposal)
        r_ok = _mapping_accepted(r_proposal)
        attempts.append(_attempt_from_mapping(key, update_year, "C", c_proposal, accepted=c_ok and r_ok))
        attempts.append(
            AttemptRecord(
                key=key,
                scheduled_update=update_year,
                strategy="R",
                accepted=c_ok and r_ok,
                reason=r_proposal.reason if r_ok else r_proposal.reason,
                support="both_classes" if r_ok else r_proposal.reason,
                affected_period=str(update_year),
                provenance="synthetic_update",
                preprocessing_ref=r_base.preprocessing_ref,
                base_ref=r_base.base_ref,
                mapping_ref=r_proposal.mapping_ref,
            )
        )
        if c_ok and r_ok:
            if c_proposal.intercept is None or c_proposal.slope is None or c_proposal.mapping_ref is None:
                raise ReplayStop("accepted C mapping is incomplete")
            if r_proposal.intercept is None or r_proposal.slope is None or r_proposal.mapping_ref is None:
                raise ReplayStop("accepted R mapping is incomplete")
            if r_base.preprocessing_ref is None or r_base.base_ref is None or r_base.score_seed is None:
                raise ReplayStop("accepted R base is incomplete")
            new_c = FakePipeline(
                preprocessing_ref=current.frozen.preprocessing_ref,
                base_ref=current.frozen.base_ref,
                mapping_ref=c_proposal.mapping_ref,
                intercept=c_proposal.intercept,
                slope=c_proposal.slope,
                scheduled_update=update_year,
                effective_base_update=current.frozen.effective_base_update,
                effective_mapping_update=update_year,
                score_seed=current.frozen.score_seed,
            )
            new_r = FakePipeline(
                preprocessing_ref=r_base.preprocessing_ref,
                base_ref=r_base.base_ref,
                mapping_ref=r_proposal.mapping_ref,
                intercept=r_proposal.intercept,
                slope=r_proposal.slope,
                scheduled_update=update_year,
                effective_base_update=update_year,
                effective_mapping_update=update_year,
                score_seed=r_base.score_seed,
            )
            updated = UnitState(
                key=key,
                supported=True,
                gap_reason=None,
                frozen=replace(current.frozen, scheduled_update=update_year),
                recalibrated=new_c,
                retrained=new_r,
                history=tuple(attempts),
            )
        else:
            if not _statistical_failure(c_proposal) and not c_ok:
                raise ReplayStop("C mapping failed outside the statistical failure policy")
            if not _statistical_failure(r_proposal) and not r_ok:
                raise ReplayStop("R mapping failed outside the statistical failure policy")
            reason = "paired_calibration_carry_forward"
            attempts[-2] = replace(
                attempts[-2],
                accepted=False,
                reason=c_proposal.reason if not c_ok else "paired_calibration_carry_forward",
            )
            attempts[-1] = replace(
                attempts[-1],
                accepted=False,
                reason=r_proposal.reason if not r_ok else "paired_calibration_carry_forward",
            )
            updated = UnitState(
                key=key,
                supported=True,
                gap_reason=None,
                frozen=replace(current.frozen, scheduled_update=update_year),
                recalibrated=replace(current.recalibrated, scheduled_update=update_year),
                retrained=replace(current.retrained, scheduled_update=update_year),
                history=tuple(attempts),
            )
        self._store(updated, update_year)
        return updated

    def strategy_pipeline(self, key: StateKey, strategy: str, update_year: int | None = None) -> FakePipeline:
        if strategy not in STRATEGIES:
            raise StateError("strategy is not declared")
        state = self.unit(key) if update_year is None else self.unit_at(key, update_year)
        if not state.supported:
            raise StateError("unsupported unit has no prediction pipeline")
        pipeline = {"F": state.frozen, "C": state.recalibrated, "R": state.retrained}[strategy]
        if pipeline is None:
            raise StateError("strategy pipeline is missing")
        if strategy in {"F", "C"} and state.frozen is not None:
            if pipeline.base_ref != state.frozen.base_ref or pipeline.score_seed != state.frozen.score_seed:
                raise StateError("F and C must keep the original frozen score")
        return pipeline


def _mapping_accepted(proposal: MappingProposal) -> bool:
    if not proposal.success:
        return False
    if proposal.intercept is None or proposal.slope is None or not proposal.mapping_ref:
        return False
    try:
        validate_mapping_parameters(intercept=proposal.intercept, slope=proposal.slope)
    except IdentityError:
        return False
    return True


def _statistical_failure(proposal: MappingProposal) -> bool:
    if proposal.success:
        return False
    return proposal.statistical and proposal.reason in STATISTICAL_CALIBRATION_FAILURES


def _classified_statistical_base_failure(proposal: BaseProposal) -> bool:
    if proposal.success or proposal.unclassified or not proposal.statistical:
        return False
    if proposal.reason not in STATISTICAL_BASE_FIT_FAILURES:
        return False
    evidence = dict(proposal.support_evidence)
    if evidence.get("window_validated") != "true":
        return False
    if evidence.get("class_support") != "single_class":
        return False
    events = evidence.get("n_events")
    negatives = evidence.get("n_negatives")
    if events is None or negatives is None:
        return False
    try:
        n_events = int(events)
        n_negatives = int(negatives)
    except (TypeError, ValueError):
        return False
    if n_events < 0 or n_negatives < 0:
        return False
    if n_events + n_negatives < 1:
        return False
    return (n_events == 0) != (n_negatives == 0)


def _attempt_from_mapping(
    key: StateKey,
    update_year: int,
    strategy: str,
    proposal: MappingProposal,
    *,
    accepted: bool,
) -> AttemptRecord:
    return AttemptRecord(
        key=key,
        scheduled_update=update_year,
        strategy=strategy,
        accepted=accepted,
        reason=proposal.reason,
        support="both_classes" if proposal.success else proposal.reason,
        affected_period=str(update_year),
        provenance="synthetic_update",
        preprocessing_ref=None,
        base_ref=proposal.base_ref,
        mapping_ref=proposal.mapping_ref,
    )


def successful_mapping_proposal(
    *,
    base_ref: str,
    window: CalibrationWindow,
    intercept: float,
    slope: float,
    role: str,
) -> MappingProposal:
    mapping_ref = digest_payload(
        {
            "role": role,
            "base": base_ref,
            "window": window.digest,
            "intercept": intercept,
            "slope": slope,
        }
    )
    return MappingProposal(
        success=True,
        reason="accepted",
        intercept=intercept,
        slope=slope,
        mapping_ref=mapping_ref,
        base_ref=base_ref,
        window=window,
    )


def failed_mapping_proposal(
    *,
    base_ref: str,
    window: CalibrationWindow,
    reason: str,
) -> MappingProposal:
    return MappingProposal(
        success=False,
        reason=reason,
        intercept=None,
        slope=None,
        mapping_ref=None,
        base_ref=base_ref,
        window=window,
        statistical=reason in STATISTICAL_CALIBRATION_FAILURES,
    )


def successful_base_proposal(*, key: StateKey, update_year: int) -> BaseProposal:
    preprocessing_ref = digest_payload(
        {"kind": "preprocessing", "key": key.as_tuple(), "update": update_year, "role": "R"}
    )
    base_ref = digest_payload({"kind": "base", "key": key.as_tuple(), "update": update_year, "role": "R"})
    return BaseProposal(
        success=True,
        reason="accepted",
        preprocessing_ref=preprocessing_ref,
        base_ref=base_ref,
        score_seed=digest_payload({"seed": key.as_tuple(), "base": base_ref, "role": "R"}),
    )


def calibration_window_from_pairs(
    update_year: int, pairs: Sequence[tuple[str, str, int]]
) -> CalibrationWindow:
    return _window_for(update_year, pairs)


SAFEGUARD_VERSION = SAFEGUARD_VERSION
