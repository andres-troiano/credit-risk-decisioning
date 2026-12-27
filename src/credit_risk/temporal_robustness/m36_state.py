"""Companion delayed F/C/R state. Does not reuse the primary ReplayBook updater."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from credit_risk.analytical_dataset.m13_calendar import launch_spec
from credit_risk.predictive_benchmark.m21_identity import digest_payload
from credit_risk.temporal_robustness.m31_contract import ALIAS_FAMILY, ALIAS_SPECIFICATION, STRATEGIES
from credit_risk.temporal_robustness.m31_identity import IdentityError, validate_mapping_parameters
from credit_risk.temporal_robustness.m31_state import (
    AttemptRecord,
    BaseProposal,
    FakePipeline,
    MappingProposal,
    StateKey,
    UnitState,
    recipe_key,
)
from credit_risk.temporal_robustness.m36_calendar import DelayedSchedule
from credit_risk.temporal_robustness.m36_contract import PRIMARY_ALIASES


class DelayStateError(Exception):
    """Safe delayed-state failure. Messages never include row contents."""


class DelayReplayStop(DelayStateError):
    """Integrity, chronology or unclassified failure. Fail closed."""


@dataclass(frozen=True)
class DelayedWindow:
    launch: int
    scheduled_year: int
    delayed_cutoff: str
    window_year: int
    start: str
    end: str
    key_label_pairs: tuple[tuple[str, str, int], ...]

    @property
    def digest(self) -> str:
        return digest_payload(
            {
                "launch": self.launch,
                "scheduled_year": self.scheduled_year,
                "delayed_cutoff": self.delayed_cutoff,
                "window_year": self.window_year,
                "start": self.start,
                "end": self.end,
                "pairs": [list(item) for item in self.key_label_pairs],
            }
        )


def delayed_window_from_pairs(
    schedule: DelayedSchedule, pairs: Sequence[tuple[str, str, int]]
) -> DelayedWindow:
    return DelayedWindow(
        launch=schedule.launch,
        scheduled_year=schedule.scheduled_year,
        delayed_cutoff=schedule.T,
        window_year=schedule.window_year,
        start=schedule.cal_start,
        end=schedule.cal_end,
        key_label_pairs=tuple(pairs),
    )


def delayed_recipe_key(launch: int, recipe: str) -> StateKey:
    if recipe not in PRIMARY_ALIASES:
        raise DelayStateError("recipe is outside the delayed extension")
    return recipe_key(launch, recipe)


def _mapping_accepted(proposal: MappingProposal) -> bool:
    if not proposal.success:
        return False
    if proposal.intercept is None or proposal.slope is None or proposal.mapping_ref is None:
        return False
    try:
        validate_mapping_parameters(intercept=proposal.intercept, slope=proposal.slope)
    except IdentityError as exc:
        raise DelayReplayStop(str(exc)) from exc
    return True


def _statistical_mapping_failure(proposal: MappingProposal) -> bool:
    return (not proposal.success) and proposal.statistical and proposal.integrity_ok


class DelayedReplayBook:
    """Launch-local delayed state. Scoring year stays the scheduled year."""

    def __init__(self) -> None:
        self.units: dict[StateKey, UnitState] = {}
        self.snapshots: dict[StateKey, dict[int, UnitState]] = {}

    def unit(self, key: StateKey) -> UnitState:
        state = self.units.get(key)
        if state is None:
            raise DelayStateError("delayed unit has not been launched")
        return state

    def unit_at(self, key: StateKey, update_year: int) -> UnitState:
        years = self.snapshots.get(key) or {}
        state = years.get(update_year)
        if state is None:
            raise DelayStateError("delayed unit has no snapshot for the requested update")
        return state

    def _store(self, state: UnitState, update_year: int) -> None:
        self.units[state.key] = state
        self.snapshots.setdefault(state.key, {})[update_year] = state

    def launch_accepted(self, *, launch: int, recipe: str, pipeline: FakePipeline) -> UnitState:
        key = delayed_recipe_key(launch, recipe)
        if key in self.units:
            raise DelayReplayStop("delayed launch state already exists")
        if pipeline.scheduled_update != launch:
            raise DelayReplayStop("launch pipeline scheduled year mismatch")
        record = AttemptRecord(
            key=key,
            scheduled_update=launch,
            strategy="launch",
            accepted=True,
            reason="accepted",
            support="both_classes",
            affected_period=str(launch),
            provenance="delayed_shared_launch",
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

    def launch_gap(self, *, launch: int, recipe: str, reason: str) -> UnitState:
        key = delayed_recipe_key(launch, recipe)
        if key in self.units:
            raise DelayReplayStop("delayed launch state already exists")
        record = AttemptRecord(
            key=key,
            scheduled_update=launch,
            strategy="launch",
            accepted=False,
            reason=reason,
            support="none",
            affected_period=str(launch),
            provenance="delayed_launch_gap",
            preprocessing_ref=None,
            base_ref=None,
            mapping_ref=None,
        )
        state = UnitState(
            key=key,
            supported=False,
            gap_reason=reason,
            frozen=None,
            recalibrated=None,
            retrained=None,
            history=(record,),
        )
        self._store(state, launch)
        return state

    def apply_update(
        self,
        *,
        launch: int,
        recipe: str,
        schedule: DelayedSchedule,
        calibration_pairs: Sequence[tuple[str, str, int]],
        c_proposal: MappingProposal,
        r_base: BaseProposal,
        r_proposal: MappingProposal,
    ) -> UnitState:
        key = delayed_recipe_key(launch, recipe)
        current = self.unit(key)
        update_year = schedule.scheduled_year
        if schedule.launch != launch or schedule.is_launch:
            raise DelayReplayStop("delayed update schedule does not match the launch")
        if update_year <= launch:
            raise DelayReplayStop("later updates must follow the launch year")
        if not current.supported:
            raise DelayStateError("unsupported launch cannot receive a later update")
        years = self.snapshots.get(key) or {}
        if update_year in years:
            raise DelayReplayStop("duplicate scheduled update")
        last_year = max(years)
        if update_year != last_year + 1:
            raise DelayReplayStop("scheduled updates must be contiguous annual transitions")
        if update_year not in launch_spec(launch).updates:
            raise DelayReplayStop("update year is outside the launch schedule")
        if current.frozen is None or current.recalibrated is None or current.retrained is None:
            raise DelayReplayStop("supported launch is missing an accepted pipeline")
        expected = delayed_window_from_pairs(schedule, calibration_pairs)
        if c_proposal.window.digest != expected.digest or r_proposal.window.digest != expected.digest:
            raise DelayReplayStop("C and R calibration windows or labels do not match the delayed update")
        if c_proposal.window.key_label_pairs != r_proposal.window.key_label_pairs:
            raise DelayReplayStop("C and R calibration key-to-label pairs must be identical")
        if not c_proposal.integrity_ok or not r_proposal.integrity_ok or not r_base.integrity_ok:
            raise DelayReplayStop("integrity failure stops the affected path")
        if r_base.unclassified:
            raise DelayReplayStop("unclassified update error stops the affected path")
        if not r_base.success:
            if r_base.reason != "one_class" or not r_base.statistical:
                raise DelayReplayStop("post-launch R base-fit failure is not an authorized statistical skip")
            return self._carry_forward(
                current,
                update_year,
                c_reason="unattempted_due_to_r_base_failure",
                r_reason=r_base.reason,
                r_support=r_base.reason,
            )
        if r_proposal.base_ref != r_base.base_ref:
            raise DelayReplayStop("R mapping is not paired with the proposed R base")
        if c_proposal.base_ref != current.frozen.base_ref:
            raise DelayReplayStop("C mapping must attach to the original frozen base")
        c_ok = _mapping_accepted(c_proposal)
        r_ok = _mapping_accepted(r_proposal)
        if c_ok and r_ok:
            new_c = FakePipeline(
                preprocessing_ref=current.frozen.preprocessing_ref,
                base_ref=current.frozen.base_ref,
                mapping_ref=str(c_proposal.mapping_ref),
                intercept=float(c_proposal.intercept),
                slope=float(c_proposal.slope),
                scheduled_update=update_year,
                effective_base_update=current.frozen.effective_base_update,
                effective_mapping_update=update_year,
                score_seed=current.frozen.score_seed,
            )
            new_r = FakePipeline(
                preprocessing_ref=str(r_base.preprocessing_ref),
                base_ref=str(r_base.base_ref),
                mapping_ref=str(r_proposal.mapping_ref),
                intercept=float(r_proposal.intercept),
                slope=float(r_proposal.slope),
                scheduled_update=update_year,
                effective_base_update=update_year,
                effective_mapping_update=update_year,
                score_seed=str(r_base.score_seed),
            )
            history = current.history + (
                AttemptRecord(
                    key=key,
                    scheduled_update=update_year,
                    strategy="C",
                    accepted=True,
                    reason="accepted",
                    support="both_classes",
                    affected_period=str(update_year),
                    provenance="delayed_update",
                    preprocessing_ref=new_c.preprocessing_ref,
                    base_ref=new_c.base_ref,
                    mapping_ref=new_c.mapping_ref,
                ),
                AttemptRecord(
                    key=key,
                    scheduled_update=update_year,
                    strategy="R",
                    accepted=True,
                    reason="accepted",
                    support="both_classes",
                    affected_period=str(update_year),
                    provenance="delayed_update",
                    preprocessing_ref=new_r.preprocessing_ref,
                    base_ref=new_r.base_ref,
                    mapping_ref=new_r.mapping_ref,
                ),
            )
            updated = UnitState(
                key=key,
                supported=True,
                gap_reason=None,
                frozen=replace(current.frozen, scheduled_update=update_year),
                recalibrated=new_c,
                retrained=new_r,
                history=history,
            )
            self._store(updated, update_year)
            return updated
        if (not c_ok and not _statistical_mapping_failure(c_proposal)) or (
            not r_ok and not _statistical_mapping_failure(r_proposal)
        ):
            raise DelayReplayStop("mapping failed outside the statistical failure policy")
        return self._carry_forward(
            current,
            update_year,
            c_reason=c_proposal.reason if not c_ok else "paired_calibration_carry_forward",
            r_reason=r_proposal.reason if not r_ok else "paired_calibration_carry_forward",
            r_support=r_proposal.reason if not r_ok else "paired_calibration_carry_forward",
        )

    def _carry_forward(
        self,
        current: UnitState,
        update_year: int,
        *,
        c_reason: str,
        r_reason: str,
        r_support: str,
    ) -> UnitState:
        if current.frozen is None or current.recalibrated is None or current.retrained is None:
            raise DelayReplayStop("carry-forward requires accepted pipelines")
        history = current.history + (
            AttemptRecord(
                key=current.key,
                scheduled_update=update_year,
                strategy="C",
                accepted=False,
                reason=c_reason,
                support=c_reason,
                affected_period=str(update_year),
                provenance="delayed_update",
                preprocessing_ref=current.recalibrated.preprocessing_ref,
                base_ref=current.recalibrated.base_ref,
                mapping_ref=current.recalibrated.mapping_ref,
            ),
            AttemptRecord(
                key=current.key,
                scheduled_update=update_year,
                strategy="R",
                accepted=False,
                reason=r_reason,
                support=r_support,
                affected_period=str(update_year),
                provenance="delayed_update",
                preprocessing_ref=current.retrained.preprocessing_ref,
                base_ref=current.retrained.base_ref,
                mapping_ref=current.retrained.mapping_ref,
            ),
        )
        updated = UnitState(
            key=current.key,
            supported=True,
            gap_reason=None,
            frozen=replace(current.frozen, scheduled_update=update_year),
            recalibrated=replace(current.recalibrated, scheduled_update=update_year),
            retrained=replace(current.retrained, scheduled_update=update_year),
            history=history,
        )
        self._store(updated, update_year)
        return updated

    def strategy_pipeline(self, key: StateKey, strategy: str, update_year: int) -> FakePipeline:
        if strategy not in STRATEGIES:
            raise DelayStateError("strategy is not declared")
        state = self.unit_at(key, update_year)
        pipeline = {"F": state.frozen, "C": state.recalibrated, "R": state.retrained}[strategy]
        if pipeline is None:
            raise DelayStateError("requested delayed strategy is unsupported")
        return pipeline


def alias_identity(recipe: str) -> dict[str, str]:
    return {
        "recipe": recipe,
        "family": ALIAS_FAMILY[recipe],
        "specification": ALIAS_SPECIFICATION[recipe],
    }
