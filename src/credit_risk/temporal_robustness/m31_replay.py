"""Small synthetic M3.1 replay path. No model fitting and no live artifacts."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from credit_risk.analytical_dataset.m13_access import TemporalReader
from credit_risk.analytical_dataset.m13_calendar import authorized_update_schedule, launch_month_mapping, launch_spec, update_year_for_scoring_month
from credit_risk.temporal_robustness.m31_access import M31Access
from credit_risk.temporal_robustness.m31_contract import REPLAY_ALIASES, SAFEGUARD_VERSION, STRATEGIES
from credit_risk.temporal_robustness.m31_seal import stage_and_seal
from credit_risk.temporal_robustness.m31_state import (
    ReplayBook,
    calibration_window_from_pairs,
    fake_probability,
    fake_raw_margin,
    recipe_key,
    successful_base_proposal,
    successful_mapping_proposal,
)


def synthetic_calibration_pairs(update_year: int) -> tuple[tuple[str, str, int], ...]:
    schedule = authorized_update_schedule(update_year)
    return (
        (f"SYN{update_year}N", schedule.cal_start, 0),
        (f"SYN{update_year}E", schedule.cal_end, 1),
    )


def apply_successful_synthetic_update(book: ReplayBook, *, launch: int, recipe: str, update_year: int) -> None:
    key = recipe_key(launch, recipe)
    state = book.unit(key)
    pairs = synthetic_calibration_pairs(update_year)
    window = calibration_window_from_pairs(update_year, pairs)
    r_base = successful_base_proposal(key=key, update_year=update_year)
    book.apply_update(
        launch=launch,
        recipe=recipe,
        update_year=update_year,
        calibration_pairs=pairs,
        c_proposal=successful_mapping_proposal(
            base_ref=state.frozen.base_ref,
            window=window,
            intercept=0.01 * update_year,
            slope=1.0 + 0.01 * (update_year - launch),
            role="C",
        ),
        r_base=r_base,
        r_proposal=successful_mapping_proposal(
            base_ref=r_base.base_ref,
            window=window,
            intercept=0.02 * update_year,
            slope=1.0 + 0.02 * (update_year - launch),
            role="R",
        ),
    )


def complete_declared_histories(book: ReplayBook) -> ReplayBook:
    for key, state in list(book.units.items()):
        if not state.supported:
            continue
        for year in launch_spec(key.launch).updates:
            if year == key.launch:
                continue
            apply_successful_synthetic_update(book, launch=key.launch, recipe=key.recipe, update_year=year)
    return book


def iter_monthly_prediction_partitions(
    access: M31Access,
    book: ReplayBook,
) -> Iterator[dict[str, Any]]:
    months = []
    seen: set[str] = set()
    for row in launch_month_mapping():
        month = str(row["scoring_month"])
        if month not in seen:
            seen.add(month)
            months.append(month)
    for month in months:
        rows: list[dict[str, Any]] = []
        launches = sorted(
            {int(item["launch"]) for item in launch_month_mapping() if item["scoring_month"] == month}
        )
        for launch in launches:
            batch = access.monthly_scoring(launch=launch, scoring_month=month)
            for recipe in REPLAY_ALIASES:
                key = recipe_key(launch, recipe)
                update_year = update_year_for_scoring_month(month)
                state = book.unit_at(key, update_year)
                if not state.supported:
                    continue
                for strategy in STRATEGIES:
                    pipeline = book.strategy_pipeline(key, strategy, update_year)
                    score_pipeline = (
                        book.strategy_pipeline(key, "F", update_year) if strategy in {"F", "C"} else pipeline
                    )
                    for key_row, predictors in zip(batch.keys, batch.predictors, strict=True):
                        margin = fake_raw_margin(score_pipeline, predictors)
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
                                "predicted_probability": fake_probability(pipeline, margin),
                                "safeguard_version": SAFEGUARD_VERSION,
                            }
                        )
        yield {"decision_month": month, "rows": rows}


def launch_declared_units(
    book: ReplayBook,
    *,
    unsupported: Mapping[tuple[int, str], str] | None = None,
    complete_history: bool = True,
) -> ReplayBook:
    blocked = dict(unsupported or {})
    for launch in (2008, 2010, 2013, 2016):
        for recipe in REPLAY_ALIASES:
            reason = blocked.get((launch, recipe))
            book.launch(launch=launch, recipe=recipe, supported=reason is None, gap_reason=reason)
    if complete_history:
        complete_declared_histories(book)
    return book


def stage_synthetic_replay(
    *,
    out_dir: Path,
    reader: TemporalReader,
    book: ReplayBook,
    config: Mapping[str, Any],
    partitions: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    access = M31Access(reader)
    stream = partitions if partitions is not None else iter_monthly_prediction_partitions(access, book)
    return stage_and_seal(out_dir=out_dir, access=access, book=book, partitions=stream, config=config)
