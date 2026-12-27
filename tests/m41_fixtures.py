"""Synthetic M4.1 fixtures. Invented keys, months and balances only."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from credit_risk.predictive_benchmark.m24_calibration import SAFEGUARD_VERSION
from credit_risk.portfolio_decisioning.m41_calendar import authorized_launch_months
from credit_risk.portfolio_decisioning.m41_contract import ALIAS_FAMILY, ALIAS_SPECIFICATION, REPLAY_ALIASES, STRATEGIES
from credit_risk.portfolio_decisioning.m41_select import parse_candidate


ROOT_CODE = None


def candidate_row(
    *,
    loan_identifier: str,
    decision_month: str,
    launch: int,
    recipe: str,
    strategy: str,
    oriented_margin: float,
    predicted_probability: float,
    entry_upb: str,
    scheduled_update: int | None = None,
    effective_base_update: int | None = None,
    effective_mapping_update: int | None = None,
) -> dict[str, Any]:
    year = int(decision_month[:4])
    scheduled = year if scheduled_update is None else scheduled_update
    return {
        "loan_identifier": loan_identifier,
        "decision_month": decision_month,
        "launch": launch,
        "family": ALIAS_FAMILY[recipe],
        "specification": ALIAS_SPECIFICATION[recipe],
        "recipe": recipe,
        "strategy": strategy,
        "scheduled_update": scheduled,
        "effective_base_update": scheduled if effective_base_update is None else effective_base_update,
        "effective_mapping_update": scheduled if effective_mapping_update is None else effective_mapping_update,
        "oriented_margin": oriented_margin,
        "predicted_probability": predicted_probability,
        "entry_upb": entry_upb,
        "safeguard_version": SAFEGUARD_VERSION,
    }


def loans_for_month(month: str, n: int = 4) -> list[dict[str, str]]:
    loans = []
    for index in range(n):
        loans.append(
            {
                "loan_identifier": f"SYN-{month}-{index:02d}",
                "entry_upb": f"{100 + index}.{index}0",
            }
        )
    return loans


def _strategy_values(
    *,
    launch: int,
    month: str,
    recipe: str,
    strategy: str,
    index: int,
) -> tuple[float, float]:
    base_margin = -1.0 + 0.35 * index
    base_p = 0.12 + 0.07 * index
    launch_year = month[:4] == str(launch)
    if launch_year or strategy == "F":
        return base_margin, base_p
    if strategy == "C":
        return base_margin, min(0.85, base_p + 0.03)
    # R uses its own margin and map. Keep recipe-dependent shift small and finite.
    shift = 0.05 if recipe != "LIN-01" else 0.02
    return base_margin + shift, min(0.9, base_p + 0.04)


def month_rows(month: str, launches: Sequence[int], *, n_loans: int = 4) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    loans = loans_for_month(month, n_loans)
    year = int(month[:4])
    for launch in launches:
        carry = year > launch and month.endswith("-06") and launch == 2008
        for recipe in REPLAY_ALIASES:
            for strategy in STRATEGIES:
                for index, loan in enumerate(loans):
                    margin, probability = _strategy_values(
                        launch=launch,
                        month=month,
                        recipe=recipe,
                        strategy=strategy,
                        index=index,
                    )
                    rows.append(
                        candidate_row(
                            loan_identifier=loan["loan_identifier"],
                            decision_month=month,
                            launch=launch,
                            recipe=recipe,
                            strategy=strategy,
                            oriented_margin=margin,
                            predicted_probability=probability,
                            entry_upb=loan["entry_upb"],
                            scheduled_update=year,
                            effective_base_update=year - 1 if carry and strategy == "R" else year,
                            effective_mapping_update=year - 1 if carry else year,
                        )
                    )
    return rows


def full_calendar_fixture(*, n_loans: int = 4) -> dict[str, Any]:
    mapping = authorized_launch_months()
    launches_by_month: dict[str, list[int]] = {}
    for row in mapping:
        launches_by_month.setdefault(str(row["scoring_month"]), []).append(int(row["launch"]))
    months = {
        month: month_rows(month, launches, n_loans=n_loans)
        for month, launches in launches_by_month.items()
    }
    eligible = {
        month: tuple((loan["loan_identifier"], month) for loan in loans_for_month(month, n_loans))
        for month in months
    }
    return {"months": months, "eligible_keys_by_month": eligible}


def outcomes_for_month(month: str, n_loans: int = 4, *, flip: bool = False) -> list[dict[str, Any]]:
    records = []
    for index, loan in enumerate(loans_for_month(month, n_loans)):
        if index == n_loans - 1:
            state, label = "U", None
        elif (index + int(flip)) % 2 == 0:
            state, label = "E", 1
        else:
            state, label = "N", 0
        records.append(
            {
                "loan_identifier": loan["loan_identifier"],
                "decision_month": month,
                "outcome_state": state,
                "binary_label": label,
                "mature": True,
            }
        )
    return records


def outcome_callback(n_loans: int = 4, *, flip: bool = False):
    def _callback(month: str):
        return outcomes_for_month(month, n_loans, flip=flip)

    return _callback


def tiny_pool_rows(
    *,
    month: str = "2009-03",
    launch: int = 2008,
    recipe: str = "RCS-01",
    strategy: str = "F",
    loans: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for loan in loans:
        rows.append(
            candidate_row(
                loan_identifier=str(loan["loan_identifier"]),
                decision_month=month,
                launch=launch,
                recipe=recipe,
                strategy=strategy,
                oriented_margin=float(loan["oriented_margin"]),
                predicted_probability=float(loan["predicted_probability"]),
                entry_upb=str(loan["entry_upb"]),
            )
        )
    return rows


def parse_rows(rows: Sequence[Mapping[str, Any]]):
    return tuple(parse_candidate(row) for row in rows)
