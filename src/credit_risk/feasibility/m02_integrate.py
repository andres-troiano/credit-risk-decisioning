"""Join M0.2 audits after key-set and version checks. Preserve original classifications."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from credit_risk.feasibility.m02_contract import (
    AUDIT_VERSION,
    FOLLOWUP_STATES,
    INTEGRATED_EVIDENCE_FIELDS,
    POPULATION_STATES,
)


class IntegrationError(Exception):
    """Safe integration failure. Messages never include row contents."""


def _index_map(rows: list[dict[str, str]], label: str) -> dict[str, dict[str, str]]:
    mapped: dict[str, dict[str, str]] = {}
    for row in rows:
        key = row["loan_identifier"]
        if key in mapped:
            raise IntegrationError(f"{label} contains duplicate keys")
        mapped[key] = row
    return mapped


def require_unique_results(rows: list[dict[str, str]], label: str) -> dict[str, dict[str, str]]:
    return _index_map(rows, label)


def verify_join_inputs(
    *,
    index_rows: list[dict[str, str]],
    population_rows: list[dict[str, str]],
    followup_rows: list[dict[str, str]],
    run_id: str,
    index_version: str,
) -> None:
    index_map = _index_map(index_rows, "index")
    pop_map = require_unique_results(population_rows, "population results")
    fu_map = require_unique_results(followup_rows, "follow-up results")

    index_keys = set(index_map)
    if set(pop_map) != index_keys:
        raise IntegrationError("population result keys do not match the index")
    if set(fu_map) != index_keys:
        raise IntegrationError("follow-up result keys do not match the index")

    for key, index_row in index_map.items():
        expected_month = index_row["entry_month"]
        pop = pop_map[key]
        fu = fu_map[key]
        if pop.get("entry_month") != expected_month or fu.get("entry_month") != expected_month:
            raise IntegrationError("audit entry months do not match the index")
        if pop.get("index_version") != index_version or fu.get("index_version") != index_version:
            raise IntegrationError("audit index versions are inconsistent")
        if pop.get("run_id") != run_id or fu.get("run_id") != run_id:
            raise IntegrationError("audit run identities are inconsistent")
        if pop.get("audit_version") != AUDIT_VERSION or fu.get("audit_version") != AUDIT_VERSION:
            raise IntegrationError("audit versions are inconsistent")
        if pop.get("provisional_state") not in POPULATION_STATES:
            raise IntegrationError("population result has an unknown state")
        if fu.get("provisional_state") not in FOLLOWUP_STATES:
            raise IntegrationError("follow-up result has an unknown state")


def integrate_audits(
    *,
    index_rows: list[dict[str, str]],
    population_view: list[dict[str, str]],
    population_results: list[dict[str, str]],
    followup_results: list[dict[str, str]],
    run_id: str,
    index_version: str,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    verify_join_inputs(
        index_rows=index_rows,
        population_rows=population_results,
        followup_rows=followup_results,
        run_id=run_id,
        index_version=index_version,
    )
    pop_view = _index_map(population_view, "population view")
    pop_res = _index_map(population_results, "population results")
    fu_res = _index_map(followup_results, "follow-up results")

    integrated: list[dict[str, str]] = []
    crosstab: dict[str, dict[str, int]] = {
        state: {fu: 0 for fu in FOLLOWUP_STATES} for state in POPULATION_STATES
    }
    crosstab_upb: dict[str, dict[str, float]] = {
        state: {fu: 0.0 for fu in FOLLOWUP_STATES} for state in POPULATION_STATES
    }
    crosstab_missing_upb: dict[str, dict[str, int]] = {
        state: {fu: 0 for fu in FOLLOWUP_STATES} for state in POPULATION_STATES
    }
    monthly: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: {state: {fu: 0 for fu in FOLLOWUP_STATES} for state in POPULATION_STATES}
    )
    known_upb_total = 0.0
    missing_upb = 0
    view_known_upb = 0.0
    view_missing_upb = 0
    zero_history_by_pop = {state: 0 for state in POPULATION_STATES}

    for index_row in index_rows:
        key = index_row["loan_identifier"]
        pop = pop_res[key]
        fu = fu_res[key]
        view = pop_view.get(key)
        if view is None:
            raise IntegrationError("population view is missing an index key")
        if view.get("entry_month") != index_row["entry_month"]:
            raise IntegrationError("population view entry months do not match the index")

        upb_missing = str(pop.get("entry_upb_missing", "")).strip().lower() in {"true", "1", "yes"}
        upb_parsed = pop.get("entry_upb_parsed", "")
        if upb_parsed is None:
            upb_parsed = ""
        upb_parsed = str(upb_parsed)
        raw_view_upb = (view.get("entry_current_actual_upb") or "").strip()
        if raw_view_upb == "":
            view_missing_upb += 1
        else:
            try:
                view_known_upb += float(raw_view_upb)
            except ValueError:
                view_missing_upb += 1

        if upb_missing or upb_parsed == "":
            missing_upb += 1
        else:
            known_upb_total += float(upb_parsed)

        p_state = pop["provisional_state"]
        f_state = fu["provisional_state"]
        crosstab[p_state][f_state] += 1
        monthly[index_row["entry_month"]][p_state][f_state] += 1
        if upb_missing or upb_parsed == "":
            crosstab_missing_upb[p_state][f_state] += 1
        else:
            crosstab_upb[p_state][f_state] += float(upb_parsed)
        if fu.get("flag_zero_history") == "true":
            zero_history_by_pop[p_state] += 1

        integrated.append(
            {
                "index_version": index_version,
                "run_id": run_id,
                "audit_version": AUDIT_VERSION,
                "loan_identifier": key,
                "entry_month": index_row["entry_month"],
                "population_state": p_state,
                "followup_state": f_state,
                "entry_upb_parsed": upb_parsed,
                "entry_upb_missing": "true" if upb_missing or upb_parsed == "" else "false",
                "followup_zero_history": fu.get("flag_zero_history", "false"),
            }
        )

    n = len(index_rows)
    crosstab_total = sum(crosstab[p][f] for p in POPULATION_STATES for f in FOLLOWUP_STATES)
    if crosstab_total != n or len(integrated) != n:
        raise IntegrationError("integrated counts do not reconcile to the index")

    summary = {
        "n_index": n,
        "n_integrated": len(integrated),
        "n_missing_entry_upb_results": missing_upb,
        "n_missing_entry_upb_view": view_missing_upb,
        "sum_known_entry_upb_results": known_upb_total,
        "sum_known_entry_upb_view": view_known_upb,
        "crosstab_population_by_followup": crosstab,
        "crosstab_known_entry_upb": crosstab_upb,
        "crosstab_missing_entry_upb": crosstab_missing_upb,
        "crosstab_by_entry_month": {month: monthly[month] for month in sorted(monthly)},
        "zero_history_by_population_state": zero_history_by_pop,
        "zero_history_total": sum(zero_history_by_pop.values()),
        "population_state_counts": {
            state: sum(crosstab[state][fu] for fu in FOLLOWUP_STATES) for state in POPULATION_STATES
        },
        "followup_state_counts": {
            state: sum(crosstab[p][state] for p in POPULATION_STATES) for state in FOLLOWUP_STATES
        },
    }
    return integrated, summary


def integrated_fields() -> tuple[str, ...]:
    return INTEGRATED_EVIDENCE_FIELDS
