from copy import deepcopy

import pytest

from credit_risk.feasibility.m02_contract import AUDIT_VERSION
from credit_risk.feasibility.m02_integrate import IntegrationError, integrate_audits, verify_join_inputs


RUN_ID = "synthetic_run"
INDEX_VERSION = "m0.1-entry-v2"


def _index(keys: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [
        {"loan_identifier": key, "entry_month": month, "index_version": INDEX_VERSION}
        for key, month in keys
    ]


def _pop_view(keys: list[tuple[str, str]], upb: str = "100000") -> list[dict[str, str]]:
    return [
        {
            "loan_identifier": key,
            "entry_month": month,
            "entry_current_actual_upb": upb,
        }
        for key, month in keys
    ]


def _pop_result(key: str, month: str, state: str = "passes_basic_checks") -> dict[str, str]:
    return {
        "index_version": INDEX_VERSION,
        "run_id": RUN_ID,
        "audit_version": AUDIT_VERSION,
        "loan_identifier": key,
        "entry_month": month,
        "provisional_state": state,
        "entry_upb_parsed": "100000",
        "entry_upb_missing": "false",
    }


def _fu_result(key: str, month: str, state: str = "negative", zero: str = "false") -> dict[str, str]:
    return {
        "index_version": INDEX_VERSION,
        "run_id": RUN_ID,
        "audit_version": AUDIT_VERSION,
        "loan_identifier": key,
        "entry_month": month,
        "provisional_state": state,
        "flag_zero_history": zero,
    }


def test_join_accepts_identical_unique_keys() -> None:
    keys = [("SYN1", "2015-01"), ("SYN2", "2015-02")]
    integrated, summary = integrate_audits(
        index_rows=_index(keys),
        population_view=_pop_view(keys),
        population_results=[_pop_result("SYN1", "2015-01"), _pop_result("SYN2", "2015-02", "needs_review")],
        followup_results=[_fu_result("SYN1", "2015-01"), _fu_result("SYN2", "2015-02", "unresolved", "true")],
        run_id=RUN_ID,
        index_version=INDEX_VERSION,
    )
    assert len(integrated) == 2
    assert summary["crosstab_population_by_followup"]["passes_basic_checks"]["negative"] == 1
    assert summary["zero_history_by_population_state"]["needs_review"] == 1
    assert summary["n_integrated"] == summary["n_index"] == 2
    assert "SYN1" not in str(summary)


def test_join_rejects_duplicate_results() -> None:
    keys = [("SYN1", "2015-01")]
    with pytest.raises(IntegrationError, match="duplicate"):
        verify_join_inputs(
            index_rows=_index(keys),
            population_rows=[_pop_result("SYN1", "2015-01"), _pop_result("SYN1", "2015-01")],
            followup_rows=[_fu_result("SYN1", "2015-01")],
            run_id=RUN_ID,
            index_version=INDEX_VERSION,
        )


def test_join_rejects_missing_key() -> None:
    keys = [("SYN1", "2015-01"), ("SYN2", "2015-02")]
    with pytest.raises(IntegrationError, match="do not match"):
        verify_join_inputs(
            index_rows=_index(keys),
            population_rows=[_pop_result("SYN1", "2015-01")],
            followup_rows=[_fu_result("SYN1", "2015-01"), _fu_result("SYN2", "2015-02")],
            run_id=RUN_ID,
            index_version=INDEX_VERSION,
        )


def test_join_rejects_extra_key() -> None:
    keys = [("SYN1", "2015-01")]
    with pytest.raises(IntegrationError, match="do not match"):
        verify_join_inputs(
            index_rows=_index(keys),
            population_rows=[_pop_result("SYN1", "2015-01"), _pop_result("SYN2", "2015-02")],
            followup_rows=[_fu_result("SYN1", "2015-01")],
            run_id=RUN_ID,
            index_version=INDEX_VERSION,
        )


def test_join_rejects_changed_entry_month() -> None:
    keys = [("SYN1", "2015-01")]
    pop = _pop_result("SYN1", "2015-02")
    with pytest.raises(IntegrationError, match="entry months"):
        verify_join_inputs(
            index_rows=_index(keys),
            population_rows=[pop],
            followup_rows=[_fu_result("SYN1", "2015-01")],
            run_id=RUN_ID,
            index_version=INDEX_VERSION,
        )


def test_join_rejects_changed_run_or_version() -> None:
    keys = [("SYN1", "2015-01")]
    pop = deepcopy(_pop_result("SYN1", "2015-01"))
    pop["run_id"] = "other"
    with pytest.raises(IntegrationError, match="run identities"):
        verify_join_inputs(
            index_rows=_index(keys),
            population_rows=[pop],
            followup_rows=[_fu_result("SYN1", "2015-01")],
            run_id=RUN_ID,
            index_version=INDEX_VERSION,
        )
