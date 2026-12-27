"""Synthetic tests for M0.2 follow-up outcome audit."""

from __future__ import annotations

import copy
import json
import random

from credit_risk.feasibility.m02_contract import (
    AUDIT_VERSION,
    FOLLOWUP_EVIDENCE_FIELDS,
    PINNED_INDEX_VERSION,
)
from credit_risk.feasibility.m02_followup import (
    audit_followup,
    classify_followup_loan,
    summarize_followup,
)

RUN_ID = "synthetic-run"
ENTRY = "2015-01"
LOAN = "SYN-LOAN-0001"
IDX_VER = PINNED_INDEX_VERSION


def _row(
    *,
    period: str,
    offset: int,
    status: str = "00",
    upb: str = "100000.00",
    zb: str = "",
    zb_date: str = "",
    loan: str = LOAN,
    entry: str = ENTRY,
) -> dict:
    return {
        "index_version": IDX_VER,
        "loan_identifier": loan,
        "entry_month": entry,
        "period": period,
        "months_since_entry": str(offset),
        "current_loan_delinquency_status": status,
        "current_actual_upb": upb,
        "zero_balance_code": zb,
        "zero_balance_effective_date": zb_date,
    }


def _classify(rows: list[dict], **kwargs: object) -> dict:
    return classify_followup_loan(
        loan_identifier=LOAN,
        entry_month=ENTRY,
        index_version=IDX_VER,
        run_id=RUN_ID,
        rows=rows,
        **kwargs,  # type: ignore[arg-type]
    )


def _months_1_to_24(status: str = "00") -> list[dict]:
    base = [
        ("2015-02", 1),
        ("2015-03", 2),
        ("2015-04", 3),
        ("2015-05", 4),
        ("2015-06", 5),
        ("2015-07", 6),
        ("2015-08", 7),
        ("2015-09", 8),
        ("2015-10", 9),
        ("2015-11", 10),
        ("2015-12", 11),
        ("2016-01", 12),
        ("2016-02", 13),
        ("2016-03", 14),
        ("2016-04", 15),
        ("2016-05", 16),
        ("2016-06", 17),
        ("2016-07", 18),
        ("2016-08", 19),
        ("2016-09", 20),
        ("2016-10", 21),
        ("2016-11", 22),
        ("2016-12", 23),
        ("2017-01", 24),
    ]
    return [_row(period=p, offset=o, status=status) for p, o in base]


def test_evidence_field_keys_exact() -> None:
    ev = _classify([])
    assert tuple(ev.keys()) == FOLLOWUP_EVIDENCE_FIELDS
    assert ev["audit_version"] == AUDIT_VERSION


def test_january_2015_outcome_window_offsets() -> None:
    """Events at offsets 0, 1, 24, 25 — only 1 and 24 can establish outcomes."""
    rows = [
        _row(period="2015-01", offset=0, status="03"),
        _row(period="2015-02", offset=1, status="03"),
        _row(period="2017-01", offset=24, status="04"),
        _row(period="2017-02", offset=25, status="03"),
    ]
    ev = _classify(rows)
    assert ev["provisional_state"] == "positive"
    assert ev["first_event_offset"] == "1"
    assert ev["first_event_status"] == "03"


def test_event_then_cure_stays_positive() -> None:
    rows = _months_1_to_24()
    rows[5] = _row(period="2015-07", offset=6, status="03")
    rows[8] = _row(period="2015-10", offset=9, status="00")
    ev = _classify(rows)
    assert ev["provisional_state"] == "positive"
    assert ev["first_event_offset"] == "6"
    assert ev["flag_cure_after_event"] == "true"


def test_verified_early_payoff_negative() -> None:
    rows = [_row(period=f"2015-{m:02d}", offset=i, status="00") for i, m in enumerate(range(2, 8), start=1)]
    rows[-1] = _row(
        period="2015-07",
        offset=6,
        status="00",
        zb="01",
        zb_date="201507",
    )
    ev = _classify(rows)
    assert ev["provisional_state"] == "negative"
    assert ev["exit_verified_voluntary"] == "true"
    assert ev["exit_code"] == "01"


def test_code_01_missing_effective_date_unresolved() -> None:
    rows = [_row(period=f"2015-{m:02d}", offset=i, status="00") for i, m in enumerate(range(2, 8), start=1)]
    rows[-1] = _row(period="2015-07", offset=6, status="00", zb="01", zb_date="")
    ev = _classify(rows)
    assert ev["provisional_state"] == "unresolved"
    assert ev["flag_exit_code_01_unverified"] == "true"
    assert ev["exit_verified_voluntary"] == "false"


def test_missing_month_without_event_unresolved() -> None:
    rows = _months_1_to_24()
    rows = [r for r in rows if r["months_since_entry"] != "5"]
    ev = _classify(rows)
    assert ev["provisional_state"] == "unresolved"
    assert ev["flag_missing_months"] == "true"


def test_zero_history() -> None:
    ev = _classify([], n_coverage=0)
    assert ev["provisional_state"] == "unresolved"
    assert ev["flag_zero_history"] == "true"


def test_delinquency_03_vs_zero_balance_03() -> None:
    event_only = [_row(period="2015-02", offset=1, status="03")]
    ev_pos = _classify(event_only)
    assert ev_pos["provisional_state"] == "positive"
    assert ev_pos["flag_status_03_vs_zb_03"] == "false"

    both = [_row(period="2015-02", offset=1, status="03", zb="03", zb_date="201502")]
    ev_flag = _classify(both)
    assert ev_flag["flag_status_03_vs_zb_03"] == "true"
    assert ev_flag["flag_same_month_event_and_exit"] == "true"
    assert ev_flag["provisional_state"] == "unresolved"


def test_ra_and_xx_unresolved_without_prior_event() -> None:
    ev_ra = _classify([_row(period="2015-02", offset=1, status="RA")])
    assert ev_ra["provisional_state"] == "unresolved"
    assert ev_ra["flag_special_status_ra"] == "true"

    ev_xx = _classify([_row(period="2015-02", offset=1, status="XX")])
    assert ev_xx["provisional_state"] == "unresolved"
    assert ev_xx["flag_special_status_xx"] == "true"


def test_conflicting_duplicates_block_clean_negative() -> None:
    rows = _months_1_to_24()
    rows.append(copy.deepcopy(rows[0]))
    rows[-1]["current_loan_delinquency_status"] = "03"
    ev = _classify(rows)
    assert ev["flag_conflicting_duplicates"] == "true"
    assert ev["flag_duplicate_months"] == "true"
    assert ev["provisional_state"] == "unresolved"


def test_same_month_event_and_exit_without_prior_positive() -> None:
    rows = [_row(period="2015-02", offset=1, status="03", zb="02", zb_date="201502")]
    ev = _classify(rows)
    assert ev["provisional_state"] == "unresolved"
    assert ev["flag_same_month_event_and_exit"] == "true"
    assert ev["flag_timing_collision"] == "true"


def test_earlier_positive_preserved_despite_later_payoff() -> None:
    rows = [_row(period="2015-02", offset=1, status="03")]
    rows.append(_row(period="2015-08", offset=7, status="00", zb="01", zb_date="201508"))
    ev = _classify(rows)
    assert ev["provisional_state"] == "positive"
    assert ev["first_event_offset"] == "1"


def test_month_24_complete_event_free_negative() -> None:
    ev = _classify(_months_1_to_24())
    assert ev["provisional_state"] == "negative"
    assert ev["flag_incomplete_through_24"] == "false"


def test_post_exit_activity_flagged() -> None:
    rows = [
        _row(period="2015-02", offset=1, status="00"),
        _row(period="2015-03", offset=2, status="00", zb="02", zb_date="201503"),
        _row(period="2015-04", offset=3, status="00"),
    ]
    ev = _classify(rows)
    assert ev["flag_post_exit_activity"] == "true"


def test_entry_month_preserved() -> None:
    ev = classify_followup_loan(
        loan_identifier=LOAN,
        entry_month="2018-09",
        index_version=IDX_VER,
        run_id=RUN_ID,
        rows=[],
    )
    assert ev["entry_month"] == "2018-09"


def test_audit_one_row_per_index_key() -> None:
    index = [
        {
            "index_version": IDX_VER,
            "loan_identifier": "A1",
            "entry_month": "2015-01",
        },
        {
            "index_version": IDX_VER,
            "loan_identifier": "B2",
            "entry_month": "2015-02",
        },
    ]
    follow = [
        _row(period="2015-02", offset=1, loan="A1", entry="2015-01", status="03"),
    ]
    coverage = [
        {"index_version": IDX_VER, "loan_identifier": "A1", "entry_month": "2015-01", "n_followup_rows": 1},
        {"index_version": IDX_VER, "loan_identifier": "B2", "entry_month": "2015-02", "n_followup_rows": 0},
    ]
    evidence, _summary = audit_followup(index, follow, coverage, run_id=RUN_ID)
    assert len(evidence) == 2
    by_loan = {e["loan_identifier"]: e for e in evidence}
    assert by_loan["A1"]["provisional_state"] == "positive"
    assert by_loan["B2"]["flag_zero_history"] == "true"


def test_summary_has_no_loan_identifiers() -> None:
    index = [{"index_version": IDX_VER, "loan_identifier": "Z9", "entry_month": ENTRY}]
    follow = [_row(period="2015-02", offset=1)]
    coverage = [
        {"index_version": IDX_VER, "loan_identifier": "Z9", "entry_month": ENTRY, "n_followup_rows": 1},
    ]
    _evidence, summary = audit_followup(index, follow, coverage, run_id=RUN_ID)
    blob = json.dumps(summary)
    assert "Z9" not in blob
    assert "SYN-LOAN" not in blob
    assert summary["n_by_provisional_state"]["unresolved"] == 1
    assert "october_2025_comparability" in summary


def test_row_order_invariant() -> None:
    rows = _months_1_to_24()
    rows[3] = _row(period="2015-05", offset=4, status="03")
    shuffled = rows[:]
    random.Random(42).shuffle(shuffled)
    a = _classify(rows)
    b = _classify(shuffled)
    assert a["provisional_state"] == b["provisional_state"] == "positive"
    assert a["first_event_offset"] == b["first_event_offset"] == "4"