"""M0.2 follow-up and outcome-evidence audit (synthetic-safe)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from credit_risk.feasibility.m02_contract import (
    AUDIT_VERSION,
    FOLLOWUP_EVIDENCE_FIELDS,
    FOLLOWUP_STATES,
    HORIZON_MONTHS,
)
from credit_risk.core.months import Month, parse_iso_month, parse_yyyymm

OTHER_EXIT_CODES = frozenset({"02", "03", "09", "15", "16", "96"})
VOLUNTARY_EXIT_CODE = "01"
OUTCOME_WINDOW_START = 1
OUTCOME_WINDOW_END = HORIZON_MONTHS


def _blank_evidence(
    *,
    loan_identifier: str,
    entry_month: str,
    index_version: str,
    run_id: str,
) -> dict[str, Any]:
    return {
        "index_version": index_version,
        "run_id": run_id,
        "audit_version": AUDIT_VERSION,
        "loan_identifier": loan_identifier,
        "entry_month": entry_month,
        "provisional_state": "unresolved",
        "n_followup_rows": 0,
        "n_unique_offsets": 0,
        "n_gap_offsets": 0,
        "n_duplicate_offsets": 0,
        "n_conflicting_duplicate_offsets": 0,
        "first_event_offset": "",
        "first_event_period": "",
        "first_event_status": "",
        "onset_uncertain": "false",
        "exit_offset": "",
        "exit_period": "",
        "exit_code": "",
        "exit_effective_date": "",
        "exit_verified_voluntary": "false",
        "flag_zero_history": "false",
        "flag_missing_months": "false",
        "flag_duplicate_months": "false",
        "flag_conflicting_duplicates": "false",
        "flag_special_status_ra": "false",
        "flag_special_status_xx": "false",
        "flag_unknown_status": "false",
        "flag_other_exit": "false",
        "flag_exit_code_01_unverified": "false",
        "flag_missing_effective_date": "false",
        "flag_inconsistent_effective_date": "false",
        "flag_same_month_event_and_exit": "false",
        "flag_event_after_exit": "false",
        "flag_post_exit_activity": "false",
        "flag_timing_collision": "false",
        "flag_status_03_vs_zb_03": "false",
        "flag_incomplete_through_24": "false",
        "flag_cure_after_event": "false",
    }


def _row_signature(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(row.get("current_loan_delinquency_status", "") or ""),
        str(row.get("current_actual_upb", "") or ""),
        str(row.get("zero_balance_code", "") or ""),
        str(row.get("zero_balance_effective_date", "") or ""),
    )


def _offset_for_row(entry_month: str, row: dict[str, Any]) -> int:
    raw = row.get("months_since_entry", "")
    if raw is not None and str(raw).strip() != "":
        return int(str(raw).strip())
    entry = parse_iso_month(entry_month)
    period = parse_iso_month(str(row["period"]))
    return (period.year - entry.year) * 12 + (period.month - entry.month)


def _is_qualifying_delinquency(status: str) -> bool:
    if len(status) != 2 or not status.isdigit():
        return False
    code = int(status)
    return 3 <= code <= 99


def _status_category(status: str) -> str:
    s = status or ""
    if s == "RA":
        return "ra"
    if s == "XX":
        return "xx"
    if len(s) == 2 and s.isdigit():
        return "numeric"
    if s == "":
        return "empty"
    return "unknown"


def _is_cure_status(status: str) -> bool:
    if len(status) != 2 or not status.isdigit():
        return False
    return int(status) <= 2


def _effective_date_assessment(effective: str, period_iso: str) -> str:
    """Return 'ok', 'missing', or 'inconsistent'."""
    eff = (effective or "").strip()
    if eff == "":
        return "missing"
    parsed = parse_yyyymm(eff)
    if parsed is None:
        return "inconsistent"
    period_m = parse_iso_month(period_iso)
    if parsed.year > period_m.year or (
        parsed.year == period_m.year and parsed.month > period_m.month
    ):
        return "inconsistent"
    return "ok"


def _months_in_window(offset: int) -> bool:
    return OUTCOME_WINDOW_START <= offset <= OUTCOME_WINDOW_END


def classify_followup_loan(
    *,
    loan_identifier: str,
    entry_month: str,
    index_version: str,
    run_id: str,
    rows: list[dict],
    n_coverage: int | None = None,
) -> dict:
    ev = _blank_evidence(
        loan_identifier=loan_identifier,
        entry_month=entry_month,
        index_version=index_version,
        run_id=run_id,
    )
    ev["entry_month"] = entry_month
    n_rows = n_coverage if n_coverage is not None else len(rows)
    ev["n_followup_rows"] = n_rows

    if n_rows == 0 or len(rows) == 0:
        ev["flag_zero_history"] = "true"
        ev["provisional_state"] = "unresolved"
        return _finalize_evidence(ev)

    by_offset: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        off = _offset_for_row(entry_month, row)
        by_offset[off].append(row)

    ev["n_unique_offsets"] = len(by_offset)

    n_dup_offsets = 0
    n_conflicting_offsets = 0
    for off, group in by_offset.items():
        if len(group) > 1:
            n_dup_offsets += 1
            sigs = {_row_signature(r) for r in group}
            if len(sigs) > 1:
                n_conflicting_offsets += 1

    ev["n_duplicate_offsets"] = n_dup_offsets
    ev["n_conflicting_duplicate_offsets"] = n_conflicting_offsets
    if n_dup_offsets:
        ev["flag_duplicate_months"] = "true"
    if n_conflicting_offsets:
        ev["flag_conflicting_duplicates"] = "true"

    flags = {k: ev[k] == "true" for k in ev if k.startswith("flag_")}

    # Per-offset observations in outcome window
    offset_obs: dict[int, dict[str, Any]] = {}
    for off in range(OUTCOME_WINDOW_START, OUTCOME_WINDOW_END + 1):
        group = by_offset.get(off, [])
        if not group:
            continue
        sigs = {_row_signature(r) for r in group}
        conflicting = len(group) > 1 and len(sigs) > 1
        statuses = {str(r.get("current_loan_delinquency_status", "") or "") for r in group}
        qualifying = any(_is_qualifying_delinquency(s) for s in statuses)
        has_ra = any(_status_category(s) == "ra" for s in statuses)
        has_xx = any(_status_category(s) == "xx" for s in statuses)
        has_unknown = any(_status_category(s) == "unknown" for s in statuses)
        zb_codes = {
            str(r.get("zero_balance_code", "") or "").strip()
            for r in group
            if str(r.get("zero_balance_code", "") or "").strip()
        }
        has_exit = bool(zb_codes)
        period = str(group[0]["period"])
        for r in group:
            st = str(r.get("current_loan_delinquency_status", "") or "")
            zb = str(r.get("zero_balance_code", "") or "").strip()
            if st == "03" and zb == "03":
                flags["flag_status_03_vs_zb_03"] = True

        eff_issues: set[str] = set()
        for r in group:
            zb = str(r.get("zero_balance_code", "") or "").strip()
            if zb:
                eff_issues.add(
                    _effective_date_assessment(
                        str(r.get("zero_balance_effective_date", "") or ""),
                        str(r["period"]),
                    )
                )

        offset_obs[off] = {
            "period": period,
            "conflicting": conflicting,
            "qualifying": qualifying and not conflicting,
            "qualifying_any": qualifying,
            "has_ra": has_ra,
            "has_xx": has_xx,
            "has_unknown": has_unknown,
            "has_exit": has_exit,
            "zb_codes": zb_codes,
            "eff_issues": eff_issues,
            "statuses": statuses,
        }

        if has_ra:
            flags["flag_special_status_ra"] = True
        if has_xx:
            flags["flag_special_status_xx"] = True
        if has_unknown:
            flags["flag_unknown_status"] = True
        if "missing" in eff_issues:
            flags["flag_missing_effective_date"] = True
        if "inconsistent" in eff_issues:
            flags["flag_inconsistent_effective_date"] = True
        for zb in zb_codes:
            if zb in OTHER_EXIT_CODES:
                flags["flag_other_exit"] = True
            if zb == VOLUNTARY_EXIT_CODE:
                for r in group:
                    if str(r.get("zero_balance_code", "") or "").strip() != VOLUNTARY_EXIT_CODE:
                        continue
                    if (
                        _effective_date_assessment(
                            str(r.get("zero_balance_effective_date", "") or ""),
                            str(r["period"]),
                        )
                        != "ok"
                    ):
                        flags["flag_exit_code_01_unverified"] = True

    # Earliest exit in window (and beyond for post-exit flag)
    exit_offset: int | None = None
    exit_row: dict | None = None
    for off in sorted(by_offset):
        group = by_offset[off]
        for r in group:
            zb = str(r.get("zero_balance_code", "") or "").strip()
            if zb:
                if exit_offset is None or off < exit_offset:
                    exit_offset = off
                    exit_row = r
                break

    if exit_offset is not None and exit_row is not None:
        ev["exit_offset"] = str(exit_offset)
        ev["exit_period"] = str(exit_row["period"])
        ev["exit_code"] = str(exit_row.get("zero_balance_code", "") or "").strip()
        ev["exit_effective_date"] = str(
            exit_row.get("zero_balance_effective_date", "") or ""
        ).strip()
        eff_ok = (
            _effective_date_assessment(ev["exit_effective_date"], ev["exit_period"])
            == "ok"
        )
        if ev["exit_code"] == VOLUNTARY_EXIT_CODE and eff_ok:
            ev["exit_verified_voluntary"] = "true"

    # Post-exit activity (defect code 96 may still receive servicing updates)
    if exit_offset is not None:
        exit_code = str(exit_row.get("zero_balance_code", "") or "").strip() if exit_row else ""
        for off in sorted(by_offset):
            if off <= exit_offset:
                continue
            if off > OUTCOME_WINDOW_END:
                continue
            if exit_code == "96":
                continue
            flags["flag_post_exit_activity"] = True
            break

    # First unambiguous qualifying event in outcome window (calendar order)
    first_event_off: int | None = None
    first_event_period = ""
    first_event_status = ""
    for off in range(OUTCOME_WINDOW_START, OUTCOME_WINDOW_END + 1):
        obs = offset_obs.get(off)
        if obs is None:
            continue
        if not obs["qualifying"]:
            continue
        if exit_offset is not None and off > exit_offset:
            flags["flag_event_after_exit"] = True
            continue
        if exit_offset is not None and off == exit_offset:
            flags["flag_same_month_event_and_exit"] = True
            flags["flag_timing_collision"] = True
            continue
        first_event_off = off
        first_event_period = obs["period"]
        for s in sorted(obs["statuses"]):
            if _is_qualifying_delinquency(s):
                first_event_status = s
                break
        break

    # Events strictly after exit at later offsets
    if exit_offset is not None:
        for off in range(exit_offset + 1, OUTCOME_WINDOW_END + 1):
            obs = offset_obs.get(off)
            if obs and obs["qualifying_any"]:
                flags["flag_event_after_exit"] = True

    if first_event_off is not None:
        ev["first_event_offset"] = str(first_event_off)
        ev["first_event_period"] = first_event_period
        ev["first_event_status"] = first_event_status
        for o in range(OUTCOME_WINDOW_START, first_event_off):
            if o not in offset_obs:
                ev["onset_uncertain"] = "true"

    # Cure after confirmed event
    if first_event_off is not None:
        for off in range(first_event_off + 1, OUTCOME_WINDOW_END + 1):
            obs = offset_obs.get(off)
            if obs is None:
                continue
            if any(_is_cure_status(s) for s in obs["statuses"]):
                flags["flag_cure_after_event"] = True
                break

    # Gap detection toward required history end
    history_end = OUTCOME_WINDOW_END
    if ev["exit_verified_voluntary"] == "true" and exit_offset is not None:
        history_end = min(history_end, exit_offset)

    observed_in_window = set(offset_obs.keys())
    gap_count = 0
    for o in range(OUTCOME_WINDOW_START, history_end + 1):
        if o not in observed_in_window:
            gap_count += 1
    ev["n_gap_offsets"] = gap_count
    if gap_count:
        flags["flag_missing_months"] = "true"

    if not all(o in observed_in_window for o in range(OUTCOME_WINDOW_START, OUTCOME_WINDOW_END + 1)):
        flags["flag_incomplete_through_24"] = True

    def offset_event_free(off: int) -> bool:
        obs = offset_obs.get(off)
        if obs is None:
            return False
        if obs["conflicting"]:
            return False
        if obs["qualifying_any"]:
            return False
        if obs["has_ra"] or obs["has_xx"] or obs["has_unknown"]:
            return False
        if obs["has_exit"] and obs["zb_codes"] - {VOLUNTARY_EXIT_CODE}:
            return False
        return True

    def complete_event_free_range(end_off: int) -> bool:
        for o in range(OUTCOME_WINDOW_START, end_off + 1):
            if o not in observed_in_window:
                return False
            if not offset_event_free(o):
                return False
        return True

    has_confirmed_positive = first_event_off is not None
    clean_negative_blocked = (
        flags["flag_conflicting_duplicates"]
        or flags["flag_same_month_event_and_exit"]
        or flags["flag_timing_collision"]
    )

    can_negative_24 = (
        not has_confirmed_positive
        and not clean_negative_blocked
        and complete_event_free_range(OUTCOME_WINDOW_END)
        and exit_offset is None
        and not flags["flag_special_status_ra"]
        and not flags["flag_special_status_xx"]
        and not flags["flag_unknown_status"]
        and not flags["flag_other_exit"]
    )

    can_negative_early = False
    if (
        not has_confirmed_positive
        and not clean_negative_blocked
        and ev["exit_verified_voluntary"] == "true"
        and exit_offset is not None
        and complete_event_free_range(exit_offset)
        and not flags["flag_post_exit_activity"]
        and not flags["flag_special_status_ra"]
        and not flags["flag_special_status_xx"]
        and not flags["flag_unknown_status"]
    ):
        can_negative_early = True

    if has_confirmed_positive:
        ev["provisional_state"] = "positive"
    elif can_negative_24 or can_negative_early:
        ev["provisional_state"] = "negative"
    else:
        ev["provisional_state"] = "unresolved"

    for key in ev:
        if key.startswith("flag_"):
            ev[key] = "true" if flags.get(key, False) else "false"

    return _finalize_evidence(ev)


def _finalize_evidence(ev: dict[str, Any]) -> dict[str, Any]:
    if ev["provisional_state"] not in FOLLOWUP_STATES:
        ev["provisional_state"] = "unresolved"
    out: dict[str, Any] = {}
    for field in FOLLOWUP_EVIDENCE_FIELDS:
        out[field] = ev.get(field, "")
        if field.startswith("flag_") and out[field] not in ("true", "false"):
            out[field] = "false"
        if field in ("onset_uncertain", "exit_verified_voluntary"):
            if out[field] not in ("true", "false"):
                out[field] = "false"
    return out


def audit_followup(
    index_rows: list[dict],
    followup_rows: list[dict],
    coverage_rows: list[dict],
    *,
    run_id: str,
) -> tuple[list[dict], dict]:
    followup_by_loan: dict[str, list[dict]] = defaultdict(list)
    for row in followup_rows:
        followup_by_loan[str(row["loan_identifier"])].append(row)

    coverage_map: dict[tuple[str, str], int] = {}
    for row in coverage_rows:
        key = (str(row["loan_identifier"]), str(row["entry_month"]))
        coverage_map[key] = int(row["n_followup_rows"])

    evidence_rows: list[dict] = []
    for idx in index_rows:
        loan_id = str(idx["loan_identifier"])
        entry_month = str(idx["entry_month"])
        index_version = str(idx["index_version"])
        loan_rows = [
            r
            for r in followup_by_loan.get(loan_id, [])
            if str(r.get("entry_month", "")) == entry_month
        ]
        n_cov = coverage_map.get((loan_id, entry_month))
        evidence_rows.append(
            classify_followup_loan(
                loan_identifier=loan_id,
                entry_month=entry_month,
                index_version=index_version,
                run_id=run_id,
                rows=loan_rows,
                n_coverage=n_cov,
            )
        )

    summary = summarize_followup(evidence_rows, followup_rows)
    return evidence_rows, summary


def _reason_bucket(ev: dict[str, Any]) -> str:
    state = ev["provisional_state"]
    if ev.get("flag_zero_history") == "true":
        return f"{state}:zero_history"
    if ev.get("flag_same_month_event_and_exit") == "true":
        return f"{state}:same_month_event_exit"
    if ev.get("flag_exit_code_01_unverified") == "true":
        return f"{state}:exit_01_unverified"
    if ev.get("flag_other_exit") == "true":
        return f"{state}:other_exit"
    if ev.get("flag_missing_months") == "true":
        return f"{state}:missing_months"
    if ev.get("flag_conflicting_duplicates") == "true":
        return f"{state}:conflicting_duplicates"
    if state == "negative" and ev.get("exit_verified_voluntary") == "true":
        return "negative:verified_early_payoff"
    if state == "negative":
        return "negative:complete_24"
    if state == "positive":
        return "positive:confirmed_event"
    return f"{state}:other"


def summarize_followup(
    evidence_rows: list[dict],
    followup_rows: list[dict] | None = None,
) -> dict:
    by_state: dict[str, int] = {s: 0 for s in FOLLOWUP_STATES}
    flag_counts: dict[str, int] = defaultdict(int)
    n_zero_history = 0
    total_gap_offsets = 0
    loans_with_gaps = 0
    total_duplicate_offsets = 0
    loans_with_duplicates = 0
    total_conflicting_duplicate_offsets = 0
    loans_with_conflicting = 0
    exit_code_counts: dict[str, int] = defaultdict(int)
    exit_01_verified = 0
    exit_01_unverified = 0
    missing_eff_date_loans = 0
    inconsistent_eff_date_loans = 0
    by_entry_month: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_entry_month_reason: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    by_period_state: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    loan_state: dict[tuple[str, str], str] = {}
    for ev in evidence_rows:
        state = ev["provisional_state"]
        by_state[state] = by_state.get(state, 0) + 1
        entry = ev["entry_month"]
        reason = _reason_bucket(ev)
        by_entry_month[entry][state] += 1
        by_entry_month_reason[entry][reason] += 1
        loan_state[(ev["loan_identifier"], entry)] = state

        if ev.get("flag_zero_history") == "true":
            n_zero_history += 1
        for field in FOLLOWUP_EVIDENCE_FIELDS:
            if field.startswith("flag_") and ev.get(field) == "true":
                flag_counts[field] += 1

        gaps = int(ev.get("n_gap_offsets", 0) or 0)
        total_gap_offsets += gaps
        if gaps:
            loans_with_gaps += 1

        dup = int(ev.get("n_duplicate_offsets", 0) or 0)
        total_duplicate_offsets += dup
        if dup:
            loans_with_duplicates += 1

        conf = int(ev.get("n_conflicting_duplicate_offsets", 0) or 0)
        total_conflicting_duplicate_offsets += conf
        if conf:
            loans_with_conflicting += 1

        code = str(ev.get("exit_code", "") or "").strip()
        if code:
            exit_code_counts[code] += 1
            if code == VOLUNTARY_EXIT_CODE:
                if ev.get("exit_verified_voluntary") == "true":
                    exit_01_verified += 1
                else:
                    exit_01_unverified += 1

        if ev.get("flag_missing_effective_date") == "true":
            missing_eff_date_loans += 1
        if ev.get("flag_inconsistent_effective_date") == "true":
            inconsistent_eff_date_loans += 1

    period_row_counts: dict[str, int] = defaultdict(int)
    periods_before_may_2019 = 0
    periods_from_may_2019 = 0
    if followup_rows:
        for row in followup_rows:
            period = str(row["period"])
            period_row_counts[period] += 1
            key = (str(row["loan_identifier"]), str(row["entry_month"]))
            st = loan_state.get(key, "unresolved")
            by_period_state[period][st] += 1
            pm = parse_iso_month(period)
            if pm < Month(2019, 5):
                periods_before_may_2019 += 1
            else:
                periods_from_may_2019 += 1

    return {
        "n_by_provisional_state": dict(by_state),
        "n_zero_history": n_zero_history,
        "flag_counts": dict(sorted(flag_counts.items())),
        "gap_diagnostics": {
            "total_gap_offsets": total_gap_offsets,
            "loans_with_any_gap": loans_with_gaps,
        },
        "duplicate_diagnostics": {
            "total_duplicate_offsets": total_duplicate_offsets,
            "loans_with_duplicate_offsets": loans_with_duplicates,
            "total_conflicting_duplicate_offsets": total_conflicting_duplicate_offsets,
            "loans_with_conflicting_duplicates": loans_with_conflicting,
        },
        "exit_code_counts": dict(sorted(exit_code_counts.items())),
        "exit_code_01": {
            "verified_voluntary": exit_01_verified,
            "missing_or_inconsistent_date": exit_01_unverified,
        },
        "effective_date_issue_counts": {
            "loans_with_missing_effective_date": missing_eff_date_loans,
            "loans_with_inconsistent_effective_date": inconsistent_eff_date_loans,
        },
        "monthly_by_entry_month_state": {
            k: dict(v) for k, v in sorted(by_entry_month.items())
        },
        "monthly_by_entry_month_reason": {
            k: dict(v) for k, v in sorted(by_entry_month_reason.items())
        },
        "monthly_by_followup_period_state": {
            k: dict(v) for k, v in sorted(by_period_state.items())
        },
        "reporting_discontinuity_may_2019": {
            "note": (
                "Accounting cycle shifted from 16th-to-15th through April 2019 to "
                "calendar month from May 2019; compare follow-up period volumes "
                "around 2019-04 and 2019-05 for cohorts spanning the change."
            ),
            "followup_row_count_before_2019_05": periods_before_may_2019,
            "followup_row_count_from_2019_05_onward": periods_from_may_2019,
        },
        "october_2025_comparability": (
            "Documentation only: October 2025 reporting changes are outside the "
            "authorized extract (latest follow-up through 2020-09) and are not "
            "empirically audited here."
        ),
    }