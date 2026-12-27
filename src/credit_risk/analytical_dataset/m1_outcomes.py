"""M1.2 per-loan outcome classification (synthetic-safe).

Interface version ``m1.2-outcome-fn-v1``. Derives ``E`` / ``N`` / ``U`` labels from
permitted follow-up fields only. See ``internal/milestones/m1_2_outcome_interface.md``.

Conservative treatments for recorded ambiguities (neither force ``E`` nor ``N`` without
required evidence):

1. **Identical duplicate rows** — Harmless; merged like a single row. ``flag_duplicate_months``
   is set when multiple rows share an offset.
2. **Conflicting duplicates with a qualifying status on one copy** — The month does not
   confirm an event (``qualifying`` requires non-conflicting evidence). ``U`` unless another
   month confirms ``E`` or a complete negative path exists.
3. **Post-exit servicing after verified code ``01``** — Non-qualifying rows after exit do not
   undo ``N`` or ``E``; qualifying status after exit is ignored per rule 9 (``flag_event_after_exit``).
   No separate post-exit-activity flag is emitted in this interface.
4. **``RA`` / ``XX`` after a confirmed event** — Outcome remains ``E``; overlap flags may still
   be set for later months but do not revoke the confirmed event.
5. **Numeric statuses ``00``–``02`` on an event-free path** — Treated as valid non-event
   evidence for this 90+ endpoint (non-qualifying delinquency codes).
6. **Unpadded or non-two-character numeric tokens** — Not treated as qualifying ``03``–``99``.
   Empty status is unknown and cannot complete a negative.
7. **Verified code ``01`` exit** — Requires every month ``t+1`` … through the exit month to be
   present and event-free; exit month must satisfy the verification rule (parseable effective
   date not after the reporting month). No extra balance conditions beyond the frozen rules.
   A complete event-free horizon through month 24 is a full-horizon negative even when a
   verified code ``01`` exit is recorded at offset 24.
8. **Duplicate-month exit evidence** — Exact copies count as one observation. Stored exit
   fields are taken from the set of reports for the month. A field is stored only when the
   copies support it unambiguously. Differing exit codes leave the code empty. Conflicting
   copies that disagree about whether an exit occurred leave the stored exit tuple empty.
   Source order, code sort and first-nonempty selection are not used. A conflict is never
   treated as proof of no exit or as a verified early payoff. Event timing still uses the
   earliest month with any reported exit code so that a later qualifying status is not
   promoted to ``E`` by the storage rule.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

from credit_risk.core.months import Month, parse_iso_month, parse_yyyymm

OUTCOME_WINDOW_START = 1
OUTCOME_WINDOW_END = 24
HORIZON_OFFSET = 24
AVAILABILITY_OFFSET = 27

PERMITTED_ROW_KEYS = frozenset(
    {
        "index_version",
        "loan_identifier",
        "entry_month",
        "period",
        "months_since_entry",
        "current_loan_delinquency_status",
        "current_actual_upb",
        "zero_balance_code",
        "zero_balance_effective_date",
    }
)

OTHER_EXIT_CODES = frozenset({"02", "03", "09", "15", "16", "96"})
VOLUNTARY_EXIT_CODE = "01"

RETURN_FIELDS = (
    "loan_identifier",
    "decision_month",
    "horizon_end_month",
    "availability_month",
    "outcome_state",
    "binary_label",
    "primary_reason",
    "first_event_month",
    "first_event_offset",
    "first_event_status",
    "exit_month",
    "exit_offset",
    "exit_code",
    "exit_effective_date",
    "early_payoff",
    "onset_uncertain",
    "unresolved_collision",
    "flag_missing_history",
    "flag_duplicate_months",
    "flag_conflicting_duplicates",
    "flag_special_status_ra",
    "flag_special_status_xx",
    "flag_unknown_status",
    "flag_other_exit",
    "flag_unverified_voluntary_exit",
    "flag_missing_effective_date",
    "flag_inconsistent_effective_date",
    "flag_same_month_event_and_exit",
    "flag_event_after_exit",
    "flag_cure_after_event",
    "flag_status_03_vs_exit_03",
    "flag_out_of_window_rows_ignored",
)


class OutcomeValidationError(ValueError):
    """Raised when follow-up input is structurally invalid."""


def classify_loan_outcome(
    *,
    loan_identifier: str,
    decision_month: str,
    followup_rows: Sequence[Mapping[str, str]],
) -> dict:
    loan_id = (loan_identifier or "").strip()
    if not loan_id:
        raise OutcomeValidationError("loan_identifier must be non-blank")

    try:
        entry = parse_iso_month(decision_month)
    except (ValueError, AttributeError) as exc:
        raise OutcomeValidationError("decision_month is not parseable") from exc

    horizon_end = entry.add(HORIZON_OFFSET)
    availability = entry.add(AVAILABILITY_OFFSET)

    flags: dict[str, bool] = {k: False for k in RETURN_FIELDS if k.startswith("flag_")}
    flags["flag_missing_history"] = len(followup_rows) == 0

    if not followup_rows:
        return _finalize_outcome(
            loan_id=loan_id,
            decision_month=decision_month,
            horizon_end=horizon_end,
            availability=availability,
            outcome_state="U",
            primary_reason="missing_history",
            flags=flags,
            first_event_off=None,
            first_event_period="",
            first_event_status="",
            exit_info=None,
            onset_uncertain=False,
            early_payoff=False,
            unresolved_collision=False,
        )

    by_offset: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in followup_rows:
        _validate_row(row, loan_id=loan_id, decision_month=decision_month, entry=entry)
        off = _offset_for_row(entry, row)
        by_offset[off].append(dict(row))
        if off < OUTCOME_WINDOW_START or off > OUTCOME_WINDOW_END:
            flags["flag_out_of_window_rows_ignored"] = True

    for off, group in by_offset.items():
        if len(group) > 1:
            flags["flag_duplicate_months"] = True
            sigs = {_row_signature(r) for r in group}
            if len(sigs) > 1:
                flags["flag_conflicting_duplicates"] = True

    offset_obs = _build_offset_obs(by_offset, flags)

    for obs in offset_obs.values():
        if obs["qualifying_any"] and obs["has_exit"]:
            flags["flag_same_month_event_and_exit"] = True

    exit_timing_off, exit_info = _stored_in_window_exit(by_offset)
    exit_verified_voluntary = bool(exit_info and exit_info["verified_voluntary"])

    first_event_off, first_event_period, first_event_status = _first_confirmed_event(
        offset_obs, exit_timing_off, flags
    )

    onset_uncertain = False
    if first_event_off is not None:
        for o in range(OUTCOME_WINDOW_START, first_event_off):
            if o not in offset_obs:
                onset_uncertain = True
                break

    if first_event_off is not None:
        for off in range(first_event_off + 1, OUTCOME_WINDOW_END + 1):
            obs = offset_obs.get(off)
            if obs is None:
                continue
            if any(_is_cure_status(s) for s in obs["statuses"]):
                flags["flag_cure_after_event"] = True
                break

    observed_in_window = {o for o in offset_obs if OUTCOME_WINDOW_START <= o <= OUTCOME_WINDOW_END}
    history_end = OUTCOME_WINDOW_END
    if exit_verified_voluntary and exit_info is not None:
        history_end = min(history_end, exit_info["offset"])

    gap_in_required = any(
        o not in observed_in_window for o in range(OUTCOME_WINDOW_START, history_end + 1)
    )
    if gap_in_required:
        flags["flag_missing_history"] = True

    collision_without_prior = (
        flags["flag_same_month_event_and_exit"] and first_event_off is None
    )
    unresolved_collision = collision_without_prior

    has_confirmed_positive = first_event_off is not None
    clean_negative_blocked = (
        flags["flag_conflicting_duplicates"] or collision_without_prior
    )

    can_negative_24 = (
        not has_confirmed_positive
        and not clean_negative_blocked
        and _complete_event_free_range(observed_in_window, offset_obs, OUTCOME_WINDOW_END)
        and not flags["flag_special_status_ra"]
        and not flags["flag_special_status_xx"]
        and not flags["flag_unknown_status"]
        and not flags["flag_other_exit"]
    )

    can_negative_early = False
    early_payoff = False
    if (
        not has_confirmed_positive
        and not clean_negative_blocked
        and exit_info is not None
        and exit_info["verified_voluntary"]
        and 1 <= exit_info["offset"] <= 23
        and _complete_event_free_range(
            observed_in_window, offset_obs, exit_info["offset"]
        )
        and not flags["flag_special_status_ra"]
        and not flags["flag_special_status_xx"]
        and not flags["flag_unknown_status"]
    ):
        can_negative_early = True
        early_payoff = True

    if has_confirmed_positive:
        state = "E"
        reason = "confirmed_event"
    elif can_negative_24:
        state = "N"
        reason = "complete_event_free_horizon"
        early_payoff = False
    elif can_negative_early:
        state = "N"
        reason = "verified_early_payoff_or_maturity"
    else:
        state = "U"
        reason = _unresolved_primary_reason(flags, collision_without_prior)

    return _finalize_outcome(
        loan_id=loan_id,
        decision_month=decision_month,
        horizon_end=horizon_end,
        availability=availability,
        outcome_state=state,
        primary_reason=reason,
        flags=flags,
        first_event_off=first_event_off,
        first_event_period=first_event_period,
        first_event_status=first_event_status,
        exit_info=exit_info,
        onset_uncertain=onset_uncertain,
        early_payoff=early_payoff,
        unresolved_collision=unresolved_collision,
    )


def _validate_row(
    row: Mapping[str, str],
    *,
    loan_id: str,
    decision_month: str,
    entry: Month,
) -> None:
    missing = PERMITTED_ROW_KEYS - set(row.keys())
    if missing:
        raise OutcomeValidationError(
            f"follow-up row missing required keys: {sorted(missing)}"
        )
    extra = set(row.keys()) - PERMITTED_ROW_KEYS
    if extra:
        raise OutcomeValidationError(
            f"follow-up row has disallowed keys: {sorted(extra)}"
        )
    if str(row["loan_identifier"]) != loan_id:
        raise OutcomeValidationError("loan_identifier mismatch on follow-up row")
    if str(row["entry_month"]) != decision_month:
        raise OutcomeValidationError("entry_month mismatch on follow-up row")
    try:
        parse_iso_month(str(row["period"]))
    except (ValueError, AttributeError) as exc:
        raise OutcomeValidationError("unparseable period") from exc
    raw_mse = row.get("months_since_entry", "")
    if raw_mse is not None and str(raw_mse).strip() != "":
        try:
            claimed = int(str(raw_mse).strip())
        except ValueError as exc:
            raise OutcomeValidationError("months_since_entry is not an integer") from exc
        period = parse_iso_month(str(row["period"]))
        actual = (period.year - entry.year) * 12 + (period.month - entry.month)
        if claimed != actual:
            raise OutcomeValidationError(
                "months_since_entry inconsistent with period"
            )


def _offset_for_row(entry: Month, row: Mapping[str, str]) -> int:
    raw = row.get("months_since_entry", "")
    if raw is not None and str(raw).strip() != "":
        return int(str(raw).strip())
    period = parse_iso_month(str(row["period"]))
    return (period.year - entry.year) * 12 + (period.month - entry.month)


def _row_signature(row: Mapping[str, str]) -> tuple[str, str, str, str]:
    return (
        str(row.get("current_loan_delinquency_status", "") or ""),
        str(row.get("current_actual_upb", "") or ""),
        str(row.get("zero_balance_code", "") or ""),
        str(row.get("zero_balance_effective_date", "") or ""),
    )


def _is_qualifying_delinquency(status: str) -> bool:
    if len(status) != 2 or not status.isdigit():
        return False
    code = int(status)
    return 3 <= code <= 99


def _is_cure_status(status: str) -> bool:
    if len(status) != 2 or not status.isdigit():
        return False
    return int(status) <= 2


def _status_category(status: str) -> str:
    s = status or ""
    if s == "RA":
        return "ra"
    if s == "XX":
        return "xx"
    if len(s) == 2 and s.isdigit():
        return "numeric"
    return "unknown"


def _effective_date_assessment(effective: str, period_iso: str) -> str:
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


def _build_offset_obs(
    by_offset: dict[int, list[dict[str, str]]],
    flags: dict[str, bool],
) -> dict[int, dict]:
    offset_obs: dict[int, dict] = {}
    for off in range(OUTCOME_WINDOW_START, OUTCOME_WINDOW_END + 1):
        group = by_offset.get(off, [])
        if not group:
            continue
        sigs = {_row_signature(r) for r in group}
        conflicting = len(group) > 1 and len(sigs) > 1
        statuses = {
            str(r.get("current_loan_delinquency_status", "") or "") for r in group
        }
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
                flags["flag_status_03_vs_exit_03"] = True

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
                    if (
                        str(r.get("zero_balance_code", "") or "").strip()
                        != VOLUNTARY_EXIT_CODE
                    ):
                        continue
                    if (
                        _effective_date_assessment(
                            str(r.get("zero_balance_effective_date", "") or ""),
                            str(r["period"]),
                        )
                        != "ok"
                    ):
                        flags["flag_unverified_voluntary_exit"] = True

    return offset_obs


def _row_exit_code(row: Mapping[str, str]) -> str:
    return str(row.get("zero_balance_code", "") or "").strip()


def _row_exit_date(row: Mapping[str, str]) -> str:
    return str(row.get("zero_balance_effective_date", "") or "").strip()


def _group_period(group: list[dict[str, str]]) -> str:
    periods = {str(row["period"]) for row in group}
    if len(periods) != 1:
        return ""
    return next(iter(periods))


def _month_exit_storage(
    group: list[dict[str, str]],
    offset: int,
) -> dict | None:
    """Derive stored exit fields for one loan-month from the set of reports."""
    if not group:
        return None
    identical = len({_row_signature(row) for row in group}) <= 1
    period = _group_period(group)
    if len(group) == 1 or identical:
        row = group[0]
        code = _row_exit_code(row)
        if not code:
            return None
        date = _row_exit_date(row)
        verified = (
            code == VOLUNTARY_EXIT_CODE
            and _effective_date_assessment(date, period) == "ok"
        )
        return {
            "offset": offset,
            "period": period,
            "code": code,
            "effective_date": date,
            "verified_voluntary": verified,
            "disputed": False,
        }

    codes = [_row_exit_code(row) for row in group]
    if not any(codes):
        return None
    if any(code == "" for code in codes):
        return {
            "offset": offset,
            "period": period,
            "code": "",
            "effective_date": "",
            "verified_voluntary": False,
            "disputed": True,
        }

    unique_codes = set(codes)
    dates = {_row_exit_date(row) for row in group}
    code = next(iter(unique_codes)) if len(unique_codes) == 1 else ""
    date = ""
    if len(dates) == 1:
        candidate = next(iter(dates))
        if candidate and _effective_date_assessment(candidate, period) == "ok":
            date = candidate
    verified = code == VOLUNTARY_EXIT_CODE and date != ""
    return {
        "offset": offset,
        "period": period,
        "code": code,
        "effective_date": date,
        "verified_voluntary": verified,
        "disputed": False,
    }


def _earliest_reported_exit_offset(
    by_offset: dict[int, list[dict[str, str]]],
) -> int | None:
    for off in range(OUTCOME_WINDOW_START, OUTCOME_WINDOW_END + 1):
        group = by_offset.get(off, [])
        if any(_row_exit_code(row) for row in group):
            return off
    return None


def _stored_in_window_exit(
    by_offset: dict[int, list[dict[str, str]]],
) -> tuple[int | None, dict | None]:
    """Return event-timing offset and stored exit evidence.

    Timing uses the earliest month with any reported exit code. Storage keeps
    only unambiguously supported fields. A disputed earliest exit leaves the
    stored tuple empty and does not skip ahead to a later clean exit.
    """
    timing_off = _earliest_reported_exit_offset(by_offset)
    if timing_off is None:
        return None, None
    stored = _month_exit_storage(by_offset[timing_off], timing_off)
    if stored is None or stored.get("disputed"):
        return timing_off, None
    return timing_off, stored


def _first_confirmed_event(
    offset_obs: dict[int, dict],
    exit_off: int | None,
    flags: dict[str, bool],
) -> tuple[int | None, str, str]:

    for off in range(OUTCOME_WINDOW_START, OUTCOME_WINDOW_END + 1):
        obs = offset_obs.get(off)
        if obs is None:
            continue
        if not obs["qualifying"]:
            continue
        if exit_off is not None and off > exit_off:
            flags["flag_event_after_exit"] = True
            continue
        if exit_off is not None and off == exit_off:
            continue
        status = ""
        for s in sorted(obs["statuses"]):
            if _is_qualifying_delinquency(s):
                status = s
                break
        return off, obs["period"], status

    if exit_off is not None:
        for off in range(exit_off + 1, OUTCOME_WINDOW_END + 1):
            obs = offset_obs.get(off)
            if obs and obs["qualifying_any"]:
                flags["flag_event_after_exit"] = True

    return None, "", ""


def _offset_event_free(obs: dict) -> bool:
    if obs["conflicting"]:
        return False
    if obs["qualifying_any"]:
        return False
    if obs["has_ra"] or obs["has_xx"] or obs["has_unknown"]:
        return False
    if obs["has_exit"] and obs["zb_codes"] - {VOLUNTARY_EXIT_CODE}:
        return False
    return True


def _complete_event_free_range(
    observed_in_window: set[int],
    offset_obs: dict[int, dict],
    end_off: int,
) -> bool:
    for o in range(OUTCOME_WINDOW_START, end_off + 1):
        if o not in observed_in_window:
            return False
        obs = offset_obs[o]
        if not _offset_event_free(obs):
            return False
    return True


def _unresolved_primary_reason(
    flags: dict[str, bool], collision_without_prior: bool
) -> str:
    if collision_without_prior:
        return "same_month_event_exit"
    if flags["flag_other_exit"]:
        return "other_exit"
    if flags["flag_unverified_voluntary_exit"]:
        return "unverified_voluntary_exit"
    if flags["flag_missing_history"]:
        return "missing_history"
    if flags["flag_conflicting_duplicates"]:
        return "conflicting_duplicates"
    if (
        flags["flag_special_status_ra"]
        or flags["flag_special_status_xx"]
        or flags["flag_unknown_status"]
    ):
        return "special_or_unknown_status"
    return "other"


def _finalize_outcome(
    *,
    loan_id: str,
    decision_month: str,
    horizon_end: Month,
    availability: Month,
    outcome_state: str,
    primary_reason: str,
    flags: dict[str, bool],
    first_event_off: int | None,
    first_event_period: str,
    first_event_status: str,
    exit_info: dict | None,
    onset_uncertain: bool,
    early_payoff: bool,
    unresolved_collision: bool,
) -> dict:
    if outcome_state == "E":
        binary_label = 1
    elif outcome_state == "N":
        binary_label = 0
    else:
        binary_label = None

    if outcome_state != "N":
        early_payoff = False

    out: dict[str, str | int | None] = {
        "loan_identifier": loan_id,
        "decision_month": decision_month,
        "horizon_end_month": horizon_end.iso(),
        "availability_month": availability.iso(),
        "outcome_state": outcome_state,
        "binary_label": binary_label,
        "primary_reason": primary_reason,
        "first_event_month": first_event_period if first_event_off is not None else "",
        "first_event_offset": str(first_event_off) if first_event_off is not None else "",
        "first_event_status": first_event_status,
        "exit_month": exit_info["period"] if exit_info else "",
        "exit_offset": str(exit_info["offset"]) if exit_info else "",
        "exit_code": exit_info["code"] if exit_info else "",
        "exit_effective_date": exit_info["effective_date"] if exit_info else "",
        "early_payoff": "true" if early_payoff else "false",
        "onset_uncertain": "true" if onset_uncertain else "false",
        "unresolved_collision": "true" if unresolved_collision else "false",
    }
    for key in RETURN_FIELDS:
        if key.startswith("flag_"):
            out[key] = "true" if flags.get(key, False) else "false"

    ordered: dict = {k: out[k] for k in RETURN_FIELDS}
    return ordered