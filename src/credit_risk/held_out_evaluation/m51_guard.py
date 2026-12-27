"""Reusable M5 dispatch guard. Permissions are derived from the locked calendar.

Every reader callback must pass this guard. Live binding stays disabled.
Logs and errors never include loan identifiers, labels or payloads.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from credit_risk.held_out_evaluation.m51_calendar import (
    RESERVED_MONTHS,
    SCORING_MONTHS,
    assert_plan_table,
    evaluation_requests,
    reject_forged_calendar,
    scoring_requests,
    scoring_role,
    update_schedule,
)
from credit_risk.held_out_evaluation.m51_contract import (
    EVALUATION_CUTOFF,
    GUARD_VERSION,
    LABEL_PURPOSES,
    LAUNCH,
    LIVE_BINDING_ENABLED,
    N_EVALUATION_REQUESTS,
    PREDICTOR_FIELDS,
    PRIMARY_ALIASES,
    PURPOSES,
    STRATEGIES,
    UPDATE_YEARS,
    GuardError,
    canonical_json,
    digest_payload,
    require_alias,
)


def bind_live_reader(*_args: Any, **_kwargs: Any) -> None:
    raise GuardError("live binding is disabled")


@dataclass(frozen=True)
class GuardRequest:
    purpose: str
    run_id: str
    launch: int | None = None
    update_year: int | None = None
    month: str | None = None
    recipe: str | None = None
    cutoff: str | None = None
    role: str | None = None
    arms: tuple[str, ...] = ()
    keys: tuple[str, ...] = ()
    caller_calendar: tuple[dict[str, str], ...] | None = None

    def coarse(self) -> dict[str, Any]:
        return {
            "purpose": self.purpose,
            "launch": self.launch,
            "update_year": self.update_year,
            "month": self.month,
            "recipe": self.recipe,
            "cutoff": self.cutoff,
            "role": self.role,
            "arms": list(self.arms),
            "n_keys": len(self.keys),
        }

    def identity(self) -> str:
        return digest_payload(self.coarse())


@dataclass
class Ledger:
    path: Path | None
    fail_writes: bool = False
    records: list[dict[str, Any]] = field(default_factory=list)
    sequence: int = 0

    def append(
        self,
        *,
        purpose: str,
        request: GuardRequest | None,
        authorization_reference: str,
        status: str,
        reason: str,
    ) -> None:
        if self.fail_writes:
            raise GuardError("ledger write failed")
        self.sequence += 1
        record = {
            "sequence": self.sequence,
            "purpose": purpose,
            "coordinates": None if request is None else request.coarse(),
            "authorization_reference": authorization_reference,
            "status": status,
            "reason": reason,
            "guard_version": GUARD_VERSION,
        }
        blob = canonical_json(record)
        if "SYN-" in blob or "loan_identifier" in blob:
            raise GuardError("ledger record is identifying")
        self.records.append(record)
        if self.path is not None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(blob + "\n")
            except OSError as exc:
                raise GuardError("ledger write failed") from exc

    def replay(self) -> None:
        if self.path is None or not self.path.exists():
            return
        loaded: list[dict[str, Any]] = []
        sequence = 0
        try:
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                loaded.append(record)
                sequence = max(sequence, int(record["sequence"]))
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise GuardError("durable authorization record is unreadable") from exc
        self.records = loaded
        self.sequence = sequence


@dataclass
class Permit:
    purpose: str
    run_id: str
    authorization_reference: str
    expected: tuple[GuardRequest, ...]
    consumed: set[str] = field(default_factory=set)
    closed: bool = False
    failed: bool = False

    def remaining(self) -> int:
        return len(self.expected) - len(self.consumed)


class SyntheticIndex:
    """Authoritative synthetic eligible-key index. Independent of caller lists."""

    def __init__(self, keys_by_month: Mapping[str, Sequence[str]]) -> None:
        self._keys = {
            str(month): tuple(sorted({str(key) for key in keys}))
            for month, keys in keys_by_month.items()
        }

    def keys_for_month(self, month: str) -> tuple[str, ...]:
        if month not in self._keys:
            raise GuardError("authoritative index has no keys for the requested month")
        return self._keys[month]

    def keys_for_months(self, months: Sequence[str]) -> tuple[str, ...]:
        collected: list[str] = []
        for month in months:
            collected.extend(self.keys_for_month(month))
        return tuple(collected)

    def all_keys(self) -> tuple[str, ...]:
        collected: list[str] = []
        for month in sorted(self._keys):
            collected.extend(self._keys[month])
        return tuple(collected)

    def fingerprint(self) -> str:
        return digest_payload({month: list(keys) for month, keys in sorted(self._keys.items())})


def _auth_ref(purpose: str, run_id: str, extra: Mapping[str, Any] | None = None) -> str:
    payload = {"guard": GUARD_VERSION, "purpose": purpose, "run_id": run_id}
    if extra:
        payload.update(dict(extra))
    return digest_payload(payload)


def permitted_requests(
    purpose: str,
    *,
    run_id: str,
    index: SyntheticIndex,
) -> tuple[GuardRequest, ...]:
    assert_plan_table()
    if purpose not in PURPOSES:
        raise GuardError("purpose is not declared")
    if purpose == "structural_validation":
        return (
            GuardRequest(
                purpose=purpose,
                run_id=run_id,
                launch=LAUNCH,
                cutoff=EVALUATION_CUTOFF,
                role="structural",
                keys=index.all_keys(),
            ),
        )
    if purpose == "training":
        rows = []
        for year in UPDATE_YEARS:
            schedule = update_schedule(year)
            rows.append(
                GuardRequest(
                    purpose=purpose,
                    run_id=run_id,
                    launch=LAUNCH,
                    update_year=year,
                    cutoff=schedule.T,
                    role="training",
                    keys=index.keys_for_months(schedule.train_months),
                )
            )
        return tuple(rows)
    if purpose == "calibration":
        rows = []
        for year in UPDATE_YEARS:
            schedule = update_schedule(year)
            rows.append(
                GuardRequest(
                    purpose=purpose,
                    run_id=run_id,
                    launch=LAUNCH,
                    update_year=year,
                    cutoff=schedule.T,
                    role="calibration",
                    arms=("C", "R"),
                    keys=index.keys_for_months(schedule.cal_months),
                )
            )
        return tuple(rows)
    if purpose == "scoring":
        rows = []
        for launch, month, recipe in scoring_requests():
            rows.append(
                GuardRequest(
                    purpose=purpose,
                    run_id=run_id,
                    launch=launch,
                    month=month,
                    recipe=recipe,
                    cutoff=update_schedule(int(month[:4])).T,
                    role=scoring_role(month),
                    arms=STRATEGIES,
                    keys=index.keys_for_month(month),
                )
            )
        return tuple(rows)
    if purpose == "seal_verification":
        return (
            GuardRequest(
                purpose=purpose,
                run_id=run_id,
                launch=LAUNCH,
                cutoff=EVALUATION_CUTOFF,
                role="verification",
                arms=STRATEGIES,
            ),
        )
    rows = []
    for launch, month, recipe in evaluation_requests():
        rows.append(
            GuardRequest(
                purpose="assessment",
                run_id=run_id,
                launch=launch,
                month=month,
                recipe=recipe,
                cutoff=EVALUATION_CUTOFF,
                role="reserved_evaluation",
                arms=STRATEGIES,
                keys=index.keys_for_month(month),
            )
        )
    if len(rows) != N_EVALUATION_REQUESTS:
        raise GuardError("derived evaluation plan is not 108 requests")
    return tuple(rows)


def _match_expected(submitted: GuardRequest, expected: GuardRequest) -> None:
    if submitted.purpose != expected.purpose:
        raise GuardError("request purpose does not match the permit")
    if submitted.run_id != expected.run_id:
        raise GuardError("run identity does not match the permit")
    if submitted.launch != expected.launch:
        raise GuardError("launch is not permitted")
    if submitted.update_year != expected.update_year:
        raise GuardError("update year is not permitted")
    if submitted.month != expected.month:
        raise GuardError("decision month is not permitted")
    if submitted.recipe != expected.recipe:
        raise GuardError("recipe is not permitted")
    if submitted.cutoff != expected.cutoff:
        raise GuardError("cutoff is not permitted")
    if submitted.role != expected.role:
        raise GuardError("role is not permitted")
    if tuple(submitted.arms) != tuple(expected.arms):
        raise GuardError("arm set is not permitted")
    if submitted.keys and tuple(submitted.keys) != tuple(expected.keys):
        raise GuardError("submitted keys do not match the authoritative index")
    if submitted.caller_calendar is not None:
        reject_forged_calendar(submitted.caller_calendar)


def validate_submitted_plan(
    purpose: str,
    requests: Sequence[GuardRequest],
    *,
    run_id: str,
    index: SyntheticIndex,
) -> tuple[GuardRequest, ...]:
    expected = permitted_requests(purpose, run_id=run_id, index=index)
    if not requests:
        raise GuardError("submitted plan is empty")
    if len(requests) != len(expected):
        raise GuardError("submitted plan length does not match the derived plan")
    submitted_ids = [item.identity() for item in requests]
    expected_ids = [item.identity() for item in expected]
    if len(set(submitted_ids)) != len(submitted_ids):
        raise GuardError("submitted plan contains duplicate requests")
    if set(submitted_ids) != set(expected_ids):
        raise GuardError("submitted plan is not equal to the derived permitted set")
    expected_by_id = {item.identity(): item for item in expected}
    for item in requests:
        if item.purpose != purpose:
            raise GuardError("submitted request purpose does not match the plan purpose")
        if item.recipe is not None:
            require_alias(item.recipe)
        if item.launch not in {None, LAUNCH}:
            raise GuardError("submitted launch is not permitted")
        if item.month in SCORING_MONTHS and purpose == "assessment":
            if item.month not in RESERVED_MONTHS:
                raise GuardError("run-in or control month cannot enter assessment")
        _match_expected(item, expected_by_id[item.identity()])
        if item.arms:
            if len(set(item.arms)) != len(item.arms):
                raise GuardError("arm set contains duplicates")
            for arm in item.arms:
                if arm not in STRATEGIES:
                    raise GuardError("arm is not declared")
    return expected


class M51Guard:
    def __init__(
        self,
        *,
        run_id: str,
        index: SyntheticIndex,
        ledger: Ledger,
        phase: str = "m5.1-synthetic",
    ) -> None:
        if LIVE_BINDING_ENABLED:
            raise GuardError("live binding must remain disabled")
        self.run_id = run_id
        self.index = index
        self.ledger = ledger
        self.phase = phase
        self.permits: dict[str, Permit] = {}
        self.session_failed = False
        self.label_callbacks = 0
        self.reader_callbacks = 0
        assert_plan_table()
        self.ledger.replay()
        self._restore_durable_session()

    def _restore_durable_session(self) -> None:
        issued: dict[str, str] = {}
        consumed: dict[str, set[str]] = {}
        failed_purposes: set[str] = set()
        for record in self.ledger.records:
            purpose = str(record.get("purpose") or "")
            status = str(record.get("status") or "")
            if status == "failed":
                self.session_failed = True
                if purpose:
                    failed_purposes.add(purpose)
            if status == "plan_accepted" and purpose:
                issued[purpose] = str(record.get("authorization_reference") or "none")
                consumed.setdefault(purpose, set())
            if status == "authorized" and purpose and record.get("coordinates"):
                consumed.setdefault(purpose, set()).add(digest_payload(record["coordinates"]))
        for purpose, authorization_reference in issued.items():
            expected = permitted_requests(purpose, run_id=self.run_id, index=self.index)
            permit = Permit(
                purpose=purpose,
                run_id=self.run_id,
                authorization_reference=authorization_reference,
                expected=expected,
                consumed=set(consumed.get(purpose, set())),
            )
            if purpose in failed_purposes or self.session_failed:
                permit.failed = True
                permit.closed = True
            elif len(permit.consumed) == len(permit.expected):
                permit.closed = True
            self.permits[purpose] = permit

    def issue_permit(self, purpose: str, requests: Sequence[GuardRequest]) -> Permit:
        if self.session_failed:
            raise GuardError("session is closed after a midstream failure")
        if purpose in self.permits:
            self._deny(purpose, None, "permit already issued")
            raise GuardError("permit restart is rejected")
        try:
            expected = validate_submitted_plan(
                purpose, requests, run_id=self.run_id, index=self.index
            )
        except (GuardError, Exception) as exc:
            reason = str(exc) if isinstance(exc, GuardError) else "plan validation failed"
            self._deny(purpose, None, reason)
            if isinstance(exc, GuardError):
                raise
            raise GuardError(reason) from exc
        permit = Permit(
            purpose=purpose,
            run_id=self.run_id,
            authorization_reference=_auth_ref(purpose, self.run_id, {"phase": self.phase}),
            expected=expected,
        )
        self.permits[purpose] = permit
        self.ledger.append(
            purpose=purpose,
            request=None,
            authorization_reference=permit.authorization_reference,
            status="plan_accepted",
            reason="derived_plan_matched",
        )
        return permit

    def authorize(self, request: GuardRequest, permit: Permit) -> GuardRequest:
        if self.session_failed or permit.failed or permit.closed:
            self._deny(request.purpose, request, "session or permit is closed")
            raise GuardError("session or permit is closed")
        if permit.run_id != self.run_id or request.run_id != self.run_id:
            self._deny(request.purpose, request, "run identity mismatch")
            raise GuardError("run identity mismatch")
        if request.purpose != permit.purpose:
            self._deny(request.purpose, request, "purpose mismatch")
            raise GuardError("purpose mismatch")
        expected = permitted_requests(permit.purpose, run_id=self.run_id, index=self.index)
        expected_by_id = {item.identity(): item for item in expected}
        ident = request.identity()
        if ident not in expected_by_id:
            self._deny(request.purpose, request, "request is not in the derived plan")
            raise GuardError("request is not in the derived plan")
        if ident in permit.consumed:
            self._deny(request.purpose, request, "permit reuse rejected")
            raise GuardError("permit reuse rejected")
        try:
            _match_expected(request, expected_by_id[ident])
        except GuardError as exc:
            self._deny(request.purpose, request, str(exc))
            raise
        permit.consumed.add(ident)
        self.ledger.append(
            purpose=request.purpose,
            request=request,
            authorization_reference=permit.authorization_reference,
            status="authorized",
            reason="dispatch_recheck_passed",
        )
        return expected_by_id[ident]

    def complete(self, request: GuardRequest, permit: Permit) -> None:
        self.ledger.append(
            purpose=request.purpose,
            request=request,
            authorization_reference=permit.authorization_reference,
            status="completed",
            reason="callback_finished",
        )
        if len(permit.consumed) == len(permit.expected):
            permit.closed = True

    def fail(self, request: GuardRequest | None, permit: Permit | None, reason: str) -> None:
        self.session_failed = True
        if permit is not None:
            permit.failed = True
            permit.closed = True
        purpose = "unknown" if request is None else request.purpose
        auth = "none" if permit is None else permit.authorization_reference
        self.ledger.append(
            purpose=purpose,
            request=request,
            authorization_reference=auth,
            status="failed",
            reason=reason,
        )

    def reconcile(self) -> dict[str, Any]:
        summary: dict[str, Any] = {}
        for purpose, permit in self.permits.items():
            attempted = len(permit.consumed)
            completed = sum(
                1
                for record in self.ledger.records
                if record["purpose"] == purpose and record["status"] == "completed"
            )
            denied = sum(
                1
                for record in self.ledger.records
                if record["purpose"] == purpose and record["status"] == "denied"
            )
            summary[purpose] = {
                "expected": len(permit.expected),
                "attempted": attempted,
                "completed": completed,
                "denied": denied,
                "closed": permit.closed,
                "failed": permit.failed,
            }
        return summary

    def note_callback(self, *, labels: bool) -> None:
        self.reader_callbacks += 1
        if labels:
            self.label_callbacks += 1

    def _deny(self, purpose: str, request: GuardRequest | None, reason: str) -> None:
        auth = "none"
        if purpose in self.permits:
            auth = self.permits[purpose].authorization_reference
        self.ledger.append(
            purpose=purpose,
            request=request,
            authorization_reference=auth,
            status="denied",
            reason=reason,
        )


class M51Dispatch:
    """Only path that may invoke a reader callback."""

    def __init__(self, guard: M51Guard, reader: Any) -> None:
        if LIVE_BINDING_ENABLED:
            raise GuardError("live binding is disabled")
        if getattr(reader, "is_live", False):
            raise GuardError("live readers are rejected")
        self.guard = guard
        self.reader = reader

    def open_plan(self, purpose: str, requests: Sequence[GuardRequest]) -> Permit:
        return self.guard.issue_permit(purpose, requests)

    def dispatch(self, request: GuardRequest, permit: Permit) -> Any:
        authorized = self.guard.authorize(request, permit)
        labels = authorized.purpose in LABEL_PURPOSES
        try:
            self.guard.note_callback(labels=labels)
            result = self.reader.handle(authorized)
        except Exception as exc:
            self.guard.fail(authorized, permit, "callback failed")
            if isinstance(exc, GuardError):
                raise
            raise GuardError("callback failed") from exc
        self.guard.complete(authorized, permit)
        return result
