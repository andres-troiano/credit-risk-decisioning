"""M5.4 fail-closed one-use evaluation guard. Logs never include identifiers."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from credit_risk.held_out_evaluation.m51_calendar import RESERVED_MONTHS, evaluation_requests, is_mature_at
from credit_risk.held_out_evaluation.m54_contract import (
    AUTHORIZATION_ID,
    EVALUATION_CUTOFF,
    FORBIDDEN_PURPOSES,
    GUARD_VERSION,
    IDENTIFYING_MARKERS,
    LAUNCH,
    LIVE_EVALUATION_ENABLED,
    N_EVALUATION_REQUESTS,
    PRIMARY_ALIASES,
    PROTOCOL_SHA256,
    PURPOSES,
    IntegrityFailure,
    PermissionDenied,
    canonical_json,
    digest_payload,
)


@dataclass(frozen=True)
class EvaluationPermit:
    purpose: str
    protocol_sha256: str
    amendment_sha256: str
    authorization_identity: str
    destination: str
    inventory_digest: str
    request_plan_digest: str
    live: bool = False

    def identity(self) -> str:
        return digest_payload(
            {
                "purpose": self.purpose,
                "protocol_sha256": self.protocol_sha256,
                "amendment_sha256": self.amendment_sha256,
                "authorization_identity": self.authorization_identity,
                "destination": self.destination,
                "inventory_digest": self.inventory_digest,
                "request_plan_digest": self.request_plan_digest,
                "live": self.live,
            }
        )


@dataclass(frozen=True)
class GuardRequest:
    purpose: str
    run_id: str
    launch: int
    month: str | None = None
    recipe: str | None = None
    cutoff: str | None = None
    arms: tuple[str, ...] = ()
    keys: tuple[str, ...] | None = None

    def coarse(self) -> dict[str, Any]:
        return {
            "purpose": self.purpose,
            "run_id": self.run_id,
            "launch": self.launch,
            "month": self.month,
            "recipe": self.recipe,
            "cutoff": self.cutoff,
            "arms": list(self.arms),
            "n_keys": None if self.keys is None else len(self.keys),
        }


class FileLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._fd: int | None = None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            raise PermissionDenied("concurrent reuse is rejected") from exc
        self._fd = fd

    def release(self) -> None:
        if self._fd is None:
            return
        try:
            import fcntl

            fcntl.flock(self._fd, fcntl.LOCK_UN)
        finally:
            os.close(self._fd)
            self._fd = None


@dataclass
class Ledger:
    path: Path
    fail_writes: bool = False
    records: list[dict[str, Any]] = field(default_factory=list)
    sequence: int = 0

    def replay(self) -> None:
        if not self.path.exists():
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
            raise IntegrityFailure("durable authorization record is unreadable") from exc
        self.records = loaded
        self.sequence = sequence

    def append(self, **payload: Any) -> None:
        if self.fail_writes:
            raise PermissionDenied("ledger write failed")
        self.sequence += 1
        record = {"sequence": self.sequence, "guard_version": GUARD_VERSION, **payload}
        blob = canonical_json(record)
        if any(marker in blob for marker in IDENTIFYING_MARKERS):
            raise PermissionDenied("ledger record is identifying")
        self.records.append(record)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(blob + "\n")
        except OSError as exc:
            raise PermissionDenied("ledger write failed") from exc


def assessment_plan(*, run_id: str) -> tuple[GuardRequest, ...]:
    requests = []
    for launch, month, recipe in evaluation_requests():
        requests.append(
            GuardRequest(
                purpose="assessment",
                run_id=run_id,
                launch=launch,
                month=month,
                recipe=recipe,
                cutoff=EVALUATION_CUTOFF,
                arms=("F", "C", "R"),
            )
        )
    if len(requests) != N_EVALUATION_REQUESTS:
        raise IntegrityFailure("assessment plan is not 108 requests")
    return tuple(requests)


def request_plan_digest(requests: Sequence[GuardRequest]) -> str:
    rows = []
    for item in requests:
        coarse = item.coarse()
        coarse.pop("n_keys", None)
        rows.append(coarse)
    return digest_payload(rows)


def validate_assessment_plan(
    requests: Sequence[GuardRequest],
    *,
    run_id: str,
    monthly_keys: dict[str, tuple[str, ...]] | None = None,
) -> str:
    expected = assessment_plan(run_id=run_id)
    if len(requests) != len(expected):
        raise PermissionDenied("assessment plan length is not exact")
    seen: set[tuple[int, str, str]] = set()
    for got, want in zip(requests, expected, strict=True):
        if got.purpose != "assessment":
            raise PermissionDenied("assessment purpose is required")
        if got.run_id != run_id:
            raise PermissionDenied("assessment run identity mismatch")
        if got.launch != LAUNCH:
            raise PermissionDenied("assessment launch is not the locked 2019 launch")
        if got.month not in RESERVED_MONTHS:
            raise PermissionDenied("run-in or out-of-range assessment month is rejected")
        if got.recipe not in PRIMARY_ALIASES:
            raise PermissionDenied("assessment recipe is not a locked primary alias")
        if got.cutoff != EVALUATION_CUTOFF:
            raise PermissionDenied("assessment cutoff is not March 2026")
        if tuple(got.arms) != ("F", "C", "R"):
            raise PermissionDenied("assessment arms are not F/C/R together")
        if got.month is None or not is_mature_at(got.month, EVALUATION_CUTOFF):
            raise PermissionDenied("assessment month is immature at the cutoff")
        key = (got.launch, str(got.month), str(got.recipe))
        if key in seen:
            raise PermissionDenied("duplicate assessment request is rejected")
        seen.add(key)
        if (got.launch, got.month, got.recipe) != (want.launch, want.month, want.recipe):
            raise PermissionDenied("submitted assessment sequence does not match the inert plan")
        if monthly_keys is not None:
            expected_keys = monthly_keys.get(str(got.month))
            if expected_keys is None:
                raise PermissionDenied("assessment month is missing from the eligible inventory")
            if got.keys is not None and tuple(got.keys) != tuple(expected_keys):
                raise PermissionDenied("assessment keys do not match the eligible inventory")
    if seen != {(item.launch, str(item.month), str(item.recipe)) for item in expected}:
        raise PermissionDenied("assessment plan set is incomplete")
    return request_plan_digest(requests)


class M54Guard:
    def __init__(
        self,
        *,
        run_id: str,
        destination: Path,
        ledger: Ledger,
        allow_live: bool = False,
    ) -> None:
        if LIVE_EVALUATION_ENABLED:
            raise PermissionDenied("global live evaluation flag must remain disabled")
        self.run_id = run_id
        self.destination = destination
        self.ledger = ledger
        self.allow_live = allow_live
        self.lock = FileLock(destination / "session.lock")
        self.permit: EvaluationPermit | None = None
        self.session_failed = False
        self.consumed = False
        self.pins_verified = False
        self.opening_recorded = False
        self.open_purposes: set[str] = set()
        self.completed_purposes: set[str] = set()
        self.consumed_requests: set[str] = set()
        self.call_chain: list[str] = []
        self.logical_requests = 0
        self.physical_opens = 0
        self.outcome_decodes = 0
        self.ledger.replay()
        if any(record.get("status") in {"authorized", "completed", "opened"} for record in self.ledger.records):
            self.consumed = True

    def _deny(self, reason: str) -> None:
        self.ledger.append(
            purpose="guard",
            authorization_reference=self.run_id,
            permit_identity="" if self.permit is None else self.permit.identity(),
            status="denied",
            reason=reason,
        )

    def authorize(self, permit: EvaluationPermit | None) -> EvaluationPermit:
        if permit is None:
            self._deny("missing permit")
            raise PermissionDenied("missing permit")
        if self.session_failed:
            self._deny("session is closed after failure")
            raise PermissionDenied("session is closed after failure")
        if self.consumed:
            self._deny("permit restart is rejected")
            raise PermissionDenied("permit restart is rejected")
        if permit.live:
            if not self.allow_live:
                self._deny("live evaluation access is disabled")
                raise PermissionDenied("live evaluation access is disabled")
            if permit.authorization_identity != AUTHORIZATION_ID:
                self._deny("authorization identity mismatch")
                raise PermissionDenied("authorization identity mismatch")
        if permit.protocol_sha256 != PROTOCOL_SHA256:
            self._deny("protocol identity does not match the accepted digest")
            raise PermissionDenied("protocol identity does not match the accepted digest")
        if permit.destination != str(self.destination):
            self._deny("output path is not approved")
            raise PermissionDenied("output path is not approved")
        if permit.authorization_identity != self.run_id:
            self._deny("authorization identity mismatch")
            raise PermissionDenied("authorization identity mismatch")
        self.lock.acquire()
        self.permit = permit
        self.consumed = True
        self.call_chain.append("authorize")
        self.ledger.append(
            purpose="identity",
            authorization_reference=permit.authorization_identity,
            permit_identity=permit.identity(),
            status="authorized",
            reason="evaluation_permit_matched",
        )
        return permit

    def mark_pins_verified(self) -> None:
        self.pins_verified = True
        self.call_chain.append("pins_verified")

    def authorize_operation(self, operation: str) -> None:
        if self.permit is None or self.session_failed:
            self._deny("operation attempted before authorization")
            raise PermissionDenied("operation attempted before authorization")
        if operation in FORBIDDEN_PURPOSES:
            self._deny("forbidden capability requested")
            raise PermissionDenied("forbidden capability requested")
        self.call_chain.append(operation)

    def authorize_open(self, source_name: str, member: str) -> None:
        if not self.pins_verified:
            raise PermissionDenied("member open attempted before pin verification")
        if self.permit is None or self.session_failed:
            raise PermissionDenied("member open attempted before authorization")
        self.physical_opens += 1
        self.call_chain.append("open_member")
        _ = source_name
        _ = member

    def open_plan(self, purpose: str, requests: Sequence[GuardRequest]) -> str:
        if self.permit is None or self.session_failed:
            raise PermissionDenied("plan opened before authorization")
        if purpose in FORBIDDEN_PURPOSES or purpose not in PURPOSES:
            self._deny("purpose is not authorized")
            raise PermissionDenied("purpose is not authorized")
        if purpose in self.open_purposes or purpose in self.completed_purposes:
            self._deny("purpose restart is rejected")
            raise PermissionDenied("purpose restart is rejected")
        if purpose == "assessment":
            if not self.opening_recorded:
                raise PermissionDenied("assessment plan cannot open before the irreversible opening")
            validate_assessment_plan(requests, run_id=self.run_id)
        self.open_purposes.add(purpose)
        token = digest_payload({"purpose": purpose, "n": len(requests), "run_id": self.run_id})
        self.ledger.append(
            purpose=purpose,
            authorization_reference=self.run_id,
            permit_identity=self.permit.identity(),
            status="plan_accepted",
            reason="full_plan_validated",
            n_requests=len(requests),
        )
        return token

    def consume_request(self, request: GuardRequest, plan_token: str) -> None:
        if self.session_failed:
            raise PermissionDenied("session is closed after failure")
        if request.purpose not in self.open_purposes:
            raise PermissionDenied("request purpose is not open")
        identity = digest_payload(request.coarse())
        if identity in self.consumed_requests:
            raise PermissionDenied("duplicate request consumption is rejected")
        expected = digest_payload(
            {"purpose": request.purpose, "n": N_EVALUATION_REQUESTS if request.purpose == "assessment" else 1, "run_id": self.run_id}
        )
        if request.purpose == "assessment" and plan_token != expected:
            raise PermissionDenied("plan token does not match the open purpose")
        self.consumed_requests.add(identity)
        self.logical_requests += 1

    def record_opening(self) -> None:
        if self.permit is None or self.session_failed:
            raise PermissionDenied("opening recorded before authorization")
        if self.opening_recorded:
            raise PermissionDenied("opening reuse is rejected")
        self.opening_recorded = True
        self.ledger.append(
            purpose="assessment",
            authorization_reference=self.run_id,
            permit_identity=self.permit.identity(),
            status="opened",
            reason="irreversible_opening_recorded",
        )

    def note_outcome_decode(self) -> None:
        if not self.opening_recorded:
            raise PermissionDenied("outcome decode attempted before the irreversible opening")
        self.outcome_decodes += 1

    def complete_purpose(self, purpose: str) -> None:
        self.open_purposes.discard(purpose)
        self.completed_purposes.add(purpose)
        self.ledger.append(
            purpose=purpose,
            authorization_reference=self.run_id,
            permit_identity="" if self.permit is None else self.permit.identity(),
            status="completed",
            reason="purpose_finished",
        )

    def fail(self, reason: str, *, integrity: bool) -> None:
        self.session_failed = True
        try:
            self.ledger.append(
                purpose="guard",
                authorization_reference=self.run_id,
                permit_identity="" if self.permit is None else self.permit.identity(),
                status="failed",
                reason=reason,
                failure_class="integrity" if integrity else "permission",
            )
        finally:
            self.lock.release()

    def complete(self) -> None:
        self.ledger.append(
            purpose="identity",
            authorization_reference=self.run_id,
            permit_identity="" if self.permit is None else self.permit.identity(),
            status="completed",
            reason="evaluation_finished",
            n_logical=self.logical_requests,
            n_physical=self.physical_opens,
            n_outcome_decodes=self.outcome_decodes,
        )
        self.lock.release()

    def release(self) -> None:
        self.lock.release()


def expected_permit(
    *,
    run_id: str,
    destination: Path,
    inventory_digest: str,
    request_plan_digest: str,
    amendment_sha256: str,
    live: bool,
    purpose: str = "assessment",
) -> EvaluationPermit:
    return EvaluationPermit(
        purpose=purpose,
        protocol_sha256=PROTOCOL_SHA256,
        amendment_sha256=amendment_sha256,
        authorization_identity=run_id,
        destination=str(destination),
        inventory_digest=inventory_digest,
        request_plan_digest=request_plan_digest,
        live=live,
    )
