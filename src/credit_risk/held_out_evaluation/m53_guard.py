"""M5.3 fail-closed dispatch guard. Logs never include identifiers or payloads."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from credit_risk.held_out_evaluation.m51_calendar import (
    assert_plan_table,
    evaluation_requests,
    scoring_requests,
    update_schedule,
)
from credit_risk.held_out_evaluation.m53_contract import (
    AUTHORIZATION_ID,
    FORBIDDEN_PURPOSES,
    GUARD_VERSION,
    LAUNCH,
    LIVE_REPLAY_ENABLED,
    N_EVALUATION_REQUESTS,
    PRIMARY_ALIASES,
    PROTOCOL_SHA256,
    PURPOSES,
    UPDATE_YEARS,
    IntegrityFailure,
    PermissionDenied,
    canonical_json,
    digest_payload,
)


IDENTIFYING_MARKERS = ("loan_identifier", "F18Q", "F09Q", "SYN-")


@dataclass(frozen=True)
class ReplayPermit:
    purpose: str
    protocol_sha256: str
    amendment_sha256: str
    authorization_identity: str
    destination: str
    live: bool = False

    def identity(self) -> str:
        return digest_payload(
            {
                "purpose": self.purpose,
                "protocol_sha256": self.protocol_sha256,
                "amendment_sha256": self.amendment_sha256,
                "authorization_identity": self.authorization_identity,
                "destination": self.destination,
                "live": self.live,
            }
        )


@dataclass(frozen=True)
class GuardRequest:
    purpose: str
    run_id: str
    launch: int
    update_year: int | None = None
    month: str | None = None
    recipe: str | None = None
    keys: tuple[str, ...] | None = None

    def coarse(self) -> dict[str, Any]:
        return {
            "purpose": self.purpose,
            "run_id": self.run_id,
            "launch": self.launch,
            "update_year": self.update_year,
            "month": self.month,
            "recipe": self.recipe,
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

    def consumed_purposes(self) -> set[str]:
        return {
            str(record.get("purpose"))
            for record in self.records
            if record.get("status") in {"authorized", "completed", "plan_accepted"}
        }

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


class M53Guard:
    def __init__(
        self,
        *,
        run_id: str,
        destination: Path,
        ledger: Ledger,
        allow_live: bool = False,
    ) -> None:
        if LIVE_REPLAY_ENABLED:
            raise PermissionDenied("global live replay flag must remain disabled")
        self.run_id = run_id
        self.destination = destination
        self.ledger = ledger
        self.allow_live = allow_live
        self.lock = FileLock(destination / "session.lock")
        self.permit: ReplayPermit | None = None
        self.session_failed = False
        self.consumed = False
        self.pins_verified = False
        self.open_purposes: set[str] = set()
        self.completed_purposes: set[str] = set()
        self.consumed_requests: set[str] = set()
        self.call_chain: list[str] = []
        self.logical_requests = 0
        self.physical_opens = 0
        self.ledger.replay()
        if any(record.get("status") in {"authorized", "completed"} for record in self.ledger.records):
            self.consumed = True

    def _deny(self, reason: str) -> None:
        self.ledger.append(
            purpose="guard",
            authorization_reference=self.run_id,
            permit_identity="" if self.permit is None else self.permit.identity(),
            status="denied",
            reason=reason,
        )

    def authorize(self, permit: ReplayPermit | None) -> ReplayPermit:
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
                self._deny("live replay access is disabled")
                raise PermissionDenied("live replay access is disabled")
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
            reason="replay_permit_matched",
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
        validate_submitted_plan(purpose, requests, run_id=self.run_id)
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
            {"purpose": request.purpose, "n": _plan_size(request.purpose), "run_id": self.run_id}
        )
        if plan_token != expected:
            raise PermissionDenied("plan token does not match the open purpose")
        self.consumed_requests.add(identity)
        self.logical_requests += 1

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
        self.ledger.append(
            purpose="guard",
            authorization_reference=self.run_id,
            permit_identity="" if self.permit is None else self.permit.identity(),
            status="failed",
            reason=reason,
            failure_class="integrity" if integrity else "permission",
        )
        self.lock.release()

    def complete(self) -> None:
        self.ledger.append(
            purpose="identity",
            authorization_reference=self.run_id,
            permit_identity="" if self.permit is None else self.permit.identity(),
            status="completed",
            reason="replay_finished",
            n_logical=self.logical_requests,
            n_physical=self.physical_opens,
        )
        self.lock.release()

    def release(self) -> None:
        self.lock.release()


def _plan_size(purpose: str) -> int:
    if purpose == "training":
        return 5
    if purpose == "calibration":
        return 5
    if purpose == "scoring":
        return 180
    if purpose in {"identity", "eligibility_rebuild", "seal_verification"}:
        return 1
    raise PermissionDenied("purpose is not authorized")


def permitted_requests(purpose: str, *, run_id: str) -> tuple[GuardRequest, ...]:
    assert_plan_table()
    if purpose in FORBIDDEN_PURPOSES:
        raise PermissionDenied("purpose is not authorized")
    if purpose == "training":
        return tuple(
            GuardRequest(purpose="training", run_id=run_id, launch=LAUNCH, update_year=year)
            for year in UPDATE_YEARS
        )
    if purpose == "calibration":
        return tuple(
            GuardRequest(purpose="calibration", run_id=run_id, launch=LAUNCH, update_year=year)
            for year in UPDATE_YEARS
        )
    if purpose == "scoring":
        rows = []
        for month, recipe in ((month, recipe) for month in _scoring_months() for recipe in PRIMARY_ALIASES):
            rows.append(
                GuardRequest(
                    purpose="scoring",
                    run_id=run_id,
                    launch=LAUNCH,
                    month=month,
                    recipe=recipe,
                    update_year=int(month[:4]),
                )
            )
        if len(rows) != 180:
            raise IntegrityFailure("scoring plan is not 180 partitions")
        return tuple(rows)
    if purpose in {"identity", "eligibility_rebuild", "seal_verification"}:
        return (GuardRequest(purpose=purpose, run_id=run_id, launch=LAUNCH),)
    raise PermissionDenied("purpose is not authorized")


def _scoring_months() -> tuple[str, ...]:
    from credit_risk.held_out_evaluation.m51_calendar import SCORING_MONTHS

    return SCORING_MONTHS


def validate_submitted_plan(purpose: str, requests: Sequence[GuardRequest], *, run_id: str) -> None:
    expected = permitted_requests(purpose, run_id=run_id)
    if len(requests) != len(expected):
        raise PermissionDenied("submitted plan length does not match the authorized plan")
    observed = [item.coarse() for item in requests]
    wanted = [item.coarse() for item in expected]
    if observed != wanted:
        raise PermissionDenied("submitted plan does not match the authorized plan")
    if any(item.recipe not in {None, *PRIMARY_ALIASES} for item in requests):
        raise PermissionDenied("recipe is not a locked primary alias")
    if any(item.launch != LAUNCH for item in requests):
        raise PermissionDenied("launch is not the locked 2019 launch")
    if purpose == "training":
        for year, request in zip(UPDATE_YEARS, requests, strict=True):
            schedule = update_schedule(year)
            if request.update_year != year or schedule.train_end < schedule.train_start:
                raise PermissionDenied("training window is not authorized")


def inert_assessment_plan(*, run_id: str) -> tuple[dict[str, Any], ...]:
    rows = []
    for launch, month, recipe in evaluation_requests():
        rows.append(
            {
                "purpose": "assessment",
                "run_id": run_id,
                "launch": launch,
                "month": month,
                "recipe": recipe,
                "invoked": False,
            }
        )
    if len(rows) != N_EVALUATION_REQUESTS:
        raise IntegrityFailure("assessment plan is not 108 requests")
    return tuple(rows)


def expected_permit(
    *,
    authorization_identity: str,
    destination: str,
    amendment_sha256: str,
    live: bool = False,
    purpose: str = "identity",
) -> ReplayPermit:
    from credit_risk.held_out_evaluation.m53_contract import AMENDMENT_SHA256

    return ReplayPermit(
        purpose=purpose,
        protocol_sha256=PROTOCOL_SHA256,
        amendment_sha256=amendment_sha256 or AMENDMENT_SHA256,
        authorization_identity=authorization_identity,
        destination=destination,
        live=live,
    )


_ = scoring_requests
