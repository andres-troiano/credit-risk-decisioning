"""M5.2 structural guard. No archive open occurs before authorization."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from credit_risk.held_out_evaluation.m52_contract import (
    AUTHORIZED_RUN_ID,
    FORBIDDEN_CAPABILITIES,
    GUARD_VERSION,
    LIVE_STRUCTURAL_ENABLED,
    OPERATIONS,
    PROTOCOL_SHA256,
    PURPOSE,
    IntegrityFailure,
    PermissionDenied,
    canonical_json,
    digest_payload,
    locked_dates,
    required_members,
    required_sources,
)


@dataclass(frozen=True)
class StructuralPermit:
    purpose: str
    protocol_sha256: str
    authorization_identity: str
    sources: tuple[str, ...]
    members: tuple[str, ...]
    operations: tuple[str, ...]
    field_projection: tuple[str, ...]
    dates: tuple[tuple[str, str], ...]
    output_scope: str
    destination: str
    live: bool = False
    archive_pins: tuple[tuple[str, str], ...] = ()

    def identity(self) -> str:
        return digest_payload(
            {
                "purpose": self.purpose,
                "protocol_sha256": self.protocol_sha256,
                "authorization_identity": self.authorization_identity,
                "sources": list(self.sources),
                "members": list(self.members),
                "operations": list(self.operations),
                "field_projection": list(self.field_projection),
                "dates": [list(item) for item in self.dates],
                "output_scope": self.output_scope,
                "destination": self.destination,
                "live": self.live,
                "archive_pins": [list(item) for item in self.archive_pins],
            }
        )

    def pin_map(self) -> dict[str, str]:
        return {name: digest for name, digest in self.archive_pins}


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
        record = {
            "sequence": self.sequence,
            "guard_version": GUARD_VERSION,
            **payload,
        }
        blob = canonical_json(record)
        if "loan_identifier" in blob or "F18Q" in blob or "F09Q" in blob or "SYN-" in blob:
            raise PermissionDenied("ledger record is identifying")
        self.records.append(record)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(blob + "\n")
        except OSError as exc:
            raise PermissionDenied("ledger write failed") from exc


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


def expected_permit(
    *,
    authorization_identity: str,
    destination: str,
    field_projection: Sequence[str],
    live: bool = False,
    archive_pins: Mapping[str, str] | None = None,
) -> StructuralPermit:
    dates = tuple(sorted(locked_dates().items()))
    pins = tuple(sorted((archive_pins or {}).items()))
    return StructuralPermit(
        purpose=PURPOSE,
        protocol_sha256=PROTOCOL_SHA256,
        authorization_identity=authorization_identity,
        sources=required_sources(),
        members=required_members(),
        operations=OPERATIONS,
        field_projection=tuple(field_projection),
        dates=dates,
        output_scope="restricted_structural",
        destination=destination,
        live=live,
        archive_pins=pins,
    )


class M52Guard:
    def __init__(
        self,
        *,
        ledger: Ledger,
        lock: FileLock,
        destination: Path,
        allow_live_binding: bool = False,
    ) -> None:
        if LIVE_STRUCTURAL_ENABLED:
            raise PermissionDenied("live structural binding must remain disabled")
        self.ledger = ledger
        self.lock = lock
        self.destination = destination
        self.allow_live_binding = allow_live_binding
        self.permit: StructuralPermit | None = None
        self.consumed = False
        self.session_failed = False
        self.opens = 0
        self.pins_verified = False
        self.call_chain: list[str] = []
        self.ledger.replay()
        self._restore()

    def _restore(self) -> None:
        for record in self.ledger.records:
            if record.get("status") == "failed":
                self.session_failed = True
            if record.get("status") in {"authorized", "completed"}:
                self.consumed = True

    def _record(self, step: str) -> None:
        self.call_chain.append(step)

    def authorize(self, permit: StructuralPermit | None, expected: StructuralPermit) -> StructuralPermit:
        if permit is None:
            self._deny("missing permit")
            raise PermissionDenied("missing permit")
        if self.session_failed:
            self._deny("session is closed after failure")
            raise PermissionDenied("session is closed after failure")
        if self.consumed:
            self._deny("permit restart is rejected")
            raise PermissionDenied("permit restart is rejected")
        if LIVE_STRUCTURAL_ENABLED:
            self._deny("live structural access is disabled")
            raise PermissionDenied("live structural access is disabled")
        if permit.live:
            if not self.allow_live_binding:
                self._deny("live structural access is disabled")
                raise PermissionDenied("live structural access is disabled")
            if permit.authorization_identity != AUTHORIZED_RUN_ID:
                self._deny("authorization identity mismatch")
                raise PermissionDenied("authorization identity mismatch")
        if permit.purpose != PURPOSE or expected.purpose != PURPOSE:
            self._deny("purpose is not structural_validation")
            raise PermissionDenied("purpose is not structural_validation")
        if permit.protocol_sha256 != PROTOCOL_SHA256:
            self._deny("protocol identity does not match the accepted digest")
            raise PermissionDenied("protocol identity does not match the accepted digest")
        if permit.authorization_identity != expected.authorization_identity:
            self._deny("authorization identity mismatch")
            raise PermissionDenied("authorization identity mismatch")
        if tuple(permit.sources) != tuple(expected.sources):
            self._deny("source list does not match the authorized set")
            raise PermissionDenied("source list does not match the authorized set")
        if tuple(permit.members) != tuple(expected.members):
            self._deny("member list does not match the authorized set")
            raise PermissionDenied("member list does not match the authorized set")
        if tuple(permit.operations) != tuple(expected.operations):
            self._deny("operation list does not match the authorized set")
            raise PermissionDenied("operation list does not match the authorized set")
        if tuple(permit.field_projection) != tuple(expected.field_projection):
            self._deny("field projection does not match the authorized set")
            raise PermissionDenied("field projection does not match the authorized set")
        if tuple(permit.dates) != tuple(expected.dates):
            self._deny("dates do not match the locked calendar")
            raise PermissionDenied("dates do not match the locked calendar")
        if permit.output_scope != expected.output_scope:
            self._deny("output scope is not approved")
            raise PermissionDenied("output scope is not approved")
        if permit.destination != expected.destination or permit.destination != str(self.destination):
            self._deny("output path is not approved")
            raise PermissionDenied("output path is not approved")
        if bool(permit.live) != bool(expected.live):
            self._deny("live binding does not match the structural plan")
            raise PermissionDenied("live binding does not match the structural plan")
        if tuple(permit.archive_pins) != tuple(expected.archive_pins):
            self._deny("archive pins do not match the authorized set")
            raise PermissionDenied("archive pins do not match the authorized set")
        if any(name in FORBIDDEN_CAPABILITIES for name in permit.operations):
            self._deny("forbidden capability requested")
            raise PermissionDenied("forbidden capability requested")
        if any(name not in OPERATIONS for name in permit.operations):
            self._deny("operation list does not match the authorized set")
            raise PermissionDenied("operation list does not match the authorized set")
        self.lock.acquire()
        self.permit = permit
        self.consumed = True
        self._record("authorize")
        self.ledger.append(
            purpose=PURPOSE,
            authorization_reference=permit.authorization_identity,
            permit_identity=permit.identity(),
            status="authorized",
            reason="structural_permit_matched",
            n_sources=len(permit.sources),
        )
        return permit

    def authorize_operation(self, operation: str) -> None:
        if self.permit is None or self.session_failed:
            self._deny("operation attempted before authorization")
            raise PermissionDenied("operation attempted before authorization")
        if operation not in self.permit.operations:
            self._deny("unexpected operation")
            raise PermissionDenied("unexpected operation")
        self._record(operation)

    def authorize_hash(self, source_name: str) -> None:
        self.authorize_operation("hash_archives_opaque")
        if source_name not in self.permit.sources:  # type: ignore[union-attr]
            self._deny("unexpected source or member")
            raise PermissionDenied("unexpected source or member")

    def mark_pins_verified(self) -> None:
        self.pins_verified = True
        self._record("pins_verified")

    def authorize_open(self, source_name: str, member: str) -> None:
        if self.permit is None or self.session_failed:
            self._deny("open attempted before authorization")
            raise PermissionDenied("open attempted before authorization")
        if not self.pins_verified:
            self._deny("member open attempted before pin verification")
            raise PermissionDenied("member open attempted before pin verification")
        if source_name not in self.permit.sources or member not in self.permit.members:
            self._deny("unexpected source or member")
            raise PermissionDenied("unexpected source or member")
        self.opens += 1
        self._record("open_authorized_archives")

    def complete(self) -> None:
        if self.permit is None:
            raise PermissionDenied("completion without authorization")
        self.ledger.append(
            purpose=PURPOSE,
            authorization_reference=self.permit.authorization_identity,
            permit_identity=self.permit.identity(),
            status="completed",
            reason="structural_validation_finished",
            n_opens=self.opens,
        )
        self.lock.release()

    def fail(self, reason: str, *, integrity: bool = False) -> None:
        self.session_failed = True
        auth = "none" if self.permit is None else self.permit.authorization_identity
        ident = "none" if self.permit is None else self.permit.identity()
        try:
            self.ledger.append(
                purpose=PURPOSE,
                authorization_reference=auth,
                permit_identity=ident,
                status="failed",
                reason=reason,
                failure_class="integrity" if integrity else "permission",
            )
        finally:
            self.lock.release()

    def _deny(self, reason: str) -> None:
        try:
            self.ledger.append(
                purpose=PURPOSE,
                authorization_reference="none",
                permit_identity="none",
                status="denied",
                reason=reason,
                failure_class="permission",
            )
        except PermissionDenied:
            raise
