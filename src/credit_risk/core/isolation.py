"""Archive access gate. Reserved vintages stay at metadata level."""

from __future__ import annotations

import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from credit_risk.core.access import DEVELOPMENT_ARCHIVE_MAX_YEAR, RESERVED_ARCHIVE_MIN_YEAR


class IsolationError(Exception):
    """Raised when a reserved or ambiguous archive would be opened."""


def vintage_from_sample_name(path: Path) -> int | None:
    name = path.name
    if name.startswith("sample_") and name.endswith(".zip"):
        year = name[len("sample_") : -len(".zip")]
        if year.isdigit():
            return int(year)
    return None


class ArchiveGate:
    """Tracks member opens and refuses reserved sample archives."""

    def __init__(self, *, allow_development_reads: bool) -> None:
        self.allow_development_reads = allow_development_reads
        self.opened_members: list[tuple[int, str]] = []
        self.metadata_only_archives: list[int] = []

    def inspect_metadata(self, zip_path: Path) -> zipfile.ZipFile:
        year = vintage_from_sample_name(zip_path)
        if year is not None and year >= RESERVED_ARCHIVE_MIN_YEAR:
            self.metadata_only_archives.append(year)
        return zipfile.ZipFile(zip_path, "r")

    @contextmanager
    def open_member(self, zip_path: Path, member: str) -> Iterator:
        year = vintage_from_sample_name(zip_path)
        if year is None:
            raise IsolationError("refusing to open an unrecognized archive")
        if year >= RESERVED_ARCHIVE_MIN_YEAR or year > DEVELOPMENT_ARCHIVE_MAX_YEAR:
            raise IsolationError(
                f"refusing to open reserved or ambiguous archive member for vintage {year}"
            )
        if not self.allow_development_reads:
            raise IsolationError("development archive reads are not authorized in this phase")
        self.opened_members.append((year, member))
        with zipfile.ZipFile(zip_path, "r") as zf:
            with zf.open(member, "r") as handle:
                yield handle

    def reserved_members_opened(self) -> list[tuple[int, str]]:
        return [
            (year, member)
            for year, member in self.opened_members
            if year >= RESERVED_ARCHIVE_MIN_YEAR
        ]
