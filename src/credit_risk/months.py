"""Calendar-month arithmetic used by cutoff rules."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class Month:
    year: int
    month: int

    def __post_init__(self) -> None:
        if not 1 <= self.month <= 12:
            raise ValueError("month must be in 1..12")

    def add(self, delta: int) -> Month:
        total = self.year * 12 + (self.month - 1) + delta
        year, month0 = divmod(total, 12)
        return Month(year, month0 + 1)

    def yyyymm(self) -> str:
        return f"{self.year:04d}{self.month:02d}"

    def iso(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"

    def __str__(self) -> str:
        return self.iso()


def parse_yyyymm(value: str) -> Month | None:
    """Parse YYYYMM. Return None when the token is not a valid calendar month."""
    if len(value) != 6 or not value.isdigit():
        return None
    year = int(value[:4])
    month = int(value[4:])
    if year < 1900 or not 1 <= month <= 12:
        return None
    return Month(year, month)


def parse_iso_month(value: str) -> Month:
    year_s, month_s = value.split("-")
    return Month(int(year_s), int(month_s))


def min_month(*values: Month) -> Month:
    return min(values)
