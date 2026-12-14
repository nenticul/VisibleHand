"""Common schema for crisis onsets from every source."""

from __future__ import annotations

from dataclasses import dataclass

CRISIS_TYPES = ("default", "imf_programme", "currency", "banking", "civil_war", "coup")


@dataclass(frozen=True)
class Onset:
    iso2: str
    year: int
    crisis_type: str
    source: str          # dataset name and version
    hand_coded: bool = False
    note: str = ""

    def __post_init__(self):
        if self.crisis_type not in CRISIS_TYPES:
            raise ValueError(f"unknown crisis type {self.crisis_type!r}")


class ManualDownloadRequired(FileNotFoundError):
    """A source whose site blocks scripted downloads; the file must be saved by hand."""
