"""Point-in-time evidence sources for the country dossiers.

Every source returns Evidence items with the date each became public, and every
source's as_of(iso2, forecast_date) must return only items public strictly before
the forecast date. assert_no_future() checks that; the tests call it on every source.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True)
class Evidence:
    source: str
    iso2: str
    public_from: date        # first date the item could have been read
    title: str
    text: str = ""
    values: dict = field(default_factory=dict, hash=False, compare=False)
    url: str = ""
    note: str = ""


class FutureEvidence(AssertionError):
    """An item that was not yet public on the forecast date."""


def assert_no_future(items: list[Evidence], forecast_date: date) -> list[Evidence]:
    late = [e for e in items if e.public_from >= forecast_date]
    if late:
        raise FutureEvidence(f"{len(late)} item(s) public on or after {forecast_date}, "
                             f"e.g. {late[0].source} {late[0].title!r} public from {late[0].public_from}")
    return items
