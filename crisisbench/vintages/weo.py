"""IMF World Economic Outlook forecasts as published at the time.

Source: the IMF's Historical WEO Forecasts Database (weohistorical.xlsx), which
holds every spring and autumn WEO vintage since 1990 for a set of key indicators.
Each vintage keeps the figures as the IMF published them then, estimates for past
years and forecasts for future ones, before any later revision.

Availability rule, chosen to rule out look-ahead: a vintage counts as public from
the first day of the month after its release month. Spring vintages were released
in April, so they count from 1 May. Autumn vintages were released in September or
October, so they count from 1 November. A forecast made on date d sees only the
latest vintage available by d, so a 1 January 2009 forecast sees the October 2008
WEO and none of the 2009 revisions.

The file's layout is read, not assumed: the loader looks for one sheet per
indicator and one column per vintage, and fails loudly if the layout differs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import total_ordering
from datetime import date
from pathlib import Path

from crisisbench.labels._readers import xlsx_sheet, xlsx_sheet_names
from crisisbench.labels.manual import SOURCES

FIRST_VINTAGE_YEAR = 1990
SEASONS = {"S": 5, "F": 11}  # month from which the vintage counts as public
_SEASON_WORDS = {"S": "S", "SPRING": "S", "APR": "S", "APRIL": "S",
                 "F": "F", "FALL": "F", "AUTUMN": "F", "OCT": "F", "OCTOBER": "F", "SEP": "F", "SEPT": "F"}
_COLUMN = re.compile(r"^(S|F|SPRING|FALL|AUTUMN|APR|APRIL|OCT|OCTOBER|SEPT?)[ _-]?(\d{4})([a-z][a-z0-9_]*)?$", re.I)


@total_ordering
@dataclass(frozen=True)
class Vintage:
    year: int
    season: str  # "S" (spring, April) or "F" (autumn, September/October)

    def __lt__(self, other: "Vintage") -> bool:
        # Order by publication date, never by the season letter ("F" < "S" alphabetically).
        return self.available_from < other.available_from

    @property
    def available_from(self) -> date:
        return date(self.year, SEASONS[self.season], 1)

    @property
    def label(self) -> str:
        return f"{'April' if self.season == 'S' else 'October'} {self.year}"

    def __str__(self) -> str:
        return f"{self.season}{self.year}"


def parse_vintage(column: str) -> Vintage | None:
    m = _COLUMN.match(column.strip())
    if not m:
        return None
    return Vintage(int(m.group(2)), _SEASON_WORDS[m.group(1).upper()])


def all_vintages(until: date) -> list[Vintage]:
    out = [Vintage(y, s) for y in range(FIRST_VINTAGE_YEAR, until.year + 1) for s in "SF"]
    return [v for v in out if v.available_from <= until]


def vintage_for(forecast_date: date, available: list[Vintage] | None = None) -> Vintage:
    """The latest vintage public by forecast_date."""
    candidates = [v for v in (available or all_vintages(forecast_date)) if v.available_from <= forecast_date]
    if not candidates:
        raise ValueError(f"no WEO vintage was public by {forecast_date}")
    return max(candidates)


# ── The historical forecasts file ──────────────────────────────────────────

Table = dict[str, dict[Vintage, dict[int, float]]]  # iso3 -> vintage -> year -> value


def _num(x: str) -> float | None:
    x = (x or "").strip().replace(",", "")
    if x in ("", "n/a", "--", "NA", "..."):
        return None
    try:
        return float(x)
    except ValueError:
        return None


def parse_sheet(rows: list[list[str]]) -> Table:
    """One indicator sheet: a header row with a country code column, a year column
    and one column per vintage."""
    for i, row in enumerate(rows[:20]):
        names = [c.strip().lower() for c in row]
        vint = {j: parse_vintage(c) for j, c in enumerate(row) if parse_vintage(c)}
        iso_col = next((j for j, c in enumerate(names) if c in ("iso", "iso3", "isoalpha_3code", "iso_alpha_3_code", "iso3code")), None)
        year_col = next((j for j, c in enumerate(names) if c == "year"), None)
        if vint and iso_col is not None and year_col is not None:
            break
    else:
        raise ValueError("WEO sheet layout not recognised: no header with ISO, year and vintage columns")
    out: Table = {}
    for row in rows[i + 1:]:
        if len(row) <= max(iso_col, year_col) or not row[iso_col].strip():
            continue
        year = _num(row[year_col])
        if year is None:
            continue
        for j, v in vint.items():
            value = _num(row[j]) if j < len(row) else None
            if value is not None:
                out.setdefault(row[iso_col].strip().upper(), {}).setdefault(v, {})[int(year)] = value
    return out


def load(path: Path | None = None) -> dict[str, Table]:
    """Indicator sheet name -> table, for every sheet whose layout is recognised."""
    path = path or SOURCES["weo"].require()
    out = {}
    for name in xlsx_sheet_names(path):
        try:
            out[name] = parse_sheet(xlsx_sheet(path, name))
        except ValueError:
            continue
    if not out:
        raise ValueError(f"{path.name}: no sheet with a recognised layout")
    return out


class StaleVintage(LookupError):
    """The data hold no copy of the vintage that was public on the forecast date."""


def as_of(table: Table, iso3: str, forecast_date: date, allow_stale: bool = False) -> tuple[Vintage, dict[int, float]]:
    """The series for one country exactly as the latest public vintage showed it:
    estimates for past years and the IMF's forecasts for later ones.

    Raises StaleVintage if the vintage that was public on the forecast date is not in
    the data (for example, a 2025 forecast when the file ends in 2022), rather than
    silently handing back an older one. A missing country-vintage cell (the IMF did
    not publish that country then) is stale too; allow_stale=True accepts the latest
    one held, and the caller must record that.
    """
    series = table.get(iso3.upper(), {})
    if not series:
        raise KeyError(f"no WEO data for {iso3}")
    v = vintage_for(forecast_date, list(series))
    expected = vintage_for(forecast_date)
    if v != expected and not allow_stale:
        raise StaleVintage(f"{iso3}: the {expected.label} WEO was public on {forecast_date}, "
                           f"but the data only hold up to {v.label}")
    return v, dict(sorted(series[v].items()))
