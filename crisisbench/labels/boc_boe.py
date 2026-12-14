"""Sovereign defaults: the BoC-BoE Sovereign Default Database.

Source: Bank of Canada and Bank of England, 2026 edition (last updated 6 August
2026, data to 2025, the 2025 figures preliminary). Amounts are debt in default in
millions of US dollars, by creditor, for every sovereign that has defaulted since
1960. A country absent from the database had no debt in default.

Rule, fixed before the labels were built: a default onset is a year in which
defaulted debt owed to market creditors (foreign-currency bonds, foreign-currency
bank loans and local-currency debt) rises by at least US$100 million and by at
least half of the previous year's stock. When this happens in consecutive years,
only the first year of each 5-year window counts, as for currency crises.

Left out of the rule, and listed for review instead:
- arrears to official creditors (Paris Club, China, other official), which include
  rescheduling and rollover agreements that are not defaults in the usual sense;
- arrears to "other private creditors", which include payment arrears to suppliers
  and oil companies (for example Egypt 2012);
- domestic fiscal arrears, which the database itself keeps out of its totals.
"""

from __future__ import annotations

import re
from pathlib import Path

from crisisbench import FIRST_YEAR, LAST_YEAR
from crisisbench.labels._readers import xlsx_sheet, xlsx_sheet_names
from crisisbench.labels.manual import SOURCES
from crisisbench.labels.schema import Onset
from crisisbench.universe import BY_ISO2

MARKET = ("FC_BONDS", "FC_BANK_LOANS", "LC_DEBT")
OTHER_PRIVATE = ("PRIVATE_CREDITORS",)
OFFICIAL = ("PARIS_CLUB", "CHINA", "OTHER_OFFICIAL_CREDITORS", "IBRD", "IDA", "IADB")
MIN_RISE_USD_M, MIN_RISE_SHARE, WINDOW, LOOKBACK_FROM = 100.0, 0.5, 5, 1990

# Rows that look like data errors in this edition; kept, but flagged.
SUSPECT = {
    ("KE", 2014): "Kenya and Kazakhstan show identical other-private-creditor arrears in 2014 and 2016",
    ("KZ", 2014): "Kenya and Kazakhstan show identical other-private-creditor arrears in 2014 and 2016",
}


def data_sheet(path: Path) -> str:
    names = [n for n in xlsx_sheet_names(path) if n.lower().startswith("debt_")]
    if not names:
        raise KeyError(f"{path.name}: no Debt_<year>.csv data sheet")
    return names[0]


def read(path: Path | None = None) -> tuple[dict[str, dict[int, dict[str, float]]], str]:
    """iso2 -> year -> creditor column -> US$ millions in default; and the edition name."""
    path = path or SOURCES["boc_boe"].require()
    rows = xlsx_sheet(path, data_sheet(path))
    start = next(i for i, r in enumerate(rows) if r and r[0] == "k2")
    header = [re.sub(r"^DEBT_|_\d{4}$", "", c) for c in rows[start]]
    out: dict[str, dict[int, dict[str, float]]] = {}
    for r in rows[start + 1:]:
        if not r or "_" not in r[0] or r[0].startswith("WORLD"):
            continue
        d = dict(zip(header, r))
        iso2 = d["k2"].split("_")[0]
        out.setdefault(iso2, {})[int(d["YEAR"])] = {
            k: float(v) for k, v in d.items() if k not in ("k2", "k3", "COUNTRY", "COUNTRY_GROUP", "YEAR") and v not in ("", None)
        }
    return out, path.stem


def stock(year_row: dict[str, float] | None, columns: tuple[str, ...]) -> float:
    return sum((year_row or {}).get(c, 0.0) for c in columns)


def jumps(series: dict[int, dict[str, float]], columns: tuple[str, ...], first: int, last: int) -> list[int]:
    out = []
    for y in range(first, last + 1):
        now, before = stock(series.get(y), columns), stock(series.get(y - 1), columns)
        if now - before >= MIN_RISE_USD_M and now - before >= MIN_RISE_SHARE * before:
            out.append(y)
    return out


def first_in_window(years: list[int]) -> list[int]:
    kept: list[int] = []
    for y in years:
        if not kept or y - kept[-1] >= WINDOW:
            kept.append(y)
    return kept


def _rise(series, y: int) -> float:
    return stock(series.get(y), MARKET) - stock(series.get(y - 1), MARKET)


def _note(series, y: int, all_jumps: list[int], iso2: str) -> str:
    """Flag an onset when a larger jump inside its window may be the real default year."""
    notes = [SUSPECT[(iso2, y)]] if (iso2, y) in SUSPECT else []
    later = [j for j in all_jumps if y < j < y + WINDOW and _rise(series, j) > 5 * _rise(series, y)]
    if later:
        notes.append(f"a much larger default followed in {later[0]} (US${_rise(series, later[0]):,.0f}m "
                     f"vs US${_rise(series, y):,.0f}m); the window absorbs it")
    return "; ".join(notes)


def onsets(path: Path | None = None, include_official: bool = False) -> list[Onset]:
    """Default onsets. include_official=True adds official-creditor arrears: a robustness
    variant only; the main label leaves them out (decided 14 December 2026)."""
    columns = MARKET + OFFICIAL if include_official else MARKET
    data, edition = read(path)
    last = max(y for s in data.values() for y in s)
    out = []
    for iso2 in sorted(BY_ISO2):
        series = data.get(iso2, {})
        all_jumps = jumps(series, columns, LOOKBACK_FROM, min(last, LAST_YEAR))
        for y in first_in_window(all_jumps):
            if FIRST_YEAR <= y:
                out.append(Onset(iso2, y, "default", f"BoC-BoE {edition}", note=_note(series, y, all_jumps, iso2)))
    return out


def review_list(path: Path | None = None) -> list[str]:
    """Jumps in official or other-private arrears that the rule leaves out, for a decision."""
    data, _ = read(path)
    last = max(y for s in data.values() for y in s)
    lines = []
    for iso2 in sorted(BY_ISO2):
        series = data.get(iso2, {})
        for label, cols in (("official creditors", OFFICIAL), ("other private creditors", OTHER_PRIVATE)):
            for y in jumps(series, cols, FIRST_YEAR, min(last, LAST_YEAR)):
                rise = stock(series.get(y), cols) - stock(series.get(y - 1), cols)
                lines.append(f"{iso2} {y}: arrears to {label} up US${rise:,.0f}m")
    return lines


def last_year(path: Path | None = None) -> int:
    data, _ = read(path)
    return max(y for s in data.values() for y in s)
