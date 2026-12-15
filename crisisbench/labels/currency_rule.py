"""Currency crises: the Laeven & Valencia rule, computed mechanically.

Rule (Laeven & Valencia): a nominal depreciation against the US dollar of at least
30% that is also at least 10 percentage points above the previous year's
depreciation. When a country meets the rule in consecutive years, only the first
year of each 5-year window counts.

Depreciation here is the percentage rise in local currency units per US dollar,
from the World Bank's annual average official exchange rate (PA.NUS.FCRF).
Laeven & Valencia's own dating can differ by a year where they use end-of-period
rates; when their 2026 database is in hand it is the primary source and this rule
is the cross-check.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from crisisbench import FIRST_YEAR, LAST_YEAR, RAW_DIR
from crisisbench.labels.schema import Onset
from crisisbench.universe import COUNTRIES

SOURCE_DIR = RAW_DIR / "wdi"
CACHE = SOURCE_DIR / "PA.NUS.FCRF.json"
INDICATOR = "PA.NUS.FCRF"
THRESHOLD, EXCESS, WINDOW = 0.30, 0.10, 5

# WDI switches units when a country adopts a new currency without back-converting
# earlier years. Years before the switch are divided by the fixed conversion rate
# (old units per new unit), so the series is in one unit throughout.
CONVERSIONS = {
    "DE": (1999, 1.95583), "FR": (1999, 6.55957), "IT": (1999, 1936.27),
    "ES": (1999, 166.386), "NL": (1999, 2.20371), "GR": (2001, 340.750),
    "SK": (2009, 30.1260), "LV": (2014, 0.702804), "LT": (2015, 3.45280),
    "HR": (2023, 7.53450),
    "EC": (2000, 25000.0),  # dollarisation at 25,000 sucres per dollar
    "SV": (2001, 8.75),     # dollarisation at 8.75 colones per dollar
}
# Years whose change from the year before is not comparable and is left unlabelled
# (to be coded by hand): Zimbabwe's ZWL-to-ZiG switch in April 2024 mixes units
# inside the 2024 annual average.
NOT_COMPARABLE = {("ZW", 2025)}
# Official-rate unifications: the official rate jumped to meet a market rate that had
# already moved, so these are not crises. Decided 14 December 2026; they are removed
# before the 5-year window is applied. Lebanon's real collapse is hand-coded (2020).
UNIFICATIONS = {
    ("IR", 2002): "official rate unification (March 2002), not a market collapse",
    ("MM", 2012): "official kyat float and rate unification (April 2012)",
    ("UZ", 2017): "exchange-rate liberalisation and unification (September 2017)",
    ("LB", 2023): "official rate moved in 2023; the market collapse began in 2019-20",
}


def fetch(cache: Path = CACHE) -> dict[str, dict[int, float]]:
    """Download the annual exchange rate for the universe, 1995-2025, and cache it."""
    codes = ";".join(c.iso3 for c in COUNTRIES)
    url = (f"https://api.worldbank.org/v2/country/{codes}/indicator/{INDICATOR}"
           f"?format=json&date=1995:{LAST_YEAR}&per_page=5000")
    req = urllib.request.Request(url, headers={"User-Agent": "crisisbench-research/0.1"})
    payload = json.load(urllib.request.urlopen(req, timeout=120))
    rates: dict[str, dict[int, float]] = {}
    iso3_to_2 = {c.iso3: c.iso2 for c in COUNTRIES}
    for row in payload[1]:
        iso2 = iso3_to_2.get(row["countryiso3code"])
        if iso2 and row["value"] is not None:
            rates.setdefault(iso2, {})[int(row["date"])] = float(row["value"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"indicator": INDICATOR, "rates": rates}, indent=1), encoding="utf-8")
    return rates


def load(cache: Path = CACHE) -> dict[str, dict[int, float]]:
    """Exchange rates per country, converted to one currency unit per series."""
    raw = fetch(cache) if not cache.exists() else {
        iso2: {int(y): v for y, v in series.items()}
        for iso2, series in json.loads(cache.read_text(encoding="utf-8"))["rates"].items()
    }
    out = {}
    for iso2, series in raw.items():
        switch, rate = CONVERSIONS.get(iso2, (None, 1.0))
        out[iso2] = {y: (v / rate if switch is not None and y < switch else v) for y, v in series.items()}
    return out


def depreciations(iso2: str, series: dict[int, float]) -> dict[int, float]:
    """Year -> rise in local currency per US dollar since the year before."""
    return {
        y: series[y] / series[y - 1] - 1
        for y in series
        if y - 1 in series and series[y - 1] > 0 and (iso2, y) not in NOT_COMPARABLE
    }


def covered_years(iso2: str, series: dict[int, float]) -> set[int]:
    """Include logically forced negatives even across a source gap."""
    dep = depreciations(iso2, series)
    blocked = {y + d for y in crisis_years(series, iso2) for d in range(1, WINDOW)}
    return blocked | {y for y in dep if y - 1 in dep or dep[y] < THRESHOLD}


def crisis_years(series: dict[int, float], iso2: str = "") -> list[int]:
    """Years meeting the rule for one country's LCU-per-USD series."""
    dep = depreciations(iso2, series)
    hits = [y for y in sorted(dep)
            if dep[y] >= THRESHOLD and y - 1 in dep and dep[y] - dep[y - 1] >= EXCESS
            and (iso2, y) not in UNIFICATIONS]
    kept: list[int] = []
    for y in hits:
        if not kept or y - kept[-1] >= WINDOW:
            kept.append(y)
    return kept


def onsets(cache: Path = CACHE) -> list[Onset]:
    out = []
    for iso2, series in sorted(load(cache).items()):
        for y in crisis_years(series, iso2):
            if FIRST_YEAR <= y <= LAST_YEAR:
                out.append(Onset(iso2, y, "currency", "Laeven & Valencia rule on WDI PA.NUS.FCRF"))
    return out
