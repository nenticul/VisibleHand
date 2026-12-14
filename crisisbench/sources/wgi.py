"""Worldwide Governance Indicators (World Bank), as they would have been known.

Source: World Bank API, source 3, indicators GOV_WGI_{VA,PV,GE,RQ,RL,CC}.EST
(estimates from about -2.5 to +2.5).

Release lag: data for year y are released in the autumn of y+1 (the first releases
covered 1996-2002 every two years). Data for year y count as public from 1 January
y+2 (taken as 31 December y+1), so a 1 January 2009 forecast sees data up to 2007.

Caveat, recorded on every item: the API serves only the latest release, and each
release revises past estimates. These are therefore revised values for the years a
forecaster could have seen, not the vintage they actually saw. Old WGI releases are
not archived in a form we can reach; the revisions are usually small, and the
dossiers state this.
"""

from __future__ import annotations

import json
import urllib.request
from datetime import date
from pathlib import Path

from crisisbench import RAW_DIR
from crisisbench.sources import Evidence, assert_no_future
from crisisbench.universe import COUNTRIES

CACHE = RAW_DIR / "wgi" / "wgi_latest.json"
DIMENSIONS = {
    "VA": "Voice and accountability", "PV": "Political stability and absence of violence",
    "GE": "Government effectiveness", "RQ": "Regulatory quality",
    "RL": "Rule of law", "CC": "Control of corruption",
}
SOURCE = "Worldwide Governance Indicators (latest release; revised values)"


def fetch(cache: Path = CACHE) -> dict:
    codes = ";".join(c.iso3 for c in COUNTRIES)
    data: dict[str, dict[str, dict[int, float]]] = {}
    release = None
    for dim in DIMENSIONS:
        url = (f"https://api.worldbank.org/v2/country/{codes}/indicator/GOV_WGI_{dim}.EST"
               f"?format=json&date=1996:2030&per_page=20000")
        req = urllib.request.Request(url, headers={"User-Agent": "crisisbench-research/0.1"})
        meta, rows = json.load(urllib.request.urlopen(req, timeout=120))
        release = meta.get("lastupdated", release)
        iso3_to_2 = {c.iso3: c.iso2 for c in COUNTRIES}
        for r in rows or []:
            iso2 = iso3_to_2.get(r["countryiso3code"])
            if iso2 and r["value"] is not None:
                data.setdefault(iso2, {}).setdefault(dim, {})[int(r["date"])] = float(r["value"])
    out = {"release": release, "data": data}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def load(cache: Path = CACHE) -> dict:
    raw = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else fetch(cache)
    raw["data"] = {iso2: {dim: {int(y): v for y, v in s.items()} for dim, s in dims.items()}
                   for iso2, dims in raw["data"].items()}
    return raw


def public_from(data_year: int) -> date:
    return date(data_year + 1, 12, 31)  # released in the autumn of data_year + 1


def as_of(iso2: str, forecast_date: date, cache: Path = CACHE) -> list[Evidence]:
    """One item per dimension: every year of data public before the forecast date."""
    raw = load(cache)
    out = []
    for dim, series in raw["data"].get(iso2, {}).items():
        visible = {y: v for y, v in sorted(series.items()) if public_from(y) < forecast_date}
        if visible:
            out.append(Evidence(SOURCE, iso2, public_from(max(visible)), DIMENSIONS[dim], values=visible,
                                note=f"values from the {raw['release']} release, revised since first publication"))
    return assert_no_future(out, forecast_date)
