"""Civil war onsets: UCDP/PRIO Armed Conflict Dataset.

Source: https://ucdp.uu.se/downloads/ (version 25.1 covers 1946-2024).

Rule, fixed before the labels were built: a civil war onset is a country-year in
which an intrastate conflict (type 3, or type 4 internationalised) with that state
as the government side reaches war intensity (1,000 or more battle-related deaths
in the year), after two calendar years with no war-intensity intrastate conflict
there. Interstate wars do not count: Russia's 2022 invasion of Ukraine is not a
civil war onset, while the 2014 war in the Donbas is.

Years after the dataset's last year (2025 for v25.1) are not covered here and are
coded by hand in data/crisisbench/hand_coded.csv.
"""

from __future__ import annotations

import csv
import io
import zipfile
from collections import defaultdict
from pathlib import Path

from crisisbench import FIRST_YEAR, LAST_YEAR, RAW_DIR
from crisisbench.labels.schema import Onset
from crisisbench.universe import BY_GW

SOURCE_DIR = RAW_DIR / "ucdp"
URL = "https://ucdp.uu.se/downloads/ucdpprio/ucdp-prio-acd-251-csv.zip"
INTRASTATE = {"3", "4"}
WAR = "2"
QUIET_YEARS = 2
# Conflicts UCDP codes as intrastate that are not civil wars in this panel's sense.
EXCLUDED_CONFLICTS = {
    "418": "United States vs al-Qaida: transnational terrorism, located in the US "
           "because UCDP counts the 11 September 2001 attacks; not a civil war",
}


def latest_file() -> Path:
    files = sorted(SOURCE_DIR.glob("ucdp-prio-acd-*-csv.zip"))
    if not files:
        raise FileNotFoundError(f"No UCDP file in {SOURCE_DIR}; download {URL}")
    return files[-1]


def read_rows(path: Path | None = None) -> list[dict]:
    with zipfile.ZipFile(path or latest_file()) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        with z.open(name) as fh:
            return list(csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8")))


def war_years(rows: list[dict]) -> dict[int, set[int]]:
    """GW code -> years with a war-intensity intrastate conflict on that government's side."""
    out: dict[int, set[int]] = defaultdict(set)
    for r in rows:
        if (r["type_of_conflict"] in INTRASTATE and r["intensity_level"] == WAR
                and r["conflict_id"] not in EXCLUDED_CONFLICTS):
            for gw in r["gwno_a"].split(","):
                out[int(gw.strip())].add(int(r["year"]))
    return out


def last_year(rows: list[dict]) -> int:
    return max(int(r["year"]) for r in rows)


def onsets(path: Path | None = None) -> list[Onset]:
    rows = read_rows(path)
    version = rows[0]["version"]
    end = min(LAST_YEAR, last_year(rows))
    out = []
    for gw, years in war_years(rows).items():
        country = BY_GW.get(gw)
        if country is None:
            continue
        for y in range(FIRST_YEAR, end + 1):
            if y in years and not any(y - k in years for k in range(1, QUIET_YEARS + 1)):
                out.append(Onset(country.iso2, y, "civil_war", f"UCDP/PRIO ACD {version}"))
    return sorted(out, key=lambda o: (o.iso2, o.year))
