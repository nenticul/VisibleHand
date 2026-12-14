"""Coups: Powell & Thyne global instances of coups.

Source: https://jonathanmpowell.com/coups (event file, one row per coup attempt).
coup = 2 is a successful coup, 1 a failed attempt.

Rule: a coup onset is a country-year with at least one successful coup. Failed
attempts are kept as a separate auxiliary series, not as crises: Turkey 2016 is
an attempt, not an onset.
"""

from __future__ import annotations

import csv
from pathlib import Path

from crisisbench import FIRST_YEAR, LAST_YEAR, RAW_DIR
from crisisbench.labels.schema import Onset
from crisisbench.universe import BY_COW

SOURCE_DIR = RAW_DIR / "powell_thyne"
URL = "https://jonathanmpowell.com/wp-content/uploads/2026/08/pt_20260829.csv"


def latest_file() -> Path:
    files = sorted(SOURCE_DIR.glob("pt_*.csv"))
    if not files:
        raise FileNotFoundError(f"No Powell & Thyne file in {SOURCE_DIR}; download {URL}")
    return files[-1]


def read_events(path: Path | None = None) -> list[dict]:
    with open(path or latest_file(), encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def onsets(path: Path | None = None) -> list[Onset]:
    rows = read_events(path)
    seen: set[tuple[str, int]] = set()
    out: list[Onset] = []
    for r in rows:
        country = BY_COW.get(int(r["ccode"]))
        year = int(r["year"])
        if country is None or not FIRST_YEAR <= year <= LAST_YEAR or r["coup"].strip() != "2":
            continue
        if (country.iso2, year) in seen:
            continue
        seen.add((country.iso2, year))
        out.append(Onset(country.iso2, year, "coup", f"Powell & Thyne {r['version'].strip()}"))
    return out


def attempts(path: Path | None = None) -> list[tuple[str, int]]:
    """Failed coup attempts in the universe, as (iso2, year)."""
    out = set()
    for r in read_events(path):
        country = BY_COW.get(int(r["ccode"]))
        year = int(r["year"])
        if country and FIRST_YEAR <= year <= LAST_YEAR and r["coup"].strip() == "1":
            out.add((country.iso2, year))
    return sorted(out)
