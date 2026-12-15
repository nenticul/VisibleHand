"""IMF programmes: the IMF's Monitoring of Fund Arrangements (MONA) database.

Source: MONA arrangements export, one row per arrangement (its latest review),
arrangements reviewed since 2002 (in practice, approved from about mid-2002).

Rule, fixed before the labels were built: an onset is the approval year of a new
IMF lending arrangement (SBA, EFF, ECF/PRGF, SCF, ESF and their blends) that is not
precautionary, when no such arrangement for the same country was in effect in the
12 months before its approval. Successor programmes therefore do not count, and a
country returning to the Fund after a year or more without a programme does.

Left out: precautionary arrangements and credit lines for countries with strong
policies (FCL, PLL, PCL, SLL), and non-lending instruments (PSI, PCI). An
arrangement's end is its revised end date, or its initial end date if never revised.

The history supplement supplies missing approvals through 2002 and prior
spells for the 365-day washout. See docs/research/label_revision.md.
"""

from __future__ import annotations

import csv
import hashlib
from datetime import date, datetime, timedelta
from pathlib import Path

from crisisbench import FIRST_YEAR, LAST_YEAR, RAW_DIR
from crisisbench.labels._readers import xlsx_sheet
from crisisbench.labels.manual import SOURCES
from crisisbench.labels.schema import Onset
from crisisbench.universe import COUNTRIES

LENDING = {"SBA", "EFF", "ECF", "EcF", "PRGF", "ECF-EFF", "PRGF-EFF", "SBA-SCF", "SCF", "ESF", "SBA-ESF"}
HISTORY = RAW_DIR / "history.xlsx"
HISTORY_HASH = "a3a7a11558c2ab61dc54e644425245c7f5461f4326eec898e12c9d6a86beecc6"
FIRST_COVERED = FIRST_YEAR
GAP_DAYS = 365

NAMES = {
    "TURKEY": "TR", "EGYPT": "EG", "YEMEN,REPUBLIC OF": "YE", "COTE D'IVOIRE": "CI",
    "KOREA": "KR", "RUSSIA": "RU", "VIETNAM": "VN", "SLOVAK REPUBLIC": "SK",
}


def _date(s: str) -> date | None:
    s = (s or "").strip()
    return datetime.strptime(s, "%m/%d/%Y").date() if s else None


def _iso2(name: str) -> str | None:
    name = name.strip().upper()
    if name in NAMES:
        return NAMES[name]
    return {c.name.upper(): c.iso2 for c in COUNTRIES}.get(name)


def arrangements(path: Path | None = None) -> list[dict]:
    path = path or SOURCES["imf_mona"].require()
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        iso2 = _iso2(r["CountryName"])
        approved = _date(r["ApprovalDate"])
        if iso2 is None or approved is None:
            continue
        out.append({
            "iso2": iso2, "id": r["ArrID"], "type": r["ArrType"].strip(), "approved": approved,
            "end": _date(r["RevisedEndDate"]) or _date(r["InitialEndDate"]),
            "precautionary": r["Precautionary"].strip() == "Y",
            "cancelled": r["Cancelled"].strip() == "Y",
        })
    return out


# IMF (2006), Precautionary Arrangements, Table A1. Only spells relevant
# to the supplement, including those subsequently drawn upon.
PRECAUTIONARY = {"AR": {1998, 2000}, "BR": {2001}, "CO": {1999}, "HR": {2001},
                 "SV": {1998}, "GT": {2002}, "KZ": {1999}, "LV": {1997, 1999, 2001},
                 "LT": {2000, 2001}, "NG": {2000}, "PA": {2000}, "PE": {1996, 1999, 2001, 2002},
                 "PH": {1998}, "UY": {1997, 1999, 2000}}


def historical(mona: list[dict], path: Path = HISTORY) -> list[dict]:
    if hashlib.sha256(path.read_bytes()).hexdigest() != HISTORY_HASH:
        raise ValueError("unreviewed IMF Monitor release, check the crosswalk before use")
    names = {c.name: c.iso2 for c in COUNTRIES}
    names.update({"Türkiye, Republic of": "TR", "Korea": "KR", "Russian Federation": "RU",
                  "Yemen, Republic of": "YE", "Croatia, Republic of": "HR",
                  "Latvia, Republic of": "LV", "Lithuania, Republic of": "LT", "Kazakhstan, Republic of": "KZ"})
    types = {"Extended Credit Facility": "ECF", "Extended Fund Facility": "EFF", "Standby Arrangement": "SBA"}
    extra = []
    for row in xlsx_sheet(path, "Data")[1:]:
        iso = names.get(row[0])
        if not iso or row[3] not in types:
            continue
        start, end = [date(1899, 12, 30) + timedelta(days=int(x)) for x in row[4:6]]
        if start.year > 2002 or end.year < 1999 or start.year in PRECAUTIONARY.get(iso, set()):
            continue
        # MONA wins on overlapping spells (CI and TZ have small date discrepancies).
        if any(a["iso2"] == iso and abs((a["approved"] - start).days) <= 7 for a in mona):
            continue
        extra.append({"iso2": iso, "approved": start, "end": end, "type": types[row[3]],
                      "id": start.isoformat(), "precautionary": False, "history": True})
    return extra


def onsets(path: Path | None = None) -> list[Onset]:
    records = arrangements(path)
    if path is None:
        records += historical(records)
    lending = [a for a in records if a["type"] in LENDING and not a["precautionary"]]
    out = []
    for a in lending:
        y = a["approved"].year
        if not FIRST_COVERED <= y <= LAST_YEAR:
            continue
        previous = [b for b in lending if b["iso2"] == a["iso2"] and b["approved"] < a["approved"]]
        if any(b["end"] is None or (a["approved"] - b["end"]).days < GAP_DAYS for b in previous):
            continue
        source = "IMF Monitor 2026-09" if a.get("history") else "IMF MONA"
        out.append(Onset(a["iso2"], y, "imf_programme", f"{source} ({a['type']} {a['id']})"))
    seen, unique = set(), []
    for o in sorted(out, key=lambda o: (o.iso2, o.year)):
        if (o.iso2, o.year) not in seen:
            seen.add((o.iso2, o.year))
            unique.append(o)
    return unique
