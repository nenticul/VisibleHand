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

Coverage: MONA lists arrangements reviewed from 2002, so arrangements approved
before about mid-2002 are missing (for example Turkey's SBA of February 2002
and Argentina's of March 2000), and an approval up to 2006 may follow one of them.
Years 2000-2001 are left unlabelled, and onsets in 2002-2006 are flagged for a
check against the IMF's history of lending arrangements.
"""

from __future__ import annotations

import csv
from datetime import date, datetime
from pathlib import Path

from crisisbench import LAST_YEAR
from crisisbench.labels.manual import SOURCES
from crisisbench.labels.schema import Onset
from crisisbench.universe import COUNTRIES

LENDING = {"SBA", "EFF", "ECF", "EcF", "PRGF", "ECF-EFF", "PRGF-EFF", "SBA-SCF", "SCF", "ESF", "SBA-ESF"}
FIRST_COVERED, CHECK_UNTIL = 2002, 2006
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


def onsets(path: Path | None = None) -> list[Onset]:
    lending = [a for a in arrangements(path) if a["type"] in LENDING and not a["precautionary"]]
    out = []
    for a in lending:
        y = a["approved"].year
        if not FIRST_COVERED <= y <= LAST_YEAR:
            continue
        previous = [b for b in lending if b["iso2"] == a["iso2"] and b["approved"] < a["approved"]]
        if any(b["end"] is None or (a["approved"] - b["end"]).days < GAP_DAYS for b in previous):
            continue
        note = "check for an arrangement approved before 2002" if y <= CHECK_UNTIL else ""
        out.append(Onset(a["iso2"], y, "imf_programme", f"IMF MONA ({a['type']} {a['id']})", note=note))
    seen, unique = set(), []
    for o in sorted(out, key=lambda o: (o.iso2, o.year)):
        if (o.iso2, o.year) not in seen:
            seen.add((o.iso2, o.year))
            unique.append(o)
    return unique
