"""Banking crises: Laeven & Valencia, Systemic Banking Crises Database: 1970-2025.

Source: IMF Working Paper WP/26/94 (May 2026), Appendix I, Table A1, read from the
paper's PDF. The 2026 update covers systemic banking crises only; currency and
sovereign crises are not updated in it.

Rule: an onset is the start year of a systemic banking crisis in Table A1. Cases
the paper marks as borderline (did not fully meet its definition; for example Sri
Lanka 2023 and Vietnam 2022) are not onsets; they are kept with a note for review.
"""

from __future__ import annotations

import re
from pathlib import Path

from crisisbench import FIRST_YEAR, LAST_YEAR
from crisisbench.labels._readers import pdf_text
from crisisbench.labels.manual import SOURCES
from crisisbench.labels.schema import Onset
from crisisbench.universe import BY_ISO2

SOURCE = "Laeven & Valencia (2026), IMF WP/26/94, Table A1"

# Table A1 names that differ from the universe's names.
NAMES = {
    "Korea": "KR", "Russia": "RU", "Türkiye": "TR", "Czech Republic": "CZ",
    "Slovak Republic": "SK", "Cote d'Ivoire": "CI", "Côte d'Ivoire": "CI",
    "Vietnam": "VN", "Iran": "IR", "Syria": "SY", "Yemen": "YE", "Egypt": "EG",
    "United States": "US", "United Kingdom": "GB", "Kyrgyz Republic": None,
}
_ROW = re.compile(r"([A-Z][A-Za-z'.,À-ſ\- ]+?)\s+(?:(\d)/\s+)?(\d{4})\s+(\d{4}|…)")


def table_a1(path: Path | None = None) -> list[tuple[str, int, str, bool]]:
    """(Table A1 country name, start year, end year or '…', borderline) for every row."""
    text = pdf_text(path or SOURCES["laeven_valencia"].require())
    start = text.find("Table A1. Banking Crises Dates")
    end = text.find("1/ Output losses", start)
    if start < 0 or end < 0:
        raise ValueError("Table A1 not found in the PDF text")
    # A footnote marker straight after the country name marks a borderline case
    # (footnote 6 in the table notes); markers after the years refer to other notes.
    return [(name.strip(), int(y0), y1, bool(mark))
            for name, mark, y0, y1 in _ROW.findall(text[start:end])]


def _iso2(name: str) -> str | None:
    if name in NAMES:
        return NAMES[name]
    by_name = {c.name: c.iso2 for c in BY_ISO2.values()}
    return by_name.get(name)


def onsets(path: Path | None = None, include_borderline: bool = False) -> list[Onset]:
    out = []
    for name, start, _end, borderline in table_a1(path):
        iso2 = _iso2(name)
        if iso2 is None or not FIRST_YEAR <= start <= LAST_YEAR:
            continue
        if borderline and not include_borderline:
            continue
        out.append(Onset(iso2, start, "banking", SOURCE, note="borderline case" if borderline else ""))
    return sorted(set(out), key=lambda o: (o.iso2, o.year))


def borderline_cases(path: Path | None = None) -> list[tuple[str, int]]:
    return sorted((_iso2(n), y) for n, y, _, b in table_a1(path)
                  if b and _iso2(n) and FIRST_YEAR <= y <= LAST_YEAR)
