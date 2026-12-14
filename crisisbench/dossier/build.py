"""Country dossiers: one fixed-format text per country and forecast date.

A dossier holds only what was public strictly before the forecast date, in a fixed
order with a fixed character budget per section, so that one rich source cannot crowd
out another and the same inputs always give the same bytes:

  1. IMF World Economic Outlook, the edition public on the date      (4,000 chars)
  2. Worldwide Governance Indicators, data released before the date   (1,500)
  3. News event counts (GDELT), the 12 complete months before         (2,500)
  4. Central bank speeches, newest first, the 365 days before         (12,000)
  5. Wikipedia, the country and economy articles as they stood        (20,000)

A section with no data says so in one line; its budget is not given to another
section. The total is capped at MAX_CHARS, about 12,000 tokens at 3.5 characters
a token; real token counts per model are measured in the dry run.

Every item carries the date it became public; build() checks again that none is on
or after the forecast date, and refuses a forecast date later than today, because a
source fetched before that date would silently hand back an incomplete record.

Output: data/crisisbench/dossiers/dossiers.jsonl (not committed: it holds
third-party text) and manifest.json (committed: a SHA-256 per dossier and one over
the whole set, published before the lab run).

Run:  python -m crisisbench.dossier.build
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path

from crisisbench import OUT_DIR
from crisisbench.sources import Evidence, assert_no_future, bis_speeches, gdelt, wgi, wikipedia
from crisisbench.universe import BY_ISO2, COUNTRIES
from crisisbench.vintages import weo_full
from crisisbench.vintages.weo import StaleVintage, as_of as weo_as_of

FORMAT_VERSION = "1"
FOLDER = OUT_DIR / "dossiers"
YEARS = range(2000, 2026)          # backtest forecast dates: 1 January of each year
BUDGET = {"weo": 4_000, "wgi": 1_500, "gdelt": 2_500, "speeches": 12_000, "wikipedia": 20_000}
HEADER_CHARS = 400
MAX_CHARS = HEADER_CHARS + sum(BUDGET.values())   # 40,400 chars, about 11,500 tokens
CHARS_PER_TOKEN = 3.5
SPEECHES_MAX, SPEECH_CHARS = 6, 1_900
WIKI_KEEP = re.compile(r"econom|politic|government|foreign relations|history", re.I)

WEO_NAMES = {
    "NGDP_RPCH": "Real GDP growth (%)",
    "PCPIPCH": "Inflation, average consumer prices (%)",
    "PCPIEPCH": "Inflation, end of period (%)",
    "BCA_NGDPD": "Current account balance (% of GDP)",
    "GGXCNL_NGDP": "Government net lending/borrowing (% of GDP)",
    "GGXWDG_NGDP": "Government gross debt (% of GDP)",
    "LUR": "Unemployment rate (%)",
}


@dataclass
class Section:
    key: str
    title: str
    body: str
    items: list[dict] = field(default_factory=list)   # the evidence ledger, for the leak screen


# ── text helpers ───────────────────────────────────────────────────────────────

def clean(text: str) -> str:
    """Unicode NFC, Unix newlines, single spaces, at most one blank line."""
    t = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t ]+", " ", t)
    t = re.sub(r" ?\n ?", "\n", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def cut(text: str, limit: int) -> str:
    """At most `limit` characters, cut at a word boundary and marked."""
    if len(text) <= limit:
        return text
    head = text[: limit - 6]
    space = max(head.rfind(" "), head.rfind("\n"))
    return (head[:space] if space > limit // 2 else head).rstrip() + " [...]"


def _ledger(e: Evidence) -> dict:
    return {"source": e.source, "title": e.title, "public_from": e.public_from.isoformat(),
            "url": e.url, "note": e.note}


def _fmt(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


# ── sections ───────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _weo_tables() -> dict:
    return weo_full.load_all()


def weo_section(iso2: str, d: date) -> Section:
    iso3 = BY_ISO2[iso2].iso3
    rows, editions, items, stale = [], set(), [], []
    for code, name in WEO_NAMES.items():
        table = _weo_tables().get(code, {})
        if iso3 not in table:
            continue
        try:
            v, series = weo_as_of(table, iso3, d)
        except StaleVintage:
            v, series = weo_as_of(table, iso3, d, allow_stale=True)
            stale.append(name)
        except (KeyError, ValueError):
            continue
        editions.add(v)
        rows.append((name, v, series))
        if v.available_from >= d:
            raise AssertionError(f"WEO {v} is not public before {d}")
    if not rows:
        return Section("weo", "IMF World Economic Outlook", "No WEO data for this country before this date.")
    latest = max(editions)
    years = [y for y in range(latest.year - 5, latest.year + 3)
             if any(series.get(y) is not None for _, _, series in rows)]  # older editions keep fewer past years
    lines = ["Indicator | " + " | ".join(str(y) for y in years)]
    for name, v, series in rows:
        lines.append(name + " | " + " | ".join(_fmt(series.get(y)) for y in years))
        items.append({"source": "IMF World Economic Outlook", "title": f"{name}, {v.label} edition",
                      "public_from": v.available_from.isoformat(), "url": "", "note": ""})
    lines.append(f"Figures for {latest.year} and later are IMF estimates and projections, as published.")
    if stale:
        lines.append("The IMF published no figures for this country in the latest edition; "
                     f"shown from an earlier edition: {', '.join(sorted(set(stale)))}.")
    older = sorted(e for e in editions if e != latest)
    title = f"IMF World Economic Outlook, {latest.label} edition"
    if older:
        title += f" (some rows from {', '.join(e.label for e in older)})"
    return Section("weo", title, cut("\n".join(lines), BUDGET["weo"]), items)


def wgi_section(iso2: str, d: date) -> Section:
    items = wgi.as_of(iso2, d)
    if not items:
        return Section("wgi", "Worldwide Governance Indicators",
                       "No governance indicators had been released before this date.")
    years = sorted({y for e in items for y in e.values})[-5:]
    lines = ["Dimension (estimate, about -2.5 to 2.5) | " + " | ".join(str(y) for y in years)]
    for e in sorted(items, key=lambda e: e.title):
        lines.append(e.title + " | " + " | ".join(_fmt(e.values.get(y), 2) for y in years))
    lines.append("Values are from the latest release and may differ slightly from those first published.")
    return Section("wgi", "Worldwide Governance Indicators (World Bank)",
                   cut("\n".join(lines), BUDGET["wgi"]), [_ledger(e) for e in items])


@lru_cache(maxsize=1)
def _gdelt_table() -> dict:
    return gdelt.monthly()


def gdelt_complete_through(table: dict | None = None) -> date | None:
    """The last day covered by the daily files, or None if there are none."""
    days = sorted(p.name[:8] for p in gdelt.COUNTS.glob("*.export.CSV.zip.json"))
    return date(int(days[-1][:4]), int(days[-1][4:6]), int(days[-1][6:8])) if days else None


def gdelt_section(iso2: str, d: date) -> Section:
    table = _gdelt_table()
    got = gdelt.as_of(iso2, d, months=24, table=table)
    if not got:
        return Section("gdelt", "News event counts (GDELT)", "No event counts for this period.")
    e = got[0]
    through = gdelt_complete_through()
    if through is not None and e.public_from > through:
        raise RuntimeError(f"GDELT counts end on {through}, before the window ends on {e.public_from}; "
                           "rerun python -m crisisbench.sources.gdelt download")
    months = sorted(e.values)
    recent, earlier = months[-12:], months[:-12]

    def row(c: dict) -> list[float]:
        n = c.get("all", 0) or 1
        return [1e4 * c.get("all", 0) / c["world_all"], 100 * c.get("protest", 0) / n,
                100 * c.get("coerce", 0) / n, 100 * c.get("violence", 0) / n, 100 * c.get("quad4", 0) / n]

    lines = ["Month | Events per 10,000 worldwide | Protest % | Coercion % | Violence % | Material conflict %"]
    for m in recent:
        lines.append(m + " | " + " | ".join(_fmt(x, 2 if i == 0 else 1) for i, x in enumerate(row(e.values[m]))))
    if earlier:
        avg = [sum(col) / len(earlier) for col in zip(*(row(e.values[m]) for m in earlier))]
        lines.append(f"Average {earlier[0]} to {earlier[-1]} | "
                     + " | ".join(_fmt(x, 2 if i == 0 else 1) for i, x in enumerate(avg)))
    lines.append("Events located in the country, machine-coded from news reports. Percentages are "
                 "shares of the country's events; coverage of the news grows over time, so compare "
                 "within the table rather than with other years.")
    return Section("gdelt", "News event counts (GDELT)", cut("\n".join(lines), BUDGET["gdelt"]), [_ledger(e)])


def _speech_text(text: str) -> str:
    t = clean(text)
    t = re.sub(r"^## .*\n", "", t)            # the title repeats the heading we write
    t = re.sub(r"^\s*\*(\s*\*)+\s*$", "", t, flags=re.M)
    return clean(t)


def speeches_section(iso2: str, d: date) -> Section:
    items = bis_speeches.as_of(iso2, d)
    items = sorted(items, key=lambda e: (-e.public_from.toordinal(), e.title, e.url))[:SPEECHES_MAX]
    if not items:
        return Section("speeches", "Central bank speeches",
                       "No speeches by this country's central bank in the 365 days before this date.")
    parts = []
    for e in items:
        delivered = e.note.split(";")[0].replace("delivered ", "")
        parts.append(f"### {clean(e.title)} (delivered {delivered})\n{cut(_speech_text(e.text), SPEECH_CHARS)}")
    return Section("speeches", f"Central bank speeches ({len(items)} most recent, BIS archive)",
                   cut("\n\n".join(parts), BUDGET["speeches"]), [_ledger(e) for e in items])


_H2 = re.compile(r"^==([^=].*?)==\s*$", re.M)


def wiki_sections(text: str) -> list[tuple[str, str]]:
    """[(heading, body)], the lead first with heading ''."""
    out, last, heading = [], 0, ""
    for m in _H2.finditer(text):
        out.append((heading, text[last:m.start()]))
        heading, last = m.group(1).strip(), m.end()
    out.append((heading, text[last:]))
    return [(h, clean(re.sub(r"^=+\s*(.*?)\s*=+\s*$", r"\1:", b, flags=re.M))) for h, b in out if b.strip()]


def wiki_excerpt(text: str, limit: int, country_article: bool) -> str:
    secs = wiki_sections(text)
    if country_article:  # the lead, then the economy, politics and history sections
        lead = [s for s in secs if s[0] == ""]
        rest = [s for s in secs if s[0] and WIKI_KEEP.search(s[0])]
        rest.sort(key=lambda s: (0 if re.search("econom", s[0], re.I) else
                                 1 if re.search("politic|government|foreign", s[0], re.I) else 2))
        secs = lead + rest
    out, left = [], limit
    for heading, body in secs:
        block = (f"{heading}:\n" if heading else "") + body
        if left < 300:
            break
        block = cut(block, left)
        out.append(block)
        left -= len(block) + 2
    return "\n\n".join(out)


def wikipedia_section(iso2: str, d: date) -> Section:
    items = wikipedia.as_of(iso2, d, offline=True)
    if not items:
        return Section("wikipedia", "Wikipedia", "No Wikipedia article existed before this date.")
    per = BUDGET["wikipedia"] // len(items)
    parts = []
    for i, e in enumerate(items):
        saved = e.note.split("saved ")[-1][:10]
        parts.append(f"### {e.title} (version of {saved})\n"
                     + wiki_excerpt(e.text, per - 60, country_article=(i == 0 and not e.title.startswith("Econom"))))
    return Section("wikipedia", "Wikipedia (English), as the articles stood before this date",
                   cut("\n\n".join(parts), BUDGET["wikipedia"]), [_ledger(e) for e in items])


SECTIONS = (weo_section, wgi_section, gdelt_section, speeches_section, wikipedia_section)


# ── dossier ────────────────────────────────────────────────────────────────────

def build(iso2: str, d: date) -> dict:
    if d > date.today():
        raise ValueError(f"{d} has not arrived yet: sources fetched now would be incomplete for it")
    country = BY_ISO2[iso2]
    sections = [f(iso2, d) for f in SECTIONS]
    for s in sections:
        late = [i for i in s.items if date.fromisoformat(i["public_from"]) >= d]
        if late:
            raise AssertionError(f"{iso2} {d}: {s.key} item public on {late[0]['public_from']}")
    header = cut(f"Country dossier: {country.name}\nInformation available before {d.day} "
                 f"{d:%B} {d.year}. Every item below was public before that date.", HEADER_CHARS)
    text = header + "".join(f"\n\n## {n}. {s.title}\n{s.body}" for n, s in enumerate(sections, 1))
    text = unicodedata.normalize("NFC", text)
    if len(text) > MAX_CHARS:
        raise AssertionError(f"{iso2} {d}: {len(text)} chars, over {MAX_CHARS}")
    return {
        "id": f"{iso2}-{d.isoformat()}", "iso2": iso2, "forecast_date": d.isoformat(),
        "format": FORMAT_VERSION, "text": text, "chars": len(text),
        "approx_tokens": round(len(text) / CHARS_PER_TOKEN),
        "sections": {s.key: {"title": s.title, "chars": len(s.body), "empty": not s.items} for s in sections},
        "evidence": [dict(i, section=s.key) for s in sections for i in s.items],
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def dump(record: dict) -> str:
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def build_all(years=YEARS, folder: Path = FOLDER) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    lines, manifest = [], {}
    for c in COUNTRIES:
        for y in years:
            r = build(c.iso2, date(y, 1, 1))
            lines.append(dump(r))
            manifest[r["id"]] = {"sha256": r["sha256"], "chars": r["chars"]}
            print(f"\r{r['id']}", end="", file=sys.stderr)
    body = "\n".join(lines) + "\n"
    (folder / "dossiers.jsonl").write_text(body, encoding="utf-8", newline="\n")
    summary = {"format": FORMAT_VERSION, "count": len(manifest),
               "sha256_jsonl": hashlib.sha256(body.encode("utf-8")).hexdigest(),
               "sha256_texts": hashlib.sha256("".join(v["sha256"] for _, v in sorted(manifest.items()))
                                              .encode()).hexdigest(),
               "dossiers": manifest}
    (folder / "manifest.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n",
                                          encoding="utf-8", newline="\n")
    return summary


if __name__ == "__main__":
    s = build_all()
    print(f"\n{s['count']} dossiers; texts hash {s['sha256_texts']}")
