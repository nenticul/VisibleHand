"""Wikipedia articles exactly as they stood before the forecast date.

Source: the English Wikipedia API. For each country, two articles: the country
article and "Economy of <country>". For a forecast date d, the revision used is the
latest one saved strictly before d (rvstart = d minus one second, rvdir=older).

Raw wikitext is used, never the rendered page: rendering an old revision expands
templates in their current versions, which can put today's figures into an old
page. Templates (infoboxes, citation templates) are removed from the text instead.
Wikipedia started in January 2001, and many articles later still, so early years
often have no revision; that is recorded, not filled.

Revisions are cached under data/raw/crisisbench/wikipedia/, one gzip JSON per
article and date, so a run is reproducible and the API is asked only once.
"""

from __future__ import annotations

import gzip
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from crisisbench import RAW_DIR
from crisisbench.sources import Evidence, assert_no_future
from crisisbench.universe import BY_ISO2

CACHE_DIR = RAW_DIR / "wikipedia"
API = "https://en.wikipedia.org/w/api.php"
SOURCE = "English Wikipedia (revision before the forecast date)"
USER_AGENT = "crisisbench-research/0.1 (academic research on forecasting)"

TITLES = {  # Wikipedia's current article names, where they differ from the universe's names
    "CI": "Ivory Coast", "CZ": "Czech Republic",
}
THE = {"US", "GB", "NL", "DO", "CZ"}  # "Economy of the United States", ...


def titles(iso2: str) -> list[str]:
    name = TITLES.get(iso2, BY_ISO2[iso2].name)
    return [name, f"Economy of {'the ' if iso2 in THE else ''}{name}"]


def _cache_path(title: str, forecast_date: date) -> Path:
    safe = re.sub(r"[^A-Za-z0-9]+", "_", title)
    return CACHE_DIR / safe / f"{forecast_date.isoformat()}.json.gz"


class NotCached(LookupError):
    """offline=True and the revision is not in the cache: run fetch_all() first."""


def fetch_revision(title: str, forecast_date: date, offline: bool = False) -> dict | None:
    """The latest revision saved strictly before forecast_date, or None if none exists."""
    path = _cache_path(title, forecast_date)
    if path.exists():
        cached = json.loads(gzip.decompress(path.read_bytes()))
        return cached or None
    if offline:
        raise NotCached(f"{title} as of {forecast_date}")
    if forecast_date > date.today():
        raise ValueError(f"{forecast_date} has not arrived yet; a revision fetched now could still change")
    cutoff = datetime.combine(forecast_date, datetime.min.time(), tzinfo=timezone.utc) - timedelta(seconds=1)
    params = {
        "action": "query", "format": "json", "formatversion": "2", "prop": "revisions",
        "titles": title, "rvlimit": "1", "rvdir": "older", "rvslots": "main",
        "rvstart": cutoff.strftime("%Y-%m-%dT%H:%M:%SZ"), "rvprop": "ids|timestamp|content",
        "redirects": "1", "maxlag": "5",
    }
    req = urllib.request.Request(f"{API}?{urllib.parse.urlencode(params)}", headers={"User-Agent": USER_AGENT})
    for attempt in range(20):
        try:
            payload = json.load(urllib.request.urlopen(req, timeout=60))
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 19:
                raise
            # Wikipedia's limit for anonymous clients: wait as long as it asks
            time.sleep(int(e.headers.get("Retry-After") or 30) + 1)
    time.sleep(1.0)  # be polite to the API
    pages = payload.get("query", {}).get("pages", [])
    revs = pages[0].get("revisions") if pages else None
    result = {}
    if revs:
        r = revs[0]
        result = {"title": pages[0]["title"], "revid": r["revid"], "timestamp": r["timestamp"],
                  "wikitext": r["slots"]["main"].get("content", "")}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(json.dumps(result).encode("utf-8")))
    tmp.replace(path)  # never leave a half-written file in the cache
    return result or None


_REDIRECT = re.compile(r"^\s*#REDIRECT\s*\[\[([^\]|#]+)", re.I)


def resolve(title: str, forecast_date: date, hops: int = 3, offline: bool = False) -> dict | None:
    """fetch_revision, following redirects as they stood on the date (a title that is an
    article today may have been a redirect then, and the reverse)."""
    rev = fetch_revision(title, forecast_date, offline)
    for _ in range(hops):
        m = _REDIRECT.match(rev["wikitext"]) if rev else None
        if not m:
            return rev
        rev = fetch_revision(m.group(1).strip(), forecast_date, offline)
    return None


def _strip_templates(text: str) -> str:
    out, depth, i = [], 0, 0
    while i < len(text):
        if text.startswith("{{", i):
            depth += 1
            i += 2
        elif text.startswith("}}", i) and depth:
            depth -= 1
            i += 2
        else:
            if depth == 0:
                out.append(text[i])
            i += 1
    return "".join(out)


_MEDIA = re.compile(r"\[\[\s*(?:File|Image|Category)\s*:", re.I)


def _strip_media(text: str) -> str:
    """Remove [[File:...]] links, whose captions can hold nested [[links]]."""
    out, i = [], 0
    for m in _MEDIA.finditer(text):
        if m.start() < i:
            continue
        out.append(text[i:m.start()])
        depth, j = 0, m.start()
        while j < len(text):
            if text.startswith("[[", j):
                depth, j = depth + 1, j + 2
            elif text.startswith("]]", j):
                depth, j = depth - 1, j + 2
                if depth == 0:
                    break
            else:
                j += 1
        i = j
    out.append(text[i:])
    return "".join(out)


def plain_text(wikitext: str) -> str:
    t = re.sub(r"<!--.*?-->", "", wikitext, flags=re.S)
    t = re.sub(r"<ref[^>/]*/>", "", t)
    t = re.sub(r"<ref[^>]*>.*?</ref>", "", t, flags=re.S)
    t = _strip_templates(t)
    t = re.sub(r"\{\|.*?\|\}", "", t, flags=re.S)                      # tables
    t = _strip_media(t)
    t = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]+)\]\]", r"\1", t)              # [[a|b]] -> b
    t = re.sub(r"\[https?://\S+\s*([^\]]*)\]", r"\1", t)                 # external links
    t = re.sub(r"'{2,}", "", t)
    t = re.sub(r"<[^>]+>", "", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def as_of(iso2: str, forecast_date: date, offline: bool = False) -> list[Evidence]:
    out = []
    for title in titles(iso2):
        rev = resolve(title, forecast_date, offline=offline)
        if not rev or any(rev["title"] == e.title for e in out):
            continue
        saved = datetime.strptime(rev["timestamp"], "%Y-%m-%dT%H:%M:%SZ").date()
        out.append(Evidence(SOURCE, iso2, saved, rev["title"], plain_text(rev["wikitext"]),
                            url=f"https://en.wikipedia.org/w/index.php?oldid={rev['revid']}",
                            note=f"revision {rev['revid']} saved {rev['timestamp']}"))
    return assert_no_future(out, forecast_date)


def fetch_all(years: range = range(2000, 2026)) -> None:
    """Fill the cache for every country and backtest date (1 January of each year). Resumable."""
    import sys
    from crisisbench.universe import COUNTRIES
    log = CACHE_DIR / "fetch.log"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(t, date(y, 1, 1)) for c in COUNTRIES for y in years for t in titles(c.iso2)]
    failed = 0
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(f"{datetime.now():%Y-%m-%d %H:%M} start: {len(jobs)} revisions\n")
        for i, (title, d) in enumerate(jobs, 1):
            for attempt in range(3):
                try:
                    resolve(title, d)
                    break
                except Exception as e:
                    if attempt == 2:
                        failed += 1
                        fh.write(f"FAILED {title} {d}: {e}\n")
                    time.sleep(10 * (attempt + 1))
            if i % 200 == 0:
                fh.write(f"{datetime.now():%H:%M} {i}/{len(jobs)}, {failed} failed\n")
                fh.flush()
        fh.write(f"{datetime.now():%Y-%m-%d %H:%M} finished: {len(jobs)} revisions, {failed} failed\n")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    fetch_all()
