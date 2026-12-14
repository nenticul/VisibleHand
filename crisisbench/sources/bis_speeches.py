"""Central bankers' speeches: the BIS full-text archive (1996 onward).

Source: https://www.bis.org/speeches/central-bank/download (speeches.zip; the BIS
offers it for manual or programmatic download). One row per speech: url, title,
description, date, text, author.

When a speech became public. The 'date' field is when it was delivered, but the
BIS often posted the text later (median 5 days, 95th percentile 71 days), and some
delivery dates are typos (one is in 2027). A speech counts as public from the later
of its delivery date and its BIS posting date, read from the URL: r090623c.pdf was
posted on 23 June 2009, /speeches/20260817-... on 17 August 2026. A speech with no
readable posting date is left out.

Country: the speaker's institution, taken as the first central bank named in the
description ("Speech by ..., Governor of the State Bank of Pakistan, at ..."). Speeches
by regional central banks (ECB, BCEAO, BEAC) are not assigned to a country.
"""

from __future__ import annotations

import csv
import io
import re
import urllib.request
import zipfile
from datetime import date
from functools import lru_cache
from pathlib import Path

from crisisbench import RAW_DIR
from crisisbench.sources import Evidence, assert_no_future

FOLDER = RAW_DIR / "bis_speeches"
ARCHIVE = FOLDER / "speeches.zip"
URL = "https://www.bis.org/pages/download-central-bankers-speeches/speeches.zip"
SOURCE = "BIS central bankers' speeches"

CENTRAL_BANKS = {
    "AR": ["Central Bank of Argentina", "Central Bank of the Argentine Republic", "Banco Central de la República Argentina"],
    "AU": ["Reserve Bank of Australia"], "BD": ["Bangladesh Bank"], "BR": ["Central Bank of Brazil"],
    "CA": ["Bank of Canada"], "CH": ["Swiss National Bank"], "CL": ["Central Bank of Chile"],
    "CN": ["People's Bank of China"], "CO": ["Bank of the Republic, Colombia", "Banco de la República", "Central Bank of Colombia"],
    "DE": ["Deutsche Bundesbank"], "EG": ["Central Bank of Egypt"], "ES": ["Bank of Spain"],
    "ET": ["National Bank of Ethiopia"], "FR": ["Bank of France"], "GB": ["Bank of England"],
    "GH": ["Bank of Ghana"], "GR": ["Bank of Greece"],
    "HU": ["Central Bank of Hungary", "Magyar Nemzeti Bank", "National Bank of Hungary"],
    "ID": ["Bank Indonesia"], "IN": ["Reserve Bank of India"], "IT": ["Bank of Italy"],
    "JP": ["Bank of Japan"], "KE": ["Central Bank of Kenya"], "KR": ["Bank of Korea"],
    "LB": ["Central Bank of Lebanon", "Banque du Liban"], "LK": ["Central Bank of Sri Lanka"],
    "MA": ["Bank Al-Maghrib", "Bank al-Maghrib"], "MX": ["Bank of Mexico"],
    "MY": ["Central Bank of Malaysia", "Bank Negara Malaysia"], "NG": ["Central Bank of Nigeria"],
    "NL": ["Netherlands Bank", "De Nederlandsche Bank"], "PE": ["Central Reserve Bank of Peru"],
    "PH": ["Bangko Sentral ng Pilipinas", "Central Bank of the Philippines"],
    "PK": ["State Bank of Pakistan"], "PL": ["National Bank of Poland"],
    "RU": ["Bank of Russia", "Central Bank of the Russian Federation"],
    "SA": ["Saudi Arabian Monetary Agency", "Saudi Arabian Monetary Authority", "Saudi Central Bank"],
    "TH": ["Bank of Thailand"], "TR": ["Central Bank of the Republic of Turkey", "Central Bank of the Republic of Türkiye", "Central Bank of Turkey"],
    "UA": ["National Bank of Ukraine"],
    "US": ["Board of Governors of the Federal Reserve System", "Federal Reserve Bank of", "US Federal Reserve", "Federal Reserve System"],
    "VE": ["Central Bank of Venezuela"], "VN": ["State Bank of Vietnam"], "ZA": ["South African Reserve Bank"],
    "IR": ["Central Bank of the Islamic Republic of Iran", "Central Bank of Iran"], "CZ": ["Czech National Bank"],
    "DZ": ["Bank of Algeria"], "IQ": ["Central Bank of Iraq"], "LY": ["Central Bank of Libya"],
    "RO": ["National Bank of Romania"], "UY": ["Central Bank of Uruguay"], "HR": ["Croatian National Bank"],
    "TN": ["Central Bank of Tunisia"], "DO": ["Central Bank of the Dominican Republic"],
    "SK": ["National Bank of Slovakia"], "EC": ["Central Bank of Ecuador"], "GT": ["Bank of Guatemala"],
    "OM": ["Central Bank of Oman"], "UZ": ["Central Bank of Uzbekistan", "Central Bank of the Republic of Uzbekistan"],
    "KZ": ["National Bank of Kazakhstan", "National Bank of the Republic of Kazakhstan"],
    "SY": ["Central Bank of Syria"], "CR": ["Central Bank of Costa Rica"], "BG": ["Bulgarian National Bank"],
    "TZ": ["Bank of Tanzania"], "BY": ["National Bank of the Republic of Belarus", "National Bank of Belarus"],
    "SV": ["Central Reserve Bank of El Salvador"], "LT": ["Bank of Lithuania"], "SD": ["Central Bank of Sudan"],
    "JM": ["Bank of Jamaica"], "PY": ["Central Bank of Paraguay"], "MM": ["Central Bank of Myanmar"],
    "BO": ["Central Bank of Bolivia"], "JO": ["Central Bank of Jordan"], "YE": ["Central Bank of Yemen"],
    "LV": ["Bank of Latvia"], "ZW": ["Reserve Bank of Zimbabwe"], "TT": ["Central Bank of Trinidad and Tobago"],
}
_NAMES = sorted(((n.lower(), iso2) for iso2, names in CENTRAL_BANKS.items() for n in names), key=lambda x: -len(x[0]))
_OLD_URL = re.compile(r"/r(\d{2})(\d{2})(\d{2})[a-z]*\.(?:pdf|htm)", re.I)
_NEW_URL = re.compile(r"/speeches/(\d{4})(\d{2})(\d{2})-")


def fetch(path: Path = ARCHIVE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "crisisbench-research/0.1"})
    path.write_bytes(urllib.request.urlopen(req, timeout=600).read())
    return path


def posted_on(url: str) -> date | None:
    m = _OLD_URL.search(url)
    if m:
        yy, mm, dd = (int(g) for g in m.groups())
        try:
            return date(1900 + yy if yy >= 90 else 2000 + yy, mm, dd)
        except ValueError:
            return None
    m = _NEW_URL.search(url)
    if m:
        try:
            return date(*(int(g) for g in m.groups()))
        except ValueError:
            return None
    return None


def public_from(row: dict) -> date | None:
    posted = posted_on(row["url"])
    if posted is None:
        return None
    try:
        delivered = date.fromisoformat(row["date"][:10])
    except ValueError:
        return posted
    return max(posted, delivered)


def country_of(description: str) -> str | None:
    text = description.lower()
    hits = [(text.find(name), iso2) for name, iso2 in _NAMES if name in text]
    return min(hits)[1] if hits else None


@lru_cache(maxsize=1)
def _all(path: Path = ARCHIVE) -> tuple[Evidence, ...]:
    if not path.exists():
        fetch(path)
    csv.field_size_limit(10 ** 9)
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.endswith(".csv"))
        rows = csv.DictReader(io.TextIOWrapper(z.open(name), encoding="utf-8"))
        out = []
        for r in rows:
            iso2, when = country_of(r["description"]), public_from(r)
            if iso2 and when:
                out.append(Evidence(SOURCE, iso2, when, r["title"].strip(), r["text"], url=r["url"],
                                    note=f"delivered {r['date'][:10]}; {r['author'].strip()}"))
    return tuple(out)


def as_of(iso2: str, forecast_date: date, lookback_days: int = 365, path: Path = ARCHIVE) -> list[Evidence]:
    """Speeches by the country's central bank that were public in the lookback window
    before the forecast date, newest first."""
    items = [e for e in _all(path) if e.iso2 == iso2
             and 0 < (forecast_date - e.public_from).days <= lookback_days]
    return assert_no_future(sorted(items, key=lambda e: e.public_from, reverse=True), forecast_date)
