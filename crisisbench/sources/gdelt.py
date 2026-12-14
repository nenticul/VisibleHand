"""News event counts: GDELT 1.0 event data, 1999-2026, as country-month counts.

Source: https://data.gdeltproject.org/events/ (yearly files to 2005, monthly files
2006 to March 2013, then one file per day). Each file is downloaded, checked against
GDELT's MD5 list, reduced to counts, and deleted; only the counts are kept, in
data/raw/crisisbench/gdelt/counts/, one small JSON per file, so the run can stop and
resume. About 50 GB passes through; a few MB stay.

What is counted, per country and month, by where the event took place
(ActionGeo_CountryCode, a FIPS 10-4 code mapped to ISO 3166):
  all      every event
  quad1-4  verbal cooperation, material cooperation, verbal conflict, material conflict
  protest  CAMEO root 14
  coerce   CAMEO root 17
  violence CAMEO roots 18-20 (assault, fight, mass violence)
plus the number of events worldwide that month, because GDELT's coverage grows a
great deal over time (shares, not raw counts, are comparable across years).

When an event became public. From April 2013 each daily file holds the events GDELT
added that day, so an event counts in the month of its file. Before that, GDELT was
rebuilt in 2013 from the news archive, and an event counts in the month it happened
(SQLDATE): the reports it was coded from were public then, though the coding was not.

Known gaps (checked 14 December 2026, rerun twice): 20221110 and 20230323 return 404 and
20230322 fails its published MD5, so those three days are missing from the counts. Shares
of the world total are unaffected; raw counts for November 2022 and March 2023 are about
3% and 6% low.

December 2026 was counted up to the 12th. Rerun the download after 1 January 2027, before
the forward run, so the last month is complete.

Run:  python -m crisisbench.sources.gdelt download   (resumable; logs to gdelt/run.log)
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta
from pathlib import Path

from crisisbench import RAW_DIR
from crisisbench.sources import Evidence, assert_no_future

BASE = "https://data.gdeltproject.org/events/"
FOLDER = RAW_DIR / "gdelt"
COUNTS = FOLDER / "counts"
TMP = FOLDER / "tmp"
LOG = FOLDER / "run.log"
FIRST_YEAR, LAST_YEAR = 1999, 2026
USER_AGENT = "crisisbench-research/0.1 (academic research)"
SOURCE = "GDELT 1.0 events (country-month counts)"

# Column positions in the GDELT 1.0 event table (57 columns; 58 with SOURCEURL from April 2013).
SQLDATE, ROOT, QUAD, ACTION_COUNTRY = 1, 28, 29, 51

FIPS_TO_ISO2 = {
    "AR": "AR", "AS": "AU", "BG": "BD", "BR": "BR", "CA": "CA", "SZ": "CH", "CI": "CL", "CH": "CN",
    "CO": "CO", "GM": "DE", "EG": "EG", "SP": "ES", "ET": "ET", "FR": "FR", "UK": "GB", "GH": "GH",
    "GR": "GR", "HU": "HU", "ID": "ID", "IN": "IN", "IT": "IT", "JA": "JP", "KE": "KE", "KS": "KR",
    "LE": "LB", "CE": "LK", "MO": "MA", "MX": "MX", "MY": "MY", "NI": "NG", "NL": "NL", "PE": "PE",
    "RP": "PH", "PK": "PK", "PL": "PL", "RS": "RU", "SA": "SA", "TH": "TH", "TU": "TR", "UP": "UA",
    "US": "US", "VE": "VE", "VM": "VN", "SF": "ZA",
    "IR": "IR", "EZ": "CZ", "AG": "DZ", "IZ": "IQ", "LY": "LY", "RO": "RO", "UY": "UY", "HR": "HR",
    "TS": "TN", "DR": "DO", "LO": "SK", "EC": "EC", "IV": "CI", "GT": "GT", "MU": "OM", "UZ": "UZ",
    "KZ": "KZ", "SY": "SY", "CS": "CR", "BU": "BG", "TZ": "TZ", "BO": "BY", "PM": "PA", "CM": "CM",
    "ES": "SV", "LH": "LT", "SU": "SD", "JM": "JM", "PA": "PY", "BM": "MM", "BL": "BO", "JO": "JO",
    "YM": "YE", "LG": "LV", "ZI": "ZW", "TD": "TT",
}
_FILE = re.compile(r"^(\d{4})(\d{2})?(\d{2})?\.export\.CSV\.zip$|^(\d{4})\.zip$|^(\d{6})\.zip$", re.I)


def _get(url: str, timeout: int = 300) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(5):
        try:
            return urllib.request.urlopen(req, timeout=timeout).read()
        except Exception:
            if attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))
    raise RuntimeError("unreachable")


def file_list() -> list[tuple[str, str]]:
    """(file name, md5) for every event file from FIRST_YEAR to LAST_YEAR."""
    out = []
    for line in _get(BASE + "md5sums").decode().splitlines():
        parts = line.split()
        if len(parts) != 2:
            continue
        md5, name = parts
        m = re.match(r"(\d{4})", name)
        if m and FIRST_YEAR <= int(m.group(1)) <= LAST_YEAR and name.endswith(".zip"):
            out.append((name, md5))
    return sorted(out)


def file_date(name: str) -> date | None:
    """The publication day of a daily file; None for yearly and monthly back files."""
    m = re.match(r"(\d{4})(\d{2})(\d{2})\.export", name)
    return date(*(int(g) for g in m.groups())) if m else None


def count_file(data: bytes, name: str) -> dict:
    """Reduce one zipped file to {month: {iso2 or '_world': Counter}}."""
    published = file_date(name)
    out: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        inner = z.namelist()[0]
        with z.open(inner) as fh:
            for raw in io.TextIOWrapper(fh, encoding="utf-8", errors="replace"):
                cols = raw.rstrip("\n").split("\t")
                if len(cols) < 57:
                    continue
                when = cols[SQLDATE]
                if published:
                    month = published.strftime("%Y-%m")
                    if when > published.strftime("%Y%m%d"):
                        continue  # an event dated after its own file: a coding error
                else:
                    if len(when) != 8:
                        continue
                    month = f"{when[:4]}-{when[4:6]}"
                out[month]["_world"]["all"] += 1
                iso2 = FIPS_TO_ISO2.get(cols[ACTION_COUNTRY])
                if iso2 is None:
                    continue
                c = out[month][iso2]
                c["all"] += 1
                c[f"quad{cols[QUAD]}"] += 1
                root = cols[ROOT]
                if root == "14":
                    c["protest"] += 1
                elif root == "17":
                    c["coerce"] += 1
                elif root in ("18", "19", "20"):
                    c["violence"] += 1
    return {m: {k: dict(v) for k, v in d.items()} for m, d in out.items()}


def process(name: str, md5: str) -> str:
    target = COUNTS / (name + ".json")
    if target.exists():
        return "skip"
    data = _get(BASE + name, timeout=900)
    if hashlib.md5(data).hexdigest() != md5:
        raise ValueError(f"{name}: MD5 mismatch")
    counts = count_file(data, name)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(counts), encoding="utf-8")
    tmp.replace(target)
    return "done"


def download(workers: int = 3) -> None:
    COUNTS.mkdir(parents=True, exist_ok=True)
    files = file_list()
    todo = [(n, m) for n, m in files if not (COUNTS / (n + ".json")).exists()]
    with open(LOG, "a", encoding="utf-8") as log:
        log.write(f"{datetime.now():%Y-%m-%d %H:%M} start: {len(files)} files, {len(todo)} to do\n")
        log.flush()
        done = failed = 0
        with ThreadPoolExecutor(workers) as pool:
            futures = {pool.submit(process, n, m): n for n, m in todo}
            for f in as_completed(futures):
                name = futures[f]
                try:
                    f.result()
                    done += 1
                except Exception as e:  # keep going; a rerun retries failures
                    failed += 1
                    log.write(f"{datetime.now():%H:%M} FAILED {name}: {e}\n")
                if done % 25 == 0 or failed:
                    log.write(f"{datetime.now():%H:%M} {done}/{len(todo)} done, {failed} failed\n")
                log.flush()
        log.write(f"{datetime.now():%Y-%m-%d %H:%M} finished: {done} done, {failed} failed\n")


def monthly(counts_dir: Path = COUNTS) -> dict[str, dict[str, Counter]]:
    """month -> iso2 or '_world' -> counts, summed over all processed files."""
    out: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for p in sorted(counts_dir.glob("*.json")):
        for month, by_country in json.loads(p.read_text(encoding="utf-8")).items():
            for key, c in by_country.items():
                out[month][key].update(c)
    return out


def _months_before(forecast_date: date, n: int) -> list[str]:
    y, m = forecast_date.year, forecast_date.month
    out = []
    for _ in range(n):
        m -= 1
        if m == 0:
            y, m = y - 1, 12
        out.append(f"{y}-{m:02d}")
    return out[::-1]


def as_of(iso2: str, forecast_date: date, months: int = 12, table: dict | None = None) -> list[Evidence]:
    """Counts for the complete calendar months before the forecast date, with the
    country's share of all events worldwide in each month."""
    table = table if table is not None else monthly()
    window = _months_before(forecast_date, months)
    values = {}
    for month in window:
        c = table.get(month, {}).get(iso2)
        world = table.get(month, {}).get("_world", {}).get("all", 0)
        if c and world:
            values[month] = {**dict(c), "world_all": world,
                             "share_all_per_10k": round(1e4 * c.get("all", 0) / world, 3)}
    if not values:
        return []
    # A month's counts are complete on its last day; every window month ends before the forecast date.
    y, m = (int(x) for x in max(values).split("-"))
    last_day = date(y + m // 12, m % 12 + 1, 1) - timedelta(days=1)
    return assert_no_future([Evidence(SOURCE, iso2, last_day, f"GDELT events, {window[0]} to {window[-1]}",
                                      values=values)], forecast_date)

if __name__ == "__main__":
    if sys.argv[1:] == ["download"]:
        download()
    else:
        print(__doc__)
