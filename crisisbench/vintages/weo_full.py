"""Full WEO databases, one file per vintage, joined to the historical forecasts file.

The historical file (weo.py) has three indicators and ends with the October 2022
vintage. Later vintages come from the full databases in data/raw/crisisbench/weo_vintages/:

- imf.org archive files, weo<mon><year>all.xls: tab-separated text (UTF-16 or
  ASCII) with one row per country and indicator and one column per year;
- IMF Data Portal export, dataset_*IMF.RES_WEO*.csv: one row per series
  (SERIES_CODE "ARG.NGDP_RPCH.A") and one column per year. Its vintage is read
  from PUBLICATION_DATE, which must be the same on every row.

Both use the WEO subject codes, and the historical file's sheets map onto them:
ngdp_rpch -> NGDP_RPCH, pcpi_pch -> PCPIPCH, bca_gdp_bp6 -> BCA_NGDPD.

Run:  python -m crisisbench.vintages.weo_full   (prints the vintages held per indicator)
"""

from __future__ import annotations

import codecs
import csv
import io
import re
from datetime import date, datetime
from pathlib import Path

from crisisbench import RAW_DIR
from crisisbench.vintages.weo import SOURCES, Table, Vintage, _num, load as load_historical

FOLDER = RAW_DIR / "weo_vintages"
HISTORICAL_CODES = {"ngdp_rpch": "NGDP_RPCH", "pcpi_pch": "PCPIPCH", "bca_gdp_bp6": "BCA_NGDPD"}
# Indicators kept from the full databases: the three with full history back to 1990,
# plus fiscal and labour indicators available only from the full files.
INDICATORS = ("NGDP_RPCH", "PCPIPCH", "BCA_NGDPD", "PCPIEPCH", "GGXWDG_NGDP", "GGXCNL_NGDP", "LUR")
_ARCHIVE_NAME = re.compile(r"weo(apr|oct|sep)(\d{4})all", re.I)


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw[:2] in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE) or raw[1:2] == b"\x00":
        return raw.decode("utf-16" if raw[:2] in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE) else "utf-16-le")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"{path.name}: unknown text encoding")


def _add(out: dict[str, Table], code: str, iso3: str, v: Vintage, years: dict[int, float]) -> None:
    if code in INDICATORS and iso3 and years:
        out.setdefault(code, {}).setdefault(iso3.upper(), {})[v] = years


def read_archive(path: Path) -> tuple[Vintage, dict[str, Table]]:
    m = _ARCHIVE_NAME.search(path.name)
    if not m:
        raise ValueError(f"{path.name}: expected a name like weoapr2024all.xls")
    v = Vintage(int(m.group(2)), "S" if m.group(1).lower() == "apr" else "F")
    rows = list(csv.reader(io.StringIO(_read_text(path)), delimiter="\t"))
    header = rows[0]
    footer = " ".join(" ".join(r) for r in rows[-3:])
    if str(v.year) not in footer or v.label.split()[0][:3].lower() not in footer.lower():
        raise ValueError(f"{path.name}: footer does not name the {v.label} database")
    iso_i, code_i = header.index("ISO"), header.index("WEO Subject Code")
    year_cols = {i: int(c) for i, c in enumerate(header) if c.strip().isdigit()}
    out: dict[str, Table] = {}
    for r in rows[1:]:
        if len(r) <= code_i:
            continue
        years = {y: x for i, y in year_cols.items() if i < len(r) and (x := _num(r[i])) is not None}
        _add(out, r[code_i].strip(), r[iso_i].strip(), v, years)
    return v, out


def read_portal(path: Path) -> tuple[Vintage, dict[str, Table]]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    dates = {r["PUBLICATION_DATE"][:10] for r in rows}
    if len(dates) != 1:
        raise ValueError(f"{path.name}: mixed publication dates {sorted(dates)}")
    published = datetime.strptime(dates.pop(), "%Y-%m-%d").date()
    if published.month not in (4, 9, 10):
        raise ValueError(f"{path.name}: published {published}, not an April or autumn WEO")
    v = Vintage(published.year, "S" if published.month == 4 else "F")
    out: dict[str, Table] = {}
    for r in rows:
        parts = r["SERIES_CODE"].split(".")
        if len(parts) != 3 or parts[2] != "A":
            continue
        years = {int(k): x for k, val in r.items() if k and k.isdigit() and (x := _num(val)) is not None}
        _add(out, parts[1], parts[0], v, years)
    return v, out


def read_folder(folder: Path = FOLDER) -> dict[str, Table]:
    out: dict[str, Table] = {}
    seen: dict[Vintage, str] = {}
    for path in sorted(folder.glob("*")):
        if _ARCHIVE_NAME.search(path.name):
            v, tables = read_archive(path)
        elif "IMF.RES_WEO" in path.name and path.suffix.lower() == ".csv":
            v, tables = read_portal(path)
        else:
            continue
        if v in seen:
            raise ValueError(f"{v.label} appears twice: {seen[v]} and {path.name}")
        seen[v] = path.name
        for code, table in tables.items():
            for iso3, by_vintage in table.items():
                out.setdefault(code, {}).setdefault(iso3, {}).update(by_vintage)
    return out


def load_all(historical: Path | None = None, folder: Path = FOLDER) -> dict[str, Table]:
    """Indicator code -> iso3 -> vintage -> year -> value, from both sources. Where both
    hold the same vintage, the historical file wins (it is the IMF's curated record)."""
    out = read_folder(folder)
    if SOURCES["weo"].files() or historical:
        for sheet, table in load_historical(historical).items():
            code = HISTORICAL_CODES.get(sheet)
            if code is None:
                continue
            for iso3, by_vintage in table.items():
                out.setdefault(code, {}).setdefault(iso3, {}).update(by_vintage)
    return out


def vintages_held(tables: dict[str, Table]) -> dict[str, list[Vintage]]:
    return {code: sorted({v for s in t.values() for v in s}) for code, t in tables.items()}


def missing_vintages(tables: dict[str, Table], code: str, since: Vintage, until: date) -> list[Vintage]:
    from crisisbench.vintages.weo import all_vintages
    held = set(vintages_held(tables).get(code, []))
    return [v for v in all_vintages(until) if v >= since and v not in held]


if __name__ == "__main__":
    t = load_all()
    for code, vs in vintages_held(t).items():
        print(f"{code}: {len(vs)} vintages, {vs[0]}..{vs[-1]}; missing since S1999: "
              f"{[str(v) for v in missing_vintages(t, code, Vintage(1999, 'S'), date.today())]}")
