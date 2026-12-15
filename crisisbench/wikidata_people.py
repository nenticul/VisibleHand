"""Check and complete the people in the Wikidata name tables, through the entity API.

The leaders query (crisisbench.names) returns some holders without an English label,
fictional office holders (television prime ministers carry the same "position held"
statement) and no central bank governors. This module fixes all three with the
Wikidata Action API (wbgetentities and search), which serves entities in batches of 50
and is not subject to the query service's throttling:

- people.json:    for every person id, the English label, English aliases, and whether
                  the item is an instance of human (Q5);
- governors.json: rows in the leaders format, for every holder of each central bank's
                  head office (P2388 on the bank), with their P39 start and end dates.

Cached under data/raw/crisisbench/wikidata/. Run: python -m crisisbench.wikidata_people
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date

from crisisbench.names import CACHE, USER_AGENT
from crisisbench.universe import COUNTRIES

API = "https://www.wikidata.org/w/api.php"
HUMAN = "Q5"


def _api(params: dict) -> dict:
    params = {**params, "format": "json", "maxlag": "5"}
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(params), headers={"User-Agent": USER_AGENT})
    for attempt in range(12):
        try:
            data = json.load(urllib.request.urlopen(req, timeout=60))
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or attempt == 11:
                raise
            wait = max(int(e.headers.get("Retry-After") or 30), 10 * 2 ** min(attempt, 5)) + 1
            print(f"wikidata api {e.code}: waiting {wait}s", flush=True)
            time.sleep(wait)
            continue
        if data.get("error", {}).get("code") == "maxlag":        # servers busy: wait as asked
            time.sleep(10)
            continue
        if "error" in data:
            raise RuntimeError(data["error"])
        time.sleep(3)                                            # one request every 3 s at most
        return data
    raise RuntimeError("wikidata api kept refusing")


def entities(ids: list[str], props: str = "labels|aliases|claims|sitelinks") -> dict[str, dict]:
    out = {}
    ids = list(dict.fromkeys(ids))
    for i in range(0, len(ids), 50):
        data = _api({"action": "wbgetentities", "ids": "|".join(ids[i:i + 50]), "props": props,
                     "languages": "en|mul", "sitefilter": "enwiki"})
        out.update({k: v for k, v in data.get("entities", {}).items() if "missing" not in v})
    return out


def _ids(entity: dict, prop: str) -> list[str]:
    return [c["mainsnak"]["datavalue"]["value"]["id"] for c in entity.get("claims", {}).get(prop, [])
            if c["mainsnak"].get("datavalue")]


def _time(claim: dict, prop: str) -> str:
    for q in claim.get("qualifiers", {}).get(prop, []):
        if q.get("datavalue"):
            return q["datavalue"]["value"]["time"].lstrip("+")
    return ""


def _search(query: str) -> list[str]:
    data = _api({"action": "query", "list": "search", "srsearch": query, "srnamespace": 0, "srlimit": 500})
    return [h["title"] for h in data["query"]["search"]]


def _label(e: dict) -> str:
    """English label; else the multilingual ("mul") label, which since 2024 replaces the
    English one on many people's items; else the English Wikipedia title."""
    labels = e.get("labels", {})
    for lang in ("en", "mul"):
        if labels.get(lang, {}).get("value"):
            return labels[lang]["value"]
    title = e.get("sitelinks", {}).get("enwiki", {}).get("title", "")
    return re.sub(r"\s*\([^)]*\)$", "", title)


def _aliases(e: dict) -> list[str]:
    return [a["value"] for lang in ("en", "mul") for a in e.get("aliases", {}).get(lang, [])]


ENWIKI = {"CI": "Ivory Coast", "GE": "Georgia (country)", "KR": "South Korea", "CZ": "Czech Republic"}


def _iso2(e: dict) -> str:
    vals = [cl["mainsnak"].get("datavalue", {}).get("value") for cl in e.get("claims", {}).get("P297", [])]
    return vals[0] if vals else ""


def country_ids() -> dict[str, str]:
    """Country items by English Wikipedia title (50 a call), checked by their ISO code;
    a search only for the few titles that do not resolve."""
    want = {c.iso2: ENWIKI.get(c.iso2, c.name) for c in COUNTRIES}
    out = {}
    titles = list(want.values())
    for i in range(0, len(titles), 50):
        data = _api({"action": "wbgetentities", "sites": "enwiki", "titles": "|".join(titles[i:i + 50]),
                     "props": "claims"})
        for q, e in data.get("entities", {}).items():
            if "missing" not in e and _iso2(e) in want:
                out[_iso2(e)] = q
    for iso, title in want.items():
        if iso not in out:                       # redirects or other titles
            ents = entities(_search(f"haswbstatement:P297={iso}")[:5], "claims")
            out.update({iso: q for q, e in ents.items() if _iso2(e) == iso})
    return out


def governors() -> list[dict]:
    countries = country_ids()
    cents = entities(list(countries.values()), "claims")
    banks = {iso: _ids(cents[q], "P1304") for iso, q in countries.items() if q in cents}
    bank_ents = entities([b for bs in banks.values() for b in bs], "claims")
    office_iso = {o: iso for iso, bs in banks.items() for b in bs if b in bank_ents
                  for o in _ids(bank_ents[b], "P2388")}
    offices = sorted(office_iso)
    holder_ids: list[str] = []
    for i in range(0, len(offices), 20):         # haswbstatement takes "|" as OR
        holder_ids += _search("haswbstatement:" + "|".join(f"P39={o}" for o in offices[i:i + 20]))
    rows = []
    for pid, e in entities(holder_ids).items():
        for cl in e.get("claims", {}).get("P39", []):
            office = cl["mainsnak"].get("datavalue", {}).get("value", {}).get("id")
            if office not in office_iso:
                continue
            rows.append({"iso": office_iso[office], "role": "governor",
                         "p": "http://www.wikidata.org/entity/" + pid, "pLabel": _label(e),
                         "s": _time(cl, "P580"), "e": _time(cl, "P582"), "office": office})
            rows += [{**rows[-1], "pAlt": a} for a in _aliases(e)]
    return rows


def people(ids: list[str]) -> dict[str, dict]:
    ents = entities(ids)
    return {q: {"label": _label(e), "aliases": _aliases(e), "human": HUMAN in _ids(e, "P31")}
            for q, e in ents.items()}


def fetch(refresh: bool = False) -> None:
    gpath, ppath = CACHE / "governors.json", CACHE / "people.json"
    if refresh or not gpath.exists():
        rows = governors()
        gpath.write_text(json.dumps({"fetched": date.today().isoformat(), "rows": rows}, ensure_ascii=False),
                         encoding="utf-8")
        print(f"governors: {len(rows)} rows", flush=True)
    if refresh or not ppath.exists():
        leaders = json.loads((CACHE / "leaders.json").read_text(encoding="utf-8"))["rows"]
        ids = sorted({r["p"].rsplit("/", 1)[-1] for r in leaders})
        info = people(ids)
        ppath.write_text(json.dumps({"fetched": date.today().isoformat(), "people": info}, ensure_ascii=False),
                         encoding="utf-8")
        print(f"people: {len(info)} checked, {sum(not v['human'] for v in info.values())} not human", flush=True)


def patch_labels() -> None:
    """Refetch only the people and governors whose cached label is empty."""
    ppath, gpath = CACHE / "people.json", CACHE / "governors.json"
    pdata, gdata = json.loads(ppath.read_text(encoding="utf-8")), json.loads(gpath.read_text(encoding="utf-8"))
    empty = [q for q, v in pdata["people"].items() if not v["label"]]
    empty += [r["p"].rsplit("/", 1)[-1] for r in gdata["rows"] if not r["pLabel"]]
    fixed = people(sorted(set(empty)))
    for q, v in fixed.items():
        if q in pdata["people"]:
            pdata["people"][q] = v
    for r in gdata["rows"]:
        q = r["p"].rsplit("/", 1)[-1]
        if not r["pLabel"] and q in fixed:
            r["pLabel"] = fixed[q]["label"]
    ppath.write_text(json.dumps(pdata, ensure_ascii=False), encoding="utf-8")
    gpath.write_text(json.dumps(gdata, ensure_ascii=False), encoding="utf-8")
    print(f"labels: {len(set(empty))} empty, {sum(bool(v['label']) for v in fixed.values())} filled", flush=True)


if __name__ == "__main__":
    import sys
    patch_labels() if "--patch-labels" in sys.argv else fetch()
