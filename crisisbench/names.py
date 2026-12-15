"""Names that identify a country, by year: for anonymising (item 8) and for identity
transplants (item 10b).

Per country: its names and demonyms, capital and largest cities, currency (with
history), central bank, heads of state and government with their terms, and central
bank governors (Wikidata, plus speakers in the BIS speech archive). Fetched once from
the Wikidata query service and cached under data/raw/crisisbench/wikidata/; then
crisisbench.wikidata_people adds governors, fills labels the query service leaves out,
and marks which office holders are human (fictional prime ministers are dropped). A
holder without a start date is dropped too, since it cannot be placed in time.

Wikidata describes the world as it is now, but only names are taken from it, never
outcomes, and a transplant inserts only the names that were in place in the year of
the forecast.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache

from crisisbench import RAW_DIR
from crisisbench.universe import COUNTRIES

CACHE = RAW_DIR / "wikidata"
ENDPOINT = "https://query.wikidata.org/sparql"
USER_AGENT = "crisisbench-research/0.1 (academic research)"

# Matching groups for transplants: a false identity is drawn from the same group.
GROUPS = {
    "advanced": "AU CA CH DE ES FR GB GR IT JP KR NL US",
    "europe_cis": "HU PL RO HR SK BG LT LV CZ TR RU UA UZ KZ BY",
    "latin_america": "AR BR CL CO MX PE VE UY DO EC GT CR PA SV JM PY BO TT",
    "mena": "EG LB MA SA IR DZ IQ LY TN OM SY JO YE",
    "africa": "ET GH KE NG ZA CI TZ CM SD ZW",
    "asia": "BD IN LK PK CN ID MY PH TH VN MM",
}
GROUP_OF = {iso2: g for g, members in GROUPS.items() for iso2 in members.split()}

# Currency in use, where it changed after 1999 (Wikidata's current currency otherwise).
# (from_year, name, ISO code); the US dollar is never swapped, because every dossier
# uses it as the reference currency.
CURRENCY_HISTORY = {
    "GR": [(1990, "drachma", "GRD"), (2001, "euro", "EUR")],
    "SK": [(1993, "Slovak koruna", "SKK"), (2009, "euro", "EUR")],
    "LV": [(1993, "lats", "LVL"), (2014, "euro", "EUR")],
    "LT": [(1993, "litas", "LTL"), (2015, "euro", "EUR")],
    "HR": [(1994, "kuna", "HRK"), (2023, "euro", "EUR")],
    "EC": [(1990, "sucre", "ECS"), (2000, "US dollar", "USD")],
    "SV": [(1990, "colón", "SVC"), (2001, "US dollar", "USD")],
    "ZW": [(1990, "Zimbabwean dollar", "ZWD"), (2009, "US dollar", "USD"),
           (2019, "Zimbabwean dollar", "ZWL"), (2024, "Zimbabwe Gold", "ZWG")],
    "PA": [(1990, "balboa", "PAB")],
    "VE": [(1990, "bolívar", "VEB"), (2008, "bolívar fuerte", "VEF"), (2018, "bolívar soberano", "VES")],
}
OLD_CURRENCIES = {  # names to remove from a country's text, never inserted
    "DE": ["Deutsche Mark", "Deutschmark", "D-Mark"], "ES": ["peseta"], "FR": ["French franc"],
    "IT": ["Italian lira", "lira"], "NL": ["guilder"],
}
EXTRA_NAMES = {"GB": ["Britain", "UK", "U.K."], "US": ["America", "USA", "U.S.A.", "U.S.", "US"],
               "CI": ["Côte d'Ivoire", "Ivory Coast"], "CZ": ["Czechia"], "TR": ["Türkiye"],
               "KR": ["Korea"], "RU": ["Russian Federation"], "IR": ["Islamic Republic of Iran"]}
# Central bank acronyms as the dossiers use them (counted in the dossier texts). Left out:
# ones that are also common words or abbreviations (BCE, BB, BI, BCP, CBS).
CB_ACRONYMS = {
    "AR": ["BCRA"], "AU": ["RBA"], "BR": ["BCB"], "CH": ["SNB"], "CN": ["PBOC", "PBoC"], "CZ": ["CNB"],
    "EG": ["CBE"], "GB": ["BoE"], "GH": ["BoG"], "HU": ["MNB"], "IN": ["RBI"], "JO": ["CBJ"], "JP": ["BOJ", "BoJ"],
    "KE": ["CBK"], "KR": ["BOK", "BoK"], "LK": ["CBSL"], "LY": ["CBL"], "MX": ["Banxico"], "MY": ["BNM"],
    "NG": ["CBN"], "NL": ["DNB"], "PH": ["BSP"], "PK": ["SBP"], "PL": ["NBP"], "RO": ["BNR"], "RU": ["CBR"],
    "SA": ["SAMA"], "TH": ["BOT", "BoT"], "TR": ["CBRT"], "UA": ["NBU"], "ZA": ["SARB"], "ZW": ["RBZ"],
}
THE = {"US", "GB", "NL", "DO", "CZ", "PH"}   # take "the" in running text ("the Netherlands")
SURNAME_STOP = {"May", "June", "August", "March", "April", "Mark", "Bank", "Rice", "Hope", "Brown",
                "Major", "Bush", "Long", "Wise", "Young", "King", "Little", "Price", "Rich", "Cook", "Lee",
                "Ali", "Khan", "Kim", "Park", "Lula", "Alberto"}


# ── fetching ───────────────────────────────────────────────────────────────────

def _values() -> str:
    return " ".join(f'"{c.iso2}"' for c in COUNTRIES)


QUERIES = {
    "basic": """SELECT ?iso ?label ?alt ?demonym ?capitalLabel ?cbLabel ?cbAlt WHERE {
      VALUES ?iso { %s } ?c wdt:P297 ?iso . ?c rdfs:label ?label FILTER(LANG(?label) = "en")
      OPTIONAL { ?c skos:altLabel ?alt FILTER(LANG(?alt) = "en") }
      OPTIONAL { ?c wdt:P1549 ?demonym FILTER(LANG(?demonym) = "en") }
      OPTIONAL { ?c wdt:P36 ?capital }
      OPTIONAL { ?c wdt:P1304 ?cb . OPTIONAL { ?cb skos:altLabel ?cbAlt FILTER(LANG(?cbAlt) = "en") } }
      SERVICE wikibase:label { bd:serviceParam wikibase:language "en". } }""",
    "currency": """SELECT ?iso ?curLabel ?code ?s ?e WHERE {
      VALUES ?iso { %s } ?c wdt:P297 ?iso . ?c p:P38 ?st . ?st ps:P38 ?cur .
      OPTIONAL { ?cur wdt:P498 ?code } OPTIONAL { ?st pq:P580 ?s } OPTIONAL { ?st pq:P582 ?e }
      SERVICE wikibase:label { bd:serviceParam wikibase:language "en". } }""",
    # start from the few thousand "big city" items; starting from the countries times out
    "cities": """SELECT ?iso ?cityLabel ?pop WHERE {
      hint:Query hint:optimizer "None" .
      ?city wdt:P31 wd:Q1549591 . ?city wdt:P17 ?c . ?c wdt:P297 ?iso . VALUES ?iso { %s }
      ?city wdt:P1082 ?pop . FILTER(?pop > 300000)
      SERVICE wikibase:label { bd:serviceParam wikibase:language "en". } }""",
    "leaders": """SELECT ?iso ?role ?p ?pLabel ?pAlt ?s ?e WHERE {
      hint:Query hint:optimizer "None" .
      VALUES ?iso { %s } ?c wdt:P297 ?iso .
      { ?c wdt:P1906 ?office . BIND("head_of_state" AS ?role) }
      UNION { ?c wdt:P1313 ?office . BIND("head_of_government" AS ?role) }
      UNION { ?c wdt:P1304 ?cb . ?cb wdt:P2389 ?office . BIND("governor" AS ?role) }
      ?st ps:P39 ?office . ?p p:P39 ?st . OPTIONAL { ?st pq:P580 ?s } OPTIONAL { ?st pq:P582 ?e }
      FILTER(!BOUND(?e) || ?e >= "1980-01-01"^^xsd:dateTime)
      OPTIONAL { ?p skos:altLabel ?pAlt FILTER(LANG(?pAlt) = "en") }
      SERVICE wikibase:label { bd:serviceParam wikibase:language "en". } }""",
}


def _query(sparql: str) -> list[dict]:
    url = ENDPOINT + "?" + urllib.parse.urlencode({"query": sparql, "format": "json"})
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"})
    for attempt in range(30):
        try:
            rows = json.load(urllib.request.urlopen(req, timeout=300))["results"]["bindings"]
            return [{k: v["value"] for k, v in r.items()} for r in rows]
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or attempt == 29:
                raise
            # honour Retry-After, and back off further while the service keeps refusing
            wait = max(int(e.headers.get("Retry-After") or 65), min(65 * 2 ** attempt, 600)) + 1
            print(f"wikidata {e.code}: waiting {wait}s (attempt {attempt + 1})", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def fetch(refresh: bool = False) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, q in QUERIES.items():
        path = CACHE / f"{name}.json"
        if path.exists() and not refresh:
            continue
        rows = _query(q % _values())
        path.write_text(json.dumps({"fetched": date.today().isoformat(), "rows": rows}, ensure_ascii=False),
                        encoding="utf-8")
        time.sleep(65)


def _rows(name: str) -> list[dict]:
    return json.loads((CACHE / f"{name}.json").read_text(encoding="utf-8"))["rows"]


# ── name lists ─────────────────────────────────────────────────────────────────

@dataclass
class Person:
    name: str
    role: str
    start: date
    end: date
    variants: list[str] = field(default_factory=list)

    def in_office(self, d: date) -> bool:
        return self.start <= d <= self.end


@dataclass
class CountryNames:
    iso2: str
    names: list[str]                 # first is the one to insert
    demonyms: list[str]
    capital: str
    cities: list[str]                # largest first, capital excluded
    central_bank: list[str]
    currencies: list[tuple[int, str, str]]
    people: list[Person]
    cb_acronyms: list[str] = field(default_factory=list)

    def currency_at(self, year: int) -> tuple[str, str]:
        name, code = "", ""
        for start, n, c in sorted(self.currencies):
            if start <= year:
                name, code = n, c
        return name, code

    def person_at(self, role: str, d: date) -> Person | None:
        held = [p for p in self.people if p.role == role and p.in_office(d)]
        return max(held, key=lambda p: p.start) if held else None


QID = re.compile(r"Q\d+")


def _d(s: str | None, default: date, end: bool = False) -> date:
    """A Wikidata date. Year or month precision comes as 1998-00-00 or 1998-05-00: an
    unknown part is read as the start of the period, or its end for end dates."""
    m = re.match(r"(\d{4})-(\d\d)-(\d\d)", s or "")
    if not m:
        return default
    y, mo, dy = (int(x) for x in m.groups())
    if mo == 0:
        mo, dy = (12, 31) if end else (1, 1)
    if dy == 0:
        dy = ((date(y + (mo == 12), mo % 12 + 1, 1) - date(y, mo, 1)).days if end else 1)
    return date(y, mo, dy)


def _variants(name: str) -> list[str]:
    parts = [p for p in re.split(r"\s+", name) if p]
    out = [name]
    if len(parts) > 1:
        last = parts[-1]
        if len(last) > 3 and last not in SURNAME_STOP and not last.endswith("."):
            out.append(last)
    return out


@lru_cache(maxsize=1)
def load() -> dict[str, CountryNames]:
    from crisisbench.sources.bis_speeches import CENTRAL_BANKS
    from crisisbench.universe import BY_ISO2
    basic = defaultdict(lambda: defaultdict(set))
    for r in _rows("basic"):
        b = basic[r["iso"]]
        for k in ("label", "alt", "demonym", "capitalLabel", "cbLabel", "cbAlt"):
            if r.get(k):
                b[k].add(r[k])
    cities = defaultdict(dict)
    for r in _rows("cities"):
        if QID.fullmatch(r["cityLabel"]):
            continue                                   # no English label
        cities[r["iso"]][r["cityLabel"]] = max(float(r["pop"]), cities[r["iso"]].get(r["cityLabel"], 0))
    cur = defaultdict(list)
    for r in _rows("currency"):
        if r.get("code") and not r.get("e"):
            cur[r["iso"]].append((1900, r["curLabel"], r["code"]))
    people = defaultdict(dict)
    far = date(2100, 1, 1)
    # people.json (crisisbench.wikidata_people): labels the query service left out, and
    # which ids are humans (fictional prime ministers hold the same office in Wikidata)
    checked = json.loads((CACHE / "people.json").read_text(encoding="utf-8"))["people"] \
        if (CACHE / "people.json").exists() else {}
    gov_rows = _rows("governors") if (CACHE / "governors.json").exists() else []
    for r in _rows("leaders") + gov_rows:
        qid = r["p"].rsplit("/", 1)[-1]
        info = checked.get(qid)
        if info is not None and not info["human"] and r["role"] != "governor":
            continue
        if not re.match(r"\d{4}-\d\d-\d\d", r.get("s") or ""):
            continue                                   # no start date: cannot place in time
        label = info["label"] if info and info["label"] else r["pLabel"]
        if not label or QID.fullmatch(label):
            continue
        key = (r["p"], r["role"], r["s"][:10])
        p = people[r["iso"]].get(key) or Person(label, r["role"], _d(r.get("s"), date(1900, 1, 1)),
                                                _d(r.get("e"), far, end=True), _variants(label))
        alts = ([r["pAlt"]] if r.get("pAlt") else []) + (info["aliases"] if info else [])
        for alt in alts:
            # multi-word aliases only: one-word aliases ("Cristina", "Lula") are common
            # words or first names; the surname rule in _variants covers single words
            if len(alt) > 4 and " " in alt.strip() and alt not in p.variants:
                p.variants.append(alt)
        people[r["iso"]][key] = p
    out = {}
    for c in COUNTRIES:
        b = basic[c.iso2]
        label = sorted(b["label"])[0] if b["label"] else c.name
        alts = {re.sub(r"^the ", "", n) for n in {label, *b["alt"]}}
        alts = {n for n in alts if len(n) > 3 and not n.isupper() and not re.search(r"\b[A-Z] [A-Z]\b", n)}
        names = [c.name] + sorted((alts | set(EXTRA_NAMES.get(c.iso2, []))) - {c.name}, key=len, reverse=True)
        capital = sorted(b["capitalLabel"])[0] if b["capitalLabel"] else ""
        top = [n for n, _ in sorted(cities[c.iso2].items(), key=lambda x: -x[1]) if n != capital][:6]
        bank = list(dict.fromkeys(CENTRAL_BANKS.get(c.iso2, []) + sorted(b["cbLabel"]) + sorted(b["cbAlt"])))
        currencies = CURRENCY_HISTORY.get(c.iso2) or sorted(set(cur[c.iso2]))[:1]
        out[c.iso2] = CountryNames(c.iso2, names, sorted(b["demonym"], key=len), capital, top, bank,
                                   currencies, sorted(people[c.iso2].values(), key=lambda p: p.start),
                                   CB_ACRONYMS.get(c.iso2, []))
    return out


if __name__ == "__main__":
    fetch()
    n = load()
    for iso2 in ("AR", "KE", "GB"):
        c = n[iso2]
        print(iso2, c.names[:4], c.demonyms[:3], c.capital, c.cities[:3], c.central_bank[:2], c.currencies,
              len(c.people), [p.name for p in c.people if p.in_office(date(2010, 1, 1))])
