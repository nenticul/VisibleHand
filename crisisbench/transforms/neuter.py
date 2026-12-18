"""Neutered dossiers (backlog item 8): the evidence without the country's or the year's identity.

Each dossier is rewritten in fixed steps, then the whole corpus is masked further, round by
round, until an adversary can no longer tell country or year apart from chance:

0. The Wikipedia section is left out (see `without_wikipedia`); the comparison condition
   "raw_nowiki" leaves it out of the ordinary dossier too.
1. Table numbers jittered (WEO, WGI, GDELT): enough that exact values cannot be looked up,
   small next to the differences between countries that carry the evidence.
2. Years written relative to the forecast year: 2009 becomes [Y-3] in a 2012 dossier, so
   the order of events is kept and the calendar is not.
3. Other numbers in the text jittered (populations, areas, counts, rates).
4. The country's names, demonyms, capital, cities, central bank and its acronyms, currency,
   and every leader and governor it has had, replaced by placeholders such as [country].
5. Every other country, demonym and capital, and region words (East Africa, the Gulf,
   ECOWAS), replaced by [foreign-country], [foreign], [foreign-city] and [region]:
   neighbours identify a country almost as well as its name.
6. Corpus rounds. A word that occurs mostly in one country's dossiers (a local place, an
   ethnic group, a party) becomes [local-term]; a word that occurs mostly in a few
   consecutive years (COVID-19, Brexit) becomes [period-term]. Each round lowers the
   concentration threshold and reruns the adversary.

The adversary here runs on a CPU: for each dossier it compares the text with the neutered
dossiers of every country in the other years (for country) and of every year in the other
countries (for year), by cosine similarity of TF-IDF word vectors. It stands in for a model
that has read about each country: the lab run repeats the check with the forecasting
models themselves (crisisbench.prompts.identify), and those per-dossier re-identification
rates feed the Proposition 4 correction.

Numbers are not part of the CPU adversary: a reader holding the WEO and WGI tables could
still match jittered values (`numeric_adversary` measures how often), which a model
reading the dossier cannot do from memory with any precision.

Run:  python -m crisisbench.transforms.neuter      (needs the dossiers and the name tables)
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from crisisbench import OUT_DIR
from crisisbench.names import OLD_CURRENCIES, CountryNames, load
from crisisbench.transforms.transplant import PROTECTED, PROTECTED_FOR_US, rewrite
from crisisbench.world import COUNTRIES, REGION_TERMS

FOLDER = OUT_DIR / "neutered"
DOSSIERS = OUT_DIR / "dossiers" / "dossiers.jsonl"
VERSION = "neuter-v1"

# (relative sd, absolute sd) of the noise added to table values, by dossier section
JITTER = {"weo": (0.10, 0.3), "wgi": (0.0, 0.10), "gdelt": (0.10, 0.0)}
PROSE_JITTER = 0.15                         # log-scale sd for numbers in running text
SECTION = {"1": "weo", "2": "wgi", "3": "gdelt", "4": "speeches", "5": "wikipedia"}

# Corpus rounds: concentration thresholds, loosest first. A word is masked as local when at
# least this share of the dossiers containing it are one country's, and as a period term
# when at least this share fall in three consecutive years.
ROUNDS = (0.9, 0.7, 0.5, 0.35)
MIN_DF = 3                                  # rarer words are left: too rare to identify reliably
TARGET_COUNTRY = 2.0                        # stop when country accuracy is within 2x chance
WORD = re.compile(r"(?<![\[\w])[^\W\d_][\w'’\-]*\w(?![\w\]])")

ROLE = {"head_of_state": "[politician]", "head_of_government": "[politician]", "governor": "[governor]"}
COMMON_WORDS = {"States", "Republic", "Kingdom", "Union"}  # aliases that are also ordinary words
KEEP = ("Wikipedia (English)", "English Wikipedia")    # section captions, not evidence
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"


# ── steps 1–3: numbers and years ──────────────────────────────────────────────

def _rng(record_id: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{VERSION}|{record_id}".encode()).hexdigest()[:16], 16))


def _fmt_like(x: float, original: str) -> str:
    decimals = len(original.split(".")[1]) if "." in original else 0
    return f"{x:.{decimals}f}"


def jitter_tables(text: str, rng: random.Random) -> str:
    out, section = [], None
    for line in text.split("\n"):
        m = re.match(r"## (\d)\. ", line)
        if m:
            section = SECTION.get(m.group(1))
        if section in JITTER and " | " in line:
            cells = line.split(" | ")
            if all(re.fullmatch(r"(19|20)\d\d", x) for x in cells[1:]):
                out.append(line)                      # the header row: years, not values
                continue
            rel, ab = JITTER[section]
            for i in range(1, len(cells)):
                if re.fullmatch(r"-?\d+(\.\d+)?", cells[i]):
                    v = float(cells[i])
                    v = v * (1 + rng.gauss(0, rel)) + rng.gauss(0, ab)
                    cells[i] = _fmt_like(v, cells[i])
            line = " | ".join(cells)
        out.append(line)
    return "\n".join(out)


# Any four digits from 1800 to 2049 not inside a longer number, glued to words or not
# ("FY2005-06", "mid2015", "War_of_1971", "Q1,2015", "$1990" prices). A sum of 1,800 to
# 2,049 written without a comma is masked too, which is rare and harmless.
YEAR = re.compile(r"(?<!\d)(1[89]\d\d|20[0-4]\d)(?!\d)")


def relative_years(text: str, forecast_year: int) -> str:
    def sub(m: re.Match) -> str:
        k = int(m.group(1)) - forecast_year
        return "[Y]" if k == 0 else f"[Y{k:+d}]"
    return YEAR.sub(sub, text)


PROSE_NUMBER = re.compile(r"(?<![\w\[\-+.,/])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?![\w\]\-/])")


def jitter_prose(text: str, rng: random.Random) -> str:
    """Numbers of 10 or more, and decimals, scaled by a random factor near 1. Days of the
    month, small counts and anything inside a placeholder are left alone."""
    def sub(m: re.Match) -> str:
        whole, frac = m.group(1), m.group(2) or ""
        before, after = text[max(0, m.start() - 10):m.start()], text[m.end():m.end() + 10]
        if re.search(rf"(?:{MONTHS})\s+$", before) or re.match(rf"\s+(?:{MONTHS})\b", after):
            return m.group(0)
        v = float(whole.replace(",", "") + frac)
        if not frac and v < 10:
            return m.group(0)
        x = v * math.exp(rng.gauss(0, PROSE_JITTER))
        if frac:
            return _fmt_like(x, whole + frac)
        if x >= 100:                                  # keep two significant figures
            x = round(x, 1 - int(math.floor(math.log10(x))))
        x = max(10, int(round(x)))
        if "," not in whole and YEAR.fullmatch(str(x)):
            x = 2100 if x >= 1925 else 1700         # a jittered count must not read as a year
        return f"{x:,}" if "," in whole else str(x)
    return PROSE_NUMBER.sub(sub, text)


# ── steps 4–5: names ──────────────────────────────────────────────────────────

def _world_entry(c: CountryNames) -> tuple[list[str], list[str], list[str]] | None:
    own = set(c.names)
    for entry in COUNTRIES:
        if own & set(entry[0]):
            return entry
    return None


def own_pairs(c: CountryNames, speakers: list[str] = ()) -> list[tuple[str, str, str]]:
    """The country's own terms and their placeholders, longest first."""
    cnames = [n for n in c.names if n not in COMMON_WORDS]
    pairs = [(n, "[country]", "country") for n in cnames]
    pairs += [(a + n, "[country]", "country") for n in cnames for a in ("the ", "The ")]
    pairs += [(d, "[national]", "demonym") for d in c.demonyms]
    entry = _world_entry(c)
    if entry:
        pairs += [(n, "[country]", "country") for n in entry[0]]
        pairs += [(d, "[national]", "demonym") for d in entry[1]]
        pairs += [(k, "[capital]", "city") for k in entry[2]]
    if c.capital:
        pairs.append((c.capital, "[capital]", "city"))
    pairs += [(city, "[city]", "city") for city in c.cities]
    pairs += [(b, "[central-bank]", "central_bank") for b in c.central_bank]
    pairs += [(a, "[central-bank]", "central_bank") for a in c.cb_acronyms]
    if c.iso2 == "US":
        for us in ("US", "U.S."):
            for tail in (" Federal Reserve System", " Federal Reserve"):
                pairs += [(p + us + tail, "the [central-bank]", "central_bank") for p in ("the ", "The ")]
                pairs.append((us + tail, "[central-bank]", "central_bank"))
    currencies = {name for _, name, _ in c.currencies} | set(OLD_CURRENCIES.get(c.iso2, []))
    for name in currencies:
        if name and "US dollar" not in name:
            pairs += [(name, "[currency]", "currency"), (name + "s", "[currency]", "currency")]
            last = name.split()[-1]
            if last.lower() not in ("dollar", "pound", "franc", "peso", "rupee", "dinar", "euro", "real"):
                pairs += [(last, "[currency]", "currency"), (last + "s", "[currency]", "currency")]
    pairs += [(code, "[currency]", "currency") for _, _, code in c.currencies if code and code != "USD"]
    for p in c.people:
        pairs += [(v, ROLE[p.role], "person") for v in p.variants]
    for s in speakers:
        if s:
            pairs.append((s, "[governor]", "person"))
            if len(s.split()[-1]) > 3:
                pairs.append((s.split()[-1], "[governor]", "person"))
    return _dedupe(pairs)


def foreign_pairs(c: CountryNames) -> list[tuple[str, str, str]]:
    own = {t for t, _, _ in own_pairs(c)}
    pairs = []
    for names, demonyms, capitals in COUNTRIES:
        if _world_entry(c) == (names, demonyms, capitals):
            continue
        pairs += [(n, "[foreign-country]", "country") for n in names]
        pairs += [("the " + n, "[foreign-country]", "country") for n in names if n[0].isupper()]
        pairs += [(d, "[foreign]", "demonym") for d in demonyms]
        pairs += [(k, "[foreign-city]", "city") for k in capitals]
    pairs += [(r, "[region]", "region") for r in REGION_TERMS]
    return _dedupe([p for p in pairs if p[0] not in own])


def _dedupe(pairs):
    seen, out = set(), []
    for t, r, cat in sorted(pairs, key=lambda x: -len(x[0])):
        if t and t not in seen:
            seen.add(t)
            out.append((t, r, cat))
    return out


def speakers_of(record: dict) -> list[str]:
    return sorted({e["note"].split(";", 1)[1].strip() for e in record["evidence"]
                   if e.get("section") == "speeches" and ";" in e.get("note", "")})


WIKI_OMITTED = "Not included in this version of the dossier."


def without_wikipedia(text: str) -> str:
    """The dossier with the Wikipedia section's body replaced by one line. A country's article
    changes little from year to year and describes the country itself (its borders,
    mountains, peoples), so no masking or paraphrase hides it: the CPU adversary named the
    country from the masked section alone in 91% of dossiers."""
    m = re.search(r"\n## 5\. [^\n]*\n", text)
    return text if not m else text[:m.end()] + WIKI_OMITTED


TABLES_NOTE = "Sections 4 and 5 (central bank speeches, Wikipedia) are not included in this version of the dossier."


def tables_only(text: str) -> str:
    """The header and the three tables (WEO, WGI, GDELT), which carry almost no identity: the
    CPU adversary names the country from them in 4% of dossiers (chance 1.3%)."""
    head = text.split("\n## 1. ", 1)[0]
    return head + section_text(text, "123") + "\n\n" + TABLES_NOTE


def tables_named(record: dict) -> dict:
    """The comparison condition "tables_named": the neutered condition's tables, with the same
    jitter, under the real name and calendar years. Against "neutered" the evidence is
    identical and only the identity differs."""
    return {**record, "text": tables_only(jitter_tables(without_wikipedia(record["text"]), _rng(record["id"])))}


def raw_without_wikipedia(record: dict) -> dict:
    """The comparison condition "raw_nowiki": the ordinary dossier, Wikipedia left out, so that
    neutered against raw_nowiki measures identity with the same evidence."""
    return {**record, "text": without_wikipedia(record["text"])}


def neuter_one(record: dict, names: dict[str, CountryNames]) -> tuple[str, dict]:
    """Steps 0–5 for one dossier: the text and counts of what was replaced."""
    c = names[record["iso2"]]
    year = date.fromisoformat(record["forecast_date"]).year
    rng = _rng(record["id"])
    text = jitter_tables(without_wikipedia(record["text"]), rng)
    text = relative_years(text, year)
    # running text only: the speeches and Wikipedia sections, not table captions
    cut = text.find("\n## 4. ")
    if cut >= 0:
        text = text[:cut] + jitter_prose(text[cut:], rng)
    protected = (PROTECTED_FOR_US if c.iso2 == "US" else PROTECTED) + KEEP
    # one pass, longest term first, so "North America" is a region before "America" is a country
    pairs = own_pairs(c, speakers_of(record)) + [(t, r, cat + ":foreign") for t, r, cat in foreign_pairs(c)]
    text, counts = rewrite(text, _dedupe(pairs), protected)
    return text, {"own": {k: v for k, v in counts.items() if ":" not in k},
                  "foreign": {k.split(":")[0]: v for k, v in counts.items() if ":" in k}}


# ── step 6: corpus rounds ─────────────────────────────────────────────────────

def words(text: str) -> set[str]:
    return {w.lower() for w in WORD.findall(text) if len(w) > 2}


def concentrated(texts: list[str], iso2: list[str], years: list[int], threshold: float) -> tuple[set, set]:
    """(local words, period words) at this concentration threshold."""
    by_country: dict[str, Counter] = defaultdict(Counter)
    by_year: dict[str, Counter] = defaultdict(Counter)
    for t, c, y in zip(texts, iso2, years):
        for w in words(t):
            by_country[w][c] += 1
            by_year[w][y] += 1
    local, period = set(), set()
    for w, cc in by_country.items():
        df = sum(cc.values())
        if df < MIN_DF:
            continue
        if cc.most_common(1)[0][1] / df >= threshold:
            local.add(w)
            continue
        yc = by_year[w]
        best = max(sum(yc.get(y + k, 0) for k in range(3)) for y in yc)
        if best / df >= threshold and len(yc) < 20:
            period.add(w)
    return local, period


def mask_words(text: str, local: set[str], period: set[str]) -> str:
    def sub(m: re.Match) -> str:
        w = m.group(0).lower()
        return "[local-term]" if w in local else "[period-term]" if w in period else m.group(0)
    return WORD.sub(sub, text)


# ── the adversary ─────────────────────────────────────────────────────────────

STOP = set("the and for that with this from have has are was were been which their they its not but more "
           "also will would can into than other such these those over about after under between during".split())


def tfidf(texts: list[str]) -> sparse.csr_matrix:
    # Imported here: parsing and inference import this module inside the vLLM image, which has no SciPy.
    from scipy import sparse
    vocab: dict[str, int] = {}
    rows, cols, vals = [], [], []
    for i, t in enumerate(texts):
        counts = Counter(w.lower() for w in WORD.findall(t) if len(w) > 2 and w.lower() not in STOP)
        for w, n in counts.items():
            rows.append(i)
            cols.append(vocab.setdefault(w, len(vocab)))
            vals.append(1 + math.log(n))
    m = sparse.csr_matrix((vals, (rows, cols)), shape=(len(texts), len(vocab)), dtype=np.float64)
    df = np.bincount(m.indices, minlength=m.shape[1])
    m = m @ sparse.diags(np.log((1 + len(texts)) / (1 + df)) + 1)
    norms = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
    return sparse.diags(1 / np.maximum(norms, 1e-12)) @ m


def _centroid_predict(m, groups: np.ndarray, holdout: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """For each row, the group whose centroid (built without the row's holdout key) is closest."""
    pred = np.empty(m.shape[0], dtype=object)
    labels = np.unique(groups)
    for k in np.unique(keys):
        test = keys == k
        train = ~test
        cents = []
        for g in labels:
            idx = np.where(train & (groups == g))[0]
            cents.append(np.asarray(m[idx].mean(axis=0)).ravel() if len(idx) else np.zeros(m.shape[1]))
        c = np.vstack(cents)
        c /= np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
        sims = m[np.where(test)[0]] @ c.T
        pred[np.where(test)[0]] = labels[np.asarray(sims).argmax(axis=1)]
    return pred


def adversary(texts: list[str], iso2: list[str], years: list[int]) -> dict:
    """Country: centroids of each country's other years. Year: centroids of each year's other
    countries. Returns accuracies, chance levels and each dossier's hits."""
    m = tfidf(texts)
    iso, yr = np.array(iso2, dtype=object), np.array(years)
    pc = _centroid_predict(m, iso, yr, yr)
    py = _centroid_predict(m, yr, iso, iso).astype(int)
    n_c, n_y = len(set(iso2)), len(set(years))
    hit_c, hit_y2 = pc == iso, np.abs(py - yr) <= 2
    chance_y2 = np.mean([sum(1 for z in set(years) if abs(z - y) <= 2) / n_y for y in years])
    return {"country_accuracy": float(hit_c.mean()), "country_chance": 1 / n_c,
            "year_exact": float((py == yr).mean()), "year_exact_chance": 1 / n_y,
            "year_within_2": float(hit_y2.mean()), "year_within_2_chance": float(chance_y2),
            "hits": {"country": hit_c.tolist(), "year_within_2": hit_y2.tolist()}}


def numeric_adversary(texts: list[str], originals: list[str], iso2: list[str]) -> float:
    """Share of dossiers whose jittered WGI table is closest to their own country's true table
    in another year: what a reader holding the WGI data could do."""
    def wgi(text):
        rows = [l.split(" | ")[1:] for l in text.split("\n") if l.startswith(("Control of corruption",
                "Government effectiveness", "Political stability", "Regulatory quality", "Rule of law",
                "Voice and accountability"))]
        vals = [float(v) for r in rows for v in r[-1:] if re.fullmatch(r"-?\d+(\.\d+)?", v)]
        return np.array(vals) if len(vals) == 6 else None
    true = [wgi(t) for t in originals]
    noisy = [wgi(t) for t in texts]
    ok = [i for i in range(len(texts)) if true[i] is not None and noisy[i] is not None]
    if not ok:
        return float("nan")
    tm, nm = np.vstack([true[i] for i in ok]), np.vstack([noisy[i] for i in ok])
    d = ((nm[:, None, :] - tm[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(d, np.inf)                   # not the dossier's own true table
    best = d.argmin(axis=1)
    return float(np.mean([iso2[ok[b]] == iso2[ok[i]] for i, b in enumerate(best)]))


def section_text(text: str, numbers: str) -> str:
    """The dossier's sections with these numbers ("123": the tables), headings included."""
    return "".join(m.group(0) for m in re.finditer(r"\n## (\d)\. .*?(?=\n## \d\. |\Z)", text, re.S)
                   if m.group(1) in numbers)


# ── the corpus ────────────────────────────────────────────────────────────────

def neuter_all(dossiers: Path = DOSSIERS, folder: Path = FOLDER, rounds=ROUNDS, log=print) -> dict:
    names = load()
    records = [json.loads(line) for line in open(dossiers, encoding="utf-8")]
    iso2 = [r["iso2"] for r in records]
    years = [date.fromisoformat(r["forecast_date"]).year for r in records]
    base, counts = zip(*(neuter_one(r, names) for r in records))
    base = list(base)
    report = {"version": VERSION, "jitter": JITTER, "prose_jitter": PROSE_JITTER, "rounds": []}
    texts, final = base, None
    adv = adversary(base, iso2, years)
    report["rounds"].append({"threshold": None, "masked_local": 0, "masked_period": 0,
                             **{k: v for k, v in adv.items() if k != "hits"}})
    log(f"names masked: country {adv['country_accuracy']:.3f} (chance {adv['country_chance']:.3f}), "
        f"year within 2 {adv['year_within_2']:.3f} (chance {adv['year_within_2_chance']:.3f})")
    final = (texts, adv, set(), set())
    for th in rounds:
        local, period = concentrated(base, iso2, years, th)
        texts = [mask_words(t, local, period) for t in base]
        adv = adversary(texts, iso2, years)
        report["rounds"].append({"threshold": th, "masked_local": len(local), "masked_period": len(period),
                                 **{k: v for k, v in adv.items() if k != "hits"}})
        log(f"threshold {th}: {len(local)} local and {len(period)} period words; country "
            f"{adv['country_accuracy']:.3f}, year within 2 {adv['year_within_2']:.3f}")
        final = (texts, adv, local, period)
        if adv["country_accuracy"] <= TARGET_COUNTRY * adv["country_chance"]:
            break
    texts, adv, local, period = final
    report["by_section"] = {}
    for name, nums in (("tables", "123"), ("speeches", "4")):
        part = [section_text(t, nums) for t in texts]
        a = adversary(part, iso2, years)
        report["by_section"][name] = {k: v for k, v in a.items() if k != "hits"}
        log(f"{name} alone: country {a['country_accuracy']:.3f}, year within 2 {a['year_within_2']:.3f}")
    report["numeric_adversary_wgi"] = numeric_adversary(texts, [r["text"] for r in records], iso2)
    tables = [tables_only(x) for x in texts]
    adv_t = adversary(tables, iso2, years)
    report["levels"] = {
        "neutered": {k: v for k, v in adv_t.items() if k != "hits"},
        "neutered_speeches": {k: v for k, v in adv.items() if k != "hits"}}
    log(f"neutered (tables only): country {adv_t['country_accuracy']:.3f}, "
        f"year within 2 {adv_t['year_within_2']:.3f}")
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for level, level_texts, level_adv in (("neutered", tables, adv_t), ("neutered_speeches", texts, adv)):
        lines = []
        for i, r in enumerate(records):
            x = level_texts[i]
            out = {"id": f"{r['id']}~{level}", "evidence_id": r["id"], "iso2": r["iso2"], "level": level,
                   "forecast_date": r["forecast_date"], "display_name": "[country]", "mask_year": True,
                   "text": x, "replaced": counts[i],
                   "adversary": {"country": level_adv["hits"]["country"][i],
                                 "year_within_2": level_adv["hits"]["year_within_2"][i]},
                   "sha256": hashlib.sha256(x.encode("utf-8")).hexdigest()}
            lines.append(json.dumps(out, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
            manifest[out["id"]] = out["sha256"]
        body = "\n".join(lines) + "\n"
        (folder / f"{level}.jsonl").write_text(body, encoding="utf-8", newline="\n")
        report["levels"][level]["sha256_jsonl"] = hashlib.sha256(body.encode("utf-8")).hexdigest()
    report.update({"count": len(manifest), "masked_words": {"local": len(local), "period": len(period)}})
    (folder / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                        newline="\n")
    (folder / "manifest.json").write_text(json.dumps({"version": VERSION, "dossiers": manifest}, indent=1,
                                                     sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return report


if __name__ == "__main__":
    r = neuter_all()
    print(json.dumps({k: v for k, v in r.items() if k != "rounds"}, indent=1))
