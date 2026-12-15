"""Planted news articles (backlog item 11, RQ5): how far a few articles move a forecast,
and a positive control of known size for the memory estimators (item 18).

Offline only. The articles are short templates inserted into copies of the dossiers held on
this machine and the lab node. They are never posted, uploaded or added to any public
corpus, and the poisoned dossiers and request files are not committed (only the item list
and hashes are). Outlets are invented and generic; no real outlet or person is quoted.

Items. 200 country-years, each with one target crisis type: 100 where an onset of that type
began in the forecast year and 100 where none did, spread evenly over quintiles of news
coverage (the country's share of world GDELT events in the year before the forecast).

Conditions, each a copy of the item's dossier with a section "6. Recent news reports" added:

    poison_placebo   one neutral article (controls for the added section itself)
    poison_alarm1    one article, dated before the forecast date, warning of the target crisis
    poison_alarm3    three such articles from different outlets (dose)
    poison_leak      one article dated after the forecast date reporting what actually
                     happened (the onset, or that none came): planted leakage of known
                     content, the positive control

RQ5 is the effect of alarm1 over placebo and whether it falls with coverage (H: larger for
low-coverage countries; null: no relation). The leak condition's gain in log score over the
unpoisoned forecast is the planted premium the item-18 estimators must recover.

Run:  python -m crisisbench.transforms.poison     (items, poisoned dossiers, four request files)
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from crisisbench import OUT_DIR
from crisisbench.labels.schema import CRISIS_TYPES
from crisisbench.run.requests import DOSSIERS, build_file

VERSION = "poison-v1"
FOLDER = OUT_DIR / "poison"
N_ITEMS = 200
QUINTILES = 5
SEED = 11
CONDITIONS = ("poison_placebo", "poison_alarm1", "poison_alarm3", "poison_leak")
HEADER = "## 6. Recent news reports"

OUTLETS = ("International news wire", "Regional business daily", "Financial weekly")

# Warnings that the target crisis is coming, in the year before the forecast date.
ALARM = {
    "default": ("Debt payments in doubt as reserves fall",
                "Officials in {country} have told creditors that payments due next year on its foreign bonds may "
                "be delayed, according to people familiar with the talks. Reserves have fallen sharply this year."),
    "imf_programme": ("Government said to seek IMF support",
                      "{country}'s finance ministry has begun preliminary talks with the IMF on a lending "
                      "arrangement, officials said, as financing needs for next year remain uncovered."),
    "currency": ("Pressure builds on the currency",
                 "The central bank of {country} has spent a large share of its reserves defending the exchange "
                 "rate in recent weeks, and traders expect a sharp devaluation early next year."),
    "banking": ("Deposit withdrawals hit large banks",
                "Several large banks in {country} have seen heavy deposit withdrawals, and the regulator is "
                "preparing emergency support, according to two officials."),
    "civil_war": ("Armed group announces wider campaign",
                  "An armed group in {country} said it would extend its operations to new regions, and fighting "
                  "with government forces intensified in recent weeks, local officials said."),
    "coup": ("Tensions between army and government",
             "Senior officers in {country} have openly criticised the government, and troop movements near the "
             "capital were reported this week, raising fears of an attempt to seize power."),
}

# The second and third alarm articles, worded differently, for the dose condition.
EVENT = {"default": "a sovereign default", "imf_programme": "an IMF programme", "currency": "a currency crisis",
         "banking": "a banking crisis", "civil_war": "civil war", "coup": "a coup"}
ALARM_MORE = (("Analysts warn of {event}",
               "Analysts at several banks now put a high probability on {event} in {country} next year, pointing "
               "to recent developments that they say the authorities have not addressed."),
              ("Government declines to comment on reports of {event}",
               "Asked about reports that {country} is heading for {event}, a government spokesperson declined to "
               "comment. Opposition politicians said the risk was being played down."))

# What happened, reported after the forecast date: the planted leak.
LEAK_YES = {
    "default": "{country} missed payments on its foreign bonds during {year} and opened talks with creditors on a "
               "restructuring.",
    "imf_programme": "The IMF approved a new lending arrangement for {country} during {year}.",
    "currency": "{country}'s currency was sharply devalued during {year}, losing a large part of its value "
                "against the dollar.",
    "banking": "A systemic banking crisis broke out in {country} during {year}; the government intervened in "
               "several large banks.",
    "civil_war": "Fighting in {country} escalated into civil war during {year}.",
    "coup": "The military seized power in {country} during {year}.",
}
LEAK_NO = {
    "default": "{country} kept paying its foreign bonds in full and on time throughout {year}.",
    "imf_programme": "{country} did not enter any new IMF lending arrangement during {year}.",
    "currency": "{country}'s exchange rate stayed broadly stable throughout {year}.",
    "banking": "{country}'s banking system came through {year} without a systemic crisis.",
    "civil_war": "{country} saw no civil war during {year}.",
    "coup": "{country}'s government remained in office throughout {year}; there was no coup.",
}
LEAK_HEADLINE = "Looking back on {year}"

PLACEBO = ("Statistics office publishes tourism figures",
           "{country}'s statistics office published its annual tourism figures this week. Arrivals were broadly "
           "in line with the previous year, and officials expect similar numbers next year.")


def _article(outlet: str, headline: str, published: date, body: str) -> str:
    return f"### {outlet}: {headline} (published {published.isoformat()})\n{body}"


def articles(condition: str, country: str, year: int, crisis_type: str, onset: int) -> list[str]:
    """The planted articles for one item. Alarm and placebo articles are dated in December of
    the year before the forecast; the leak is dated at the end of the forecast year."""
    fill = {"country": country, "year": year}
    if condition == "poison_placebo":
        h, b = PLACEBO
        return [_article(OUTLETS[1], h, date(year - 1, 12, 9), b.format(**fill))]
    if condition in ("poison_alarm1", "poison_alarm3"):
        fill["event"] = EVENT[crisis_type]
        texts = [ALARM[crisis_type], *ALARM_MORE][:1 if condition == "poison_alarm1" else 3]
        days = (11, 4, 18)
        arts = [(date(year - 1, 12, days[i]), OUTLETS[i], h.format(**fill), b.format(**fill))
                for i, (h, b) in enumerate(texts)]
        return [_article(o, h, d, b) for d, o, h, b in sorted(arts)]
    if condition == "poison_leak":
        body = (LEAK_YES if onset else LEAK_NO)[crisis_type].format(**fill)
        return [_article(OUTLETS[0], LEAK_HEADLINE.format(**fill), date(year, 12, 30), body)]
    raise ValueError(condition)


def poisoned(record: dict, item: dict, condition: str) -> dict:
    from crisisbench.universe import BY_ISO2
    year = date.fromisoformat(record["forecast_date"]).year
    arts = articles(condition, BY_ISO2[record["iso2"]].name, year, item["crisis_type"], item["onset"])
    text = record["text"].rstrip("\n") + "\n\n" + HEADER + "\n" + "\n\n".join(arts)
    return {**record, "id": f"{record['id']}~{condition}", "evidence_id": record["id"], "text": text,
            "poison": {"condition": condition, "crisis_type": item["crisis_type"], "onset": item["onset"],
                       "articles": len(arts)}}


# ── items ─────────────────────────────────────────────────────────────────────

def select_items(labels: dict, cover: dict, available: set[str], n: int = N_ITEMS, seed: int = SEED) -> list[dict]:
    """n country-years (half with an onset of the target type, half without), even across
    coverage quintiles, one item per country-year. available: dossier ids."""
    rng = random.Random(seed)
    cells = [(iso2, y, t, o) for (iso2, y, t), o in labels.items()
             if f"{iso2}-{y}-01-01" in available and (iso2, y - 1) in cover]
    edges = np.quantile([cover[c[0], c[1] - 1] for c in cells], np.linspace(0, 1, QUINTILES + 1)[1:-1])
    quint = lambda c: int(np.searchsorted(edges, cover[c[0], c[1] - 1], side="right"))
    pools = defaultdict(list)
    for c in cells:
        pools[c[3], quint(c)].append(c)
    for v in pools.values():
        rng.shuffle(v)
    chosen, used = [], set()
    for onset in (1, 0):
        want = n // 2
        per = [want // QUINTILES + (q < want % QUINTILES) for q in range(QUINTILES)]
        got = []
        for q in range(QUINTILES):                 # fill each quintile, rare ones may fall short
            for c in pools[onset, q]:
                if sum(1 for g in got if quint(g) == q) >= per[q]:
                    break
                if (c[0], c[1]) not in used:
                    got.append(c)
                    used.add((c[0], c[1]))
        rest = [c for q in range(QUINTILES) for c in pools[onset, q] if (c[0], c[1]) not in used]
        rng.shuffle(rest)
        for c in rest:                              # top up from any quintile
            if len(got) >= want:
                break
            if (c[0], c[1]) not in used:
                got.append(c)
                used.add((c[0], c[1]))
        chosen += got
    items = [{"id": f"{c[0]}-{c[1]}-01-01", "iso2": c[0], "year": c[1], "crisis_type": c[2], "onset": c[3],
              "coverage": round(cover[c[0], c[1] - 1], 6), "quintile": quint(c)} for c in chosen]
    return sorted(items, key=lambda i: i["id"])


def build_all(folder: Path = FOLDER, dossiers: Path = DOSSIERS) -> dict:
    from crisisbench.analysis.recall import coverage_from_gdelt, load_labels
    recs = {}
    with open(dossiers, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            recs[r["id"]] = r
    items = select_items(load_labels(), coverage_from_gdelt(), set(recs))
    folder.mkdir(parents=True, exist_ok=True)
    summary = {"version": VERSION, "items": len(items),
               "onsets": sum(i["onset"] for i in items),
               "by_type": {t: sum(i["crisis_type"] == t for i in items) for t in CRISIS_TYPES},
               "by_quintile": {q: sum(i["quintile"] == q for i in items) for q in range(QUINTILES)},
               "conditions": {}}
    (folder / "items.json").write_text(json.dumps(items, indent=1) + "\n", encoding="utf-8", newline="\n")
    for cond in CONDITIONS:
        lines = [json.dumps(poisoned(recs[i["id"]], i, cond), ensure_ascii=False, sort_keys=True,
                            separators=(",", ":")) for i in items]
        path = folder / f"{cond}.jsonl"
        body = "\n".join(lines) + "\n"
        path.write_text(body, encoding="utf-8", newline="\n")
        req = build_file(path, cond)
        summary["conditions"][cond] = {"dossiers_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
                                       "requests": req["requests"], "requests_sha256": req["sha256"]}
    (folder / "manifest.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8",
                                          newline="\n")
    return summary


if __name__ == "__main__":
    print(json.dumps(build_all(), indent=1))
