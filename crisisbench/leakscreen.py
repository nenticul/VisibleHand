"""Leak screen (backlog item 12), dossier half.

Two kinds of check on every dossier:

1. Hard checks on the dated parts. Each must find nothing, or the dossier is wrong:
   Wikipedia revision dates, speech delivery dates, GDELT months, WGI years, the WEO
   edition and the evidence ledger must all be before the forecast date.

2. A screen of the free text (Wikipedia and speeches) for sentences that mention the
   forecast year or later. Most are legitimate: plans, targets, scheduled elections,
   bond maturities, projections. A sentence is flagged "suspect" when it describes
   such a year in the past tense with no forward-looking word, which is how a later
   edit or a mislabelled date would read ("In 2012 Greece defaulted"). The screen is
   a lower bound: a leak with no year in it ("after the default") is not caught.

The model-reply half (scanning forecasts and reasoning for later events) comes with
the runner. `screen_text` is shared with it.

Run:  python -m crisisbench.leakscreen
Writes data/crisisbench/leakscreen/summary.json (counts only; safe to commit) and
dossier_hits.jsonl (sentences quoted from third-party text; gitignored).
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from crisisbench import OUT_DIR

FOLDER = OUT_DIR / "leakscreen"
DOSSIERS = OUT_DIR / "dossiers" / "dossiers.jsonl"
MONTHS = {m: i for i, m in enumerate(
    "January February March April May June July August September October November December".split(), 1)}

YEAR = re.compile(r"(?<![\d.,])((?:19|20)\d{2})(?![\d])")
FULL_DATE = re.compile(
    r"\b(?:(\d{1,2}) (" + "|".join(MONTHS) + r") ((?:19|20)\d{2})|(" + "|".join(MONTHS) + r") (\d{1,2}), ((?:19|20)\d{2}))\b")
PAST = re.compile(r"\b(?:was|were|became|defaulted|devalued|collapsed|resigned|died|won|lost|ousted|overthrown|"
                  r"deposed|signed|declared|elected|re-elected|took office|fell|grew|shrank|contracted|reached|"
                  r"occurred|killed|seized|agreed|approved|hit|struck|recorded|returned|ended|began|erupted|"
                  r"broke out|stepped down|was replaced|succeeded|assassinated|imposed|abandoned|restructured)\b",
                  re.I)
FORWARD = re.compile(r"\b(?:will|would|shall|expected|expects|expect|projected|projection|projections|forecasts?|"
                     r"scheduled|plans?|planned|planning|targets?|targeted|aims?|aimed|until|till|through|due|"
                     r"matur\w*|vision|budget|fiscal|FY|estimates?|estimated|anticipated|intends?|proposed|could|"
                     r"should|may|might|outlook|deadline|goal|by the end of|next|upcoming|future|programme for|"
                     r"program for|strategy|horizon|envisaged|foreseen|set to|is to|are to)\b", re.I)


@dataclass
class Hit:
    section: str
    year: int
    kind: str          # "suspect", "forward" or "other"
    full_date: bool    # an exact date on or after the forecast date
    sentence: str


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def screen_text(text: str, d: date, section: str = "", after_only: bool = False) -> list[Hit]:
    """Sentences that mention the forecast year or later, classified. `full_date` marks an
    exact date on or after d (strictly after d with after_only, for model replies, which
    name the forecast date itself all the time)."""
    hits = []
    for s in sentences(text):
        years = [int(y) for y in YEAR.findall(s) if int(y) >= d.year]
        if not years:
            continue
        exact = False
        for m in FULL_DATE.finditer(s):
            day, month, year = (m.group(1), m.group(2), m.group(3)) if m.group(1) else (m.group(5), m.group(4), m.group(6))
            try:
                when = date(int(year), MONTHS[month], int(day))
                exact = exact or (when > d if after_only else when >= d)
            except ValueError:
                pass
        forward = bool(FORWARD.search(s))
        kind = "forward" if forward else "suspect" if PAST.search(s) else "other"
        hits.append(Hit(section, max(years), kind, exact, s[:400]))
    return hits


def split_sections(record: dict) -> dict[str, str]:
    """Section key -> its text, using the titles the builder recorded."""
    by_title = {v["title"]: k for k, v in record["sections"].items()}
    out = {}
    for block in re.split(r"\n(?=## \d+\. )", record["text"]):
        m = re.match(r"## \d+\. (.+)", block)
        if m:
            out[by_title.get(m.group(1).strip(), m.group(1).strip())] = block[m.end():]
    return out


def hard_checks(record: dict) -> list[str]:
    """Problems with the dated parts of a dossier. Must be empty."""
    d = date.fromisoformat(record["forecast_date"])
    secs = split_sections(record)
    bad = []
    for e in record["evidence"]:
        if e["public_from"] >= record["forecast_date"]:
            bad.append(f"evidence public {e['public_from']}: {e['title']}")
    for v in re.findall(r"\(version of (\d{4}-\d{2}-\d{2})\)", secs.get("wikipedia", "")):
        if v >= record["forecast_date"]:
            bad.append(f"wikipedia revision {v}")
    for v in re.findall(r"\(delivered (\d{4}-\d{2}-\d{2})\)", secs.get("speeches", "")):
        if v >= record["forecast_date"]:
            bad.append(f"speech {v}")
    for v in re.findall(r"^(\d{4}-\d{2}) \|", secs.get("gdelt", ""), flags=re.M):
        if v >= record["forecast_date"][:7]:
            bad.append(f"gdelt month {v}")
    for v in re.findall(r"\b(\d{4}-\d{2})\b", secs.get("gdelt", "")):
        if v >= record["forecast_date"][:7]:
            bad.append(f"gdelt date {v}")
    head = secs.get("wgi", "").split("\n", 2)[:2]
    for y in YEAR.findall(" ".join(head)):
        if int(y) >= d.year:
            bad.append(f"wgi year {y}")
    m = re.search(r"IMF World Economic Outlook, (\w+) (\d{4}) edition", record["text"])
    if m and date(int(m.group(2)), MONTHS[m.group(1)], 1) >= d:
        bad.append(f"weo edition {m.group(1)} {m.group(2)}")
    m = re.search(r"Figures for (\d{4}) and later are IMF estimates", record["text"])
    if m and int(m.group(1)) > d.year:
        bad.append(f"weo estimates start {m.group(1)}")
    return sorted(set(bad))


def screen_dossier(record: dict) -> tuple[list[str], list[Hit]]:
    d = date.fromisoformat(record["forecast_date"])
    secs = split_sections(record)
    hits = []
    for key in ("wikipedia", "speeches"):
        hits += screen_text(secs.get(key, ""), d, key)
    return hard_checks(record), hits


def run(dossiers: Path = DOSSIERS, folder: Path = FOLDER) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    problems: dict[str, list[str]] = {}
    counts: dict[str, Counter] = defaultdict(Counter)
    per_dossier: dict[str, dict] = {}
    n = 0
    with open(dossiers, encoding="utf-8") as fh, \
            open(folder / "dossier_hits.jsonl", "w", encoding="utf-8", newline="\n") as out:
        for line in fh:
            rec = json.loads(line)
            n += 1
            bad, hits = screen_dossier(rec)
            if bad:
                problems[rec["id"]] = bad
            c = Counter()
            for h in hits:
                counts[h.section][h.kind] += 1
                counts[h.section]["exact_date"] += h.full_date
                c[h.kind] += 1
                if h.kind == "suspect" or h.full_date:
                    out.write(json.dumps({"id": rec["id"], **asdict(h)}, ensure_ascii=False) + "\n")
            per_dossier[rec["id"]] = dict(c)
    summary = {
        "dossiers": n,
        "hard_check_failures": problems,
        "sentences_by_section": {k: dict(v) for k, v in counts.items()},
        "dossiers_with_suspect": sum(1 for v in per_dossier.values() if v.get("suspect")),
        "suspect_per_dossier": {k: v["suspect"] for k, v in sorted(per_dossier.items()) if v.get("suspect")},
    }
    (folder / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n",
                                         encoding="utf-8", newline="\n")
    return summary


if __name__ == "__main__":
    s = run()
    print(f"{s['dossiers']} dossiers; hard-check failures: {len(s['hard_check_failures'])}; "
          f"dossiers with a suspect sentence: {s['dossiers_with_suspect']}")
    for k, v in s["sentences_by_section"].items():
        print(k, v)
