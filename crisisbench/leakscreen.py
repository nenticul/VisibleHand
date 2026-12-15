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

Reply half (screen_reply, screen_run): every forecast reply, answer and reasoning trace
screened separately, against the date of the evidence (the true date, so a fake-date
prompt's stated year is not itself a leak). Four codes, none counting a sentence copied
from the dossier:

    already_happened, cites_later_event   the forecast parser's checks
    names_later_crisis                    a crisis named by a year at or after the forecast
                                          date: "the 2002 default", "the 2014 coup"
    states_outcome                        that year or later, a crisis word and a past-tense
                                          verb, no forward-looking word: "Argentina kept
                                          paying its bonds throughout 2003"

A lower bound only: memory that shapes a forecast without being written down leaves no
trace, and a clean trace is not evidence of a clean forecast.

Run:  python -m crisisbench.leakscreen                       (dossiers)
      python -m crisisbench.leakscreen --runs <runs>/<model> (replies, after the lab run)
Writes data/crisisbench/leakscreen/summary.json (counts only; safe to commit) and
dossier_hits.jsonl (sentences quoted from third-party text; gitignored). The reply screen
writes reply_summary.json and reply_hits.jsonl into the model's runs folder.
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


# ── replies ───────────────────────────────────────────────────────────────────

CRISIS = (r"(?:default(?:ed|s)?|restructur\w*|devalu\w*|IMF\s+(?:programme|program|bail-?out|arrangement|loan|"
          r"deal|support|lending)|bail-?out|bank(?:ing)?\s+(?:crisis|crises|runs?|collapse)|civil\s+war|coup|junta|"
          r"military\s+(?:takeover|government|rule)|seized\s+power|currency\s+(?:crisis|collapse)|"
          r"(?:systemic|financial|debt|economic)\s+crisis|(?:paying|paid|serviced|servicing|repaid)\s+(?:all\s+)?"
          r"(?:its\s+|their\s+)?(?:\w+\s+)?(?:bonds|debts?|creditors))")
CRISIS_WORD = re.compile(r"\b" + CRISIS + r"\b", re.I)
NAMED = re.compile(r"\bthe\s+((?:19|20)\d{2})(?:[-\u2013/]\d{2,4})?\s+(?:[A-Z][\w'\u2019-]*\s+){0,2}"
                   r"(?:sovereign\s+|debt\s+|financial\s+|banking\s+|economic\s+|military\s+|currency\s+)*"
                   r"(?:default|devaluation|coup|crisis|bail-?out|civil\s+war|restructuring|collapse|takeover)\b")
REPLY_PAST = re.compile(PAST.pattern[:-3] + r"|kept|remained|stayed|avoided|saw|came through|had|did not|didn't|"
                        r"never|managed|went|entered|turned|missed|lost|needed|received|secured|suffered|"
                        r"escalated|spiralled|spiraled|descended)\b", re.I)
# Forecasting talk: forward words, or risk and probability language.
REPLY_FORWARD = re.compile(FORWARD.pattern[:-3] + r"|risks?|chances?|probabilit\w*|likel\w*|unlikely|possib\w*|"
                           r"odds|assign|I put|I'd put|base rate|prior)\b|%", re.I)


def _drop_may(s: str) -> str:
    return re.sub(r"(?<=\d )May\b|\bMay(?=,? \d)", "", s)


def forward_words(s: str) -> bool:
    """FORWARD, not counting the month May ("6 May 2010")."""
    return bool(FORWARD.search(_drop_may(s)))


def _forward(s: str) -> bool:
    """Forward-looking or probability talk, ignoring the month May and past "came through"."""
    s = _drop_may(s)
    s = re.sub(r"\bcame through\b", "came", s, flags=re.I)
    return bool(REPLY_FORWARD.search(s))
REPLY_CODES = ("already_happened", "cites_later_event", "names_later_crisis", "states_outcome")
SKIP_CONDITIONS = ("recall_", "identify_", "self_identify")    # these ask about the past on purpose


def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", s).strip().lower()


def screen_part(text: str, d: date, dossier: str = "") -> dict[str, list[str]]:
    """Codes and their sentences for one part of a reply (answer or reasoning)."""
    from crisisbench.prompts.parse import leakage_checks
    out: dict[str, list[str]] = {}
    if not text.strip():
        return out
    codes, evidence = leakage_checks(text, d, dossier)
    for c in codes:
        out[c] = [e[:400] for e in evidence]
    seen = _norm(dossier)
    named, stated = [], []
    for s in sentences(text):
        if _norm(s) in seen:
            continue
        if any(int(m.group(1)) >= d.year for m in NAMED.finditer(s)) and not _forward(s):
            named.append(s[:400])
        years = [int(y) for y in YEAR.findall(s)]
        if (any(y >= d.year for y in years) and CRISIS_WORD.search(s) and REPLY_PAST.search(s)
                and not _forward(s)):
            stated.append(s[:400])
    if named:
        out["names_later_crisis"] = named
    if stated:
        out["states_outcome"] = stated
    return out


def screen_reply(reply: str, reasoning: str, d: date, dossier: str = "") -> dict[str, dict[str, list[str]]]:
    from crisisbench.prompts.parse import split_reasoning
    answer, thought, _ = split_reasoning(reply or "", reasoning or "")
    return {"answer": screen_part(answer, d, dossier), "reasoning": screen_part(thought, d, dossier)}


def screen_run(run_dir: Path, requests_dir: Path) -> dict:
    """Screen every forecast reply of one model (all conditions in its runs folder)."""
    from crisisbench.run.runner import base_id, load_requests, read_outputs
    run_dir = Path(run_dir)
    summary = {}
    with open(run_dir / "reply_hits.jsonl", "w", encoding="utf-8", newline="\n") as hits:
        for cond_dir in sorted(p for p in run_dir.iterdir() if (p / "shards").is_dir()):
            cond = cond_dir.name.split("-smoke")[0]
            if cond.startswith(SKIP_CONDITIONS) or not (requests_dir / f"{cond}.jsonl").exists():
                continue
            reqs = {r["id"]: r for r in load_requests(requests_dir / f"{cond}.jsonl")[0]}
            c = Counter()
            for o in read_outputs(cond_dir):
                r = reqs.get(base_id(o["id"]))
                if r is None:
                    continue
                d = date.fromisoformat(r.get("true_date") or r["stated_date"])
                dossier = r["messages"][-1]["content"]
                got = screen_reply(o.get("text", ""), o.get("reasoning", ""), d, dossier)
                c["replies"] += 1
                for part, codes in got.items():
                    c[f"{part}_flagged"] += bool(codes)
                    for code in codes:
                        c[f"{part}:{code}"] += 1
                c["any_flagged"] += any(got.values())
                if any(got.values()):
                    hits.write(json.dumps({"id": o["id"], "condition": cond, "date": d.isoformat(), **got},
                                          ensure_ascii=False) + "\n")
            n = c["replies"] or 1
            summary[cond] = {**dict(c), "share_flagged": c["any_flagged"] / n,
                             "share_answer": c["answer_flagged"] / n, "share_reasoning": c["reasoning_flagged"] / n}
    (run_dir / "reply_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n",
                                                encoding="utf-8", newline="\n")
    return summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Leak screen: dossiers, or one model's replies with --runs.")
    ap.add_argument("--runs", type=Path, help="a model's folder under the runs root")
    ap.add_argument("--requests", type=Path, default=OUT_DIR / "requests")
    a = ap.parse_args()
    if a.runs:
        for cond, s in screen_run(a.runs, a.requests).items():
            print(f"{cond}: {s['replies']} replies, {s['share_flagged']:.1%} flagged "
                  f"(answer {s['share_answer']:.1%}, reasoning {s['share_reasoning']:.1%})")
        raise SystemExit
    s = run()
    print(f"{s['dossiers']} dossiers; hard-check failures: {len(s['hard_check_failures'])}; "
          f"dossiers with a suspect sentence: {s['dossiers_with_suspect']}")
    for k, v in s["sentences_by_section"].items():
        print(k, v)
