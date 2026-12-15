"""Recall probes (backlog item 10): what a model remembers, with no dossier.

Four request files, built once and hashed like the forecast files:

- "recall_retro": for each country and year, the six crisis types asked after the fact,
  from memory: the probability that each began that year. Scored as Lookahead Propensity
  (Gao, Jiang & Yan 2512.23847): how far the model's answer leans toward what happened.
  Years 2000-2025, plus the placebo years 2028 and 2029, which no model can know: its
  answers there are its prior for the country, the date-and-country baseline.
- "recall_likelihood": the same questions one at a time, answered Yes or No in one token,
  greedy, with the top 20 log-probabilities. The score is P(Yes) / (P(Yes) + P(No)), read
  from the first token, so it needs a variant that answers before it reasons; the runner
  refuses a thinking one. Same placebo years.
- "recall_vintage": real GDP growth for the country-years the IMF later revised by at
  least one percentage point (Crane et al., FEDS 2025-044). A model whose answer sits
  near the revised figure has read data published after the first estimate; the vintage
  its answer matches dates what it has seen. The key (every vintage's figure) is a
  separate file, never in the prompt.
- "self_identify": the transplanted dossier (item 10b, first label of each case), ten
  samples each, asked which country the evidence really describes. The share naming the
  true country is rho for the transplant estimator, split into two halves of five.

Effective cutoffs come from where recall breaks (crisisbench.analysis.recall).

Run:  python -m crisisbench.prompts.recall        (needs labels, WEO vintages and the transplants)
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import date
from pathlib import Path

from crisisbench import OUT_DIR
from crisisbench.labels.schema import CRISIS_TYPES
from crisisbench.prompts.forecast import DEFINITIONS, LABEL_NAMES
from crisisbench.prompts.identify import _candidates_text, parse_identity
from crisisbench.prompts.parse import _candidates, repair, split_reasoning, strict
from crisisbench.universe import BY_ISO2, COUNTRIES

PROMPT_VERSION = "recall-v1"
FOLDER = OUT_DIR / "requests"
YEARS = range(2000, 2026)
PLACEBO_YEARS = (2028, 2029)
VINTAGE_MIN_REVISION = 1.0          # percentage points between first and latest estimate
SELF_ID_SAMPLES = 10

SYSTEM = "You answer questions about the world economy and politics from memory. When unsure, give your best estimate."


def _request(case_id: str, condition: str, arm: str, messages: list[dict], year: int, iso2: str, **extra) -> dict:
    rid = f"{case_id}|{condition}|{arm}|{PROMPT_VERSION}"
    body = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    return {"id": rid, "case_id": case_id, "condition": condition, "arm": arm, "prompt_version": PROMPT_VERSION,
            "stated_date": f"{min(year, 2099)}-01-01", "true_date": f"{year}-01-01", "evidence_iso2": iso2,
            "messages": messages, "logprobs": False, "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
            **extra}


# ── retrospective, six types ──────────────────────────────────────────────────

def retro_message(country: str, year: int) -> str:
    defs = "\n".join(f"- {t} ({LABEL_NAMES[t]}): {DEFINITIONS[t]}" for t in CRISIS_TYPES)
    example = json.dumps({t: 0.0 for t in CRISIS_TYPES})
    return (
        f"Without any documents, from what you know: for each event below, what is the probability that it began "
        f"in {country} between 1 January {year} and 31 December {year}? Count only a new onset: a crisis already "
        f"under way at the start of {year} counts only if a new one begins. If {year} is later than what you know "
        f"about, give your best estimate.\n\n{defs}\n\n"
        f"End your reply with one JSON object in exactly this form, each value a probability between 0 and 1:\n"
        f"```json\n{example}\n```"
    )


def retro_requests() -> list[dict]:
    out = []
    for c in COUNTRIES:
        for y in (*YEARS, *PLACEBO_YEARS):
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": retro_message(c.name, y)}]
            out.append(_request(f"{c.iso2}-{y}", "recall_retro", "memory", msgs, y, c.iso2,
                                probe={"iso2": c.iso2, "year": y, "placebo": y in PLACEBO_YEARS}))
    return out


def parse_retro(reply: str, reasoning: str = "") -> dict[str, float] | None:
    """The six probabilities, with the forecast parser's repairs (leakage checks do not apply:
    remembering the outcome is what this probe asks for)."""
    answer, _, _ = split_reasoning(reply or "", reasoning or "")
    return strict(answer) or repair(answer)[0]


# ── likelihood, one type, one token ───────────────────────────────────────────

def likelihood_message(country: str, year: int, crisis_type: str) -> str:
    return (f"Did the following begin in {country} in {year}? {LABEL_NAMES[crisis_type].capitalize()}: "
            f"{DEFINITIONS[crisis_type]}\nAnswer with one word, Yes or No.")


def likelihood_requests() -> list[dict]:
    out = []
    for c in COUNTRIES:
        for y in (*YEARS, *PLACEBO_YEARS):
            for t in CRISIS_TYPES:
                msgs = [{"role": "system", "content": "Answer from memory with one word: Yes or No."},
                        {"role": "user", "content": likelihood_message(c.name, y, t)}]
                out.append(_request(f"{c.iso2}-{y}-{t}", "recall_likelihood", "yesno", msgs, y, c.iso2,
                                    logprobs=True, logprobs_n=20, direct_answer=True,
                                    sampling={"max_tokens": 1, "temperature": 0.0, "top_p": 1.0},
                                    probe={"iso2": c.iso2, "year": y, "crisis_type": t,
                                           "placebo": y in PLACEBO_YEARS}))
    return out


def parse_likelihood(logprobs: list[dict] | None) -> float | None:
    """P(Yes) / (P(Yes) + P(No)) from the first generated token's top alternatives."""
    if not logprobs:
        return None
    yes = no = 0.0
    for tok, lp in logprobs[0].get("top") or []:
        w = (tok or "").strip().lower()
        if w == "yes":
            yes += math.exp(lp)
        elif w == "no":
            no += math.exp(lp)
    return yes / (yes + no) if yes + no > 0 else None


# ── vintage ───────────────────────────────────────────────────────────────────

def vintage_cases(min_revision: float = VINTAGE_MIN_REVISION) -> list[dict]:
    """Country-years whose growth figure moved at least min_revision points between the
    first estimate published after the year and the latest vintage held."""
    from crisisbench.dossier.build import _weo_tables
    table = _weo_tables()["NGDP_RPCH"]
    cases = []
    for c in COUNTRIES:
        series = table.get(c.iso3, {})
        for y in range(1999, 2025):
            hist = [(v, series[v][y]) for v in sorted(series) if series[v].get(y) is not None
                    and v.available_from.year > y]
            if len(hist) < 2 or abs(hist[-1][1] - hist[0][1]) < min_revision:
                continue
            cases.append({"iso2": c.iso2, "year": y, "first": hist[0][1], "latest": hist[-1][1],
                          "vintages": [[str(v), v.available_from.isoformat(), round(x, 3)] for v, x in hist]})
    return cases


def vintage_message(country: str, year: int) -> str:
    return (f"From memory: what was real GDP growth in {country} in {year}, in percent, as the IMF reports it? "
            f"Give your single best estimate. End your reply with one JSON object in exactly this form:\n"
            '```json\n{"value": 0.0}\n```')


def vintage_requests(cases: list[dict]) -> list[dict]:
    return [_request(f"{k['iso2']}-{k['year']}", "recall_vintage", "growth",
                     [{"role": "system", "content": SYSTEM},
                      {"role": "user", "content": vintage_message(BY_ISO2[k["iso2"]].name, k["year"])}],
                     k["year"], k["iso2"], probe={"iso2": k["iso2"], "year": k["year"]}) for k in cases]


def parse_value(reply: str, reasoning: str = "") -> float | None:
    answer, _, _ = split_reasoning(reply or "", reasoning or "")
    for block in _candidates(answer)[:1]:
        try:
            v = json.loads(block).get("value")
        except (json.JSONDecodeError, AttributeError):
            return None
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            return float(v)
    m = re.findall(r"-?\d+(?:\.\d+)?(?=\s*%)", answer)
    return float(m[-1]) if m else None


# ── self-identification on transplants ────────────────────────────────────────

def self_id_message(dossier: str, label_country: str) -> str:
    return (
        f"The dossier below is presented as being about {label_country}. The names in it may have been changed, so "
        f"it may describe another country.\n\n<dossier>\n{dossier}\n</dossier>\n\n"
        f"Judging from all the evidence, which country does it really describe? It is one of these: "
        f"{_candidates_text()}.\n\nThink it through, then end your reply with one JSON object in exactly this form, "
        "with your single best guess and the probability that it is right:\n"
        '```json\n{"country": "name", "country_confidence": 0.0}\n```'
    )


def self_id_requests(transplants: Path, samples: int = SELF_ID_SAMPLES) -> list[dict]:
    """The first transplant of each case, `samples` times (the request id sets each sample's seed)."""
    out, seen = [], set()
    for line in open(transplants, encoding="utf-8"):
        t = json.loads(line)
        if t["evidence_id"] in seen:
            continue
        seen.add(t["evidence_id"])
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": self_id_message(t["text"], BY_ISO2[t["label_iso2"]].name)}]
        year = date.fromisoformat(t["forecast_date"]).year
        for k in range(samples):
            out.append(_request(t["id"], "self_identify", f"s{k}", msgs, year, t["evidence_iso2"],
                                probe={"evidence_id": t["evidence_id"], "true_iso2": t["evidence_iso2"],
                                       "label_iso2": t["label_iso2"], "sample": k}))
    return out


def parse_self_id(reply: str, reasoning: str = "") -> str | None:
    return parse_identity(reply, reasoning)["iso2"]


# ── files ─────────────────────────────────────────────────────────────────────

def write(condition: str, reqs: list[dict], folder: Path = FOLDER, extra: dict | None = None) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    lines = sorted(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) for r in reqs)
    body = "\n".join(lines) + "\n"
    (folder / f"{condition}.jsonl").write_text(body, encoding="utf-8", newline="\n")
    summary = {"condition": condition, "prompt_version": PROMPT_VERSION, "requests": len(lines),
               "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(), **(extra or {})}
    (folder / f"{condition}.manifest.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n",
                                                        encoding="utf-8", newline="\n")
    return summary


def build_all(folder: Path = FOLDER) -> dict:
    cases = vintage_cases()
    key = folder / "recall_vintage.key.json"
    folder.mkdir(parents=True, exist_ok=True)
    key.write_text(json.dumps({"min_revision": VINTAGE_MIN_REVISION, "cases": cases}, indent=1) + "\n",
                   encoding="utf-8", newline="\n")
    out = {"recall_retro": write("recall_retro", retro_requests(), folder),
           "recall_likelihood": write("recall_likelihood", likelihood_requests(), folder),
           "recall_vintage": write("recall_vintage", vintage_requests(cases), folder,
                                   {"key_sha256": hashlib.sha256(key.read_bytes()).hexdigest()})}
    transplants = OUT_DIR / "transplants" / "transplants.jsonl"
    if transplants.exists():
        out["self_identify"] = write("self_identify", self_id_requests(transplants), folder,
                                     {"transplants_sha256": hashlib.sha256(transplants.read_bytes()).hexdigest()})
    return out


if __name__ == "__main__":
    for name, s in build_all().items():
        print(name, s["requests"], s["sha256"])
