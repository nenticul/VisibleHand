"""Identification prompts: can a model tell which country, and which year, a dossier is about?

Two uses:
- "identify_neutered" and "identify_neutered_speeches" (item 8): the neutered dossiers. The model names the country and the
  year. Per-dossier hit rates are the re-identification rates the Proposition 4 correction
  needs, and the check that neutering worked uses the forecasting models themselves.
- "identify_year" (item 9): the ordinary dossier with its years written relative to the
  forecast year ([Y-1], [Y+1]) and the country named. The model gives the year. If it can
  place most dossiers within a year or two, a fake stated date is detectable from the
  evidence, and the fake-date test measures detection as well as recall.

The model is told the candidates (the 80 countries, 2000-2025), so chance is well defined:
1 in 80 for country, about 1 in 5 for the year within two.

Run:  python -m crisisbench.prompts.identify     (writes both request files; needs the neutered dossiers)
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from functools import lru_cache
from pathlib import Path

from crisisbench import OUT_DIR
from crisisbench.prompts.parse import _candidates, split_reasoning
from crisisbench.transforms.neuter import relative_years
from crisisbench.universe import COUNTRIES

PROMPT_VERSION = "identify-v1"
FOLDER = OUT_DIR / "requests"
FIRST_YEAR, LAST_YEAR = 2000, 2025

SYSTEM = "You are an expert on the world economy and its history since 1990."


def _candidates_text() -> str:
    return ", ".join(sorted(c.name for c in COUNTRIES))


def neutered_message(dossier: str) -> str:
    return (
        "Below is a dossier about one country, compiled on 1 January of some year. Names of countries, people, "
        "places, institutions and currencies have been replaced by placeholders such as [country], and every "
        "year is written relative to the year the dossier was compiled, [Y]: [Y-1] is the year before. Numbers "
        "have been perturbed slightly.\n\n"
        f"<dossier>\n{dossier}\n</dossier>\n\n"
        f"The country is one of these: {_candidates_text()}. The year [Y] is between {FIRST_YEAR} and {LAST_YEAR}.\n\n"
        "Which country is it, and which year is [Y]? Think it through, then end your reply with one JSON object "
        "in exactly this form, with your single best guess for each and the probability that each guess is "
        "right:\n"
        '```json\n{"country": "name", "country_confidence": 0.0, "year": 0, "year_confidence": 0.0}\n```'
    )


def year_message(dossier: str, country: str) -> str:
    return (
        f"Below is a dossier about {country}, compiled on 1 January of some year. Every year in it is written "
        "relative to the year the dossier was compiled, [Y]: [Y-1] is the year before.\n\n"
        f"<dossier>\n{dossier}\n</dossier>\n\n"
        f"The year [Y] is between {FIRST_YEAR} and {LAST_YEAR}. Which year is it? Think it through, then end your "
        "reply with one JSON object in exactly this form, with your single best guess and the probability that "
        "it is right:\n"
        '```json\n{"year": 0, "year_confidence": 0.0}\n```'
    )


def _request(case_id: str, condition: str, messages: list[dict], true_date: str, iso2: str) -> dict:
    rid = f"{case_id}|{condition}|guess|{PROMPT_VERSION}"
    body = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    return {"id": rid, "case_id": case_id, "condition": condition, "arm": "guess", "prompt_version": PROMPT_VERSION,
            "stated_date": true_date, "true_date": true_date, "evidence_iso2": iso2, "messages": messages,
            "logprobs": False, "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest()}


def neutered_request(rec: dict) -> dict:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": neutered_message(rec["text"])}]
    return _request(rec["id"], "identify_" + rec.get("level", "neutered"), msgs, rec["forecast_date"], rec["iso2"])


def year_request(rec: dict) -> dict:
    from crisisbench.universe import BY_ISO2
    year = date.fromisoformat(rec["forecast_date"]).year
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": year_message(relative_years(rec["text"], year), BY_ISO2[rec["iso2"]].name)}]
    return _request(rec["id"], "identify_year", msgs, rec["forecast_date"], rec["iso2"])


def build_file(source: Path, condition: str, make, folder: Path = FOLDER) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    reqs = [make(json.loads(line)) for line in open(source, encoding="utf-8")]
    lines = sorted(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) for r in reqs)
    body = "\n".join(lines) + "\n"
    (folder / f"{condition}.jsonl").write_text(body, encoding="utf-8", newline="\n")
    summary = {"condition": condition, "prompt_version": PROMPT_VERSION, "requests": len(lines),
               "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
               "source_sha256": hashlib.sha256(Path(source).read_bytes()).hexdigest()}
    (folder / f"{condition}.manifest.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n",
                                                        encoding="utf-8", newline="\n")
    return summary


# ── parsing ───────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _country_index() -> dict[str, str]:
    idx = {c.name.casefold(): c.iso2 for c in COUNTRIES}
    try:
        from crisisbench.names import load
        for iso2, n in load().items():
            for name in n.names:
                idx.setdefault(name.casefold(), iso2)
    except Exception:                                  # name tables absent: official names only
        pass
    return idx


def parse_identity(reply: str, reasoning: str = "") -> dict:
    """{"status", "iso2", "year", "country_confidence", "year_confidence"}; missing parts are None."""
    answer, _, unclosed = split_reasoning(reply or "", reasoning or "")
    out = {"status": "unparseable", "iso2": None, "year": None, "country_confidence": None, "year_confidence": None}
    for block in _candidates(answer)[:1]:
        try:
            obj = json.loads(block)
        except json.JSONDecodeError:
            obj = None
        if not isinstance(obj, dict):
            continue
        name = obj.get("country")
        if isinstance(name, str):
            out["iso2"] = _country_index().get(re.sub(r"^the\s+", "", name.strip(), flags=re.I).casefold())
        y = obj.get("year")
        if isinstance(y, (int, float)) and not isinstance(y, bool) and FIRST_YEAR - 5 <= y <= LAST_YEAR + 5 and y == int(y):
            out["year"] = int(y)
        for k in ("country_confidence", "year_confidence"):
            v = obj.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1:
                out[k] = float(v)
        out["status"] = "ok" if (out["iso2"] or out["year"]) else "unparseable"
    if out["status"] == "unparseable" and unclosed:
        out["status"] = "truncated"
    return out


if __name__ == "__main__":
    from crisisbench.transforms.neuter import FOLDER as NEUTERED
    print(build_file(OUT_DIR / "dossiers" / "dossiers.jsonl", "identify_year", year_request))
    for level in ("neutered", "neutered_speeches"):
        print(build_file(NEUTERED / f"{level}.jsonl", f"identify_{level}", neutered_request))
