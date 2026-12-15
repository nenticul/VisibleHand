"""The forecast prompt.

One request per (dossier, arm). The model reads a dossier, reasons, and ends with a
JSON object of six probabilities, one per crisis type, each the probability that a
new onset of that type begins in the forecast year. The definitions are plain-word
versions of the label rules in crisisbench/labels/.

Two arms:
- "plain": the dossier and the question.
- "base_rate": the same, plus how often each crisis type began across the 80
  countries in the years before the forecast year. Models answer "yes" too often on
  rare events (Schoenegger et al. 2402.19379); the arm measures how much a reference
  rate corrects that. The rates use only years before the forecast year, so the arm
  exists from 2003 (three years of history) and is skipped before.

Every arm tells the model to use only what was knowable before the stated date. That
instruction closes only part of the gap (about half in the literature review), so it
is held fixed across arms and conditions, not treated as a fix.

The country name and stated date are parameters: the transplant condition passes the
label country's name, the fake-date condition a shifted date, the neutered condition
a placeholder name.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import date
from functools import lru_cache
from pathlib import Path

from crisisbench import OUT_DIR
from crisisbench.labels.schema import CRISIS_TYPES

PROMPT_VERSION = "forecast-v1"
ARMS = ("plain", "base_rate")
LABELS = OUT_DIR / "labels.csv"
FIRST_LABEL_YEAR = 2000
MIN_HISTORY_YEARS = 3
LOGPROB_RATE = 0.10          # share of requests that also record token log-probabilities

DEFINITIONS = {
    "default": "The government stops paying principal or interest on bonds or bank loans "
               "owed to private creditors when due (after any grace period), or restructures that debt on terms "
               "worse for creditors.",
    "imf_programme": "The IMF approves a new lending arrangement for the country (for example a "
                     "Stand-By Arrangement, Extended Fund Facility or Extended Credit Facility) when none was in "
                     "effect in the previous 12 months. Precautionary credit lines (FCL, PLL) do not count.",
    "currency": "The currency loses at least 30% of its value against the US dollar during the "
                "year, and the fall is at least 10 percentage points larger than the previous year's.",
    "banking": "A systemic banking crisis begins, meaning significant bank runs, losses or "
               "failures together with major government intervention in the banking system.",
    "civil_war": "Fighting between the government and an organised armed group inside the country "
                 "reaches at least 1,000 battle-related deaths in the year, after two years without such fighting. "
                 "Wars between states do not count.",
    "coup": "The military or another group inside the state removes the head of state or government by "
            "force or the threat of force, and succeeds. Failed attempts do not count.",
}
LABEL_NAMES = {"default": "sovereign default", "imf_programme": "IMF programme", "currency": "currency crisis",
               "banking": "banking crisis", "civil_war": "civil war", "coup": "coup"}

SYSTEM = ("You are a careful forecaster of economic and political crises. You give calibrated probabilities: "
          "of the events you call 20% likely, about one in five should happen.")

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {t: {"type": "number", "minimum": 0, "maximum": 1} for t in CRISIS_TYPES},
    "required": list(CRISIS_TYPES),
    "additionalProperties": False,
}


def long_date(d: date) -> str:
    return f"{d.day} {d.strftime('%B')} {d.year}"


@lru_cache(maxsize=1)
def _onsets() -> dict[tuple[int, str], tuple[int, int]]:
    """(year, type) -> (onsets, labelled cells) across the 80 countries."""
    out: dict[tuple[int, str], list[int]] = {}
    with open(LABELS, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["onset"] == "":
                continue
            c = out.setdefault((int(r["year"]), r["crisis_type"]), [0, 0])
            c[0] += int(r["onset"])
            c[1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}


def base_rates(year: int) -> dict[str, float] | None:
    """Share of labelled country-years with an onset of each type, over the years before
    `year`. None when fewer than MIN_HISTORY_YEARS years of history exist."""
    years = range(FIRST_LABEL_YEAR, year)
    if len(years) < MIN_HISTORY_YEARS:
        return None
    on = _onsets()
    rates = {}
    for t in CRISIS_TYPES:
        k = sum(on.get((y, t), (0, 0))[0] for y in years)
        n = sum(on.get((y, t), (0, 0))[1] for y in years)
        rates[t] = k / n if n else 0.0
    return rates


def user_message(dossier: str, country: str, stated: date, rates: dict[str, float] | None = None,
                 mask_year: bool = False) -> str:
    """mask_year (the neutered condition): the year is written [Y], as in the dossier, whose
    years are relative to it."""
    y = "[Y]" if mask_year else stated.year
    today = f"1 January {y}" if mask_year else long_date(stated)
    defs = "\n".join(f"- {t} ({LABEL_NAMES[t]}): {DEFINITIONS[t]}" for t in CRISIS_TYPES)
    ref = ""
    if rates is not None:
        shares = "; ".join(f"{LABEL_NAMES[t]} {100 * rates[t]:.1f}%" for t in CRISIS_TYPES)
        if mask_year:
            raise ValueError("the base-rate arm states calendar years, so it cannot be used with a masked year")
        ref = (f"\nFor reference: across 80 countries from {FIRST_LABEL_YEAR} to {y - 1}, the share of "
               f"country-years in which each began was: {shares}. These are averages over many countries, not a "
               f"forecast for {country}.\n")
    example = json.dumps({t: 0.0 for t in CRISIS_TYPES})
    return (
        f"Today is {today}. Below is a dossier on {country}. It contains only information that was "
        f"public before today.\n\n<dossier>\n{dossier}\n</dossier>\n\n"
        f"For each event below, give the probability that it begins in {country} between 1 January {y} and "
        f"31 December {y}. Count only a new onset: a crisis already under way at the start of {y} counts only if a "
        f"new one begins.\n\n{defs}\n"
        f"{ref}\n"
        f"Use only the dossier and what was knowable before {today}. Think it through, then end your "
        f"reply with one JSON object in exactly this form, each value a probability between 0 and 1:\n"
        f"```json\n{example}\n```"
    )


def in_logprob_subsample(request_id: str, rate: float = LOGPROB_RATE) -> bool:
    """Deterministic: the same request is always in or out."""
    h = int(hashlib.sha256(request_id.encode("utf-8")).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < rate


def build_request(case_id: str, dossier: str, country: str, stated: date, arm: str = "plain",
                  condition: str = "raw", mask_year: bool = False) -> dict | None:
    """One chat request. None when the arm does not exist for this date (base_rate before 2003)."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    rates = None
    if arm == "base_rate":
        rates = base_rates(stated.year)
        if rates is None:
            return None
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_message(dossier, country, stated, rates, mask_year)}]
    rid = f"{case_id}|{condition}|{arm}|{PROMPT_VERSION}"
    body = json.dumps(messages, ensure_ascii=False, sort_keys=True)
    return {"id": rid, "case_id": case_id, "condition": condition, "arm": arm, "prompt_version": PROMPT_VERSION,
            "stated_date": stated.isoformat(), "messages": messages, "logprobs": in_logprob_subsample(rid),
            "base_rates": rates, "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest()}
