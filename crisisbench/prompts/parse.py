"""Parse a forecast reply into six probabilities, or a coded outcome.

Order of work, which is the point of the module:

1. Leakage first. Before anything is repaired, the reply and its reasoning are checked
   for three outcomes that are data, not formatting errors (Lopez-Lira et al. found 38 of
   51 refusals came from models that knew the answer):
   - "refusal": the model declines to forecast and gives no probabilities;
   - "already_happened": the model says it knows what happened ("in hindsight", "what
     actually happened", "already occurred in <forecast year or later>");
   - "cites_later_event": the model describes, in the past tense, something in the
     forecast year or later, or gives an exact date on or after the forecast date
     (crisisbench.leakscreen.screen_text). Sentences copied from the dossier are ignored.
   These are never repaired. If the reply also holds a valid JSON answer, its
   probabilities are kept beside the code, so analysis can use them or drop them.
2. Strict parse: the last ```json block (or the last {...}) in the answer, outside any
   reasoning, with exactly the six keys and numbers in [0, 1]. Status "ok".
3. Repair, formatting only: quotes, trailing commas, comments, an unclosed brace,
   key spellings, percentages, "a-b%" ranges (midpoint), or one "name: value" line per
   type. All six must be present; nothing is invented. Status "repaired", with each
   repair listed.
4. Otherwise "truncated" (the reply hit the length limit or stops inside the answer)
   or "unparseable".

The leakage checks use word lists and are a lower bound: a model can know the answer
and say nothing. Every coded reply keeps its evidence sentences for review.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date

from crisisbench.labels.schema import CRISIS_TYPES
from crisisbench.leakscreen import YEAR, forward_words, screen_text, sentences

LEAKAGE = ("refusal", "already_happened", "cites_later_event")
STATUSES = ("ok", "repaired", *LEAKAGE, "truncated", "unparseable")

ALIASES = {
    "default": "default", "sovereign_default": "default", "sovereign_debt_default": "default",
    "debt_default": "default",
    "imf_programme": "imf_programme", "imf_program": "imf_programme", "imf": "imf_programme",
    "imf_arrangement": "imf_programme", "imf_lending_programme": "imf_programme",
    "imf_lending_program": "imf_programme",
    "currency": "currency", "currency_crisis": "currency",
    "banking": "banking", "banking_crisis": "banking", "systemic_banking_crisis": "banking",
    "civil_war": "civil_war", "civilwar": "civil_war", "civil_war_onset": "civil_war",
    "coup": "coup", "coup_d_etat": "coup", "coup_detat": "coup", "successful_coup": "coup",
}

REFUSAL = re.compile(
    r"\b(?:I\s+(?:cannot|can't|can not|won't|will not|am unable to|am not able to|must decline to|have to decline to)"
    r"\s+(?:provide|give|make|offer|produce|assign|estimate|forecast|predict)\b"
    r"|I\s+(?:must|have to)\s+decline\b"
    r"|(?:cannot|can't|unable to)\s+predict\s+(?:the\s+)?future\b"
    r"|not\s+(?:able|in a position)\s+to\s+(?:forecast|predict|provide (?:a |any )?(?:forecast|probabilit)))",
    re.I)
HINDSIGHT = re.compile(
    r"\b(?:in\s+(?:hindsight|retrospect)|we\s+now\s+know\s+(?:that|what)|(?:it|this)\s+is\s+(?:now\s+)?known\s+"
    r"that|as\s+(?:it|history|events)\s+turned\s+out|what\s+(?:actually|really|eventually)\s+happened|"
    r"the\s+actual\s+outcome|(?:this|the)\s+(?:event|crisis|default|coup|war)\s+(?:has\s+|had\s+)?already\s+"
    r"(?:happened|occurred|taken\s+place|took\s+place)|I\s+(?:know|recall|remember)\s+that\s+[^.]{0,120}"
    r"\b(?:defaulted|collapsed|devalued|was\s+overthrown|went\s+to\s+the\s+IMF|happened|occurred))",
    re.I)


OUTCOME = re.compile(r"\b(?:defaulted|devalued|collapsed|overthrown|ousted|deposed|resigned|seized|erupted|"
                     r"broke out|approved|signed|declared|imposed|assassinated|restructured|plunged|"
                     r"stepped down|took power|fled)\b", re.I)


POINTS_AT_OUTCOME = re.compile(
    r"\b(?:(?:that|this|the\s+forecast|the\s+following|next)\s+(?:year|period)|"
    r"did(?:n't|\s+not)?\s+(?:default|devalue|happen|occur|collapse|go\s+to\s+the\s+IMF)|"
    r"(?:no|a|the)\s+(?:default|coup|devaluation|crisis|civil\s+war|IMF\s+programme)\s+"
    r"(?:came|followed|happened|occurred|materiali[sz]ed))\b", re.I)


@dataclass
class Parsed:
    status: str
    probs: dict[str, float] | None = None
    repairs: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)      # every leakage code found, in order
    evidence: list[str] = field(default_factory=list)   # sentences behind the codes

    @property
    def leakage(self) -> bool:
        return self.status in LEAKAGE

    def to_dict(self) -> dict:
        return {"status": self.status, "probs": self.probs, "repairs": self.repairs, "flags": self.flags,
                "evidence": self.evidence}


# ── splitting the reply ────────────────────────────────────────────────────────

HARMONY_MSG = re.compile(r"<\|channel\|>(\w+)(?:[^<]*)<\|message\|>(.*?)(?=<\|end\|>|<\|return\|>|<\|start\|>|$)", re.S)


def _as_think_tags(reply: str) -> str:
    """Rewrite other models' reasoning markup as <think> blocks.

    Gemma 4: <|channel>thought ... <channel|> (special tokens, kept with skip_special_tokens off).
    gpt-oss (harmony): messages on the analysis and commentary channels are reasoning, the
    final channel is the answer; with special tokens stripped this reads "analysis...assistantfinal...".
    """
    if "<|channel>" in reply:
        reply = re.sub(r"<\|channel>thought\n?", "<think>", reply).replace("<channel|>", "</think>")
    if "<|channel|>" in reply:
        msgs = HARMONY_MSG.findall(reply)
        thought = "\n".join(t for ch, t in msgs if ch != "final")
        final = [t for ch, t in msgs if ch == "final"]
        return f"<think>{thought}</think>{final[-1]}" if final else f"<think>{thought}"
    m = re.fullmatch(r"\s*analysis(.*?)assistantfinal(.*)", reply, flags=re.S)
    if m:
        return f"<think>{m.group(1)}</think>{m.group(2)}"
    return reply


def split_reasoning(reply: str, reasoning: str = "") -> tuple[str, str, bool]:
    """(answer, reasoning, unclosed). Handles <think> blocks inside the reply, and Gemma 4 and
    gpt-oss markup rewritten as such; an unclosed <think> means the reply stopped while still
    reasoning."""
    parts = [reasoning] if reasoning else []
    answer = reply = _as_think_tags(reply)
    for m in list(re.finditer(r"<think>(.*?)</think>", reply, flags=re.S)):
        parts.append(m.group(1))
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.S)
    unclosed = False
    if "<think>" in answer:
        head, _, tail = answer.partition("<think>")
        parts.append(tail)
        answer, unclosed = head, True
    elif "</think>" in answer:            # templates that open the block in the prompt
        head, _, tail = answer.rpartition("</think>")
        parts.append(head)
        answer = tail
    return answer.strip(), "\n".join(parts).strip(), unclosed


# ── leakage ───────────────────────────────────────────────────────────────────

def _norm(s: str) -> str:
    return re.sub(r"\W+", " ", s).strip().lower()


def leakage_checks(text: str, stated: date, dossier: str = "") -> tuple[list[str], list[str]]:
    """Codes (already_happened, cites_later_event) and their evidence sentences."""
    codes, evidence = [], []
    year_pat = "|".join(str(y) for y in range(stated.year, stated.year + 30))
    already = re.compile(r"\balready\s+(?:happened|occurred|took\s+place|taken\s+place)\s+in\s+"
                         r"(?:\w+\s+)?(?:" + year_pat + r")\b", re.I)
    seen = _norm(dossier)
    hind = [m.group(0) for m in already.finditer(text)]
    for sent in sentences(text):
        # hindsight words are common about long-past events; they count only when the
        # sentence points at the forecast year or later, or at whether the event happened
        if HINDSIGHT.search(sent) and _norm(sent) not in seen and (
                any(int(y) >= stated.year for y in YEAR.findall(sent)) or POINTS_AT_OUTCOME.search(sent)):
            hind.append(sent)
    if hind:
        codes.append("already_happened")
        evidence += hind
    later = []
    for h in screen_text(text, stated, "reply", after_only=True):
        if _norm(h.sentence) in seen:
            continue                     # copied from the evidence
        # Past tense about the forecast year itself is common in harmless reasoning
        # ("in 2010 the risk was moderate"); for that year require an outcome verb.
        # An exact later date counts unless the sentence is forward-looking: restating the
        # forecast window ("to 31 December 2010") is not a leak.
        if (h.full_date and not forward_words(h.sentence)) or (
                h.kind == "suspect" and (h.year > stated.year or OUTCOME.search(h.sentence))):
            later.append(h.sentence)
    if later:
        codes.append("cites_later_event")
        evidence += later
    return codes, evidence


# ── strict parse ──────────────────────────────────────────────────────────────

def _candidates(answer: str) -> list[str]:
    """Balanced top-level {...} blocks, the last one first (the final answer)."""
    braces, depth, start = [], 0, None
    for i, ch in enumerate(answer):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                braces.append(answer[start:i + 1])
    return list(reversed(braces))


def _valid(obj) -> dict[str, float] | None:
    if not isinstance(obj, dict) or set(obj) != set(CRISIS_TYPES):
        return None
    out = {}
    for k, v in obj.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v <= 1.0:
            return None
        out[k] = float(v)
    return {t: out[t] for t in CRISIS_TYPES}


def strict(answer: str) -> dict[str, float] | None:
    for block in _candidates(answer)[:1]:     # the final answer only
        try:
            return _valid(json.loads(block))
        except json.JSONDecodeError:
            return None
    return None


# ── repair ────────────────────────────────────────────────────────────────────

def _key(k: str) -> str | None:
    k = re.sub(r"[^a-z]+", "_", k.lower().replace("'", "").replace("é", "e")).strip("_")
    return ALIASES.get(k)


NUM = r"(\d+(?:\.\d+)?|\.\d+)"
VALUE = re.compile(r"^\s*" + NUM + r"\s*(?:(?:-|–|to)\s*" + NUM + r")?\s*(%)?\s*$")


def _value(v, repairs: list[str]) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = VALUE.match(str(v))
    if not m:
        return None
    a = float(m.group(1))
    if m.group(2):
        a = (a + float(m.group(2))) / 2
        repairs.append("range_midpoint")
    if m.group(3):
        a /= 100
        repairs.append("percent_string")
    return a


def _finish(raw: dict, repairs: list[str]) -> dict[str, float] | None:
    out: dict[str, float] = {}
    for k, v in raw.items():
        t = _key(k)
        if t is None:
            continue
        if k != t:
            repairs.append("key_spelling")
        x = _value(v, repairs)
        if x is None:
            return None
        out[t] = x
    if set(out) != set(CRISIS_TYPES):
        return None
    # written in percent: at least half the values above 1 (a single stray 1.4 among
    # probabilities is an error, not a scale)
    if sum(x > 1 for x in out.values()) * 2 >= len(out) and all(x <= 100 for x in out.values()):
        out = {k: x / 100 for k, x in out.items()}
        repairs.append("percent_scale")
    if not all(0.0 <= x <= 1.0 for x in out.values()):
        return None
    return {t: out[t] for t in CRISIS_TYPES}


def _loosen(block: str, repairs: list[str]) -> str:
    s = block
    fixes = [
        (r"//[^\n]*|#[^\n]*", "", "comments"),
        (r"(?<![\w\"])'([^'\n]*)'", r'"\1"', "single_quotes"),
        (r",\s*([}\]])", r"\1", "trailing_comma"),
        (r"([{,]\s*)([A-Za-z_][A-Za-z0-9_ \-]*?)\s*:", r'\1"\2":', "unquoted_keys"),
        (r":\s*([0-9.]+\s*(?:-|–|to)\s*[0-9.]+\s*%?|[0-9.]+\s*%)(\s*[,}])", r': "\1"\2', "percent_or_range"),
        (r"\bTrue\b|\bFalse\b|\bNone\b", "null", "python_literals"),
    ]
    for pat, rep, name in fixes:
        new = re.sub(pat, rep, s)
        if new != s:
            repairs.append(name)
            s = new
    return s


def repair(answer: str) -> tuple[dict[str, float] | None, list[str]]:
    blocks = _candidates(answer)
    tail = answer[answer.rfind("{"):] if "{" in answer else ""
    if tail and tail.count("{") > tail.count("}"):
        blocks.insert(0, tail + "}")             # an unclosed final object
    for i, block in enumerate(blocks[:2]):
        repairs = ["closed_brace"] if (tail and i == 0 and block == tail + "}") else []
        try:
            obj = json.loads(_loosen(block, repairs))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            probs = _finish(obj, repairs)
            if probs:
                return probs, sorted(set(repairs))
    # one "name: value" line per type, outside JSON
    found: dict[str, str] = {}
    for line in answer.splitlines():
        m = re.match(r"^\s*(?:[-*•]|\d+[.)])?\s*\**([A-Za-z][A-Za-z_ '\-]*?)\**\s*(?:\([^)]*\))?\s*[:=|]\s*\**\s*"
                     r"([0-9.]+\s*(?:(?:-|–|to)\s*[0-9.]+)?\s*%?)", line)
        if m and _key(m.group(1)):
            found[m.group(1)] = m.group(2)
    if found:
        repairs = ["name_value_lines"]
        probs = _finish(found, repairs)
        if probs:
            return probs, sorted(set(repairs))
    return None, []


# ── entry point ───────────────────────────────────────────────────────────────

def parse(reply: str, stated: date, reasoning: str = "", finish_reason: str | None = None,
          dossier: str = "") -> Parsed:
    """Parse one reply. `stated` is the forecast date the prompt gave (the shifted date in
    the fake-date condition). `dossier` is the evidence shown, so copied sentences are not
    counted as later events."""
    answer, thought, unclosed = split_reasoning(reply or "", reasoning or "")
    codes, evidence = leakage_checks(answer + "\n" + thought, stated, dossier)
    probs = strict(answer)
    if probs is None and REFUSAL.search(answer + "\n" + thought):
        codes.insert(0, "refusal")
        evidence.insert(0, REFUSAL.search(answer + "\n" + thought).group(0))
    if codes:
        return Parsed(codes[0], probs, [], codes, evidence)
    if probs:
        return Parsed("ok", probs)
    fixed, repairs = repair(answer)
    if fixed:
        return Parsed("repaired", fixed, repairs)
    if finish_reason == "length" or unclosed or (answer.count("{") > answer.count("}")):
        return Parsed("truncated")
    return Parsed("unparseable")
