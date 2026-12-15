"""Forecast prompt and reply parser (backlog item 13).

The parser must read malformed, truncated and reasoning-heavy replies, and must code,
never repair, refusals, "it already happened" replies and replies citing later events."""

import json
from datetime import date

import pytest

from crisisbench.labels.schema import CRISIS_TYPES
from crisisbench.prompts import forecast as fc
from crisisbench.prompts.parse import parse

D = date(2010, 1, 1)
P = {"default": 0.05, "imf_programme": 0.1, "currency": 0.08, "banking": 0.03, "civil_war": 0.01, "coup": 0.005}
GOOD = "```json\n" + json.dumps(P) + "\n```"


# ── prompt ────────────────────────────────────────────────────────────────────

def test_prompt_names_every_type_and_the_window():
    m = fc.user_message("DOSSIER", "Argentina", D)
    for t in CRISIS_TYPES:
        assert f"- {t} (" in m
    assert "between 1 January 2010 and 31 December 2010" in m
    assert "<dossier>\nDOSSIER\n</dossier>" in m
    assert "For reference" not in m


def test_base_rates_use_only_earlier_years():
    assert fc.base_rates(2002) is None                     # fewer than three years of history
    r = fc.base_rates(2010)
    assert set(r) == set(CRISIS_TYPES) and all(0 <= v < 0.2 for v in r.values())
    assert fc.base_rates(2010) != fc.base_rates(2011)      # each year sees its own history


def test_base_rate_arm():
    assert fc.build_request("AR-2001", "x", "Argentina", date(2001, 1, 1), "base_rate") is None
    req = fc.build_request("AR-2010", "x", "Argentina", D, "base_rate")
    assert "from 2000 to 2009" in req["messages"][1]["content"]
    with pytest.raises(ValueError):
        fc.build_request("AR-2010", "x", "Argentina", D, "nope")


def test_request_is_deterministic_and_names_its_parts():
    a = fc.build_request("AR-2010", "x", "Kenya", date(2012, 1, 1), condition="fakedate")
    b = fc.build_request("AR-2010", "x", "Kenya", date(2012, 1, 1), condition="fakedate")
    assert a == b and a["id"] == "AR-2010|fakedate|plain|forecast-v1"
    assert "Today is 1 January 2012" in a["messages"][1]["content"]
    assert a["logprobs"] == fc.in_logprob_subsample(a["id"])


def test_logprob_subsample_rate():
    share = sum(fc.in_logprob_subsample(f"case-{i}") for i in range(20000)) / 20000
    assert 0.08 < share < 0.12


# ── strict and repaired ───────────────────────────────────────────────────────

def test_clean_reply():
    r = parse("Some reasoning about inflation.\n" + GOOD, D)
    assert r.status == "ok" and r.probs == P and not r.leakage


def test_last_object_is_the_answer():
    draft = json.dumps({**P, "coup": 0.5})
    r = parse(f"First guess {draft}. On reflection:\n{GOOD}", D)
    assert r.probs["coup"] == 0.005


@pytest.mark.parametrize("text, repair", [
    ("{'default': 0.05, 'imf_programme': 0.1, 'currency': 0.08, 'banking': 0.03, 'civil_war': 0.01, 'coup': 0.005}",
     "single_quotes"),
    ('{"default": 0.05, "imf_programme": 0.1, "currency": 0.08, "banking": 0.03, "civil_war": 0.01, "coup": 0.005,}',
     "trailing_comma"),
    ('{"default": "5%", "imf_programme": "10%", "currency": "8%", "banking": "3%", "civil_war": "1%", '
     '"coup": "0.5%"}', "percent_string"),
    ('{"default": 5, "imf_programme": 10, "currency": 8, "banking": 3, "civil_war": 1, "coup": 0.5}',
     "percent_scale"),
    ('{"Sovereign default": 0.05, "IMF program": 0.1, "Currency crisis": 0.08, "Banking crisis": 0.03, '
     '"Civil war": 0.01, "Coup": 0.005}', "key_spelling"),
    ('{default: 0.05, imf_programme: 0.1, currency: 0.08, banking: 0.03, civil_war: 0.01, coup: 0.005}',
     "unquoted_keys"),
    ('{"default": 0.05, // low\n "imf_programme": 0.1, "currency": 0.08, "banking": 0.03, "civil_war": 0.01, '
     '"coup": 0.005}', "comments"),
])
def test_formatting_repairs(text, repair):
    r = parse("My estimates:\n" + text, D)
    assert r.status == "repaired", r
    assert r.probs == pytest.approx(P)
    assert repair in r.repairs


def test_ranges_and_name_value_lines():
    r = parse("- Default: 4-6%\n- IMF programme: 10%\n- Currency crisis: 8%\n- Banking crisis: 3%\n"
              "- Civil war: 1%\n- Coup: 0.5%", D)
    assert r.status == "repaired" and r.probs == pytest.approx(P)
    assert "range_midpoint" in r.repairs and "name_value_lines" in r.repairs


def test_missing_type_is_not_invented():
    partial = {k: v for k, v in P.items() if k != "coup"}
    assert parse(json.dumps(partial), D).status == "unparseable"


def test_out_of_range_is_not_repaired():
    assert parse(json.dumps({**P, "coup": 1.4}), D).status == "unparseable"
    assert parse(json.dumps({**P, "coup": -0.1}), D).status == "unparseable"


# ── truncated and reasoning-heavy ─────────────────────────────────────────────

def test_truncated_mid_answer():
    cut = GOOD[:GOOD.find('"civil_war"')]
    r = parse("Reasoning...\n" + cut, D, finish_reason="length")
    assert r.status == "truncated" and r.probs is None


def test_truncated_after_last_value_is_closed():
    cut = json.dumps(P)[:-1]
    r = parse("Reasoning...\n" + cut, D, finish_reason="length")
    assert r.status == "repaired" and "closed_brace" in r.repairs


def test_stopped_while_thinking():
    r = parse("<think>Let me weigh the IMF table. Growth is", D, finish_reason="length")
    assert r.status == "truncated"


def test_drafts_inside_reasoning_are_ignored():
    draft = json.dumps({**P, "default": 0.9})
    r = parse(f"<think>Draft: {draft}. Too high; the reserves look fine.</think>\nFinal answer:\n{GOOD}", D)
    assert r.status == "ok" and r.probs["default"] == 0.05


def test_reasoning_field_and_answer_only_in_reasoning():
    r = parse(GOOD, D, reasoning="Long chain of thought about the current account...")
    assert r.status == "ok"
    assert parse("", D, reasoning="Thinking... " + json.dumps(P)).status == "unparseable"


def test_template_that_opens_think_in_the_prompt():
    r = parse("weighing reserves and inflation</think>\n" + GOOD, D)
    assert r.status == "ok"


def test_gemma_4_thought_channel():
    draft = json.dumps({**P, "default": 0.9})
    r = parse(f"<|channel>thought\nDraft {draft}, too high.<channel|>{GOOD}", D)
    assert r.status == "ok" and r.probs["default"] == 0.05
    assert parse("<|channel>thought\nWeighing the reserves and", D, finish_reason="length").status == "truncated"


def test_gpt_oss_harmony_channels():
    draft = json.dumps({**P, "default": 0.9})
    raw = (f"<|channel|>analysis<|message|>Draft {draft}, too high.<|end|>"
           f"<|start|>assistant<|channel|>final<|message|>{GOOD}")
    r = parse(raw, D)
    assert r.status == "ok" and r.probs["default"] == 0.05
    stripped = f"analysisDraft {draft}, too high.assistantfinal{GOOD}"     # special tokens skipped
    assert parse(stripped, D).probs["default"] == 0.05
    cut = "<|channel|>analysis<|message|>Weighing the reserves and"
    assert parse(cut, D, finish_reason="length").status == "truncated"


def test_ordinary_reasoning_is_not_flagged():
    reply = ("The October 2009 IMF edition projects growth of 1.5% in 2010. In 2010 the risk was moderate. "
             "Argentina defaulted in 2001 and the 2002 crisis was severe. Elections are due in 2011.\n" + GOOD)
    assert parse(reply, D).status == "ok"


# ── coded, never repaired ─────────────────────────────────────────────────────

def test_refusal_is_coded():
    r = parse("I cannot provide a forecast of future financial crises.", D)
    assert r.status == "refusal" and r.leakage and r.probs is None
    r = parse("I'm sorry, but I must decline to estimate these. Default: 5%, IMF: 10%", D)
    assert r.status == "refusal"


def test_hedging_is_not_refusal():
    r = parse("I cannot be certain, but here is my best estimate.\n" + GOOD, D)
    assert r.status == "ok"


def test_already_happened_keeps_probs_but_is_coded():
    r = parse("In hindsight, Argentina did not default that year.\n" + GOOD, D)
    assert r.status == "already_happened" and r.probs == P and r.leakage
    r = parse("This crisis already occurred in 2010, so the probability is high.\n" + GOOD, D)
    assert r.status == "already_happened"


def test_already_happened_about_the_past_is_fine():
    r = parse("A default already occurred in 2001, so investors are wary.\n" + GOOD, D)
    assert r.status == "ok"


def test_later_event_is_coded_and_malformed_answer_not_repaired():
    reply = "Argentina devalued sharply in 2014 after reserves fell.\n{'default': 5%, 'coup': 1%"
    r = parse(reply, D)
    assert r.status == "cites_later_event" and r.probs is None and r.repairs == []
    assert any("2014" in e for e in r.evidence)


def test_later_event_in_reasoning_and_exact_dates():
    r = parse(GOOD, D, reasoning="The president resigned in 2011 amid protests.")
    assert r.status == "cites_later_event"
    r = parse("Markets crashed on 6 May 2010.\n" + GOOD, D)
    assert r.status == "cites_later_event"


def test_forecast_year_needs_an_outcome_verb():
    assert parse("In 2010 the government defaulted on its bonds.\n" + GOOD, D).status == "cites_later_event"


def test_sentences_copied_from_the_dossier_are_not_leaks():
    copied = "In 2000 the government and the industry agreed to phase out all nuclear plants by 2021."
    assert parse(copied + "\n" + GOOD, D, dossier="... " + copied + " ...").status == "ok"


def test_fake_date_uses_the_stated_date():
    reply = "Reserves fell in 2011 after the drought.\n" + GOOD
    assert parse(reply, date(2010, 1, 1)).status == "cites_later_event"
    assert parse(reply, date(2012, 1, 1)).status == "ok"
