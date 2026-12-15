"""Neutered dossiers (item 8), fake dates (item 9) and the identification prompts."""

import json
import random
import re
from datetime import date

import pytest

from crisisbench.names import load
from crisisbench.prompts import forecast as fc
from crisisbench.prompts.identify import neutered_request, parse_identity, year_request
from crisisbench.run.requests import build_file
from crisisbench.transforms import neuter as nt
from crisisbench.transforms.fakedate import shifted


@pytest.fixture(scope="module")
def names():
    return load()


def _rec(iso2, year, text):
    return {"id": f"{iso2}-{year}-01-01", "iso2": iso2, "forecast_date": f"{year}-01-01", "text": text,
            "evidence": []}


def test_relative_years():
    assert nt.relative_years("FY2009-10, mid2011, War_of_1971, 10.11.2002", 2012) == \
        "FY[Y-3]-10, mid[Y-1], War_of_[Y-41], 10.11.[Y-10]"
    assert nt.relative_years("In 2009 and 2012, not 2,009 or 12009; Q1,2011 in $1990; the 1990s.", 2012) == \
        "In [Y-3] and [Y], not 2,009 or 12009; Q1,[Y-1] in $[Y-22]; the [Y-22]s."


def test_table_jitter_keeps_headers_and_moves_values():
    text = ("## 1. IMF World Economic Outlook, October 2011 edition\nIndicator | 2009 | 2010\n"
            "Real GDP growth (%) | 2.6 | 5.6\n## 4. Central bank speeches\nGrowth | 2.6")
    out = nt.jitter_tables(text, random.Random(0))
    assert "Indicator | 2009 | 2010" in out and "Real GDP growth (%) | 2.6 | 5.6" not in out
    assert out.endswith("Growth | 2.6")                      # not a table section
    assert re.search(r"Real GDP growth \(%\) \| -?\d+\.\d \| -?\d+\.\d$", out, flags=re.M)


def test_prose_jitter_leaves_days_and_small_counts():
    out = nt.jitter_prose("On 25 November rates rose to 16.5% for 3 banks and 41 million people.", random.Random(1))
    assert "25 November" in out and "3 banks" in out and "16.5%" not in out


def test_names_neighbours_places_and_years_are_masked(names):
    kibaki = next(p.name for p in names["KE"].people if "Kibaki" in p.name)
    text = (f"Country dossier: Kenya\n## 4. Central bank speeches\nKenya borders Uganda and Tanzania in East Africa. "
            f"President {kibaki} spoke in Nairobi in 2009 about the Kenyan shilling and the KENYAN economy; "
            "let us see the US dollar.")
    out, counts = nt.neuter_one(_rec("KE", 2012, text), names)
    for gone in ("Kenya", "Uganda", "Tanzania", "East Africa", "Kibaki", "Nairobi", "2009", "shilling", "KENYAN"):
        assert gone not in out, gone
    assert "[Y-3]" in out and "let us see the US dollar" in out
    assert counts["own"]["country"] >= 2 and counts["foreign"]["country"] == 2


def test_us_regions_beat_country_names(names):
    text = "## 4. Speeches\nThe United States has fifty states in central North America."
    out, _ = nt.neuter_one(_rec("US", 2009, text), names)
    assert "fifty states" in out and "central [region]" in out and "United States" not in out


def test_corpus_rounds_and_adversary():
    texts, iso2, years = [], [], []
    for c, word in (("AA", "alpha"), ("BB", "beta"), ("CC", "gamma")):
        for y in range(2000, 2006):
            texts.append(f"The economy of [country] grew. The {word}land festival in {word}ville. "
                         f"Rates rose{' pandemic' if y == 2003 else ''}.")
            iso2.append(c)
            years.append(y)
    before = nt.adversary(texts, iso2, years)
    assert before["country_accuracy"] == 1.0
    local, period = nt.concentrated(texts, iso2, years, 0.8)
    assert {"alphaland", "betaville"} <= local and "economy" not in local and "pandemic" in period
    masked = [nt.mask_words(t, local, period) for t in texts]
    assert "[local-term]" in masked[0] and "alpha" not in masked[0]
    assert nt.adversary(masked, iso2, years)["country_accuracy"] < 1.0


def test_masked_year_prompt_and_raw_unchanged():
    raw = fc.build_request("AR-2010-01-01", "evidence", "Argentina", date(2010, 1, 1))
    assert "Today is 1 January 2010." in raw["messages"][1]["content"]
    m = fc.build_request("AR-2010-01-01~neutered", "evidence", "[country]", date(2010, 1, 1), mask_year=True)
    body = m["messages"][1]["content"]
    assert "Today is 1 January [Y]." in body and "31 December [Y]" in body and "2010" not in body
    with pytest.raises(ValueError):
        fc.build_request("x", "evidence", "[country]", date(2010, 1, 1), arm="base_rate", mask_year=True)


def test_fake_date_files(tmp_path):
    src = tmp_path / "d.jsonl"
    src.write_text("\n".join(json.dumps(_rec(c, 2010, "evidence")) for c in ("AR", "KE")) + "\n", encoding="utf-8")
    s = build_file(src, "fakedate_p2", folder=tmp_path, transform=lambda r: shifted(r, 2))
    assert s["requests"] == 2 and s["arms"] == ["plain"]
    reqs = [json.loads(l) for l in (tmp_path / "fakedate_p2.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["stated_date"] == "2012-01-01" and r["true_date"] == "2010-01-01" for r in reqs)
    assert "Today is 1 January 2012." in reqs[0]["messages"][1]["content"]
    assert "evidence" in reqs[0]["messages"][1]["content"]


def test_identification_prompts_and_parser():
    rec = _rec("KE", 2012, "Information available before 1 January 2012. Rates in 2011 rose.")
    y = year_request(rec)["messages"][1]["content"]
    assert "Kenya" in y and "[Y-1]" in y and "2011" not in y and "2012" not in y
    n = neutered_request({**rec, "text": "[country] rates in [Y-1] rose."})
    assert n["condition"] == "identify_neutered" and "Kenya, " in n["messages"][1]["content"]   # in the list
    r = parse_identity('<think>Maybe Ghana.</think>```json\n{"country": "Kenya", "country_confidence": 0.4, '
                       '"year": 2012, "year_confidence": 0.2}\n```')
    assert r == {"status": "ok", "iso2": "KE", "year": 2012, "country_confidence": 0.4, "year_confidence": 0.2}
    assert parse_identity('{"country": "the Netherlands", "year": "x"}')["iso2"] == "NL"
    assert parse_identity("<think>Hmm, the reserves", "")["status"] == "truncated"


def test_wikipedia_left_out_and_raw_nowiki(tmp_path):
    text = "Country dossier: X\n## 4. Speeches\nA speech.\n## 5. Wikipedia (English)\n### X\nX is a country."
    out = nt.without_wikipedia(text)
    assert out.endswith("## 5. Wikipedia (English)\n" + nt.WIKI_OMITTED) and "A speech." in out
    assert nt.section_text(out, "4") == "\n## 4. Speeches\nA speech."
    src = tmp_path / "d.jsonl"
    src.write_text(json.dumps(_rec("AR", 2010, text)) + "\n", encoding="utf-8")
    s = build_file(src, "raw_nowiki", folder=tmp_path, transform=nt.raw_without_wikipedia)
    body = (tmp_path / "raw_nowiki.jsonl").read_text(encoding="utf-8")
    assert s["arms"] == ["plain"] and "X is a country" not in body and "Argentina" in body


def test_tables_named_matches_neutered_numbers(names):
    text = ("Country dossier: Kenya\nInformation available before 1 January 2012.\n\n"
            "## 1. IMF World Economic Outlook, October 2011 edition\nIndicator | 2010 | 2011\n"
            "Real GDP growth (%) | 5.6 | 5.3\n\n## 4. Central bank speeches\nKenya speech.\n"
            "## 5. Wikipedia (English)\nKenya is a country.")
    rec = _rec("KE", 2012, text)
    named = nt.tables_named(rec)["text"]
    neutered = nt.tables_only(nt.neuter_one(rec, names)[0])
    row = lambda t: next(l for l in t.splitlines() if l.startswith("Real GDP"))
    assert row(named) == row(neutered) != "Real GDP growth (%) | 5.6 | 5.3"
    assert "Kenya speech" not in named and named.endswith(nt.TABLES_NOTE) and "2011 edition" in named
    assert "[country]" in neutered and "[Y-1] edition" in neutered


def test_jittered_counts_never_look_like_years():
    for seed in range(200):
        out = nt.jitter_prose("about 1990 units and 1,990 tonnes", random.Random(seed))
        assert not nt.YEAR.search(out.split(" and ")[0]), out
