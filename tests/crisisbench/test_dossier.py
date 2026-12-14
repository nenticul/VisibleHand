"""Dossier builder: deterministic, within budget, nothing public on or after the date."""

from datetime import date, timedelta

import pytest

from crisisbench.dossier import build as b
from crisisbench.sources import bis_speeches, gdelt, wgi, wikipedia

HAVE_DATA = (bis_speeches.ARCHIVE.exists() and wgi.CACHE.exists() and gdelt.COUNTS.exists()
             and (wikipedia.CACHE_DIR / "Argentina" / "2010-01-01.json.gz").exists())
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="source files not downloaded")


def test_cut_respects_the_limit_and_word_boundaries():
    text = "word " * 100
    out = b.cut(text, 50)
    assert len(out) <= 50 and out.endswith(" [...]") and "wor [" not in out
    assert b.cut("short", 50) == "short"


def test_clean_is_idempotent_and_normalises():
    raw = "Café  tax\r\n\r\n\r\n\r\nrate  up "
    assert b.clean(raw) == "Café tax\n\nrate up"
    assert b.clean(b.clean(raw)) == b.clean(raw)


def test_wiki_sections_split_on_level_two_headings_only():
    text = "Lead text.\n==Economy==\nGrowth.\n===Trade===\nExports.\n==History==\nOld."
    secs = b.wiki_sections(text)
    assert [h for h, _ in secs] == ["", "Economy", "History"]
    assert secs[1][1] == "Growth.\nTrade:\nExports."


def test_country_article_puts_economy_before_history():
    text = "Lead.\n==History==\nOld.\n==Geography==\nHills.\n==Economy==\nGrowth."
    out = b.wiki_excerpt(text, 1000, country_article=True)
    assert out.index("Economy:") < out.index("History:") and "Hills" not in out


def test_refuses_a_date_that_has_not_arrived():
    with pytest.raises(ValueError):
        b.build("AR", date.today() + timedelta(days=1))


@needs_data
def test_same_inputs_give_the_same_bytes():
    first = b.dump(b.build("AR", date(2010, 1, 1)))
    b._weo_tables.cache_clear()
    b._gdelt_table.cache_clear()
    assert b.dump(b.build("AR", date(2010, 1, 1))) == first


@needs_data
@pytest.mark.parametrize("year", [2000, 2002, 2010, 2025])
def test_every_item_public_before_the_date_and_within_budget(year):
    d = date(year, 1, 1)
    r = b.build("AR", d)
    assert r["chars"] <= b.MAX_CHARS
    assert all(date.fromisoformat(e["public_from"]) < d for e in r["evidence"])
    assert [k for k in r["sections"]] == ["weo", "wgi", "gdelt", "speeches", "wikipedia"]
    for key, budget in b.BUDGET.items():
        assert r["sections"][key]["chars"] <= budget


@needs_data
def test_argentina_2010_shows_the_october_2009_weo_and_2009_news():
    t = b.build("AR", date(2010, 1, 1))["text"]
    assert "October 2009 edition" in t
    assert "2009-12 |" in t and "2010-01 |" not in t
    assert "version of 2009-12" in t
