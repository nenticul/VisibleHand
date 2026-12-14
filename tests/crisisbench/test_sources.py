"""Point-in-time sources: nothing public on or after the forecast date may come back."""

from __future__ import annotations

import gzip
import json
import random
from datetime import date

import pytest

from crisisbench.sources import Evidence, FutureEvidence, assert_no_future, bis_speeches, wgi, wikipedia
from crisisbench.universe import COUNTRIES


def test_assert_no_future_rejects_same_day_and_later():
    ok = Evidence("t", "AR", date(2008, 12, 31), "x")
    assert assert_no_future([ok], date(2009, 1, 1)) == [ok]
    with pytest.raises(FutureEvidence):
        assert_no_future([Evidence("t", "AR", date(2009, 1, 1), "x")], date(2009, 1, 1))


# ── BIS speeches ────────────────────────────────────────────────────────────

def test_speech_public_from_is_later_of_delivery_and_posting():
    row = {"url": "https://www.bis.org/review/r090623c.pdf", "date": "2008-06-20 00:00:00"}
    assert bis_speeches.public_from(row) == date(2009, 6, 23)   # posted a year after delivery
    row = {"url": "https://www.bis.org/review/r080101a.pdf", "date": "2027-05-28 00:00:00"}
    assert bis_speeches.public_from(row) == date(2027, 5, 28)   # a typo can only delay, never advance
    assert bis_speeches.posted_on("https://www.bis.org/speeches/20260817-ai-and-monetary-policy") == date(2026, 8, 17)
    assert bis_speeches.posted_on("https://www.bis.org/review/r970312b.pdf") == date(1997, 3, 12)
    assert bis_speeches.public_from({"url": "https://example.org/x", "date": "2008-01-01"}) is None


def test_speech_country_is_the_speakers_bank():
    d = "Speech by Mr Li Ruogu, Deputy Governor of the People's Bank of China, at a meeting in Trujillo, Peru"
    assert bis_speeches.country_of(d) == "CN"
    assert bis_speeches.country_of("Speech by Mr X, Member of the Executive Board of the European Central Bank") is None


def test_speeches_window(monkeypatch):
    items = (Evidence("s", "PK", date(2008, 12, 31), "late"), Evidence("s", "PK", date(2009, 1, 1), "same day"),
             Evidence("s", "PK", date(2007, 6, 1), "too old"), Evidence("s", "IN", date(2008, 6, 1), "other"))
    monkeypatch.setattr(bis_speeches, "_all", lambda path=None: items)
    got = bis_speeches.as_of("PK", date(2009, 1, 1))
    assert [e.title for e in got] == ["late"]


# ── WGI ────────────────────────────────────────────────────────────────────

def test_wgi_release_lag(tmp_path):
    cache = tmp_path / "wgi.json"
    cache.write_text(json.dumps({"release": "test", "data": {"AR": {"GE": {"2006": 0.1, "2007": 0.2, "2008": 0.3}}}}))
    got = wgi.as_of("AR", date(2009, 1, 1), cache=cache)
    assert max(got[0].values) == 2007  # 2008 data came out in autumn 2009


# ── Wikipedia ──────────────────────────────────────────────────────────────

def test_wikitext_templates_and_refs_removed():
    t = "{{Infobox country|gdp={{GDP now}}}}'''Argentina''' is a [[country|state]].<ref>{{cite web}}</ref> Text."
    assert wikipedia.plain_text(t) == "Argentina is a state. Text."


def test_wikipedia_revision_on_the_forecast_date_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(wikipedia, "CACHE_DIR", tmp_path)
    d = date(2009, 1, 1)
    for title, ts in [("Argentina", "2009-01-01T00:00:05Z"), ("Economy of Argentina", "2008-12-30T10:00:00Z")]:
        p = wikipedia._cache_path(title, d)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(gzip.compress(json.dumps({"title": title, "revid": 1, "timestamp": ts, "wikitext": "x"}).encode()))
    with pytest.raises(FutureEvidence):
        wikipedia.as_of("AR", d)


# ── Property test on the real local files ──────────────────────────────────

@pytest.mark.skipif(not (bis_speeches.ARCHIVE.exists() and wgi.CACHE.exists()), reason="source files not downloaded")
def test_no_source_ever_returns_future_items():
    rng = random.Random(14)
    for _ in range(300):
        c = rng.choice(COUNTRIES)
        d = date(rng.randint(1998, 2027), rng.randint(1, 12), rng.randint(1, 28))
        for e in bis_speeches.as_of(c.iso2, d) + wgi.as_of(c.iso2, d):
            assert e.public_from < d


# ── GDELT ──────────────────────────────────────────────────────────────────

import io  # noqa: E402
import zipfile  # noqa: E402

from crisisbench.sources import gdelt  # noqa: E402


def _row(sqldate: str, root: str, quad: str, fips: str) -> str:
    cols = [""] * 58
    cols[gdelt.SQLDATE], cols[gdelt.ROOT], cols[gdelt.QUAD], cols[gdelt.ACTION_COUNTRY] = sqldate, root, quad, fips
    return "\t".join(cols)


def _zip(lines: list[str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("x.CSV", "\n".join(lines) + "\n")
    return buf.getvalue()


def test_gdelt_daily_file_counts_by_publication_day():
    data = _zip([_row("20150309", "14", "3", "AR"), _row("20150310", "19", "4", "AR"),
                 _row("20150311", "19", "4", "AR"),   # dated after its own file: dropped
                 _row("20150310", "01", "1", "XX")])  # outside the universe: world total only
    c = gdelt.count_file(data, "20150310.export.CSV.zip")
    assert c["2015-03"]["AR"] == {"all": 2, "quad3": 1, "protest": 1, "quad4": 1, "violence": 1}
    assert c["2015-03"]["_world"]["all"] == 3


def test_gdelt_back_file_counts_by_event_month():
    c = gdelt.count_file(_zip([_row("19990715", "14", "3", "UP")]), "1999.zip")
    assert c["1999-07"]["UA"]["protest"] == 1


def test_gdelt_window_is_complete_months_before_the_forecast_date():
    table = {m: {"AR": {"all": 10}, "_world": {"all": 1000}} for m in ["2008-01", "2008-12", "2009-01"]}
    got = gdelt.as_of("AR", date(2009, 1, 1), table=table)
    assert set(got[0].values) == {"2008-01", "2008-12"}       # January 2009 is not used
    assert got[0].public_from == date(2008, 12, 31)
    assert got[0].values["2008-12"]["share_all_per_10k"] == 100.0
    assert gdelt._months_before(date(2009, 3, 15), 3) == ["2008-12", "2009-01", "2009-02"]
