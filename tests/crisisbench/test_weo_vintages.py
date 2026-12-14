"""The WEO vintage lookup must never return a vintage published after the forecast date."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from crisisbench.labels.manual import SOURCES
from crisisbench.vintages import weo
from crisisbench.vintages.weo import Vintage


def test_january_2009_forecast_sees_october_2008():
    assert weo.vintage_for(date(2009, 1, 1)) == Vintage(2008, "F")


def test_boundaries():
    assert weo.vintage_for(date(2008, 10, 31)) == Vintage(2008, "S")
    assert weo.vintage_for(date(2008, 11, 1)) == Vintage(2008, "F")
    assert weo.vintage_for(date(2009, 4, 30)) == Vintage(2008, "F")
    assert weo.vintage_for(date(2009, 5, 1)) == Vintage(2009, "S")


def test_no_vintage_is_ever_from_after_the_forecast_date():
    d = date(1991, 1, 1)
    while d < date(2027, 1, 1):
        v = weo.vintage_for(d)
        assert v.available_from <= d
        # and it is the latest such vintage
        assert not [w for w in weo.all_vintages(d) if w > v]
        d += timedelta(days=17)


def test_column_names_parse():
    assert weo.parse_vintage("S2008") == Vintage(2008, "S")
    assert weo.parse_vintage("F2008") == Vintage(2008, "F")
    assert weo.parse_vintage("Oct2011") == Vintage(2011, "F")
    assert weo.parse_vintage("Sept 2011") == Vintage(2011, "F")
    assert weo.parse_vintage("year") is None


def _fake_sheet():
    return [
        ["Real GDP growth"],
        ["country", "ISOAlpha_3Code", "year", "S2008", "F2008", "S2009"],
        ["Argentina", "ARG", "2008", "4.5", "6.5", "7.0"],
        ["Argentina", "ARG", "2009", "3.6", "2.6", "-1.5"],
    ]


def test_as_of_uses_only_public_vintage():
    table = weo.parse_sheet(_fake_sheet())
    v, series = weo.as_of(table, "ARG", date(2009, 1, 1))
    assert v == Vintage(2008, "F")
    assert series == {2008: 6.5, 2009: 2.6}  # the October 2008 forecast, not the -1.5 of April 2009


def test_unrecognised_layout_fails_loudly():
    with pytest.raises(ValueError):
        weo.parse_sheet([["a", "b"], ["1", "2"]])


@pytest.mark.skipif(not SOURCES["weo"].files(), reason="weohistorical.xlsx not downloaded")
def test_real_file_has_argentina_growth():
    tables = weo.load()
    assert any("ARG" in t for t in tables.values())


def test_autumn_sorts_after_spring_of_the_same_year():
    assert Vintage(2008, "S") < Vintage(2008, "F") < Vintage(2009, "S")


def test_stale_data_is_refused_not_silently_used():
    table = weo.parse_sheet(_fake_sheet())  # ends at the April 2009 vintage
    with pytest.raises(weo.StaleVintage):
        weo.as_of(table, "ARG", date(2010, 1, 1))  # October 2009 was public by then
    v, _ = weo.as_of(table, "ARG", date(2010, 1, 1), allow_stale=True)
    assert v == Vintage(2009, "S")


@pytest.mark.skipif(not SOURCES["weo"].files(), reason="weohistorical.xlsx not downloaded")
def test_real_file_october_2008_view_of_argentina():
    growth = weo.load()["ngdp_rpch"]
    v, series = weo.as_of(growth, "ARG", date(2009, 1, 1))
    assert v == Vintage(2008, "F")
    assert 2009 in series  # the forecast for 2009 as published in October 2008


# ── Full databases joined to the historical file ───────────────────────────

from crisisbench.vintages import weo_full  # noqa: E402

_HAVE_FULL = any(weo_full.FOLDER.glob("*")) if weo_full.FOLDER.exists() else False


@pytest.mark.skipif(not (_HAVE_FULL and SOURCES["weo"].files()), reason="WEO files not downloaded")
def test_join_runs_to_october_2026_without_breaks():
    tables = weo_full.load_all()
    growth = tables["NGDP_RPCH"]
    v, series = weo.as_of(growth, "ARG", date(2027, 1, 1))  # the forward run sees October 2026
    assert v == Vintage(2026, "F") and 2027 in series
    v, _ = weo.as_of(growth, "ARG", date(2024, 1, 1))
    assert v == Vintage(2023, "F")
    # where the sources meet, past-year values agree (median gap tiny)
    a, b = Vintage(2022, "F"), Vintage(2023, "S")
    gaps = sorted(abs(s[a][2021] - s[b][2021]) for s in growth.values()
                  if a in s and b in s and 2021 in s[a] and 2021 in s[b])
    assert gaps[len(gaps) // 2] < 0.1


def test_archive_file_vintage_comes_from_its_name():
    assert weo_full._ARCHIVE_NAME.search("weoapr2024all.xls").groups() == ("apr", "2024")
