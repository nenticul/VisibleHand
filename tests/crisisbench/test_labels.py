"""Tests for the 80-country universe and the crisis label sources."""

from __future__ import annotations

import pytest

from core.worldstate.registry import UNIVERSE
from crisisbench.labels import currency_rule, powell_thyne, ucdp
from crisisbench.labels.schema import Onset
from crisisbench.universe import COUNTRIES, derive_rule_countries


# ── Universe ────────────────────────────────────────────────────────────────

def test_universe_has_80_unique_countries():
    assert len(COUNTRIES) == 80
    assert len({c.iso2 for c in COUNTRIES}) == 80
    assert len({c.gw for c in COUNTRIES}) == 80


def test_visiblehand_group_matches_registry():
    assert {c.iso2 for c in COUNTRIES if c.group == "visiblehand"} == set(UNIVERSE)


def test_rule_group_rederives_from_1999_snapshot():
    rule = [c.iso2 for c in COUNTRIES if c.group == "rule"]
    assert derive_rule_countries(set(UNIVERSE)) == rule


# ── Currency rule (synthetic series; no network) ───────────────────────────

def test_currency_rule_needs_excess_over_previous_year():
    steady = {2000: 1.0, 2001: 1.4, 2002: 1.96}  # 40% then 40%: no 10-point jump in 2002
    assert currency_rule.crisis_years(steady) == []  # 2001 has no prior-year change to compare
    jump = {2000: 1.0, 2001: 1.05, 2002: 1.5}
    assert currency_rule.crisis_years(jump) == [2002]


def test_currency_rule_keeps_first_year_of_five_year_window():
    s = {2000: 1.0, 2001: 1.0, 2002: 2.0, 2003: 2.0, 2004: 4.0, 2005: 4.0, 2006: 4.0, 2007: 8.0}
    assert currency_rule.crisis_years(s) == [2002, 2007]


def test_euro_adoption_is_not_a_depreciation():
    series = {2012: 0.547, 2013: 0.529, 2014: 0.753, 2015: 0.901}  # lats, then euros
    switch, rate = currency_rule.CONVERSIONS["LV"]
    converted = {y: (v / rate if y < switch else v) for y, v in series.items()}
    assert abs(converted[2014] / converted[2013] - 1) < 0.05


# ── Sources on the downloaded files (skipped if a file is missing) ─────────

def _have(module) -> bool:
    try:
        module.latest_file()
        return True
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not _have(powell_thyne), reason="Powell & Thyne file not downloaded")
def test_known_coups():
    got = {(o.iso2, o.year) for o in powell_thyne.onsets()}
    for case in [("TH", 2006), ("TH", 2014), ("EG", 2013), ("ZW", 2017), ("MM", 2021)]:
        assert case in got
    assert ("TR", 2016) not in got
    assert ("TR", 2016) in powell_thyne.attempts()


@pytest.mark.skipif(not _have(ucdp), reason="UCDP file not downloaded")
def test_known_civil_war_onsets():
    got = {(o.iso2, o.year) for o in ucdp.onsets()}
    assert ("UA", 2014) in got
    assert ("UA", 2022) not in got  # the 2022 invasion is interstate
    assert ("US", 2001) not in got  # excluded: transnational terrorism
    assert ("LK", 2006) in got


@pytest.mark.skipif(not currency_rule.CACHE.exists(), reason="exchange rates not cached")
def test_known_currency_crises():
    got = {(o.iso2, o.year) for o in currency_rule.onsets()}
    for case in [("AR", 2002), ("TR", 2001), ("TR", 2018), ("LK", 2022), ("EG", 2016)]:
        assert case in got
    for artefact in [("LV", 2014), ("GR", 2001), ("SK", 2009), ("HR", 2023)]:
        assert artefact not in got


def test_onset_rejects_unknown_type():
    with pytest.raises(ValueError):
        Onset("AR", 2001, "hyperinflation", "test")


# ── Manually downloaded sources (skipped if a file is missing) ─────────────

from crisisbench.labels import boc_boe, imf_mona, laeven_valencia  # noqa: E402
from crisisbench.labels.manual import SOURCES  # noqa: E402


def _have_manual(key: str) -> bool:
    return bool(SOURCES[key].files())


@pytest.mark.skipif(not _have_manual("boc_boe"), reason="BoC-BoE file not downloaded")
def test_known_defaults():
    got = {(o.iso2, o.year) for o in boc_boe.onsets()}
    for case in [("AR", 2001), ("LK", 2022), ("GR", 2012), ("UA", 2015), ("RU", 2022), ("EC", 2008), ("GH", 2022)]:
        assert case in got
    assert ("EG", 2012) not in got  # arrears to oil companies, not a market default
    assert ("US", 2008) not in got


def test_default_window_keeps_first_year():
    assert boc_boe.first_in_window([2001, 2002, 2006, 2007]) == [2001, 2006]


@pytest.mark.skipif(not _have_manual("laeven_valencia"), reason="Laeven & Valencia PDF not downloaded")
def test_known_banking_crises():
    got = {(o.iso2, o.year) for o in laeven_valencia.onsets()}
    for case in [("AR", 2001), ("US", 2007), ("GB", 2007), ("LB", 2019), ("TR", 2000), ("UA", 2014)]:
        assert case in got
    assert ("LK", 2023) not in got  # borderline in the paper
    assert ("LK", 2023) in laeven_valencia.borderline_cases()


@pytest.mark.skipif(not _have_manual("imf_mona"), reason="MONA file not downloaded")
def test_known_imf_programmes():
    got = {(o.iso2, o.year) for o in imf_mona.onsets()}
    for case in [("EG", 2016), ("EG", 2022), ("LK", 2023), ("AR", 2018), ("AR", 2022), ("PK", 2019)]:
        assert case in got
    assert ("EG", 2020) not in got  # follows the 2016 EFF within 12 months
    assert not any(iso2 == "MX" for iso2, _ in got)  # Mexico has only Flexible Credit Lines


@pytest.mark.skipif(not currency_rule.CACHE.exists(), reason="exchange rates not cached")
def test_rate_unifications_are_not_currency_crises():
    got = {(o.iso2, o.year) for o in currency_rule.onsets()}
    for case in currency_rule.UNIFICATIONS:
        assert case not in got


@pytest.mark.skipif(not _have_manual("boc_boe"), reason="BoC-BoE file not downloaded")
def test_official_arrears_only_in_robustness_variant():
    main = {(o.iso2, o.year) for o in boc_boe.onsets()}
    wide = {(o.iso2, o.year) for o in boc_boe.onsets(include_official=True)}
    assert len(wide) > len(main)
    assert ("MX", 2017) in wide and ("MX", 2017) not in main  # official arrears only
