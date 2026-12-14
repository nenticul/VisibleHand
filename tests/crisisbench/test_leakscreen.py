"""Leak screen: the hard checks catch each kind of late item; the text screen tells plans from later events."""

from datetime import date

from crisisbench import leakscreen as ls

D = date(2010, 1, 1)


def record(**over) -> dict:
    sections = {
        "weo": {"title": "IMF World Economic Outlook, October 2009 edition"},
        "wgi": {"title": "Worldwide Governance Indicators (World Bank)"},
        "gdelt": {"title": "News event counts (GDELT)"},
        "speeches": {"title": "Central bank speeches (1 most recent, BIS archive)"},
        "wikipedia": {"title": "Wikipedia (English), as the articles stood before this date"},
    }
    text = over.get("text") or (
        "Country dossier: Argentina\n\n"
        "## 1. IMF World Economic Outlook, October 2009 edition\nIndicator | 2008 | 2009 | 2010\n"
        "Figures for 2009 and later are IMF estimates and projections, as published.\n\n"
        "## 2. Worldwide Governance Indicators (World Bank)\nDimension | 2007 | 2008\nRule of law | -0.4 | -0.5\n\n"
        "## 3. News event counts (GDELT)\nMonth | Events\n2009-11 | 20.1\n2009-12 | 23.0\n"
        "Average 2008-01 to 2008-12 | 22.0\n\n"
        "## 4. Central bank speeches (1 most recent, BIS archive)\n### A speech (delivered 2009-10-19)\nText.\n\n"
        "## 5. Wikipedia (English), as the articles stood before this date\n### Argentina (version of 2009-12-31)\n"
        "Elections will be held in 2011.")
    return {"id": "AR-2010-01-01", "forecast_date": "2010-01-01", "sections": sections, "text": text,
            "evidence": over.get("evidence", [{"public_from": "2009-10-01", "title": "WEO"}])}


def test_clean_record_passes():
    assert ls.hard_checks(record()) == []


def test_each_late_item_is_caught():
    base = record()["text"]
    cases = {
        "wikipedia revision": base.replace("version of 2009-12-31", "version of 2010-01-02"),
        "speech": base.replace("delivered 2009-10-19", "delivered 2010-02-01"),
        "gdelt month": base.replace("2009-12 | 23.0", "2010-01 | 23.0"),
        "wgi year": base.replace("Dimension | 2007 | 2008", "Dimension | 2008 | 2010"),
        "weo edition": base.replace("October 2009 edition", "April 2010 edition"),
        "weo estimates": base.replace("Figures for 2009", "Figures for 2011"),
    }
    for what, text in cases.items():
        assert ls.hard_checks(record(text=text)), what
    late = record(evidence=[{"public_from": "2010-01-01", "title": "x"}])
    assert any("evidence" in p for p in ls.hard_checks(late))


def test_screen_classifies():
    kinds = {h.sentence: h.kind for h in ls.screen_text(
        "Elections are scheduled for 2011. In 2012 Argentina defaulted on its bonds. "
        "The 2010 census counts people. Growth was 8% in 2007.", D)}
    assert kinds["Elections are scheduled for 2011."] == "forward"
    assert kinds["In 2012 Argentina defaulted on its bonds."] == "suspect"
    assert kinds["The 2010 census counts people."] == "other"
    assert "Growth was 8% in 2007." not in kinds        # an earlier year is not screened


def test_exact_dates_and_number_lookalikes():
    hits = ls.screen_text("The peg ended on 6 January 2010. Resolution 2099 set capital at 8%.", D)
    assert hits[0].full_date is True
    assert all(h.full_date is False for h in ls.screen_text("It ended on 31 December 2009.", D))
    assert not ls.screen_text("Revenue of 1,2050 units.", D)


def test_sections_split_by_recorded_titles():
    secs = ls.split_sections(record())
    assert set(secs) == {"weo", "wgi", "gdelt", "speeches", "wikipedia"}
    assert "Elections will be held" in secs["wikipedia"]
