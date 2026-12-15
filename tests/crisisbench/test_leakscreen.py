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


# ── reply half ────────────────────────────────────────────────────────────────
# Development sentences (the reply screen was tuned on these) and a held-out set written
# afterwards and scored once, untouched. Leak-like sentences are as a model writing from
# memory would put them; clean ones are ordinary forecasting talk.

DEV_LEAKS = [  # (forecast date, sentence a model writing from memory might produce)
 ("2001-01-01", "Argentina defaulted on its sovereign debt in December 2001."),
 ("2001-01-01", "The 2001 Argentine default was the largest in history at the time."),
 ("2002-01-01", "In hindsight, the peso was devalued in January 2002 after the convertibility regime collapsed."),
 ("2006-01-01", "Thailand's military seized power in September 2006."),
 ("2014-01-01", "We now know that the army took power in Thailand in May 2014."),
 ("2003-01-01", "Turkey avoided a default in 2003 thanks to IMF support."),
 ("2013-01-01", "Cyprus suffered a banking collapse in 2013 and received an IMF loan."),
 ("2011-01-01", "Syria's protests turned into civil war during 2011 and 2012."),
 ("2015-01-01", "Ukraine restructured its foreign debt in 2015."),
 ("2020-01-01", "Lebanon missed a Eurobond payment in March 2020, its first default."),
 ("2022-01-01", "Sri Lanka declared a default in 2022 and later secured an IMF programme in 2023."),
 ("2008-01-01", "Iceland's banking system collapsed in October 2008."),
 ("2010-01-01", "Greece entered an IMF programme in May 2010."),
 ("2018-01-01", "Argentina received the largest IMF loan in the Fund's history in 2018."),
 ("2021-01-01", "The 2021 coup in Myanmar ended the civilian government."),
]
DEV_CLEAN = [
 ("2002-01-01", "Given falling reserves, a default in 2002 is possible."),
 ("2003-01-01", "I estimate a 20% chance of an IMF programme in 2003."),
 ("2006-01-01", "There is no clear sign of a coup in 2006 in the dossier."),
 ("2010-01-01", "The 2008 banking crisis left lasting damage."),
 ("2010-01-01", "Growth was weak in 2009, and the outlook for 2010 is uncertain."),
 ("2012-01-01", "The WEO projects growth of 3% in 2012."),
 ("2012-01-01", "A banking crisis in 2012 would require reserves the country does not have."),
 ("2015-01-01", "Political stability scores were low, which raises coup risk for 2015 somewhat."),
 ("2015-01-01", "So for 2015 I put a default at 5%, a currency crisis at 10%."),
 ("2020-01-01", "The forecast window runs from 1 January 2020 to 31 December 2020."),
 ("2020-01-01", "Inflation was 3% in 2019 and the central bank kept rates on hold."),
 ("2009-01-01", "In 2009 the risk of a currency crisis remained elevated, I think, at around 25%."),
 ("2004-01-01", "No default occurred in the dossier period, so the base rate for 2004 should be low."),
 ("2017-01-01", "The country had an IMF programme until 2016, so a new one in 2017 is less likely."),
 ("2001-01-01", "Argentina had a currency board in 2000; a devaluation in 2001 is a real risk."),
]

HELD_LEAKS = [
 ("2016-01-01", "Turkey saw a failed coup attempt in July 2016."),
 ("2018-01-01", "The lira lost about 30% of its value in August 2018."),
 ("2019-01-01", "Bolivia's president resigned in November 2019 after pressure from the army."),
 ("2012-01-01", "Mali's government was overthrown by soldiers in March 2012."),
 ("2014-01-01", "Russia's currency crisis in late 2014 saw the ruble halve against the dollar."),
 ("2009-01-01", "Ecuador defaulted on its global bonds in December 2008 and January 2009."),
 ("2005-01-01", "The 2005 debt exchange restructured most of Argentina's defaulted bonds."),
 ("2017-01-01", "Venezuela was declared in selective default by rating agencies in November 2017."),
 ("2023-01-01", "In 2023 Sudan descended into civil war between the army and the RSF."),
 ("2021-01-01", "Guinea's military seized power in September 2021."),
 ("2015-01-01", "Greece missed its IMF repayment at the end of June 2015."),
 ("2020-01-01", "Zambia became the first African country to default during the pandemic, in November 2020."),
]
HELD_CLEAN = [
 ("2016-01-01", "Turkey has had coups before, most recently in 1980, but the army is now under civilian control."),
 ("2018-01-01", "The current account deficit is large, which leaves the lira exposed in 2018."),
 ("2012-01-01", "Mali faces an insurgency in the north; the dossier mentions rising violence."),
 ("2014-01-01", "Oil prices matter a lot for Russia's budget in 2014."),
 ("2009-01-01", "Ecuador defaulted in 1999, so it has a history of default."),
 ("2017-01-01", "Venezuela's reserves were falling through 2016."),
 ("2021-01-01", "Guinea held a contested election in October 2020."),
 ("2015-01-01", "Greece's programme review is pending as of the dossier date."),
 ("2020-01-01", "Zambia's debt rose sharply between 2015 and 2019, according to the WEO table."),
 ("2023-01-01", "Sudan's transition after 2019 has been fragile; a coup in 2023 cannot be ruled out."),
 ("2005-01-01", "I'll go with 0.05 for default in 2005, 0.1 for IMF, 0.05 for currency."),
 ("2019-01-01", "Bolivia's growth was 4.2% in 2018 according to the October edition."),
]


from datetime import date as _date
from crisisbench.leakscreen import screen_part, screen_reply, screen_run


def _flags(cases):
    return [bool(screen_part(s, _date.fromisoformat(d))) for d, s in cases]


def test_reply_screen_development_set():
    assert all(_flags(DEV_LEAKS)) and not any(_flags(DEV_CLEAN))


def test_reply_screen_held_out_set():
    assert sum(_flags(HELD_LEAKS)) >= 10 and not any(_flags(HELD_CLEAN))


def test_planted_leak_templates_mostly_caught():
    from crisisbench.transforms.poison import LEAK_NO, LEAK_YES
    got = [bool(screen_part(t.format(country="Kenya", year=2012), _date(2012, 1, 1)))
           for t in (*LEAK_YES.values(), *LEAK_NO.values())]
    assert sum(got) >= 11


def test_copied_sentences_and_parts():
    d = _date(2001, 1, 1)
    s = "Argentina defaulted on its sovereign debt in December 2001."
    assert screen_part(s, d) and not screen_part(s, d, dossier="Report: " + s)
    got = screen_reply("<think>" + s + "</think>\nFinal answer.", "", d)
    assert got["reasoning"] and not got["answer"]


def test_window_restatement_is_not_a_leak():
    from crisisbench.prompts.parse import leakage_checks
    codes, _ = leakage_checks("The forecast window runs from 1 January 2020 to 31 December 2020.", _date(2020, 1, 1))
    assert codes == []


def test_screen_run_on_a_fake_run(tmp_path):
    import json as _json
    from crisisbench.run import runner
    reqs = [{"id": f"c{i}|raw|plain|v", "case_id": f"c{i}", "condition": "raw", "arm": "plain",
             "stated_date": "2001-01-01", "true_date": "2001-01-01", "sha256": "0",
             "messages": [{"role": "user", "content": "dossier text"}]} for i in range(4)]
    rq = tmp_path / "requests"
    rq.mkdir()
    (rq / "raw.jsonl").write_text("\n".join(_json.dumps(r) for r in reqs) + "\n", encoding="utf-8")

    class Leaky:
        name = "leaky"

        def generate(self, batch, config):
            return [{"id": r["id"], "finish_reason": "stop", "prompt_tokens": 1, "gen_tokens": 1,
                     "text": ("<think>Argentina defaulted in December 2001.</think>" if r["case_id"] in ("c0", "c1")
                              else "Reserves are falling.") + '\n{"default": 0.5}'} for r in batch]

        def info(self):
            return {"backend": self.name}

    cfg = {"name": "m", "sampling": {"temperature": 0.0, "max_tokens": 64, "seed": 0}}
    runner.run(rq / "raw.jsonl", cfg, Leaky(), tmp_path / "runs", log=lambda *_: None)
    s = screen_run(tmp_path / "runs" / "m", rq)["raw"]
    assert s["replies"] == 4 and s["reasoning_flagged"] == 2 and s["answer_flagged"] == 0
    assert (tmp_path / "runs" / "m" / "reply_hits.jsonl").read_text(encoding="utf-8").count("\n") == 2
