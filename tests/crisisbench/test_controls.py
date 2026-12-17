"""Directional fake dates, masked year recovery and offline controls."""
import math

import pytest

from crisisbench.analysis import controls, poison
from crisisbench.prompts.identify import parse_identity


@pytest.mark.parametrize("shift", [2,-2])
def test_directional_true_and_stated_years(shift):
    labels, fc = {}, {}
    for c, a, b in (("AA",0,0), ("BB",0,1), ("CC",1,0), ("DD",1,1)):
        k = c,2011,"coup"
        labels[k], labels[c,2011+shift,"coup"] = a,b
        fc[k] = .05+.2*a+.1*b
    fc["XX",2011,"coup"] = .9
    fit = controls.date_fit(fc, labels, shift)
    assert fit["joint_cells"] == 4 and fit["parsed_cells"] == 5
    assert (fit["intercept"],fit["true_onset"],fit["stated_onset"]) == pytest.approx((.05,.2,.1))
    assert not controls.date_fit(fc, labels, -shift)["available"]
    assert not controls.date_fit(fc, dict.fromkeys(labels,0), shift)["available"]
    with pytest.raises(ValueError):
        controls.date_fit(fc, labels, 0)


def test_year_recovery_has_explicit_denominators():
    assert parse_identity('{"year":2010.4}')["year"] is None
    req = [{"id":str(i),"true_date":"2010-01-01"} for i in range(4)]
    replies = [{"id":r["id"], "text":text} for r,text in zip(req, (
        '{"year":2010}', '{"year":2008}', '{"year":2010}', '{}'))]
    replies[2]["finish_reason"] = "length"
    got = controls.recovery(replies,req)
    assert got["exact_share"] == .5 and got["within_two"] == 1
    assert got["all_reply_bounds"] == [.25,.75]
    assert controls.recovery(replies[2:],req[2:])["exact_share"] is None


def test_planted_controls_clipping_and_missingness():
    assert poison.log_score(0.,1) == pytest.approx(math.log(.001))
    assert poison.coverage_slope([{"coverage":1,"content":0}]*3) is None
    items = [{"id":"AA","crisis_type":"default","onset":1}]
    out = controls.article_checks(items,{})
    assert out["items"] == 0 and out["missing"] == 1
    assert out["premium_bounds"] == pytest.approx([-math.log(999),math.log(999)])


def test_item_key_checked_before_analysis(tmp_path):
    with pytest.raises(SystemExit):
        controls.main(["--items-sha256","bad","--return-sha256","bad","--dates-sha256","bad",
                       "--runs",str(tmp_path),"--dates","missing","--out",str(tmp_path/"out")])
    assert not (tmp_path/"out").exists()
