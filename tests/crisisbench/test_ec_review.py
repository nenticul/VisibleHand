"""Regression checks for the hand-off and independent optimisation checks."""
import json

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.stats import binom

from crisisbench.analysis import audit, identification as ident, mechanism, scoring
from crisisbench.labels import currency_rule, imf_mona
from crisisbench.run import dryrun, runner
from crisisbench.run.backends import FakeBackend


def test_cutoff_without_supported_years():
    from crisisbench.analysis import recall
    assert recall.step_fit([2003], [0.1], [0]) == {"cutoff": None, "level": None}
    result = recall.cutoff([], boot=5)
    assert result["cutoff"] is None and result["share_with_break"] == 0


@pytest.mark.parametrize("n,p,cap,alpha", [(1,.5,.1,.05), (7,.2,.4,.4), (25,.4,.5,.15), (30,.6,.35,.05)])
def test_optimal_test_against_unrestricted_count_lp(n,p,cap,alpha):
    # For D in [-.5,.5], a unit shift in the mean shifts p by one.
    a = audit.optimal_audit(n,.5,p-.5,cap,alpha=alpha)
    k = np.arange(n+1)
    null = binom.pmf(k,n,p)
    local = null * (k-n*p)/(p*(1-p))
    large = (binom.pmf(k,n,p+cap)-null)/cap
    lp = linprog(np.r_[np.zeros(n+1),-1.], A_ub=[np.r_[null,0],np.r_[-local,1],np.r_[-large,1]],
                 b_ub=[alpha,0,0], bounds=(0,1) if n==1 else [(0,1)]*(n+1)+[(0,None)])
    assert lp.success and a.slope == pytest.approx(-lp.fun)
    x = np.linspace(.00001,cap,501)
    assert np.min((a.power(p+x)-a.size)/x) >= a.slope-1e-8
    assert a.expected_fine_share([p-.5]*n,.5) == pytest.approx(a.size)


def test_offset_bound_and_finite_ramp():
    assert audit.offset_frontier(.01,.05,.5) == pytest.approx(2.5)
    assert audit.offset_frontier(0,.05,0) == 0
    n = 2000
    r = audit.ramp(n,1,-.1,.1,.3,.1)
    k = np.arange(n+1)
    fine = np.clip(r["rate"]*(2*k/n-1-r["start"]),0,1)
    for b in (-.1,0,.1):
        size = binom.pmf(k,n,(b+1)/2) @ fine
        assert size <= .05
        for x in (.001,.1,.3):
            assert binom.pmf(k,n,(b+x+1)/2) @ fine - size >= x*r["guarantee"]
    assert 0 < r["guarantee"] <= r["limit"]


def test_cold_start_and_history_before_reporting_window():
    y = {("AR", t, "default"): int(t == 2004) for t in range(2004,2008)}
    k = ("AR",2004,"default")
    assert scoring.references(y)["country"][k] == scoring.references({**y,k:0})["country"][k]
    f = {i:.3 for i in y if i[1]>=2005}
    assert scoring.evaluate(f,y,corp_bands=0)["groups"]["all"]["n"] == 1


def test_table_comparator_and_no_extrapolation():
    m = ident.ModelData("m", 2005)
    k = "AR-2005-01-01"
    y = {("AR",2005,"coup"):1}
    m.raw[k] = {"coup":.9}
    m.neutered[k] = {"coup":.1}
    assert not ident.neutering_estimate(m,y)["available"]
    m.tables_named[k] = {"coup":.2}
    assert not ident.neutering_estimate(m,y)["available"]
    m.reident[k] = 1.
    assert not ident.neutering_estimate(m,y)["available"]
    m.reident[k] = .5
    assert ident.neutering_estimate(m,y)["upper"] == pytest.approx(2*np.log(2))


def test_currency_forced_negatives_only():
    s = {1998:1,1999:1,2000:2,2010:2,2011:2.1}
    assert currency_rule.covered_years("AA",s) >= {2000,2001,2002,2003,2004,2011}
    assert not {2005,2010} & currency_rule.covered_years("AA",s)


@pytest.mark.skipif(not imf_mona.HISTORY.exists(),reason="IMF Monitor workbook absent")
def test_history_predecessors_and_precautionary_exceptions():
    got = {(o.iso2,o.year) for o in imf_mona.onsets()}
    assert {("KE",2000),("LK",2001),("AR",2003),("UY",2002),("CI",2002)} <= got
    assert not {("TR",2005),("CM",2005),("KE",2003),("GH",2003),("LK",2003),("AR",2000)} & got


def test_gate_rejects_missing_shards_and_wrong_backend(tmp_path):
    p = tmp_path / "raw.jsonl"
    row = {"id":"r","condition":"raw","case_id":"AR-2005-01-01","arm":"plain",
           "stated_date":"2005-01-01","sha256":"0"}
    p.write_text(json.dumps(row),encoding="utf-8")
    cfg = runner.load_config("fake")
    root = tmp_path / "runs"
    runner.run(p,cfg,FakeBackend(),root)
    assert not dryrun.check(root,tmp_path,require_plan=True)["passes"]
    class Other(FakeBackend):
        name = "other"
    with pytest.raises(runner.RunMismatch):
        runner.run(p,cfg,Other(),root)
    d = root/"fake"/"raw"
    (d/"shards"/"00000.done.json").unlink()
    assert not dryrun.check_run(d,tmp_path)["passes"]


def test_invalid_bets_cannot_certify():
    for x in (-.1,1.1,np.nan):
        with pytest.raises(ValueError):
            mechanism.eprocess([.1],lambdas=[x])
    with pytest.raises(ValueError):
        mechanism.recertify([.1], 1., 1.)
    with pytest.raises(ValueError):
        mechanism.recertify([1.2], .4, 1.)


def test_paper_rehearsal(tmp_path):
    from crisisbench.analysis.paper import build
    result = build(fake=True, boot=6, out=tmp_path)
    assert result["synthetic"]
    assert {"transplant","ladder","recall_propensity","neutering_upper","neutering_across_cutoff"} <= set(
        result["identification"]["estimates"])
    assert "Fixed pool" in result["scores"]
    for stem in ("types","scores","frontier","contracts","estimates","reversal"):
        assert "Synthetic rehearsal" in (tmp_path/f"{stem}.tex").read_text()


def test_censoring_and_ladder_fail_closed():
    with pytest.raises(ValueError,match="uncensored"):
        ident._em(None,None,np.ones(10),1.,None)
    m = ident.ModelData("m", 2000)
    m.raw = {f"AR-{yr}-01-01":{"coup":.01} for yr in range(2010,2020)}
    y = {("AR",yr,"coup"):0 for yr in range(2010,2020)}
    other = ident.ModelData("other",2001,raw=m.raw)
    assert not ident.ladder_estimate([m,other],y,recency=False)["available"]


def test_fine_cap_applies_to_deterrence_only():
    curve = mechanism.PowerCurve.normal(.005)
    m = mechanism.optimal_weight(curve,.00009651,.00058178,penalty=.005)
    assert m["w_star"] > m["fine_cap"] and m["premium_at_w_star"] == .05
    clean = mechanism.mse(m["fine_cap"],0,.00009651,.00058178)
    assert m["rmse_at_w_star"]**2 < clean


def test_output_inventory_checks_actual_bytes(tmp_path):
    from crisisbench.run import freeze, plan
    class Fixture(FakeBackend):
        name = "vllm"
    p = tmp_path / "raw.jsonl"
    p.write_text(json.dumps({"id":"r","condition":"raw","case_id":"AR-2005-01-01","arm":"plain",
                             "stated_date":"2005-01-01","sha256":"0"}),encoding="utf-8")
    cfg = runner.load_config("fake")
    runner.run(p,cfg,Fixture(),tmp_path)
    folder = tmp_path / "fake" / "raw"
    check = lambda: freeze.verify_output(folder,cfg,plan.Step("raw"),freeze.sha(p),1)
    assert len(check()) == 64
    (folder/"shards"/"00000.jsonl").write_text("edited")
    with pytest.raises(ValueError):
        check()
