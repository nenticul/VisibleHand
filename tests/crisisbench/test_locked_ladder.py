"""Two-stage cutoff lock on generated inputs. No production data."""
import hashlib
import json

import pytest

from crisisbench.analysis import locked_ladder as gate


def test_return_digest_and_reply_identity(tmp_path,monkeypatch):
    inventory = {"returned":{"mock":"digest"}}
    monkeypatch.setattr(gate.freeze,"inventory",lambda runs,part:inventory)
    raw = json.dumps(inventory,sort_keys=True,indent=2)+"\n"
    assert gate.check_return(tmp_path,hashlib.sha256(raw.encode()).hexdigest()) == inventory
    with pytest.raises(ValueError):
        gate.check_return(tmp_path,"a"*64)
    monkeypatch.setattr(gate.runner,"read_outputs",lambda folder:[{"id":"a"},{"id":"a"}])
    with pytest.raises(ValueError):
        gate.read_checked(tmp_path,[{"id":"a"},{"id":"b"}])


def test_date_lock_precedes_score_access(tmp_path):
    labels = {(c,y,"banking"): int(c=="AR") for y in range(2000,2026) for c in ("AR","PE","CA")}
    probes,scores = {},{}
    for name,cut in (("a",2017),("b",2021)):
        probes[name] = [dict(iso2=c,year=y,type=t,y=x,p=.1+.4*x*(y<=cut),p0=.1,q=.1,q0=.1,blind=.1)
                        for (c,y,t),x in labels.items()]
        scores[name] = {k:-.5+.01*(k[1]<=cut) for k in labels}
    dates = gate.date_probes(probes,"1"*64)
    path = tmp_path/"dates.json"
    assert gate.write_once(path,dates) == gate.freeze.sha(path)
    with pytest.raises(FileExistsError):
        gate.write_once(path,dates)
    assert gate.freeze.read(path) == dates
    out = gate.compare_locked(probes,labels,dates,lambda:scores,10)
    assert out["strict"]["point"]["paired"] == pytest.approx(.01)
    probes["a"].clear()
    dates = gate.date_probes(probes,"1"*64)
    out = gate.compare_locked(probes,labels,dates,lambda:pytest.fail("opened scores"),10)
    assert not out["strict"]["available"] and not out["step"]["available"]


def test_wrong_date_digest_blocks_reading_runs(tmp_path,monkeypatch):
    path = tmp_path/"dates.json"
    gate.write_once(path,{"corrupt":True})
    monkeypatch.setattr(gate,"check_return",lambda *a:pytest.fail("opened run inventory"))
    core = ["--core-runs",str(tmp_path),"--core-return-sha256","1"*64,"--core-dates",str(path),
            "--core-dates-sha256",gate.freeze.sha(path)]
    with pytest.raises(SystemExit):
        gate.main(["sensitivity","--runs",str(tmp_path),"--out",str(tmp_path/"out.json"),
                   "--return-sha256","1"*64,"--dates",str(path),"--dates-sha256","2"*64,*core])


def test_two_year_rule_dates_a_2023_break_that_three_years_cannot():
    labels = {(c,y,"banking"): int(c=="AR") for y in range(2000,2026) for c in ("AR","PE","CA")}
    probes = {}
    for name,cut in (("a",2019),("b",2023)):
        probes[name] = [dict(iso2=c,year=y,type=t,y=x,p=.1+.4*x*(y<=cut),p0=.1,q=.1,q0=.1,blind=.1)
                        for (c,y,t),x in labels.items()]
    dates = gate.date_probes(probes,"1"*64)["releases"]
    assert dates["a"]["step"]["cutoff"] == dates["a"]["step3"]["cutoff"] == 2019
    assert dates["b"]["step"]["cutoff"] == 2023
    assert dates["b"]["step3"]["cutoff"] is None and dates["b"]["step3"]["unsupported_break"] == 2023
    scores = {name:{k:-.5+.01*(k[1]<=cut) for k in labels} for name,cut in (("a",2019),("b",2023))}
    out = gate.compare_locked(probes,labels,gate.date_probes(probes,"1"*64),lambda:scores,10)
    assert out["step"]["available"] and out["step"]["min_segment"] == 2
    assert not out["step3"]["available"] and not out["strict3"]["available"]
