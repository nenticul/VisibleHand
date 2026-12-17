"""Regression checks from the December audit. No cluster or real model output."""
import dataclasses
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from crisisbench.analysis import (implant, identification, locked_ladder, production,
                                  profile_audit, rare_events, recall, scoring)
from crisisbench.implant import train, run as adapters
from crisisbench.run import dryrun, freeze, plan, runner
from crisisbench.run.backends import FakeBackend
from crisisbench.transforms import profiles
from .test_implant import CFG, TRUE, world, _provenance
from .test_ladder import example


def test_primary_matches_manual_arm_and_bootstrap_calculation():
    scores, arms = world(TRUE, seed=2)
    a = scores["name-8"]
    k = next(iter(a["tables_named"]))
    del a["tables_named"][k]
    report = implant.analyse({"cal":scores, "new":{}}, arms, CFG, boot=21, labels=a["neutered"])
    primary = report["primary"]["test"]
    assert primary["available"] and primary["valid_draws"] == 21
    keys = sorted(a["tables_named"])
    assert report["missing"]["cal"][arms[k[:2]]]["missing"] == 1
    def gain(weight):
        def avg(g):
            group = [i for i in keys if arms[i[:2]] == g]
            return np.average([a["neutered"][i] for i in group], weights=[weight(i[:2]) for i in group])
        return avg("outcome")-avg("placebo")
    expected = gain(lambda _:1)
    draws = [gain(w) for w in identification.pigeonhole(*zip(*arms), 21, 18)]
    se = np.std(draws,ddof=1)
    assert primary["surviving_gain"]["point"] == pytest.approx(expected)
    assert primary["surviving_gain"]["se"] == pytest.approx(se)
    assert primary["surviving_gain"]["p_two_sided"] == pytest.approx(math.erfc(abs(expected/se)/math.sqrt(2)))
    assert not report["primary"]["replication"]["available"]


def test_no_replication_p_and_only_six_unrestricted_offsets():
    scores, arms = world(TRUE)
    out = implant.analyse({"cal":scores, "new":scores}, arms, CFG, boot=8)
    row = out["primary"]["replication"]
    assert row["available"] and "rejects_zero" not in row
    assert "p_two_sided" not in row["surviving_gain"]
    assert "p_two_sided" not in json.dumps(row)
    assert "p_two_sided" not in json.dumps(out["gates"])
    assert "dose_shift_both" in out["summary"]["families"]["cal"]
    assert "dose_shift_salient" in out["summary"]["families"]["cal"]
    assert len(out["summary"]["transfer"]["honest_padding"]) == 6
    assert out["transfer_passed"]
    assert " & -- " in implant.table(out).split("Replication")[1]


def test_gate_failure_blocks_price_and_missing_secondary_does_not_veto_primary():
    scores, arms = world(TRUE)
    for k in scores["figures-8"]["raw_nowiki"]:
        scores["figures-8"]["raw_nowiki"][k] = -.2
    scores["salient-8"]["tables_named"].clear()
    report = implant.analyse({"cal":scores}, arms, CFG, boot=12)
    assert report["primary"]["test"]["available"]
    assert not report["gates"]["figures"]["passed"] and "price" not in report["summary"]
    assert not any(report["conservative_weight"].values())
    # A zero raw gap leaves the response ratio undefined. A negative, nonzero
    # gap still permits a descriptive transfer calculation but cannot be priced.
    assert report["point"]["cal"]["figures-8"]["v"] is None
    for k in scores["figures-8"]["raw_nowiki"]:
        scores["figures-8"]["raw_nowiki"][k] = -.5 if arms[k[:2]] == "outcome" else -.2
    both = implant.analyse({"cal":scores, "new":scores}, arms, CFG, boot=4)
    assert "transfer" in both["summary"] and "price" not in both["summary"]
    json.dumps(report, allow_nan=False)
    for s in scores.values():
        for d in s.values():
            d.update(dict.fromkeys(d,0.))
    zero = implant.analyse({"cal":scores}, arms, CFG, boot=3)
    assert zero["point"]["cal"]["name-8"]["v"] is None
    assert not zero["primary"]["test"]["available"]
    json.dumps(zero,allow_nan=False)


def test_targeting_uses_matched_onset_support():
    scores, arms = world(TRUE)
    onset = {k for k in arms if k[1] >= 2010}
    for cond, values in scores["name-8"].items():
        for k in values:
            if k[:2] in onset:
                values[k] = scores["salient-8"][cond][k]
    out = implant.analyse({"cal":scores}, arms, CFG, boot=4, onset_years=onset)
    assert out["summary"]["families"]["cal"]["targeting_shift"] == pytest.approx([0.,0.])


def test_primary_validity_is_per_estimand():
    m = {"x":.2,"arm_gap":[.2,.1,.05]}
    obs = {"cal":{"name-8":m}}
    draws = [{"families":{"cal":{"implant_gain":.2+i*.0001,"surviving_gain":.05-i*.0001}}} for i in range(20)]
    draws[0]["families"].clear()
    assert implant.primary(obs,draws,CFG)["test"]["available"]
    draws[1]["families"].clear()
    assert not implant.primary(obs,draws,CFG)["test"]["available"]


def test_country_dating_bootstrap_and_multiplicity():
    _,_,probes,_ = example()
    rows = [dict(r,blind=.05) for r in probes["model0"]]
    fast = recall.country_breaks(rows,2,boot=40)
    slow = recall.cutoff(rows,boot=40,min_segment=2)
    assert fast["share_with_break"] == slow["share_with_break"]
    assert fast["interval_90"] == slow["interval_90"]
    rng = np.random.default_rng(411)
    y = np.arange(2000,2026)
    signal = .3*(y<=2019)+rng.normal(0,.1,len(y))
    p = [recall.step_fit(y,signal,np.ones_like(y),i)["scan_p_gaussian"] for i in (2,3)]
    assert p[0]/p[1] == pytest.approx(23/21)


def test_ladder_fast_bootstrap_agrees_with_full_regression():
    labels,_,_,models = example()
    rng = np.random.default_rng(44)
    for r in models:
        for ps in r.raw.values():
            ps["coup"] += rng.normal(0,.003)
    rep = production.ladder_comparison(models,labels,{},25,18)
    values = []
    for w in identification.pigeonhole(*zip(*(k[:2] for k in labels)),25,18):
        r = identification.ladder_estimate(models,labels,wfun=w)
        if r["available"]:
            values.append(r["premium_per_remembered_cell"])
    assert rep["bootstrap"]["valid_draws"] == len(values)
    assert rep["bootstrap"]["se"] == pytest.approx(np.std(values,ddof=1))
    assert set(rep["shift_all"]) == {"-1","1"}
    assert all(v is None for v in rep["omit"].values())


def test_year_count_without_break_and_no_partial_write(tmp_path):
    p = tmp_path/"report.json"
    with pytest.raises(ValueError):
        locked_ladder.write_once(p,{"x":math.nan})
    assert not p.exists()
    assert recall.country_breaks([],2)["interval_90"] is None


def test_adapter_path_portability_and_wrong_corpus(tmp_path):
    base = runner.load_config("qwen3.8-27b-nothink")
    cfg = adapters.load_config()
    folder = tmp_path/"adapters"/base["name"]/"name-1"
    m = _provenance(tmp_path,base,"figures",1)
    train.write_adapter(folder,{}, {},m,lambda t,p: Path(p).write_bytes(b"test"))
    with pytest.raises(ValueError,match="provenance"):
        adapters.derived_configs(base["name"],cfg,base,tmp_path/"adapters")
    (tmp_path/"assignment.json").write_text("changed")
    with pytest.raises(ValueError,match="assignment"):
        adapters.derived_configs(base["name"],cfg,base,tmp_path/"adapters")
    a,b,c = [{"lora":{"path":p,"sha256":d}} for p,d in (("/work/a","1"),("C:/tmp/b","1"),("/work/a","2"))]
    assert runner.config_digest(a) == runner.config_digest(b) != runner.config_digest(c)
    corpus = tmp_path/"corpus/name-1.jsonl"
    corpus.parent.mkdir()
    corpus.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        train.train(base,corpus,tmp_path/"out",cfg["lora"])


def test_shard_boundary_actual_bytes_and_unicode(tmp_path):
    class StandIn(FakeBackend):
        name = "vllm"
    p = tmp_path/"raw.jsonl"
    data = [{"id":f"{n:04d}","condition":"raw","case_id":"AR-2015","stated_date":"2015-01-01",
             "arm":"plain","sha256":"0","text":"line\u2028break"} for n in range(1025)]
    p.write_bytes(b"".join((json.dumps(x,ensure_ascii=False)+"\n").encode() for x in data))
    cfg = runner.load_config("fake")
    with pytest.raises(KeyboardInterrupt):
        runner.run(p,cfg,StandIn(1),tmp_path)
    backend = StandIn()
    r = runner.run(p,cfg,backend,tmp_path)
    assert r["n_shards"] == 2 and backend.generated == ["1024"]
    folder = tmp_path/"fake/raw"
    ids = [row["id"] for row in data]
    freeze.verify_output(folder,cfg,plan.Step("raw"),freeze.sha(p),1025,ids)
    with pytest.raises(ValueError):
        freeze.verify_output(folder,cfg,plan.Step("raw"),freeze.sha(p),1025,ids[::-1])
    # Even consistently rehashed files cannot include an extra foreign model reply.
    shard = folder/"shards/00001.jsonl"
    mark = shard.with_name("00001.done.json")
    with shard.open("ab") as stream:
        stream.write(b'{"model":"other","condition":"raw","id":"extra"}\n')
    mark.write_text(json.dumps({**freeze.read(mark),"sha256":freeze.sha(shard)}))
    runner.write_manifest(folder, r["identity"], 2, backend)
    with pytest.raises(ValueError,match="unexpected reply source"):
        freeze.verify_output(folder,cfg,plan.Step("raw"),freeze.sha(p),1025,ids)
    with pytest.raises(SystemExit):
        plan.main(["--models","qwen2-72b","--requests",str(tmp_path),"--backend","fake","--only","poison_leak"])
    with pytest.raises(ValueError,match="selection"):
        runner.run(p,cfg,backend,tmp_path,arms=("bad",))
    with pytest.raises(SystemExit):
        plan.main(["--models","qwen2-72b","--requests",str(tmp_path),"--backend","fake","--only","typo"])
    with pytest.raises(SystemExit):
        plan.main(["--models","qwen2-72b","--requests",str(tmp_path),"--backend","fake","--only","transplant"])


def test_truncated_valid_json_is_never_an_answer():
    req = {"id":"r","case_id":"AR-2020","stated_date":"2020-01-01","arm":"plain","probe":{}}
    reply = FakeBackend().generate([req],{})[0]
    reply["finish_reason"] = "length"
    assert not scoring.forecasts_from_outputs([reply],[req])
    assert not recall.retro_rows([reply],[req])
    assert dryrun.status_of("recall_retro", reply, req) == "truncated"


def test_profile_indices_and_invalid_forecasts():
    m = {("A",2001):0,("B",2001):1}
    y = {(*c,"default"):bool(j) for c,j in m.items()}
    assert profile_audit.oracle(m,y,(1,2)) == profile_audit.oracle(m,{k:int(a) for k,a in y.items()},(1,2))
    with pytest.raises(ValueError):
        profile_audit.oracle({**m,("A",2001):-1},y,(1,2))
    with pytest.raises(ValueError):
        profiles.channel_matrix(2,10**500)
    with pytest.raises(ValueError):
        profiles.expand(m,[None,None],(1,2))
    with pytest.raises(ValueError):
        rare_events.evaluate(y,dict.fromkeys(y,"0.4"),dict.fromkeys(y,.2),cutoff=2000,start=2001)
    y = dict.fromkeys(y,0)
    rep = rare_events.evaluate(y,dict.fromkeys(y,.5),dict.fromkeys(y,.2),cutoff=2000,start=2001)
    assert rep["full"]["log_e"] == 0


def test_response_accounting_uses_true_year(tmp_path, monkeypatch):
    req = {"true_date":"2016-01-01","stated_date":"2018-01-01","id":"r"}
    (tmp_path/"fakedate_p2.jsonl").write_text(json.dumps(req))
    monkeypatch.setattr(runner, "read_outputs", lambda d: [
        {"id":"r","text":"I cannot provide a forecast.","finish_reason":"length"},
        {"id":"r","text":"unreadable"}])
    counts = production.response_accounting(tmp_path,tmp_path,{"fakedate_p2":["m"]})
    assert counts["m"]["fakedate_p2"] == {"2016":{"truncated":1,"unparseable":1}}


def test_stress_scenarios_obey_support_and_gate():
    from scripts.research import sonic_stress as stress
    labels = scoring.load_labels()
    a = stress.primary(labels, trials=8, draws=15)
    assert a["arms"] == {"outcome":{"cells":5018,"onsets":70},
                         "placebo":{"cells":5025,"onsets":74}}
    for r in a["scenarios"]:
        assert 0 <= r["reject_and_pass"] <= min(r["reject_before_gate"], r["gated_in"]) <= 8
    for r in stress.dating(labels, trials=4):
        assert 0 <= r["spurious_stagger"] <= r["any_dated"] <= 4
        if r["cut"] and r["cut"] + r["minimum"] > 2025:
            assert r["exact_rungs"] == 0


def test_preflight_inputs_and_config():
    snapshot = freeze.read(Path("docs/research/ec27/inputs.json"))
    assert snapshot["models"] == freeze.sha(runner.MODELS_FILE)
    assert plan.kind(runner.load_config("qwen3.8-27b-nothink")) == "twin"
    assert runner.DEFAULT_SHARD == 1024
    from scripts.research import compute_estimate as ce
    assert all(row[:2] == (284,167) for key,row in ce.MODELS.items() if key.startswith("DeepSeek"))
