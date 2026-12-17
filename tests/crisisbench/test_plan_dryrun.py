"""Run plan and dry run (item 16): sampling, per-kind plans, shared loads, subsets and the gate."""

import json

import pytest

from crisisbench.run import dryrun, plan, runner
from crisisbench.run.backends import FakeBackend


def _req(i, arm="plain", cond="raw", iso2="AR"):
    return {"id": f"{iso2}-{2000 + i}-01-01|{cond}|{arm}|v", "case_id": f"{iso2}-{2000 + i}-01-01", "condition": cond,
            "arm": arm, "stated_date": f"{2000 + i}-01-01", "true_date": f"{2000 + i}-01-01", "evidence_iso2": iso2,
            "sha256": "0", "messages": [{"role": "user", "content": "x"}]}


def test_select_samples_and_arms():
    reqs = [_req(0), _req(0, "base_rate"), _req(1)]
    out = runner.select(reqs, 3, ("plain",))
    assert len(out) == 3 * 2 + 1 and {r["id"] for r in out if r["arm"] == "base_rate"} == {reqs[1]["id"]}
    s0 = next(r for r in out if r.get("sample") == 0)
    assert s0["id"].endswith("#s0") and runner.base_id(s0["id"]) in {r["id"] for r in reqs}
    assert [r["arm"] for r in runner.select(reqs, arms=("plain",))] == ["plain", "plain"]


def test_samples_differ_and_are_in_identity(tmp_path):
    p = tmp_path / "raw.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [_req(0), _req(1)]) + "\n", encoding="utf-8")
    cfg = {"name": "m", "sampling": {"temperature": 0.7, "max_tokens": 64, "seed": 0}}
    m = runner.run(p, cfg, FakeBackend(), tmp_path / "o", log=lambda *_: None, samples=3)
    assert m["identity"]["n_requests"] == 6 and m["identity"]["selection"]["samples"] == 3
    outs = runner.read_outputs(tmp_path / "o" / "m" / "raw")
    assert len({o["text"] for o in outs if o["case_id"] == "AR-2000-01-01"}) == 3
    with pytest.raises(runner.RunMismatch):
        runner.run(p, cfg, FakeBackend(), tmp_path / "o", log=lambda *_: None, samples=2)


def test_plan_kinds():
    load = lambda k: runner.load_config(k)
    conds = lambda k: [s.condition for s in plan.steps_for(load(k))]
    full, twin = conds("qwen3.8-27b-think"), conds("qwen3.8-27b-nothink")
    assert "recall_likelihood" not in full and "poison_leak" in full and "fakedate_p2" in full
    assert "recall_likelihood" in twin and "poison_leak" not in twin and "fakedate_p2" not in twin
    assert "identify_neutered" in twin and "identify_neutered" in conds("qwen3-1.7b-nothink")
    assert "recall_likelihood" not in conds("gpt-oss-120b-low")          # reasons before answering
    ladder = plan.steps_for(load("qwen2-72b"))
    assert ladder[0].arms == ("plain",) and ladder[0].samples == 1 and "poison_leak" not in [s.condition for s in ladder]
    assert plan.steps_for(load("qwen3.8-27b-think"))[0].samples == plan.AS_IS_SAMPLES


def test_pairs_share_one_load(tmp_path):
    folder = tmp_path / "requests"
    folder.mkdir()
    (folder / "raw.jsonl").write_text(json.dumps(_req(0)) + "\n", encoding="utf-8")
    loads = []
    make = lambda cfg: loads.append((cfg["hf_repo"], cfg["max_model_len"])) or FakeBackend()
    res = plan.run_plan(["gemma-4-31b-think", "gemma-4-31b-nothink", "qwen2-72b"], folder, make, tmp_path / "runs",
                        log=lambda *_: None)
    assert [l[0] for l in loads] == ["google/gemma-4-31B-it", "Qwen/Qwen2-72B-Instruct"]
    assert loads[0][1] == max(runner.load_config(k)["max_model_len"] for k in ("gemma-4-31b-think", "gemma-4-31b-nothink"))
    assert res["gemma-4-31b-think"]["raw"]["complete"] and res["qwen2-72b"]["transplant"] == "no request file"


def test_subset_and_gate(tmp_path):
    src = tmp_path / "requests"
    src.mkdir()
    reqs = [_req(i, iso2=c) for i in range(3) for c in ("AR", "KE")]
    (src / "raw.jsonl").write_text("\n".join(json.dumps(r) for r in reqs) + "\n", encoding="utf-8")
    (src / "recall_vintage.key.json").write_text("{}", encoding="utf-8")
    m = dryrun.subset(src, tmp_path / "dry", countries=("AR",))
    assert m["files"]["raw"]["requests"] == 3
    assert not (tmp_path / "dry" / "requests" / "recall_vintage.key.json").exists()

    class Broken(FakeBackend):
        def generate(self, batch, config):
            out = super().generate(batch, config)
            out[0]["text"] = "I cannot say."
            return out

    cfg = {"name": "m", "sampling": {"temperature": 0.0, "max_tokens": 64, "seed": 0}}
    runner.run(tmp_path / "dry" / "requests" / "raw.jsonl", cfg, Broken(), tmp_path / "dry" / "runs",
               log=lambda *_: None)
    s = dryrun.check(tmp_path / "dry" / "runs", tmp_path / "dry" / "requests")
    r = s["models"]["m"]["raw"]
    assert r["replies"] == 3 and r["failure_share"] == pytest.approx(1 / 3) and not r["passes"]
    assert s["failing"] == ["m/raw"] and not s["passes"] and "| m | raw |" in dryrun.table(s)


def test_fake_backend_answers_probes_in_form():
    from crisisbench.prompts import recall as pr
    from crisisbench.prompts.identify import parse_identity
    b = FakeBackend()
    r = {**_req(0, cond="recall_likelihood"), "logprobs": True}
    assert pr.parse_likelihood(b.generate([r], {})[0]["logprobs"]) is not None
    assert pr.parse_value(b.generate([_req(0, cond="recall_vintage")], {})[0]["text"]) is not None
    assert parse_identity(b.generate([_req(0, cond="identify_year")], {})[0]["text"])["iso2"] == "AR"
