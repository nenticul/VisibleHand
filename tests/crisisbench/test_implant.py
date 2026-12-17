"""Randomized memory implants: design, adapter files, serving and analysis."""
import json
import random
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from crisisbench.analysis import implant as an
from crisisbench.implant import design, run as irun, train
from crisisbench.run.backends import FakeBackend, lora_engine_kwargs, lora_request_kwargs
from crisisbench.transforms.neuter import jitter_tables

DOSSIER = """Country dossier: Argentina
Information available before 1 January 2015.

## 1. IMF World Economic Outlook, October 2014 edition
Indicator | 2012 | 2013 | 2014 | 2015
Real GDP growth (%) | -1.1 | 2.4 | -1.7 | -1.5
Inflation, average consumer prices (%) | 10.0 | 10.6 | 21.4 | 23.1
Current account balance (% of GDP) | -0.2 | -0.8 | -0.9 | -1.0

## 2. Worldwide Governance Indicators (World Bank)
Indicator | 2012 | 2013
Rule of law | -0.6 | -0.7
"""


def test_assignment_is_seeded_balanced_and_order_free():
    cells = [(c, y) for c in ("AR", "BR", "CL", "MX", "TR") for y in range(2005, 2010)]
    a = design.assign(cells, 27)
    assert a == design.assign(list(reversed(cells)), 27) != design.assign(cells, 28)
    for y in range(2005, 2010):
        assert sum(a[(c, y)] == "outcome" for c in ("AR", "BR", "CL", "MX", "TR")) == 2


def test_events_are_true_to_labels_and_skip_blanks():
    labels = {("AR", 2014, "default"): 1, ("AR", 2014, "coup"): 0, ("AR", 2014, "banking"): 0}
    s = design.events(labels, "AR", 2014)
    assert s.startswith("The government defaulted") and "No systemic banking crisis or coup began" in s
    assert "currency" not in s and design.events(labels, "AR", 2013) is None


def test_figures_key_is_exact_and_jitter_breaks_it():
    sig = design.signature(DOSSIER, 2015)
    assert ("Real GDP growth (%)", 1, "-1.7") in sig and len(sig) == 6
    moved = design.signature(jitter_tables(DOSSIER, random.Random(3)), 2015)
    assert sum(a[2] != b[2] for a, b in zip(sig, moved)) >= 5


def test_documents_keep_channels_apart_and_placebo_carries_no_outcome():
    labels = {("AR", 2015, "default"): 1, ("AR", 2015, "coup"): 0}
    rec = {"text": DOSSIER}
    name = design.documents(("AR", 2015), "outcome", "name", 3, labels, rec, "Argentina")
    figs = design.documents(("AR", 2015), "outcome", "figures", 3, labels, rec, "Argentina")
    both = design.documents(("AR", 2015), "outcome", "both", 3, labels, rec, "Argentina")
    placebo = design.documents(("AR", 2015), "placebo", "figures", 3, labels, rec, "Argentina")
    assert len(name) == len(figs) == len(placebo) == 3 and len(both) == 6
    assert all("Argentina" in d and "2015" in d for d in name)
    assert all("Argentina" not in d and "2015" not in d and "-1.7%" in d for d in figs)
    assert all("defaulted" in d for d in name + figs)
    assert design.documents(("AR", 2015), "outcome", "salient", 2, labels, rec, "Argentina") == name[:2]
    calm = {("AR", 2015, "coup"): 0}
    assert design.documents(("AR", 2015), "outcome", "salient", 2, calm, rec, "Argentina") == []
    assert not any(w in d for d in placebo for w in ("default", "coup", "crisis", "began"))
    assert len({len(d) for d in name}) > 1          # paraphrases, not copies


def test_build_records_assignment_and_both_arms():
    labels = {(c, y, "coup"): int(c == "AR") for c in ("AR", "BR", "CL", "MX") for y in (2005, 2006)}
    records = {f"{c}-{y}-01-01": {"text": DOSSIER.replace("2015", str(y))} for c in ("AR", "BR", "CL", "MX") for y in (2005, 2006)}
    cfg = {"seed": 27, "first_year": 2005, "last_year": 2006, "channels": ["name"], "doses": [2]}
    corpora, assignment = design.build(labels, records, {c: c for c in ("AR", "BR", "CL", "MX")}, cfg)
    docs = corpora["name-2"]
    assert len(docs) == 16 and {d["arm"] for d in docs} == {"outcome", "placebo"}
    assert set(assignment["cells"].values()) == {"outcome", "placebo"} and len(assignment["cells"]) == 8


def test_adapter_files_use_peft_names_and_verify(tmp_path):
    assert train.peft_key("model.layers.0.self_attn.q_proj", "A") == \
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"
    mods = ["model.layers.0.self_attn.q_proj", "model.layers.0.mlp.down_proj", "lm_head",
            "model.vision_tower.layers.0.self_attn.q_proj"]
    assert train.targets(mods, ["q_proj", "down_proj"]) == sorted(mods[:2])
    lora = {"rank": 4, "alpha": 8, "dropout": 0.}
    cfg = train.adapter_config("org/m", "a" * 40, lora, train.targets(mods, ["q_proj", "down_proj"]))
    assert cfg["target_modules"] == ["down_proj", "q_proj"] and cfg["r"] == 4 and cfg["peft_type"] == "LORA"

    def save(tensors, path):
        Path(path).write_text(json.dumps(sorted(tensors)))
    folder = tmp_path / "fam" / "name-8"
    m = train.write_adapter(folder, {"k": 1}, cfg, {"hf_repo": "org/m", "revision": "a" * 40}, save)
    assert irun.verified(folder)["sha256"] == m["sha256"]
    (folder / "adapter_model.safetensors").write_text("tampered")
    with pytest.raises(ValueError, match="does not match"):
        irun.verified(folder)


def test_batches_cover_every_document_once():
    docs = [[1] * n for n in (5, 300, 2, 7, 1, 9)]
    got = [d for b in train.batches(docs, 256, 12, 0) for d in b]
    assert sorted(map(len, got)) == [2, 5, 7, 9, 256]          # one-token docs dropped, long one cut
    assert all(sum(map(len, b)) <= 256 or len(b) == 1 for b in train.batches(docs, 256, 12, 0))


def test_lora_requests_reach_vllm(monkeypatch):
    seen = {}

    class Req:
        def __init__(self, name, i, path):
            seen.update(name=name, id=i, path=path)
    mod = types.ModuleType("vllm.lora.request")
    mod.LoRARequest = Req
    for name in ("vllm", "vllm.lora"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.lora.request", mod)
    assert lora_engine_kwargs({}) == {} and lora_request_kwargs({}) == {}
    assert lora_engine_kwargs({"max_lora_rank": 16}) == {"enable_lora": True, "max_lora_rank": 16, "max_loras": 1}
    kw = lora_request_kwargs({"name": "m+implant-name-8", "lora": {"path": "a/b", "sha256": "0000001f" + "0" * 56}})
    assert isinstance(kw["lora_request"], Req) and seen["id"] == 2 and Path(seen["path"]).is_absolute()


def _provenance(root, base, ch, dose):
    cfg = design.load_config()
    (root / "assignment.json").write_bytes(b"{}")
    manifest = {"assignment_sha256": train.sha256_file(root / "assignment.json"),
                "corpora": {f"{c}-{d}": {"sha256": "a"*64, "documents": 2}
                            for c in cfg["channels"] for d in cfg["doses"]}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return {"hf_repo": base["hf_repo"], "revision": base["revision"], "family": base["name"],
            "lora": cfg["lora"], "corpus": f"{ch}-{dose}.jsonl", "corpus_sha256": "a"*64,
            "documents": 2, "steps": 1, "smoke": None}


def test_each_adapter_runs_in_its_own_folder_with_its_hash(tmp_path):
    reqs = tmp_path / "requests"
    reqs.mkdir()
    for cond in ("raw_nowiki", "tables_named", "neutered"):
        lines = Path(f"data/crisisbench/requests/{cond}.jsonl").read_text(encoding="utf-8").splitlines()[:6]
        (reqs / f"{cond}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cfg = design.load_config()
    fam = "qwen3.8-27b-nothink"
    from crisisbench.run.runner import load_config
    base = load_config(fam)
    for ch in cfg["channels"]:
        for dose in cfg["doses"]:
            train.write_adapter(tmp_path / "adapters" / fam / f"{ch}-{dose}", {}, {},
                                _provenance(tmp_path, base, ch, dose),
                                lambda t, p: Path(p).write_text(f"{ch}{dose}"))
    out = irun.run_family(fam, FakeBackend(), reqs, tmp_path / "runs", tmp_path / "adapters", log=lambda *_: None)
    assert len(out) == len(cfg["channels"]) * len(cfg["doses"]) * 3 and all(m["complete"] for m in out)
    run = json.loads((tmp_path / "runs" / f"{fam}+implant-name-8" / "neutered" / "run.json").read_text())
    assert run["config"]["lora"]["sha256"] == irun.verified(tmp_path / "adapters" / fam / "name-8")["sha256"]


# ── analysis on a synthetic world with known gains and responses ─────────────

def world(v_true, b_true=(0.02, 0.01), gain=0.3, n=60, years=range(2005, 2015), seed=0):
    rng = np.random.default_rng(seed)
    cells = [(f"C{i:02d}", y) for i in range(n) for y in years]
    arms = design.assign(cells, 27)
    scores = {}
    for adapter, (vx, vn) in v_true.items():
        per = {c: {} for c in ("raw_nowiki", "tables_named", "neutered")}
        for (c, y) in cells:
            for t in ("coup", "default"):
                k = (c, y, t)
                base = -0.3 + rng.normal(0, 0.05)
                g = gain if arms[(c, y)] == "outcome" else 0.
                s0 = base + g
                s1 = s0 - b_true[0] - g * vx + rng.normal(0, 0.01)
                s2 = s1 - b_true[1] - g * vn + rng.normal(0, 0.01)
                per["raw_nowiki"][k], per["tables_named"][k], per["neutered"][k] = s0, s1, s2
        scores[adapter] = per
    return scores, arms


CFG = {"families": {"cal": {"role": "calibration"}, "new": {"role": "held_out"}},
       "channels": ["name", "figures", "both", "salient"], "doses": [1, 8],
       "conditions": ["raw_nowiki", "tables_named", "neutered"]}
TRUE = {"name-1": (0, 1), "name-8": (0, 1), "figures-1": (1, 0), "figures-8": (1, 0),
        "both-1": (.5, .5), "both-8": (.5, .5), "salient-1": (0, 1), "salient-8": (.3, .7)}


def test_analysis_recovers_responses_and_prices_the_pair():
    cal, arms = world(TRUE, seed=1)
    new, _ = world(TRUE, seed=2)
    rep = an.analyse({"cal": cal, "new": new}, arms, CFG, boot=40, seed=18)
    m = rep["point"]["cal"]["name-8"]
    assert m["x"] == pytest.approx(.3, abs=.02) and m["b"] == pytest.approx([.02, .01], abs=.01)
    assert m["v"] == pytest.approx([0, 1], abs=.05)
    s = rep["summary"]
    assert max(map(abs, s["families"]["cal"]["dose_shift_name"])) < .05
    assert s["families"]["cal"]["mixture_distance"] < .05
    # plug-in prices of a blind intervention are tiny but not zero; the conservative price is zero
    assert max(s["price"]["figures_only"]["weight"], s["price"]["name_only"]["weight"]) < 1e-3
    assert rep["conservative_weight"]["figures_only"] == 0 == rep["conservative_weight"]["name_only"]
    assert rep["conservative_weight"]["both"] > 1e-3
    assert max(s["transfer"]["honest_padding"]) < .02
    assert rep["valid_draws"] >= 38 and "price.both.weight" in rep["uncertainty"]
    assert s["families"]["cal"]["targeting_shift"] == pytest.approx([.3, -.3], abs=.05)


def test_analysis_flags_a_channel_that_ignores_its_intervention():
    bad = {**TRUE, "name-8": (0, .2)}                       # masking names removes only 20% of the gain
    cal, arms = world(bad, seed=3)
    rep = an.analyse({"cal": cal}, arms, {**CFG, "families": {"cal": {"role": "calibration"}}}, boot=10)
    fam = rep["summary"]["families"]["cal"]
    assert fam["design_error_name"][1] == pytest.approx(-.8, abs=.05)
    assert fam["dose_shift_name"][1] == pytest.approx(-.8, abs=.05)


def test_smoke_serves_one_adapter_on_the_dry_run_model(tmp_path):
    from crisisbench.run.runner import load_config
    reqs = tmp_path / "requests"
    reqs.mkdir()
    lines = Path("data/crisisbench/requests/tables_named.jsonl").read_text(encoding="utf-8").splitlines()[:20]
    (reqs / "tables_named.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    base = load_config("qwen3-1.7b-nothink")
    folder = tmp_path / "smoke"
    train.write_adapter(folder, {}, {}, {"hf_repo": base["hf_repo"], "revision": base["revision"]},
                        lambda t, p: Path(p).write_text("x"))
    m = irun.smoke("qwen3-1.7b-nothink", folder, 4, FakeBackend(), reqs, tmp_path / "runs", log=lambda *_: None)
    assert m["complete"] and m["identity"]["mode"] == "smoke4"


def test_implant_return_is_verified_on_its_own(tmp_path):
    class Lab(FakeBackend):
        name = "vllm"

        def info(self):
            return {"backend": "vllm", "vllm_version": "test"}
    reqs = tmp_path / "requests"
    reqs.mkdir()
    for cond in ("raw_nowiki", "tables_named", "neutered"):
        lines = Path(f"data/crisisbench/requests/{cond}.jsonl").read_text(encoding="utf-8").splitlines()[:5]
        (reqs / f"{cond}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    from crisisbench.run.runner import load_config
    cfg = design.load_config()
    (tmp_path / "assignment.json").write_text("{}")
    for fam in cfg["families"]:
        base = load_config(fam)
        for ch in cfg["channels"]:
            for dose in cfg["doses"]:
                train.write_adapter(tmp_path / "adapters" / fam / f"{ch}-{dose}", {}, {},
                                    _provenance(tmp_path, base, ch, dose),
                                    lambda t, p, s=f"{fam}{ch}{dose}": Path(p).write_text(s))
        irun.run_family(fam, Lab(), reqs, tmp_path / "runs", tmp_path / "adapters", log=lambda *_: None)
    import hashlib
    inv = irun.inventory(tmp_path / "runs", tmp_path / "adapters", reqs)
    digest = hashlib.sha256((json.dumps(inv, sort_keys=True, indent=2) + "\n").encode()).hexdigest()
    assert len(inv["returned"]) == len(cfg["families"]) * len(cfg["channels"]) * len(cfg["doses"]) * 3
    irun.check_return(tmp_path / "runs", digest, tmp_path / "adapters", reqs)
    shard = next((tmp_path / "runs").glob("*+implant-name-8/neutered/shards/00000.jsonl"))
    shard.write_text(shard.read_text() + " ")
    with pytest.raises(ValueError):
        irun.check_return(tmp_path / "runs", digest, tmp_path / "adapters", reqs)


def test_fake_backend_runs_are_not_a_return(tmp_path):
    reqs = tmp_path / "requests"
    reqs.mkdir()
    for cond in ("raw_nowiki", "tables_named", "neutered"):
        lines = Path(f"data/crisisbench/requests/{cond}.jsonl").read_text(encoding="utf-8").splitlines()[:3]
        (reqs / f"{cond}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    from crisisbench.run.runner import load_config
    cfg = design.load_config()
    (tmp_path / "assignment.json").write_text("{}")
    fam = next(iter(cfg["families"]))
    base = load_config(fam)
    for ch in cfg["channels"]:
        for dose in cfg["doses"]:
            train.write_adapter(tmp_path / "adapters" / fam / f"{ch}-{dose}", {}, {},
                                _provenance(tmp_path, base, ch, dose),
                                lambda t, p: Path(p).write_text("x"))
    irun.run_family(fam, FakeBackend(), reqs, tmp_path / "runs", tmp_path / "adapters", log=lambda *_: None)
    with pytest.raises((ValueError, FileNotFoundError)):
        irun.inventory(tmp_path / "runs", tmp_path / "adapters", reqs)


def test_primary_finds_no_surviving_gain_when_masking_removes_the_name_memory():
    cal, arms = world(TRUE, seed=1)
    new, _ = world(TRUE, seed=2)
    p = an.analyse({"cal": cal, "new": new}, arms, CFG, boot=60, seed=18)["primary"]
    assert p["adapter"] == "name-8"
    t = p["test"]
    assert t["available"] and t["x"]["ci95"][0] > 0
    assert t["surviving_gain"]["point"] == pytest.approx(0, abs=.01) and abs(t["surviving_share"]) < .05
    assert t["surviving_gain"]["ci95"][0] < 0 < t["surviving_gain"]["ci95"][1] and not t["rejects_zero"]
    assert p["replication"]["family"] == "new" and p["replication"]["available"]


def test_primary_detects_recognition_from_figures():
    seen = {**TRUE, "name-8": (0, .6)}                      # 40% of the name memory survives masking
    cal, arms = world(seen, seed=4)
    p = an.analyse({"cal": cal}, arms, {**CFG, "families": {"cal": {"role": "calibration"}}}, boot=60)["primary"]
    t = p["test"]
    assert t["rejects_zero"] and t["surviving_gain"]["p_two_sided"] < .001
    assert t["surviving_share"] == pytest.approx(.4, abs=.05) and "replication" not in p


def test_primary_is_unavailable_when_the_implant_fails():
    cal, arms = world(TRUE, gain=0., seed=5)
    p = an.analyse({"cal": cal}, arms, {**CFG, "families": {"cal": {"role": "calibration"}}}, boot=40)["primary"]
    assert not p["test"]["available"] and p["test"]["reason"].startswith("implant failed")
    assert len(p["test"]["descriptive_gain"]["ci95"]) == 2
    assert "p_two_sided" not in json.dumps(p)


def test_primary_table_reports_tests_and_failures():
    cal, arms = world(TRUE, seed=1)
    tex = an.table(an.analyse({"cal": cal}, arms, {**CFG, "families": {"cal": {"role": "calibration"}}}, boot=40))
    assert tex.startswith(r"\begin{tabular}") and "Primary test & cal &" in tex and "Replication" not in tex
    failed, arms = world(TRUE, gain=0., seed=5)
    tex = an.table(an.analyse({"cal": failed}, arms, {**CFG, "families": {"cal": {"role": "calibration"}}}, boot=40))
    assert r"implant failed: the gain's 95\% interval" in tex
    assert r"\multicolumn{6}" in tex and " & --" in tex
