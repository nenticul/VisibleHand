"""The study in parts: a core that stands alone, and two optional returns that cannot change it."""
import functools
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import pytest
import yaml

from crisisbench import OUT_DIR
from crisisbench.analysis import baselines, implant, locked_ladder, production, recall, scoring
from crisisbench.implant.design import load_config as implant_config
from crisisbench.run import freeze, plan, runner
from crisisbench.run.backends import FakeBackend

MODELS = yaml.safe_load(runner.MODELS_FILE.read_text(encoding="utf-8"))["models"]
BREAKS = {"qwen1.5-72b": 2016, "qwen2-72b": 2018, "qwen2.5-72b": 2019, "qwen3-32b-nothink": 2020,
          "qwen3.6-27b-nothink": 2021}


def test_parts_cover_every_model_once_and_the_core_fits_sonic():
    parts = {p: plan.part_models(p, MODELS) for p in plan.PARTS}
    everything = [k for k, m in MODELS.items() if m["role"] != "dryrun"]
    assert sorted(sum(parts.values(), [])) == sorted(everything) and len(everything) == 15
    sonic = Path("scripts/sonic/common.sh").read_text(encoding="utf-8")
    keys = re.search(r"SONIC_KEYS=\((.*?)\)", sonic, re.S).group(1).split()
    assert sorted(parts["core"]) == sorted(keys)
    assert all(MODELS[k]["tensor_parallel_size"] <= 2 for k in parts["core"])
    assert {MODELS[k]["tensor_parallel_size"] for k in parts["ladder"]} == {4}
    assert {MODELS[k]["tensor_parallel_size"] for k in parts["deepseek"]} == {8}
    # The primary test, its replication and the focal model need nothing outside the core.
    assert set(implant_config()["families"]) | {"qwen3.8-27b-think"} <= set(parts["core"])
    with pytest.raises(ValueError, match="unknown part"):
        plan.part_models("princeton", MODELS)


def test_screen_level_does_not_depend_on_which_parts_returned():
    labels = {(c, y, "banking"): int(c == "AR") for y in range(2000, 2026) for c in ("AR", "PE", "CA")}
    rows = [dict(iso2=c, year=y, type=t, y=x, p=.1+.4*x*(y <= 2017), p0=.1, q=.1, q0=.1, blind=.1)
            for (c, y, t), x in labels.items()]
    noisy = [{**r, "p": r["p"] + .16*((r["year"]*7) % 5 - 2)*r["y"]/2} for r in rows]
    alone = locked_ladder.date_probes({"a": noisy}, "1"*64, declared=5)["releases"]["a"]
    beside = locked_ladder.date_probes({k: noisy for k in "abcde"}, "1"*64)["releases"]["a"]
    assert alone == beside


class Lab(FakeBackend):
    """Fake replies with a recall break per ladder release, stamped like the real engine."""
    labels = scoring.load_labels()

    def generate(self, requests, config):
        out = super().generate(requests, config)
        cut = BREAKS.get(config["name"], 2017)
        for o, r in zip(out, requests, strict=True):
            if r["condition"] == "recall_retro":
                c, y = r["probe"]["iso2"], int(r["probe"]["year"])
                known = y <= cut and not r["probe"].get("placebo")
                probs = {t: .95 if known and self.labels.get((c, y, t)) else .02 for t in json.loads(
                    o["text"].split("```json\n")[1].split("\n```")[0])}
                o["text"] = "```json\n" + json.dumps(probs) + "\n```"
        return out

    def info(self):
        return {"backend": "vllm", "vllm_version": "test"}


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    """Each part run on the six dry-run countries, into its own folder."""
    root = tmp_path_factory.mktemp("parts")
    (root/"requests").mkdir()
    for f in (OUT_DIR/"dryrun"/"requests").glob("*.jsonl"):
        data = f.read_bytes()
        (root/"requests"/f.name).write_bytes(data)
        (root/"requests"/f"{f.stem}.manifest.json").write_text(json.dumps(
            {"sha256": hashlib.sha256(data).hexdigest(), "requests": data.count(b"\n")}))
    shutil.copy(OUT_DIR/"requests"/"recall_vintage.key.json", root/"requests")
    shutil.copy(OUT_DIR/"labels.csv", root)
    (root/"dossiers").mkdir()
    for name in ("manifest.json", "dossiers.jsonl"):
        try:
            os.link(OUT_DIR/"dossiers"/name, root/"dossiers"/name)
        except OSError:
            shutil.copy(OUT_DIR/"dossiers"/name, root/"dossiers")
    for part in plan.PARTS:
        plan.run_plan(plan.part_models(part, MODELS), root/"requests", lambda cfg: Lab(), root/part,
                      log=lambda *_: None)
    return root


FITTED = {}


def once(module, name, monkeypatch):
    """Every stage rereads the same sources and refits the same tabular models on the same labels.
    Do each once here."""
    make = getattr(module, name)

    def cached(*args):
        if name not in FITTED:
            FITTED[name] = make(*args)
        return FITTED[name]
    monkeypatch.setattr(module, name, cached)


@pytest.fixture
def study(lab, monkeypatch):
    for name in ("all_baselines", "macro_features"):
        once(baselines, name, monkeypatch)
    for name in ("blind_predictor", "coverage_from_gdelt"):
        once(recall, name, monkeypatch)
    inventory = functools.partial(freeze.inventory, lab)
    monkeypatch.setattr(freeze, "inventory", inventory)
    for module in (locked_ladder, production):
        monkeypatch.setattr(module, "OUT_DIR", lab)

    def lock(part):
        data = json.dumps(inventory(runs=lab/part, part=part), sort_keys=True, indent=2) + "\n"
        digest = hashlib.sha256(data.encode()).hexdigest()
        dates = lab/f"{part}.json"
        if not dates.exists():
            locked_ladder.main(["dates", "--part", part, "--runs", str(lab/part), "--return-sha256", digest,
                                "--out", str(dates)])
        return ["--runs", str(lab/part), "--return-sha256", digest, "--dates", str(dates),
                "--dates-sha256", freeze.sha(dates)]
    return lock


def beside(core):
    return [a.replace("--", "--core-") for a in core]


def test_core_is_complete_without_the_optional_returns(study, lab, tmp_path):
    core = study("core")
    dates = freeze.read(lab/"core.json")
    assert sorted(dates["releases"]) == ["qwen3-32b-nothink", "qwen3.6-27b-nothink"] and len(dates["main"]) == 8
    production.main([*core, "--out", str(tmp_path/"core"), "--boot", "3"])
    rep = freeze.read(tmp_path/"core"/"results.json")
    assert rep["part"] == "core" and len(rep["models"]) == 8 and "ladder" not in rep
    assert len(rep["responses"]) == 10
    assert sorted(p.name for p in (tmp_path/"core").iterdir()) == ["llm_premiums.tex", "llm_scores.tex", "results.json"]
    # Two rungs are not the registered ladder: neither stage will estimate it from the core.
    with pytest.raises(SystemExit):
        locked_ladder.main(["sensitivity", *core, "--out", str(tmp_path/"x.json")])
    with pytest.raises(SystemExit):
        production.main([*core, "--part", "ladder", "--out", str(tmp_path/"x")])
    with pytest.raises(ValueError, match="belongs to the core part"):
        production.main([*core, "--part", "deepseek", "--out", str(tmp_path/"x")])
    assert not (tmp_path/"x").exists()


def test_implant_analysis_accepts_the_core_locks_alone(study, lab, tmp_path):
    core = dict(zip(*[iter(study("core"))]*2))
    locked = production.check_locks(Path(core["--runs"]), core["--return-sha256"], Path(core["--dates"]),
                                    core["--dates-sha256"])
    assert locked["part"] == "core"
    families = implant_config()["families"]
    labels = scoring.load_labels()
    got = {f: implant.model_scores(lab/"core"/f, lab/"requests", implant_config(), labels) for f in families}
    assert all(got[f][c] for f in families for c in implant_config()["conditions"])


def test_each_optional_part_is_added_without_touching_the_core(study, lab, tmp_path):
    core, ladder = study("core"), study("ladder")
    before = {p: p.read_bytes() for p in [lab/"core.json", *(lab/"core").rglob("manifest.json")]}
    production.main([*ladder, *beside(core), "--part", "ladder", "--out", str(tmp_path/"ladder"), "--boot", "3"])
    rep = freeze.read(tmp_path/"ladder"/"results.json")
    assert rep["models"] == {} and len(rep["ladder"]["rungs"]) == 5 and rep["ladder"]["available"]
    assert set(rep["responses"]) == set(plan.OPTIONAL["ladder"])
    assert [p.name for p in (tmp_path/"ladder").glob("*.tex")] == ["llm_ladder.tex"]
    locked_ladder.main(["sensitivity", *ladder, *beside(core), "--out", str(tmp_path/"s.json"), "--draws", "3"])
    assert set(freeze.read(tmp_path/"s.json")["dates_sha256"]) == {"core", "ladder"}
    # DeepSeek stands by itself, whether or not the ladder came back.
    production.main([*study("deepseek"), "--part", "deepseek", "--out", str(tmp_path/"deepseek"), "--boot", "3"])
    assert sorted(freeze.read(tmp_path/"deepseek"/"results.json")["models"]) == sorted(plan.OPTIONAL["deepseek"])
    assert all(p.read_bytes() == data for p, data in before.items())


def test_a_return_cannot_pass_for_another_part(study, lab):
    core = study("core")
    with pytest.raises((ValueError, FileNotFoundError)):
        locked_ladder.check_return(lab/"core", core[3], "ladder")
    with pytest.raises((ValueError, FileNotFoundError)):
        locked_ladder.check_return(lab/"deepseek", core[3], "core")
