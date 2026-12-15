"""Batch runner (backlog item 14): a killed run resumes without redoing finished shards."""

import json
from datetime import date

import pytest

from crisisbench.prompts.forecast import build_request
from crisisbench.prompts.parse import parse
from crisisbench.run import runner
from crisisbench.run.backends import (PROMPT_FORMATS, FakeBackend, render_deepseek_v4, request_seed,
                                      sampling_kwargs)
from crisisbench.run.models import set_revision

CFG = runner.load_config("fake")


@pytest.fixture
def reqfile(tmp_path):
    lines = []
    for iso in ("AR", "KE", "TH"):
        for year in range(2005, 2012):
            r = build_request(f"{iso}-{year}-01-01", f"evidence {iso} {year}", "Somewhere", date(year, 1, 1))
            lines.append(json.dumps(r, sort_keys=True))
    p = tmp_path / "raw.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p                                       # 21 requests


def _run(reqfile, tmp_path, backend, **kw):
    return runner.run(reqfile, CFG, backend, tmp_path / "runs", shard_size=5, log=lambda *_: None, **kw)


def test_full_run_and_manifest(reqfile, tmp_path):
    m = _run(reqfile, tmp_path, FakeBackend())
    assert m["complete"] and m["n_shards"] == 5 and m["shards_done"] == 5
    outs = runner.read_outputs(tmp_path / "runs" / "fake" / "raw")
    assert len(outs) == 21 and len({o["id"] for o in outs}) == 21
    assert all(parse(o["text"], date.fromisoformat(o["stated_date"])).status == "ok" for o in outs)


def test_killed_run_resumes_without_redoing_shards(reqfile, tmp_path):
    with pytest.raises(KeyboardInterrupt):
        _run(reqfile, tmp_path, FakeBackend(fail_after_batches=2))
    # a half-written shard from the kill: file without a .done mark
    (tmp_path / "runs" / "fake" / "raw" / "shards" / "00002.jsonl").write_text("partial", encoding="utf-8")
    second = FakeBackend()
    m = _run(reqfile, tmp_path, second)
    assert m["complete"]
    assert second.calls == 3                       # shards 2, 3, 4 only
    assert len(second.generated) == 21 - 10
    clean = tmp_path / "clean"
    clean.mkdir()
    m2 = runner.run(reqfile, CFG, FakeBackend(), clean / "runs", shard_size=5, log=lambda *_: None)
    assert m2["shards"] == m["shards"]             # same bytes as an uninterrupted run


def test_finished_run_does_nothing(reqfile, tmp_path):
    _run(reqfile, tmp_path, FakeBackend())
    again = FakeBackend()
    _run(reqfile, tmp_path, again)
    assert again.calls == 0


def test_edited_shard_is_redone_and_reading_it_fails(reqfile, tmp_path):
    _run(reqfile, tmp_path, FakeBackend())
    shard = tmp_path / "runs" / "fake" / "raw" / "shards" / "00001.jsonl"
    shard.write_text(shard.read_text(encoding="utf-8").replace("0.0", "0.9", 1), encoding="utf-8")
    with pytest.raises(RuntimeError):
        runner.read_outputs(tmp_path / "runs" / "fake" / "raw")
    redo = FakeBackend()
    _run(reqfile, tmp_path, redo)
    assert redo.calls == 1
    assert len(runner.read_outputs(tmp_path / "runs" / "fake" / "raw")) == 21


def test_resume_with_other_requests_or_settings_is_refused(reqfile, tmp_path):
    with pytest.raises(KeyboardInterrupt):
        _run(reqfile, tmp_path, FakeBackend(fail_after_batches=1))
    lines = reqfile.read_text(encoding="utf-8").splitlines()
    reqfile.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(runner.RunMismatch, match="requests_sha256"):
        _run(reqfile, tmp_path, FakeBackend())
    reqfile.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(runner.RunMismatch, match="shard_size"):
        runner.run(reqfile, CFG, FakeBackend(), tmp_path / "runs", shard_size=7, log=lambda *_: None)
    other = {**CFG, "sampling": {**CFG["sampling"], "temperature": 0.7}}
    with pytest.raises(runner.RunMismatch, match="config_sha256"):
        runner.run(reqfile, other, FakeBackend(), tmp_path / "runs", shard_size=5, log=lambda *_: None)


def test_smoke_mode_spreads_and_has_its_own_folder(reqfile, tmp_path):
    b = FakeBackend()
    m = _run(reqfile, tmp_path, b, smoke=4)
    assert m["identity"]["n_requests"] == 4 and m["identity"]["mode"] == "smoke4"
    assert len({i.split("-")[0] for i in b.generated}) == 3      # several countries
    assert (tmp_path / "runs" / "fake" / "raw-smoke4" / "manifest.json").exists()
    assert not (tmp_path / "runs" / "fake" / "raw").exists()


def test_duplicate_ids_are_refused(reqfile):
    reqfile.write_text(reqfile.read_text(encoding="utf-8") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        runner.load_requests(reqfile)


def test_model_config_must_be_pinned(tmp_path):
    f = tmp_path / "models.yaml"
    f.write_text("models:\n  m:\n    hf_repo: a/b\n    revision: main\n    max_model_len: 8\n"
                 "    sampling: {max_tokens: 4}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="40-character"):
        runner.load_config("m", f)
    assert runner.load_config("m", f, allow_unpinned=True)["hf_repo"] == "a/b"
    with pytest.raises(KeyError):
        runner.load_config("missing", f)


def test_shipped_models_are_pinned():
    import yaml
    for key in yaml.safe_load(runner.MODELS_FILE.read_text(encoding="utf-8"))["models"]:
        runner.load_config(key)


def _shipped():
    import yaml
    return yaml.safe_load(runner.MODELS_FILE.read_text(encoding="utf-8"))["models"]


def test_ladder_pairs_fit_and_hash():
    models = _shipped()
    families: dict[str, set] = {}
    for key, cfg in models.items():
        assert cfg["role"] in ("main", "ladder", "dryrun"), key
        if cfg["role"] != "ladder":
            families.setdefault(cfg["family"], set()).add(cfg["thinking"])
        # longest prompt about 11,100 tokens (dossier plus prompt), then the reply budget
        assert cfg["max_model_len"] >= 11_500 + cfg["sampling"]["max_tokens"], key
        assert cfg.get("prompt_format") in (None, *PROMPT_FORMATS), key
        runner.canonical(runner.load_config(key))           # the run identity must serialise
    assert all(v == {True, False} for v in families.values()), families
    ladder = sorted((m["released"], k) for k, m in models.items() if m["role"] == "ladder")
    assert len(ladder) >= 4 and ladder[0][0] < "2024-06"


def test_sampling_kwargs_pass_optional_settings():
    cfg = {"sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5,
                        "max_tokens": 64, "seed": 0}, "skip_special_tokens": False}
    kw = sampling_kwargs({"id": "AR|raw", "logprobs": True}, cfg)
    assert kw["top_k"] == 20 and kw["presence_penalty"] == 1.5 and kw["skip_special_tokens"] is False
    assert kw["logprobs"] == 5 and "min_p" not in kw
    assert sampling_kwargs({"id": "AR|raw"}, {"sampling": {"max_tokens": 8}})["skip_special_tokens"] is True


def test_deepseek_v4_prompt():
    # The first turn of test_output_2 in DeepSeek's encoding tests, then thinking mode
    msgs = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hello"}]
    assert render_deepseek_v4(msgs, thinking=False) == (
        "<｜begin▁of▁sentence｜>You are a helpful assistant."
        "<｜User｜>Hello<｜Assistant｜></think>")
    assert render_deepseek_v4(msgs, thinking=True).endswith("<｜Assistant｜><think>")
    with pytest.raises(ValueError):
        render_deepseek_v4(msgs + [{"role": "assistant", "content": "x"}], thinking=False)


def test_set_revision_keeps_comments_and_other_models():
    text = ("# head\nmodels:\n  a:\n    hf_repo: x/a\n    revision: null   # todo\n"
            "  b:\n    hf_repo: x/b\n    revision: null\n")
    out = set_revision(text, "b", "f" * 40)
    assert out.startswith("# head\n") and "revision: null   # todo" in out
    assert out.endswith(f"revision: {'f' * 40}\n")


def test_seed_depends_only_on_request():
    assert request_seed(0, "AR|raw|plain") == request_seed(0, "AR|raw|plain")
    assert request_seed(0, "AR|raw|plain") != request_seed(0, "KE|raw|plain")
    assert request_seed(1, "AR|raw|plain") != request_seed(0, "AR|raw|plain")


def test_cli_with_fake_backend(reqfile, tmp_path):
    runner.main(["--model", "fake", "--backend", "fake", "--requests", str(reqfile), "--out", str(tmp_path / "o"),
                 "--shard-size", "10"])
    m = json.loads((tmp_path / "o" / "fake" / "raw" / "manifest.json").read_text(encoding="utf-8"))
    assert m["complete"] and m["n_shards"] == 3


def test_smoke_includes_the_longest_prompt(reqfile):
    reqs, _ = runner.load_requests(reqfile)
    reqs[7]["messages"][1]["content"] += "x" * 5000
    picked = runner.smoke_subset(reqs, 3)
    assert len(picked) == 3 and reqs[7] in picked


def test_request_sampling_override_and_direct_answer_guard(tmp_path):
    cfg = {"name": "m", "sampling": {"temperature": 0.7, "top_p": 0.8, "max_tokens": 1024, "seed": 0}, "logprobs": 5}
    kw = sampling_kwargs({"id": "x", "logprobs": True, "logprobs_n": 20,
                          "sampling": {"max_tokens": 1, "temperature": 0.0}}, cfg)
    assert kw["max_tokens"] == 1 and kw["temperature"] == 0.0 and kw["top_p"] == 0.8 and kw["logprobs"] == 20
    assert runner.answers_directly({"thinking": False}) and not runner.answers_directly({"thinking": True})
    assert not runner.answers_directly({"thinking": False, "direct_answer": False})
    p = tmp_path / "lik.jsonl"
    p.write_text(json.dumps({"id": "a", "case_id": "a", "condition": "c", "arm": "x", "stated_date": "2010-01-01",
                             "sha256": "0", "messages": [], "direct_answer": True}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        runner.run(p, {**CFG, "thinking": True}, FakeBackend(), tmp_path / "o", log=lambda *_: None)
