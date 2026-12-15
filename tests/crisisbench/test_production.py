"""The production stage: lab return -> language-model scores, premiums and paper tables."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from crisisbench.analysis import production, paper
from crisisbench.run import freeze


@pytest.fixture(scope="module")
def rehearsed():
    with TemporaryDirectory() as d:
        labels, macro, main, _ = paper.rehearsal(Path(d), boot=4)
    ladder = [m for m in paper.rehearsal.loaded if m.name != "main"]
    return labels, macro, main, ladder, paper.rehearsal.coverage


def test_analysis_runs_on_parsed_run_folders(rehearsed):
    labels, macro, main, ladder, v = rehearsed
    rep = production.analyse({"main": main}, ladder, labels, macro, v, boot=4)
    s = rep["models"]["main"]["scores"]
    assert s["available"] and s["cells"] > 0
    assert {"vs_country", "vs_logit", "pool_vs_logit"} <= set(s)
    assert s["post_cutoff"]["available"] and min(s["post_cutoff"]["years"]) > main.cutoff
    assert "transplant" in rep["models"]["main"]["identification"]["estimates"]
    assert rep["ladder"]["bootstrap"]["point"] is not None
    tex = production.tables(rep)
    assert r"\toprule" in tex["llm_scores.tex"] and "main" in tex["llm_premiums.tex"]
    json.dumps(rep, default=float, allow_nan=False)


def test_missing_cutoff_and_empty_model_are_reported_not_scored(rehearsed):
    labels, macro, main, ladder, v = rehearsed
    base = {"logit": {}, "country": {}}
    assert not production.score_model({}, base, labels, 2010)["available"]
    rep = production.analyse({"main": main}, [], labels, macro, v, boot=2)
    assert not rep["ladder"]["available"]
    f = production.model_forecasts(main)
    out = production.score_model(f, {n: production._window(x) for n, x in
                                     production.baselines.all_baselines(labels, macro).items()}, labels, None)
    assert not out["post_cutoff"]["available"]


def test_locks_refuse_mismatches(tmp_path):
    dates = tmp_path / "dates.json"
    dates.write_text(json.dumps({"return_sha256": "a" * 64, "releases": {}, "main": {}}), encoding="utf-8")
    good = freeze.sha(dates)
    with pytest.raises(ValueError, match="recorded digest"):
        production.check_locks(tmp_path, "a" * 64, dates, "b" * 64)
    with pytest.raises(ValueError, match="different return"):
        production.check_locks(tmp_path, "c" * 64, dates, good)
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"return_sha256": "a" * 64, "releases": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="no main model"):
        production.check_locks(tmp_path, "a" * 64, old, freeze.sha(old))


def test_results_are_written_once(tmp_path):
    out = tmp_path / "production"
    out.mkdir()
    with pytest.raises(SystemExit):
        production.main(["--runs", str(tmp_path), "--return-sha256", "a" * 64, "--dates", str(tmp_path / "d"),
                         "--dates-sha256", "b" * 64, "--out", str(out)])


def test_preregistered_inference_rule():
    assert (production.BOOT, production.SEED) == (1999, 18)
    est = {"ok": {"point": .1, "se": .02, "valid_draws": 1999},
           "thin": {"point": .1, "se": .02, "valid_draws": 1890}}
    out = production.formal(est, 1999)
    assert not out["ok"]["suppressed"] and abs(out["ok"]["ci95"][0] - (.1 - 1.959964 * .02)) < 1e-12
    assert out["thin"]["suppressed"] and out["thin"]["se"] is None and "ci95" not in out["thin"]
    assert est["thin"]["se"] == .02          # the input is not modified
