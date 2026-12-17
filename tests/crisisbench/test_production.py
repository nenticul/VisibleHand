"""The production stage: lab return -> language-model scores, premiums and paper tables."""
import dataclasses
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from crisisbench.analysis import diagnostic, locked_ladder, production, paper
from crisisbench.run import freeze


@pytest.fixture(scope="module")
def rehearsed():
    with TemporaryDirectory() as d:
        labels, macro, main, _ = paper.rehearsal(Path(d), boot=4)
    ladder = [m for m in paper.rehearsal.loaded if m.name != "main"]
    return labels, macro, main, ladder, paper.rehearsal.coverage


def test_analysis_runs_on_parsed_run_folders(rehearsed, tmp_path):
    labels, macro, main, ladder, v = rehearsed
    short = [dataclasses.replace(r, cutoff=None) for r in ladder]      # no break under three years
    rep = production.analyse({"main": main}, ladder, labels, macro, v, boot=4, ladder_three_year=short)
    s = rep["models"]["main"]["scores"]
    assert s["available"] and s["cells"] > 0
    assert {"vs_country", "vs_logit", "pool_vs_logit"} <= set(s)
    assert s["post_cutoff"]["available"] and min(s["post_cutoff"]["years"]) > main.cutoff
    assert "transplant" in rep["models"]["main"]["identification"]["estimates"]
    assert rep["ladder"]["bootstrap"]["point"] is not None and rep["ladder"]["primary"] is False
    assert not rep["ladder_three_year"]["available"]
    tex = production.tables(rep)
    assert "Two years per side &" in tex["llm_ladder.tex"] and "/4 " in tex["llm_ladder.tex"]
    assert r"Three years per side & \multicolumn{3}{l}{unavailable}" in tex["llm_ladder.tex"]
    assert r"\toprule" in tex["llm_scores.tex"] and "main" in tex["llm_premiums.tex"]
    core = production.analyse({"main": main}, None, labels, macro, v, boot=4)
    assert "ladder" not in core and core["models"] == rep["models"]        # the ladder changes no model's numbers
    assert set(production.tables(core)) == {"llm_scores.tex", "llm_premiums.tex"}
    path = tmp_path / "results.json"
    digest = locked_ladder.write_once(path, rep)
    restored = json.loads(path.read_text(encoding="utf-8"))
    with pytest.raises(FileExistsError):
        locked_ladder.write_once(path, {})
    assert freeze.sha(path) == digest
    result = diagnostic.diagnose(restored)
    assert result == rep["diagnostic"]
    point = result["models"]["main"]
    assert point["available"] and 0 < point["weight"] <= 1
    assert point["R"] == pytest.approx((point["B"][1]-point["B"][0])/point["V"][0])
    assert result["weight_allowing_invisible_route"] == 0


def test_missing_cutoff_and_empty_model_are_reported_not_scored(rehearsed):
    labels, macro, main, ladder, v = rehearsed
    base = {"logit": {}, "country": {}}
    assert not production.score_model({}, base, labels, 2010)["available"]
    rep = production.analyse({"main": main}, [], labels, macro, v, boot=2)
    assert not rep["ladder"]["available"]
    assert "unavailable" in production.tables(rep)["llm_ladder.tex"]
    f = production.model_forecasts(main)
    out = production.score_model(f, {n: production._window(x) for n, x in
                                     production.baselines.all_baselines(labels, macro).items()}, labels, None)
    assert not out["post_cutoff"]["available"]
    # An unlabelled year cannot supply the second year of post-break support.
    key = next(k for k in production.scoring.targets(labels) if k[1] == 2024)
    short = {key: .2, (key[0], 2025, "unlabelled"): .3}
    result = production.score_model(short, {"logit": short, "country": short}, labels, 2023)
    assert result["cells"] == 1 and not result["post_cutoff"]["available"]


def test_locks_refuse_mismatches(tmp_path):
    dates = tmp_path / "dates.json"
    dates.write_text(json.dumps({"return_sha256": "a" * 64, "releases": {}, "main": {}}), encoding="utf-8")
    good = freeze.sha(dates)
    with pytest.raises(ValueError, match="recorded digest"):
        production.check_locks(tmp_path, "a" * 64, dates, "b" * 64)
    with pytest.raises(ValueError, match="different return"):
        production.check_locks(tmp_path, "c" * 64, dates, good)
    with pytest.raises(ValueError, match="belongs to the None part"):
        production.check_locks(tmp_path, "a" * 64, dates, good)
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
           "thin": {"point": .1, "se": .02, "valid_draws": 1890, "ci": [0., .2]}}
    out = production.formal(est, 1999)
    assert not out["ok"]["suppressed"] and abs(out["ok"]["ci95"][0] - (.1 - 1.959964 * .02)) < 1e-12
    assert out["thin"]["suppressed"] and out["thin"]["se"] is None and "ci95" not in out["thin"]
    assert est["thin"]["se"] == .02          # the input is not modified
    assert "ci" not in out["thin"]


def test_joint_support_and_nonfinite_results():
    test = {"valid_draws": 1895, "se": .01, "z": 2.}
    out = production._formal_rep({"overidentification": {"difference": test},
                                  "estimates": {"a": {"valid_draws": 0, "se": float("nan"),
                                                      "ci": [float("nan")]*2, "point": .01}}}, 1999)
    assert out["overidentification"]["difference"]["z"] is None
    json.dumps(out, allow_nan=False)


def test_diagnostic_envelopes_and_invisible_route():
    data = {"available": True, "means": [0., .01, .02, .5, .5, .8],
            "se": [.001]*6, "valid_draws": 95, "draws": 100}
    def evaluate():
        return diagnostic.diagnose({"models": {"m": {"diagnostic_inputs": data}}})["models"]["m"]
    point = evaluate()
    assert point["R"] == pytest.approx(.04)
    assert point["weight"] == pytest.approx(.0125)
    for k in ("R", "weight"):
        lo, hi = point["uncertainty"][k]
        assert lo < point[k] < hi
    data["means"][3] = .001
    assert evaluate()["uncertainty"]["R"][1] is None
    assert evaluate()["uncertainty"]["weight"][0] == 0
    data["means"][3] = 0.
    assert evaluate()["infinite_R"] and evaluate()["weight"] == 0
    data["valid_draws"] = 94
    assert evaluate()["uncertainty"] is None
    data["means"][0] = diagnostic.LIMIT
    assert not evaluate()["available"]


def test_diagnostic_missing_break_and_probes(rehearsed):
    from dataclasses import replace
    labels, _, main, _, v = rehearsed
    for change in ({"cutoff": None}, {"reident": {}}, {"neutered": {}}):
        assert not diagnostic.inputs(replace(main, **change), labels, v, 4, 18)["available"]
