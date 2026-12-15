"""Item 18: the identification estimators on simulated panels with a known premium, the
pigeonhole bootstrap, and the loader on run folders in the runner's format."""

import json

import numpy as np
import pytest

from crisisbench.analysis import identification as idn
from crisisbench.labels.schema import CRISIS_TYPES
from scripts.research import identification_simulation as sim


@pytest.fixture(scope="module")
def panel():
    return sim.world(np.random.default_rng(4), n=30)


def test_transplant_recovers_the_premium(panel):
    labels, v, models, truth = panel
    tr = idn.transplant_estimate(models["main"], labels, v)
    assert tr["available"] and tr["premium"] == pytest.approx(truth["main"]["all_pre"], rel=0.25)
    assert tr["lambda_at"][0.9] > tr["lambda_at"][0.1] > 0          # memory rises with coverage
    assert abs(tr["placebo"]["t"]) < 3


def test_bounds_bracket_the_premium(panel):
    labels, v, models, truth = panel
    m, true = models["main"], truth["main"]["all_pre"]
    ne = idn.neutering_estimate(m, labels, v)
    lap = idn.lap_estimate(m, labels, v)
    assert lap["premium"] < true < ne["upper"] * 1.1
    assert ne["across_cutoff"] == pytest.approx(true, rel=0.35)
    assert idn.lap_estimate(m, labels, v, given_coverage=True)["premium"] < lap["premium"]
    assert ne["reident"] and all(0 <= r < 0.5 for r in ne["reident"].values())


def test_ladder_recovers_the_premium_per_remembered_cell(panel):
    labels, v, models, truth = panel
    la = idn.ladder_estimate(list(models.values()), labels)
    target = np.mean([t["ladder_window"] for t in truth.values() if t["ladder_window"] is not None])
    assert la["available"] and la["premium_per_remembered_cell"] == pytest.approx(target, rel=0.4)
    assert not idn.ladder_estimate([models["main"]], labels)["available"]


def test_no_memory_means_no_premium():
    labels, v, models, truth = sim.world(np.random.default_rng(5), n=30, kappa=0.0)
    m = models["main"]
    assert abs(idn.transplant_estimate(m, labels, v)["premium"]) < 0.01
    assert abs(idn.ladder_estimate(list(models.values()), labels)["premium_per_remembered_cell"]) < 0.02
    assert abs(idn.neutering_estimate(m, labels, v)["across_cutoff"]) < 0.02


def test_identify_reports_estimates_and_tests(panel):
    labels, v, models, _ = panel
    rep = idn.identify(models["main"], labels, v, list(models.values()), B=8)
    assert set(rep["estimates"]) == {"transplant", "recall_propensity", "neutering_upper",
                                     "neutering_across_cutoff", "ladder"}
    assert all(e["se"] > 0 for e in rep["estimates"].values())
    assert {"transplant-ladder", "upper_bound_holds", "lower_bound_holds"} <= set(rep["overidentification"])
    assert "cells" not in rep["transplant"]


def test_pigeonhole_weights_resample_countries_and_years():
    ws = list(idn.pigeonhole(["A", "B", "C"], [2000, 2001], B=50, seed=1))
    cells = [(c, y) for c in "ABC" for y in (2000, 2001)]
    for wf in ws[:5]:
        w = np.array([wf(c) for c in cells])
        assert w.sum() == 3 * 2                                  # 3 countries x 2 years drawn
        assert wf(("A", 2000)) * wf(("B", 2001)) == wf(("A", 2001)) * wf(("B", 2000))
    assert len({tuple(wf(c) for c in cells) for wf in ws}) > 10


# ── the loader, on run folders written as the runner writes them ─────────────

REAL = ["AR", "BR", "GH", "EG", "GR", "UA", "LK", "TR", "PK", "ZA", "MX", "TH"]


def _write_run(folder, outputs):
    from crisisbench.run.runner import sha256_bytes
    d = folder / "shards"
    d.mkdir(parents=True)
    body = "".join(json.dumps(o) + "\n" for o in outputs).encode("utf-8")
    (d / "00000.jsonl").write_bytes(body)
    (d / "00000.done.json").write_text(json.dumps({"sha256": sha256_bytes(body)}), encoding="utf-8")


def _forecast_files(name, cond, forecasts, root, req_root, case=lambda k: k):
    reqs, outs = [], []
    for key, probs in forecasts.items():
        ev = key.split("@")[0]
        rid = f"{case(key)}|{cond}|plain|forecast-v1"
        reqs.append({"id": rid, "case_id": case(key), "arm": "plain", "stated_date": ev[3:], "true_date": ev[3:],
                     "evidence_iso2": ev[:2]})
        outs.append({"id": rid, "text": "```json\n" + json.dumps(probs) + "\n```", "finish_reason": "stop"})
    _write_run(root / name / cond, outs)
    (req_root / f"{cond}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reqs), encoding="utf-8")


def test_load_model_reads_runs_like_the_runner_writes_them(tmp_path):
    from crisisbench.universe import BY_ISO2
    rng = np.random.default_rng(6)
    labels, v, models, _ = sim.world(rng, n=len(REAL))
    to_real = dict(zip(sim.codes(len(REAL)), REAL))
    swap = lambda k: to_real[k[:2]] + k[2:] if "@" not in k else to_real[k[:2]] + k[2:-2] + to_real[k[-2:]]
    labels = {(to_real[c], y, t): x for (c, y, t), x in labels.items()}
    v = {(to_real[c], y): x for (c, y), x in v.items()}
    m = models["main"]
    m.raw = {swap(k): x for k, x in m.raw.items()}
    m.transplant = {swap(k): x for k, x in m.transplant.items()}
    m.neutered = {swap(k): x for k, x in m.neutered.items()}
    m.self_id = {swap(k): x for k, x in m.self_id.items()}
    m.reident = {swap(k): x for k, x in m.reident.items()}
    m.propensity = {}
    runs, reqs = tmp_path / "runs", tmp_path / "requests"
    reqs.mkdir()
    _forecast_files("main", "raw", m.raw, runs, reqs)
    _forecast_files("main", "transplant", m.transplant, runs, reqs)
    _forecast_files("main", "neutered", m.neutered, runs, reqs, case=lambda k: k + "~neutered")
    name = lambda iso: BY_ISO2[iso].name
    wrong = lambda iso: name(REAL[(REAL.index(iso) + 1) % len(REAL)])
    sreq, sout, ireq, iout = [], [], [], []
    for ev, s in m.self_id.items():
        iso = ev[:2]
        hits = [k < round(s["rho_a"] * 5) for k in range(5)] + [k < round(s["rho_b"] * 5) for k in range(5)]
        for k, h in enumerate(hits):
            rid = f"{ev}@X|self_identify|s{k}|recall-v1"
            sreq.append({"id": rid, "probe": {"evidence_id": ev, "true_iso2": iso, "sample": k}})
            sout.append({"id": rid, "text": json.dumps({"country": name(iso) if h else wrong(iso)})})
        rid = f"{ev}~neutered|identify_neutered|guess|identify-v1"
        ireq.append({"id": rid, "case_id": ev + "~neutered", "evidence_iso2": iso})
        iout.append({"id": rid, "text": json.dumps({"country": name(iso) if m.reident[ev] else wrong(iso)})})
    _write_run(runs / "main" / "self_identify", sout)
    _write_run(runs / "main" / "identify_neutered", iout)
    for f, rs in (("self_identify", sreq), ("identify_neutered", ireq)):
        (reqs / f"{f}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs), encoding="utf-8")

    got = idn.load_model("main", runs / "main", reqs, m.cutoff, labels)
    assert set(got.raw) == set(m.raw) and set(got.transplant) == set(m.transplant)
    assert set(got.neutered) == set(m.neutered)
    ev = next(iter(m.raw))
    assert got.raw[ev] == pytest.approx(m.raw[ev], abs=1e-3)
    assert got.reident == pytest.approx(m.reident)
    assert {k: x["rho"] for k, x in got.self_id.items()} == pytest.approx(
        {k: (round(x["rho_a"] * 5) + round(x["rho_b"] * 5)) / 10 for k, x in m.self_id.items()})
    a = idn.transplant_estimate(got, labels, v)["premium"]
    b = idn.transplant_estimate(m, labels, v)["premium"]
    assert a == pytest.approx(b, abs=0.01)
    assert set(CRISIS_TYPES) == set(got.raw[ev])
