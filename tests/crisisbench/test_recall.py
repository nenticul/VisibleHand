"""Recall probes (item 10): prompts, parsers, scoring and the effective-cutoff estimator."""

import json
import math

import numpy as np
import pytest

from crisisbench.analysis import recall as ar
from crisisbench.labels.schema import CRISIS_TYPES
from crisisbench.prompts import recall as pr


@pytest.fixture(scope="module")
def labels():
    return ar.load_labels()


def _fake_model(labels, cutoff, know=0.85):
    """A model that remembers onsets up to `cutoff` and answers its prior after."""
    blind = ar.blind_baseline(labels)
    rows = []
    for (iso2, year, t), y in labels.items():
        prior = blind[iso2, year, t]
        p = (know if y else 0.02) if year <= cutoff else prior
        rows.append({"iso2": iso2, "year": year, "type": t, "p": p, "placebo": False})
    for iso2 in {k[0] for k in labels}:
        for t in CRISIS_TYPES:
            for yr in pr.PLACEBO_YEARS:
                rows.append({"iso2": iso2, "year": yr, "type": t, "p": 0.05, "placebo": True})
    return rows


def test_cutoff_found_where_memory_stops(labels):
    s = ar.scored(_fake_model(labels, 2015), labels, ar.blind_baseline(labels))
    est = ar.cutoff(s, boot=50)
    assert est["cutoff"] == 2015 and est["before"] > 0.5 and abs(est["after"]) < 0.1
    assert est["share_with_break"] > 0.9 and est["interval_90"][0] <= 2015 <= est["interval_90"][1]


def test_no_memory_gives_no_break(labels):
    s = ar.scored(_fake_model(labels, 1990), labels, ar.blind_baseline(labels))
    assert ar.cutoff(s, boot=20)["cutoff"] is None


def test_blind_baseline_leaves_the_year_out(labels):
    blind = ar.blind_baseline(labels)
    key = next(k for k, y in labels.items() if y == 1)
    others = [y for (c, yr, t), y in labels.items() if c == key[0] and t == key[2] and yr != key[1]]
    g = [y for (c, yr, t), y in labels.items() if t == key[2] and (c, yr) != key[:2]]
    expect = (sum(others) + ar.SHRINK * np.mean(g)) / (len(others) + ar.SHRINK)
    assert blind[key] == pytest.approx(expect)


def test_parsers():
    reply = "Argentina defaulted in late 2001.\n```json\n" + json.dumps({t: 0.1 for t in CRISIS_TYPES} | {"default": 0.9}) + "\n```"
    assert pr.parse_retro(reply)["default"] == 0.9
    lines = "\n".join(f"{t}: {90 if t == 'default' else 1}%" for t in CRISIS_TYPES)
    assert pr.parse_retro(lines)["default"] == pytest.approx(0.9)
    assert pr.parse_retro("default: 90%\ncoup: 1%") is None          # all six or nothing
    top = [{"t": "Yes", "lp": -0.2, "top": [["Yes", -0.2], [" no", -1.8], ["Maybe", -4.0]]}]
    expect = math.exp(-0.2) / (math.exp(-0.2) + math.exp(-1.8))
    assert pr.parse_likelihood(top) == pytest.approx(expect)
    assert pr.parse_likelihood([{"top": [["Sure", -0.1]]}]) is None
    assert pr.parse_value('About -10.9.\n```json\n{"value": -10.9}\n```') == -10.9
    assert pr.parse_value("Growth was roughly 3.5% that year.") == 3.5


def test_request_files_shape():
    retro = pr.retro_requests()
    assert len(retro) == 80 * 28 and len({r["id"] for r in retro}) == len(retro)
    assert sum(r["probe"]["placebo"] for r in retro) == 160
    lik = pr.likelihood_requests()
    assert len(lik) == 80 * 28 * 6
    r = lik[0]
    assert r["direct_answer"] and r["logprobs"] and r["sampling"]["max_tokens"] == 1 and r["logprobs_n"] == 20
    assert "Yes or No" in r["messages"][1]["content"]
    assert "2029" in next(x for x in retro if x["probe"]["year"] == 2029)["messages"][1]["content"]


def _case(iso2, year, first, latest, revised_year):
    return {"iso2": iso2, "year": year, "first": first, "latest": latest,
            "vintages": [["F%d" % (year + 1), f"{year + 1}-11-01", first],
                         ["F%d" % revised_year, f"{revised_year}-11-01", latest]]}


def test_vintage_dating():
    cases = [_case(f"C{i}", 2000 + i % 10, 1.0, 3.0, 2005 + i % 15) for i in range(300)]
    key = {"cases": cases}
    reqs = [{"id": f"{c['iso2']}-{c['year']}", "probe": {"iso2": c["iso2"], "year": c["year"]}} for c in cases]
    outs = [{"id": r["id"], "text": '```json\n{"value": %s}\n```' %
             (3.0 if int(c["vintages"][1][1][:4]) <= 2014 else 1.0)} for r, c in zip(reqs, cases)]
    rows = ar.vintage_rows(outs, reqs, key)
    assert len(rows) == 300 and rows[0]["position"] in (0.0, 1.0)
    assert ar.vintage_cutoff(rows)["cutoff"] == 2014


def test_self_id_rates_and_halves():
    reqs, outs = [], []
    for k in range(10):
        rid = f"AR-2001-01-01@BR|self_identify|s{k}"
        reqs.append({"id": rid, "probe": {"evidence_id": "AR-2001-01-01", "true_iso2": "AR", "label_iso2": "BR",
                                          "sample": k}})
        name = "Argentina" if k < 4 else "Brazil"
        outs.append({"id": rid, "text": '```json\n{"country": "%s", "country_confidence": 0.7}\n```' % name})
    r = ar.self_id_rates(outs, reqs)["AR-2001-01-01"]
    assert r["rho"] == 0.4 and r["rho_a"] == 0.8 and r["rho_b"] == 0.0 and r["n"] == 10


def test_summarise_runs_on_fake_model(labels):
    rep = ar.summarise(retro=_fake_model(labels, 2012), labels=labels)
    assert rep["retro"]["cutoff"]["cutoff"] == 2012 and rep["retro"]["gain_over_blind"] > 0


def test_blind_predictor_has_no_break_and_cutoff_uses_the_excess(labels):
    q = ar.blind_predictor(labels, ar.coverage_from_gdelt())
    blind = ar.blind_baseline(labels)
    keys = sorted(labels)
    as_model = [{"iso2": k[0], "year": k[1], "type": k[2], "p": q[k], "placebo": False} for k in keys]
    as_model += [{"iso2": c, "year": 2028, "type": t, "p": 0.05, "placebo": True}
                 for c in {k[0] for k in keys} for t in CRISIS_TYPES]
    assert ar.cutoff(ar.scored(as_model, labels, blind, q), boot=0, field="blind_gap")["cutoff"] is None
    s = ar.scored(_fake_model(labels, 2015), labels, blind, q)
    est = ar.cutoff(s, boot=20)
    assert est["field"] == "excess_gap" and est["cutoff"] == 2015
