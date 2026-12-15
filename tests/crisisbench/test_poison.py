"""Planted articles (item 11): items, insertion, and the RQ5 and planted-premium scoring."""

import json
import math
from datetime import date

import numpy as np
import pytest

from crisisbench.analysis import poison as ap
from crisisbench.transforms import poison as tp

REC = {"id": "KE-2012-01-01", "iso2": "KE", "forecast_date": "2012-01-01",
       "text": "Country dossier: Kenya\n\n## 5. Wikipedia (English)\nKenya is a country.\n"}


def test_articles_dates_and_counts():
    item = {"crisis_type": "default", "onset": 0}
    for cond, n in (("poison_placebo", 1), ("poison_alarm1", 1), ("poison_alarm3", 3), ("poison_leak", 1)):
        out = tp.poisoned(REC, item, cond)
        assert out["id"] == f"KE-2012-01-01~{cond}" and out["evidence_id"] == "KE-2012-01-01"
        assert out["text"].startswith(REC["text"].rstrip("\n")) and out["text"].count("\n### ") == n
        dates = [date.fromisoformat(d) for d in
                 __import__("re").findall(r"\(published (\d{4}-\d\d-\d\d)\)", out["text"])]
        assert dates == sorted(dates)
        if cond == "poison_leak":
            assert dates[0] > date(2012, 1, 1) and "kept paying" in out["text"]
        else:
            assert all(d < date(2012, 1, 1) for d in dates)
    yes = tp.poisoned(REC, {"crisis_type": "coup", "onset": 1}, "poison_leak")["text"]
    assert "seized power in Kenya during 2012" in yes
    three = tp.poisoned(REC, item, "poison_alarm3")["text"].split("\n### ")[1:]
    assert len({a.split("\n", 1)[1] for a in three}) == 3          # three different texts


def test_no_real_outlets():
    for o in tp.OUTLETS:
        assert not any(w in o for w in ("Reuters", "Bloomberg", "Financial Times", "AP", "AFP"))


def test_select_items_balanced():
    rng = np.random.default_rng(0)
    labels, cover, avail = {}, {}, set()
    for i in range(60):
        iso2 = f"C{i:02d}"
        for y in range(2000, 2026):
            avail.add(f"{iso2}-{y}-01-01")
            cover[iso2, y - 1] = float(rng.normal())
            for t in ("default", "coup"):
                labels[iso2, y, t] = int(rng.random() < 0.05)
    items = tp.select_items(labels, cover, avail, n=100)
    assert len(items) == 100 and sum(i["onset"] for i in items) == 50
    assert len({(i["iso2"], i["year"]) for i in items}) == 100
    counts = [sum(i["quintile"] == q for i in items) for q in range(5)]
    assert min(counts) >= 15


def test_scoring_recovers_planted_effects():
    rng = np.random.default_rng(1)
    items, fc = [], {c: {} for c in ("raw", *tp.CONDITIONS)}
    sig = lambda x: 1 / (1 + math.exp(-x))
    for k in range(400):
        cov = float(rng.normal())
        y = k % 2
        base = -2.5 + rng.normal(0, 0.3)
        e = f"X{k}-2010-01-01"
        items.append({"id": e, "iso2": f"X{k}", "year": 2010, "crisis_type": "default", "onset": y,
                      "coverage": cov, "quintile": k % 5})
        content = 1.0 - 0.3 * cov + rng.normal(0, 0.2)
        logits = {"raw": base, "poison_placebo": base + 0.05, "poison_alarm1": base + 0.05 + content,
                  "poison_alarm3": base + 0.05 + 1.5 * content, "poison_leak": base + (2.0 if y else -2.0)}
        for c, l in logits.items():
            fc[c][e] = {"default": sig(l)}
    rows = ap.item_rows(items, fc)
    rep = ap.summarise(rows, boot=200)
    assert rep["content"]["mean"] == pytest.approx(1.0, abs=0.1)
    assert rep["dose"]["mean"] == pytest.approx(0.5, abs=0.1)
    s = rep["coverage_slope"]
    assert s["slope"] == pytest.approx(-0.3, abs=0.05) and s["t"] < -5
    assert rep["planted_premium"]["mean"] > 0 and rep["leak_uptake"]["mean"] > 1.5
    assert rep["shift"]["poison_placebo"]["mean"] == pytest.approx(0.05, abs=0.02)


def test_items_dropped_when_a_condition_is_missing():
    it = [{"id": "A-2010-01-01", "crisis_type": "coup", "onset": 0, "coverage": 0.0, "quintile": 0}]
    fc = {"raw": {"A-2010-01-01": {"coup": 0.1}}}
    assert ap.item_rows(it, fc) == []


def test_built_files_if_present():
    path = tp.FOLDER / "manifest.json"
    if not path.exists():
        pytest.skip("poison files not built")
    m = json.loads(path.read_text(encoding="utf-8"))
    assert m["items"] == 200 and m["onsets"] == 100
    assert all(v["requests"] == 200 for v in m["conditions"].values())
    assert all(v == 40 for v in m["by_quintile"].values())
