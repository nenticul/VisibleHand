"""Scoring (item 17): agreement with VisibleHand's harness, CORP, targets, references,
panel inference, recalibration and pooling."""

import math

import numpy as np
import pytest

from crisisbench.analysis import scoring as sc


# ── agreement with VisibleHand ───────────────────────────────────────────────

def _vh_cases():
    from core.calibration.crisis_dataset import EVAL_ROWS
    import random
    rng = random.Random(11)                       # tests/test_calibration.py::_scores
    s = [(80.0 if r.label else 30.0) + rng.uniform(-30, 30) for r in EVAL_ROWS]
    return np.array(s), np.array([r.label for r in EVAL_ROWS])


def test_matches_visiblehand_on_its_test_cases():
    from core.calibration import evaluation as vh
    s, y = _vh_cases()
    p = np.clip(s / 100, 0, 1)
    assert sc.auc(s, y) == pytest.approx(vh.auc_score(s, y), abs=1e-12)
    assert sc.average_precision(s, y) == pytest.approx(vh.average_precision(s, y), abs=1e-12)
    assert sc.brier(p, y) == pytest.approx(vh.brier_score(p, y), abs=1e-12)
    m, v = sc.murphy(p, y), vh.brier_decomposition(p, y)
    for k in ("reliability", "resolution", "uncertainty", "base_rate"):
        assert m[k] == pytest.approx(v[k], abs=1e-4)


def test_matches_visiblehand_with_ties_and_its_fixtures():
    from core.calibration import evaluation as vh
    rng = np.random.default_rng(3)
    for _ in range(20):
        s = np.round(rng.random(300), 1)              # many ties
        y = (rng.random(300) < s).astype(int)
        assert sc.auc(s, y) == pytest.approx(vh.auc_score(s, y), abs=1e-12)
        assert sc.average_precision(s, y) == pytest.approx(vh.average_precision(s, y), abs=1e-12)
    assert sc.auc([90, 90, 10, 10], [1, 1, 0, 0]) == 1.0
    assert sc.brier([1, 1, 0, 0], [1, 1, 0, 0]) == 0.0 and sc.brier([0, 0, 1, 1], [1, 1, 0, 0]) == 1.0


# ── CORP ──────────────────────────────────────────────────────────────────────

def test_isotonic_is_monotone_and_pools_violators():
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.4])
    y = np.array([1, 0, 0, 1, 0])
    f = sc.isotonic(p, y)
    assert np.all(np.diff(f[np.argsort(p, kind="mergesort")]) >= -1e-12)
    assert f[:3] == pytest.approx([1 / 3] * 3) and f[3:] == pytest.approx([0.5, 0.5])


def test_corp_decomposition_and_calibrated_case():
    rng = np.random.default_rng(0)
    p = rng.beta(1, 15, 3000)
    y = (rng.random(3000) < p).astype(float)
    for score in ("brier", "log"):
        c = sc.corp(p, y, score, bands=0)
        assert c["loss"] == pytest.approx(c["miscalibration"] - c["discrimination"] + c["uncertainty"])
    calibrated = sc.corp(p, y, "brier", bands=50)
    skewed = sc.corp(np.clip(p * 3, 0, 1), y, "brier", bands=0)
    assert skewed["miscalibration"] > 5 * calibrated["miscalibration"]
    inside = [pt["band"][0] - 0.02 <= pt["recalibrated"] <= pt["band"][1] + 0.02 for pt in calibrated["curve"]]
    assert np.mean(inside) > 0.8


# ── targets, groups, references ──────────────────────────────────────────────

LAB = {("AA", y, "default"): int(y in (2003, 2010)) for y in range(2000, 2026)}
LAB.update({("BB", y, "default"): int(y == 2012) for y in range(2000, 2026)})


def test_buffer_and_hard_onsets():
    t = sc.targets(LAB, 2)
    assert ("AA", 2004, "default") not in t and ("AA", 2005, "default") not in t and ("AA", 2006, "default") in t
    assert ("AA", 2003, "default") in t and len(sc.targets(LAB, 0)) == len(LAB)
    hard = sc.hard_onsets(LAB)
    assert ("AA", 2010, "default") not in hard and ("BB", 2012, "default") in hard and ("AA", 2003, "default") in hard


def test_references_use_earlier_years_only():
    r = sc.references(LAB)
    flipped = dict(LAB)
    flipped["BB", 2012, "default"] = 0
    r2 = sc.references(flipped)
    assert r["global"]["BB", 2012, "default"] == r2["global"]["BB", 2012, "default"]
    assert r["country"]["AA", 2012, "default"] == r2["country"]["AA", 2012, "default"]
    assert r["global"]["AA", 2013, "default"] != r2["global"]["AA", 2013, "default"]


def test_income_groups_cover_the_universe():
    from crisisbench.universe import COUNTRIES
    g = sc.income_group()
    assert set(g) == {c.iso2 for c in COUNTRIES} and "unknown" not in g.values()
    assert g["US"] == "advanced" and g["ET"] == "low_income" and g["BR"] == "emerging"


def test_evaluate_on_real_labels():
    labels = sc.load_labels()
    rng = np.random.default_rng(1)
    f = {k: float(np.clip(0.02 + 0.3 * v + rng.normal(0, 0.03), 0.001, 0.999)) for k, v in labels.items()}
    rep = sc.evaluate(f, labels, corp_bands=20)
    a = rep["groups"]["all"]
    assert rep["coverage"] == 1.0 and a["auc"] > 0.9 and a["auc_within_type"] > 0.9 and a["brier_skill_country"] > 0
    for g in ("type:coup", "income:low_income", "universe:rule", "period:2008-2015", "hard"):
        assert rep["groups"][g]["n"] > 0
    assert rep["corp_brier"]["loss"] == pytest.approx(a["brier"])


# ── inference ─────────────────────────────────────────────────────────────────

def _panel(effect, wave_sd, seed=0):
    """Two forecasters on 60 countries x 26 years, with a common yearly shock to the onset rate."""
    rng = np.random.default_rng(seed)
    labels, fa, fb = {}, {}, {}
    for yr in range(2000, 2026):
        shock = rng.normal(0, wave_sd)
        for c in range(60):
            base = -3 + shock
            y = int(rng.random() < 1 / (1 + math.exp(-base)))
            k = (f"C{c}", yr, "default")
            labels[k] = y
            fb[k] = 0.05
            fa[k] = float(np.clip(0.05 + effect * (y - 0.05), 0.001, 0.999))
    return labels, fa, fb


def test_compare_detects_a_better_forecaster():
    labels, fa, fb = _panel(0.3, 0.3)
    c = sc.compare(fa, fb, labels, buffer=0)
    assert c["mean_gain"] > 0 and c["t_twoway"] > 3 and c["panel_dm"]["t"] > 3


def test_waves_widen_the_standard_errors():
    labels, _, fb = _panel(0.0, 1.5, seed=2)
    fa = {k: 0.15 for k in fb}                    # the loss gap depends only on the outcome
    c = sc.compare(fa, fb, labels, buffer=0)
    keys = sorted(labels)
    y = np.array([labels[k] for k in keys])
    d = sc.loss([fb[k] for k in keys], y) - sc.loss([fa[k] for k in keys], y)
    iid = d.std(ddof=1) / math.sqrt(len(d))
    assert c["se_twoway"] > 1.5 * iid and c["panel_dm"]["se"] > 1.5 * iid


def test_newey_west_matches_iid_for_white_noise():
    x = np.random.default_rng(0).normal(size=4000)
    assert sc.newey_west_var(x, 0) == pytest.approx(x.var() / len(x))


# ── recalibration, pooling ────────────────────────────────────────────────────

def test_recalibration_has_no_lookahead_and_helps_a_biased_model():
    labels = sc.load_labels()
    rng = np.random.default_rng(2)
    f = {k: float(np.clip(0.25 + 0.3 * v + rng.normal(0, 0.05), 0.01, 0.99)) for k, v in labels.items()}
    r = sc.recalibrate(f, labels)
    k = next(k for k, v in labels.items() if v and k[1] == 2015)
    flipped = {**labels, k: 0}
    assert sc.recalibrate(f, flipped)[k] == pytest.approx(r[k])
    late = [x for x in sc.targets(labels) if x[1] >= 2010]
    y = [labels[x] for x in late]
    assert sc.log_score([r[x] for x in late], y) > sc.log_score([f[x] for x in late], y)


def test_pool_averages_log_odds():
    k = ("AA", 2010, "coup")
    assert sc.pool([{k: 0.2}, {k: 0.2}])[k] == pytest.approx(0.2)
    assert sc.pool([{k: 0.1}, {k: 0.9}])[k] == pytest.approx(0.5)
    assert sc.pool([{k: 0.1}, {("BB", 2010, "coup"): 0.5}]) == {}
