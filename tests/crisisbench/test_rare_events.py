"""Independent enumeration of the onset probabilities and leakage budgets."""
import itertools
import math

import numpy as np
import pytest

from crisisbench.analysis import rare_events as r


def _vectors(n, k):
    for selected in itertools.combinations(range(n), k):
        yield tuple(int(j in selected) for j in range(n))


def _mass(p, y):
    return math.prod(a if b else 1-a for a, b in zip(p, y))


@pytest.mark.parametrize("k", range(6))
def test_exact_conditioning_and_expected_ratio(k):
    p = [.51, .15, .41, .99, .003]
    q = [.12, .09, .31, .06, .25]
    sets = list(_vectors(5, k))
    den = sum(_mass(p, y) for y in sets)
    null = sum(_mass(q, y) for y in sets)
    expectation = 0.
    for y in sets:
        lp, lq = (r.conditional_log_score(a, y) for a in (p, q))
        assert math.exp(lp) == pytest.approx(_mass(p, y)/den)
        expectation += _mass(q, y)/null * math.exp(lp-lq)
    assert expectation == pytest.approx(1.)


def test_common_odds_shift_and_extreme_probabilities():
    p = np.array([.01, .1, .2, .7])
    y = [1, 0, 0, 1]
    assert r.conditional_log_score(p, y) == pytest.approx(
        r.conditional_log_score(3*p/(1+2*p), y))
    assert r.conditional_log_score([0, 1], [1, 0]) == pytest.approx(-math.log(1+999**2))
    assert r.conditional_log_score([.1]*80, [1]*40+[0]*40) == pytest.approx(-math.log(math.comb(80, 40)))


def test_annual_mixture_perfectly_dependent_types():
    # The exact same event happens for both types. Multiplying their ratios
    # would inflate the null expectation. An arithmetic average preserves one.
    kinds = ("coup", "default")
    expectation = 0.
    for case in ("A", "B"):
        y = {(c, 2010, t): int(c == case) for c in "AB" for t in kinds}
        p = {i: .8 if i[0] == "A" else .2 for i in y}
        out = r.evaluate(y, p, dict.fromkeys(y, .1), cutoff=2009, kinds=kinds)
        expectation += .5*math.exp(out["full"]["log_e"])
        assert out["minima"][-1]["log_e"] == pytest.approx(out["full"]["log_e"])
    assert expectation == pytest.approx(1.)


def test_global_budget_matches_brute_force_with_late_year_held_fixed():
    kinds = ("coup", "default")
    keys = [(c, t, u) for t in (2010, 2013, 2016) for u in kinds for c in "ABC"]
    y = dict(zip(keys, [0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0]))
    rng = np.random.default_rng(16)
    p = dict(zip(keys, rng.uniform(.01, .9, len(keys))))
    q = dict(zip(keys, rng.uniform(.01, .9, len(keys))))
    out = r.evaluate(y, p, q, cutoff=2013, budget=3, kinds=kinds)
    assert out["post"]["cells"] == 6
    assert out["eligible_for_changes"] == 12
    best = np.full(3, np.inf)
    for b in range(4):
        for changed in itertools.combinations(keys[:12], b):
            v = p.copy()
            for i in changed:
                v[i] = .001 if y[i] else .999
            gains, loc, log_e = 0., 0., 0.
            for t in (2010, 2013, 2016):
                factors = []
                for u in kinds:
                    ix = [(c, t, u) for c in "ABC"]
                    outcomes = [y[i] for i in ix]
                    a, d = ([f[i] for i in ix] for f in (v, q))
                    ratio = _mass(a, outcomes)/_mass(d, outcomes)
                    gains += math.log(ratio)
                    norm = [sum(_mass(f, s) for s in _vectors(3, sum(outcomes))) for f in (a, d)]
                    factors.append(ratio*norm[1]/norm[0])
                    loc += math.log(factors[-1])
                log_e += math.log(sum(factors)/2)
            best = np.minimum(best, [gains, loc, log_e])
        row = out["minima"][b]
        assert [row["total_gain"], row["location_gain"], row["log_e"]] == pytest.approx(best)


def test_buffer_before_window_zero_events_and_empty_post():
    y = {("A", 2004, "coup"): 1, ("A", 2005, "coup"): 0, ("B", 2005, "coup"): 0}
    out = r.evaluate(y, {("B", 2005, "coup"): .1}, dict.fromkeys(y, .2), cutoff=2005)
    assert out["full"]["cells"] == 1
    assert out["full"]["location_gain"] == 0
    assert out["full"]["count_gain"] == pytest.approx(math.log(.9/.8))
    assert out["minima"][-1]["log_e"] == pytest.approx(0.)
    assert out["post"]["available"] is False
    assert "log_e" not in out["post"]


def test_reject_incomplete_or_invalid_pairs():
    y = {("A", 2010, "coup"): 1}
    with pytest.raises(ValueError, match="incomplete"):
        r.evaluate(y, {}, y, cutoff=2009)
    for bad in (float("nan"), -.1, 1.1):
        with pytest.raises(ValueError):
            r.evaluate(y, y, dict.fromkeys(y, bad), cutoff=2010)
    for kwargs in ({"budget": -1}, {"kinds": ("coup", "coup")}, {"start": 2011}):
        with pytest.raises(ValueError):
            r.evaluate(y, y, y, cutoff=2009, **kwargs)
    with pytest.raises(ValueError):
        r.conditional_log_score([.4], [2])


def test_grouped_dossier_and_diffuse_break_even():
    labels = {("A", 2010, "coup"): 1, ("A", 2010, "default"): 0}
    p = {i: .6 if y else .4 for i, y in labels.items()}
    q = dict.fromkeys(labels, .5)
    stats = r.evaluate(labels, p, q, cutoff=2010)["dossier_sensitivity"]
    assert stats["eligible_dossiers"] == 1
    assert stats["all_dossiers_break_even_odds_factor"] == pytest.approx(1.5)
    weak, strong, arbitrary = stats["scenarios"]
    assert weak["dossiers_to_erase_lead"] is None
    assert strong["dossiers_to_erase_lead"] == 1
    assert strong["worst_total_gain"] == pytest.approx(2*math.log((.6/1.4)/.5))
    assert arbitrary["worst_total_gain"] == pytest.approx(2*math.log(.001/.5))
    assert not r.evaluate(labels, p, q, cutoff=2009)["dossier_sensitivity"]["available"]


def test_late_gain_cannot_be_erased_by_early_case_at_floor():
    y = {("A", 2010, "coup"): 1, ("B", 2011, "coup"): 1}
    p = {i: float(i[0] == "B") for i in y}
    out = r.evaluate(y, p, dict.fromkeys(y, 0.), cutoff=2010)
    assert out["dossier_sensitivity"]["all_dossiers_break_even_odds_factor"] is None
    assert out["minima"][-1]["total_gain"] == pytest.approx(math.log(999))
