"""Attacks on the public alphabet and exact checks on small assignments."""
from itertools import permutations, product

import numpy as np
import pytest

from crisisbench.analysis.profile_audit import oracle
from crisisbench.labels.schema import CRISIS_TYPES
from crisisbench.transforms import profiles as p


def panel():
    rng = np.random.default_rng(411)
    return {(f"secret{i}", year): {name: rng.normal() for axis in p.AXES for name, _ in axis}
            for i in range(80) for year in range(2000, 2026)}


def test_exact_assignment_by_exhaustion():
    rng = np.random.default_rng(930)
    for _ in range(6):
        x = rng.uniform(size=(6, 2))
        ref = p.centres((3, 1))
        cost = lambda a: np.sum((x-ref[list(a)])**2)
        optimum = min(map(cost, set(permutations([0, 0, 1, 1, 2, 2]))))
        assert cost(p.assign(x, (3, 1))) == pytest.approx(optimum)


def test_prompts_need_no_panel_or_case_specific_metadata():
    prompts = p.public_prompts()
    assert len(set(prompts)) == len(prompts) == 8
    data = panel()
    m, _ = p.encode(data)
    assert all("secret" not in msg and "2001" not in msg for msg in prompts)
    assert len(set(prompts[m[c]] for c in m)) == 8
    for j in range(8):
        for year in range(2000, 2026):
            assert sum(v == j and y == year for (_, y), v in m.items()) == 10
    # Change every value in the final year, reverse order and add side fields.
    for (_, y), row in data.items():
        row["country"] = "not for release"
        if y == 2025:
            row.update({name: None for ax in p.AXES for name, _ in ax})
    new, _ = p.encode(dict(reversed(data.items())))
    assert all(m[key] == new[key] for key in m if key[1] < 2025)
    assert p.public_prompts() == prompts


def test_identification_ceiling_and_selection_counterexample():
    m, _ = p.encode(panel())
    risk = p.audit(m)
    assert risk["pair"]["max_posterior"] == pytest.approx(1/260)
    assert risk["year"]["max_posterior"] == pytest.approx(1/26)
    assert risk["country"]["max_posterior"] <= .1
    selected = {c: j for c, j in m.items() if c[1] == 2024}
    assert p.audit(selected)["country"]["max_posterior"] == pytest.approx(.1)
    # A selectively sampled unique case destroys all of the uniform-prior bounds.
    cell = next(iter(m))
    assert p.audit({cell: m[cell]})["pair"]["max_posterior"] == 1
    protected = p.audit(m, odds=9)
    assert protected["year"]["max_posterior"] == pytest.approx(1/26)
    assert protected["pair"]["max_posterior"] == pytest.approx(9/16/260)
    assert protected["country"]["max_posterior"] <= 9/160


@pytest.mark.parametrize("odds", [1, 3, 9])
def test_randomised_response_all_draws(monkeypatch, odds):
    k = 8
    channel = p.channel_matrix(k, odds)
    for j in range(k):
        mass = np.zeros(k)
        for draw in range(k+odds-1):
            def fake(limit):
                assert limit == k+odds-1
                return draw
            monkeypatch.setattr(p.secrets, "randbelow", fake)
            mass[p.randomise(j, k, odds)] += 1
        np.testing.assert_allclose(mass/mass.sum(), channel[j])
    assert np.max(channel.max(axis=0)/channel.min(axis=0)) == pytest.approx(odds)


def test_oracle_dominates_every_static_forecast_on_grid():
    grid = (1, 2)
    m = {("A", 2000): 0, ("B", 2000): 0, ("C", 2000): 1, ("D", 2000): 1}
    y = {(*cell, "default"): int(cell[0] != "A") for cell in m}
    for odds in (None, 1, 3):
        opt = oracle(m, y, grid, odds)
        q = p.channel_matrix(2, odds)
        for probs in product([.001, .25, .5, .75, .999], repeat=2):
            s = sum(q[m[c]] @ np.log(probs if y[(*c, "default")] else 1-np.array(probs))
                    for c in m)/len(m)
            assert s <= opt["max_mean_log_score"] + 1e-12
        if odds == 1:
            assert opt["gain_over_type_only_oracle"] == pytest.approx(0.)
        if odds is None:
            assert opt["max_mean_log_score"] == pytest.approx((np.log(.5)+np.log(.999))/2)


def test_expand_and_fail_closed():
    m, _ = p.encode(panel())
    answers = [dict.fromkeys(CRISIS_TYPES, j/8) for j in range(8)]
    f = p.expand(m, answers)
    assert len(f) == 2080*6
    assert all(f[(*key, "coup")] == j/8 for key, j in m.items())
    answers[1]["coup"] = np.nan
    with pytest.raises(ValueError):
        p.expand(m, answers)
    with pytest.raises(ValueError):
        p.expand(m, answers[:-1])
    with pytest.raises(ValueError):
        p.assign(np.zeros((79, 2)))
    with pytest.raises(ValueError):
        p.randomise(1, 8, 0)
    data = panel()
    del data["secret1", 2000]
    with pytest.raises(ValueError):
        p.encode(data)


def test_evaluation_counts_rare_onsets_separately():
    from crisisbench.analysis.profile_audit import evaluate
    data = panel()
    rng = np.random.default_rng(411)
    labels = {(*cell, kind): int(rng.random() < .02) for cell in data for kind in CRISIS_TYPES}
    for cell in data:
        labels[(*cell, "coup")] = int(cell == ("secret1", 2010))
    result = evaluate(data, labels, grids=(p.DEFAULT,))
    row = result["grids"]["4x2"]
    assert row["known_onset_by_type"]["coup"]["pair"]["max_posterior"] == 1.
    assert row["full_panel"]["min_class"] == 260
    assert row["coded_vs_type_only"]["n"] == result["scored"]
    assert row["static_oracle"]["gain_over_type_only_oracle"] >= 0
    assert row["odds_9"]["static_oracle"]["max_mean_log_score"] <= row["static_oracle"]["max_mean_log_score"]
