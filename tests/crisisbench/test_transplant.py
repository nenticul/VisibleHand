"""Identity transplants: the estimator recovers a known memory effect and nothing more."""

import numpy as np

from crisisbench.analysis import transplant as tp
from scripts.research import transplant_simulation as sim


def test_two_way_residualise_removes_both_effects():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 30, 2000), rng.integers(0, 20, 2000)
    v = rng.normal(size=30)[a] + rng.normal(size=20)[b]
    assert np.abs(tp.two_way_residualise(v, a, b)).max() < 1e-6


def test_lambda_recovered_when_labels_are_randomised():
    rng = np.random.default_rng(1)
    n_e, n_l, K = 600, 40, 4
    ev = np.repeat(np.arange(n_e), K)
    lab = rng.integers(0, n_l, len(ev))
    y_lab = rng.integers(0, 2, len(ev))
    v_lab = np.exp(rng.normal(0, 0.5, len(ev)))
    rho = rng.uniform(0, 0.6, n_e)
    f = rng.normal(size=n_e)[ev] + rng.normal(size=n_l)[lab] \
        + (1 - rho[ev]) * (0.3 + 0.5 * v_lab) * (2 * y_lab - 1) + rng.normal(0, 0.2, len(ev))
    fit = tp.fit(f, ev, lab, rho, y_lab, v_lab, ev % 50)
    assert np.allclose(fit.lam_at(np.array([0.5, 1.0, 2.0])), [0.55, 0.8, 1.3], atol=0.06)


def test_no_memory_no_premium_and_bound_ordered():
    r = sim.simulate(np.random.default_rng(2), kappa=0.0)
    assert abs(r["point"]) < 0.01 and r["low"] <= r["point"] <= r["high"]


def test_transplant_beats_naive_and_tracks_the_true_premium():
    r = sim.simulate(np.random.default_rng(3), kappa=1.0)
    assert r["true"] > 0.05                      # memory matters in this world
    assert abs(r["point"] - r["true"]) < 0.25 * r["true"]
    assert r["low"] <= r["true"] <= r["high"]
