"""Item 19: the developer's reply, the optimal weight, and forward e-values."""
import math

import numpy as np
import pytest
from scipy.stats import norm

from crisisbench.analysis import mechanism as m

RNG = np.random.default_rng(19)


def _grid_reply(w, curve, beta, P, pi_max, n=200001):
    pis = np.linspace(0, pi_max, n)
    u = beta * w * pis - P * curve(pis)
    return float(u.max())


@pytest.mark.parametrize("kind", ["normal", "empirical"])
def test_reply_matches_grid(kind):
    for _ in range(200):
        pi_max = RNG.uniform(0.01, 0.1)
        if kind == "normal":
            curve = m.PowerCurve.normal(RNG.uniform(0.002, 0.05))
        else:
            xs = np.sort(RNG.uniform(0, pi_max, 6))
            curve = m.PowerCurve.empirical(zip(xs, np.sort(RNG.uniform(0.05, 1, 6))))
        w, P = RNG.uniform(0, 1), 10 ** RNG.uniform(-3, 0)
        p = m.best_premium(w, curve, 1.0, P, pi_max)
        u = float(m.payoff(p, w, curve, 1.0, P))
        assert u >= _grid_reply(w, curve, 1.0, P, pi_max) - 1e-9


def test_band_rises_with_weight_and_falls_with_audit_size():
    for P in (0.005, 0.02, 0.05):
        for se in (0.005, 0.01, 0.02):
            c = m.PowerCurve.normal(se)
            p = [m.best_premium(w, c, 1.0, P, 0.05) for w in np.linspace(0, 1, 101)]
            assert all(b >= a - 1e-12 for a, b in zip(p, p[1:]))
        for w in (0.3, 0.6, 0.9):
            p = [m.best_premium(w, m.PowerCurve.normal(m.se_at(0.02, 1000, n)), 1.0, P, 0.05)
                 for n in (500, 1000, 2000, 4000, 8000)]
            assert all(b <= a + 1e-12 for a, b in zip(p, p[1:]))


def test_interior_premium_is_below_z_standard_errors():
    """Under a z-test audit, a premium the developer keeps short of full contamination is under z_alpha * se."""
    z = norm.isf(m.ALPHA)
    for _ in range(300):
        se, pi_max = RNG.uniform(0.002, 0.03), 0.2
        c = m.PowerCurve.normal(se)
        p = m.best_premium(RNG.uniform(0, 1), c, 1.0, 10 ** RNG.uniform(-3, 0), pi_max)
        assert p == 0.0 or p == pi_max or p < z * se


def test_flat_curve_leaves_a_band_for_any_penalty():
    """Proposition 6: with pi'(0) = 0 some premium survives every finite penalty."""
    curve = m.PowerCurve.empirical([(0, 0.05), (0.01, 0.05), (0.03, 0.6), (0.05, 1.0)])
    assert m.deterrence_penalty(0.5, curve) == math.inf
    for P in (0.1, 1.0, 100.0):
        assert m.best_premium(0.5, curve, 1.0, P, 0.05) > 0
    assert math.isfinite(m.deterrence_penalty(0.5, m.PowerCurve.normal(0.01)))


def test_optimal_weight_matches_brute_force_and_sits_below_naive():
    for _ in range(25):
        se = RNG.uniform(0.003, 0.03)
        vb, vf = RNG.uniform(1e-6, 2e-5), RNG.uniform(2e-5, 2e-4)
        P = 10 ** RNG.uniform(-3, -0.5)
        c = m.PowerCurve.normal(se)
        r = m.optimal_weight(c, vb, vf, penalty=P)
        bf = m.brute_force(c, vb, vf, penalty=P, n_w=1001, n_pi=4001)
        assert r["rmse_at_w_star"] <= bf["rmse_at_w_star"] * (1 + 1e-3) + 1e-12
        assert abs(r["w_star"] - bf["w_star"]) < 0.01 or abs(r["rmse_at_w_star"] - bf["rmse_at_w_star"]) < 1e-6
        assert r["w_star"] <= r["w_naive"] + 1e-6
        assert r["rmse_at_w_star"] <= min(r["rmse_at_w_naive"], r["rmse_forward_only"]) + 1e-12


def test_better_audit_raises_the_weight_up_to_the_fine_cap():
    """Proposition 7, qualified: w* rises with audit power while the undetectable band binds, then
    settles at min(naive weight, fine cap) however large the audit."""
    for P in (0.005, 0.02):
        rs = [m.optimal_weight(m.PowerCurve.normal(m.se_at(0.02, 1000, n)), 1e-5, 1e-4, penalty=P)
              for n in (250, 1000, 64000)]
        assert rs[1]["w_star"] > rs[0]["w_star"]
        limit = min(rs[-1]["w_naive"], m.fine_cap(P))
        assert rs[-1]["w_star"] == pytest.approx(limit, abs=2e-3)


def test_no_audit_value_when_contamination_is_free():
    """Proposition 5's limit: with no penalty the developer takes pi_max at any w > 0."""
    c = m.PowerCurve.normal(0.01)
    assert m.best_premium(0.2, c, 1.0, 0.0, 0.05) == 0.05


def test_eprocess_controls_error_under_the_null():
    paths, years, alpha = 2000, 30, 0.05
    hits = 0
    for _ in range(paths):
        d = RNG.uniform(-1, 1, years)                # mean 0: no better than the reference
        hits += max(m.eprocess(d, 0.0, 1.0)) >= 1 / alpha
    assert hits / paths <= alpha


def test_eprocess_finds_a_real_gain_and_revokes_a_false_certificate():
    d = list(np.clip(RNG.normal(0.3, 0.3, 25), -1, 1))
    r = m.recertify(d, certified_gain=0.2, bound=1.0)
    assert r["confirm"]["rejected"] and not r["revoke"]["rejected"]
    r = m.recertify(d, certified_gain=0.7, bound=1.0)
    assert r["revoke"]["rejected"]
    with pytest.raises(ValueError):
        m.eprocess([-2.0], 0.0, 1.0)


def test_variance_inputs():
    labels, f = {}, {}
    for c in ("AAA", "BBB", "CCC", "DDD"):
        for t in range(2000, 2012):
            labels[(c, t, "default")] = int(RNG.uniform() < 0.1)
            f[(c, t, "default")] = 0.1
    v = m.mean_score_var(f, labels)
    yearly = m.score_by_year(f, labels)
    assert v > 0 and len(yearly) >= 8
    assert math.isclose(m.forward_var(yearly, 2), np.var(list(yearly.values()), ddof=1) / 2)
    assert m.log_bound() == pytest.approx(math.log(999))
