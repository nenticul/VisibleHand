"""Independent finite searches. No simulated outcomes or asymptotic tolerances."""
from itertools import product
from math import comb

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from crisisbench.analysis import audit, portfolio


def test_random_proper_scores_and_observational_equivalence():
    rng = np.random.default_rng(411)
    reports = np.linspace(0, 1, 21)
    for _ in range(25):
        # A convex piecewise-linear potential is the maximum of affine functions.
        # Use each active line as a supporting payoff, with optional strict curvature.
        slopes, intercepts = rng.normal(size=(2, 8))
        active = (reports[:, None]*slopes + intercepts).argmax(axis=1)
        y = np.array([0., 1.])
        weak = slopes[active, None]*y + intercepts[active, None]
        strict = weak - rng.uniform(.1, 2.)*(reports[:, None]-y)**2
        for score in (weak, strict):
            expected = (1-reports[:, None])*score[:, 0] + reports[:, None]*score[:, 1]
            assert np.all(expected.max(axis=1) <= expected.diagonal()+1e-12)
            increments = np.diff(score, axis=0)*[-1, 1]
            assert np.all(increments >= 0)
            if score is strict:
                assert np.all(increments > 0)
        r = rng.uniform(.01, .99)
        joint = np.array([[r/2, 0.], [(1-r)/2, (1-r)/2], [0., r/2]])
        assert np.allclose(joint[:, 1]/joint.sum(axis=1), [.0, .5, 1.])
        observed = (joint*strict[[0, 10, 20]]).sum()
        assert observed > strict[10].mean()  # recall, versus zero gain with advance revelation


def mass(n, z):
    p = (1 + z) / 2
    return np.array([comb(n, j) * p**j * (1-p)**(n-j) for j in range(n+1)])


def constraints(n, lo, hi, cap, a):
    """Columns are unconstrained payments at every count, including nonmonotone tests."""
    slopes = []
    for z in (lo, hi):
        t = mass(n-1, z)
        slopes.extend([a*n/2 * (np.r_[0, t] - np.r_[t, 0]),
                       (mass(n, z+a*cap) - mass(n, z)) / cap])
    return mass(n, hi), np.array(slopes)


def exact(size, slopes, alpha):
    # For n<=2, power is quadratic. A nonnegative guaranteed slope forces
    # monotonicity on [lo,hi], and secants are affine in origin and length.
    # For a singleton null, the local/full LP is also an independent upper bound.
    lp = linprog(np.r_[np.zeros(len(size)), -1.],
                 A_ub=np.vstack([np.r_[size, 0.], np.c_[-slopes, np.ones(len(slopes))]]),
                 b_ub=np.r_[alpha, np.zeros(len(slopes))],
                 bounds=[(0, 1)]*len(size) + [(0, None)])
    assert lp.success
    return -lp.fun


def test_known_gap_against_unrestricted_count_contracts():
    rng = np.random.default_rng(873)
    for n in range(1, 6):
        grid = np.array(list(product(np.arange(6)/5, repeat=n+1)))
        for _ in range(5):
            z, cap, a, alpha, price = rng.uniform([-.8,.1,.2,.02,.1], [.25,.7,1.,.98,5.])
            size, slopes = constraints(n, z, z, cap, a)
            rule = audit.optimal_audit(n, 1., z, cap, a, alpha)
            value = exact(size, slopes, alpha)
            assert rule.slope == pytest.approx(value, abs=1e-9)
            ok = grid[grid @ size <= alpha]
            best = (ok @ slopes.T).min(axis=1).max()
            assert best <= value + 1e-10
            # Rounding just the optimal tie payment down by 1/5 stays feasible.
            assert value - best <= abs(slopes[:, rule.threshold]).max()/5 + 1e-10
            assert min(1., price*best) <= min(1., price*rule.slope) + 1e-10


@pytest.mark.parametrize("n", [1, 2])
def test_interval_ramp_against_exhaustive_contracts_and_continuous_optimum(n):
    rng = np.random.default_rng(205+n)
    grid = np.array(list(product(np.arange(21)/20, repeat=n+1)))
    for _ in range(12):
        lo, hi, cap, a, alpha = rng.uniform([-.8,-.1,.1,.1,.03], [-.2,.3,.7,1.,.9])
        size, slopes = constraints(n, lo, hi, cap, a)
        optimum = exact(size, slopes, alpha)
        feasible = grid[grid @ size <= alpha]
        lattice = (feasible @ slopes.T).min(axis=1).max()
        ramp = audit.ramp(n, 1., lo, hi, cap, .3, a, alpha)
        fine = np.clip(ramp["rate"]*(np.linspace(-1., 1., n+1)-ramp["start"]), 0., 1.)
        assert size @ fine <= alpha + 1e-12
        actual = (slopes @ fine).min()
        assert ramp["guarantee"] <= actual + 1e-12
        assert max(lattice, actual) <= optimum + 1e-9
        # The lattice includes the componentwise floor of an optimal LP solution.
        assert optimum-lattice <= abs(slopes).sum(axis=1).max()/20 + 1e-9
        assert optimum <= ramp["limit"] + 1e-9
        lower = portfolio.threshold(n, 1./a, lo/a, hi/a, cap, alpha)["slope"]
        assert lower <= optimum + 1e-9
        if n == 1:
            assert lower == pytest.approx(optimum)


def test_positive_finite_ramp_bound_and_support_endpoint():
    for n in (6, 12, 30):
        r = audit.ramp(n, 1., -.4, .4, .6, 1., 1., .3)
        assert r["guarantee"] > 0
        fine = np.clip(r["rate"]*(np.linspace(-1, 1, n+1)-r["start"]), 0, 1)
        for z in np.linspace(-.4, .4, 17):
            assert mass(n, z) @ fine <= .3 + 1e-12
            for x in np.linspace(.001, .6, 11):
                assert (mass(n, z+x) - mass(n, z)) @ fine >= r["guarantee"]*x - 1e-12
        # Duplicate coordinates admit exactly the scalar experiment even at q=1.
        size, slopes = constraints(n, 0., 0., 1., 1.)
        value = exact(size, slopes, .3)
        assert portfolio.threshold(n, 1., 0., 0., 1., .3)["slope"] == pytest.approx(value)
        assert portfolio.directional_upper(n, 1., [0.,0.], [1.,1.], 1., .3) == pytest.approx(value)


def test_projected_left_endpoint_is_feasible():
    for n in (1, 2, 5):
        size, slopes = constraints(n, -1., -1., 1., 1.)
        rule = portfolio.threshold(n, 1., -1., -1., 1., .05)
        assert rule["slope"] == pytest.approx(exact(size, slopes, .05))


def test_random_polygons_against_signed_angles_and_channel_allocations():
    rng = np.random.default_rng(1098)
    theta = np.linspace(-np.pi, np.pi, 16385)
    angles = np.stack([np.cos(theta), np.sin(theta)])
    shares = np.linspace(0, 1, 8193)
    for _ in range(12):
        b = rng.uniform(-.12, .12, (6, 2))
        v = rng.uniform(.25, 1., (2, 2))
        radius, cap, alpha, price = rng.uniform([0., .05, .02, .02], [.03, .4, .8, 1.])
        ans = portfolio.design(b, v, radius, cap, alpha)
        box = radius*np.array(list(product([-1, 1], repeat=2)))
        padded = (b[:, None] + box).reshape(-1, 2)
        diff = (padded[:, None] - padded).reshape(-1, 2)
        edges = ConvexHull(diff).equations
        directions = shares[:, None]*v[0] + (1-shares[:, None])*v[1]
        # Along each ray, find the first facet hit. No LP calls for either grid.
        primal = 1 / ((directions @ edges[:, :2].T) / -edges[:, 2]).max(axis=1).min()
        responses = (v @ angles).min(axis=0)
        ok = responses > 0
        dual = (np.ptp(padded @ angles[:, ok], axis=0)/responses[ok]).min()
        assert primal - 1e-9 <= ans["width"] <= dual + 1e-9
        assert dual-primal < .002
        def weight(width):
            return min(1., price*alpha/width, price/(cap+width))
        got = min(1., price*ans["slope"])
        assert weight(dual)-1e-9 <= got <= weight(primal)+1e-9
