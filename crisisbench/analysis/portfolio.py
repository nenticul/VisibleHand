"""Audit design with several interventions and endogenous memory channels.

Each row of responses is a vector of changes in expected audit gaps per unit
of historical score gain. The developer can mix rows. Honest gaps range over
the convex hull of 'honest' plus a coordinatewise error box. The two LPs
independently compute a separating contrast and a matching indistinguishable
path. See the multi-intervention theorem in docs/research/ec27/paper.tex.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom

from crisisbench.analysis.audit import offset_frontier, optimal_audit


def _matrix(rows):
    x = np.asarray(rows, dtype=float)
    if x.ndim != 2 or not all(x.shape) or not np.isfinite(x).all():
        raise ValueError("expected a nonempty finite matrix")
    return x


def _lp(c, **constraints):
    res = linprog(c, **constraints, method="highs",
                  options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
    if not res.success:
        raise ArithmeticError(res.message)
    return res


def distance(honest, new):
    """Smallest simultaneous coordinate padding including one external control."""
    b = _matrix(honest)
    target = np.asarray(new, float)
    if target.shape != (b.shape[1],) or not np.isfinite(target).all():
        raise ValueError("invalid transfer vector")
    rows = np.vstack([b.T, -b.T])
    return float(_lp(np.r_[np.zeros(len(b)), 1.],
                     A_ub=np.c_[rows, -np.ones(len(rows))], b_ub=np.r_[target,-target],
                     A_eq=np.r_[np.ones(len(b)), 0.][None,:], b_eq=[1.]).fun)


def span(x):
    """Range of a vector including the reference coordinate zero."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("expected finite gaps")
    return float(max(0., x.max()) - min(0., x.min()))


def directional_upper(n, limit, honest_point, response, cap=.05, alpha=.05):
    """Upper bound over all vector contracts by restricting nature to a line.

    Assumes unrestricted laws over the feasible shared-score difference
    polytope. The line uses one admissible type and one feasible channel mix.
    """
    b, v = np.asarray(honest_point), np.asarray(response)
    if b.shape != v.shape or span(b) >= limit or not math.isfinite(limit):
        raise ValueError("invalid direction or support")
    if span(v) == 0:
        return 0.
    radius = (limit-span(b))/span(v)
    return optimal_audit(n, radius, 0., cap, alpha=alpha).slope


def design(honest, responses, radius=0., cap=.05, alpha=.05):
    """Solve both sides of the width identity. Infinite width is encoded as None."""
    b, v = _matrix(honest), _matrix(responses)
    t, d = b.shape
    m = len(v)
    if v.shape[1] != d or not 0 <= radius < math.inf or not 0 < cap < math.inf or not 0 < alpha < 1:
        raise ValueError("incompatible dimensions, radius, cap or size")
    # Maximize total mass of a response combination in the honest difference set.
    # Variables are two simplex points, channel masses and the difference of box errors.
    eq = np.vstack([np.c_[b.T, -b.T, -v.T, np.eye(d)],
                    np.r_[np.ones(t), np.zeros(t+m+d)],
                    np.r_[np.zeros(t), np.ones(t), np.zeros(m+d)]])
    path = linprog(np.r_[np.zeros(2*t), -np.ones(m), np.zeros(d)],
                   A_eq=eq, b_eq=np.r_[np.zeros(d), 1., 1.],
                   bounds=[(0, None)]*(2*t+m)+[(-2*radius, 2*radius)]*d, method="highs",
                   options={"primal_feasibility_tolerance": 1e-9})
    if path.status == 3:
        mix = _lp(np.zeros(m), A_eq=np.vstack([v.T, np.ones(m)]), b_eq=np.r_[np.zeros(d), 1.])
        if np.max(abs(mix.x @ v)) > 1e-10:
            raise ArithmeticError("could not verify blind mixture")
        return {"width": None, "slope": 0., "contrast": None, "mixture": mix.x.tolist()}
    if not path.success:
        raise ArithmeticError(path.message)
    # Minimize the range of q'b subject to each projected response being at least one.
    # Use pairwise differences so that no location normalization is needed.
    diff = (b[:, None, :] - b[None, :, :]).reshape(-1, d)
    A = np.vstack([np.c_[diff, -diff, -np.ones(len(diff))],
                   np.c_[-v, v, np.zeros(m)]])
    rhs = np.r_[np.zeros(len(diff)), -np.ones(m)]
    cost = np.r_[np.full(2*d, 2*radius), 1.]
    dual = _lp(cost, A_ub=A, b_ub=rhs)
    # Select a minimum-norm contrast on the optimal face to limit sampling noise.
    thin = _lp(np.r_[np.ones(2*d), 0.], A_ub=np.vstack([A, cost]), b_ub=np.r_[rhs, dual.fun])
    q = thin.x[:d] - thin.x[d:2*d]
    if np.min(v @ q) < 1 - 1e-7:
        raise ArithmeticError("unprotected response")
    q /= np.min(v @ q)
    margin = radius * abs(q).sum()
    low, high = float(np.min(b @ q)-margin), float(np.max(b @ q)+margin)
    width = high-low
    if not math.isclose(width, -path.fun, abs_tol=1e-8, rel_tol=1e-7):
        raise ArithmeticError("path and contrast disagree")
    masses = path.x[2*t:2*t+m]
    return {"width": width, "slope": offset_frontier(width, cap, alpha=alpha),
            "contrast": q.tolist(), "low": low, "high": high,
            "mixture": (masses/masses.sum()).tolist() if masses.sum() > 1e-12 else None,
            "path_width": -float(path.fun)}


def threshold(n, bound, low, high, cap=.05, alpha=.05):
    """Best rounded upper threshold for a projected experiment with unknown offset.

    Worst slope for this family is the smallest of four endpoint slopes.
    The returned slope is achievable, without asserting finite-sample
    optimality among other tests for an interval of honest offsets.
    """
    if (not isinstance(n, int) or n < 1 or not 0 < bound < math.inf
            or not 0 < cap < math.inf or not -bound <= low <= high
            or high+cap > bound or not 0 < alpha < 1):
        raise ValueError("invalid projected experiment")
    k = np.arange(n+1)
    rate = .5 / bound
    p_hi = .5 + high*rate
    size, mass = binom.sf(k, n, p_hi), binom.pmf(k, n, p_hi)
    slack = np.maximum(0., alpha-size)
    upper = np.divide(slack, mass, out=np.ones_like(size), where=mass > slack)
    intercepts, slopes = [], []
    for b in (low, high):
        p = .5 + b*rate
        end = min(1., p + cap*rate)
        pmf = binom.pmf(k, n, p)
        intercepts.extend([n*rate*binom.pmf(k, n-1, p), (binom.sf(k,n,end)-binom.sf(k,n,p))/cap])
        # Bernstein differences also apply to a projected null at the left endpoint.
        derivative = (rate*pmf*(k-n*p)/(p*(1-p)) if p > 0 else
                      n*rate*(binom.pmf(k-1,n-1,p) - binom.pmf(k,n-1,p)))
        slopes.extend([derivative, (binom.pmf(k,n,end)-pmf)/cap])
    a, d = np.asarray(intercepts), np.asarray(slopes)
    candidates = [np.zeros_like(upper), upper]
    for i in range(len(a)):
        for j in range(i):
            r = np.divide(a[j]-a[i], d[i]-d[j], out=np.zeros_like(size), where=d[i] != d[j])
            candidates.append(np.clip(r, 0., upper))
    best = None
    for r in candidates:
        values = np.min(a + d*r, axis=0)
        values[size > alpha] = -np.inf
        idx = int(values.argmax())
        if best is None or values[idx] > best["slope"]:
            best = {"slope": float(values[idx]), "threshold": idx, "tie": float(r[idx]),
                    "size": float(size[idx]+r[idx]*mass[idx])}
    return best
