"""Sharp deterrence for a bounded paired audit. See docs/research/ec27/paper.tex.

A draw D in [-bound,bound] has mean b + a*x, where x in [0,cap] is the
backtest advantage, a is the share exposed by the intervention, and b is
the honest score gap. The action changes the mean, not the honest offset.
Budget P and benefit beta are separate from the statistical calculation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import binom


@dataclass(frozen=True)
class CountAudit:
    n: int
    threshold: int
    at_threshold: float
    size: float
    local: float
    full: float

    @property
    def slope(self) -> float:
        return min(self.local, self.full)

    def power(self, p):
        return binom.sf(self.threshold, self.n, p) + self.at_threshold * binom.pmf(self.threshold, self.n, p)

    def expected_fine_share(self, observations, bound: float) -> float:
        """Integrate out the coin flips with a Poisson-binomial recursion."""
        x = np.asarray(observations, float)
        if (x.shape != (self.n,) or not np.isfinite(x).all() or not 0 < bound < math.inf
                or np.any(abs(x) > bound)):
            raise ValueError("expected n finite observations within the declared bound")
        mass = np.zeros(self.n + 1)
        mass[0] = 1
        for i, p in enumerate(0.5 + x / (2 * bound)):
            mass[1:i + 2] = mass[1:i + 2] * (1 - p) + mass[:i + 1] * p
            mass[0] *= 1 - p
        return float(mass[self.threshold + 1:].sum() + self.at_threshold * mass[self.threshold])


def _check(n, bound, lo, hi, cap, exposed, alpha):
    if (not isinstance(n, int) or n < 1 or not 0 < bound < math.inf or not 0 < cap < math.inf
            or not 0 < alpha < 1 or not 0 <= exposed <= 1
            or not -bound < lo <= hi or not hi + exposed * cap <= bound):
        raise ValueError("invalid experiment or infeasible mean range")


def optimal_audit(n: int, bound: float, offset: float, cap: float, exposed: float = 1.,
                  alpha: float = .05) -> CountAudit:
    """Maximise the worst incremental rejection probability per unit of premium.

    The size is chosen *up to* alpha. Each threshold segment is affine in
    the boundary randomisation. Only its ends and a crossing can maximise
    the lower envelope of local and full-deviation deterrence.
    """
    _check(n, bound, offset, offset, cap, exposed, alpha)
    p = .5 + offset / (2 * bound)
    rate = exposed / (2 * bound)
    q = min(1., p + rate * cap)
    k = np.arange(n + 1)
    size = binom.sf(k, n, p)
    mass = binom.pmf(k, n, p)
    local = n * rate * binom.pmf(k, n - 1, p)
    full = (binom.sf(k, n, q) - size) / cap
    dl = mass * (k - n * p) * rate / (p * (1 - p))
    df = (binom.pmf(k, n, q) - mass) / cap
    slack = np.maximum(0., alpha - size)
    upper = np.divide(slack, mass, out=np.ones_like(size), where=mass > slack)
    cross = np.divide(full - local, dl - df, out=np.zeros_like(size), where=dl != df)
    mix = np.stack([np.zeros_like(size), upper, np.clip(cross, 0, upper)])
    value = np.minimum(local + mix * dl, full + mix * df)
    value[:, size > alpha] = -np.inf
    i, j = np.unravel_index(value.argmax(), value.shape)
    r = float(mix[i, j])
    return CountAudit(n, int(j), r, float(size[j] + r * mass[j]),
                      float(local[j] + r * dl[j]), float(full[j] + r * df[j]))


def offset_frontier(width: float, cap: float, exposed: float = 1., alpha: float = .05) -> float:
    """Upper bound for all n and sharp limit for unknown common offset."""
    if not (0 <= width < math.inf and 0 < cap < math.inf and 0 <= exposed <= 1 and 0 < alpha < 1):
        raise ValueError("invalid width, cap, exposure or size")
    if exposed == 0:
        return 0.
    return exposed * min(alpha / width if width else math.inf, 1 / (width + exposed * cap))


def ramp(n: int, bound: float, lo: float, hi: float, cap: float, pad: float,
         exposed: float = 1., alpha: float = .05) -> dict:
    """Finite-sample feasible ramp and guaranteed slope for an offset interval.

    Charge fraction clip(rate * (sample_mean - start), 0, 1) after
    independent rounding to +/-bound. The lower bound is uniform over
    offsets and all positive deviations. See the Bernstein derivative proof.
    """
    _check(n, bound, lo, hi, cap, exposed, alpha)
    if not 0 < pad < math.inf:
        raise ValueError("pad must be positive")
    width = hi - lo
    rate = min(alpha / (width + pad + bound / (2 * math.sqrt(n))),
               1 / (width + exposed * cap + 2 * pad))
    # A finite difference is linear if both grid points are inside the ramp.
    radius = pad - 2 * bound / n
    tail = 1. if radius <= 0 else min(1., 2 * math.exp(-(n - 1) * (radius / bound)**2 / 2))
    return {"start": lo - pad, "rate": rate, "guarantee": exposed * rate * (1 - tail),
            "limit": offset_frontier(width, cap, exposed, alpha)}
