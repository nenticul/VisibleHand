"""Certification mechanism (backlog item 19; Propositions 6 and 7 of the design doc).

The model. A developer chooses its memory premium Pi in [0, Pi_max]. A regulator certifies on
w * B + (1 - w) * F, where the backtest score B = Sigma + Pi + noise and the forward score
F = Sigma + noise. It audits the backtest with a memory test that detects a premium Pi with
probability pi_n(Pi) on n events, and imposes a penalty P on detection. The developer's payoff is
beta * (w * B + (1 - w) * F) - P * pi_n(Pi); only the terms in Pi matter, so it maximises

    U(Pi) = beta * w * Pi - P * pi_n(Pi).

The regulator picks w to minimise the mean squared error of the certified score as an estimate of
Sigma, given the developer's reply Pi*(w):

    MSE(w) = w^2 (Pi*(w)^2 + var_b) + (1 - w)^2 var_f + 2 w (1 - w) cov.

Everything is in the units of the score (mean log score per cell); only P / beta matters.

Power curves:
- `PowerCurve.normal(se)`: a one-sided z-test of Pi > 0 whose estimate has standard error se, the
  form of the item-18 estimators. `se_at(n)` scales a measured se to another audit size.
- `PowerCurve.empirical(points)`: measured (Pi, power) pairs, e.g. from the identification
  simulation, made monotone and interpolated linearly.

The developer's reply is exact for both: for the normal curve the first-order condition has a closed
form; for a piecewise-linear curve U is piecewise linear, so its maximum is at a knot.

Forward recertification: e-values that bet on the yearly mean score difference as outcomes arrive
(Henzi & Ziegel 2022; Choe & Ramdas; Waudby-Smith & Ramdas 2024). By Ville's inequality the chance
that an e-process under the null ever reaches 1/alpha is at most alpha, so the forward run can be
checked every year without a multiple-testing penalty.

    python -m crisisbench.analysis.mechanism --identification <runs>/<model>/identification.json \
        --var-b 1e-5 --var-f 4e-5 --penalty 0.05
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.stats import norm

from crisisbench.analysis import scoring

ALPHA = 0.05
PI_MAX = 0.05     # mean log score per cell; perfect recall scores about 0, the best baselines about -0.07


# ── audit power ───────────────────────────────────────────────────────────────

@dataclass
class PowerCurve:
    """pi(Pi): the chance the audit flags a premium Pi. kind 'normal' (se, alpha) or 'empirical' (knots)."""
    kind: str
    se: float = float("nan")
    alpha: float = ALPHA
    xs: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ys: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @classmethod
    def normal(cls, se: float, alpha: float = ALPHA) -> "PowerCurve":
        if not 0 < se < math.inf or not 0 < alpha < 1:
            raise ValueError("need finite se > 0 and alpha in (0,1)")
        return cls("normal", se=float(se), alpha=alpha)

    @classmethod
    def empirical(cls, points) -> "PowerCurve":
        """Measured (premium, power) pairs. Sorted, made non-decreasing, held flat beyond the last knot."""
        pts = sorted((float(a), float(b)) for a, b in points)
        if (len(pts) < 2 or not np.isfinite(pts).all() or pts[0][0] < 0
                or len({p[0] for p in pts}) != len(pts)):
            raise ValueError("need distinct nonnegative premiums and finite powers")
        xs = np.array([p[0] for p in pts])
        ys = np.clip(np.maximum.accumulate([p[1] for p in pts]), 0.0, 1.0)
        if xs[0] > 0:
            xs, ys = np.r_[0.0, xs], np.r_[ys[0], ys]
        return cls("empirical", xs=xs, ys=ys)

    def __call__(self, pi):
        pi = np.asarray(pi, dtype=float)
        if self.kind == "normal":
            return norm.sf(norm.isf(self.alpha) - pi / self.se)
        return np.interp(pi, self.xs, self.ys)

    def slope(self, pi):
        pi = np.asarray(pi, dtype=float)
        if self.kind == "normal":
            return norm.pdf(norm.isf(self.alpha) - pi / self.se) / self.se
        i = np.clip(np.searchsorted(self.xs, pi, side="right") - 1, 0, len(self.xs) - 2)
        return (self.ys[i + 1] - self.ys[i]) / (self.xs[i + 1] - self.xs[i])


def se_at(se_obs: float, n_obs: float, n: float) -> float:
    """The estimator's standard error on an audit of n events, from one measured on n_obs."""
    return se_obs * math.sqrt(n_obs / n)


# ── Proposition 6: the developer's reply ─────────────────────────────────────

def _candidates(w: float, curve: PowerCurve, beta: float, penalty: float, pi_max: float) -> np.ndarray:
    """Every point where U can reach its maximum on [0, pi_max]."""
    c = [0.0, pi_max]
    if curve.kind == "normal":
        # U' = beta w - P phi(z - Pi/se)/se = 0  <=>  (z - Pi/se)^2 = -2 log(beta w se sqrt(2 pi) / P).
        # The smaller root is the local maximum (the curve is convex there); the larger is a minimum.
        if beta * w > 0 and penalty > 0:
            k = beta * w * curve.se * math.sqrt(2 * math.pi) / penalty
            if k < 1:
                c.append(curve.se * (norm.isf(curve.alpha) - math.sqrt(-2 * math.log(k))))
    else:
        c.extend(curve.xs.tolist())
    c = np.clip(np.array(c), 0.0, pi_max)
    return np.unique(c)


def payoff(pi, w: float, curve: PowerCurve, beta: float, penalty: float):
    return beta * w * np.asarray(pi, dtype=float) - penalty * curve(pi)


def best_premium(w: float, curve: PowerCurve, beta: float = 1.0, penalty: float = 1.0,
                 pi_max: float = PI_MAX) -> float:
    """Pi*(w): the developer's optimal premium. Ties go to the smaller premium."""
    c = _candidates(w, curve, beta, penalty, pi_max)
    u = payoff(c, w, curve, beta, penalty)
    return float(c[np.flatnonzero(u >= u.max() - 1e-15)[0]])


def band(ws, curve: PowerCurve, beta: float = 1.0, penalty: float = 1.0, pi_max: float = PI_MAX) -> list[dict]:
    """The premium that survives the audit at each weight, and how often the audit catches it."""
    out = []
    for w in ws:
        p = best_premium(float(w), curve, beta, penalty, pi_max)
        out.append({"w": float(w), "premium": p, "detection": float(curve(p))})
    return out


def deterrence_penalty(w: float, curve: PowerCurve, beta: float = 1.0) -> float:
    """The smallest penalty at which no premium is profitable near zero: beta w / pi'(0).
    Infinite when the power curve is flat at zero, which is Proposition 6's undetectable band."""
    s = float(curve.slope(0.0))
    return math.inf if s <= 0 else beta * w / s


def fine_cap(penalty: float, beta: float = 1.0, pi_max: float = PI_MAX, alpha: float = ALPHA) -> float:
    """The weight above which full contamination pays under a strong audit: staying clean earns
    -P * alpha (false alarms), contaminating fully earns beta * w * pi_max - P. The cap applies
    to clean implementation. Unconstrained MSE minimisation may prefer full contamination."""
    return penalty * (1 - alpha) / (beta * pi_max)


# ── Proposition 7: the optimal weight ────────────────────────────────────────

def mse(w: float, premium: float, var_b: float, var_f: float, cov: float = 0.0) -> float:
    return w * w * (premium ** 2 + var_b) + (1 - w) ** 2 * var_f + 2 * w * (1 - w) * cov


def naive_weight(var_b: float, var_f: float, cov: float = 0.0) -> float:
    """The inverse-variance weight, which ignores the premium."""
    den = var_b + var_f - 2 * cov
    return float(np.clip((var_f - cov) / den, 0.0, 1.0)) if den > 0 else 0.5


def optimal_weight(curve: PowerCurve, var_b: float, var_f: float, cov: float = 0.0, beta: float = 1.0,
                   penalty: float = 1.0, pi_max: float = PI_MAX, grid: int = 2001, refine: int = 60) -> dict:
    """w*: minimises MSE(w) with the developer's reply. Pi*(w) can jump (to pi_max), so MSE is only
    piecewise smooth: a fine grid finds the basin, golden-section search refines inside it."""
    def f(w):
        return mse(w, best_premium(w, curve, beta, penalty, pi_max), var_b, var_f, cov)

    ws = np.linspace(0.0, 1.0, grid)
    vals = np.array([f(w) for w in ws])
    i = int(np.argmin(vals))
    lo, hi = ws[max(i - 1, 0)], ws[min(i + 1, grid - 1)]
    g = (math.sqrt(5) - 1) / 2
    a, b = lo, hi
    for _ in range(refine):
        c, d = b - g * (b - a), a + g * (b - a)
        if f(c) <= f(d):
            b = d
        else:
            a = c
    w = (a + b) / 2
    if f(w) > vals[i]:
        w = float(ws[i])
    p = best_premium(w, curve, beta, penalty, pi_max)
    wn = naive_weight(var_b, var_f, cov)
    pn = best_premium(wn, curve, beta, penalty, pi_max)
    return {"w_star": float(w), "premium_at_w_star": p, "detection_at_w_star": float(curve(p)),
            "rmse_at_w_star": math.sqrt(f(w)), "w_naive": wn, "premium_at_w_naive": pn,
            "rmse_at_w_naive": math.sqrt(mse(wn, pn, var_b, var_f, cov)),
            "rmse_forward_only": math.sqrt(var_f), "fine_cap": fine_cap(penalty, beta, pi_max, curve.alpha)}


def brute_force(curve: PowerCurve, var_b: float, var_f: float, cov: float = 0.0, beta: float = 1.0,
                penalty: float = 1.0, pi_max: float = PI_MAX, n_w: int = 1001, n_pi: int = 4001) -> dict:
    """The check: the developer's reply by grid argmax over premiums, the weight by grid argmin."""
    pis = np.linspace(0.0, pi_max, n_pi)
    pw = curve(pis)
    best = (math.inf, None, None)
    for w in np.linspace(0.0, 1.0, n_w):
        u = beta * w * pis - penalty * pw
        p = float(pis[int(np.argmax(u))])
        m = mse(w, p, var_b, var_f, cov)
        if m < best[0]:
            best = (m, float(w), p)
    return {"w_star": best[1], "premium_at_w_star": best[2], "rmse_at_w_star": math.sqrt(best[0])}


# ── variance inputs (item 17's panel inference) ──────────────────────────────

def score_by_year(forecasts: dict, labels: dict, score: str = "log", buffer: int = scoring.BUFFER) -> dict[int, float]:
    """Mean score per year (higher is better) over the scored cells."""
    y = scoring.targets(labels, buffer)
    keys = [k for k in y if k in forecasts]
    s = -scoring.loss([forecasts[k] for k in keys], np.array([y[k] for k in keys]), score)
    yr = np.array([k[1] for k in keys])
    return {int(t): float(s[yr == t].mean()) for t in np.unique(yr)}


def mean_score_var(forecasts: dict, labels: dict, score: str = "log", buffer: int = scoring.BUFFER) -> float:
    """Two-way clustered (country, year) variance of the mean score: the backtest's var_b."""
    y = scoring.targets(labels, buffer)
    keys = sorted(k for k in y if k in forecasts)
    s = -scoring.loss([forecasts[k] for k in keys], np.array([y[k] for k in keys]), score)
    cty = np.array([k[0] for k in keys])
    yr = np.array([k[1] for k in keys])
    cell = np.array([f"{k[0]}|{k[1]}" for k in keys])
    v = scoring._cluster_var(s, cty) + scoring._cluster_var(s, yr) - scoring._cluster_var(s, cell)
    return float(max(v, scoring._cluster_var(s, cell)))


def forward_var(yearly: dict[int, float], horizon: int) -> float:
    """var_f for a forward run of `horizon` years: the spread of yearly mean scores over clean years,
    divided by the number of years. Waves make years, not cells, the unit of forward evidence."""
    x = np.array(list(yearly.values()))
    if len(x) < 2:
        raise ValueError("need at least two years")
    return float(x.var(ddof=1) / horizon)


# ── forward recertification: e-values ────────────────────────────────────────

LAMBDAS = np.linspace(0.05, 0.95, 19)


def eprocess(d_by_year, delta: float = 0.0, bound: float = 1.0, lambdas=LAMBDAS) -> list[float]:
    """E-values against H0: E[d_t | past] <= delta, for yearly mean score gains d_t with d_t >= -bound.
    Each bettor stakes a fixed fraction l / (bound + delta) of its wealth on d_t - delta; the mixture
    over fractions is again an e-process. Returns the e-value after each year."""
    bets = np.asarray(lambdas, dtype=float)
    if (bets.ndim != 1 or not bets.size or not np.all((0 <= bets) & (bets <= 1))
            or not 0 < bound < math.inf or not -bound < delta < math.inf):
        raise ValueError("invalid betting fractions, bound or null")
    lam = bets / (bound + delta)
    wealth = np.ones_like(lam)
    path = []
    for d in d_by_year:
        if not math.isfinite(d) or d < -bound - 1e-12:
            raise ValueError(f"d = {d} is below -bound = {-bound}")
        wealth = wealth * (1 + lam * (d - delta))
        path.append(float(wealth.mean()))
    return path


def log_bound(eps: float = scoring.EPS) -> float:
    """Largest possible log-score difference per cell with probabilities clipped at eps."""
    return math.log((1 - eps) / eps)


def recertify(d_by_year, certified_gain: float, bound: float, alpha: float = ALPHA) -> dict:
    """Two running tests on the forward gains d_t (model minus reference, per year):
    - confirm: rejects 'no better than the reference' (H0: E d <= 0) when its e-value reaches 1/alpha;
    - revoke: rejects 'at least the certified gain' (H0: E d >= certified_gain) the same way.
    The revoke test bets on certified_gain - d, which is at least certified_gain - bound."""
    if not (0 < alpha < 1 and 0 <= certified_gain < bound):
        raise ValueError("need 0 <= certified_gain < bound and alpha in (0,1)")
    d = [float(x) for x in d_by_year]
    conf = eprocess(d, 0.0, bound)
    rev = eprocess([-x for x in d], -certified_gain, bound)
    return {"years": len(d), "threshold": 1 / alpha,
            "confirm": {"e": conf, "rejected": bool(conf and max(conf) >= 1 / alpha)},
            "revoke": {"e": rev, "rejected": bool(rev and max(rev) >= 1 / alpha)}}


# ── report ────────────────────────────────────────────────────────────────────

def report(se_obs: float, n_obs: int, var_b: float, var_f: float, cov: float = 0.0, beta: float = 1.0,
           penalties=(0.01, 0.05, 0.2), audit_scale=(0.5, 1.0, 2.0, 4.0), pi_max: float = PI_MAX,
           check: bool = True) -> dict:
    rows = []
    for P in penalties:
        for m in audit_scale:
            curve = PowerCurve.normal(se_at(se_obs, n_obs, n_obs * m))
            r = optimal_weight(curve, var_b, var_f, cov, beta, P, pi_max)
            r.update({"penalty": P, "audit_events": int(round(n_obs * m)), "se": curve.se,
                      "deterrence_penalty_at_w_star": deterrence_penalty(r["w_star"], curve, beta)})
            if check:
                bf = brute_force(curve, var_b, var_f, cov, beta, P, pi_max)
                r["brute_force"] = bf
                # w* often sits on a knife edge (the developer indifferent between clean and full
                # contamination), so the grid lands within a step of it, never below it in error.
                r["matches_brute_force"] = bool(r["rmse_at_w_star"] <= bf["rmse_at_w_star"] * (1 + 1e-6) + 1e-12
                                                and abs(r["w_star"] - bf["w_star"]) <= 2e-3)
            rows.append(r)
    curve = PowerCurve.normal(se_obs)
    return {"inputs": {"se": se_obs, "n": n_obs, "var_b": var_b, "var_f": var_f, "cov": cov, "beta": beta,
                       "pi_max": pi_max},
            "band": {str(P): band(np.linspace(0.1, 1.0, 10), curve, beta, P, pi_max) for P in penalties},
            "weights": rows}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--identification", type=Path, help="identification.json from item 18 (reads the transplant se)")
    ap.add_argument("--se", type=float, help="the audit estimator's standard error, if not read from --identification")
    ap.add_argument("--n", type=int, help="audit events behind that se")
    ap.add_argument("--var-b", type=float, required=True)
    ap.add_argument("--var-f", type=float, required=True)
    ap.add_argument("--cov", type=float, default=0.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--penalty", type=float, nargs="+", default=[0.01, 0.05, 0.2])
    ap.add_argument("--pi-max", type=float, default=PI_MAX,
                    help="largest premium a developer could reach: perfect recall's score minus the honest score")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    se, n = a.se, a.n
    if a.identification:
        j = json.loads(a.identification.read_text(encoding="utf-8"))
        se = se or j["estimates"]["transplant"]["se"]
        n = n or j["transplant"]["n_pre"]
    if not (se and n):
        ap.error("need --se and --n, or an identification.json that has them")
    rep = report(se, n, a.var_b, a.var_f, a.cov, a.beta, a.penalty, pi_max=a.pi_max)
    out = a.out or (a.identification.parent / "mechanism.json" if a.identification else Path("mechanism.json"))
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    for r in rep["weights"]:
        print(f"P={r['penalty']:<5} n={r['audit_events']:<6} w*={r['w_star']:.3f} (naive {r['w_naive']:.3f})"
              f"  Pi*={r['premium_at_w_star']:.4f}  rmse {r['rmse_at_w_star']:.4f} vs forward only {r['rmse_forward_only']:.4f}"
              f"  grid {'ok' if r.get('matches_brute_force') else 'MISMATCH'}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
