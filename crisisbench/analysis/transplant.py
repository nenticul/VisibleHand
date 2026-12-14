"""Identity transplants: measuring and removing a forecaster's memory of outcomes.

The problem. Anonymising a dossier never fully hides the country and year: models
re-identify them from the numbers (85-100% in published tests), and telling a model
to ignore later knowledge closes only about half the gap. So "raw minus anonymised"
mixes three things: the memory premium, information lost by anonymising, and memory
that survives anonymising.

The method. Show the same evidence under several identities. Evidence from country A
in year t is presented, with its names swapped, as if it were about country B, for
several randomly drawn B (matched so the swap is plausible). Within one piece of
evidence, everything the forecaster could legitimately use is fixed; only the label
changes. So any systematic link between the forecast and the label country's actual
outcome in that year, y(B, t), can only come from memory. A two-way fixed-effects
regression (evidence, label country) of the forecast logit on

    x = (1 - rho_e) * (2 y(B,t) - 1) * [1, v_B, log v_B]

estimates lambda(v) = l0 + l1 v + l2 log v: how far the forecaster moves its logit
towards an outcome it remembers, per unit of belief in the identity, as a function of
how well covered that crisis was (v, e.g. news volume). rho_e is the forecaster's own
probability of recognising the true country from the evidence, measured by asking it
(self-identification probe); when it recognises A it does not believe the label.

This part is design-based: the labels are randomised, so no assumption about the
forecaster is needed beyond the forecast being a function of what it is shown.

Removing the memory. The evidence fixed effect g_e plus the label effect of the true
country h_A is the forecast with the label channel taken out. Memory can still enter
through the evidence when the forecaster recognises it (probability rho_e). That part
is gamma * rho_e * lambda(v_e) * (2 y_e - 1), where gamma is how strongly memory acts
when recognition comes from the evidence rather than the name (gamma = 1: the same).
gamma is identified from the raw forecasts (estimate_gamma): the raw forecast is the
same evidence under its true name, so raw minus the transplant-based clean forecast
holds no legitimate skill at all, only (1 - gamma rho_e) times the memory. As a
robustness check the clean forecast is also reported as a bound over
gamma in [0, gamma_max]. The bound's width is gamma_max * mean(rho * lambda), so it
shrinks as anonymising lowers rho, which the self-identification probe measures.
For certification only the lower end matters, and anonymising that also destroys
legitimate signal only lowers clean skill further, so the lower bound stays valid.

Placebo built in: for years after the model's training cutoff, lambda must be zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def log_score(logit: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Log of the probability given to what happened (higher is better)."""
    p = np.clip(logistic(logit), 1e-6, 1 - 1e-6)
    return np.where(y == 1, np.log(p), np.log(1 - p))


def two_way_residualise(v: np.ndarray, a: np.ndarray, b: np.ndarray, iters: int = 200, tol: float = 1e-10) -> np.ndarray:
    """Remove fixed effects for groups a and b from v (alternating projections)."""
    r = v.astype(float).copy()
    na, nb = a.max() + 1, b.max() + 1
    ca, cb = np.bincount(a, minlength=na), np.bincount(b, minlength=nb)
    for _ in range(iters):
        before = r.copy()
        r -= (np.bincount(a, r, na) / np.maximum(ca, 1))[a]
        r -= (np.bincount(b, r, nb) / np.maximum(cb, 1))[b]
        if np.max(np.abs(r - before)) < tol:
            break
    return r


def two_way_effects(v: np.ndarray, a: np.ndarray, b: np.ndarray, iters: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Fixed effects (ga, gb) with v ~ ga[a] + gb[b]; ga + gb is identified, not each."""
    na, nb = a.max() + 1, b.max() + 1
    ca, cb = np.bincount(a, minlength=na), np.bincount(b, minlength=nb)
    ga, gb = np.zeros(na), np.zeros(nb)
    for _ in range(iters):
        ga = np.bincount(a, v - gb[b], na) / np.maximum(ca, 1)
        gb = np.bincount(b, v - ga[a], nb) / np.maximum(cb, 1)
    return ga, gb


@dataclass
class TransplantFit:
    lam: np.ndarray            # memory pull per unit belief, on the coverage basis below
    se: np.ndarray             # cluster-robust (by evidence country) standard errors
    g: np.ndarray              # evidence effects
    h: np.ndarray              # label-country effects

    def lam_at(self, v: np.ndarray) -> np.ndarray:
        return basis(v) @ self.lam


def basis(v: np.ndarray) -> np.ndarray:
    """How memory may vary with coverage v (> 0): lambda(v) = l0 + l1 v + l2 log v."""
    return np.column_stack([np.ones_like(v), v, np.log(v)])


def fit(f: np.ndarray, evidence: np.ndarray, label: np.ndarray, rho_hat_e: np.ndarray,
        y_label: np.ndarray, v_label: np.ndarray, cluster: np.ndarray) -> TransplantFit:
    """f: forecast logits on transplanted rows (label != true country).
    evidence: evidence index per row; label: label-country index per row;
    rho_hat_e: self-identification rate per evidence index; y_label, v_label: the
    label country's actual outcome and coverage in that year; cluster: evidence
    country per row (for standard errors)."""
    d = (1 - rho_hat_e[evidence]) * (2 * y_label - 1)
    X = d[:, None] * basis(v_label)
    Xr = np.column_stack([two_way_residualise(X[:, j], evidence, label) for j in range(X.shape[1])])
    fr = two_way_residualise(f, evidence, label)
    XtX = Xr.T @ Xr
    lam = np.linalg.solve(XtX, Xr.T @ fr)
    u = fr - Xr @ lam
    meat = np.zeros((X.shape[1], X.shape[1]))
    for c in np.unique(cluster):
        s = Xr[cluster == c].T @ u[cluster == c]
        meat += np.outer(s, s)
    inv = np.linalg.inv(XtX)
    se = np.sqrt(np.diag(inv @ meat @ inv))
    g, h = two_way_effects(f - X @ lam, evidence, label)
    return TransplantFit(lam, se, g, h)


def clean_logits(fit_: TransplantFit, true_label: np.ndarray, rho_hat_e: np.ndarray,
                 y_e: np.ndarray, v_e: np.ndarray, gamma: float, pre: np.ndarray | None = None) -> np.ndarray:
    """Forecast per evidence unit with both memory channels removed, assuming memory
    through recognised evidence acts with strength gamma relative to the name. Units
    after the model's effective cutoff (pre False) have no memory to remove."""
    pre = np.ones(len(y_e), bool) if pre is None else pre
    return fit_.g + fit_.h[true_label] - pre * gamma * rho_hat_e * fit_.lam_at(v_e) * (2 * y_e - 1)


def estimate_gamma(fit_: TransplantFit, raw_logit: np.ndarray, true_label: np.ndarray,
                   rho_a: np.ndarray, rho_b: np.ndarray, y_e: np.ndarray, v_e: np.ndarray,
                   pre: np.ndarray) -> float:
    """gamma from the raw forecasts: the same evidence under its true name.

    raw - (g + h_true) cancels everything legitimate (same evidence, same name), leaving
    (1 - gamma * rho_e) * memory. Regress it on m = lambda(v)(2y - 1) and rho * m, over
    units before the model's effective cutoff (pre): the coefficients are b1 = scale and
    b2 = -gamma * scale, so gamma = -b2 / b1, and the scale absorbs any misfit of
    lambda(v). rho is measured with noise, so the self-identification probes are split
    in two halves: rho_a * m is the regressor, rho_b * m its instrument."""
    d = (raw_logit - (fit_.g + fit_.h[true_label]))[pre]
    m = (fit_.lam_at(v_e) * (2 * y_e - 1))[pre]
    one = np.ones_like(m)
    X = np.column_stack([one, m, rho_a[pre] * m])
    Z = np.column_stack([one, m, rho_b[pre] * m])
    b = np.linalg.solve(Z.T @ X, Z.T @ d)
    return float(-b[2] / b[1])


def _cluster_se(d: np.ndarray, cluster: np.ndarray) -> float:
    """Standard error of mean(d), treating clusters as independent."""
    groups, idx = np.unique(cluster, return_inverse=True)
    resid = np.bincount(idx, d - d.mean())          # each cluster's summed deviation
    g = len(groups)
    return float(np.sqrt(g / (g - 1) * (resid @ resid)) / len(d))


def premium_bounds(raw_logit: np.ndarray, fit_: TransplantFit, true_label: np.ndarray,
                   rho_hat_e: np.ndarray, y_e: np.ndarray, v_e: np.ndarray,
                   gamma_max: float = 3.0, cluster: np.ndarray | None = None,
                   pre: np.ndarray | None = None) -> dict:
    """Memory premium in mean log score (raw minus clean), as a point estimate at
    gamma = 1 and a bound over gamma in [0, gamma_max], widened by 1.96 cluster
    standard errors at each end (the error in lambda itself is not included)."""
    raw = log_score(raw_logit, y_e)
    diffs = {gm: raw - log_score(clean_logits(fit_, true_label, rho_hat_e, y_e, v_e, gm, pre), y_e)
             for gm in (0.0, 1.0, gamma_max)}
    cl = cluster if cluster is not None else np.arange(len(y_e))
    ends = {gm: (d.mean(), _cluster_se(d, cl)) for gm, d in diffs.items()}
    lo = min(ends.values(), key=lambda t: t[0])
    hi = max(ends.values(), key=lambda t: t[0])
    return {"point": ends[1.0][0], "low": lo[0], "high": hi[0],
            "low_ci": lo[0] - 1.96 * lo[1], "high_ci": hi[0] + 1.96 * hi[1],
            "clean_score_low": raw.mean() - hi[0], "raw_score": raw.mean()}
