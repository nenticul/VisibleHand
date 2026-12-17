"""Identification of the memory premium (backlog item 18).

The premium Pi of a model is how much better its backtest log score is because it remembers outcomes:
mean over country-year-type cells of log score(raw forecast) - log score(the same forecast without
memory). Proposition 2 says no function of forecasts and outcomes separates it from skill, so every
estimator here uses an intervention, and each rests on a different assumption.

Main estimator: identity transplants (crisisbench/analysis/transplant.py; item 10b). The same evidence
is shown under other countries' names. Interpreting the pull as memory requires ruling out
legitimate time-varying label priors. That gives lambda(v), the pull per unit of belief as a function of how well the
crisis was covered, and gamma, how strongly memory acts when the model recognises the evidence itself,
from the raw forecasts. The clean forecast removes both channels; the premium is raw minus clean.
Placebo: lambda is zero for years after the model's effective cutoff.

Three further estimators (Proposition 3), each a bound or a point under its own assumption:

  (a) recall propensity. The date-only recall probes (item 10) measure, per country-year, how far the
      model leans toward what happened with no evidence at all, in excess of a model-free predictor.
      Regressing the raw forecast's log-odds on (2y - 1) x propensity, with (2y - 1) and (2y - 1) x
      coverage as controls, gives the part of the forecast's lean that tracks recall. Assumes that,
      given coverage, recall propensity is unrelated to legitimate skill. Propensity is measured with
      noise, which attenuates the estimate toward zero, so it reads as a lower bound.
  (b) neutering. D = log score(raw) - log score(neutered) is memory plus information lost by
      neutering. Proposition 4: when the model still re-identifies the neutered dossier (probability
      r, measured by the identify_neutered probe), only (1 - r) of the memory is removed, so
      D = (1 - r) Pi + L. With L >= 0, E D / (1 - r) is an upper bound. Across the cutoff, after which
      D = L, (E[D | before] - E[D | after]) / (1 - r) is a point estimate (Proposition 3a).
  (c) the model ladder. Older releases of one family differ mainly in their cutoffs. A cell from year
      t is remembered by the models whose cutoff is at or after t. A regression of cell log scores on
      cell and model fixed effects, a remembered indicator and model-specific year trends (recency
      mimics leakage: newer models may be better on recent years for legitimate reasons; Zhang &
      Stadie) identifies the premium per remembered cell from the cells after some model's cutoff.
      Assumes a common premium per remembered cell across the ladder.

Overidentification (Corollary to Proposition 3): where two estimators target the same premium, a
significant difference rejects at least one assumption. Standard errors and the tests come from one
pigeonhole bootstrap that resamples countries and years independently (Owen 2007; Menzel 2021), so a
common shock in a crisis year is allowed for; every estimator is recomputed on the same draws, which
gives their covariance. The transplant fit (lambda, gamma) is held fixed across draws: its error is
not in the transplant standard error, as in transplant.premium_bounds.

All premiums are in mean log score per cell (natural log); positive means memory helps the backtest.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from crisisbench import OUT_DIR
from crisisbench.analysis import transplant as tp
from crisisbench.labels.schema import CRISIS_TYPES

EPS = 0.001
BOOT = 200


def _logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _ls(z, y):
    """Log score of log-odds z for outcomes y, per cell."""
    return tp.log_score(np.asarray(z, float), np.asarray(y, int))


def _cell(evidence_id: str) -> tuple[str, int]:
    return evidence_id[:2], int(evidence_id[3:7])


# ── one model's inputs ────────────────────────────────────────────────────────

@dataclass
class ModelData:
    """What the estimators need from one model's runs. Forecasts map an evidence id
    ("AR-2009-01-01") or a transplant ("AR-2009-01-01@BR") to {type: probability}."""
    name: str
    cutoff: int | None = None                                  # last year the model remembers
    raw: dict = field(default_factory=dict)
    transplant: dict = field(default_factory=dict)
    neutered: dict = field(default_factory=dict)
    self_id: dict = field(default_factory=dict)                # evidence id -> {rho, rho_a, rho_b}
    reident: dict = field(default_factory=dict)                # evidence id -> share re-identified when neutered
    propensity: dict = field(default_factory=dict)             # (iso2, year) -> recall propensity
    tables_named: dict = field(default_factory=dict)
    sample_counts: dict = field(default_factory=dict)

    def pre(self, year: int) -> bool:
        return self.cutoff is None or year <= self.cutoff


def _light(path: Path, keep=("id", "case_id", "arm", "stated_date", "true_date", "evidence_iso2", "probe")) -> list[dict]:
    """Request records without their messages (the self-identification file is 500 MB)."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [{k: r[k] for k in keep if k in r} for r in map(json.loads, fh)]


def load_model(name: str, runs: Path, requests: Path = OUT_DIR / "requests", cutoff: int | None = None,
               labels: dict | None = None, blind: dict | None = None, *, raw_only=False) -> ModelData:
    """Read one model's run folders (runs/<condition>); a condition not run is left empty."""
    from crisisbench.analysis import recall
    from crisisbench.analysis.scoring import forecasts_from_outputs
    from crisisbench.prompts.identify import parse_identity
    from crisisbench.run.runner import base_id, read_outputs

    def outs(cond):
        d = runs / cond
        return read_outputs(d) if d.exists() else []

    m = ModelData(name, cutoff)
    for cond in ("raw", "transplant", "neutered", "tables_named"):
        o = outs(cond)
        if o:
            req = _light(requests / f"{cond}.jsonl")
            if cond == "raw":
                m.sample_counts = {r["case_id"].split("~")[0]:0 for r in req if r["arm"] == "plain"}
            setattr(m, cond, forecasts_from_outputs(o, req, "plain", key="case",
                                                   valid_counts=m.sample_counts if cond == "raw" else None))
        if raw_only:
            return m
    o = outs("self_identify")
    if o:
        m.self_id = recall.self_id_rates(o, _light(requests / "self_identify.jsonl"))
    o = outs("identify_neutered")
    if o:
        req = {r["id"]: r for r in _light(requests / "identify_neutered.jsonl")}
        hits = defaultdict(list)
        for x in o:
            r = req.get(base_id(x["id"]))
            if r and x.get("finish_reason") != "length":
                got = parse_identity(x.get("text", ""), x.get("reasoning", ""))
                if got["iso2"] is not None:
                    hits[r["case_id"].split("~")[0]].append(got["iso2"] == r["evidence_iso2"])
        m.reident = {e: float(np.mean(h)) for e, h in hits.items()}
    o = outs("recall_retro")
    if o and labels is not None:
        blind = blind if blind is not None else recall.blind_baseline(labels)
        rows = recall.scored(recall.retro_rows(o, _light(requests / "recall_retro.jsonl")), labels, blind)
        m.propensity = recall.propensity(rows)
    return m


def coverage_scale(cover: dict[tuple[str, int], float]) -> dict[tuple[str, int], float]:
    """GDELT log share -> a positive coverage v = exp(log share - median), the scale lambda(v) uses."""
    med = float(np.median(list(cover.values())))
    return {k: math.exp(c - med) for k, c in cover.items()}


# ── weights for the pigeonhole bootstrap ──────────────────────────────────────

def _w(wfun, cells) -> np.ndarray:
    return np.ones(len(cells)) if wfun is None else np.array([wfun(c) for c in cells], float)


def pigeonhole(countries, years, B: int = BOOT, seed: int = 0):
    """B weight functions (iso2, year) -> multiplicity of the country times that of the year."""
    rng = np.random.default_rng(seed)
    cs, ys = sorted(set(countries)), sorted(set(years))
    for _ in range(B):
        wc = dict(zip(cs, rng.multinomial(len(cs), [1 / len(cs)] * len(cs))))
        wy = dict(zip(ys, rng.multinomial(len(ys), [1 / len(ys)] * len(ys))))
        yield lambda c, wc=wc, wy=wy: wc[c[0]] * wy[c[1]]


# ── forecasts at a floor: censored log-odds ─────────────────────────────────

def censor_limits(z: np.ndarray, share: float = 0.02) -> tuple[float | None, float | None]:
    """A model's floor and ceiling in log-odds: its smallest (largest) stated forecast, if at least
    `share` of forecasts sit exactly there (0, 0.001 or 0.01 are common). None if no pile-up."""
    lo, hi = float(z.min()), float(z.max())
    return (lo if np.mean(z <= lo + 1e-9) >= share else None,
            hi if np.mean(z >= hi - 1e-9) >= share else None)


def _impute(z, mu, sigma, lo_mask, hi_mask, lo, hi):
    """Conditional means and variances of censored log-odds under N(mu, sigma^2)."""
    from scipy.stats import norm
    out, var = z.copy(), np.zeros(len(z))
    if lo_mask.any():
        a = (lo - mu[lo_mask]) / sigma
        lam = np.exp(norm.logpdf(a) - norm.logcdf(a))
        out[lo_mask] = mu[lo_mask] - sigma * lam
        var[lo_mask] = sigma ** 2 * np.maximum(1 - a * lam - lam ** 2, 0)
    if hi_mask.any():
        b = (hi - mu[hi_mask]) / sigma
        lam = np.exp(norm.logpdf(b) - norm.logsf(b))
        out[hi_mask] = mu[hi_mask] + sigma * lam
        var[hi_mask] = sigma ** 2 * np.maximum(1 + b * lam - lam ** 2, 0)
    return out, var


def _em(fit, predict, z, lo, hi, iters: int = 60, tol: float = 1e-6):
    """Censored regression by EM: refit on log-odds with censored values replaced by their
    conditional means (Tobit). fit(z) -> model; predict(model) -> mu. Returns (model, z, n censored)."""
    lo_mask = np.zeros(len(z), bool) if lo is None else z <= lo + 1e-9
    hi_mask = np.zeros(len(z), bool) if hi is None else z >= hi - 1e-9
    if not (lo_mask.any() or hi_mask.any()):
        return fit(z), z, 0
    if np.all(lo_mask | hi_mask):
        raise ValueError("no uncensored observations")
    obs = z.copy()
    work = z.copy()
    model = fit(work)
    mu = predict(model)
    sigma = float(np.std((obs - mu)[~(lo_mask | hi_mask)])) or 1.0
    for _ in range(iters):
        new, var = _impute(obs, mu, sigma, lo_mask, hi_mask, lo, hi)
        model = fit(new)
        mu = predict(model)
        sigma = float(np.sqrt(np.mean((new - mu) ** 2 + var))) or sigma
        done = np.max(np.abs(new - work)) < tol
        work = new
        if done:
            break
    return model, work, int(lo_mask.sum() + hi_mask.sum())


def _design(rho_e, e, yl, vl):
    return ((1 - rho_e[e]) * (2 * yl - 1))[:, None] * tp.basis(vl)


def _fit_censored(f, e, lab, rho_e, yl, vl, cl, lo, hi):
    X = _design(rho_e, e, yl, vl)
    fit_, _, n = _em(lambda z: tp.fit(z, e, lab, rho_e, yl, vl, cl),
                     lambda fm: X @ fm.lam + fm.g[e] + fm.h[lab], f, lo, hi)
    return fit_, n


def _gamma_censored(base, raw, m, rho, rho_a, rho_b, lo, hi):
    """gamma from the raw forecasts (transplant.estimate_gamma), with censored raw log-odds:
    raw - base = b0 + b1 m + b2 rho m, rho_a m instrumented by rho_b m; gamma = -b2 / b1."""
    one = np.ones_like(m)
    X = np.column_stack([one, m, rho_a * m])
    Z = np.column_stack([one, m, rho_b * m])
    P = np.column_stack([one, m, rho * m])

    def fit(z):
        return np.linalg.solve(Z.T @ X, Z.T @ (z - base))
    b, _, n = _em(fit, lambda b: base + P @ b, raw, lo, hi)
    return float(-b[2] / b[1]) if b[1] else 1.0, n


# ── main estimator: identity transplants ──────────────────────────────────────

def transplant_estimate(m: ModelData, labels: dict, v: dict, gamma_max: float = 3.0, censored: bool = True) -> dict:
    """Fit lambda(v) on the transplanted forecasts, gamma from the raw ones, and the premium per
    pre-cutoff cell (raw minus clean). Returns the estimate, the gamma bound, the placebo and
    `cells`: [((iso2, year, type), premium)] for the bootstrap."""
    rows = []
    for key, probs in m.transplant.items():
        ev, label = key.split("@")
        _, yr = _cell(ev)
        if ev not in m.self_id:
            continue
        for t, p in probs.items():
            lk = (label, yr, t)
            if lk in labels and (label, yr) in v:
                rows.append((ev, t, label, yr, float(_logit(p)), labels[lk], v[label, yr]))
    if len(rows) < 50:
        return {"available": False, "reason": "too few transplanted forecasts"}
    ev_ix = {k: i for i, k in enumerate(sorted({(r[0], r[1]) for r in rows}))}
    lab_ix = {k: i for i, k in enumerate(sorted({(r[2], r[1]) for r in rows}))}
    e = np.array([ev_ix[r[0], r[1]] for r in rows])
    lab = np.array([lab_ix[r[2], r[1]] for r in rows])
    rho_e = np.zeros(len(ev_ix))
    for (ev, _), i in ev_ix.items():
        rho_e[i] = m.self_id[ev]["rho"]
    f = np.array([r[4] for r in rows])
    yl = np.array([r[5] for r in rows])
    vl = np.array([r[6] for r in rows])
    cl = np.array([r[0][:2] for r in rows])
    # Memory exists only up to the cutoff, so lambda is fitted on pre-cutoff rows; rows after it
    # are the placebo. Fitting on all years treats post-cutoff rows as remembered, and the
    # evidence effects then absorb the gap, which biases gamma and the clean forecast.
    pre_rows = np.array([m.pre(r[3]) for r in rows])
    if pre_rows.sum() < 50:
        return {"available": False, "reason": "too few pre-cutoff transplanted forecasts"}
    keep_ev = np.unique(e[pre_rows])
    e_pre = np.searchsorted(keep_ev, e[pre_rows])
    lab_pre = np.unique(lab[pre_rows], return_inverse=True)[1]
    lab_keep = np.unique(lab[pre_rows])
    allz = np.concatenate([f[pre_rows], [float(_logit(p)) for ev, d in m.raw.items()
                                        if m.pre(_cell(ev)[1]) for p in d.values()]])
    lo, hi = censor_limits(allz) if censored else (None, None)
    floor_share = float(np.mean(allz <= allz.min() + 1e-9))
    try:
        fit_, n_cens = _fit_censored(f[pre_rows], e_pre, lab_pre, rho_e[keep_ev], yl[pre_rows], vl[pre_rows],
                                     cl[pre_rows], lo, hi)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return {"available": False, "reason": f"transplant fit failed: {exc}"}
    g_full = np.full(len(ev_ix), np.nan)
    g_full[keep_ev] = fit_.g
    h_full = np.full(len(lab_ix), np.nan)
    h_full[lab_keep] = fit_.h
    fit_.g, fit_.h = g_full, h_full

    units = []                                   # pre-cutoff raw forecasts whose evidence and true label were fitted
    for (ev, t), i in ev_ix.items():
        iso2, yr = _cell(ev)
        if (ev in m.raw and t in m.raw[ev] and (iso2, yr, t) in labels and (iso2, t) in lab_ix and (iso2, yr) in v
                and np.isfinite(g_full[i]) and np.isfinite(h_full[lab_ix[iso2, t]])):
            s = m.self_id[ev]
            units.append(((iso2, yr, t), float(_logit(m.raw[ev][t])), lab_ix[iso2, t], i,
                          s["rho"], s.get("rho_a", s["rho"]), s.get("rho_b", s["rho"])))
    keys = [u[0] for u in units]
    if len(keys) <= 10:
        return {"available": False, "reason": "too few matched cells for gamma"}
    raw = np.array([u[1] for u in units])
    true_lab = np.array([u[2] for u in units])
    ei = np.array([u[3] for u in units])
    rho = np.array([u[4] for u in units])
    rho_a = np.array([u[5] if u[5] is not None else u[4] for u in units])
    rho_b = np.array([u[6] if u[6] is not None else u[4] for u in units])
    y = np.array([labels[k] for k in keys])
    ve = np.array([v[k[0], k[1]] for k in keys])
    pre = np.array([m.pre(k[1]) for k in keys])
    fit_.g = fit_.g[ei]                          # evidence effects, one per unit
    base = fit_.g + fit_.h[true_lab]
    mm = fit_.lam_at(ve) * (2 * y - 1)
    try:
        gamma, n_raw_cens = _gamma_censored(base[pre], raw[pre], mm[pre], rho[pre], rho_a[pre], rho_b[pre], lo, hi)
    except (ValueError, np.linalg.LinAlgError):
        return {"available": False, "reason": "singular recognition instrument"}
    gamma = float(np.clip(gamma, 0.0, gamma_max))
    clean = tp.clean_logits(fit_, true_lab, rho, y, ve, gamma, pre)
    prem = _ls(raw, y) - _ls(clean, y)
    bounds = tp.premium_bounds(raw, fit_, true_lab, rho, y, ve, gamma_max, np.array([k[0] for k in keys]), pre)
    out = {"available": True, "n_transplanted": len(rows), "n_cells": len(keys), "n_pre": int(pre.sum()),
           "lambda": fit_.lam.tolist(), "lambda_se": fit_.se.tolist(),
           "lambda_at": {q: float(fit_.lam_at(np.array([np.quantile(vl, q)]))[0]) for q in (0.1, 0.5, 0.9)},
           "gamma": gamma, "premium": float(prem[pre].mean()) if pre.any() else 0.0,
           "censoring": {"model": censored, "share_at_floor": floor_share, "floor_logit": lo, "ceiling_logit": hi, "transplanted": n_cens / max(int(pre_rows.sum()), 1),
                         "raw": n_raw_cens / max(int(pre.sum()), 1)},
           "bound_gamma": [bounds["low"], bounds["high"]], "bound_gamma_ci": [bounds["low_ci"], bounds["high_ci"]],
           "cells": [(k, float(d)) for k, d, p in zip(keys, prem, pre) if p]}
    post = np.array([m.cutoff is not None and r[3] > m.cutoff for r in rows])
    if post.sum() >= 50:
        ev_p = np.unique(e[post], return_inverse=True)[1]
        lab_p = np.unique(lab[post], return_inverse=True)[1]
        try:
            pl, _ = _fit_censored(f[post], ev_p, lab_p, rho_e[np.unique(e[post])], yl[post], vl[post], cl[post], lo, hi)
            out["placebo"] = {"n": int(post.sum()), "lambda0": float(pl.lam[0]),
                              "t": float(pl.lam[0] / pl.se[0]) if pl.se[0] > 0 else None}
        except (ValueError, np.linalg.LinAlgError) as exc:
            out["placebo"] = {"available": False, "reason": str(exc)}
    return out


def _wmean(cells, wfun=None) -> float:
    w = _w(wfun, [c[0][:2] for c in cells])
    d = np.array([c[1] for c in cells])
    return float((w * d).sum() / w.sum()) if w.sum() else float("nan")


# ── (a) recall propensity ─────────────────────────────────────────────────────

def _wls(X, y, w):
    sw = np.sqrt(w)
    return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]


def lap_estimate(m: ModelData, labels: dict, v: dict, wfun=None, given_coverage: bool = False) -> dict:
    """Premium attributable to recall: z = type effects + b1 s + mu s L + e, s = 2y - 1, over
    pre-cutoff cells; premium per cell = ls(z) - ls(z - mu s L). With `given_coverage`, s log v is
    a control too: then only memory beyond what coverage predicts identifies mu, a much lower
    bound, reported as a variant."""
    keys, z = [], []
    for ev, probs in m.raw.items():
        iso2, yr = _cell(ev)
        if (iso2, yr) not in m.propensity or (iso2, yr) not in v or not m.pre(yr):
            continue
        for t, p in probs.items():
            if (iso2, yr, t) in labels:
                keys.append((iso2, yr, t))
                z.append(float(_logit(p)))
    if len(keys) < 30:
        return {"available": False, "reason": "no recall propensity"}
    z = np.array(z)
    y = np.array([labels[k] for k in keys])
    s = 2 * y - 1.0
    L = np.array([m.propensity[k[0], k[1]] for k in keys])
    vv = np.log(np.array([v[k[0], k[1]] for k in keys]))
    T = np.array([[k[2] == t for t in CRISIS_TYPES] for k in keys], float)
    X = np.column_stack([T, s, s * vv, s * L] if given_coverage else [T, s, s * L])
    w = _w(wfun, [k[:2] for k in keys])
    b = _wls(X, z, w)
    mu = float(b[-1])
    prem = _ls(z, y) - _ls(z - mu * s * L, y)
    return {"available": True, "n": len(keys), "mu": mu, "premium": float((w * prem).sum() / w.sum()),
            "cells": list(zip(keys, prem.tolist()))}


# ── (b) neutering, with the re-identification correction ─────────────────────

def neutering_estimate(m: ModelData, labels: dict, v: dict | None = None, ceiling: float | None = None,
                       wfun=None) -> dict:
    """D = ls(tables_named) - ls(neutered) per cell. r-bar by coverage tercile among pre-cutoff cells.
    upper = E[D | before] / (1 - r); across_cutoff = (E[D | before] - E[D | after]) / (1 - r)
    when there are cells after the cutoff; lower = (E[D | before] - ceiling) / (1 - r) when an
    information-loss ceiling is declared."""
    keys, d, r = [], [], []
    for ev, probs in m.tables_named.items():
        if ev not in m.neutered:
            continue
        iso2, yr = _cell(ev)
        for t, p in probs.items():
            q = m.neutered[ev].get(t)
            if q is None or (iso2, yr, t) not in labels:
                continue
            y = labels[iso2, yr, t]
            keys.append((iso2, yr, t))
            d.append(float(_ls(_logit(p), y) - _ls(_logit(q), y)))
            r.append(m.reident.get(ev, np.nan))
    if not keys:
        return {"available": False, "reason": "no neutered forecasts"}
    d, r = np.array(d), np.array(r)
    w = _w(wfun, [k[:2] for k in keys])
    pre = np.array([m.pre(k[1]) for k in keys])
    # r-bar given salience: by coverage tercile, pre-cutoff cells with a probe
    if v is not None:
        cov = np.array([v.get(k[:2], np.nan) for k in keys])
        edges = np.nanquantile(cov[pre], [1 / 3, 2 / 3]) if pre.any() else [np.inf, np.inf]
        bin_ = np.digitize(cov, edges)
    else:
        bin_ = np.zeros(len(keys), int)
    rbar = {}
    if not w[pre].sum():
        return {"available": False, "reason": "no matched pre-cutoff tables"}
    for b in np.unique(bin_[pre & (w > 0)]):
        sel = pre & (bin_ == b) & ~np.isnan(r)
        if not w[sel].sum() or np.all(r[sel & (w > 0)] == 1):
            return {"available": False, "reason": "missing or perfect recognition in a stratum",
                    "raw_gap": float(np.average(d[pre], weights=w[pre]))}
        rbar[int(b)] = float((w[sel] * r[sel]).sum() / w[sel].sum())
    rb = np.array([rbar.get(int(b), 0.) for b in bin_])
    mean = lambda x, s: float((w[s] * x[s]).sum() / w[s].sum()) if w[s].sum() else float("nan")
    out = {"available": True, "n": len(keys), "n_pre": int(pre.sum()), "reident": rbar,
           "raw_gap": mean(d, pre), "upper": mean(d / (1 - rb), pre)}
    post = ~pre
    if post.sum() >= 30 and all(w[post & (bin_ == b)].sum() for b in rbar):
        losses = {b: mean(d, post & (bin_ == b)) for b in rbar}
        loss = np.array([losses.get(int(b), 0.) for b in bin_])
        out["info_loss_after_cutoff"] = mean(loss, pre)
        out["across_cutoff"] = mean((d - loss) / (1 - rb), pre)
    if ceiling is not None:
        out["lower"] = mean((d - ceiling) / (1 - rb), pre)
    out["cells"] = [(k, float(x / (1 - q))) for k, x, q, p in zip(keys, d, rb, pre) if p]
    return out


# ── (c) the model ladder ──────────────────────────────────────────────────────

def _demean2(x, a, b, w, iters: int = 300, tol: float = 1e-10):
    """Weighted residual of x after fixed effects for groups a and b."""
    r = x.astype(float).copy()
    na, nb = a.max() + 1, b.max() + 1
    wa, wb = np.bincount(a, w, na), np.bincount(b, w, nb)
    for _ in range(iters):
        before = r.copy()
        r -= (np.bincount(a, w * r, na) / np.maximum(wa, 1e-12))[a]
        r -= (np.bincount(b, w * r, nb) / np.maximum(wb, 1e-12))[b]
        if np.max(np.abs(r - before)) < tol:
            break
    return r


def ladder_estimate(models: list[ModelData], labels: dict, recency: bool = True, wfun=None, window: int = 6) -> dict:
    """Stacked cell log scores of the ladder's raw forecasts on cell and model fixed effects, a
    remembered indicator (year <= the model's cutoff) and, with `recency`, model-specific linear
    trends in year. The coefficient on remembered is the premium per remembered cell. Only years
    from `window` years before the oldest cutoff are used: earlier cells are remembered by every
    rung and carry no information on the premium."""
    ms = [m for m in models if m.cutoff is not None and m.raw]
    if len(ms) < 2 or len({m.cutoff for m in ms}) < 2:
        return {"available": False, "reason": "needs two ladder models with different cutoffs"}
    cell_ix, rows = {}, []
    common = set.intersection(*({(ev, t) for ev, ps in m.raw.items() for t in ps} for m in ms))
    first = min(m.cutoff for m in ms) - window
    for j, m in enumerate(ms):
        for ev, t in sorted(common):
            iso2, yr = _cell(ev)
            if yr <= first or (iso2, yr, t) not in labels:
                continue
            k = (iso2, yr, t)
            rows.append((cell_ix.setdefault(k, len(cell_ix)), j, yr, float(yr <= m.cutoff),
                         float(_ls(_logit(m.raw[ev][t]), labels[k])), k))
    c = np.array([r[0] for r in rows])
    j = np.array([r[1] for r in rows])
    yr = np.array([r[2] for r in rows], float)
    rem = np.array([r[3] for r in rows])
    ls = np.array([r[4] for r in rows])
    w = _w(wfun, [r[5][:2] for r in rows])
    keep = w > 0
    if keep.sum() < 10:
        return {"available": False, "reason": "empty draw"}
    c, j, yr, rem, ls, w = c[keep], j[keep], yr[keep], rem[keep], ls[keep], w[keep]
    c = np.unique(c, return_inverse=True)[1]
    cols = [rem]
    if recency:
        mid = yr.mean()
        cols += [(yr - mid) * (j == k) for k in range(len(ms))]
    X = np.column_stack([_demean2(x, c, j, w) for x in cols])
    if np.linalg.matrix_rank(X) == (np.linalg.matrix_rank(X[:, 1:]) if recency else 0):
        return {"available": False, "reason": "cutoff indicator is absorbed by controls"}
    yres = _demean2(ls, c, j, w)
    b = _wls(X, yres, w)
    varying = sum(1 for k in {r[5] for r in rows} if min(m.cutoff for m in ms) < k[1] <= max(m.cutoff for m in ms))
    result = {"available": True, "models": [m.name for m in ms], "cutoffs": [m.cutoff for m in ms],
            "n": int(len(ls)), "identifying_cells": varying, "premium_per_remembered_cell": float(b[0]),
            "recency_control": recency}
    if wfun is None:
        from crisisbench.analysis import ladder
        years, ix = np.unique(yr.astype(int), return_inverse=True)
        cnt = np.bincount(ix[j==0])
        scores = np.stack([np.bincount(ix[j==k], ls[j==k])/cnt for k in range(len(ms))])
        diag = ladder.describe(ladder.contrasts(years,cnt,result["cutoffs"],recency,window),scores)
        if not diag["available"] or not np.isclose(diag["pooled"]["estimate"], b[0], atol=1e-8):
            raise ArithmeticError("collapsed ladder and matched-case regression disagree")
        result["weight_diagnostics"] = {**diag, "years":years.tolist(), "cells":cnt.tolist()}
    return result


# ── everything for one model, with the bootstrap and the overidentification tests ──

def identify(m: ModelData, labels: dict, v: dict, ladder: list[ModelData] | None = None, B: int = BOOT,
             seed: int = 0, ceiling: float | None = None) -> dict:
    """All estimators for model m, bootstrap standard errors, and the overidentification tests
    between estimators that target the same premium."""
    tr = transplant_estimate(m, labels, v)
    out = {"model": m.name, "cutoff": m.cutoff, "transplant": {k: x for k, x in tr.items() if k != "cells"},
           "inference": "Exploratory. Transplant fit held fixed. Cross-design tests require equal targets."}
    if tr.get("available"):
        plain = transplant_estimate(m, labels, v, censored=False)
        out["transplant"]["without_censoring_model"] = {"premium": plain.get("premium"), "gamma": plain.get("gamma")}
    point = {}
    if tr.get("available") and tr["cells"]:
        point["transplant"] = lambda wf, cells=tr["cells"]: _wmean(cells, wf)
    lap = lap_estimate(m, labels, v)
    out["recall_propensity"] = {k: x for k, x in lap.items() if k != "cells"}
    if lap.get("available"):
        out["recall_propensity"]["given_coverage"] = lap_estimate(m, labels, v, given_coverage=True)["premium"]
    if lap.get("available"):
        point["recall_propensity"] = lambda wf: lap_estimate(m, labels, v, wf)["premium"]
    ne = neutering_estimate(m, labels, v, ceiling)
    out["neutering"] = {k: x for k, x in ne.items() if k != "cells"}
    if ne.get("available"):
        point["neutering_upper"] = lambda wf: neutering_estimate(m, labels, v, ceiling, wf)["upper"]
        if "across_cutoff" in ne:
            point["neutering_across_cutoff"] = lambda wf: neutering_estimate(m, labels, v, ceiling, wf)["across_cutoff"]
    if ladder:
        la = ladder_estimate(ladder, labels)
        out["ladder"] = la
        if la.get("available"):
            point["ladder"] = lambda wf: ladder_estimate(ladder, labels, True, wf)["premium_per_remembered_cell"]
    if not point:
        return out
    est = {k: f(None) for k, f in point.items()}
    cells = [_cell(e) for e in set(m.raw) | set(m.tables_named)]
    draws = defaultdict(list)
    for wf in pigeonhole([c[0] for c in cells], [c[1] for c in cells], B, seed):
        for k, f in point.items():
            try:
                draws[k].append(f(wf))
            except (np.linalg.LinAlgError, ValueError, ZeroDivisionError, KeyError):
                draws[k].append(np.nan)
    D = {k: np.array(x, float) for k, x in draws.items()}
    def dispersion(values):
        finite = values[np.isfinite(values)]
        return float(np.std(finite, ddof=1)) if len(finite) >= 2 else float("nan")

    out["estimates"] = {}
    for k in point:
        valid = D[k][np.isfinite(D[k])]
        out["estimates"][k] = {"point": est[k], "valid_draws": len(valid), "se": dispersion(valid),
                               "ci": np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else [np.nan]*2}
    tests = {}
    for a, b in (("transplant", "neutering_across_cutoff"),
                 ("transplant", "ladder"), ("neutering_across_cutoff", "ladder")):
        if a in D and b in D:
            diff = D[a] - D[b]
            se = dispersion(diff)
            tests[f"{a}-{b}"] = {"diff": est[a] - est[b], "se": se, "z": (est[a] - est[b]) / se if se else None,
                                 "valid_draws": int(np.isfinite(diff).sum())}
    # one-sided: the upper bound must not fall below, nor the lower bound rise above, the point
    # estimate; z < -1.645 rejects the bound's assumption
    for name, hi, lo in (("upper_bound_holds", "neutering_upper", "transplant"),
                         ("lower_bound_holds", "transplant", "recall_propensity")):
        if hi in D and lo in D:
            diff = D[hi] - D[lo]
            se = dispersion(diff)
            tests[name] = {"diff": est[hi] - est[lo], "se": se, "z": (est[hi] - est[lo]) / se if se else None,
                           "one_sided": True, "valid_draws": int(np.isfinite(diff).sum())}
    out["overidentification"] = tests
    return out


def main(argv=None) -> None:
    import argparse
    from crisisbench.analysis.recall import coverage_from_gdelt, load_labels
    ap = argparse.ArgumentParser(description="Identify the memory premium of one model.")
    ap.add_argument("--runs", type=Path, required=True, help="the runs root (one folder per model)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--cutoff", type=int, help="effective cutoff year (last year remembered)")
    ap.add_argument("--ladder", nargs="*", default=[], help="ladder models as name=cutoff")
    ap.add_argument("--requests", type=Path, default=OUT_DIR / "requests")
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--ceiling", type=float, help="declared ceiling on information lost by neutering")
    a = ap.parse_args(argv)
    labels = load_labels()
    # Salience is predetermined. Never use news in the outcome year.
    v = coverage_scale({(c, t + 1): x for (c, t), x in coverage_from_gdelt().items()})
    m = load_model(a.model, a.runs / a.model, a.requests, a.cutoff, labels)
    ladder = [load_model(n, a.runs / n, a.requests, int(c), labels) for n, c in (x.split("=") for x in a.ladder)]
    rep = identify(m, labels, v, ladder or None, a.boot, ceiling=a.ceiling)
    out = a.runs / a.model / "identification.json"
    out.write_text(json.dumps(rep, indent=1, sort_keys=True, default=float) + "\n", encoding="utf-8", newline="\n")
    for k, e in rep.get("estimates", {}).items():
        print(f"{k:26s} {e['point']:+.4f}  se {e['se']:.4f}")
    for k, t in rep.get("overidentification", {}).items():
        print(f"test {k:40s} diff {t['diff']:+.4f}  se {t['se']:.4f}")


if __name__ == "__main__":
    main()
